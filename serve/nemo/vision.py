"""Optional resident Pixtral tower. Imported only with --vision."""
import base64
import ctypes as ct
from collections import OrderedDict
import hashlib
from io import BytesIO
import json
import struct
import time

import numpy as np
from PIL import Image
from mistral_common.tokens.tokenizers.image import transform_image

from .chat import EngineError, Invalid, require

SHA = '5eb0a9dbca72dbd8364ab90de951b0520884a5f26895bf6b3e005c5e605eddd1'
PROFILE = b'Pixtral:14x2:1540:mistral-common-1.13.1:' + SHA.encode()


def parse(url, offset, images):
    require(isinstance(url, dict) and isinstance(url.get('url'), str), 'expected image_url.url')
    prefix, _, data = url['url'].partition(',')
    formats = {'data:image/'+x+';base64': x.upper() for x in ('png', 'jpeg', 'webp')}
    require(prefix in formats, 'expected inline PNG, JPEG or WebP')
    require(len(images) < 16, 'too many images')
    try:
        raw = base64.b64decode(data, validate=True)
        with Image.open(BytesIO(raw), formats=[formats[prefix]]) as im:
            w, h = im.size
            require(w*h <= 16000000 and not getattr(im, 'is_animated', False), 'expected static image <=16MP')
            im.load()
    except (ValueError, OSError, Image.DecompressionBombError, SyntaxError) as exc:
        raise Invalid('invalid image') from exc
    ratio = max(w, h)/1540
    if ratio > 1:
        w, h = max(round(w/ratio), 1), max(round(h/ratio), 1)
    w, h = (w+27)//28, (h+27)//28
    require(sum(i[2]*i[3] for i in images)+w*h <= 16384, 'too many image tokens')
    images.append((offset, hashlib.sha256(PROFILE+raw).digest(), w, h, raw))
    return ([10]*w+[12])* (h-1) + [10]*w+[13]


def norm(x, gain):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True)+np.float32(1e-5)) * gain


def attention(q, k, v, rotation):
    n = len(q)
    def rotate(x):
        z = x.view(np.complex64).reshape(n, 16, 64) * rotation
        return z.view(np.float32).transpose(1, 0, 2)
    q, k = rotate(q), rotate(k)
    v = v.reshape(n, 16, 128).transpose(1, 0, 2)
    out = np.empty_like(v)
    # Chunk queries, not keys: full bidirectional attention with bounded scratch.
    for i in range(0, n, 128):
        scores = q[:, i:i+128] @ k.transpose(0, 2, 1)
        scores *= np.float32(128**-.5)
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        out[:, i:i+128] = scores @ v
    return out.transpose(1, 0, 2).reshape(n, 2048)


class Vision:
    def __init__(self, path, gpu=None):
        self.gpu = ct.CDLL(gpu).pixtral if gpu else None
        self.memory = None
        self.threshold = 16
        self.cache = OrderedDict()
        self.used = 0
        self.weights = {}
        with open(path, 'rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != SHA:
                raise ValueError('incompatible vision artifact')
            f.seek(0)
            meta = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
            start = f.tell()
            for key, desc in meta.items():
                a, b = desc['data_offsets']
                f.seek(start+a)
                bits = np.fromfile(f, '<u2', (b-a)//2).reshape(desc['shape'])
                self.weights[key] = bits if '.transformer.' in key else self.expand(bits)
        order = ('attention_norm', 'attention.wq', 'attention.wk', 'attention.wv', 'attention.wo',
                 'ffn_norm', 'feed_forward.w1', 'feed_forward.w3', 'feed_forward.w2')
        self.ptrs = (ct.c_void_p*270)(*(
            self.weights[f'vision_encoder.transformer.layers.{i}.{k}.weight'].ctypes.data
            for i in range(30) for k in order))

    @staticmethod
    def expand(bits):
        buf = bits.astype('<u4')
        buf <<= 16
        return buf.view('<f4')

    def offload(self, x, w, check):
        errors = []
        @ct.CFUNCTYPE(ct.c_int)
        def cancel():
            try:
                check()
                return 0
            except BaseException as exc:
                errors.append(exc)
                return 1
        mem = (ct.c_size_t*4)()
        assert x.flags.c_contiguous and x.dtype == np.float32
        rc = self.gpu(ct.c_void_p(x.ctypes.data), len(x), 2*w, self.ptrs, cancel, mem)
        self.memory = [v >> 20 for v in mem]
        if errors:
            raise errors[0]
        if rc == -2:  # workspace admission failed before any change to x
            return False
        if rc:
            raise EngineError(f'Pixtral GPU error {rc}')
        return True

    def encode(self, raw, w, h, check):
        with Image.open(BytesIO(raw)) as im:
            pixels = transform_image(im, (28*w, 28*h))
        patch = pixels.reshape(3, h*2, 14, w*2, 14).transpose(1, 3, 0, 2, 4).reshape(-1, 588)
        weights = self.weights
        x = patch @ weights['vision_encoder.patch_conv.weight'].reshape(2048, -1).T
        x = norm(x, weights['vision_encoder.ln_pre.weight'])
        check()
        if not (self.gpu and w*h >= self.threshold and self.offload(x, w, check)):
            self.cpu(x, w, h, check)
        check()
        x = norm(x, weights['pre_mm_projector_norm.weight'])
        # torch.nn.functional.unfold: channel before the two spatial axes.
        x = x.reshape(h, 2, w, 2, 2048).transpose(0, 2, 4, 1, 3).reshape(-1, 8192)
        x = x @ weights['patch_merger.merging_layer.weight'].T
        x = x @ weights['vision_language_adapter.w_in.weight'].T
        x = .5*x*(1+np.tanh(.7978845608028654*(x+.044715*x*x*x)))
        return x @ weights['vision_language_adapter.w_out.weight'].T

    def cpu(self, x, w, h, check):
        freq = 10000.0**(-np.arange(64, dtype=np.float32)/64)
        y, z = np.indices((h*2, w*2), dtype=np.float32).reshape(2, -1, 1)
        rotation = np.exp(1j*np.concatenate((y*freq[::2], z*freq[1::2]), axis=1))[:, None, :]
        for i in range(30):
            check()
            prefix = f'vision_encoder.transformer.layers.{i}.'
            def weight(name):
                return self.expand(self.weights[prefix+name+'.weight']).T
            t = norm(x, weight('attention_norm'))
            q, k, v = (t @ weight('attention.w'+s) for s in 'qkv')
            x += attention(q, k, v, rotation) @ weight('attention.wo')
            t = norm(x, weight('ffn_norm'))
            gate = t @ weight('feed_forward.w1')
            # Large negative gates round to zero in FP32 SiLU.
            with np.errstate(over='ignore'):
                gate = gate/(1+np.exp(-gate))
            x += (gate * (t @ weight('feed_forward.w3'))) @ weight('feed_forward.w2')

    def bind(self, engine, images, check):
        identity = tuple(i[:4] for i in images)
        count = sum(w*h for _, _, w, h in identity)
        if identity == getattr(engine, '_visual', ()):
            return count, len(images), 0.0
        payload = bytearray(f'V {count}\n', 'ascii')
        hits, seconds = 0, 0.0
        for offset, key, w, h, raw in images:
            rows = self.cache.pop(key, None)
            if rows is None:
                start = time.monotonic()
                rows = self.encode(raw, w, h, check)
                seconds += time.monotonic()-start
                self.used += rows.nbytes
            else:
                hits += 1
            self.cache[key] = rows
            while self.used > 64 << 20:
                self.used -= self.cache.popitem(last=False)[1].nbytes
            for i, row in enumerate(rows):
                payload.extend(struct.pack('<i', offset+i+i//w))
                payload.extend(row.tobytes())
        check()
        engine.bind_visual(identity, payload, count)
        return count, hits, seconds*1000
