"""Extract only pinned NemoChonk vision tensors. No token required."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import time
import urllib.request

REV = '8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07'
URL = ('https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/resolve/'
       + REV + '/consolidated-00003-of-00004.safetensors')


def fetch(a, b):
    for attempt in range(5):
        try:
            request = urllib.request.Request(URL, headers={'Range': f'bytes={a}-{b-1}'})
            with urllib.request.urlopen(request, timeout=90) as r:
                if r.status != 206 or r.headers['Content-Range'] != f'bytes {a}-{b-1}/19998712196':
                    raise ValueError('bad range response')
                data = r.read(b-a)
                if len(data) == b-a:
                    return data
        except OSError:
            if attempt == 4:
                raise
        time.sleep(2**attempt)
    raise ValueError('short read')


def main(folder):
    folder.mkdir(exist_ok=True)
    start = struct.unpack('<Q', fetch(0, 8))[0] + 8
    if start != 1880680:
        raise ValueError('wrong shard header')
    meta = json.loads(fetch(8, start))
    manifest, spans, size = {}, [], 0
    for k, v in sorted(meta.items(), key=lambda item: item[1].get('data_offsets', [0])[0]):
        if not k.startswith(('vision_encoder.', 'vision_language_adapter.', 'patch_merger.', 'pre_mm_projector_norm.')):
            continue
        a, b = v['data_offsets']
        if v['dtype'] != 'BF16' or b-a != math.prod(v['shape'])*2:
            raise ValueError(k)
        manifest[k] = dict(v, data_offsets=[size, size+b-a])
        size += b-a
        if spans and spans[-1][1] == a:
            spans[-1][1] = b
        else:
            spans.append([a, b])
    if len(manifest) != 276 or size != 3339231232:
        raise ValueError('wrong inventory')
    header = json.dumps(manifest, separators=(',', ':'), sort_keys=True).encode()
    header += b' ' * (-len(header) % 8)
    tmp = folder/'vision.partial'
    digest = hashlib.sha256()
    with tmp.open('xb') as f:
        def write(data):
            digest.update(data)
            f.write(data)
        write(struct.pack('<Q', len(header)) + header)
        for a, b in spans:
            for i in range(a, b, 64 << 20):
                write(fetch(start+i, start+min(i+(64 << 20), b)))
                print(f.tell(), flush=True)
    dest = folder/'vision.safetensors'
    dest.hardlink_to(tmp)
    tmp.unlink()
    print(digest.hexdigest(), dest.name)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
