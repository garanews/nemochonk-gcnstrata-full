"""Optional CPU tests: run in the Pixtral serving venv; no weights or GPU."""
import base64
from collections import OrderedDict
import io
import struct
import unittest
from unittest.mock import Mock

from serve.nemo.chat import Invalid
from serve.nemo.engine import Engine

try:
    import numpy as np
    from PIL import Image
    from mistral_common.tokens.tokenizers.image import ImageEncoder, ImageConfig, ImageURLChunk, SpecialImageIDs
    from serve.nemo.vision import Vision, parse
except ImportError:
    Vision = None


def part(color, size=(55, 33), fmt='PNG'):
    buf = io.BytesIO()
    Image.new('RGB', size, color).save(buf, fmt)
    return {'url': f'data:image/{fmt.lower()};base64,'+base64.b64encode(buf.getvalue()).decode()}


@unittest.skipUnless(Vision, 'requires vision venv')
class VisionTest(unittest.TestCase):
    def test_grid(self):
        oracle = ImageEncoder(ImageConfig(14, 1540, 2), SpecialImageIDs(10, 12, 13))
        for size, fmt in [((55, 33), 'JPEG'), ((1700, 201), 'WEBP'), ((1, 2000), 'PNG')]:
            value = part('red', size, fmt)
            self.assertEqual(parse(value, 9, []), oracle(ImageURLChunk(image_url=value['url'])).tokens)
        for url in ('https://example.org/a.png', 'file:///image', 'data:image/png;base64,xyz'):
            with self.assertRaises(Invalid):
                parse({'url': url}, 1, [])

    def test_offload_cancel_and_fallback(self):
        v = Vision.__new__(Vision)
        v.ptrs = None
        x = np.zeros((4, 2048), np.float32)
        v.gpu = lambda *args: -2
        self.assertFalse(v.offload(x, 1, lambda: None))
        v.gpu = lambda *args: -3 if args[4]() else 0
        with self.assertRaises(InterruptedError):
            v.offload(x, 1, Mock(side_effect=InterruptedError))
        self.assertTrue(v.offload(x, 1, lambda: None))

    def test_bind(self):
        v = Vision.__new__(Vision)
        v.cache, v.used = OrderedDict(), 0
        v.encode = Mock(return_value=np.zeros((4, 3072), np.float32))
        e = Engine.__new__(Engine)
        e._round_trip = Mock(return_value='OK 4\n')
        for index, (color, offset, hits, changes) in enumerate([
                ('red', 7, 0, 1), ('red', 7, 1, 1), ('blue', 7, 0, 2),
                ('red', 7, 1, 3), ('red', 8, 1, 4)]):
            images = []
            self.assertEqual(parse(part(color), offset, images), [10, 10, 12, 10, 10, 13])
            e._mirror = [1]*5000
            self.assertEqual(v.bind(e, images, lambda: None)[:2], (4, hits))
            self.assertEqual(e._round_trip.call_count, changes)
            self.assertEqual(e._mirror is not None, index == 1)
            payload = e._round_trip.call_args.args[0]
            self.assertEqual([struct.unpack_from('<i', payload, 4+i*12292)[0] for i in range(4)],
                             [offset, offset+1, offset+3, offset+4])
        self.assertEqual(v.encode.call_count, 2)
        e._round_trip.return_value = 'OK 0\n'
        v.bind(e, [], lambda: None)
        self.assertEqual(e._visual, ())
