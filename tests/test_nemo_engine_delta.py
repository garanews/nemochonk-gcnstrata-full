"""Delta prompts (K): the adapter mirrors the engine's token list and sends only
the suffix with checksums of the kept prefix; a stale mirror falls back to P."""

import os
import random
import tempfile
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from serve.nemo import engine as engine_mod
from serve.nemo.engine import Engine, common_prefix

MOCK = r'''#!/usr/bin/env python3
import sys, zlib
from array import array
log = open(sys.argv[1], 'a')
tokens, pending = [], None
stale = False
print('READY', flush=True)
for line in sys.stdin:
    f = line.split()
    if f[0] == 'Q': break
    if f[0] == 'STALE_NEXT': stale = True; print('OK 0', flush=True); continue
    if f[0] == 'K':
        keep, crc, adl = map(int, f[1:4])
        kept = array('i', tokens[:keep]).tobytes()
        if stale or keep > len(tokens) or zlib.crc32(kept) != crc or zlib.adler32(kept) != adl:
            stale = False
            log.write('K-stale\n'); log.flush()
            print('STALE', len(tokens), flush=True); continue
        ids = tokens[:keep] + list(map(int, f[4:]))
        log.write(f'K {keep} {len(f) - 4}\n'); log.flush()
    elif f[0] == 'P':
        ids = list(map(int, f[1:]))
        log.write(f'P {len(ids)}\n'); log.flush()
    elif f[0] == 'S':
        tokens.append(1100 + len(tokens) % 7)
        print('T', tokens[-1], flush=True); continue
    else:
        raise SystemExit('unexpected ' + line)
    common = 0
    while common < min(len(tokens), len(ids)) and tokens[common] == ids[common]: common += 1
    tokens = ids
    print('OK', common, flush=True)
'''


class DeltaPromptTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        root = Path(self.dir.name)
        self.log = root / 'commands.log'
        mock = root / 'mock.py'
        mock.write_text(MOCK)
        mock.chmod(0o700)
        # Engine passes (binary, model, ctx); smuggle the log path as the model.
        patcher = patch.object(engine_mod, 'DELTA_MIN_KEEP', 4)
        patcher.start()
        self.addCleanup(patcher.stop)
        with patch.dict(os.environ, {}, clear=False):
            self.engine = Engine(str(mock), str(self.log), 512)
        self.addCleanup(self.engine.close)

    def commands(self):
        return self.log.read_text().split('\n')[:-1]

    def test_common_prefix(self):
        rng = random.Random(7)
        for _ in range(200):
            a = array('i', (rng.randrange(5) for _ in range(rng.randrange(40))))
            b = array('i', a[:rng.randrange(len(a) + 1)])
            b.extend(rng.randrange(5) for _ in range(rng.randrange(10)))
            expect = 0
            while expect < min(len(a), len(b)) and a[expect] == b[expect]:
                expect += 1
            self.assertEqual(common_prefix(a, b), expect)

    def test_suffix_after_samples(self):
        prompt = list(range(1000, 1010))
        self.assertEqual(self.engine.prefill(prompt, lambda: None), 0)
        sampled = [self.engine.sample(1.0, 1.0, 0, s) for s in (11, 12, 13)]
        # History = prompt + generated reply up to the second token, then new text.
        nxt = prompt + sampled[:2] + [1200, 1201, 1202]
        self.assertEqual(self.engine.prefill(nxt, lambda: None), 12)
        self.assertEqual(self.commands(), ['P 10', 'K 12 3'])

    def test_stale_mirror_falls_back_to_full_prompt(self):
        prompt = list(range(1000, 1010))
        self.engine.prefill(prompt, lambda: None)
        self.engine.sample(1.0, 1.0, 0, 1)
        self.assertEqual(self.engine._round_trip(b'STALE_NEXT\n', 5), 'OK 0\n')
        self.engine.prefill(prompt + [1300], lambda: None)
        self.assertEqual(self.commands(), ['P 10', 'K-stale', 'P 11'])
        # The fallback re-establishes the mirror: the next prompt is a delta again.
        self.engine.prefill(prompt + [1300, 1301], lambda: None)
        self.assertEqual(self.commands()[-1], 'K 11 1')

    def test_engine_reset_behind_the_adapter_is_stale(self):
        # A raw R (as lab tools send) clears the engine's tokens behind the mirror.
        prompt = list(range(1000, 1010))
        self.engine.prefill(prompt, lambda: None)
        self.engine.sample(1.0, 1.0, 0, 1)
        self.engine._round_trip(b'P 1 2\n', 5)
        self.engine.prefill(prompt + [1300], lambda: None)
        self.assertEqual(self.commands()[-2:], ['K-stale', 'P 11'])

    def test_short_or_unrelated_prompts_use_full_prompt(self):
        self.engine.prefill([1000, 1001, 1002], lambda: None)       # no mirror yet
        self.engine.prefill([1000, 1001, 1002, 1003], lambda: None)  # mirror shorter than the threshold
        self.engine.prefill([1, 2, 3, 4, 5, 6], lambda: None)       # no common prefix
        self.assertEqual(self.commands(), ['P 3', 'P 4', 'P 6'])


if __name__ == '__main__':
    unittest.main()
