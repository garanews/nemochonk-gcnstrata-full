"""Private lab job: compare cold and switched state, verdict sequence and continuation."""
import json
import os
import sys
import subprocess
from unittest.mock import patch
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.engine import Engine

progress = Path(os.environ['STRATA_PROGRESS'])
assert __debug__ and os.environ['NEMO_STATE_TEST'] == '1'
# Preserve startup diagnostics in the private job, including pre-READY EOF.
spawn = subprocess.Popen
with patch.object(subprocess, 'Popen', lambda *a, **k: spawn(*a, **{**k, 'stderr': sys.stderr})):
    e = Engine('./native/strata-nemo', os.environ['p'], 500000)


def resources():
    root = Path('/proc') / str(e.proc.pid)
    stat = (root / 'stat').read_text().split()
    status = {line.split(':')[0]: int(line.split()[1]) for line in (root / 'status').read_text().splitlines()
              if line.startswith(('VmRSS:', 'VmSwap:'))}
    vram = [int(p.read_text()) for p in sorted(Path('/sys/class/drm').glob('card*/device/mem_info_vram_used'))]
    return dict(**status, minor=int(stat[9]), major=int(stat[11]), ticks=int(stat[13])+int(stat[14]), vram=vram)


def prompt(ids, expected):
    start = time.monotonic()
    reused = e.prefill(ids, lambda: None)
    elapsed = time.monotonic() - start
    print(json.dumps(dict(n=len(ids), reused=reused, elapsed=elapsed, **resources())), flush=True)
    with progress.open('a') as f:
        print(len(ids), reused, file=f)
    if expected is not None:
        assert reused == expected, (reused, expected)
    return reused


def state():
    return tuple(e._round_trip(cmd, 120) for cmd in (b'D\n', b'J\n'))


def continuation():
    before = state()
    trace = []
    for i in range(32):
        trace.append((e.sample(.6, .95, 32, 1234+i, .02), e.drafts_offered, e.drafts_accepted))
    return before, trace, state()


try:
    for i, expected in [(1, 0), (2, 0), (1, 2049)]:
        assert e.bind_space(bytes([i])*32)
        prompt([1111]*2049, expected)
    for n in map(int, sys.argv[1:] or [8193]):
        assert e._round_trip(b'R\n', 30) == 'OK\n'
        a = [1000 + (i*7919) % 100000 for i in range(n)]
        b = [500, 600, 700] * 765
        c = [111, 222] * 1000
        prompt(a, 0)
        if os.getenv('RAM_PRESSURE'):
            # Increasing working set with a small configured cap; the hot
            # parent must survive interleaved short probationary requests.
            for count in (2, 4, 8, 12):
                for j in range(1, count):
                    prompt([j+300]+a[1:], None)
                prompt(a, None)
                for j in range(4):
                    prompt([j+500]*600, None)
                    prompt(a, n)
            continue
        ref = continuation()
        prompt(b, 0)
        prompt(a, n)
        assert continuation() == ref
        prompt(b, len(b))
        prompt(c, 0)
        prompt(a, n)
        assert continuation() == ref
        tail = a + [t for t, _, _ in ref[1]]
        prompt(tail, len(tail))
        committed = state()
        prompt(b, len(b))
        prompt(tail, len(tail))
        assert state() == committed
        for _ in range(int(os.getenv('RAM_SWITCHES', '0'))):
            prompt(b, len(b))
            prompt(tail, len(tail))
        if os.getenv('RAM_SWITCH_ONLY'):
            assert state() == committed
            print('PASS', n, flush=True)
            continue
        prompt(a + [234, 567], n)
        fork = continuation()
        assert e._round_trip(b'R\n', 30) == 'OK\n'
        prompt(a + [234, 567], 0)
        assert continuation() == fork
        print('PASS', n, flush=True)
finally:
    e.close()
