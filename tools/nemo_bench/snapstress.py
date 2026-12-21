"""Fault and stability tests. Run in a private lab job, cwd = snapshot build src."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from snapcache import Cache

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.engine import Engine

progress = Path(os.environ['STRATA_PROGRESS'])
model = os.environ['p']
binary = './native/strata-nemo'
ctx = 350000
root = Path(sys.argv[1])
elf = hashlib.sha256(Path(binary).read_bytes()).hexdigest()
cache = Cache(root, model, elf, ctx)
ids = [1000 + (i*7919) % 100000 for i in range(8192)]
key, digest = cache.identify(ids)
file = root / key


def done(unit, **fields):
    print(json.dumps(dict(unit=unit, **fields)), flush=True)
    with progress.open('a') as f:
        print(unit, file=f)


def measure(e):
    status = Path(f'/proc/{e.proc.pid}/status').read_text().splitlines()
    rss = int(next(x for x in status if x.startswith('VmRSS:')).split()[1])
    vram = [int(Path(f'/sys/class/drm/card{i}/device/mem_info_vram_used').read_text()) for i in range(1,5)]
    return [rss, *vram, len(list(Path(f'/proc/{e.proc.pid}/fd').iterdir()))]


def crash(e, op):
    # Wait until this engine has actually mapped the cache object, not just
    # written a command to its pipe. Kill only this job's own child.
    proc = e.proc
    proc.stdin.write(f'{op} {key} {digest}\n'.encode())
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if str(root) in Path(f'/proc/{proc.pid}/maps').read_text():
            proc.kill()
            assert proc.wait() == -9
            done(op+'-killed')
            return
    raise RuntimeError('did not catch active transfer')


def run(e):
    assert cache.transfer(e, ids)
    tokens = [e.sample(1., 1., 0, 1234+i, 0.) for i in range(32)]
    state = [e._round_trip(cmd, 60) for cmd in (b'D\n', b'J\n')]
    return tokens, e.drafts_offered, e.drafts_accepted, state


assert __debug__
e = Engine(binary, model, ctx)
try:
    e.prefill(ids, lambda: None)
    assert cache.transfer(e, ids, save=True)
    good = file.stat().st_ino
    reference = run(e)
    assert cache.transfer(e, ids)
    crash(e, 'SW')
finally:
    e.close()
assert file.stat().st_ino == good
assert not list(root.glob('.publish-*'))
e = Engine(binary, model, ctx)
try:
    assert run(e) == reference
    crash(e, 'SL')
finally:
    e.close()
e = Engine(binary, model, ctx)
try:
    samples = []
    for i in range(22):
        assert run(e) == reference
        samples.append(measure(e))
        done('cycle', i=i, memory=samples[-1])
    # Validly checksummed foreign ABI, not just a bit flip.
    import ctypes, struct
    lib = ctypes.CDLL('libxxhash.so.0')
    xx = lib.XXH3_64bits
    xx.restype = ctypes.c_uint64
    xx.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
    with file.open('r+b') as f:
        header = bytearray(f.read(400))
        offset = next(i for i in range(328, 393, 8) if xx(bytes(header), i) == struct.unpack_from('<Q', header, i)[0])
        struct.pack_into('<Q', header, 8, 999)
        struct.pack_into('<Q', header, offset, xx(bytes(header), offset))
        f.seek(0); f.write(header)
    before = e._round_trip(b'D\n', 30)
    assert not cache.transfer(e, ids) and before == e._round_trip(b'D\n', 30)
    done('abi-miss', checksum_offset=offset)
    cache.cap = 450 << 20
    assert cache.room(len(ids)) and not file.exists()
    assert not cache.transfer(e, ids)
    done('evicted')
finally:
    e.close()
