"""D9 research notes and synthetic probes. No request capture, no engine edits.

Use a private experiment's scratch, prepare the model receipt as in the bench
README, source bin/env.sh from the build src, export PYTHONPATH=$R/bin.
Inside one lab-owner lease run python3 -B <this-file> dma then in a fresh
process python3 -B <this-file> <private-cache-dir>. Do not use python -O.
The second probe reads only its own ABI 1 prompt-end snapshots. R resets
lineage; B adds a nonaligned prompt boundary and a different suffix. Compare
all 18 valid row spans, not stale capacity or the divergent final recurrence.
DMA lines: parallel, HIP ordinal, memory, H2D=1/D2H=2, missing tokens (-1
for eight contiguous per-layer GDP images), bytes, median host ms (warmup
then five). One pre-touched region per device, synchronous copies, Python
call overhead included; max of simultaneous device medians is a proxy, not
switch latency. No allocator, verification, CP scores, IPC or replay in DMA.

State contract (main.hip Session::{advance,commit,decode3,save,rewind},
snapshot.hpp::plan, dsa.hpp, gdp.hpp, mtp.hpp and lookahead.hpp):

* Cuts 0/12/22/32/44; per stage two DSA, eight GDP, outer stages also two
  dense. Each DSA stores 256 K + 256 V E4M3FN and four fp32 /128 scales,
  plus 128 fp16 index. Sparse top-2048 selection is temporary, causal limit
  pos+r+1 even if all rows were stored first. Reuse at original absolute
  positions only. Stage 0 MTP adds 1024+256 B per pair (hidden[t-1],
  embedding[t]), indexed t-1 for t>=1. Real pairs replace estimates even on
  copy hits. Thus 2848/1568/1568/1568 B per token, minus 1280 once at BOS;
  total 7552*n-1280 plus 4*n IDs. With identical effective inputs and
  arithmetic only rows before the first difference are shareable. No suffix
  splicing: GDP, hidden and DSA selection depend on the whole earlier path.
  D8 partition.py passed bulk vs 258 single rows from 65535 (D includes
  GDP, KV, previous and scores; J committed draft); not a universal proof.
* GDP float history 3*16896 and matrix 1536*128 = 989184 B per layer,
  7913472/stage, 31653888 total. A CP adds 262144 fp32 scores (materialize
  split quarters) and 3072 fp32 previous = 32714752 B, 31.20 MiB; six
  payloads 187.2 MiB. No MTP recurrence beyond pairs and previous. ABI 1
  prompt end at n=499936: 392+7556*n-1280+7*32714752=4006518792 B; the
  seventh copy is current state. Intern rather than copy a duplicate tip.
* S emits T BEFORE decode; only the next command boundary is safe. For a
  new P/K D8 discards proposals even on full match. Park committed prefix
  only, never MORE/pending, X partial, speculative banks or sampled-but-not-
  decoded IDs. First [ARGS] after commit, prompt ends and 16K multiples
  already save CPs. Reset args_saved on P. Don't offer mid-S resume: SW/SL
  additionally need logical bank order (not physical indices), tentative B
  through GPU1 and first five blocks of GPU2, C or sibling on GPU0 (primary
  row backup), extra KV/indices and GDP banks (up to 8+8+8+4 extra GDPs),
  GPU2 slot and C edge (36864 B each), sibling/check_next, args, score
  ownership/winner and bests; drop ranked shortlist. Pipe3 disables backoff;
  preserve hits/foreign and rebase stats. ac_copy 2 MiB direct map, rebuild
  in insertion order from position 12 at >=80K, verify 12 IDs. Don't carry
  other sessions' indexes. DraftHead::foreign (64-token lexical window) is
  advanced by commit but NOT restored by D8 rewind; current policy can be
  path-dependent even at equal tokens. Preserve outgoing per-lineage cursor
  separately from CPs for D8-style continuation; do not infer a unique
  speculative trajectory from row equality. Test alternate donor vs active
  rewind explicitly; no unqualified policy sharing across auth boundaries.

amude d9-arch/evidence/log, job d526657e4eb7fe237640e75bc8d27f80, build
48a6f371 from 83f93fc5, 4 MI50 (16 GT/s x16 downstream, 8 GT/s x8 upstream
per card). All 18 spans equal through 8201 tokens (8200 pairs), all next
rows differ. A 8238 cold 4.347s; B 8461 reused 4017 in 2.947s excluding
first 4017. No pswpin/out delta. 90k decimal GB/s isolated -> simultaneous:
  page H2D 6.92 6.94 6.89 6.93 -> 6.70 6.47 6.50 6.51
  page D2H 7.11 7.10 7.11 7.10 -> 6.75 6.47 6.46 6.44
  pin  H2D 6.96 6.93 6.96 6.94 -> 6.71 6.50 6.51 6.51
  pin  D2H 7.14 7.12 7.13 7.12 -> 6.78 6.49 6.48 6.49
Max device median ms, concurrent, missing interval only (one run per span):
             256   2048   90000   138000   500000   GDP
  page H2D  .363  1.222   38.27    58.74   213.59  3.08
  page D2H  .320  1.192   38.00    58.08   211.11  3.02
  pin  H2D  .281   .969   38.22    58.55   211.91  1.37
  pin  D2H  .292   .966   37.82    57.83   209.25  1.34
GDP here packs history+matrix per layer; D8 does not. 2K immutable logical
blocks should share contiguous slabs for coalesced runs. 500K fragmented
into 245 runs projects ~237 ms pinned H2D, vs 212 ms contiguous. Never
multiply sustained peak rate by four to predict a switch; GPU0 dominates.
"""
import ctypes as c
import hashlib
import mmap
import os
from pathlib import Path
import statistics
import sys
import threading
import time

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.engine import Engine
from snapcache import Cache

GDP = (3 * 16896 + 1536 * 128) * 4
DSA = {5, 9, 14, 19, 24, 29, 34, 38}
CUTS = [0, 12, 22, 32, 44]


def progress(*args):
    print(*args, flush=True)
    with open(os.environ['STRATA_PROGRESS'], 'a') as f:
        print(args[0], file=f)


def probe(root):
    binary = './native/strata-nemo'
    model = os.environ['p']
    cache = Cache(root, model, hashlib.sha256(Path(binary).read_bytes()).hexdigest(), 500000)
    engine = Engine(binary, model, 500000)
    common = [1000 + (i*7919) % 100000 for i in range(8201)]
    try:
        for branch in range(2):
            ids = common + [700 + branch] * (37 + branch * 223)
            engine._round_trip(b'R\n', 30)
            engine._mirror = None
            if branch:
                engine.prefill(ids[:4017], lambda: None)
            t = time.monotonic()
            reused = engine.prefill(ids, lambda: None)
            progress('prefill', len(ids), reused, time.monotonic()-t)
            assert reused == (4017 if branch else 0)
            assert cache.transfer(engine, ids, save=True)
            path = cache.root / cache.identify(ids)[0]
            with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
                # ABI 1, prompt end, one or two CPs, host-owned scores, no speculation.
                n = len(ids)
                offset = 392
                rows = []
                def take(count, stride):
                    nonlocal offset
                    end = offset + (len(common) - (n-count))*stride
                    rows.append((hashlib.sha256(m[offset:end]).digest(), m[end:end+stride]))
                    offset += count*stride
                for d in range(4):
                    for i in range(CUTS[d], CUTS[d+1]):
                        if i in DSA:
                            take(n, 528)
                            take(n, 256)
                        elif i not in (1, 3, 41, 43):
                            offset += GDP
                    if not d:
                        take(n-1, 1024)
                        take(n-1, 256)
                assert offset + 4*(n+3072+262144) + (1+branch)*(32*GDP+4*(3072+262144)) == len(m)
                if branch:
                    assert all(a[0] == b[0] for a, b in zip(previous, rows))
                    progress('equal_prefix_spans', len(rows), 'different_next', sum(a[1]!=b[1] for a,b in zip(previous,rows)))
                    assert all(a[1]!=b[1] for a,b in zip(previous,rows))
                previous = rows
            path.unlink()
    finally:
        engine.close()


def dma():
    hip = c.CDLL('libamdhip64.so')
    def call(fn, *args):
        rc = fn(*args)
        if rc:
            raise RuntimeError(fn.__name__, rc)
    sync = threading.Barrier(4, timeout=20)
    def worker(d):
        call(hip.hipSetDevice, d)
        device, pinned = c.c_void_p(), c.c_void_p()
        size = 2848*500000
        call(hip.hipMalloc, c.byref(device), size)
        call(hip.hipHostMalloc, c.byref(pinned), size, 0)
        page = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        addr = c.addressof(c.c_char.from_buffer(page))
        for p in (pinned.value, addr):
            c.memset(p, 1, size)
        for parallel in (False, True):
            for owner in range(1 if parallel else 4):
                for name, ptr in [('page', addr), ('pin', pinned.value)]:
                    for direction in (1, 2):
                        for n in ([256, 2048, 90000, 138000, 500000, -1] if parallel else [90000]):
                            sync.wait()
                            if not parallel and d != owner:
                                continue
                            spans = [528,256]*2 + ([1024,256] if not d else [])
                            sizes = [s*n for s in spans] if n>0 else [GDP]*8
                            ops = []
                            off = 0
                            for length in sizes:
                                a,b = c.c_void_p(device.value+off),c.c_void_p(ptr+off)
                                ops.append((a,b,length,1) if direction==1 else (b,a,length,2))
                                off += length
                            times = []
                            for rep in range(6):
                                if parallel:
                                    sync.wait()
                                t = time.monotonic_ns()
                                for op in ops:
                                    call(hip.hipMemcpy, *op)
                                times.append((time.monotonic_ns()-t)/1e6)
                            print('dma',int(parallel),d,name,direction,n,off,round(statistics.median(times[1:]),4),flush=True)
        sync.wait()
        call(hip.hipHostFree, pinned)
        call(hip.hipFree, device)
        page.close()
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    progress('dma_done')


if __name__ == '__main__':
    assert __debug__
    if sys.argv[1] == 'dma':
        dma()
    else:
        probe(Path(sys.argv[1]))
