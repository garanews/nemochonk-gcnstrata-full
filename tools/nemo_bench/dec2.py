#!/usr/bin/env python3
"""Decode benchmark v2 for strata-nemo (lab tool, TB round).

Same measurement as the D5-D8 ``dec.py`` (per-step latency, hit/miss split,
acceptance, token digest; APIMODE = T 1, top_p 1 seeded by Random(1234)), plus:

* every result carries its full identity (ELF sha256, NEMO_* environment,
  prompt id and sha256 of its token ids, sampling mode, seeds, token count,
  harness version) so stored results can be matched exactly;
* prompts that are strict prefixes of later prompts are planned first and the
  later prompt is prefilled through the adapter's normal delta path (``K``):
  the engine restores its own prompt-end checkpoint and computes only the
  suffix. ``reused`` / ``computed`` and ``prefill_mode`` record exactly what
  was computed, so a reused prefill can never be read as a cold prefill rate;
* ``--cold`` forces a reset before every prompt (the old behaviour).

usage: dec2.py MODEL BIN TAG SIZES TOKENS [--cold] [--store FILE]
       SIZES: comma list of ints (synthetic book prompts as in dec.py) and
       cap:NAME / cap:runX/NAME captured OpenCode requests.
cwd = engine tree (serve/ and book next to native/).
"""
import argparse, hashlib, json, os, random, statistics as st, subprocess as sp, sys, time
from pathlib import Path

VERSION = 'dec2/1'
CAPS = Path(os.environ.get('STRATA_CAPTURES', Path.home() / 'strata-rd/inputs/captures/opencode-20261219'))
sys.path.insert(0, str(Path.cwd()))
_P = sp.Popen
def _popen(*a, **k):
    if os.getenv('DEC_STDERR') and k.get('stderr') is sp.DEVNULL:
        k['stderr'] = open(os.environ['DEC_STDERR'], 'ab')
    return _P(*a, **k)
sp.Popen = _popen
from serve.nemo.chat import render  # noqa: E402
from serve.nemo.engine import Engine  # noqa: E402
from serve.nemo.tekken import Tekken  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('model'); ap.add_argument('binary'); ap.add_argument('tag')
ap.add_argument('sizes'); ap.add_argument('tokens', type=int)
ap.add_argument('--cold', action='store_true', help='reset before every prompt (no prefix reuse)')
ap.add_argument('--snapshots', help='private cache under lab scratch; disables prefix reuse')
ap.add_argument('--store', help='append results to this JSONL store as well')
ap.add_argument('--ctx', type=int, default=int(os.getenv('DEC_CTX', '350000')))
args = ap.parse_args()
greedy = os.getenv('GREEDY') == '1'; api = os.getenv('APIMODE') == '1'
mode = 'greedy' if greedy else 'api' if api else 'b3'
tok = Tekken(args.model); clock = time.perf_counter
elf = hashlib.sha256(Path(args.binary).read_bytes()).hexdigest()
cache = None
if args.snapshots:
    if args.cold or not os.environ.get('STRATA_PROGRESS'):
        ap.error('--snapshots requires a lab lease and conflicts with --cold')
    from snapcache import Cache
    cache = Cache(args.snapshots, args.model, elf, args.ctx)
env = {k: v for k, v in sorted(os.environ.items()) if k.startswith('NEMO_')}

def template(u):
    return render(tok, {'reasoning_effort': 'high', 'messages': [{'role': 'user', 'content': u}]}, args.ctx)

def prompt(n):
    if isinstance(n, str):
        name = n[4:]
        return render(tok, json.load(open(CAPS / ((name if '/' in name else 'run1/' + name) + '.req.json'))), args.ctx)
    if n > 2:
        book = list(tok.encode(Path('book').read_text()[:200000]))
        p = template('Read this excerpt from War and Peace:\n\n')
        end = [*tok.encode('\n\nWrite an analytical essay of 800 words on the characterisation and themes in this excerpt.'), p[-1]]
        return p[:-1] + book[:n - len(p) + 1 - len(end)] + end
    if n == 1:
        return template('Объясни на русском языке, как устроен LRU-кэш: приведи реализацию на Python с подробными комментариями на русском, напиши тесты и разбери сложность операций. Отвечай только по-русски.')
    if n == 2:
        return template('请用中文详细解释LRU缓存的工作原理，给出带中文注释的Python实现，编写单元测试，并分析各操作的时间复杂度。请只用中文回答。')
    return template('In Python, implement an ordered LRU cache with capacity, get, put and eviction. Include unit tests and explain time complexity.')

names = [x if x.startswith('cap:') else int(x) for x in args.sizes.split(',')]
items = [(n, prompt(n)) for n in names]
digests = {str(n): hashlib.sha256(json.dumps(ids).encode()).hexdigest() for n, ids in items}

def is_prefix(a, b):
    return len(a) < len(b) and b[:len(a)] == a

# Plan: keep the requested order, but move a prompt directly before the
# first later prompt it is a strict prefix of (chains stay contiguous).
plan = []
remaining = list(items)
while remaining:
    n, ids = remaining.pop(0)
    chain = [(n, ids)]
    while True:
        nxt = next((it for it in remaining if is_prefix(chain[-1][1], it[1])), None)
        if nxt is None:
            break
        remaining.remove(nxt); chain.append(nxt)
    plan.extend(chain)

e = Engine(args.binary, args.model, args.ctx)
out_f = open(args.store, 'a') if args.store else None
prev = None
try:
    for n, ids in plan:
        reuse = not cache and not args.cold and prev is not None and is_prefix(prev, ids) and len(prev) >= 4096
        if not reuse:
            assert e._round_trip(b'R\n', 30) == 'OK\n'
            e._mirror = None
        t = clock()
        restored = cache is not None and cache.transfer(e, ids)
        lookup = clock() - t if cache else None
        saved = save_s = None
        if restored:
            reused, pp = len(ids), None
        else:
            t = clock()
            reused = e.prefill(ids, lambda: None)
            pp = clock() - t
            if cache:
                t = clock()
                saved = cache.transfer(e, ids, save=True)
                save_s = clock() - t
        computed = len(ids) - reused
        rng = random.Random(1234); seed = rng.getrandbits(63)
        a0 = e.drafts_accepted; o0 = e.drafts_offered; lat = []; hit = []; out = []
        t0 = clock(); m0 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        for i in range(args.tokens):
            cur, seed = seed, rng.getrandbits(63); acc = e.drafts_accepted; off = e.drafts_offered
            t = clock()
            x = e.sample(0, 1, 0, cur, 0) if greedy else (e.sample(1.0, 1.0, 0, cur, 0) if api else e.sample(.6, .95, 32, cur, .02))
            lat.append(clock() - t); out.append(x); hit.append((e.drafts_accepted - acc, e.drafts_offered - off))
        dt = clock() - t0; m1 = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        H = [l for l, h in zip(lat, hit) if h == (1, 1)]; M = [l for l, h in zip(lat, hit) if h == (0, 1)]; U = [l for l, h in zip(lat, hit) if h[1] == 0]
        f = lambda v: round(1000 * st.mean(v), 3) if v else None
        row = dict(tag=args.tag, n=len(ids), prompt=str(n), prompt_sha256=digests[str(n)],
                   prefill_mode='restored' if restored else 'cold' if reused == 0 else 'prefix-reuse', reused=reused, computed=computed,
                   pp=None if restored else round(len(ids) / pp, 1), pp_s=None if restored else round(pp, 3), pp_computed_tps=round(computed / pp, 1) if computed else None,
                   tokens=args.tokens, tps=round(args.tokens / dt, 2), ms=round(1000 * dt / args.tokens, 3),
                   hit_ms=f(H), miss_ms=f(M), nodraft_ms=f(U), nh=len(H), nm=len(M), nu=len(U),
                   hit_p50=round(1000 * st.median(H), 3) if H else None,
                   acc=round((e.drafts_accepted - a0) / max(1, e.drafts_offered - o0), 3),
                   digest=hash(tuple(out)) & 0xffffffff, out_sha256=hashlib.sha256(json.dumps(out).encode()).hexdigest(),
                   mono=[m0, m1], mode=mode, seed=1234, elf=elf, env=env, ctx=args.ctx, harness=VERSION)
        if cache:
            row.update(harness='dec2/snapshot1', snapshot_lookup_s=lookup, snapshot_save_s=save_s,
                       snapshot_saved=saved, verdict_sha256=hashlib.sha256(json.dumps(hit).encode()).hexdigest())
            with open(os.environ['STRATA_PROGRESS'], 'a') as progress:
                print(args.tag, n, row['prefill_mode'], file=progress)
        line = json.dumps(row)
        print(line, flush=True)
        if out_f:
            out_f.write(line + '\n'); out_f.flush()
        prev = ids
finally:
    e.close()
