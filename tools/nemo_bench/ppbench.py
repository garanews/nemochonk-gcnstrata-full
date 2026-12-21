# Cold prefill timing driver (moved from ppcold-20261218). cwd = a build tree
# (~/strata-rd/builds/NAME/src: serve/, book -> inputs/corpus/book.txt).
# usage: ppbench.py MODEL BINARY SIZES(comma) REPS STDERR_PATH   (PP_CTX: engine context, default 350000)
import sys, os, time, json, subprocess, contextlib
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
model, binary, sizes, reps, errpath = sys.argv[1], sys.argv[2], [int(x) for x in sys.argv[3].split(',')], int(sys.argv[4]), sys.argv[5]
errf = open(errpath, 'w')
_P = subprocess.Popen
subprocess.Popen = lambda *a, **k: _P(*a, **{**k, 'stderr': errf})
from serve.nemo.engine import Engine
from serve.nemo.chat import render
from serve.nemo.tekken import Tekken
tok = Tekken(model)
book = list(tok.encode(Path('book').read_text()))
def say(**kw): print(json.dumps(kw, separators=(',', ':')), flush=True)
t0 = time.perf_counter()
CTX = int(os.environ.get('PP_CTX', '350000'))
with contextlib.closing(Engine(binary, model, CTX)) as e:
    say(load_s=round(time.perf_counter() - t0, 2))
    for n in sizes:
        prompt = render(tok, {'reasoning_effort': 'high', 'messages': [{'role': 'user', 'content': 'Read this excerpt:\n\n'}]}, CTX)
        ids = prompt[:-1] + book[:n - len(prompt)]
        ids = ids[:n - 1] + [prompt[-1]]
        assert len(ids) == n
        for r in range(reps):
            assert e._round_trip(b'R\n', 30) == 'OK\n'
            t = time.perf_counter(); assert e.prefill(ids, lambda: None) == 0; dt = time.perf_counter() - t
            errf.flush()
            extra = {}
            if os.environ.get('NEMO_STATE_TEST') == '1':
                extra['D'] = e._round_trip(b'D\n', 120).strip()
                if os.environ.get('NEMO_MTP'): extra['J'] = e._round_trip(b'J\n', 120).strip()
            say(n=n, rep=r, seconds=round(dt, 4), pp=round(n / dt, 2), **extra)
