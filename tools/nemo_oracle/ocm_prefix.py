"""CPU-only D9 analysis from release cwd. Private input and per-request output.

python3 ocm_prefix.py MODEL DIRECTORY [--pairs] [--logs < progress]
Use one ordered *.req.json series per directory. D6 uses paired *.resp SSE;
for D8 provide the isolated progress lines including REQ/START/CACHE/PP/DONE.
Titles, compactions, notes and session labels are fixture heuristics, not
cache keys. active/own/best/cross count matching prompt tokens. back counts
lost previous same-view tokens; earlier and branch indicate a strict gain
vs the previous global and same-view prompt respectively. Summary active,
best and estimate are *fresh* counts; *_dist is p50/p95/max (nearest rank).
K is transport eligibility only. Estimated fresh may be below best because
the latter excludes decode; first generated ARGS echo is optimistic.

D9 reproducibility (private amude scratch/d9-ocm): run from D8 release cwd,
pass its GGUF then measured/ --pairs --logs < progress. For baseline pass
inputs/captures/opencode-20261219/run{1,2,3} separately and opencode-replay32-20261219
without --logs. Do not mix runs. Restrict all outputs to private scratch.

To regenerate similar traffic use two overlapping `opencode run --standalone
--auto --archived --format json --model GCNStrata/mistral-5-nano#max` sessions
in fresh offline repos holding only chat.py and tekken.py. Use a unique marker
in both directory names and parent/child prompts. Ask for fake-tokenizer
render validation tests, separate shell reads, two parallel read-only reviews
(explore in A, general in B); ask A for five separate atomic own-session OCM
edits: notes, revise notes, drop first read, also drop second, restore both
and clear notes. Never reuse an existing session. Observe only during the
approved test window with ocm_capture.py. Select the contiguous completed
prefills in START order, exclude queued or partial PP cancellations; preserve
all competing requests or reject the window. Outcomes are stochastic.
"""
import argparse
import json
import re
import sys
from array import array
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from serve.nemo.chat import render
from serve.nemo.engine import DELTA_MIN_KEEP, common_prefix
from serve.nemo.tekken import Tekken


def progress(lines):
    jobs = defaultdict(dict)
    order = []
    for line in lines:
        m = re.match(r'^\[(REQ|START|CACHE|PP|DONE)\] #(\d+) ', line)
        if m:
            tag, job = m.groups()
            if tag == 'START':
                order.append(job)
            for k, v in re.findall(r'\b(prompt|reused|pp_s|ttft_s|queue_s)=([0-9.]+)', line):
                jobs[job][k] = float(v)
    return [jobs[j] for j in order]


def usage(path):
    if path.exists():
        for line in path.read_bytes().splitlines():
            if line.startswith(b'data: ') and b'"usage"' in line:
                u = json.loads(line[6:]).get('usage')
                if u:
                    return dict(prompt=u['prompt_tokens'], reused=u['prompt_tokens_details']['cached_tokens'])
    return {}


def read(tok, folder):
    users = {}
    for path in sorted(folder.glob('*.req.json')):
        x = json.loads(path.read_bytes())
        ids = array('i', render(tok, x, 500000))
        m = x['messages']
        user = [str(a['content']) for a in m if a['role'] == 'user']
        sysmsg = str([a for a in m if a['role'] == 'system'])
        kind = 'agent'
        if not x.get('tools') and 'title' in sysmsg.lower():
            kind = 'title'
        elif 'Your working context is editable' not in sysmsg:
            kind = 'compact' if 'compact' in user[-1].lower() and 'summary' in user[-1].lower() else 'other'
        # Fixture-specific discriminator; not a general session identifier.
        sid = users.setdefault(user[0], len(users)) if kind != 'title' else -1
        notes = next((t for t in user if '[OCM working memory,' in t), '')
        calls = {a['tool_call_id'] for a in m if a['role'] == 'tool'}
        yield ids, sid, kind, notes, calls, usage(path.with_suffix('').with_suffix('.resp'))


def ordered(rows, jobs):
    # Only join on unique prompt lengths in an isolated window; fail closed.
    lengths = [len(r[0]) for r in rows]
    assert len(set(lengths)) == len(rows)
    hits = [j for j in jobs if j['prompt'] in lengths]
    assert sorted(j['prompt'] for j in hits) == sorted(lengths)
    assert jobs[jobs.index(hits[0]):jobs.index(hits[-1])+1] == hits
    assert all('reused' in j and 'pp_s' in j for j in hits)
    for job in hits:
        yield (*rows[lengths.index(job['prompt'])][:-1], job)


def analyze(tok, rows):
    seen, last, cps = [], {}, []
    for i, (ids, sid, kind, notes, calls, job) in enumerate(rows):
        n = len(ids)
        assert job.get('prompt', n) == n
        lcps = [common_prefix(ids, r[0]) for r in seen]
        active = lcps[-1] if seen else 0
        best = max(lcps, default=0)
        old = last.get(sid) if sid >= 0 else None
        own = lcps[old] if old is not None else 0
        other = max((x for x, r in zip(lcps, seen) if sid != r[1] and r[1] >= 0), default=0)
        op = kind
        if old is not None and kind == 'agent':
            prev, _, note, used = seen[old]
            if used - calls:
                op = 'prune'
            elif any((r[3] - used) & calls for r in seen if r[1] == sid):
                op = 'restore'
            elif note != notes:
                op = 'notes'
            elif own == len(prev):
                op = 'append'
            else:
                op = 'edit'
        # Approximate first generated [ARGS] only when the next input echoes
        # that step. No claim of recovery of generated IDs from a JSON body.
        limit = active
        if (seen and active == len(seen[-1][0]) and seen[-1][1] == sid
                and kind == 'agent'):
            try:
                limit = ids.index(tok.special['[ARGS]'], active) + 1
                cps.append(limit)
            except ValueError:
                pass
        cps = [p for p in cps[-6:] if p <= limit]
        start = cps[-1] if cps else 0
        boundaries = range((start // 16384 + 1)*16384, n, 16384)
        cps = (cps + list(boundaries) + ([n] if n > start else []))[-6:]
        actual = int(job['reused']) if 'reused' in job else None
        yield dict(i=i, sid=sid, op=op, n=n, active=active, best=best, own=own,
                   cross=other, back=len(seen[old][0])-own if old is not None else None,
                   K=int(active >= DELTA_MIN_KEEP), estimate=start, actual=actual,
                   pp=job.get('pp_s'), ttft=job.get('ttft_s'), switch=int(bool(seen) and seen[-1][1]!=sid),
                   earlier=int(best > active), branch=int(old is not None and max(
                       (x for x,r in zip(lcps,seen) if r[1]==sid), default=0)>own))
        seen.append((ids, sid, notes, calls))
        last[sid] = i


def summary(rows):
    def dist(a):
        v = sorted(a)
        return [v[ceil(len(v)*p)-1] for p in (.5,.95,1)] if v else []
    def total(k):
        return sum(r[k] for r in rows)
    valid = [r for r in rows if r['actual'] is not None]
    return dict(count=len(rows), ops=dict(Counter(r['op'] for r in rows)),
                **{k:total(k) for k in ('n','K','switch','earlier','branch')},
                **{k:total('n')-total(k) for k in ('best','active','estimate')},
                measured=len(valid), matched=sum(r['actual']==r['estimate'] for r in valid),
                pp_sum=round(sum(r['pp'] or 0 for r in rows), 3), fresh=sum(r['n']-r['actual'] for r in valid),
                **{k+'_dist':dist(r[k] for r in rows if r[k] is not None and
                   (k!='active' or r['i']) and (k!='own' or r['back'] is not None))
                   for k in ('n','active','own','back','pp','ttft')})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('model')
    ap.add_argument('folder', type=Path)
    ap.add_argument('--logs', action='store_true', help='D8 progress from stdin')
    ap.add_argument('--pairs', action='store_true')
    args = ap.parse_args()
    tok = Tekken(args.model)
    data = list(read(tok, args.folder))
    assert data
    if args.logs:
        data = ordered(data, progress(sys.stdin))
    rows = list(analyze(tok, data))
    if args.pairs:
        print(*rows[0])
        for r in rows:
            print(*r.values())
    print(json.dumps(summary(rows)))
    for label, subset in [('switches', [r for r in rows if r['switch']]),
                          ('steady', [r for r in rows if not r['switch'] and r['i']])]:
        if subset:
            print(label, json.dumps(summary(subset)))
    for op in sorted({r['op'] for r in rows}):
        if op not in ('agent','append'):
            print(op, json.dumps(summary([r for r in rows if r['op']==op])))
