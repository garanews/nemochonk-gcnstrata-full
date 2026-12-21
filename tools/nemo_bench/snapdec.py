"""Lab-only D5 variant, invoked by snapab.sh. No production adapter changes.

Use cold for qualification. cache fills misses from the running ELF; warm
requires hits. prefix opts into a separate lineage for the extended capture:
even equal D/J does not prove equal rewind checkpoint positions. verify compares
cold and restored continuations in one engine. Do not compare verify wall to cache.

ABI 1 requires D8 pipe3 text. NEMO_SNAP_MODEL is a SHA256 receipt for the
immutable GGUF (including tokenizer); the launcher checks its stat receipt.
Default arithmetic fingerprint binds source AND build. Only supply a common
NEMO_SNAP_ARITH after reviewing a non-arithmetic diff or proving own cold D/J,
logits, acceptance and rewind equivalence at relevant lengths. Bump STATE_ABI
for a change in serialized layout or interpretation. Never reuse across a new
arithmetic target. Trusted single writer; XXH3 is corruption detection, not MAC.
"""
import sys,os,time,json,random
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from serve.nemo.chat import render,Output
import subprocess as _sp
_P=_sp.Popen
def _popen(*a,**k):
  if os.getenv('DEC_STDERR') and k.get('stderr') is _sp.DEVNULL: k['stderr']=open(os.environ['DEC_STDERR'],'ab')
  return _P(*a,**k)
_sp.Popen=_popen
from serve.nemo.engine import Engine
from serve.nemo.tekken import Tekken
model,binary,tag=sys.argv[1:4]
sizes=[x if x.startswith('cap:') else int(x) for x in (sys.argv[4] if len(sys.argv)>4 else '0,8192').split(',')]
N=int(sys.argv[5]) if len(sys.argv)>5 else 512
greedy=os.getenv('GREEDY')=='1'
api=os.getenv('APIMODE')=='1'
tok=Tekken(model); clock=time.perf_counter
def template(u): return render(tok,{'reasoning_effort':'high','messages':[{'role':'user','content':u}]},350000)
book=list(tok.encode((Path.home()/'strata-rd/inputs/corpus/book.txt').read_text()[:200000 if not any(isinstance(n,int) and n>40000 for n in sizes) else None]))
from array import array
from hashlib import sha256
if not __debug__: raise RuntimeError('verification requires assertions')
mode=sys.argv[6]
assert mode in ('cold','cache','verify','prefix','warm')
ctx=int(os.getenv('SNAP_CTX','350000'))
root=Path(os.environ['NEMO_SNAP_DIR'])
if root.is_symlink() or root.stat().st_uid!=os.getuid() or root.stat().st_mode & 0o077: raise RuntimeError('private directory required')
elf=sha256(Path(binary).read_bytes()).hexdigest()
source=sha256(elf.encode())
for file in sorted(Path('src/nemo').glob('*')):
    if file.is_file(): source.update(file.name.encode()+sha256(file.read_bytes()).digest())
# Unknown candidate defaults to an independent namespace. Explicitly certify
# cross-source reuse only after checking the candidate's own cold computation.
arith=os.environ.setdefault('NEMO_SNAP_ARITH',source.hexdigest())
namespace=json.dumps([ctx,arith,os.environ['NEMO_SNAP_MODEL'],sorted((k,v) for k,v in os.environ.items() if k.startswith('NEMO_') and not k.startswith('NEMO_SNAP_'))]).encode()
def progress(unit):
    with open(os.environ['STRATA_PROGRESS'],'a') as f: print(tag,unit,file=f)
def command(text): return e._round_trip((text+'\n').encode(),300).strip()
def state():
    result=[command('D'),command('J')]
    assert all(len(x)==64 for x in result)
    progress("D/J")
    return result
def identify(seq,kind):
    digest=sha256(array('i',seq)).hexdigest()
    return sha256(namespace+kind.encode()+digest.encode()).hexdigest(),digest
def transfer(seq,save=False,kind='prompt'):
    if mode=='prefix' and len(seq)==137886:kind='suffix-lineage'
    key,digest=identify(seq,kind); file=root/key
    if save:
        for tmp in root.glob('.publish-[0-9]*'):tmp.unlink()
        reserve=80<<30
        need=(320<<20)+len(seq)*8000
        stat=os.statvfs(root)
        free=stat.f_bavail*stat.f_frsize
        files=sorted((f for f in root.iterdir() if len(f.name)==64 and not f.is_symlink()),key=lambda f:f.stat().st_mtime)
        used=sum(f.stat().st_size for f in files)
        while True:
            available=int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])*1024
            if used+need <= int(os.getenv('SNAP_GIB','9'))<<30 and available>=reserve+need and free>=(40<<30)+need: break
            if not files:return False
            victim=files.pop(0);used-=victim.stat().st_size;victim.unlink()
            stat=os.statvfs(root);free=stat.f_bavail*stat.f_frsize
    reply=command(f'{"SW" if save else "SL"} {key} {digest}')
    if reply.startswith(('MISS ','ERR ')):return False
    if reply!=f'OK {len(seq)}': raise RuntimeError(reply)
    if not save:
        e._mirror=array('i',seq); e.position=len(seq)
        e.drafts_offered=e.drafts_accepted=0;e._stats_reply=True
        os.utime(file,None)
    return True
def reset():
    if command('R')!='OK':raise RuntimeError('reset')
    e._mirror=None;e.position=0
def verify(ids):
    def run(start,steps):
        trace=[]
        for i in range(start,start+steps):
            a,o=e.drafts_accepted,e.drafts_offered
            x=e.sample(.6,.95,32,1234+i,.02)
            trace.append((x,e.drafts_accepted-a,e.drafts_offered-o))
        return trace,state()
    before=state(); assert transfer(ids,True)
    progress('saved')
    a=run(0,16); seq=list(e._mirror); assert transfer(seq,True,'decode')
    b=run(16,32)
    reset();e.prefill([1,1000,1001],lambda:None)
    assert transfer(ids) and state()==before and run(0,16)==a and run(16,32)==b
    assert transfer(seq,kind='decode') and state()==a[1] and run(16,32)==b
    def rewind():
        reused=e.prefill(ids+[999,1000],lambda:None)
        assert reused==len(ids)
        return state()
    cont=rewind();assert transfer(seq,kind='decode') and rewind()==cont
    file=root/identify(seq,'decode')[0]
    for pos in (-1,0):
        with file.open('r+b') as f:
            f.seek(pos,2 if pos else 0); byte=f.read(1); f.seek(-1,1);f.write(bytes([byte[0]^1]))
        assert not transfer(seq,kind='decode') and state()==cont
    with file.open('r+b') as f:f.truncate(128)
    assert not transfer(seq,kind='decode') and state()==cont
    file.unlink();assert not transfer(seq,kind='decode')
    assert transfer(ids)
    print(json.dumps(dict(n=len(ids),pre=before,mid=a[1],post=b[1],continuation=cont,trace=sha256(str([a,b]).encode()).hexdigest(),verified=True)),flush=True)
    progress('verified')
e=Engine(binary,model,ctx);progress('loaded')

try:
  for n in sizes:
    if isinstance(n,str):
      from serve.nemo.chat import render as _render
      ids=_render(tok,json.load(open(os.getenv('STRATA_CAPTURES',str(Path.home()/'strata-rd/inputs/captures/opencode-20261219'))+'/'+(n[4:] if '/' in n[4:] else 'run1/'+n[4:])+'.req.json')),350000)
    elif n>2:
      p=template('Read this excerpt from War and Peace:\n\n'); end=[*tok.encode('\n\nWrite an analytical essay of 800 words on the characterisation and themes in this excerpt.'),p[-1]]
      ids=p[:-1]+book[:n-len(p)+1-len(end)]+end
    elif n==1: ids=template('Объясни на русском языке, как устроен LRU-кэш: приведи реализацию на Python с подробными комментариями на русском, напиши тесты и разбери сложность операций. Отвечай только по-русски.')
    elif n==2: ids=template('请用中文详细解释LRU缓存的工作原理，给出带中文注释的Python实现，编写单元测试，并分析各操作的时间复杂度。请只用中文回答。')
    else: ids=template('In Python, implement an ordered LRU cache with capacity, get, put and eviction. Include unit tests and explain time complexity.')
    if isinstance(n,int) and n>2 and n!=len(ids):raise RuntimeError('short book')
    reset(); t=clock(); origin='cold'; saved=0; reused=0; pp=None
    if mode in ('warm','cache','prefix') and transfer(ids):origin='restored'
    else:
        if mode=='warm': raise RuntimeError('required hit')
        if mode=='prefix' and len(ids)==137886 and transfer(ids[:90287]):origin='suffix'
        start=clock();reused=e.prefill(ids,lambda:None,lambda n:progress(n));pp=clock()-start
        if mode=='verify':
            verify(ids)
            origin='verified-restore'
        if mode in ('cache','prefix'):
            start=clock();ok=transfer(ids,True);saved=clock()-start if ok else None
    ready=clock()-t;progress('ready')
    if mode=='prefix' and origin=='suffix' and reused!=90287:raise RuntimeError('prefix mismatch')
    pre=state() if os.getenv('SNAP_DIGEST') else None
    if os.getenv('SNAP_EXACT') and len(ids)==137886:
        assert pre
        reset();e.prefill(ids,lambda:None,lambda n:progress(n))
        equal=pre==state()
        print(json.dumps(dict(prefix_equals_cold=equal)),flush=True)
        origin='cold-after-prefix-check';pp=None
        if not equal:raise RuntimeError('prefix D/J differs; discard suffix lineage')
    rng=random.Random(1234); seed=rng.getrandbits(63)
    a0=e.drafts_accepted; o0=e.drafts_offered; lat=[]; hit=[]; out=[]
    t0=clock(); m0=time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    for i in range(N):
      cur,seed=seed,rng.getrandbits(63); acc=e.drafts_accepted; off=e.drafts_offered
      t=clock(); x=e.sample(0,1,0,cur,0) if greedy else (e.sample(1.0,1.0,0,cur,0) if api else e.sample(.6,.95,32,cur,.02)); lat.append(clock()-t)
      out.append(x); hit.append((e.drafts_accepted-acc, e.drafts_offered-off))
    dt=clock()-t0; m1=time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    import statistics as st
    H=[l for l,h in zip(lat,hit) if h==(1,1)]; M=[l for l,h in zip(lat,hit) if h==(0,1)]; U=[l for l,h in zip(lat,hit) if h[1]==0]
    f=lambda v: round(1000*st.mean(v),3) if v else None
    print(json.dumps(dict(tag=tag,n=len(ids),pre=pre,ctx=ctx,prompt=str(n),seed=1234,sampling='greedy' if greedy else 'api' if api else 'b3',model_sha=os.environ['NEMO_SNAP_MODEL'],harness=sha256(Path(__file__).read_bytes()).hexdigest(),pp=round(len(ids)/pp,1) if pp and origin=='cold' and mode!='verify' else None,mode=mode,origin=origin,reused=reused,save_s=saved,ready_s=ready,compute_s=pp,elf=elf,arith=arith,ids=identify(ids,'prompt')[1],sequence=sha256(str([out,hit]).encode()).hexdigest(),tokens=N,tps=round(N/dt,2),ms=round(1000*dt/N,3),
      hit_ms=f(H),miss_ms=f(M),nodraft_ms=f(U),nh=len(H),nm=len(M),nu=len(U),
      hit_p50=round(1000*st.median(H),3) if H else None,acc=round((e.drafts_accepted-a0)/max(1,e.drafts_offered-o0),3),
      digest=hash(tuple(out))&0xffffffff,mono=[m0,m1])),flush=True)
    progress('decoded')
finally: e.close()
