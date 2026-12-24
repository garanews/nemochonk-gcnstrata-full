// Host-only Session double: exercise the production planner and slab lifecycle.
#include <bits/stdc++.h>
#include <sys/mman.h>
#include <dlfcn.h>
#include <poll.h>
#include "../src/nemo/command_input.hpp"
static thread_local int fail_at=-1;
void* operator new(size_t n) {
    if(fail_at>=0 && fail_at--==0) throw std::bad_alloc();
    if(auto p=std::malloc(n)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p,size_t) noexcept { std::free(p); }

using Tokens=std::vector<int>;
// Only HIP calls are doubled. Exercise the real allocator, including its
// recycling, prewarm, and exhaustion paths.
constexpr int hipSuccess=0,hipHostMallocPortable=1;
static int pinned_calls=0;
static bool exhaust=false;
int hipHostMalloc(void** p,size_t n,int) {
    ++pinned_calls;
    if(exhaust) return 1;
    *p=std::malloc(n); return !*p;
}
void hipHostFree(void* p){std::free(p);}
#include "../src/nemo/pinned_alloc.hpp"
using State=std::vector<float,PinnedAlloc<float>>;
namespace snapshot {
using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
}
constexpr int width=1,vocab=2;
struct Span {float* ptr; size_t count;};
struct Layer {std::vector<Span> caches;};
struct Block {Layer l;};
struct Stage {std::vector<Block*> blocks; struct {Tokens rows;} visual;};
struct Draft {Layer layer; int hits=0; void reset_policy(){};};
struct DraftHead {static constexpr int window=64; int foreign;void note(const int*,int){}};
struct Checkpoint {int pos; State state; std::vector<float> scores,hidden;};
struct Session {
    bool pipe3=true,observed=false;
    Stage st; Stage* stages[4]={&st,&st,&st,&st};
    Draft d,*draft=&d; DraftHead h,*draft_head=&h;
    struct Split {bool ranked=false;} sp,*split=&sp;
    Tokens tokens; std::deque<Checkpoint> snapshots;
    size_t words=1;
    template<class F> void history(F f){f(Span{nullptr,words});}
    void discard(){}
    void save(bool){if(snapshots.empty() || snapshots.back().pos!=int(tokens.size()))
        snapshots.push_back({int(tokens.size()),State(words, tokens.front()),{0,0},{0}});}
    void rewind(int n){tokens.resize(n);}
    int begin_prompt(const Tokens& ids){return ids==tokens?tokens.size():0;}
};
// Copies are real memcpy: a restore must bring the parked rows back.
constexpr int hipMemcpyHostToDevice=1,hipMemcpyDeviceToHost=2;

static std::atomic<int> copies{0},wrong_lane{0};
static std::atomic<int> copy_fault{-1};
static std::mutex lane_lock;
static std::map<int,std::set<std::thread::id>> lane_threads; // physical GPU -> threads
static bool track=false;
int hipSetDevice(int d) {

    if(track) { std::lock_guard<std::mutex> g(lane_lock); lane_threads[d/2].insert(std::this_thread::get_id()); }
    return hipSuccess;
}
int hipMemcpy(void* dst,const void* src,size_t n,int) {
    if(fail_at>=0) ++wrong_lane; // allocation faults belong to the main thread
    if(copy_fault>=0 && copy_fault--==0) return 1;
    std::memcpy(dst,src,n); ++copies; return hipSuccess;
}
#define HIP_OK(x) do { if((x)!=hipSuccess) throw std::runtime_error("hip"); } while(0)
#define NEMO_PHYSICAL(d) ((d)/2)
#include "../src/nemo/ram_cache.hpp"
static int id_hashes;
static RamCache::Hash real_hash;
static uint64_t count_hash(const void* ptr,size_t n) {
    if(n==32768) ++id_hashes;
    return real_hash(ptr,n);
}
// Four stages with their own rows, as on real devices.
struct Rig {
    Session s;
    std::array<Stage,4> stages;
    std::array<Block,4> blocks;
    std::array<std::vector<float>,4> rows;
    std::vector<float> draft;
    explicit Rig(size_t words=1000):draft(40000) {
        s.words=words;
        for(int d=0;d<4;++d) {
            rows[d].resize(40000*(d+1));
            blocks[d].l.caches.push_back({rows[d].data(),size_t(d+1)});
            stages[d].blocks.push_back(&blocks[d]); s.stages[d]=&stages[d];
        }
        s.d.layer.caches.push_back({draft.data(),1});
    }
    static float value(int seed,int d,size_t i) {return float((i*31+d*7+seed*1009)%65521);}
    void load(int seed,int n) { // as if a prompt of n tokens had been computed
        s.tokens.assign(n,seed); s.snapshots.clear();
        for(int d=0;d<4;++d) for(size_t i=0;i<size_t(n)*(d+1);++i) rows[d][i]=value(seed,d,i);
        for(int i=0;i<n;++i) draft[i]=value(seed,9,i);
        s.save(false);
    }
    bool holds(int seed,int n) const {
        for(int d=0;d<4;++d) for(size_t i=0;i<size_t(n)*(d+1);++i) if(rows[d][i]!=value(seed,d,i)) return false;
        for(int i=0;i<n-1;++i) if(draft[i]!=value(seed,9,i)) return false;
        return s.tokens==Tokens(n,seed);
    }
};
static size_t (*const roomy)()=[](){return 400*RamCache::GiB;};

static void arena_allocator() {
    PinnedArena a; exhaust=false; assert(a.init(130) && a.pages==130);
    constexpr size_t MiB=1<<20;
    fail_at=0; // neither take nor release may allocate
    char* x=a.take(3*MiB); char* y=a.take(1); char* z=a.take(5*MiB+1);
    assert(x==a.base && y==x+3*MiB && z==y+MiB && a.busy==10);
    a.release(y,1); assert(a.take(2*MiB)==z+6*MiB);  // a one-page hole is too small
    assert(a.take(MiB)==y);                          // and is reused when it fits
    a.release(x,3*MiB); assert(a.take(3*MiB)==x);
    assert(!a.take(0) && !a.take(119*MiB) && a.busy==12);
    char* rest=a.take(118*MiB); assert(rest && a.busy==130 && !a.take(1));
    a.release(rest,118*MiB); a.release(z,5*MiB+1);
    assert(!a.take(119*MiB) && a.take(118*MiB)==rest); // free pages, no contiguous run
    assert(a.take(6*MiB)==z && a.busy==130);
    fail_at=-1;
    // Random churn against a byte owner map.
    PinnedArena b; assert(b.init(200)); std::mt19937 rng(7);
    std::vector<int> own(200,-1); std::map<int,std::pair<char*,size_t>> live;
    for(int i=0;i<20000;++i) {
        if(live.empty() || rng()%2) {
            size_t n=1+rng()%(20*MiB); char* p=b.take(n);
            if(!p) continue;
            size_t at=(p-b.base)/MiB; assert((p-b.base)%MiB==0 && at+PinnedArena::count(n)<=200);
            for(size_t k=0;k<PinnedArena::count(n);++k) {assert(own[at+k]<0); own[at+k]=i;}
            live[i]={p,n};
        } else {
            auto it=live.begin(); std::advance(it,rng()%live.size());
            size_t at=(it->second.first-b.base)/MiB;
            for(size_t k=0;k<PinnedArena::count(it->second.second);++k) {assert(own[at+k]==it->first); own[at+k]=-1;}
            b.release(it->second.first,it->second.second); live.erase(it);
        }
        assert(b.busy==size_t(std::count_if(own.begin(),own.end(),[](int o){return o>=0;})));
    }
}
// Same A->B->A walk for every storage mode: rows, tokens and accounting agree.
static size_t walk(const char* mib,size_t expect_pages,bool expect_fallback) {
    if(mib) setenv("NEMO_RAM_ARENA_MIB",mib,1); else unsetenv("NEMO_RAM_ARENA_MIB");
    Rig g; RamCache c(g.s); c.memory_probe=roomy;
    assert(c.arena.pages==expect_pages && c.lanes.count==(expect_pages?2:0));
    g.load(1,30000);
    assert(c.begin(Tokens(20000,2))==0); g.load(2,20000);
    Tokens a(30000,1),b(20000,2);
    size_t used=0;
    for(int i=0;i<4;++i) {
        assert(c.begin(a)==30000 && c.source==2 && g.holds(1,30000));
        assert(c.begin(b)==20000 && c.source==2 && g.holds(2,20000));
        if(!i) used=c.used; else assert(c.used==used);
    }
    assert(!c.alloc_failures && c.entries.size()==2 && bool(c.arena.fallbacks)==expect_fallback);
    c.clear(); assert(!c.used && !c.arena.busy);
    // Released pages serve the next save.
    auto before=c.arena.fallbacks; g.load(3,2000); c.park({});
    if(expect_pages) assert(c.arena.busy && c.arena.fallbacks==before);
    return used;
}
static void arena_cache() {
    wrong_lane=0; // the serial restore above copies on the main thread by design
    setenv("NEMO_RAM_MIB","512",1);
    size_t plain=walk(nullptr,0,false);
    assert(walk("0",0,false)==plain);      // explicit 0 is today's behaviour
    assert(walk("256",256,false)==plain);  // everything pinned, same budget use
    assert(walk("3",3,true)==plain);       // full arena: the rest is mapped
    // No pinned memory at startup: warn, then serve from private mappings.
    // (The checkpoint pool is prewarmed first and needs its own blocks.)
    setenv("NEMO_RAM_ARENA_MIB","64",1);
    { Rig g; RamCache c(g.s); exhaust=true; PinnedArena none; assert(!none.init(8) && !none.base && !none.take(1)); exhaust=false; }
    for(const char* bad:{"-1","513"}) {
        setenv("NEMO_RAM_ARENA_MIB",bad,1); Rig g; bool rejected=false;
        try { RamCache c(g.s); } catch(const std::runtime_error&) {rejected=true;}
        assert(rejected);
    }
    setenv("NEMO_RAM_ARENA_MIB","256",1);
    {   // One thread per physical GPU, never the caller's.
        Rig g; RamCache c(g.s); c.memory_probe=roomy; lane_threads.clear(); track=true;
        for(int i=0;i<6;++i) {g.load(10+i,9000); c.park({});}
        assert(c.begin(Tokens(9000,10))==9000 && g.holds(10,9000)); track=false;
        assert(lane_threads.size()==2 && lane_threads[0].size()==1 && lane_threads[1].size()==1);
        assert(lane_threads[0]!=lane_threads[1] && !lane_threads[0].count(std::this_thread::get_id())
               && !lane_threads[1].count(std::this_thread::get_id()));
    }
    {   // Admission: pinned pages are not charged to MemAvailable a second time.
        Rig g; RamCache c(g.s); c.memory_probe=[](){return 12*RamCache::GiB+4096;}; c.paused=false;
        g.load(1,9000); c.park({}); assert(c.used && !c.arena.fallbacks && !c.alloc_failures);
    }
    setenv("NEMO_RAM_ARENA_MIB","1",1);
    {   // The mapped remainder still respects the headroom.
        Rig g; RamCache c(g.s); c.memory_probe=[](){return 12*RamCache::GiB+4096;};
        g.load(1,9000); c.park({}); assert(!c.used && !c.arena.busy && c.entries.empty());
        c.memory_probe=roomy; c.park({}); assert(c.used && c.arena.fallbacks);
    }
    for(const char* size:{"256","2"}) {
        // Every allocation failure while saving leaves the old entry usable,
        // leaks no page and is retried cleanly.
        setenv("NEMO_RAM_ARENA_MIB",size,1);
        Rig g; RamCache c(g.s); c.memory_probe=roomy;
        g.load(1,9000); c.park({}); auto used=c.used; auto busy=c.arena.busy; int failures=0;
        c.limit=used; // force the replacement path as well
        g.load(2,9000); c.entries.front()->uses=0;
        for(int i=0;i<400;++i) {
            auto count=c.alloc_failures; fail_at=i; c.park({}); fail_at=-1;
            if(c.alloc_failures==count) break;
            ++failures; assert(c.used==used && c.arena.busy==busy && c.lookup(Tokens(9000,1)).donor);
        }
        assert(failures>15 && c.lookup(Tokens(9000,2)).donor && c.evicted==1 && c.used==used);
        // Restore: any failure is a miss before the rows change, never after.
        const Tokens want(9000,2);
        for(int i=0;i<40;++i) {
            g.load(3,100); g.s.tokens.clear(); g.s.snapshots.clear(); std::fill(g.rows[3].begin(),g.rows[3].end(),-1.f);
            int calls=copies; fail_at=i; int reused=c.begin(want); fail_at=-1;
            assert((!reused && copies==calls) || (reused==9000 && g.holds(2,9000)));
        }
    }
    setenv("NEMO_RAM_ARENA_MIB","256",1);
    for(bool load:{false,true}) for(int at:{0,3,11}) {
        // A failed copy is fatal for the engine, and only after both lanes stop.
        Rig g; RamCache c(g.s); c.memory_probe=roomy; g.load(1,9000);
        if(load) {c.park({}); g.load(2,50);}
        copy_fault=at; bool failed=false;
        try { if(load) c.begin(Tokens(9000,1)); else c.park({}); } catch(const std::runtime_error&) {failed=true;}
        copy_fault=-1; assert(failed);
        c.clear(); g.load(4,9000); c.park({}); assert(c.lookup(Tokens(9000,4)).donor); // lanes still serve
    }
    for(int which:{0,1}) {
        Rig g; RamCache c(g.s); c.memory_probe=roomy; g.load(1,9000); c.park({}); g.load(2,50);
        auto& b=*c.entries.front(); (which?b.points.front().data:b.rows[1]->data)->p[5]^=1;
        bool failed=false; try { c.begin(Tokens(9000,1)); } catch(const std::runtime_error&) {failed=true;}
        assert(failed);
    }
    assert(!wrong_lane);
    unsetenv("NEMO_RAM_ARENA_MIB");
}
int main(){
    int fds[2]; assert(!pipe(fds));
    CommandInput input(fds[0]); std::string cmd;
    auto idle=[](){assert(false);};
    const char cmds[]="V 1\nA\0\nB C\nX\n";
    assert(write(fds[1],cmds,sizeof(cmds)-1)==sizeof(cmds)-1);
    assert(input.line(cmd,idle,10) && cmd=="V 1");
    char payload[4]; assert(input.read(payload,4) && !memcmp(payload,"A\0\nB",4));
    assert(input.line(cmd,idle,10) && cmd==" C");
    assert(input.line(cmd,idle,10) && cmd=="X");
    close(fds[0]); close(fds[1]);
    setenv("NEMO_RAM_MIB","65",1);
    Session s; float data[20000]={}; Block block; block.l.caches.push_back({data,1}); s.st.blocks.push_back(&block); RamCache c(s); c.memory_probe=[](){return 40*RamCache::GiB;};
    assert(pinned_calls==8);
    {
        std::array<State,8> live;
        exhaust=true;
        for(auto& slot:live) slot.resize(1);
        assert(pinned_calls==8);
        fail_at=0;
    }
    assert(fail_at==0); // destruction did not allocate
    PromptAnchors anchors;
    for(int i=1;i<=8;++i) anchors.push_back(i);
    assert(fail_at==0 && anchors.end()-anchors.begin()==5);
    fail_at=-1;
    s.tokens.assign(8192,1000); c.park({});
    // Six active CPs, one prepared donor, one transient tip at once.
    Tokens target=s.tokens; s.tokens.clear();
    for(int i=0;i<6;++i) {s.tokens.push_back(2);s.save(false);}
    s.tokens.push_back(3);
    assert(c.begin(target)==8192 && pinned_calls==8 && !c.alloc_failures);
    s.snapshots.clear(); s.tokens.clear();
    {
        std::array<State,8> live;
        for(auto& slot:live) slot.resize(1);
        assert(c.begin(target)==0 && c.alloc_failures==1);
        s.tokens.assign(100,77); c.park({}); assert(c.alloc_failures==2);
    }
    exhaust=false; s.tokens.clear();
    // Restore staging allocation failures are misses. No async allocation
    // (including shared state #5) may escape or occur after installation.
    for(int i=0;i<15;++i) {
        s.snapshots.clear(); s.tokens.clear();
        fail_at=i; int reused=c.begin(target); fail_at=-1;
        assert((!reused && s.tokens.empty()) || (reused==8192 && s.tokens==target));
    }
    c.clear(); s.snapshots.clear(); s.tokens=target; c.park({});
    real_hash=c.hash; c.hash=count_hash;
    fail_at=0; assert(c.lookup(s.tokens).donor && id_hashes==1); fail_at=-1; c.hash=real_hash;
    // Force a replacement. Every failed planning/mapping/index allocation
    // must leave the previous checkpoint and index usable.
    Tokens old=s.tokens; auto old_used=c.used; c.limit=old_used;
    s.tokens.assign(8192,2000);
    int failures=0;
    for(int i=0;i<150;++i) {
        auto count=c.alloc_failures; fail_at=i; c.park({}); fail_at=-1;
        if(c.alloc_failures==count) break;
        ++failures; assert(c.lookup(old).donor && c.used==old_used && c.entries.size()==1);
    }
    assert(failures>15 && c.lookup(s.tokens).donor); c.limit=65<<20; c.clear();
    s.tokens.assign(8192,1000); s.save(false); s.tokens.push_back(1);
    Tokens extend(8192,1000); extend.push_back(2);
    c.completed=8192;
    assert(c.begin(extend)==8192 && !c.used && !c.save_ms);
    s.snapshots.clear(); c.park({}); auto tip=c.entries.front(); c.park({});
    assert(c.entries.front()==tip); tip.reset(); c.clear();
    Tokens a(17000,10),b=a; std::fill(b.begin()+16384,b.end(),11);
    s.tokens.assign(a.begin(),a.begin()+16384); s.save(false);
    s.tokens=a; s.save(false); c.completed=17000;
    assert(c.begin(b)==16384 && c.entries.size()==1);
    s.snapshots.pop_back(); s.tokens=b; s.save(false); c.completed=17000;
    assert(c.begin(a)==17000 && s.tokens==a && c.entries.size()==2);
    assert(c.begin(b)==17000 && s.tokens==b);
    s.snapshots.clear(); c.clear(); c.completed=0;
    for(int fault=0;fault<4;++fault){
        c.clear(); s.tokens.assign(8192,1000); c.park({}); s.tokens.clear();
        auto& b=*c.entries.front(); Tokens ids(8192,1000);
        if(fault==0) reinterpret_cast<int*>(b.ids->p)[7]=ids[7]=1001;
        if(fault==1) b.n=9000;
        if(fault==2) b.points.front().pos--;
        if(fault==3) b.space="bad";
        assert(c.begin(ids)==0 && c.entries.empty());
    }

    for(bool corrupt_row:{true,false}) {
        c.clear(); s.tokens.assign(8192,1000); c.park({}); s.tokens.clear();
        auto& b=*c.entries.front();
        (corrupt_row?b.rows.back()->data:b.points.front().data)->p[0]^=1;
        bool failed=false;
        try { c.begin(Tokens(8192,1000)); } catch(const std::runtime_error&) {failed=true;}
        assert(failed && s.tokens.empty());
    }
    c.clear();
    s.tokens.assign(8192,1000);
    c.memory_probe=[](){return size_t(6000000)*1024;}; c.park({}); assert(!c.used);
    c.memory_probe=[](){return 14*RamCache::GiB;}; c.park({}); assert(!c.used);
    c.memory_probe=[](){return 20*RamCache::GiB;}; c.park({}); assert(c.used);
    c.entries.front()->touched-=std::chrono::hours(3);
    c.begin(s.tokens); assert(!c.used && c.expired==1);
    c.memory_probe=[](){return 12*RamCache::GiB+4096;}; c.park({}); assert(!c.used);
    c.memory_probe=[](){return 40*RamCache::GiB;};
    for(int n=100;n<125;++n) {s.tokens.assign(n,1000); c.park({});}
    assert(c.entries.size()==1 && c.entries.front()->points.size()==8); c.clear();
    s.words=c.words=(32<<18)-3;
    s.tokens.assign(8192,1000); s.snapshots.push_back({4096,State(s.words),{0,0},{0}});
    c.park({}); size_t retained=c.used; assert(retained>64*1024*1024);
    s.tokens.push_back(1); c.park({}); assert(c.used==retained && c.entries.size()==1);
    s.snapshots.clear(); s.tokens.assign(100,33); c.park({}); assert(c.used==retained);
    c.clear(); s.tokens.assign(500,11); s.st.visual.rows={1};
    c.transition_ms=12; assert(c.begin(s.tokens)==500 && c.source==1 && c.lcp==500 && c.save_ms==12);
    s.st.visual.rows.clear(); c.transition(); assert(c.transition_ms>0);
    c.entries.front()->touched-=std::chrono::hours(3); c.maintain(); assert(!c.used);
    c.memory_probe=[](){return 6*RamCache::GiB;}; s.tokens.assign(100,1); c.transition(); assert(!c.used);
    // A pressure event can drop the index after planning. Only the borrowed
    // donor survives until its last user releases it; a new cache starts cold.
    c.memory_probe=[](){return 40*RamCache::GiB;};
    s.tokens.assign(500,12); c.park({});
    auto held=c.entries.front();
    c.memory_probe=[](){return 6*RamCache::GiB;}; c.maintain();
    assert(c.entries.empty() && c.used && c.valid(*held));
    held.reset(); assert(!c.used);
    s.tokens.clear(); s.words=1;
    { RamCache restart(s); assert(restart.begin(Tokens(500,12))==0); }
    s.pipe3=false; bool rejected=false;
    try {RamCache unsupported(s);} catch(const std::runtime_error&) {rejected=true;}
    assert(rejected);
    arena_allocator();
    arena_cache();
    std::puts("nemo_ram_cache ok");
}
