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
#define HIP_OK(x) ((void)0)
#include "../src/nemo/ram_cache.hpp"
static int id_hashes;
static RamCache::Hash real_hash;
static uint64_t count_hash(const void* ptr,size_t n) {
    if(n==32768) ++id_hashes;
    return real_hash(ptr,n);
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
}
