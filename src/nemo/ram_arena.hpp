// Optional pinned store and per-GPU copy lanes for RamCache.
// NEMO_RAM_ARENA_MIB unset or 0: neither is created and the cache keeps its
// mmap slabs, four async save jobs and serial restore.
#pragma once
#include <atomic>
#include <exception>
// devmap.hpp maps logical stages onto fewer physical GPUs; upstream is 1:1.
#ifndef NEMO_PHYSICAL
#define NEMO_PHYSICAL(d) (d)
#endif

// One pinned block, faulted in and GPU-mapped once at startup. Fresh anonymous
// pages cost a first touch plus an on-the-fly registration on every save.
// Main thread only. take/release never allocate, so slabs stay noexcept.
struct PinnedArena {
    static constexpr size_t page=size_t(1)<<20;
    char* base=nullptr;
    size_t pages=0,busy=0,fallbacks=0;
    std::vector<uint64_t> map;
    PinnedArena()=default;
    PinnedArena(const PinnedArena&)=delete;
    ~PinnedArena() { if(base) (void)hipHostFree(base); }
    static size_t count(size_t bytes) {return (bytes+page-1)/page;}
    bool init(size_t mib) {
        map.assign((mib+63)/64,0);
        void* p=nullptr;
        if(hipHostMalloc(&p,mib*page,hipHostMallocPortable)!=hipSuccess || !p) return false;
        base=static_cast<char*>(p); pages=mib;
        return true;
    }
    bool test(size_t i) const {return map[i/64]>>(i%64)&1;}
    void mark(size_t first,size_t n,bool on) {
        for(size_t i=first;i<first+n;++i) {
            uint64_t bit=uint64_t(1)<<(i%64);
            if(on) map[i/64]|=bit; else map[i/64]&=~bit;
        }
        if(on) busy+=n; else busy-=n;
    }
    // First fit. nullptr when no contiguous run is left.
    char* take(size_t bytes) {
        const size_t n=count(bytes);
        if(!n || n>pages-busy) return nullptr;
        for(size_t i=0,run=0;i<pages;) {
            if(!run && i%64==0 && map[i/64]==~uint64_t(0)) {i+=64; continue;}
            run=test(i)?0:run+1;
            ++i;
            if(run==n) {mark(i-n,n,true); return base+(i-n)*page;}
        }
        return nullptr;
    }
    void release(char* p,size_t bytes) noexcept {mark(size_t(p-base)/page,count(bytes),false);}
    size_t available() const {return (pages-busy)*page;}
};

// One persistent thread per physical GPU: two copy threads on the same device
// contend. run() dispatches through preallocated slots and does not allocate,
// so it is safe after a restore has started to overwrite device rows.
struct CopyLanes {
    struct Lane {
        std::thread thread;
        std::mutex lock;
        std::condition_variable changed;
        void (*call)(void*,int)=nullptr;
        void* job=nullptr;
        std::exception_ptr failure;
        bool stop=false;
    };
    std::array<Lane,4> lanes;
    std::array<int,4> owner{}; // logical stage -> lane
    int count=0;
    CopyLanes()=default;
    CopyLanes(const CopyLanes&)=delete;
    ~CopyLanes() {
        for(auto& l:lanes) if(l.thread.joinable()) {
            { std::lock_guard<std::mutex> g(l.lock); l.stop=true; }
            l.changed.notify_all();
            l.thread.join();
        }
    }
    void start() {
        std::array<int,4> device{};
        for(int d=0;d<4;++d) {
            int i=0;
            while(i<count && device[i]!=NEMO_PHYSICAL(d)) ++i;
            if(i==count) device[count++]=NEMO_PHYSICAL(d);
            owner[d]=i;
        }
        for(int i=0;i<count;++i) lanes[i].thread=std::thread([this,i]{loop(lanes[i],i);});
    }
    static void loop(Lane& l,int i) {
        std::unique_lock<std::mutex> g(l.lock);
        for(;;) {
            l.changed.wait(g,[&]{return l.stop || l.call;});
            if(l.stop) return;
            auto call=l.call; auto job=l.job;
            g.unlock();
            std::exception_ptr failure;
            try { call(job,i); } catch(...) { failure=std::current_exception(); }
            g.lock();
            l.failure=failure; l.call=nullptr;
            l.changed.notify_all();
        }
    }
    // Every lane finishes before the first failure is rethrown: no copy may
    // still be using a slab or device row when the caller unwinds.
    template<class F> void run(F& f) {
        for(int i=0;i<count;++i) {
            auto& l=lanes[i];
            { std::lock_guard<std::mutex> g(l.lock);
              l.job=&f; l.call=[](void* job,int lane){(*static_cast<F*>(job))(lane);}; }
            l.changed.notify_all();
        }
        std::exception_ptr failure;
        for(int i=0;i<count;++i) {
            auto& l=lanes[i];
            std::unique_lock<std::mutex> g(l.lock);
            l.changed.wait(g,[&]{return !l.call;});
            if(l.failure && !failure) failure=l.failure;
            l.failure=nullptr;
        }
        if(failure) std::rethrow_exception(failure);
    }
};
