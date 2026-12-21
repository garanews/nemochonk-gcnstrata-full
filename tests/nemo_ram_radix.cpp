#include <algorithm>
#include <cassert>
#include <chrono>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "../src/nemo/ram_radix.hpp"
struct Branch {
    struct Point { int pos; };
    int n;
    std::string space;
    std::vector<int> ids;
    std::vector<Point> points;
    const int* tokens() const { return ids.data(); }
};
int main() {
    std::mt19937 rng(123);
    RamRadix<Branch> trie;
    std::vector<std::shared_ptr<Branch>> entries;
    for(int count:{8,64,512,1024}) {
        while(int(entries.size())<count) {
            auto e=std::make_shared<Branch>();
            e->space=std::to_string(rng()%3);
            e->n=4100+rng()%300;
            e->ids.resize(e->n);
            for(int i=4096;i<e->n;++i) e->ids[i]=rng()%8;
            e->points={{1024},{4096},{e->n}};
            entries.push_back(e); trie.insert(e);
        }
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<20000;++i) {
            auto& e=entries[rng()%count];
            auto match=trie.find(e->space,e->ids);
            assert(match.common==e->n && match.donor->points[match.index].pos==e->n);
        }
        std::cout<<count<<" sessions ns/lookup "<<std::chrono::duration<double,std::nano>(std::chrono::steady_clock::now()-start).count()/20000<<'\n';
    }
    while(!entries.empty()) {
        int i=rng()%entries.size(); auto query=entries[i]->ids; auto space=entries[i]->space;
        trie.erase(entries[i]); entries.erase(entries.begin()+i);
        auto m=trie.find(space,query);
        int lcp=0,best=0;
        for(auto& e:entries) if(e->space==space) {
            int k=std::mismatch(query.begin(),query.end(),e->ids.begin(),e->ids.end()).first-query.begin();
            lcp=std::max(lcp,k);
            for(auto p:e->points) if(p.pos<=k) best=std::max(best,p.pos);
        }
        assert(lcp==m.common && best==(m.donor?m.donor->points[m.index].pos:0));
    }
    assert(trie.roots.empty());
}
