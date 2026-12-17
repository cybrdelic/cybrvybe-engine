#pragma once
#include <array>
#include <vector>
#include <cstdint>
#include <glm/glm.hpp>

namespace aether::fracture {
constexpr unsigned count=32;
struct Piece {
    std::vector<glm::vec2> rim;
    glm::vec2 center{};
};
// Partition one normalized pane. The 1:2 metric represents the aspect of
// the sliders. Bisector clipping keeps adjoining fracture edges coincident.
inline std::array<Piece,count> pattern() {
    std::array<Piece,count> result;
    glm::vec2 seeds[count];
    std::uint32_t rng=0x2b1c3d4eu;
    auto jitter=[&](){
        rng=rng*1664525u+1013904223u;
        return .16f+.68f*float(rng>>8)/16777216.f;
    };
    for(unsigned i=0;i<count;++i)
        seeds[i]={(float(i%4)+jitter())*.25f,(float(i/4)+jitter())*.125f};
    for(unsigned i=0;i<count;++i){
        auto& piece=result[i];
        auto& ring=piece.rim;
        ring={{0,0},{1,0},{1,1},{0,1}};
        for(unsigned j=0;j<count;++j) {
            if(j==i || ring.empty()) continue;
            const auto normal=(seeds[j]-seeds[i])*glm::vec2(1,4);
            const auto mid=(seeds[i]+seeds[j])*.5f;
            std::vector<glm::vec2> next;
            auto a=ring.back();
            float da=glm::dot(a-mid,normal);
            for(auto b:ring){
                float db=glm::dot(b-mid,normal);
                if((da<0 && db>0)||(da>0 && db<0))
                    next.push_back(a+(b-a)*(da/(da-db)));
                if(db<=0) next.push_back(b);
                a=b; da=db;
            }
            ring.swap(next);
        }
        float sum=0;
        for(size_t k=0;k<ring.size();++k){
            auto a=ring[k]-seeds[i], b=ring[(k+1)%ring.size()]-seeds[i];
            const float area=a.x*b.y-a.y*b.x;
            sum+=area;
            piece.center+=area*(a+b);
        }
        piece.center=seeds[i]+piece.center/(3.f*sum);
    }
    return result;
}
}
