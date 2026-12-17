#pragma once
#include "scene/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <unordered_map>

namespace aether::mesh_break {
constexpr unsigned triangleBudget=640;
using Soup=std::vector<VertexGPU>;
struct Bounds {
    glm::vec3 lo{1e10f}, hi{-1e10f};
    explicit Bounds(const Soup& faces) {
        for(const auto& v:faces){lo=glm::min(lo,v.position); hi=glm::max(hi,v.position);}
    }
    glm::vec3 center() const {return (lo+hi)*.5f;}
};
inline VertexGPU blend(const VertexGPU& a,const VertexGPU& b,float t){
    VertexGPU v;
    v.position=glm::mix(a.position,b.position,t);
    v.color=glm::mix(a.color,b.color,t);
    v.u=glm::mix(a.u,b.u,t); v.v=glm::mix(a.v,b.v,t);
    auto n=glm::mix(a.normal,b.normal,t);
    v.normal=glm::dot(n,n)>1e-9f?glm::normalize(n):a.normal;
    v.tangent=glm::mix(a.tangent,b.tangent,t);
    v.tangent.w=a.tangent.w;
    return v;
}
inline void triangle(Soup& out,VertexGPU a,VertexGPU b,VertexGPU c) {
    const auto n=glm::cross(b.position-a.position,c.position-a.position);
    if(glm::dot(n,n)>1e-16f) out.insert(out.end(),{a,b,c});
}
// Clip both sides with identical edge intersections. Close only continuous
// contours, never a fan joining unrelated shells or the ends of an open sheet.
inline void bisect(const Soup& src,glm::vec3 center,glm::vec3 normal,Soup& neg,Soup& pos){
    struct Edge { glm::vec3 a,b; };
    std::vector<Edge> cuts;
    for(size_t i=0;i<src.size();i+=3){
        VertexGPU side[2][5]; int count[2]{};
        glm::vec3 seam[3]; int n=0;
        for(int k=0;k<3;++k){
            auto& a=src[i+k]; auto& b=src[i+(k+1)%3];
            float da=glm::dot(a.position-center,normal), db=glm::dot(b.position-center,normal);
            int s=da>0;
            side[s][count[s]++]=a;
            if(s!=(db>0)){
                auto v=blend(a,b,da/(da-db));
                for(int j=0;j<2;++j) side[j][count[j]++]=v;
                seam[n++]=v.position;
            }
        }
        if(n==2 && glm::distance(seam[0],seam[1])>1e-6f) cuts.push_back({seam[0],seam[1]});
        for(int j=0;j<2;++j) for(int k=2;k<count[j];++k)
            triangle(j?pos:neg,side[j][0],side[j][k-1],side[j][k]);
    }
    const auto u=glm::normalize(glm::cross(normal,std::abs(normal.y)<.8f?glm::vec3(0,1,0):glm::vec3(1,0,0)));
    const auto v=glm::cross(normal,u);
    auto match=[](glm::vec3 a,glm::vec3 b){return glm::distance(a,b)<.00003f;};
    // O(E) spatial hash for contour loop closing (preserves exact 3e-5 m Euclidean tolerance via 27-cell lookup)
    constexpr float kCellInv = 1.0f / 0.00003f;
    auto cellKey = [](int ix, int iy, int iz) -> u64 {
        return (static_cast<u64>(static_cast<u32>(ix)) * 73856093ull) ^
               (static_cast<u64>(static_cast<u32>(iy)) * 19349663ull) ^
               (static_cast<u64>(static_cast<u32>(iz)) * 83492791ull);
    };
    auto toCell = [&](glm::vec3 p) -> glm::ivec3 {
        return glm::ivec3(static_cast<int>(std::floor(p.x * kCellInv)),
                          static_cast<int>(std::floor(p.y * kCellInv)),
                          static_cast<int>(std::floor(p.z * kCellInv)));
    };
    std::vector<u8> used(cuts.size(), 0u);
    std::unordered_map<u64, std::vector<size_t>> grid;
    grid.reserve(cuts.size() * 2u + 8u);
    for (size_t i = 0; i < cuts.size(); ++i) {
        const auto ca = toCell(cuts[i].a);
        const auto cb = toCell(cuts[i].b);
        grid[cellKey(ca.x, ca.y, ca.z)].push_back(i);
        const u64 kb = cellKey(cb.x, cb.y, cb.z);
        if (kb != cellKey(ca.x, ca.y, ca.z)) grid[kb].push_back(i);
    }
    for (size_t startIdx = cuts.size(); startIdx-- > 0;) {
        if (used[startIdx]) continue;
        used[startIdx] = 1u;
        std::vector<glm::vec3> ring{cuts[startIdx].a, cuts[startIdx].b};
        while (!match(ring.front(), ring.back())) {
            const glm::vec3 tip = ring.back();
            const auto ct = toCell(tip);
            size_t found = cuts.size();
            for (int dx = -1; dx <= 1 && found == cuts.size(); ++dx) {
                for (int dy = -1; dy <= 1 && found == cuts.size(); ++dy) {
                    for (int dz = -1; dz <= 1 && found == cuts.size(); ++dz) {
                        auto it = grid.find(cellKey(ct.x + dx, ct.y + dy, ct.z + dz));
                        if (it == grid.end()) continue;
                        for (size_t idx : it->second) {
                            if (used[idx]) continue;
                            if (match(cuts[idx].a, tip) || match(cuts[idx].b, tip)) {
                                found = idx;
                                break;
                            }
                        }
                    }
                }
            }
            if (found == cuts.size()) break;
            used[found] = 1u;
            ring.push_back(match(cuts[found].a, tip) ? cuts[found].b : cuts[found].a);
        }
        if (ring.size() < 4 || !match(ring.front(), ring.back())) continue;
        ring.pop_back();
        glm::vec3 pivot(0);
        for (auto p : ring) pivot += p;
        pivot /= float(ring.size());
        auto cap = [&](glm::vec3 p, float sign) {
            VertexGPU a;
            a.position = p; a.normal = sign * normal; a.tangent = glm::vec4(u, sign);
            a.u = glm::dot(p - center, u); a.v = glm::dot(p - center, v);
            a.color = glm::vec4(.74f, .71f, .66f, 1);
            return a;
        };
        for (size_t k = 0; k < ring.size(); ++k) {
            auto a = ring[k], b = ring[(k + 1) % ring.size()];
            if (glm::dot(glm::cross(a - pivot, b - pivot), normal) < 0) std::swap(a, b);
            triangle(neg, cap(pivot, 1), cap(a, 1), cap(b, 1));
            triangle(pos, cap(pivot, -1), cap(b, -1), cap(a, -1));
        }
    }
}

// Work in metres. The original instance may use nonuniform or mirrored scale.
inline Soup worldSoup(const MeshData& mesh,const glm::mat4& world,size_t limit=32768){
    if(mesh.indices.size()<3 || mesh.indices.size()%3 || mesh.indices.size()>3*limit ||
       std::abs(glm::determinant(glm::mat3(world)))<1e-12f) return {};
    const auto normals=glm::transpose(glm::inverse(glm::mat3(world)));
    Soup src;
    src.reserve(mesh.indices.size());
    for(auto index:mesh.indices){
        if(index>=mesh.positionCount()) return {};
        auto vertex=mesh.vertices.empty()?VertexGPU{}:mesh.vertices[index];
        vertex.position=glm::vec3(world*glm::vec4(mesh.positionAt(index),1));
        const auto n=normals*vertex.normal;
        vertex.normal=glm::dot(n,n)>1e-10f?glm::normalize(n):glm::vec3(0,1,0);
        const auto tangent=glm::mat3(world)*glm::vec3(vertex.tangent);
        if(glm::dot(tangent,tangent)>1e-10f) vertex.tangent=glm::vec4(glm::normalize(tangent),vertex.tangent.w);
        src.push_back(vertex);
    }
    if(mesh.vertices.empty()) for(size_t i=0;i<src.size();i+=3){
        auto n=glm::cross(src[i+1].position-src[i].position,src[i+2].position-src[i].position);
        if(glm::dot(n,n)>1e-15f) for(int j=0;j<3;++j) src[i+j].normal=glm::normalize(n);
    }
    return src;
}
inline std::vector<Soup> split(const MeshData& mesh,const glm::mat4& world,glm::vec3 impact,unsigned target){
    // A source can only be replaced atomically if its triangles fit the reserved pool.
    if(mesh.indices.size()>3ull*96*triangleBudget) return {};
    auto src=worldSoup(mesh,world,96*triangleBudget);
    if(src.empty()) return {};
    std::vector<Soup> out;
    out.push_back(std::move(src));
    if(mesh.indices.size()>3*16384){
        // Bound dense cuts by spatially partitioning existing triangles. No
        // repeated cap construction, no loss of authored faces at cell borders.
        auto& soup=out.front();
        const Bounds box(soup);
        auto d=box.hi-box.lo;
        int axis=d.x>d.y?0:1;
        if(d.z>d[axis])axis=2;
        std::vector<std::pair<float,size_t>> order;
        order.reserve(soup.size()/3);
        for(size_t k=0;k<soup.size();k+=3)
            order.emplace_back(soup[k].position[axis]+soup[k+1].position[axis]+soup[k+2].position[axis],k);
        std::sort(order.begin(),order.end());
        const auto count=(order.size()+triangleBudget-1)/triangleBudget;
        std::vector<Soup> groups(count);
        for(size_t i=0;i<order.size();++i){
            auto& dst=groups[i*count/order.size()];
            auto it=soup.begin()+order[i].second;
            dst.insert(dst.end(),it,it+3);
        }
        return groups;
    }
    for(unsigned iter=1; iter<96; ++iter){
        float best=0; int pick=-1;
        for(int i=0;i<int(out.size());++i){
            const bool oversize=out[i].size()>triangleBudget*3;
            if(!oversize && out.size()>=target) continue;
            Bounds b(out[i]);
            float score=glm::length(b.hi-b.lo)/(1+.85f*glm::distance(impact,b.center()));
            if(oversize) score+=10.f;
            if(score>best){pick=i; best=score;}
        }
        if(pick<0) break;
        Bounds b(out[pick]);
        auto d=b.hi-b.lo;
        int axis=d.x>d.y ? 0:1;
        if(d.z>d[axis]) axis=2;
        glm::vec3 n(.37f*std::sin(iter*2.13f),.41f*std::cos(iter*1.78f),.32f*std::sin(iter*3.74f));
        n[axis]=1;
        Soup left,right;
        n=glm::normalize(n);
        auto pivot=glm::mix(b.center(),glm::clamp(impact,b.lo,b.hi),iter==1?.61f:.21f);
        if(out[pick].size()>triangleBudget*3){
            // A small dense part can dominate the triangle count. A spatial
            // midpoint repeatedly clips the sparse end in that case.
            std::vector<float> distances;
            for(size_t k=0;k<out[pick].size();k+=3){
                const auto& f=out[pick];
                const auto c=(f[k].position+f[k+1].position+f[k+2].position)/3.f;
                distances.push_back(glm::dot(c-pivot,n));
            }
            auto median=distances.begin()+distances.size()/2;
            std::nth_element(distances.begin(),median,distances.end());
            pivot+=n*(*median*.82f);
        }
        bisect(out[pick],pivot,n,left,right);
        if(out[pick].size()>triangleBudget*3 &&
           (std::max(left.size(),right.size())>=out[pick].size()*.92f ||
            left.size()+right.size()>out[pick].size()*1.32f)){
            // Dense overlapping lens shells grow when capped repeatedly.
            // Partition along existing triangle edges to guarantee progress.
            auto& srcPart=out[pick];
            std::vector<std::pair<float,size_t>> order;
            for(size_t k=0;k<srcPart.size();k+=3)
                order.emplace_back(glm::dot(srcPart[k].position+srcPart[k+1].position+srcPart[k+2].position,n),k);
            std::sort(order.begin(),order.end());
            left.clear();right.clear();
            for(size_t k=0;k<order.size();++k){
                auto& side=k<order.size()/2?left:right;
                auto it=srcPart.begin()+order[k].second;
                side.insert(side.end(),it,it+3);
            }
        }
        if(left.empty() || right.empty()) break;
        out[pick]=std::move(left);
        out.push_back(std::move(right));
    }
    if(out.size()<2) return {};
    for(const auto& f:out) if(f.empty() || f.size()>triangleBudget*3) return {};
    return out;
}
}
