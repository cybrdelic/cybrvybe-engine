#pragma once
#include "core/engine_config.hpp"
#include "scene/mesh.hpp"
#include <array>
#include <cstring>
#include <map>
#include <algorithm>
#include <cmath>
#include <vector>
#include <execution>
#include <cstdlib>

namespace aether {
// Sparse trilinear embedding. Distances and velocities are in the panel's
// rotated metre frame, independent of asset units and chassis pose.
struct PanelBody {
    struct Node {glm::vec3 d{},v{},plastic{},force{};};
    struct Cell {
        std::array<unsigned,8> ids{};
        glm::vec3 origin{};
        glm::vec3 low{1.e30f}, high{-1.e30f};
        std::vector<unsigned> vertices;
        std::array<float,8> impulseMax{};
    };
    struct Rest {glm::vec3 position,normal; glm::vec4 tangent;};
    // Material coordinates never change. Yield changes only the
    // unloaded length, not the endpoints used to measure current length.
    struct Edge {unsigned a,b;glm::vec3 rest; float relaxed;};
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<glm::vec3> displayed;
    std::vector<unsigned char> changed;
    std::vector<Cell> cells;
    std::vector<Rest> rest;
    std::vector<float> weights;
    double carry=0;
    bool dirty=false;
    glm::vec3 scale{};
    static constexpr float spacing=.30f;
    unsigned ticks=0;
    // Advances commute across panels, never across an impact on the
    // same panel. Replay identical substeps before reading node state.
    unsigned queued=0;
    float queuedDt=0;
    void flushSteps(){
        while(queued){ --queued; if(ticks) advance(queuedDt); }
    }
    void enqueueStep(float dt){
        if(queued && dt!=queuedDt) flushSteps();
        queuedDt=dt;
        ++queued;
    }
    static glm::vec3 offset(int j){return {float(j&1),float(j>>1&1),float(j>>2&1)};}
    void bind(const MeshData& mesh,glm::vec3 size){
        *this={};
        scale=size;
        using Key=std::array<int,3>;
        std::map<Key,unsigned> grid,occupied;
        rest.reserve(mesh.vertices.size());
        Key last{};
        unsigned current=0;
        for(const auto& x:mesh.vertices){
            auto p=glm::ivec3(glm::floor(x.position*scale/spacing));
            const Key key{p.x,p.y,p.z};
            if(rest.empty() || key!=last){
                auto [it,created]=occupied.try_emplace(key,unsigned(cells.size()));
                current=it->second;
                last=key;
                if(created){
                    auto& cell=cells.emplace_back();
                    cell.origin=glm::vec3(p)*spacing;
                    for(int j=0;j<8;++j){
                        auto q=p+glm::ivec3(offset(j));
                        auto [node,added]=grid.try_emplace(Key{q.x,q.y,q.z},unsigned(nodes.size()));
                        if(added) nodes.emplace_back();
                        cell.ids[j]=node->second;
                    }
                }
            }
            cells[current].low=glm::min(cells[current].low,x.position);
            cells[current].high=glm::max(cells[current].high,x.position);
            cells[current].vertices.push_back(unsigned(rest.size()));
            rest.push_back({x.position,x.normal,x.tangent});
        }
        weights.resize(nodes.size());
        displayed.assign(nodes.size(),glm::vec3(0.f));
        changed.resize(nodes.size());
        // One representative of every undirected edge in a 26-neighbor lattice.
        for(auto [p,id]:grid) for(int x=0;x<=1;++x) for(int y=-1;y<=1;++y) for(int z=-1;z<=1;++z){
            if(!x && (y<0 || (!y && z<=0))) continue;
            auto it=grid.find({p[0]+x,p[1]+y,p[2]+z});
            if(it!=grid.end()) {
                const auto delta=glm::vec3(x,y,z)*spacing;
                edges.push_back({id,it->second,delta,glm::length(delta)});
            }
        }
    }
    glm::vec3 bindMin{},bindMax{};
    void prepareDevice(MeshData& mesh){
        // Breakable windows still need current CPU positions for fracture.
        if(rest.size()<4096 || mesh.name.ends_with("_glass") || mesh.name.ends_with("_lens") ||
           mesh.name.ends_with(" smoke") || mesh.deform.kind || glm::any(glm::lessThanEqual(scale,glm::vec3(1.e-7f)))) return;
        auto& d=mesh.deform;
        bindMin=mesh.aabbMin; bindMax=mesh.aabbMax;
        d.kind=5; ++d.revision;
        static_assert(sizeof(VertexGPU)==64);
        d.fixed.resize(rest.size()*68);
        for(u32 c=0;c<cells.size();++c) for(auto i:cells[c].vertices){
            auto* p=d.fixed.data()+i*68;
            std::memcpy(p,&mesh.vertices[i],64);
            std::memcpy(p+64,&c,4);
        }
        d.frame.resize((1+9*cells.size())*sizeof(glm::vec4));
    }
    void stageDevice(MeshData& mesh){
        auto& d=mesh.deform;
        auto* dst=d.frame.data();
        auto emit=[&](glm::vec3 x,float w){
            glm::vec4 v(x,w);
            std::memcpy(dst,&v,sizeof(v));dst+=sizeof(v);
        };
        emit(scale,spacing);
        // Every vertex offset lies in the hull of its eight corner offsets.
        glm::vec3 lo(0),hi(0);
        for(auto& cell:cells){
            emit(cell.origin,0);
            for(auto id:cell.ids){
                const auto delta=displayed[id]/scale;
                emit(delta,0);
                lo=glm::min(lo,delta);hi=glm::max(hi,delta);
            }
        }
        mesh.aabbMin=bindMin+lo;mesh.aabbMax=bindMax+hi;
        d.pending=true;
        mesh.gpuDirty=true;
    }
    void impact(glm::vec3 point,glm::vec3 push,float radius){
        if(!(radius>0)) return;
        flushSteps();
        std::fill(weights.begin(),weights.end(),0.f);
        // Max over each cell, then reduce shared corners in source order.
        // No writes to shared nodes until all cells finish.
        auto collect=[&](Cell& cell){
            cell.impulseMax.fill(0.f);
            const auto d=point-glm::clamp(point,cell.origin,cell.origin+glm::vec3(spacing));
            if(glm::dot(d,d)>=radius*radius)return;
            for(auto i:cell.vertices){
                const auto p=rest[i].position*scale;
                const auto delta=p-point;
                const float f=1-glm::dot(delta,delta)/(radius*radius);
                if(f<=0)continue;
                const auto uv=(p-cell.origin)/spacing;
                for(int j=0;j<8;++j){
                    auto& w=cell.impulseMax[j];
                    w=std::max(w,f*f*std::max(.1f,1-.65f*glm::distance(uv,offset(j))));
                }
            }
        };
        static const bool serial=aether::envCStr("IV_SERIAL_PANELS")!=nullptr;
        if(rest.size()>=16384 && cells.size()>=32 && !serial){
            std::for_each(std::execution::par,cells.begin(),cells.end(),collect);
            for(const auto& cell:cells)for(int j=0;j<8;++j){
                float& w=weights[cell.ids[j]];
                w=std::max(w,cell.impulseMax[j]);
                if(w>0.f)ticks=18;
            }
        }else{
            for(const auto& cell:cells){
                auto d=point-glm::clamp(point,cell.origin,cell.origin+glm::vec3(spacing));
                if(glm::dot(d,d)>=radius*radius) continue;
                for(auto i:cell.vertices){
                    auto p=rest[i].position*scale;
                    auto delta=p-point;
                    float f=1-glm::dot(delta,delta)/(radius*radius);
                    if(f<=0) continue;
                    auto uv=(p-cell.origin)/spacing;
                    for(int j=0;j<8;++j){
                        float& w=weights[cell.ids[j]];
                        w=std::max(w,f*f*std::max(.1f,1-.65f*glm::distance(uv,offset(j))));
                    }
                    ticks=18;
                }
            }
        }
        for(size_t i=0;i<nodes.size();++i) nodes[i].v+=push*(weights[i]*66.f);
    }
    void advance(float dt){
        constexpr double h=1./240;
        carry=std::min(carry+dt, 2.0*h);
        int budget=2;
        while(ticks && budget-- > 0 && carry+1e-9>=h){step(float(h));carry-=h;}
        if(!ticks) carry=0;
    }
    void step(float dt){
        if(!ticks) return;
        --ticks; dirty=true;
        for(auto& x:nodes) x.force=1350.f*(x.plastic-x.d)-39.f*x.v;
        for(auto& edge:edges){
            auto& a=nodes[edge.a];auto& b=nodes[edge.b];
            auto line=edge.rest+b.d-a.d;
            float l=glm::length(line);
            if(l<1e-6f) continue;
            auto axis=line/l;
            float strain=l-edge.relaxed;
            auto f=axis*(132.f*strain+1.62f*glm::dot(b.v-a.v,axis));
            a.force+=f;b.force-=f;
            if(std::abs(strain)>.018f)
                edge.relaxed+=std::clamp(strain-.018f*std::copysign(1.f,strain),-.04f,.04f)*(dt*22);
        }
        for(auto& x:nodes){
            x.v+=x.force*dt;
            x.d+=x.v*dt;
            // Suppress subnormal tails before they propagate across the lattice.
            // This is many orders below single-precision displacement resolution.
            if(glm::dot(x.v,x.v)<1e-30f && glm::dot(x.d,x.d)<1e-30f) {
                x.v={}; x.d={};
            }
            float len=glm::length(x.d);
            if(len>.32f){x.d*=.32f/len;x.v={};}
            auto elastic=x.d-x.plastic;
            float stretch=glm::length(elastic);
            if(stretch>.009f) x.plastic+=elastic*((1-.009f/stretch)*dt*46);
        }
    }

    // bind assigns each vertex to exactly one cell. Nodes and rest data are
    // immutable for this pass, so disjoint cells can write the mesh concurrently.
    template<class Dispatch> void skin(MeshData& m, Dispatch dispatch) {
        flushSteps();
        dirty=false;
        // Share a single displayed offset per node so adjoining cells
        // always agree. Trilinear weights are convex, so a 0.1 mm node
        // tolerance also bounds vertex error. Commit the exact final pose.
        bool redraw=false;
        const float tolerance=ticks ? 1.e-4f : 0.f;
        for(size_t i=0;i<nodes.size();++i){
            const auto diff=nodes[i].d-displayed[i];
            changed[i]=glm::dot(diff,diff)>tolerance*tolerance;
            if(changed[i]) { displayed[i]=nodes[i].d; redraw=true; }
        }
        if(!redraw) return;
        if(m.deform.ready && m.deform.kind==5){
            stageDevice(m);
            if(!m.deform.validate) return;
        }
        auto update=[&](size_t index){
          auto& cell=cells[index];
          bool moved=false;
          for(auto id:cell.ids) moved|=changed[id]!=0;
          if(!moved) return;
          // Factor the eight trilinear basis functions once per cell.
          // d(u,v,w) = A + Bu + Cv + Dw + Euv + Fuw + Gvw + Huvw.
          cell.low=glm::vec3(1.e30f);cell.high=glm::vec3(-1.e30f);
          const auto corner=[&](unsigned j){return displayed[cell.ids[j]]/scale;};
          const auto A=corner(0),B=corner(1)-A,C=corner(2)-A,D=corner(4)-A;
          const auto E=corner(3)-corner(2)-B, L=corner(5)-corner(4)-B;
          const auto G=corner(6)-corner(4)-C, H=corner(7)-corner(6)-(corner(5)-corner(4))-E;
          const auto ds=scale/spacing;
          for(auto i:cell.vertices){
            auto uv=(rest[i].position*scale-cell.origin)/spacing;
            const auto vw=G+H*uv.x;
            const auto du=B+E*uv.y+(L+H*uv.y)*uv.z;
            const auto dv=C+E*uv.x+vw*uv.z;
            const auto dw=D+L*uv.x+vw*uv.y;
            const auto d=A+C*uv.y+(D+G*uv.y)*uv.z+du*uv.x;
            glm::mat3 F(du*ds.x,dv*ds.y,dw*ds.z);
            F[0].x+=1.f; F[1].y+=1.f; F[2].z+=1.f;
            auto& x=m.vertices[i];
            x.position=rest[i].position+d;
            cell.low=glm::min(cell.low,x.position);
            cell.high=glm::max(cell.high,x.position);
            // Regularize the shading basis continuously toward the rest frame near folds.
            for(int k=0;k<8 && glm::determinant(F)<.05f;++k) F=.5f*(F+glm::mat3(1));
            if(glm::determinant(F)>.01f){
                x.normal=rest[i].normal; x.tangent=rest[i].tangent;
                auto n=glm::transpose(glm::inverse(F))*x.normal,t=F*glm::vec3(x.tangent);
                if(glm::length(n)>1e-7f) x.normal=glm::normalize(n);
                t-=x.normal*glm::dot(x.normal,t);
                if(glm::length(t)>1e-7f) x.tangent=glm::vec4(glm::normalize(t),x.tangent.w);
            }
        }
        };
        dispatch(cells.size(),update);
        m.aabbMin=glm::vec3(1.e30f);
        m.aabbMax=glm::vec3(-1.e30f);
        for(auto& cell:cells){
            m.aabbMin=glm::min(m.aabbMin,cell.low);
            m.aabbMax=glm::max(m.aabbMax,cell.high);
        }
        m.gpuDirty=true;
    }
    void skin(MeshData& m){
        skin(m,[](size_t n,auto& update){for(size_t i=0;i<n;++i)update(i);});
    }
};
}
