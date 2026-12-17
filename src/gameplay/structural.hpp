#pragma once
#include "mesh_break.hpp"
#include <array>
#include <map>
#include <numeric>
#include <string_view>
#include <set>

namespace aether::structure {
using namespace mesh_break;
enum class Substance { plaster, timber, masonry, concrete, metal, glass, pavement, pottery, stucco, fabric };
struct Layer {
    float radius,depth,density,rebound,friction;
    glm::vec3 skin,core;
};
inline Layer properties(Substance m){
    switch(m){
    case Substance::timber: return {.075f,.11f,650,.19f,.55f,{.64f,.38f,.18f},{.82f,.62f,.38f}};
    case Substance::masonry:return {.085f,.10f,1900,.15f,.78f,{.65f,.55f,.47f},{.54f,.28f,.18f}};
    case Substance::concrete:return {.055f,.055f,2400,.11f,.84f,{.58f,.57f,.54f},{.46f,.45f,.43f}};
    case Substance::metal:return {.040f,.035f,7800,.29f,.42f,{.44f,.45f,.47f},{.76f,.77f,.79f}};
    case Substance::glass:return {.280f,.10f,2500,.25f,.34f,{.87f,.94f,.96f},{.61f,.78f,.74f}};
    case Substance::pavement:return {.055f,.030f,2250,.09f,.91f,{.26f,.26f,.25f},{.40f,.39f,.37f}};
    case Substance::pottery:return {.160f,.18f,1700,.22f,.62f,{.8f,.57f,.38f},{.6f,.31f,.17f}};
    case Substance::stucco:return {.078f,.095f,1750,.13f,.76f,{.79f,.72f,.62f},{.62f,.59f,.54f}};
    case Substance::fabric:return {.032f,.025f,220,.05f,.85f,{.48f,.46f,.42f},{.38f,.36f,.34f}};
    default:return {.082f,.12f,830,.12f,.62f,{.92f,.89f,.78f},{.80f,.78f,.73f}};
    }
}
inline Substance classify(std::string name,unsigned kind){
    for(char& c:name) if(c>='A' && c<='Z') c+=32;
    auto has=[&](const char* s){return name.find(s)!=std::string::npos;};
    if(kind==1) return Substance::glass;
    if(kind==5) return Substance::pottery;
    if(has("sofa")||has("cushion")||has("linen")||has("mattress")||has("pillow")||has("upholster")||has("rug")||has("fabric")||has("canvas")||has("towel")||has("blanket")) return Substance::fabric;
    if(has("brick")||has("mortar")||has("block wall")||has("cmu")) return Substance::masonry;
    if(has("asphalt")||has("pavement")||has("road")||has("chip seal")||has("tar")) return Substance::pavement;
    if(kind==2) return Substance::metal;
    if(kind==3 || has("wood") || has("cedar") || has("oak") || has("timber") || has("shingle") || has("shake") || has("fence") || has("picket") || has("clapboard") || has("siding")) return Substance::timber;
    if(has("drywall")||has("gypsum")||has("interior")||has("ceiling")) return Substance::plaster;
    if(has("stucco")||has("float coat")||has("render")||has("ochre")||has("parapet")||has("garden wall")||has("dp_")) return Substance::stucco;
    if(has("plaster")||has("paint")) return Substance::plaster;
    if(has("concrete")||has("foundation")||has("footing")||has("retaining")||has("curb")||has("kerb")||has("slab")||has("broom")||has("rolled")||has("walk")||has("paving")||has("rebar")) return Substance::concrete;
    if(has("wall")||has("facade")||has("exterior")) return Substance::stucco;
    return Substance::plaster;
}
struct Cut {
    glm::vec3 point{},normal{};
    float radius{},depth{};
    Substance material{};
};
struct Result {
    Soup remainder,removed;
    std::vector<Soup> unsupported;
    bool changed=false;
};
struct Plane {glm::vec3 n; float offset;};
using Key=std::array<int,3>;
inline Key key(glm::vec3 p){
    return {int(std::lround(p.x*2000)),int(std::lround(p.y*2000)),int(std::lround(p.z*2000))};
}
// Use welded triangle connectivity. Only newly isolated islands touching the
// cut can fall. Ground contact and the original foundation remain supports.
inline void release(Result& r,const Bounds& initial,const Cut& cut){
    auto& f=r.remainder;
    if(f.empty() || cut.material==Substance::pavement || initial.hi.y-initial.lo.y<.18f) return;
    const unsigned count=unsigned(f.size()/3);
    std::vector<unsigned> parent(count);
    std::iota(parent.begin(),parent.end(),0u);
    auto root=[&](unsigned i){while(parent[i]!=i){parent[i]=parent[parent[i]]; i=parent[i];}return i;};
    std::map<Key,unsigned> weld;
    for(unsigned i=0;i<f.size();++i){
        auto [it,inserted]=weld.emplace(key(f[i].position),i/3);
        if(!inserted) parent[root(i/3)]=root(it->second);
    }
    struct Island {bool fixed{},touch{}; unsigned size{};};
    std::map<unsigned,Island> islands;
    for(unsigned i=0;i<f.size();++i){
        auto& part=islands[root(i/3)];
        const auto p=f[i].position;
        part.fixed|=p.y<=initial.lo.y+.022f;
        part.touch|=glm::distance(p,cut.point)<cut.radius*1.55f+cut.depth;
        ++part.size;
    }
    if(islands.size()<2) return;
    std::map<unsigned,Soup> detached;
    Soup keep;
    for(unsigned i=0;i<f.size();++i){
        const auto k=root(i/3);
        const auto& island=islands[k];
        const bool drop=!island.fixed && island.touch && island.size<=triangleBudget*3 &&
            island.size<f.size()*.76f && (detached.size()<16 || detached.contains(k));
        (drop?detached[k]:keep).push_back(f[i]);
    }
    if(keep.empty()) return;
    for(auto& [k,s]:detached) r.unsupported.push_back(std::move(s));
    f.swap(keep);
}
inline Result cutSurface(const Soup& src,const Cut& c){
    Result result;
    if(src.empty() || src.size()%3 || !(c.radius>.001f && c.depth>.001f) ||
       std::abs(glm::length(c.normal)-1.f)>.001f) return result;
    const auto mat=properties(c.material);
    const auto n=c.normal;
    const auto u=glm::normalize(glm::cross(std::abs(n.y)<.92f?glm::vec3(0,1,0):glm::vec3(1,0,0),n));
    const auto v=glm::cross(n,u);
    const bool wood=c.material==Substance::timber, brick=c.material==Substance::masonry;
    const int sides=brick?4:9;
    std::array<Plane,11> planes{};
    for(int i=0;i<sides;++i){
        const float a=6.2831853f*i/sides;
        auto axis=u*std::cos(a)+v*std::sin(a)*(wood?.48f:brick?1.9f:1.f);
        planes[i]={axis,c.radius*(brick?1.f:.94f+.118f*std::sin(i*8.71f+c.point.x*3.1f+c.point.z))};
    }
    planes[sides]={n,.016f};
    planes[sides+1]={-n,c.depth};
    Soup lining;
    auto dist=[&](const VertexGPU& a,int k){return glm::dot(a.position-c.point,planes[k].n)-planes[k].offset;};
    const Bounds bounds(src);
    float thickness=c.depth;
    // Opposite skin of a thin panel limits the exposed reveal.
    float backDepth=0;
    for(auto& a:src) backDepth=std::max(backDepth,glm::dot(c.point-a.position,n));
    if(backDepth>.003f) thickness=std::min(backDepth,thickness);
    const bool blind=backDepth>c.depth+.005f || c.material==Substance::pavement;
    for(size_t i=0;i<src.size();i+=3){
        std::array<VertexGPU,16> poly{},inside{},outside{};
        std::copy_n(src.begin()+i,3,poly.begin());
        int count=3;
        bool skip=false;
        for(int k=0;k<sides+2;++k)
            if(dist(poly[0],k)>0 && dist(poly[1],k)>0 && dist(poly[2],k)>0){skip=true;break;}
        if(skip){result.remainder.insert(result.remainder.end(),src.begin()+i,src.begin()+i+3);continue;}
        for(int k=0;k<sides+2 && count>=3;++k){
            bool beyond=false;
            for(int j=0;j<count;++j) beyond|=dist(poly[j],k)>0;
            if(!beyond) continue;
            int ni=0,no=0;
            for(int j=0;j<count;++j){
                auto& a=poly[j];auto& b=poly[(j+1)%count];
                float da=dist(a,k),db=dist(b,k);
                if(da<=0) inside[ni++]=a; else outside[no++]=a;
                if((da<0 && db>0)||(da>0 && db<0)){
                    auto middle=blend(a,b,da/(da-db));
                    inside[ni++]=outside[no++]=middle;
                } else if(da==0) outside[no++]=a;
            }
            for(int j=2;j<no;++j) triangle(result.remainder,outside[0],outside[j-1],outside[j]);
            count=ni;poly=inside;
        }
        if(count<3) continue;
        for(int j=2;j<count;++j) triangle(result.removed,poly[0],poly[j-1],poly[j]);
        auto face=glm::cross(poly[1].position-poly[0].position,poly[2].position-poly[0].position);
        if(std::abs(glm::dot(face,n))<=1e-10f || glm::dot(poly[0].position-c.point,n)<-.012f) continue;
        if(glm::dot(face,n)<0) std::reverse(poly.begin(),poly.begin()+count);
        auto inner=[&](VertexGPU a,float t,glm::vec3 norm,glm::vec3 tint){
            a.position-=n*t;
            a.normal=norm;
            a.color=glm::vec4(tint,1);
            a.v+=t;
            return a;
        };
        for(int j=0;j<count;++j){
            const auto& a=poly[j];const auto& b=poly[(j+1)%count];
            for(int k=0;k<sides;++k){
                if(std::abs(dist(a,k))>.00008f || std::abs(dist(b,k))>.00008f) continue;
                const auto wall=-glm::normalize(planes[k].n);
                float skin=std::min(.014f,.28f*thickness);
                auto strip=[&](float start,float end,glm::vec3 tint){
                    auto a0=inner(a,start,wall,tint),b0=inner(b,start,wall,tint);
                    auto a1=inner(a,end,wall,tint),b1=inner(b,end,wall,tint);
                    triangle(lining,a0,b0,b1);triangle(lining,a0,b1,a1);
                };
                strip(0,skin,mat.skin);strip(skin,thickness,mat.core);
                break;
            }
        }
        if(blind) for(int j=2;j<count;++j)
            triangle(lining,inner(poly[0],thickness,n,mat.core),inner(poly[j-1],thickness,n,mat.core),inner(poly[j],thickness,n,mat.core));
    }
    if(result.removed.empty()) return {};
    result.remainder.insert(result.remainder.end(),lining.begin(),lining.end());
    release(result,bounds,c);
    result.changed=true;
    return result;
}
}
