#pragma once
#include "gameplay/character_controller.hpp"
#include "scene/scene.hpp"
#include "physics/physics.hpp"
namespace aether {
struct StreetProps {
    enum Kind { Seat, Object, Tap, Screen };
    struct Item {
        Entity e;
        Kind kind;
        Transform home;
        glm::vec3 center,half;
        u32 material,mesh;
        bool visible;
    };
    std::vector<Item> items;
    int held=-1,sitting=-1;
    float age=0,blend=0;
    bool rising=false;
    glm::vec3 aimPoint{};
    struct Thrown {int i;glm::vec3 v;float life;};
    std::vector<Thrown> flight;
    u32 lit=UINT32_MAX;
    void bind(Scene& s){
        *this={};
        auto& r=s.registry();
        for(auto e:r.view<MeshRenderer>()){
            auto& mr=r.get<MeshRenderer>(e);
            if(!r.has<Transform>(e) || mr.meshId>=s.meshes().size()) continue;
            auto& m=s.meshes()[mr.meshId];
            Kind kind;
            if(m.name.starts_with("IV2_Move_Chair")) kind=Seat;
            else if(m.name.starts_with("IV2_Switch_Tap")) kind=Tap;
            else if(m.name.starts_with("IV2_Switch_TV")) kind=Screen;
            else if(m.name.starts_with("IV2_CoffeeTable") && glm::length(m.aabbMax-m.aabbMin)<.65f) kind=Object;
            else continue;
            items.push_back({e,kind,r.get<Transform>(e),(m.aabbMin+m.aabbMax)*.5f,(m.aabbMax-m.aabbMin)*.5f,
                             mr.materialId,mr.meshId,mr.visible});
            if(kind==Screen){
                for(u32 i=0;i<s.materials().size();++i) if(s.materials()[i].name=="Living room display") lit=i;
                if(lit==UINT32_MAX){
                    auto mat=s.materials()[mr.materialId];
                    mat.name="Living room display";
                    mat.gpu.emissive={.36f,.63f,1,280};
                    lit=s.addMaterial(std::move(mat));
                    s.markMaterialsDirty();
                }
            }
        }
    }
    void reset(Scene& s){
        auto& r=s.registry();
        for(auto& i:items) if(r.has<MeshRenderer>(i.e) && i.kind!=Seat){
            auto& mr=r.get<MeshRenderer>(i.e);
            mr.visible=i.visible;mr.materialId=i.material;
            r.get<Transform>(i.e)=i.home;
            r.get<PrevTransform>(i.e).matrix=i.home.matrix();
            if(i.kind==Object) r.remove<VisualEffect>(i.e);
        }
        s.bumpTransformVersion();*this={};
    }
    void move(Scene& s,Item& i,glm::vec3 pos){
        auto& r=s.registry();auto& tf=r.get<Transform>(i.e);
        r.get<PrevTransform>(i.e).matrix=tf.matrix();
        tf.position=pos-i.center;
        s.bumpVisualVersion();
    }
    void release(Scene& s,glm::vec3 v){
        if(held<0) return;
        flight.push_back({held,v,0});
        held=-1;age=0;
    }
    void simulate(Scene& s,const PhysicsWorld& physics,float dt){
        auto& r=s.registry();
        std::erase_if(flight,[&](Thrown& f){
            auto& i=items[f.i];
            auto p=r.get<Transform>(i.e).position+i.center;
            f.life+=dt;
            const int steps=std::max(1,int(std::ceil(dt*120)));
            float h=dt/steps;
            for(int k=0;k<steps;++k){
                f.v.y-=9.81f*h;
                auto d=f.v*h;
                float len=glm::length(d);
                if(len<1e-7f) continue;
                auto dir=d/len;
                auto hit=physics.raycast(s,p,dir,len+glm::length(i.half),true,&i.e,1);
                p+=d;
                if(!hit.hit) continue;
                float pen=glm::dot(hit.point-p,hit.normal)+glm::dot(glm::abs(hit.normal),i.half);
                if(pen<0) continue;
                p+=(pen+.003f)*hit.normal;
                f.v-=1.25f*std::min(0.f,glm::dot(f.v,hit.normal))*hit.normal;
                f.v*=.69f;
                if(hit.normal.y>.65f && glm::length(f.v)<.22f){
                    move(s,i,p);r.remove<VisualEffect>(i.e);s.markStaticColliderDirty(i.e);return true;
                }
            }
            if(f.life>12 || p.y< -25){
                move(s,i,i.center+i.home.position);r.remove<VisualEffect>(i.e);s.markStaticColliderDirty(i.e);return true;
            }
            move(s,i,p);return false;
        });
    }
    bool interact(Scene& s,const PhysicsWorld& physics,glm::vec3 feet,glm::vec3 look,
                  CharacterInput& ci,bool toss,bool free,float dt,std::string& prompt){
        auto& r=s.registry();
        auto eye=feet+glm::vec3(0,1.25f,0);
        if(!free){release(s,{});sitting=-1;blend=0;return false;}
        if(sitting>=0){
            auto& chair=items[sitting];
            if(ci.wavePressed || ci.jumpPressed || !r.get<MeshRenderer>(chair.e).visible ||
                std::hypot(ci.moveForward,ci.moveRight)>.3f) rising=true;
            prompt="[E / D-right]  Stand up";
            return true;
        }
        if(held>=0){
            if(toss || ci.wavePressed) release(s,toss?look*7.f+glm::vec3(0,1.4f,0):glm::vec3(0));
            prompt="[E / D-right]  Drop    [LMB / R2]  Throw";
            return true;
        }
        int pick=-1;
        float score=1.92f;
        for(int j=0;j<int(items.size());++j){
            auto& i=items[j];
            auto& mr=r.get<MeshRenderer>(i.e);
            if((!mr.visible && i.kind!=Tap) || mr.meshId!=i.mesh ||
                (i.kind==Object && r.has<VisualEffect>(i.e))) continue;
            auto point=r.get<Transform>(i.e).position+i.center;
            if(i.kind==Tap) point.y+=.19f;
            auto d=point-eye;
            float length=glm::length(d);
            if(length<.03f || length>(i.kind==Seat?1.48f:1.94f)) continue;
            float align=glm::dot(d/length,look);
            if(align<.42f || length-.6f*align>=score) continue;
            auto wall=physics.raycast(s,eye,d/length,length-.035f,true,&i.e,1);
            if(wall.hit) continue;
            pick=j;score=length-.6f*align;
        }
        if(pick<0) return false;
        auto& i=items[pick];auto& mr=r.get<MeshRenderer>(i.e);
        if(i.kind==Seat && !ci.crouchHeld) return false;
        prompt=std::string("[E / D-right]  ")+(i.kind==Seat?"Sit":i.kind==Object?"Pick up":
            i.kind==Tap?(mr.visible?"Close tap":"Open tap"):(mr.materialId==lit?"Switch TV off":"Switch TV on"));
        if(!ci.wavePressed) return true;
        if(i.kind==Seat){sitting=pick;blend=0;rising=false;}
        else if(i.kind==Object){
            held=pick;age=0;
            r.emplace<VisualEffect>(i.e,VisualEffect{});
        } else if(i.kind==Tap) mr.visible=!mr.visible;
        else {
            mr.materialId=mr.materialId==lit?i.material:lit;
            s.rebuildEmissiveLights();
            ++s.activeMaterialRevision;
        }
        s.markStaticColliderDirty(i.e);
        return true;
    }
    void pose(Scene& s,const PhysicsWorld& physics,glm::vec3 feet,glm::vec3 look,CharacterInput& ci,float dt){
        using Action=cybr::motion::TacticalAction;
        auto& r=s.registry();
        if(sitting>=0){
            auto& chair=items[sitting];
            blend=std::clamp(blend+(rising?-2.3f:1.95f)*dt,0.f,1.f);
            ci.moveForward=ci.moveRight=0;ci.jumpPressed=ci.sprint=ci.crouchHeld=ci.slidePressed=false;
            ci.suppressAutoParkour=true;
            ci.tacticalAction=Action::RestSeat;ci.actionPhase01=blend;ci.hasInteractTarget=true;
            ci.interactTargetW=r.get<Transform>(chair.e).position+chair.center+glm::vec3(0,.155f,0);
            ci.interactYawRad=chair.center.z<9.65f?0.f:3.14159265f;
            if(rising && blend==0) sitting=-1;
        }
        if(held>=0){
            auto& obj=items[held];
            age+=dt;
            auto f=glm::normalize(glm::vec3(look.x,0,look.z)+glm::vec3(.00001f,0,0));
            auto chest=feet+glm::vec3(0,ci.crouchHeld?.79f:1.14f,0);
            auto target=chest+f*.44f+glm::vec3(-f.z,0,f.x)*.21f;
            auto block=physics.sweepCamera(s,chest,target,glm::length(obj.half));
            if(block.hit) target=chest+glm::normalize(target-chest)*std::max(0.f,block.distance-.015f);
            auto p=r.get<Transform>(obj.e).position+obj.center;
            auto next=glm::mix(p,target,1.f-std::exp(-dt*(age<.24f?9.f:28.f)));
            move(s,obj,next);
            ci.tacticalAction=Action::CarryObject;ci.actionPhase01=std::min(age,1.f);
            ci.hasInteractTarget=true;ci.interactTargetW=next;
            ci.sprint=false;
        }
    }
};
}
