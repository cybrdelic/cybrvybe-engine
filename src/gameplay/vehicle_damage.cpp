#include "gameplay/vehicle_internal.hpp"

namespace aether {
namespace veh_detail {

// Cut the visible world-space panel before its animation group moves away.
// Entries that cannot be cut keep their original mesh and transform.
bool breakPanel(Scene& scene,DestructionSystem* destruction,Scene::DynamicPropGroup& group,
                bool& broken,glm::vec3 point,glm::vec3 impulse,glm::vec3 velocity){
    if(!destruction || broken || group.entries.empty()) return false;
    const auto before=group.entries.size();
    std::erase_if(group.entries,[&](const auto& entry){
        const auto& reg=scene.registry();
        const auto& tf=reg.get<Transform>(entry.entity);
        const auto& mesh=scene.meshes()[reg.get<MeshRenderer>(entry.entity).meshId];
        if(std::abs(tf.scale.x*tf.scale.y*tf.scale.z)<1.e-12f) return false;
        const glm::vec3 p=glm::inverse(tf.matrix())*glm::vec4(point,1);
        const float reach=std::clamp(.38f+.22f*glm::length(impulse),.45f,1.35f);
        if(glm::length((p-glm::clamp(p,mesh.aabbMin,mesh.aabbMax))*tf.scale)>reach) return false;
        return destruction->fractureEntity(scene,entry.entity,point,impulse,velocity,true);
    });
    broken=group.entries.empty();
    return group.entries.size()!=before;
}
bool breakSide(Scene& scene,DestructionSystem* destruction,DrivableVehicle& v,bool left,
               glm::vec3 point,glm::vec3 impulse,glm::vec3 velocity){
    auto& pane=left?v.leftPane:v.rightPane;
    auto& flag=left?v.leftBroken:v.rightBroken;
    if(flag) return false;
    if(pane.entries.empty()) return breakPanel(scene,destruction,v.glassSideGroup,v.sideGlassBroken,point,impulse,velocity);
    return breakPanel(scene,destruction,pane,flag,point,impulse,velocity);
}
// Deform the actual outer panel in world metres. Transport normals through
// the inverse transpose of the displacement gradient, preserving authored seams.
void dentPanels(Scene& scene,DrivableVehicle& v,glm::vec3 at,glm::vec3 inward,float depth,float radius){
    if(v.sharedMeshInstance || v.trafficDir!=0 || depth<=0 || glm::length(inward)<.01f) return;
    const auto push=glm::normalize(inward)*std::min(depth,.24f*radius);
    for(auto* group:{&v.bodyGroup,&v.frontCrushGroup,&v.rearCrushGroup,&v.doorFLGroup,&v.doorFRGroup}){
        for(const auto& entry:group->entries){
            auto& reg=scene.registry();
            auto& m=scene.meshes()[reg.get<MeshRenderer>(entry.entity).meshId];
            if(!m.dynamic) continue;
            {
                auto& tf=reg.get<Transform>(entry.entity);
                glm::vec3 local=glm::inverse(tf.matrix())*glm::vec4(at,1);
                if(glm::length((glm::clamp(local,m.aabbMin,m.aabbMax)-local)*tf.scale)>radius) continue;
            }
            const auto world=reg.get<Transform>(entry.entity).matrix();
            const auto linear=glm::mat3(world);
            if(std::abs(glm::determinant(linear))<1e-12f) continue;
            const auto scale=glm::vec3(glm::length(linear[0]),glm::length(linear[1]),glm::length(linear[2]));
            auto& panel=v.panels[reg.get<MeshRenderer>(entry.entity).meshId];
            if(panel.rest.empty()) panel.bind(m,scale);
            panel.impact(glm::vec3(glm::inverse(world)*glm::vec4(at,1))*panel.scale,
                         (glm::inverse(linear)*push)*panel.scale,radius);
        }
    }
}

void stressDoor(Scene& scene,DrivableVehicle& v,bool left,float severity,glm::vec3 point,glm::vec3 normal,glm::vec3 velocity){
    auto& group=left?v.doorFLGroup:v.doorFRGroup;
    int k=left?0:1;
    if(group.entries.empty() || severity<.43f) return;
    auto& piece=v.released[k];
    v.hingeWear[k]+=severity*severity*1.27f;
    if(v.hingeWear[k]<1 || !piece.parts.entries.empty()) return;
    glm::vec3 lo(1e5f),hi(-1e5f);
    // Fit support points to the actual assembled door in its hinge frame.
    for(auto& entry:group.entries){
        const auto& m=scene.meshes()[scene.registry().get<MeshRenderer>(entry.entity).meshId];
        for(size_t i=0;i<m.positionCount();++i){
            auto x=glm::vec3(entry.localMatrix*glm::vec4(m.positionAt(i),1));
            lo=glm::min(lo,x);hi=glm::max(hi,x);
            if(i%std::max<size_t>(1,m.positionCount()/32)==0) piece.samples.push_back(x);
        }
    }
    if(piece.samples.empty()) return;
    piece.center=.5f*(lo+hi);
    piece.pos=glm::vec3(group.rootMatrix*glm::vec4(piece.center,1));
    piece.basis=glm::mat3(group.rootMatrix);
    piece.velocity=velocity-normal*2.1f+glm::vec3(0,1.4f,0);
    piece.omega=glm::cross(point-piece.pos,-normal*3.f)+glm::vec3(1,0,.7f);
    piece.parts=std::move(group);
    group={};
    auto& pane=left?v.leftPane:v.rightPane;
    if(!(left?v.leftBroken:v.rightBroken))
        piece.parts.entries.insert(piece.parts.entries.end(),pane.entries.begin(),pane.entries.end());
    pane.entries.clear();
}
void stressBumper(Scene& scene, DrivableVehicle& v, bool front, float severity, glm::vec3 point, glm::vec3 normal, glm::vec3 velocity) {
    auto& group = front ? v.frontCrushGroup : v.rearCrushGroup;
    const int k = front ? 2 : 3;
    if (group.entries.empty() || severity < 0.48f) return;
    auto& piece = v.released[k];
    v.hingeWear[k] += severity * severity * 1.45f;
    if (v.hingeWear[k] < 1.0f || !piece.parts.entries.empty()) return;
    glm::vec3 lo(1e5f), hi(-1e5f);
    for (auto& entry : group.entries) {
        const auto& m = scene.meshes()[scene.registry().get<MeshRenderer>(entry.entity).meshId];
        for (size_t i = 0; i < m.positionCount(); ++i) {
            auto x = glm::vec3(entry.localMatrix * glm::vec4(m.positionAt(i), 1.0f));
            lo = glm::min(lo, x); hi = glm::max(hi, x);
            if (i % std::max<size_t>(1, m.positionCount() / 24) == 0) piece.samples.push_back(x);
        }
    }
    if (piece.samples.empty()) return;
    piece.center = 0.5f * (lo + hi);
    piece.pos = glm::vec3(group.rootMatrix * glm::vec4(piece.center, 1.0f));
    piece.basis = glm::mat3(group.rootMatrix);
    piece.velocity = velocity * 0.45f + normal * (1.8f + 2.4f * severity) + glm::vec3(0.f, 1.35f + severity, 0.f);
    piece.omega = glm::cross(point - piece.pos, normal * 3.5f) + glm::vec3(1.8f, 1.2f, -1.5f);
    piece.parts = std::move(group);
    group = {};
}
bool stepReleased(Scene& scene,const PhysicsWorld& physics,DrivableVehicle::Detached& d,float dt){
    if(d.parts.entries.empty() || d.asleep) return false;
    d.age+=dt;
    d.velocity.y-=9.81f*dt;
    const auto basisBefore=d.basis;
    const float speed=glm::length(d.velocity),w=glm::length(d.omega);
    if(w>1e-5f) d.basis=glm::mat3_cast(glm::angleAxis(w*dt,d.omega/w))*d.basis;
    auto dir=speed>.001f?d.velocity/speed:glm::vec3(0,-1,0);
    auto hit=physics.raycast(scene,d.pos,dir,2.5f+speed*dt,true,nullptr,0,false,false,false);
    const auto start=d.pos;
    d.pos+=d.velocity*dt;
    // Sweep actual extremal samples as the detached panel rotates. The centre
    // alone misses corner strikes on narrow railings and steps.
    std::array<float,6> supportExtent{};
    std::array<glm::vec3,6> tips{};
    for(auto point:d.samples){
        const auto rel=point-d.center;
        const auto p=d.basis*rel;
        for(int axis=0;axis<3;++axis){
            int side=2*axis+(p[axis]<0);
            if(std::abs(p[axis])>supportExtent[side]){
                supportExtent[side]=std::abs(p[axis]);tips[side]=rel;
            }
        }
    }
    float first=1.001f;
    for(int i=0;i<6;++i){
        if(!supportExtent[i])continue;
        const auto a=start+basisBefore*tips[i];
        const auto delta=d.pos+d.basis*tips[i]-a;
        const auto length=glm::length(delta);
        if(length<1.e-6f)continue;
        const auto n=delta/length;
        auto contact=physics.raycast(scene,a-.002f*n,n,length+.002f,true,nullptr,0,false,false,false);
        if(!contact.hit)continue;
        float t=std::max(0.f,contact.distance-.002f)/length;
        if(t<first){first=t;hit=contact;}
    }
    if(hit.hit){
        float depth=0;
        for(auto x:d.samples) depth=std::max(depth,glm::dot(hit.point-d.pos-d.basis*(x-d.center),hit.normal));
        if(depth>0){
            d.pos+=hit.normal*(depth+.003f);
            d.velocity-=hit.normal*(1.18f*std::min(0.f,glm::dot(d.velocity,hit.normal)));
            d.velocity*=.84f;d.omega*=.82f;
            if(hit.normal.y>.6f && glm::length(d.velocity)+glm::length(d.omega)<.14f) d.asleep=true;
        }
    }
    if(d.pos.y < -30 || (d.age>12 && d.pos.y < -5)){
        scene.setDynamicPropTransform(d.parts,glm::mat4(1),false,true);
        d.asleep=true;
        return true;
    }
    auto root=glm::translate(glm::mat4(1),d.pos)*glm::mat4(d.basis)*glm::translate(glm::mat4(1),-d.center);
    scene.setDynamicPropTransform(d.parts,root,d.pos.y>-30,true);
    return true;
}
// Keep grouped exterior paint and upholstery intact. Only separately authored
// brittle components contained in the cabin can leave their parent transform.
bool breakCabin(Scene& scene,DestructionSystem* debris,DrivableVehicle& v,
                       float severity,glm::vec3 impact,glm::vec3 impulse,glm::vec3 velocity){
    if(!debris || severity<.67f) return false;
    auto& r=scene.registry();
    return std::erase_if(v.bodyGroup.entries,[&](const auto& entry){
        auto meshId=r.get<MeshRenderer>(entry.entity).meshId;
        auto& m=scene.meshes()[meshId];
        if(!m.name.starts_with("Chassis_Body") ||
           !(m.name.ends_with("_lens") || m.name.ends_with("_glass") || m.name.ends_with(" smoke"))) return false;
        const auto lo=m.aabbMin,hi=m.aabbMax;
        if(lo.z<-.35f || hi.z>.86f || lo.y<.4f || hi.y>1.35f || glm::length(hi-lo)>1) return false;
        glm::vec3 point=r.get<Transform>(entry.entity).matrix()*glm::vec4((lo+hi)*.5f,1);
        if(glm::distance(point,impact)>.65f+severity)return false;
        if(!debris->fractureEntity(scene,entry.entity,impact,impulse,velocity,true)) return false;
        v.panels.erase(meshId);
        return true;
    })!=0;
}
void damageCorner(DrivableVehicle& v,glm::vec2 localHit,float sev){
    for(auto& wheel:v.wheels){
        const auto hub=wheel.restHubLocal;
        const float distance=glm::length(localHit-glm::vec2(hub.x,hub.z));
        const float exposure=1.f-handling::ramp(distance,.45f,1.55f);
        const float hit=exposure*sev;
        wheel.damperDamage=std::min(1.f,wheel.damperDamage+hit);
        const float yield=std::max(0.f,hit-.24f);
        const float side=hub.x>0?1.f:-1.f;
        wheel.toe=std::clamp(wheel.toe+side*yield*(localHit.y>=hub.z?-.135f:.135f),-.20f,.20f);
        wheel.camber=std::clamp(wheel.camber+side*yield*.27f,-.35f,.35f);
        wheel.springLoss=std::min(1.f,wheel.springLoss+yield*wheel.damperDamage*1.45f);
        if(wheel.springLoss>.8f) {wheel.punctured=true;wheel.leakRate=std::max(wheel.leakRate,130.f);}
    }
}

void resolvePairs(std::vector<DrivableVehicle>& cars,WeaponAudioEngine& audio,
                         void (*onDamage)(DrivableVehicle&,glm::vec2,glm::vec2,float,float,void*),
                         void* context){
  for(size_t selfIdx=0;selfIdx<cars.size();++selfIdx){
    auto& v=cars[selfIdx];
    const float c=std::cos(v.yaw), sn=std::sin(v.yaw);
    const glm::vec2 axA[2]={{c,-sn},{sn,c}};
    const float extA[2]={v.profile.width*.48f,v.profile.length*.5f};
    for(size_t j=selfIdx+1;j<cars.size();++j){
        const glm::vec2 cA(v.x,v.z);
        auto& o=cars[j];
        if(v.baseY+v.h>=o.baseY+o.h+o.profile.height ||
           o.baseY+o.h>=v.baseY+v.h+v.profile.height) continue;
        // Circumscribed horizontal bounds reject distant traffic before SAT.
        const float reach=extA[0]+extA[1]+o.profile.width*.5f+o.profile.length*.5f;
        if(std::abs(v.x-o.x)>reach || std::abs(v.z-o.z)>reach) continue;
        const f32 oC = std::cos(o.yaw), oS = std::sin(o.yaw);
        const glm::vec2 cB(o.x, o.z);
        const glm::vec2 axB[2] = { {oC, -oS}, {oS, oC} };
        const f32 extB[2] = { o.profile.width * 0.48f, o.profile.length * 0.50f };
        const glm::vec2 d = cA - cB;

        f32 minPen = 1e9f;
        glm::vec2 bestAxis(1.0f, 0.0f);
        bool separated = false;
        const glm::vec2 axes[4] = { axA[0], axA[1], axB[0], axB[1] };
        for (const glm::vec2& ax : axes) {
            const f32 rA = extA[0] * std::abs(glm::dot(ax, axA[0])) + extA[1] * std::abs(glm::dot(ax, axA[1]));
            const f32 rB = extB[0] * std::abs(glm::dot(ax, axB[0])) + extB[1] * std::abs(glm::dot(ax, axB[1]));
            const f32 dist = std::abs(glm::dot(d, ax));
            const f32 ov = (rA + rB) - dist;
            if (ov <= 0.0f) { separated = true; break; }
            if (ov < minPen) {
                minPen = ov;
                bestAxis = (glm::dot(d, ax) >= 0.0f) ? ax : -ax;
            }
        }
        if (!separated && minPen > 0.002f) {
            v.poseDirty=o.poseDirty=true;
            const float a=1/v.profile.mass,b=1/o.profile.mass;
            const auto correction=bestAxis*(minPen/(a+b));
            v.x+=correction.x*a; v.z+=correction.y*a;
            o.x-=correction.x*b; o.z-=correction.y*b;
            const auto rel=axA[0]*v.vx+axA[1]*v.vz-axB[0]*o.vx-axB[1]*o.vz;
            // A shared contact along the overlapping tangential interval
            // gives equal and opposite impulses even on an off-centre hit.
            const glm::vec2 tangent(-bestAxis.y,bestAxis.x);
            auto extent=[&](const glm::vec2* ax,const float* half){
                return half[0]*std::abs(glm::dot(ax[0],tangent))+half[1]*std::abs(glm::dot(ax[1],tangent));
            };
            const float ta=glm::dot(cA,tangent),tb=glm::dot(cB,tangent);
            const float ra=extent(axA,extA),rb=extent(axB,extB);
            const float contact=.5f*(std::max(ta-ra,tb-rb)+std::min(ta+ra,tb+rb));
            const float armA=contact-ta,armB=contact-tb;
            auto invYaw=[](const auto& p){
                const float l=p.wheelbase*.46f,w=p.track*.28f;
                return 1.f/(p.mass*(l*l+w*w));
            };
            const float ia=invYaw(v.profile),ib=invYaw(o.profile);
            const float closing=-(glm::dot(rel,bestAxis)+armA*v.dyaw-armB*o.dyaw);
            if(closing<=0) continue;
            // Use the same contact point on both separated hulls.
            const float armTA=extA[0]*std::abs(glm::dot(axA[0],bestAxis))+extA[1]*std::abs(glm::dot(axA[1],bestAxis));
            const float armTB=-extB[0]*std::abs(glm::dot(axB[0],bestAxis))-extB[1]*std::abs(glm::dot(axB[1],bestAxis));
            const auto response=vehicle_dynamics::collide(closing,glm::dot(rel,tangent)+armTA*v.dyaw-armTB*o.dyaw,
                a+b+ia*armA*armA+ib*armB*armB,a+b+ia*armTA*armTA+ib*armTB*armTB,
                ia*armA*armTA+ib*armB*armTB,.38f);
            const auto impulse=bestAxis*response.normal+tangent*response.tangent;
            v.dyaw+=(response.normal*armA+response.tangent*armTA)*ia;
            o.dyaw-=(response.normal*armB+response.tangent*armTB)*ib;
            const bool event=closing>2.2f && v.contactClock>=v.pairUntil[j];
            if(event) v.pairUntil[j]=v.contactClock+.25;
            const float hitY=.5f*(std::max(v.baseY+v.h,o.baseY+o.h)+
                std::min(v.baseY+v.h+v.profile.height,o.baseY+o.h+o.profile.height));
            auto apply=[&](DrivableVehicle& car,const glm::vec2* axes,glm::vec2 dv){
                const float side=glm::dot(dv,axes[0]),longitudinal=glm::dot(dv,axes[1]);
                car.vx+=side; car.vz+=longitudinal;
                if(!event) return;
                const float severity=std::clamp(glm::length(dv)/14.f,0.f,1.f);
                if(onDamage) {
                    const float width=car.profile.width*.48f, length=car.profile.length*.5f;
                    const auto n=glm::dot(dv,bestAxis)>0 ? bestAxis : -bestAxis;
                    const float normalExtent=width*std::abs(glm::dot(axes[0],n))+length*std::abs(glm::dot(axes[1],n));
                    const auto offset=tangent*(contact-glm::dot(glm::vec2(car.x,car.z),tangent))-n*normalExtent;
                    const glm::vec2 local(std::clamp(glm::dot(offset,axes[0]),-width,width),
                                          std::clamp(glm::dot(offset,axes[1]),-length,length));
                    onDamage(car,local,n,severity,hitY,context);
                }
                car.damage01=std::min(1.f,car.damage01+.35f*severity);
                car.alignmentError=std::clamp(car.alignmentError+.002f*side,-.045f,.045f);
                auto& crush=longitudinal<0?car.frontCrush01:car.rearCrush01;
                crush=std::min(1.f,crush+.035f*std::abs(longitudinal));
            };
            apply(v,axA,impulse*a);
            apply(o,axB,-impulse*b);
            if(event) audio.playCarCrash(std::min(1.f,closing/14.f));
        }
    }
  }
}

} // namespace veh_detail

using namespace veh_detail;

void VehicleManager::solveVehicleObstaclesAndCrashes(DrivableVehicle& v, glm::vec3 previous,
                                                     Scene& scene, const PhysicsWorld& physics,
                                                     WeaponAudioEngine& audio, DestructionSystem* destruction) {
    const f32 speed = std::hypot(v.vx, v.vz);
    if (speed < 0.05f && std::abs(v.dyaw) < 0.02f) return;

    const f32 c = std::cos(v.yaw);
    const f32 sn = std::sin(v.yaw);
    const glm::vec3 fwdW(sn, 0.0f, c);
    const glm::vec3 leftW(c, 0.0f, -sn);

    const f32 halfL = v.profile.length * 0.50f;
    const f32 halfW = v.profile.width * 0.48f;

    auto applyCrashImpulse = [&](Entity obstacle,const glm::vec3& hitPt, const glm::vec3& hitN, f32 penDepth, bool isFront, bool isRear) {
        // Push chassis cleanly out of wall/obstacle
        v.x += hitN.x * penDepth;
        v.z += hitN.z * penDepth;

        const glm::vec3 velW = leftW * v.vx + fwdW * v.vz;
        const f32 vNorm = glm::dot(velW, hitN);
        const glm::vec3 rArm = hitPt - glm::vec3(v.x,v.baseY+v.h+.58f,v.z);
        const f32 crossY = rArm.z * hitN.x - rArm.x * hitN.z;
        const float longitudinal=v.profile.wheelbase*.46f, transverse=v.profile.track*.28f;
        const float radiusSq=longitudinal*longitudinal+transverse*transverse;
        const float impactSpd=-(vNorm+crossY*v.dyaw);
        const glm::vec3 tangent(-hitN.z,0,hitN.x);
        const float armT=-glm::dot(rArm,hitN);
        const auto j=vehicle_dynamics::collide(impactSpd,glm::dot(velW,tangent)+armT*v.dyaw,
            1+crossY*crossY/radiusSq,1+armT*armT/radiusSq,crossY*armT/radiusSq,.46f);
        if(j.normal<=0) return;
        const glm::vec3 newVelW=velW+hitN*j.normal+tangent*j.tangent;
        v.vx=glm::dot(newVelW,leftW);
        v.vz=glm::dot(newVelW,fwdW);
        v.dyaw+=(crossY*j.normal+armT*j.tangent)/radiusSq;
        // Pitch & roll suspension shock from collision (+dp pitches nose DOWN on frontal hit!)
        v.dp += (isFront ? +1.0f : (isRear ? -1.0f : 0.0f)) * std::min(impactSpd * 0.18f, 2.2f);
        v.dr += glm::dot(hitN, leftW) * std::min(impactSpd * 0.22f, 2.4f);

        if (impactSpd > 2.2f) {
            const int side=isFront?0:isRear?1:glm::dot(hitN,leftW)>0?2:3;
            auto* slot=&v.recent.front();
            for(auto& contact:v.recent){
                if(contact.obstacle==obstacle && contact.side==side && contact.until>v.contactClock)return;
                if(contact.until<slot->until)slot=&contact;
            }
            *slot={obstacle,side,v.contactClock+.25};
            syncVehicleTransforms(scene,v);
            const f32 sev = std::clamp((impactSpd - 2.0f) / 14.0f, 0.1f, 1.0f);
            v.damage01 = std::clamp(v.damage01 + sev * 0.35f, 0.0f, 1.0f);
            v.alignmentError=std::clamp(v.alignmentError+glm::dot(hitN,leftW)*sev*.035f,-.045f,.045f);
            if (isFront) v.frontCrush01 = std::clamp(v.frontCrush01 + sev * 0.55f, 0.0f, 1.0f);
            if (isRear)  v.rearCrush01  = std::clamp(v.rearCrush01  + sev * 0.55f, 0.0f, 1.0f);
            if (destruction && sev > 0.2f) {
                destruction->onVehicleStructuralImpact(scene, obstacle, hitPt, hitN, -hitN * (sev * 6.f),
                                                       impactSpd, v.profile.mass, &audio);
            }
            dentPanels(scene,v,hitPt,hitN,.17f*sev,.52f+.55f*sev);
            damageCorner(v,glm::vec2(glm::dot(rArm,leftW),glm::dot(rArm,fwdW)),sev);
            audio.playCarCrash(sev);

            const auto shock=hitN*(sev*4.f);
            bool cracked=breakCabin(scene,destruction,v,sev,hitPt,shock,newVelW);
            if(isFront && sev>.32f) cracked|=breakPanel(scene,destruction,v.lightsHeadGroup,v.headLightsBroken,hitPt,shock,newVelW);
            if(isFront && sev>.55f) cracked|=breakPanel(scene,destruction,v.glassWindshieldGroup,v.windshieldBroken,hitPt,shock,newVelW);
            if(isFront) stressBumper(scene, v, true, sev, hitPt, hitN, newVelW);
            if(isRear && sev>.35f) cracked|=breakPanel(scene,destruction,v.lightsTailGroup,v.tailLightsBroken,hitPt,shock,newVelW);
            if(isRear && sev>.55f) cracked|=breakPanel(scene,destruction,v.glassRearGroup,v.rearGlassBroken,hitPt,shock,newVelW);
            if(isRear) stressBumper(scene, v, false, sev, hitPt, hitN, newVelW);
            if(!isFront && !isRear && sev>.5f) cracked|=breakSide(scene,destruction,v,glm::dot(rArm,leftW)>0,hitPt,shock,newVelW);
            if(!isFront && !isRear) stressDoor(scene,v,glm::dot(rArm,leftW)>0,sev,hitPt,hitN,newVelW);
            // Real crash sparks & concrete/plaster impact dust bursts (zero fastDryRR penalty!)
            scene.tireTraces.emitSparkBurst(hitPt, hitN, newVelW, sev);
            if (sev > 0.28f) scene.tireTraces.emitDustOrSteam(hitPt + hitN * 0.15f, hitN * 1.2f + glm::vec3(0.f, 0.65f, 0.f), sev * 0.85f, false);
            if(cracked) audio.playGlassShatter(2.5f);
        }
    };

    const float nose=halfL-.25f*v.frontCrush01, tail=halfL-.25f*v.rearCrush01;
    const float high=std::clamp(v.profile.height*.8f,.95f,1.55f),low=.22f;
    const auto offset=fwdW*((nose-tail)*.5f)+glm::vec3(0,(high+low)*.5f,0);
    const glm::vec3 half(halfW,(high-low)*.5f,(nose+tail)*.5f);
    for(int pass=0;pass<3;++pass){
        glm::vec3 target(v.x,v.baseY+v.h,v.z);
        auto hit=physics.sweepVehicle(scene,previous+offset,target+offset,leftW,half);
        if(!hit.hit)break;
        float longitudinal=glm::dot(hit.point-target,fwdW);
        applyCrashImpulse(hit.entity,hit.point,hit.normal,hit.penetration+.001f,
                          longitudinal>nose*.67f,longitudinal<-tail*.67f);
        previous={v.x,v.baseY+v.h,v.z};
    }

}

VehicleRayHit VehicleManager::raycastVehicles(const glm::vec3& origin, const glm::vec3& dir, f32 maxDist) const {
    VehicleRayHit best{};
    best.distance = maxDist;
    for (std::size_t i = 0; i < m_vehicles.size(); ++i) {
        const auto& v = m_vehicles[i];
        const glm::vec3 roL = glm::vec3(v.currentInvWorldMatrix * glm::vec4(origin, 1.0f));
        const glm::vec3 rdL = glm::normalize(glm::vec3(v.currentInvWorldMatrix * glm::vec4(dir, 0.0f)));
        const f32 hTot = std::max(0.6f, v.boundsMaxLocal.y - v.boundsMinLocal.y);
        const bool isWillys = (v.profile.kind == 2u);

        struct SubBox { glm::vec3 bmin; glm::vec3 bmax; int fixedWheel; };
        const SubBox boxes[7] = {
            // Lower body / bumpers / sills
            {{v.boundsMinLocal.x, v.boundsMinLocal.y, v.boundsMinLocal.z},
             {v.boundsMaxLocal.x, v.boundsMinLocal.y + hTot * 0.48f, v.boundsMaxLocal.z}, -1},
            // Hood / beltline / rear deck
            {{v.boundsMinLocal.x * 0.93f, v.boundsMinLocal.y + hTot * 0.42f, v.boundsMinLocal.z * 0.97f},
             {v.boundsMaxLocal.x * 0.93f, v.boundsMinLocal.y + hTot * 0.65f, v.boundsMaxLocal.z * 0.96f}, -1},
            // Cabin greenhouse (Willys only has upright windshield frame)
            {{v.boundsMinLocal.x * 0.80f, v.boundsMinLocal.y + hTot * 0.56f, isWillys ? 0.10f : (v.boundsMinLocal.z * 0.68f)},
             {v.boundsMaxLocal.x * 0.80f, v.boundsMaxLocal.y,                 isWillys ? 0.56f : (v.boundsMaxLocal.z * 0.44f)}, -1},
            // 4 Anatomical wheels/tires
            {v.wheels[0].restHubLocal - glm::vec3(0.18f, v.wheels[0].radius, v.wheels[0].radius),
             v.wheels[0].restHubLocal + glm::vec3(0.18f, v.wheels[0].radius, v.wheels[0].radius), 0},
            {v.wheels[1].restHubLocal - glm::vec3(0.18f, v.wheels[1].radius, v.wheels[1].radius),
             v.wheels[1].restHubLocal + glm::vec3(0.18f, v.wheels[1].radius, v.wheels[1].radius), 1},
            {v.wheels[2].restHubLocal - glm::vec3(0.18f, v.wheels[2].radius, v.wheels[2].radius),
             v.wheels[2].restHubLocal + glm::vec3(0.18f, v.wheels[2].radius, v.wheels[2].radius), 2},
            {v.wheels[3].restHubLocal - glm::vec3(0.18f, v.wheels[3].radius, v.wheels[3].radius),
             v.wheels[3].restHubLocal + glm::vec3(0.18f, v.wheels[3].radius, v.wheels[3].radius), 3},
        };

        for (int bi = 0; bi < 7; ++bi) {
            f32 tHit = 0.0f;
            glm::vec3 nL(0.0f, 1.0f, 0.0f);
            if (!rayBoxIntersect(roL, rdL, boxes[bi].bmin, boxes[bi].bmax, best.distance, tHit, nL)) continue;
            const glm::vec3 ptL = roL + rdL * tHit;
            const glm::vec3 ptW = glm::vec3(v.currentWorldMatrix * glm::vec4(ptL, 1.0f));
            const f32 dW = glm::distance(origin, ptW);
            if (dW >= best.distance) continue;

            u8 partKind = 0;
            if (boxes[bi].fixedWheel >= 0) {
                partKind = static_cast<u8>(6 + boxes[bi].fixedWheel);
            } else {
                const f32 hFrac = (ptL.y - v.boundsMinLocal.y) / hTot;
                if (bi == 2 && hFrac > 0.56f && ptL.z > 0.12f && std::abs(nL.x)<.5f) {
                    if (v.windshieldBroken) continue; // Let bullets pass through already-shattered windshield
                    partKind = 1;
                } else if (!isWillys && bi == 2 && hFrac > 0.54f && std::abs(ptL.x) > v.boundsMaxLocal.x * 0.62f) {
                    if (ptL.x>0 ? v.leftBroken || (v.leftPane.entries.empty() && v.sideGlassBroken) : v.rightBroken || (v.rightPane.entries.empty() && v.sideGlassBroken)) continue;
                    partKind = 2;
                } else if (!isWillys && bi == 2 && hFrac > 0.56f && ptL.z < -0.35f) {
                    if (v.rearGlassBroken) continue;
                    partKind = 3;
                } else if (ptL.z > v.boundsMaxLocal.z - 0.35f && hFrac > 0.28f && hFrac < 0.62f) {
                    if (v.headLightsBroken) continue;
                    partKind = 4;
                } else if (ptL.z < v.boundsMinLocal.z + 0.35f && hFrac > 0.32f && hFrac < 0.68f) {
                    if (v.tailLightsBroken) continue;
                    partKind = 5;
                }
            }

            best.hit = true;
            best.vehicleIndex = static_cast<i32>(i);
            best.distance = dW;
            best.point = ptW;
            best.normal = glm::normalize(glm::mat3(v.currentWorldMatrix) * nL);
            best.partKind = partKind;
        }
    }
    return best;
}

void VehicleManager::onBulletHitVehicle(const VehicleRayHit& hit,
                                        const glm::vec3& rayDir,
                                        u8 weaponType,
                                        Scene& scene,
                                        WeaponAudioEngine& audio,
                                        DestructionSystem* destruction) {
    if (!hit.hit || hit.vehicleIndex < 0 || static_cast<std::size_t>(hit.vehicleIndex) >= m_vehicles.size()) return;
    auto& v = m_vehicles[static_cast<std::size_t>(hit.vehicleIndex)];
    // Physically scaled suspension rock on a ~1,600-1,900 kg car (subtle crisp shock impulse, never cartoon heave!)
    const f32 kick = (weaponType == 2u) ? 0.11f : ((weaponType == 3u) ? 0.040f : 0.065f);

    const glm::vec3 leftW(std::cos(v.yaw), 0.0f, -std::sin(v.yaw));
    const glm::vec3 fwdW(std::sin(v.yaw), 0.0f, std::cos(v.yaw));
    v.dr += glm::dot(rayDir, leftW) * kick;
    v.dp -= glm::dot(rayDir, fwdW) * kick * 0.65f;
    v.dh -= kick * 0.03f;
    v.damage01 = std::clamp(v.damage01 + 0.025f, 0.0f, 1.0f);

    if (hit.partKind >= 6 && hit.partKind <= 9) {
        // Shot a tire -> BLOW OUT TIRE with air hiss & drop corner onto flat rim!
        auto& w = v.wheels[hit.partKind - 6];
        if (!w.punctured) {
            w.punctured = true;
            w.leakRate = 520.0f;
            audio.playMaterialImpact(4u, hit.distance); // TirePop!
        }
        return;
    }
    const auto inherited=leftW*v.vx+fwdW*v.vz;
    auto panel=[&](auto& group,bool& broken){
        return breakPanel(scene,destruction,group,broken,hit.point,rayDir*2.4f,inherited);
    };
    bool cracked=false;
    switch(hit.partKind){
        case 1: cracked=panel(v.glassWindshieldGroup,v.windshieldBroken); break;
        case 2: cracked=breakSide(scene,destruction,v,glm::dot(hit.point-glm::vec3(v.x,0,v.z),leftW)>0,
                                  hit.point,rayDir*2.4f,inherited); break;
        case 3: cracked=panel(v.glassRearGroup,v.rearGlassBroken); break;
        case 4: cracked=panel(v.lightsHeadGroup,v.headLightsBroken); break;
        case 5: cracked=panel(v.lightsTailGroup,v.tailLightsBroken); break;
    }
    if(hit.partKind==0) {
        const f32 sparkSev = (weaponType == 2u) ? 0.90f : ((weaponType == 3u) ? 0.48f : 0.68f);
        scene.tireTraces.emitSparkBurst(hit.point, hit.normal, -rayDir * 2.5f, sparkSev);
        if (destruction) {
            const f32 craterR = (weaponType == 2u) ? 0.036f : ((weaponType == 3u) ? 0.018f : 0.024f);
            destruction->placeVehicleBulletDecal(scene, hit.vehicleIndex, v.currentInvWorldMatrix, hit.point, hit.normal, craterR);
        }
        // Only dent dedicated drivable vehicles (NEVER deform shared AI traffic templates across instances!)
        if (!v.sharedMeshInstance) {
            dentPanels(scene,v,hit.point,-hit.normal,.017f,.16f);
        }
    }
    if(cracked) audio.playGlassShatter(hit.distance);
    else audio.playMaterialImpact(2u,hit.distance);
}

void VehicleManager::resolveCharacterCollision(glm::vec3& playerPos, glm::vec3& playerVel, f32 radius) const {
    if (m_phase != SeatPhase::OnFoot) return;
    for (const auto& v : m_vehicles) {
        const glm::vec3 pL = glm::vec3(v.currentInvWorldMatrix * glm::vec4(playerPos, 1.0f));
        if (pL.y > v.boundsMaxLocal.y + 0.15f || pL.y + 1.75f < v.boundsMinLocal.y) continue;
        const f32 ex = std::max(std::abs(v.boundsMinLocal.x), std::abs(v.boundsMaxLocal.x)) + radius;
        const f32 ez = std::max(std::abs(v.boundsMinLocal.z), std::abs(v.boundsMaxLocal.z)) + radius;
        const f32 dx = ex - std::abs(pL.x);
        const f32 dz = ez - std::abs(pL.z);
        if (dx > 0.0f && dz > 0.0f) {
            glm::vec3 pushL(0.0f);
            if (dx < dz) pushL.x = (pL.x >= 0.0f) ? dx : -dx;
            else         pushL.z = (pL.z >= 0.0f) ? dz : -dz;
            const glm::vec3 pushW = glm::mat3(v.currentWorldMatrix) * pushL;
            playerPos.x += pushW.x;
            playerPos.z += pushW.z;
            const glm::vec3 nW = glm::normalize(glm::vec3(pushW.x, 0.0f, pushW.z) + glm::vec3(1e-6f));
            const f32 vn = glm::dot(glm::vec3(playerVel.x, 0.0f, playerVel.z), nW);
            if (vn < 0.0f) {
                playerVel.x -= nW.x * vn;
                playerVel.z -= nW.z * vn;
            }
        }
    }
}

} // namespace aether
