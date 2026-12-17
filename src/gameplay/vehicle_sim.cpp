#include "gameplay/vehicle_internal.hpp"

namespace aether {
namespace veh_detail {
f32 lookupCurve(const std::vector<std::pair<f32, f32>>& curve, f32 x) {
    if (curve.empty()) return 0.0f;
    if (x <= curve.front().first) return curve.front().second;
    for (std::size_t i = 1; i < curve.size(); ++i) {
        const auto [x0, y0] = curve[i - 1];
        const auto [x1, y1] = curve[i];
        if (x <= x1) {
            const f32 t = std::clamp((x - x0) / std::max(1e-4f, x1 - x0), 0.0f, 1.0f);
            return y0 + (y1 - y0) * t;
        }
    }
    return curve.back().second;
}

f32 wrapAngle(f32 a) {
    while (a >  3.14159265f) a -= 6.28318531f;
    while (a < -3.14159265f) a += 6.28318531f;
    return a;
}

bool rayBoxIntersect(const glm::vec3& ro, const glm::vec3& rd, const glm::vec3& bmin, const glm::vec3& bmax,
                     f32 maxDist, f32& outT, glm::vec3& outNormal) {
    f32 tmin = 0.001f;
    f32 tmax = maxDist;
    int hitAxis = -1;
    f32 hitSign = 1.0f;
    for (int a = 0; a < 3; ++a) {
        const f32 d = rd[a];
        if (std::abs(d) < 1e-7f) {
            if (ro[a] < bmin[a] || ro[a] > bmax[a]) return false;
        } else {
            f32 inv = 1.0f / d;
            f32 t0 = (bmin[a] - ro[a]) * inv;
            f32 t1 = (bmax[a] - ro[a]) * inv;
            f32 s = -1.0f;
            if (t0 > t1) { std::swap(t0, t1); s = 1.0f; }
            if (t0 > tmin) {
                tmin = t0;
                hitAxis = a;
                hitSign = s;
            }
            tmax = std::min(tmax, t1);
            if (tmin > tmax) return false;
        }
    }
    if (hitAxis < 0) return false;
    outT = tmin;
    outNormal = glm::vec3(0.0f);
    outNormal[hitAxis] = hitSign;
    return true;
}

} // namespace veh_detail

using namespace veh_detail;

void VehicleManager::clear() {
    m_vehicles.clear();
    m_sharedTemplates.clear();
    m_cachedObbs.clear();
    walkers.clear();
    m_phase = SeatPhase::OnFoot;
    m_activeIdx = -1;
    m_listenerDistance=-1.f;
    m_chaseInit = m_rearView = m_inCockpit = false;
    m_followRate=m_manualLook=m_viewTransition=0;
    m_cachedAudio = {};
}

bool VehicleManager::loadOneVehicle(Scene& scene, const PhysicsWorld& physics, const VehicleProfile& prof, glm::vec3 spawnXZ, f32 spawnYawRad, bool sharedTraffic) {
    namespace fs = std::filesystem;
    const std::size_t beforeEntities = scene.registry().view<MeshRenderer>().size();
    const bool useTemplate = sharedTraffic && m_sharedTemplates.contains(prof.id) && !m_sharedTemplates[prof.id].empty();
    if (useTemplate) {
        auto& reg = scene.registry();
        for (const auto& tp : m_sharedTemplates[prof.id]) {
            Entity e = reg.create();
            Transform tf{};
            tf.position = glm::vec3(tp.localM[3]);
            glm::vec3 sx(glm::length(glm::vec3(tp.localM[0])),
                         glm::length(glm::vec3(tp.localM[1])),
                         glm::length(glm::vec3(tp.localM[2])));
            tf.scale = sx;
            glm::mat3 rotM(
                sx.x > 1e-6f ? glm::vec3(tp.localM[0]) / sx.x : glm::vec3(1,0,0),
                sx.y > 1e-6f ? glm::vec3(tp.localM[1]) / sx.y : glm::vec3(0,1,0),
                sx.z > 1e-6f ? glm::vec3(tp.localM[2]) / sx.z : glm::vec3(0,0,1));
            tf.rotation = glm::normalize(glm::quat_cast(rotM));
            reg.emplace<Transform>(e, tf);
            reg.emplace<PrevTransform>(e, PrevTransform{tp.localM});
            reg.emplace<MeshRenderer>(e, MeshRenderer{tp.meshId, tp.materialId, true, true, true, true});
        }
    } else {
        const fs::path repoRoot = fs::path(AETHER_SHADER_DIR).parent_path();
        const fs::path fileName = fs::path(prof.glbRelPath).filename();
        fs::path glbPath;
        if (const IWorldModule* wm = scene.activeWorldModule()) {
            const fs::path worldResolved = wm->resolveWorldAsset(std::string("vehicles/") + fileName.string());
            if (!worldResolved.empty() && fs::is_regular_file(worldResolved)) {
                glbPath = worldResolved;
            }
        }
        if (glbPath.empty()) {
            const fs::path cwdRel = fs::path(prof.glbRelPath);
            const fs::path repoRel = repoRoot / prof.glbRelPath;
            if (fs::is_regular_file(cwdRel)) glbPath = cwdRel;
            else if (fs::is_regular_file(repoRel)) glbPath = repoRel;
        }
        if (glbPath.empty() || !fs::is_regular_file(glbPath)) {
            AETHER_WARN("VehicleSim", "Vehicle GLB missing: %s", prof.glbRelPath.c_str());
            return false;
        }

        const std::size_t beforeMats = scene.materials().size();

        GltfImportOptions opt{};
        opt.authoredMaterialsOnly = true;
        opt.autoPlayAnimations = false;
        if (!loadGltfScene(glbPath.string(), scene, glm::vec3(0.0f), 1.0f, opt)) {
            AETHER_WARN("VehicleSim", "Failed to load vehicle GLB: %s", glbPath.string().c_str());
            return false;
        }

        // Calibrate newly added vehicle PBR materials (glossy clearcoat automotive paint, transparent glass, staticAlpha=0()!)
        for (std::size_t mi = beforeMats; mi < scene.materials().size(); ++mi) {
        auto& mat = scene.materials()[mi];
        mat.gpu.gltfAlphaMode = 1u; // Strictly opaque fast-path (staticAlpha=0(), blend=0()!)
        mat.gpu.gltfAlphaFactor = 1.0f;
        mat.gpu.baseColor.a = 1.0f;
        mat.gpu.emissive = glm::vec4(0.0f); // 0 emissive tris on open-world fast-path!
        mat.gpu.subsurfaceColor.a = 0.0f;
        mat.gpu.proceduralType = 0u;
        mat.gpu.transmission = 0.0f;
        const std::string& mn = mat.name;
        // The GLB group describes articulation, not the finish. A tail assembly
        // contains separate optical, metal, indicator and reflector materials.
        std::string_view finish=mn;
        if(const auto split=finish.rfind("__");split!=std::string_view::npos)
            finish.remove_prefix(split+2);
        if(finish.starts_with("XA30 "))finish.remove_prefix(5);
        auto& g=mat.gpu;
        auto tag=[&](u32 id){g.gltfAuthored=(g.gltfAuthored&~0xff00u)|1u|(id<<8);};
        const bool window=finish=="glass" || finish=="glass.001";
        const bool lens=finish=="polycarbonate" || finish=="lens";
        const bool ruby=finish=="ruby" || finish=="stop" || finish=="prism" ||
                        finish=="Garnet lens" || finish=="Brake light" ||
                        (finish=="red" && mn.starts_with("Lights_Tail"));
        if(mn.starts_with("Filament") && mn.size()>8 && mn[8]>='0' && mn[8]<='7'){
            const unsigned channel=unsigned(mn[8]-'0');
            tag(31u+channel);
            // Optical family lives outside the shared low-byte flags and material tag.
            g.gltfAuthored=(g.gltfAuthored&~0x70000u)|((prof.kind&7u)<<16);
            // Refracted and reflected hits can skip primary optical shading.
            // Give the lens its actual pigment even along these cheaper rays.
            if(channel==1 || channel==2)
                g.baseColor=glm::vec4(channel==2?.48f:.19f,.0016f,.0007f,1.f);
            else if(channel>=4)
                g.baseColor=glm::vec4(.62f,.092f,.001f,1.f);
            else
                g.baseColor=glm::vec4(prof.kind==2 ? glm::vec3(.70f,.56f,.37f) : glm::vec3(.61f,.57f,.49f),1.f);
            g.roughness=channel==0?.165f:.22f;
        } else if(window || lens) {
            const bool rear=mn.starts_with("Glass_Rear") || mn.starts_with("Glass_Side");
            const bool privacy=prof.kind==4 || (prof.kind==1 && rear);
            const bool jeepShield=(prof.kind==2 && !lens);
            g.transmission=jeepShield ? .78f : .92f;
            g.ior=lens?1.585f:(jeepShield?1.54f:1.52f);
            g.roughness=lens?.042f:(jeepShield?.034f:.024f);
            g.metallic=0.f;
            g.baseColor=lens?glm::vec4(.984f,.982f,.967f,1.f):
                        jeepShield?glm::vec4(.68f,.78f,.76f,1.f):
                        privacy?glm::vec4(.46f,.54f,.58f,1.f):
                        glm::vec4(.82f,.90f,.89f,1.f);
            tag(29);
        } else if(finish=="paint" || finish=="mica"){
            if(prof.kind==2){
                // Pigmented enamel is dielectric, including painted steel rims.
                g.metallic=0.f;
                g.roughness=.57f;
                g.clearcoat=.025f;
                g.clearcoatRoughness=.42f;
                tag(28);
            }else{
                const bool solid=prof.kind==0;
                // Showroom crimson pigment under a crisp mirror-clear automotive urethane clearcoat!
                if(solid) g.baseColor=glm::vec4(.310f,.0032f,.0018f,1.f);
                // The XA30 is pigmented pearl white. The substrate is mostly
                // diffuse. A separate clear layer carries the sky reflection.
                const bool pearl=prof.kind==1;
                if(pearl) g.baseColor=glm::vec4(.585f,.592f,.572f,1.f);
                g.metallic=pearl?.085f:(solid?.04f:.48f);
                // Crisp automotive clearcoat reflection (replaces cloudy 0.141 clearcoat roughness!)
                g.roughness=pearl?.26f:(solid?.095f:.24f);
                g.clearcoat=1.f;
                g.clearcoatRoughness=pearl?.044f:(solid?.032f:.036f);
                // IDs 24 through 26 are reserved for primary optical surfaces.
                tag(39);
            }
        } else if(ruby || finish=="amber" || finish=="signal" || finish=="ice" ||
                  finish=="crown" || finish.starts_with("Indicator.")){
            // Keep the actual molded pigment, including clear reversing optics.
            g.metallic=.025f;
            g.roughness=std::clamp(g.roughness,.105f,.20f);
            g.clearcoat=.78f;
            g.clearcoatRoughness=.072f;
        } else if(finish=="plate_letter"){
            g.baseColor=glm::vec4(.84f,.85f,.86f,1.f);
            g.roughness=.35f;g.metallic=.12f;
        } else if(finish=="rubber" || finish=="tyre" || finish=="tire" || finish=="tread"){
            g.roughness=std::clamp(g.roughness,.68f,.86f);
            g.metallic=0.f;
            if(mn.starts_with("Wheel_") || finish=="tyre" || mn.starts_with("Graphite rubber"))tag(30);
        }
        } // end material calibration loop
    } // end if (useTemplate) else

    if (!useTemplate && !sharedTraffic) {
        const auto& snapView = scene.registry().view<MeshRenderer>();
        auto& tpl = m_sharedTemplates[prof.id];
        tpl.clear();
        tpl.reserve(snapView.size() - beforeEntities);
        for (std::size_t i = beforeEntities; i < snapView.size(); ++i) {
            Entity e = snapView[i];
            if (!scene.registry().has<MeshRenderer>(e)) continue;
            const auto& mr = scene.registry().get<MeshRenderer>(e);
            const glm::mat4 locM = scene.registry().has<Transform>(e) ? scene.registry().get<Transform>(e).matrix() : glm::mat4(1.0f);
            tpl.push_back({mr.meshId, mr.materialId, locM});
        }
    }

    DrivableVehicle v{};
    v.profile = prof;
    v.sharedMeshInstance = sharedTraffic;
    v.rpm = prof.idleRPM;
    v.cgOffset = (prof.frontFraction - 0.5f) * prof.wheelbase;
    v.driveFront = prof.frontDriveMax;
    v.x = spawnXZ.x;
    v.z = spawnXZ.z;
    v.yaw = spawnYawRad;

    // Ground snap on any road or undulating terrain (cast slightly above hint height first to stay below tree canopies/overhangs!)
    PhysicsRayHit g0 = physics.raycast(scene, {v.x, spawnXZ.y + 3.0f, v.z}, {0.0f, -1.0f, 0.0f}, 8.0f, true);
    if (!g0.hit) {
        g0 = physics.raycast(scene, {v.x, spawnXZ.y + 24.0f, v.z}, {0.0f, -1.0f, 0.0f}, 60.0f, true);
    }
    v.baseY = g0.hit ? g0.point.y : ((std::abs(spawnXZ.y) > 1e-4f) ? spawnXZ.y : -0.44f);

    // Partition all spawned entities into clean articulated groups!
    const auto& view = scene.registry().view<MeshRenderer>();
    glm::vec3 wheelPivotAccum[4]{};
    u32 wheelPivotCnt[4]{};
    glm::vec3 doorFLPivotAccum{0.0f}; u32 doorFLCnt = 0;
    glm::vec3 doorFRPivotAccum{0.0f}; u32 doorFRCnt = 0;
    glm::vec3 steerPivotAccum{0.0f};  u32 steerCnt = 0;
    f32 wheelRadMax[4] = {}; 
    std::vector<float> tread[4];
    glm::vec3 sole[4]{};
    glm::vec3 bMin(1e9f), bMax(-1e9f);

    for (std::size_t i = beforeEntities; i < view.size(); ++i) {
        Entity e = view[i];
        if (!scene.registry().has<MeshRenderer>(e)) continue;
        auto& mr = scene.registry().get<MeshRenderer>(e);
        if (mr.meshId >= scene.meshes().size()) continue;
        auto& mesh = scene.meshes()[mr.meshId];
        const std::string& nm = mesh.name;
        if(!sharedTraffic && (nm.starts_with("Chassis_") ||
           ((nm.starts_with("Door_FL") || nm.starts_with("Door_FR")) && nm.find("MovingPane_")==std::string::npos)))
            mesh.dynamic=true;
        const glm::mat4 locM = scene.registry().has<Transform>(e) ? scene.registry().get<Transform>(e).matrix() : glm::mat4(1.0f);
        const glm::vec3 locPos(locM[3]);

        // Exclude vehicle meshes from static street BVH (vehicles use fast O(3) dynamic OBB collision!)
        if (!scene.registry().has<RigidBody>(e)) {
            RigidBody rb{};
            rb.isStatic = true;
            rb.isKinematic = true;
            rb.invMass = 0.0f;
            rb.invInertia = glm::vec3(0.0f);
            scene.registry().emplace<RigidBody>(e, rb);
        }

        // Accumulate overall local bounds
        const glm::vec3 center(locM*glm::vec4(.5f*(mesh.aabbMax+mesh.aabbMin),1));
        const auto ext=.5f*(mesh.aabbMax-mesh.aabbMin);
        const auto extent=glm::abs(glm::vec3(locM[0]))*ext.x+glm::abs(glm::vec3(locM[1]))*ext.y+glm::abs(glm::vec3(locM[2]))*ext.z;
        const auto mnW=center-extent,mxW=center+extent;
        bMin = glm::min(bMin, glm::min(mnW, mxW));
        bMax = glm::max(bMax, glm::max(mnW, mxW));

        // Remove node translation from articulated sub-groups so their rootMatrix sits cleanly at their exact pivot!
        glm::mat4 pivotLocalM = locM;
        pivotLocalM[3] = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);

        auto assignWheel = [&](int wi) {
            v.wheelGroup[wi].entries.push_back({e, pivotLocalM});
            wheelPivotAccum[wi] += locPos;
            ++wheelPivotCnt[wi];
            const auto& material=scene.materials()[mr.materialId].name;
            if(material.find("rubber")!=std::string::npos || material.find("tyre")!=std::string::npos ||
               material.find("tire")!=std::string::npos){
                for(const auto& vertex:mesh.vertices){
                    glm::vec3 p=pivotLocalM*glm::vec4(vertex.position,1);
                    if(p.y<sole[wi].y)sole[wi]=p;
                    float r=std::hypot(p.y,p.z);
                    if(std::isfinite(r))tread[wi].push_back(r);
                }
            }
        };

        if(nm.starts_with("Filament") && nm.size()>8 && nm[8]>='0' && nm[8]<='7') {
            v.lampElements[nm[8]-'0'].entries.push_back({e,locM});
            // Keep brake/blinker/reverse/headlight filaments retained in TLAS with mask=0 when off (ZERO full TLAS rebuilds while driving!)
            if (!scene.registry().has<VisualEffect>(e)) {
                scene.registry().emplace<VisualEffect>(e, VisualEffect{});
            }
        }
        else if (nm.find("Wheel_FL") == 0u)      assignWheel(0);
        else if (nm.find("Wheel_FR") == 0u) assignWheel(1);
        else if (nm.find("Wheel_RL") == 0u) assignWheel(2);
        else if (nm.find("Wheel_RR") == 0u) assignWheel(3);
        else if (nm.find("Door_FL") == 0u)  { (nm.find("MovingPane_")!=std::string::npos?v.leftPane:v.doorFLGroup).entries.push_back({e,pivotLocalM}); doorFLPivotAccum += locPos; ++doorFLCnt; }
        else if (nm.find("Door_FR") == 0u)  { (nm.find("MovingPane_")!=std::string::npos?v.rightPane:v.doorFRGroup).entries.push_back({e,pivotLocalM}); doorFRPivotAccum += locPos; ++doorFRCnt; }
        else if (nm.find("Steering_Wheel") == 0u) { v.steerGroup.entries.push_back({e, pivotLocalM}); steerPivotAccum += locPos; ++steerCnt; }
        else if (nm.find("Chassis_Front") == 0u)  v.frontCrushGroup.entries.push_back({e, locM});
        else if (nm.find("Chassis_Rear") == 0u)   v.rearCrushGroup.entries.push_back({e, locM});
        else if (nm.find("Glass_Windshield") == 0u) v.glassWindshieldGroup.entries.push_back({e, locM});
        else if (nm.find("Glass_Side") == 0u)     v.glassSideGroup.entries.push_back({e, locM});
        else if (nm.find("Glass_Rear") == 0u)     v.glassRearGroup.entries.push_back({e, locM});
        else if (nm.find("Lights_Head") == 0u)    v.lightsHeadGroup.entries.push_back({e, locM});
        else if (nm.find("Lights_Tail") == 0u)    v.lightsTailGroup.entries.push_back({e, locM});
        else                                      v.bodyGroup.entries.push_back({e, locM});
    }

    if (bMin.x < bMax.x) {
        v.boundsMinLocal = bMin;
        v.boundsMaxLocal = bMax;
    }
    if (doorFLCnt > 0) v.doorFLPivotLocal = doorFLPivotAccum / static_cast<f32>(doorFLCnt);
    if (doorFRCnt > 0) v.doorFRPivotLocal = doorFRPivotAccum / static_cast<f32>(doorFRCnt);
    if (steerCnt > 0) {
        v.steerPivotLocal  = steerPivotAccum  / static_cast<f32>(steerCnt);
        // Auto-align 1st-person driver eye & hip laterally to exact measured steering wheel column (handles both LHD & JDM RHD!)
        if (std::abs(v.steerPivotLocal.x) > 0.15f) {
            v.profile.driverSeatEyeLocal.x = v.steerPivotLocal.x;
            v.profile.driverSeatHipLocal.x = v.steerPivotLocal.x;
            v.profile.doorEntryAnchorLocal.x = (v.steerPivotLocal.x > 0.0f) ? 1.38f : -1.38f;
        }
    }

    // Fit the outer rolling band, rejecting isolated mesh outliers and inner hardware.
    for(int wi=0;wi<4;++wi){
        auto& radii=tread[wi];
        wheelRadMax[wi]=.34f;
        if(!radii.empty()){
            auto q=radii.begin()+((radii.size()-1)*99)/100;
            std::nth_element(radii.begin(),q,radii.end());
            if(*q>=.28f && *q<=.44f)wheelRadMax[wi]=*q;
        }
    }
    // Initialize 4-wheel suspension & tire physics matching exact measured wheel pivots!
    const f32 rearTurnRad = std::sqrt(std::max(1.0f, 5.4f * 5.4f - prof.wheelbase * prof.wheelbase)) - prof.track * 0.5f;
    v.steerLimit = std::clamp(std::atan(prof.wheelbase / std::max(1.5f, rearTurnRad)), 0.42f, 0.65f);

    for (int i = 0; i < 4; ++i) {
        auto& w = v.wheels[i];
        const int axle = i >> 1;
        const f32 frac = axle ? (1.0f - prof.frontFraction) : prof.frontFraction;
        if (wheelPivotCnt[i] > 0) {
            w.restHubLocal = wheelPivotAccum[i] / static_cast<f32>(wheelPivotCnt[i]);
            w.radius = std::clamp(wheelRadMax[i], 0.28f, 0.44f);
        } else {
            const f32 side = (i % 2) ? -1.0f : 1.0f;
            w.restHubLocal = {side * prof.track * 0.5f, 0.34f, axle ? -prof.wheelbase * 0.5f : prof.wheelbase * 0.5f};
            w.radius = 0.34f;
        }
        w.effectiveRadius = w.radius;
        w.staticLoad = prof.mass * kG * frac * 0.5f;
        w.load = w.staticLoad;
        w.inertia = prof.unsprung[axle] * 0.44f * w.radius * w.radius;
        w.pressureKPa = prof.coldKPa;
        w.roadH = v.baseY;
    }
    // Seat imported wheels on the real street after the flat-road setup.
    for (int i=0;i<4;++i){
        auto& w=v.wheels[i];
        if(!wheelPivotCnt[i])continue;
        w.restHubLocal.y=w.radius;
        const auto yaw=glm::rotate(glm::mat4(1),v.yaw,glm::vec3(0,1,0));
        std::array<float,5> heights{};
        int hits=0;
        const bool measured=std::abs(sole[i].y+w.radius)<.008f;
        const glm::vec3 patch=measured?glm::vec3(sole[i].x,0,sole[i].z):glm::vec3(0);
        bool atContact=false;
        for(auto d:{glm::vec3(0),glm::vec3(.075f,0,0),glm::vec3(-.075f,0,0),
                    glm::vec3(0,0,.07f),glm::vec3(0,0,-.07f)}){
            auto off=yaw*glm::vec4(w.restHubLocal+patch+d,0.f);
            const auto hit=physics.raycast(scene,{v.x+off.x,v.baseY+.45f,v.z+off.z},{0,-1,0},.92f,true,nullptr,0,false,false,false,true);
            if(hit.hit && hit.normal.y>.65f && std::abs(hit.point.y-v.baseY)<.25f){
                if(d==glm::vec3(0))atContact=true;
                heights[hits++]=hit.point.y;
            }
        }
        if(hits){
            const float contact=heights[0];
            std::sort(heights.begin(),heights.begin()+hits);
            const auto median=heights[hits/2];
            // Follow a sloping tread contact. Reject a lone curb or road hole.
            w.roadH=atContact && std::abs(contact-median)<.03f?contact:median;
        }
    }
    v.baseY=.25f*(v.wheels[0].roadH+v.wheels[1].roadH+v.wheels[2].roadH+v.wheels[3].roadH);
    for(auto& w:v.wheels)w.y=w.roadH-v.baseY;

    syncVehicleTransforms(scene, v);
    // Prepare the lattice while importing, before a collision can request it (skip on shared traffic instances).
    if (!sharedTraffic) {
        for(auto* group:{&v.bodyGroup,&v.frontCrushGroup,&v.rearCrushGroup,&v.doorFLGroup,&v.doorFRGroup})
            for(const auto& entry:group->entries){
                auto id=scene.registry().get<MeshRenderer>(entry.entity).meshId;
                auto& mesh=scene.meshes()[id];
                if(mesh.dynamic && !v.panels.contains(id)){
                    auto& panel=v.panels[id];
                    panel.bind(mesh,glm::abs(scene.registry().get<Transform>(entry.entity).scale));
                    if(!aether::envCStr("IV_CPU_PANELS")) panel.prepareDevice(mesh);
                }
            }
    }
    const auto route=handling::trialFile(prof.kind);
    if(!route.empty()) {
        std::ifstream saved(route);
        if(saved) v.trial.saveFailed=!handling::readTrial(saved,v.trial);
    }
    m_vehicles.push_back(std::move(v));
    AETHER_INFO("VehicleSim", "Spawned drivable %s at (%.1f, %.2f, %.1f) yaw=%.1f deg",
                prof.displayName.c_str(), spawnXZ.x, v.baseY, spawnXZ.z, glm::degrees(spawnYawRad));
    return true;
}

i32 VehicleManager::findNearestEnterableVehicle(const glm::vec3& playerPos, f32 maxDist) const {
    if (m_phase != SeatPhase::OnFoot) return -1;
    i32 best = -1;
    f32 bestD = maxDist;
    for (std::size_t i = 0; i < m_vehicles.size(); ++i) {
        const auto& v = m_vehicles[i];
        if(v.trafficDir) continue;
        const glm::vec3 doorW = glm::vec3(v.currentWorldMatrix * glm::vec4(v.profile.doorEntryAnchorLocal, 1.0f));
        const f32 dDoor = glm::distance(glm::vec2(playerPos.x, playerPos.z), glm::vec2(doorW.x, doorW.z));
        const f32 dCtr  = glm::distance(glm::vec2(playerPos.x, playerPos.z), glm::vec2(v.x, v.z));
        const f32 d = std::min(dDoor, std::max(0.0f, dCtr - 1.25f));
        if (d < bestD && std::abs(playerPos.y - v.baseY) < 2.2f) {
            bestD = d;
            best = static_cast<i32>(i);
        }
    }
    return best;
}

std::string VehicleManager::buildPrompt(const glm::vec3& playerPos) const {
    if (m_phase == SeatPhase::Driving && m_activeIdx >= 0) {
        const auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        if (std::hypot(v.vx,v.vz)<=4.5f) return "[F / Triangle] Exit " + v.profile.displayName;
        return "";
    }
    if (m_phase != SeatPhase::OnFoot) return "";
    const i32 idx = findNearestEnterableVehicle(playerPos, 3.3f);
    if (idx >= 0) {
        return "[F / Triangle] Drive " + m_vehicles[static_cast<std::size_t>(idx)].profile.displayName;
    }
    return "";
}

bool VehicleManager::computeSafeExitPoint(glm::vec3& target,const DrivableVehicle& v,const Scene& scene,const PhysicsWorld& physics) const {
    const bool isRhd = (v.steerPivotLocal.x < -0.15f);
    // Try actual driver side first (right on RHD Supra, left on LHD RAV4/Willys), then opposite, rear, front!
    const glm::vec3 kOffsets[4] = {
        { isRhd ? -1.55f :  1.55f, 0.35f,  0.05f},
        { isRhd ?  1.55f : -1.55f, 0.35f,  0.05f},
        { 0.00f, 0.35f, -2.85f},
        { 0.00f, 0.35f,  2.85f},
    };
    const glm::vec3 carMid = glm::vec3(v.currentWorldMatrix * glm::vec4(0.0f, 0.95f, 0.0f, 1.0f));
    for (const glm::vec3& off : kOffsets) {
        const glm::vec3 cand = glm::vec3(v.currentWorldMatrix * glm::vec4(off, 1.0f));
        // Reject exit spots that overlap another parked vehicle's OBB
        bool overlapsOtherCar = false;
        for (const auto& ov : m_vehicles) {
            if (&ov == &v) continue;
            const glm::vec3 pL = glm::vec3(ov.currentInvWorldMatrix * glm::vec4(cand, 1.0f));
            const f32 ex = std::max(std::abs(ov.boundsMinLocal.x), std::abs(ov.boundsMaxLocal.x)) + 0.36f;
            const f32 ez = std::max(std::abs(ov.boundsMinLocal.z), std::abs(ov.boundsMaxLocal.z)) + 0.36f;
            if (std::abs(pL.x) < ex && std::abs(pL.z) < ez) { overlapsOtherCar = true; break; }
        }
        if (overlapsOtherCar) continue;
        const auto flr=physics.raycast(scene,{cand.x,cand.y+.75f,cand.z},{0,-1,0},2.f,true,nullptr,0,false,false,false,true);
        if (!flr.hit || flr.normal.y<.70f) continue;
        const glm::vec3 feet=flr.point+glm::vec3(0,.025f,0);
        const glm::vec3 low=feet+glm::vec3(0,.34f,0);
        if(physics.sweepCamera(scene,low,low+glm::vec3(0,1.08f,0),.33f).hit) continue;
        if(physics.sweepCamera(scene,carMid,feet+glm::vec3(0,.9f,0),.34f,.5f,m_activeIdx).hit) continue;
        target=feet;
        return true;
    }
    return false;
}

bool VehicleManager::tryToggleEnterExit(glm::vec3& playerPos, f32& playerYaw, Scene& scene, const PhysicsWorld& physics, WeaponAudioEngine& audio) {
    if (m_phase == SeatPhase::OnFoot) {
        const i32 idx = findNearestEnterableVehicle(playerPos, 3.3f);
        if (idx < 0) return false;
        const auto& candidate=m_vehicles[size_t(idx)];
        const glm::vec3 seat(candidate.currentWorldMatrix*glm::vec4(candidate.profile.driverSeatHipLocal,1));
        if(physics.sweepCamera(scene,playerPos+glm::vec3(0,.65f,0),seat,.31f,.65f,idx).hit) return false;
        m_activeIdx = idx;
        m_phase = SeatPhase::Entering;
        m_phaseTimer = 0.0f;
        m_enterStartPos = playerPos;
        auto& v = m_vehicles[static_cast<std::size_t>(idx)];
        const bool isRhd = (v.steerPivotLocal.x < -0.15f);
        if (v.profile.hasDoors) {
            // RHD opens right door cleanly, LHD opens left door cleanly!
            if (isRhd) v.doorFROpen01 = 0.0f;
            v.doorFLTarget01 = 1.0f; // driver door target (mapped to FR if RHD!)
            audio.playCarDoor(true);
        }
        m_listenerDistance=-1.f;
        m_chaseYaw = v.yaw;
        m_chasePitch = 0.16f;
        m_chaseArmFrac = 1.0f;
        m_chaseInit = true;
        return true;
    }
    if (m_phase == SeatPhase::Driving && m_activeIdx >= 0) {
        auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        // Disallow bailing out mid-run at unsafe speed; require braking under 4.5 m/s (~16 km/h)
        if (std::hypot(v.vx, v.vz) > 4.5f) {
            return false;
        }
        if(!computeSafeExitPoint(m_exitTargetPos,v,scene,physics)) return false;
        v.range = 'P';
        if (v.profile.hasDoors) {
            v.doorFLTarget01 = 1.0f;
            audio.playCarDoor(true);
        }
        m_phase = SeatPhase::Exiting;
        m_phaseTimer = 0.0f;
        playerYaw = v.yaw;
        return true;
    }
    return false;
}

bool VehicleManager::enterVehicleByIndex(i32 idx, glm::vec3& playerPos, f32& playerYaw, WeaponAudioEngine& audio, bool immediate) {
    if (idx < 0 || static_cast<std::size_t>(idx) >= m_vehicles.size()) return false;
    m_enterStartPos=playerPos;
    m_activeIdx = idx;
    auto& v = m_vehicles[static_cast<std::size_t>(idx)];
    m_listenerDistance=-1.f;
    m_chaseYaw = v.yaw;
    m_chasePitch = 0.16f;
    m_chaseInit = true;
    playerYaw = v.yaw;
    if (immediate) {
        m_phase = SeatPhase::Driving;
        m_phaseTimer = 1.0f;
        v.doorFLTarget01 = 0.0f;
        v.doorFLOpen01 = 0.0f;
        v.engineRunning = true;
        v.rpm = v.profile.idleRPM + 350.0f;
        v.range = 'D';
        playerPos = glm::vec3(v.currentWorldMatrix * glm::vec4(v.profile.driverSeatHipLocal, 1.0f));
    } else {
        m_phase = SeatPhase::Entering;
        m_phaseTimer = 0.0f;
        m_enterStartPos = playerPos;
        if (v.profile.hasDoors) {
            v.doorFLTarget01 = 1.0f;
            audio.playCarDoor(true);
        }
    }
    return true;
}

void VehicleManager::forceExitImmediate(glm::vec3& playerPos, const PhysicsWorld& physics, Scene& scene, WeaponAudioEngine& audio) {
    if (m_activeIdx >= 0 && static_cast<std::size_t>(m_activeIdx) < m_vehicles.size()) {
        auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        v.doorFLTarget01 = 0.0f;
        v.range = 'P';
        if(!computeSafeExitPoint(playerPos,v,scene,physics)) playerPos=m_enterStartPos;
    }
    m_phase = SeatPhase::OnFoot;
    m_activeIdx = -1;
    m_cachedAudio.active = false;
    audio.updateVehicleAudio(m_cachedAudio);
}

void VehicleManager::stepVehicleSubstep(DrivableVehicle& v, const VehicleInput& in, f32 dt,
                                        Scene& /*scene*/, const PhysicsWorld& /*physics*/,
                                        WeaponAudioEngine& audio, DestructionSystem* /*destruction*/) {
    const auto& p = v.profile;
    const f32 c = std::cos(v.yaw);
    const f32 sn = std::sin(v.yaw);

    auto [pedal,brake]=vehicle_dynamics::transmission(v,in,dt);

    // Speed-sensitive steering rack smoothing + subtle yaw-rate ESC target
    const f32 speedMps = std::hypot(v.vx, v.vz);
    auto& hs = v.handlingState;
    const bool supported = (v.wheels[0].grounded || v.wheels[1].grounded) &&
                           (v.wheels[2].grounded || v.wheels[3].grounded);
    const auto ctl = handling::update(hs, dt, v.vx, v.vz, v.dyaw, in.steer,
        v.steerLimit, pedal, in.handbrake, v.range=='D', supported, v.tcEnabled);
    pedal = hs.pedal;
    const f32 targetSteer = ctl.steer * (1.f-.28f*v.damage01) + v.alignmentError;
    const f32 steerRate = ctl.rate;
    v.steerAngle += std::clamp(targetSteer - v.steerAngle, -dt * steerRate, dt * steerRate);
    v.steerWheelAngle = (v.steerAngle / std::max(0.2f, v.steerLimit)) * 7.8f; // ~1.25 turns lock-to-lock!

    // Yaw Stability Control (ESC, matching cybr-drive)
    const f32 yawGoal = v.vz * std::tan(v.steerAngle) / std::max(0.5f, p.wheelbase * (1.0f + 0.0015f * v.vz * v.vz));
    // A countersteered slide can still be turning in the original direction.
    const float drift = std::max(ctl.slide,hs.intent);
    const float yawErr = (yawGoal - v.dyaw)*(1.f-drift)
        + drift*(1.5f*hs.beta-.7f*v.dyaw)*handling::ramp(std::abs(hs.beta),.31f,.68f);
    const f32 stability = (supported && v.vz > 5.5f) ? (1.f-hs.blend)*ctl.assist * std::clamp((std::abs(yawErr) - 0.14f) * 1.65f, 0.0f, 0.65f) : 0.0f;
    const bool outerFront = ((yawErr >= 0.0f) != (v.steerAngle >= 0.0f));
    const int correctionWheel = (outerFront ? 0 : 2) + ((yawErr < 0.0f) ? 1 : 0);

    // Drivetrain: Torque curve + Twin-Turbo Spool (calibrated without triple stacking) + TC + Shift Cut
    const bool drive = (v.range == 'D' || v.range == 'R') && v.engineRunning && ctl.clutch > 0.f;
    const f32 dirSign = (v.range == 'R') ? -1.0f : 1.0f;
    if (speedMps * 3.6f > p.lockReleaseKmh) v.awdLock = false;

    const f32 frontSlip = std::max({0.0f, v.wheels[0].slip * dirSign, v.wheels[1].slip * dirSign});
    const f32 rearSlip  = std::max({0.0f, v.wheels[2].slip * dirSign, v.wheels[3].slip * dirSign});
    if (p.frontDriveMax <= 0.01f) {
        v.driveFront = 0.0f; // Pure RWD Supra!
    } else if (p.frontDriveMin >= 0.49f && p.frontDriveMax <= 0.51f) {
        v.driveFront = 0.5f; // Full-time 4x4 Willys!
    } else {
        const f32 rearShare = v.awdLock
            ? (1.0f - p.frontDriveMin)
            : std::clamp(0.32f * pedal * std::exp(-speedMps / 12.0f) + 0.70f * frontSlip, 1.0f - p.frontDriveMax, 1.0f - p.frontDriveMin);
        v.driveFront += ((1.0f - rearShare) - v.driveFront) * (1.0f - std::exp(-dt / 0.11f));
    }

    const f32 carrier = ((v.wheels[0].omega + v.wheels[1].omega) * v.driveFront
                       + (v.wheels[2].omega + v.wheels[3].omega) * (1.0f - v.driveFront)) * 0.5f;
    const f32 wheelRPM = std::max(0.0f, carrier * dirSign * kRpmPerRadS);

    v.shiftTimer = std::max(0.0f, v.shiftTimer - dt);
    if (!v.manual || v.range!='D') v.pendingShift=0;
    if (v.range == 'D' && v.shiftTimer <= 0.0f && (v.manual || hs.hold <= 0.f) && !p.gears.empty()) {
        const f32 upRPM   = p.idleRPM + (p.redlineRPM - p.idleRPM) * (0.36f + 0.54f * pedal);
        const f32 downRPM = p.idleRPM + (p.redlineRPM - p.idleRPM) * (0.18f + 0.24f * pedal);
        const f32 outRPM  = wheelRPM * p.gears[static_cast<std::size_t>(v.gear)] * p.finalDrive;
        int nextGear = v.gear;
        if (v.manual) {
            const int goal=std::clamp(v.gear+v.pendingShift,0,int(p.gears.size())-1);
            const float roadRPM=std::hypot(v.vx,v.vz)*kRpmPerRadS/std::max(.1f,v.wheels[2].effectiveRadius);
            const float predicted=std::max(roadRPM,wheelRPM)*p.gears[goal]*p.finalDrive;
            if(goal>v.gear || predicted<p.redlineRPM) nextGear=goal;
            v.pendingShift=0;
        } else if (outRPM > upRPM && v.gear + 1 < static_cast<int>(p.gears.size())) nextGear = v.gear + 1;
        else if (outRPM < downRPM && v.gear > 0) nextGear = v.gear - 1;
        if (nextGear != v.gear) {
            if (p.hasTurbo && nextGear > v.gear && v.turboBoost > 0.35f) {
                v.bovPulse = std::min(1.0f, v.turboBoost);
            }
            v.gear = nextGear;
            v.shiftDuration = p.hasTurbo ? 0.16f : 0.26f;
            v.shiftTimer = v.shiftDuration;
        }
    }

    const f32 prevThrottle = v.throttleSmooth;
    const f32 driveSlip = std::max(frontSlip * v.driveFront, rearSlip * (1.0f - v.driveFront));
    const float slipLimit = .18f + drift*(.22f-.15f*ctl.assist);
    const float tcCut = 1.f-(1.f-.92f*hs.blend)*ctl.assist*std::clamp(1.35f*(driveSlip-slipLimit),0.f,.72f);
    const f32 escCut = 1.0f - stability * 0.65f;
    const f32 effPedal = (v.shiftTimer > v.shiftDuration * 0.35f) ? 0.05f : (pedal * tcCut * escCut);
    v.throttleSmooth += (effPedal - v.throttleSmooth) * (1.0f - std::exp(-dt / 0.065f));
    if (p.hasTurbo) {
        const f32 targetBoost = (v.throttleSmooth > 0.18f && v.rpm > 2100.0f)
            ? std::clamp((v.rpm - 2000.0f) / 2800.0f, 0.0f, 1.0f) * v.throttleSmooth * 1.15f : 0.0f;
        v.turboBoost += (targetBoost - v.turboBoost) * (1.0f - std::exp(-dt / (targetBoost > v.turboBoost ? 0.38f : 0.12f)));
        if (prevThrottle > 0.45f && pedal < 0.10f && v.turboBoost > 0.35f) {
            v.bovPulse = std::max(v.bovPulse, std::min(1.0f, v.turboBoost));
        }
        v.bovPulse *= std::exp(-4.2f * dt);
    }
    if (v.rpm > p.redlineRPM * 0.52f && pedal < 0.08f && speedMps > 5.0f) {
        v.exhaustPop = std::min(1.0f, v.exhaustPop + dt * 4.0f);
    } else {
        v.exhaustPop *= std::exp(-8.0f * dt);
    }

    const f32 ratio = ((dirSign < 0.0f) ? p.reverseRatio : p.gears[static_cast<std::size_t>(std::clamp(v.gear, 0, int(p.gears.size()) - 1))]) * p.finalDrive;
    const f32 turbine = wheelRPM * ratio / kRpmPerRadS;
    const f32 omega = v.rpm / kRpmPerRadS;
    const f32 idleGov = v.engineRunning ? std::clamp((p.idleRPM + 90.0f - v.rpm) / 420.0f, 0.0f, 0.85f) : 0.0f;
    const f32 burn = v.engineRunning ? std::max(idleGov, v.throttleSmooth) : 0.0f;
    // Supra torqueCurve already reflects full 2JZ boost; boostMult modulates off-boost vs spooled response smoothly without double multiplication!
    const f32 boostMult = p.hasTurbo ? (0.80f + 0.22f * v.turboBoost) : 1.0f;
    const f32 engTorque = lookupCurve(p.torqueCurve, v.rpm) * burn * boostMult * (1.0f - 0.55f * v.damage01);

    const f32 speedRatio = std::clamp(turbine / std::max(1.0f, omega), 0.0f, 1.0f);
    const f32 stallFrac = std::clamp(v.rpm / p.stallRPM, 0.0f, 1.45f);
    f32 pump = drive ? p.ratedNm * (stallFrac * stallFrac) * (1.0f - speedRatio * speedRatio * speedRatio) : 0.0f;
    pump = std::min(pump, p.ratedNm * 1.15f);
    const bool coupled = drive && (turbine > omega || (v.gear >= 1 && speedRatio > 0.90f));
    if (coupled) pump += std::clamp((omega - turbine) * 9.5f, -140.0f, 220.0f);
    if (v.shiftTimer > 0.0f) {
        const f32 shiftEnv = std::abs(2.0f * v.shiftTimer / std::max(0.05f, v.shiftDuration) - 1.0f);
        pump *= 0.22f + 0.78f * std::min(1.0f, shiftEnv);
    }
    pump *= ctl.clutch;
    const f32 engDrag = (11.0f + 0.024f * omega) * (1.0f - burn);
    v.rpm = std::clamp(v.rpm + dt * kRpmPerRadS * (engTorque - engDrag - pump) / 0.27f, 0.0f, p.redlineRPM + 220.0f);
    const f32 convMul = 1.0f + 0.48f * (1.0f - speedRatio) * (1.0f - speedRatio);
    const f32 driveTorqueTotal = pump * convMul * ratio * p.efficiency * dirSign;

    float split[2]{};
    for(int a=0;a<2;++a) {
        const auto& l=v.wheels[2*a];
        const auto& r=v.wheels[2*a+1];
        const float axleTorque=driveTorqueTotal*(a?1.f-v.driveFront:v.driveFront);
        const float bias = p.kind==0u ? .29f : (v.awdLock ? .24f : .09f);
        split[a]=handling::transfer(axleTorque,l.omega-r.omega,bias,std::min(l.inertia,r.inertia),dt);
    }
    // Hydraulic brake pressure ramp
    v.brakeLineP += (brake * 9.5e6f - v.brakeLineP) * (1.0f - std::exp(-dt / 0.032f));

    // Sprung body forces + aerodynamic drag
    const f32 sprungMass = p.mass - 2.0f * (p.unsprung[0] + p.unsprung[1]);
    f32 fz = -0.605f * p.dragArea * v.vz * std::abs(v.vz);
    f32 fx = -0.605f * p.dragArea * v.vx * std::abs(v.vx);
    f32 upForce = -sprungMass * kG;
    f32 pitchT = 0.0f, rollT = 0.0f, yawT = 0.0f;

    // 4-wheel suspension, tire thermal/slip forces, ABS/ESC brakes & solid-axle coupling (Willys!)
    for (int i = 0; i < 4; ++i) {
        const int axle = i >> 1;
        const f32 side = (i % 2) ? -1.0f : 1.0f;
        auto& w = v.wheels[i];
        const f32 wx = w.restHubLocal.x;
        const f32 wz = w.restHubLocal.z - v.cgOffset;

        const f32 wVx = v.vx + v.dyaw * wz;
        const f32 wVz = v.vz - v.dyaw * wx;
        const f32 rise = w.roadGx * (c * wVx + sn * wVz) + w.roadGz * (-sn * wVx + c * wVz);
        if (w.grounded) {
            const f32 localRoadH = w.roadH - v.baseY;
            const f32 tireDefl = localRoadH - w.y;
            const f32 flatRate = w.punctured ? 0.52f : 1.0f;
            w.load = std::clamp(w.staticLoad + p.tireRate * flatRate * tireDefl + 760.0f * (rise - w.dy), 0.0f, 4.5f * w.staticLoad);
        } else {
            w.load = 0.0f;
        }

        const f32 bodyH = v.h + v.roll * wx - v.pitch * wz;
        const f32 bodyRate = v.dh + v.dr * wx - v.dp * wz;
        w.bump = w.y - bodyH;

        const f32 barMul = p.solidAxles ? 2.2f : 1.0f;
        const f32 bar = (v.wheels[2 * axle].y - v.wheels[2 * axle + 1].y - v.roll * p.track) * (p.antiroll[axle] * barMul) * side;
        const f32 excess = w.bump - std::clamp(w.bump, -p.travel, p.travel);
        if (std::abs(excess) > 0.025f && std::abs(w.dy) > 1.35f && (v.simTime - v.lastSuspClunkTime > 0.18f)) {
            if (m_activeIdx >= 0 && &m_vehicles[static_cast<std::size_t>(m_activeIdx)] == &v) {
                audio.playSuspClunk(std::clamp(std::abs(w.dy) * 0.35f, 0.2f, 0.9f));
                v.lastSuspClunkTime = v.simTime;
            }
        }
        w.relativeRate=w.dy-bodyRate;
        const f32 preload = w.staticLoad - p.unsprung[axle] * kG;
        // Impacts at this corner reduce damping without altering static ride height.
        const float compression=w.dy-bodyRate;
        const float valve=1.f/(1.f+.32f*std::abs(compression));
        const float damping=p.damper[axle]*(1.f-.82f*w.damperDamage)*
            (compression>=0 ? .69f+.24f*valve : .90f+.31f*valve);
        const float stopRate=4.f+6.f*handling::ramp(std::abs(excess),0.f,.06f);
        const f32 springF = w.grounded
            ? (preload*(1-.66f*w.springLoss) + p.spring[axle]*(1-.47f*w.springLoss) * w.bump + p.spring[axle] * stopRate * excess + damping * (w.dy - bodyRate) + bar)
            : std::clamp(p.spring[axle] * (w.bump - (-p.travel)) + damping * (w.dy - bodyRate), -2000.0f, 2000.0f);

        w.dy += (w.load - springF - p.unsprung[axle] * kG) / p.unsprung[axle] * dt;
        w.y  += w.dy * dt;

        upForce += springF;
        rollT   += wx * (springF - (w.grounded ? preload : 0.0f));
        pitchT  -= wz * (springF - (w.grounded ? preload : 0.0f));

        // Ackermann steering angle on front wheels
        w.steer = (axle == 0) ? std::atan(std::tan(v.steerAngle) / std::max(0.25f, 1.0f - wx * std::tan(v.steerAngle) / p.wheelbase)) : 0.0f;
        w.steer+=w.toe;
        const f32 st = std::sin(w.steer), ct = std::cos(w.steer);
        const f32 along   = wVz * ct + wVx * st;
        const f32 lateral = wVx * ct - wVz * st;
        const f32 refV = std::max(2.0f, std::abs(along));
        w.slip = (w.omega * w.effectiveRadius - along) / refV;
        const f32 slipAng = std::atan2(lateral, refV);

        const f32 pRatio = w.pressureKPa / std::max(1.0f, p.coldKPa);
        const f32 thermal = std::clamp(1.0f + 0.0017f * (std::min(w.treadTemp, 62.0f) - 23.0f) - 0.0045f * std::max(0.0f, w.treadTemp - 85.0f), 0.50f, 1.08f);
        const f32 loadSens = std::clamp(std::pow(std::max(0.16f, w.load / w.staticLoad), -0.075f), 0.82f, 1.12f);
        const f32 flatGrip = w.punctured ? 0.52f : std::clamp(0.50f + 0.50f * pRatio, 0.48f, 1.02f);
        const float water=std::clamp(w.film,0.f,1.f);
        const float lift=water*water*handling::ramp(std::abs(along),17.f,43.f);
        const float contact=1.f-water*(w.offRoad?.12f:.23f)-lift*(w.offRoad?.04f:.22f);
        const f32 mu = p.grip * w.roadGrip * thermal * loadSens * flatGrip * contact*(1.f-.34f*w.springLoss);

        // Realistic Pacejka peak-then-dropoff tire curve (crisp ~10 deg breakaway + progressive slide recovery!)
        const f32 combSlip = std::hypot(w.slip, slipAng);
        const f32 slide = handling::ramp(combSlip, 0.14f, 0.72f);
        const f32 pacejkaPeak = 1.0f + 0.09f * std::exp(-((combSlip - 0.16f) * (combSlip - 0.16f)) / 0.0065f) - 0.30f * slide;
        const float driftLoss = axle == 1 ? hs.blend * (0.24f + 0.18f * pedal) : 0.f;
        const f32 cap = mu * w.load * pacejkaPeak * (1.f - driftLoss);
        const f32 tx = std::sin(1.42f * std::atan(7.4f * w.slip));
        const f32 ty = -std::sin(1.38f * std::atan(6.6f * slipAng));
        // Smooth the transition onto the combined grip envelope.
        const float q=std::hypot(tx,ty)-1.f;
        const f32 nrm = 1.f+.5f*(q+std::sqrt(q*q+.005f));
        const f32 relax = 1.0f - std::exp(-dt * std::max(6.0f, std::abs(along)) / 0.26f);
        w.fx += (cap * tx / nrm - w.fx) * relax;
        w.fy += (cap * p.lateralGripRatio * ty / nrm - w.fy) * relax;
        const f32 fMag = std::hypot(w.fx, w.fy);
        if (fMag > cap && fMag > 1e-4f) { w.fx *= cap / fMag; w.fy *= cap / fMag; }

        // ABS hydraulic braking + ESC yaw braking + true locking rear drift handbrake!
        const f32 absSlip = -w.slip * ((along >= 0.0f) ? 1.0f : -1.0f);
        const bool absLock = (brake > 0.05f && std::abs(along) > 2.2f && absSlip > 0.16f);
        w.absValve = std::clamp(w.absValve + dt * (absLock ? -16.0f : 4.2f), 0.08f, 1.0f);
        const f32 escBrake = (i == correctionWheel) ? (stability * 920.0f) : 0.0f;
        const f32 brakeFric = (v.brakeLineP * (axle == 0 ? 0.00028f : 0.00018f) * w.absValve)
                            + (axle == 1 ? hs.pressure * (1.f-ctl.assist*.52f*handling::ramp(std::abs(hs.beta),.14f,.50f))
                                * (1.30f*w.staticLoad*w.effectiveRadius + 350.f) : 0.f)
                            + escBrake;
        const f32 rollRes = w.load * w.rollingScale * (w.punctured ? p.rolling * 4.5f : p.rolling) * w.effectiveRadius * std::tanh(w.omega);
        const f32 wheelDriveT = driveTorqueTotal * (axle == 0 ? v.driveFront : (1.0f - v.driveFront)) * 0.5f - side * split[axle];
        const f32 freeW = w.omega + dt * (wheelDriveT - w.fx * w.effectiveRadius - rollRes) / w.inertia;
        const f32 stopW = std::min(std::abs(freeW), dt * brakeFric / w.inertia);
        w.omega = freeW - ((freeW >= 0.0f) ? stopW : -stopW);
        w.spinAngle = std::fmod(w.spinAngle + w.omega * dt, 6.2831853f);

        const f32 heat = std::max(0.0f, w.fx * (w.omega * w.effectiveRadius - along) - w.fy * lateral);
        w.slipWatts = w.grounded ? heat : 0.f;
        w.treadTemp = std::clamp(w.treadTemp + dt * (0.65f * heat - 30.0f * (w.treadTemp - w.coreTemp) - (w.treadTemp - 22.0f) * (10.0f + 0.8f * std::abs(along))) / 2600.0f, 10.0f, 220.0f);
        w.coreTemp += dt * (30.0f * (w.treadTemp - w.coreTemp) - 5.0f * (w.coreTemp - 22.0f)) / 9800.0f;
        if (w.leakRate > 0.0f) {
            w.airMass = std::clamp(w.airMass - dt * w.leakRate / (p.coldKPa + 101.3f), 0.12f, 1.0f);
            w.pressureKPa = std::max(0.0f, (p.coldKPa + 101.3f) * w.airMass - 101.3f);
            w.effectiveRadius = w.radius * (0.85f + 0.15f * std::clamp(w.pressureKPa / p.coldKPa, 0.0f, 1.0f));
        }

        const f32 crossF = w.fx * st + w.fy * ct;
        const f32 fwdF   = w.fx * ct - w.fy * st;
        fx += crossF - w.load * (w.roadGx * c - w.roadGz * sn);
        fz += fwdF   - w.load * (w.roadGx * sn + w.roadGz * c);
        yawT   += wz * crossF - wx * fwdF;
        rollT  += p.cgHeight * crossF;
        pitchT -= p.cgHeight * fwdF;
    }

    // Integrate sprung body 6-DOF motion + real cliff/airborne freefall when all wheels ungrounded!
    v.dh += dt * upForce / sprungMass;
    vehicle_dynamics::integrateHeight(v, dt);
    if (v.baseY + v.h < -2.5f) {
        v.baseY = -0.44f;
        v.h = v.dh = v.roll = v.pitch = v.dr = v.dp = 0;
        for (auto& w : v.wheels) w.y = w.dy = 0;
    }

    v.dr += dt * rollT / (p.mass * (p.track * 0.38f) * (p.track * 0.38f));
    v.roll = std::clamp(v.roll + dt * v.dr, -0.32f, 0.32f);
    v.dp += dt * pitchT / (p.mass * (p.wheelbase * 0.44f) * (p.wheelbase * 0.44f));
    v.pitch = std::clamp(v.pitch + dt * v.dp, -0.28f, 0.28f);

    const f32 ax = fx / p.mass;
    const f32 az = fz / p.mass;
    v.forwardAccel = az;
    const f32 oldVx = v.vx;
    v.vx += dt * (ax - v.dyaw * v.vz);
    v.vz += dt * (az + v.dyaw * oldVx);
    const f32 izz = p.mass * ((p.wheelbase * 0.46f) * (p.wheelbase * 0.46f) + (p.track * 0.28f) * (p.track * 0.28f));
    if(hs.blend>0 && supported && v.range=='D'){
        // betaDot = velocity heading rate - chassis yaw rate. Use bounded
        // yaw torque rather than rotating velocity or clipping sideslip.
        const float pathRate=(v.vz*ax-v.vx*az)/std::max(25.f,speedMps*speedMps);
        const float goal=std::clamp(pathRate+3.9f*(hs.beta-hs.targetBeta),-1.85f,1.85f);
        const float command=izz*10.f*(goal-v.dyaw)-yawT;
        const float capacity=izz*7.f;
        yawT+=hs.blend*std::clamp(command,-capacity,capacity);
    }
    v.dyaw += dt * yawT / izz;
    v.yaw = wrapAngle(v.yaw + dt * v.dyaw);

    // Park standstill clamp so parked cars stay rock-solid with zero micro-creep!
    if (v.range == 'P' && std::hypot(v.vx, v.vz) < 0.08f) {
        v.vx = 0.0f; v.vz = 0.0f; v.dyaw *= 0.90f;
    }

    // Advance world position (+Z local forward maps to (sin(yaw), 0, cos(yaw)) in right-handed Y-up!)
    v.x += dt * (c * v.vx + sn * v.vz);
    v.z += dt * (-sn * v.vx + c * v.vz);
    v.simTime += dt;
}

void VehicleManager::syncVehicleTransforms(Scene& scene, DrivableVehicle& v) {
    // Sprung chassis world transform pivoted around real longitudinal CG!
    const glm::vec3 cgL(0.0f, v.profile.cgHeight, v.cgOffset);
    const glm::mat4 chassisM = glm::translate(glm::mat4(1.0f), glm::vec3(v.x, v.baseY + v.h, v.z))
                             * glm::rotate(glm::mat4(1.0f), v.yaw,   glm::vec3(0.0f, 1.0f, 0.0f))
                             * glm::translate(glm::mat4(1.0f), cgL)
                             * glm::rotate(glm::mat4(1.0f), v.pitch, glm::vec3(1.0f, 0.0f, 0.0f))
                             * glm::rotate(glm::mat4(1.0f), v.roll,  glm::vec3(0.0f, 0.0f, 1.0f))
                             * glm::translate(glm::mat4(1.0f), -cgL);
    v.currentWorldMatrix = chassisM;
    v.currentInvWorldMatrix = glm::inverse(chassisM);

    const bool updPrev = v.hasPrevTransform;
    scene.setDynamicPropTransform(v.bodyGroup, chassisM, true, updPrev);

    // Hold the cabin-side seam fixed. The outer end absorbs the most travel.
    const auto compress=[&](float sign,float damage){
        const float seam=sign*std::max(.23f*v.profile.length,
            sign*v.profile.driverSeatHipLocal.z+.48f);
        const float length=std::max(.01f,v.profile.length*.5f-std::abs(seam));
        const float shortening=std::min(.26f,.23f/length)*std::clamp(damage,0.f,1.f);
        return chassisM*glm::translate(glm::mat4(1),glm::vec3(0,0,seam*shortening))
            *glm::scale(glm::mat4(1),glm::vec3(1,1,1-shortening));
    };
    const auto frontM=compress(1,v.frontCrush01),rearM=compress(-1,v.rearCrush01);
    scene.setDynamicPropTransform(v.frontCrushGroup,frontM,true,updPrev);
    scene.setDynamicPropTransform(v.rearCrushGroup, rearM, true, updPrev);

    // Intact glazing & headlights/taillights (shattered panels stay hidden!)
    if (!v.windshieldBroken) scene.setDynamicPropTransform(v.glassWindshieldGroup, chassisM, true, updPrev);
    if (!v.sideGlassBroken)  scene.setDynamicPropTransform(v.glassSideGroup,       chassisM, true, updPrev);
    if (!v.rearGlassBroken)  scene.setDynamicPropTransform(v.glassRearGroup,       chassisM, true, updPrev);
    const bool flash=v.flashTime<.35f;
    const bool left=flash && (v.indicator&1),right=flash && (v.indicator&2);
    const bool on[]={v.headlightsOn,v.headlightsOn && !v.stopLights,v.stopLights,
                     v.range=='R',left,right,left,right};
    for(int i=0;i<8;++i){
        const bool front=i==0 || i==4 || i==5;
        scene.setDynamicPropTransform(v.lampElements[i],front?frontM:rearM,
            on[i] && !(front?v.headLightsBroken:v.tailLightsBroken),updPrev);
    }
    if (!v.headLightsBroken) scene.setDynamicPropTransform(v.lightsHeadGroup,      frontM,   true, updPrev);
    if (!v.tailLightsBroken) scene.setDynamicPropTransform(v.lightsTailGroup,      rearM,    true, updPrev);

    // Openable hinged driver & passenger doors (rotate outward around exact measured hinge pivot; handles both LHD & JDM RHD!)
    const bool isRhd = (v.steerPivotLocal.x < -0.15f);
    const f32 flOpen = isRhd ? v.doorFROpen01 : v.doorFLOpen01;
    const f32 frOpen = isRhd ? v.doorFLOpen01 : v.doorFROpen01;
    if (!v.doorFLGroup.entries.empty()) {
        const f32 openRad = glm::radians(-66.0f * flOpen);
        const glm::mat4 dFL = chassisM * glm::translate(glm::mat4(1.0f), v.doorFLPivotLocal)
                            * glm::rotate(glm::mat4(1.0f), openRad, glm::vec3(0.0f, 1.0f, 0.0f));
        scene.setDynamicPropTransform(v.doorFLGroup, dFL, true, updPrev);
        scene.setDynamicPropTransform(v.leftPane,dFL,!v.leftBroken,updPrev);
    }
    if (!v.doorFRGroup.entries.empty()) {
        const f32 openRad = glm::radians(+66.0f * frOpen);
        const glm::mat4 dFR = chassisM * glm::translate(glm::mat4(1.0f), v.doorFRPivotLocal)
                            * glm::rotate(glm::mat4(1.0f), openRad, glm::vec3(0.0f, 1.0f, 0.0f));
        scene.setDynamicPropTransform(v.doorFRGroup, dFR, true, updPrev);
        scene.setDynamicPropTransform(v.rightPane,dFR,!v.rightBroken,updPrev);
    }

    // Live rotating steering wheel around true tilted steering column axis (-Z +Y pointing toward driver, +angle turns top LEFT!)
    if (!v.steerGroup.entries.empty()) {
        const glm::vec3 colAxis = glm::normalize(glm::vec3(0.0f, std::sin(v.profile.steeringTiltRad), -std::cos(v.profile.steeringTiltRad)));
        const glm::mat4 stM = chassisM * glm::translate(glm::mat4(1.0f), v.steerPivotLocal)
                            * glm::rotate(glm::mat4(1.0f), v.steerWheelAngle, colAxis);
        scene.setDynamicPropTransform(v.steerGroup, stM, true, updPrev);
    }

    // 4 Independent articulated wheels: vertical suspension travel + Ackermann steering + live rolling spin!
    const glm::mat4 baseYawM = glm::translate(glm::mat4(1.0f), glm::vec3(v.x, v.baseY, v.z))
                             * glm::rotate(glm::mat4(1.0f), v.yaw, glm::vec3(0.0f, 1.0f, 0.0f));
    for (int i = 0; i < 4; ++i) {
        if (v.wheelGroup[i].entries.empty()) continue;
        const auto& w = v.wheels[i];
        const f32 flatDrop = w.radius - w.effectiveRadius;
        const glm::vec3 hubPos(w.restHubLocal.x, w.restHubLocal.y + w.y - flatDrop, w.restHubLocal.z);
        // Positive spin around +X rolls wheel forward along +Z!
        const glm::mat4 wM = baseYawM * glm::translate(glm::mat4(1.0f), hubPos)
                           * glm::rotate(glm::mat4(1.0f), w.steer,     glm::vec3(0.0f, 1.0f, 0.0f))
                           * glm::rotate(glm::mat4(1.f),w.camber,glm::vec3(0,0,1))
                           * glm::rotate(glm::mat4(1.0f), w.spinAngle, glm::vec3(1.0f, 0.0f, 0.0f));
        scene.setDynamicPropTransform(v.wheelGroup[i], wM, true, updPrev);
    }

    v.hasPrevTransform = true;
}

void VehicleManager::updateRayTracedAcoustics(const DrivableVehicle& v, const Scene& scene, const PhysicsWorld& physics,
                                              const PhysicalCamera& camera, bool cockpitView, WeaponAudioEngine& audio, f32 dt) {
    m_acousticTimer += dt;
    const glm::vec3 carPos(v.x, v.baseY + v.h + 0.65f, v.z);
    const glm::vec3 camRight = camera.right();
    const glm::vec3 toCar = carPos - camera.position;
    const f32 dist = glm::length(toCar);

    // Trace 4 static-only acoustic rays per update across a 4-slice round-robin (eliminates 10-20 ms dynamic-car BVH spikes!)
    if (m_acousticTimer >= 0.020f) {
        m_acousticTimer = 0.0f;
        static constexpr glm::vec3 kAcousticDirs[16] = {
            { 0.98f, 0.22f,  0.00f}, {-0.98f, 0.22f,  0.00f}, { 0.00f, 0.22f,  0.98f}, { 0.00f, 0.22f, -0.98f},
            { 0.69f, 0.24f,  0.69f}, {-0.69f, 0.24f,  0.69f}, { 0.69f, 0.24f, -0.69f}, {-0.69f, 0.24f, -0.69f},
            { 0.82f, 0.52f,  0.22f}, {-0.82f, 0.52f,  0.22f}, { 0.22f, 0.52f,  0.82f}, { 0.22f, 0.52f, -0.82f},
            { 0.00f, 0.96f,  0.28f}, { 0.00f, 0.96f, -0.28f}, { 0.42f, 0.86f,  0.28f}, {-0.42f, 0.86f, -0.28f},
        };
        struct TapCand { f32 delay; f32 gainL; f32 gainR; f32 damp; };
        std::vector<TapCand> hits;
        hits.reserve(8);
        int enclosedCount = 0;

        static int acousticSlice = 0;
        const int sliceBase = (acousticSlice++ & 3) * 4;
        physics.setIgnoreVehicleIdx(m_activeIdx);
        for (int ri = sliceBase; ri < sliceBase + 4; ++ri) {
            const glm::vec3 dir = glm::normalize(kAcousticDirs[ri]);
            const PhysicsRayHit h = physics.raycast(scene, carPos, dir, 20.0f, true, nullptr, 0, false, false, false, true);
            if (!h.hit) continue;
            ++enclosedCount;
            // Two-way path length from engine/exhaust/suspension -> reflector -> listener ears!
            const f32 pathLen = h.distance + glm::distance(h.point, camera.position);
            const f32 delaySec = std::clamp(pathLen / 343.0f, 0.006f, 0.38f);
            // Acoustic reflectivity by surface material (stucco/concrete/asphalt = crisp bright slapback; grass/foliage = damped!)
            f32 refl = 0.58f;
            f32 damp = 0.35f;
            if (h.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(h.entity)) {
                const u32 mid = scene.registry().get<MeshRenderer>(h.entity).materialId;
                if (mid < scene.materials().size()) {
                    const u32 tag = (scene.materials()[mid].gpu.gltfAuthored >> 8u) & 0xFFu;
                    if (tag == 1u || tag == 2u || tag == 4u) { refl = 0.78f; damp = 0.52f; } // concrete/stucco/asphalt!
                    else if (tag == 7u || tag == 12u)        { refl = 0.24f; damp = 0.14f; } // hedges/palms/grass!
                }
            }
            const f32 atten = refl / (1.0f + pathLen * 0.16f);
            const glm::vec3 fromListener = glm::normalize(h.point - camera.position + glm::vec3(1e-5f));
            const f32 pan = std::clamp(glm::dot(fromListener, camRight), -1.0f, 1.0f);
            hits.push_back({delaySec, atten * (0.55f - 0.40f * pan), atten * (0.55f + 0.40f * pan), damp});
        }
        physics.setIgnoreVehicleIdx(-1);
        std::sort(hits.begin(), hits.end(), [](const TapCand& a, const TapCand& b) { return a.delay < b.delay; });
        m_cachedAudio.enclosureWet = static_cast<f32>(enclosedCount) / 16.0f;
        f32 sumL = 0.0f, sumR = 0.0f;
        for (int t = 0; t < 4; ++t) {
            if (t < static_cast<int>(hits.size())) {
                const std::size_t pick = (hits.size() <= 4u) ? static_cast<std::size_t>(t) : (static_cast<std::size_t>(t) * (hits.size() - 1u)) / 3u;
                m_cachedAudio.tapDelaySec[t] = hits[pick].delay;
                m_cachedAudio.tapGainL[t]    = hits[pick].gainL;
                m_cachedAudio.tapGainR[t]    = hits[pick].gainR;
                m_cachedAudio.tapDamp[t]     = hits[pick].damp;
            } else {
                m_cachedAudio.tapDelaySec[t] = 0.04f + 0.03f * t;
                m_cachedAudio.tapGainL[t]    = 0.015f;
                m_cachedAudio.tapGainR[t]    = 0.015f;
                m_cachedAudio.tapDamp[t]     = 0.18f;
            }
            sumL += m_cachedAudio.tapGainL[t];
            sumR += m_cachedAudio.tapGainR[t];
        }
        if (sumL > 0.65f) {
            const f32 s = 0.65f / sumL;
            for (int t = 0; t < 4; ++t) m_cachedAudio.tapGainL[t] *= s;
        }
        if (sumR > 0.65f) {
            const f32 s = 0.65f / sumR;
            for (int t = 0; t < 4; ++t) m_cachedAudio.tapGainR[t] *= s;
        }
    }

    // Populate live continuous engine + suspension + tire audio telemetry!
    m_cachedAudio.active      = v.engineRunning;
    m_cachedAudio.vehicleKind = v.profile.kind;
    // Differentiate source-to-listener range so a co-moving camera has no shift.
    const float radial = m_listenerDistance>=0 && dt>.0001f ? (dist-m_listenerDistance)/dt : 0.f;
    m_listenerDistance=dist;
    m_cachedAudio.pitchRatio = cockpitView || std::abs(radial)>65.f ? 1.f :
        343.f/(343.f+std::clamp(radial,-25.f,25.f));
    m_cachedAudio.rpm         = v.rpm;
    m_cachedAudio.throttle    = v.throttleSmooth;
    m_cachedAudio.load        = std::clamp(0.12f + 0.88f * v.throttleSmooth + 0.15f * v.turboBoost, 0.08f, 1.0f);
    m_cachedAudio.turboBoost  = v.turboBoost;
    m_cachedAudio.bovPulse    = v.bovPulse;
    m_cachedAudio.exhaustPop  = v.exhaustPop;
    m_cachedAudio.speedMps    = std::hypot(v.vx, v.vz);
    m_cachedAudio.wetRoad=roadWetness;
    const float shaftHz=.5f*std::abs(v.wheels[2].omega+v.wheels[3].omega)*v.profile.finalDrive/6.2831853f;
    m_cachedAudio.gearMeshHz=std::min(6900.f,shaftHz*(v.range=='R'?35.f:19.f+2.f*float(v.gear)));

    f32 sumSuspVel = 0.0f, maxOffRoad = 0.0f, roughness = 0.f;
    int groundedCnt = 0;
    for (const auto& w : v.wheels) {
        if(!w.grounded) continue;
        ++groundedCnt;
        sumSuspVel+=std::abs(w.relativeRate);
        roughness += w.punctured ? 1.f : w.surfaceRoughness;
        if(w.offRoad) maxOffRoad+=1.f;
    }
    if(groundedCnt) maxOffRoad/=groundedCnt;
    m_cachedAudio.tireSlip = groundedCnt ? v.tireScrub*(1.f-.55f*maxOffRoad) : 0.f;
    m_cachedAudio.suspVel=groundedCnt?sumSuspVel/groundedCnt:0;
    m_cachedAudio.suspLoadDelta=v.suspensionDelta;
    m_cachedAudio.roadRoughness=groundedCnt?roughness/groundedCnt:0;
    m_cachedAudio.cabinInside   = (m_phase == SeatPhase::Driving && cockpitView) ? 1.0f : 0.0f;
    const f32 glassOpen = (v.windshieldBroken ? 0.55f : 0.0f) + ((v.sideGlassBroken || v.leftBroken || v.rightBroken) ? 0.35f : 0.0f) +
                          (v.rearGlassBroken ? 0.25f : 0.0f) + ((v.profile.kind == 2u) ? 0.70f : 0.0f);
    m_cachedAudio.doorOpen01    = std::clamp(std::max(v.doorFLOpen01, glassOpen), 0.0f, 1.0f);
    m_cachedAudio.stereoPan     = (dist > 0.3f) ? std::clamp(glm::dot(toCar / dist, camRight), -1.0f, 1.0f) : 0.0f;
    m_cachedAudio.distAtten     = std::clamp(1.0f / (1.0f + dist * 0.075f), 0.0f, 1.0f);

    audio.updateVehicleAudio(m_cachedAudio);
}

void VehicleManager::update(Scene& scene,
                            const PhysicsWorld& physics,
                            WeaponAudioEngine& audio,
                            DestructionSystem* destruction,
                            const VehicleInput& input,
                            PhysicalCamera& camera,
                            glm::vec3& playerPos,
                            f32& playerYaw,
                            bool cockpitFirstPerson,
                            f32 camOrbitYawDelta,
                            f32 camOrbitPitchDelta,
                            f32 dt) {
    if (m_vehicles.empty()) return;
    if(!(dt>0)) return;
    const f32 safeDt=std::min(dt,.1f);

    scene.tireTraces.advance(safeDt);
    if(!isDriving()) scene.tireTraces.wheel={};
    // 1. Update enter / exit smooth state machine!
    if (m_phase == SeatPhase::Entering && m_activeIdx >= 0) {
        auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        m_phaseTimer += safeDt;
        const f32 dur = v.profile.hasDoors ? 0.62f : 0.36f;
        const f32 u = std::clamp(m_phaseTimer / dur, 0.0f, 1.0f);
        const f32 s = u * u * (3.0f - 2.0f * u);
        const glm::vec3 seatW = glm::vec3(v.currentWorldMatrix * glm::vec4(v.profile.driverSeatHipLocal, 1.0f));
        m_seatedWeight=s;
        playerPos = glm::mix(m_enterStartPos, seatW, s);
        playerYaw = v.yaw;
        if (v.profile.hasDoors && u > 0.62f && v.doorFLTarget01 > 0.5f) {
            v.doorFLTarget01 = 0.0f;
            audio.playCarDoor(false);
        }
        if (u >= 1.0f) {
            m_phase = SeatPhase::Driving;
            if (!v.engineRunning) {
                v.engineRunning = true;
                v.rpm = v.profile.idleRPM + 450.0f;
                audio.playCarStarter(v.profile.kind);
            }
            v.range = 'D';
        }
    } else if (m_phase == SeatPhase::Exiting && m_activeIdx >= 0) {
        auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        m_phaseTimer += safeDt;
        const f32 dur = v.profile.hasDoors ? 0.48f : 0.30f;
        const f32 u = std::clamp(m_phaseTimer / dur, 0.0f, 1.0f);
        const f32 s = u * u * (3.0f - 2.0f * u);
        const glm::vec3 seatW = glm::vec3(v.currentWorldMatrix * glm::vec4(v.profile.driverSeatHipLocal, 1.0f));
        m_seatedWeight=1-s;
        playerPos = glm::mix(seatW, m_exitTargetPos, s);
        if (v.profile.hasDoors && u > 0.70f && v.doorFLTarget01 > 0.5f) {
            v.doorFLTarget01 = 0.0f;
            audio.playCarDoor(false);
        }
        if (u >= 1.0f) {
            playerPos = m_exitTargetPos;
            m_phase = SeatPhase::OnFoot;
            m_activeIdx = -1;
            m_cachedAudio.active = false;
            audio.updateVehicleAudio(m_cachedAudio);
        }
    }

    // 2. Step EVERY vehicle (active driven car gets 240 Hz substeps; walking with only kinematic traffic uses 1 step!)
    static const bool serialPanels=aether::envCStr("IV_SERIAL_PANELS")!=nullptr;
    bool anyVisualMoved = false;
    bool needHighRateSubsteps = isDriving();
    if (!needHighRateSubsteps) {
        for (std::size_t vi = 0; vi < m_vehicles.size(); ++vi) {
            const auto& vv = m_vehicles[vi];
            if (static_cast<i32>(vi) == m_activeIdx) { needHighRateSubsteps = true; break; }
            for (const auto& d : vv.released) if (!d.asleep && !d.parts.entries.empty()) { needHighRateSubsteps = true; break; }
            if (needHighRateSubsteps) break;
            for (const auto& [id, panel] : vv.panels) if (panel.ticks) { needHighRateSubsteps = true; break; }
            if (needHighRateSubsteps) break;
            if (!vv.trafficDir || vv.damage01 >= 0.05f) {
                const bool mv = (std::hypot(vv.vx, vv.vz) > 0.03f) || (std::abs(vv.dyaw) > 0.01f) ||
                                (std::abs(vv.dh) > 0.01f) || (std::abs(vv.dr) > 0.01f) || (std::abs(vv.dp) > 0.01f) ||
                                (std::abs(vv.roll) > 0.01f) || (std::abs(vv.pitch) > 0.01f);
                if (mv) { needHighRateSubsteps = true; break; }
            }
        }
    }
    const int steps = needHighRateSubsteps ? std::clamp(int(std::ceil(safeDt / kSubstepDt)), 1, 8) : 1;
    const float subDt = safeDt / steps;
    for(int sub=0;sub<steps;++sub){
    bool subMoved = false;
    for (std::size_t vi = 0; vi < m_vehicles.size(); ++vi) {
        auto& v = m_vehicles[vi];
        v.contactClock+=subDt;
        if (!sub) {
            for(auto& d:v.released) anyVisualMoved|=stepReleased(scene,physics,d,std::min(safeDt, 1.f/60.f));
        }
        if(!sub) v.suspensionDelta=0;
        v.hornCooldown=std::max(0.f,v.hornCooldown-subDt);
        const bool isActive = (static_cast<i32>(vi) == m_activeIdx);
        bool tireLeaking = false;
        for (const auto& w : v.wheels) {
            if(w.leakRate>0 && w.pressureKPa>0) tireLeaking=true;
        }
        const bool isMoving = (std::hypot(v.vx, v.vz) > 0.03f) || (std::abs(v.dyaw) > 0.01f) ||
                              (std::abs(v.dh) > 0.01f) || (std::abs(v.dr) > 0.01f) || (std::abs(v.dp) > 0.01f) ||
                              (std::abs(v.roll) > 0.01f) || (std::abs(v.pitch) > 0.01f) || tireLeaking;

        // Animate driver/passenger door smooth hinge spring!
        const f32 prevDoor = v.doorFLOpen01;
        v.doorFLOpen01+=(v.doorFLTarget01-v.doorFLOpen01)*(1-std::exp(-11.f*subDt));
        const bool doorMoved = std::abs(v.doorFLOpen01 - prevDoor) > 1e-4f;

        v.trial.tick({v.x,v.baseY+v.h,v.z},v.yaw,subDt,!sub && input.toggleTrial,
                     isActive && m_phase==SeatPhase::Driving);
        for(auto& [id,panel]:v.panels) if(panel.ticks) {
            if(serialPanels) panel.advance(subDt);
            else panel.enqueueStep(subDt);
        }
        const bool driver=isActive && m_phase==SeatPhase::Driving;
        if(!driver && !v.trafficDir && (v.stopLights || (v.indicator && v.indicator!=3))){
            v.stopLights=false;
            if(v.indicator!=3) v.indicator=0;
            v.poseDirty=true;
        }
        if(!sub && driver && input.indicator){
            v.indicator=input.indicator==v.indicator?0:input.indicator;
            v.flashTime=0;
            v.cancelArmed=false;
        }
        if(v.indicator){
            const bool old=v.flashTime<.35f;
            v.flashTime=std::fmod(v.flashTime+subDt,.70f);
            if(old!=(v.flashTime<.35f)) v.poseDirty=true;
            if(v.indicator!=3 && std::abs(v.vz)>1.f){
                if(v.steerAngle*(v.indicator==1?1.f:-1.f)>.18f) v.cancelArmed=true;
                if(v.cancelArmed && std::abs(v.steerAngle)<.045f) v.indicator=0;
            }
        }
        if (!isActive && !isMoving && !doorMoved && !v.trafficDir) continue;

        // Lightweight kinematic cruise for undamaged ambient AI traffic away from active driving collisions:
        // avoids 4x BVH raycasts * 240 Hz substeps per traffic car while the player walks on foot.
        if (v.trafficDir && !isActive && v.damage01 < 0.05f) {
            bool nearDriven = false;
            if (isDriving() && m_activeIdx >= 0) {
                const auto& act = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
                if (std::hypot(v.x - act.x, v.z - act.z) < 9.5f) nearDriven = true;
            }
            if (!nearDriven) {
                if (sub != 0) continue;
                const VehicleInput cmd = driveRoute(v, *this, scene.activeRoadCorridor(), playerPos, safeDt);
                const float accel = cmd.brake > 0.01f ? -9.5f * cmd.brake : (cmd.throttle * 7.2f - 0.35f * v.vz);
                v.vz = std::clamp(v.vz + accel * safeDt, 0.0f, 8.2f);
                if (cmd.handbrake && v.vz < 0.25f) v.vz = 0.0f;
                v.vx = 0.0f;
                v.steerAngle += (cmd.steer - v.steerAngle) * (1.0f - std::exp(-8.0f * safeDt));
                const float yawRate = (v.vz / std::max(1.8f, v.profile.wheelbase)) * std::tan(v.steerAngle);
                v.yaw += yawRate * safeDt;
                v.x += std::sin(v.yaw) * v.vz * safeDt;
                v.z += std::cos(v.yaw) * v.vz * safeDt;
                for (std::size_t wi = 0; wi < v.wheels.size(); ++wi) {
                    auto& w = v.wheels[wi];
                    w.spinAngle += (v.vz / std::max(0.25f, w.radius)) * safeDt;
                    w.steer = (wi < 2u) ? v.steerAngle : 0.0f;
                    w.y = 0.0f;
                }
                static u32 trafficProbeTick = 0;
                if (((++trafficProbeTick + vi) & 3u) == 0u) {
                    physics.setIgnoreVehicleIdx(static_cast<i32>(vi));
                    const auto rh = physics.raycast(scene, {v.x, v.baseY + v.h + 0.9f, v.z}, {0,-1,0}, 3.5f, true, nullptr, 0, false, false, false, true);
                    if (rh.hit && rh.normal.y > 0.6f) {
                        v.baseY = rh.point.y;
                        v.pitch = std::clamp(-rh.normal.z * std::cos(v.yaw) - rh.normal.x * std::sin(v.yaw), -0.25f, 0.25f) * 0.5f;
                    }
                }
                v.stopLights = cmd.brake > 0.12f;
                v.poseDirty = true;
                anyVisualMoved = true;
                subMoved = true;
                continue;
            }
        }

        if(!sub && isActive && m_phase==SeatPhase::Driving){
            if(input.toggleManual) { v.manual=!v.manual; v.pendingShift=0; }
            if(v.manual && input.shift) v.pendingShift=input.shift;
            if(input.cycleHandling) v.handlingState.cycle();
            if(input.toggleLightsOrLock && v.profile.kind==1u) v.awdLock=!v.awdLock;
            if(input.toggleLights) v.headlightsOn=!v.headlightsOn;
        }
        if(!sub && isActive && m_phase==SeatPhase::Driving && input.horn && v.hornCooldown<=0){
            v.hornCooldown = 0.26f;
            audio.playCarHorn(v.profile.kind);
        }

        // Per-wheel vertical BVH terrain raycast (4 rays on even substeps, plane-extrapolated on odd substeps -> 2x fewer rays at 240 Hz!)
        physics.setIgnoreVehicleIdx(static_cast<i32>(vi));
        const f32 c = std::cos(v.yaw), sn = std::sin(v.yaw);
        const bool probeWheelsThisSub = (sub == 0) || ((sub & 1) == 0);
        for (int i = 0; i < 4; ++i) {
            auto& w = v.wheels[i];
            w.film+=(roadWetness-w.film)*(1-std::exp(-subDt*(roadWetness>w.film?4.f:1.3f)));
            if (!probeWheelsThisSub) {
                if (w.grounded) {
                    const f32 dx = (c * v.vx + sn * v.vz) * subDt;
                    const f32 dz = (-sn * v.vx + c * v.vz) * subDt;
                    w.roadH += w.roadGx * dx + w.roadGz * dz;
                }
                continue;
            }
            const f32 wx = v.x + c * w.restHubLocal.x + sn * w.restHubLocal.z;
            const f32 wz = v.z - sn * w.restHubLocal.x + c * w.restHubLocal.z;
            const auto rh=physics.raycast(scene,{wx,v.baseY+v.h+.85f,wz},{0,-1,0},4.5f,true,nullptr,0,false,false,false,true);
            w.surfaceRoughness=.12f; w.rollingScale=1.f;
            w.roadGrip=1; w.offRoad=false; w.roadGx=w.roadGz=0;
            // A long ray can see a road several metres below a falling car.
            w.grounded = rh.hit && rh.normal.y > 0.5f &&
                rh.point.y >= v.baseY + w.y - w.staticLoad / v.profile.tireRate - 0.015f;
            if (rh.hit) {
                w.roadH = rh.point.y;
                w.roadGx = std::clamp(-rh.normal.x / std::max(0.35f, rh.normal.y), -0.45f, 0.45f);
                w.roadGz = std::clamp(-rh.normal.z / std::max(0.35f, rh.normal.y), -0.45f, 0.45f);
                w.offRoad = false;
                w.roadGrip = 1.0f;
                if (rh.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(rh.entity)) {
                    const u32 mid = scene.registry().get<MeshRenderer>(rh.entity).materialId;
                    if (mid < scene.materials().size()) {
                        const u32 tag = (scene.materials()[mid].gpu.gltfAuthored >> 8u) & 0xFFu;
                        const auto& name=scene.materials()[mid].name;
                        const bool isForestFloor = (name.find("ForestFloor") != std::string::npos);
                        if(tag==12u || isForestFloor) {
                            w.offRoad=true; w.roadGrip=isForestFloor?.78f:.72f; w.surfaceRoughness=isForestFloor?.68f:.92f; w.rollingScale=isForestFloor?1.55f:2.3f;
                        } else if(tag==1u) {
                            w.roadGrip=.94f; w.surfaceRoughness=.34f; w.rollingScale=1.08f;
                        } else if(tag==4u && (name.find("repair")!=std::string::npos || name=="Cold patch" || name=="Chip seal")) {
                            w.roadGrip=.97f; w.surfaceRoughness=.42f; w.rollingScale=1.16f;
                        }
                    }
                }
            }
        }

        const VehicleInput effIn = v.trafficDir ? driveRoute(v,*this,scene.activeRoadCorridor(),playerPos,subDt) : (isActive && m_phase == SeatPhase::Driving) ? input : VehicleInput{0.0f, 0.6f, 0.0f, true, false, false};
        const glm::vec3 beforeMove(v.x,v.baseY+v.h,v.z);
        stepVehicleSubstep(v,effIn,subDt,scene,physics,audio,destruction);
        v.stopLights=(driver || v.trafficDir) && v.brakeLineP>3.e5f;
        // Auto-activate vehicle headlights & taillights in dusk / coastal storms for driven, traffic & parked hero cars!
        if (!sub && !v.headLightsBroken && (isActive || v.trafficDir != 0 || v.profile.kind == 0u || v.profile.kind == 1u)) {
            const bool darkOrStorm = (scene.environment().sunDir.y < 0.26f) || (scene.environment().cloudCover > 0.58f);
            if (darkOrStorm) v.headlightsOn = true;
        }
        if(isActive && isDriving()) {
            const glm::vec3 carVelW(c * v.vx + sn * v.vz, 0.f, -sn * v.vx + c * v.vz);
            const float rearGlow = (v.stopLights ? 1.0f : (v.headlightsOn ? 0.45f : 0.12f));
            for(unsigned wi=0;wi<4;++wi) {
                const auto& w=v.wheels[wi];
                const auto hub=w.restHubLocal;
                const glm::vec3 at(v.x+c*hub.x+sn*hub.z,w.roadH,v.z-sn*hub.x+c*hub.z);
                // Slip-angle-widened rubber patch (realistic fat drift marks under high slip!)
                const float slipWiden = 1.0f + 0.35f * std::clamp(std::abs(v.vx) / 8.0f, 0.f, 1.f);
                const float wPatch = (v.profile.kind==0u ? 0.138f : 0.112f) * slipWiden;
                scene.tireTraces.sample(wi, at, w.slipWatts, wPatch, subDt,
                                        w.grounded && w.load > 150.f, carVelW, (wi >= 2 ? rearGlow : 0.f));
            }
            // Exhaust backfire flame burst on Supra 2JZ / Nova V8 overrun pops!
            if (!sub && v.exhaustPop > 0.18f && (v.profile.kind == 0u || v.profile.kind == 4u)) {
                const glm::vec3 tailBack(-sn, 0.f, -c);
                const glm::vec3 tailPos(v.x - sn * (v.profile.length * 0.48f) - c * 0.42f, v.baseY + v.h + 0.30f,
                                        v.z - c * (v.profile.length * 0.48f) + sn * 0.42f);
                scene.tireTraces.emitExhaustFlame(tailPos, tailBack, carVelW, v.exhaustPop);
            }
            // Under-hood radiator steam plume on heavily damaged vehicles!
            if (!sub && v.damage01 > 0.55f && std::fmod(v.simTime, 0.24f) < subDt * 1.5f) {
                const glm::vec3 hoodPos(v.x + sn * (v.profile.length * 0.34f), v.baseY + v.h + 0.84f,
                                        v.z + c * (v.profile.length * 0.34f));
                scene.tireTraces.emitDustOrSteam(hoodPos, carVelW * 0.20f + glm::vec3(0.25f, 1.15f, -0.15f),
                                                 (v.damage01 - 0.45f) * 1.3f, true);
            }
        }
        float dissipated = 0.f;
        for(auto& wheel:v.wheels){
            dissipated += wheel.slipWatts;
            if(wheel.hasAudioLoad && wheel.grounded)
                v.suspensionDelta=std::max(v.suspensionDelta,std::min(1.f,std::abs(wheel.load-wheel.audioLoad)/std::max(1.f,wheel.staticLoad)));
            wheel.audioLoad=wheel.load;
            wheel.hasAudioLoad=true;
        }
        // Power per unit mass keeps the same scrub cue across vehicle sizes.
        const float scrubTarget = handling::ramp(dissipated/v.profile.mass,.35f,12.f);
        v.tireScrub += (scrubTarget-v.tireScrub)*(1.f-std::exp(-subDt*(scrubTarget>v.tireScrub?30.f:9.f)));
        v.poseDirty=true;
        solveVehicleObstaclesAndCrashes(v,beforeMove,scene,physics,audio,destruction);
        anyVisualMoved=true;
        subMoved=true;
    }
    if(subMoved) {
        struct Effects { VehicleManager* owner; Scene& scene; WeaponAudioEngine& audio; DestructionSystem* debris; };
        Effects effects{this,scene,audio,destruction};
        resolvePairs(m_vehicles,audio,[](DrivableVehicle& car,glm::vec2 local,glm::vec2 normal,float severity,float hitY,void* ctx){
            auto& fx=*static_cast<Effects*>(ctx);
            fx.owner->syncVehicleTransforms(fx.scene,car);
            damageCorner(car,local,severity);
            const float c=std::cos(car.yaw),s=std::sin(car.yaw);
            const glm::vec3 point(car.x+c*local.x+s*local.y,hitY,
                                  car.z-s*local.x+c*local.y);
            const glm::vec3 n(normal.x,0,normal.y);
            const glm::vec3 velocity(c*car.vx+s*car.vz,0,-s*car.vx+c*car.vz);
            const auto begin=street_perf::enabled?street_perf::Clock::now():street_perf::Clock::time_point{};
            dentPanels(fx.scene,car,point,n,.17f*severity,.52f+.55f*severity);
            const auto dents=street_perf::enabled?street_perf::Clock::now():street_perf::Clock::time_point{};
            bool shattered=breakCabin(fx.scene,fx.debris,car,severity,point,n*(severity*4.f),velocity);
            auto breakGroup=[&](bool& broken,auto& group,float threshold){
                if(severity>=threshold) shattered|=breakPanel(fx.scene,fx.debris,group,broken,point,n*(severity*4.f),velocity);
            };
            if(local.y>car.profile.length*.36f){
                breakGroup(car.headLightsBroken,car.lightsHeadGroup,.32f);
                breakGroup(car.windshieldBroken,car.glassWindshieldGroup,.55f);
                stressBumper(fx.scene, car, true, severity, point, n, velocity);
            } else if(local.y<-car.profile.length*.36f){
                breakGroup(car.tailLightsBroken,car.lightsTailGroup,.35f);
                breakGroup(car.rearGlassBroken,car.glassRearGroup,.55f);
                stressBumper(fx.scene, car, false, severity, point, n, velocity);
            } else if(severity>.5f) {
                stressDoor(fx.scene,car,local.x>0,severity,point,n,velocity);
                shattered|=breakSide(fx.scene,fx.debris,car,local.x>0,point,n*(severity*4.f),velocity);
            }
            fx.scene.tireTraces.emitSparkBurst(point, n, velocity, severity);
            if (severity > 0.30f) fx.scene.tireTraces.emitDustOrSteam(point + n * 0.15f, n * 1.1f + glm::vec3(0.f, 0.7f, 0.f), severity * 0.85f, false);
            if(shattered) fx.audio.playGlassShatter(2.f);
            if(street_perf::enabled){
                street_perf::append("bodyImpact",street_perf::elapsed(begin,dents));
                street_perf::append("glassImpact",street_perf::elapsed(dents,street_perf::Clock::now()));
            }
        },&effects);
    }
    }
    for(auto& car:m_vehicles) if(car.trial.dirty) {
        car.trial.dirty=false;
        const auto file=handling::trialFile(car.profile.kind);
        if(!file.empty()) car.trial.saveFailed=!handling::saveTrial(file,car.trial);
    }
    struct PanelWork { PanelBody* body; MeshData* mesh; };
    std::vector<PanelWork> work;
    bool independent=true;
    for(auto& car:m_vehicles)
        for(auto& [id,panel]:car.panels) if(panel.queued || panel.dirty){
            auto* mesh=&scene.meshes()[id];
            for(auto& item:work) if(item.mesh==mesh) independent=false;
            work.push_back({&panel,mesh});
        }
    if(!work.empty()){
        const auto start=street_perf::enabled ? street_perf::Clock::now() : street_perf::Clock::time_point{};
        auto solve=[](PanelWork& item){
            auto& panel=*item.body;
            auto& mesh=*item.mesh;
            panel.flushSteps();
            if(!panel.dirty) return;
            panel.skin(mesh);
        };
        if(independent && !serialPanels && work.size()>1){
            // No registry, collision-cache, audio or GPU access on workers.
            // Schedule the heaviest bodies first to reduce the final join.
            std::sort(work.begin(),work.end(),[](auto& a,auto& b){
                return a.body->edges.size()+a.body->rest.size()>b.body->edges.size()+b.body->rest.size();
            });
            std::for_each(std::execution::par,work.begin(),work.end(),solve);
        }else for(auto& item:work){
            auto& panel=*item.body;
            auto& mesh=*item.mesh;
            panel.flushSteps();
            if(!panel.dirty) continue;
            if(mesh.vertices.size()>=16384 && panel.cells.size()>=32){
                static JobSystem workers(std::clamp(std::thread::hardware_concurrency()/2,2u,8u));
                panel.skin(mesh,[](size_t count,auto& task){workers.parallelFor(0,count,task,8);});
            }else panel.skin(mesh);
        }
        anyVisualMoved=true;
        if(street_perf::enabled) street_perf::append("panelSolve",street_perf::elapsed(start,street_perf::Clock::now()));
    }
    for(std::size_t vi = 0; vi < m_vehicles.size(); ++vi){
        auto& car = m_vehicles[vi];
        if(car.poseDirty || car.settleHistory){
            syncVehicleTransforms(scene,car);
            if(destruction) destruction->syncVehicleDecals(scene, static_cast<i32>(vi), car.currentWorldMatrix);
            anyVisualMoved=true;
        }
        car.settleHistory=car.poseDirty;
        car.poseDirty=false;
    }
    physics.setIgnoreVehicleIdx(-1);

    {
        const bool rebuildAll = (m_cachedObbs.size() != m_vehicles.size());
        if (rebuildAll) m_cachedObbs.resize(m_vehicles.size());
        bool obbChanged = rebuildAll;
        for (std::size_t vi = 0; vi < m_vehicles.size(); ++vi) {
            const auto& vv = m_vehicles[vi];
            if (!rebuildAll && !vv.settleHistory) continue; // settleHistory == previous poseDirty!
            obbChanged = true;
            DynamicVehicleOBB& o = m_cachedObbs[vi];
            o.vehicleIndex = static_cast<i32>(vi);
            o.halfExtents = (vv.boundsMaxLocal - vv.boundsMinLocal) * 0.5f;
            const glm::vec3 ctrL = (vv.boundsMinLocal + vv.boundsMaxLocal) * 0.5f;
            o.world = vv.currentWorldMatrix * glm::translate(glm::mat4(1.0f), ctrL);
            o.invWorld = glm::inverse(o.world);
            glm::vec3 wMin(1e9f), wMax(-1e9f);
            for (int cx = -1; cx <= 1; cx += 2) {
                for (int cy = -1; cy <= 1; cy += 2) {
                    for (int cz = -1; cz <= 1; cz += 2) {
                        const glm::vec3 p = glm::vec3(o.world * glm::vec4(cx * o.halfExtents.x, cy * o.halfExtents.y, cz * o.halfExtents.z, 1.0f));
                        wMin = glm::min(wMin, p);
                        wMax = glm::max(wMax, p);
                    }
                }
            }
            o.worldMin = wMin;
            o.worldMax = wMax;
        }
        if (obbChanged) physics.setDynamicVehicleOBBs(m_cachedObbs);
    }

    if (anyVisualMoved) {
        scene.bumpVisualVersion();
    }

    // 3. Drive Camera & Player Anchor + Ray-Traced Engine & Suspension Audio while inside vehicle!
    if (m_activeIdx >= 0 && static_cast<std::size_t>(m_activeIdx) < m_vehicles.size()) {
        const auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        const glm::vec3 hip(v.currentWorldMatrix*glm::vec4(v.profile.driverSeatHipLocal,1));
        if(m_phase==SeatPhase::Entering) playerPos=glm::mix(m_enterStartPos,hip,m_seatedWeight);
        if(m_phase==SeatPhase::Exiting) playerPos=glm::mix(m_exitTargetPos,hip,m_seatedWeight);
        if (m_phase == SeatPhase::Driving) {
            playerPos = hip;
            playerYaw = v.yaw;
        }

        // Smooth driving camera (1st-Person Cockpit looking over real rotating Steering Wheel OR 3rd-Person Chase!)
        // A rear glance changes only the presentation, never the saved orbit.
        const bool rear = input.lookBack && m_phase == SeatPhase::Driving;
        const bool cut = rear != m_rearView;
        const bool cabin=cockpitFirstPerson && m_phase==SeatPhase::Driving;
        if(cabin!=m_inCockpit){
            m_transitionStart=camera.position;
            m_viewTransition=.32f;
            m_inCockpit=cabin;
        }
        if(cut) m_viewTransition=0;
        if(std::abs(camOrbitYawDelta)+std::abs(camOrbitPitchDelta)>.0001f) m_manualLook=.78f;
        else m_manualLook=std::max(0.f,m_manualLook-safeDt);
        auto transition=[&](glm::vec3 anchor,glm::vec3 goal){
            if(m_viewTransition<=0) return goal;
            m_viewTransition=std::max(0.f,m_viewTransition-safeDt);
            auto next=glm::mix(goal,m_transitionStart,handling::ramp(m_viewTransition,0,.32f));
            auto h=physics.sweepCamera(scene,anchor,next,.15f,0,m_activeIdx);
            if(!h.hit) return next;
            return glm::mix(anchor,next,std::clamp((h.distance-.02f)/std::max(.001f,glm::distance(next,anchor)),0.f,1.f));
        };
        m_rearView = rear;
        if (cockpitFirstPerson && m_phase == SeatPhase::Driving) {
            const glm::vec3 eyeW = glm::vec3(v.currentWorldMatrix * glm::vec4(v.profile.driverSeatEyeLocal, 1.0f));
            m_chaseYaw = wrapAngle(m_chaseYaw + camOrbitYawDelta);
            m_chasePitch = std::clamp(m_chasePitch + camOrbitPitchDelta, -0.35f, 0.45f);
            // Gently recenter driver head look toward vehicle heading while steering forward
            const f32 relYaw = wrapAngle(m_chaseYaw - v.yaw);
            if (std::abs(camOrbitYawDelta) < 1e-4f) {
                m_chaseYaw = wrapAngle(v.yaw + relYaw * std::exp(-3.5f * safeDt));
            }
            const f32 lookYaw = rear ? v.yaw + 3.14159265f : v.yaw + std::clamp(wrapAngle(m_chaseYaw - v.yaw), -1.35f, 1.35f);
            const f32 lookY = -std::sin(m_chasePitch) - v.pitch * 0.45f + std::clamp(v.forwardAccel * 0.006f, -0.03f, 0.04f);
            const glm::vec3 lookDir = glm::normalize(glm::vec3(
                std::cos(m_chasePitch) * std::sin(lookYaw),
                lookY,
                std::cos(m_chasePitch) * std::cos(lookYaw)));
            camera.position = transition(eyeW,eyeW);
            camera.orbitTarget = camera.position + lookDir * 12.0f;
            camera.yawDeg = glm::degrees(std::atan2(lookDir.z, lookDir.x));
            camera.pitchDeg = glm::degrees(std::asin(std::clamp(lookDir.y, -0.99f, 0.99f)));
            camera.rollDeg = glm::degrees(-v.roll * 0.55f);
            camera.focalLengthMm = glm::mix(camera.focalLengthMm, camera.sensorHeightMm * 0.84f, 1.0f - std::exp(-10.0f * safeDt));
            camera.markMoved();
        } else {
            // Silky AAA 3rd-person chase camera with velocity-heading auto-follow + collision pullback!
            if (!m_chaseInit) { m_chaseYaw = v.yaw; m_chasePitch = 0.16f; m_chaseInit = true; m_chaseArmFrac = 1.0f; m_camHeaveSmooth = v.h; }
            m_chaseYaw = wrapAngle(m_chaseYaw + camOrbitYawDelta);
            m_chasePitch = std::clamp(m_chasePitch + camOrbitPitchDelta, 0.04f, 0.65f);
            const f32 spd = std::hypot(v.vx, v.vz);
            if (m_manualLook<=0 && spd > 0.8f) {
                const float travel = std::atan2(v.vx,std::max(1.f,v.vz));
                const f32 targetYaw = (v.range=='R' && v.vz < -1.f) ? wrapAngle(v.yaw + 3.14159265f)
                    : wrapAngle(v.yaw + (.55f+.23f*v.handlingState.blend)*std::clamp(travel,-.95f,.95f)*handling::ramp(spd,3.f,10.f));
                const f32 err = wrapAngle(targetYaw - m_chaseYaw);
                const float omega=6.f+3.f*handling::ramp(spd,4,26);
                const float a=std::exp(-omega*safeDt);
                const float k=m_followRate-omega*err;
                m_chaseYaw=wrapAngle(targetYaw+(-err+safeDt*k)*a);
                m_followRate=(m_followRate-omega*safeDt*k)*a;
            } else m_followRate=0;
            const f32 armDist = 4.65f + .55f*v.handlingState.blend + std::clamp(spd * 0.055f, 0.0f, 1.35f);
            m_camHeaveSmooth += (v.h - m_camHeaveSmooth) * (1.0f - std::exp(-12.0f * safeDt));
            const glm::vec3 pivot(v.x, v.baseY + m_camHeaveSmooth + v.profile.height * 0.68f, v.z);
            const float viewYaw = rear ? v.yaw + 3.14159265f : m_chaseYaw;
            const glm::vec3 backDir = glm::normalize(glm::vec3(
                std::cos(m_chasePitch) * std::sin(viewYaw),
                -std::sin(m_chasePitch),
                std::cos(m_chasePitch) * std::cos(viewYaw)));
            const glm::vec3 fullCam = pivot - backDir * armDist + glm::vec3(0.0f, 0.35f, 0.0f);
            // Protect chase camera against clipping through houses or trunks with smooth spring pullback!
            const glm::vec3 toCam = fullCam - pivot;
            const f32 toCamLen = glm::length(toCam);
            f32 targetFrac = 1.0f;
            if (toCamLen > 0.2f) {
                const auto ch=physics.sweepCamera(scene,pivot,fullCam,.24f,0,m_activeIdx);
                if(ch.hit) targetFrac=std::clamp((ch.distance-.02f)/toCamLen,0.f,1.f);
            }
            m_chaseArmFrac=std::min(targetFrac,glm::mix(m_chaseArmFrac,targetFrac,1-std::exp(-7.5f*safeDt)));
            auto clip=[&](glm::vec3 start,glm::vec3 goal){
                const auto h=physics.sweepCamera(scene,start,goal,.24f,0,m_activeIdx);
                if(!h.hit) return goal;
                return glm::mix(start,goal,std::max(0.f,h.distance-.02f)/std::max(.001f,glm::distance(start,goal)));
            };
            const auto desired=pivot+toCam*m_chaseArmFrac;
            const auto next=glm::mix(camera.position,desired,1-std::exp(-16.f*safeDt));
            camera.position=clip(pivot,transition(pivot,cut || m_viewTransition>0 ? desired : clip(camera.position,next)));
            const glm::vec3 orbitFwd(std::sin(viewYaw), 0.0f, std::cos(viewYaw));
            const glm::vec3 lookTarget = pivot + orbitFwd * (2.2f+1.1f*handling::ramp(spd,8,35));
            const glm::vec3 lookDir = glm::normalize(lookTarget - camera.position);
            camera.orbitTarget = lookTarget;
            camera.yawDeg = glm::degrees(std::atan2(lookDir.z, lookDir.x));
            camera.pitchDeg = glm::degrees(std::asin(std::clamp(lookDir.y, -0.99f, 0.99f)));
            camera.rollDeg = glm::degrees(-v.roll * 0.22f);
            const f32 speedFov = camera.sensorHeightMm * std::clamp(0.90f - spd * 0.0045f, 0.74f, 0.92f);
            camera.focalLengthMm = glm::mix(camera.focalLengthMm, speedFov, 1.0f - std::exp(-8.0f * safeDt));
            camera.markMoved();
        }

        if(aether::envCStr("CYBRVYBE_AGENT_SESSION") && aether::envCStr("CYBR_TEST_DRIVE") && aether::envCStr("IV_LAMP_VIEW")){
            const float side=aether::envCStr("IV_LAMP_FRONT")?1.f:-1.f;
            const float y=v.profile.kind==1 ? .96f : .70f;
            const float offset=aether::envCStr("IV_LAMP_OPPOSITE") ? -1.65f : 1.65f;
            camera.position=v.currentWorldMatrix*glm::vec4(offset*side,y+.66f,side*5.55f,1);
            camera.orbitTarget=v.currentWorldMatrix*glm::vec4(0,y,side*1.60f,1);
            const auto dir=glm::normalize(camera.orbitTarget-camera.position);
            camera.yawDeg=glm::degrees(std::atan2(dir.z,dir.x));
            camera.pitchDeg=glm::degrees(std::asin(dir.y));
            camera.focalLengthMm=camera.sensorHeightMm*1.85f;
            camera.markMoved();
        }
        // Update live 16-ray ray-traced engine & suspension audio!
        updateRayTracedAcoustics(v, scene, physics, camera, cockpitFirstPerson, audio, safeDt);
    }
}

} // namespace aether
