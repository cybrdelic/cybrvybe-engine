#include "gameplay/vehicle_internal.hpp"

namespace aether {
namespace veh_detail {
VehicleProfile makeSupraProfile() {
    VehicleProfile p{};
    p.id = "supra27_rt";
    p.displayName = "Toyota Supra (2JZ-GTE)";
    p.glbRelPath = "assets/vehicles/supra27_rt.glb";
    p.kind = 0;
    p.mass = 1510.0f;
    p.length = 4.521f;
    p.width = 2.02f;
    p.height = 1.275f;
    p.wheelbase = 2.550f;
    p.track = 1.523f;
    p.cgHeight = 0.44f;
    p.frontFraction = 0.53f;
    p.unsprung[0] = 36.0f; p.unsprung[1] = 38.0f;
    p.spring[0] = 52000.0f; p.spring[1] = 48000.0f;
    p.damper[0] = 4400.0f; p.damper[1] = 4200.0f;
    p.antiroll[0] = 16500.0f; p.antiroll[1] = 13500.0f;
    p.tireRate = 255000.0f;
    p.travel = 0.090f;
    p.grip = 1.22f;
    p.lateralGripRatio = 0.94f;
    p.dragArea = 0.62f;
    p.rolling = 0.012f;
    p.coldKPa = 240.0f;
    p.ratedNm = 445.0f;
    p.idleRPM = 820.0f;
    p.redlineRPM = 7200.0f;
    p.stallRPM = 2800.0f;
    p.finalDrive = 3.133f;
    p.reverseRatio = 3.280f;
    p.gears = {3.827f, 2.360f, 1.685f, 1.312f, 1.000f, 0.793f};
    p.torqueCurve = {
        {0.0f, 0.0f}, {800.0f, 195.0f}, {1800.0f, 265.0f}, {3000.0f, 380.0f},
        {4200.0f, 445.0f}, {5400.0f, 435.0f}, {6400.0f, 390.0f}, {7000.0f, 330.0f}, {7400.0f, 0.0f}
    };
    p.efficiency = 0.94f;
    p.frontDriveMin = 0.0f; // Pure RWD Torsen LSD!
    p.frontDriveMax = 0.0f;
    p.hasTurbo = true;
    p.hasDoors = true;
    p.solidAxles = false;
    p.driverSeatEyeLocal = {0.34f, 1.07f, -0.22f};
    p.driverSeatHipLocal = {0.34f, 0.42f, -0.26f};
    p.doorEntryAnchorLocal = {1.38f, 0.72f, 0.05f};
    p.steeringTiltRad = 0.36f;
    return p;
}

// Kind 3 is reserved by the on-foot trial recorder.
VehicleProfile makeNovaProfile() {
    VehicleProfile p{};
    p.id = "nova80_rt";
    p.displayName = "NOVA 80-X V12";
    p.glbRelPath = "assets/vehicles/nova80_rt.glb";
    p.kind = 4;
    p.mass = 1240.f;
    p.length = 4.881f;
    p.width = 2.1501f;
    p.height = 1.161f;
    p.wheelbase = 2.86f;
    p.track = 1.761f;
    p.cgHeight = .39f;
    p.frontFraction = .5f;
    for (int axle = 0; axle < 2; ++axle) {
        p.unsprung[axle] = 39.f;
        p.spring[axle] = 68000.f;
        p.damper[axle] = 4600.f;
        p.antiroll[axle] = axle == 0 ? 15500.f : 12200.f;
    }
    p.tireRate = 235000.f;
    p.travel = .11f;
    p.grip = 1.18f;
    p.dragArea = .661f;
    p.rolling = .012f;
    p.ratedNm = 432.18f;
    p.idleRPM = 900.f;
    // Match the prototype's 430 rad/s full throttle shift at 90% of range.
    p.redlineRPM = 4462.f;
    p.stallRPM = 1900.f;
    p.finalDrive = 40.f/11.f;
    p.gears = {3.f,2.f,43.f/29.f,39.f/33.f,35.f/37.f,.8f};
    // Mean indicated torque across one firing interval, accounting for prototype losses.
    p.torqueCurve = {{0.f,0.f},{900.f,421.58f},{1800.f,432.18f},
                     {3400.f,429.75f},{5200.f,13.07f},{7200.f,0.f}};
    p.frontDriveMin = p.frontDriveMax = 0.f;
    p.hasDoors = false;
    p.driverSeatEyeLocal = {.30f,.93f,-.04f};
    p.driverSeatHipLocal = {.30f,.225f,-.045f};
    p.doorEntryAnchorLocal = {1.38f,.65f,.04f};
    return p;
}

VehicleProfile makeRav4Profile() {
    // Exact Canadian 2008 Toyota RAV4 4WD spec from cybr-drive/vehicles/rav4.json!
    VehicleProfile p{};
    p.id = "rav4_47_rt";
    p.displayName = "Toyota RAV4 4WD (2AZ-FE)";
    p.glbRelPath = "assets/vehicles/rav4_47_rt.glb";
    p.kind = 1;
    p.mass = 1562.0f;
    p.length = 4.650f;
    p.width = 1.98f;
    p.height = 1.687f;
    p.wheelbase = 2.664f;
    p.track = 1.560f;
    p.cgHeight = 0.60f;
    p.frontFraction = 0.57f;
    p.unsprung[0] = 44.0f; p.unsprung[1] = 39.0f;
    p.spring[0] = 38000.0f; p.spring[1] = 33000.0f;
    p.damper[0] = 3200.0f; p.damper[1] = 2850.0f;
    p.antiroll[0] = 9800.0f; p.antiroll[1] = 3500.0f;
    p.tireRate = 212000.0f;
    p.travel = 0.115f;
    p.grip = 1.06f;
    p.lateralGripRatio = 0.85f;
    p.dragArea = 0.91f;
    p.rolling = 0.0135f;
    p.coldKPa = 220.0f;
    p.ratedNm = 224.0f;
    p.idleRPM = 740.0f;
    p.redlineRPM = 6300.0f;
    p.stallRPM = 2500.0f;
    p.finalDrive = 3.080f;
    p.reverseRatio = 3.141f;
    p.gears = {3.938f, 2.194f, 1.411f, 1.019f};
    p.torqueCurve = {
        {0.0f, 0.0f}, {750.0f, 112.0f}, {1500.0f, 169.0f}, {2500.0f, 202.0f},
        {4000.0f, 224.0f}, {5000.0f, 216.0f}, {6000.0f, 197.0f}, {6300.0f, 175.0f}, {6500.0f, 0.0f}
    };
    p.efficiency = 0.935f;
    p.frontDriveMin = 0.50f;
    p.frontDriveMax = 1.00f;
    p.lockReleaseKmh = 40.0f;
    p.hasTurbo = false;
    p.hasDoors = true;
    p.solidAxles = false;
    p.driverSeatEyeLocal = {0.42f, 1.32f, 0.10f};
    p.driverSeatHipLocal = {0.42f, 0.68f, 0.04f};
    p.doorEntryAnchorLocal = {1.42f, 0.92f, 0.25f};
    p.steeringTiltRad = 0.44f;
    return p;
}

VehicleProfile makeWillysProfile() {
    VehicleProfile p{};
    p.id = "willys_mb_rt";
    p.displayName = "1944 Willys MB 4x4";
    p.glbRelPath = "assets/vehicles/willys_mb_rt.glb";
    p.kind = 2;
    p.mass = 1060.0f;
    p.length = 3.370f;
    p.width = 1.66f;
    p.height = 1.679f;
    p.wheelbase = 2.032f;
    p.track = 1.225f;
    p.cgHeight = 0.64f;
    p.frontFraction = 0.51f;
    p.unsprung[0] = 48.0f; p.unsprung[1] = 46.0f;
    p.spring[0] = 28000.0f; p.spring[1] = 30000.0f;
    p.damper[0] = 2400.0f; p.damper[1] = 2500.0f;
    p.antiroll[0] = 4500.0f; p.antiroll[1] = 4500.0f;
    p.tireRate = 185000.0f;
    p.travel = 0.160f;
    p.grip = 0.98f;
    p.lateralGripRatio = 0.82f;
    p.dragArea = 1.15f;
    p.rolling = 0.017f;
    p.coldKPa = 195.0f;
    p.ratedNm = 148.0f;
    p.idleRPM = 640.0f;
    p.redlineRPM = 4200.0f;
    p.stallRPM = 1750.0f;
    p.finalDrive = 4.88f;
    p.reverseRatio = 3.55f;
    p.gears = {2.665f, 1.564f, 1.000f};
    p.torqueCurve = {
        {0.0f, 0.0f}, {600.0f, 110.0f}, {1400.0f, 138.0f}, {2000.0f, 148.0f},
        {3000.0f, 132.0f}, {3800.0f, 108.0f}, {4400.0f, 0.0f}
    };
    p.efficiency = 0.90f;
    p.frontDriveMin = 0.50f;
    p.frontDriveMax = 0.50f;
    p.hasTurbo = false;
    p.hasDoors = false; // Authentic open-sided WWII Willys MB Jeep!
    p.solidAxles = true;
    p.driverSeatEyeLocal = {0.34f, 1.36f, -0.32f};
    p.driverSeatHipLocal = {0.34f, 0.74f, -0.36f};
    p.doorEntryAnchorLocal = {1.12f, 0.80f, -0.25f};
    p.steeringTiltRad = 0.56f;
    return p;
}

VehicleProfile makeVehicleProfile(u8 kind) {
    switch (kind) {
    case 0u: return makeSupraProfile();
    case 1u: return makeRav4Profile();
    case 2u: return makeWillysProfile();
    case 4u: return makeNovaProfile();
    default: return makeWillysProfile();
    }
}

VehicleInput driveRoute(DrivableVehicle& v,const VehicleManager& cars,const RoadCorridor* road,glm::vec3 player,float dt){
    VehicleInput cmd{};
    if(!road || !road->valid()) {
        v.range='P'; cmd.handbrake=true; cmd.brake=1; return cmd;
    }
    const int dir=v.trafficDir;
    static const bool eastEnabled = aether::envCStr("IV_ENABLE_EAST_BLOCK") != nullptr;
    static constexpr float stopsFull[2][7]={{393,350,298,217,128,85,49},{62,92,144,230,292,364,430}};
    static constexpr float stopsHero[2][7]={{196,174,152,128,104,78,52},{62,88,116,144,168,188,204}};
    const auto& stops = eastEnabled ? stopsFull : stopsHero;
    constexpr int lastStop=sizeof(stopsFull[0])/sizeof(float)-1;
    float remaining=dir*(stops[dir>0][v.stopIndex]-v.x);
    const float speed=std::abs(v.vz);
    const float offset=v.z-road->centerZ(v.x);
    float lane=dir*(2.1f+(v.x>257.f?.52f:1.04f)*(1-glm::smoothstep(2.f,14.f,remaining)));
    float gap=std::max(0.f,remaining);
    auto yield=[&](float x,float z,float clearance,float nose){
        float ahead=(x-v.x)*dir;
        if(ahead<=0 || ahead>25) return;
        float lateral=z-road->centerZ(x);
        if(std::abs(lateral-lane)<clearance || (ahead<6 && std::abs(lateral-offset)<clearance))
            gap=std::min(gap,std::max(0.f,ahead-nose));
    };
    for(auto& car:cars.vehicles()){
        if(&car==&v) continue;
        float side=(car.z-road->centerZ(car.x))*dir;
        float ahead=(car.x-v.x)*dir;
        if(ahead>-7 && ahead<20 && side>-.25f && side<1.04f) lane=dir*3.18f;
        yield(car.x,car.z,.5f*(v.profile.width+car.profile.width)+.12f,5.8f);
    }
    auto avoid=[&](glm::vec3 p){if(std::abs(p.y-v.baseY)<2) yield(p.x,p.z,1.65f,4.f);};
    avoid(player);
    for(auto p:cars.walkers) avoid(p);
    if(v.damage01>.78f) gap=0;
    if(v.stopIndex==lastStop && v.curbWait>0){
        v.engineRunning=false; v.range='P'; cmd.handbrake=true; cmd.brake=1; return cmd;
    }
    if(v.curbWait>0){
        v.curbWait=std::max(0.f,v.curbWait-dt);
        if(v.curbWait==0 && v.stopIndex<lastStop) ++v.stopIndex;
    }else if(remaining<.42f && speed<.22f) v.curbWait=6.f;
    if((gap<.36f && speed<.24f)||v.curbWait>0){
        v.range='P'; cmd.handbrake=true; cmd.brake=1; return cmd;
    }
    v.range='D'; v.reverseHoldTimer=0;
    float desired=std::min(7.7f-2.f*cars.roadWetness,std::sqrt(4.2f*gap));
    float heading=std::atan2(float(dir),dir*road->slopeDZDX(v.x+dir*4.f))-std::atan2((lane-offset)*dir,5.f+.4f*speed);
    cmd.steer=std::clamp(2.45f*std::remainder(heading-v.yaw,6.2831853f)-.48f*v.dyaw,-.74f,.74f);
    cmd.throttle=std::clamp(.115f*(desired-v.vz)+.052f,0.f,.45f);
    cmd.brake=std::clamp(.42f*(speed-desired),0.f,1.f);
    if(cmd.brake>0) cmd.throttle=0;
    return cmd;
}

} // namespace veh_detail

using namespace veh_detail;

void VehicleManager::appendHeadlights(Scene& scene) const {
    // stepDynamicEffects restores the manual lights every frame. Transient
    // beams must follow that reset, even when a parked car skips integration.
    auto& lights = scene.dynamicLights();
    for (const auto& v : m_vehicles) {
        if (!v.headlightsOn || v.headLightsBroken || lights.size() >= MAX_DYNAMIC_LIGHTS) continue;
        const bool vintage = v.profile.kind == 2u;
        // Emit outside each optical cover. Preserve total power in the
        // one-slot fallback and use the same crush transform as the reflectors.
        const glm::vec3 center = vintage ? glm::vec3(.36f,.94f,1.43f) :
            v.profile.kind==1 ? glm::vec3(.59f,.82f,2.16f) :
            v.profile.kind==4 ? glm::vec3(.67f,.53f,2.30f) : glm::vec3(.60f,.64f,2.18f);
        const int count=lights.size()+2<=MAX_DYNAMIC_LIGHTS ? 2 : 1;
        const auto& frame = v.lightsHeadGroup.entries.empty() ? v.currentWorldMatrix : v.lightsHeadGroup.rootMatrix;
        for(int k=0;k<count;++k) {
            const float side=count==1 ? 0.f : (k==0 ? 1.f : -1.f);
            DynamicLightGPU light{};
            const auto origin=frame*glm::vec4(side*center.x,center.y,center.z,1);
            const auto aim=v.currentWorldMatrix*glm::vec4(.009f*side,-.012f,1,0);
            light.posRadius=glm::vec4(glm::vec3(origin),.066f);
            light.dirSpot=glm::vec4(glm::normalize(glm::vec3(aim)),std::cos(glm::radians(32.f)));
            light.spotParams=glm::vec4(std::cos(glm::radians(14.f)),78.f,1.f,vintage ? 1.f : 2.f);
            light.colorIntensity=vintage ? glm::vec4(1,.79f,.51f,14000.f/count) : glm::vec4(1,.955f,.88f,26000.f/count);
            lights.push_back(light);
        }
    }
}

void VehicleManager::spawnVehicles(Scene& scene, const PhysicsWorld& physics, const std::vector<SceneVehicleSpawn>& specs) {
    if (!m_vehicles.empty() || specs.empty()) return;
    for (const auto& s : specs) {
        loadOneVehicle(scene, physics, makeVehicleProfile(s.kind), s.pos, s.yawRad);
    }
    if (m_vehicles.empty()) return;
    std::vector<DynamicVehicleOBB> obbs;
    obbs.reserve(m_vehicles.size());
    for (std::size_t vi = 0; vi < m_vehicles.size(); ++vi) {
        const auto& vv = m_vehicles[vi];
        DynamicVehicleOBB o{};
        o.vehicleIndex = static_cast<i32>(vi);
        o.world = vv.currentWorldMatrix;
        o.invWorld = vv.currentInvWorldMatrix;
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
        obbs.push_back(o);
    }
    physics.setDynamicVehicleOBBs(std::move(obbs));
    scene.rebuildEmissiveLights();
    scene.bumpTopologyVersion();
}

void VehicleManager::spawnFromSceneManifest(Scene& scene, const PhysicsWorld& physics) {
    spawnVehicles(scene, physics, scene.environment().vehicleSpawns);
}

void VehicleManager::startTraffic(Scene& scene,const PhysicsWorld& physics) {
    const RoadCorridor* road = scene.activeRoadCorridor();
    if (!road || !road->valid()) return;
    const bool eastEnabled = aether::envCStr("IV_ENABLE_EAST_BLOCK") != nullptr;
    for(int dir:{1,-1}){
        if(std::any_of(m_vehicles.begin(),m_vehicles.end(),[dir](const auto& v){return v.trafficDir==dir;})) continue;
        float x=dir>0?48.f:(eastEnabled?427.f:204.f);
        if(loadOneVehicle(scene,physics,dir>0?makeRav4Profile():makeSupraProfile(),
            {x,0,road->centerZ(x)+dir*road->laneHalfOffset},dir>0?1.3927f:-1.7489f,true)){
            auto& v=m_vehicles.back();
            v.trafficDir=dir; v.range='D'; v.engineRunning=true;
        }
    }
}

} // namespace aether
