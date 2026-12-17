#pragma once

#include "core/types.hpp"
#include "gameplay/panel_body.hpp"
#include "gameplay/handling.hpp"
#include "ecs/ecs.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"
#include "gameplay/weapon_audio.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <array>
#include <string>
#include <vector>

namespace aether {

class PhysicalCamera;
class DestructionSystem;

struct VehicleInput {
    f32 throttle = 0.0f;  // 0..1
    f32 brake = 0.0f;     // 0..1
    f32 steer = 0.0f;     // -1 (right) .. +1 (left)
    bool handbrake = false;
    bool toggleLightsOrLock = false;
    bool horn = false;
    bool toggleLights = false;
    bool cycleHandling = false;
    bool toggleTrial = false;
    bool toggleManual = false;
    int shift = 0;
    bool lookBack = false;
    int indicator = 0; // edge, 1 left, 2 right, 3 hazards
};

struct VehicleProfile {
    std::string id;
    std::string displayName;
    std::string glbRelPath;
    u8 kind = 0; // 0 = Supra 27, 1 = RAV4-47, 2 = Willys MB

    f32 mass = 1562.0f;
    f32 length = 4.60f;
    f32 width = 1.82f;
    f32 height = 1.68f;
    f32 wheelbase = 2.66f;
    f32 track = 1.56f;
    f32 cgHeight = 0.56f;
    f32 frontFraction = 0.54f;

    f32 unsprung[2] = {44.0f, 39.0f};
    f32 spring[2]   = {38000.0f, 33000.0f};
    f32 damper[2]   = {3200.0f, 2850.0f};
    f32 antiroll[2] = {10500.0f, 4500.0f};
    f32 tireRate    = 225000.0f;
    f32 travel      = 0.115f;

    f32 grip = 1.08f;
    f32 lateralGripRatio = 0.90f;
    f32 dragArea = 0.78f;
    f32 rolling = 0.013f;
    f32 coldKPa = 230.0f;

    f32 ratedNm = 224.0f;
    f32 idleRPM = 760.0f;
    f32 redlineRPM = 6500.0f;
    f32 stallRPM = 2400.0f;
    f32 finalDrive = 3.08f;
    f32 reverseRatio = 3.14f;
    std::vector<f32> gears;
    std::vector<std::pair<f32, f32>> torqueCurve; // (rpm, Nm)
    f32 efficiency = 0.93f;

    f32 frontDriveMin = 0.50f;
    f32 frontDriveMax = 1.00f;
    f32 lockReleaseKmh = 40.0f;
    bool hasTurbo = false;
    bool hasDoors = true;
    bool solidAxles = false;

    // Canonical local anchor coordinates (+Z fwd, +X left, +Y up, Y=0 road contact)
    glm::vec3 driverSeatEyeLocal{0.38f, 1.18f, 0.02f};
    glm::vec3 driverSeatHipLocal{0.38f, 0.52f, -0.05f};
    glm::vec3 doorEntryAnchorLocal{1.35f, 0.85f, 0.10f};
    f32 steeringTiltRad = 0.42f;
};

struct VehicleWheelState {
    glm::vec3 restHubLocal{0.0f};
    f32 radius = 0.34f;
    f32 effectiveRadius = 0.34f;
    f32 staticLoad = 3800.0f;
    f32 load = 3800.0f;
    f32 y = 0.0f;       // vertical displacement from static equilibrium
    f32 dy = 0.0f;      // suspension velocity
    f32 bump = 0.0f;
    f32 steer = 0.0f;
    f32 omega = 0.0f;
    f32 spinAngle = 0.0f;
    f32 inertia = 1.4f;
    f32 fx = 0.0f;
    f32 fy = 0.0f;
    f32 slip = 0.0f;
    float toe=0, camber=0, springLoss=0;
    f32 slipWatts = 0.f, damperDamage = 0.f;
    f32 surfaceRoughness = .12f, rollingScale = 1.f;
    f32 absValve = 1.0f;
    f32 rotorTemp = 24.0f;
    f32 treadTemp = 24.0f;
    f32 coreTemp = 24.0f;
    f32 relativeRate=0, audioLoad=0;
    bool hasAudioLoad=false;
    f32 pressureKPa = 230.0f;
    f32 airMass = 1.0f;
    f32 leakRate = 0.0f;
    f32 wear = 0.0f;
    bool punctured = false;

    // Cached road sample beneath this wheel from PhysicsWorld BVH
    f32 roadH = -0.44f;
    f32 roadGx = 0.0f;
    f32 roadGz = 0.0f;
    float film=0;
    f32 roadGrip = 1.0f;
    bool offRoad = false;
    bool grounded = true;
};

struct DrivableVehicle {
    std::map<u32,PanelBody> panels;
    VehicleProfile profile{};

    // Articulated Scene DynamicPropGroups (all static rigid BLASes -> 0 refits, 0 TLAS rebuilds!)
    struct Detached {
        Scene::DynamicPropGroup parts;
        glm::vec3 center{},pos{},velocity{},omega{};
        glm::mat3 basis{1};
        std::vector<glm::vec3> samples;
        float age=0;
        bool asleep=false;
    };
    Detached released[4]; // 0=DoorFL, 1=DoorFR, 2=FrontBumper, 3=RearBumper
    float hingeWear[4]{};
    Scene::DynamicPropGroup bodyGroup{};
    Scene::DynamicPropGroup frontCrushGroup{};
    Scene::DynamicPropGroup rearCrushGroup{};
    Scene::DynamicPropGroup doorFLGroup{};
    Scene::DynamicPropGroup doorFRGroup{};
    Scene::DynamicPropGroup steerGroup{};
    Scene::DynamicPropGroup wheelGroup[4]{};
    Scene::DynamicPropGroup glassWindshieldGroup{};
    Scene::DynamicPropGroup glassSideGroup{},leftPane{},rightPane{};
    Scene::DynamicPropGroup glassRearGroup{};
    Scene::DynamicPropGroup lightsHeadGroup{};
    Scene::DynamicPropGroup lightsTailGroup{};

    glm::vec3 doorFLPivotLocal{1.04f, 0.80f, 0.75f};
    glm::vec3 doorFRPivotLocal{-1.04f, 0.80f, 0.75f};
    glm::vec3 steerPivotLocal{0.38f, 0.82f, 0.35f};
    glm::vec3 boundsMinLocal{-1.0f, 0.0f, -2.2f};
    glm::vec3 boundsMaxLocal{ 1.0f, 1.5f,  2.2f};

    // Rigid-body & 240 Hz drivetrain state
    f32 x = 0.0f, z = 0.0f, baseY = -0.44f;
    f32 yaw = 0.0f;
    f32 vx = 0.0f, vz = 0.0f; // body-local lateral (+X left) & longitudinal (+Z fwd) velocity
    f32 dyaw = 0.0f;
    f32 h = 0.0f, dh = 0.0f;
    f32 roll = 0.0f, dr = 0.0f;
    f32 pitch = 0.0f, dp = 0.0f;
    f32 steerAngle = 0.0f;
    f32 steerLimit = 0.58f;
    f32 steerWheelAngle = 0.0f;

    // Engine, Turbo, Transmission & Fluids
    f32 rpm = 780.0f;
    int gear = 0; // 0-based forward gear index
    f32 shiftTimer = 0.0f;
    f32 shiftDuration = 0.22f;
    f32 reverseHoldTimer = 0.0f;
    f32 alignmentError=0;
    f32 suspensionDelta=0, tireScrub=0;
    f32 cgOffset = 0.0f;
    f32 throttleSmooth = 0.0f;
    f32 forwardAccel = 0.0f;
    f32 driveFront = 0.5f;
    f32 turboBoost = 0.0f;
    f32 bovPulse = 0.0f;
    f32 exhaustPop = 0.0f;
    f32 coolantTemp = 82.0f;
    f32 brakeLineP = 0.0f;
    char range = 'P'; // 'P', 'D', 'R', 'N'
    bool awdLock = false;
    bool tcEnabled = true;
    handling::State handlingState{};
    handling::Trial trial{};
    bool manual = false;
    int pendingShift = 0;
    bool engineRunning = false;
    bool headlightsOn = false;
    Scene::DynamicPropGroup lampElements[8]{};
    int indicator = 0;
    float flashTime = 0;
    bool cancelArmed = false, stopLights = false;
    int trafficDir=0, stopIndex=0;
    bool sharedMeshInstance = false;
    float curbWait=0;
    f32 hornCooldown = 0.0f;

    // Doors, Destruction & Plastic Crash Crush State
    f32 doorFLOpen01 = 0.0f;
    f32 doorFLTarget01 = 0.0f;
    f32 doorFROpen01 = 0.0f;
    f32 damage01 = 0.0f;
    f32 frontCrush01 = 0.0f;
    f32 rearCrush01 = 0.0f;
    // Contact response is never gated. Only damage and sound are coalesced.
    double contactClock=0;
    std::map<std::size_t,double> pairUntil;
    struct Contact {Entity obstacle=INVALID_ENTITY; int side=-1; double until=0;};
    std::array<Contact,8> recent{};
    bool poseDirty=false, settleHistory=false;
    f32 lastSuspClunkTime = -10.0f;
    bool windshieldBroken = false;
    bool sideGlassBroken = false, leftBroken=false, rightBroken=false;
    bool rearGlassBroken = false;
    bool headLightsBroken = false;
    bool tailLightsBroken = false;
    f32 simTime = 0.0f;

    std::array<VehicleWheelState, 4> wheels{};
    glm::mat4 currentWorldMatrix{1.0f};
    glm::mat4 currentInvWorldMatrix{1.0f};
    bool hasPrevTransform = false;

    // Cached dynamic light indices for active headlights / taillights
};

struct VehicleRayHit {
    bool hit = false;
    i32 vehicleIndex = -1;
    f32 distance = 0.0f;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    // Part hit classification: 0=body, 1=windshield, 2=sideGlass, 3=rearGlass, 4=headlight, 5=taillight, 6..9=wheel 0..3
    u8 partKind = 0;
};

class VehicleManager {
public:
    enum class SeatPhase : u8 {
        OnFoot = 0,
        Entering = 1,
        Driving = 2,
        Exiting = 3
    };

    std::vector<glm::vec3> walkers;
    void startTraffic(Scene&,const PhysicsWorld&);
    void spawnVehicles(Scene& scene, const PhysicsWorld& physics, const std::vector<SceneVehicleSpawn>& specs);
    void spawnFromSceneManifest(Scene& scene, const PhysicsWorld& physics);
    void clear();

    bool hasVehicles() const { return !m_vehicles.empty(); }
    void appendHeadlights(Scene& scene) const;
    const std::vector<DrivableVehicle>& vehicles() const { return m_vehicles; }
    std::vector<DrivableVehicle>& vehicles() { return m_vehicles; }

    bool isInVehicle() const { return m_phase != SeatPhase::OnFoot && m_activeIdx >= 0; }
    bool isDriving() const { return m_phase == SeatPhase::Driving && m_activeIdx >= 0; }
    // Keep driver character visible in 3P chase cam and open-top Willys MB; only hide in closed-cabin 1P cockpit
    bool isDriverHidden(bool cockpitFirstPerson) const {
        if (m_phase != SeatPhase::Driving || m_activeIdx < 0) return false;
        const auto& v = m_vehicles[static_cast<std::size_t>(m_activeIdx)];
        return cockpitFirstPerson && (v.profile.kind != 2u);
    }
    float seatedWeight() const {return isDriving()?1.f:(isInVehicle()?m_seatedWeight:0.f);}
    SeatPhase seatPhase() const { return m_phase; }
    float roadWetness=0;
    i32 activeVehicleIndex() const { return m_activeIdx; }
    const DrivableVehicle* activeVehicle() const {
        return (m_activeIdx >= 0 && static_cast<std::size_t>(m_activeIdx) < m_vehicles.size()) ? &m_vehicles[static_cast<std::size_t>(m_activeIdx)] : nullptr;
    }

    // Proximity prompt & flawless enter/exit API
    i32 findNearestEnterableVehicle(const glm::vec3& playerPos, f32 maxDist = 3.2f) const;
    std::string buildPrompt(const glm::vec3& playerPos) const;
    bool tryToggleEnterExit(glm::vec3& playerPos, f32& playerYaw, Scene& scene, const PhysicsWorld& physics, WeaponAudioEngine& audio);
    bool enterVehicleByIndex(i32 idx, glm::vec3& playerPos, f32& playerYaw, WeaponAudioEngine& audio, bool immediate = false);
    void forceExitImmediate(glm::vec3& playerPos, const PhysicsWorld& physics, Scene& scene, WeaponAudioEngine& audio);

    // Step 240 Hz physics, crashes, enter/exit transitions, ray-traced engine & suspension audio, and transforms
    void update(Scene& scene,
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
                f32 dt);

    // Bullet raycast & destructive damage against all parked/moving vehicles!
    VehicleRayHit raycastVehicles(const glm::vec3& origin, const glm::vec3& dir, f32 maxDist) const;
    void onBulletHitVehicle(const VehicleRayHit& hit,
                            const glm::vec3& rayDir,
                            u8 weaponType,
                            Scene& scene,
                            WeaponAudioEngine& audio,
                            DestructionSystem* destruction);

    // Player capsule push-out against parked/moving cars (so you never walk straight through a car!)
    void resolveCharacterCollision(glm::vec3& playerPos, glm::vec3& playerVel, f32 radius) const;

private:
    struct SharedVehiclePart {
        u32 meshId = 0;
        u32 materialId = 0;
        glm::mat4 localM{1.0f};
    };
    std::unordered_map<std::string, std::vector<SharedVehiclePart>> m_sharedTemplates;
    bool loadOneVehicle(Scene& scene, const PhysicsWorld& physics, const VehicleProfile& prof, glm::vec3 spawnXZ, f32 spawnYawRad, bool sharedTraffic = false);
    void stepVehicleSubstep(DrivableVehicle& v, const VehicleInput& in, f32 dt,
                            Scene& scene, const PhysicsWorld& physics, WeaponAudioEngine& audio, DestructionSystem* destruction);
    void solveVehicleObstaclesAndCrashes(DrivableVehicle& v, glm::vec3 previous,
                                         Scene& scene, const PhysicsWorld& physics, WeaponAudioEngine& audio, DestructionSystem* destruction);
    void syncVehicleTransforms(Scene& scene, DrivableVehicle& v);
    void updateRayTracedAcoustics(const DrivableVehicle& v, const Scene& scene, const PhysicsWorld& physics,
                                  const PhysicalCamera& camera, bool cockpitView, WeaponAudioEngine& audio, f32 dt);
    bool computeSafeExitPoint(glm::vec3& target, const DrivableVehicle& v, const Scene& scene, const PhysicsWorld& physics) const;

    std::vector<DrivableVehicle> m_vehicles;
    std::vector<DynamicVehicleOBB> m_cachedObbs;
    float m_seatedWeight=0;
    SeatPhase m_phase = SeatPhase::OnFoot;
    i32 m_activeIdx = -1;
    f32 m_phaseTimer = 0.0f;
    glm::vec3 m_enterStartPos{0.0f};
    glm::vec3 m_exitTargetPos{0.0f};
    float m_manualLook=0, m_followRate=0, m_viewTransition=0;
    bool m_inCockpit=false;
    glm::vec3 m_transitionStart{};
    f32 m_chaseYaw = 0.0f;
    f32 m_chasePitch = 0.16f;
    bool m_rearView = false;
    bool m_chaseInit = false;
    f32 m_chaseArmFrac = 1.0f;
    f32 m_camHeaveSmooth = 0.0f;
    f32 m_listenerDistance = -1.f;
    f32 m_acousticTimer = 0.0f;
    WeaponAudioEngine::VehicleAudioState m_cachedAudio{};
};

} // namespace aether
