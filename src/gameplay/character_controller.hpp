#pragma once

#include "core/types.hpp"
#include "gameplay/camera.hpp"
#include "gameplay/collision_debugger.hpp"
#include "gameplay/geometry_solver.hpp"
#include "gameplay/secondary_motion.hpp"
#include "gameplay/weapon_audio.hpp"
#include "gameplay/foot_contact.hpp"
#include "gameplay/weapon_rig.hpp"
#include "physics/active_ragdoll_bridge.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <memory>
#include <string>

namespace aether {

class DestructionSystem;
class VehicleManager;
struct StreetLife;

enum class CharacterAnimState : u8 {
    Idle = 0,
    Walk = 1,
    Sprint = 2,
    Airborne = 3,
    Wave = 4
};

struct CharacterInput {
    f32 moveForward = 0.0f;  // +1 = W, -1 = S
    f32 moveRight   = 0.0f;  // +1 = D, -1 = A
    bool sprint = false;
    bool cruiseRun = false;         // Auto-Sprint cruise jog (3.15 m/s) before full sprint ramp
    bool strafeLock = false;        // Hold/override: combat strafe-lock (A/D lateral strafe, S backpedal, face camera)
    bool jumpPressed = false;
    bool slidePressed = false;      // Left Ctrl / C / X: athletic tactical sprint-slide
    bool crouchHeld = false;        // Hold Left Ctrl / C: continuous downhill slope power-slide & land-into-slide
    bool wavePressed = false;
    bool toggleFirstPerson = false; // V: toggle 3rd-person over-the-shoulder vs 1st-person view
    bool swapShoulder = false;      // X: toggle right/left 3rd-person shoulder offset
    bool toggleOpticZoom = false;   // B: toggle MK18 G33 3x magnifier in 1st-person ADS
    bool shovePressed = false;      // J: physical shove stagger (195N Zero-Root / 340N V7 PhysAnim)
    bool knockdownPressed = false;  // K: 940N knockdown tackle -> 0% ragdoll -> floor-push get-up -> walk-out
    bool toggleRagdoll = false;     // T: toggle cybr::motion Active Ragdoll vs clip playback
    bool toggleZeroRoot = false;    // Z: toggle Phase 2 Zero-Root RL (0N/0Nm) vs V7 AAA PhysAnim
    bool toggleStrafeLock = false;  // Q: toggle combat strafe-lock locomotion
    bool toggleParkour = false;     // B: toggle autonomous parkour assist (disable to test high-speed trip ragdoll!)
    u8   weaponType = 0;            // 0=None, 1=Carbine (CYBR-MK18), 2=Shotgun, 3=Pistol
    bool weaponAds = false;         // Raise weapon into 7-DOF ADS stance
    bool weaponFire = false;        // Pull trigger (live recoil + muzzle flash + tracer bolts!)
    f32  weaponAimPitch = 0.0f;     // Aim pitch radians
    f32  weaponAimYawRel = 0.0f;    // Relative aim yaw radians
    bool hasAimYawOverride = false; // Optional world-space character facing yaw during strafeLock (decouples cinematic camera orbit from weapon aim!)
    f32  aimYawOverrideRad = 0.0f;
    bool launchChargerCar = false;  // Trigger live moving 1969 Dodge Charger boulevard run!
    bool resetChargerCar = false;   // Reset Dodge Charger back to staging position
    // Tactical & Open-World actions (Cover, Draw/Holster, Reload, Loot Pickup, Inspect, Melee, Terminal, Car Enter/Drive/Exit!)
    cybr::motion::CoverMode      coverMode         = cybr::motion::CoverMode::None;
    cybr::motion::TacticalAction tacticalAction    = cybr::motion::TacticalAction::None;
    f32                          actionPhase01     = 0.0f;
    bool                         hasInteractTarget = false;
    glm::vec3                    interactTargetW{0.0f};
    f32                          interactYawRad    = 0.0f;
    f32                          steerWheelRad     = 0.0f;
    bool                         carStageCourtyard = false; // Stage articulated 1969 Charger at South Courtyard facing East (+X) for Enter/Drive/Exit!
    f32                          carDoorOpen01     = 0.0f;  // 0=closed, 1=wide open (-62 deg around A-pillar hinge)
    f32                          carDriveSpeedMps  = 0.0f;  // Driven forward speed while SeatedDrive
    bool                         consoleActivated  = false; // Cyber Security Terminal screen amber -> electric cyan
    bool                         showBackSlingRifle= false; // Mount real 3D MK18 diagonally across Spine2 when holstered
    u8                           pistolMode        = 0;     // 0=Hidden, 1=OnLootCrate, 2=InHand, 3=Inspect, 4=HipHolster
    bool                         meleeSmashPulse   = false; // Apply physical push-kick impulse to nearby dynamic crates!
    bool                         suppressAutoParkour = false; // Suppress autonomous mantle/vault when interacting with consoles/crates/cover!
    f32                          camZoomBias       = 0.0f;  // Optional per-stage camera distance adjustment (e.g. tight inspect / wide driving)
    f32 lookDeltaYawDeg = 0.0f;
    f32 lookDeltaPitchDeg = 0.0f;
};

class PlayableCharacterController {
public:
    bool active = false;
    bool headlessPhysics = false;    // Zero-skeleton / zero-Vulkan physics-only mode (--headless-physics)
    bool firstPerson = false;
    bool grounded = true;
    bool useActiveRagdoll = true;    // cybr::motion pure-C++20 V7 AAA PhysAnim + Euphoria Active Ragdoll enabled by default!
    bool useZeroRootPolicy = false;  // Default: V7 AAA PhysAnim (200Hz + 7-DOF IK); [Z] toggles Phase 2 Zero-Root RL (0N/0Nm)
    bool enableParkour = true;       // [B] toggles autonomous 360-deg speed-vault / mantle / portal slide assist
    bool strafeLock = false;         // Combat strafe-lock (A/D lateral strafe, S backpedal, face camera aim)
    u32 skeletonId = 0;

    glm::vec3 position{0.0f};
    glm::vec3 headWorldPos{0.0f, 1.55f, 0.0f};
    glm::vec3 velocity{0.0f};
    f32 charYawRad = -1.5707963f; // local +Z faces (sin(yaw), 0, cos(yaw))
    f32 camYawRad  = -1.5707963f; // direction camera looks in XZ
    f32 camPitchRad = -0.045f;    // eye-level AAA 3rd-person action pitch
    f32 springArmDist = 3.55f;
    f32 eyeClearance = .115f;
    f32 currArmDist = 3.55f;

    f32 capsuleRadius = 0.34f;
    f32 capsuleHeight = 1.72f;
    f32 walkSpeed = 1.48f;
    f32 sprintSpeed = 4.05f;
    f32 jumpVelocity = 6.6f;

    CharacterAnimState animState = CharacterAnimState::Idle;
    f32 waveTimer = 0.0f;

    // Resolve clip indices once when attached to a skeleton
    u32 clipIdle = 0;
    u32 clipWalk = 0;
    u32 clipTurn = 0;
    u32 clipWave = 0;
    bool hasWaveClip = false;

    void reset();
    void attachToSkeleton(Scene& scene, u32 skelId, glm::vec3 startPos, f32 startYawRad);
    void spawnOrAttach(Scene& scene, glm::vec3 startPos, f32 startYawRad);
    bool startHeadlessPhysics(Scene& scene, glm::vec3 startPos, f32 startYawRad);
    void step(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera,
              const CharacterInput& input, f32 dt);
    // Called after physics.step() and before scene.stepAnimations() for exact DLSS-RR PrevTransform motion vectors
    void postPhysicsUpdate(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 dt);

    void triggerShove(f32 forceN = 0.0f);
    void triggerKnockdown(f32 forceN = 940.0f);
    void resetRagdollPose(Scene& scene);
    bool isRagdollRunning() const { return m_ragdoll && m_ragdoll->isRunning() && useActiveRagdoll; }
    bool isNativeMotionCpp() const { return m_ragdoll && m_ragdoll->isNativeCpp(); }
    int  motionMujocoVersion() const { return m_ragdoll ? m_ragdoll->mujocoVersion() : 0; }
    double motionLastStepMs() const { return m_ragdoll ? m_ragdoll->lastStepMs() : 0.0; }
    ActiveRagdollTelemetry ragdollTelemetry() const {
        return m_ragdoll ? m_ragdoll->telemetry() : ActiveRagdollTelemetry{};
    }
    bool isActionCarHitDone() const { return m_carHitDone; }
    bool isActionCarActive() const  { return m_carActive; }
    glm::vec3 actionCarPos() const  { return m_carPos; }
    glm::vec3 chargerDriverSeatWorld() const;
    glm::vec3 chargerDoorWaitWorld() const;
    const CollisionDebugger& collisionDebugger() const { return m_colDebug; }

    // Tactile gunplay HUD telemetry & procedural weapon audio cues
    f32 reticleSpread01() const { return std::clamp(m_reticleSpread, 0.0f, 1.0f); }
    f32 adsAlpha() const        { return std::clamp(m_adsAlpha, 0.0f, 1.0f); }
    f32 hitMarkerAlpha() const  { return (m_hitMarkerTimer > 0.001f) ? std::clamp(m_hitMarkerTimer / 0.14f, 0.0f, 1.0f) : 0.0f; }
    bool opticMagnified() const { return m_opticZoom3x; }
    bool opticTelemetryValid() const { return m_opticTelemetryValid; }
    glm::vec3 opticBoreTargetW() const { return m_opticBoreTargetW; }
    glm::vec3 opticWindowCenterW() const { return m_opticWindowCenterW; }
    f32 opticWindowRadiusM() const { return m_opticWindowRadiusM; }
    f32 shoulderSide() const { return m_shoulderSideSmooth; }
    void playDryFireAudio()          { m_weaponAudio.playDryFire(); }
    void playReloadAudio(int stage)  { m_weaponAudio.playReloadCue(stage); }
    void playDoorHingeAudio(bool op) { m_weaponAudio.playDoorHinge(op); }
    void playDoorSlideAudio(bool op) { m_weaponAudio.playDoorSlide(op); }
    void playDoorBreachAudio()       { m_weaponAudio.playDoorBreach(); }
    void setWeaponAmmoEmpty(bool empty) { m_weaponAmmoEmpty = empty; }
    void setOpticMagnified(bool mag)    { m_opticZoom3x = mag; }
    void setWorldSystems(DestructionSystem* d, VehicleManager* v, StreetLife* life=nullptr) { m_destruction = d; m_vehicles = v; m_people = life; }
    WeaponAudioEngine& weaponAudio()    { return m_weaponAudio; }
    void teleportTo(Scene& scene, glm::vec3 newPos, f32 newYawRad);
    void hideWeaponsAndOpticForVehicle(Scene& scene);
    void syncVehicleDriverAvatar(Scene& scene, const glm::mat4& vehicleWorldM,
                                 const glm::vec3& seatHipLocal, const glm::vec3& steerPivotLocal,
                                 f32 steerTiltRad, f32 steerAngleRad, bool hideAvatar, f32 seatedWeight=1.f, bool lowCabin=false);

    const char* stateLabel() const;

private:
    enum class HandFingerPreset : u8 {
        Relaxed = 0,
        Athletic = 1,
        PistolGrip = 2,
        ForegripWrap = 3,
        TightGrasp = 4,
        PointTap = 5,
        SupportWrap = 6,
        SaluteFlat = 7,
        WaveOpen = 8,
    };

    void updateCameraRig(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 safeDt);
    void updateActionProps(Scene& scene, const PhysicsWorld& physics, const PhysicalCamera* camera, f32 safeDt);
    void ensureGeometryMetrics(Scene& scene);
    void cacheHandJointIndices(Scene& scene);
    void solveTwoBoneArmIK(SkeletonData& skel, const glm::mat4& charRootM,
                           i32 iArm, i32 iFore, i32 iHand, i32 iMid,
                           const glm::vec3& targetPalmW, const glm::vec3& poleDirW,
                           const glm::vec3* knownFingerDirW = nullptr);
    void alignHandAndForearmTwist(SkeletonData& skel, const glm::mat4& charRootM,
                                  i32 iArm, i32 iFore, i32 iHand,
                                  const glm::vec3& desiredFingersW,
                                  const glm::vec3& desiredPalmNormalW);
    void applyClaviclePreReach(SkeletonData& skel, const glm::mat4& charRootM,
                               bool isLeft, const glm::vec3& tgtPalmW, f32 maxWeight = 0.28f);
    void solveTwoBoneLegFloorIK(SkeletonData& skel, const glm::mat4& charRootM,
                                f32 leftFloorY, f32 rightFloorY, const glm::vec3& charFwdW,
                                const PhysicsWorld* physics = nullptr, const Scene* scene = nullptr,
                                f32 speedXZ = 0.0f, f32 gaitPhase = 0.0f, f32 dt = 0.0f);
    void applyUniversalSkeletonInertializer(SkeletonData& skel, const glm::mat4& charRootM,
                                            const std::string& curState,
                                            bool isKo, bool isAirborne, f32 safeDt);
    void applyProceduralHandFingers(SkeletonData& skel, bool isLeft, HandFingerPreset preset, f32 triggerPull01 = 0.0f);
    void updateChargerArticulated(Scene& scene, const glm::mat4& carRootM, f32 doorOpenRad, f32 wheelSpinRad, bool updatePrev);

    f32 m_leanPitchRad = 0.0f;
    // Physically grounded movement feel (turn-banking, accel/braking inertia, landing absorption, stride rhythm)
    f32 m_prevMoveYawRad = 0.0f;
    bool m_hasPrevMoveYaw = false;
    glm::vec2 m_prevMoveVelXZ{0.0f};
    f32 m_yawRateSmooth = 0.0f;
    f32 m_accelFwdSmooth = 0.0f;
    f32 m_bankRollSmooth = 0.0f;
    f32 m_drivePitchSmooth = 0.0f;
    f32 m_turnLeadYawSmooth = 0.0f;
    f32 m_stopBrakeCooldown = 0.0f;
    f32 m_curbLiftSmooth = 0.0f;
    f32 m_wallShoulderShift = 0.0f;
    glm::vec3 m_gaitLead{}, m_viewOffset{};
    bool m_previousEye=false;
    float m_blendEye=0;
    f32 m_streetArmFrac = 1.0f;
    f32 m_sprintFovSmooth = 0.0f;
    f32 m_shoulderSideTarget = 1.0f;
    f32 m_shoulderSideSmooth = 1.0f;
    bool m_opticZoom3x = false;
    f32 m_opticZoomSmooth = 0.0f;
    f32 m_wallPullback = 0.0f;
    bool m_opticTelemetryValid = false;
    glm::vec3 m_opticBoreTargetW{0.0f};
    glm::vec3 m_opticWindowCenterW{0.0f};
    f32 m_opticWindowRadiusM = 0.020f;
    f32 m_landCompress = 0.0f;
    f32 m_landCompressVel = 0.0f;
    bool m_wasAirborneAnim = false;
    f32 m_prevAirVelY = 0.0f;
    FootContact m_footContact{};
    f32 m_gaitPhase = 0.0f;
    f32 m_camRollSmooth = 0.0f;
    bool m_firstPose = true;
    glm::vec3 m_camAnchorSmooth{0.0f, 1.08f, 0.0f};
    bool m_camAnchorInit = false;
    f32 m_sprintZoomSmooth = 0.0f;
    f32 m_slideCamHold = 0.0f;
    f32 m_overheadCeilSmooth = 2.60f;
    f32 m_camLiftSmooth = 0.02f;
    f32 m_camShoulderSmooth = 0.22f;
    f32 m_camPitchSmooth = -0.045f;
    f32 m_camLotusLiftSmooth = 0.0f;
    glm::vec3 m_camPosSmooth{0.0f};
    bool m_camPosSmoothInit = false;

    // Stashed steering commands from controller.update() -> consumed in postPhysicsUpdate()
    f32 m_cmdVTgt = 0.0f;
    f32 m_cmdVyTgt = 0.0f;
    f32 m_cmdWzTgt = 0.0f;
    bool m_cmdJump = false;
    bool m_cmdSlide = false;
    bool m_cmdCrouchHeld = false;
    bool m_cmdSprint = false;
    bool m_hasPendingStep = false;
    bool m_hasLookDir = false;
    glm::vec3 m_cmdLookDir{0.0f, 0.0f, 1.0f};
    cybr::motion::WeaponCommand m_cmdWeapon{};
    TacticalBridgeCommand m_cmdTactical{};
    bool m_cmdCarStageCourtyard = false;
    f32  m_cmdCarDoorOpen01     = 0.0f;
    f32  m_cmdCarDriveSpeedMps  = 0.0f;
    bool m_cmdConsoleActivated  = false;
    bool m_cmdShowBackSlingRifle = false;
    u8   m_cmdPistolMode        = 0;
    bool m_cmdMeleeSmashPulse   = false;
    bool m_cmdSuppressParkour   = false;
    f32  m_cmdCamZoomBias       = 0.0f;

    // Auto-measured Character Anthropometry + Firearm & Vehicle Geometry Metrics (ZERO hardcoded lengths/radii!)
    CharacterAnthropometry m_charAnthro{};
    FirearmMetrics m_rifleMetrics{};
    FirearmMetrics m_shotgunMetrics{};
    FirearmMetrics m_pistolMetrics{};
    VehicleMetrics m_carMetrics{};
    bool m_propMetricsReady = false;
public:
    void invalidatePropArt() { m_propMetricsReady=false; m_rifleWasVisible=false; m_flashParked=false; for (auto& fx : m_effects) { fx.lineParked=fx.burstParked=fx.fragmentParked=false; } }
private:
    glm::vec3 m_animationPivot{};
    f32  m_coverCornerLeanSmooth = 0.38f;
    f32  m_ropeSimTime = 0.0f;
    f32  m_leftForegripSmooth = 1.0f;
    f32  m_rifleRightIkSmooth = 0.0f;
    f32  m_rollRifleBlend = 0.0f;
    f32  m_lowHidePoleBlend = 0.0f;
    f32  m_pistolIkSmooth = 0.0f;
    glm::mat4 m_rifleSmoothM{1.0f};
    glm::vec3 m_prevRifleChestW{0.0f};
    bool m_hasRifleSmooth = false;
    glm::vec3 m_prevBakedRifleRel{0.0f};
    bool m_hasPrevBakedRifleRel = false;
    glm::vec3 m_prevBakedPistolRel{0.0f};
    bool m_hasPrevBakedPistolRel = false;
    glm::mat4 m_holsterStartRifleM{1.0f};
    bool m_hasHolsterStartRifle = false;
    glm::mat4 m_pistolSmoothM{1.0f};
    bool m_hasPistolSmooth = false;
    glm::vec3 m_previousChest{};
    glm::mat4 m_holsterStartPistolM{1.0f};
    bool m_hasHolsterStartPistol = false;
    glm::quat m_prevFingerRot[2][5][3]{};
    bool m_hasPrevFingers = false;
    CollisionDebugger m_colDebug{};

    // Live 3D Weapon / Arm-IK / 30-Bone Finger Curl cached Mixamo joint indices
    i32 m_hipsJoint   = -1;
    i32 m_spineJoint  = -1;
    i32 m_spine1Joint = -1;
    i32 m_spine2Joint = -1;
    i32 m_neckJoint   = -1;
    i32 m_headJoint   = -1;
    i32 m_lClavJoint  = -1;
    i32 m_rClavJoint  = -1;
    i32 m_lUpLegJoint = -1;
    i32 m_lLegJoint   = -1;
    i32 m_lFootJoint  = -1;
    i32 m_lToeJoint   = -1;
    i32 m_rUpLegJoint = -1;
    i32 m_rLegJoint   = -1;
    i32 m_rFootJoint  = -1;
    i32 m_rToeJoint   = -1;

    struct JointInertialSlot {
        i32 index = -1;
        bool isShoulder = false;
        glm::quat prevRot{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 offAxis{0.0f, 1.0f, 0.0f};
        f32 offAng = 0.0f;
        f32 offVel = 0.0f;
        f32 timer  = 0.0f;
        f32 dur    = 0.14f;
        bool hasPrev = false;
    };
    std::vector<JointInertialSlot> m_inertJoints;
    std::string m_prevInertState;
    glm::vec3 m_prevInertPelvisLocal{0.0f};
    glm::vec3 m_prevInertPelvisDp{0.0f};
    glm::vec3 m_pelvisInertOff{0.0f};
    f32 m_pelvisInertTimer = 0.0f;
    f32 m_pelvisInertDur   = 0.14f;
    bool m_hasPrevInertPelvis = false;
    bool m_hasPrevInertPelvisDp = false;
    bool m_prevInertWasKo = false;
    SecondaryMotionRig m_secondary{};
    i32 m_rArmJoint   = -1;
    i32 m_rForeJoint  = -1;
    i32 m_rHandJoint  = -1;
    i32 m_rMidJoint   = -1;
    i32 m_lArmJoint   = -1;
    i32 m_lForeJoint  = -1;
    i32 m_lHandJoint  = -1;
    i32 m_lMidJoint   = -1;
    // 5 fingers (Thumb, Index, Middle, Ring, Pinky) x 3 phalanges per hand = 30 finger bones!
    i32 m_lFingerJoints[5][3]{};
    i32 m_rFingerJoints[5][3]{};
    bool m_rifleWasVisible   = false;
    bool m_shotgunWasVisible = false;
    bool m_pistolWasVisible  = false;
    i32 m_prevShotsFired = 0;
    bool m_shotFiredPending = false;
    f32  m_shotPitchKickRad = 0.0f;
    f32 m_muzzleFlashTimer = 0.0f;
    f32 m_recoilKickM = 0.0f;
    f32 m_recoilFlipRad = 0.0f;
    f32 m_recoilFlipVel = 0.0f;
    f32 m_recoilPitchDeg = 0.0f;
    f32 m_recoilPitchVel = 0.0f;
    f32 m_recoilYawDeg = 0.0f;
    f32 m_recoilYawVel = 0.0f;
    f32 m_recoilRollDeg = 0.0f;
    f32 m_recoilRollVel = 0.0f;
    f32 m_recoilFovKick = 0.0f;
    f32 m_pistolSlideKick = 0.0f;
    f32 m_pistolHammerKick = 0.0f;
    f32 m_pistolWristRoll = 0.0f;
    f32 m_pistolWristRollVel = 0.0f;
    f32 m_rifleBoltKick = 0.0f;
    f32 m_g33FlipSmooth = 1.0f; // 1.0 = flipped 98 deg STS aside (1x), 0.0 = flipped inline behind EOTech (3x optical mag!)
    f32 m_sprintViewSmooth = 0.0f;
    cybr::motion::WeaponType m_prevWeaponType = cybr::motion::WeaponType::None;
    bool m_weaponAmmoEmpty = false;
    f32 m_adsAlpha = 0.0f;
    f32 m_fpEyeHeightSmooth = 1.56f;
    bool m_fpEyeHeightInit = false;
    f32 m_viewSwayX = 0.0f;
    f32 m_viewSwayY = 0.0f;
    f32 m_reticleSpread = 0.0f;
    f32 m_hitMarkerTimer = 0.0f;
    bool m_flashParked = false;
    u32 m_vfxParkClearVer = ~0u;
    struct EffectState {
        bool fresh=true;
        bool lineParked=false, burstParked=false, fragmentParked=false;
        float angle=0;
        f32 m_tracerTimer = 0.0f;
        f32 m_tracerDur = 0.060f;
        f32 m_tracerDist = 30.0f;
        f32 m_impactTimer = 0.0f;
        f32 m_impactDur = 0.090f;
        glm::vec3 m_impactPos{0.0f};
        glm::vec3 m_impactNorm{0.0f, 1.0f, 0.0f};
        f32 m_impactScale = 1.0f;
        f32 m_shellTimer = 0.0f;
        glm::vec3 m_shellPos{0.0f};
        glm::vec3 m_shellVel{0.0f};
        glm::vec3 m_shellEuler{0.0f};
        glm::vec3 m_shellSpin{0.0f};
        glm::vec3 m_tracerOrigin{0.0f};
        glm::vec3 m_tracerDir{1.0f, 0.0f, 0.0f};
    };
    std::array<EffectState,Scene::effectSlots> m_effects{};
    size_t m_effectCursor=0;
    u32 m_shotRng = 0x9E3779B9u;
    f32 m_triggerPullSmooth = 0.0f;
    WeaponAudioEngine m_weaponAudio{};
    DestructionSystem* m_destruction = nullptr;
    VehicleManager* m_vehicles = nullptr;
    StreetLife* m_people = nullptr;

    // Live Moving & Drivable Articulated 1969 Dodge Charger R/T state
    bool m_carActive = false;
    bool m_carBraking = false;
    bool m_carHitDone = false;
    bool m_carCourtyardInited = false;
    glm::vec3 m_carPos{54.5f, 0.0f, 14.05f};
    f32 m_carYawRad = 0.0f;
    f32 m_carSpeed = 0.0f;
    f32 m_carPitchRad = 0.0f;
    f32 m_carDoorRad = 0.0f;
    f32 m_carWheelSpinRad = 0.0f;

    std::unique_ptr<ActiveRagdollBridge> m_ragdoll;
    mutable std::string m_stateLabelCache;
};

} // namespace aether
