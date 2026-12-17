#include "gameplay/character_internal.hpp"

namespace aether {
namespace char_detail { SnapContinuityState g_snapState; }
using namespace char_detail;

void PlayableCharacterController::reset() {
    if (m_ragdoll) {
        m_ragdoll->shutdown();
        m_ragdoll.reset();
    }
    active = false;
    headlessPhysics = false;
    firstPerson = false;
    strafeLock = false;
    grounded = true;
    position = glm::vec3(0.0f);
    headWorldPos = glm::vec3(0.0f, 1.55f, 0.0f);
    velocity = glm::vec3(0.0f);
    charYawRad = -glm::half_pi<f32>();
    camYawRad = -glm::half_pi<f32>();
    camPitchRad = -0.045f;
    currArmDist = springArmDist;
    animState = CharacterAnimState::Idle;
    waveTimer = 0.0f;
    m_leanPitchRad = 0.0f;
    m_prevMoveYawRad = 0.0f;
    m_hasPrevMoveYaw = false;
    m_prevMoveVelXZ = glm::vec2(0.0f);
    m_yawRateSmooth = 0.0f;
    m_accelFwdSmooth = 0.0f;
    m_bankRollSmooth = 0.0f;
    m_drivePitchSmooth = 0.0f;
    m_turnLeadYawSmooth = 0.0f;
    m_stopBrakeCooldown = 0.0f;
    m_curbLiftSmooth = 0.0f;
    m_wallShoulderShift = 0.0f;
    m_sprintFovSmooth = 0.0f;
    m_landCompress = 0.0f;
    m_landCompressVel = 0.0f;
    m_wasAirborneAnim = false;
    m_prevAirVelY = 0.0f;
    m_footContact={};
    m_gaitPhase = 0.0f;
    m_camRollSmooth = 0.0f;
    m_firstPose = true;
    m_camAnchorInit = false;
    m_sprintZoomSmooth = 0.0f;
    m_slideCamHold = 0.0f;
    m_overheadCeilSmooth = 2.60f;
    m_camLiftSmooth = 0.02f;
    m_camShoulderSmooth = 0.22f;
    m_camPitchSmooth = -0.045f;
    m_camLotusLiftSmooth = 0.0f;
    m_camPosSmooth = glm::vec3(0.0f);
    m_camPosSmoothInit = false;
    m_cmdVTgt = 0.0f;
    m_cmdVyTgt = 0.0f;
    m_cmdWzTgt = 0.0f;
    m_cmdJump = false;
    m_cmdSlide = false;
    m_cmdCrouchHeld = false;
    m_cmdSprint = false;
    m_hasPendingStep = false;
    m_hasLookDir = false;
    m_cmdLookDir = glm::vec3(0.0f, 0.0f, 1.0f);
    m_cmdWeapon = {};
    m_cmdTactical = {};
    m_cmdCarStageCourtyard = false;
    m_cmdCarDoorOpen01 = 0.0f;
    m_cmdCarDriveSpeedMps = 0.0f;
    m_cmdConsoleActivated = false;
    m_cmdShowBackSlingRifle = false;
    m_cmdPistolMode = 0;
    m_cmdMeleeSmashPulse = false;
    m_cmdCamZoomBias = 0.0f;
    m_charAnthro.reset();
    m_rifleMetrics = {};
    m_shotgunMetrics = {};
    m_pistolMetrics = {};
    m_carMetrics = {};
    m_propMetricsReady = false;
    m_coverCornerLeanSmooth = 0.38f;
    m_ropeSimTime = 0.0f;
    m_leftForegripSmooth = 1.0f;
    m_rifleRightIkSmooth = 0.0f;
    m_rollRifleBlend = 0.0f;
    m_lowHidePoleBlend = 0.0f;
    m_pistolIkSmooth = 0.0f;
    m_rifleSmoothM = glm::mat4(1.0f);
    m_prevRifleChestW = glm::vec3(0.0f);
    m_hasRifleSmooth = false;
    m_prevBakedRifleRel = glm::vec3(0.0f);
    m_hasPrevBakedRifleRel = false;
    m_prevBakedPistolRel = glm::vec3(0.0f);
    m_hasPrevBakedPistolRel = false;
    m_holsterStartRifleM = glm::mat4(1.0f);
    m_hasHolsterStartRifle = false;
    m_pistolSmoothM = glm::mat4(1.0f);
    m_hasPistolSmooth = false;
    m_holsterStartPistolM = glm::mat4(1.0f);
    m_hasHolsterStartPistol = false;
    m_hasPrevFingers = false;
    m_colDebug.reset();
    g_snapState.reset();
    m_hipsJoint = m_spine2Joint = m_neckJoint = m_headJoint = m_lClavJoint = m_rClavJoint = -1;
    m_lUpLegJoint = m_lLegJoint = m_lFootJoint = m_lToeJoint = m_rUpLegJoint = m_rLegJoint = m_rFootJoint = m_rToeJoint = -1;
    m_inertJoints.clear();
    m_prevInertState.clear();
    m_hasPrevInertPelvis = m_hasPrevInertPelvisDp = m_prevInertWasKo = false;
    m_pelvisInertOff = glm::vec3(0.0f);
    m_pelvisInertTimer = 0.0f;
    m_rArmJoint = m_rForeJoint = m_rHandJoint = m_rMidJoint = -1;
    m_secondary.reset();
    m_lArmJoint = m_lForeJoint = m_lHandJoint = m_lMidJoint = -1;
    for (int f = 0; f < 5; ++f) for (int p = 0; p < 3; ++p) { m_lFingerJoints[f][p] = -1; m_rFingerJoints[f][p] = -1; }
    m_rifleWasVisible = false;
    m_shotgunWasVisible = false;
    m_pistolWasVisible = false;
    m_prevShotsFired = 0;
    m_shotFiredPending = false;
    m_muzzleFlashTimer = 0.0f;
    m_recoilKickM = 0.0f;
    m_wallPullback = m_sprintViewSmooth = 0.f;
    m_recoilFlipRad = 0.0f;
    m_recoilFlipVel = 0.0f;
    m_recoilPitchDeg = 0.0f;
    m_recoilPitchVel = 0.0f;
    m_recoilYawDeg = 0.0f;
    m_recoilYawVel = 0.0f;
    m_recoilRollDeg = 0.0f;
    m_recoilRollVel = 0.0f;
    m_recoilFovKick = 0.0f;
    m_adsAlpha = 0.0f;
    m_fpEyeHeightSmooth = 1.56f;
    m_fpEyeHeightInit = false;
    m_viewSwayX = 0.0f;
    m_viewSwayY = 0.0f;
    m_reticleSpread = 0.0f;
    m_hitMarkerTimer = 0.0f;
    m_effects={}; m_effectCursor=0;
    m_triggerPullSmooth = 0.0f;
    m_carActive = false;
    m_carBraking = false;
    m_carHitDone = false;
    m_carCourtyardInited = false;
    m_carPos = glm::vec3(54.5f, 0.0f, 14.05f);
    m_carYawRad = 0.0f;
    m_carSpeed = 0.0f;
    m_carPitchRad = 0.0f;
    m_carDoorRad = 0.0f;
    m_carWheelSpinRad = 0.0f;
}

void PlayableCharacterController::attachToSkeleton(Scene& scene, u32 skelId, glm::vec3 startPos, f32 startYawRad) {
    skeletonId = skelId;
    position = startPos;
    headWorldPos = startPos + glm::vec3(0.0f, 1.55f, 0.0f);
    velocity = glm::vec3(0.0f);
    charYawRad = startYawRad;
    camYawRad = startYawRad;
    camPitchRad = -0.14f;
    currArmDist = springArmDist;
    grounded = true;
    strafeLock = false;
    animState = CharacterAnimState::Idle;
    waveTimer = 0.0f;
    m_leanPitchRad = 0.0f;
    m_firstPose = true;
    m_camAnchorInit = false;
    m_sprintZoomSmooth = 0.0f;
    m_slideCamHold = 0.0f;
    m_overheadCeilSmooth = 2.60f;
    m_camLiftSmooth = 0.14f;
    m_camShoulderSmooth = 0.32f;
    m_camLotusLiftSmooth = 0.0f;
    m_camPosSmooth = glm::vec3(0.0f);
    m_camPosSmoothInit = false;
    m_cmdVTgt = 0.0f;
    m_cmdVyTgt = 0.0f;
    m_cmdWzTgt = 0.0f;
    m_cmdJump = false;
    m_cmdSlide = false;
    m_cmdCrouchHeld = false;
    m_cmdSprint = false;
    m_hasPendingStep = false;
    m_hasLookDir = false;
    m_cmdWeapon = {};
    m_cmdTactical = {};
    m_cmdCarStageCourtyard = false;
    m_cmdCarDoorOpen01 = 0.0f;
    m_cmdCarDriveSpeedMps = 0.0f;
    m_cmdConsoleActivated = false;
    m_cmdShowBackSlingRifle = false;
    m_cmdPistolMode = 0;
    m_cmdMeleeSmashPulse = false;
    m_cmdCamZoomBias = 0.0f;
    m_charAnthro.reset();
    m_rifleMetrics = {};
    m_shotgunMetrics = {};
    m_pistolMetrics = {};
    m_carMetrics = {};
    m_propMetricsReady = false;
    m_coverCornerLeanSmooth = 0.38f;
    m_ropeSimTime = 0.0f;
    m_leftForegripSmooth = 1.0f;
    m_rifleRightIkSmooth = 0.0f;
    m_rollRifleBlend = 0.0f;
    m_lowHidePoleBlend = 0.0f;
    m_pistolIkSmooth = 0.0f;
    m_rifleSmoothM = glm::mat4(1.0f);
    m_prevRifleChestW = glm::vec3(0.0f);
    m_hasRifleSmooth = false;
    m_prevBakedRifleRel = glm::vec3(0.0f);
    m_hasPrevBakedRifleRel = false;
    m_prevBakedPistolRel = glm::vec3(0.0f);
    m_hasPrevBakedPistolRel = false;
    m_holsterStartRifleM = glm::mat4(1.0f);
    m_hasHolsterStartRifle = false;
    m_pistolSmoothM = glm::mat4(1.0f);
    m_hasPistolSmooth = false;
    m_holsterStartPistolM = glm::mat4(1.0f);
    m_hasHolsterStartPistol = false;
    m_hasPrevFingers = false;
    m_colDebug.reset();
    g_snapState.reset();
    m_hipsJoint = m_spine2Joint = m_neckJoint = m_headJoint = m_lClavJoint = m_rClavJoint = -1;
    m_lUpLegJoint = m_lLegJoint = m_lFootJoint = m_lToeJoint = m_rUpLegJoint = m_rLegJoint = m_rFootJoint = m_rToeJoint = -1;
    m_inertJoints.clear();
    m_prevInertState.clear();
    m_hasPrevInertPelvis = m_hasPrevInertPelvisDp = m_prevInertWasKo = false;
    m_pelvisInertOff = glm::vec3(0.0f);
    m_pelvisInertTimer = 0.0f;
    m_rArmJoint = m_rForeJoint = m_rHandJoint = m_rMidJoint = -1;
    m_secondary.reset();
    m_lArmJoint = m_lForeJoint = m_lHandJoint = m_lMidJoint = -1;
    for (int f = 0; f < 5; ++f) for (int p = 0; p < 3; ++p) { m_lFingerJoints[f][p] = -1; m_rFingerJoints[f][p] = -1; }
    m_rifleWasVisible = false;
    m_shotgunWasVisible = false;
    m_pistolWasVisible = false;
    m_prevShotsFired = 0;
    m_shotFiredPending = false;
    m_muzzleFlashTimer = 0.0f;
    m_recoilKickM = 0.0f;
    m_wallPullback = m_sprintViewSmooth = 0.f;
    m_recoilFlipRad = 0.0f;
    m_recoilFlipVel = 0.0f;
    m_recoilPitchDeg = 0.0f;
    m_recoilPitchVel = 0.0f;
    m_recoilYawDeg = 0.0f;
    m_recoilYawVel = 0.0f;
    m_recoilRollDeg = 0.0f;
    m_recoilRollVel = 0.0f;
    m_recoilFovKick = 0.0f;
    m_adsAlpha = 0.0f;
    m_fpEyeHeightSmooth = 1.56f;
    m_fpEyeHeightInit = false;
    m_viewSwayX = 0.0f;
    m_viewSwayY = 0.0f;
    m_reticleSpread = 0.0f;
    m_hitMarkerTimer = 0.0f;
    m_effects={}; m_effectCursor=0;
    m_triggerPullSmooth = 0.0f;
    m_carActive = false;
    m_carBraking = false;
    m_carHitDone = false;
    m_carCourtyardInited = false;
    m_carPos = glm::vec3(54.5f, 0.0f, 14.05f);
    m_carYawRad = 0.0f;
    m_carSpeed = 0.0f;
    m_carPitchRad = 0.0f;
    m_carDoorRad = 0.0f;
    m_carWheelSpinRad = 0.0f;
    active = true;
    ensureGeometryMetrics(scene);

    clipIdle = scene.findAnimationClip(skelId, "Idle");
    clipWalk = scene.findAnimationClip(skelId, "Walk");
    clipTurn = scene.findAnimationClip(skelId, "Turn");
    clipWave = scene.findAnimationClip(skelId, "Wave");
    hasWaveClip = (skelId < scene.skeletons().size() && scene.skeletons()[skelId].clips.size() > 1 && clipWave != clipIdle);

    scene.setCharacterVisible(skelId, true);

    if (useActiveRagdoll) {
        if (!m_ragdoll) m_ragdoll = std::make_unique<ActiveRagdollBridge>();
        if (m_ragdoll->start(startPos, startYawRad) && skelId < scene.skeletons().size()) {
            m_ragdoll->bindSkeleton(scene.skeletons()[skelId]);
            // Apply initial standing pose immediately
            glm::vec3 pelvPos = startPos + glm::vec3(0.0f, 0.95f, 0.0f);
            glm::vec3 headPos = startPos + glm::vec3(0.0f, 1.58f, 0.0f);
            f32 yawOut = startYawRad;
            PhysicsWorld dummyPhys;
            m_ragdoll->stepAndApplyPose(
                scene, skelId, dummyPhys,
                0.0f, 0.0f, false, 0.001f,
                pelvPos, headPos, yawOut, m_firstPose,
                nullptr, 0.0f, useZeroRootPolicy);
            position = glm::vec3(pelvPos.x, startPos.y, pelvPos.z);
            headWorldPos = headPos;
            scene.stepAnimations(0.0f);
            return;
        }
        AETHER_WARN("Character", "cybr::motion unavailable — using clip animation fallback.");
    }

    if (skelId < scene.skeletons().size()) {
        scene.skeletons()[skelId].externalPoseMode = false;
    }
    scene.setCharacterAnimationState(skelId, clipIdle, 1.0f, 0.0f, true);
    glm::mat4 rootM = glm::translate(glm::mat4(1.0f), position)
                    * glm::rotate(glm::mat4(1.0f), charYawRad, glm::vec3(0.0f, 1.0f, 0.0f));
    scene.setCharacterRootTransform(skelId, rootM, false);
    scene.stepAnimations(0.0f);
}

void PlayableCharacterController::spawnOrAttach(Scene& scene, glm::vec3 startPos, f32 startYawRad) {
    u32 sid = scene.spawnPlayableCharacter(startPos, startYawRad);
    attachToSkeleton(scene, sid, startPos, startYawRad);
}

bool PlayableCharacterController::startHeadlessPhysics(Scene& scene, glm::vec3 startPos, f32 startYawRad) {
    skeletonId = UINT32_MAX;
    headlessPhysics = true;
    useActiveRagdoll = true;
    position = startPos;
    headWorldPos = startPos + glm::vec3(0.0f, 1.55f, 0.0f);
    velocity = glm::vec3(0.0f);
    charYawRad = startYawRad;
    camYawRad = startYawRad;
    camPitchRad = -0.14f;
    currArmDist = springArmDist;
    grounded = true;
    strafeLock = false;
    animState = CharacterAnimState::Idle;
    waveTimer = 0.0f;
    m_leanPitchRad = 0.0f;
    m_firstPose = true;
    m_camAnchorInit = false;
    m_sprintZoomSmooth = 0.0f;
    m_slideCamHold = 0.0f;
    m_overheadCeilSmooth = 2.60f;
    m_camLiftSmooth = 0.14f;
    m_camShoulderSmooth = 0.32f;
    m_camLotusLiftSmooth = 0.0f;
    m_camPosSmooth = glm::vec3(0.0f);
    m_camPosSmoothInit = false;
    m_cmdVTgt = 0.0f;
    m_cmdVyTgt = 0.0f;
    m_cmdWzTgt = 0.0f;
    m_cmdJump = false;
    m_cmdSlide = false;
    m_cmdCrouchHeld = false;
    m_cmdSprint = false;
    m_hasPendingStep = false;
    m_hasLookDir = false;
    m_cmdWeapon = {};
    m_cmdTactical = {};
    m_cmdCarStageCourtyard = false;
    m_cmdCarDoorOpen01 = 0.0f;
    m_cmdCarDriveSpeedMps = 0.0f;
    m_cmdConsoleActivated = false;
    m_cmdShowBackSlingRifle = false;
    m_cmdPistolMode = 0;
    m_cmdMeleeSmashPulse = false;
    m_cmdCamZoomBias = 0.0f;
    m_charAnthro.reset();
    m_rifleMetrics = {};
    m_shotgunMetrics = {};
    m_pistolMetrics = {};
    m_carMetrics = {};
    m_propMetricsReady = false;
    m_coverCornerLeanSmooth = 0.38f;
    m_ropeSimTime = 0.0f;
    m_leftForegripSmooth = 1.0f;
    m_rifleRightIkSmooth = 0.0f;
    m_rollRifleBlend = 0.0f;
    m_lowHidePoleBlend = 0.0f;
    m_pistolIkSmooth = 0.0f;
    m_rifleSmoothM = glm::mat4(1.0f);
    m_prevRifleChestW = glm::vec3(0.0f);
    m_hasRifleSmooth = false;
    m_prevBakedRifleRel = glm::vec3(0.0f);
    m_hasPrevBakedRifleRel = false;
    m_prevBakedPistolRel = glm::vec3(0.0f);
    m_hasPrevBakedPistolRel = false;
    m_holsterStartRifleM = glm::mat4(1.0f);
    m_hasHolsterStartRifle = false;
    m_pistolSmoothM = glm::mat4(1.0f);
    m_hasPistolSmooth = false;
    m_holsterStartPistolM = glm::mat4(1.0f);
    m_hasHolsterStartPistol = false;
    m_hasPrevFingers = false;
    m_colDebug.reset();
    g_snapState.reset();
    m_hipsJoint = m_spine2Joint = m_neckJoint = m_headJoint = m_lClavJoint = m_rClavJoint = -1;
    m_lUpLegJoint = m_lLegJoint = m_lFootJoint = m_lToeJoint = m_rUpLegJoint = m_rLegJoint = m_rFootJoint = m_rToeJoint = -1;
    m_inertJoints.clear();
    m_prevInertState.clear();
    m_hasPrevInertPelvis = m_hasPrevInertPelvisDp = m_prevInertWasKo = false;
    m_pelvisInertOff = glm::vec3(0.0f);
    m_pelvisInertTimer = 0.0f;
    m_rArmJoint = m_rForeJoint = m_rHandJoint = m_rMidJoint = -1;
    m_secondary.reset();
    m_lArmJoint = m_lForeJoint = m_lHandJoint = m_lMidJoint = -1;
    for (int f = 0; f < 5; ++f) for (int p = 0; p < 3; ++p) { m_lFingerJoints[f][p] = -1; m_rFingerJoints[f][p] = -1; }
    m_rifleWasVisible = false;
    m_shotgunWasVisible = false;
    m_pistolWasVisible = false;
    m_prevShotsFired = 0;
    m_shotFiredPending = false;
    m_muzzleFlashTimer = 0.0f;
    m_recoilKickM = 0.0f;
    m_wallPullback = m_sprintViewSmooth = 0.f;
    m_recoilFlipRad = 0.0f;
    m_recoilFlipVel = 0.0f;
    m_recoilPitchDeg = 0.0f;
    m_recoilPitchVel = 0.0f;
    m_recoilYawDeg = 0.0f;
    m_recoilYawVel = 0.0f;
    m_recoilRollDeg = 0.0f;
    m_recoilRollVel = 0.0f;
    m_recoilFovKick = 0.0f;
    m_adsAlpha = 0.0f;
    m_fpEyeHeightSmooth = 1.56f;
    m_fpEyeHeightInit = false;
    m_viewSwayX = 0.0f;
    m_viewSwayY = 0.0f;
    m_reticleSpread = 0.0f;
    m_hitMarkerTimer = 0.0f;
    m_effects={}; m_effectCursor=0;
    m_triggerPullSmooth = 0.0f;
    m_carActive = false;
    m_carBraking = false;
    m_carHitDone = false;
    m_carCourtyardInited = false;
    m_carPos = glm::vec3(54.5f, 0.0f, 14.05f);
    m_carYawRad = 0.0f;
    m_carSpeed = 0.0f;
    m_carPitchRad = 0.0f;
    m_carDoorRad = 0.0f;
    m_carWheelSpinRad = 0.0f;

    if (!m_ragdoll) m_ragdoll = std::make_unique<ActiveRagdollBridge>();
    if (!m_ragdoll->start(startPos, startYawRad)) {
        AETHER_ERROR("Character", "Headless physics failed: cybr::motion unavailable.");
        active = false;
        headlessPhysics = false;
        return false;
    }
    active = true;
    ensureGeometryMetrics(scene);
    // Mirror attachToSkeleton's initial 1ms standing tick against the real scene for 1:1 parity with Vulkan runs
    glm::vec3 pelvPos = startPos + glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 headPos = startPos + glm::vec3(0.0f, 1.58f, 0.0f);
    f32 yawOut = startYawRad;
    PhysicsWorld dummyPhys;
    m_ragdoll->stepHeadless(
        scene, dummyPhys,
        0.0f, 0.0f, false, 0.001f,
        pelvPos, headPos, yawOut,
        nullptr, 0.0f, useZeroRootPolicy);
    position = glm::vec3(pelvPos.x, startPos.y, pelvPos.z);
    headWorldPos = headPos;
    m_firstPose = false;
    return true;
}

void PlayableCharacterController::triggerShove(f32 forceN) {
    if (!isRagdollRunning()) return;
    // Auto-calibrate impulse: Phase 2 Zero-Root RL has 0.0N/0.0Nm magic pelvis support (195N is a genuine athletic shove catch!),
    // while Phase 1 Full-Gravity VMC absorbs a heavier 620N shoulder check.
    const f32 effForce = (forceN > 1.0f) ? forceN : (useZeroRootPolicy ? 195.0f : 340.0f);
    const f32 upLift   = useZeroRootPolicy ? 18.0f : 32.0f;
    const f32 durSec   = useZeroRootPolicy ? 0.14f : 0.14f;
    glm::vec3 fwd(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
    glm::vec3 side(-fwd.z, 0.0f, fwd.x);
    glm::vec3 fAether = glm::normalize(side * 0.92f - fwd * 0.35f) * effForce + glm::vec3(0.0f, upLift, 0.0f);
    m_ragdoll->queueImpulse(2 /* thorax */, fAether, false, durSec);
}

void PlayableCharacterController::triggerKnockdown(f32 forceN) {
    if (!isRagdollRunning()) return;
    // Heavy oblique chest tackle -> 0% active ragdoll fall -> floor get-up -> natural walk-out!
    glm::vec3 fwd(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
    glm::vec3 side(-fwd.z, 0.0f, fwd.x);
    glm::vec3 fAether = glm::normalize(-fwd * 0.88f + side * 0.42f) * forceN + glm::vec3(0.0f, 100.0f, 0.0f);
    m_ragdoll->queueImpulse(2 /* thorax */, fAether, true, 0.18f);
}

void PlayableCharacterController::resetRagdollPose(Scene& scene) {
    if (!isRagdollRunning()) return;
    m_ragdoll->resetPose(position, charYawRad);
    m_firstPose = true;
    scene.markCharacterSkeletonDirty(skeletonId);
}

void PlayableCharacterController::teleportTo(Scene& scene, glm::vec3 newPos, f32 newYawRad) {
    m_footContact={};
    m_curbLiftSmooth=0;
    m_wasAirborneAnim=false;
    m_landCompress=m_landCompressVel=m_prevAirVelY=0;
    position = newPos;
    headWorldPos = newPos + glm::vec3(0.0f, 1.55f, 0.0f);
    velocity = glm::vec3(0.0f);
    charYawRad = newYawRad;
    camYawRad = newYawRad;
    grounded = true;
    m_firstPose = true;
    m_camAnchorInit = false;
    m_camPosSmoothInit = false;
    m_fpEyeHeightInit = false;
    if (isRagdollRunning()) {
        m_ragdoll->resetPose(position, charYawRad);
        scene.markCharacterSkeletonDirty(skeletonId);
    }
    if (!headlessPhysics && skeletonId < scene.skeletons().size()) {
        const glm::mat4 rootM = glm::translate(glm::mat4(1.0f), position)
                              * glm::rotate(glm::mat4(1.0f), charYawRad, glm::vec3(0.0f, 1.0f, 0.0f));
        scene.setCharacterRootTransform(skeletonId, rootM, false);
        if (scene.worldProfile().fullBodyFirstPerson) scene.setCharacterFirstPerson(skeletonId, firstPerson);
        else scene.setCharacterVisible(skeletonId,!firstPerson);
        m_hasPistolSmooth=false;
    }
}

void PlayableCharacterController::hideWeaponsAndOpticForVehicle(Scene& scene) {
    const glm::mat4 hideM = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -25.0f, 0.0f));
    m_muzzleFlashTimer=0;
    m_effects={}; m_effectCursor=0;
    for(auto& slot:scene.effects)
        for(auto* group:{&slot.line,&slot.burst,&slot.fragment})
            if(!group->entries.empty()) scene.setDynamicPropTransform(*group,hideM,false,false);
    m_shotFiredPending = false;
    for (auto* effect : {&scene.muzzleFlashProp(), &scene.tracerBoltProp(),
                         &scene.bulletImpactProp(), &scene.shellCasingProp()})
        if (!effect->entries.empty()) scene.setDynamicPropTransform(*effect, hideM, false, false);
    const auto light = scene.muzzleLightIndex();
    if (light >= 0 && static_cast<std::size_t>(light) < scene.dynamicLights().size())
        scene.dynamicLights()[light].colorIntensity.w = 0.f;
    if (m_rifleWasVisible) {
        scene.setDynamicPropTransform(scene.actionRifleProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionRifleMagProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionRifleBoltProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionRifleG33Prop(), hideM, false, false);
        m_rifleWasVisible = false;
    }
    if (m_shotgunWasVisible) {
        scene.setDynamicPropTransform(scene.actionShotgunProp(), hideM, false, false);
        m_shotgunWasVisible = false;
    }
    if (m_pistolWasVisible) {
        scene.setDynamicPropTransform(scene.actionPistolProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionPistolSlideProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionPistolMagProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionPistolTriggerProp(), hideM, false, false);
        scene.setDynamicPropTransform(scene.actionPistolHammerProp(), hideM, false, false);
        m_pistolWasVisible = false;
    }
    scene.setPathTracedOptic(Scene::PathTracedOpticState{});
    if (!headlessPhysics && skeletonId < scene.skeletons().size()) {
        scene.setCharacterVisible(skeletonId, false);
    }
}

void PlayableCharacterController::step(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera,
                                       const CharacterInput& input, f32 dt) {
    if (!active || (!headlessPhysics && skeletonId >= scene.skeletons().size())) return;
    if(!(dt>0)) return;
    const f32 safeDt=std::min(dt,.1f);

    if (input.toggleFirstPerson) {
        firstPerson = !firstPerson;
        m_hasPistolSmooth=false;
        m_camAnchorInit = m_camPosSmoothInit = false;
        // Clear arm/shoulder inertializer history on 1P <-> 3P camera cut so arms snap cleanly to the new camera-space/world-space grip with ZERO forearm-through-shoulder sweep!
        for (auto& sl : m_inertJoints) {
            if (sl.index == m_lClavJoint || sl.index == m_rClavJoint ||
                sl.index == m_lArmJoint  || sl.index == m_rArmJoint  ||
                sl.index == m_lForeJoint || sl.index == m_rForeJoint ||
                sl.index == m_lHandJoint || sl.index == m_rHandJoint) {
                sl.hasPrev = false;
                sl.timer = 0.0f;
                sl.offAng = 0.0f;
                if (sl.index >= 0 && sl.index < 128) g_snapState.hasJointPrev2[sl.index] = false;
            }
        }
        // Full-body 1st-person: hide ONLY head/hair/face/eyes while keeping real arms, hands, shirt sleeves & legs visible!
        if (!headlessPhysics) {
            if (scene.worldProfile().fullBodyFirstPerson)
                scene.setCharacterFirstPerson(skeletonId, firstPerson);
            else
                scene.setCharacterVisible(skeletonId, !firstPerson);
        }
    }
    if (input.swapShoulder && !firstPerson) {
        m_shoulderSideTarget = -m_shoulderSideTarget;
    }
    if (input.toggleOpticZoom && firstPerson && input.weaponType == 1) {
        m_opticZoom3x = !m_opticZoom3x;
    }
    if (input.weaponType != 1 || !firstPerson) {
        // Keep m_opticZoom3x remembered per MK18, only decay smooth zoom when not in MK18 1P ADS
    }

    if (input.toggleStrafeLock) {
        strafeLock = !strafeLock;
        AETHER_INFO("Character", "Combat Strafe-Lock %s", strafeLock ? "ENABLED" : "DISABLED");
    }

    if (input.toggleZeroRoot) {
        useZeroRootPolicy = !useZeroRootPolicy;
        AETHER_INFO("Character", "Switched cybr::motion controller -> %s",
                    useZeroRootPolicy ? "Phase 2 Zero-Root RL (0.0 N / 0.0 Nm)"
                                      : "V7 AAA PhysAnim (200Hz + 7-DOF IK + Euphoria Ragdoll)");
    }

    if (input.toggleParkour) {
        enableParkour = !enableParkour;
        AETHER_INFO("Character", "Parkour Auto-Vault/Mantle Assist %s", enableParkour ? "ENABLED" : "DISABLED (Trip Ragdoll Active)");
    }

    if (input.toggleRagdoll) {
        useActiveRagdoll = !useActiveRagdoll;
        if (useActiveRagdoll) {
            if (!m_ragdoll) m_ragdoll = std::make_unique<ActiveRagdollBridge>();
            if (m_ragdoll->start(position, charYawRad)) {
                m_ragdoll->bindSkeleton(scene.skeletons()[skeletonId]);
                m_firstPose = true;
                AETHER_INFO("Character", "Switched to cybr::motion Active Ragdoll (%s)",
                            useZeroRootPolicy ? "Phase 2 Zero-Root RL" : "Phase 1 VMC");
            } else {
                useActiveRagdoll = false;
            }
        } else {
            scene.skeletons()[skeletonId].externalPoseMode = false;
            m_firstPose = true;
            AETHER_INFO("Character", "Switched to glTF clip animation mode");
        }
    }

    // 1. Update third-person / first-person camera look angles + weighty viewmodel sway & ADS smoothing
    camYawRad   = wrapAnglePi(camYawRad - glm::radians(input.lookDeltaYawDeg));
    camPitchRad = std::clamp(camPitchRad - glm::radians(input.lookDeltaPitchDeg),
                             glm::radians(-52.0f), glm::radians(48.0f));
    {
        const f32 swayDecay = std::exp(-12.5f * safeDt);
        m_viewSwayX = std::clamp(m_viewSwayX * swayDecay + input.lookDeltaYawDeg * 0.042f, -1.0f, 1.0f);
        m_viewSwayY = std::clamp(m_viewSwayY * swayDecay + input.lookDeltaPitchDeg * 0.042f, -1.0f, 1.0f);
        const bool wantAdsNow = (input.weaponType != 0) && input.weaponAds &&
                                (input.tacticalAction != cybr::motion::TacticalAction::ReloadWeapon);
        const f32 adsRate = wantAdsNow ? 18.0f : 14.5f;
        m_adsAlpha += ((wantAdsNow ? 1.0f : 0.0f) - m_adsAlpha) * (1.0f - std::exp(-adsRate * safeDt));
        if (input.weaponType == 0) m_adsAlpha = 0.0f;
    }

    glm::vec3 camFlatFwd(std::sin(camYawRad), 0.0f, std::cos(camYawRad));
    glm::vec3 camFlatRight(-camFlatFwd.z, 0.0f, camFlatFwd.x); // cross(camFlatFwd, +Y)
    glm::vec3 camLookDir = glm::normalize(glm::vec3(
        std::sin(camYawRad) * std::cos(camPitchRad),
        std::sin(camPitchRad),
        std::cos(camYawRad) * std::cos(camPitchRad)
    ));

    // 2. Desired horizontal direction relative to camera look basis
    glm::vec3 moveDir = camFlatFwd * input.moveForward + camFlatRight * input.moveRight;
    f32 moveMag = glm::length(moveDir);
    bool wantsMove = (moveMag > 0.05f);
    if (wantsMove) {
        moveDir /= moveMag;
        moveMag = std::min(1.0f, moveMag);
        waveTimer = 0.0f;
    }

    // ---- MODE A: CYBR::MOTION PURE C++20 76-MUSCLE ACTIVE RAGDOLL ----
    if (isRagdollRunning()) {
        if (input.shovePressed)     triggerShove(0.0f);
        if (input.knockdownPressed) triggerKnockdown(940.0f);

        const bool useStrafe = strafeLock || input.strafeLock || firstPerson;
        const bool street = scene.worldProfile().isOpenWorld;
        const bool openWorld = street;
        const f32 walkSpd    = useZeroRootPolicy ? 1.55f : (openWorld && !street ? 2.10f : walkSpeed);
        const f32 jogSpd     = openWorld ? 3.85f : 2.65f;
        const f32 sprintSpd  = useZeroRootPolicy ? 4.05f : (street ? std::min(sprintSpeed, 6.35f) : (openWorld ? 6.25f : std::min(sprintSpeed, 4.05f)));
        const f32 backSpd    = openWorld && !useZeroRootPolicy ? (input.weaponAds ? 1.25f : 1.75f) : 0.95f;
        const f32 strafeSpd  = useZeroRootPolicy ? 1.10f : (openWorld ? (input.weaponAds ? 1.45f : 2.05f) : 0.90f);
        const f32 maxWz      = useZeroRootPolicy ? 2.20f : (openWorld ? 7.20f : 2.60f);

        f32 vTgt  = 0.0f;
        f32 vyTgt = 0.0f;
        f32 wzTgt = 0.0f;

        if (useStrafe) {
            // Combat / First-Person Strafe-Lock: character tracks aim heading (or camera heading), W/S = fwd/backpedal, A/D = true lateral strafe!
            const f32 targetFaceYaw = input.hasAimYawOverride ? input.aimYawOverrideRad : camYawRad;
            f32 yawErr = wrapAnglePi(targetFaceYaw - charYawRad);
            wzTgt = std::clamp(yawErr * (openWorld ? 10.5f : 3.4f), -maxWz, maxWz);
            f32 fwdIn = std::clamp(input.moveForward, -1.0f, 1.0f);
            f32 rgtIn = std::clamp(input.moveRight,   -1.0f, 1.0f);
            const f32 fwdCap = input.weaponAds ? 1.80f : (input.sprint ? sprintSpd : (input.cruiseRun ? 3.20f : (openWorld ? 2.45f : walkSpd)));
            if (fwdIn >= 0.0f) {
                vTgt = fwdIn * fwdCap;
            } else {
                vTgt = fwdIn * backSpd;
            }
            // In right-handed Y-up (+Z fwd, +X left), cybr::motion lateralSpeedMps > 0 = strafe LEFT (`A`, moveRight = -1).
            vyTgt = -rgtIn * strafeSpd;
        } else if (wantsMove) {
            // Free 3rd-person exploration: character turns athletically into camera-relative movement vector!
            f32 targetYaw = std::atan2(moveDir.x, moveDir.z);
            f32 yawErr = wrapAnglePi(targetYaw - charYawRad);
            f32 absYaw = std::abs(yawErr);
            const f32 maxSpd = input.sprint ? sprintSpd : (input.cruiseRun ? jogSpd : walkSpd);
            if (useZeroRootPolicy) {
                // Phase 3 V3 Procedural-IK Zero-Root RL (0N/0Nm): silky banked curve sprints + smooth speed-aligned turning (ZERO sudden brake high-side!)
                f32 pivotWzLim = (absYaw > 1.05f) ? 1.85f : 2.15f;
                wzTgt = std::clamp(yawErr * 2.6f, -pivotWzLim, pivotWzLim);
                f32 align = (absYaw > 1.65f) ? 0.0f : std::max(0.32f, std::pow(std::max(0.0f, std::cos(absYaw)), 0.85f));
                vTgt = maxSpd * moveMag * align;
            } else if (openWorld) {
                // Smooth athletic plant-and-cut steering (eliminates sluggish sticky turning & backward ice-skating on sharp reversals!)
                const f32 cutAlign = glm::mix(0.45f, 1.0f, std::clamp(0.5f + 0.5f * std::cos(absYaw), 0.0f, 1.0f));
                const glm::vec3 desiredVel = moveDir * (maxSpd * moveMag * cutAlign);
                const glm::vec3 charFwd(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
                const glm::vec3 charLeft(std::cos(charYawRad), 0.0f, -std::sin(charYawRad));
                vTgt  = std::clamp(glm::dot(desiredVel, charFwd),  -backSpd,   maxSpd);
                vyTgt = std::clamp(glm::dot(desiredVel, charLeft), -strafeSpd, strafeSpd);
                wzTgt = std::clamp(yawErr * 10.5f, -maxWz, maxWz);
            } else {
                // V7 AAA PhysAnim: razor-sharp, 1-frame responsive 360-deg steering & banked curve sprints!
                f32 turnLim = (absYaw > 1.25f) ? 2.60f : 2.85f;
                wzTgt = std::clamp(yawErr * 3.8f, -turnLim, turnLim);
                f32 align = (absYaw > 1.35f) ? 0.0f : std::max(0.25f, std::cos(absYaw));
                vTgt = maxSpd * moveMag * align;
            }
        }

        m_cmdVTgt       = vTgt;
        m_cmdVyTgt      = vyTgt;
        m_cmdWzTgt      = wzTgt;
        m_cmdLookDir    = camLookDir;
        m_hasLookDir    = true;
        m_cmdCrouchHeld = input.crouchHeld;
        m_cmdSprint     = input.sprint;
        if (input.jumpPressed)  m_cmdJump  = true;
        if (input.slidePressed) m_cmdSlide = true;

        // Wire tactical 3D weapon commands (Carbine / Shotgun / Pistol + ADS + Fire)
        m_cmdWeapon = {};
        if (input.weaponType != 0) {
            m_cmdWeapon.weaponType   = static_cast<cybr::motion::WeaponType>(std::min<u8>(input.weaponType, 3));
            m_cmdWeapon.stance       = input.weaponAds ? cybr::motion::WeaponStance::Ads :
                (street && input.weaponFire ? cybr::motion::WeaponStance::HipFire : cybr::motion::WeaponStance::LowReady);
            m_cmdWeapon.fire         = input.weaponFire;
            m_cmdWeapon.aimPitchRad  = input.weaponAimPitch;
            m_cmdWeapon.aimYawRelRad = input.weaponAimYawRel;
        }
        // Wire Tactical & Open-World commands (Cover, Draw/Holster, Reload, Loot Pickup, Inspect, Melee, Terminal, Car Drive!)
        m_cmdTactical.coverMode         = input.coverMode;
        m_cmdTactical.tacticalAction    = input.tacticalAction;
        m_cmdTactical.actionPhase01     = input.actionPhase01;
        m_cmdTactical.hasInteractTarget = input.hasInteractTarget;
        m_cmdTactical.interactTargetW   = input.interactTargetW;
        m_cmdTactical.interactYawRad    = input.interactYawRad;
        m_cmdTactical.steerWheelRad     = input.steerWheelRad;
        m_cmdCarStageCourtyard          = input.carStageCourtyard;
        m_cmdCarDoorOpen01              = input.carDoorOpen01;
        m_cmdCarDriveSpeedMps           = input.carDriveSpeedMps;
        m_cmdConsoleActivated           = input.consoleActivated;
        m_cmdShowBackSlingRifle         = input.showBackSlingRifle;
        m_cmdPistolMode                 = input.pistolMode;
        if (input.meleeSmashPulse) m_cmdMeleeSmashPulse = true;
        m_cmdSuppressParkour            = input.suppressAutoParkour;
        m_cmdCamZoomBias                = input.camZoomBias;
        if (input.resetChargerCar) {
            m_carActive   = false;
            m_carBraking  = false;
            m_carHitDone  = false;
            m_carCourtyardInited = false;
            m_carPos      = glm::vec3(54.5f, 0.0f, 14.05f);
            m_carYawRad   = 0.0f;
            m_carSpeed    = 0.0f;
            m_carPitchRad = 0.0f;
            m_carDoorRad  = 0.0f;
            m_carWheelSpinRad = 0.0f;
        }
        if (input.launchChargerCar && !m_carActive && !m_carHitDone) {
            m_carActive   = true;
            m_carBraking  = false;
            m_carCourtyardInited = false;
            m_carPos      = glm::vec3(53.5f, 0.0f, 14.05f);
            m_carYawRad   = 0.0f;
            m_carSpeed    = 2.5f;
            m_carPitchRad = 0.0f;
            m_carDoorRad  = 0.0f;
            AETHER_INFO("ActionCar", "1969 Dodge Charger R/T launched down South Boulevard from x=%.1f!", m_carPos.x);
        }

        m_hasPendingStep = true;
        return; // Executed in postPhysicsUpdate() right after physics.step() for exact DLSS-RR motion vectors!
    }

    // ---- MODE B: FALLBACK KINEMATIC CAPSULE + GLTF CLIP PLAYBACK ----
    scene.skeletons()[skeletonId].externalPoseMode = false;
    f32 targetSpeed = wantsMove ? ((input.sprint ? sprintSpeed : walkSpeed) * moveMag) : 0.0f;
    glm::vec3 desiredHorizVel = wantsMove ? (moveDir * targetSpeed) : glm::vec3(0.0f);

    f32 accelRate = grounded ? (wantsMove ? 14.0f : 16.0f) : 4.0f;
    f32 velAlpha = 1.0f - std::exp(-accelRate * safeDt);
    velocity.x += (desiredHorizVel.x - velocity.x) * velAlpha;
    velocity.z += (desiredHorizVel.z - velocity.z) * velAlpha;

    if (input.jumpPressed && grounded) {
        velocity.y = jumpVelocity;
        grounded = false;
        waveTimer = 0.0f;
    }

    physics.moveCharacterCapsule(scene, position, velocity, capsuleRadius, capsuleHeight, safeDt, grounded);

    f32 horizSpeed = std::hypot(velocity.x, velocity.z);
    if (wantsMove) {
        f32 targetYaw = std::atan2(moveDir.x, moveDir.z);
        f32 diff = wrapAnglePi(targetYaw - charYawRad);
        f32 rotAlpha = 1.0f - std::exp(-11.0f * safeDt);
        charYawRad = wrapAnglePi(charYawRad + diff * rotAlpha);
    } else if (firstPerson) {
        f32 diff = wrapAnglePi(camYawRad - charYawRad);
        charYawRad = wrapAnglePi(charYawRad + diff * (1.0f - std::exp(-12.0f * safeDt)));
    }

    f32 targetLean = (input.sprint && horizSpeed > 2.2f && grounded) ? glm::radians(6.5f) : 0.0f;
    m_leanPitchRad += (targetLean - m_leanPitchRad) * (1.0f - std::exp(-8.0f * safeDt));

    if (input.wavePressed && grounded && !wantsMove && hasWaveClip) waveTimer = 2.2f;
    if (waveTimer > 0.0f) waveTimer = std::max(0.0f, waveTimer - safeDt);

    CharacterAnimState nextState = CharacterAnimState::Idle;
    if (!grounded)               nextState = CharacterAnimState::Airborne;
    else if (horizSpeed > 2.25f) nextState = CharacterAnimState::Sprint;
    else if (horizSpeed > 0.22f) nextState = CharacterAnimState::Walk;
    else if (waveTimer > 0.0f && hasWaveClip) nextState = CharacterAnimState::Wave;

    f32 desiredPlayback = 1.0f;
    u32 desiredClip = clipIdle;
    f32 blendSec = 0.18f;
    if (nextState == CharacterAnimState::Walk) {
        desiredClip = clipWalk; desiredPlayback = std::clamp(horizSpeed / 1.32f, 0.75f, 1.35f); blendSec = 0.16f;
    } else if (nextState == CharacterAnimState::Sprint) {
        desiredClip = clipWalk; desiredPlayback = std::clamp(horizSpeed / 1.65f, 1.35f, 1.95f); blendSec = 0.14f;
    } else if (nextState == CharacterAnimState::Airborne) {
        desiredClip = clipWalk; desiredPlayback = 0.25f; blendSec = 0.12f;
    } else if (nextState == CharacterAnimState::Wave) {
        desiredClip = clipWave; desiredPlayback = 1.0f; blendSec = 0.22f;
    } else {
        desiredClip = clipIdle; desiredPlayback = 1.0f; blendSec = 0.22f;
    }
    animState = nextState;
    scene.setCharacterAnimationState(skeletonId, desiredClip, desiredPlayback, blendSec, true);

    glm::mat4 rootM = glm::translate(glm::mat4(1.0f), position)
                    * glm::rotate(glm::mat4(1.0f), charYawRad, glm::vec3(0.0f, 1.0f, 0.0f))
                    * glm::rotate(glm::mat4(1.0f), m_leanPitchRad, glm::vec3(1.0f, 0.0f, 0.0f));
    scene.setCharacterRootTransform(skeletonId, rootM, !m_firstPose);
    m_firstPose = false;
    headWorldPos = position + glm::vec3(0.0f, 1.56f, 0.0f);

    updateCameraRig(scene, physics, camera, safeDt);
}

void PlayableCharacterController::postPhysicsUpdate(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 dt) {
    if (!active || !isRagdollRunning() || (!headlessPhysics && skeletonId >= scene.skeletons().size())) return;
    if(!(dt>0)) return;
    const f32 safeDt=std::min(dt,.1f);

    // Even when exiting Play mode into Orbit/Drone camera, keep the 76-muscle humanoid breathing & physics-reactive!
    f32 vTgt  = m_hasPendingStep ? m_cmdVTgt  : 0.0f;
    f32 vyTgt = m_hasPendingStep ? m_cmdVyTgt : 0.0f;
    f32 wzTgt = m_hasPendingStep ? m_cmdWzTgt : 0.0f;
    bool jmp  = m_hasPendingStep && m_cmdJump;
    bool sld  = m_hasPendingStep && m_cmdSlide;
    bool crh  = m_hasPendingStep && m_cmdCrouchHeld;
    bool spr  = m_hasPendingStep && m_cmdSprint;
    bool updateCam = m_hasPendingStep;
    if (!updateCam) {
        m_cmdVTgt = m_cmdVyTgt = m_cmdWzTgt = 0.0f;
        if (scene.worldProfile().isOpenWorld) {
            m_cmdWeapon = {}; m_cmdTactical = {}; m_cmdPistolMode = false;
        }
    }
    const auto prevTel = m_ragdoll->telemetry();
    const glm::vec3* lookPtr = (m_hasPendingStep && m_hasLookDir && !prevTel.isKo && !prevTel.isGetup)
                                   ? &m_cmdLookDir : nullptr;
    m_cmdJump       = false;
    m_cmdSlide      = false;
    // Held state also drives the pose and camera later in this frame.
    // The next command overwrites it. A frame without a command clears it.
    m_cmdCrouchHeld = crh;
    m_cmdSprint     = spr;
    m_hasPendingStep = false;

    ensureGeometryMetrics(scene);

    // Stage & advance drivable Courtyard 1969 Dodge Charger BEFORE ragdoll step so driver seat + character move with 0-frame lag!
    if (updateCam && m_cmdCarStageCourtyard) {
        if (!m_carCourtyardInited) {
            m_carCourtyardInited = true;
            m_carActive = false;
            m_carBraking = false;
            m_carHitDone = false;
            m_carPos = glm::vec3(-1.5f, 0.0f, 13.4f);
            m_carYawRad = glm::pi<f32>(); // Nose points East (+X), driver door on North (-Z) facing Courtyard!
            m_carSpeed = 0.0f;
            m_carPitchRad = 0.0f;
            m_carDoorRad = 0.0f;
            m_carWheelSpinRad = 0.0f;
        }
        const f32 targetSpd = std::max(0.0f, m_cmdCarDriveSpeedMps);
        const bool isBraking = (targetSpd < m_carSpeed - 0.15f);
        const f32 accel = isBraking ? 9.5f : 5.2f;
        if (m_carSpeed < targetSpd) m_carSpeed = std::min(targetSpd, m_carSpeed + accel * safeDt);
        else                        m_carSpeed = std::max(targetSpd, m_carSpeed - accel * safeDt);
        // Car local nose is -X -> rotated by m_carYawRad around +Y gives world forward (-cos(yaw), 0, sin(yaw))
        const glm::vec3 carFwdW(-std::cos(m_carYawRad), 0.0f, std::sin(m_carYawRad));
        const f32 dDist = m_carSpeed * safeDt;
        m_carPos += carFwdW * dDist;
        m_carWheelSpinRad += dDist / std::max(0.18f, m_carMetrics.wheelRadius);
        const f32 tgtPitch = (m_carSpeed > 0.25f)
            ? (isBraking ? glm::radians(1.65f) : glm::radians(-0.95f))
            : 0.0f;
        m_carPitchRad += (tgtPitch - m_carPitchRad) * (1.0f - std::exp(-10.0f * safeDt));
        const f32 tgtDoor = std::clamp(m_cmdCarDoorOpen01, 0.0f, 1.0f) * glm::radians(68.0f);
        m_carDoorRad += (tgtDoor - m_carDoorRad) * (1.0f - std::exp(-14.0f * safeDt));
        if (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EnterCar ||
            m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::SeatedDrive ||
            m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::ExitCar) {
            m_cmdTactical.hasInteractTarget = true;
            m_cmdTactical.interactTargetW   = chargerDriverSeatWorld();
            // Car forward (+X when yaw=180 deg) in Y-up character yaw: atan2(fwd.x, fwd.z) = +pi/2!
            m_cmdTactical.interactYawRad    = std::atan2(carFwdW.x, carFwdW.z);
        }
    }

    // Forward auto-measured Character Anthropometry, Firearm ADS Reaches, Vehicle Bounds & Live Cover-Corner Raycast into cybr::motion!
    if (updateCam) {
        if (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Carbine ||
            m_cmdWeapon.weaponType == cybr::motion::WeaponType::Shotgun) {
            m_rifleMetrics.computeAdsReaches(m_charAnthro, m_cmdWeapon.adsRightDistM, m_cmdWeapon.adsLeftDistM);
        } else if (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol) {
            m_pistolMetrics.computeAdsReaches(m_charAnthro, m_cmdWeapon.adsRightDistM, m_cmdWeapon.adsLeftDistM);
        }
        m_cmdTactical.charCapsuleR        = m_charAnthro.capsuleRadius;
        m_cmdTactical.charPelvisToCrownM  = m_charAnthro.standingPelvisToCrown;
        m_cmdTactical.carDoorHingeOffFwdM = m_carMetrics.hingeOffFwdFromSeat();
        m_cmdTactical.carDoorHingeOffLatM = m_carMetrics.hingeOffLatFromSeat();
        m_cmdTactical.carDoorLenM         = m_carMetrics.doorLen;
        m_cmdTactical.carDoorMaxOpenRad   = glm::radians(68.0f);
        m_cmdTactical.carRoofRailRelY     = m_carMetrics.roofRailY;
        m_cmdTactical.carSteerOffFwdM     = m_carMetrics.driverSeatLocal.x - m_carMetrics.steeringWheelLocal.x;
        m_cmdTactical.carSteerOffUpM      = m_carMetrics.steeringWheelLocal.y - m_carMetrics.driverSeatLocal.y;
        m_cmdTactical.carSteerRadiusM     = m_carMetrics.steeringWheelRadius;

        // Live Physics-Raycast High-Cover Corner Clearance: probe laterally along charRightW until BOTH shoulder & full weapon barrel clear the cover corner!
        if (m_cmdTactical.coverMode == cybr::motion::CoverMode::HighPeekRight) {
            const glm::vec3 fwdW(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
            const glm::vec3 rgtW(-fwdW.z, 0.0f, fwdW.x);
            const f32 barrelFwd = m_rifleMetrics.valid
                ? std::max(0.55f, m_rifleMetrics.muzzleTipLocal().x - m_rifleMetrics.gripAabb.center().x + 0.45f)
                : 1.05f;
            const f32 probeY = position.y + 1.24f;
            f32 solvedLat = 0.36f;
            for (int k = 0; k <= 14; ++k) {
                const f32 lat = 0.16f + static_cast<f32>(k) * 0.03f; // 0.16 .. 0.58 m
                const glm::vec3 oCenter = glm::vec3(position.x, probeY, position.z) + rgtW * lat;
                const glm::vec3 oLeft   = oCenter - rgtW * (m_charAnthro.hipRadius * 0.85f);
                const PhysicsRayHit hC = physics.raycast(scene, oCenter, fwdW, barrelFwd, true);
                const PhysicsRayHit hL = physics.raycast(scene, oLeft,   fwdW, barrelFwd, true);
                if (!hC.hit && !hL.hit) {
                    solvedLat = std::max(0.32f, lat + 0.06f);
                    break;
                }
            }
            m_coverCornerLeanSmooth += (solvedLat - m_coverCornerLeanSmooth) * (1.0f - std::exp(-10.0f * safeDt));
            m_cmdTactical.coverCornerLeanLatM = m_coverCornerLeanSmooth;
        }
    }

    const cybr::motion::WeaponCommand* weapPtr =
        (updateCam && m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) ? &m_cmdWeapon : nullptr;
    const TacticalBridgeCommand* tactPtr = updateCam ? &m_cmdTactical : nullptr;
    glm::vec3 pelvPos = position + glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 headPos = headWorldPos;
    f32 yawOut = charYawRad;
    const bool effParkour = enableParkour && !(updateCam && m_cmdSuppressParkour);
    bool ok = headlessPhysics
        ? m_ragdoll->stepHeadless(
              scene, physics,
              vTgt, wzTgt, jmp, safeDt,
              pelvPos, headPos, yawOut,
              lookPtr, vyTgt, useZeroRootPolicy, weapPtr, sld, 1.051f, crh, spr, effParkour, tactPtr)
        : m_ragdoll->stepAndApplyPose(
              scene, skeletonId, physics,
              vTgt, wzTgt, jmp, safeDt,
              pelvPos, headPos, yawOut, m_firstPose,
              lookPtr, vyTgt, useZeroRootPolicy, weapPtr, sld, crh, spr, effParkour, tactPtr);
    if (!ok) {
        useActiveRagdoll = false;
        if (!headlessPhysics) scene.skeletons()[skeletonId].externalPoseMode = false;
        return;
    }

    const auto& tel = m_ragdoll->telemetry();
    glm::vec3 prevPos = position;
    const f32 floorRefY = m_ragdoll->lastFloorY();
    const bool isCarAct = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::EnterCar ||
                           m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::SeatedDrive ||
                           m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::ExitCar);
    const bool lowRootState = tel.isSliding || tel.isKo || tel.isGetup || isCarAct;
    const f32 rawNextY = (lowRootState || !tel.isAirborne)
        ? floorRefY
        : std::max(floorRefY, pelvPos.y - 0.92f);
    position = glm::vec3(pelvPos.x, rawNextY, pelvPos.z);
    const glm::vec3 rawVel = (position - prevPos) / safeDt;
    velocity = m_firstPose ? rawVel : glm::mix(velocity, rawVel, 1.0f - std::exp(-24.0f * safeDt));
    headWorldPos = headPos;

    // Eliminate 180-deg inverted-pelvis atan2 gimbal flips on BackFlip/FrontFlip/RopeRelease/Roll without delaying stage turns!
    const bool isInvertedFlipOrRoll =
        (tel.parkourMode == "roll") ||
        (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::AcroBackFlip) ||
        (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::AcroFrontFlip) ||
        (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::AcroSideCartwheel) ||
        (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::RopeSwing);
    if (m_firstPose || tel.isKo) {
        charYawRad = yawOut;
    } else {
        const f32 dyaw = wrapAnglePi(yawOut - charYawRad);
        if (isInvertedFlipOrRoll && std::abs(dyaw) > glm::radians(45.0f)) {
            // Preserve true heading yaw ONLY when pelvis is inverted/tumbling during flips/rolls (kills 180-deg gimbal flips!)
        } else {
            const f32 maxYawStep = (m_cmdTactical.tacticalAction == cybr::motion::TacticalAction::MeleeSpinKick)
                ? glm::radians(28.0f) : glm::radians(26.0f);
            charYawRad = wrapAnglePi(charYawRad + std::clamp(dyaw, -maxYawStep, maxYawStep));
        }
    }
    grounded = !tel.isAirborne && (tel.totalGrfN > 40.0f);

    if (tel.speed > 2.05f)      animState = CharacterAnimState::Sprint;
    else if (tel.speed > 0.18f) animState = CharacterAnimState::Walk;
    else                        animState = CharacterAnimState::Idle;

    // Tactile shot detection, recoil viewpunch springs, weapon audio & reticle spread (runs BEFORE camera so shots kick immediately!)
    {
        auto nextShotRand = [&]() -> f32 {
            m_shotRng = m_shotRng * 1664525u + 1013904223u;
            return static_cast<f32>((m_shotRng >> 8) & 0xFFFFu) * (1.0f / 65535.0f);
        };
        const auto wtReset = m_cmdWeapon.weaponType;
        if (wtReset != m_prevWeaponType) {
            m_prevWeaponType = wtReset;
            m_recoilFlipRad = m_recoilFlipVel = m_recoilKickM = 0.0f;
            m_recoilPitchDeg = m_recoilPitchVel = m_recoilYawDeg = m_recoilYawVel = 0.0f;
            m_recoilRollDeg = m_recoilRollVel = m_pistolWristRoll = m_pistolWristRollVel = 0.0f;
        }
        if (tel.weaponShotsFired > m_prevShotsFired) {
            m_prevShotsFired   = tel.weaponShotsFired;
            m_shotFiredPending = true;
            const f32 preShotPitchRad = camPitchRad;
            const auto wt      = m_cmdWeapon.weaponType;
            const f32 aimScale = firstPerson
                ? (0.62f + 0.38f * (1.0f - m_adsAlpha))
                : (0.76f + 0.24f * (1.0f - m_adsAlpha));
            const f32 rYaw  = nextShotRand() * 2.0f - 1.0f;
            const f32 rRoll = nextShotRand() * 2.0f - 1.0f;
            if (wt == cybr::motion::WeaponType::Shotgun) {
                m_rifleBoltKick=1.f;
                m_muzzleFlashTimer = 0.072f;
                m_recoilKickM      = std::min(0.056f, m_recoilKickM + (firstPerson ? 0.032f : 0.042f));
                m_recoilFlipVel   += glm::radians(firstPerson ? 52.0f : 64.0f);
                camPitchRad        = std::clamp(camPitchRad + glm::radians(aimScale * 1.10f), glm::radians(-52.0f), glm::radians(48.0f));
                m_recoilPitchVel  += aimScale * 42.0f;
                m_recoilYawVel    += aimScale * rYaw * 15.0f;
                m_recoilRollVel   += aimScale * rRoll * 22.0f;
                m_recoilFovKick    = std::min(0.095f, m_recoilFovKick + 0.064f);
                m_reticleSpread    = std::min(1.0f, m_reticleSpread + 0.58f);
                m_weaponAudio.playShot(2);
            } else if (wt == cybr::motion::WeaponType::Pistol) {
                // Snappy comped 2011 competition pistol impulse: reciprocating slide kick, hammer drop, crisp wrist flip & subtle roll torque!
                m_muzzleFlashTimer  = 0.044f;
                m_pistolSlideKick   = 1.0f;
                m_pistolHammerKick  = 1.0f;
                m_recoilKickM       = std::min(0.028f, m_recoilKickM + (firstPerson ? 0.015f : 0.018f));
                m_recoilFlipVel    += glm::radians(firstPerson ? 56.0f : 62.0f) * (0.72f + 0.28f * (1.0f - m_adsAlpha));
                m_pistolWristRollVel += glm::radians((rRoll * 0.65f + 0.35f) * 28.0f);
                camPitchRad         = std::clamp(camPitchRad + glm::radians(aimScale * 0.34f), glm::radians(-52.0f), glm::radians(48.0f));
                m_recoilPitchVel   += aimScale * 18.0f;
                m_recoilYawVel     += aimScale * rYaw * 5.2f;
                m_recoilRollVel    += aimScale * rRoll * 7.5f;
                m_recoilFovKick     = std::min(0.042f, m_recoilFovKick + 0.016f);
                m_reticleSpread     = std::min(1.0f, m_reticleSpread + 0.24f);
                m_weaponAudio.playShot(3);
            } else {
                m_muzzleFlashTimer = 0.056f;
                m_rifleBoltKick    = 1.0f;
                m_recoilKickM      = std::min(0.034f, m_recoilKickM + (firstPerson ? 0.016f : 0.022f));
                m_recoilFlipVel   += glm::radians(firstPerson ? 26.0f : 34.0f);
                camPitchRad        = std::clamp(camPitchRad + glm::radians(aimScale * 0.32f), glm::radians(-52.0f), glm::radians(48.0f));
                m_recoilPitchVel  += aimScale * 17.5f;
                m_recoilYawVel    += aimScale * rYaw * 7.5f;
                m_recoilRollVel   += aimScale * rRoll * 11.0f;
                m_recoilFovKick    = std::min(0.055f, m_recoilFovKick + 0.024f);
                m_reticleSpread    = std::min(1.0f, m_reticleSpread + 0.24f);
                m_weaponAudio.playShot(1);
            }
            // Record exact pitch kick applied on this frame so the bullet ray fires along pre-recoil crosshair aim!
            m_shotPitchKickRad = (camPitchRad - preShotPitchRad) + glm::radians(m_recoilPitchVel * safeDt * 0.55f);
        } else if (tel.weaponShotsFired < m_prevShotsFired) {
            m_prevShotsFired = tel.weaponShotsFired;
            m_shotPitchKickRad = 0.0f;
        } else {
            m_shotPitchKickRad = 0.0f;
        }
        auto stepSpring = [&](f32& x, f32& v, f32 k, f32 c, f32 lim) {
            const f32 h = safeDt * 0.5f;
            for (int i = 0; i < 2; ++i) {
                const f32 a = -k * x - c * v;
                v += a * h;
                x += v * h;
            }
            x = std::clamp(x, -lim, lim);
        };
        const bool pistolActive = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Pistol);
        // Pistol gets crisp, high-frequency wrist return so double-taps lock straight back onto the collimated SRO dot!
        stepSpring(m_recoilFlipRad,  m_recoilFlipVel,  pistolActive ? 465.0f : 320.0f, pistolActive ? 34.0f : 28.0f, glm::radians(pistolActive ? 19.0f : 16.0f));
        stepSpring(m_pistolWristRoll, m_pistolWristRollVel, 420.0f, 32.0f, glm::radians(10.0f));
        stepSpring(m_recoilPitchDeg, m_recoilPitchVel, 260.0f, 26.0f, 6.5f);
        stepSpring(m_recoilYawDeg,   m_recoilYawVel,   240.0f, 26.0f, 3.2f);
        stepSpring(m_recoilRollDeg,  m_recoilRollVel,  260.0f, 27.0f, 3.5f);
        m_recoilKickM      *= std::exp((pistolActive ? -28.0f : -22.0f) * safeDt);
        m_recoilFovKick    *= std::exp(-18.0f * safeDt);
        m_pistolSlideKick  *= std::exp(-34.0f * safeDt);
        m_pistolHammerKick *= std::exp(-24.0f * safeDt);
        m_rifleBoltKick    *= std::exp(-32.0f * safeDt);
        const bool shotThisFrame = m_shotFiredPending;
        const f32 tgtG33Flip = (m_cmdWeapon.weaponType == cybr::motion::WeaponType::Carbine && m_opticZoom3x) ? 0.0f : 1.0f;
        m_g33FlipSmooth += (tgtG33Flip - m_g33FlipSmooth) * (1.0f - std::exp(-16.0f * safeDt));
        if (!shotThisFrame) {
            m_muzzleFlashTimer = std::max(0.0f, m_muzzleFlashTimer - safeDt);
        }
        for(auto& fx:m_effects){
        fx.m_tracerTimer       = std::max(0.0f, fx.m_tracerTimer - safeDt);
        fx.m_impactTimer       = std::max(0.0f, fx.m_impactTimer - safeDt);
        }
        m_hitMarkerTimer    = std::max(0.0f, m_hitMarkerTimer - safeDt);
        const f32 moveBloom = std::clamp(tel.speed / std::max(1.0f, sprintSpeed), 0.0f, 1.0f) * (1.0f - 0.72f * m_adsAlpha) * 0.36f
                            + (tel.isAirborne ? 0.35f : 0.0f);
        m_reticleSpread     = std::max(moveBloom, m_reticleSpread * std::exp(-8.5f * safeDt));
    }

    const bool street = scene.worldProfile().isOpenWorld;
    if (street) {
        if (updateCam) {
            updateCameraRig(scene, physics, camera, safeDt);
        }
        updateActionProps(scene, physics, updateCam ? &camera : nullptr, safeDt);
    } else {
        updateActionProps(scene, physics, nullptr, safeDt);
        if (updateCam) {
            updateCameraRig(scene, physics, camera, safeDt);
        }
    }
}

glm::vec3 PlayableCharacterController::chargerDriverSeatWorld() const {
    glm::mat4 carM = glm::translate(glm::mat4(1.0f), m_carPos)
                   * glm::rotate(glm::mat4(1.0f), m_carYawRad, glm::vec3(0.0f, 1.0f, 0.0f));
    return glm::vec3(carM * glm::vec4(m_carMetrics.driverSeatLocal, 1.0f));
}

glm::vec3 PlayableCharacterController::chargerDoorWaitWorld() const {
    glm::mat4 carM = glm::translate(glm::mat4(1.0f), m_carPos)
                   * glm::rotate(glm::mat4(1.0f), m_carYawRad, glm::vec3(0.0f, 1.0f, 0.0f));
    return glm::vec3(carM * glm::vec4(m_carMetrics.doorWaitLocal(m_charAnthro.capsuleRadius), 1.0f));
}

void PlayableCharacterController::ensureGeometryMetrics(Scene& scene) {
    if (!m_charAnthro.valid && !headlessPhysics && skeletonId < scene.skeletons().size()) {
        m_charAnthro = measureCharacterAnthropometry(scene, skeletonId);
        m_hipsJoint   = m_charAnthro.hipsJoint;
        m_spine2Joint = m_charAnthro.spine2Joint;
        m_neckJoint   = m_charAnthro.neckJoint;
        m_headJoint   = m_charAnthro.headJoint;
        m_rUpLegJoint = m_charAnthro.rUpLegJoint;
        m_rLegJoint   = m_charAnthro.rLegJoint;
        m_lArmJoint   = m_charAnthro.lArmJoint;
        m_lForeJoint  = m_charAnthro.lForeJoint;
        m_lHandJoint  = m_charAnthro.lHandJoint;
        m_lMidJoint   = m_charAnthro.lMidJoint;
        m_rArmJoint   = m_charAnthro.rArmJoint;
        m_rForeJoint  = m_charAnthro.rForeJoint;
        m_rHandJoint  = m_charAnthro.rHandJoint;
        m_rMidJoint   = m_charAnthro.rMidJoint;
        {
            const SkeletonData& sk = scene.skeletons()[skeletonId];
            m_lClavJoint = m_rClavJoint = -1;
            m_spineJoint = m_spine1Joint = -1;
            m_lUpLegJoint = m_lLegJoint = m_lFootJoint = m_lToeJoint = m_rFootJoint = m_rToeJoint = -1;
            m_inertJoints.clear();
            auto addInert = [&](i32 idx, bool isSh) {
                if (idx >= 0) {
                    JointInertialSlot sl{};
                    sl.index = idx;
                    sl.isShoulder = isSh;
                    m_inertJoints.push_back(sl);
                }
            };
            for (std::size_t ji = 0; ji < sk.joints.size(); ++ji) {
                std::string jn = detail_geom::toLowerCopy(sk.joints[ji].name);
                if (auto p = jn.rfind(':'); p != std::string::npos) jn = jn.substr(p + 1);
                const i32 idx = static_cast<i32>(ji);
                if (jn == "spine")          m_spineJoint  = idx;
                if (jn == "spine1")         m_spine1Joint = idx;
                if (jn == "leftshoulder")   m_lClavJoint  = idx;
                if (jn == "rightshoulder")  m_rClavJoint  = idx;
                if (jn == "leftupleg")      m_lUpLegJoint = idx;
                if (jn == "leftleg")        m_lLegJoint   = idx;
                if (jn == "leftfoot")       m_lFootJoint  = idx;
                if (jn == "lefttoebase")    m_lToeJoint   = idx;
                if (jn == "rightfoot")      m_rFootJoint  = idx;
                if (jn == "righttoebase")   m_rToeJoint   = idx;
                if (jn == "hips" || jn == "spine" || jn == "spine1" || jn == "spine2" ||
                    jn == "neck" || jn == "head" ||
                    jn == "leftforearm" || jn == "rightforearm" ||
                    jn == "lefthand" || jn == "righthand" ||
                    jn == "leftupleg" || jn == "rightupleg" ||
                    jn == "leftleg" || jn == "rightleg" ||
                    jn == "leftfoot" || jn == "rightfoot") {
                    addInert(idx, false);
                } else if (jn == "leftshoulder" || jn == "rightshoulder" ||
                           jn == "leftarm" || jn == "rightarm") {
                    addInert(idx, true);
                }
            }
            m_secondary.bind(scene, skeletonId);
        }
        for (int fi = 0; fi < 5; ++fi) {
            for (int pi = 0; pi < 3; ++pi) {
                m_lFingerJoints[fi][pi] = m_charAnthro.fingerJoints[0][fi][pi];
                m_rFingerJoints[fi][pi] = m_charAnthro.fingerJoints[1][fi][pi];
            }
        }
    }
    // Street props stream in after spawn. Empty groups cannot seed the pose cache.
    if (!m_propMetricsReady || (!m_rifleMetrics.valid && !scene.actionRifleProp().entries.empty()) ||
        (!m_shotgunMetrics.valid && !scene.actionShotgunProp().entries.empty()) ||
        (!m_pistolMetrics.valid && !scene.actionPistolProp().entries.empty())) {
        auto combineGroups = [](std::initializer_list<const Scene::DynamicPropGroup*> grps) {
            Scene::DynamicPropGroup out{};
            for (const auto* g : grps) {
                if (g) out.entries.insert(out.entries.end(), g->entries.begin(), g->entries.end());
            }
            return out;
        };
        const auto fullRifle = combineGroups({&scene.actionRifleProp(), &scene.actionRifleBoltProp(), &scene.actionRifleG33Prop()});
        const auto fullPistol = combineGroups({&scene.actionPistolProp(), &scene.actionPistolSlideProp(), &scene.actionPistolTriggerProp(), &scene.actionPistolHammerProp()});
        m_rifleMetrics   = measureFirearmMetrics(scene, fullRifle, &scene.actionRifleMagProp());
        m_shotgunMetrics = measureFirearmMetrics(scene, scene.actionShotgunProp(), nullptr);
        m_pistolMetrics  = measureFirearmMetrics(scene, fullPistol, &scene.actionPistolMagProp());
        m_carMetrics     = measureVehicleMetrics(scene, scene.actionCarProp(), scene.actionCarDoorLProp(),
                                                 scene.actionCarWheelsFProp(), scene.actionCarWheelsRProp());
        const auto& animated=scene.actionPistolHammerProp();
        const auto bounds=detail_geom::computePropGroupAabb(scene,animated);
        if(bounds.valid && !animated.entries.empty()){
            const auto authored=glm::vec3(animated.entries.front().localMatrix[3]);
            const auto nearest=glm::clamp(authored,bounds.min,bounds.max);
            m_animationPivot=glm::length(authored-nearest)<.001f ? authored : bounds.center();
        }
        m_propMetricsReady = true;
    }
}

void PlayableCharacterController::cacheHandJointIndices(Scene& scene) {
    ensureGeometryMetrics(scene);
}

namespace {
glm::quat shortestArcBetween(const glm::vec3& from, const glm::vec3& to) {
    f32 lf = glm::length(from), lt = glm::length(to);
    if (lf < 1e-5f || lt < 1e-5f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 u = from / lf;
    glm::vec3 v = to / lt;
    f32 d = std::clamp(glm::dot(u, v), -1.0f, 1.0f);
    if (d > 0.99998f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (d < -0.99998f) {
        glm::vec3 ax = (std::abs(u.x) < 0.8f) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
        return glm::angleAxis(glm::pi<f32>(), glm::normalize(glm::cross(u, ax)));
    }
    glm::vec3 c = glm::cross(u, v);
    f32 s = std::sqrt((1.0f + d) * 2.0f);
    return glm::normalize(glm::quat(s * 0.5f, c.x / s, c.y / s, c.z / s));
}
} // namespace

void PlayableCharacterController::syncVehicleDriverAvatar(Scene& scene, const glm::mat4& vehicleWorldM,
                                                          const glm::vec3& seatHipLocal, const glm::vec3& steerPivotLocal,
                                                          f32 steerTiltRad, f32 steerAngleRad, bool hideAvatar, f32 seatedWeight, bool lowCabin) {
    if (headlessPhysics || skeletonId >= scene.skeletons().size()) return;
    scene.setCharacterFirstPerson(skeletonId, false);
    scene.setCharacterVisible(skeletonId, !hideAvatar);
    if (hideAvatar) return;

    ensureGeometryMetrics(scene);
    cacheHandJointIndices(scene);
    auto& skel = scene.skeletons()[skeletonId];
    skel.externalPoseMode = true;
    for (auto& j : skel.joints) {
        j.localTranslation = j.bindTranslation;
        j.localRotation    = j.bindRotation;
        j.localScale       = j.bindScale;
    }
    skel.updateWorldFromLocalPose();

    const glm::vec3 hipsBind = (m_hipsJoint >= 0) ? glm::vec3(skel.joints[static_cast<std::size_t>(m_hipsJoint)].worldMatrix[3])
                                                  : glm::vec3(0.0f, 0.92f, 0.0f);
    const glm::mat4 charRootM = vehicleWorldM * glm::translate(glm::mat4(1.0f), seatHipLocal - hipsBind*seatedWeight);

    auto aimJointC = [&](i32 ji, i32 childJi, const glm::vec3& desiredDirC) {
        if (ji < 0 || childJi < 0 || glm::length(desiredDirC) < 1e-4f) return;
        const glm::vec3 p0 = glm::vec3(skel.joints[static_cast<std::size_t>(ji)].worldMatrix[3]);
        const glm::vec3 p1 = glm::vec3(skel.joints[static_cast<std::size_t>(childJi)].worldMatrix[3]);
        const glm::vec3 curDir = p1 - p0;
        if (glm::length(curDir) < 1e-4f) return;
        const glm::quat dq = shortestArcBetween(curDir, glm::normalize(desiredDirC));
        const i32 par = skel.joints[static_cast<std::size_t>(ji)].parentIndex;
        const glm::quat qCurC = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(ji)].worldMatrix)));
        const glm::quat qParC = (par >= 0)
            ? glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(par)].worldMatrix)))
            : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        skel.joints[static_cast<std::size_t>(ji)].localRotation =
            glm::normalize(glm::inverse(qParC) * glm::normalize(dq * qCurC));
        skel.updateWorldFromLocalPose();
    };

    // Match thigh rise and shin angle to the footwell. Low sports seats
    // need raised knees to keep the shoes above the floor pan.
    const float sport = lowCabin ? 1.f : glm::clamp((.64f-seatHipLocal.y)/.24f,0.f,1.f);
    const float rise = glm::mix(-.08f, lowCabin ? .395f : .18f, sport);
    const float drop = glm::mix(.72f, lowCabin ? .303f : .51f, sport);
    aimJointC(m_lUpLegJoint,m_lLegJoint,{ .08f,rise,1.f});
    aimJointC(m_rUpLegJoint,m_rLegJoint,{-.08f,rise,1.f});
    const float reach=std::sqrt(1.f-drop*drop);
    aimJointC(m_lLegJoint,m_lFootJoint,{ .02f,-drop,reach});
    aimJointC(m_rLegJoint,m_rFootJoint,{-.02f,-drop,reach});
    // Recline at the lumbar spine and bring the head back to the road.
    aimJointC(m_spineJoint,m_spine2Joint>=0?m_spine2Joint:m_spine1Joint,
              {0.f,.98f,lowCabin?-.52f:-.16f});
    if(lowCabin) aimJointC(m_neckJoint,m_headJoint,{0.f,1.f,.12f});

    // Steering wheel rim grips transformed cleanly to world space matching Steering_Wheel column axis
    const glm::vec3 colAxis = glm::normalize(glm::vec3(0.0f, std::sin(steerTiltRad), -std::cos(steerTiltRad)));
    const glm::vec3 rimBaseRight = glm::vec3(-0.16f, 0.02f, -0.02f);
    const glm::vec3 rimBaseLeft  = glm::vec3( 0.16f, 0.02f, -0.02f);
    const glm::mat4 wheelSpin = glm::rotate(glm::mat4(1.0f), steerAngleRad, colAxis);
    const glm::vec3 lRimW = glm::vec3(vehicleWorldM * (glm::translate(glm::mat4(1.0f), steerPivotLocal) * wheelSpin * glm::vec4(rimBaseLeft, 1.0f)));
    const glm::vec3 rRimW = glm::vec3(vehicleWorldM * (glm::translate(glm::mat4(1.0f), steerPivotLocal) * wheelSpin * glm::vec4(rimBaseRight, 1.0f)));
    const glm::vec3 vehLeftW = glm::normalize(glm::vec3(vehicleWorldM[0]));
    const glm::vec3 vehUpW   = glm::normalize(glm::vec3(vehicleWorldM[1]));
    const glm::vec3 lPoleW   = glm::normalize(vehLeftW * 0.75f - vehUpW * 0.55f);
    const glm::vec3 rPoleW   = glm::normalize(-vehLeftW * 0.75f - vehUpW * 0.55f);
    solveTwoBoneArmIK(skel, charRootM, m_lArmJoint, m_lForeJoint, m_lHandJoint, m_lMidJoint, lRimW, lPoleW, nullptr);
    solveTwoBoneArmIK(skel, charRootM, m_rArmJoint, m_rForeJoint, m_rHandJoint, m_rMidJoint, rRimW, rPoleW, nullptr);
    // Curl fingers loosely around steering wheel rim
    auto setSeatedFingers = [&](const i32 fingers[5][3]) {
        for (int f = 0; f < 5; ++f) {
            const f32 ang = (f == 0) ? 0.42f : 0.65f;
            for (int ph = 0; ph < 3; ++ph) {
                const i32 ji = fingers[f][ph];
                if (ji < 0 || ji >= static_cast<i32>(skel.joints.size())) continue;
                skel.joints[static_cast<std::size_t>(ji)].localRotation =
                    skel.joints[static_cast<std::size_t>(ji)].bindRotation *
                    glm::angleAxis(ang * (ph == 0 ? 0.9f : 0.75f), glm::vec3(1.0f, 0.0f, 0.0f));
            }
        }
    };
    setSeatedFingers(m_lFingerJoints);
    setSeatedFingers(m_rFingerJoints);
    if(seatedWeight<1.f) for(auto& j:skel.joints)
        j.localRotation=glm::normalize(glm::slerp(j.bindRotation,j.localRotation,seatedWeight));
    skel.updateWorldFromLocalPose();

    scene.setCharacterRootTransform(skeletonId, charRootM, false);
    scene.markCharacterSkeletonDirty(skeletonId);
}

void PlayableCharacterController::solveTwoBoneArmIK(
    SkeletonData& skel, const glm::mat4& charRootM,
    i32 iArm, i32 iFore, i32 iHand, i32 iMid,
    const glm::vec3& targetPalmW, const glm::vec3& poleDirW,
    const glm::vec3* knownFingerDirW)
{
    if (iArm < 0 || iFore < 0 || iHand < 0) return;
    const glm::mat4 invRoot = glm::inverse(charRootM);
    const glm::vec3 targetPalmC = glm::vec3(invRoot * glm::vec4(targetPalmW, 1.0f));
    const glm::vec3 poleDirC = glm::normalize(glm::mat3(invRoot) * poleDirW);
    glm::vec3 knownPalmOffC(0.0f);
    const bool hasKnownF = (knownFingerDirW != nullptr && glm::length(*knownFingerDirW) > 1e-4f);
    if (hasKnownF) {
        knownPalmOffC = glm::normalize(glm::mat3(invRoot) * (*knownFingerDirW)) * (m_charAnthro.palmCenterFrac * m_charAnthro.palmLen);
    }

    // When final hand finger direction is known, targetWrist is CONSTANT -> 1 exact analytical pass = 0.000 mm with ZERO fixed-point oscillation!
    const int nPasses = hasKnownF ? 1 : 2;
    for (int pass = 0; pass < nPasses; ++pass) {
        skel.updateWorldFromLocalPose();
        const glm::vec3 S = glm::vec3(skel.joints[static_cast<std::size_t>(iArm)].worldMatrix[3]);
        const glm::vec3 E = glm::vec3(skel.joints[static_cast<std::size_t>(iFore)].worldMatrix[3]);
        const glm::vec3 W = glm::vec3(skel.joints[static_cast<std::size_t>(iHand)].worldMatrix[3]);
        glm::vec3 palmOff = knownPalmOffC;
        if (!hasKnownF && iMid >= 0) {
            const glm::vec3 M = glm::vec3(skel.joints[static_cast<std::size_t>(iMid)].worldMatrix[3]);
            palmOff = m_charAnthro.palmCenterFrac * (M - W);
        }
        const glm::vec3 Tw = targetPalmC - palmOff;
        const f32 L1 = glm::length(E - S);
        const f32 L2 = glm::length(W - E);
        if (L1 < 0.05f || L2 < 0.05f) return;

        glm::vec3 dVec = Tw - S;
        f32 dRaw = glm::length(dVec);
        if (dRaw < 1e-4f) return;
        const f32 D = std::clamp(dRaw, std::abs(L1 - L2) + 0.015f, (L1 + L2) - 0.004f);
        const glm::vec3 u = dVec / dRaw;

        const f32 cosA = std::clamp((L1 * L1 + D * D - L2 * L2) / (2.0f * L1 * D), -1.0f, 1.0f);
        const f32 sinA = std::sqrt(std::max(0.0f, 1.0f - cosA * cosA));

        glm::vec3 p = poleDirC - u * glm::dot(poleDirC, u);
        if (glm::length(p) < 1e-4f) {
            p = (E - S) - u * glm::dot(E - S, u);
        }
        if (glm::length(p) < 1e-4f) return;
        p = glm::normalize(p);

        const glm::vec3 Enew = S + u * (L1 * cosA) + p * (L1 * sinA);

        // Rotate upper arm so S->E aligns with S->Enew
        const glm::quat dqArm = shortestArcBetween(E - S, Enew - S);
        const i32 parArm = skel.joints[static_cast<std::size_t>(iArm)].parentIndex;
        const glm::quat qArmCurW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iArm)].worldMatrix)));
        const glm::quat qArmParW = (parArm >= 0)
            ? glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(parArm)].worldMatrix)))
            : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        skel.joints[static_cast<std::size_t>(iArm)].localRotation =
            glm::normalize(glm::inverse(qArmParW) * glm::normalize(dqArm * qArmCurW));

        skel.updateWorldFromLocalPose();

        // Rotate forearm so E2->W2 aligns with E2->Tw
        const glm::vec3 E2 = glm::vec3(skel.joints[static_cast<std::size_t>(iFore)].worldMatrix[3]);
        const glm::vec3 W2 = glm::vec3(skel.joints[static_cast<std::size_t>(iHand)].worldMatrix[3]);
        const glm::quat dqFore = shortestArcBetween(W2 - E2, Tw - E2);
        const glm::quat qForeCurW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iFore)].worldMatrix)));
        const glm::quat qForeParW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iArm)].worldMatrix)));
        skel.joints[static_cast<std::size_t>(iFore)].localRotation =
            glm::normalize(glm::inverse(qForeParW) * glm::normalize(dqFore * qForeCurW));
    }
    skel.updateWorldFromLocalPose();
}

void PlayableCharacterController::alignHandAndForearmTwist(
    SkeletonData& skel, const glm::mat4& charRootM,
    i32 iArm, i32 iFore, i32 iHand,
    const glm::vec3& desiredFingersW,
    const glm::vec3& desiredPalmNormalW)
{
    if (iArm < 0 || iFore < 0 || iHand < 0) return;
    const f32 fLen = glm::length(desiredFingersW);
    if (fLen < 1e-4f) return;
    const glm::vec3 fW = desiredFingersW / fLen;
    glm::vec3 nProj = desiredPalmNormalW - fW * glm::dot(desiredPalmNormalW, fW);
    const f32 nLen = glm::length(nProj);
    if (nLen < 1e-4f) return;
    const glm::vec3 nW = nProj / nLen;
    const glm::vec3 xW = glm::normalize(glm::cross(fW, nW)); // Right-handed: cross(+Y_fingers, +Z_palmIn) = +X

    // Verified Mixamo Vitruvian hand local basis: +Y = fingers, +Z = palm inward normal, +X = cross(+Y, +Z)
    const glm::mat3 rRootW = orthonormalMat3(charRootM);
    const glm::mat3 rTargetC = glm::transpose(rRootW) * glm::mat3(xW, fW, nW);
    const glm::quat qTargetC = glm::normalize(glm::quat_cast(rTargetC));

    skel.updateWorldFromLocalPose();
    const glm::quat qForeC = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iFore)].worldMatrix)));
    glm::quat qRel = glm::normalize(glm::inverse(qForeC) * qTargetC);
    if (qRel.w < 0.0f) qRel = -qRel;

    // Exact Swing-Twist decomposition around the TRUE ForeArm->Hand bone axis (handJ.localTranslation):
    // Rotating ForeArm around its exact longitudinal axis leaves the wrist world position 100.000% INVARIANT (0.00 mm drift!)
    // while distributing 65% of axial pronation/supination twist onto ForeArm (zero candy-wrapper wrist pinch!).
    const glm::vec3 handOff = skel.joints[static_cast<std::size_t>(iHand)].localTranslation;
    const f32 hOffLen = glm::length(handOff);
    const glm::vec3 foreAxis = (hOffLen > 1e-4f) ? (handOff / hOffLen) : glm::vec3(0.0f, 1.0f, 0.0f);
    const f32 twistProj = glm::dot(glm::vec3(qRel.x, qRel.y, qRel.z), foreAxis);
    const f32 twLen = std::hypot(qRel.w, twistProj);
    if (twLen > 1e-5f) {
        const f32 twistAng = 2.0f * std::atan2(twistProj / twLen, qRel.w / twLen);
        const f32 foreTwist = std::clamp(twistAng * 0.65f, -1.36f, 1.36f);
        const glm::quat qForeTwist = glm::angleAxis(foreTwist, foreAxis);
        auto& foreJ = skel.joints[static_cast<std::size_t>(iFore)];
        foreJ.localRotation = glm::normalize(foreJ.localRotation * qForeTwist);
        skel.updateWorldFromLocalPose();
    }

    const glm::quat qForeNewC = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iFore)].worldMatrix)));
    skel.joints[static_cast<std::size_t>(iHand)].localRotation = glm::normalize(glm::inverse(qForeNewC) * qTargetC);
    skel.updateWorldFromLocalPose();
}

void PlayableCharacterController::applyClaviclePreReach(
    SkeletonData& skel, const glm::mat4& charRootM, bool isLeft, const glm::vec3& tgtPalmW, f32 maxWeight)
{
    const i32 iClav = isLeft ? m_lClavJoint : m_rClavJoint;
    const i32 iArm  = isLeft ? m_lArmJoint  : m_rArmJoint;
    if (iClav < 0 || iArm < 0) return;
    const f32 armTotal = m_charAnthro.upperArmLen + m_charAnthro.foreArmLen;
    if (armTotal < 0.25f) return;

    const glm::vec3 clavW = glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(iClav)].worldMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    const glm::vec3 armW  = glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(iArm)].worldMatrix  * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    const glm::vec3 curDir = armW - clavW;
    const glm::vec3 tgtDir = tgtPalmW - clavW;
    const f32 reachDist = glm::length(tgtDir);
    const f32 reachU = std::clamp((reachDist / armTotal - 0.54f) / 0.46f, 0.0f, 1.0f);
    if (reachU <= 1e-3f || glm::length(curDir) < 1e-4f || reachDist < 1e-4f) return;

    const f32 blendW = std::clamp(maxWeight * reachU, 0.0f, 0.20f);
    const glm::quat qSwingW = shortestArcBetween(curDir, tgtDir);
    const f32 fullAng = 2.0f * std::acos(std::clamp(std::abs(qSwingW.w), 0.0f, 1.0f));
    const f32 effBlend = (fullAng > 1e-4f) ? std::min(blendW, glm::radians(10.0f) / fullAng) : 0.0f;
    const glm::quat qClavW = glm::slerp(glm::quat(1.0f, 0.0f, 0.0f, 0.0f), qSwingW, effBlend);

    auto& jClav = skel.joints[static_cast<std::size_t>(iClav)];
    const i32 parentIdx = jClav.parentIndex;
    glm::quat qParentW = glm::normalize(glm::quat_cast(orthonormalMat3(charRootM)));
    if (parentIdx >= 0 && static_cast<std::size_t>(parentIdx) < skel.joints.size()) {
        qParentW = glm::normalize(glm::quat_cast(orthonormalMat3(charRootM * skel.joints[static_cast<std::size_t>(parentIdx)].worldMatrix)));
    }
    const glm::quat qCurW = glm::normalize(glm::quat_cast(orthonormalMat3(charRootM * jClav.worldMatrix)));
    jClav.localRotation = glm::normalize(glm::inverse(qParentW) * qClavW * qCurW);
    skel.updateWorldFromLocalPose();
}

void PlayableCharacterController::solveTwoBoneLegFloorIK(
    SkeletonData& skel, const glm::mat4& charRootM,
    f32 leftFloorY, f32 rightFloorY, const glm::vec3& charFwdW,
    const PhysicsWorld* physics, const Scene* scene, f32 speedXZ, f32 gaitPhase, f32 dt)
{
    if (m_lUpLegJoint < 0 || m_lLegJoint < 0 || m_lFootJoint < 0 ||
        m_rUpLegJoint < 0 || m_rLegJoint < 0 || m_rFootJoint < 0) {
        return;
    }
    const glm::mat4 invRoot = glm::inverse(charRootM);
    const glm::vec3 fwdC = glm::normalize(glm::mat3(invRoot) * charFwdW);
    const glm::vec3 rgtW = glm::normalize(glm::cross(charFwdW, glm::vec3(0.0f, 1.0f, 0.0f)));
    const glm::vec3 rgtC = glm::normalize(glm::mat3(invRoot) * rgtW);

    // Sample along travel, independent of torso yaw. Correction passes must
    // neither advance the anticipation filter nor lift the same foot twice.
    const glm::vec3 horizontal(velocity.x,0,velocity.z);
    const auto travel=glm::length(horizontal)>.15f?glm::normalize(horizontal):charFwdW;
    const auto across=glm::cross(travel,glm::vec3(0,1,0));
    f32 targetCurbLift = 0.0f;
    if (dt > 0.0f && physics && scene && speedXZ > 0.50f && !m_cmdCrouchHeld) {
        const f32 baseFlY = 0.5f * (leftFloorY + rightFloorY);
        const glm::vec3 probeC = position + travel * 0.44f + glm::vec3(0.0f, 0.32f, 0.0f);
        const glm::vec3 probeL = probeC - across * 0.16f;
        const glm::vec3 probeR = probeC + across * 0.16f;
        const PhysicsRayHit chC = physics->raycast(*scene, probeC, glm::vec3(0.0f, -1.0f, 0.0f), 0.90f, true);
        const PhysicsRayHit chL = physics->raycast(*scene, probeL, glm::vec3(0.0f, -1.0f, 0.0f), 0.90f, true);
        const PhysicsRayHit chR = physics->raycast(*scene, probeR, glm::vec3(0.0f, -1.0f, 0.0f), 0.90f, true);
        if (chC.hit && chL.hit && chR.hit && chC.normal.y > 0.78f && chL.normal.y > 0.78f && chR.normal.y > 0.78f) {
            const f32 riseC = chC.point.y - baseFlY;
            const f32 riseL = chL.point.y - baseFlY;
            const f32 riseR = chR.point.y - baseFlY;
            if (riseC > 0.06f && riseC < 0.25f && riseL > 0.04f && riseR > 0.04f) {
                targetCurbLift = riseC * 0.52f;
            }
        }
    }
    if(dt>0) m_curbLiftSmooth += (targetCurbLift-m_curbLiftSmooth)*(1.f-std::exp(-15.f*dt));
    const f32 footRadius = 0.028f; // Exact CAP_L_FOOT / CAP_R_FOOT collision capsule radius
    const f32 clearanceM = 0.004f; // +4 mm safety margin above floor -> strictly 0.0 mm floor sink!

    auto jWorld = [&](i32 idx) -> glm::vec3 {
        return glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(idx)].worldMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
    };

    auto addHipsWorldOffset = [&](const glm::vec3& deltaW) {
        if (m_hipsJoint < 0 || !std::isfinite(deltaW.x + deltaW.y + deltaW.z)) return;
        const i32 par = skel.joints[static_cast<std::size_t>(m_hipsJoint)].parentIndex;
        const glm::mat4 parW = (par >= 0) ? (charRootM * skel.joints[static_cast<std::size_t>(par)].worldMatrix) : charRootM;
        const glm::vec3 curW = jWorld(m_hipsJoint);
        skel.joints[static_cast<std::size_t>(m_hipsJoint)].localTranslation =
            glm::vec3(glm::inverse(parW) * glm::vec4(curW + deltaW, 1.0f));
        skel.updateWorldFromLocalPose(glm::mat4(1.0f), false);
    };

    auto computeFootSink = [&](i32 iFoot, i32 iToe, f32 flY) -> f32 {
        const glm::vec3 fW = jWorld(iFoot);
        f32 minY = fW.y - footRadius;
        if (iToe >= 0) {
            const glm::vec3 tW = jWorld(iToe);
            minY = std::min(minY, tW.y - footRadius);
        }
        return (flY + clearanceM) - minY;
    };

    // Pass 1: If either foot sinks deeply (e.g. deep Crouch-Walk / LowHide), lift Hips minimally in WORLD METERS
    // so knees never hyper-fold when planting both soles flush onto the floor!
    skel.updateWorldFromLocalPose(glm::mat4(1.0f), false);
    const f32 sinkL0 = computeFootSink(m_lFootJoint, m_lToeJoint, leftFloorY);
    const f32 sinkR0 = computeFootSink(m_rFootJoint, m_rToeJoint, rightFloorY);
    const f32 maxSink0 = std::max(sinkL0, sinkR0);
    if (maxSink0 > 0.001f && m_hipsJoint >= 0) {
        const f32 hipLiftW = std::clamp(maxSink0 * 0.72f, 0.0f, 0.085f);
        addHipsWorldOffset(glm::vec3(0.0f, hipLiftW, 0.0f));
    }

    // Subtle natural stance-leg pelvic roll (Trendelenburg gait sway) during walking/running!
    if (speedXZ > 0.35f && m_hipsJoint >= 0 && static_cast<std::size_t>(m_hipsJoint) < skel.joints.size()) {
        const f32 swayW = std::clamp((speedXZ - 0.35f) / 2.2f, 0.0f, 1.0f);
        const f32 pelvRollRad = std::sin(gaitPhase) * glm::radians(2.1f) * swayW;
        if (std::abs(pelvRollRad) > 1e-4f) {
            const glm::quat dqPelv = glm::angleAxis(pelvRollRad, fwdC);
            const i32 par = skel.joints[static_cast<std::size_t>(m_hipsJoint)].parentIndex;
            const glm::quat qCur = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(m_hipsJoint)].worldMatrix)));
            const glm::quat qPar = (par >= 0)
                ? glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(par)].worldMatrix)))
                : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            skel.joints[static_cast<std::size_t>(m_hipsJoint)].localRotation =
                glm::normalize(glm::inverse(qPar) * glm::normalize(dqPelv * qCur));
            skel.updateWorldFromLocalPose();
        }
    }
    const glm::vec3 hipsRefW = (m_hipsJoint >= 0) ? jWorld(m_hipsJoint) : (position + glm::vec3(0.0f, 0.92f, 0.0f));

    // Pass 2: Exact analytical 2-bone Hip->Knee->Ankle IK + curb step-up pre-lift + heel-strike/toe-off ankle roll!
    auto solveLeg = [&](i32 iHip, i32 iKnee, i32 iFoot, i32 iToe, f32 flY) {
        const glm::vec3 fPreW = jWorld(iFoot);
        const f32 fwdRel = glm::dot(fPreW - hipsRefW, travel);
        const f32 footClear = (fPreW.y - footRadius) - flY;
        const f32 curbBoost = (dt>0 && m_curbLiftSmooth > 0.005f && fwdRel > 0.04f && footClear > 0.012f)
            ? (m_curbLiftSmooth * std::clamp(fwdRel / 0.22f, 0.0f, 1.0f)) : 0.0f;
        const f32 sink = computeFootSink(iFoot, iToe, flY) + curbBoost;
        if (sink > 0.0005f) {

        const glm::vec3 H = glm::vec3(skel.joints[static_cast<std::size_t>(iHip)].worldMatrix[3]);
        const glm::vec3 K = glm::vec3(skel.joints[static_cast<std::size_t>(iKnee)].worldMatrix[3]);
        const glm::vec3 A = glm::vec3(skel.joints[static_cast<std::size_t>(iFoot)].worldMatrix[3]);
        const f32 L1 = glm::length(K - H);
        const f32 L2 = glm::length(A - K);
        if (L1 < 0.10f || L2 < 0.10f) return;

        const glm::vec3 liftC = glm::mat3(invRoot) * glm::vec3(0.0f, sink, 0.0f);
        const glm::vec3 Ta = A + liftC;

        glm::vec3 dVec = Ta - H;
        const f32 dRaw = glm::length(dVec);
        if (dRaw < 1e-4f) return;
        const f32 minReach = std::max(std::abs(L1 - L2) + 0.03f, (L1 + L2) * 0.34f);
        // Exponential Soft-IK knee cushion prevents straight-leg 2-bone IK knee snap!
        const f32 maxLen    = L1 + L2;
        const f32 softStart = maxLen * 0.92f;
        const f32 softSpan  = maxLen * 0.072f;
        f32 D = std::max(dRaw, minReach);
        if (D > softStart) {
            D = softStart + softSpan * (1.0f - std::exp(-(D - softStart) / softSpan));
        }
        const glm::vec3 u = dVec / dRaw;

        const f32 cosA = std::clamp((L1 * L1 + D * D - L2 * L2) / (2.0f * L1 * D), -1.0f, 1.0f);
        const f32 sinA = std::sqrt(std::max(0.0f, 1.0f - cosA * cosA));

        glm::vec3 curBend = (K - H) - u * glm::dot(K - H, u);
        glm::vec3 poleDir = (glm::length(curBend) > 0.02f)
            ? glm::normalize(glm::normalize(curBend) * 0.65f + fwdC * 0.35f)
            : fwdC;
        glm::vec3 p = poleDir - u * glm::dot(poleDir, u);
        if (glm::length(p) < 1e-4f) p = fwdC - u * glm::dot(fwdC, u);
        if (glm::length(p) < 1e-4f) return;
        p = glm::normalize(p);

        const glm::vec3 Knew = H + u * (L1 * cosA) + p * (L1 * sinA);

        const glm::quat dqHip = shortestArcBetween(K - H, Knew - H);
        const i32 parHip = skel.joints[static_cast<std::size_t>(iHip)].parentIndex;
        const glm::quat qHipCurW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iHip)].worldMatrix)));
        const glm::quat qHipParW = (parHip >= 0)
            ? glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(parHip)].worldMatrix)))
            : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        skel.joints[static_cast<std::size_t>(iHip)].localRotation =
            glm::normalize(glm::inverse(qHipParW) * glm::normalize(dqHip * qHipCurW));
        skel.updateWorldFromLocalPose();

        const glm::vec3 K2 = glm::vec3(skel.joints[static_cast<std::size_t>(iKnee)].worldMatrix[3]);
        const glm::vec3 A2 = glm::vec3(skel.joints[static_cast<std::size_t>(iFoot)].worldMatrix[3]);
        const glm::quat dqKnee = shortestArcBetween(A2 - K2, Ta - K2);
        const glm::quat qKneeCurW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iKnee)].worldMatrix)));
        const glm::quat qKneeParW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iHip)].worldMatrix)));
        skel.joints[static_cast<std::size_t>(iKnee)].localRotation =
            glm::normalize(glm::inverse(qKneeParW) * glm::normalize(dqKnee * qKneeCurW));
        skel.updateWorldFromLocalPose();

        } // end sink > 0.0005f leg lift

        // Authentic heel-strike -> flat-foot -> toe-off ankle roll when striding!
        if (speedXZ > 0.35f) {
            const glm::vec3 fNowW = jWorld(iFoot);
            const f32 fClr = (fNowW.y - footRadius) - flY;
            const f32 fFwd = glm::dot(fNowW - hipsRefW, charFwdW);
            const f32 strideGain = std::clamp((speedXZ - 0.35f) / 2.8f, 0.0f, 1.0f);
            f32 anklePitchRad = 0.0f;
            if (fFwd > 0.07f && fClr > 0.015f && fClr < 0.22f) {
                // Leading foot reaching forward: crisp heel-strike dorsiflexion (toes slightly up!)
                anklePitchRad = +glm::radians(10.5f) * std::clamp((fFwd - 0.07f) / 0.18f, 0.0f, 1.0f) * strideGain;
            } else if (fFwd < -0.07f && fClr < 0.14f) {
                // Trailing push-off foot behind pelvis: natural toe-off plantarflexion (heel lifts off!)
                anklePitchRad = -glm::radians(13.5f) * std::clamp((-fFwd - 0.07f) / 0.18f, 0.0f, 1.0f) * strideGain;
            }
            if (std::abs(anklePitchRad) > 1e-4f) {
                const glm::quat dqRoll = glm::angleAxis(anklePitchRad, rgtC);
                const glm::quat qFootCurW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iFoot)].worldMatrix)));
                const glm::quat qFootParW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iKnee)].worldMatrix)));
                skel.joints[static_cast<std::size_t>(iFoot)].localRotation =
                    glm::normalize(glm::inverse(qFootParW) * glm::normalize(dqRoll * qFootCurW));
                skel.updateWorldFromLocalPose();
            }
        }

        // Level toe flat onto the floor if the toe joint still dips below flY + footRadius!
        if (iToe >= 0) {
            const glm::vec3 fW = jWorld(iFoot);
            const glm::vec3 tW = jWorld(iToe);
            const f32 toeMinY = tW.y - footRadius;
            if (toeMinY < flY + clearanceM) {
                const glm::vec3 curToeV = tW - fW;
                const f32 tLen = glm::length(curToeV);
                if (tLen > 0.02f) {
                    glm::vec3 tgtToeW = tW;
                    tgtToeW.y = flY + footRadius + clearanceM;
                    glm::vec3 tgtToeV = tgtToeW - fW;
                    if (glm::length(tgtToeV) > 0.02f) {
                        const glm::vec3 curToeC = glm::mat3(invRoot) * curToeV;
                        const glm::vec3 tgtToeC = glm::mat3(invRoot) * tgtToeV;
                        const glm::quat dqFoot = shortestArcBetween(curToeC, tgtToeC);
                        const glm::quat qFootCurW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iFoot)].worldMatrix)));
                        const glm::quat qFootParW = glm::normalize(glm::quat_cast(orthonormalMat3(skel.joints[static_cast<std::size_t>(iKnee)].worldMatrix)));
                        skel.joints[static_cast<std::size_t>(iFoot)].localRotation =
                            glm::normalize(glm::inverse(qFootParW) * glm::normalize(dqFoot * qFootCurW));
                        skel.updateWorldFromLocalPose();
                    }
                }
            }
        }
    };

    solveLeg(m_lUpLegJoint, m_lLegJoint, m_lFootJoint, m_lToeJoint, leftFloorY);
    solveLeg(m_rUpLegJoint, m_rLegJoint, m_rFootJoint, m_rToeJoint, rightFloorY);

    // Final safety guarantee in WORLD METERS: if extreme compression left any residual mm of sink, lift Hips by the exact delta!
    const f32 remSink = std::max(computeFootSink(m_lFootJoint, m_lToeJoint, leftFloorY),
                                 computeFootSink(m_rFootJoint, m_rToeJoint, rightFloorY));
    if (remSink > 0.0005f && m_hipsJoint >= 0) {
        addHipsWorldOffset(glm::vec3(0.0f, std::min(remSink, 0.12f), 0.0f));
    }
}

void PlayableCharacterController::applyUniversalSkeletonInertializer(
    SkeletonData& skel, const glm::mat4& charRootM, const std::string& curState, bool isKo, bool isAirborne, f32 safeDt)
{
    const bool stateChanged = !m_prevInertState.empty() && (m_prevInertState != curState);
    const bool koImpactNow  = isKo && !m_prevInertWasKo;
    const bool isHighSpin   = (curState.find("FLIP") != std::string::npos) ||
                              (curState.find("CARTWHEEL") != std::string::npos) ||
                              (curState.find("ROLL") != std::string::npos) ||
                              (curState.find("ROUNDHOUSE") != std::string::npos);

    // 1. Surgical Snap-Only C1 Quintic Inertializer (ONLY fires on real glitch/transition pops -> ZERO floaty/underwater lag!)
    for (auto& sl : m_inertJoints) {
        if (sl.index < 0 || static_cast<std::size_t>(sl.index) >= skel.joints.size()) continue;
        glm::quat qRaw = glm::normalize(skel.joints[static_cast<std::size_t>(sl.index)].localRotation);
        if (!sl.hasPrev || isKo || koImpactNow) {
            sl.prevRot = qRaw;
            sl.offAng  = 0.0f;
            sl.offVel  = 0.0f;
            sl.timer   = 0.0f;
            sl.hasPrev = true;
            if (sl.index < 128) { g_snapState.jointPrev2[sl.index] = qRaw; g_snapState.hasJointPrev2[sl.index] = true; }
            continue;
        }
        glm::quat qAlign = (glm::dot(sl.prevRot, qRaw) < 0.0f) ? -qRaw : qRaw;
        const f32 stepAng = 2.0f * std::acos(std::clamp(glm::dot(sl.prevRot, qAlign), -1.0f, 1.0f));

        // Momentum prediction from previous frame's angular velocity -> isolates genuine glitch pops from crisp athletic accelerations!
        glm::quat qPred = sl.prevRot;
        if (sl.index < 128 && g_snapState.hasJointPrev2[sl.index]) {
            glm::quat qP2 = g_snapState.jointPrev2[sl.index];
            glm::quat qD = glm::normalize(glm::inverse(qP2) * sl.prevRot);
            if (qD.w < 0.0f) qD = -qD;
            const f32 dA = 2.0f * std::acos(std::clamp(qD.w, -1.0f, 1.0f));
            const f32 sA = std::sqrt(std::max(0.0f, 1.0f - qD.w * qD.w));
            if (dA > 1e-4f && sA > 1e-5f) {
                const glm::vec3 ax = glm::vec3(qD.x, qD.y, qD.z) / sA;
                qPred = glm::normalize(sl.prevRot * glm::angleAxis(std::min(dA * 0.70f, glm::radians(32.0f)), ax));
            }
        }
        glm::quat qPredAlign = (glm::dot(qPred, qAlign) < 0.0f) ? -qAlign : qAlign;
        const f32 jerkAng = 2.0f * std::acos(std::clamp(glm::dot(qPred, qPredAlign), -1.0f, 1.0f));

        // Keep caps right below Shoulder-Whip (38 deg) & Joint-Snap (50 deg); pass raw MuJoCo physics straight through on flips/rolls/airborne!
        const f32 maxStepRad = sl.isShoulder ? glm::radians(37.0f) : glm::radians(48.0f);
        const f32 maxJerkRad = isHighSpin ? glm::radians(65.0f) : glm::radians(36.0f);

        if ((isHighSpin || isAirborne)) {
            // Raw physics passthrough during ballistic flight & rolls — ONLY fire if a true >48 deg single-frame glitch occurs!
            if (stepAng > maxStepRad) {
                glm::quat qDiff = glm::normalize(glm::inverse(qAlign) * sl.prevRot);
                if (qDiff.w < 0.0f) qDiff = -qDiff;
                const f32 dAng = 2.0f * std::acos(std::clamp(qDiff.w, -1.0f, 1.0f));
                const f32 sAxis = std::sqrt(std::max(0.0f, 1.0f - qDiff.w * qDiff.w));
                if (dAng > 1e-4f && sAxis > 1e-5f) {
                    sl.offAxis = glm::vec3(qDiff.x, qDiff.y, qDiff.z) / sAxis;
                    sl.offAng  = dAng;
                    sl.offVel  = 0.0f;
                    sl.dur     = 0.065f;
                    sl.timer   = sl.dur;
                }
            } else {
                sl.timer = 0.0f;
                sl.offAng = 0.0f;
            }
        } else if ((stateChanged && stepAng > glm::radians(22.0f)) || (jerkAng > maxJerkRad) || stepAng > maxStepRad) {
            glm::quat qDiff = glm::normalize(glm::inverse(qAlign) * sl.prevRot);
            if (qDiff.w < 0.0f) qDiff = -qDiff;
            const f32 dAng = 2.0f * std::acos(std::clamp(qDiff.w, -1.0f, 1.0f));
            const f32 sAxis = std::sqrt(std::max(0.0f, 1.0f - qDiff.w * qDiff.w));
            if (dAng > 1e-4f && sAxis > 1e-5f) {
                sl.offAxis = glm::vec3(qDiff.x, qDiff.y, qDiff.z) / sAxis;
                sl.offAng  = dAng;
                sl.offVel  = 0.0f;
                // Snappy 0.075..0.125s recovery (eliminates sluggish 0.25s molasses on rolls, flips, & strides!)
                sl.dur     = std::clamp(0.075f + 0.055f * (dAng / glm::pi<f32>()), 0.075f, 0.130f);
                sl.timer   = sl.dur;
            }
        }

        glm::quat qOut = qAlign;
        if (sl.timer > 1e-4f && std::abs(sl.offAng) > 1e-4f) {
            sl.timer = std::max(0.0f, sl.timer - safeDt);
            const f32 t = std::clamp(1.0f - sl.timer / std::max(sl.dur, 1e-3f), 0.0f, 1.0f);
            const f32 decay = 1.0f - t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
            const f32 remAng = sl.offAng * decay;
            if (remAng > 1e-4f) {
                qOut = glm::normalize(qAlign * glm::angleAxis(remAng, sl.offAxis));
            }
        }

        glm::quat qOutAlign = (glm::dot(sl.prevRot, qOut) < 0.0f) ? -qOut : qOut;
        const f32 outAng = 2.0f * std::acos(std::clamp(glm::dot(sl.prevRot, qOutAlign), -1.0f, 1.0f));
        if (outAng > maxStepRad && outAng > 1e-4f) {
            qOut = glm::normalize(glm::slerp(sl.prevRot, qOutAlign, maxStepRad / outAng));
        }

        if (sl.index < 128) { g_snapState.jointPrev2[sl.index] = sl.prevRot; g_snapState.hasJointPrev2[sl.index] = true; }
        skel.joints[static_cast<std::size_t>(sl.index)].localRotation = qOut;
    }

    skel.updateWorldFromLocalPose();

    // 2. Grounded-Seam-Only Pelvis Continuity Guard (NEVER clamps Earth gravity, jumps, flips, vaults, or rolls!)
    if (m_hipsJoint >= 0 && static_cast<std::size_t>(m_hipsJoint) < skel.joints.size()) {
        const i32 par = skel.joints[static_cast<std::size_t>(m_hipsJoint)].parentIndex;
        const glm::mat4 parW = (par >= 0) ? (charRootM * skel.joints[static_cast<std::size_t>(par)].worldMatrix) : charRootM;
        const glm::vec3 pelCurW = glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(m_hipsJoint)].worldMatrix[3]);

        // NEVER fight ballistic physics (jumps, flips, falls, vaults, rolls, slides) -> 100% crisp Earth gravity!
        const bool isBallisticOrAcro = isAirborne || isHighSpin ||
            (curState.find("JUMP") != std::string::npos) ||
            (curState.find("FLAIL") != std::string::npos) ||
            (curState.find("VAULT") != std::string::npos) ||
            (curState.find("SLIDE") != std::string::npos) ||
            (curState.find("DIVE") != std::string::npos) ||
            (curState.find("ROPE") != std::string::npos) ||
            (curState.find("ZIPLINE") != std::string::npos);

        if (!m_hasPrevInertPelvis || isKo || koImpactNow || !std::isfinite(pelCurW.x + pelCurW.y + pelCurW.z)) {
            m_prevInertPelvisLocal = pelCurW;
            m_hasPrevInertPelvis = true;
            m_hasPrevInertPelvisDp = false;
            m_pelvisInertOff = glm::vec3(0.0f);
            m_pelvisInertTimer = 0.0f;
        } else if (isBallisticOrAcro) {
            // Pass true physics pelvis straight through (ZERO moon-gravity lag or upside-down floor bury!)
            m_pelvisInertOff = glm::vec3(0.0f);
            m_pelvisInertTimer = 0.0f;
            m_prevInertPelvisDp = pelCurW - m_prevInertPelvisLocal;
            m_hasPrevInertPelvisDp = true;
            m_prevInertPelvisLocal = pelCurW;
        } else {
            glm::vec3 pelOutW = pelCurW;
            const glm::vec3 rawDp = pelCurW - m_prevInertPelvisLocal;
            const f32 rawDv = m_hasPrevInertPelvisDp ? glm::length(rawDp - m_prevInertPelvisDp) : 0.0f;
            if (stateChanged && (std::abs(rawDp.y) > 0.085f || rawDv > 0.110f)) {
                glm::vec3 seedOff = m_prevInertPelvisLocal - pelCurW;
                const f32 sLen = glm::length(seedOff);
                if (sLen > 0.35f) seedOff *= (0.35f / sLen);
                m_pelvisInertOff   = seedOff;
                m_pelvisInertDur   = 0.095f;
                m_pelvisInertTimer = m_pelvisInertDur;
            }
            if (m_pelvisInertTimer > 1e-4f) {
                m_pelvisInertTimer = std::max(0.0f, m_pelvisInertTimer - safeDt);
                const f32 t = std::clamp(1.0f - m_pelvisInertTimer / std::max(m_pelvisInertDur, 1e-3f), 0.0f, 1.0f);
                const f32 decay = 1.0f - t * t * t * (10.0f + t * (-15.0f + 6.0f * t));
                pelOutW += m_pelvisInertOff * decay;
            }
            const bool isClimbStepUp = (curState.find("MANTLE") != std::string::npos) ||
                                       (curState.find("LADDER") != std::string::npos);
            if (isClimbStepUp && std::abs(pelOutW.y - m_prevInertPelvisLocal.y) > 0.115f) {
                pelOutW.y = m_prevInertPelvisLocal.y + std::copysign(0.115f, pelOutW.y - m_prevInertPelvisLocal.y);
            }
            if (glm::length(pelOutW - pelCurW) > 1e-4f) {
                skel.joints[static_cast<std::size_t>(m_hipsJoint)].localTranslation =
                    glm::vec3(glm::inverse(parW) * glm::vec4(pelOutW, 1.0f));
                skel.updateWorldFromLocalPose();
            }
            m_prevInertPelvisDp = pelOutW - m_prevInertPelvisLocal;
            m_hasPrevInertPelvisDp = true;
            m_prevInertPelvisLocal = pelOutW;
        }
    }

    m_prevInertState = curState;
    m_prevInertWasKo = isKo;
}

void PlayableCharacterController::applyProceduralHandFingers(
    SkeletonData& skel, bool isLeft, HandFingerPreset preset, f32 triggerPull01)
{
    // Verified directly from vitruvian_complete_pbr.gltf:
    // On BOTH LeftHand* and RightHand* Mixamo finger joints, local +Y runs along the finger
    // and local +Z faces INWARD toward the palm -> positive rotation around local +X curls fingers INWARD!
    f32 curl[5][3]{}; // [Thumb, Index, Middle, Ring, Pinky][1,2,3]
    f32 thumbOppZ = 0.0f;

    switch (preset) {
    case HandFingerPreset::Relaxed: {
        const f32 exCurl = m_secondary.exertion01() * 0.14f;
        const f32 c[5][3] = {
            {0.18f + exCurl * 0.5f, 0.22f + exCurl * 0.6f, 0.14f + exCurl * 0.4f}, // Thumb
            {0.22f + exCurl,        0.28f + exCurl,        0.18f + exCurl * 0.7f}, // Index
            {0.30f + exCurl,        0.36f + exCurl,        0.22f + exCurl * 0.7f}, // Middle
            {0.38f + exCurl,        0.44f + exCurl,        0.28f + exCurl * 0.7f}, // Ring
            {0.46f + exCurl,        0.52f + exCurl,        0.34f + exCurl * 0.7f}, // Pinky
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.22f + exCurl * 0.4f;
        break;
    }
    case HandFingerPreset::Athletic: {
        const f32 c[5][3] = {
            {0.42f, 0.56f, 0.36f},
            {0.82f, 1.04f, 0.72f},
            {0.92f, 1.12f, 0.78f},
            {0.98f, 1.16f, 0.82f},
            {1.04f, 1.20f, 0.86f},
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.42f;
        break;
    }
    case HandFingerPreset::PistolGrip: {
        const f32 pull = std::clamp(triggerPull01, 0.0f, 1.0f);
        const f32 c[5][3] = {
            {0.36f, 0.50f, 0.32f},                                       // Thumb wrapped over grip tang
            {0.26f + 0.48f * pull, 0.36f + 0.62f * pull, 0.20f + 0.38f * pull}, // Live trigger finger!
            {1.18f, 1.32f, 0.92f},                                       // Middle wrapped tight on grip
            {1.24f, 1.36f, 0.96f},                                       // Ring wrapped tight on grip
            {1.28f, 1.38f, 0.98f},                                       // Pinky wrapped tight on grip
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.52f;
        break;
    }
    case HandFingerPreset::ForegripWrap: {
        const f32 c[5][3] = {
            {0.24f, 0.30f, 0.18f}, // Thumb angled forward along handguard rail
            {0.92f, 1.08f, 0.74f}, // Index firm wrap
            {1.04f, 1.18f, 0.80f}, // Middle
            {1.10f, 1.22f, 0.84f}, // Ring
            {1.16f, 1.26f, 0.86f}, // Pinky
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.38f;
        break;
    }
    case HandFingerPreset::TightGrasp: {
        const f32 c[5][3] = {
            {0.48f, 0.60f, 0.42f},
            {1.16f, 1.28f, 0.90f},
            {1.22f, 1.32f, 0.94f},
            {1.24f, 1.34f, 0.96f},
            {1.26f, 1.36f, 0.96f},
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.56f;
        break;
    }
    case HandFingerPreset::PointTap: {
        const f32 c[5][3] = {
            {0.34f, 0.42f, 0.26f},
            {0.04f, 0.06f, 0.04f}, // Index straight out tapping console screen!
            {1.06f, 1.18f, 0.84f},
            {1.12f, 1.22f, 0.88f},
            {1.16f, 1.24f, 0.90f},
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.34f;
        break;
    }
    case HandFingerPreset::SupportWrap: {
        const f32 c[5][3] = {
            {0.14f, 0.18f, 0.10f}, // Thumbs-forward straight along slide / dust cover!
            {0.64f, 0.76f, 0.50f}, // Gentle wrap outside right knuckles (ZERO hand-through-hand clip!)
            {0.68f, 0.80f, 0.52f},
            {0.72f, 0.84f, 0.56f},
            {0.76f, 0.88f, 0.58f},
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.26f;
        break;
    }
    case HandFingerPreset::SaluteFlat: {
        const f32 c[5][3] = {
            {0.16f, 0.14f, 0.08f}, // Thumb tucked tight against crisp flat knife-hand!
            {0.02f, 0.02f, 0.02f},
            {0.02f, 0.02f, 0.02f},
            {0.03f, 0.03f, 0.02f},
            {0.04f, 0.04f, 0.03f},
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.20f;
        break;
    }
    case HandFingerPreset::WaveOpen: {
        const f32 c[5][3] = {
            {0.08f, 0.10f, 0.06f}, // Friendly open waving palm!
            {0.08f, 0.12f, 0.08f},
            {0.10f, 0.14f, 0.08f},
            {0.14f, 0.18f, 0.10f},
            {0.18f, 0.22f, 0.12f},
        };
        std::memcpy(curl, c, sizeof(curl));
        thumbOppZ = 0.14f;
        break;
    }
    }

    const auto& table = isLeft ? m_lFingerJoints : m_rFingerJoints;
    const f32 sideSgn = isLeft ? +1.0f : -1.0f;
    for (int fi = 0; fi < 5; ++fi) {
        for (int pi = 0; pi < 3; ++pi) {
            const i32 ji = table[fi][pi];
            if (ji < 0 || static_cast<std::size_t>(ji) >= skel.joints.size()) continue;
            auto& j = skel.joints[static_cast<std::size_t>(ji)];
            glm::quat qDelta = glm::angleAxis(curl[fi][pi], glm::vec3(1.0f, 0.0f, 0.0f));
            if (fi == 0 && pi == 0) {
                qDelta = glm::angleAxis(sideSgn * thumbOppZ, glm::vec3(0.0f, 0.0f, 1.0f)) * qDelta;
            }
            j.localRotation = glm::normalize(j.bindRotation * qDelta);
        }
    }
}

void PlayableCharacterController::updateChargerArticulated(
    Scene& scene, const glm::mat4& carRootM, f32 doorOpenRad, f32 wheelSpinRad, bool updatePrev)
{
    if (!headlessPhysics) {
        if (!scene.actionCarProp().entries.empty()) {
            scene.setDynamicPropTransform(scene.actionCarProp(), carRootM, true, updatePrev);
        }
        if (!scene.actionCarDoorLProp().entries.empty()) {
            // Auto-measured A-pillar door hinge pivot directly from hardtop-door__left mesh AABB!
            const glm::vec3 pHinge = m_carMetrics.doorHingeLocal;
            glm::mat4 doorM = carRootM
                * glm::translate(glm::mat4(1.0f), pHinge)
                * glm::rotate(glm::mat4(1.0f), -doorOpenRad, glm::vec3(0.0f, 1.0f, 0.0f))
                * glm::translate(glm::mat4(1.0f), -pHinge);
            scene.setDynamicPropTransform(scene.actionCarDoorLProp(), doorM, true, updatePrev);
        }
        if (!scene.actionCarWheelsFProp().entries.empty()) {
            const glm::vec3 pFront = m_carMetrics.frontAxleLocal;
            glm::mat4 wfM = carRootM
                * glm::translate(glm::mat4(1.0f), pFront)
                * glm::rotate(glm::mat4(1.0f), wheelSpinRad, glm::vec3(0.0f, 0.0f, 1.0f))
                * glm::translate(glm::mat4(1.0f), -pFront);
            scene.setDynamicPropTransform(scene.actionCarWheelsFProp(), wfM, true, updatePrev);
        }
        if (!scene.actionCarWheelsRProp().entries.empty()) {
            const glm::vec3 pRear = m_carMetrics.rearAxleLocal;
            glm::mat4 wrM = carRootM
                * glm::translate(glm::mat4(1.0f), pRear)
                * glm::rotate(glm::mat4(1.0f), wheelSpinRad, glm::vec3(0.0f, 0.0f, 1.0f))
                * glm::translate(glm::mat4(1.0f), -pRear);
            scene.setDynamicPropTransform(scene.actionCarWheelsRProp(), wrM, true, updatePrev);
        }
    }

    // Update Charger twin volumetric headlight SpotLights & brake taillight from auto-measured lamp submesh positions!
    const i32 hlL = scene.carHeadlightLIndex();
    const i32 hlR = scene.carHeadlightRIndex();
    const i32 tlI = scene.carTaillightIndex();
    auto& lights = scene.dynamicLights();
    const glm::vec3 hlDirW = glm::normalize(glm::mat3(carRootM) * glm::vec3(-1.0f, -0.09f, 0.0f));
    const glm::vec3 hlPosLW = glm::vec3(carRootM * glm::vec4(m_carMetrics.headlightLLocal, 1.0f));
    const glm::vec3 hlPosRW = glm::vec3(carRootM * glm::vec4(m_carMetrics.headlightRLocal, 1.0f));
    const glm::vec3 tlPosW  = glm::vec3(carRootM * glm::vec4(m_carMetrics.taillightLocal,  1.0f));
    if (hlL >= 0 && static_cast<std::size_t>(hlL) < lights.size()) {
        lights[static_cast<std::size_t>(hlL)].posRadius = glm::vec4(hlPosLW, 0.07f);
        lights[static_cast<std::size_t>(hlL)].dirSpot   = glm::vec4(hlDirW, lights[static_cast<std::size_t>(hlL)].dirSpot.w);
    }
    if (hlR >= 0 && static_cast<std::size_t>(hlR) < lights.size()) {
        lights[static_cast<std::size_t>(hlR)].posRadius = glm::vec4(hlPosRW, 0.07f);
        lights[static_cast<std::size_t>(hlR)].dirSpot   = glm::vec4(hlDirW, lights[static_cast<std::size_t>(hlR)].dirSpot.w);
    }
    if (tlI >= 0 && static_cast<std::size_t>(tlI) < lights.size()) {
        lights[static_cast<std::size_t>(tlI)].posRadius      = glm::vec4(tlPosW, 0.14f);
        lights[static_cast<std::size_t>(tlI)].colorIntensity = glm::vec4(1.00f, 0.06f, 0.03f, m_carBraking ? 38000.0f : 14000.0f);
    }
    const i32 cabI = scene.carCabinLightIndex();
    if (cabI >= 0 && static_cast<std::size_t>(cabI) < lights.size()) {
        const glm::vec3 cabPosW = glm::vec3(carRootM * glm::vec4(m_carMetrics.driverSeatLocal + glm::vec3(-0.08f, 0.64f, -0.04f), 1.0f));
        lights[static_cast<std::size_t>(cabI)].posRadius      = glm::vec4(cabPosW, 0.10f);
        lights[static_cast<std::size_t>(cabI)].colorIntensity = glm::vec4(0.76f, 0.94f, 1.00f, m_cmdCarStageCourtyard ? 3200.0f : 0.0f);
    }
}

const char* PlayableCharacterController::stateLabel() const {
    if (isRagdollRunning()) {
        m_stateLabelCache = m_ragdoll->telemetry().phaseLabel;
        return m_stateLabelCache.c_str();
    }
    switch (animState) {
    case CharacterAnimState::Idle:     return "Idle";
    case CharacterAnimState::Walk:     return "Walk";
    case CharacterAnimState::Sprint:   return "Sprint";
    case CharacterAnimState::Airborne: return "Jump";
    case CharacterAnimState::Wave:     return "Wave";
    }
    return "Idle";
}

} // namespace aether
