#include "gameplay/character_controller.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace aether {

namespace {
f32 wrapAnglePi(f32 a) {
    while (a >  glm::pi<f32>()) a -= glm::two_pi<f32>();
    while (a < -glm::pi<f32>()) a += glm::two_pi<f32>();
    return a;
}
} // namespace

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
    camPitchRad = -0.14f;
    currArmDist = springArmDist;
    animState = CharacterAnimState::Idle;
    waveTimer = 0.0f;
    m_leanPitchRad = 0.0f;
    m_firstPose = true;
    m_camAnchorInit = false;
    m_sprintZoomSmooth = 0.0f;
    m_slideCamHold = 0.0f;
    m_overheadCeilSmooth = 2.60f;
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
    m_rHandJoint = m_rMidJoint = m_lHandJoint = m_lMidJoint = -1;
    m_rifleWasVisible = false;
    m_prevShotsFired = 0;
    m_muzzleFlashTimer = 0.0f;
    m_recoilKickM = 0.0f;
    m_tracerTimer = 0.0f;
    m_carActive = false;
    m_carBraking = false;
    m_carHitDone = false;
    m_carPos = glm::vec3(54.5f, 0.0f, 14.05f);
    m_carSpeed = 0.0f;
    m_carPitchRad = 0.0f;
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
    m_rHandJoint = m_rMidJoint = m_lHandJoint = m_lMidJoint = -1;
    m_rifleWasVisible = false;
    m_prevShotsFired = 0;
    m_muzzleFlashTimer = 0.0f;
    m_recoilKickM = 0.0f;
    m_tracerTimer = 0.0f;
    m_carActive = false;
    m_carBraking = false;
    m_carHitDone = false;
    m_carPos = glm::vec3(54.5f, 0.0f, 14.05f);
    m_carSpeed = 0.0f;
    m_carPitchRad = 0.0f;
    active = true;
    cacheHandJointIndices(scene);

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
    m_rHandJoint = m_rMidJoint = m_lHandJoint = m_lMidJoint = -1;
    m_rifleWasVisible = false;
    m_prevShotsFired = 0;
    m_muzzleFlashTimer = 0.0f;
    m_recoilKickM = 0.0f;
    m_tracerTimer = 0.0f;
    m_carActive = false;
    m_carBraking = false;
    m_carHitDone = false;
    m_carPos = glm::vec3(54.5f, 0.0f, 14.05f);
    m_carSpeed = 0.0f;
    m_carPitchRad = 0.0f;

    if (!m_ragdoll) m_ragdoll = std::make_unique<ActiveRagdollBridge>();
    if (!m_ragdoll->start(startPos, startYawRad)) {
        AETHER_ERROR("Character", "Headless physics failed: cybr::motion unavailable.");
        active = false;
        headlessPhysics = false;
        return false;
    }
    active = true;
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

void PlayableCharacterController::step(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera,
                                       const CharacterInput& input, f32 dt) {
    if (!active || (!headlessPhysics && skeletonId >= scene.skeletons().size())) return;
    const f32 safeDt = std::clamp(dt, 1e-4f, 0.05f);

    if (input.toggleFirstPerson) {
        firstPerson = !firstPerson;
        if (!headlessPhysics) scene.setCharacterVisible(skeletonId, !firstPerson);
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

    // 1. Update third-person / first-person camera look angles
    camYawRad   = wrapAnglePi(camYawRad - glm::radians(input.lookDeltaYawDeg));
    camPitchRad = std::clamp(camPitchRad - glm::radians(input.lookDeltaPitchDeg),
                             glm::radians(-52.0f), glm::radians(48.0f));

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
        const f32 walkSpd    = useZeroRootPolicy ? 1.42f : walkSpeed;
        const f32 sprintSpd  = useZeroRootPolicy ? 3.85f : std::min(sprintSpeed, 4.05f);
        const f32 backSpd    = useZeroRootPolicy ? 0.85f : 0.85f;
        const f32 strafeSpd  = useZeroRootPolicy ? 0.90f : 0.78f;
        const f32 maxWz      = useZeroRootPolicy ? 1.75f : 2.40f;

        f32 vTgt  = 0.0f;
        f32 vyTgt = 0.0f;
        f32 wzTgt = 0.0f;

        if (useStrafe) {
            // Combat / First-Person Strafe-Lock: character tracks aim heading (or camera heading), W/S = fwd/backpedal, A/D = true lateral strafe!
            const f32 targetFaceYaw = input.hasAimYawOverride ? input.aimYawOverrideRad : camYawRad;
            f32 yawErr = wrapAnglePi(targetFaceYaw - charYawRad);
            wzTgt = std::clamp(yawErr * 3.2f, -maxWz, maxWz);
            f32 fwdIn = std::clamp(input.moveForward, -1.0f, 1.0f);
            f32 rgtIn = std::clamp(input.moveRight,   -1.0f, 1.0f);
            if (fwdIn >= 0.0f) {
                vTgt = fwdIn * (input.sprint ? sprintSpd : walkSpd);
            } else {
                vTgt = fwdIn * backSpd;
            }
            // In right-handed Y-up (+Z fwd, +X left), cybr::motion lateralSpeedMps > 0 = strafe LEFT (`A`, moveRight = -1).
            vyTgt = -rgtIn * strafeSpd;
        } else if (wantsMove) {
            // Free 3rd-person exploration: character turns athletically into camera-relative movement vector with banked turns!
            f32 targetYaw = std::atan2(moveDir.x, moveDir.z);
            f32 yawErr = wrapAnglePi(targetYaw - charYawRad);
            f32 absYaw = std::abs(yawErr);
            if (useZeroRootPolicy) {
                // Phase 3 V3 Procedural-IK Zero-Root RL (0N/0Nm): silky banked curve sprints + smooth speed-aligned turning (ZERO sudden brake high-side!)
                f32 pivotWzLim = (absYaw > 1.05f) ? 1.45f : 1.65f;
                wzTgt = std::clamp(yawErr * 2.15f, -pivotWzLim, pivotWzLim);
                f32 align = (absYaw > 1.65f) ? 0.0f : std::max(0.32f, std::pow(std::max(0.0f, std::cos(absYaw)), 0.85f));
                f32 maxSpd = input.sprint ? sprintSpd : walkSpd;
                vTgt = maxSpd * moveMag * align;
            } else {
                // V7 AAA PhysAnim: razor-sharp, 1-frame responsive 360-deg steering & banked curve sprints!
                f32 turnLim = (absYaw > 1.25f) ? 2.60f : 2.85f;
                wzTgt = std::clamp(yawErr * 3.8f, -turnLim, turnLim);
                f32 maxSpd = input.sprint ? sprintSpd : walkSpd;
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
            m_cmdWeapon.stance       = input.weaponAds ? cybr::motion::WeaponStance::Ads : cybr::motion::WeaponStance::LowReady;
            m_cmdWeapon.fire         = input.weaponFire;
            m_cmdWeapon.aimPitchRad  = input.weaponAimPitch;
            m_cmdWeapon.aimYawRelRad = input.weaponAimYawRel;
        }
        if (input.resetChargerCar) {
            m_carActive   = false;
            m_carBraking  = false;
            m_carHitDone  = false;
            m_carPos      = glm::vec3(54.5f, 0.0f, 14.05f);
            m_carSpeed    = 0.0f;
            m_carPitchRad = 0.0f;
        }
        if (input.launchChargerCar && !m_carActive && !m_carHitDone) {
            m_carActive   = true;
            m_carBraking  = false;
            m_carPos      = glm::vec3(53.5f, 0.0f, 14.05f);
            m_carSpeed    = 2.5f;
            m_carPitchRad = 0.0f;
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
    const f32 safeDt = std::clamp(dt, 1e-4f, 0.05f);

    // Even when exiting Play mode into Orbit/Drone camera, keep the 76-muscle humanoid breathing & physics-reactive!
    f32 vTgt  = m_hasPendingStep ? m_cmdVTgt  : 0.0f;
    f32 vyTgt = m_hasPendingStep ? m_cmdVyTgt : 0.0f;
    f32 wzTgt = m_hasPendingStep ? m_cmdWzTgt : 0.0f;
    bool jmp  = m_hasPendingStep && m_cmdJump;
    bool sld  = m_hasPendingStep && m_cmdSlide;
    bool crh  = m_hasPendingStep && m_cmdCrouchHeld;
    bool spr  = m_hasPendingStep && m_cmdSprint;
    bool updateCam = m_hasPendingStep;
    const auto prevTel = m_ragdoll->telemetry();
    const glm::vec3* lookPtr = (m_hasPendingStep && m_hasLookDir && !prevTel.isKo && !prevTel.isGetup)
                                   ? &m_cmdLookDir : nullptr;
    m_cmdJump       = false;
    m_cmdSlide      = false;
    m_cmdCrouchHeld = false;
    m_cmdSprint     = false;
    m_hasPendingStep = false;

    const cybr::motion::WeaponCommand* weapPtr =
        (updateCam && m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) ? &m_cmdWeapon : nullptr;
    glm::vec3 pelvPos = position + glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 headPos = headWorldPos;
    f32 yawOut = charYawRad;
    bool ok = headlessPhysics
        ? m_ragdoll->stepHeadless(
              scene, physics,
              vTgt, wzTgt, jmp, safeDt,
              pelvPos, headPos, yawOut,
              lookPtr, vyTgt, useZeroRootPolicy, weapPtr, sld, 1.051f, crh, spr, enableParkour)
        : m_ragdoll->stepAndApplyPose(
              scene, skeletonId, physics,
              vTgt, wzTgt, jmp, safeDt,
              pelvPos, headPos, yawOut, m_firstPose,
              lookPtr, vyTgt, useZeroRootPolicy, weapPtr, sld, crh, spr, enableParkour);
    if (!ok) {
        useActiveRagdoll = false;
        if (!headlessPhysics) scene.skeletons()[skeletonId].externalPoseMode = false;
        return;
    }

    const auto& tel = m_ragdoll->telemetry();
    glm::vec3 prevPos = position;
    const f32 floorRefY = m_ragdoll->lastFloorY();
    const bool lowRootState = tel.isSliding || tel.isKo || tel.isGetup;
    const f32 nextY = lowRootState ? floorRefY : std::max(floorRefY, pelvPos.y - 0.94f);
    position = glm::vec3(pelvPos.x, nextY, pelvPos.z);
    velocity = (position - prevPos) / safeDt;
    headWorldPos = headPos;
    charYawRad = yawOut;
    grounded = !tel.isAirborne && (tel.totalGrfN > 40.0f);

    if (tel.speed > 2.05f)      animState = CharacterAnimState::Sprint;
    else if (tel.speed > 0.18f) animState = CharacterAnimState::Walk;
    else                        animState = CharacterAnimState::Idle;

    updateActionProps(scene, safeDt);

    if (updateCam) {
        updateCameraRig(scene, physics, camera, safeDt);
    }
}

void PlayableCharacterController::cacheHandJointIndices(const Scene& scene) {
    m_rHandJoint = m_rMidJoint = m_lHandJoint = m_lMidJoint = -1;
    if (headlessPhysics || skeletonId >= scene.skeletons().size()) return;
    const auto& joints = scene.skeletons()[skeletonId].joints;
    for (std::size_t i = 0; i < joints.size(); ++i) {
        std::string n = joints[i].name;
        for (char& c : n) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (auto pos = n.rfind(':'); pos != std::string::npos) n = n.substr(pos + 1);
        if (n == "righthand" || n == "hand_r")            m_rHandJoint = static_cast<i32>(i);
        else if (n == "righthandmiddle1")                  m_rMidJoint  = static_cast<i32>(i);
        else if (n == "lefthand" || n == "hand_l")         m_lHandJoint = static_cast<i32>(i);
        else if (n == "lefthandmiddle1")                   m_lMidJoint  = static_cast<i32>(i);
    }
}

void PlayableCharacterController::updateActionProps(Scene& scene, f32 safeDt) {
    const auto tel = m_ragdoll->telemetry();
    const bool rifleActive = (m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) && !tel.weaponDropped && !tel.isKo && !tel.isGetup;

    // 1. Live 3D CYBR-MK18 Carbine hand-bone attachment + Muzzle Flash + High-Speed Tracer Bolt!
    if (tel.weaponShotsFired > m_prevShotsFired) {
        m_prevShotsFired   = tel.weaponShotsFired;
        m_muzzleFlashTimer = 0.068f;
        m_recoilKickM      = 0.022f;
        m_tracerTimer      = 0.075f;
    } else if (tel.weaponShotsFired < m_prevShotsFired) {
        m_prevShotsFired = tel.weaponShotsFired;
    }
    m_muzzleFlashTimer = std::max(0.0f, m_muzzleFlashTimer - safeDt);
    m_tracerTimer      = std::max(0.0f, m_tracerTimer - safeDt);
    m_recoilKickM     *= std::exp(-24.0f * safeDt);

    if (!headlessPhysics && !scene.actionRifleProp().entries.empty()) {
        if (rifleActive && skeletonId < scene.skeletons().size()) {
            if (m_rHandJoint < 0 || m_lHandJoint < 0) cacheHandJointIndices(scene);
            SkeletonData& skel = scene.skeletons()[skeletonId];
            skel.updateWorldFromLocalPose();

            // Recover live world root transform of the skinned character
            glm::mat4 charRootM(1.0f);
            for (Entity e : scene.registry().view<SkinnedMesh>()) {
                if (scene.registry().get<SkinnedMesh>(e).skeletonId == skeletonId && scene.registry().has<Transform>(e)) {
                    charRootM = scene.registry().get<Transform>(e).matrix();
                    break;
                }
            }

            auto jointWorldPos = [&](i32 idx) -> glm::vec3 {
                return glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(idx)].worldMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
            };

            glm::vec3 rPalmW = position + glm::vec3(0.0f, 1.32f, 0.0f);
            glm::vec3 lPalmW = rPalmW + glm::vec3(std::sin(charYawRad), 0.0f, std::cos(charYawRad)) * 0.26f;
            if (m_rHandJoint >= 0) {
                glm::vec3 rw = jointWorldPos(m_rHandJoint);
                rPalmW = (m_rMidJoint >= 0) ? glm::mix(rw, jointWorldPos(m_rMidJoint), 0.62f) : rw;
            }
            if (m_lHandJoint >= 0) {
                glm::vec3 lw = jointWorldPos(m_lHandJoint);
                lPalmW = (m_lMidJoint >= 0) ? glm::mix(lw, jointWorldPos(m_lMidJoint), 0.62f) : lw;
            }

            // MK18 local geometry: pistol_grip center = (+0.022, -0.072, 0), angled_foregrip = (+0.276, -0.044, 0), muzzle = (+0.501, 0, 0).
            // Anchor barrel solidly to character aim vector blended gently with live hand-to-hand alignment so the rifle
            // sits locked in both hands AND stays rock-steady downrange with zero transient draw-whip!
            const glm::vec3 upRef(0.0f, 1.0f, 0.0f);
            const f32 aimYawW = charYawRad + m_cmdWeapon.aimYawRelRad;
            const f32 cpAim = std::cos(m_cmdWeapon.aimPitchRad);
            const f32 spAim = std::sin(m_cmdWeapon.aimPitchRad);
            glm::vec3 aimFwdW = glm::normalize(glm::vec3(cpAim * std::sin(aimYawW), spAim, cpAim * std::cos(aimYawW)));

            glm::vec3 dGrip = lPalmW - rPalmW;
            f32 dLen = glm::length(dGrip);
            glm::vec3 xAxis = aimFwdW;
            if (dLen > 0.14f) {
                glm::vec3 handLine = glm::normalize(dGrip - upRef * (0.028f * std::clamp(dLen / 0.256f, 0.7f, 1.3f)));
                f32 alignDot = glm::dot(handLine, aimFwdW);
                if (alignDot > 0.78f) {
                    f32 wHand = std::clamp((alignDot - 0.78f) / 0.18f, 0.0f, 1.0f) * 0.55f;
                    xAxis = glm::normalize(glm::mix(aimFwdW, handLine, wHand));
                }
            }
            glm::vec3 zAxis = glm::cross(xAxis, upRef);
            if (glm::length(zAxis) < 1e-4f) zAxis = glm::vec3(0.0f, 0.0f, 1.0f);
            zAxis = glm::normalize(zAxis);
            glm::vec3 yAxis = glm::normalize(glm::cross(zAxis, xAxis));

            // Place pistol grip (+0.022, -0.072, 0) DEAD-CENTER inside rPalmW + crisp recoil kickback!
            glm::vec3 rifleOrigin = rPalmW - xAxis * (0.022f + m_recoilKickM) + yAxis * 0.072f;
            glm::mat4 rifleM(1.0f);
            rifleM[0] = glm::vec4(xAxis, 0.0f);
            rifleM[1] = glm::vec4(yAxis, 0.0f);
            rifleM[2] = glm::vec4(zAxis, 0.0f);
            rifleM[3] = glm::vec4(rifleOrigin, 1.0f);
            scene.setDynamicPropTransform(scene.actionRifleProp(), rifleM, true, m_rifleWasVisible);
            m_rifleWasVisible = true;

            const glm::vec3 muzzleTipW = rifleOrigin + xAxis * 0.505f;
            const bool flashOn = (m_muzzleFlashTimer > 0.001f);
            if (flashOn) {
                if (m_tracerTimer > 0.055f) {
                    m_tracerOrigin = muzzleTipW;
                    m_tracerDir    = xAxis;
                }
                const f32 spinRad = static_cast<f32>(tel.weaponShotsFired) * 1.17f + m_muzzleFlashTimer * 35.0f;
                const f32 fScale  = 0.72f + 0.45f * (m_muzzleFlashTimer / 0.068f);
                glm::mat4 flashM = rifleM
                    * glm::translate(glm::mat4(1.0f), glm::vec3(0.505f, 0.0f, 0.0f))
                    * glm::rotate(glm::mat4(1.0f), spinRad, glm::vec3(1.0f, 0.0f, 0.0f))
                    * glm::scale(glm::mat4(1.0f), glm::vec3(fScale));
                scene.setDynamicPropTransform(scene.muzzleFlashProp(), flashM, true, false);
            } else {
                scene.setDynamicPropTransform(scene.muzzleFlashProp(), glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -12.0f, 0.0f)), false, false);
            }

            if (m_tracerTimer > 0.001f) {
                const f32 uTr = 1.0f - (m_tracerTimer / 0.075f);
                const glm::vec3 trPos = m_tracerOrigin + m_tracerDir * (1.1f + uTr * 9.8f);
                glm::vec3 tx = glm::normalize(m_tracerDir);
                glm::vec3 tz = glm::normalize(glm::cross(tx, upRef));
                glm::vec3 ty = glm::normalize(glm::cross(tz, tx));
                glm::mat4 trM(1.0f);
                trM[0] = glm::vec4(tx, 0.0f); trM[1] = glm::vec4(ty, 0.0f); trM[2] = glm::vec4(tz, 0.0f); trM[3] = glm::vec4(trPos, 1.0f);
                scene.setDynamicPropTransform(scene.tracerBoltProp(), trM, true, false);
            } else {
                scene.setDynamicPropTransform(scene.tracerBoltProp(), glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -12.0f, 0.0f)), false, false);
            }

            const i32 mlIdx = scene.muzzleLightIndex();
            if (mlIdx >= 0 && static_cast<std::size_t>(mlIdx) < scene.dynamicLights().size()) {
                auto& dl = scene.dynamicLights()[static_cast<std::size_t>(mlIdx)];
                dl.posRadius      = glm::vec4(flashOn ? (muzzleTipW + xAxis * 0.14f) : glm::vec3(0.0f, -10.0f, 0.0f), 0.09f);
                dl.colorIntensity = glm::vec4(1.00f, 0.62f, 0.14f, flashOn ? (96000.0f * (m_muzzleFlashTimer / 0.068f)) : 0.0f);
            }
        } else {
            if (m_rifleWasVisible) {
                scene.setDynamicPropTransform(scene.actionRifleProp(), glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -12.0f, 0.0f)), false, false);
                scene.setDynamicPropTransform(scene.muzzleFlashProp(), glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -12.0f, 0.0f)), false, false);
                scene.setDynamicPropTransform(scene.tracerBoltProp(),  glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, -12.0f, 0.0f)), false, false);
                m_rifleWasVisible = false;
            }
            const i32 mlIdx = scene.muzzleLightIndex();
            if (mlIdx >= 0 && static_cast<std::size_t>(mlIdx) < scene.dynamicLights().size()) {
                scene.dynamicLights()[static_cast<std::size_t>(mlIdx)].colorIntensity.w = 0.0f;
            }
        }
    }

    // 2. Live Moving 1969 Dodge Charger R/T Boulevard Simulation + Physical Bumper Strike -> 0.0N Euphoria Ragdoll!
    if (m_carActive) {
        f32 targetPitchRad = 0.0f;
        if (!m_carBraking) {
            // Smooth V8 acceleration along -X up to 10.6 m/s with subtle rear-squat nose-lift (-1.4 deg)
            m_carSpeed = std::min(10.6f, m_carSpeed + 6.4f * safeDt);
            targetPitchRad = (m_carSpeed < 9.8f) ? glm::radians(-1.35f) : glm::radians(-0.25f);
        } else {
            // Hard emergency braking with realistic +2.5 deg front suspension nose-dive until dead stop!
            m_carSpeed = std::max(0.0f, m_carSpeed - 13.8f * safeDt);
            targetPitchRad = (m_carSpeed > 0.35f) ? glm::radians(2.55f) : 0.0f;
        }
        m_carPos.x -= m_carSpeed * safeDt;
        m_carPitchRad += (targetPitchRad - m_carPitchRad) * (1.0f - std::exp(-11.0f * safeDt));

        // Front bumper is at carPos.x - 2.47m (native Charger nose = -X, width = 1.97m -> z in [carPos.z - 0.98, carPos.z + 0.99])
        const f32 bumperX = m_carPos.x - 2.47f;
        if (!m_carHitDone && !tel.isKo && !tel.isGetup &&
            bumperX <= position.x + 0.42f && bumperX >= position.x - 1.20f &&
            std::abs(position.z - m_carPos.z) < 1.38f) {
            m_carHitDone = true;
            m_carBraking = true;
            // Oblique front-right bumper strike sweeps her cleanly toward (-X, +Y, -Z) onto open concrete beside the Charger!
            m_ragdoll->queueImpulse(2 /* thorax */, glm::vec3(-1060.0f, 390.0f, -540.0f), true, 0.18f);
            AETHER_INFO("ActionCar", "IMPACT! 1969 Dodge Charger bumper (x=%.2f, v=%.1f m/s) struck character at (%.2f, %.2f) -> 0.0N EUPHORIA RAGDOLL!",
                        bumperX, m_carSpeed, position.x, position.z);
        } else if (!m_carBraking && m_carPos.x <= 36.2f) {
            // Safety braking stop even if player dodged the Charger!
            m_carBraking = true;
        }

        if (!headlessPhysics && !scene.actionCarProp().entries.empty()) {
            // Positive pitch around +Z rotates -X nose DOWN (front brake nose-dive); negative rotates nose UP (launch squat)!
            glm::mat4 carM = glm::translate(glm::mat4(1.0f), m_carPos)
                           * glm::rotate(glm::mat4(1.0f), m_carPitchRad, glm::vec3(0.0f, 0.0f, 1.0f));
            scene.setDynamicPropTransform(scene.actionCarProp(), carM, true, true);
        }

        // Update Charger twin volumetric headlight SpotLights & brake taillight brightness live!
        const i32 hlL = scene.carHeadlightLIndex();
        const i32 hlR = scene.carHeadlightRIndex();
        const i32 tlI = scene.carTaillightIndex();
        auto& lights = scene.dynamicLights();
        const glm::vec3 hlDir = glm::normalize(glm::vec3(-1.0f, -0.09f - std::sin(m_carPitchRad), 0.0f));
        if (hlL >= 0 && static_cast<std::size_t>(hlL) < lights.size()) {
            lights[static_cast<std::size_t>(hlL)].posRadius = glm::vec4(m_carPos + glm::vec3(-2.46f, 0.68f, +0.67f), 0.07f);
            lights[static_cast<std::size_t>(hlL)].dirSpot   = glm::vec4(hlDir, lights[static_cast<std::size_t>(hlL)].dirSpot.w);
        }
        if (hlR >= 0 && static_cast<std::size_t>(hlR) < lights.size()) {
            lights[static_cast<std::size_t>(hlR)].posRadius = glm::vec4(m_carPos + glm::vec3(-2.46f, 0.68f, -0.67f), 0.07f);
            lights[static_cast<std::size_t>(hlR)].dirSpot   = glm::vec4(hlDir, lights[static_cast<std::size_t>(hlR)].dirSpot.w);
        }
        if (tlI >= 0 && static_cast<std::size_t>(tlI) < lights.size()) {
            lights[static_cast<std::size_t>(tlI)].posRadius      = glm::vec4(m_carPos + glm::vec3(+2.84f, 0.72f, 0.0f), 0.14f);
            lights[static_cast<std::size_t>(tlI)].colorIntensity = glm::vec4(1.00f, 0.06f, 0.03f, m_carBraking ? 38000.0f : 14000.0f);
        }
    }
}

void PlayableCharacterController::updateCameraRig(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 safeDt) {
    glm::vec3 camFlatFwd(std::sin(camYawRad), 0.0f, std::cos(camYawRad));
    glm::vec3 camLookDir(
        std::sin(camYawRad) * std::cos(camPitchRad),
        std::sin(camPitchRad),
        std::cos(camYawRad) * std::cos(camPitchRad)
    );
    camLookDir = glm::normalize(camLookDir);
    glm::vec3 camRight = glm::normalize(glm::cross(camLookDir, glm::vec3(0.0f, 1.0f, 0.0f)));

    const auto tel = ragdollTelemetry();
    const bool downState = isRagdollRunning() && (tel.isKo || tel.isGetup);
    const bool isSliding = isRagdollRunning() && tel.isSliding;
    const bool isAirborne = isRagdollRunning() && tel.isAirborne;
    if (isAirborne) {
        m_slideCamHold = 0.0f; // Never stay pinned in low-slide framing on Slide-Jumps or rooftop drops!
    } else if (isSliding) {
        m_slideCamHold = 0.38f; // Brief ease after slide; 11-point ceiling probe handles overhead beams cleanly
    } else if (m_slideCamHold > 0.0f) {
        m_slideCamHold = std::max(0.0f, m_slideCamHold - safeDt);
    }
    const bool lowSlideCam = isSliding || (m_slideCamHold > 0.0f);

    // Organic momentum-lagged AAA 3rd-person action camera:
    // silky damped horizontal follow + subtle velocity lead + jump/landing vertical breath + low floor-skimming slide angle!
    glm::vec3 velXZ(velocity.x, 0.0f, velocity.z);
    f32 vxzLen = glm::length(velXZ);
    glm::vec3 velLead = (vxzLen > 0.25f && !downState)
        ? (velXZ / vxzLen) * std::min(vxzLen * 0.075f, 0.28f)
        : glm::vec3(0.0f);
    f32 jumpVertBreath = (!downState && !lowSlideCam) ? std::clamp(velocity.y * 0.030f, -0.06f, 0.24f) : 0.0f;
    glm::vec3 targetAnchor = downState
        ? glm::vec3(headWorldPos.x, std::max(position.y + 0.62f, headWorldPos.y - 0.08f), headWorldPos.z)
        : (lowSlideCam
            ? glm::vec3(position.x + velLead.x * 0.5f, position.y + 0.66f, position.z + velLead.z * 0.5f)
            : (position + velLead + glm::vec3(0.0f, (isAirborne ? 1.56f : 1.44f) + jumpVertBreath, 0.0f)));
    if (!m_camAnchorInit) {
        m_camAnchorSmooth = targetAnchor;
        m_camAnchorInit = true;
    } else {
        f32 xzRate = downState ? 6.0f : (lowSlideCam ? 8.0f : 6.8f);
        f32 yRate  = isAirborne ? 15.0f : (isSliding ? 10.5f : (lowSlideCam ? 6.0f : (downState ? 6.0f : 7.5f)));
        f32 aXZ = 1.0f - std::exp(-xzRate * safeDt);
        f32 aY  = 1.0f - std::exp(-yRate  * safeDt);
        m_camAnchorSmooth.x += (targetAnchor.x - m_camAnchorSmooth.x) * aXZ;
        m_camAnchorSmooth.z += (targetAnchor.z - m_camAnchorSmooth.z) * aXZ;
        m_camAnchorSmooth.y += (targetAnchor.y - m_camAnchorSmooth.y) * aY;
    }

    // Dynamic speed-reactive + airborne + ADS/climb/vehicle spring-arm framing so every stunt reads head-to-toe!
    const bool isAdsCam = (m_cmdWeapon.weaponType != cybr::motion::WeaponType::None) &&
                          (m_cmdWeapon.stance == cybr::motion::WeaponStance::Ads) && !downState;
    const bool isClimbCam = (tel.parkourMode == "ladder" || tel.parkourMode == "mantle");
    f32 targetSprintZoom = (!firstPerson)
        ? (downState
            ? (m_carActive ? 0.85f : 0.0f)
            : (isAdsCam
                ? -0.68f
                : (std::clamp((tel.speed - 1.55f) * 0.24f, 0.0f, 0.68f) +
                   (isAirborne ? 0.38f : 0.0f) +
                   (isClimbCam ? 0.55f : 0.0f) +
                   (m_carActive ? 0.85f : 0.0f))))
        : 0.0f;
    m_sprintZoomSmooth += (targetSprintZoom - m_sprintZoomSmooth) * (1.0f - std::exp(-5.5f * safeDt));

    if (firstPerson) {
        glm::vec3 eyePos = m_camAnchorSmooth + glm::vec3(0.0f, 0.10f, 0.0f) + camFlatFwd * 0.14f;
        camera.position = eyePos;
        camera.orbitTarget = eyePos + camLookDir * 6.0f;
        camera.focusDistance = 6.0f;
    } else {
        glm::vec3 headAnchor = m_camAnchorSmooth;
        // AAA Overhead Beam / Low-Doorway Camera Duck:
        // Dense 11-point sweep (0.40m spacing < 0.46m beam thickness) ahead, above, and all along
        // the camera spring-arm so low beams/lintels ALWAYS trigger a smooth glide underneath with
        // ZERO black frames or beam clipping!
        f32 minCeilRel = 2.60f;
        const f32 probeBaseY = position.y + 1.05f;
        for (int pi = 0; pi < 11; ++pi) {
            const f32 sOff = 0.80f - static_cast<f32>(pi) * 0.40f; // +0.80m .. -3.20m along camFlatFwd
            const glm::vec3 pp(position.x + camFlatFwd.x * sOff, probeBaseY, position.z + camFlatFwd.z * sOff);
            PhysicsRayHit ch = physics.raycast(scene, pp, glm::vec3(0.0f, 1.0f, 0.0f), 1.55f, true);
            if (ch.hit) {
                f32 ceilRel = (pp.y + ch.distance) - position.y;
                if (ceilRel > 1.18f && ceilRel < minCeilRel) {
                    minCeilRel = ceilRel;
                }
            }
        }
        const f32 ceilRate = (minCeilRel < m_overheadCeilSmooth) ? 22.0f : (isAirborne ? 14.0f : 8.5f);
        m_overheadCeilSmooth += (minCeilRel - m_overheadCeilSmooth) * (1.0f - std::exp(-ceilRate * safeDt));
        const f32 maxSafeCamY = position.y + std::max(0.84f, m_overheadCeilSmooth - 0.36f);
        if (headAnchor.y > maxSafeCamY) {
            headAnchor.y = maxSafeCamY;
        }

        f32 shoulderOff = downState ? 0.14f : (isAdsCam ? 0.42f : (lowSlideCam ? 0.22f : 0.32f));
        glm::vec3 shoulderPivot = headAnchor + camRight * shoulderOff;
        f32 desiredArm = springArmDist + m_sprintZoomSmooth;
        f32 camLiftY = lowSlideCam ? -0.32f : 0.14f;
        glm::vec3 idealCamPos = shoulderPivot - camLookDir * desiredArm + glm::vec3(0.0f, camLiftY, 0.0f);
        if (idealCamPos.y > maxSafeCamY) {
            idealCamPos.y = maxSafeCamY;
        }
        glm::vec3 toCam = idealCamPos - headAnchor;
        f32 idealLen = glm::length(toCam);
        f32 targetDist = idealLen;
        if (idealLen > 0.1f) {
            // 5-ray camera-frustum whisker sweep (center + left/right +/-0.32m + up/down +/-0.22m)
            // eliminates lateral pylon/wall near-plane clipping during banked slalom turns!
            const glm::vec3 camUp(0.0f, 1.0f, 0.0f);
            const glm::vec3 offsets[5] = {
                glm::vec3(0.0f),
                camRight * 0.32f,
                -camRight * 0.32f,
                camUp * 0.22f,
                -camUp * 0.18f,
            };
            for (const glm::vec3& off : offsets) {
                const glm::vec3 rayStart = headAnchor + off * 0.35f;
                const glm::vec3 rayEnd   = idealCamPos + off;
                const glm::vec3 dVec     = rayEnd - rayStart;
                const f32 dLen           = glm::length(dVec);
                if (dLen > 0.1f) {
                    PhysicsRayHit wallHit = physics.raycast(scene, rayStart, dVec / dLen, dLen, true);
                    if (wallHit.hit && wallHit.distance < dLen) {
                        const f32 frac = std::clamp((wallHit.distance - 0.34f) / dLen, 0.0f, 1.0f);
                        targetDist = std::min(targetDist, std::max(1.15f, idealLen * frac));
                    }
                }
            }
        }
        // Pull-in is instant so fast camera swings never clip inside walls/pillars; pull-out eases smoothly
        if (targetDist < currArmDist) {
            currArmDist = targetDist;
        } else {
            currArmDist += (targetDist - currArmDist) * (1.0f - std::exp(-7.0f * safeDt));
        }
        glm::vec3 finalCamPos = headAnchor + (toCam / std::max(0.01f, idealLen)) * currArmDist;
        if (finalCamPos.y > maxSafeCamY) {
            finalCamPos.y = maxSafeCamY;
        }

        camera.position = finalCamPos;
        camera.orbitTarget = shoulderPivot + camLookDir * 3.5f;
        camera.focusDistance = std::max(0.8f, currArmDist + 0.5f);
    }

    glm::vec3 aimFwd = glm::normalize(camera.orbitTarget - camera.position);
    camera.yawDeg = glm::degrees(std::atan2(aimFwd.z, aimFwd.x));
    camera.pitchDeg = glm::degrees(std::asin(std::clamp(aimFwd.y, -0.99f, 0.99f)));
    camera.markMoved();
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
