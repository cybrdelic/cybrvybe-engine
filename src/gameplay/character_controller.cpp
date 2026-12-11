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
    active = true;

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
            // Combat / First-Person Strafe-Lock: character tracks camera heading, W/S = fwd/backpedal, A/D = true lateral strafe!
            f32 yawErr = wrapAnglePi(camYawRad - charYawRad);
            wzTgt = std::clamp(yawErr * 3.0f, -maxWz, maxWz);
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

    glm::vec3 pelvPos = position + glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 headPos = headWorldPos;
    f32 yawOut = charYawRad;
    bool ok = headlessPhysics
        ? m_ragdoll->stepHeadless(
              scene, physics,
              vTgt, wzTgt, jmp, safeDt,
              pelvPos, headPos, yawOut,
              lookPtr, vyTgt, useZeroRootPolicy, nullptr, sld, 1.051f, crh, spr, enableParkour)
        : m_ragdoll->stepAndApplyPose(
              scene, skeletonId, physics,
              vTgt, wzTgt, jmp, safeDt,
              pelvPos, headPos, yawOut, m_firstPose,
              lookPtr, vyTgt, useZeroRootPolicy, nullptr, sld, crh, spr, enableParkour);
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

    if (updateCam) {
        updateCameraRig(scene, physics, camera, safeDt);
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

    // Dynamic speed-reactive + airborne spring-arm pullback so explosive downhill slides & Slide-Jump B-Hops frame head-to-toe!
    f32 targetSprintZoom = (!firstPerson && !downState)
        ? (std::clamp((tel.speed - 1.55f) * 0.24f, 0.0f, 0.68f) + (isAirborne ? 0.38f : 0.0f))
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

        f32 shoulderOff = downState ? 0.14f : (lowSlideCam ? 0.22f : 0.32f);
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
