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
    firstPerson = false;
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
    m_cmdVTgt = 0.0f;
    m_cmdWzTgt = 0.0f;
    m_cmdJump = false;
    m_hasPendingStep = false;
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
    animState = CharacterAnimState::Idle;
    waveTimer = 0.0f;
    m_leanPitchRad = 0.0f;
    m_firstPose = true;
    m_camAnchorInit = false;
    m_cmdVTgt = 0.0f;
    m_cmdWzTgt = 0.0f;
    m_cmdJump = false;
    m_hasPendingStep = false;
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
            m_ragdoll->stepAndApplyPose(scene, skelId, dummyPhys, 0.0f, 0.0f, false, 0.001f, pelvPos, headPos, yawOut, m_firstPose);
            position = glm::vec3(pelvPos.x, startPos.y, pelvPos.z);
            headWorldPos = headPos;
            scene.stepAnimations(0.0f);
            return;
        }
        AETHER_WARN("Character", "Active Ragdoll worker unavailable — using clip animation fallback.");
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

void PlayableCharacterController::triggerShove(f32 forceN) {
    if (!isRagdollRunning()) return;
    // Lateral + slight oblique shove perpendicular to current character heading
    glm::vec3 fwd(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
    glm::vec3 side(-fwd.z, 0.0f, fwd.x);
    glm::vec3 fAether = glm::normalize(side * 0.92f - fwd * 0.35f) * forceN + glm::vec3(0.0f, 55.0f, 0.0f);
    m_ragdoll->queueImpulse(2 /* thorax */, fAether, false, 0.16f);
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
    if (!active || skeletonId >= scene.skeletons().size()) return;
    const f32 safeDt = std::clamp(dt, 1e-4f, 0.05f);

    if (input.toggleFirstPerson) {
        firstPerson = !firstPerson;
        scene.setCharacterVisible(skeletonId, !firstPerson);
    }

    if (input.toggleRagdoll) {
        useActiveRagdoll = !useActiveRagdoll;
        if (useActiveRagdoll) {
            if (!m_ragdoll) m_ragdoll = std::make_unique<ActiveRagdollBridge>();
            if (m_ragdoll->start(position, charYawRad)) {
                m_ragdoll->bindSkeleton(scene.skeletons()[skeletonId]);
                m_firstPose = true;
                AETHER_INFO("Character", "Switched to 76-Muscle MuJoCo Full-Gravity Active Ragdoll mode");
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

    // 2. Desired horizontal direction relative to camera look basis
    glm::vec3 moveDir = camFlatFwd * input.moveForward + camFlatRight * input.moveRight;
    f32 moveMag = glm::length(moveDir);
    bool wantsMove = (moveMag > 0.05f);
    if (wantsMove) {
        moveDir /= moveMag;
        moveMag = std::min(1.0f, moveMag);
        waveTimer = 0.0f;
    }

    // ---- MODE A: 76-MUSCLE FULL-GRAVITY MUJOCO ACTIVE RAGDOLL ----
    if (isRagdollRunning()) {
        if (input.shovePressed)     triggerShove(620.0f);
        if (input.knockdownPressed) triggerKnockdown(940.0f);

        f32 vTgt = 0.0f;
        f32 wzTgt = 0.0f;
        if (wantsMove) {
            f32 targetYaw = std::atan2(moveDir.x, moveDir.z);
            f32 yawErr = wrapAnglePi(targetYaw - charYawRad);
            wzTgt = std::clamp(yawErr * 3.4f, -2.5f, 2.5f);
            f32 maxSpd = input.sprint ? sprintSpeed : walkSpeed;
            // Naturally ease speed into sharp hairpin turns (real athletic cornering inertia!)
            f32 align = std::max(0.28f, std::cos(std::min(std::abs(yawErr), 1.35f)));
            vTgt = maxSpd * moveMag * align;
        } else if (firstPerson) {
            f32 yawErr = wrapAnglePi(camYawRad - charYawRad);
            wzTgt = std::clamp(yawErr * 3.2f, -2.2f, 2.2f);
        }

        m_cmdVTgt = vTgt;
        m_cmdWzTgt = wzTgt;
        if (input.jumpPressed) m_cmdJump = true;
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
    if (!active || !isRagdollRunning() || skeletonId >= scene.skeletons().size()) return;
    const f32 safeDt = std::clamp(dt, 1e-4f, 0.05f);

    // Even when exiting Play mode into Orbit/Drone camera, keep the 76-muscle humanoid breathing & physics-reactive!
    f32 vTgt = m_hasPendingStep ? m_cmdVTgt : 0.0f;
    f32 wzTgt = m_hasPendingStep ? m_cmdWzTgt : 0.0f;
    bool jmp = m_hasPendingStep && m_cmdJump;
    bool updateCam = m_hasPendingStep;
    m_cmdJump = false;
    m_hasPendingStep = false;

    glm::vec3 pelvPos = position + glm::vec3(0.0f, 0.95f, 0.0f);
    glm::vec3 headPos = headWorldPos;
    f32 yawOut = charYawRad;
    if (!m_ragdoll->stepAndApplyPose(scene, skeletonId, physics, vTgt, wzTgt, jmp, safeDt, pelvPos, headPos, yawOut, m_firstPose)) {
        useActiveRagdoll = false;
        scene.skeletons()[skeletonId].externalPoseMode = false;
        return;
    }

    const auto& tel = m_ragdoll->telemetry();
    glm::vec3 prevPos = position;
    position = glm::vec3(pelvPos.x, std::max(0.0f, pelvPos.y - 0.94f), pelvPos.z);
    // Keep ground floor reference cleanly synced even on lowered terrains like Jungle Ruins
    if (pelvPos.y < 0.0f) position.y = pelvPos.y - 0.94f;
    velocity = (position - prevPos) / safeDt;
    headWorldPos = headPos;
    charYawRad = yawOut;
    grounded = (tel.totalGrfN > 40.0f);

    if (tel.speed > 2.25f)      animState = CharacterAnimState::Sprint;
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

    // Smooth camera anchor tracks live ragdoll head height cleanly (follows knockdown down to floor & back up!)
    glm::vec3 targetAnchor = isRagdollRunning()
        ? glm::vec3(headWorldPos.x, std::max(position.y + 0.55f, headWorldPos.y - 0.10f), headWorldPos.z)
        : (position + glm::vec3(0.0f, 1.48f, 0.0f));
    if (!m_camAnchorInit) {
        m_camAnchorSmooth = targetAnchor;
        m_camAnchorInit = true;
    } else {
        m_camAnchorSmooth += (targetAnchor - m_camAnchorSmooth) * (1.0f - std::exp(-12.0f * safeDt));
    }

    if (firstPerson) {
        glm::vec3 eyePos = m_camAnchorSmooth + glm::vec3(0.0f, 0.10f, 0.0f) + camFlatFwd * 0.14f;
        camera.position = eyePos;
        camera.orbitTarget = eyePos + camLookDir * 6.0f;
        camera.focusDistance = 6.0f;
    } else {
        glm::vec3 headAnchor = m_camAnchorSmooth;
        glm::vec3 shoulderPivot = headAnchor + camRight * 0.34f;
        glm::vec3 idealCamPos = shoulderPivot - camLookDir * springArmDist + glm::vec3(0.0f, 0.14f, 0.0f);
        glm::vec3 toCam = idealCamPos - headAnchor;
        f32 idealLen = glm::length(toCam);
        f32 targetDist = idealLen;
        if (idealLen > 0.1f) {
            glm::vec3 armDir = toCam / idealLen;
            // 3-ray whisker fan (center + left/right near-plane offsets) prevents camera edge clipping into pillars
            const glm::vec3 offsets[3] = {
                glm::vec3(0.0f),
                camRight * 0.22f,
                -camRight * 0.22f
            };
            for (const glm::vec3& off : offsets) {
                PhysicsRayHit wallHit = physics.raycast(scene, headAnchor + off, armDir, idealLen, true);
                if (wallHit.hit && wallHit.distance < idealLen) {
                    targetDist = std::min(targetDist, std::max(0.55f, wallHit.distance - 0.28f));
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
