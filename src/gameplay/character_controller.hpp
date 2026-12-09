#pragma once

#include "core/types.hpp"
#include "gameplay/camera.hpp"
#include "physics/active_ragdoll_bridge.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <memory>
#include <string>

namespace aether {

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
    bool jumpPressed = false;
    bool wavePressed = false;
    bool toggleFirstPerson = false;
    bool shovePressed = false;      // J: 620N lateral/oblique shove stagger
    bool knockdownPressed = false;  // K: 940N knockdown tackle -> 0% ragdoll -> floor get-up
    bool toggleRagdoll = false;     // T: toggle 76-muscle MuJoCo Active Ragdoll vs clip playback
    f32 lookDeltaYawDeg = 0.0f;
    f32 lookDeltaPitchDeg = 0.0f;
};

class PlayableCharacterController {
public:
    bool active = false;
    bool firstPerson = false;
    bool grounded = true;
    bool useActiveRagdoll = true;   // 76-muscle MuJoCo Full-Gravity Active Ragdoll enabled by default!
    u32 skeletonId = 0;

    glm::vec3 position{0.0f};
    glm::vec3 headWorldPos{0.0f, 1.55f, 0.0f};
    glm::vec3 velocity{0.0f};
    f32 charYawRad = -1.5707963f; // local +Z faces (sin(yaw), 0, cos(yaw))
    f32 camYawRad  = -1.5707963f; // direction camera looks in XZ
    f32 camPitchRad = -0.14f;     // slightly looking down over shoulder
    f32 springArmDist = 2.65f;
    f32 currArmDist = 2.65f;

    f32 capsuleRadius = 0.34f;
    f32 capsuleHeight = 1.72f;
    f32 walkSpeed = 1.48f;
    f32 sprintSpeed = 3.55f;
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
    void step(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera,
              const CharacterInput& input, f32 dt);
    // Called after physics.step() and before scene.stepAnimations() for exact DLSS-RR PrevTransform motion vectors
    void postPhysicsUpdate(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 dt);

    void triggerShove(f32 forceN = 620.0f);
    void triggerKnockdown(f32 forceN = 940.0f);
    void resetRagdollPose(Scene& scene);
    bool isRagdollRunning() const { return m_ragdoll && m_ragdoll->isRunning() && useActiveRagdoll; }
    ActiveRagdollTelemetry ragdollTelemetry() const {
        return m_ragdoll ? m_ragdoll->telemetry() : ActiveRagdollTelemetry{};
    }

    const char* stateLabel() const;

private:
    void updateCameraRig(Scene& scene, const PhysicsWorld& physics, PhysicalCamera& camera, f32 safeDt);

    f32 m_leanPitchRad = 0.0f;
    bool m_firstPose = true;
    glm::vec3 m_camAnchorSmooth{0.0f, 1.48f, 0.0f};
    bool m_camAnchorInit = false;

    // Stashed steering commands from controller.update() -> consumed in postPhysicsUpdate()
    f32 m_cmdVTgt = 0.0f;
    f32 m_cmdWzTgt = 0.0f;
    bool m_cmdJump = false;
    bool m_hasPendingStep = false;
    std::unique_ptr<ActiveRagdollBridge> m_ragdoll;
    mutable std::string m_stateLabelCache;
};

} // namespace aether
