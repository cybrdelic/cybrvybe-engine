#pragma once

#include "core/types.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <cybr_motion/session.hpp>

namespace aether {

using ActiveRagdollTelemetry = cybr::motion::Telemetry;

// Thin Aether Engine adapter over the standalone `cybr::motion::MotionSession` module.
// All IPC, 76-muscle MuJoCo worker orchestration, A-pose retargeting, 2-bone Foot-Lock IK,
// Head/Neck gaze look-at, and capsule impact math live in `cybr-motion`.
class ActiveRagdollBridge {
public:
    ActiveRagdollBridge() = default;
    ~ActiveRagdollBridge() = default;

    ActiveRagdollBridge(const ActiveRagdollBridge&) = delete;
    ActiveRagdollBridge& operator=(const ActiveRagdollBridge&) = delete;

    bool start(glm::vec3 spawnPosAether, f32 spawnYawRad);
    void shutdown();

    bool isRunning() const { return m_session.isRunning(); }

    void bindSkeleton(const SkeletonData& skeleton);
    void resetPose(glm::vec3 posAether, f32 yawRad);
    void queueImpulse(i32 bodyIdx, glm::vec3 forceAether, bool isKoHit, f32 durationSec = 0.16f);

    bool stepAndApplyPose(
        Scene& scene,
        u32 skeletonId,
        const PhysicsWorld& physics,
        f32 vTgt,
        f32 wzTgt,
        bool jumpPressed,
        f32 dt,
        glm::vec3& outPelvisPosAether,
        glm::vec3& outHeadPosAether,
        f32& outYawRad,
        bool& outFirstPose,
        const glm::vec3* optLookDirWorld = nullptr,
        f32 vyTgt = 0.0f,
        const cybr::motion::WeaponCommand* optWeaponCmd = nullptr);

    const ActiveRagdollTelemetry& telemetry() const { return m_session.telemetry(); }
    cybr::motion::MotionSession& session() { return m_session; }

private:
    void testAetherProjectiles(Scene& scene);

    cybr::motion::MotionSession m_session;
    cybr::motion::RetargetedPose m_poseScratch;
};

} // namespace aether
