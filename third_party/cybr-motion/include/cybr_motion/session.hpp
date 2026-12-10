#pragma once

#include "cybr_motion/ipc_client.hpp"
#include "cybr_motion/native_backend.hpp"
#include "cybr_motion/retargeter.hpp"
#include "cybr_motion/types.hpp"

#include <string>
#include <vector>

namespace cybr::motion {

// High-level turnkey Active Ragdoll character session combining:
//   - `NativeMotionBackend` (default: zero-Python in-process C++20 MuJoCo 3.3.7 + 76-muscle Neural MLP)
//   - `MotionWorkerClient`  (optional fallback: Win32 shared-memory Python worker)
//   - `HumanoidRetargeter`  (A-pose calibration, FK sole grounding, 2-bone Foot-Lock IK, Head Look-At)
//   - Engine-agnostic sphere projectile hit/impulse solver
class MotionSession {
public:
    bool start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg = {});
    void shutdown();

    bool        isRunning() const;
    BackendMode activeBackend() const { return m_activeBackend; }
    uint32_t    workerPid() const;
    const std::string& lastError() const;
    double      lastStepMs() const;
    double      lastExtFzN() const;
    int         mujocoVersion() const;

    void bindSkeleton(const std::string& skeletonName, const std::vector<SkeletonJointDesc>& joints);
    bool isSkeletonBound() const { return m_retargeter.isBound(); }
    int  mappedBodyCount() const { return m_retargeter.mappedBodyCount(); }
    float hipsLegScale() const { return m_retargeter.hipsLegScale(); }

    void resetPose(const glm::vec3& posYUp, float yawRad);
    void queueImpulse(int32_t bodyIdx, const glm::vec3& forceYUp, bool isKoHit, float durationSec = 0.16f);

    // Test a dynamic projectile sphere against the character's key body capsules; if hit, queues the
    // physical impulse directly into the active backend and returns bounce velocity + separated position.
    ProjectileImpact testProjectileImpact(const ProjectileSphere& sphere);

    // Step simulation using a host static-raycast callback and write retargeted joint poses into `outPose`.
    bool update(
        float dt,
        const MotionCommand& cmd,
        const StaticRaycastFn& raycast,
        RetargetedPose& outPose);

    // Overload when host supplies a pre-sampled `TerrainSample` directly.
    bool updateWithTerrain(
        float dt,
        const MotionCommand& cmd,
        const TerrainSample& terrain,
        RetargetedPose& outPose);

    RetargetConfig& retargetConfig() { return m_retargetCfg; }
    const RetargetConfig& retargetConfig() const { return m_retargetCfg; }
    const Telemetry& telemetry() const;
    const BodyPoseSnapshot& latestBodyPose() const;

private:
    BackendMode         m_activeBackend = BackendMode::NativeCpp;
    NativeMotionBackend m_native;
    MotionWorkerClient  m_client;
    HumanoidRetargeter  m_retargeter;
    RetargetConfig      m_retargetCfg{};
    std::string         m_lastError;
};

} // namespace cybr::motion
