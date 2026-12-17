#pragma once

#include "cybr_motion/ipc_client.hpp"
#include "cybr_motion/types.hpp"

#include <memory>
#include <string>

namespace cybr::motion {

// Zero-Python, in-process pure C++20 Active Ragdoll backend running MuJoCo 3.3.7 natively via dynamic
// `mujoco.dll` loading, pure C++20 76-muscle Neural MLP inference (`muscle_decoder.npz`), 120 Hz CMU
// BlendSpace (`commercial_blendspace.npz`), 500 Hz True Full-Gravity Jacobian VMC (`ext_Fz = 0 N`),
// 360-degree omnidirectional locomotion, turn-in-place pivot stepping, 6-point terrain/stair/curb
// perception, cortical bone tolerance monitoring, and KO ragdoll + floor get-up.
class NativeMotionBackend {
public:
    NativeMotionBackend();
    ~NativeMotionBackend();

    NativeMotionBackend(const NativeMotionBackend&) = delete;
    NativeMotionBackend& operator=(const NativeMotionBackend&) = delete;

    bool start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg = {});
    void shutdown();

    bool isRunning() const;
    const std::string& lastError() const;

    void resetPose(const glm::vec3& posYUp, float yawRad);
    void queueImpulse(int32_t bodyIdx, const glm::vec3& forceYUp, bool isKoHit, float durationSec = 0.16f);

    // Advance fixed-50Hz native MuJoCo simulation via dt accumulator and produce
    // smooth slerped display-FPS pose snapshot. When `raycast` is supplied, V7 PhysAnim performs
    // live 360-degree arbitrary-mesh spatial queries directly against engine geometry!
    bool step(
        float dt,
        const MotionCommand& cmd,
        const TerrainSample& terrain,
        BodyPoseSnapshot& outInterpolatedPose,
        const StaticRaycastFn* raycast = nullptr);

    const BodyPoseSnapshot& latestPose() const;
    const Telemetry& telemetry() const;
    TerrainSample queryWorldTerrain(const StaticRaycastFn& raycast) const;
    bool needsTerrainQuery(float dt, const MotionCommand& cmd, bool hasLiveRaycast) const;
    TerrainSample defaultTerrainSample() const;

    // Performance & physics verification telemetry
    double lastStepMs() const;
    double lastExtFzN() const;
    int    mujocoVersion() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace cybr::motion
