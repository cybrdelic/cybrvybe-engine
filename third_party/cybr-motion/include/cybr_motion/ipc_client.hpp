#pragma once

#include "cybr_motion/types.hpp"

#include <string>

namespace cybr::motion {

struct WorkerLaunchConfig {
    BackendMode  backendMode = BackendMode::Auto;
    std::wstring mujocoDllPath;     // Optional override for NativeCpp; auto-discovers `mujoco.dll` if empty
    std::wstring assetsDir;         // Optional override for `assets/` directory; auto-discovers if empty
    std::wstring pythonExePath;     // Optional override for PythonIpc; auto-discovers System Python 3.12 if empty
    std::wstring workerScriptPath;  // Optional override for PythonIpc; auto-discovers `cybr_motion/worker.py` if empty
    uint32_t     startupTimeoutMs = 25000;
    uint32_t     stepTimeoutMs    = 500;
};

// Self-contained Win32 shared-memory + auto-reset event + Job Object IPC client for `cybr_motion.worker`.
class MotionWorkerClient {
public:
    MotionWorkerClient() = default;
    ~MotionWorkerClient();

    MotionWorkerClient(const MotionWorkerClient&) = delete;
    MotionWorkerClient& operator=(const MotionWorkerClient&) = delete;

    bool start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg = {});
    void shutdown();

    bool isRunning() const { return m_running && m_shm != nullptr; }
    uint32_t workerPid() const { return m_workerPid; }
    const std::string& lastError() const { return m_lastError; }

    void resetPose(const glm::vec3& posYUp, float yawRad);
    void queueImpulse(int32_t bodyIdx, const glm::vec3& forceYUp, bool isKoHit, float durationSec = 0.16f);

    // Advance fixed-50Hz MuJoCo worker via dt accumulator and produce smooth slerped display-FPS snapshot.
    bool step(
        float dt,
        const MotionCommand& cmd,
        const TerrainSample& terrain,
        BodyPoseSnapshot& outInterpolatedPose);

    const BodyPoseSnapshot& latestPose() const { return m_currPose; }
    const Telemetry& telemetry() const { return m_telemetry; }

    // Helper: sample 6-point terrain & 6 radial chest wall rays using a host static-raycast callback
    TerrainSample queryWorldTerrain(const StaticRaycastFn& raycast) const;

private:
    bool stepWorkerOnce(const MotionCommand& cmd, const TerrainSample& terrain);

    bool              m_running    = false;
    uint32_t          m_workerPid  = 0;
    void*             m_shmHandle  = nullptr;
    void*             m_cmdEvent   = nullptr;
    void*             m_ackEvent   = nullptr;
    void*             m_jobHandle  = nullptr;
    void*             m_procHandle = nullptr;
    RagdollShmPacket* m_shm        = nullptr;

    uint32_t          m_cmdSeq     = 0;
    float             m_accumDt    = 0.0f;
    float             m_lastFloorY = 0.0f;

    BodyPoseSnapshot  m_prevPose{};
    BodyPoseSnapshot  m_currPose{};
    Telemetry         m_telemetry{};
    std::string       m_lastError;

    int32_t           m_pendingPushBody = static_cast<int32_t>(BodyId::Thorax);
    glm::vec3         m_pendingPushForce{0.0f};
    bool              m_pendingKoHit    = false;
    float             m_pendingPushTimer = 0.0f;
};

} // namespace cybr::motion
