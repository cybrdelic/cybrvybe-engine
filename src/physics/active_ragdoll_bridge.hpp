#pragma once

#include "core/types.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace aether {

// Exact 4-byte-aligned Win32 shared-memory packet mirrored verbatim in
// `mujoco-anatomy-parkour/scripts/aether_ragdoll_worker.py` (848 bytes).
#pragma pack(push, 4)
struct AetherRagdollShm {
    static constexpr u32 kMagic = 0xAE74E201u;
    static constexpr int kNumBodies = 19;
    static constexpr int kNumWalls = 6;

    static constexpr u32 kCmdReset    = 1u << 0;
    static constexpr u32 kCmdKoHit    = 1u << 1;
    static constexpr u32 kCmdAllowKo  = 1u << 2;
    static constexpr u32 kCmdJump     = 1u << 3;
    static constexpr u32 kCmdShutdown = 1u << 4;

    static constexpr u32 kStateIsKo      = 1u << 0;
    static constexpr u32 kStateIsGetup   = 1u << 1;
    static constexpr u32 kStateGetupDone = 1u << 2;
    static constexpr u32 kStateReady     = 1u << 3;

    // ---- Command (Aether -> MuJoCo) ----
    u32 magic;
    u32 cmd_seq;
    u32 cmd_flags;
    f32 v_tgt;
    f32 wz_tgt;
    f32 reset_pos_mj[3];
    f32 reset_yaw_mj;
    i32 push_body_idx;
    f32 push_force_mj[3];
    f32 terrain_z_mj[6];
    f32 floor_normal_mj[3];
    i32 wall_count;
    f32 wall_pos_mj[kNumWalls][3];
    f32 wall_normal_mj[kNumWalls][3];

    // ---- State (MuJoCo -> Aether) ----
    u32 state_seq;
    u32 state_flags;
    f32 sim_time;
    f32 speed;
    f32 balance_integrity;
    f32 peak_stress;
    i32 fracture_count;
    i32 _pad0;
    f32 body_xpos_mj[kNumBodies][3];
    f32 body_xquat_mj[kNumBodies][4];
    f32 l_foot_grf;
    f32 r_foot_grf;
    f32 brace_l;
    f32 brace_r;
    char phase_label[32];
};
#pragma pack(pop)

static_assert(sizeof(AetherRagdollShm) == 848, "AetherRagdollShm layout must match Python ctypes worker (848 bytes)");

struct ActiveRagdollTelemetry {
    bool connected = false;
    bool isKo = false;
    bool isGetup = false;
    f32 speed = 0.0f;
    f32 balanceIntegrity = 1.0f;
    f32 peakStress = 0.0f;
    i32 fractureCount = 0;
    f32 totalGrfN = 0.0f;
    f32 braceL = 0.0f;
    f32 braceR = 0.0f;
    std::string phaseLabel = "IDLE";
};

class ActiveRagdollBridge {
public:
    ActiveRagdollBridge() = default;
    ~ActiveRagdollBridge();

    ActiveRagdollBridge(const ActiveRagdollBridge&) = delete;
    ActiveRagdollBridge& operator=(const ActiveRagdollBridge&) = delete;

    // Spawn Python 3.12 MuJoCo 76-muscle worker + Win32 shared memory & Job Object
    bool start(glm::vec3 spawnPosAether, f32 spawnYawRad);
    void shutdown();

    bool isRunning() const { return m_running && m_shm != nullptr; }

    // Inspect target skeleton (Vitruvian glTF or Sentinel) and compute exact per-bone rest calibrations
    void bindSkeleton(const SkeletonData& skeleton);

    // Teleport / reset MuJoCo humanoid cleanly to a new Aether world position & yaw
    void resetPose(glm::vec3 posAether, f32 yawRad);

    // Queue a one-shot external shove or knockdown impulse (in Aether world frame)
    void queueImpulse(i32 bodyIdx, glm::vec3 forceAether, bool isKoHit, f32 durationSec = 0.16f);

    // Advance fixed-50Hz MuJoCo worker, test Aether projectile hits, slerp to display FPS,
    // and apply world-delta retargeted bone pose onto the character's SkeletonData.
    // Returns false if worker is unavailable (caller can fall back to clip playback).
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
        bool& outFirstPose);

    const ActiveRagdollTelemetry& telemetry() const { return m_telemetry; }

    // Exact axis conversion helpers: MuJoCo (+X fwd, +Y left, +Z up) <-> Aether (+Z fwd, +X left, +Y up)
    static glm::vec3 mjToAetherPos(const f32 p[3]) { return glm::vec3(p[1], p[2], p[0]); }
    static glm::vec3 aetherToMjPos(const glm::vec3& p) { return glm::vec3(p.z, p.x, p.y); }
    static glm::quat mjToAetherQuat(const f32 q[4]) { return glm::normalize(glm::quat(q[0], q[2], q[3], q[1])); }

private:
    struct PoseSnapshot {
        std::array<glm::vec3, AetherRagdollShm::kNumBodies> pos{};
        std::array<glm::quat, AetherRagdollShm::kNumBodies> rot{};
        f32 floorY = 0.0f;
        bool valid = false;
    };

    bool stepWorkerOnce(Scene& scene, const PhysicsWorld& physics, f32 vTgt, f32 wzTgt, bool jumpPressed);
    void applyInterpolatedPoseToSkeleton(
        Scene& scene,
        u32 skeletonId,
        f32 alpha,
        glm::vec3& outPelvisPosAether,
        glm::vec3& outHeadPosAether,
        f32& outYawRad,
        bool& outFirstPose);
    void detectProjectileHits(Scene& scene);

    bool m_running = false;
    void* m_shmHandle = nullptr;
    void* m_cmdEvent = nullptr;
    void* m_ackEvent = nullptr;
    void* m_jobHandle = nullptr;
    void* m_procHandle = nullptr;
    AetherRagdollShm* m_shm = nullptr;

    u32 m_cmdSeq = 0;
    f32 m_accumDt = 0.0f;
    f32 m_lastFloorY = 0.0f;
    PoseSnapshot m_prevPose{};
    PoseSnapshot m_currPose{};
    ActiveRagdollTelemetry m_telemetry{};

    // Pending external push / knockdown impulse timer
    i32 m_pendingPushBody = 2; // thorax
    glm::vec3 m_pendingPushForceAether{0.0f};
    bool m_pendingKoHit = false;
    f32 m_pendingPushTimer = 0.0f;

    // Retargeting calibration for bound skeleton
    bool m_skeletonBound = false;
    bool m_isMirroredSentinel = false;
    i32 m_hipsJointIdx = -1;
    i32 m_spine1JointIdx = -1;
    i32 m_lClavJointIdx = -1;
    i32 m_rClavJointIdx = -1;
    i32 m_lFootJointIdx = -1;
    i32 m_rFootJointIdx = -1;
    i32 m_lToeJointIdx = -1;
    i32 m_rToeJointIdx = -1;
    f32 m_hipsLegScale = 1.0f;
    f32 m_footSoleOffsetY = 0.095f;
    f32 m_groundLiftSmooth = 0.0f;
    std::vector<i32> m_jointToMjBody;       // jointIdx -> MuJoCo body [0..18] or -1
    std::vector<glm::quat> m_bindWorldRot;  // jointIdx -> bind-pose world rotation
    std::vector<glm::quat> m_calibRot;      // jointIdx -> constant A-pose -> MuJoCo neutral alignment
    std::vector<u32> m_topoOrder;           // parent-before-child evaluation order
};

} // namespace aether
