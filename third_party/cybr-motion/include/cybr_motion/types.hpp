#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>

namespace cybr::motion {

constexpr int kNumBodies = 19;
constexpr int kNumWalls  = 6;

enum class BackendMode : uint8_t {
    Auto      = 0, // Prefer zero-Python in-process C++20 MuJoCo backend; fallback to Python IPC if DLL unavailable
    NativeCpp = 1, // Strict pure C++20 native MuJoCo 3.3.7 backend (zero Python runtime)
    PythonIpc = 2, // Win32 shared-memory Python worker process (`cybr_motion.worker`)
};

enum class BodyId : int32_t {
    Pelvis    = 0,
    Lumbar    = 1,
    Thorax    = 2,
    Neck      = 3,
    Head      = 4,
    LUpperArm = 5,
    LForearm  = 6,
    LHand     = 7,
    RUpperArm = 8,
    RForearm  = 9,
    RHand     = 10,
    LThigh    = 11,
    LShin     = 12,
    LFoot     = 13,
    LToes     = 14,
    RThigh    = 15,
    RShin     = 16,
    RFoot     = 17,
    RToes     = 18,
};

// Exact 4-byte-aligned Win32 shared-memory packet mirrored verbatim in
// `python/cybr_motion/worker.py` (852 bytes).
#pragma pack(push, 4)
struct RagdollShmPacket {
    static constexpr uint32_t kMagic = 0xAE74E201u;

    static constexpr uint32_t kCmdReset    = 1u << 0;
    static constexpr uint32_t kCmdKoHit    = 1u << 1;
    static constexpr uint32_t kCmdAllowKo  = 1u << 2;
    static constexpr uint32_t kCmdJump     = 1u << 3;
    static constexpr uint32_t kCmdShutdown = 1u << 4;

    static constexpr uint32_t kStateIsKo      = 1u << 0;
    static constexpr uint32_t kStateIsGetup   = 1u << 1;
    static constexpr uint32_t kStateGetupDone = 1u << 2;
    static constexpr uint32_t kStateReady     = 1u << 3;

    // ---- Command (Host Engine -> CYBR Motion Worker) ----
    uint32_t magic;
    uint32_t cmd_seq;
    uint32_t cmd_flags;
    float    v_tgt;     // signed forward/backpedal speed (m/s, MuJoCo +X)
    float    vy_tgt;    // signed lateral strafe speed (m/s, MuJoCo +Y left)
    float    wz_tgt;
    float    reset_pos_mj[3];
    float    reset_yaw_mj;
    int32_t  push_body_idx;
    float    push_force_mj[3];
    float    terrain_z_mj[6];
    float    floor_normal_mj[3];
    int32_t  wall_count;
    float    wall_pos_mj[kNumWalls][3];
    float    wall_normal_mj[kNumWalls][3];

    // ---- State (CYBR Motion Worker -> Host Engine) ----
    uint32_t state_seq;
    uint32_t state_flags;
    float    sim_time;
    float    speed;
    float    balance_integrity;
    float    peak_stress;
    int32_t  fracture_count;
    int32_t  _pad0;
    float    body_xpos_mj[kNumBodies][3];
    float    body_xquat_mj[kNumBodies][4];
    float    l_foot_grf;
    float    r_foot_grf;
    float    brace_l;
    float    brace_r;
    char     phase_label[32];
};
#pragma pack(pop)

static_assert(sizeof(RagdollShmPacket) == 852, "RagdollShmPacket layout must match Python worker (852 bytes)");

// Exact axis conversion helpers:
//   MuJoCo (+X fwd, +Y left, +Z up) <-> Right-handed Y-up engine (+Z fwd, +X left, +Y up)
inline glm::vec3 mjToYUpPos(const float p[3]) {
    return glm::vec3(p[1], p[2], p[0]);
}

inline glm::vec3 yUpToMjPos(const glm::vec3& p) {
    return glm::vec3(p.z, p.x, p.y);
}

inline glm::quat mjToYUpQuat(const float q[4]) {
    return glm::normalize(glm::quat(q[0], q[2], q[3], q[1]));
}

inline glm::quat shortestArcQuat(const glm::vec3& from, const glm::vec3& to) {
    float lf = glm::length(from);
    float lt = glm::length(to);
    if (lf < 1e-5f || lt < 1e-5f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    glm::vec3 u = from / lf;
    glm::vec3 v = to / lt;
    float d = std::clamp(glm::dot(u, v), -1.0f, 1.0f);
    if (d > 0.99999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (d < -0.99999f) {
        glm::vec3 ortho = (std::abs(u.x) < 0.8f) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
        return glm::angleAxis(glm::pi<float>(), glm::normalize(glm::cross(u, ortho)));
    }
    glm::vec3 axis = glm::cross(u, v);
    float s = std::sqrt((1.0f + d) * 2.0f);
    float invS = 1.0f / s;
    return glm::normalize(glm::quat(s * 0.5f, axis.x * invS, axis.y * invS, axis.z * invS));
}

enum class WeaponStance : uint8_t {
    None     = 0,
    LowReady = 1,
    HipFire  = 2,
    Ads      = 3,
};

enum class WeaponType : uint8_t {
    None     = 0,
    Carbine  = 1, // CYBR-MK18 (3.10 kg, 750 RPM, two-handed)
    Shotgun  = 2, // CYBR-M4   (3.82 kg, 135 RPM, heavy recoil + pump action)
    Pistol   = 3, // CYBR-2011 (1.12 kg, 420 RPM, two-handed isosceles)
};

struct WeaponCommand {
    WeaponType   weaponType   = WeaponType::None;
    WeaponStance stance       = WeaponStance::None;
    float        aimPitchRad  = 0.0f;
    float        aimYawRelRad = 0.0f;
    bool         fire         = false;
    bool         reloadPulse  = false;
};

struct Telemetry {
    bool        connected         = false;
    bool        isKo              = false;
    bool        isGetup           = false;
    bool        getupDone         = false;
    float       simTime           = 0.0f;
    float       speed             = 0.0f;
    float       balanceIntegrity  = 1.0f;
    float       peakStress        = 0.0f;
    int32_t     fractureCount     = 0;
    float       leftFootGrfN      = 0.0f;
    float       rightFootGrfN     = 0.0f;
    float       totalGrfN         = 0.0f;
    float       braceL            = 0.0f;
    float       braceR            = 0.0f;
    float       muscleTorqueShare = 0.0f; // honest fraction of joint torque supplied by the 76 Hill muscles
    int32_t     weaponShotsFired  = 0;
    bool        weaponDropped     = false;
    bool        isSliding         = false;
    bool        isAirborne        = false;
    int32_t     bhopChain         = 0;
    std::string parkourMode;
    std::string phaseLabel        = "IDLE";
};

struct WallHit {
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 0.0f, 1.0f};
};

struct TerrainSample {
    float     groundY          = 0.0f; // directly beneath pelvis
    float     leftFootY        = 0.0f; // beneath left foot
    float     rightFootY       = 0.0f; // beneath right foot
    float     aheadNearY       = 0.0f; // +0.48 m ahead
    float     aheadFarY        = 0.0f; // +0.85 m ahead
    float     backY            = 0.0f; // -0.28 m behind
    float     ceilingClearance = 2.5f; // overhead clearance above groundY ahead (m)
    glm::vec3 floorNormal{0.0f, 1.0f, 0.0f};
    int32_t   wallCount        = 0;
    std::array<WallHit, kNumWalls> walls{};
};

struct RayHit {
    bool      hit      = false;
    float     distance = 0.0f;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
};

// Host engine supplies a single static-world raycast callback (decoupled from any physics engine!)
using StaticRaycastFn = std::function<RayHit(const glm::vec3& origin, const glm::vec3& dir, float maxDist)>;

struct MotionCommand {
    float         forwardSpeedMps = 0.0f;  // signed: positive = forward walk/sprint, negative = backpedal
    float         lateralSpeedMps = 0.0f;  // signed: positive = strafe left (+X in Y-up / +Y in MuJoCo)
    float         yawRateRadSec   = 0.0f;
    bool          sprint          = false; // explicit sprint intent (triggers V7 bounding 2-tread stair running!)
    bool          jumpPressed     = false;
    bool          slidePressed    = false;
    bool          crouchHeld      = false; // hold Left Ctrl / C for continuous downhill slope power-slide & land-into-slide
    bool          allowKo           = true;
    bool          enableParkour     = true;  // autonomous raycast hurdle / speed vault / ledge mantle / gap leap
    bool          useZeroRootPolicy = false; // Phase 2: strict CC0 1.0 neural RL locomotion (0.0 N / 0.0 Nm pelvis forces!)
    // Optional subtle head/neck gaze tracking (in Y-up world space)
    bool          enableLookAt    = false;
    glm::vec3     lookDirWorld{0.0f, 0.0f, 1.0f};
    float         lookAtWeight    = 0.65f;
    // Optional tactical weapons handling (NativeCpp C++20 runtime)
    WeaponCommand weapon{};
};

struct BodyPoseSnapshot {
    std::array<glm::vec3, kNumBodies> pos{};
    std::array<glm::quat, kNumBodies> rot{};
    float floorY       = 0.0f;
    float leftGroundY  = 0.0f;
    float rightGroundY = 0.0f;
    bool  valid        = false;
};

struct SkeletonJointDesc {
    std::string name;
    int32_t     parentIndex = -1;
    glm::vec3   bindTranslation{0.0f};
    glm::quat   bindRotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3   bindScale{1.0f};
};

struct JointPose {
    glm::vec3 localTranslation{0.0f};
    glm::quat localRotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 localScale{1.0f};
};

struct RetargetConfig {
    bool  enableFootLockIK   = true;
    bool  enableFloorClamp   = true;
    bool  enableHeadLookAt   = true;
    float clavicleFollow     = 0.22f;
    float maxHeadYawRad      = glm::radians(38.0f);
    float maxHeadPitchRad    = glm::radians(22.0f);
};

struct RetargetedPose {
    glm::vec3 rootOriginWorld{0.0f};
    glm::vec3 pelvisWorld{0.0f, 0.95f, 0.0f};
    glm::vec3 headWorld{0.0f, 1.58f, 0.0f};
    float     pelvisYawRad = 0.0f;
    std::vector<JointPose> joints;
};

struct ProjectileSphere {
    glm::vec3 position{0.0f};
    glm::vec3 velocity{0.0f};
    float     radius = 0.21f;
    float     massKg = 2.0f;
};

struct ProjectileImpact {
    bool      hit          = false;
    int32_t   bodyIdx      = -1;
    float     impulseN     = 0.0f;
    bool      triggersKo   = false;
    glm::vec3 forceWorld{0.0f};
    glm::vec3 bounceVelocity{0.0f};
    glm::vec3 separatedPosition{0.0f};
};

} // namespace cybr::motion
