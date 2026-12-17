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
    // Optional auto-measured shoulder-pocket -> grip/foregrip ADS distances (m, 0 = built-in defaults)
    float        adsRightDistM = 0.0f;
    float        adsLeftDistM  = 0.0f;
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
    bool door = false;
    float penetration=0;
};

using RayQuery = std::function<RayHit(const glm::vec3&,const glm::vec3&,float)>;
struct StaticRaycastFn : RayQuery {
    using RayQuery::RayQuery;
    using RayQuery::operator=;
    std::function<RayHit(glm::vec3,glm::vec3,float,float)> capsule;
};

enum class CoverMode : uint8_t {
    None          = 0,
    LowHide       = 1, // Concealed behind low cover barrier (headY ~ 1.02m, weapon tucked high-ready)
    LowPeekFire   = 2, // Popping up cleanly over low cover barrier to ADS & fire
    HighPeekRight = 3, // Leaning right out around high cover pillar to ADS & fire
};

enum class TacticalAction : uint8_t {
    None             = 0,
    DrawCarbine      = 1, // Reach over right shoulder -> unsling MK18 off back into hands
    HolsterCarbine   = 2, // Sweep MK18 over right shoulder onto back sling
    ReloadWeapon     = 3, // Tilt rifle, pull PMAG out with left hand, insert fresh mag, slap bolt catch
    DrawPistol       = 4, // Draw 2011 pistol from right hip holster -> 2-hand Isosceles ADS
    HolsterPistol    = 5, // Return 2011 pistol to right hip holster
    LootPickup       = 6, // Athletic kneel/squat + 6-DOF palm reach down to pick up item
    InspectItem      = 7, // Bring weapon/item to chest-eye level, rotate & inspect left/right with head tracking
    CombatDodgeRoll  = 8, // Tactical combat dodge roll straight from locomotion
    MeleeStrike      = 9, // Explosive tactical front kick / melee strike
    TerminalInteract = 10,// Reach out with right 6-DOF palm IK to tap cyber security console
    EnterCar         = 11,// Reach to car door handle -> clear door arc -> duck under roofline -> sit on driver seat -> hands on wheel
    SeatedDrive      = 12,// Seated in driver bucket seat, hands 10-and-2 on steering wheel with live steering & road scan
    ExitCar          = 13,// Open door -> swing legs out -> duck under roofline -> stand up -> push door shut
    // Next-Gen Emotes, Acrobatics, Parkour Traversal & Martial Arts Combat
    EmoteWave        = 14,// Expressive friendly wave with wrist flourish & head tilt
    EmoteSalute      = 15,// Crisp tactical military knife-hand salute (zero head/hair clip)
    EmoteDanceGroove = 16,// Full-body rhythmic dance groove with hip sway & stepping footwork
    EmoteTauntBringIt= 17,// Athletic martial-arts beckoning taunt
    EmoteVictoryCheer= 18,// Explosive double fist-pump & celebratory jump cheer
    AcroBackFlip     = 19,// True quaternion 360-deg standing tucked Back-Flip + soft landing
    AcroFrontFlip    = 20,// True quaternion 360-deg aerial Front-Flip + landing squat
    AcroSideCartwheel= 21,// True quaternion 360-deg hands-free Aerial Side-Cartwheel
    WallRunLeft      = 22,// Banked 30-deg full-stride Wall-Run along vertical wall on Left + kick-off
    WallRunRight     = 23,// Banked 30-deg full-stride Wall-Run along vertical wall on Right + kick-off
    LedgeHangMantle  = 24,// 2-Stage Jump-Grab -> Ledge Hang & Lateral Shimmy -> Muscle Pull-Up -> Leg Swing-Over Top-Out
    RopeSwing        = 25,// Real pendulum Rope Swing (both hands stacked on cable -> pump -> release flip!)
    ZiplineRide      = 26,// Overhead Zipline Trolley Ride (2-hand bar grip -> sloped glide -> roll-out!)
    DiveShoot        = 27,// Max Payne / John Woo airborne sideways Dive-Shoot + recovery shoulder roll
    MeleeBoxingCombo = 28,// Explosive 3-hit Jab -> Cross -> Hook boxing combination
    RestSeat = 30,
    CarryObject = 31,
    MeleeSpinKick    = 29,// Full 360-deg Spinning Tornado / Roundhouse Kick
};

struct MotionCommand {
    float          forwardSpeedMps   = 0.0f;  // signed: positive = forward walk/sprint, negative = backpedal
    float          lateralSpeedMps   = 0.0f;  // signed: positive = strafe left (+X in Y-up / +Y in MuJoCo)
    float          yawRateRadSec     = 0.0f;
    bool           sprint            = false; // explicit sprint intent (triggers V7 bounding 2-tread stair running!)
    bool           jumpPressed       = false;
    bool           slidePressed      = false;
    bool           crouchHeld        = false; // hold Left Ctrl / C for tactical crouch-walk (low speed) or downhill slope power-slide (sprint)
    bool           allowKo           = true;
    bool           enableParkour     = true;  // autonomous raycast hurdle / speed vault / ledge mantle / gap leap
    bool           useZeroRootPolicy = false; // Phase 2: strict CC0 1.0 neural RL locomotion (0.0 N / 0.0 Nm pelvis forces!)
    // Optional subtle head/neck gaze tracking (in Y-up world space)
    bool           enableLookAt      = false;
    glm::vec3      lookDirWorld{0.0f, 0.0f, 1.0f};
    float          lookAtWeight      = 0.65f;
    // Optional tactical weapons handling (NativeCpp C++20 runtime)
    WeaponCommand  weapon{};
    // Optional open-world / tactical shooter cover & scripted physical interaction states
    CoverMode      coverMode         = CoverMode::None;
    TacticalAction tacticalAction    = TacticalAction::None;
    float          actionPhase01     = 0.0f;  // Normalized [0..1] phase for synchronized door/loot/reload/enter-car animations
    bool           hasInteractTarget = false;
    glm::vec3      interactTargetW{0.0f};     // Y-up world-space target (console button, loot item, car door handle / seat)
    float          interactYawRad    = 0.0f;  // Target facing yaw (Y-up radians) for vehicle seating
    float          steerWheelRad     = 0.0f;  // Steering wheel angle while SeatedDrive
    // Optional auto-measured character/vehicle/cover geometry (0 = built-in fallback)
    float          charCapsuleR         = 0.0f; // Measured character horizontal clearance radius (m)
    float          charPelvisToCrownM   = 0.0f; // Measured standing Hips->HeadCrown height (m)
    float          coverCornerLeanLatM  = 0.0f; // Raycast-solved lateral corner lean clearance (m)
    float          carDoorHingeOffFwdM  = 0.0f; // Door hinge forward offset from driver seat (m)
    float          carDoorHingeOffLatM  = 0.0f; // Door hinge lateral offset from driver seat (m)
    float          carDoorLenM          = 0.0f; // Measured driver door span (m)
    float          carDoorMaxOpenRad    = 0.0f; // Max open swing angle (rad)
    float          carRoofRailRelY      = 0.0f; // Measured roof side-rail height above ground (m)
    float          carSteerOffFwdM      = 0.0f; // Steering wheel forward offset from driver seat (m)
    float          carSteerOffUpM       = 0.0f; // Steering wheel height above driver seat (m)
    float          carSteerRadiusM      = 0.0f; // Steering wheel rim radius (m)
};

struct BodyPoseSnapshot {
    std::array<glm::vec3, kNumBodies> pos{};
    std::array<glm::quat, kNumBodies> rot{};
    float     floorY       = 0.0f;
    float     leftGroundY  = 0.0f;
    float     rightGroundY = 0.0f;
    glm::vec3 leftGroundNormal{0.0f, 1.0f, 0.0f};
    glm::vec3 rightGroundNormal{0.0f, 1.0f, 0.0f};
    bool      valid        = false;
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
