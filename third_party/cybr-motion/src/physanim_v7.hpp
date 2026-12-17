#pragma once

#include "anim_layers.hpp"
#include "motion_internal.hpp"
#include "motion_matcher.hpp"

#include <array>
#include <filesystem>
#include <string>
#include <vector>

namespace cybr::motion::detail {

struct SkillClipV7 {
    bool valid = false;
    int  nFrames = 0;
    std::vector<float> q;     // [nFrames, 39]
    std::vector<float> qd;    // [nFrames, 39]
    std::vector<float> rz;    // [nFrames]
    std::vector<float> pitch; // [nFrames]
    std::vector<float> roll;  // [nFrames]

    void sample(double u, std::array<double, kNDof>& outQ, std::array<double, kNDof>& outQd,
                double& outRz, double& outPit, double& outRol) const {
        outQ.fill(0.0);
        outQd.fill(0.0);
        outRz = 0.90; outPit = 0.0; outRol = 0.0;
        if (!valid || nFrames <= 0) return;
        const double f  = clampd(u, 0.0, 1.0) * static_cast<double>(nFrames - 1);
        const int    i0 = std::min(nFrames - 1, static_cast<int>(f));
        const int    i1 = std::min(nFrames - 1, i0 + 1);
        const double wf = f - static_cast<double>(i0);
        const size_t b0 = static_cast<size_t>(i0) * kNDof;
        const size_t b1 = static_cast<size_t>(i1) * kNDof;
        for (int j = 0; j < kNDof; ++j) {
            outQ[j]  = (1.0 - wf) * q[b0 + j]  + wf * q[b1 + j];
            outQd[j] = (1.0 - wf) * qd[b0 + j] + wf * qd[b1 + j];
        }
        outRz  = (1.0 - wf) * rz[i0]    + wf * rz[i1];
        outPit = (1.0 - wf) * pitch[i0] + wf * pitch[i1];
        outRol = (1.0 - wf) * roll[i0]  + wf * roll[i1];
    }
};

// Pure C++20 1:1 port of the user-approved V7 CybrPhysAnimController:
// - 200 Hz (4x 5ms substeps per 50Hz tick) UE5 Kinematic-Root PhysAnim (`humanoid_torque_fluid.xml`)
// - Live 360-deg StaticRaycastFn spatial perception (with clean TerrainSample fallback)
// - Dual-Stage C1 Inertializers (Pre-IK Joint + 6-DOF Root + Post-IK Joint)
// - 2-Pass Active-Set Bound-Constrained 7-DOF Arm+Wrist 6-DOF Palm+Normal+Finger IK + Dynamic Arm Lock Gains
// - Bounding 2-Tread Stair Running, Gravity-Accelerated Downhill Slope Power-Slide,
//   Fortnite/Apex Slide-Jump + Bunny-Hop Chaining, Expressive Mid-Air Flail,
//   6-DOF 1-Hand Speed Vault, Mantle, Ladder, Reticle-Locked Tactical Weapons,
//   and True 0.0000 N / 0.0000 Nm Euphoria Active Ragdoll + 6-DOF Floor-Braced Hand-Push Get-Up!
class PhysAnimV7Controller {
public:
    static constexpr double kCapsuleR = 0.30;
    static constexpr double kStepMaxH = 0.24;
    static constexpr double kDt       = 0.02;

    PhysAnimV7Controller() = default;
    ~PhysAnimV7Controller() { shutdown(); }

    PhysAnimV7Controller(const PhysAnimV7Controller&) = delete;
    PhysAnimV7Controller& operator=(const PhysAnimV7Controller&) = delete;

    bool init(MujocoApi* mjApi, const NativeBlendSpace* blendSpace,
              const std::filesystem::path& assetsDir, std::string& errOut);
    void shutdown();
    bool isReady() const { return m_ready; }
    bool isRagdoll() const { return m_state == State::Ragdoll; }

    void reset(const glm::vec3& spawnPosYUp, float spawnYawRad, double initSpeed = 0.0);
    void syncFromExternalState(const mjtNum* extQpos46, const mjtNum* extQvel45, double floorZ);

    struct ExternalImpulse {
        int    bodyIdx   = 2;     // 0..18 index into kBodyNames
        double force[3]  = {0.0, 0.0, 0.0}; // MuJoCo world space (N)
        bool   isKoHit   = false;
    };

    bool stepTick(
        const MotionCommand& cmd,
        const TerrainSample& terrain,
        const StaticRaycastFn* raycast,
        const ExternalImpulse& extImp,
        BodyPoseSnapshot& outSnapshot,
        Telemetry& outTel,
        double& outExtFzN);

    const mjData* rawData() const { return m_d; }
    const mjModel* rawModel() const { return m_m; }

    // Direct 7-DOF Arm IK audit helper (for C++ unit test verification!)
    double measureLastPalmIkErrM() const { return m_lastPalmIkErrM; }
    double maxRagdollPelvisForceN() const { return m_maxRagdollPelvisN; }

private:
    enum class State : uint8_t {
        Loco = 0,
        Airborne,
        Duck,
        Vault,
        Slide,
        Mantle,
        Ladder,
        Roll,
        Ragdoll,
        Getup,
    };

    struct WorldHit {
        bool   hit    = false;
        bool door = false;
        double dist   = -1.0;
        double pt[3]  = {0.0, 0.0, 0.0};
        double nrm[3] = {0.0, 0.0, 1.0};
    };

    struct ScanResult {
        bool   found    = false;
        State  kind     = State::Loco;
        double hitPt[3] = {0.0, 0.0, 0.0};
        double exitPt[3]= {0.0, 0.0, 0.0};
        double nW[3]    = {1.0, 0.0, 0.0};
        double zBot     = 0.0;
        double zTop     = 0.0;
        double depth    = 0.0;
    };

    struct TripEvent {
        bool   triggered = false;
        double hObs      = 0.5;
    };

    // World query abstraction (live StaticRaycastFn or TerrainSample fallback)
    WorldHit rayWorld(const double orig[3], const double dir[3], double maxDist = 12.0) const;
    double   rayGround(double x, double y, double zFrom) const;
    void     rayGroundNormal(double x, double y, double zFrom, double& outZ, double outNrm[3]) const;
    void     probeObstacleSpan(const WorldHit& wh, const double rayDir[3], double rootZ,
                               double& outZBot, double& outZTop, double& outDepth, double outExit[3]) const;
    bool     isBlockingHit(const WorldHit& wh, const double rayDir[3], double rootZ, double capH,
                           double* outHObs = nullptr) const;
    TripEvent moveAndSlideXY(const double dispXY[2], double capH, bool allowTrip);
    ScanResult scanEnvironment(const double fwd[3]) const;

    // Physics / gain / mode helpers
    void setCoupledMode(bool coupled);
    void applyArmLockGains(double lTgt, double rTgt);
    void syncRagdollFloorAndWalls(const TerrainSample& terrain);
    void clearFootLocks();
    void enterRagdoll(const double carryVel[3], double tripPitchRate = 0.0);
    void enterRoll(const double startXY[2], double zg, const double wDir[2]);

    // BlendSpace helpers matching V7 Python exact signatures
    void sampleBlendCore(double speed, double phase, std::array<double, kNDof>& outQ,
                         std::array<double, kNDof>& outQd, double& outRz, double& outPit, double& outCad) const;
    void sampleBlendExtra(const DirClip& clip, double phase, double cadOverride,
                          std::array<double, kNDof>& outQ, std::array<double, kNDof>& outQd,
                          double& outRz, double& outPit, double& outCad) const;

    // IK Solvers (scratch m_dIk — never disturbs live physics!)
    void palmPos(const mjData* dat, int handBody, bool isLeft, double outP[3]) const;
    void solveArmsIkFast(
        const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
        const double* lTgt, const double* rTgt,
        const double* lElb, const double* rElb,
        const double* lNrm, const double* rNrm,
        const double* lFng, const double* rFng,
        int nIter, std::array<double, kNDof>& qOut);
    void solveLegsIkFast(
        const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
        const double* lTgt, const double* rTgt,
        int nIter, std::array<double, kNDof>& qOut);
    void groundFeetAndFootLockIk(
        const double pelPos[3], const double pelQuat[4],
        const std::array<double, kNDof>& qIn, const std::array<double, kNDof>& qdIn,
        bool doStairIk, const double fwdXY[2], double spdAct,
        double pelOut[3], std::array<double, kNDof>& qOut);
    void solveStrafeStepIk(
        const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
        const double latXY[2], double vLatAct, double cadEff, double zg,
        std::array<double, kNDof>& qOut);
    void snapTreadCenter(const double pXY[2], const double fwdXY[2], double zFrom,
                         double outXY[2], double& outZ) const;
    void solveStairStepIk(
        const double pelCand[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
        const double fwdXY[2], const double latXY[2], bool onStDn, bool running,
        double pelOut[3], std::array<double, kNDof>& qOut);
    void solveWalkStancePinIk(
        const double pelPos[3], const double pelQuat[4], const std::array<double, kNDof>& qIn,
        std::array<double, kNDof>& qOut);

    // Dual-Stage C1 Inertializers (Pre-IK Joint, 6-DOF Root, Post-IK Joint)
    void inertialize(const std::string& tag, const std::array<double, kNDof>& qRaw,
                     const std::array<double, kNDof>& qdRaw, double tau,
                     std::array<double, kNDof>& qOut, std::array<double, kNDof>& qdOut);
    void inertializeRoot(const std::string& tag, const double posRaw[3], const double velRaw[3],
                         const double quatRaw[4], double tau,
                         double posOut[3], double velOut[3], double quatOut[4]);
    void inertializePost(const std::string& tag, const std::array<double, kNDof>& qPost,
                         const std::array<double, kNDof>& qdPost, double tau,
                         std::array<double, kNDof>& qOut, std::array<double, kNDof>& qdOut);

    // Pointers to shared runtime objects (not owned)
    MujocoApi*              m_mj    = nullptr;
    const NativeBlendSpace* m_blend = nullptr;

    // Active tick world query context (bound during stepTick)
    const StaticRaycastFn*  m_curRaycast = nullptr;
    TerrainSample           m_curTerrain{};

    // Owned MuJoCo fluid torque model & scratch buffers
    mjModel* m_m   = nullptr;
    mjData*  m_d   = nullptr;
    mjData*  m_dIk = nullptr;
    bool     m_ready = false;

    SkillClipV7 m_duckClip{};
    SkillClipV7 m_slideClip{};

    // Real C++20 Motion Matching engine (100STYLE CC-BY-4.0 + CMU + Novacheck 50Hz DB)
    MotionMatcher m_mm;
    bool          m_useMotionMatching = true;
    bool          m_mmActivePrev      = false;
    bool          m_hasPrevFootWorld  = false;
    double        m_prevLfWorld[3]    = {0.0, 0.0, 0.0};
    double        m_prevRfWorld[3]    = {0.0, 0.0, 0.0};
    uint8_t       m_mmFootContact     = 3;
    uint8_t       m_mmFlags           = 0;

    // Cached IDs & original model parameters
    std::array<int, kNumBodies> m_bodyIds19{};
    std::array<int, kNDof>      m_jids{};
    std::array<double, kNDof>   m_jmin{};
    std::array<double, kNDof>   m_jmax{};
    std::array<double, kNDof>   m_kpOrig{};
    std::array<double, kNDof>   m_kbOrig{};
    std::array<double, kNDof>   m_kpPhysanim{};
    std::array<double, kNDof>   m_kbPhysanim{};
    std::array<double, kNDof>   m_kvCoupled{};
    std::array<double, kNDof>   m_vl{};
    std::array<double, 14>      m_legKpMul{};
    std::array<double, 14>      m_legKvMul{};
    std::array<double, 7>       m_armKpMulFull{5.5, 5.5, 5.0, 5.5, 3.5, 3.5, 3.5};
    std::array<double, 7>       m_armKvMulFull{2.8, 2.8, 2.6, 2.8, 2.2, 2.2, 2.2};

    std::vector<double> m_origArmature;
    std::vector<double> m_origDamping;
    std::vector<double> m_origForceRange; // [2 * nu]
    std::vector<int>    m_origContype;
    std::vector<int>    m_origConaffinity;
    std::vector<double> m_origFriction;   // [3 * ngeom]
    std::vector<double> m_gComp;          // [nv]
    std::vector<double> m_jacp;           // [3 * nv]
    std::vector<double> m_jacr;           // [3 * nv]

    int m_pelB = 1, m_thoB = 3, m_lhb = 8, m_rhb = 11, m_lfa = 7, m_rfa = 10;
    int m_lfb = 14, m_rfb = 18, m_lsh = 13, m_rsh = 17;
    int m_floorMid = -1;
    std::array<int, 4> m_wallMids{-1, -1, -1, -1};
    int m_floorGid = -1;

    std::vector<int> m_footGids;
    std::vector<int> m_lFootGids;
    std::vector<int> m_rFootGids;
    std::vector<int> m_legGids;
    std::vector<int> m_torsoGids;
    double m_totalMass = 76.45;
    int    m_rootCoupled = -1; // -1 unset, 0 false, 1 true

    // Controller state
    State  m_state = State::Loco;
    double m_simTime = 0.0;
    double m_safeFoot[3]{};
    double m_rootPos[3] = {0.0, 0.0, 0.0};
    double m_rootVel[3] = {0.0, 0.0, 0.0};
    double m_rootYaw    = 0.0;
    double m_phase      = 0.0;
    double m_coupling   = 1.0;

    // Shove, landing, airborne flail, slide-jump & B-hop state
    double m_shoveLatVel   = 0.0;
    double m_shoveStumbleT = 0.0;
    double m_landAbsorbT   = 0.0;
    double m_landDur       = 0.26;
    double m_landDropH     = 0.0;
    double m_fallStartZ    = 0.0;
    double m_airT          = 0.0;
    double m_airTakeoffSide = 1.0;
    bool   m_airWasDrop    = false;
    bool   m_isSlideJump   = false;
    int    m_bhopChain     = 0;
    double m_bhopWindowT   = 0.0;
    double m_jumpBufT      = 0.0;
    double m_bhopBounceT   = 0.0;

    // Action warp state
    int    m_actT      = 0;
    int    m_actDur    = 1;
    int    m_parkourCd = 0;
    int    m_ragdollT  = 0;
    double m_ragdollFloorZ = 0.0;
    bool   m_getupDone = false;

    struct WarpData {
        bool   freeSlide   = false;
        bool   leadL       = true;
        double p0[2]       = {0.0, 0.0};
        double p1[2]       = {0.0, 0.0};
        double pBoxTop[2]  = {0.0, 0.0};
        double pLip[2]     = {0.0, 0.0};
        double pWall[2]    = {0.0, 0.0};
        double pBack[2]    = {0.0, 0.0};
        double wDir[2]     = {1.0, 0.0};
        double zBot        = 1.24;
        double zTop        = 0.58;
        double zLip        = 1.60;
        double z0          = 0.0;
        double zg          = 0.0;
        double hObs        = 0.58;
        double vSlide      = 3.85;
        double distRoll    = 2.05;
        // Getup specific
        double gx          = 0.0;
        double gy          = 0.0;
        double yaw0        = 0.0;
        double getupP0[3]  = {0.0, 0.0, 0.35};
        double getupQ0[4]  = {1.0, 0.0, 0.0, 0.0};
    } m_warp;

    // Weapon state (Carbine / Shotgun / Pistol)
    double m_adsBlend      = 0.0;
    double m_recoilPitch   = 0.0;
    // Start-anchored traversal origin (zero 1-frame root teleports on traversal start!)
    TacticalAction m_prevTactAction = TacticalAction::None;
    double m_tactStartPel[3]        = {0.0, 0.0, 0.90};
    double m_tactStartYaw           = 0.0;
    double m_fireCooldown  = 0.0;
    int    m_shotsFired    = 0;
    bool   m_weaponDropped = false;

    // Arm lock stiffness smoothing
    double m_armLockL = 0.0;
    double m_armLockR = 0.0;

    // Dual-Stage C1 Inertializer state
    std::string m_prevPoseTag = "loco";
    double m_inertTau = 0.095;
    std::array<double, kNDof> m_qIn{};
    std::array<double, kNDof> m_qdIn{};
    std::array<double, kNDof> m_inertDq{};
    std::array<double, kNDof> m_inertDv{};

    std::string m_rootInertTag = "loco";
    double m_rootInertTau = 0.115;
    double m_rootPOut[3]  = {0.0, 0.0, 0.92};
    double m_rootVOut[3]  = {0.0, 0.0, 0.0};
    double m_rootQOut[4]  = {1.0, 0.0, 0.0, 0.0};
    double m_rootWOut[3]  = {0.0, 0.0, 0.0};
    double m_rootInertDp[3] = {0.0, 0.0, 0.0};
    double m_rootInertDv[3] = {0.0, 0.0, 0.0};
    double m_rootInertDr[3] = {0.0, 0.0, 0.0};
    double m_rootInertDw[3] = {0.0, 0.0, 0.0};

    std::string m_postInertTag = "loco";
    double m_postInertTau = 0.095;
    std::array<double, kNDof> m_qPostOut{};
    std::array<double, kNDof> m_qdPostOut{};
    std::array<double, kNDof> m_postInertDq{};
    std::array<double, kNDof> m_postInertDv{};
    std::array<double, kNDof> m_qPrevCtrl{};

    // Smoothers & foot locks
    double m_smoothPelZ  = 0.92;
    double m_smoothPit   = 0.0;
    double m_smoothRol   = 0.0;
    double m_crouchBlend = 0.0;
    double m_coverHideB  = 0.0;
    double m_coverPeekB  = 0.0;
    double m_highPeekB   = 0.0;
    double m_prevRootVelXY[2] = {0.0, 0.0};
    double m_smoothAccXY[2]   = {0.0, 0.0};
    bool   m_hasPrevQLegs     = false;
    std::array<double, 14> m_prevQLegs{};

    struct StairIkState {
        bool   active = false;
        int    half   = -1;
        double stPos[2][3] = {};
        double swStart[3]  = {};
        double swEnd[3]    = {};
    } m_stairIk;

    struct WalkPinState {
        int    half     = -1;
        bool   captured = false;
        double uCap     = 0.0;
        double pin[3]   = {0.0, 0.0, 0.0};
    } m_walkPin;

    // Telemetry diagnostics
    double m_maxRagdollPelvisN = 0.0;
    double m_lastPalmIkErrM    = 0.0;

    // Pillar #2 layered animation & per-foot terrain normal state
    AnimLayerState m_animLayers{};
    bool           m_wasAirbornePrev = false;
    double         m_prevPelVz       = 0.0;
    int32_t        m_prevLayerShots  = 0;
    glm::vec3      m_lastLeftGroundNormal{0.0f, 1.0f, 0.0f};
    glm::vec3      m_lastRightGroundNormal{0.0f, 1.0f, 0.0f};

    // True Zero-Pinning MuJoCo Ballistic Flip state (m_coupling = 0.0 in flight!)
    bool           m_flipActive      = false;
    bool           m_flipLaunched    = false;
    bool           m_flipLanded      = false;
    double         m_flipAirT        = 0.0;
    double         m_flipLandT       = 0.0;
    double         m_flipAngleAcc    = 0.0;
    double         m_flipStartYaw    = 0.0;
    double         m_flipFloorZ      = 0.0;
    double         m_flipLandPel[3]  = {0.0, 0.0, 0.90};
};

} // namespace cybr::motion::detail
