#pragma once

#include "core/types.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <cybr_motion/session.hpp>

namespace aether {

using ActiveRagdollTelemetry = cybr::motion::Telemetry;

struct TacticalBridgeCommand {
    cybr::motion::CoverMode      coverMode         = cybr::motion::CoverMode::None;
    cybr::motion::TacticalAction tacticalAction    = cybr::motion::TacticalAction::None;
    f32                          actionPhase01     = 0.0f;
    bool                         hasInteractTarget = false;
    glm::vec3                    interactTargetW{0.0f};
    f32                          interactYawRad    = 0.0f;
    f32                          steerWheelRad     = 0.0f;
    // Auto-measured character/vehicle/cover geometry forwarded directly into cybr::motion!
    f32                          charCapsuleR        = 0.0f;
    f32                          charPelvisToCrownM  = 0.0f;
    f32                          coverCornerLeanLatM = 0.0f;
    f32                          carDoorHingeOffFwdM = 0.0f;
    f32                          carDoorHingeOffLatM = 0.0f;
    f32                          carDoorLenM         = 0.0f;
    f32                          carDoorMaxOpenRad   = 0.0f;
    f32                          carRoofRailRelY     = 0.0f;
    f32                          carSteerOffFwdM     = 0.0f;
    f32                          carSteerOffUpM      = 0.0f;
    f32                          carSteerRadiusM     = 0.0f;
};

// Thin CYBRVYBE / Aether Engine adapter over the standalone pure-C++20 `cybr::motion::MotionSession`.
// Default backend is Zero-Python `NativeCpp` (in-process MuJoCo 3.3.7 + 76-muscle Neural MLP +
// Phase 2 V2.6b Sober Zero-Root RL [0.0 N / 0.0 Nm] + Phase 1 Full-Gravity VMC + 2-bone Foot-Lock IK +
// Head/Neck gaze look-at + 19-body projectile impact solver).
class ActiveRagdollBridge {
public:
    ActiveRagdollBridge() = default;
    ~ActiveRagdollBridge() = default;

    ActiveRagdollBridge(const ActiveRagdollBridge&) = delete;
    ActiveRagdollBridge& operator=(const ActiveRagdollBridge&) = delete;

    bool start(glm::vec3 spawnPosAether, f32 spawnYawRad);
    void shutdown();

    bool isRunning() const { return m_session.isRunning(); }
    bool isNativeCpp() const { return m_session.activeBackend() == cybr::motion::BackendMode::NativeCpp; }
    int  mujocoVersion() const { return m_session.mujocoVersion(); }
    double lastStepMs() const { return m_session.lastStepMs(); }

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
        bool useZeroRootPolicy = false,
        const cybr::motion::WeaponCommand* optWeaponCmd = nullptr,
        bool slidePressed = false,
        bool crouchHeld = false,
        bool sprint = false,
        bool enableParkour = true,
        const TacticalBridgeCommand* optTacticalCmd = nullptr);

    // Zero-skeleton / zero-LBS physics-only step for ultra-fast --headless-physics course validation
    bool stepHeadless(
        Scene& scene,
        const PhysicsWorld& physics,
        f32 vTgt,
        f32 wzTgt,
        bool jumpPressed,
        f32 dt,
        glm::vec3& outPelvisPosAether,
        glm::vec3& outHeadPosAether,
        f32& outYawRad,
        const glm::vec3* optLookDirWorld = nullptr,
        f32 vyTgt = 0.0f,
        bool useZeroRootPolicy = false,
        const cybr::motion::WeaponCommand* optWeaponCmd = nullptr,
        bool slidePressed = false,
        f32 rigLegScale = 1.051f,
        bool crouchHeld = false,
        bool sprint = false,
        bool enableParkour = true,
        const TacticalBridgeCommand* optTacticalCmd = nullptr);

    f32 lastFloorY() const { return m_session.latestBodyPose().floorY; }
    const ActiveRagdollTelemetry& telemetry() const { return m_session.telemetry(); }
    cybr::motion::MotionSession& session() { return m_session; }

private:
    void testAetherProjectiles(Scene& scene);

    struct ProbeMemoEntry {
        glm::vec3 a{}, b{};
        float length = 0.0f;
        float height = 0.0f;
        cybr::motion::RayHit value{};
        u32 gen = 0;
    };
    ProbeMemoEntry m_probeMemo[512]{};
    u32 m_probeGen = 0;

    cybr::motion::MotionSession m_session;
    cybr::motion::RetargetedPose m_poseScratch;
};

} // namespace aether
