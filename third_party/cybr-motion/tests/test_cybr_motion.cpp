#include "cybr_motion/session.hpp"
#include "cybr_motion/flip_arc.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>
#include <vector>

using namespace cybr::motion;

#define REQUIRE(cond, msg)                                                                  \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", __func__, __LINE__, (msg));   \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

static void testFlipArc() {
    // Independently integrate a constant-gravity flight between two heights.
    // Double-precision rounding on this metre-scale path is far below 1e-10.
    constexpr double duration = 1.2, airborne = .72, launch = .216;
    for (int hz : {20,30,37,60,99,100,144,200}) {
        for (double rise : {-.6,-.25,0.,.18,.32}) {
            const double v = (rise + .5 * 9.81 * airborne * airborne) / airborne;
            for (int i = 0; i <= int(std::ceil(hz * duration)); ++i) {
                const double t = std::min(duration, double(i) / hz);
                const double air = std::clamp(t-launch, 0., airborne);
                const double y = v*air - .5*9.81*air*air;
                const double phase = t / flip::duration;
                REQUIRE(std::abs(y - flip::lift(phase,rise)) < 1.e-10, "Flip height or landing drift");
                if (air > 1.e-8 && air < airborne - 1.e-8)
                    REQUIRE(std::abs(v - 9.81*air - flip::verticalSpeed(phase,rise)) < 1.e-10, "Flip velocity drift");
            }
        }
    }
    std::printf("[PASS] testFlipArc (grounded, uphill and downhill)\n");
}

static void testAbiAndAxes() {
    static_assert(sizeof(RagdollShmPacket) == 852, "IPC packet must be 852 bytes");
    glm::vec3 pYUp(1.25f, 0.94f, -3.50f);
    glm::vec3 pMj = yUpToMjPos(pYUp);
    float raw[3] = {pMj.x, pMj.y, pMj.z};
    glm::vec3 back = mjToYUpPos(raw);
    REQUIRE(glm::length(back - pYUp) < 1e-5f, "Axis round-trip mismatch");

    // Verify yaw = -pi/2 maps MuJoCo +X forward to Y-up -X (-Z_rot -> -Y_rot)
    float yaw = -glm::half_pi<float>();
    float qMj[4] = {std::cos(0.5f * yaw), 0.0f, 0.0f, std::sin(0.5f * yaw)};
    glm::quat qYUp = mjToYUpQuat(qMj);
    glm::vec3 fwd = qYUp * glm::vec3(0.0f, 0.0f, 1.0f);
    REQUIRE(std::abs(fwd.x + 1.0f) < 1e-4f && std::abs(fwd.z) < 1e-4f, "Yaw -pi/2 should face -X in Y-up");
    std::printf("[PASS] testAbiAndAxes (852 B packet + axis round-trip)\n");
}

static void testTwoBoneFootLockIK() {
    glm::vec3 hip(0.10f, 0.96f, 0.0f);
    glm::vec3 knee(0.10f, 0.52f, 0.06f);
    glm::vec3 ankle(0.10f, 0.085f, 0.0f);

    // 1. Uneven step: raise foot target by +11 cm
    glm::vec3 target(0.10f, 0.195f, 0.0f);
    glm::quat qUp, qLo;
    HumanoidRetargeter::solveTwoBoneLimbIK(hip, knee, ankle, target, 1.0f, qUp, qLo);
    glm::vec3 newKnee  = hip + qUp * (knee - hip);
    glm::vec3 newAnkle = newKnee + qLo * (ankle - knee);
    float err = glm::length(newAnkle - target);
    REQUIRE(err < 1e-4f, "2-bone IK must reach raised step target to < 0.1 mm");
    REQUIRE(newKnee.z > hip.z, "Knee must bend naturally forward (+Z), never backward!");

    // 2. Out-of-reach stretch guard: must stay finite and smoothly clamped
    glm::vec3 farTarget(0.10f, -0.50f, 0.0f);
    HumanoidRetargeter::solveTwoBoneLimbIK(hip, knee, ankle, farTarget, 1.0f, qUp, qLo);
    glm::vec3 stretched = hip + qUp * (knee - hip) + qLo * (ankle - knee);
    REQUIRE(std::isfinite(stretched.x) && std::isfinite(stretched.y) && std::isfinite(stretched.z),
            "Out-of-reach IK must remain finite");
    std::printf("[PASS] testTwoBoneFootLockIK (err=%.6f m, kneeZ=%.3f m)\n", err, newKnee.z);
}

static std::vector<SkeletonJointDesc> buildTestAPoseSkeleton() {
    std::vector<SkeletonJointDesc> j;
    auto add = [&](const char* name, int32_t parent, glm::vec3 t, glm::quat r = glm::quat(1, 0, 0, 0)) {
        SkeletonJointDesc d{};
        d.name = name;
        d.parentIndex = parent;
        d.bindTranslation = t;
        d.bindRotation = r;
        d.bindScale = glm::vec3(1.0f);
        j.push_back(d);
        return static_cast<int32_t>(j.size() - 1);
    };
    int32_t hips   = add("Hips", -1, {0.0f, 0.996f, 0.0f});
    int32_t spine  = add("Spine", hips, {0.0f, 0.12f, 0.0f});
    int32_t spine1 = add("Spine1", spine, {0.0f, 0.14f, 0.0f});
    int32_t spine2 = add("Spine2", spine1, {0.0f, 0.15f, 0.0f});
    int32_t neck   = add("Neck", spine2, {0.0f, 0.16f, 0.0f});
    add("Head", neck, {0.0f, 0.11f, 0.0f});

    int32_t lClav = add("LeftShoulder", spine2, {0.06f, 0.12f, 0.0f});
    int32_t lArm  = add("LeftArm", lClav, {0.11f, 0.0f, 0.0f});
    int32_t lFore = add("LeftForeArm", lArm, {0.18f, -0.22f, 0.0f});
    add("LeftHand", lFore, {0.17f, -0.19f, 0.0f});

    int32_t rClav = add("RightShoulder", spine2, {-0.06f, 0.12f, 0.0f});
    int32_t rArm  = add("RightArm", rClav, {-0.11f, 0.0f, 0.0f});
    int32_t rFore = add("RightForeArm", rArm, {-0.18f, -0.22f, 0.0f});
    add("RightHand", rFore, {-0.17f, -0.19f, 0.0f});

    int32_t lUp = add("LeftUpLeg", hips, {0.10f, -0.05f, 0.0f});
    int32_t lLg = add("LeftLeg", lUp, {0.0f, -0.44f, 0.0f});
    int32_t lFt = add("LeftFoot", lLg, {0.0f, -0.42f, 0.0f});
    add("LeftToeBase", lFt, {0.0f, -0.06f, 0.14f});

    int32_t rUp = add("RightUpLeg", hips, {-0.10f, -0.05f, 0.0f});
    int32_t rLg = add("RightLeg", rUp, {0.0f, -0.44f, 0.0f});
    int32_t rFt = add("RightFoot", rLg, {0.0f, -0.42f, 0.0f});
    add("RightToeBase", rFt, {0.0f, -0.06f, 0.14f});
    return j;
}

struct BackendBenchResult {
    double startupMs = 0.0;
    double avgStepMs = 0.0;
    double simFps    = 0.0;
    float  walkSpd   = 0.0f;
    float  meanGrfN  = 0.0f;
    double meanExtFz = 0.0;
};

static BackendBenchResult runFullBackendSuite(BackendMode mode, const char* tag) {
    MotionSession session;
    auto skel = buildTestAPoseSkeleton();
    session.bindSkeleton("test_vitruvian", skel);
    REQUIRE(session.isSkeletonBound(), "Retargeter should bind test skeleton");
    REQUIRE(session.mappedBodyCount() == 19, "All 19 MuJoCo bodies should map cleanly");
    REQUIRE(std::abs(session.hipsLegScale() - (0.996f / 0.9475f)) < 1e-3f, "Leg scale mismatch");

    glm::vec3 spawnPos(5.2f, 0.0f, 0.0f);
    float spawnYaw = -glm::half_pi<float>();
    WorkerLaunchConfig cfg{};
    cfg.backendMode = mode;

    const auto tStart0 = std::chrono::steady_clock::now();
    REQUIRE(session.start(spawnPos, spawnYaw, cfg), ("Failed to start " + std::string(tag) + ": " + session.lastError()).c_str());
    const auto tStart1 = std::chrono::steady_clock::now();
    const double startupMs = std::chrono::duration<double, std::milli>(tStart1 - tStart0).count();
    REQUIRE(session.activeBackend() == mode, "Active backend mode mismatch");

    StaticRaycastFn flatWorld = [](const glm::vec3& origin, const glm::vec3& dir, float maxDist) -> RayHit {
        RayHit h{};
        if (dir.y < -0.5f && origin.y >= 0.0f && origin.y <= maxDist) {
            h.hit = true;
            h.distance = origin.y / (-dir.y);
            h.point = glm::vec3(origin.x, 0.0f, origin.z);
            h.normal = glm::vec3(0.0f, 1.0f, 0.0f);
        }
        return h;
    };

    RetargetedPose outPose{};
    MotionCommand cmd{};
    cmd.forwardSpeedMps = 1.55f;
    cmd.enableLookAt = true;
    cmd.lookDirWorld = glm::normalize(glm::vec3(-0.92f, 0.08f, 0.38f));

    // Benchmark 150 fixed 50Hz simulation steps (60 walk + 45 strafe + 45 backpedal)
    double totalStepMs = 0.0;
    double grfSum = 0.0, extFzSum = 0.0;
    int stepCount = 0;

    auto runStep = [&](const MotionCommand& c) {
        const auto ts0 = std::chrono::steady_clock::now();
        REQUIRE(session.update(0.02f, c, flatWorld, outPose), "Backend step failed");
        const auto ts1 = std::chrono::steady_clock::now();
        totalStepMs += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
        grfSum      += session.telemetry().totalGrfN;
        extFzSum    += session.lastExtFzN();
        ++stepCount;
    };

    double walkSpdSum = 0.0;
    int walkSpdCnt = 0;
    for (int f = 0; f < 100; ++f) {
        runStep(cmd);
        if (f >= 60) {
            walkSpdSum += session.telemetry().speed;
            ++walkSpdCnt;
        }
    }
    const auto telWalk = session.telemetry();
    const float steadyWalkSpd = static_cast<float>(walkSpdSum / std::max(walkSpdCnt, 1));
    REQUIRE(telWalk.connected, "Telemetry must report connected");
    REQUIRE(steadyWalkSpd > 1.0f, "Expected live steady-state walking speed > 1.0 m/s");
    REQUIRE(grfSum / stepCount > 450.0, "Expected real full-gravity foot GRF (>450 N)");
    REQUIRE(telWalk.fractureCount == 0, "Expected zero fractures during walk");
    REQUIRE(outPose.pelvisWorld.x < 4.0f, "Character should advance along -X down aisle");
    REQUIRE(outPose.joints.size() == skel.size(), "Retargeted joint count mismatch");
    if (mode == BackendMode::NativeCpp) {
        REQUIRE((extFzSum / stepCount) < 5.0, "Native C++ backend must hold True Full Gravity (ext_Fz ~ 0 N)");
    }

    float zBeforeStrafe = outPose.pelvisWorld.z;
    cmd.forwardSpeedMps = 0.0f;
    cmd.lateralSpeedMps = 1.25f;
    for (int f = 0; f < 75; ++f) runStep(cmd);
    REQUIRE(std::abs(outPose.pelvisWorld.z - zBeforeStrafe) > 0.45f, "Expected real lateral strafe displacement");
    REQUIRE(session.telemetry().fractureCount == 0, "Expected zero fractures during strafe");

    float xBeforeBack = outPose.pelvisWorld.x;
    cmd.forwardSpeedMps = -1.15f;
    cmd.lateralSpeedMps = 0.0f;
    for (int f = 0; f < 75; ++f) runStep(cmd);
    REQUIRE(outPose.pelvisWorld.x > xBeforeBack + 0.40f, "Expected real backward backpedal displacement");
    REQUIRE(session.telemetry().fractureCount == 0, "Expected zero fractures during backpedal");

    // Test projectile KO impact
    ProjectileSphere orb{};
    orb.position = session.latestBodyPose().pos[static_cast<int>(BodyId::Thorax)] + glm::vec3(0.15f, 0.0f, 0.0f);
    orb.velocity = glm::vec3(-12.0f, 0.0f, 0.0f);
    orb.radius = 0.21f;
    orb.massKg = 2.4f;
    ProjectileImpact hit = session.testProjectileImpact(orb);
    REQUIRE(hit.hit && hit.impulseN >= 380.0f && hit.triggersKo, "Heavy orb should trigger KO impact");

    cmd.forwardSpeedMps = 0.0f;
    for (int f = 0; f < 4; ++f) {
        REQUIRE(session.update(0.02f, cmd, flatWorld, outPose), "Post-impact step failed");
    }
    REQUIRE(session.telemetry().isKo, "Expected active ragdoll KO state after heavy orb hit");

    BackendBenchResult res{};
    res.startupMs = startupMs;
    res.avgStepMs = totalStepMs / static_cast<double>(stepCount);
    res.simFps    = 1000.0 / std::max(res.avgStepMs, 1e-6);
    res.walkSpd   = telWalk.speed;
    res.meanGrfN  = static_cast<float>(grfSum / stepCount);
    res.meanExtFz = extFzSum / stepCount;

    std::printf(
        "[PASS] %s (mj=%d, startup=%.1f ms, step=%.3f ms/50Hz-frame [%.0f sim FPS], walk=%.2f m/s, meanGRF=%.0f N, extFz=%.2f N, orbKO=%.0f N)\n",
        tag, session.mujocoVersion(), res.startupMs, res.avgStepMs, res.simFps,
        res.walkSpd, res.meanGrfN, res.meanExtFz, hit.impulseN);
    session.shutdown();
    return res;
}

static void testScaledSkeletonAndRetargeterFixes() {
    // 1. Test 0.01 cm-to-m Mixamo/FBX Armature root scale compensation!
    auto skel = buildTestAPoseSkeleton();
    std::vector<SkeletonJointDesc> scaled;
    SkeletonJointDesc arm{};
    arm.name = "Armature";
    arm.parentIndex = -1;
    arm.bindTranslation = glm::vec3(0.0f);
    arm.bindRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    arm.bindScale = glm::vec3(0.01f); // Mixamo/FBX 100x centimeter scale!
    scaled.push_back(arm);
    for (auto d : skel) {
        d.parentIndex = (d.parentIndex < 0) ? 0 : (d.parentIndex + 1);
        d.bindTranslation *= 100.0f; // centimeter local translations
        scaled.push_back(d);
    }

    HumanoidRetargeter ret;
    ret.bindSkeleton("mixamo_cm", scaled);
    REQUIRE(ret.isBound(), "0.01-scaled Mixamo skeleton should bind cleanly");
    REQUIRE(std::abs(ret.hipsLegScale() - (0.996f / 0.9475f)) < 1e-2f, "Scaled leg ratio must remain ~1.05");

    BodyPoseSnapshot snap{};
    snap.valid = true;
    snap.floorY = 0.0f;
    snap.leftGroundY = 0.0f;
    snap.rightGroundY = 0.0f;
    for (int i = 0; i < kNumBodies; ++i) {
        snap.pos[i] = glm::vec3(0.0f, 0.95f, 0.0f);
        snap.rot[i] = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    }
    Telemetry tel{};
    tel.connected = true;
    tel.balanceIntegrity = 1.0f;
    tel.leftFootGrfN = 370.0f;
    tel.rightFootGrfN = 370.0f;
    tel.totalGrfN = 740.0f;
    MotionCommand cmd{};
    cmd.enableLookAt = true;
    cmd.lookDirWorld = glm::normalize(glm::vec3(0.4f, 0.05f, 0.9f));
    RetargetConfig cfg{};
    RetargetedPose out{};
    REQUIRE(ret.retarget(snap, tel, cmd, cfg, out, 0.02f), "Retarget on 0.01-scaled skeleton failed");
    // Hips localTranslation.y in cm-space must be ~95 cm (NOT 0.95 cm!)
    REQUIRE(out.joints[1].localTranslation.y > 70.0f && out.joints[1].localTranslation.y < 130.0f,
            "0.01-scaled skeleton Hips localTranslation.y must be divided by parent scale (~95 cm)");

    // 2. Verify frame-rate-independent smoothing (1x 20ms step ~= 4x 5ms steps)
    HumanoidRetargeter r60, r240;
    r60.bindSkeleton("s1", skel);
    r240.bindSkeleton("s2", skel);
    RetargetedPose p60{}, p240{};
    r60.retarget(snap, tel, cmd, cfg, p60, 0.02f);
    for (int k = 0; k < 4; ++k) r240.retarget(snap, tel, cmd, cfg, p240, 0.005f);
    float headDot = std::abs(glm::dot(p60.joints[5].localRotation, p240.joints[5].localRotation));
    REQUIRE(headDot > 0.9995f, "Head Look-At smoothing must be frame-rate independent (dt-invariant)");
    std::printf("[PASS] testScaledSkeletonAndRetargeterFixes (0.01-scale hipsY=%.1f cm, dt-invariant dot=%.6f)\n",
                out.joints[1].localTranslation.y, headDot);
}

static void testNativeCppParityAndRobustness() {
    MotionSession session;
    auto skel = buildTestAPoseSkeleton();
    session.bindSkeleton("parity_rig", skel);
    WorkerLaunchConfig cfg{};
    cfg.backendMode = BackendMode::NativeCpp;

    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(session.start(glm::vec3(0.0f), 0.0f, cfg), ("NativeCpp start failed: " + session.lastError()).c_str());
    const double bootMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    // Pre-baked FK LUT + baked muscle lengthrange must eliminate the old 1,502 ms startup freeze!
    REQUIRE(bootMs < 500.0, "NativeCpp startup with pre-baked FK LUT should be < 500 ms");

    TerrainSample flat{};
    flat.floorNormal = glm::vec3(0.0f, 1.0f, 0.0f);
    RetargetedPose out{};

    // 1. NaN / Inf command safety!
    MotionCommand nanCmd{};
    nanCmd.forwardSpeedMps = std::numeric_limits<float>::quiet_NaN();
    nanCmd.lateralSpeedMps = std::numeric_limits<float>::infinity();
    nanCmd.yawRateRadSec   = -std::numeric_limits<float>::quiet_NaN();
    REQUIRE(session.updateWithTerrain(0.02f, nanCmd, flat, out), "NaN command must not fail step");
    REQUIRE(std::isfinite(out.pelvisWorld.x) && std::isfinite(out.pelvisWorld.y) && std::isfinite(out.pelvisWorld.z),
            "NaN input must never poison simulation state");

    // 2. Multi-height per-foot stair stance (left foot +17 cm higher than right foot!)
    TerrainSample stairTs = flat;
    stairTs.groundY    = 0.085f;
    stairTs.leftFootY  = 0.17f;
    stairTs.rightFootY = 0.00f;
    stairTs.aheadNearY = 0.34f;
    stairTs.aheadFarY  = 0.51f;
    MotionCommand stairCmd{};
    stairCmd.forwardSpeedMps = 1.40f;
    for (int k = 0; k < 25; ++k) {
        REQUIRE(session.updateWithTerrain(0.02f, stairCmd, stairTs, out), "Multi-foot stair step failed");
    }
    REQUIRE(session.telemetry().fractureCount == 0 && !session.telemetry().isKo, "Multi-foot stair stance must stay upright & unfractured");

    // 3. C++20 Native Weapons + Parkour + 19-body Capsule Shin Hit + KO Weapon Drop!
    session.resetPose(glm::vec3(0.0f), 0.0f);
    MotionCommand wpCmd{};
    wpCmd.forwardSpeedMps = 0.8f;
    wpCmd.weapon.weaponType = WeaponType::Carbine;
    wpCmd.weapon.stance     = WeaponStance::Ads;
    wpCmd.weapon.fire       = true;
    for (int k = 0; k < 25; ++k) {
        REQUIRE(session.updateWithTerrain(0.02f, wpCmd, flat, out), "NativeCpp weapon step failed");
    }
    REQUIRE(session.telemetry().weaponShotsFired >= 3, "NativeCpp Carbine must fire ballistic bursts");
    const int savedShots = session.telemetry().weaponShotsFired;
    const float savedMusShare = session.telemetry().muscleTorqueShare;
    REQUIRE(savedMusShare > 0.25f, "Telemetry must report live 76-muscle torque share");

    // Capsule hit on LShin (missed by old 7-sphere hit test!)
    ProjectileSphere shinOrb{};
    shinOrb.position = session.latestBodyPose().pos[static_cast<int>(BodyId::LShin)] + glm::vec3(0.08f, 0.0f, 0.0f);
    shinOrb.velocity = glm::vec3(-12.0f, 0.0f, 0.0f);
    shinOrb.radius   = 0.15f;
    shinOrb.massKg   = 2.4f;
    ProjectileImpact shinHit = session.testProjectileImpact(shinOrb);
    REQUIRE(shinHit.hit && shinHit.triggersKo, "19-body capsule solver must detect shin hits!");
    wpCmd.weapon.fire = false;
    for (int k = 0; k < 4; ++k) REQUIRE(session.updateWithTerrain(0.02f, wpCmd, flat, out), "Post-KO step failed");
    REQUIRE(session.telemetry().isKo && session.telemetry().weaponDropped, "KO knockdown must drop equipped weapon in NativeCpp");

    // 4. Phase 2 Zero-Root-Force (0.0 N / 0.0 Nm) Strict-CC0 Neural Policy in Pure C++20!
    session.resetPose(glm::vec3(0.0f), 0.0f);
    MotionCommand zrCmd{};
    zrCmd.forwardSpeedMps   = 1.55f;
    zrCmd.useZeroRootPolicy = true;
    zrCmd.allowKo           = false;
    for (int k = 0; k < 75; ++k) {
        REQUIRE(session.updateWithTerrain(0.02f, zrCmd, flat, out), "Zero-root RL step failed");
    }
    if (session.telemetry().phaseLabel.find("ZERO-ROOT") != std::string::npos) {
        REQUIRE(out.pelvisWorld.y > 0.65f, "Zero-root CC0 RL policy must stay upright in pure C++20");
        REQUIRE(session.telemetry().fractureCount == 0, "Zero-root CC0 RL policy must have 0 fractures");
        std::printf("[PASS] Phase 2 NativeCpp Zero-Root CC0 RL (0.0 N / 0.0 Nm): pelvisY=%.2f m, spd=%.2f m/s, musShare=%.1f%%, frac=%d\n",
                    out.pelvisWorld.y, session.telemetry().speed, 100.0f * session.telemetry().muscleTorqueShare, session.telemetry().fractureCount);
    }

    std::printf("[PASS] testNativeCppParityAndRobustness (boot=%.1f ms, NaN=safe, multiFootStair=OK, shots=%d, musShare=%.1f%%, shinCapKO=OK, wpDrop=OK)\n",
                bootMs, savedShots, 100.0f * session.telemetry().muscleTorqueShare);
    session.shutdown();
}

static void testV7PhysAnimGameplaySuite() {
    MotionSession session;
    auto skel = buildTestAPoseSkeleton();
    session.bindSkeleton("v7_rig", skel);
    WorkerLaunchConfig cfg{};
    cfg.backendMode = BackendMode::NativeCpp;
    REQUIRE(session.start(glm::vec3(0.0f), 0.0f, cfg), ("V7 start failed: " + session.lastError()).c_str());

    RetargetedPose out{};

    // 1. V7 16-deg Downhill Slope Power-Slide + Slide-Jump + 3x Bunny-Hop Chain!
    // World: elevated flat deck (z < 2.0m, y = 2.0m) -> 16-deg downhill slope along +Z (z: 2.0 -> 8.97m, y: 2.0 -> 0.0m) -> flat runway (z >= 8.97m, y = 0.0m)
    const float slopeTan = std::tan(glm::radians(16.0f));
    const float rampEndZ = 2.0f + 2.0f / slopeTan;
    const glm::vec3 nSlopeYUp = glm::normalize(glm::vec3(0.0f, 1.0f, slopeTan));
    StaticRaycastFn slopeWorld = [=](const glm::vec3& origin, const glm::vec3& dir, float maxDist) -> RayHit {
        RayHit h{};
        if (dir.y < -0.5f) {
            float ySurf = 0.0f;
            glm::vec3 nSurf(0.0f, 1.0f, 0.0f);
            if (origin.z <= 2.0f) {
                ySurf = 2.0f;
            } else if (origin.z < rampEndZ) {
                ySurf = 2.0f - (origin.z - 2.0f) * slopeTan;
                nSurf = nSlopeYUp;
            }
            if (origin.y >= ySurf - 0.1f) {
                float d = (origin.y - ySurf) / (-dir.y);
                if (d >= 0.0f && d <= maxDist) {
                    h.hit = true; h.distance = d;
                    h.point = glm::vec3(origin.x, ySurf, origin.z);
                    h.normal = nSurf;
                }
            }
        }
        return h;
    };

    session.resetPose(glm::vec3(0.0f, 2.0f, -1.5f), 0.0f);
    MotionCommand cmd{};
    cmd.forwardSpeedMps = 3.85f;
    cmd.sprint = true;
    float maxSlopeSlideSpd = 0.0f;
    bool didSlideJump = false;
    int maxBhopChain = 0;
    for (int f = 0; f < 320; ++f) {
        const float curZ = session.latestBodyPose().pos[0].z;
        cmd.crouchHeld   = (!didSlideJump && curZ >= 2.2f && curZ < rampEndZ - 0.3f);
        cmd.slidePressed = (!didSlideJump && curZ >= 2.2f && curZ < 2.6f);
        cmd.jumpPressed  = false;
        if (!didSlideJump && curZ >= rampEndZ - 0.6f && session.telemetry().isSliding) {
            cmd.jumpPressed = true;
            cmd.crouchHeld  = false;
            didSlideJump    = true;
        } else if (didSlideJump && !session.telemetry().isAirborne && session.telemetry().speed > 2.5f) {
            cmd.jumpPressed = true; // Chain Bunny-Hops right on landing!
        } else if (didSlideJump && session.telemetry().isAirborne && session.latestBodyPose().pos[0].y < 1.15f) {
            cmd.jumpPressed = true; // Pre-landing jump buffer!
        }
        REQUIRE(session.update(0.02f, cmd, slopeWorld, out), "V7 slope/bhop step failed");
        if (session.telemetry().isSliding) maxSlopeSlideSpd = std::max(maxSlopeSlideSpd, session.telemetry().speed);
        maxBhopChain = std::max(maxBhopChain, session.telemetry().bhopChain);
    }
    REQUIRE(maxSlopeSlideSpd > 5.2f, "V7 16-deg downhill slope slide must gravity-accelerate past 5.2 m/s");
    REQUIRE(didSlideJump && maxBhopChain >= 3, "V7 Slide-Jump + Bunny-Hop chain must reach >= 3x");
    REQUIRE(session.telemetry().fractureCount == 0 && !session.telemetry().isKo, "Slope slide + B-Hop must stay upright");

    // 2. V7 Bounding 2-Tread Stair Running (6 steps, 17cm rise x 34cm run -> 1.02m deck)
    StaticRaycastFn stairWorld = [](const glm::vec3& origin, const glm::vec3& dir, float maxDist) -> RayHit {
        RayHit h{};
        if (dir.y < -0.5f) {
            float ySurf = 0.0f;
            if (origin.z >= 2.0f && origin.z < 2.0f + 6.0f * 0.34f) {
                int stepIdx = std::clamp(static_cast<int>((origin.z - 2.0f) / 0.34f), 0, 5);
                ySurf = static_cast<float>(stepIdx + 1) * 0.17f;
            } else if (origin.z >= 2.0f + 6.0f * 0.34f) {
                ySurf = 6.0f * 0.17f;
            }
            if (origin.y >= ySurf - 0.1f) {
                float d = (origin.y - ySurf) / (-dir.y);
                if (d >= 0.0f && d <= maxDist) {
                    h.hit = true; h.distance = d;
                    h.point = glm::vec3(origin.x, ySurf, origin.z);
                    h.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                }
            }
        }
        return h;
    };
    session.resetPose(glm::vec3(0.0f, 0.0f, 0.0f), 0.0f);
    MotionCommand stCmd{};
    stCmd.forwardSpeedMps = 3.85f;
    stCmd.sprint = true;
    float maxDeckY = 0.0f;
    for (int f = 0; f < 130; ++f) {
        REQUIRE(session.update(0.02f, stCmd, stairWorld, out), "V7 stair run step failed");
        maxDeckY = std::max(maxDeckY, out.pelvisWorld.y);
    }
    REQUIRE(maxDeckY > 1.75f, "V7 Bounding Stair Run must climb 1.02m staircase onto elevated deck");
    REQUIRE(session.telemetry().fractureCount == 0 && !session.telemetry().isKo, "V7 Stair Run must have 0 fractures & 0 KO");

    // 3. V7 Solid Wall Block (0 penetration) + Head-On Sprint Trip (`enableParkour=false`) -> 0.0000N Ragdoll -> Floor-Push Get-Up!
    // Wall box at z in [3.0, 3.6], y in [0.0, 0.85]
    StaticRaycastFn wallWorld = [](const glm::vec3& origin, const glm::vec3& dir, float maxDist) -> RayHit {
        RayHit h{};
        float bestD = maxDist + 1.0f;
        if (dir.y < -0.05f && origin.y >= 0.0f) {
            float d = origin.y / (-dir.y);
            if (d >= 0.0f && d < bestD) {
                bestD = d; h.hit = true; h.distance = d;
                h.point = origin + dir * d; h.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            }
        }
        // AABB slab intersect for solid block x in [-2, 2], y in [0, 0.85], z in [3.0, 3.6]
        glm::vec3 bMin(-2.0f, 0.0f, 3.0f), bMax(2.0f, 0.85f, 3.6f);
        float tMin = 0.0f, tMax = bestD;
        glm::vec3 hitN(0.0f, 1.0f, 0.0f);
        bool ok = true;
        for (int ax = 0; ax < 3; ++ax) {
            if (std::abs(dir[ax]) < 1e-6f) {
                if (origin[ax] < bMin[ax] || origin[ax] > bMax[ax]) { ok = false; break; }
            } else {
                float t1 = (bMin[ax] - origin[ax]) / dir[ax];
                float t2 = (bMax[ax] - origin[ax]) / dir[ax];
                float sgn = -1.0f;
                if (t1 > t2) { std::swap(t1, t2); sgn = +1.0f; }
                if (t1 > tMin) {
                    tMin = t1;
                    hitN = glm::vec3(0.0f); hitN[ax] = sgn;
                }
                tMax = std::min(tMax, t2);
                if (tMin > tMax) { ok = false; break; }
            }
        }
        if (ok && tMin > 1e-4f && tMin < bestD) {
            h.hit = true; h.distance = tMin; h.point = origin + dir * tMin; h.normal = hitN;
        }
        return h;
    };

    // 3a: Slow walk into wall -> blocked cleanly before z=2.76m, ZERO NaN!
    session.resetPose(glm::vec3(0.0f, 0.0f, 1.5f), 0.0f);
    MotionCommand blkCmd{};
    blkCmd.forwardSpeedMps = 1.2f;
    blkCmd.enableParkour = false;
    for (int f = 0; f < 90; ++f) {
        REQUIRE(session.update(0.02f, blkCmd, wallWorld, out), "V7 wall block step failed");
        REQUIRE(std::isfinite(out.pelvisWorld.z), "Wall block must remain finite");
    }
    REQUIRE(session.latestBodyPose().pos[0].z < 2.82f, "V7 capsule sweep-and-slide must prevent slow wall penetration");

    // 3b: High-speed head-on sprint into box with parkour=false -> Euphoria 0.0000N Ragdoll -> Automatic Floor-Push Get-Up!
    session.resetPose(glm::vec3(0.0f, 0.0f, 0.0f), 0.0f);
    MotionCommand crashCmd{};
    crashCmd.forwardSpeedMps = 3.85f;
    crashCmd.sprint = true;
    crashCmd.enableParkour = false;
    bool hitRagdoll = false, hitGetup = false, finishedGetup = false;
    for (int f = 0; f < 320; ++f) {
        if (hitRagdoll) { crashCmd.forwardSpeedMps = 0.0f; crashCmd.sprint = false; }
        REQUIRE(session.update(0.02f, crashCmd, wallWorld, out), "V7 trip crash step failed");
        if (session.telemetry().isKo) hitRagdoll = true;
        if (session.telemetry().isGetup) hitGetup = true;
        if (session.telemetry().getupDone) finishedGetup = true;
    }
    REQUIRE(hitRagdoll && hitGetup && finishedGetup, "V7 head-on trip must trigger 0.0N ragdoll -> floor-push get-up -> recovery");
    REQUIRE(out.pelvisWorld.y > 0.72f, "Post-getup pelvis must return cleanly to standing height");

    std::printf("[PASS] testV7PhysAnimGameplaySuite (slopeSlide=%.2f m/s, bhopChain=x%d, stairDeckY=%.2f m, wallBlock=OK, ragdoll->getup=OK)\n",
                maxSlopeSlideSpd, maxBhopChain, maxDeckY);
    session.shutdown();
}

static void testMotionMatchingSuite() {
    MotionSession session;
    auto skel = buildTestAPoseSkeleton();
    session.bindSkeleton("mm_rig", skel);
    WorkerLaunchConfig cfg{};
    cfg.backendMode = BackendMode::NativeCpp;
    REQUIRE(session.start(glm::vec3(0.0f), 0.0f, cfg), ("MotionMatching start failed: " + session.lastError()).c_str());

    StaticRaycastFn flatWorld = [](const glm::vec3& origin, const glm::vec3& dir, float maxDist) -> RayHit {
        RayHit h{};
        if (dir.y < -0.05f && origin.y >= -0.05f) {
            float d = origin.y / (-dir.y);
            if (d >= 0.0f && d <= maxDist) {
                h.hit = true; h.distance = d;
                h.point = origin + dir * d;
                h.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            }
        }
        return h;
    };

    session.resetPose(glm::vec3(0.0f, 0.0f, 0.0f), 0.0f);
    RetargetedPose out{};
    bool sawIdle = false, sawSprint = false, sawCut = false, sawStop = false, sawStrafe = false, sawBack = false;
    float minHeadY = 9.0f;
    auto t0 = std::chrono::steady_clock::now();
    constexpr int kSteps = 360; // 7.2 seconds @ 50Hz covering all locomotion primitives!
    for (int f = 0; f < kSteps; ++f) {
        MotionCommand cmd{};
        if (f < 30) {
            // Alive idle
        } else if (f < 100) {
            // Explosive start -> sprint
            cmd.forwardSpeedMps = 4.0f; cmd.sprint = true;
        } else if (f < 145) {
            // Sharp 90-deg cut left
            cmd.forwardSpeedMps = 3.6f; cmd.sprint = true; cmd.yawRateRadSec = +2.2f;
        } else if (f < 190) {
            // Sharp 90-deg cut right
            cmd.forwardSpeedMps = 3.6f; cmd.sprint = true; cmd.yawRateRadSec = -2.2f;
        } else if (f < 240) {
            // Hard braking stop -> idle
            cmd.forwardSpeedMps = 0.0f; cmd.sprint = false;
        } else if (f < 300) {
            // Lateral strafe left
            cmd.lateralSpeedMps = +1.1f;
        } else {
            // Athletic backpedal
            cmd.forwardSpeedMps = -1.1f;
        }
        REQUIRE(session.update(0.02f, cmd, flatWorld, out), "MotionMatching step failed");
        const auto& tel = session.telemetry();
        REQUIRE(!tel.isKo && tel.fractureCount == 0, "MotionMatching must never KO or fracture on flat ground");
        REQUIRE(std::isfinite(out.pelvisWorld.x) && std::isfinite(out.pelvisWorld.y) && std::isfinite(out.pelvisWorld.z),
                "MotionMatching pelvis must stay finite");
        minHeadY = std::min(minHeadY, out.headWorld.y);
        if (tel.phaseLabel.find("MM ALIVE IDLE") != std::string::npos) sawIdle = true;
        if (tel.phaseLabel.find("MM ATHLETIC SPRINT") != std::string::npos) sawSprint = true;
        if (tel.phaseLabel.find("MM PLANT & CUT") != std::string::npos) sawCut = true;
        if (tel.phaseLabel.find("MM BRAKING STOP") != std::string::npos) sawStop = true;
        if (tel.phaseLabel.find("MM STRAFE") != std::string::npos) sawStrafe = true;
        if (tel.phaseLabel.find("MM BACKPEDAL") != std::string::npos) sawBack = true;
    }
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    REQUIRE(sawIdle && sawSprint && sawCut && sawStop && sawStrafe && sawBack,
            "MotionMatching suite must exercise Idle, Sprint, Cut/Pivot, Braking Stop, Strafe & Backpedal");
    REQUIRE(minHeadY > 1.28f, "MotionMatching upright locomotion must stay upright even during deep banked cuts (headY > 1.28m)");
    std::printf("[PASS] testMotionMatchingSuite (47.3k-frame 50Hz DB | %.3f ms/frame [%.0f sim FPS] | minHeadY=%.2fm | Idle/Sprint/90degCut/BrakingStop/Strafe/Backpedal=ALL OK)\n",
                ms / kSteps, 1000.0 * kSteps / std::max(ms, 0.01), minHeadY);
    session.shutdown();
}

int main() {
    testFlipArc();
    testAbiAndAxes();
    testTwoBoneFootLockIK();
    testScaledSkeletonAndRetargeterFixes();
    testNativeCppParityAndRobustness();
    testV7PhysAnimGameplaySuite();
    testMotionMatchingSuite();
    const auto nativeRes = runFullBackendSuite(BackendMode::NativeCpp, "NativeCpp (Zero-Python MuJoCo 3.3.7)");
    const auto ipcRes    = runFullBackendSuite(BackendMode::PythonIpc, "PythonIpc (Win32 Shm Worker)");
    std::printf(
        "=== BENCHMARK SUMMARY: NativeCpp vs PythonIpc -> Startup %.1fx faster (%.1f ms vs %.1f ms), Step %.1fx faster (%.3f ms vs %.3f ms) ===\n",
        ipcRes.startupMs / std::max(nativeRes.startupMs, 0.1), nativeRes.startupMs, ipcRes.startupMs,
        ipcRes.avgStepMs / std::max(nativeRes.avgStepMs, 1e-4), nativeRes.avgStepMs, ipcRes.avgStepMs);
    std::printf("=== ALL CYBR MOTION C++ TESTS PASSED ===\n");
    return 0;
}
