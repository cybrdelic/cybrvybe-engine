#include "physics/active_ragdoll_bridge.hpp"
#include "core/log.hpp"
#include "core/street_perf.hpp"

#include <algorithm>
#include <cstring>
#include <glm/gtc/matrix_transform.hpp>

namespace aether {

bool ActiveRagdollBridge::start(glm::vec3 spawnPosAether, f32 spawnYawRad) {
    cybr::motion::WorkerLaunchConfig cfg{};
    cfg.backendMode = cybr::motion::BackendMode::Auto; // Prefer pure-C++20 NativeCpp MuJoCo 3.3.7 (zero Python)
    if (!m_session.start(spawnPosAether, spawnYawRad, cfg)) {
        AETHER_WARN("ActiveRagdoll", "cybr::motion unavailable (%s) — falling back to clip animation.",
                    m_session.lastError().c_str());
        return false;
    }
    if (m_session.activeBackend() == cybr::motion::BackendMode::NativeCpp) {
        AETHER_INFO("ActiveRagdoll",
                    "Connected cybr::motion NativeCpp C++20 runtime (Zero-Python | MuJoCo %d | 76-Muscle + Phase 2 V2.6b Zero-Root RL)",
                    m_session.mujocoVersion());
    } else {
        AETHER_INFO("ActiveRagdoll", "Connected cybr::motion Python IPC fallback worker (PID %u)",
                    m_session.workerPid());
    }
    return true;
}

void ActiveRagdollBridge::shutdown() {
    m_session.shutdown();
}

void ActiveRagdollBridge::bindSkeleton(const SkeletonData& skeleton) {
    std::vector<cybr::motion::SkeletonJointDesc> descs;
    descs.reserve(skeleton.joints.size());
    for (const Joint& j : skeleton.joints) {
        cybr::motion::SkeletonJointDesc d{};
        d.name            = j.name;
        d.parentIndex     = j.parentIndex;
        d.bindTranslation = j.bindTranslation;
        d.bindRotation    = j.bindRotation;
        d.bindScale       = j.bindScale;
        descs.push_back(std::move(d));
    }
    m_session.bindSkeleton(skeleton.name, descs);
    AETHER_INFO("ActiveRagdoll", "Bound skeleton '%s' via cybr::motion (%zu joints, %d bodies mapped, legScale=%.3f)",
                skeleton.name.c_str(), skeleton.joints.size(),
                m_session.mappedBodyCount(), m_session.hipsLegScale());
}

void ActiveRagdollBridge::resetPose(glm::vec3 posAether, f32 yawRad) {
    m_session.resetPose(posAether, yawRad);
}

void ActiveRagdollBridge::queueImpulse(i32 bodyIdx, glm::vec3 forceAether, bool isKoHit, f32 durationSec) {
    m_session.queueImpulse(bodyIdx, forceAether, isKoHit, durationSec);
}

void ActiveRagdollBridge::testAetherProjectiles(Scene& scene) {
    for (Entity e : scene.registry().view<RigidBody>()) {
        if (!scene.registry().has<Transform>(e)) continue;
        auto& rb = scene.registry().get<RigidBody>(e);
        if (rb.isStatic) continue;
        if (glm::length(rb.velocity) < 2.2f) continue;

        auto& tf = scene.registry().get<Transform>(e);
        f32 colRad = 0.25f;
        if (scene.registry().has<Collider>(e)) {
            const auto& col = scene.registry().get<Collider>(e);
            colRad = (col.shape == ColliderShape::Sphere) ? col.radius : glm::length(col.halfExtents) * 0.6f;
        }
        cybr::motion::ProjectileSphere orb{};
        orb.position = tf.position;
        orb.velocity = rb.velocity;
        orb.radius   = colRad;
        orb.massKg   = (rb.invMass > 1e-4f) ? (1.0f / rb.invMass) : 2.2f;

        cybr::motion::ProjectileImpact hit = m_session.testProjectileImpact(orb);
        if (hit.hit) {
            rb.velocity = hit.bounceVelocity;
            tf.position = hit.separatedPosition;
            AETHER_INFO("ActiveRagdoll", "Projectile hit body %d (%.0f N, ko=%d)",
                        hit.bodyIdx, hit.impulseN, hit.triggersKo ? 1 : 0);
            return;
        }
    }
}

bool ActiveRagdollBridge::stepAndApplyPose(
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
    const glm::vec3* optLookDirWorld,
    f32 vyTgt,
    bool useZeroRootPolicy,
    const cybr::motion::WeaponCommand* optWeaponCmd,
    bool slidePressed,
    bool crouchHeld,
    bool sprint,
    bool enableParkour,
    const TacticalBridgeCommand* optTacticalCmd)
{
    if (!m_session.isRunning() || skeletonId >= scene.skeletons().size()) return false;
    SkeletonData& skel = scene.skeletons()[skeletonId];
    if (!m_session.isSkeletonBound()) bindSkeleton(skel);
    if (!m_session.isSkeletonBound()) return false;

    testAetherProjectiles(scene);

    cybr::motion::MotionCommand cmd{};
    cmd.forwardSpeedMps   = vTgt;
    cmd.lateralSpeedMps   = vyTgt;
    cmd.yawRateRadSec     = wzTgt;
    cmd.sprint            = sprint;
    cmd.jumpPressed       = jumpPressed;
    cmd.slidePressed      = slidePressed;
    cmd.crouchHeld        = crouchHeld;
    cmd.allowKo           = true;
    cmd.enableParkour     = enableParkour;
    cmd.useZeroRootPolicy = useZeroRootPolicy;
    if (optLookDirWorld != nullptr && glm::length(*optLookDirWorld) > 1e-4f) {
        cmd.enableLookAt = true;
        cmd.lookDirWorld = glm::normalize(*optLookDirWorld);
        cmd.lookAtWeight = 0.55f;
    }
    if (optWeaponCmd != nullptr) {
        cmd.weapon = *optWeaponCmd;
    }
    if (optTacticalCmd != nullptr) {
        cmd.coverMode           = optTacticalCmd->coverMode;
        cmd.tacticalAction      = optTacticalCmd->tacticalAction;
        cmd.actionPhase01       = optTacticalCmd->actionPhase01;
        cmd.hasInteractTarget   = optTacticalCmd->hasInteractTarget;
        cmd.interactTargetW     = optTacticalCmd->interactTargetW;
        cmd.interactYawRad      = optTacticalCmd->interactYawRad;
        cmd.steerWheelRad       = optTacticalCmd->steerWheelRad;
        cmd.charCapsuleR        = optTacticalCmd->charCapsuleR;
        cmd.charPelvisToCrownM  = optTacticalCmd->charPelvisToCrownM;
        cmd.coverCornerLeanLatM = optTacticalCmd->coverCornerLeanLatM;
        cmd.carDoorHingeOffFwdM = optTacticalCmd->carDoorHingeOffFwdM;
        cmd.carDoorHingeOffLatM = optTacticalCmd->carDoorHingeOffLatM;
        cmd.carDoorLenM         = optTacticalCmd->carDoorLenM;
        cmd.carDoorMaxOpenRad   = optTacticalCmd->carDoorMaxOpenRad;
        cmd.carRoofRailRelY     = optTacticalCmd->carRoofRailRelY;
        cmd.carSteerOffFwdM     = optTacticalCmd->carSteerOffFwdM;
        cmd.carSteerOffUpM      = optTacticalCmd->carSteerOffUpM;
        cmd.carSteerRadiusM     = optTacticalCmd->carSteerRadiusM;
    }

    using namespace street_perf;
    double rayTime=0,sweepTime=0;
    int rays=0,sweeps=0;
    const auto begin=enabled?Clock::now():Clock::time_point{};
    if (++m_probeGen == 0) {
        for (auto& e : m_probeMemo) e.gen = 0;
        m_probeGen = 1;
    }
    const u32 curGen = m_probeGen;
    auto probe = [&](glm::vec3 a, glm::vec3 b, float length, float height) -> cybr::motion::RayHit {
        auto bits = [](float f) { uint32_t k; std::memcpy(&k, &f, 4); return k; };
        uint32_t hash = bits(length) ^ bits(height);
        for (int k = 0; k < 3; ++k) hash = (hash * 16777619u ^ bits(a[k])) * 16777619u ^ bits(b[k]);
        hash ^= hash >> 16; hash *= 0x85ebca6bu; hash ^= hash >> 13;
        auto& record = m_probeMemo[hash & 511u];
        if (record.gen == curGen && record.a == a && record.b == b && record.length == length && record.height == height) {
            return record.value;
        }
        const auto t = enabled ? Clock::now() : Clock::time_point{};
        PhysicsRayHit h = (height >= 0.0f)
            ? physics.sweepCamera(scene, a, b, length, height)
            : physics.raycast(scene, a, b, length, true, nullptr, 0, false, false, true, b.y < -.9999f);
        if (enabled) {
            if (height >= 0.0f) { ++sweeps; sweepTime += elapsed(t, Clock::now()); }
            else { ++rays; rayTime += elapsed(t, Clock::now()); }
        }
        record.a = a;
        record.b = b;
        record.length = length;
        record.height = height;
        record.value = cybr::motion::RayHit{h.hit, h.distance, h.point, h.normal, h.doorIndex >= 0, h.penetration};
        record.gen = curGen;
        return record.value;
    };
    cybr::motion::StaticRaycastFn rayFn = [&](const glm::vec3& origin, const glm::vec3& dir, float maxDist) -> cybr::motion::RayHit {
        return probe(origin, dir, maxDist, -1.0f);
    };
    rayFn.capsule = probe;

    if (!m_session.update(dt, cmd, rayFn, m_poseScratch)) {
        AETHER_WARN("ActiveRagdoll", "cybr::motion update failed: %s", m_session.lastError().c_str());
        return false;
    }

    if(enabled){
        append("poseSim",elapsed(begin,Clock::now()));
        append("motionRay",rayTime);append("motionSweep",sweepTime);
        append("poseRayCount",rays);append("poseSweepCount",sweeps);
    }
    const std::size_t n = std::min(skel.joints.size(), m_poseScratch.joints.size());
    for (std::size_t i = 0; i < n; ++i) {
        skel.joints[i].localTranslation = m_poseScratch.joints[i].localTranslation;
        skel.joints[i].localRotation    = m_poseScratch.joints[i].localRotation;
        skel.joints[i].localScale       = m_poseScratch.joints[i].localScale;
    }

    outPelvisPosAether = m_poseScratch.pelvisWorld;
    outHeadPosAether   = m_poseScratch.headWorld;
    outYawRad          = m_poseScratch.pelvisYawRad;

    skel.externalPoseMode = true;
    glm::mat4 rootM = glm::translate(glm::mat4(1.0f), m_poseScratch.rootOriginWorld);
    scene.setCharacterRootTransform(skeletonId, rootM, !outFirstPose);
    scene.markCharacterSkeletonDirty(skeletonId);
    outFirstPose = false;
    return true;
}

bool ActiveRagdollBridge::stepHeadless(
    Scene& scene,
    const PhysicsWorld& physics,
    f32 vTgt,
    f32 wzTgt,
    bool jumpPressed,
    f32 dt,
    glm::vec3& outPelvisPosAether,
    glm::vec3& outHeadPosAether,
    f32& outYawRad,
    const glm::vec3* optLookDirWorld,
    f32 vyTgt,
    bool useZeroRootPolicy,
    const cybr::motion::WeaponCommand* optWeaponCmd,
    bool slidePressed,
    f32 rigLegScale,
    bool crouchHeld,
    bool sprint,
    bool enableParkour,
    const TacticalBridgeCommand* optTacticalCmd)
{
    if (!m_session.isRunning()) return false;

    testAetherProjectiles(scene);

    cybr::motion::MotionCommand cmd{};
    cmd.forwardSpeedMps   = vTgt;
    cmd.lateralSpeedMps   = vyTgt;
    cmd.yawRateRadSec     = wzTgt;
    cmd.sprint            = sprint;
    cmd.jumpPressed       = jumpPressed;
    cmd.slidePressed      = slidePressed;
    cmd.crouchHeld        = crouchHeld;
    cmd.allowKo           = true;
    cmd.enableParkour     = enableParkour;
    cmd.useZeroRootPolicy = useZeroRootPolicy;
    if (optLookDirWorld != nullptr && glm::length(*optLookDirWorld) > 1e-4f) {
        cmd.enableLookAt = true;
        cmd.lookDirWorld = glm::normalize(*optLookDirWorld);
        cmd.lookAtWeight = 0.55f;
    }
    if (optWeaponCmd != nullptr) {
        cmd.weapon = *optWeaponCmd;
    }
    if (optTacticalCmd != nullptr) {
        cmd.coverMode           = optTacticalCmd->coverMode;
        cmd.tacticalAction      = optTacticalCmd->tacticalAction;
        cmd.actionPhase01       = optTacticalCmd->actionPhase01;
        cmd.hasInteractTarget   = optTacticalCmd->hasInteractTarget;
        cmd.interactTargetW     = optTacticalCmd->interactTargetW;
        cmd.interactYawRad      = optTacticalCmd->interactYawRad;
        cmd.steerWheelRad       = optTacticalCmd->steerWheelRad;
        cmd.charCapsuleR        = optTacticalCmd->charCapsuleR;
        cmd.charPelvisToCrownM  = optTacticalCmd->charPelvisToCrownM;
        cmd.coverCornerLeanLatM = optTacticalCmd->coverCornerLeanLatM;
        cmd.carDoorHingeOffFwdM = optTacticalCmd->carDoorHingeOffFwdM;
        cmd.carDoorHingeOffLatM = optTacticalCmd->carDoorHingeOffLatM;
        cmd.carDoorLenM         = optTacticalCmd->carDoorLenM;
        cmd.carDoorMaxOpenRad   = optTacticalCmd->carDoorMaxOpenRad;
        cmd.carRoofRailRelY     = optTacticalCmd->carRoofRailRelY;
        cmd.carSteerOffFwdM     = optTacticalCmd->carSteerOffFwdM;
        cmd.carSteerOffUpM      = optTacticalCmd->carSteerOffUpM;
        cmd.carSteerRadiusM     = optTacticalCmd->carSteerRadiusM;
    }

    // The collision world is immutable during this one session update.
    // Identical ground, stride and ledge probes can recur across 50 Hz substeps.
    struct Probe {glm::vec3 a,b;float length,height;cybr::motion::RayHit value;};
    struct Memo {
        Probe entries[512];
        bool used[512]{};
    };
    Memo memo;
    auto probe=[&](glm::vec3 a,glm::vec3 b,float length,float height){
        auto bits=[](float f){uint32_t k;std::memcpy(&k,&f,4);return k;};
        uint32_t hash=bits(length)^bits(height);
        for(int k=0;k<3;++k)hash=(hash*16777619u^bits(a[k]))*16777619u^bits(b[k]);
        hash^=hash>>16;hash*=0x85ebca6bu;hash^=hash>>13;
        auto index=hash&511u;
        auto& record=memo.entries[index];
        if(memo.used[index] && record.a==a && record.b==b && record.length==length && record.height==height)
            return record.value;
        const auto h=height>=0 ? physics.sweepCamera(scene,a,b,length,height) :
            physics.raycast(scene,a,b,length,true,nullptr,0,false,false,true,b.y<-.9999f);
        memo.used[index]=true;
        record={a,b,length,height,{h.hit,h.distance,h.point,h.normal,h.doorIndex>=0,h.penetration}};
        return record.value;
    };
    cybr::motion::StaticRaycastFn rayFn = [&](const glm::vec3& a,const glm::vec3& b,float dist){
        return probe(a,b,dist,-1.f);
    };
    rayFn.capsule=probe;
    if (!m_session.update(dt, cmd, rayFn, m_poseScratch)) {
        AETHER_WARN("ActiveRagdoll", "cybr::motion headless update failed: %s", m_session.lastError().c_str());
        return false;
    }

    const auto& pose = m_session.latestBodyPose();
    if (pose.valid) {
        // Mirror Retargeter's exact upright-weighted legScale height mapping for bit-for-bit parity with Vulkan runs
        glm::vec3 pelvisUp = pose.rot[0] * glm::vec3(0.0f, 1.0f, 0.0f);
        f32 upWeight = std::clamp(pelvisUp.y, 0.0f, 1.0f);
        f32 heightScale = 1.0f + (rigLegScale - 1.0f) * upWeight;
        f32 localHipsY = std::max(0.06f, (pose.pos[0].y - pose.floorY) * heightScale);
        outPelvisPosAether = glm::vec3(pose.pos[0].x, pose.floorY + localHipsY, pose.pos[0].z);
        outHeadPosAether   = pose.pos[static_cast<int>(cybr::motion::BodyId::Head)]
                           + glm::vec3(0.0f, (rigLegScale - 1.0f) * 0.9475f * upWeight, 0.0f);
        glm::vec3 pelvisFwd = pose.rot[0] * glm::vec3(0.0f, 0.0f, 1.0f);
        if (std::hypot(pelvisFwd.x, pelvisFwd.z) > 0.15f) {
            outYawRad = std::atan2(pelvisFwd.x, pelvisFwd.z);
        }
    }
    return true;
}

} // namespace aether
