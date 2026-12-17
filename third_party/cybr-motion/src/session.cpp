#include "cybr_motion/session.hpp"

#include <algorithm>
#include <cmath>

namespace cybr::motion {

bool MotionSession::start(const glm::vec3& spawnPosYUp, float spawnYawRad, const WorkerLaunchConfig& cfg) {
    shutdown();
    m_retargeter.resetSmoothing();
    m_lastError.clear();

    if (cfg.backendMode == BackendMode::NativeCpp) {
        if (m_native.start(spawnPosYUp, spawnYawRad, cfg)) {
            m_activeBackend = BackendMode::NativeCpp;
            return true;
        }
        m_lastError = m_native.lastError();
        return false;
    }

    if (cfg.backendMode == BackendMode::PythonIpc) {
        if (m_client.start(spawnPosYUp, spawnYawRad, cfg)) {
            m_activeBackend = BackendMode::PythonIpc;
            return true;
        }
        m_lastError = m_client.lastError();
        return false;
    }

    // BackendMode::Auto — prefer ultra-fast zero-Python NativeCpp, seamlessly falling back to PythonIpc
    if (m_native.start(spawnPosYUp, spawnYawRad, cfg)) {
        m_activeBackend = BackendMode::NativeCpp;
        return true;
    }
    const std::string nativeErr = m_native.lastError();
    if (m_client.start(spawnPosYUp, spawnYawRad, cfg)) {
        m_activeBackend = BackendMode::PythonIpc;
        return true;
    }
    m_lastError = "NativeCpp failed (" + nativeErr + "); PythonIpc fallback failed (" + m_client.lastError() + ")";
    return false;
}

void MotionSession::shutdown() {
    m_native.shutdown();
    m_client.shutdown();
    m_retargeter.resetSmoothing();
}

bool MotionSession::isRunning() const {
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.isRunning() : m_client.isRunning();
}

uint32_t MotionSession::workerPid() const {
    return (m_activeBackend == BackendMode::PythonIpc) ? m_client.workerPid() : 0u;
}

const std::string& MotionSession::lastError() const {
    if (!m_lastError.empty()) return m_lastError;
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.lastError() : m_client.lastError();
}

double MotionSession::lastStepMs() const {
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.lastStepMs() : 0.0;
}

double MotionSession::lastExtFzN() const {
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.lastExtFzN() : 0.0;
}

int MotionSession::mujocoVersion() const {
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.mujocoVersion() : 0;
}

const Telemetry& MotionSession::telemetry() const {
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.telemetry() : m_client.telemetry();
}

const BodyPoseSnapshot& MotionSession::latestBodyPose() const {
    return (m_activeBackend == BackendMode::NativeCpp) ? m_native.latestPose() : m_client.latestPose();
}

void MotionSession::bindSkeleton(const std::string& skeletonName, const std::vector<SkeletonJointDesc>& joints) {
    m_retargeter.bindSkeleton(skeletonName, joints);
}

void MotionSession::resetPose(const glm::vec3& posYUp, float yawRad) {
    if (m_activeBackend == BackendMode::NativeCpp) m_native.resetPose(posYUp, yawRad);
    else m_client.resetPose(posYUp, yawRad);
    m_retargeter.resetSmoothing();
}

void MotionSession::queueImpulse(int32_t bodyIdx, const glm::vec3& forceYUp, bool isKoHit, float durationSec) {
    if (m_activeBackend == BackendMode::NativeCpp) m_native.queueImpulse(bodyIdx, forceYUp, isKoHit, durationSec);
    else m_client.queueImpulse(bodyIdx, forceYUp, isKoHit, durationSec);
}

ProjectileImpact MotionSession::testProjectileImpact(const ProjectileSphere& sphere) {
    ProjectileImpact res{};
    const auto& pose = latestBodyPose();
    if (!pose.valid) return res;

    float spd = glm::length(sphere.velocity);
    if (!std::isfinite(spd) || spd < 2.2f) return res;

    // True full-body anatomical capsule segments covering ALL 19 bodies (head, spine, arms, forearms, hands, thighs, shins, feet!)
    struct CapsuleSeg {
        BodyId a;
        BodyId b;
        float  radius;
    };
    static constexpr CapsuleSeg kCapsules[] = {
        {BodyId::Head,      BodyId::Neck,      0.115f},
        {BodyId::Thorax,    BodyId::Neck,      0.145f},
        {BodyId::Pelvis,    BodyId::Lumbar,    0.135f},
        {BodyId::Lumbar,    BodyId::Thorax,    0.140f},
        {BodyId::LUpperArm, BodyId::LForearm,  0.062f},
        {BodyId::LForearm,  BodyId::LHand,     0.052f},
        {BodyId::RUpperArm, BodyId::RForearm,  0.062f},
        {BodyId::RForearm,  BodyId::RHand,     0.052f},
        {BodyId::LThigh,    BodyId::LShin,     0.082f},
        {BodyId::LShin,     BodyId::LFoot,     0.064f},
        {BodyId::LFoot,     BodyId::LToes,     0.055f},
        {BodyId::RThigh,    BodyId::RShin,     0.082f},
        {BodyId::RShin,     BodyId::RFoot,     0.064f},
        {BodyId::RFoot,     BodyId::RToes,     0.055f},
    };

    float bestPen = -1.0f;
    int32_t bestBody = -1;
    glm::vec3 bestClosest(0.0f);
    float bestHitRad = 0.0f;
    for (const auto& cap : kCapsules) {
        const glm::vec3 pA = pose.pos[static_cast<int>(cap.a)];
        const glm::vec3 pB = pose.pos[static_cast<int>(cap.b)];
        const glm::vec3 ab = pB - pA;
        const float ab2 = glm::dot(ab, ab);
        const float t = (ab2 > 1e-6f) ? std::clamp(glm::dot(sphere.position - pA, ab) / ab2, 0.0f, 1.0f) : 0.0f;
        const glm::vec3 closest = pA + t * ab;
        const float dist = glm::length(sphere.position - closest);
        const float hitRad = sphere.radius + cap.radius;
        if (dist < hitRad && (hitRad - dist) > bestPen) {
            bestPen     = hitRad - dist;
            bestBody    = static_cast<int32_t>((t < 0.5f) ? cap.a : cap.b);
            bestClosest = closest;
            bestHitRad  = hitRad;
        }
    }

    if (bestBody >= 0) {
        glm::vec3 dir = sphere.velocity / spd;
        float impN = std::clamp(sphere.massKg * spd * 38.0f, 380.0f, 1150.0f);
        bool ko = (impN >= 860.0f);
        glm::vec3 fWorld = dir * impN + glm::vec3(0.0f, 90.0f, 0.0f);
        queueImpulse(bestBody, fWorld, ko, 0.14f);

        glm::vec3 diff = sphere.position - bestClosest;
        float dist = glm::length(diff);
        glm::vec3 nOut = (dist > 1e-4f) ? (diff / dist) : -dir;
        res.hit               = true;
        res.bodyIdx           = bestBody;
        res.impulseN          = impN;
        res.triggersKo        = ko;
        res.forceWorld        = fWorld;
        res.bounceVelocity    = glm::reflect(sphere.velocity, nOut) * 0.45f;
        res.separatedPosition = bestClosest + nOut * (bestHitRad + 0.04f);
    }
    return res;
}

bool MotionSession::update(
    float dt,
    const MotionCommand& cmd,
    const StaticRaycastFn& raycast,
    RetargetedPose& outPose)
{
    if (m_activeBackend == BackendMode::NativeCpp) {
        const StaticRaycastFn* rayPtr = raycast ? &raycast : nullptr;
        TerrainSample terrain = m_native.needsTerrainQuery(dt, cmd, rayPtr != nullptr)
            ? m_native.queryWorldTerrain(raycast)
            : m_native.defaultTerrainSample();
        BodyPoseSnapshot interp{};
        if (!m_native.step(dt, cmd, terrain, interp, rayPtr)) return false;
        if (!m_retargeter.isBound()) return true;
        return m_retargeter.retarget(interp, telemetry(), cmd, m_retargetCfg, outPose, dt);
    }
    TerrainSample terrain = m_client.queryWorldTerrain(raycast);
    return updateWithTerrain(dt, cmd, terrain, outPose);
}

bool MotionSession::updateWithTerrain(
    float dt,
    const MotionCommand& cmd,
    const TerrainSample& terrain,
    RetargetedPose& outPose)
{
    BodyPoseSnapshot interp{};
    bool ok = (m_activeBackend == BackendMode::NativeCpp)
        ? m_native.step(dt, cmd, terrain, interp)
        : m_client.step(dt, cmd, terrain, interp);
    if (!ok) return false;
    if (!m_retargeter.isBound()) return true;
    return m_retargeter.retarget(interp, telemetry(), cmd, m_retargetCfg, outPose, dt);
}

} // namespace cybr::motion
