#include "cybr_motion/retargeter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

namespace cybr::motion {

namespace {

std::string toLowerCopy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

float smoothstep01(float edge0, float edge1, float x) {
    if (std::abs(edge1 - edge0) < 1e-5f) return (x >= edge1) ? 1.0f : 0.0f;
    float t = std::clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

int32_t HumanoidRetargeter::matchBodyIndex(const std::string& rawName, bool& isSpine1, bool& isLClav, bool& isRClav) {
    isSpine1 = false;
    isLClav = false;
    isRClav = false;
    std::string n = toLowerCopy(rawName);
    if (auto pos = n.rfind(':'); pos != std::string::npos) {
        n = n.substr(pos + 1);
    }

    if (n == "hips" || n == "pelvis" || n == "root_hips") return static_cast<int32_t>(BodyId::Pelvis);
    if (n == "spine" || n == "lumbar" || n == "spine_01") return static_cast<int32_t>(BodyId::Lumbar);
    if (n == "spine1" || n == "spine_02") { isSpine1 = true; return -1; }
    if (n == "spine2" || n == "spine_03" || n == "chest" || n == "upperchest" || n == "thorax") return static_cast<int32_t>(BodyId::Thorax);
    if (n == "neck" || n == "neck_01") return static_cast<int32_t>(BodyId::Neck);
    if (n == "head") return static_cast<int32_t>(BodyId::Head);

    if (n == "leftshoulder" || n == "clavicle_l" || n == "l_clavicle") { isLClav = true; return -1; }
    if (n == "rightshoulder" || n == "clavicle_r" || n == "r_clavicle") { isRClav = true; return -1; }

    if (n == "leftarm" || n == "l_upperarm" || n == "l_upper_arm" || n == "upperarm_l") return static_cast<int32_t>(BodyId::LUpperArm);
    if (n == "leftforearm" || n == "l_forearm" || n == "lowerarm_l") return static_cast<int32_t>(BodyId::LForearm);
    if (n == "lefthand" || n == "l_hand" || n == "hand_l") return static_cast<int32_t>(BodyId::LHand);

    if (n == "rightarm" || n == "r_upperarm" || n == "r_upper_arm" || n == "upperarm_r") return static_cast<int32_t>(BodyId::RUpperArm);
    if (n == "rightforearm" || n == "r_forearm" || n == "lowerarm_r") return static_cast<int32_t>(BodyId::RForearm);
    if (n == "righthand" || n == "r_hand" || n == "hand_r") return static_cast<int32_t>(BodyId::RHand);

    if (n == "leftupleg" || n == "l_thigh" || n == "thigh_l") return static_cast<int32_t>(BodyId::LThigh);
    if (n == "leftleg" || n == "l_shin" || n == "calf_l") return static_cast<int32_t>(BodyId::LShin);
    if (n == "leftfoot" || n == "l_foot" || n == "foot_l") return static_cast<int32_t>(BodyId::LFoot);
    if (n == "lefttoebase" || n == "l_toes" || n == "ball_l") return static_cast<int32_t>(BodyId::LToes);

    if (n == "rightupleg" || n == "r_thigh" || n == "thigh_r") return static_cast<int32_t>(BodyId::RThigh);
    if (n == "rightleg" || n == "r_shin" || n == "calf_r") return static_cast<int32_t>(BodyId::RShin);
    if (n == "rightfoot" || n == "r_foot" || n == "foot_r") return static_cast<int32_t>(BodyId::RFoot);
    if (n == "righttoebase" || n == "r_toes" || n == "ball_r") return static_cast<int32_t>(BodyId::RToes);
    return -1;
}

void HumanoidRetargeter::resetSmoothing() {
    m_groundLiftSmooth = 0.0f;
    m_lookYawSmooth    = 0.0f;
    m_lookPitchSmooth  = 0.0f;
    m_lFootLocked      = false;
    m_rFootLocked      = false;
    m_lFootLockXZ      = glm::vec2(0.0f);
    m_rFootLockXZ      = glm::vec2(0.0f);
    m_lFootLockW       = 0.0f;
    m_rFootLockW       = 0.0f;
    m_vcrSmoothInit    = false;
    m_lumbarRotSmooth  = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    m_thoraxRotSmooth  = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    m_neckRotSmooth    = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    m_headRotSmooth    = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

void HumanoidRetargeter::bindSkeleton(const std::string& skeletonName, const std::vector<SkeletonJointDesc>& joints) {
    m_skeletonName = skeletonName;
    m_bindJoints = joints;
    const std::size_t n = joints.size();
    m_jointToBody.assign(n, -1);
    m_bindWorldRot.assign(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    m_calibRot.assign(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    m_topoOrder.clear();
    m_topoOrder.reserve(n);

    m_hipsIdx = m_spine1Idx = m_neckIdx = m_headIdx = -1;
    m_lClavIdx = m_rClavIdx = -1;
    m_lThighIdx = m_lShinIdx = m_lFootIdx = m_lToeIdx = -1;
    m_rThighIdx = m_rShinIdx = m_rFootIdx = m_rToeIdx = -1;
    m_mappedCount = 0;
    resetSmoothing();

    if (n == 0) {
        m_bound = false;
        return;
    }

    // 1. Topological order (parents before children) & bind-pose world transforms
    std::vector<uint8_t> visited(n, 0);
    std::vector<glm::mat4> bindWorld(n, glm::mat4(1.0f));
    auto visit = [&](auto& self, std::size_t idx) -> void {
        if (visited[idx]) return;
        const SkeletonJointDesc& j = joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.bindTranslation)
                        * glm::mat4_cast(j.bindRotation)
                        * glm::scale(glm::mat4(1.0f), j.bindScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n && static_cast<std::size_t>(j.parentIndex) != idx) {
            self(self, static_cast<std::size_t>(j.parentIndex));
            bindWorld[idx] = bindWorld[static_cast<std::size_t>(j.parentIndex)] * local;
        } else {
            bindWorld[idx] = local;
        }
        glm::mat3 r3(bindWorld[idx]);
        for (int c = 0; c < 3; ++c) {
            float len = glm::length(r3[c]);
            if (len > 1e-6f) r3[c] /= len;
        }
        m_bindWorldRot[idx] = glm::normalize(glm::quat_cast(r3));
        m_topoOrder.push_back(static_cast<uint32_t>(idx));
        visited[idx] = 1;
    };
    for (std::size_t i = 0; i < n; ++i) visit(visit, i);

    // 2. Map skeleton joints -> 19 CYBR MOTION anatomical bodies
    std::array<int32_t, kNumBodies> bodyToJoint{};
    bodyToJoint.fill(-1);
    for (std::size_t i = 0; i < n; ++i) {
        bool isSp1 = false, isLC = false, isRC = false;
        int32_t mb = matchBodyIndex(joints[i].name, isSp1, isLC, isRC);
        if (isSp1) m_spine1Idx = static_cast<int32_t>(i);
        if (isLC)  m_lClavIdx  = static_cast<int32_t>(i);
        if (isRC)  m_rClavIdx  = static_cast<int32_t>(i);
        if (mb >= 0 && bodyToJoint[mb] < 0) {
            m_jointToBody[i] = mb;
            bodyToJoint[mb] = static_cast<int32_t>(i);
            ++m_mappedCount;
        }
    }

    m_hipsIdx   = bodyToJoint[static_cast<int>(BodyId::Pelvis)];
    m_neckIdx   = bodyToJoint[static_cast<int>(BodyId::Neck)];
    m_headIdx   = bodyToJoint[static_cast<int>(BodyId::Head)];
    m_lThighIdx = bodyToJoint[static_cast<int>(BodyId::LThigh)];
    m_lShinIdx  = bodyToJoint[static_cast<int>(BodyId::LShin)];
    m_lFootIdx  = bodyToJoint[static_cast<int>(BodyId::LFoot)];
    m_lToeIdx   = bodyToJoint[static_cast<int>(BodyId::LToes)];
    m_rThighIdx = bodyToJoint[static_cast<int>(BodyId::RThigh)];
    m_rShinIdx  = bodyToJoint[static_cast<int>(BodyId::RShin)];
    m_rFootIdx  = bodyToJoint[static_cast<int>(BodyId::RFoot)];
    m_rToeIdx   = bodyToJoint[static_cast<int>(BodyId::RToes)];

    // 3. True 2-axis orthonormal A-pose / T-pose -> MuJoCo neutral (-Y down, +Z forward) calibration
    //    Eliminates bind-pose roll/twist distortion on Mixamo / Unreal / Blender Rigify skeletons!
    auto calibrateLimbFrame = [&](BodyId parentBody, BodyId childBody, BodyId grandChildBody, bool isArm) {
        int32_t pj = bodyToJoint[static_cast<int>(parentBody)];
        int32_t cj = bodyToJoint[static_cast<int>(childBody)];
        if (pj < 0 || cj < 0) return;
        glm::vec3 d1 = glm::vec3(bindWorld[cj][3]) - glm::vec3(bindWorld[pj][3]);
        if (glm::length(d1) <= 0.04f) return;
        glm::quat qAxis = shortestArcQuat(d1, glm::vec3(0.0f, -1.0f, 0.0f));
        // Secondary twist alignment ONLY when skeleton bind pose has a genuine anatomical bend (>25 deg);
        // on clean standing A-pose / T-pose limbs (<25 deg), pure shortestArcQuat preserves zero axial twist!
        int32_t gj = (grandChildBody != parentBody) ? bodyToJoint[static_cast<int>(grandChildBody)] : -1;
        if (gj >= 0) {
            glm::vec3 d2 = glm::vec3(bindWorld[gj][3]) - glm::vec3(bindWorld[cj][3]);
            float l1 = glm::length(d1);
            float l2 = glm::length(d2);
            if (l1 > 0.04f && l2 > 0.04f) {
                glm::vec3 u1 = d1 / l1;
                glm::vec3 u2 = d2 / l2;
                glm::vec3 bendN = glm::cross(u1, u2);
                float sinBend = glm::length(bendN);
                // Require >25 deg real elbow/knee bend (sin(25 deg) ~= 0.42) so straight A-pose limbs never get twisted sideways!
                if (sinBend > 0.42f) {
                    glm::vec3 rotN = qAxis * (bendN / sinBend);
                    rotN.y = 0.0f;
                    if (glm::length(rotN) > 0.25f) {
                        rotN = glm::normalize(rotN);
                        glm::vec3 idealN = isArm ? glm::vec3(-1.0f, 0.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                        if (glm::dot(rotN, idealN) < 0.0f) rotN = -rotN;
                        if (glm::dot(rotN, idealN) > 0.72f) {
                            glm::quat qTwist = shortestArcQuat(rotN, idealN);
                            qAxis = glm::normalize(qTwist * qAxis);
                        }
                    }
                }
            }
        }
        m_calibRot[pj] = qAxis;
    };
    calibrateLimbFrame(BodyId::LUpperArm, BodyId::LForearm, BodyId::LHand, true);
    calibrateLimbFrame(BodyId::LForearm,  BodyId::LHand,    BodyId::LForearm, true);
    calibrateLimbFrame(BodyId::RUpperArm, BodyId::RForearm, BodyId::RHand, true);
    calibrateLimbFrame(BodyId::RForearm,  BodyId::RHand,    BodyId::RForearm, true);
    if (bodyToJoint[static_cast<int>(BodyId::LHand)] >= 0 && bodyToJoint[static_cast<int>(BodyId::LForearm)] >= 0) {
        m_calibRot[bodyToJoint[static_cast<int>(BodyId::LHand)]] = m_calibRot[bodyToJoint[static_cast<int>(BodyId::LForearm)]];
    }
    if (bodyToJoint[static_cast<int>(BodyId::RHand)] >= 0 && bodyToJoint[static_cast<int>(BodyId::RForearm)] >= 0) {
        m_calibRot[bodyToJoint[static_cast<int>(BodyId::RHand)]] = m_calibRot[bodyToJoint[static_cast<int>(BodyId::RForearm)]];
    }
    calibrateLimbFrame(BodyId::LThigh, BodyId::LShin, BodyId::LFoot, false);
    calibrateLimbFrame(BodyId::LShin,  BodyId::LFoot, BodyId::LShin, false);
    calibrateLimbFrame(BodyId::RThigh, BodyId::RShin, BodyId::RFoot, false);
    calibrateLimbFrame(BodyId::RShin,  BodyId::RFoot, BodyId::RShin, false);

    // 4. Exact bind-pose sole offset, hip height scale & Armature parent scale (fixes 0.01 cm-to-m FBX/Mixamo rigs!)
    m_footSoleOffsetY = 0.085f;
    if (m_lFootIdx >= 0 && m_rFootIdx >= 0) {
        float fY = 0.5f * (bindWorld[m_lFootIdx][3].y + bindWorld[m_rFootIdx][3].y);
        if (fY > 0.02f && fY < 0.25f) m_footSoleOffsetY = fY;
    }

    m_hipsLegScale = 1.0f;
    m_hipsParentScaleY = 1.0f;
    if (m_hipsIdx >= 0) {
        float hipsBindY = bindWorld[m_hipsIdx][3].y;
        if (hipsBindY > 0.5f && hipsBindY < 1.5f) {
            m_hipsLegScale = hipsBindY / 0.9475f;
        }
        int32_t hp = joints[m_hipsIdx].parentIndex;
        if (hp >= 0 && static_cast<std::size_t>(hp) < n) {
            float sy = glm::length(glm::vec3(bindWorld[hp][1]));
            if (sy > 1e-4f) m_hipsParentScaleY = sy;
        }
    }

    m_bound = (m_hipsIdx >= 0 && m_mappedCount >= 8);
}

void HumanoidRetargeter::solveTwoBoneLimbIK(
    const glm::vec3& hipPos,
    const glm::vec3& kneePos,
    const glm::vec3& anklePos,
    const glm::vec3& targetAnklePos,
    float blendWeight,
    glm::quat& outUpperDeltaWorld,
    glm::quat& outLowerDeltaWorld,
    const glm::vec3* optBendAxisHint)
{
    outUpperDeltaWorld = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    outLowerDeltaWorld = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);

    float w = std::clamp(blendWeight, 0.0f, 1.0f);
    if (w < 1e-4f) return;

    glm::vec3 u1 = kneePos - hipPos;
    glm::vec3 u2 = anklePos - kneePos;
    glm::vec3 vOld = anklePos - hipPos;
    glm::vec3 vNew = targetAnklePos - hipPos;

    float L1 = glm::length(u1);
    float L2 = glm::length(u2);
    float dOld = glm::length(vOld);
    float dNewRaw = glm::length(vNew);
    if (L1 < 0.05f || L2 < 0.05f || dOld < 0.05f || dNewRaw < 0.05f) return;

    // True AAA Exponential Soft-IK knee cushioning: asymptotically compresses reach above 92% of L1+L2
    // so d(kneeAngle)/d(reach) stays strictly bounded & C-infinity smooth (ELIMINATES straight-leg IK knee snapping!)
    float minD      = std::abs(L1 - L2) + 0.02f;
    float maxLen    = L1 + L2;
    float softStart = maxLen * 0.92f;
    float softSpan  = maxLen * 0.070f;
    float dNew      = std::max(dNewRaw, minD);
    if (dNew > softStart) {
        dNew = softStart + softSpan * (1.0f - std::exp(-(dNew - softStart) / softSpan));
    }
    glm::vec3 targetClamped = hipPos + (vNew / dNewRaw) * dNew;

    // Enforce true anatomical sagittal knee bend axis so nearly-straight legs NEVER buckle knock-kneed/bow-legged!
    glm::vec3 dir = vOld / dOld;
    glm::vec3 bendAxis(0.0f);
    bool haveAxis = false;
    if (optBendAxisHint != nullptr) {
        glm::vec3 proj = *optBendAxisHint - dir * glm::dot(*optBendAxisHint, dir);
        if (glm::length(proj) > 0.15f) {
            bendAxis = glm::normalize(proj);
            haveAxis = true;
        }
    }
    if (!haveAxis) {
        glm::vec3 rawB = glm::cross(u1, u2);
        float rawLen = glm::length(rawB);
        if (rawLen > 0.015f) {
            bendAxis = rawB / rawLen;
        } else {
            glm::vec3 fallback = (std::abs(dir.x) < 0.8f) ? glm::vec3(1.0f, 0.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
            bendAxis = glm::normalize(glm::cross(dir, fallback));
        }
    }

    auto clampCos = [](float c) { return std::clamp(c, -1.0f, 1.0f); };
    float cosHOld = clampCos((L1 * L1 + dOld * dOld - L2 * L2) / (2.0f * L1 * dOld));
    float cosHNew = clampCos((L1 * L1 + dNew * dNew - L2 * L2) / (2.0f * L1 * dNew));
    float deltaH = std::acos(cosHNew) - std::acos(cosHOld);

    glm::quat qAim = shortestArcQuat(vOld, targetClamped - hipPos);
    // Right-hand rule: rotating u1 around -bendAxis (= cross(u2, u1)) increases interior flexion away from vOld
    glm::quat qBend = glm::angleAxis(-deltaH, bendAxis);
    glm::quat qUpperFull = glm::normalize(qAim * qBend);

    glm::vec3 kneeNew = hipPos + qUpperFull * u1;
    glm::vec3 u2Rot = qUpperFull * u2;
    glm::vec3 u2Des = targetClamped - kneeNew;
    glm::quat qLowerExtraFull = shortestArcQuat(u2Rot, u2Des);

    glm::quat qId(1.0f, 0.0f, 0.0f, 0.0f);
    if (glm::dot(qId, qUpperFull) < 0.0f) qUpperFull = -qUpperFull;
    if (glm::dot(qId, qLowerExtraFull) < 0.0f) qLowerExtraFull = -qLowerExtraFull;

    outUpperDeltaWorld = glm::normalize(glm::slerp(qId, qUpperFull, w));
    glm::quat qLowerExtra = glm::normalize(glm::slerp(qId, qLowerExtraFull, w));
    outLowerDeltaWorld = glm::normalize(qLowerExtra * outUpperDeltaWorld);
}

bool HumanoidRetargeter::retarget(
    const BodyPoseSnapshot& pose,
    const Telemetry& telemetry,
    const MotionCommand& cmd,
    const RetargetConfig& cfg,
    RetargetedPose& outPose,
    float dt)
{
    if (!m_bound || !pose.valid) return false;
    const float safeDt = (std::isfinite(dt) && dt > 1e-4f) ? std::clamp(dt, 1e-4f, 0.1f) : 0.02f;
    auto expAlpha = [&](float tauSec) -> float {
        return 1.0f - std::exp(-safeDt / std::max(tauSec, 1e-4f));
    };
    const std::size_t n = m_bindJoints.size();
    outPose.joints.resize(n);

    // 1. Upright-weighted pelvis height scaling so feet plant cleanly when standing AND body rests flush when KO!
    glm::vec3 pelvisUp = pose.rot[0] * glm::vec3(0.0f, 1.0f, 0.0f);
    float upWeight = std::clamp(pelvisUp.y, 0.0f, 1.0f);
    float heightScale = 1.0f + (m_hipsLegScale - 1.0f) * upWeight;
    float localHipsY = std::max(0.06f, (pose.pos[0].y - pose.floorY) * heightScale);

    outPose.rootOriginWorld = glm::vec3(pose.pos[0].x, pose.floorY, pose.pos[0].z);
    outPose.pelvisWorld = glm::vec3(pose.pos[0].x, pose.floorY + localHipsY, pose.pos[0].z);
    outPose.headWorld = pose.pos[static_cast<int>(BodyId::Head)]
                      + glm::vec3(0.0f, (m_hipsLegScale - 1.0f) * 0.9475f * upWeight, 0.0f);
    glm::vec3 pelvisFwd = pose.rot[0] * glm::vec3(0.0f, 0.0f, 1.0f);
    if (std::hypot(pelvisFwd.x, pelvisFwd.z) > 0.15f) {
        outPose.pelvisYawRad = std::atan2(pelvisFwd.x, pelvisFwd.z);
    }

    // 2. Initialize all joints to bind pose (preserves fingers, toes, facial attachments & bone scales)
    for (std::size_t i = 0; i < n; ++i) {
        outPose.joints[i].localTranslation = m_bindJoints[i].bindTranslation;
        outPose.joints[i].localRotation    = m_bindJoints[i].bindRotation;
        outPose.joints[i].localScale       = m_bindJoints[i].bindScale;
    }

    // 3. Optional subtle clamped Neck + Head gaze look-at delta (fades out cleanly during stagger/KO/getup)
    glm::quat qNeckLook(1.0f, 0.0f, 0.0f, 0.0f);
    glm::quat qHeadLook(1.0f, 0.0f, 0.0f, 0.0f);
    if (cfg.enableHeadLookAt && cmd.enableLookAt && !telemetry.isKo && !telemetry.isGetup) {
        float lookEn = smoothstep01(0.75f, 0.95f, upWeight)
                     * smoothstep01(0.72f, 0.95f, telemetry.balanceIntegrity)
                     * std::clamp(cmd.lookAtWeight, 0.0f, 1.0f);
        float lookLen = glm::length(cmd.lookDirWorld);
        if (lookEn > 0.01f && lookLen > 1e-4f) {
            glm::vec3 desiredDir = cmd.lookDirWorld / lookLen;
            glm::vec3 thFwd = pose.rot[static_cast<int>(BodyId::Thorax)] * glm::vec3(0.0f, 0.0f, 1.0f);
            float thYaw = std::atan2(thFwd.x, thFwd.z);
            float desYaw = std::atan2(desiredDir.x, desiredDir.z);
            float relYaw = desYaw - thYaw;
            while (relYaw >  glm::pi<float>()) relYaw -= glm::two_pi<float>();
            while (relYaw < -glm::pi<float>()) relYaw += glm::two_pi<float>();
            // Only track forward-hemisphere targets so head doesn't twist awkwardly when camera orbits behind
            float frontMask = smoothstep01(glm::radians(115.0f), glm::radians(55.0f), std::abs(relYaw));
            // Bug #10A Fix: Prevent double head-yaw stacking when controller gaze-first turn lead is also active!
            glm::vec3 headFwd = pose.rot[static_cast<int>(BodyId::Head)] * glm::vec3(0.0f, 0.0f, 1.0f);
            float headYaw = std::atan2(headFwd.x, headFwd.z);
            float curRelHeadYaw = headYaw - thYaw;
            while (curRelHeadYaw >  glm::pi<float>()) curRelHeadYaw -= glm::two_pi<float>();
            while (curRelHeadYaw < -glm::pi<float>()) curRelHeadYaw += glm::two_pi<float>();
            float deltaYaw = desYaw - headYaw;
            while (deltaYaw >  glm::pi<float>()) deltaYaw -= glm::two_pi<float>();
            while (deltaYaw < -glm::pi<float>()) deltaYaw += glm::two_pi<float>();
            float clampedTotalYaw = std::clamp(curRelHeadYaw + deltaYaw, -cfg.maxHeadYawRad, cfg.maxHeadYawRad);
            float tgtYaw   = (clampedTotalYaw - curRelHeadYaw) * lookEn * frontMask;
            // Subtract existing head pitch so look-at doesn't double-stack with aim/stair/emote head pitch!
            float curHeadPitch = std::asin(std::clamp(headFwd.y, -0.95f, 0.95f));
            float desPitch     = std::asin(std::clamp(desiredDir.y, -0.95f, 0.95f));
            float clampedPitch = std::clamp(desPitch, -cfg.maxHeadPitchRad, cfg.maxHeadPitchRad);
            float tgtPitch     = std::clamp(clampedPitch - curHeadPitch, -cfg.maxHeadPitchRad, cfg.maxHeadPitchRad) * lookEn * frontMask;
            const float lookAlpha = expAlpha(0.09f);
            m_lookYawSmooth   += (tgtYaw   - m_lookYawSmooth)   * lookAlpha;
            m_lookPitchSmooth += (tgtPitch - m_lookPitchSmooth) * lookAlpha;
        } else {
            const float dec = std::exp(-safeDt / 0.12f);
            m_lookYawSmooth   *= dec;
            m_lookPitchSmooth *= dec;
        }
        glm::vec3 thRight = pose.rot[static_cast<int>(BodyId::Thorax)] * glm::vec3(1.0f, 0.0f, 0.0f);
        thRight.y = 0.0f;
        if (glm::length(thRight) > 1e-4f) thRight = glm::normalize(thRight);
        else thRight = glm::vec3(1.0f, 0.0f, 0.0f);
        qNeckLook = glm::angleAxis(m_lookYawSmooth * 0.40f, glm::vec3(0.0f, 1.0f, 0.0f))
                  * glm::angleAxis(-m_lookPitchSmooth * 0.35f, thRight);
        qHeadLook = glm::angleAxis(m_lookYawSmooth * 1.00f, glm::vec3(0.0f, 1.0f, 0.0f))
                  * glm::angleAxis(-m_lookPitchSmooth * 0.90f, thRight);
    } else {
        const float dec = std::exp(-safeDt / 0.09f);
        m_lookYawSmooth   *= dec;
        m_lookPitchSmooth *= dec;
    }

    // 3b. World-Horizon Vestibulo-Collic Reflex (VCR) & Upper-Body Micro-Jitter Damper
    //     Stabilizes head/neck roll & pitch toward world horizon during upright loco/jumps (eliminates drunk head bob),
    //     while passing 100% raw physics through during KO/impacts/getup and keeping reclined slides natural!
    std::array<glm::quat, kNumBodies> effRot = pose.rot;
    {
        auto safeSlerp = [](glm::quat a, glm::quat b, float t) -> glm::quat {
            if (glm::dot(a, b) < 0.0f) b = -b;
            return glm::normalize(glm::slerp(a, b, std::clamp(t, 0.0f, 1.0f)));
        };
        auto horizonLevel = [&](const glm::quat& qRaw, float weight) -> glm::quat {
            if (weight < 1e-3f) return qRaw;
            glm::vec3 f = qRaw * glm::vec3(0.0f, 0.0f, 1.0f);
            float hLen = std::hypot(f.x, f.z);
            float wSafe = weight * smoothstep01(0.15f, 0.40f, hLen);
            if (wSafe < 1e-3f) return qRaw;
            float yaw = std::atan2(f.x, f.z);
            glm::quat qHoriz = glm::angleAxis(yaw, glm::vec3(0.0f, 1.0f, 0.0f));
            return safeSlerp(qRaw, qHoriz, wSafe);
        };
        // Smooth ONLY yaw-free pitch/roll tilt so gaze & chest NEVER lag behind fast turns!
        auto extractYaw = [](const glm::quat& q, float& outMask) -> glm::quat {
            glm::vec3 f = q * glm::vec3(0.0f, 0.0f, 1.0f);
            float hLen = std::hypot(f.x, f.z);
            outMask = smoothstep01(0.18f, 0.42f, hLen);
            if (hLen < 1e-3f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            return glm::angleAxis(std::atan2(f.x, f.z), glm::vec3(0.0f, 1.0f, 0.0f));
        };

        const float soberMask = (telemetry.isKo || telemetry.isGetup)
            ? 0.0f
            : smoothstep01(0.70f, 0.92f, upWeight) * smoothstep01(0.65f, 0.92f, telemetry.balanceIntegrity);
        // Zero VCR interference during airborne flips, jumps, and parkour so raw MuJoCo physics shines through!
        const float dynMask = telemetry.isSliding
            ? 0.20f
            : ((!telemetry.parkourMode.empty() || telemetry.isAirborne) ? 0.0f : 1.0f);

        float mLum = 1.0f, mTho = 1.0f, mNck = 1.0f, mHd = 1.0f;
        glm::quat yLum = extractYaw(effRot[static_cast<int>(BodyId::Lumbar)], mLum);
        glm::quat yTho = extractYaw(effRot[static_cast<int>(BodyId::Thorax)], mTho);
        glm::quat yNck = extractYaw(effRot[static_cast<int>(BodyId::Neck)],   mNck);
        glm::quat yHd  = extractYaw(effRot[static_cast<int>(BodyId::Head)],   mHd);

        glm::quat qLumTgt = glm::normalize(glm::inverse(yLum) * effRot[static_cast<int>(BodyId::Lumbar)]);
        glm::quat qThoTgt = glm::normalize(glm::inverse(yTho) * effRot[static_cast<int>(BodyId::Thorax)]);
        glm::quat qNckTgt = glm::normalize(glm::inverse(yNck) * horizonLevel(effRot[static_cast<int>(BodyId::Neck)], 0.22f * soberMask * dynMask));
        glm::quat qHdTgt  = glm::normalize(glm::inverse(yHd)  * horizonLevel(effRot[static_cast<int>(BodyId::Head)], 0.40f * soberMask * dynMask));

        if (!m_vcrSmoothInit || soberMask < 0.05f || dynMask < 0.05f) {
            m_lumbarRotSmooth = qLumTgt;
            m_thoraxRotSmooth = qThoTgt;
            m_neckRotSmooth   = qNckTgt;
            m_headRotSmooth   = qHdTgt;
            m_vcrSmoothInit   = true;
        } else {
            m_lumbarRotSmooth = safeSlerp(m_lumbarRotSmooth, qLumTgt, expAlpha(0.010f));
            m_thoraxRotSmooth = safeSlerp(m_thoraxRotSmooth, qThoTgt, expAlpha(0.012f));
            m_neckRotSmooth   = safeSlerp(m_neckRotSmooth,   qNckTgt, expAlpha(0.016f));
            m_headRotSmooth   = safeSlerp(m_headRotSmooth,   qHdTgt,  expAlpha(0.020f));
        }

        const float blendS = soberMask * dynMask;
        effRot[static_cast<int>(BodyId::Lumbar)] = safeSlerp(effRot[static_cast<int>(BodyId::Lumbar)], glm::normalize(yLum * m_lumbarRotSmooth), blendS * mLum);
        effRot[static_cast<int>(BodyId::Thorax)] = safeSlerp(effRot[static_cast<int>(BodyId::Thorax)], glm::normalize(yTho * m_thoraxRotSmooth), blendS * mTho);
        effRot[static_cast<int>(BodyId::Neck)]   = safeSlerp(effRot[static_cast<int>(BodyId::Neck)],   glm::normalize(yNck * m_neckRotSmooth),   blendS * mNck);
        effRot[static_cast<int>(BodyId::Head)]   = safeSlerp(effRot[static_cast<int>(BodyId::Head)],   glm::normalize(yHd  * m_headRotSmooth),   blendS * mHd);
    }

    // 4. Topological world-delta quaternion retargeting
    std::vector<glm::quat> currWorldRot(n, glm::quat(1.0f, 0.0f, 0.0f, 0.0f));
    for (uint32_t idx : m_topoOrder) {
        const SkeletonJointDesc& bd = m_bindJoints[idx];
        JointPose& jp = outPose.joints[idx];
        glm::quat parentWRot(1.0f, 0.0f, 0.0f, 0.0f);
        if (bd.parentIndex >= 0 && static_cast<std::size_t>(bd.parentIndex) < n) {
            parentWRot = currWorldRot[static_cast<std::size_t>(bd.parentIndex)];
        }

        const int32_t mb = m_jointToBody[idx];
        if (static_cast<int32_t>(idx) == m_hipsIdx) {
            // Divide by Armature parent scale so 0.01 cm-to-m Mixamo/FBX/Unreal rigs keep true meter height!
            jp.localTranslation = glm::vec3(0.0f, localHipsY / m_hipsParentScaleY, 0.0f);
            glm::quat targetW = glm::normalize(effRot[0] * m_bindWorldRot[idx]);
            jp.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else if (static_cast<int32_t>(idx) == m_spine1Idx) {
            glm::quat qL = effRot[static_cast<int>(BodyId::Lumbar)];
            glm::quat qT = effRot[static_cast<int>(BodyId::Thorax)];
            if (glm::dot(qL, qT) < 0.0f) qT = -qT;
            glm::quat qMid = glm::normalize(glm::slerp(qL, qT, 0.5f));
            glm::quat targetW = glm::normalize(qMid * m_bindWorldRot[idx]);
            jp.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else if (static_cast<int32_t>(idx) == m_lClavIdx || static_cast<int32_t>(idx) == m_rClavIdx) {
            const bool isLeft = (static_cast<int32_t>(idx) == m_lClavIdx);
            const int armB = isLeft ? static_cast<int>(BodyId::LUpperArm)
                                    : static_cast<int>(BodyId::RUpperArm);
            glm::quat qTh = effRot[static_cast<int>(BodyId::Thorax)];
            glm::quat qArm = effRot[armB];
            if (glm::dot(qTh, qArm) < 0.0f) qArm = -qArm;
            // Anatomical scapulohumeral rhythm (gated to overhead lift + subtle protraction so weapon shoulder pocket stays unchanged):
            const glm::vec3 armLocal = glm::inverse(qTh) * (qArm * glm::vec3(0.0f, -1.0f, 0.0f));
            const float elev01 = smoothstep01(0.05f, 0.95f, armLocal.y);
            const float prot01 = smoothstep01(0.25f, 0.98f, armLocal.z) * (1.0f - 0.5f * elev01);
            const float sgn = isLeft ? 1.0f : -1.0f;
            const glm::vec3 thFwd = qTh * glm::vec3(0.0f, 0.0f, 1.0f);
            const glm::vec3 thUp  = qTh * glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::quat qElev = glm::angleAxis(sgn * glm::radians(14.0f * elev01), thFwd);
            const glm::quat qProt = glm::angleAxis(-sgn * glm::radians(6.5f * prot01), thUp);
            const glm::quat qFollow = glm::normalize(glm::slerp(qTh, qArm, cfg.clavicleFollow));
            const glm::quat qClav = glm::normalize(qElev * qProt * qFollow);
            glm::quat targetW = glm::normalize(qClav * m_bindWorldRot[idx]);
            jp.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else if (mb >= 0) {
            glm::quat bodyQ = effRot[mb];
            if (static_cast<int32_t>(idx) == m_neckIdx) bodyQ = glm::normalize(qNeckLook * bodyQ);
            else if (static_cast<int32_t>(idx) == m_headIdx) bodyQ = glm::normalize(qHeadLook * bodyQ);
            glm::quat targetW = glm::normalize(bodyQ * m_calibRot[idx] * m_bindWorldRot[idx]);
            jp.localRotation = glm::normalize(glm::inverse(parentWRot) * targetW);
            currWorldRot[idx] = targetW;
        } else {
            currWorldRot[idx] = glm::normalize(parentWRot * bd.bindRotation);
        }
    }

    // 5. Evaluate local FK positions for exact sole grounding, KO floor-clip guard & 2-Bone Foot-Lock IK!
    std::vector<glm::mat4> fkWorld(n, glm::mat4(1.0f));
    auto recomputeFK = [&]() {
        for (uint32_t idx : m_topoOrder) {
            const SkeletonJointDesc& bd = m_bindJoints[idx];
            const JointPose& jp = outPose.joints[idx];
            glm::mat4 local = glm::translate(glm::mat4(1.0f), jp.localTranslation)
                            * glm::mat4_cast(jp.localRotation)
                            * glm::scale(glm::mat4(1.0f), jp.localScale);
            if (bd.parentIndex >= 0 && static_cast<std::size_t>(bd.parentIndex) < n) {
                fkWorld[idx] = fkWorld[static_cast<std::size_t>(bd.parentIndex)] * local;
            } else {
                fkWorld[idx] = local;
            }
        }
    };
    recomputeFK();

    // 6. Exact FK foot-sole grounding & KO/slide floor-clip prevention
    if (cfg.enableFloorClamp) {
        float targetLiftY = 0.0f;
        if (upWeight > 0.55f && !telemetry.isSliding) {
            float lGroundLocal = pose.leftGroundY  - pose.floorY;
            float rGroundLocal = pose.rightGroundY - pose.floorY;
            float minSoleErr = 1e9f;
            if (m_lFootIdx >= 0) minSoleErr = std::min(minSoleErr, (fkWorld[m_lFootIdx][3].y - m_footSoleOffsetY) - lGroundLocal);
            if (m_rFootIdx >= 0) minSoleErr = std::min(minSoleErr, (fkWorld[m_rFootIdx][3].y - m_footSoleOffsetY) - rGroundLocal);
            if (m_lToeIdx >= 0)  minSoleErr = std::min(minSoleErr, (fkWorld[m_lToeIdx][3].y  - 0.030f)            - lGroundLocal);
            if (m_rToeIdx >= 0)  minSoleErr = std::min(minSoleErr, (fkWorld[m_rToeIdx][3].y  - 0.030f)            - rGroundLocal);

            if (minSoleErr < 1e8f) {
                // Only pull down to floor when walking/standing; NEVER glue airborne sprint flight feet back to the floor!
                bool groundedWalk = (telemetry.totalGrfN > 50.0f) && telemetry.parkourMode.empty()
                                 && !telemetry.isAirborne && (telemetry.speed < 2.2f);
                if (minSoleErr < 0.0f) {
                    targetLiftY = -minSoleErr;
                } else if (groundedWalk && minSoleErr < 0.08f) {
                    targetLiftY = -minSoleErr;
                }
            }
        } else {
            float minBodyLocalY = 1e9f;
            for (std::size_t i = 0; i < n; ++i) {
                if (m_jointToBody[i] >= 0) {
                    minBodyLocalY = std::min(minBodyLocalY, fkWorld[i][3].y);
                }
            }
            const float floorMinY = telemetry.isSliding ? 0.030f : 0.085f;
            if (minBodyLocalY < floorMinY) {
                targetLiftY = floorMinY - minBodyLocalY;
            }
        }
        const float maxLiftY = telemetry.isSliding ? 0.07f : 0.28f;
        targetLiftY = std::clamp(targetLiftY, -0.10f, maxLiftY);
        const float liftAlpha = (targetLiftY > m_groundLiftSmooth) ? expAlpha(0.012f) : expAlpha(0.022f);
        m_groundLiftSmooth += (targetLiftY - m_groundLiftSmooth) * liftAlpha;
        if (m_hipsIdx >= 0 && std::abs(m_groundLiftSmooth) > 1e-4f) {
            const float hipsMeters = std::max(0.06f, localHipsY + m_groundLiftSmooth);
            outPose.joints[m_hipsIdx].localTranslation.y = hipsMeters / m_hipsParentScaleY;
            outPose.pelvisWorld.y = pose.floorY + hipsMeters;
            outPose.headWorld.y  += m_groundLiftSmooth;
            recomputeFK();
        }
    }

    // 7. Analytical 2-Bone Leg Foot-Lock IK (disabled during jumps, vaults, power-slides & running >= 2.35 m/s so
    //    airborne trailing feet never get yanked backward after toe-off while MuJoCo's Novacheck cadence guarantees zero-slip!)
    const float runIkMask = 1.0f - smoothstep01(1.85f, 2.35f, telemetry.speed);
    if (cfg.enableFootLockIK && runIkMask > 0.02f && upWeight > 0.72f && !telemetry.isKo && !telemetry.isGetup &&
        !telemetry.isSliding && telemetry.parkourMode.empty()) {
        const float lockFadeIn  = expAlpha(0.035f);
        const float lockFadeOut = expAlpha(0.055f);
        auto applyLegIK = [&](
            int32_t thighIdx, int32_t shinIdx, int32_t footIdx, int32_t toeIdx,
            float footGrfN, float footGroundY, const glm::vec3& footGroundNrm,
            bool& isLocked, glm::vec2& lockXZ, float& lockW)
        {
            if (thighIdx < 0 || shinIdx < 0 || footIdx < 0) return;
            glm::vec3 hipP   = glm::vec3(fkWorld[thighIdx][3]);
            glm::vec3 kneeP  = glm::vec3(fkWorld[shinIdx][3]);
            glm::vec3 ankleP = glm::vec3(fkWorld[footIdx][3]);
            glm::vec2 ankleWorldXZ(outPose.rootOriginWorld.x + ankleP.x, outPose.rootOriginWorld.z + ankleP.z);

            // Hysteresis horizontal XZ stance lock: pins planted foot in world XZ while GRF > 140 N!
            bool wantLock = isLocked ? (footGrfN > 65.0f) : (footGrfN > 140.0f);
            if (wantLock && !isLocked) {
                lockXZ = ankleWorldXZ;
                isLocked = true;
            } else if (!wantLock) {
                isLocked = false;
            }
            // Release XZ pin smoothly beyond 8.0 cm so IK removes real foot-skate without hyper-extending the knee!
            const float driftLen = glm::length(lockXZ - ankleWorldXZ);
            if (isLocked && driftLen > 0.080f) {
                lockXZ = ankleWorldXZ + ((lockXZ - ankleWorldXZ) / driftLen) * 0.080f;
            }
            lockW += ((isLocked ? 1.0f : 0.0f) - lockW) * (isLocked ? lockFadeIn : lockFadeOut);

            float plantW = smoothstep01(55.0f, 220.0f, footGrfN) * smoothstep01(0.72f, 0.90f, upWeight);
            float targetAnkleY = (footGroundY - pose.floorY) + m_footSoleOffsetY;
            float dy = targetAnkleY - ankleP.y;
            // Smooth cubic falloff across 0.16..0.28 m instead of hard cut-off (ZERO foot pop on tall steps!)
            float reachMask = 1.0f - smoothstep01(0.16f, 0.28f, std::abs(dy));
            // Smoothly blend vertical & horizontal foot-lock targets (NO hard binary `if (> 0.05f)` jump -> ZERO knee pop!)
            const float vPlantW = plantW * reachMask;
            const float xzLockEff = lockW * smoothstep01(0.72f, 0.90f, upWeight);
            float effW = std::max(vPlantW, xzLockEff * 0.78f) * runIkMask;
            if (effW < 0.015f) return;

            glm::vec3 targetAnkle = ankleP;
            const float vRel = std::clamp(vPlantW / std::max(effW, 0.12f), 0.0f, 1.0f);
            targetAnkle.y = glm::mix(ankleP.y, targetAnkleY, vRel);
            if (xzLockEff > 0.015f) {
                glm::vec2 localLockXZ(lockXZ.x - outPose.rootOriginWorld.x, lockXZ.y - outPose.rootOriginWorld.z);
                const float xzRel = std::clamp(xzLockEff / std::max(effW, 0.15f), 0.0f, 1.0f);
                targetAnkle.x = glm::mix(ankleP.x, localLockXZ.x, xzRel * 0.80f);
                targetAnkle.z = glm::mix(ankleP.z, localLockXZ.y, xzRel * 0.80f);
            }
            if (glm::length(targetAnkle - ankleP) < 0.0015f) return;

            // Anatomical sagittal knee hinge axis (+pelvisLeft in right-handed Y-up: +Z fwd, +X left, +Y up)
            glm::vec3 kneeAxisHint = pose.rot[0] * glm::vec3(1.0f, 0.0f, 0.0f);
            glm::quat qUpperDelta, qLowerDelta;
            solveTwoBoneLimbIK(hipP, kneeP, ankleP, targetAnkle, effW, qUpperDelta, qLowerDelta, &kneeAxisHint);

            int32_t thighParent = m_bindJoints[thighIdx].parentIndex;
            glm::quat thighParentW = (thighParent >= 0) ? currWorldRot[thighParent] : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            glm::quat newThighW = glm::normalize(qUpperDelta * currWorldRot[thighIdx]);
            glm::quat newShinW  = glm::normalize(qLowerDelta * currWorldRot[shinIdx]);
            glm::quat origFootW = currWorldRot[footIdx];

            outPose.joints[thighIdx].localRotation = glm::normalize(glm::inverse(thighParentW) * newThighW);
            outPose.joints[shinIdx].localRotation  = glm::normalize(glm::inverse(newThighW) * newShinW);

            // True per-foot surface normal conformance (ramps, stairs, uneven ground)
            glm::quat footTargetW = origFootW;
            if (plantW > 0.15f) {
                glm::vec3 safeN = footGroundNrm;
                if (glm::length(safeN) > 0.2f) {
                    safeN = glm::normalize(safeN);
                    if (safeN.y < 0.72f) safeN = glm::normalize(glm::vec3(safeN.x, 0.72f, safeN.z));
                    glm::quat qSurf = shortestArcQuat(glm::vec3(0.0f, 1.0f, 0.0f), safeN);
                    glm::quat qIdF(1.0f, 0.0f, 0.0f, 0.0f);
                    if (glm::dot(qIdF, qSurf) < 0.0f) qSurf = -qSurf;
                    footTargetW = glm::normalize(glm::slerp(qIdF, qSurf, 0.85f * plantW) * origFootW);
                }
            }

            // 3-Point Heel-Ball-Toe gait roll while walking forward (only during swing/transition plantW < 0.72 so stance stays flat!)
            if (telemetry.speed > 0.25f && upWeight > 0.82f && plantW < 0.72f) {
                glm::vec3 pelF = pose.rot[0] * glm::vec3(0.0f, 0.0f, 1.0f);
                pelF.y = 0.0f;
                glm::vec3 pelL = pose.rot[0] * glm::vec3(1.0f, 0.0f, 0.0f);
                pelL.y = 0.0f;
                if (glm::length(pelF) > 0.2f && glm::length(pelL) > 0.2f) {
                    pelF = glm::normalize(pelF);
                    pelL = glm::normalize(pelL);
                    const glm::vec3 pelPosLocal(0.0f, outPose.pelvisWorld.y - outPose.rootOriginWorld.y, 0.0f);
                    const float relFwd = glm::dot(targetAnkle - pelPosLocal, pelF);
                    float anklePitchRad = 0.0f;
                    float toeCounterRad = 0.0f;
                    if (relFwd > 0.08f && footGrfN < 180.0f) {
                        const float hW = smoothstep01(0.08f, 0.22f, relFwd) * (1.0f - smoothstep01(40.0f, 180.0f, footGrfN));
                        anklePitchRad = -glm::radians(6.0f * hW);
                    } else if (relFwd < -0.05f && footGrfN > 15.0f && footGrfN < 340.0f) {
                        const float pW = smoothstep01(-0.05f, -0.18f, relFwd) * (1.0f - smoothstep01(140.0f, 340.0f, footGrfN));
                        anklePitchRad = +glm::radians(8.5f * pW);
                        toeCounterRad = -glm::radians(14.0f * pW);
                    }
                    if (std::abs(anklePitchRad) > 1e-3f) {
                        const glm::quat qGaitRoll = glm::angleAxis(anklePitchRad, pelL);
                        const glm::quat footSurfDelta = glm::normalize(footTargetW * glm::inverse(origFootW));
                        footTargetW = glm::normalize(qGaitRoll * footTargetW);
                        if (toeIdx >= 0 && std::abs(toeCounterRad) > 1e-3f) {
                            // Preserve surface-normal conformance on toes while applying toe-off counter-bend!
                            const glm::quat toeOrigW = glm::normalize(footSurfDelta * currWorldRot[toeIdx]);
                            const glm::quat toeTgtW  = glm::normalize(glm::angleAxis(toeCounterRad, pelL) * toeOrigW);
                            outPose.joints[toeIdx].localRotation = glm::normalize(glm::inverse(footTargetW) * toeTgtW);
                            currWorldRot[toeIdx] = toeTgtW;
                        }
                    }
                }
            }

            outPose.joints[footIdx].localRotation  = glm::normalize(glm::inverse(newShinW) * footTargetW);

            currWorldRot[thighIdx] = newThighW;
            currWorldRot[shinIdx]  = newShinW;
            currWorldRot[footIdx]  = footTargetW;
        };

        applyLegIK(m_lThighIdx, m_lShinIdx, m_lFootIdx, m_lToeIdx, telemetry.leftFootGrfN,  pose.leftGroundY,  pose.leftGroundNormal,  m_lFootLocked, m_lFootLockXZ, m_lFootLockW);
        applyLegIK(m_rThighIdx, m_rShinIdx, m_rFootIdx, m_rToeIdx, telemetry.rightFootGrfN, pose.rightGroundY, pose.rightGroundNormal, m_rFootLocked, m_rFootLockXZ, m_rFootLockW);
        recomputeFK();
        // Final post-FootLock-IK sole floor-clip guard against actual terrain heights (never flat 0.0 on stairs/slopes!)
        if (cfg.enableFloorClamp && m_hipsIdx >= 0) {
            float lGL = pose.leftGroundY  - pose.floorY;
            float rGL = pose.rightGroundY - pose.floorY;
            float postMinErr = 1e9f;
            if (m_lFootIdx >= 0) postMinErr = std::min(postMinErr, (fkWorld[m_lFootIdx][3].y - m_footSoleOffsetY) - lGL);
            if (m_rFootIdx >= 0) postMinErr = std::min(postMinErr, (fkWorld[m_rFootIdx][3].y - m_footSoleOffsetY) - rGL);
            if (m_lToeIdx >= 0)  postMinErr = std::min(postMinErr, (fkWorld[m_lToeIdx][3].y  - 0.030f)            - lGL);
            if (m_rToeIdx >= 0)  postMinErr = std::min(postMinErr, (fkWorld[m_rToeIdx][3].y  - 0.030f)            - rGL);
            if (postMinErr < 0.0f) {
                const float extraLift = std::clamp(-postMinErr, 0.0f, 0.025f);
                m_groundLiftSmooth = std::clamp(m_groundLiftSmooth + extraLift * 0.5f, -0.10f, 0.28f);
                outPose.joints[m_hipsIdx].localTranslation.y += extraLift / m_hipsParentScaleY;
                outPose.pelvisWorld.y += extraLift;
                outPose.headWorld.y   += extraLift;
                recomputeFK();
            }
        }
    } else {
        // Decay foot lock smoothly instead of 1-frame snap-off when entering run/slide/parkour!
        const float dec = std::exp(-safeDt / 0.055f);
        m_lFootLocked = m_rFootLocked = false;
        m_lFootLockW *= dec;
        m_rFootLockW *= dec;
    }

    return true;
}

} // namespace cybr::motion
