#pragma once

#include "cybr_motion/types.hpp"

#include <string>
#include <vector>

namespace cybr::motion {

// Engine-agnostic humanoid retargeter from CYBR MOTION's 19-body anatomical rig onto ANY
// arbitrary glTF/FBX/USD humanoid skeleton (Vitruvian, Mixamo, VRM, UE5 Mannequin, custom rigs).
//
// Pipeline:
//   1. Automatic shortest-arc A-pose / T-pose -> MuJoCo neutral calibration from bind-pose bone vectors
//   2. Topological world-delta quaternion retargeting + mid-spine (Spine1) interpolation + clavicle follow
//   3. Subtle clamped Neck+Head gaze look-at tracking (fades off cleanly under stagger/KO)
//   4. Exact FK foot-sole grounding + KO floor-clip prevention
//   5. Analytical 2-bone Law-of-Cosines Thigh->Shin->Foot ground-lock IK on uneven slopes/steps!
class HumanoidRetargeter {
public:
    void bindSkeleton(const std::string& skeletonName, const std::vector<SkeletonJointDesc>& joints);
    bool isBound() const { return m_bound; }
    int  mappedBodyCount() const { return m_mappedCount; }
    float hipsLegScale() const { return m_hipsLegScale; }

    void resetSmoothing();

    bool retarget(
        const BodyPoseSnapshot& pose,
        const Telemetry& telemetry,
        const MotionCommand& cmd,
        const RetargetConfig& cfg,
        RetargetedPose& outPose,
        float dt = 0.02f);

    // Pure analytical 2-bone IK solver exposed for direct testing & reuse:
    // Rotates upper limb & lower limb joints (in local/root space) so endEffector reaches targetPos
    // while keeping the bend plane aligned with poleHintDir and guarding against hyperextension.
    static void solveTwoBoneLimbIK(
        const glm::vec3& hipPos,
        const glm::vec3& kneePos,
        const glm::vec3& anklePos,
        const glm::vec3& targetAnklePos,
        float blendWeight,
        glm::quat& outUpperDeltaWorld,
        glm::quat& outLowerDeltaWorld,
        const glm::vec3* optBendAxisHint = nullptr);

private:
    static int32_t matchBodyIndex(const std::string& rawName, bool& isSpine1, bool& isLClav, bool& isRClav);

    bool m_bound = false;
    int  m_mappedCount = 0;
    std::string m_skeletonName;
    std::vector<SkeletonJointDesc> m_bindJoints;
    std::vector<int32_t>   m_jointToBody;
    std::vector<glm::quat> m_bindWorldRot;
    std::vector<glm::quat> m_calibRot;
    std::vector<uint32_t>  m_topoOrder;

    int32_t m_hipsIdx   = -1;
    int32_t m_spine1Idx = -1;
    int32_t m_neckIdx   = -1;
    int32_t m_headIdx   = -1;
    int32_t m_lClavIdx  = -1;
    int32_t m_rClavIdx  = -1;
    int32_t m_lThighIdx = -1;
    int32_t m_lShinIdx  = -1;
    int32_t m_lFootIdx  = -1;
    int32_t m_lToeIdx   = -1;
    int32_t m_rThighIdx = -1;
    int32_t m_rShinIdx  = -1;
    int32_t m_rFootIdx  = -1;
    int32_t m_rToeIdx   = -1;

    float m_hipsLegScale      = 1.0f;
    float m_hipsParentScaleY  = 1.0f; // compensates 0.01 cm-to-m Armature root scale on Mixamo/FBX/UE rigs!
    float m_footSoleOffsetY   = 0.085f;
    float m_groundLiftSmooth  = 0.0f;
    float m_lookYawSmooth     = 0.0f;
    float m_lookPitchSmooth   = 0.0f;
    bool  m_lFootLocked       = false;
    bool  m_rFootLocked       = false;
    glm::vec2 m_lFootLockXZ{0.0f};
    glm::vec2 m_rFootLockXZ{0.0f};
    float m_lFootLockW        = 0.0f;
    float m_rFootLockW        = 0.0f;

    // World-horizon Vestibulo-Collic Reflex (VCR) & upper-body micro-jitter damper
    bool      m_vcrSmoothInit = false;
    glm::quat m_lumbarRotSmooth{1.0f, 0.0f, 0.0f, 0.0f};
    glm::quat m_thoraxRotSmooth{1.0f, 0.0f, 0.0f, 0.0f};
    glm::quat m_neckRotSmooth{1.0f, 0.0f, 0.0f, 0.0f};
    glm::quat m_headRotSmooth{1.0f, 0.0f, 0.0f, 0.0f};
};

} // namespace cybr::motion
