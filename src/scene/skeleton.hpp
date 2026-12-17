#pragma once

#include "core/types.hpp"
#include "scene/mesh.hpp"

#include <string>
#include <vector>

namespace aether {

struct Joint {
    std::string name;
    i32 parentIndex = -1;
    glm::vec3 bindTranslation{0.0f};
    glm::quat bindRotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 bindScale{1.0f};
    glm::mat4 inverseBindMatrix{1.0f};

    // Runtime evaluated pose
    glm::vec3 localTranslation{0.0f};
    glm::quat localRotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 localScale{1.0f};
    glm::mat4 worldMatrix{1.0f};
    glm::mat4 skinMatrix{1.0f};
};

enum class AnimationPath : u8 {
    Translation = 0,
    Rotation    = 1,
    Scale       = 2
};

enum class AnimationInterp : u8 {
    Linear = 0,
    Step   = 1
};

struct AnimationChannel {
    u32 targetJoint = 0;
    AnimationPath path = AnimationPath::Rotation;
    AnimationInterp interp = AnimationInterp::Linear;
    std::vector<f32> times;
    std::vector<glm::vec3> vec3Values; // for Translation / Scale
    std::vector<glm::quat> quatValues; // for Rotation
};

struct AnimationClip {
    std::string name;
    f32 duration = 0.0f;
    std::vector<AnimationChannel> channels;
};

struct SkeletonData {
    std::string name;
    std::vector<Joint> joints;
    std::vector<AnimationClip> clips;
    // Local additive torso animation, applied once per fresh clip evaluation.
    glm::vec2 startleRadians{0.f};
    bool externalPoseMode = false; // When true, joints[].local* are driven by Active Ragdoll physics
    std::vector<u32> topoOrder;    // Cached topological joint order (parents before children)

    void ensureTopoOrder();

    // Recompute hierarchical worldMatrix & (optionally) skinMatrix directly from current Joint::local* TRS
    void updateWorldFromLocalPose(const glm::mat4& invMeshWorld = glm::mat4(1.0f), bool computeSkinMatrices = true);

    // Recompute worldMatrix only for the subtree rooted at rootJoint (fast path for limb IK)
    void updateSubtreeWorld(i32 rootJoint, const glm::mat4& invMeshWorld = glm::mat4(1.0f), bool computeSkinMatrices = false);

    // Evaluate clip at timeSec and compute skinMatrix = invMeshWorld * jointWorld * inverseBindMatrix
    void evaluate(u32 clipIdx, f32 timeSec, bool loop = true, const glm::mat4& invMeshWorld = glm::mat4(1.0f));

    // Smooth cross-fade evaluation between two animation clips (blendWeight: 0 = clipA, 1 = clipB)
    void evaluateBlended(u32 clipA, f32 timeA, bool loopA,
                         u32 clipB, f32 timeB, bool loopB,
                         f32 blendWeight, const glm::mat4& invMeshWorld = glm::mat4(1.0f));
};

// Multi-threaded 4-bone Linear Blend Skinning (positions, normals, tangents + AABB update)
// If skinPalette is non-null and non-empty, joint indices index into *skinPalette instead of skeleton.joints[i].skinMatrix.
void applyLinearBlendSkinning(
    const SkeletonData& skeleton,
    const std::vector<glm::vec3>& bindPositions,
    const std::vector<glm::vec3>& bindNormals,
    const std::vector<glm::vec4>& bindTangents,
    const std::vector<glm::uvec4>& joints,
    const std::vector<glm::vec4>& weights,
    MeshData& outMesh,
    const std::vector<glm::mat4>* skinPalette = nullptr,
    bool queueGpu = false, const glm::vec4* cloth = nullptr,
    const glm::vec4* clothRing12 = nullptr);

void refreshCharacterBounds(const MeshData& mesh);

} // namespace aether
