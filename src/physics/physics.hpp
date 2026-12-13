#pragma once

#include "scene/scene.hpp"

#include <memory>

namespace aether {

struct PhysicsRayHit {
    bool hit = false;
    Entity entity = INVALID_ENTITY;
    f32 distance = 0.0f;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
};

struct TriBVHNode {
    glm::vec3 bmin{0.0f};
    glm::vec3 bmax{0.0f};
    u32 leftFirst = 0; // left child index if triCount == 0, else index in triIndices
    u32 triCount = 0;
};

struct StaticMeshBVH {
    std::vector<TriBVHNode> nodes;
    std::vector<u32> triIndices;
    bool built = false;
};

struct StaticColliderInstance {
    Entity entity = INVALID_ENTITY;
    u32 meshId = 0;
    glm::mat4 world{1.0f};
    glm::mat4 invWorld{1.0f};
    glm::vec3 worldMin{0.0f};
    glm::vec3 worldMax{0.0f};
    f32 maxInvScale = 1.0f;
};

class PhysicsWorld {
public:
    bool paused = false;
    f32 windStrength = 1.0f;
    glm::vec3 gravity{0.0f, -9.81f, 0.0f};

    bool step(Scene& scene, f32 dt, f32 totalTime);
    void resetDynamicState() {
        paused = false;
        windStrength = 1.0f;
        gravity = glm::vec3(0.0f, -9.81f, 0.0f);
        grabbedEntity = INVALID_ENTITY;
        grabDistance = 4.0f;
        m_accumulator = 0.0f;
    }
    void snapshotPrevTransforms(Scene& scene);
    PhysicsRayHit raycast(const Scene& scene, glm::vec3 origin, glm::vec3 dir, f32 maxDist = 100.0f,
                          bool includeStaticMeshes = false,
                          const Entity* ignoreEntities = nullptr, std::size_t ignoreCount = 0,
                          bool includeSkinnedMeshes = false) const;

    // Capsule-vs-Static-BVH character locomotion solver (grounding, step-up, wall slide & gravity)
    void moveCharacterCapsule(const Scene& scene, glm::vec3& pos, glm::vec3& vel,
                              f32 radius, f32 height, f32 dt, bool& outGrounded) const;

    // Interactive spring grab state
    Entity grabbedEntity = INVALID_ENTITY;
    f32 grabDistance = 4.0f;
    void applyGrabSpring(Scene& scene, glm::vec3 targetPoint, f32 dt);

private:
    void syncStaticColliders(const Scene& scene) const;
    void ensureMeshBVH(const Scene& scene, u32 meshId) const;
    void stepRigidBodies(Scene& scene, f32 subDt);
    void stepCloth(Scene& scene, f32 subDt, f32 totalTime);

    mutable std::vector<std::shared_ptr<const StaticMeshBVH>> m_meshBvhs;
    mutable std::vector<StaticColliderInstance> m_staticInstances;
    mutable u32 m_cachedClearVersion = 0;
    mutable u32 m_cachedTopoVersion = 0;
    mutable u32 m_cachedTransformVersion = 0;
    mutable u32 m_cachedTexVersion = 0;
    mutable std::size_t m_cachedMeshCount = 0;

    f32 m_accumulator = 0.0f;
    static constexpr f32 FIXED_DT = 1.0f / 120.0f;
};

} // namespace aether
