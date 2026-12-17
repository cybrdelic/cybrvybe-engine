#pragma once

#include "scene/scene.hpp"
#include "physics/transform_snapshot.hpp"
#include <span>

#include <memory>
#include <atomic>

namespace aether {

struct PhysicsRayHit {
    bool hit = false;
    Entity entity = INVALID_ENTITY;
    i32 doorIndex = -1;
    f32 distance = 0.0f;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    float penetration=0;
};

struct TriBVHNode {
    glm::vec3 bmin{0.0f};
    glm::vec3 bmax{0.0f};
    u32 leftFirst = 0; // left child index if triCount == 0, else index in triIndices
    u32 triCount = 0;
};

struct StaticMeshBVH {
    u64 cutRevision=0;
    std::vector<TriBVHNode> nodes;
    std::vector<u32> triIndices;
    bool built = false;
    std::shared_ptr<const void> mapping;
    std::span<const TriBVHNode> mappedNodes;
    std::span<const u32> mappedIndices;
    struct View {
        std::span<const TriBVHNode> nodes;
        std::span<const u32> triIndices;
    };
    View view() const {
        return mapping ? View{mappedNodes,mappedIndices} : View{nodes,triIndices};
    }
};

struct StaticColliderInstance {
    Entity entity = INVALID_ENTITY;
    u32 meshId = 0;
    glm::mat4 world{1.0f};
    glm::mat4 invWorld{1.0f};
    glm::vec3 worldMin{0.0f};
    glm::vec3 worldMax{0.0f};
    f32 maxInvScale = 1.0f;
    f32 detSign = 1.0f;
};

struct DynamicVehicleOBB {
    i32 vehicleIndex = -1;
    glm::mat4 world{1.0f};
    glm::mat4 invWorld{1.0f};
    glm::vec3 halfExtents{1.0f};
    glm::vec3 worldMin{0.0f};
    glm::vec3 worldMax{0.0f};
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
        m_vehicleObbs.clear();
        m_ignoreVehicleIdx = -1;
    }
    void snapshotPrevTransforms(Scene& scene);
    void prepareStreetCollisions(const Scene& scene, const CameraPreset& camera, const std::atomic<bool>& uploaded);
    PhysicsRayHit raycast(const Scene& scene, glm::vec3 origin, glm::vec3 dir, f32 maxDist = 100.0f,
                          bool includeStaticMeshes = false,
                          const Entity* ignoreEntities = nullptr, std::size_t ignoreCount = 0,
                          bool includeSkinnedMeshes = false, bool viewportPick = false, bool includeVehicles = true, bool supportOnly = false) const;
    PhysicsRayHit sweepVehicle(const Scene&,glm::vec3 from,glm::vec3 to,glm::vec3 lateral,glm::vec3 half) const;
    PhysicsRayHit sweepCamera(const Scene& scene, glm::vec3 from, glm::vec3 to, f32 radius, f32 axisHeight = 0.f, i32 ignoreVehicle = -1) const;
    void setDynamicVehicleOBBs(std::vector<DynamicVehicleOBB> obbs) const { m_vehicleObbs = std::move(obbs); }
    const std::vector<DynamicVehicleOBB>& dynamicVehicleOBBs() const { return m_vehicleObbs; }
    void setIgnoreVehicleIdx(i32 idx) const { m_ignoreVehicleIdx = idx; }

    // Capsule-vs-Static-BVH character locomotion solver (grounding, step-up, wall slide & gravity)
    void moveCharacterCapsule(const Scene& scene, glm::vec3& pos, glm::vec3& vel,
                              f32 radius, f32 height, f32 dt, bool& outGrounded) const;

    // Publish an off-thread built triangle BVH for a newly carved dynamic mesh (0.00 ms main-thread BVH build stall!)
    void publishPrebuiltMeshBVH(u32 meshId, std::shared_ptr<const StaticMeshBVH> bvh) const;
    u64 fullStaticRebuildCount() const { return m_fullStaticRebuildCount; }

    // Interactive spring grab state
    Entity grabbedEntity = INVALID_ENTITY;
    f32 grabDistance = 4.0f;
    void applyGrabSpring(Scene& scene, glm::vec3 targetPoint, f32 dt);

private:
    void syncStaticColliders(const Scene& scene) const;
    void ensureMeshBVH(const Scene& scene, u32 meshId, bool mappedOnly=false) const;
    TransformSnapshot m_transformSnapshot;
    void stepRigidBodies(Scene& scene, f32 subDt);
    void stepCloth(Scene& scene, f32 subDt, f32 totalTime);

    mutable std::vector<std::shared_ptr<const StaticMeshBVH>> m_meshBvhs;
    // Ordered broad phase for repeated character queries in the same area.
    const std::vector<StaticColliderInstance>& nearby(glm::vec3 lo, glm::vec3 hi) const;
    struct QueryArea {
        size_t lastUse=0;
        glm::vec2 lo{1.f},hi{-1.f};
        std::vector<StaticColliderInstance> solids;
        std::vector<size_t> doors;
    };
    // Index only the immutable district prefix. Fragment transforms remain live.
    struct AreaNode {
        glm::vec2 lo,hi;
        size_t start,count,right;
    };
    mutable std::vector<AreaNode> m_areaTree;
    mutable std::vector<size_t> m_areaOrder,m_areaMatches;
    void rebuildAreaTree() const;
    mutable QueryArea m_areas[48];
    mutable size_t m_nextArea=0;
    mutable std::vector<size_t> m_allDoors;
    mutable std::vector<glm::vec4> m_doorReach;
    const QueryArea& queryArea(glm::vec3 lo,glm::vec3 hi) const;
    const std::vector<size_t>& nearbyDoors(glm::vec3 lo,glm::vec3 hi) const;
    mutable u32 m_fragmentRevision=~0u;
    mutable u32 m_dirtyColliderRevision=0;
    mutable std::size_t m_dirtyColliderCursor=0;
    mutable std::unordered_map<Entity, std::pair<u32, u32>> m_entityStaticSlots; // entity -> {staticIdx, viewIdx} (~0u if absent)
    mutable std::vector<u32> m_movedStaticSlots; // static indices whose AABB moved since m_areaTree was built
    mutable std::size_t m_staticEnd=0,m_viewEnd=0;
    mutable std::vector<StaticColliderInstance> m_staticInstances;
    mutable std::vector<StaticColliderInstance> m_viewportInstances;
    mutable std::vector<DynamicVehicleOBB> m_vehicleObbs;
    mutable i32 m_ignoreVehicleIdx = -1;
    mutable u32 m_cachedClearVersion = 0;
    mutable u32 m_cachedTopoVersion = 0;
    mutable u32 m_cachedTransformVersion = 0;
    mutable u32 m_cachedTexVersion = 0;
    mutable std::size_t m_cachedMeshCount = 0;
    mutable u64 m_fullStaticRebuildCount = 0;

    f32 m_accumulator = 0.0f;
    static constexpr f32 FIXED_DT = 1.0f / 120.0f;
};

} // namespace aether
