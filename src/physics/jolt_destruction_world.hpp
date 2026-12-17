#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include "physics/physics.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <memory>
#include <vector>

namespace aether {

class Scene;

struct JoltDebrisContact {
    glm::vec3 pos{0.0f};
    f32 impactSpeed = 0.0f;
    u8 category = 0u; // 0=concrete, 1=drywall, 2=stucco, 3=wood, 4=glass
};

struct JoltDebrisState {
    u32 handle = UINT32_MAX;
    glm::vec3 pos{0.0f};
    glm::quat rot{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 linVel{0.0f};
    bool sleeping = false;
    bool valid = false;
};

struct JoltHingeSnapEvent {
    u32 hingeHandle = UINT32_MAX;
    u32 bodyHandleA = UINT32_MAX;
    glm::vec3 pivotPos{0.0f};
    f32 reactionForceN = 0.0f;
    f32 reactionTorqueNm = 0.0f;
};

// Multi-threaded Jolt Physics v5.2.0 rigid-body debris engine with lazy 25 m static MeshShape bubble,
// kinematic vehicle OBB collision, settled rubble-mound colliders, and velocity-scaled contact telemetry.
// Uses strict pimpl isolation so zero Jolt headers or macros leak into aether_core.
class JoltDestructionWorld {
public:
    JoltDestructionWorld();
    ~JoltDestructionWorld();
    JoltDestructionWorld(const JoltDestructionWorld&) = delete;
    JoltDestructionWorld& operator=(const JoltDestructionWorld&) = delete;
    JoltDestructionWorld(JoltDestructionWorld&&) noexcept;
    JoltDestructionWorld& operator=(JoltDestructionWorld&&) noexcept;

    void initialize();
    void reset();
    bool isReady() const;

    // Build shared Jolt ConvexHull / Box templates once from FractureBank static meshes.
    void registerShardShapes(const Scene& scene,
                             u32 concreteMeshId, u32 drywallMeshId, u32 stuccoMeshId,
                             u32 woodMeshId, u32 glassMeshId, u32 rubbleMeshId);
    // Register all mesh variants per category (0=concrete, 1=drywall, 2=stucco, 3=wood, 4=glass) so every shard uses its exact convex hull!
    void registerShardVariantShapes(const Scene& scene, u8 category, const u32* meshIds, u32 count);

    // Budgeted spatial static MeshShape bubble around focus (zero 41k entity rescans, zero 64-shape main-thread freezes, zero Swiss-cheese stride!).
    void syncStaticBubble(const Scene& scene, glm::vec3 focus, f32 bubbleRadiusM = 22.0f);

    // Sync drivable vehicle kinematic OBB bodies so cars realistically plow through debris stacks.
    void syncVehicles(const std::vector<DynamicVehicleOBB>& vehicles, f32 dt);

    // Spawn a dynamic Jolt rigid body shard with realistic material mass, friction, restitution & exact variant convex hull.
    u32 spawnDebrisBody(u8 category, glm::vec3 pos, glm::quat rot, glm::vec3 scale,
                        glm::vec3 linVel, glm::vec3 angVel, u32 variantIndex = 0u);

    // Destroy a dynamic debris body (on expiry or rubble-mound merge).
    void destroyDebrisBody(u32 handle);

    // Register/remove static rubble-mound collider so newly falling debris stacks on top of rubble piles!
    u32 addRubbleMoundCollider(glm::vec3 pos, glm::quat rot, glm::vec3 scale);
    void removeRubbleMoundCollider(u32 moundHandle);

    // Wake and impart blast/impact impulse to dynamic debris within radius.
    void disturbRadius(glm::vec3 origin, glm::vec3 impulseVel, f32 radiusM = 2.2f);

    // Step Jolt multi-threaded simulation and collect velocity-scaled contact audio events.
    void step(f32 dt, std::vector<JoltDebrisContact>& outContacts);

    // Query live transform & sleep status for a debris body handle.
    bool readDebrisState(u32 handle, JoltDebrisState& outState) const;

    // Phase 4: Dynamic structural collapse assembly bodies & breakable SixDOFConstraint plastic hinges
    // (roof panels, 2nd-floor joist decks, severed wall bays sagging & tearing at joints before snapping free!)
    u32 spawnCollapseAssemblyBody(glm::vec3 pos, glm::quat rot, glm::vec3 halfExtents, f32 massKg,
                                  glm::vec3 linVel = {}, glm::vec3 angVel = {}, u8 materialCategory = 3u);
    void destroyAssemblyBody(u32 handle);
    bool readAssemblyState(u32 handle, JoltDebrisState& outState) const;

    // Pin bodyHandleA to bodyHandleB (or world if bodyHandleB == UINT32_MAX) via a yielding/breakable 6-DOF hinge.
    u32 addBreakableSixDofHinge(u32 bodyHandleA, u32 bodyHandleB, glm::vec3 pivotWorld, glm::vec3 hingeAxis,
                                f32 maxSwingRad, f32 yieldFrictionNm, f32 breakForceN, f32 breakTorqueNm,
                                f32 maxHoldSec = 1.6f);
    void removeHinge(u32 hingeHandle);
    void consumeSnappedHinges(std::vector<JoltHingeSnapEvent>& outSnapped);

    u32 activeDebrisBodyCount() const;
    u32 activeAssemblyBodyCount() const;
    u32 activeHingeCount() const;
    u32 totalSnappedHingeCount() const;
    u32 staticBubbleBodyCount() const;
    u32 vehicleBodyCount() const;
    u32 rubbleMoundCount() const;

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace aether
