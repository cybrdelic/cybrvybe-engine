#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include "physics/physics.hpp"
#include "physics/jolt_destruction_world.hpp"
#include "gameplay/fracture_bank.hpp"
#include "gameplay/building_blueprint.hpp"
#include "gameplay/bay_carver.hpp"
#include "gameplay/collapse_orchestrator.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <array>
#include <algorithm>
#include <memory>
#include <vector>

namespace aether {

class Scene;
class WeaponAudioEngine;
class VehicleManager;
struct StructuralWorld;

// Matches shaders/deform.comp kind=6u (RodCageFrame) bit-for-bit!
struct alignas(16) RodBendNodeGPU {
    glm::vec4 anchorRadius{0.0f, 0.0f, 0.0f, 0.25f}; // xyz = local bend center, w = influence radius (m)
    glm::vec4 dispPlastic{0.0f, 0.0f, 0.0f, 0.0f};   // xyz = plastic displacement (m), w = yield intensity (0..1)
};
struct alignas(16) RodCageFrameGPU {
    u32 activeCount = 0u;
    u32 pad0 = 0u, pad1 = 0u, pad2 = 0u;
    RodBendNodeGPU nodes[8]{};
};
static_assert(sizeof(RodBendNodeGPU) == 32);
static_assert(sizeof(RodCageFrameGPU) == 272);

// Physics-based multi-layer architectural destruction, structural internals, Jolt v5.2.0 rigid debris
// and GPU ductile rebar/pipe bending (deform.comp kind=6).
class DestructionSystem {
public:
    void ensurePools(Scene& scene);
    void reset(Scene& scene);
    bool saveLayout(Scene& scene) const;
    void beginLayout(Scene& scene);
    void clear() { *this = DestructionSystem{}; }

    // Trigger ballistic destruction on any raycast hit (building, glass, prop, internal framing/MEP, or drivable vehicle)
    void onBulletHit(Scene& scene,
                     const PhysicsWorld& physics,
                     WeaponAudioEngine& audio,
                     const PhysicsRayHit& hit,
                     const glm::vec3& rayDir,
                     u8 weaponType,
                     VehicleManager* vehicles = nullptr);

    // Coalesced 12ga shotgun blast (merges all pellets on one structural entity into 1 wide breach + burst!)
    void onShotgunBlast(Scene& scene,
                        const PhysicsWorld& physics,
                        WeaponAudioEngine& audio,
                        const PhysicsRayHit& avgHit,
                        const glm::vec3& avgDir,
                        u32 pelletCount);

    bool fractureEntity(Scene& scene, Entity source, glm::vec3 point, glm::vec3 impulse,
                        glm::vec3 inherited = {}, bool vehicle = false, int door = -1);
    void onVehicleStructuralImpact(Scene& scene, Entity obstacle, glm::vec3 hitPt, glm::vec3 hitNormal,
                                   glm::vec3 impulse, f32 impactSpeedMps, f32 vehicleMassKg,
                                   WeaponAudioEngine* audio = nullptr);
    void step(Scene& scene, const PhysicsWorld& physics, f32 dt, WeaponAudioEngine* audio = nullptr,
              bool syncWaitDsm = false);
    void focus(glm::vec3 p) { m_focus = p; }
    bool damageSurface(Scene& scene, Entity e, glm::vec3 point, glm::vec3 normal, glm::vec3 impulse, float energy = 1.f);
    void finishDamage(Scene& scene, const PhysicsWorld* physics = nullptr);
    bool furniture(Scene& scene, const PhysicsWorld& physics, glm::vec3 feet, glm::vec3 look, bool push, float dt);

    // Promote/plastically bend exposed #5 steel rebar or copper pipe near worldPos (deform.comp kind=6!)
    bool bendExposedRebarAt(Scene& scene, glm::vec3 worldPos, glm::vec3 impulseDir, f32 energy, WeaponAudioEngine* audio = nullptr);

    // Public burst spawner (used by impacts, vehicle crashes, and self-tests)
    void spawnStaticShardBurst(Scene& scene, glm::vec3 center, glm::vec3 spreadExt, u8 shardCategory,
                               u32 count, glm::vec3 impactPt, glm::vec3 impulse, glm::vec3 inherited = {});

    // Attach a metallic bullet crater to a moving drivable/traffic vehicle and sync its transform as the car drives!
    void placeVehicleBulletDecal(Scene& scene, i32 vehicleIndex, const glm::mat4& invWorld,
                                 const glm::vec3& worldPos, const glm::vec3& worldNormal, f32 radiusM);
    void syncVehicleDecals(Scene& scene, i32 vehicleIndex, const glm::mat4& worldMatrix);

    // Trigger settled rubble-mound consolidation check immediately (explicit opt-in; no automatic potato-blob morphing!)
    u32 consolidateSettledRubble(Scene& scene, bool forceEvenBelowHighWater = false);

    bool isPoolEntity(Entity e) const;

    const FractureBank& fractureBank() const { return m_bank; }
    const BlueprintRegistry& blueprints() const { return m_blueprints; }
    BlueprintRegistry& blueprints() { return m_blueprints; }
    JoltDestructionWorld* joltWorld() const { return m_jolt.get(); }
    const CollapseOrchestrator& collapseOrchestrator() const { return m_collapse; }
    CollapseOrchestrator& collapseOrchestrator() { return m_collapse; }
    u32 activeStaticDebrisCount() const;
    u32 activeInternalMemberCount() const;
    u32 activeRubbleMoundCount() const;
    u32 activeDuctileCageCount() const;

private:
    glm::vec3 m_focus{};
    std::shared_ptr<StructuralWorld> m_structure;
    std::shared_ptr<JoltDestructionWorld> m_jolt;
    FractureBank m_bank;
    BlueprintRegistry m_blueprints;
    CollapseOrchestrator m_collapse;

    void advanceDamage(Scene& scene, const PhysicsWorld* physics, bool wait);
    void emitPieces(Scene&, std::vector<std::vector<VertexGPU>>&, u32, glm::vec3, glm::vec3, glm::vec3, float, float, float);

    void revealBayInternalsAround(Scene& scene, StructuralBay& bay, glm::vec3 holeCenter, f32 holeRadiusM,
                                  glm::vec3 wallNormal, f32 skinThickM);
    bool tryDamageInternalSlot(Scene& scene, u32 slotIdx, glm::vec3 hitPos, glm::vec3 hitNormal,
                               glm::vec3 rayDir, f32 energy, WeaponAudioEngine* audio);
    bool hitTestCavityMembers(Scene& scene, StructuralBay& bay, glm::vec3 segStart, glm::vec3 segEnd,
                              glm::vec3 rayDir, f32 energy, WeaponAudioEngine* audio, bool& outStoppedBySteel);
    void placeInternalTransform(Scene& scene, Entity e, glm::vec3 a, glm::vec3 b, glm::vec3 wallNormal,
                                f32 widthM, f32 depthM, InternalKind kind, u8 poolArch, bool snappedHalf = false);
    bool applyPlasticBendToSlot(Scene& scene, u32 internalSlotIdx, glm::vec3 worldHitPos, glm::vec3 impulseDir,
                                f32 energy, WeaponAudioEngine* audio);
    void flushDuctileRefits(Scene& scene, u32 maxRefitsPerFrame);

    static constexpr u32 kDecalPool        = 128u;
    static constexpr u32 kDebrisPool       = 16u;  // Exact vehicle-cut & save/restore dynamic debris
    static constexpr u32 kRimPool          = 32u;  // Dedicated material-bucketed fracture cross-section rims
    static constexpr u32 kStaticDebrisPool = 256u; // Jolt v5.2.0 static-BLAS rigid shards (0 B dynamic VB, 0 BLAS refits!)
    static constexpr u32 kInternalPool     = 256u; // Static-BLAS hole-clipped recessed studs/joists/batts/lath/rebar/MEP
    static constexpr u32 kRubbleMoundPool  = 16u;  // Static-BLAS consolidated rubble piles + Jolt static colliders
    static constexpr u32 kDuctilePool      = 16u;  // GPU deform.comp kind=6 plastic bent rebar/pipe cages (<=4 BLAS refits/f!)

    struct FlyingPiece {
        Entity entity = INVALID_ENTITY;
        glm::vec3 pos{0.0f, -45.0f, 0.0f};
        glm::vec3 vel{0.0f};
        glm::quat orientation{1,0,0,0};
        glm::vec3 invInertia{};
        float radius{}, restHeight{}, mass = 1;
        glm::vec3 half{};
        unsigned count{};
        std::vector<glm::vec3> support;
        struct Span { glm::vec3 lo, hi; };
        static constexpr unsigned blockSize = 24;
        std::vector<Span> spans;
        glm::vec3 supportReach{};
        void indexSupport() {
            spans.clear();
            supportReach = {};
            for (const auto& v : support) supportReach = glm::max(supportReach, glm::abs(v));
            if (support.size() < blockSize * 2) return;
            for (size_t i = 0; i < support.size(); i += blockSize) {
                Span box{support[i], support[i]};
                for (size_t k = i + 1; k < std::min(i + blockSize, support.size()); ++k) {
                    box.lo = glm::min(box.lo, support[k]); box.hi = glm::max(box.hi, support[k]);
                }
                spans.push_back(box);
            }
        }
        glm::vec3 extreme(glm::vec3 n, bool indexed) const {
            auto best = support.front();
            if (!indexed || spans.empty()) {
                for (unsigned i = 1; i < support.size(); ++i) if (glm::dot(support[i] - best, n) > 0) best = support[i];
                return best;
            }
            const auto positive = glm::greaterThan(n, glm::vec3(0));
            size_t i = 0;
            for (const auto& box : spans) {
                const auto bound = glm::mix(box.lo, box.hi, positive);
                const auto end = std::min(support.size(), i + blockSize);
                if (glm::dot(bound - best, n) >= -1e-6f)
                    for (size_t j = i; j < end; ++j) if (glm::dot(support[j] - best, n) > 0) best = support[j];
                i = end;
            }
            return best;
        }
        glm::vec3 spin{0.0f};
        float restitution = .3f, tangentRetention = .55f;
        bool resting = false;
        float supportCheck = 0;
        f32 age = 0.0f;
        f32 maxLife = 6.0f;
        u8 bounces = 0;
        bool active = false;
        bool fresh = false;
    };

    struct StaticDebrisPiece {
        Entity entity = INVALID_ENTITY;
        u32 joltHandle = UINT32_MAX;
        u8 category = 0u; // 0=concrete, 1=drywall, 2=stucco, 3=wood, 4=glass
        glm::vec3 pos{0.0f, -45.0f, 0.0f};
        glm::vec3 vel{0.0f};
        glm::quat orientation{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 spin{0.0f};
        glm::vec3 scale{1.0f};
        f32 radius = 0.06f;
        f32 restitution = 0.28f;
        f32 friction = 0.70f;
        f32 age = 0.0f;
        f32 sleepAge = 0.0f;
        f32 maxLife = 16.0f;
        u8 bounces = 0u;
        bool active = false;
        bool resting = false;
    };

    struct RubbleMoundSlot {
        Entity entity = INVALID_ENTITY;
        u32 joltMoundHandle = UINT32_MAX;
        glm::vec3 pos{0.0f, -45.0f, 0.0f};
        glm::vec3 scale{1.0f};
        u32 absorbedChunks = 0u;
        bool active = false;
    };

    struct DuctileCageSlot {
        Entity entity = INVALID_ENTITY;
        u32 meshId = UINT32_MAX;
        std::vector<VertexGPU> restVertices;
        RodCageFrameGPU frame{};
        u32 linkedInternalSlot = UINT32_MAX;
        bool inUse = false;
        bool dirtyPending = false;
    };

    enum class InternalPoolArch : u8 {
        Stud2x6 = 0,
        Stud2x4 = 1,
        Snap2x6 = 2,
        Snap2x4Bot = 3,
        Snap2x4Top = 4,
        PlateHeader = 5,
        FloorJoist = 6,
        FiberglassBatt = 7,
        WireLath = 8,
        Rebar5 = 9,
        RebarStirrup = 10,
        CopperPipe = 11,
        PVCPipe = 12,
        EMTConduit = 13,
    };

    struct InternalPoolSlot {
        Entity entity = INVALID_ENTITY;
        InternalPoolArch poolArch = InternalPoolArch::Stud2x6;
        bool inUse = false;
        bool broken = false;
        bool isWaterPipe = false;
        bool isElectric = false;
        f32 hp = 100.0f;
        f32 leakTimer = 0.0f;
        f32 leakCooldown = 0.0f;
        glm::vec3 leakPos{0.0f};
        glm::vec3 leakNormal{0.0f, 1.0f, 0.0f};
        glm::vec3 worldA{0.0f};
        glm::vec3 worldB{0.0f};
        glm::vec3 wallNormal{0.0f, 0.0f, 1.0f};
        f32 widthM = 0.038f;
        f32 depthM = 0.089f;
        InternalKind kind = InternalKind::Stud2x6;
        u32 ownerBuildingIdx = UINT32_MAX;
        u32 ownerBayIdx = UINT32_MAX;
        u32 ownerMemberIdx = UINT32_MAX;
        u32 ductileCageSlot = UINT32_MAX;
    };

    struct RimPoolSlot {
        Entity entity = INVALID_ENTITY;
        u32 meshId = UINT32_MAX;
        Entity owner = INVALID_ENTITY;
    };

    void disturb(const glm::vec3& origin, const glm::vec3& velocity);
    f32 nextRand();
    void placeImpactDecal(Scene& scene, const glm::vec3& pos, const glm::vec3& normal, u8 matKind, f32 radiusM, Entity owner = INVALID_ENTITY);
    void clearDecalsInsideHole(Scene& scene, Entity owner, glm::vec3 center, f32 radiusM);

    struct BrokenPane {
        Entity entity;
        int door;
        bool visible, primary, secondary, shadows;
    };
    std::vector<BrokenPane> m_broken;
    struct DoorPose { float open, target, angle; };
    std::vector<DoorPose> m_editorDoors;
    bool m_ready = false;
    u32 m_rng = 0x91E10DA5u;
    u32 m_decalCursor = 0u;
    u32 m_debrisCursor = 0u;
    u32 m_rubbleCursor = 0u;
    f32 m_rubbleMergeTimer = 0.0f;
    std::array<u32, 5> m_staticDebrisCursor{};
    std::vector<JoltDebrisContact> m_joltContactsScratch;

    u32 m_matHoleDark = 0u;
    u32 m_matHoleMetal = 0u;
    u32 m_matHoleWood = 0u;

    struct Attachment {
        int door = -1;
        int vehicle = -1;
        Entity owner = INVALID_ENTITY;
        glm::vec3 worldPos{};
        glm::vec3 point{};
        glm::quat orientation{1,0,0,0};
    };
    std::array<Attachment, kDecalPool> m_parents{};
    std::array<Entity, kDecalPool> m_decals{};
    std::array<FlyingPiece, kDebrisPool> m_debris{};
    std::array<RimPoolSlot, kRimPool> m_rims{};
    std::array<StaticDebrisPiece, kStaticDebrisPool> m_staticDebris{};
    std::array<InternalPoolSlot, kInternalPool> m_internals{};
    std::array<RubbleMoundSlot, kRubbleMoundPool> m_rubbleMounds{};
    std::array<DuctileCageSlot, kDuctilePool> m_ductileCages{};
};

} // namespace aether
