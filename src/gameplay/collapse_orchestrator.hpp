#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include "gameplay/building_blueprint.hpp"
#include "gameplay/structural_solver.hpp"
#include "physics/jolt_destruction_world.hpp"
#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <array>
#include <deque>
#include <functional>
#include <future>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace aether {

class Scene;
class WeaponAudioEngine;
struct FractureBank;

struct CollapseSaveRecord {
    u32 buildingIdx = 0u;
    u32 bayIdx = 0u;
    f32 damage01 = 0.0f;
    bool collapsed = false;
};

struct CollapseStats {
    u32 activeBuildings = 0u;
    u32 totalDsmSolves = 0u;
    u32 totalGroanEvents = 0u;
    u32 totalMemberSnaps = 0u;
    u32 totalCollapsedBays = 0u;
    u32 activeCollapseProxies = 0u;
    u32 lastFrameBayCollapses = 0u;
    u32 lastFrameShardsSpawned = 0u;
    u32 maxSingleFrameBayCollapses = 0u;
    u32 maxSingleFrameShardsSpawned = 0u;
    f32 maxObservedUtilization = 0.0f;
    f32 lastSolveMs = 0.0f;
};

// Callback hooks so CollapseOrchestrator reuses DestructionSystem's static-BLAS shard pool & GPU rebar bender cleanly.
struct CollapseCallbacks {
    std::function<void(Scene&, glm::vec3 center, glm::vec3 spreadExt, u8 shardCat, u32 count,
                       glm::vec3 impactPt, glm::vec3 impulse)> spawnShards;
    std::function<void(Scene&, glm::vec3 worldPos, glm::vec3 impulseDir, f32 energy, WeaponAudioEngine*)> bendRebar;
    std::function<bool(Entity)> isPoolEntity;
};

// Phase 4: Async Sparse DSM Progressive Collapse & Per-Frame Fracture Budget Governor.
// Untouched buildings use 0 B solver RAM & 0.00 ms CPU. Damaged buildings run CSR DSM off-thread,
// emit timber groan at 80-95% utilization, stagger header/joist snaps, and hand off failing
// upper floors/roofs/walls to Jolt SixDOFConstraint breakable plastic hinges + static-BLAS proxies!
class CollapseOrchestrator {
public:
    static constexpr u32 kCollapseProxyPool       = 24u; // Pre-allocated static-BLAS FB_CollapseSlab proxies (0 refits!)
    static constexpr u32 kMaxBayCollapsesPerFrame = 2u;  // Hard per-frame fracture budget governor
    static constexpr u32 kMaxShardsPerFrame       = 24u; // Hard per-frame shard spawn budget governor

    void ensurePools(Scene& scene, const FractureBank& bank);
    void reset(Scene& scene, JoltDestructionWorld* jolt);
    void clear() { *this = CollapseOrchestrator{}; }

    bool isProxyEntity(Entity e) const;

    // Report structural damage to a specific bay (from bullets, shotgun, or vehicle impact).
    void reportBayDamage(const BlueprintRegistry& blueprints, u32 buildingIdx, u32 bayIdx,
                         f32 addDamage01, bool severVerticalSupport, glm::vec3 impactPos, glm::vec3 impactDir);

    // Report wide-radius structural shock (e.g. 1,850 kg vehicle ramming corner load-bearing walls).
    void reportWorldImpact(const BlueprintRegistry& blueprints, u32 buildingIdx,
                           glm::vec3 worldPos, glm::vec3 impactDir, f32 radiusM, f32 damageAmount01, bool severCore);

    // Advance async DSM jobs, staggered groan/snap/collapse queues, Jolt 6-DOF proxy sync, and snapped hinges.
    void step(Scene& scene, BlueprintRegistry& blueprints, JoltDestructionWorld* jolt,
              const FractureBank& bank, WeaponAudioEngine* audio, const CollapseCallbacks& cb,
              glm::vec3 focusPos, f32 dt, bool syncWaitDsm = false);

    // Compact save/restore persistence
    void exportSaveRecords(std::vector<CollapseSaveRecord>& out) const;
    void applySavedRecord(Scene& scene, BlueprintRegistry& blueprints, const CollapseSaveRecord& rec);

    // Inspection helpers (telemetry & self-test)
    const BuildingStructuralSolver* buildingSolver(u32 buildingIdx) const;
    CollapseStats stats() const { return m_stats; }
    bool hasPendingWork() const;

private:
    struct ProxySlot {
        Entity entity = INVALID_ENTITY;
        u32 joltBodyHandle = UINT32_MAX;
        u32 joltHingeHandle = UINT32_MAX;
        u32 buildingIdx = UINT32_MAX;
        u32 bayIdx = UINT32_MAX;
        glm::vec3 initialPos{0.0f};
        glm::vec3 halfExtents{0.5f};
        u8 materialCat = 3u;
        f32 ageSec = 0.0f;
        f32 maxLifeSec = 24.0f;
        bool active = false;
        bool hingeSnapped = false;
    };

    struct PendingAction {
        enum class Kind : u8 { TimberGroan = 0, MemberSnap = 1, RcSpall = 2, BayCollapse = 3 };
        Kind kind = Kind::TimberGroan;
        u32 buildingIdx = 0u;
        u32 index = 0u; // elementIdx for Groan/Snap/RcSpall, bayIdx for BayCollapse
        glm::vec3 pos{0.0f};
        glm::vec3 dir{0.0f, -1.0f, 0.0f};
        f32 intensity = 0.8f;
        f32 delaySec = 0.0f;
    };

    struct ActiveBuilding {
        BuildingStructuralSolver solver;
        std::future<StructuralSolveResult> pendingSolve;
        bool solveInFlight = false;
        bool dirtySolve = false;
        glm::vec3 lastImpactPos{0.0f};
        glm::vec3 lastImpactDir{0.0f, 0.0f, -1.0f};
        std::unordered_map<u32, f32> bayDamage;
        std::unordered_set<u32> collapsedBays;
        std::unordered_set<u32> queuedBays;
        std::unordered_set<u32> queuedSnaps;
        bool roofCollapsed = false;
    };

    ActiveBuilding& getOrCreateBuilding(const BlueprintRegistry& blueprints, u32 buildingIdx);
    void enqueueSolveOutputs(ActiveBuilding& bld, const BuildingStructuralBlueprint& bp, const StructuralSolveResult& res);
    void executeBayCollapse(Scene& scene, ActiveBuilding& bld, const BuildingStructuralBlueprint& bp, u32 bayIdx,
                            JoltDestructionWorld* jolt, const FractureBank& bank, WeaponAudioEngine* audio,
                            const CollapseCallbacks& cb, glm::vec3 focusPos, u32& frameShardsRemaining);
    void spawnRoofCollapseProxy(Scene& scene, ActiveBuilding& bld, const BuildingStructuralBlueprint& bp,
                                glm::vec3 nearPos, JoltDestructionWorld* jolt, const FractureBank& bank,
                                WeaponAudioEngine* audio, const CollapseCallbacks& cb, glm::vec3 focusPos,
                                u32& frameShardsRemaining);
    u32 allocProxySlot(JoltDestructionWorld* jolt, glm::vec3 focusPos, const Scene& scene);

    bool m_ready = false;
    u32 m_proxyCursor = 0u;
    std::array<ProxySlot, kCollapseProxyPool> m_proxies{};
    std::unordered_map<u32, ActiveBuilding> m_buildings;
    std::deque<PendingAction> m_queue;
    std::vector<Entity> m_hiddenSceneEntities;
    std::vector<JoltHingeSnapEvent> m_snappedScratch;
    CollapseStats m_stats{};
};

} // namespace aether
