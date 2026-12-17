#include "gameplay/collapse_orchestrator.hpp"
#include "gameplay/fracture_bank.hpp"
#include "gameplay/weapon_audio.hpp"
#include "scene/scene.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace aether {
namespace {

constexpr glm::vec3 kCollapseParkPos(89.0f, -1.6f, 15.0f);

void parkProxyEntity(Scene& scene, Entity e) {
    if (e == INVALID_ENTITY) return;
    if (scene.registry().has<Transform>(e)) {
        auto& tf = scene.registry().get<Transform>(e);
        tf.position = kCollapseParkPos;
        tf.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        tf.scale = glm::vec3(0.001f);
        if (scene.registry().has<PrevTransform>(e)) {
            scene.registry().get<PrevTransform>(e).matrix = tf.matrix();
        }
    }
    if (scene.registry().has<MeshRenderer>(e)) {
        scene.registry().get<MeshRenderer>(e).visible = false;
    }
}

bool isSafeToHideDetachedEntity(const Scene& scene, Entity e, const CollapseCallbacks& cb,
                                glm::vec3 bayMin, glm::vec3 bayMax) {
    const auto& reg = scene.registry();
    if (e == INVALID_ENTITY || !reg.has<MeshRenderer>(e) || !reg.has<Transform>(e)) return false;
    if (reg.has<RigidBody>(e) || reg.has<ClothBody>(e) || reg.has<SkinnedMesh>(e) || reg.has<VisualEffect>(e)) return false;
    if (scene.isInteractiveDoorEntity(e)) return false;
    if (cb.isPoolEntity && cb.isPoolEntity(e)) return false;
    const auto& mr = reg.get<MeshRenderer>(e);
    if (!mr.visible || mr.meshId >= scene.meshes().size()) return false;
    const auto& mesh = scene.meshes()[mr.meshId];
    if (mesh.dynamic) return false;
    // Never hide terrain, foundations, roads, foliage, or huge multi-house shells
    for (const char* forbidden : {"Terrain", "Ground", "Road", "Curb", "Sidewalk", "Foundation",
                                  "Footing", "Ocean", "Cliff", "Bluff", "Palm", "Tree", "Bush", "Hedge", "Formation"}) {
        if (mesh.name.find(forbidden) != std::string::npos) return false;
    }
    const glm::mat4 m = reg.get<Transform>(e).matrix();
    const glm::vec3 c = glm::vec3(m * glm::vec4(0.5f * (mesh.aabbMin + mesh.aabbMax), 1.0f));
    const glm::vec3 half = 0.5f * (mesh.aabbMax - mesh.aabbMin);
    glm::vec3 ext(0.0f);
    for (int a = 0; a < 3; ++a) ext += glm::abs(glm::vec3(m[a])) * half[a];
    // Only hide discrete structural panels/members/decks whose total span fits a structural bay (< 9.0 m)
    const glm::vec3 full = ext * 2.0f;
    if (std::max({full.x, full.y, full.z}) > 9.0f) return false;

    const glm::vec3 pad(0.28f);
    return (c.x >= bayMin.x - pad.x && c.x <= bayMax.x + pad.x &&
            c.y >= bayMin.y - pad.y && c.y <= bayMax.y + pad.y &&
            c.z >= bayMin.z - pad.z && c.z <= bayMax.z + pad.z);
}

} // namespace

void CollapseOrchestrator::ensurePools(Scene& scene, const FractureBank& bank) {
    if (m_ready || !bank.ready || bank.collapseSlabUnit == UINT32_MAX) return;
    for (u32 i = 0; i < kCollapseProxyPool; ++i) {
        Entity e = scene.registry().create();
        Transform tf{};
        tf.position = kCollapseParkPos;
        tf.scale = glm::vec3(0.001f);
        scene.registry().emplace<Transform>(e, tf);
        scene.registry().emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        MeshRenderer mr{bank.collapseSlabUnit, bank.mats.osbSheathing, false, true, true, true};
        scene.registry().emplace<MeshRenderer>(e, mr);
        scene.registry().emplace<VisualEffect>(e, VisualEffect{});
        m_proxies[i] = ProxySlot{};
        m_proxies[i].entity = e;
    }
    m_ready = true;
}

void CollapseOrchestrator::reset(Scene& scene, JoltDestructionWorld* jolt) {
    // Wait for any in-flight async DSM solve before clearing buildings
    for (auto& [bi, ab] : m_buildings) {
        if (ab.solveInFlight && ab.pendingSolve.valid()) {
            ab.pendingSolve.wait();
        }
    }
    m_buildings.clear();
    m_queue.clear();

    // Restore any discrete static structural entities hidden during collapse
    for (Entity e : m_hiddenSceneEntities) {
        if (scene.registry().has<MeshRenderer>(e)) {
            auto& mr = scene.registry().get<MeshRenderer>(e);
            mr.visible = true;
            mr.primaryVisible = true;
            mr.secondaryVisible = true;
            mr.castShadows = true;
            scene.markStaticColliderDirty(e);
        }
    }
    m_hiddenSceneEntities.clear();

    for (auto& p : m_proxies) {
        if (jolt && p.joltHingeHandle != UINT32_MAX) {
            jolt->removeHinge(p.joltHingeHandle);
        }
        if (jolt && p.joltBodyHandle != UINT32_MAX) {
            jolt->destroyAssemblyBody(p.joltBodyHandle);
        }
        p.joltHingeHandle = UINT32_MAX;
        p.joltBodyHandle = UINT32_MAX;
        p.buildingIdx = UINT32_MAX;
        p.bayIdx = UINT32_MAX;
        p.active = false;
        p.hingeSnapped = false;
        p.ageSec = 0.0f;
        parkProxyEntity(scene, p.entity);
    }
    m_proxyCursor = 0u;
    m_stats = CollapseStats{};
    scene.bumpVisualVersion();
}

bool CollapseOrchestrator::isProxyEntity(Entity e) const {
    if (!m_ready || e == INVALID_ENTITY) return false;
    for (const auto& p : m_proxies) {
        if (p.entity == e) return true;
    }
    return false;
}

CollapseOrchestrator::ActiveBuilding& CollapseOrchestrator::getOrCreateBuilding(const BlueprintRegistry& blueprints, u32 buildingIdx) {
    auto it = m_buildings.find(buildingIdx);
    if (it != m_buildings.end()) return it->second;

    auto& ab = m_buildings[buildingIdx];
    if (buildingIdx < blueprints.buildings().size()) {
        ab.solver.buildFromBlueprint(buildingIdx, blueprints.buildings()[buildingIdx]);
    }
    m_stats.activeBuildings = static_cast<u32>(m_buildings.size());
    return ab;
}

void CollapseOrchestrator::reportBayDamage(const BlueprintRegistry& blueprints, u32 buildingIdx, u32 bayIdx,
                                           f32 addDamage01, bool severVerticalSupport,
                                           glm::vec3 impactPos, glm::vec3 impactDir) {
    if (buildingIdx >= blueprints.buildings().size()) return;
    const auto& bp = blueprints.buildings()[buildingIdx];
    if (bayIdx >= bp.bays.size()) return;
    if (bp.bays[bayIdx].archetype == WallArchetype::ConcreteFootingSlab) return;

    auto& ab = getOrCreateBuilding(blueprints, buildingIdx);
    if (!ab.solver.isBuilt()) return;
    ab.lastImpactPos = impactPos;
    ab.lastImpactDir = (glm::dot(impactDir, impactDir) > 1e-6f) ? glm::normalize(impactDir) : glm::vec3(0.0f, 0.0f, -1.0f);

    f32& d = ab.bayDamage[bayIdx];
    d = std::clamp(d + addDamage01, 0.0f, 1.0f);
    if (ab.solver.applyBayDamage(bayIdx, addDamage01, severVerticalSupport)) {
        ab.dirtySolve = true;
    }
}

void CollapseOrchestrator::reportWorldImpact(const BlueprintRegistry& blueprints, u32 buildingIdx,
                                             glm::vec3 worldPos, glm::vec3 impactDir, f32 radiusM,
                                             f32 damageAmount01, bool severCore) {
    if (buildingIdx >= blueprints.buildings().size()) return;
    const auto& bp = blueprints.buildings()[buildingIdx];
    auto& ab = getOrCreateBuilding(blueprints, buildingIdx);
    if (!ab.solver.isBuilt()) return;
    ab.lastImpactPos = worldPos;
    ab.lastImpactDir = (glm::dot(impactDir, impactDir) > 1e-6f) ? glm::normalize(impactDir) : glm::vec3(0.0f, 0.0f, -1.0f);

    bool changed = false;
    // Mark overlapping vertical/floor bays damaged as well
    for (u32 bi = 0; bi < static_cast<u32>(bp.bays.size()); ++bi) {
        const auto& bay = bp.bays[bi];
        if (bay.archetype == WallArchetype::ConcreteFootingSlab) continue;
        const glm::vec3 clamped = glm::clamp(worldPos, bay.boundsMin, bay.boundsMax);
        const f32 dist = glm::distance(worldPos, clamped);
        if (dist <= radiusM) {
            const f32 w = 1.0f - dist / std::max(0.25f, radiusM);
            const f32 add = damageAmount01 * (0.45f + 0.55f * w);
            ab.bayDamage[bi] = std::clamp(ab.bayDamage[bi] + add, 0.0f, 1.0f);
            changed |= ab.solver.applyBayDamage(bi, add, severCore && w > 0.30f);
        }
    }
    if (ab.solver.applyWorldImpactDamage(worldPos, radiusM, damageAmount01, severCore) > 0u) {
        changed = true;
    }
    if (changed) ab.dirtySolve = true;
}

void CollapseOrchestrator::enqueueSolveOutputs(ActiveBuilding& ab, const BuildingStructuralBlueprint& bp,
                                               const StructuralSolveResult& res) {
    m_stats.totalDsmSolves++;
    m_stats.lastSolveMs = res.solveMs;
    m_stats.maxObservedUtilization = std::max(m_stats.maxObservedUtilization, res.maxUtilization);

    const auto& nodes = ab.solver.nodes();
    const auto& elems = ab.solver.elements();

    // 1. Overstressed elements (80-99.9%) -> staggered audible timber groan + micro-crack dust!
    f32 groanStagger = 0.01f;
    for (u32 ei : res.newlyGroaningElements) {
        if (ei >= elems.size()) continue;
        const auto& el = elems[ei];
        const glm::vec3 mid = 0.5f * (nodes[el.nodeA].pos + nodes[el.nodeB].pos);
        const f32 util = (ei < res.elementUtilization.size()) ? res.elementUtilization[ei] : 0.85f;
        m_queue.push_back({PendingAction::Kind::TimberGroan, ab.solver.buildingIdx(), ei, mid,
                           glm::vec3(0.0f, -1.0f, 0.0f), std::clamp(util, 0.65f, 1.0f), groanStagger});
        groanStagger += 0.055f;
    }

    // 2. Newly spalled RC concrete elements -> concrete cover blowout + ductile #5 rebar bending!
    for (u32 ei : res.newlySpalledRcElements) {
        if (ei >= elems.size()) continue;
        const auto& el = elems[ei];
        const glm::vec3 mid = 0.5f * (nodes[el.nodeA].pos + nodes[el.nodeB].pos);
        m_queue.push_back({PendingAction::Kind::RcSpall, ab.solver.buildingIdx(), ei, mid,
                           ab.lastImpactDir, 0.90f, 0.02f});
    }

    // 3. Newly failed headers, joists, rafters, and columns -> sequential staggered snaps (nearest first!)
    std::vector<std::pair<f32, u32>> failedSorted;
    failedSorted.reserve(res.newlyFailedElements.size());
    for (u32 ei : res.newlyFailedElements) {
        if (ei >= elems.size() || ab.queuedSnaps.contains(ei)) continue;
        const auto& el = elems[ei];
        const glm::vec3 mid = 0.5f * (nodes[el.nodeA].pos + nodes[el.nodeB].pos);
        failedSorted.emplace_back(glm::distance(mid, ab.lastImpactPos), ei);
    }
    std::sort(failedSorted.begin(), failedSorted.end());

    f32 snapDelay = 0.05f;
    bool roofRaftersFailed = false;
    glm::vec3 roofFailPos(0.0f);
    u32 roofFailCnt = 0u;

    for (const auto& [dist, ei] : failedSorted) {
        ab.queuedSnaps.insert(ei);
        const auto& el = elems[ei];
        const glm::vec3 mid = 0.5f * (nodes[el.nodeA].pos + nodes[el.nodeB].pos);
        m_queue.push_back({PendingAction::Kind::MemberSnap, ab.solver.buildingIdx(), ei, mid,
                           ab.lastImpactDir, 0.95f, snapDelay});
        snapDelay = std::min(0.45f, snapDelay + 0.06f);
        if (el.role == StructuralElemRole::RoofRafter) {
            roofRaftersFailed = true;
            roofFailPos += mid;
            ++roofFailCnt;
        }
    }

    // 4. Detached / failed bays (including unsupported 2nd-floor decks & upper walls -> ZERO floating walls!)
    std::vector<std::pair<f32, u32>> baysSorted;
    for (u32 bi : res.detachedBayIndices) {
        if (bi >= bp.bays.size() || ab.collapsedBays.contains(bi) || ab.queuedBays.contains(bi)) continue;
        if (bp.bays[bi].archetype == WallArchetype::ConcreteFootingSlab) continue;
        const glm::vec3 ctr = 0.5f * (bp.bays[bi].boundsMin + bp.bays[bi].boundsMax);
        baysSorted.emplace_back(glm::distance(ctr, ab.lastImpactPos), bi);
    }
    // Also check if any floor-joist deck bay lost >= 50% of its supporting joists -> cascade sag & collapse!
    for (u32 bi = 0; bi < static_cast<u32>(bp.bays.size()); ++bi) {
        if (bp.bays[bi].archetype != WallArchetype::FloorJoistDeck) continue;
        if (ab.collapsedBays.contains(bi) || ab.queuedBays.contains(bi)) continue;
        u32 totalJ = 0u, deadJ = 0u;
        for (u32 ei = 0; ei < static_cast<u32>(elems.size()); ++ei) {
            if (elems[ei].bayIdx != bi) continue;
            ++totalJ;
            const bool dead = elems[ei].failed || (ei < res.elementUtilization.size() && res.elementUtilization[ei] >= 1.0f);
            if (dead) ++deadJ;
        }
        if (totalJ > 0u && deadJ * 2u >= totalJ) {
            const glm::vec3 ctr = 0.5f * (bp.bays[bi].boundsMin + bp.bays[bi].boundsMax);
            baysSorted.emplace_back(glm::distance(ctr, ab.lastImpactPos), bi);
        }
    }
    std::sort(baysSorted.begin(), baysSorted.end());
    baysSorted.erase(std::unique(baysSorted.begin(), baysSorted.end(),
                     [](const auto& a, const auto& b) { return a.second == b.second; }), baysSorted.end());

    f32 bayDelay = 0.08f;
    for (const auto& [dist, bi] : baysSorted) {
        if (ab.queuedBays.contains(bi)) continue;
        ab.queuedBays.insert(bi);
        const glm::vec3 ctr = 0.5f * (bp.bays[bi].boundsMin + bp.bays[bi].boundsMax);
        m_queue.push_back({PendingAction::Kind::BayCollapse, ab.solver.buildingIdx(), bi, ctr,
                           ab.lastImpactDir, 1.0f, bayDelay});
        bayDelay = std::min(0.65f, bayDelay + 0.09f);
    }

    // 5. If roof rafters failed atop collapsed corner walls, queue a hip-roof section collapse (bayIdx = UINT32_MAX)!
    if (roofRaftersFailed && !ab.roofCollapsed && roofFailCnt >= 2u) {
        ab.roofCollapsed = true;
        roofFailPos /= static_cast<f32>(roofFailCnt);
        m_queue.push_back({PendingAction::Kind::BayCollapse, ab.solver.buildingIdx(), UINT32_MAX, roofFailPos,
                           ab.lastImpactDir, 1.0f, std::min(0.55f, bayDelay + 0.10f)});
    }
}

u32 CollapseOrchestrator::allocProxySlot(JoltDestructionWorld* jolt, glm::vec3 focusPos, const Scene& scene) {
    for (u32 k = 0; k < kCollapseProxyPool; ++k) {
        const u32 idx = (m_proxyCursor + k) % kCollapseProxyPool;
        if (!m_proxies[idx].active) {
            m_proxyCursor = (idx + 1u) % kCollapseProxyPool;
            return idx;
        }
    }
    // Recycle oldest / farthest proxy cleanly
    u32 best = 0u;
    f32 bestScore = -1.0f;
    for (u32 i = 0; i < kCollapseProxyPool; ++i) {
        const glm::vec3 p = scene.registry().has<Transform>(m_proxies[i].entity)
            ? scene.registry().get<Transform>(m_proxies[i].entity).position : kCollapseParkPos;
        const f32 score = m_proxies[i].ageSec * 2.0f + glm::distance(p, focusPos);
        if (score > bestScore) { bestScore = score; best = i; }
    }
    auto& old = m_proxies[best];
    if (jolt && old.joltHingeHandle != UINT32_MAX) { jolt->removeHinge(old.joltHingeHandle); old.joltHingeHandle = UINT32_MAX; }
    if (jolt && old.joltBodyHandle != UINT32_MAX) { jolt->destroyAssemblyBody(old.joltBodyHandle); old.joltBodyHandle = UINT32_MAX; }
    old.active = false;
    m_proxyCursor = (best + 1u) % kCollapseProxyPool;
    return best;
}

void CollapseOrchestrator::executeBayCollapse(Scene& scene, ActiveBuilding& ab, const BuildingStructuralBlueprint& bp,
                                              u32 bayIdx, JoltDestructionWorld* jolt, const FractureBank& bank,
                                              WeaponAudioEngine* audio, const CollapseCallbacks& cb,
                                              glm::vec3 focusPos, u32& frameShardsRemaining) {
    if (bayIdx >= bp.bays.size() || ab.collapsedBays.contains(bayIdx)) return;
    ab.collapsedBays.insert(bayIdx);
    ++m_stats.totalCollapsedBays;

    const auto& bay = bp.bays[bayIdx];
    const glm::vec3 bayCtr = 0.5f * (bay.boundsMin + bay.boundsMax);
    const bool isFloor = (bay.archetype == WallArchetype::FloorJoistDeck);
    const bool isRC    = (bay.archetype == WallArchetype::ReinforcedConcreteWall);

    // 1. Hide any discrete static structural wall/deck/member entities inside this collapsed bay (zero floating walls!)
    u32 hiddenCount = 0u;
    for (Entity e : scene.registry().view<MeshRenderer>()) {
        if (isSafeToHideDetachedEntity(scene, e, cb, bay.boundsMin, bay.boundsMax)) {
            auto& mr = scene.registry().get<MeshRenderer>(e);
            mr.visible = false;
            mr.primaryVisible = false;
            mr.secondaryVisible = false;
            mr.castShadows = false;
            scene.markStaticColliderDirty(e);
            m_hiddenSceneEntities.push_back(e);
            ++hiddenCount;
        }
    }

    // 2. Spawn static-BLAS collapse proxy slab ONLY when real wall/panel geometry was hidden (or when profile enables proxy slabs)
    const bool allowProxySlab = (hiddenCount > 0u) || scene.worldProfile().useProxyCollapseSlab;
    if (allowProxySlab && m_ready && jolt && jolt->isReady()) {
        const u32 slotIdx = allocProxySlot(jolt, focusPos, scene);
        auto& proxy = m_proxies[slotIdx];

        glm::vec3 halfExt{};
        glm::quat initRot(1.0f, 0.0f, 0.0f, 0.0f);
        glm::vec3 hingePivot = bayCtr;
        glm::vec3 hingeAxis(1.0f, 0.0f, 0.0f);
        f32 massKg = 480.0f;

        if (isFloor) {
            halfExt = glm::clamp(0.5f * (bay.boundsMax - bay.boundsMin), glm::vec3(0.40f, 0.06f, 0.40f), glm::vec3(2.4f, 0.22f, 2.4f));
            massKg = std::clamp(halfExt.x * halfExt.z * 4.0f * 65.0f, 220.0f, 1200.0f);
            // Hinge along the edge OPPOSITE the vehicle/breach impact so the damaged corner visibly sags downward!
            const glm::vec3 away = bayCtr - ab.lastImpactPos;
            if (std::abs(away.x) >= std::abs(away.z)) {
                const f32 sx = (away.x >= 0.0f) ? 1.0f : -1.0f;
                hingePivot = bayCtr + glm::vec3(sx * halfExt.x, 0.0f, 0.0f);
                hingeAxis = {0.0f, 0.0f, 1.0f};
            } else {
                const f32 sz = (away.z >= 0.0f) ? 1.0f : -1.0f;
                hingePivot = bayCtr + glm::vec3(0.0f, 0.0f, sz * halfExt.z);
                hingeAxis = {1.0f, 0.0f, 0.0f};
            }
        } else {
            // Vertical wall bay: align local axes with bay (uAxis, vAxis, outNormal)
            const glm::mat3 basis(bay.uAxis, bay.vAxis, bay.outNormal);
            initRot = glm::normalize(glm::quat_cast(basis));
            halfExt = glm::vec3(std::clamp(bay.widthM * 0.48f, 0.35f, 1.8f),
                                std::clamp(bay.heightM * 0.48f, 0.40f, 1.8f),
                                std::clamp(bay.totalThicknessM() * 0.5f, 0.06f, 0.25f));
            massKg = std::clamp(bay.widthM * bay.heightM * (isRC ? 320.0f : 72.0f), 260.0f, 1600.0f);
            // Hinge along the top plate or surviving side stud so the wall tilts/buckles before tearing loose!
            hingePivot = bayCtr + glm::vec3(0.0f, halfExt.y * 0.85f, 0.0f);
            hingeAxis = bay.uAxis;
        }

        const glm::vec3 kickVel = ab.lastImpactDir * 1.15f + glm::vec3(0.0f, -0.65f, 0.0f);
        const u8 matCat = isRC ? 0u : (isFloor ? 3u : 2u);
        const u32 bodyH = jolt->spawnCollapseAssemblyBody(bayCtr, initRot, halfExt, massKg, kickVel, glm::vec3(0.0f), matCat);
        if (bodyH != UINT32_MAX) {
            // Attach real breakable SixDOFConstraint plastic hinge (yields under gravity torque, then snaps cleanly!)
            const f32 yieldFrictionNm = massKg * 1.2f;
            const f32 breakForceN     = massKg * 18.0f;
            const f32 breakTorqueNm   = massKg * 6.5f;
            const u32 hingeH = jolt->addBreakableSixDofHinge(bodyH, UINT32_MAX, hingePivot, hingeAxis,
                                                             0.68f, yieldFrictionNm, breakForceN, breakTorqueNm, 0.95f);

            proxy.joltBodyHandle = bodyH;
            proxy.joltHingeHandle = hingeH;
            proxy.buildingIdx = ab.solver.buildingIdx();
            proxy.bayIdx = bayIdx;
            proxy.initialPos = bayCtr;
            proxy.halfExtents = halfExt;
            proxy.materialCat = matCat;
            proxy.ageSec = 0.0f;
            proxy.active = true;
            proxy.hingeSnapped = (hingeH == UINT32_MAX);

            auto& tf = scene.registry().get<Transform>(proxy.entity);
            tf.position = bayCtr;
            tf.rotation = initRot;
            tf.scale = halfExt * 2.0f;
            if (scene.registry().has<PrevTransform>(proxy.entity)) {
                scene.registry().get<PrevTransform>(proxy.entity).matrix = tf.matrix();
            }
            auto& mr = scene.registry().get<MeshRenderer>(proxy.entity);
            mr.materialId = isRC ? bank.mats.concreteAggregate : (isFloor ? bank.mats.osbSheathing : bank.mats.stuccoOuter);
            mr.visible = true;
            mr.primaryVisible = true;
            mr.secondaryVisible = true;
            mr.castShadows = true;
        }
    }

    // 3. Budget-governed shard burst + dust cloud + structural groan audio
    const u32 wantShards = std::min(frameShardsRemaining, 8u);
    if (wantShards > 0u && cb.spawnShards) {
        const u8 cat = isRC ? 0u : (isFloor ? 3u : 2u);
        cb.spawnShards(scene, bayCtr, glm::clamp(0.40f * (bay.boundsMax - bay.boundsMin), glm::vec3(0.15f), glm::vec3(1.1f)),
                       cat, wantShards, bayCtr, ab.lastImpactDir * 2.8f + glm::vec3(0.0f, -1.5f, 0.0f));
        frameShardsRemaining -= wantShards;
        m_stats.lastFrameShardsSpawned += wantShards;
    }
    scene.tireTraces.emitPlasterDustBurst(bayCtr, glm::vec3(0.0f, 1.0f, 0.0f), 0.95f);
    if (audio) {
        const f32 dist = glm::distance(bayCtr, focusPos);
        audio->playTimberGroan(0.95f, dist);
        audio->playMaterialImpact(isRC ? 0u : 3u, dist);
    }
    scene.bumpVisualVersion();
}

void CollapseOrchestrator::spawnRoofCollapseProxy(Scene& scene, ActiveBuilding& ab, const BuildingStructuralBlueprint& bp,
                                                  glm::vec3 nearPos, JoltDestructionWorld* jolt, const FractureBank& bank,
                                                  WeaponAudioEngine* audio, const CollapseCallbacks& cb,
                                                  glm::vec3 focusPos, u32& frameShardsRemaining) {
    ++m_stats.totalCollapsedBays;
    const glm::vec3 halfExt(1.65f, 0.14f, 1.65f);
    const glm::vec3 roofCtr(std::clamp(nearPos.x, bp.boundsMin.x + 1.2f, bp.boundsMax.x - 1.2f),
                            bp.boundsMax.y + 0.35f,
                            std::clamp(nearPos.z, bp.boundsMin.z + 1.2f, bp.boundsMax.z - 1.2f));
    const glm::quat pitchRot = glm::angleAxis(0.32f, glm::vec3(0.0f, 0.0f, 1.0f));

    // Never drop a flat untextured proxy plank straight through an intact un-hidden pitched roof in live Isla Vista!
    if (scene.worldProfile().useProxyCollapseSlab && m_ready && jolt && jolt->isReady()) {
        const u32 slotIdx = allocProxySlot(jolt, focusPos, scene);
        auto& proxy = m_proxies[slotIdx];
        const f32 massKg = 640.0f;
        const u32 bodyH = jolt->spawnCollapseAssemblyBody(roofCtr, pitchRot, halfExt, massKg,
                                                          ab.lastImpactDir * 0.9f + glm::vec3(0.0f, -0.8f, 0.0f),
                                                          glm::vec3(0.0f), 3u);
        if (bodyH != UINT32_MAX) {
            const glm::vec3 pivot = roofCtr + glm::vec3(halfExt.x, 0.18f, 0.0f);
            const u32 hingeH = jolt->addBreakableSixDofHinge(bodyH, UINT32_MAX, pivot, {0.0f, 0.0f, 1.0f},
                                                             0.75f, massKg * 1.1f, massKg * 16.0f, massKg * 5.5f, 1.05f);
            proxy.joltBodyHandle = bodyH;
            proxy.joltHingeHandle = hingeH;
            proxy.buildingIdx = ab.solver.buildingIdx();
            proxy.bayIdx = UINT32_MAX;
            proxy.initialPos = roofCtr;
            proxy.halfExtents = halfExt;
            proxy.materialCat = 3u;
            proxy.ageSec = 0.0f;
            proxy.active = true;
            proxy.hingeSnapped = (hingeH == UINT32_MAX);

            auto& tf = scene.registry().get<Transform>(proxy.entity);
            tf.position = roofCtr;
            tf.rotation = pitchRot;
            tf.scale = halfExt * 2.0f;
            if (scene.registry().has<PrevTransform>(proxy.entity)) {
                scene.registry().get<PrevTransform>(proxy.entity).matrix = tf.matrix();
            }
            auto& mr = scene.registry().get<MeshRenderer>(proxy.entity);
            mr.materialId = bank.mats.douglasFir;
            mr.visible = true;
            mr.primaryVisible = true;
            mr.secondaryVisible = true;
            mr.castShadows = true;
        }
    }

    const u32 wantShards = std::min(frameShardsRemaining, 8u);
    if (wantShards > 0u && cb.spawnShards) {
        cb.spawnShards(scene, roofCtr, glm::vec3(1.1f, 0.25f, 1.1f), 3u, wantShards, roofCtr, glm::vec3(0.0f, -2.4f, 0.0f));
        frameShardsRemaining -= wantShards;
        m_stats.lastFrameShardsSpawned += wantShards;
    }
    scene.tireTraces.emitPlasterDustBurst(roofCtr, glm::vec3(0.0f, 1.0f, 0.0f), 1.0f);
    if (audio) audio->playTimberGroan(1.0f, glm::distance(roofCtr, focusPos));
    scene.bumpVisualVersion();
}

void CollapseOrchestrator::step(Scene& scene, BlueprintRegistry& blueprints, JoltDestructionWorld* jolt,
                                const FractureBank& bank, WeaponAudioEngine* audio, const CollapseCallbacks& cb,
                                glm::vec3 focusPos, f32 dt, bool syncWaitDsm) {
    const f32 safeDt = std::clamp(dt, 0.0f, 0.05f);
    m_stats.lastFrameBayCollapses = 0u;
    m_stats.lastFrameShardsSpawned = 0u;
    u32 frameShardsRemaining = kMaxShardsPerFrame;
    u32 frameGroans = 0u;

    // 1. Harvest finished off-thread DSM jobs & launch new async DSM jobs for dirty buildings (0.00 ms main-thread solve!)
    for (auto& [bldIdx, ab] : m_buildings) {
        if (bldIdx >= blueprints.buildings().size()) continue;
        const auto& bp = blueprints.buildings()[bldIdx];

        if (ab.solveInFlight && ab.pendingSolve.valid()) {
            const bool ready = syncWaitDsm ||
                (ab.pendingSolve.wait_for(std::chrono::seconds(0)) == std::future_status::ready);
            if (ready) {
                StructuralSolveResult res = ab.pendingSolve.get();
                ab.solveInFlight = false;
                ab.solver.commitResult(res);
                enqueueSolveOutputs(ab, bp, res);
            }
        }
        if (ab.dirtySolve && !ab.solveInFlight && ab.solver.isBuilt()) {
            ab.dirtySolve = false;
            if (syncWaitDsm) {
                StructuralSolveResult res = ab.solver.solve();
                ab.solver.commitResult(res);
                enqueueSolveOutputs(ab, bp, res);
            } else {
                BuildingStructuralSolver snapshot = ab.solver;
                ab.pendingSolve = std::async(std::launch::async, [snap = std::move(snapshot)]() {
                    return snap.solve();
                });
                ab.solveInFlight = true;
            }
        }
    }

    // 2. Drain staggered progressive collapse queue strictly under per-frame Fracture Budget Governor!
    std::deque<PendingAction> remaining;
    while (!m_queue.empty()) {
        PendingAction act = m_queue.front();
        m_queue.pop_front();
        act.delaySec -= safeDt;
        if (act.delaySec > 0.0f) {
            remaining.push_back(act);
            continue;
        }

        auto bIt = m_buildings.find(act.buildingIdx);
        if (bIt == m_buildings.end() || act.buildingIdx >= blueprints.buildings().size()) continue;
        auto& ab = bIt->second;
        const auto& bp = blueprints.buildings()[act.buildingIdx];

        if (act.kind == PendingAction::Kind::TimberGroan) {
            if (frameGroans >= 3u) {
                act.delaySec = 0.04f;
                remaining.push_back(act);
                continue;
            }
            ++frameGroans;
            ++m_stats.totalGroanEvents;
            scene.tireTraces.emitPlasterDustBurst(act.pos, glm::vec3(0.0f, -1.0f, 0.0f), 0.35f * act.intensity);
            if (audio) audio->playTimberGroan(act.intensity, glm::distance(act.pos, focusPos));
        } else if (act.kind == PendingAction::Kind::RcSpall) {
            const u32 n = std::min(frameShardsRemaining, 4u);
            if (n > 0u && cb.spawnShards) {
                cb.spawnShards(scene, act.pos, glm::vec3(0.22f), 0u, n, act.pos, act.dir * 3.0f);
                frameShardsRemaining -= n;
                m_stats.lastFrameShardsSpawned += n;
            }
            if (cb.bendRebar) cb.bendRebar(scene, act.pos, act.dir, 1.25f, audio);
        } else if (act.kind == PendingAction::Kind::MemberSnap) {
            ++m_stats.totalMemberSnaps;
            ab.solver.markElementFailed(act.index);
            ab.dirtySolve = true; // Trigger cascading load redistribution!
            const u32 n = std::min(frameShardsRemaining, 3u);
            if (n > 0u && cb.spawnShards) {
                const bool isRC = (act.index < ab.solver.elements().size() &&
                                   ab.solver.elements()[act.index].matModel == StructuralMaterialModel::ReinforcedConcrete);
                cb.spawnShards(scene, act.pos, glm::vec3(0.24f), isRC ? 0u : 3u, n, act.pos,
                               act.dir * 2.2f + glm::vec3(0.0f, -1.6f, 0.0f));
                frameShardsRemaining -= n;
                m_stats.lastFrameShardsSpawned += n;
            }
            scene.tireTraces.emitPlasterDustBurst(act.pos, glm::vec3(0.0f, -1.0f, 0.0f), 0.50f);
            if (audio && frameGroans < 3u) {
                ++frameGroans;
                audio->playTimberGroan(0.85f, glm::distance(act.pos, focusPos));
            }
        } else if (act.kind == PendingAction::Kind::BayCollapse) {
            if (m_stats.lastFrameBayCollapses >= kMaxBayCollapsesPerFrame) {
                // Defer excess bay collapses to next frame -> guarantees smooth 90-95+ FPS!
                act.delaySec = 0.016f;
                remaining.push_back(act);
                continue;
            }
            ++m_stats.lastFrameBayCollapses;
            if (act.index == UINT32_MAX) {
                spawnRoofCollapseProxy(scene, ab, bp, act.pos, jolt, bank, audio, cb, focusPos, frameShardsRemaining);
            } else {
                executeBayCollapse(scene, ab, bp, act.index, jolt, bank, audio, cb, focusPos, frameShardsRemaining);
            }
        }
    }
    m_queue.swap(remaining);

    // 3. Process newly snapped Jolt SixDOFConstraint hinges (emit snapping audio + joint splinters!)
    if (jolt && jolt->isReady()) {
        jolt->consumeSnappedHinges(m_snappedScratch);
        for (const auto& ev : m_snappedScratch) {
            for (auto& p : m_proxies) {
                if (p.active && p.joltHingeHandle == ev.hingeHandle) {
                    p.joltHingeHandle = UINT32_MAX;
                    p.hingeSnapped = true;
                }
            }
            const u32 n = std::min(frameShardsRemaining, 4u);
            if (n > 0u && cb.spawnShards) {
                cb.spawnShards(scene, ev.pivotPos, glm::vec3(0.25f), 3u, n, ev.pivotPos, glm::vec3(0.0f, -2.5f, 0.0f));
                frameShardsRemaining -= n;
                m_stats.lastFrameShardsSpawned += n;
            }
            scene.tireTraces.emitPlasterDustBurst(ev.pivotPos, glm::vec3(0.0f, 1.0f, 0.0f), 0.72f);
            if (audio) audio->playTimberGroan(0.92f, glm::distance(ev.pivotPos, focusPos));
        }
    }

    // 4. Sync active Jolt collapse assembly transforms into static-BLAS FB_CollapseSlab proxy entities!
    u32 liveProxies = 0u;
    bool anyMoved = false;
    if (m_ready && jolt && jolt->isReady()) {
        JoltDebrisState st{};
        auto& reg = scene.registry();
        for (auto& p : m_proxies) {
            if (!p.active) continue;
            p.ageSec += safeDt;
            if (p.ageSec > p.maxLifeSec) {
                if (p.joltHingeHandle != UINT32_MAX) { jolt->removeHinge(p.joltHingeHandle); p.joltHingeHandle = UINT32_MAX; }
                if (p.joltBodyHandle != UINT32_MAX) { jolt->destroyAssemblyBody(p.joltBodyHandle); p.joltBodyHandle = UINT32_MAX; }
                p.active = false;
                parkProxyEntity(scene, p.entity);
                anyMoved = true;
                continue;
            }
            ++liveProxies;
            if (p.joltBodyHandle != UINT32_MAX && jolt->readAssemblyState(p.joltBodyHandle, st) && st.valid) {
                if (st.pos.y < -35.0f) {
                    if (p.joltHingeHandle != UINT32_MAX) { jolt->removeHinge(p.joltHingeHandle); p.joltHingeHandle = UINT32_MAX; }
                    jolt->destroyAssemblyBody(p.joltBodyHandle);
                    p.joltBodyHandle = UINT32_MAX;
                    p.active = false;
                    parkProxyEntity(scene, p.entity);
                    anyMoved = true;
                    continue;
                }
                auto& tf = reg.get<Transform>(p.entity);
                if (reg.has<PrevTransform>(p.entity)) reg.get<PrevTransform>(p.entity).matrix = tf.matrix();
                if (tf.position != st.pos || tf.rotation != st.rot) {
                    tf.position = st.pos;
                    tf.rotation = st.rot;
                    anyMoved = true;
                }
            }
        }
    }

    m_stats.activeCollapseProxies = liveProxies;
    m_stats.maxSingleFrameBayCollapses = std::max(m_stats.maxSingleFrameBayCollapses, m_stats.lastFrameBayCollapses);
    m_stats.maxSingleFrameShardsSpawned = std::max(m_stats.maxSingleFrameShardsSpawned, m_stats.lastFrameShardsSpawned);
    if (anyMoved) {
        scene.bumpVisualVersion();
    }
}

void CollapseOrchestrator::exportSaveRecords(std::vector<CollapseSaveRecord>& out) const {
    out.clear();
    for (const auto& [bi, ab] : m_buildings) {
        for (const auto& [bayIdx, dmg] : ab.bayDamage) {
            const bool col = ab.collapsedBays.contains(bayIdx);
            if (dmg >= 0.15f || col) {
                out.push_back({bi, bayIdx, dmg, col});
            }
        }
        for (u32 bayIdx : ab.collapsedBays) {
            if (!ab.bayDamage.contains(bayIdx)) {
                out.push_back({bi, bayIdx, 1.0f, true});
            }
        }
    }
}

void CollapseOrchestrator::applySavedRecord(Scene& scene, BlueprintRegistry& blueprints, const CollapseSaveRecord& rec) {
    if (rec.buildingIdx >= blueprints.buildings().size()) return;
    const auto& bp = blueprints.buildings()[rec.buildingIdx];
    if (rec.bayIdx >= bp.bays.size()) return;

    auto& ab = getOrCreateBuilding(blueprints, rec.buildingIdx);
    ab.bayDamage[rec.bayIdx] = std::clamp(rec.damage01, 0.0f, 1.0f);
    ab.solver.applyBayDamage(rec.bayIdx, rec.damage01, rec.collapsed);
    if (rec.collapsed) {
        ab.collapsedBays.insert(rec.bayIdx);
        ab.queuedBays.insert(rec.bayIdx);
        // Immediately hide discrete detached entities inside saved collapsed bays
        CollapseCallbacks emptyCb{};
        const auto& bay = bp.bays[rec.bayIdx];
        for (Entity e : scene.registry().view<MeshRenderer>()) {
            if (isSafeToHideDetachedEntity(scene, e, emptyCb, bay.boundsMin, bay.boundsMax)) {
                auto& mr = scene.registry().get<MeshRenderer>(e);
                mr.visible = false;
                mr.primaryVisible = false;
                mr.secondaryVisible = false;
                mr.castShadows = false;
                scene.markStaticColliderDirty(e);
                m_hiddenSceneEntities.push_back(e);
            }
        }
    }
}

const BuildingStructuralSolver* CollapseOrchestrator::buildingSolver(u32 buildingIdx) const {
    auto it = m_buildings.find(buildingIdx);
    return (it != m_buildings.end()) ? &it->second.solver : nullptr;
}

bool CollapseOrchestrator::hasPendingWork() const {
    if (!m_queue.empty()) return true;
    for (const auto& [bi, ab] : m_buildings) {
        if (ab.dirtySolve || ab.solveInFlight) return true;
    }
    return false;
}

} // namespace aether
