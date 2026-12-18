// Example 04 — Pure-CPU Structural Mechanics (3D Timoshenko DSM + Jolt v5.2.0 6-DOF Hinges).
// Verifies anisotropic Douglas Fir & Reinforced Concrete failure envelopes, intact 2-story
// CSR sparse frame stability, and localized progressive corner collapse with zero full
// static physics BVH rebuilds. Runs in < 1 s with zero Vulkan/GPU dependency.

#include "gameplay/building_blueprint.hpp"
#include "gameplay/destruction.hpp"
#include "gameplay/structural_solver.hpp"
#include "physics/physics.hpp"
#include "scene/material.hpp"
#include "scene/mesh.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <unordered_map>

namespace {

using namespace aether;

void buildTwoStoryTimberBlueprint(BlueprintRegistry& reg) {
    reg.clear();
    const u32 bi = reg.addBuilding("Example_2Story_Timber");
    auto& b = reg.buildings()[bi];
    const f32 x0 = 91.22f, x1 = 100.24f, z0 = 1.04f, z1 = 14.32f;
    // Story 1 exterior 2x6 bearing walls
    reg.addWallBays(b, bi, {x0, -0.20f, z1}, {x1, -0.20f, z1}, 3.04f, {0, 0, 1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    reg.addWallBays(b, bi, {x1, -0.20f, z0}, {x0, -0.20f, z0}, 3.04f, {0, 0, -1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    reg.addWallBays(b, bi, {x1, -0.20f, z1}, {x1, -0.20f, z0}, 3.04f, {1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    reg.addWallBays(b, bi, {x0, -0.20f, z0}, {x0, -0.20f, z1}, 3.04f, {-1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    // Story 2 exterior 2x6 bearing walls
    reg.addWallBays(b, bi, {x0, 2.95f, z1}, {x1, 2.95f, z1}, 2.69f, {0, 0, 1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    reg.addWallBays(b, bi, {x1, 2.95f, z0}, {x0, 2.95f, z0}, 2.69f, {0, 0, -1}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    reg.addWallBays(b, bi, {x1, 2.95f, z1}, {x1, 2.95f, z0}, 2.69f, {1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    reg.addWallBays(b, bi, {x0, 2.95f, z0}, {x0, 2.95f, z1}, 2.69f, {-1, 0, 0}, WallArchetype::WoodFrameExterior2x6, 0.022f, 0.140f, 0.013f, {}, false);
    // Floor joist deck + footing slab
    reg.addSlabBay(b, bi, {93.25f, 2.84f, 1.20f}, {99.98f, 2.95f, 14.16f}, WallArchetype::FloorJoistDeck);
    reg.addSlabBay(b, bi, {91.28f, -0.82f, 1.10f}, {100.18f, -0.36f, 14.26f}, WallArchetype::ConcreteFootingSlab);
}

bool hasPauseFlag(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--pause") == 0) return true;
    }
    return false;
}

} // namespace

int main(int argc, char** argv) {
    using namespace aether;
    const auto t0 = std::chrono::steady_clock::now();
    std::printf("=== CYBRVYBE Engine Example 04: 3D Timoshenko DSM & Jolt v5.2.0 Collapse ===\n");

    // 1. Anisotropic Douglas Fir & Reinforced Concrete material envelopes
    const auto firSafe = BuildingStructuralSolver::evaluateDouglasFirTimber(
        -18000.0f, 1500.0f, 0.0f, 0.0f, 2200.0f, 0.089f * 0.235f, 0.089f, 0.235f, 2.6f, 1.38e-5f, 9.63e-5f);
    const auto firFail = BuildingStructuralSolver::evaluateDouglasFirTimber(
        -25000.0f, 48000.0f, 0.0f, 0.0f, 42000.0f, 0.089f * 0.235f, 0.089f, 0.235f, 2.6f, 1.38e-5f, 9.63e-5f);
    const auto rcHinge = BuildingStructuralSolver::evaluateReinforcedConcrete(
        260000.0f, 25000.0f, 0.0f, 0.0f, 18000.0f, 0.24f * 0.20f, 0.24f, 0.20f, 0.014f, 0.0f);
    if (firSafe.utilization >= 0.65f || firFail.utilization < 1.0f || !firFail.grainSplit || !rcHinge.rebarYielding) {
        std::fprintf(stderr, "[FAIL] Material failure envelope check failed\n");
        return 1;
    }
    std::printf("  [1] Material Envelopes: Timber safeU=%.2f failU=%.2f (split=%d) | RC rebar hinge=%.3f rad\n",
                firSafe.utilization, firFail.utilization, firFail.grainSplit ? 1 : 0, rcHinge.plasticHingeRad);

    // 2. Intact 2-story CSR Sparse 3D Timoshenko DSM solve
    BlueprintRegistry reg;
    buildTwoStoryTimberBlueprint(reg);
    BuildingStructuralSolver solver;
    solver.buildFromBlueprint(0u, reg.buildings()[0]);
    const StructuralSolveResult intact = solver.solve();
    if (!intact.converged || intact.dofCount < 120u || intact.maxUtilization >= 0.58f || !intact.detachedBayIndices.empty()) {
        std::fprintf(stderr, "[FAIL] Intact DSM solve invalid (conv=%d dof=%u maxU=%.3f)\n",
                     intact.converged ? 1 : 0, intact.dofCount, intact.maxUtilization);
        return 1;
    }
    std::printf("  [2] Intact 2-Story DSM: %u DOFs solved in %.2f ms (%u PCG iters, maxU=%.3f, detached=0)\n",
                intact.dofCount, intact.solveMs, intact.pcgIterations, intact.maxUtilization);

    // 3. Coupled Jolt v5.2.0 localized corner impact -> load redistribution -> cascading hinge collapse
    auto scenePtr = std::make_unique<Scene>();
    auto& scene = *scenePtr;
    const u32 concMat = scene.addMaterial(materials::makeMatte("GroundConcrete", {0.5f, 0.5f, 0.5f}, 0.85f));
    MeshData ground = procedural::createBox({28.0f, 0.50f, 32.0f});
    ground.name = "GroundSlab";
    const u32 groundId = scene.addMesh(std::move(ground));
    Entity groundEnt = scene.registry().create();
    scene.registry().emplace<Transform>(groundEnt, Transform{{96.0f, -0.58f, 8.0f}, glm::quat(1, 0, 0, 0), {1, 1, 1}});
    scene.registry().emplace<MeshRenderer>(groundEnt, MeshRenderer{groundId, concMat, true, true, true, true});

    MeshData upperWall = procedural::createBox({2.4f, 2.4f, 0.20f});
    upperWall.name = "Upper_2F_WallPanel";
    const u32 upperWallId = scene.addMesh(std::move(upperWall));
    Entity upperWallEnt = scene.registry().create();
    scene.registry().emplace<Transform>(upperWallEnt, Transform{{92.4f, 4.25f, 14.24f}, glm::quat(1, 0, 0, 0), {1, 1, 1}});
    scene.registry().emplace<MeshRenderer>(upperWallEnt, MeshRenderer{upperWallId, concMat, true, true, true, true});

    auto destrPtr = std::make_unique<DestructionSystem>();
    auto& destr = *destrPtr;
    destr.ensurePools(scene);
    buildTwoStoryTimberBlueprint(destr.blueprints());
    destr.focus({92.5f, 1.5f, 13.5f});

    auto physPtr = std::make_unique<PhysicsWorld>();
    auto& phys = *physPtr;
    (void)phys.raycast(scene, {92.4f, 4.25f, 18.0f}, {0.0f, 0.0f, -1.0f}, 10.0f, true);
    const u64 rebuildsBase = phys.fullStaticRebuildCount();

    destr.onVehicleStructuralImpact(scene, INVALID_ENTITY, {91.45f, 1.15f, 14.20f}, {0.0f, 0.0f, 1.0f},
                                    {2.5f, 0.0f, -12.0f}, 14.5f, 1850.0f, nullptr);
    destr.onVehicleStructuralImpact(scene, INVALID_ENTITY, {93.40f, 1.15f, 14.20f}, {0.0f, 0.0f, 1.0f},
                                    {1.5f, 0.0f, -11.5f}, 14.0f, 1850.0f, nullptr);

    f32 maxDropM = 0.0f;
    std::unordered_map<Entity, f32> initY;
    for (int f = 0; f < 105; ++f) {
        destr.step(scene, phys, 1.0f / 60.0f, nullptr, true);
        for (Entity e : scene.registry().view<MeshRenderer>()) {
            const auto& mr = scene.registry().get<MeshRenderer>(e);
            if (!mr.visible || mr.meshId >= scene.meshes().size()) continue;
            if (scene.meshes()[mr.meshId].name != "FB_CollapseSlab") continue;
            const f32 y = scene.registry().get<Transform>(e).position.y;
            auto [it, _] = initY.emplace(e, y);
            maxDropM = std::max(maxDropM, it->second - y);
        }
    }

    const CollapseStats cs = destr.collapseOrchestrator().stats();
    const u32 snappedHinges = destr.joltWorld() ? destr.joltWorld()->totalSnappedHingeCount() : 0u;
    if (cs.totalDsmSolves < 2u || cs.totalCollapsedBays < 2u || snappedHinges == 0u ||
        maxDropM < 0.35f || phys.fullStaticRebuildCount() != rebuildsBase) {
        std::fprintf(stderr, "[FAIL] Collapse gate failed (solves=%u bays=%u hinges=%u drop=%.2fm rebuilds=%llu)\n",
                     cs.totalDsmSolves, cs.totalCollapsedBays, snappedHinges, maxDropM,
                     static_cast<unsigned long long>(phys.fullStaticRebuildCount() - rebuildsBase));
        return 1;
    }

    const f64 elapsedMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("  [3] Corner Impact Collapse: %u DSM solves, %u/%zu bays collapsed, %u Jolt 6-DOF hinges snapped, maxDrop=%.2f m, 0 BVH rebuilds\n",
                cs.totalDsmSolves, cs.totalCollapsedBays, reg.buildings()[0].bays.size(), snappedHinges, maxDropM);
    std::printf("[PASS] 04_structural_dsm_jolt_collapse (%.1f ms)\n", elapsedMs);

    if (hasPauseFlag(argc, argv)) {
        std::printf("\nPress Enter to close...");
        std::getchar();
    }
    return 0;
}
