// Example 06 — Articulated 15-Bone Skeletal Skinning (LBS) & Categorized Asset Spawner.
// Spawns the procedural 15-bone Cyber-Knight Sentinel + built-in catalog props
// (`prop_torus_relic`, `prop_banker_lamp`), steps 4-bone LBS skinning, and verifies
// ray-picking against placed assets before launching interactive or headless RT.

#include "app_entry.hpp"
#include "scene/material.hpp"
#include "scene/mesh.hpp"
#include "scene/scene.hpp"
#include "scene/world_module.hpp"

#include <cstdio>
#include <memory>
#include <string_view>
#include <vector>

namespace {

using namespace aether;

constexpr ShowcaseSceneId kSkeletalSpawnerId =
    static_cast<ShowcaseSceneId>(static_cast<u32>(ShowcaseSceneId::WorldPluginBase) + 103u);

class SkeletalSpawnerWorld final : public IWorldModule {
public:
    SkeletalSpawnerWorld() {
        m_profile.id = "example_skeletal_spawner";
        m_profile.displayName = "Example 06 - Skeletal LBS & Asset Spawner";
        m_profile.saveSubdir = "ExampleSkeletalSpawner";
    }

    ShowcaseSceneId id() const override { return kSkeletalSpawnerId; }
    const WorldProfile& profile() const override { return m_profile; }
    std::vector<std::string_view> cliAliases() const override {
        return {"example-skeletal-spawner", "skeletal-spawner"};
    }

    void load(Scene& scene) override {
        auto& env = scene.environment();
        env.sunDir = glm::normalize(glm::vec3(-0.48f, 0.54f, 0.69f));
        env.sunIntensity = 86000.0f;
        env.sunColor = {1.0f, 0.92f, 0.80f};
        env.skyExposure = 1.0f;
        env.fogDensity = 0.004f;
        env.exposureEV100 = 14.25f;
        env.defaultCamPos = {0.0f, 1.60f, 5.4f};
        env.defaultOrbitTarget = {0.0f, 0.95f, 0.0f};
        env.defaultFocalMm = 42.0f;
        env.defaultFStop = 4.0f;

        const u32 floorMat = scene.addMaterial(
            materials::makeMatte("ArenaTile", {0.26f, 0.28f, 0.32f}, 0.34f,
                                 ProceduralMaterialType::ArchitecturalConcrete, 1.0f));
        const u32 backdropId = scene.addMesh(procedural::createCurvedBackdrop(18.0f, 14.0f, 7.0f, 3.2f));
        Entity bg = scene.registry().create();
        Transform bgTf{};
        bgTf.position = {0.0f, 0.0f, -2.4f};
        scene.registry().emplace<Transform>(bg, bgTf);
        scene.registry().emplace<PrevTransform>(bg, PrevTransform{bgTf.matrix()});
        scene.registry().emplace<MeshRenderer>(bg, MeshRenderer{backdropId, floorMat, true, true});

        // 1. Spawn articulated 15-bone skinned Cyber-Knight Sentinel + advance LBS clip
        const auto sentinel = scene.spawnSkinnedSentinel({-0.65f, 0.0f, 0.0f}, 0.25f);
        scene.stepAnimations(0.35f);

        // 2. Spawn categorized procedural catalog assets & verify BVH ray-pick
        const int relicSlug = Scene::findCatalogAssetBySlug("prop_torus_relic");
        const int lampSlug  = Scene::findCatalogAssetBySlug("prop_banker_lamp");
        const int gRelic = (relicSlug >= 0) ? scene.spawnCatalogAsset(relicSlug, {1.15f, 0.0f, 0.15f}, -20.0f, 1.15f) : -1;
        const int gLamp  = (lampSlug >= 0)  ? scene.spawnCatalogAsset(lampSlug,  {-1.95f, 0.0f, 0.45f},  25.0f, 1.25f) : -1;

        f32 pickDist = 0.0f;
        const int picked = scene.pickPlacedAsset({1.15f, 0.75f, 3.0f}, {0.0f, 0.0f, -1.0f}, 20.0f, &pickDist);
        std::printf("[INFO] Example 06: Sentinel skelId=%u | spawned relic=%d lamp=%d | rayPick=%d (dist=%.2f m)\n",
                    sentinel.skeletonId, gRelic, gLamp, picked, pickDist);
        if (gRelic < 0 || gLamp < 0 || picked != gRelic) {
            std::fprintf(stderr, "[WARN] Unexpected spawner/pick result (gRelic=%d picked=%d)\n", gRelic, picked);
        }

        scene.addPointLight({-1.95f, 0.65f, 0.45f}, {0.42f, 1.0f, 0.62f}, 420.0f, 0.08f, 8.0f);
        scene.rebuildEmissiveLights();
    }

private:
    WorldProfile m_profile{};
};

} // namespace

int main(int argc, char** argv) {
    WorldRegistry::instance().registerModule(std::make_unique<SkeletalSpawnerWorld>());

    bool hasTarget = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--scene" || arg == "--gltf" || arg == "--scene-pack" || arg == "--self-test") {
            hasTarget = true;
            break;
        }
    }
    if (hasTarget) return runAetherApp(argc, argv);

    std::vector<char*> args(argv, argv + argc);
    char flagScene[] = "--scene";
    char defaultWorld[] = "example-skeletal-spawner";
    args.push_back(flagScene);
    args.push_back(defaultWorld);
    return runAetherApp(static_cast<int>(args.size()), args.data());
}
