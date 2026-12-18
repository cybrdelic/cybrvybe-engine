// Example 01 — Minimal IWorldModule Plugin & Custom Asset Catalog Entry.
// Demonstrates how an external world hooks into cybrvybe-engine via WorldRegistry
// without modifying any engine source code.
//   - Double-click / no args : launches live interactive Vulkan 1.3 RT Studio
//   - --headless --render-frame out.png --samples 24 --width 960 --height 540 : headless PNG capture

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

constexpr ShowcaseSceneId kMinimalWorldId =
    static_cast<ShowcaseSceneId>(static_cast<u32>(ShowcaseSceneId::WorldPluginBase) + 100u);

class MinimalPluginWorld final : public IWorldModule {
public:
    MinimalPluginWorld() {
        m_profile.id = "example_minimal_world";
        m_profile.displayName = "Example 01 - Minimal World Plugin";
        m_profile.saveSubdir = "ExampleMinimalWorld";
    }

    ShowcaseSceneId id() const override { return kMinimalWorldId; }
    const WorldProfile& profile() const override { return m_profile; }
    std::vector<std::string_view> cliAliases() const override {
        return {"example-minimal-world", "minimal-plugin"};
    }

    void registerCatalogEntries(std::vector<AssetCatalogEntry>& out) const override {
        out.push_back(AssetCatalogEntry{
            "example_plugin_relic",
            "Plugin Examples",
            "Plugin: Minimal World Catalog Entry",
            1.0f,
            {},
            true,
            false,
        });
    }

    void load(Scene& scene) override {
        auto& env = scene.environment();
        env.sunDir = glm::normalize(glm::vec3(-0.55f, 0.58f, 0.60f));
        env.sunIntensity = 88000.0f;
        env.sunColor = {1.0f, 0.90f, 0.74f};
        env.skyExposure = 1.15f;
        env.fogDensity = 0.004f;
        env.exposureEV100 = 13.5f;
        env.defaultCamPos = {0.0f, 1.95f, 5.2f};
        env.defaultOrbitTarget = {0.0f, 1.05f, 0.0f};
        env.defaultFocalMm = 40.0f;
        env.defaultFStop = 5.6f;

        const u32 floorMat = scene.addMaterial(
            materials::makeMatte("PluginTravertine", {0.72f, 0.67f, 0.58f}, 0.32f,
                                 ProceduralMaterialType::TravertineMarble, 0.6f));
        const u32 plinthMat = scene.addMaterial(
            materials::makeClearcoat("PluginObsidian", {0.04f, 0.045f, 0.055f}, 0.14f, 1.0f, 0.02f));
        const u32 relicMat = scene.addMaterial(
            materials::makeGlass("PluginEmerald", {0.86f, 0.99f, 0.92f}, 0.012f, 1.54f,
                                 {0.85f, 0.08f, 0.35f}, 0.03f));
        const u32 goldMat = scene.addMaterial(
            materials::makeMetal("PluginGold", {0.96f, 0.76f, 0.34f}, 0.14f));
        const u32 glowMat = scene.addMaterial(
            materials::makeEmissive("PluginBeacon", {1.0f, 0.64f, 0.24f}, 16000.0f));

        auto place = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0, 0, 0}) {
            Entity e = scene.registry().create();
            Transform tf{};
            tf.position = pos;
            tf.rotation = glm::quat(glm::radians(rotDeg));
            scene.registry().emplace<Transform>(e, tf);
            scene.registry().emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
            return e;
        };

        const u32 floorMesh = scene.addMesh(procedural::createSubdividedPlane(22.0f, 22.0f, 4, 4, false));
        const u32 plinthMesh = scene.addMesh(procedural::createBeveledBox({0.75f, 0.42f, 0.75f}, 0.03f, 3));
        const u32 knotMesh = scene.addMesh(procedural::createTorusKnot(2, 3, 0.52f, 0.18f, 0.10f, 160, 28));
        const u32 colMesh = scene.addMesh(procedural::createFlutedColumn(0.28f, 3.6f, 16, 64, 6));
        const u32 orbMesh = scene.addMesh(procedural::createUVSphere(0.14f, 16, 12));

        place(floorMesh, floorMat, {0.0f, 0.0f, 0.0f});
        place(plinthMesh, plinthMat, {0.0f, 0.42f, 0.0f});
        place(knotMesh, relicMat, {0.0f, 1.48f, 0.0f}, {18.0f, 30.0f, 0.0f});
        place(colMesh, floorMat, {-2.6f, 0.0f, -1.8f});
        place(colMesh, floorMat, { 2.6f, 0.0f, -1.8f});
        place(orbMesh, goldMat, {-1.35f, 0.55f, 0.9f});
        place(orbMesh, glowMat, { 1.45f, 1.65f, 0.75f});

        scene.addPointLight({1.45f, 1.65f, 0.75f}, {1.0f, 0.68f, 0.30f}, 950.0f, 0.14f, 14.0f);
        scene.rebuildEmissiveLights();
    }

private:
    WorldProfile m_profile{};
};

} // namespace

int main(int argc, char** argv) {
    WorldRegistry::instance().registerModule(std::make_unique<MinimalPluginWorld>());

    // Self-verify plugin & custom catalog registration before booting Vulkan
    if (WorldRegistry::instance().findByAlias("example-minimal-world") == nullptr) {
        std::fprintf(stderr, "[FAIL] WorldRegistry failed to resolve 'example-minimal-world'\n");
        return 1;
    }
    if (Scene::findCatalogAssetBySlug("example_plugin_relic") < 0) {
        std::fprintf(stderr, "[FAIL] Custom plugin catalog entry 'example_plugin_relic' not registered\n");
        return 1;
    }
    std::printf("[INFO] Example 01: Registered IWorldModule + custom catalog entry (total catalog=%zu)\n",
                Scene::assetCatalog().size());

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
    char defaultWorld[] = "example-minimal-world";
    args.push_back(flagScene);
    args.push_back(defaultWorld);
    return runAetherApp(static_cast<int>(args.size()), args.data());
}
