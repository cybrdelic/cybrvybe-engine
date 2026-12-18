// Example 05 — 3D Navier-Stokes Volumetric Fire Braziers & Froxel Atmospheric Fog.
// Builds a nocturnal basalt sanctuary with dual wrought-iron fire braziers, dark rising
// smoke, reflective water basin, and fluted stone colonnade.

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

constexpr ShowcaseSceneId kFireFluidId =
    static_cast<ShowcaseSceneId>(static_cast<u32>(ShowcaseSceneId::WorldPluginBase) + 102u);

class FireFluidWorld final : public IWorldModule {
public:
    FireFluidWorld() {
        m_profile.id = "example_fire_fluid";
        m_profile.displayName = "Example 05 - Volumetric 3D Fire & Froxel Fog";
        m_profile.saveSubdir = "ExampleFireFluid";
    }

    ShowcaseSceneId id() const override { return kFireFluidId; }
    const WorldProfile& profile() const override { return m_profile; }
    std::vector<std::string_view> cliAliases() const override {
        return {"example-fire-fluid", "fire-fluid"};
    }

    void load(Scene& scene) override {
        auto& env = scene.environment();
        env.sunDir = glm::normalize(glm::vec3(0.25f, 0.36f, -0.90f));
        env.sunIntensity = 1800.0f;
        env.sunColor = {0.42f, 0.58f, 0.92f};
        env.skyExposure = 0.14f;
        env.fogDensity = 0.022f;
        env.fogHeightFalloff = 0.08f;
        env.godRayStrength = 0.92f;
        env.hgG = 0.78f;
        env.exposureEV100 = 9.2f;
        env.defaultCamPos = {0.0f, 1.95f, 6.2f};
        env.defaultOrbitTarget = {0.0f, 1.25f, -0.4f};
        env.defaultFocalMm = 35.0f;
        env.defaultFStop = 2.8f;

        const u32 basaltMat = scene.addMaterial(
            materials::makeMatte("DarkBasalt", {0.08f, 0.085f, 0.095f}, 0.36f,
                                 ProceduralMaterialType::ArchitecturalConcrete, 1.0f));
        const u32 stoneMat = scene.addMaterial(
            materials::makeMatte("CarvedStone", {0.26f, 0.24f, 0.22f}, 0.58f,
                                 ProceduralMaterialType::TravertineMarble, 0.6f));
        const u32 waterMat = scene.addMaterial(materials::makeWater("SanctuaryWater"));

        auto place = [&](u32 meshId, u32 matId, glm::vec3 pos) {
            Entity e = scene.registry().create();
            Transform tf{};
            tf.position = pos;
            scene.registry().emplace<Transform>(e, tf);
            scene.registry().emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
        };

        const u32 floorId = scene.addMesh(procedural::createSubdividedPlane(26.0f, 26.0f, 4, 4, false));
        const u32 waterId = scene.addMesh(procedural::createSubdividedPlane(5.4f, 4.4f, 16, 16, false));
        const u32 colId   = scene.addMesh(procedural::createFlutedColumn(0.34f, 4.8f, 18, 64, 8));
        const u32 archId  = scene.addMesh(procedural::createArchway(5.2f, 4.8f, 0.60f, 0.66f, 28));
        const u32 wallId  = scene.addMesh(procedural::createBeveledBox({6.5f, 2.4f, 0.30f}, 0.03f, 2));

        place(floorId, basaltMat, {0.0f, 0.0f, 0.0f});
        place(waterId, waterMat, {0.0f, 0.06f, 1.2f});
        place(archId, stoneMat, {0.0f, 0.0f, -3.6f});
        place(wallId, basaltMat, {0.0f, 2.4f, -6.2f});
        for (f32 x : {-3.6f, 3.6f}) {
            for (f32 z : {-1.8f, 1.8f}) {
                place(colId, stoneMat, {x, 0.0f, z});
            }
        }

        // Two wrought-iron volumetric 3D Navier-Stokes fire braziers
        scene.spawnFireBrazierFixture({-1.65f, 0.0f, -0.8f}, {1.0f, 0.44f, 0.12f}, 34000.0f);
        scene.spawnFireBrazierFixture({ 1.65f, 0.0f, -0.8f}, {1.0f, 0.48f, 0.14f}, 34000.0f);
        scene.setAutoDriveBrazierLights(true);
        scene.setBrazierBaseLightPower(2800.0f);
        scene.addSpotLight({0.0f, 5.2f, -1.6f}, {0.0f, -1.0f, 0.25f}, {0.48f, 0.72f, 1.0f}, 6500.0f, 18.0f, 36.0f);
        scene.rebuildEmissiveLights();
    }

private:
    WorldProfile m_profile{};
};

} // namespace

int main(int argc, char** argv) {
    WorldRegistry::instance().registerModule(std::make_unique<FireFluidWorld>());
    std::printf("[INFO] Example 05: Volumetric 3D Fire Braziers & Froxel Fog plugin registered\n");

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
    char defaultWorld[] = "example-fire-fluid";
    args.push_back(flagScene);
    args.push_back(defaultWorld);
    return runAetherApp(static_cast<int>(args.size()), args.data());
}
