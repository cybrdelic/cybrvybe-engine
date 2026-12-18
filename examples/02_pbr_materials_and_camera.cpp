// Example 02 — OpenPBR Material Calibration Gallery & ISO 2720 PhysicalCamera.
// Builds a 5-sphere calibration studio (Matte, Brushed Gold, Dispersive Crystal Glass,
// Obsidian Clearcoat, Subsurface Alabaster) on travertine plinths with a curved studio sweep.

#include "app_entry.hpp"
#include "gameplay/camera.hpp"
#include "scene/material.hpp"
#include "scene/mesh.hpp"
#include "scene/scene.hpp"
#include "scene/world_module.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string_view>
#include <vector>

namespace {

using namespace aether;

constexpr ShowcaseSceneId kPbrGalleryId =
    static_cast<ShowcaseSceneId>(static_cast<u32>(ShowcaseSceneId::WorldPluginBase) + 101u);

class PbrGalleryWorld final : public IWorldModule {
public:
    PbrGalleryWorld() {
        m_profile.id = "example_pbr_gallery";
        m_profile.displayName = "Example 02 - OpenPBR Materials & Physical Camera";
        m_profile.saveSubdir = "ExamplePbrGallery";
    }

    ShowcaseSceneId id() const override { return kPbrGalleryId; }
    const WorldProfile& profile() const override { return m_profile; }
    std::vector<std::string_view> cliAliases() const override {
        return {"example-pbr-gallery", "pbr-gallery"};
    }

    void load(Scene& scene) override {
        auto& env = scene.environment();
        env.sunDir = glm::normalize(glm::vec3(0.45f, 0.62f, 0.64f));
        env.sunIntensity = 82000.0f;
        env.sunColor = {1.0f, 0.94f, 0.86f};
        env.skyExposure = 1.05f;
        env.fogDensity = 0.002f;
        env.exposureEV100 = 14.1f;
        env.defaultCamPos = {0.0f, 1.55f, 7.6f};
        env.defaultOrbitTarget = {0.0f, 0.95f, 0.0f};
        env.defaultFocalMm = 45.0f;
        env.defaultFStop = 4.0f;
        env.defaultFocusDist = 7.6f;

        const u32 studioMat = scene.addMaterial(
            materials::makeMatte("StudioSweep", {0.20f, 0.22f, 0.25f}, 0.72f));
        const u32 plinthMat = scene.addMaterial(
            materials::makeMatte("PlinthMarble", {0.68f, 0.65f, 0.60f}, 0.28f,
                                 ProceduralMaterialType::TravertineMarble, 0.8f));

        const u32 mMatte = scene.addMaterial(
            materials::makeMatte("TerracottaMatte", {0.72f, 0.28f, 0.16f}, 0.82f));
        const u32 mGold = scene.addMaterial(
            materials::makeMetal("BrushedGold", {0.98f, 0.78f, 0.34f}, 0.14f,
                                 ProceduralMaterialType::BrushedMetal, 4.0f, 0.35f));
        const u32 mGlass = scene.addMaterial(
            materials::makeGlass("DispersiveCrystal", {0.94f, 0.99f, 1.0f}, 0.008f, 1.54f,
                                 {0.08f, 0.02f, 0.01f}, 0.045f));
        const u32 mCoat = scene.addMaterial(
            materials::makeClearcoat("CrimsonCarPaint", {0.42f, 0.025f, 0.04f}, 0.24f, 1.0f, 0.015f));
        const u32 mSss = scene.addMaterial(
            materials::makeSubsurface("AlabasterSSS", {0.90f, 0.84f, 0.76f}, {0.98f, 0.42f, 0.16f}, 0.88f, 0.24f));

        const u32 keyMat = scene.addMaterial(
            materials::makeEmissive("KeySoftbox", {1.0f, 0.96f, 0.90f}, 14000.0f));
        const u32 rimMat = scene.addMaterial(
            materials::makeEmissive("CoolRimBox", {0.55f, 0.80f, 1.0f}, 11000.0f));

        auto place = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0, 0, 0}) {
            Entity e = scene.registry().create();
            Transform tf{};
            tf.position = pos;
            tf.rotation = glm::quat(glm::radians(rotDeg));
            scene.registry().emplace<Transform>(e, tf);
            scene.registry().emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
        };

        const u32 backdropMesh = scene.addMesh(procedural::createCurvedBackdrop(20.0f, 16.0f, 7.5f, 3.6f));
        const u32 plinthMesh = scene.addMesh(procedural::createBeveledBox({0.42f, 0.34f, 0.42f}, 0.025f, 3));
        const u32 sphereMesh = scene.addMesh(procedural::createUVSphere(0.42f, 64, 40));
        const u32 softboxMesh = scene.addMesh(procedural::createBox({1.4f, 0.06f, 0.9f}));

        place(backdropMesh, studioMat, {0.0f, 0.0f, -2.0f});
        place(softboxMesh, keyMat, {-2.8f, 3.6f, 2.2f}, {32.0f, -24.0f, 0.0f});
        place(softboxMesh, rimMat, { 3.2f, 3.1f, -1.2f}, {-26.0f, 35.0f, 0.0f});

        const u32 mats[5] = {mMatte, mGold, mGlass, mCoat, mSss};
        for (int i = 0; i < 5; ++i) {
            const f32 x = (static_cast<f32>(i) - 2.0f) * 1.18f;
            place(plinthMesh, plinthMat, {x, 0.34f, 0.0f});
            place(sphereMesh, mats[i], {x, 1.10f, 0.0f});
        }
        scene.rebuildEmissiveLights();
    }

private:
    WorldProfile m_profile{};
};

} // namespace

int main(int argc, char** argv) {
    // Verify ISO 2720 Sunny-16 exposure calibration before starting GPU renderer
    PhysicalCamera cam;
    cam.fStop = 16.0f;
    cam.shutterSpeedInv = 125.0f;
    cam.iso = 100.0f;
    const f32 sunny16 = cam.computeManualEV100();
    if (std::abs(sunny16 - 14.96578f) > 0.02f) {
        std::fprintf(stderr, "[FAIL] Sunny-16 EV100 calibration drift: %.4f\n", sunny16);
        return 1;
    }
    std::printf("[INFO] Example 02: PhysicalCamera ISO 2720 Sunny-16 EV100 = %.3f (PASS)\n", sunny16);

    WorldRegistry::instance().registerModule(std::make_unique<PbrGalleryWorld>());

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
    char defaultWorld[] = "example-pbr-gallery";
    args.push_back(flagScene);
    args.push_back(defaultWorld);
    return runAetherApp(static_cast<int>(args.size()), args.data());
}
