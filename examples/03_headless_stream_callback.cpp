// Example 03 — Generic Callback-Driven Headless RT Streaming (`Renderer::runHeadlessSession`).
// Demonstrates driving CYBRVYBE's Vulkan 1.3 path tracer directly from an external simulation
// loop via `HeadlessFrameSyncFn`, orbiting a dynamic light & rotating a crystal torus knot
// across 12 frames and exporting a final PNG without opening any window.

#include "gameplay/camera.hpp"
#include "renderer/renderer.hpp"
#include "scene/material.hpp"
#include "scene/mesh.hpp"
#include "scene/scene.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>

#ifdef _WIN32
#include <windows.h>
#include <shellapi.h>
#endif

int main(int argc, char** argv) {
    using namespace aether;

    std::string outPng = "examples/out/03_headless_stream.png";
    u32 width = 960;
    u32 height = 540;
    u32 frames = 12;
    bool openAfter = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) outPng = argv[++i];
        else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) width = static_cast<u32>(std::stoi(argv[++i]));
        else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) height = static_cast<u32>(std::stoi(argv[++i]));
        else if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) frames = static_cast<u32>(std::stoi(argv[++i]));
        else if (std::strcmp(argv[i], "--show") == 0) openAfter = true;
    }

    Scene scene;
    scene.clear();
    auto& env = scene.environment();
    env.sunDir = glm::normalize(glm::vec3(-0.35f, 0.42f, 0.84f));
    env.sunIntensity = 18000.0f;
    env.sunColor = {0.72f, 0.84f, 1.0f};
    env.skyExposure = 0.45f;
    env.fogDensity = 0.006f;
    env.exposureEV100 = 11.2f;
    env.defaultCamPos = {0.0f, 1.65f, 4.4f};
    env.defaultOrbitTarget = {0.0f, 1.05f, 0.0f};
    env.defaultFocalMm = 45.0f;
    env.defaultFStop = 4.0f;

    const u32 floorMat = scene.addMaterial(
        materials::makeMatte("DarkSlate", {0.09f, 0.10f, 0.12f}, 0.24f,
                             ProceduralMaterialType::ArchitecturalConcrete, 0.9f));
    const u32 plinthMat = scene.addMaterial(
        materials::makeMetal("BrushedSteel", {0.76f, 0.78f, 0.82f}, 0.18f));
    const u32 knotMat = scene.addMaterial(
        materials::makeGlass("SapphireKnot", {0.82f, 0.92f, 1.0f}, 0.012f, 1.56f,
                             {0.35f, 0.14f, 0.02f}, 0.04f));
    const u32 bulbMat = scene.addMaterial(
        materials::makeEmissive("OrbitOrb", {1.0f, 0.52f, 0.18f}, 24000.0f));

    auto place = [&](u32 meshId, u32 matId, glm::vec3 pos) -> Entity {
        Entity e = scene.registry().create();
        Transform tf{};
        tf.position = pos;
        scene.registry().emplace<Transform>(e, tf);
        scene.registry().emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
        return e;
    };

    const u32 backdropId = scene.addMesh(procedural::createCurvedBackdrop(16.0f, 14.0f, 6.0f, 3.0f));
    const u32 plinthId = scene.addMesh(procedural::createBeveledBox({0.62f, 0.36f, 0.62f}, 0.025f, 3));
    const u32 knotId = scene.addMesh(procedural::createTorusKnot(2, 3, 0.50f, 0.18f, 0.10f, 160, 28));
    const u32 bulbId = scene.addMesh(procedural::createUVSphere(0.11f, 16, 12));

    place(backdropId, floorMat, {0.0f, 0.0f, -1.6f});
    place(plinthId, plinthMat, {0.0f, 0.36f, 0.0f});
    const Entity knotEnt = place(knotId, knotMat, {0.0f, 1.38f, 0.0f});
    const Entity orbEnt = place(bulbId, bulbMat, {1.75f, 1.65f, 1.0f});
    scene.addPointLight({1.75f, 1.65f, 1.0f}, {1.0f, 0.58f, 0.22f}, 2200.0f, 0.11f, 14.0f);
    scene.addPointLight({-2.0f, 2.2f, 1.2f}, {0.32f, 0.68f, 1.0f}, 1400.0f, 0.14f, 14.0f);
    scene.rebuildEmissiveLights();

    PhysicalCamera camera;
    camera.applySceneDefaults(env);
    camera.updateBasis(width, height);

    RendererSettings settings{};
    settings.qualityPreset = QualityPreset::High;
    settings.renderScale = 1.0f;
    settings.upscalerMode = UpscalerMode::NativeTSR;
    settings.denoiserEnabled = true;
    settings.volumetricEnabled = true;
    settings.applySceneEnvironmentFX(env);

    Renderer renderer;
    if (!renderer.init(nullptr, width, height, /*headless=*/true, /*enableDlss=*/false)) {
        std::fprintf(stderr, "[FAIL] Headless Vulkan Renderer::init failed\n");
        return 1;
    }

    u32 callbacksInvoked = 0;
    auto onSync = [&](u32 frameIdx, Scene& sc, PhysicalCamera&, Renderer&, bool&) -> bool {
        const f32 ang = static_cast<f32>(frameIdx) * 0.28f;
        auto& kTf = sc.registry().get<Transform>(knotEnt);
        sc.registry().get<PrevTransform>(knotEnt).matrix = kTf.matrix();
        kTf.rotation = glm::angleAxis(ang, glm::vec3(0.0f, 1.0f, 0.0f)) *
                       glm::angleAxis(0.32f, glm::vec3(1.0f, 0.0f, 0.0f));

        const glm::vec3 lightPos(1.85f * std::cos(ang), 1.65f + 0.22f * std::sin(ang * 2.0f), 1.45f * std::sin(ang));
        auto& oTf = sc.registry().get<Transform>(orbEnt);
        sc.registry().get<PrevTransform>(orbEnt).matrix = oTf.matrix();
        oTf.position = lightPos;
        if (!sc.dynamicLights().empty()) {
            sc.dynamicLights()[0].posRadius = glm::vec4(lightPos, 0.11f);
        }
        sc.bumpTransformVersion();
        return true;
    };

    auto onDone = [&](u32) { ++callbacksInvoked; };

    const bool ok = renderer.runHeadlessSession(
        scene, camera, settings, onSync, onDone,
        /*outRawPath=*/"", /*captureExitPng=*/outPng,
        frames, /*fixedDt=*/1.0f / 24.0f, /*warmupFrames=*/4u);
    renderer.shutdown();

    namespace fs = std::filesystem;
    if (!ok || callbacksInvoked != frames || !fs::exists(outPng) || fs::file_size(outPng) < 8192u) {
        std::fprintf(stderr, "[FAIL] Headless session failed (ok=%d callbacks=%u/%u file=%s)\n",
                     ok ? 1 : 0, callbacksInvoked, frames, outPng.c_str());
        return 1;
    }
    std::printf("[PASS] 03_headless_stream_callback | %u/%u frames streamed -> %s (%llu bytes)\n",
                callbacksInvoked, frames, outPng.c_str(),
                static_cast<unsigned long long>(fs::file_size(outPng)));

#ifdef _WIN32
    if (openAfter) {
        const auto absPath = fs::absolute(outPng).wstring();
        ShellExecuteW(nullptr, L"open", absPath.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    }
#endif
    return 0;
}
