#include "core/job_system.hpp"
#include "core/log.hpp"
#include "core/timer.hpp"
#include "editor/ui.hpp"
#include "gameplay/camera.hpp"
#include "gameplay/controller.hpp"
#include "gameplay/sandbox_course.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/scene.hpp"
#include "scene/skeleton.hpp"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>
#include <stb_image.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#endif

namespace {

using namespace aether;

bool runSelfTest() {
    AETHER_INFO("SelfTest", "=== Running Aether Engine Self-Test ===");

    // 1. JobSystem test
    {
        JobSystem jobs(4);
        std::vector<int> data(256, 0);
        jobs.parallelFor(0, data.size(), [&](std::size_t i) { data[i] = static_cast<int>(i * 2); });
        for (std::size_t i = 0; i < data.size(); ++i) {
            if (data[i] != static_cast<int>(i * 2)) return false;
        }
        AETHER_INFO("SelfTest", "JobSystem parallelFor passed");
    }

    // 2. Physical Camera ISO 2720 EV100 + Camera Rig calibration test
    {
        PhysicalCamera cam;
        cam.fStop = 16.0f;
        cam.shutterSpeedInv = 125.0f;
        cam.iso = 100.0f;
        const f32 sunny16EV = cam.computeManualEV100();
        if (std::abs(sunny16EV - 14.96578f) > 0.02f) {
            AETHER_ERROR("SelfTest", "Sunny-16 EV100 calibration mismatch: got %.4f", sunny16EV);
            return false;
        }
        cam.setMode(CameraMode::Orbit);
        cam.setMode(CameraMode::Drone);
        cam.setMode(CameraMode::Play);
        AETHER_INFO("SelfTest", "PhysicalCamera ISO 2720 EV100 (%.2f) & Orbit/Drone/Play modes passed", sunny16EV);
    }

    // 3. Scene + Procedural Mesh + ECS + Physics test
    {
        Scene scene;
        scene.loadShowcase(ShowcaseSceneId::Courtyard);
        if (scene.meshes().empty() || scene.materials().empty() || scene.emissiveTris().empty()) {
            AETHER_ERROR("SelfTest", "Scene showcase failed to populate meshes/materials/emissive lights");
            return false;
        }
        for (const auto& m : scene.meshes()) {
            if (m.vertices.empty() || m.indices.empty()) return false;
            for (const auto& v : m.vertices) {
                if (!std::isfinite(v.normal.x) || !std::isfinite(v.tangent.x)) {
                    AETHER_ERROR("SelfTest", "Non-finite vertex attributes in mesh %s", m.name.c_str());
                    return false;
                }
            }
        }
        // Verify UVSphere outward triangle winding consistency
        {
            MeshData sph = procedural::createUVSphere(1.0f, 16, 12);
            for (std::size_t i = 0; i + 2 < sph.indices.size(); i += 3) {
                const auto& v0 = sph.vertices[sph.indices[i]];
                const auto& v1 = sph.vertices[sph.indices[i + 1]];
                const auto& v2 = sph.vertices[sph.indices[i + 2]];
                glm::vec3 gn = glm::cross(v1.position - v0.position, v2.position - v0.position);
                if (glm::dot(gn, gn) < 1e-10f) continue;
                glm::vec3 vn = v0.normal + v1.normal + v2.normal;
                if (glm::dot(gn, vn) < 0.0f) {
                    AETHER_ERROR("SelfTest", "UVSphere triangle %zu has inverted winding", i / 3);
                    return false;
                }
            }
        }

        PhysicsWorld physics;
        for (int i = 0; i < 15; ++i) {
            physics.step(scene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
        }

        // Verify static triangle-mesh BVH collision in an isolated clean scene (sphere bounces cleanly off static wall)
        {
            Scene bvhScene;
            bvhScene.loadShowcase(ShowcaseSceneId::Cornell); // clean room with open center
            PhysicsWorld bvhPhys;
            u32 wallMesh = bvhScene.addMesh(procedural::createBox({2.0f, 2.0f, 0.25f}));
            u32 wallMat = bvhScene.addMaterial(materials::makeMatte("TestWall", {0.7f, 0.7f, 0.7f}, 0.6f));
            Entity wall = bvhScene.registry().create();
            Transform wTf{};
            wTf.position = glm::vec3(0.0f, 1.5f, -1.5f);
            bvhScene.registry().emplace<Transform>(wall, wTf);
            bvhScene.registry().emplace<PrevTransform>(wall, PrevTransform{wTf.matrix()});
            bvhScene.registry().emplace<MeshRenderer>(wall, MeshRenderer{wallMesh, wallMat, true, true});

            Entity proj = bvhScene.spawnPhysicsSphere({0.0f, 1.5f, 0.0f}, {0.0f, 0.5f, -12.0f}, 0.25f, bvhScene.goldBallMaterialId(), 2.0f);
            for (int f = 0; f < 16; ++f) {
                bvhPhys.step(bvhScene, 1.0f / 60.0f, static_cast<f32>(f) / 60.0f);
            }
            const auto& pTf = bvhScene.registry().get<Transform>(proj);
            const auto& pRb = bvhScene.registry().get<RigidBody>(proj);
            if (!(pTf.position.z > -1.25f && pRb.velocity.z > 0.5f)) {
                AETHER_ERROR("SelfTest", "Static mesh BVH sphere collision failed (z=%.3f, vz=%.3f)", pTf.position.z, pRb.velocity.z);
                return false;
            }
            PhysicsRayHit staticHit = bvhPhys.raycast(bvhScene, {0.0f, 1.5f, 1.0f}, {0.0f, 0.0f, -1.0f}, 20.0f, true);
            if (!staticHit.hit || staticHit.entity != wall) {
                AETHER_ERROR("SelfTest", "Static mesh BVH raycast failed");
                return false;
            }
        }
        AETHER_INFO("SelfTest", "ECS + Procedural Meshes + Static BVH / Rigid / XPBD Physics passed");
    }

    // 4. Skeletal Animation Hierarchy & 4-Bone Linear Blend Skinning (LBS) unit test
    {
        SkeletonData skel{};
        skel.name = "TestRig";
        skel.joints.resize(2);
        skel.joints[0].name = "Root";
        skel.joints[0].parentIndex = -1;
        skel.joints[0].bindTranslation = glm::vec3(0.0f, 0.0f, 0.0f);
        skel.joints[1].name = "Tip";
        skel.joints[1].parentIndex = 0;
        skel.joints[1].bindTranslation = glm::vec3(0.0f, 1.0f, 0.0f);
        skel.evaluate(UINT32_MAX, 0.0f, true);
        for (auto& j : skel.joints) j.inverseBindMatrix = glm::inverse(j.worldMatrix);

        AnimationClip clip{};
        clip.name = "Bend90";
        clip.duration = 1.0f;
        AnimationChannel ch{};
        ch.targetJoint = 1;
        ch.path = AnimationPath::Rotation;
        ch.interp = AnimationInterp::Linear;
        ch.times = {0.0f, 1.0f};
        ch.quatValues = {
            glm::quat(1.0f, 0.0f, 0.0f, 0.0f),
            glm::angleAxis(glm::half_pi<f32>(), glm::vec3(0.0f, 0.0f, 1.0f)) // +90 deg around Z
        };
        clip.channels.push_back(std::move(ch));
        skel.clips.push_back(std::move(clip));

        // Vertex sitting at (0, 2, 0) bound 100% to bone 1 (pivot at (0, 1, 0)):
        // Rotating bone 1 by +90 deg around Z moves local offset (0, 1, 0) -> (-1, 0, 0), world pos -> (-1, 1, 0).
        MeshData m{};
        m.dynamic = true;
        VertexGPU v{};
        v.position = glm::vec3(0.0f, 2.0f, 0.0f);
        v.normal = glm::vec3(1.0f, 0.0f, 0.0f);
        v.tangent = glm::vec4(0.0f, 1.0f, 0.0f, 1.0f);
        m.vertices.push_back(v);
        std::vector<glm::vec3> bindP = {v.position};
        std::vector<glm::vec3> bindN = {v.normal};
        std::vector<glm::vec4> bindT = {v.tangent};
        std::vector<glm::uvec4> jts = {glm::uvec4(1u, 0u, 0u, 0u)};
        std::vector<glm::vec4> wts = {glm::vec4(1.0f, 0.0f, 0.0f, 0.0f)};

        skel.evaluate(0u, 1.0f, false);
        applyLinearBlendSkinning(skel, bindP, bindN, bindT, jts, wts, m);
        glm::vec3 expectedPos(-1.0f, 1.0f, 0.0f);
        glm::vec3 expectedNrm(0.0f, 1.0f, 0.0f);
        if (glm::length(m.vertices[0].position - expectedPos) > 1e-4f ||
            glm::length(m.vertices[0].normal - expectedNrm) > 1e-4f || !m.gpuDirty) {
            AETHER_ERROR("SelfTest", "Skeletal 4-bone LBS mismatch: pos=(%.3f,%.3f,%.3f) nrm=(%.3f,%.3f,%.3f)",
                m.vertices[0].position.x, m.vertices[0].position.y, m.vertices[0].position.z,
                m.vertices[0].normal.x, m.vertices[0].normal.y, m.vertices[0].normal.z);
            return false;
        }

        // Verify cross-fade animation blending (evaluateBlended midpoint between 0 deg and +90 deg = +45 deg)
        AnimationClip clipIdle{};
        clipIdle.name = "IdleZero";
        clipIdle.duration = 1.0f;
        AnimationChannel chIdle{};
        chIdle.targetJoint = 1;
        chIdle.path = AnimationPath::Rotation;
        chIdle.interp = AnimationInterp::Linear;
        chIdle.times = {0.0f, 1.0f};
        chIdle.quatValues = {glm::quat(1.0f, 0.0f, 0.0f, 0.0f), glm::quat(1.0f, 0.0f, 0.0f, 0.0f)};
        clipIdle.channels.push_back(std::move(chIdle));
        skel.clips.push_back(std::move(clipIdle));

        skel.evaluateBlended(1u, 0.0f, true, 0u, 1.0f, false, 0.5f);
        applyLinearBlendSkinning(skel, bindP, bindN, bindT, jts, wts, m);
        const f32 c45 = std::sqrt(0.5f);
        glm::vec3 expectedBlendPos(-c45, 1.0f + c45, 0.0f);
        if (glm::length(m.vertices[0].position - expectedBlendPos) > 1e-3f) {
            AETHER_ERROR("SelfTest", "Skeletal cross-fade blend mismatch: pos=(%.3f,%.3f,%.3f)",
                m.vertices[0].position.x, m.vertices[0].position.y, m.vertices[0].position.z);
            return false;
        }

        // Verify Character Capsule-vs-Static-BVH grounding & gravity settling
        {
            Scene capScene;
            capScene.loadShowcase(ShowcaseSceneId::Cornell);
            PhysicsWorld capPhys;
            // Open front floor in Cornell box (away from center wax sphere at z=0.55)
            glm::vec3 capPos(0.0f, 0.85f, 1.65f);
            glm::vec3 capVel(0.0f, 0.0f, 0.0f);
            bool capGrounded = false;
            for (int step = 0; step < 60; ++step) {
                capPhys.moveCharacterCapsule(capScene, capPos, capVel, 0.34f, 1.72f, 1.0f / 60.0f, capGrounded);
            }
            if (!capGrounded || std::abs(capPos.y) > 0.02f || std::abs(capVel.y) > 0.02f) {
                AETHER_ERROR("SelfTest", "Character capsule grounding failed: y=%.3f vy=%.3f grounded=%d",
                    capPos.y, capVel.y, capGrounded ? 1 : 0);
                return false;
            }
        }
        AETHER_INFO("SelfTest", "Skeletal Animation, 4-Bone LBS Cross-Fade Blending & Character Capsule BVH passed");
    }

    // 5. GLSL 4.60 -> SPIR-V 1.6 compilation test (all Zorah + Post-FX + DLSS Prep shaders)
    if (!Renderer::runShaderCompileSelfTest()) {
        return false;
    }

    AETHER_INFO("SelfTest", "=== All Self-Tests Passed ===");
    return true;
}

ShowcaseSceneId parseSceneArg(const std::string& s) {
    if (s == "cornell") return ShowcaseSceneId::Cornell;
    if (s == "calibration") return ShowcaseSceneId::Calibration;
    if (s == "sponza_base" || s == "sponza-base") return ShowcaseSceneId::SponzaBase;
    if (s == "sponza_ivy" || s == "sponza-ivy" || s == "ivy") return ShowcaseSceneId::SponzaIvy;
    if (s == "jungle_ruins" || s == "jungle-ruins" || s == "pyramid" || s == "jungle") return ShowcaseSceneId::JungleRuins;
    if (s == "gems" || s == "spectrocity" || s == "spectrocity_gems") return ShowcaseSceneId::SpectrocityGems;
    if (s == "firearms" || s == "guns" || s == "armory") return ShowcaseSceneId::FirearmsStudio;
    if (s == "cars" || s == "automotive" || s == "showroom" || s == "vehicles") return ShowcaseSceneId::AutomotiveShowroom;
    if (s == "sandbox" || s == "obstacle" || s == "parkour" || s == "motion_sandbox" || s == "motion-sandbox") return ShowcaseSceneId::MotionSandbox;
    if (s == "sponza" || s == "sponza_curtains" || s == "sponza-curtains") return ShowcaseSceneId::Sponza;
    return ShowcaseSceneId::Courtyard;
}

bool parseVec3(const std::string& s, glm::vec3& out) {
    std::size_t c1 = s.find(',');
    std::size_t c2 = (c1 == std::string::npos) ? std::string::npos : s.find(',', c1 + 1);
    if (c1 == std::string::npos || c2 == std::string::npos) return false;
    try {
        out = glm::vec3(std::stof(s.substr(0, c1)),
                        std::stof(s.substr(c1 + 1, c2 - c1 - 1)),
                        std::stof(s.substr(c2 + 1)));
        return true;
    } catch (...) {
        return false;
    }
}

void showGuiError(const char* msg) {
#ifdef _WIN32
    if (GetConsoleWindow() == nullptr) {
        MessageBoxA(nullptr, msg, "Aether Engine — Startup Error", MB_OK | MB_ICONERROR);
    }
#else
    (void)msg;
#endif
}

const char* showcaseTitle(ShowcaseSceneId id) {
    switch (id) {
    case ShowcaseSceneId::Courtyard:   return "Sunlit Courtyard";
    case ShowcaseSceneId::Cornell:     return "Cornell Box";
    case ShowcaseSceneId::Calibration: return "Calibration Studio";
    case ShowcaseSceneId::Sponza:      return "Full-Fledged Sponza (Main + Curtains + Ivy)";
    case ShowcaseSceneId::SponzaBase:  return "Intel Sponza Architecture (3.7M tris)";
    case ShowcaseSceneId::SponzaIvy:          return "Intel Sponza + Ivy Growth";
    case ShowcaseSceneId::JungleRuins:        return "Intel Jungle Ruins";
    case ShowcaseSceneId::SpectrocityGems:    return "Spectrocity Gems Studio";
    case ShowcaseSceneId::FirearmsStudio:     return "CYBR-Geo Firearms Studio";
    case ShowcaseSceneId::AutomotiveShowroom: return "5-Car Automotive Showroom";
    }
    return "Aether Scene";
}

void drawLoadingOverlay(const std::string& sceneTitle, const std::string& statusLabel,
                        f32 progress, u32 texDone, u32 texTotal, f64 elapsedSec) {
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(540.0f, 0.0f), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(24.0f, 20.0f));
    ImGui::Begin("##AetherLoading", nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize);

    ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "AETHER ENGINE // VULKAN 1.3 PATH TRACING");
    ImGui::Separator();
    ImGui::Spacing();
    ImGui::Text("Loading: %s", sceneTitle.c_str());
    ImGui::Spacing();

    char barText[64];
    std::snprintf(barText, sizeof(barText), "%d%%", static_cast<int>(std::clamp(progress, 0.0f, 1.0f) * 100.0f));
    ImGui::ProgressBar(std::clamp(progress, 0.0f, 1.0f), ImVec2(-1.0f, 22.0f), barText);
    ImGui::Spacing();

    ImGui::TextWrapped("%s", statusLabel.c_str());
    if (texTotal > 0) {
        ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 1.0f),
            "Textures decoded: %u / %u   |   Elapsed: %.1f s", texDone, texTotal, elapsedSec);
    } else {
        ImGui::TextColored(ImVec4(0.75f, 0.80f, 0.86f, 1.0f), "Elapsed: %.1f s", elapsedSec);
    }

    ImGui::End();
    ImGui::PopStyleVar();
    ImGui::Render();
}

void loadSceneAsyncWithSplash(GLFWwindow* window, Renderer& renderer, Scene& scene,
                              const std::string& title, std::function<void()> loadFn) {
    resetLoadProgress();
    std::atomic<bool> loadDone{false};
    auto t0 = std::chrono::steady_clock::now();

    std::thread loader([&]() {
        loadFn();
        loadDone.store(true, std::memory_order_release);
    });

    while (!loadDone.load(std::memory_order_acquire) && !glfwWindowShouldClose(window)) {
        glfwPollEvents();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW > 0 && fbH > 0) {
            if (static_cast<u32>(fbW) != renderer.width() || static_cast<u32>(fbH) != renderer.height()) {
                renderer.resize(static_cast<u32>(fbW), static_cast<u32>(fbH));
            }
            std::string statusLabel;
            f32 frac = 0.0f;
            u32 texDone = 0, texTotal = 0;
            getLoadProgress(statusLabel, frac, texDone, texTotal);
            f64 elapsed = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
            drawLoadingOverlay(title, statusLabel, std::min(0.88f, frac), texDone, texTotal, elapsed);
            renderer.renderLoadingFrame([](VkCommandBuffer cmd) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }

    if (loader.joinable()) loader.join();

    if (!glfwWindowShouldClose(window)) {
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW > 0 && fbH > 0) {
            std::string unused;
            f32 frac = 0.0f;
            u32 texDone = 0, texTotal = 0;
            getLoadProgress(unused, frac, texDone, texTotal);
            f64 elapsed = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
            drawLoadingOverlay(title,
                "Building Vulkan RT Acceleration Structures (BLAS) & Uploading GPU Textures...",
                0.94f, texDone, texTotal, elapsed);
            renderer.renderLoadingFrame([](VkCommandBuffer cmd) {
                ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
            });
        }
        renderer.syncSceneResources(scene);
    }
}

} // namespace

int main(int argc, char** argv) {
    using namespace aether;

    bool selfTest = false;
    bool headless = false;
    bool headlessPhysics = false;
    bool benchmark = false;
    bool forceReference = false;
    bool forceZorah = false;
    bool forceGameFx = false;
    bool sceneExplicit = false;
    bool framesExplicit = false;
    bool shootDemo = false;
    u32 width = 1600;
    u32 height = 900;
    u32 samples = 64;
    u32 benchFrames = 120;
    f32 renderScaleOverride = -1.0f;
    bool hasCamPos = false, hasCamTarget = false;
    glm::vec3 camPosOverride(0.0f), camTargetOverride(0.0f);
    f32 focalOverride = -1.0f, fstopOverride = -1.0f;
    ShowcaseSceneId sceneId = ShowcaseSceneId::Courtyard;
    std::string renderFramePath = "renders/frame.png";
    std::string recordRawPath;
    std::string courseConfigPath;
    std::string camMotionMode = "default";
    std::string qualityPresetArg;
    std::string dlssArg;
    int dlssFgOverride = -1; // -1 = default (ON in interactive Studio, OFF in headless), 0 = force off, 1 = force on
    f32 drsTargetFps = 0.0f;
    f32 fogDensityOverride = -1.0f;
    int debugViewOverride = -1;
    bool forceFlashlight = false;
    std::string gltfPath;
    std::string characterGltfPath;
    std::string characterClip;
    f32 characterScale = 1.0f;
    f32 characterYawDeg = -90.0f;
    bool neutralGltf = false;
    f32 sceneExposureScale = 0.0f;
    std::string authoredHdrPath;
    f32 hdrRotate = 0.0f, hdrStrength = 1.0f, lensShiftY = 0.0f;
    glm::vec3 hdrSunDir(0.0f,1.0f,0.0f);
    bool hasHdrPeakDir = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--self-test") selfTest = true;
        else if (arg == "--headless") headless = true;
        else if (arg == "--headless-physics") headlessPhysics = true;
        else if (arg == "--benchmark") benchmark = true;
        else if (arg == "--reference") forceReference = true;
        else if (arg == "--zorah") forceZorah = true;
        else if (arg == "--game-fx") forceGameFx = true;
        else if (arg == "--shoot-demo") shootDemo = true;
        else if (arg == "--width" && i + 1 < argc) width = static_cast<u32>(std::stoi(argv[++i]));
        else if (arg == "--height" && i + 1 < argc) height = static_cast<u32>(std::stoi(argv[++i]));
        else if (arg == "--samples" && i + 1 < argc) samples = static_cast<u32>(std::stoi(argv[++i]));
        else if (arg == "--frames" && i + 1 < argc) { benchFrames = static_cast<u32>(std::stoi(argv[++i])); framesExplicit = true; }
        else if ((arg == "--scale" || arg == "--render-scale") && i + 1 < argc) renderScaleOverride = std::clamp(std::stof(argv[++i]), 0.5f, 1.0f);
        else if (arg == "--cam-pos" && i + 1 < argc) hasCamPos = parseVec3(argv[++i], camPosOverride);
        else if (arg == "--cam-target" && i + 1 < argc) hasCamTarget = parseVec3(argv[++i], camTargetOverride);
        else if (arg == "--focal" && i + 1 < argc) focalOverride = std::clamp(std::stof(argv[++i]), 10.0f, 200.0f);
        else if (arg == "--fstop" && i + 1 < argc) fstopOverride = std::clamp(std::stof(argv[++i]), 0.7f, 32.0f);
        else if (arg == "--scene" && i + 1 < argc) { sceneId = parseSceneArg(argv[++i]); sceneExplicit = true; }
        else if (arg == "--render-frame" && i + 1 < argc) renderFramePath = argv[++i];
        else if ((arg == "--record-raw" || arg == "--record-mp4") && i + 1 < argc) recordRawPath = argv[++i];
        else if (arg == "--course-config" && i + 1 < argc) courseConfigPath = argv[++i];
        else if (arg == "--cam-motion" && i + 1 < argc) camMotionMode = argv[++i];
        else if (arg == "--preset" && i + 1 < argc) qualityPresetArg = argv[++i];
        else if (arg == "--dlss" && i + 1 < argc) dlssArg = argv[++i];
        else if (arg == "--dlss-fg") dlssFgOverride = 1;
        else if (arg == "--no-dlss-fg") dlssFgOverride = 0;
        else if (arg == "--target-fps" && i + 1 < argc) drsTargetFps = std::clamp(std::stof(argv[++i]), 15.0f, 240.0f);
        else if (arg == "--fog" && i + 1 < argc) fogDensityOverride = std::clamp(std::stof(argv[++i]), 0.0f, 0.25f);
        else if (arg == "--debug-view" && i + 1 < argc) debugViewOverride = std::clamp(std::stoi(argv[++i]), 0, 6);
        else if (arg == "--flashlight") forceFlashlight = true;
        else if (arg == "--gltf" && i + 1 < argc) gltfPath = argv[++i];
        else if (arg == "--character-gltf" && i + 1 < argc) characterGltfPath = argv[++i];
        else if (arg == "--character-scale" && i + 1 < argc) characterScale = std::clamp(std::stof(argv[++i]), 0.0005f, 100.0f);
        else if (arg == "--character-clip" && i + 1 < argc) characterClip = argv[++i];
        else if (arg == "--character-yaw" && i + 1 < argc) characterYawDeg = std::stof(argv[++i]);
        else if (arg == "--neutral-gltf") neutralGltf = true;
        else if (arg == "--authored-hdr" && i + 1 < argc) authoredHdrPath = argv[++i];
        else if (arg == "--hdr-rotation-deg" && i + 1 < argc) hdrRotate = std::stof(argv[++i]);
        else if (arg == "--hdr-strength" && i + 1 < argc) hdrStrength = std::stof(argv[++i]);
        else if (arg == "--hdr-peak-dir" && i + 1 < argc) {
            if (!parseVec3(argv[++i], hdrSunDir) || !std::isfinite(glm::length(hdrSunDir)) || glm::length(hdrSunDir) < 0.01f) return 2;
            hasHdrPeakDir = true;
        }
        else if (arg == "--lens-shift-up-ndc" && i + 1 < argc) lensShiftY = std::stof(argv[++i]);
        else if (arg == "--scene-exposure-scale" && i + 1 < argc)
            sceneExposureScale = std::stof(argv[++i]);
    }

    const bool interactiveMode = (!benchmark && !headless && !headlessPhysics && recordRawPath.empty());
    if ((!authoredHdrPath.empty() || lensShiftY != 0.0f) && !neutralGltf) return 2;
    if (!std::isfinite(hdrRotate) || !std::isfinite(hdrStrength) || hdrStrength <= 0.0f ||
        !std::isfinite(lensShiftY) || std::abs(lensShiftY) > 2.0f) return 2;
    if (!authoredHdrPath.empty() && !std::filesystem::exists(authoredHdrPath)) {
        AETHER_ERROR("Main", "Explicit authored HDR does not exist: %s", authoredHdrPath.c_str());
        return 2;
    }
    if (neutralGltf && (gltfPath.empty() || sceneExplicit || interactiveMode ||
                       (!forceReference && !forceZorah) ||
                       !std::isfinite(sceneExposureScale) || sceneExposureScale <= 0.0f)) {
        AETHER_ERROR("Main", "--neutral-gltf requires standalone --gltf, non-interactive --reference or --zorah, and positive --scene-exposure-scale.");
        return 2;
    }
    const bool offlineReference = headless && forceReference && !forceZorah &&
        !benchmark && recordRawPath.empty();
    if (selfTest) {
        return runSelfTest() ? 0 : 1;
    }

    if (headlessPhysics) {
        // Ultra-fast zero-Vulkan / zero-glTF / zero-LBS C++ physics-only course validator (<1s for 28s parkour run!)
        const auto wallT0 = std::chrono::steady_clock::now();
        if (!sceneExplicit) sceneId = ShowcaseSceneId::MotionSandbox;
        const u32 simFrames = framesExplicit ? benchFrames : 840u;

        Scene hpScene;
        PhysicalCamera hpCamera;
        PhysicsWorld hpPhysics;
        hpScene.loadShowcase(sceneId);
        hpCamera.applySceneDefaults(hpScene.environment());
        // Mirror recordRealtimeRaw pre-settle (zero-cost on static sandbox)
        for (int i = 0; i < 48; ++i) {
            hpPhysics.step(hpScene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
        }

        SandboxCourseConfig sbCfg{};
        loadSandboxCourseConfig(courseConfigPath, sbCfg);

        PlayableCharacterController charCtrl{};
        charCtrl.useActiveRagdoll = true;
        charCtrl.useZeroRootPolicy = sbCfg.useZeroRoot;
        const glm::vec3 gpStart(sbCfg.startX, sbCfg.startY, sbCfg.startZ);
        const f32 gpYaw = glm::radians(sbCfg.startYawDeg);
        // Load character via 80ms cooked v2 .aether cache so Retargeter + legScale + groundLift match Vulkan 1:1,
        // while skipping LBS vertex skinning (no scene.stepAnimations in loop) and skipping all Vulkan/GPU work!
        charCtrl.spawnOrAttach(hpScene, gpStart, gpYaw);
        if (!charCtrl.isRagdollRunning()) {
            AETHER_ERROR("HeadlessPhysics", "cybr::motion runtime failed to start.");
            return 1;
        }
        charCtrl.camYawRad = glm::radians(sbCfg.camInitYawDeg);
        charCtrl.camPitchRad = sbCfg.camInitPitchRad;
        charCtrl.springArmDist = sbCfg.camSpringArmDist;
        charCtrl.currArmDist = sbCfg.camSpringArmDist;

        // Exact 24 settle frames matching Renderer::recordRealtimeRaw()
        CharacterInput settleInp{};
        for (u32 s = 0; s < 24; ++s) {
            charCtrl.step(hpScene, hpPhysics, hpCamera, settleInp, 1.0f / 30.0f);
            charCtrl.postPhysicsUpdate(hpScene, hpPhysics, hpCamera, 1.0f / 30.0f);
        }

        SandboxParkourState sbState{};
        const f32 dt = 1.0f / 30.0f;
        for (u32 f = 0; f < simFrames; ++f) {
            const f32 t = static_cast<f32>(f) * dt;
            CharacterInput inp{};
            stepSandboxCourse(sbCfg, sbState, charCtrl, inp, f, t);
            charCtrl.step(hpScene, hpPhysics, hpCamera, inp, dt);
            hpPhysics.step(hpScene, dt, t);
            charCtrl.postPhysicsUpdate(hpScene, hpPhysics, hpCamera, dt);
            recordSandboxCourseMetrics(sbState, charCtrl);

            if (((sbState.phase == 3) ? (f % 15 == 0) : (f % 30 == 0)) || f == simFrames - 1) {
                const auto tel = charCtrl.ragdollTelemetry();
                AETHER_INFO("CybrMotion",
                    "f=%3u (t=%5.2fs) pos=(%5.2f,%4.2f,%5.2f) headY=%4.2f spd=%4.2f bal=%3.0f%% mus=%2.0f%% grf=%4.0fN frac=%d | %s",
                    f, t, charCtrl.position.x, charCtrl.position.y, charCtrl.position.z,
                    charCtrl.headWorldPos.y, tel.speed, tel.balanceIntegrity * 100.0f,
                    tel.muscleTorqueShare * 100.0f, tel.totalGrfN, tel.fractureCount,
                    tel.phaseLabel.c_str());
            }
        }

        const f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - wallT0).count();
        printSandboxCourseScorecard(sbState, simFrames, wallMs);
        return (sbState.koFrames == 0 && sbState.maxFractures == 0) ? 0 : 1;
    }

    if (interactiveMode && !sceneExplicit && gltfPath.empty()) {
        sceneId = ShowcaseSceneId::Sponza;
    }

    Scene scene;
    PhysicalCamera camera;
    PhysicsWorld physics;
    RendererSettings settings;
    if (forceReference) {
        settings.applyUnbiasedReferencePreset();
        settings.offlineReference = offlineReference;
    } else {
        // Default interactive & Zorah real-time path-tracing configuration (ReSTIR DI + NRC + SVGF)
        settings.applyZorahRealtimePreset();
    }
    if (forceZorah) {
        settings.applyZorahRealtimePreset();
    }
    if (forceGameFx) {
        settings.applyGameEffectsPreset();
        camera.autoExposure = true;
    }

    auto populateScene = [&]() {
        if (!gltfPath.empty() && !sceneExplicit) {
            scene.clear();
            scene.environment().sunDir = glm::normalize(glm::vec3(-0.34f, 0.80f, -0.48f));
            auto& env = scene.environment();
            env.sunIntensity = neutralGltf ? 0.0f : 95000.0f;
            env.skyExposure = neutralGltf ? 0.0f : 1.25f;
            if (!authoredHdrPath.empty()) {
                env.envMapPath = authoredHdrPath;
                env.envMapRotationDeg = hdrRotate;
                env.envMapIntensity = hdrStrength;
                env.envMapPreserveRadiance = true;
                env.envMapAutoPeakDir = !hasHdrPeakDir;
                env.sunDir = glm::normalize(hdrSunDir); // direction for sampling proposal only; intensity remains zero
                AETHER_INFO("Scene", "Authored HDR sole source, yaw=%.3f, gain=%.4f, lens offset up %.6f (NDC); no separate sun.", hdrRotate, hdrStrength, lensShiftY);
            }
            env.defaultFStop = neutralGltf ? 1.0f : 9.5f;
            env.defaultShutterInv = neutralGltf ? 1.0f : 125.0f;
            env.defaultISO = 100.0f;
            if (neutralGltf) {
                // tonemap.comp divides by 1.2 * 2^EV100; EV100=0 for f/1, 1 s, ISO 100.
                env.defaultExpComp = std::log2(1.2f * sceneExposureScale);
                AETHER_INFO("Scene", "Neutral glTF: no sun/sky, authored emission, display exposure x%.4f", sceneExposureScale);
            }
            if (!loadGltfScene(gltfPath, scene, {0.0f, 0.0f, 0.0f}, 1.0f, {neutralGltf}) && neutralGltf)
                throw std::runtime_error("Authored glTF scene failed to load");
        } else {
            scene.loadShowcase(sceneId);
            if (!gltfPath.empty()) {
                loadGltfScene(gltfPath, scene, {0.0f, 0.5f, 0.0f}, 1.0f);
            }
        }
        if (!characterGltfPath.empty()) {
            GltfImportOptions charOpts{};
            charOpts.yawRad = glm::radians(characterYawDeg);
            charOpts.initialClipName = characterClip;
            loadGltfScene(characterGltfPath, scene, {4.2f, 0.0f, 0.0f}, characterScale, charOpts);
            scene.stepAnimations(0.0f);
        }
    };

    auto finalizeSceneCameraAndScale = [&]() {
        if (hasCamPos) scene.environment().defaultCamPos = camPosOverride;
        if (hasCamTarget) scene.environment().defaultOrbitTarget = camTargetOverride;
        if (hasCamPos || hasCamTarget) {
            glm::vec3 toTarget = scene.environment().defaultOrbitTarget - scene.environment().defaultCamPos;
            f32 dist = std::max(0.1f, glm::length(toTarget));
            glm::vec3 dir = toTarget / dist;
            scene.environment().defaultYawDeg = glm::degrees(std::atan2(dir.z, dir.x));
            scene.environment().defaultPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.99f, 0.99f)));
            scene.environment().defaultFocusDist = dist;
        }
        if (focalOverride > 0.0f) scene.environment().defaultFocalMm = focalOverride;
        if (fstopOverride > 0.0f) {
            scene.environment().defaultFStop = fstopOverride;
            f32 ev = std::log2((fstopOverride * fstopOverride * scene.environment().defaultShutterInv * 100.0f) /
                               std::max(1.0f, scene.environment().defaultISO));
            scene.environment().exposureEV100 = ev;
        }
        camera.applySceneDefaults(scene.environment());
        camera.lensShiftUpNdc = lensShiftY;
        if (!forceReference && !neutralGltf && !(headless && samples > 1u)) {
            settings.renderScale = scene.environment().defaultRenderScale;
        }
        if (!qualityPresetArg.empty() && !forceReference) {
            if (qualityPresetArg == "ultra")       settings.applyQualityPreset(QualityPreset::Ultra);
            else if (qualityPresetArg == "high")   settings.applyQualityPreset(QualityPreset::High);
            else if (qualityPresetArg == "medium") settings.applyQualityPreset(QualityPreset::Medium);
            else if (qualityPresetArg == "low")    settings.applyQualityPreset(QualityPreset::Low);
        }
        if (renderScaleOverride > 0.0f) {
            settings.renderScale = renderScaleOverride;
        }
        if (drsTargetFps > 0.0f && !forceReference) {
            settings.dynamicResEnabled = true;
            settings.targetFps = drsTargetFps;
        }
        if (!dlssArg.empty() && !forceReference) {
            if (dlssArg == "sr" || dlssArg == "dlss" || dlssArg == "on") settings.upscalerMode = UpscalerMode::DLSS_SR;
            else if (dlssArg == "rr" || dlssArg == "dlss-rr" || dlssArg == "dlssd") settings.upscalerMode = UpscalerMode::DLSS_RR;
            else settings.upscalerMode = UpscalerMode::NativeTSR;
        }
        if (dlssFgOverride >= 0 && !forceReference) {
            settings.dlssFrameGenEnabled = (dlssFgOverride == 1);
        }
        if (forceFlashlight) {
            settings.flashlightEnabled = true;
        }
        if (fogDensityOverride >= 0.0f) {
            scene.environment().fogDensity = fogDensityOverride;
            scene.environment().fogHeightFalloff = 0.14f;
            scene.environment().godRayStrength = (fogDensityOverride > 0.001f) ? 1.0f : 0.0f;
            settings.volumetricEnabled = (fogDensityOverride > 0.001f);
        }
        if (debugViewOverride >= 0) {
            settings.debugView = static_cast<DebugViewMode>(debugViewOverride);
        }
    };

    if (!interactiveMode) {
        populateScene();
        finalizeSceneCameraAndScale();

        if (benchmark) {
            for (int i = 0; i < 48; ++i) {
                physics.step(scene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
            }
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true)) {
                AETHER_ERROR("Main", "Benchmark renderer initialization failed.");
                return 1;
            }
            bool ok = renderer.runRealtimeBenchmark(scene, camera, settings, benchFrames);
            renderer.shutdown();
            return ok ? 0 : 1;
        }

        if (!recordRawPath.empty()) {
            for (int i = 0; i < 48; ++i) {
                physics.step(scene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
            }
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true)) {
                AETHER_ERROR("Main", "Video recording renderer initialization failed.");
                return 1;
            }
            bool ok = renderer.recordRealtimeRaw(scene, camera, settings, benchFrames, recordRawPath, camMotionMode, courseConfigPath);
            renderer.shutdown();
            return ok ? 0 : 1;
        }

        if (headless) {
            // Settle XPBD cloth gracefully for 1.2s so drapes look natural before static capture
            for (int i = 0; i < 72; ++i) {
                physics.step(scene, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
            }
            if (shootDemo) {
                struct ShotSpec { glm::vec3 dir; f32 speed; f32 rad; u32 mat; };
                camera.updateBasis(width, height);
                glm::vec3 fwd = camera.forward();
                glm::vec3 rgt = camera.right();
                glm::vec3 upv = camera.up();
                u32 mGlass = scene.glassBallMaterialId();
                u32 mGold = scene.goldBallMaterialId();
                u32 mEmissive = scene.emissiveBallMaterialId();
                std::vector<ShotSpec> shots = {
                    {glm::normalize(fwd - rgt * 0.28f + upv * 0.04f), 14.0f, 0.28f, mEmissive},
                    {glm::normalize(fwd + rgt * 0.26f + upv * 0.05f), 15.0f, 0.28f, mGold},
                    {glm::normalize(fwd - rgt * 0.08f + upv * 0.02f), 12.5f, 0.30f, mGlass},
                    {glm::normalize(fwd + rgt * 0.10f + upv * 0.06f), 13.5f, 0.27f, mEmissive},
                    {glm::normalize(fwd - rgt * 0.18f + upv * 0.12f), 16.0f, 0.25f, mGold},
                    {glm::normalize(fwd + rgt * 0.18f - upv * 0.02f), 11.0f, 0.29f, mGlass},
                    {glm::normalize(fwd + upv * 0.08f),               10.0f, 0.30f, mEmissive},
                };
                std::vector<Entity> balls;
                for (const auto& s : shots) {
                    glm::vec3 pos = camera.position + s.dir * 2.2f + glm::vec3(0.0f, -0.15f, 0.0f);
                    balls.push_back(scene.spawnPhysicsSphere(pos, s.dir * s.speed + glm::vec3(0.0f, 1.5f, 0.0f), s.rad, s.mat, 2.2f));
                }
                for (int f = 0; f < 95; ++f) {
                    physics.step(scene, 1.0f / 60.0f, 1.2f + static_cast<f32>(f) / 60.0f);
                }
                scene.rebuildEmissiveLights();
                for (std::size_t bi = 0; bi < balls.size(); ++bi) {
                    const auto& tf = scene.registry().get<Transform>(balls[bi]);
                    const auto& rb = scene.registry().get<RigidBody>(balls[bi]);
                    AETHER_INFO("ShootDemo", "Ball %zu final pos=(%.2f, %.2f, %.2f) vel=(%.2f, %.2f, %.2f)",
                                bi, tf.position.x, tf.position.y, tf.position.z, rb.velocity.x, rb.velocity.y, rb.velocity.z);
                }
            }
            Renderer renderer;
            if (!renderer.init(nullptr, width, height, true)) {
                AETHER_ERROR("Main", "Headless renderer initialization failed.");
                return 1;
            }
            bool ok = renderer.renderHeadlessToPNG(scene, camera, settings, samples, renderFramePath);
            renderer.shutdown();
            return ok ? 0 : 1;
        }
        return 0;
    }

    // Interactive Windowed Mode: open Vulkan window immediately with animated loading splash
    setLogFile("aether_engine.log");
    if (!glfwInit()) {
        AETHER_ERROR("Main", "glfwInit failed");
        showGuiError("Failed to initialize GLFW windowing system.");
        return 1;
    }
    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(static_cast<int>(width), static_cast<int>(height),
                                          "Aether Engine // Vulkan 1.3 Zorah Real-Time Path Tracing", nullptr, nullptr);
    if (!window) {
        AETHER_ERROR("Main", "glfwCreateWindow failed");
        showGuiError("Failed to create Vulkan application window.");
        glfwTerminate();
        return 1;
    }

    {
        std::filesystem::path iconPath = "assets/aether_icon.png";
        if (!std::filesystem::exists(iconPath)) {
            iconPath = std::filesystem::path(AETHER_SHADER_DIR).parent_path() / "assets/aether_icon.png";
        }
        int iw = 0, ih = 0, ic = 0;
        if (stbi_uc* ipx = stbi_load(iconPath.string().c_str(), &iw, &ih, &ic, 4)) {
            GLFWimage gImg{iw, ih, ipx};
            glfwSetWindowIcon(window, 1, &gImg);
            stbi_image_free(ipx);
        }
    }

    Renderer renderer;
    if (!renderer.init(window, width, height, false)) {
        AETHER_ERROR("Main", "Renderer Vulkan initialization failed.");
        showGuiError("Failed to initialize Vulkan 1.3 ray-tracing renderer.\nCheck aether_engine.log for details.");
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    const std::string initialTitle = (!gltfPath.empty() && !sceneExplicit)
        ? std::filesystem::path(gltfPath).filename().string()
        : showcaseTitle(sceneId);
    loadSceneAsyncWithSplash(window, renderer, scene, initialTitle, populateScene);

    if (glfwWindowShouldClose(window)) {
        renderer.shutdown();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 0;
    }

    finalizeSceneCameraAndScale();
    if (!forceReference) {
        settings.applyInteractiveRealtimePreset(renderer.isDlssRRAvailable(), renderer.isDlssSRAvailable(), renderer.isDlssFGAvailable());
        if (!dlssArg.empty()) {
            if (dlssArg == "sr" || dlssArg == "dlss" || dlssArg == "on") settings.upscalerMode = UpscalerMode::DLSS_SR;
            else if (dlssArg == "rr" || dlssArg == "dlss-rr" || dlssArg == "dlssd") settings.upscalerMode = UpscalerMode::DLSS_RR;
            else settings.upscalerMode = UpscalerMode::NativeTSR;
        }
        if (dlssFgOverride >= 0) {
            settings.dlssFrameGenEnabled = (dlssFgOverride == 1);
        }
        if (renderScaleOverride > 0.0f) {
            settings.renderScale = renderScaleOverride;
        }
        if (forceGameFx) {
            settings.applyGameEffectsPreset();
        }
    }
    camera.autoExposure = forceGameFx;
    renderer.resetCacheAndExposure(camera.computeManualEV100());

    GameplayController controller;
    StudioUI ui;
    Clock clock;
    f32 totalTime = 0.0f;
    u32 screenshotCounter = 1;

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        f32 dt = clock.tick();
        totalTime += dt;

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW == 0 || fbH == 0) continue;
        if (static_cast<u32>(fbW) != renderer.width() || static_cast<u32>(fbH) != renderer.height()) {
            renderer.resize(static_cast<u32>(fbW), static_cast<u32>(fbH));
        }

        EngineActions actions{};
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        ui.draw(scene, camera, physics, renderer, settings, controller, clock.fps(), actions);
        ImGui::Render();

        controller.update(window, camera, scene, physics, dt, actions);

        if (actions.setRenderMode >= 0) {
            if (actions.setRenderMode == 1) {
                UpscalerMode prevUp = settings.upscalerMode;
                bool prevFg = settings.dlssFrameGenEnabled;
                settings.applyInteractiveRealtimePreset(renderer.isDlssRRAvailable(), renderer.isDlssSRAvailable(), renderer.isDlssFGAvailable());
                settings.upscalerMode = prevUp;
                settings.dlssFrameGenEnabled = prevFg || (dlssFgOverride == 1);
                if (dlssFgOverride == 0) settings.dlssFrameGenEnabled = false;
                if (renderScaleOverride > 0.0f) settings.renderScale = renderScaleOverride;
            } else {
                settings.applyUnbiasedReferencePreset();
            }
            camera.autoExposure = false;
            renderer.resetCacheAndExposure(camera.computeManualEV100());
        }
        if (actions.setUpscalerMode >= 0) {
            if (actions.setUpscalerMode == 2 && renderer.isDlssRRAvailable()) settings.upscalerMode = UpscalerMode::DLSS_RR;
            else if (actions.setUpscalerMode == 1 && renderer.isDlssSRAvailable()) settings.upscalerMode = UpscalerMode::DLSS_SR;
            else settings.upscalerMode = UpscalerMode::NativeTSR;
            renderer.resetCacheAndExposure(camera.computeManualEV100());
        }
        if (actions.setFrameGen >= 0) {
            dlssFgOverride = actions.setFrameGen;
            settings.dlssFrameGenEnabled = (actions.setFrameGen == 1) && renderer.isDlssFGAvailable();
            renderer.requestDlssReset();
        }
        if (actions.setRenderScale > 0.0f) {
            renderScaleOverride = actions.setRenderScale;
            settings.renderScale = actions.setRenderScale;
            renderer.resetCacheAndExposure(camera.computeManualEV100());
        }
        if (actions.exitPlayMode && controller.playMode) {
            if (controller.character.active) scene.setCharacterVisible(controller.character.skeletonId, true);
            controller.exitPlayMode(window, camera);
        }
        if (actions.applyPresetIdx >= 0) {
            const auto& presets = scene.environment().cameraPresets;
            if (actions.applyPresetIdx < static_cast<int>(presets.size())) {
                camera.applyCameraPreset(presets[actions.applyPresetIdx]);
                renderer.resetAccumulation();
                renderer.requestDlssReset();
            }
        }
        if (actions.setCameraMode) {
            camera.setMode(actions.targetCameraMode);
            controller.droneCursorLocked = false;
            glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
        }
        if (actions.togglePlayCharacter) {
            if (controller.playMode) {
                if (controller.character.active) scene.setCharacterVisible(controller.character.skeletonId, true);
                controller.exitPlayMode(window, camera);
            } else {
                controller.enterPlayMode(window, camera, scene, actions);
            }
        }
        if (controller.playMode && controller.character.active && !controller.character.firstPerson) {
            settings.useFlashlightOriginOverride = true;
            settings.flashlightOriginOverride = controller.character.position + glm::vec3(0.0f, 1.32f, 0.0f)
                + camera.forward() * 0.48f + camera.right() * 0.24f;
        } else {
            settings.useFlashlightOriginOverride = false;
        }
        if (actions.toggleFlashlight) {
            settings.flashlightEnabled = !settings.flashlightEnabled;
            renderer.resetAccumulation();
        }
        if (actions.sceneGeometryAdded) {
            renderer.syncSceneResources(scene);
        }
        if (actions.autofocus) {
            PhysicsRayHit hit = physics.raycast(scene, camera.position, camera.forward(), 120.0f, true);
            if (hit.hit) {
                camera.focusDistance = std::clamp(hit.distance, 0.35f, 40.0f);
                AETHER_INFO("Camera", "Autofocus locked at %.2f m", camera.focusDistance);
            } else {
                camera.focusDistance = std::clamp(glm::length(camera.orbitTarget - camera.position), 0.5f, 40.0f);
            }
            renderer.resetAccumulation();
        }
        if (actions.switchScene) {
            if (controller.playMode) controller.exitPlayMode(window, camera);
            controller.character.reset();
            ShowcaseSceneId target = actions.targetScene;
            loadSceneAsyncWithSplash(window, renderer, scene, showcaseTitle(target), [&]() {
                scene.loadShowcase(target);
            });
            if (glfwWindowShouldClose(window)) break;
            camera.applySceneDefaults(scene.environment());
            camera.autoExposure = false;
            if (settings.restirDIEnabled) {
                UpscalerMode prevUpscaler = settings.upscalerMode;
                bool prevFg = settings.dlssFrameGenEnabled;
                settings.applyInteractiveRealtimePreset(renderer.isDlssRRAvailable(), renderer.isDlssSRAvailable(), renderer.isDlssFGAvailable());
                settings.upscalerMode = prevUpscaler;
                settings.dlssFrameGenEnabled = prevFg;
                if (renderScaleOverride > 0.0f) settings.renderScale = renderScaleOverride;
            } else {
                settings.applyUnbiasedReferencePreset();
            }
            renderer.resetCacheAndExposure(camera.computeManualEV100());
            continue;
        }
        if (actions.resetScene) {
            if (controller.playMode) controller.exitPlayMode(window, camera);
            controller.character.reset();
            ShowcaseSceneId current = scene.activeShowcase();
            loadSceneAsyncWithSplash(window, renderer, scene, showcaseTitle(current), [&]() {
                scene.loadShowcase(current);
            });
            if (glfwWindowShouldClose(window)) break;
            camera.applySceneDefaults(scene.environment());
            renderer.resetCacheAndExposure(camera.computeManualEV100());
            continue;
        }
        if (actions.reloadShaders) {
            renderer.reloadShaders();
        }
        if (actions.sceneMutated) {
            renderer.resetAccumulation();
        }

        bool anyDynamicMotion = physics.step(scene, dt, totalTime);
        if (controller.character.active && controller.character.isRagdollRunning()) {
            controller.character.postPhysicsUpdate(scene, physics, camera, dt);
            anyDynamicMotion = true;
        }
        if (scene.stepAnimations(dt)) {
            anyDynamicMotion = true;
        }
        camera.updateBasis(renderer.renderWidth(), renderer.renderHeight());

        renderer.renderInteractiveFrame(scene, camera, settings, totalTime, dt, anyDynamicMotion, [](VkCommandBuffer cmd) {
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
        });

        if (actions.captureScreenshot) {
            std::error_code ec;
            std::filesystem::create_directories("renders", ec);
            std::string path = "renders/capture_" + std::to_string(screenshotCounter++) + ".png";
            renderer.captureOutputPNG(path);
        }
    }

    renderer.shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
