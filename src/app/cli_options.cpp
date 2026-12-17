#include "app/cli_options.hpp"
#include "core/log.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/gltf_loader.hpp"
#include "scene/world_module.hpp"

#include <GLFW/glfw3.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace aether {

ShowcaseSceneId parseSceneArg(const std::string& s) {
    ensureBuiltInWorldsRegistered();
    if (const IWorldModule* wm = WorldRegistry::instance().findByAlias(s)) {
        return wm->id();
    }
    if (s == "cornell") return ShowcaseSceneId::Cornell;
    if (s == "calibration") return ShowcaseSceneId::Calibration;
    if (s == "sponza_base" || s == "sponza-base") return ShowcaseSceneId::SponzaBase;
    if (s == "sponza_ivy" || s == "sponza-ivy" || s == "ivy") return ShowcaseSceneId::SponzaIvy;
    if (s == "jungle_ruins" || s == "jungle-ruins" || s == "pyramid" || s == "jungle") return ShowcaseSceneId::JungleRuins;
    if (s == "gems" || s == "spectrocity" || s == "spectrocity_gems") return ShowcaseSceneId::SpectrocityGems;
    if (s == "firearms" || s == "guns" || s == "armory") return ShowcaseSceneId::FirearmsStudio;
    if (s == "cars" || s == "automotive" || s == "showroom" || s == "vehicles") return ShowcaseSceneId::AutomotiveShowroom;
    if (s == "sandbox" || s == "obstacle" || s == "parkour" || s == "motion_sandbox" || s == "motion-sandbox") return ShowcaseSceneId::MotionSandbox;
    if (s == "kino_archive" || s == "kino-archive" || s == "deakins" || s == "wallace") return ShowcaseSceneId::KinoDeakinsArchive;
    if (s == "kino_rain" || s == "kino-rain" || s == "noir_alley" || s == "noir-alley") return ShowcaseSceneId::KinoNoirRainAlley;
    if (s == "kino_venetian" || s == "kino-venetian" || s == "noir_office" || s == "venetian") return ShowcaseSceneId::KinoVenetianNoir;
    if (s == "kino_fire" || s == "kino-fire" || s == "sanctuary" || s == "fire_sanctuary") return ShowcaseSceneId::KinoFireSanctuary;

    // Codex 01a26228 — 8 Sculta Human Performance Kino Scenes
    if (s == "kino_be_breach" || s == "kino_human_breach" || s == "be_01" || s == "the_breach") return ShowcaseSceneId::KinoHumanBreach;
    if (s == "kino_be_train" || s == "kino_be_night_train" || s == "kino_human_train" || s == "be_02" || s == "night_train") return ShowcaseSceneId::KinoHumanNightTrain;
    if (s == "kino_be_after_hours" || s == "kino_human_after_hours" || s == "be_03" || s == "after_hours") return ShowcaseSceneId::KinoHumanAfterHours;
    if (s == "kino_be_call" || s == "kino_be_the_call" || s == "kino_human_call" || s == "be_04" || s == "the_call") return ShowcaseSceneId::KinoHumanTheCall;
    if (s == "kino_be_underpass" || s == "kino_human_underpass" || s == "be_05" || s == "underpass") return ShowcaseSceneId::KinoHumanUnderpass;
    if (s == "kino_be_below_deck" || s == "kino_human_below_deck" || s == "be_06" || s == "below_deck") return ShowcaseSceneId::KinoHumanBelowDeck;
    if (s == "kino_be_challenge" || s == "kino_human_challenge" || s == "be_07" || s == "challenge") return ShowcaseSceneId::KinoHumanChallenge;
    if (s == "kino_be_first_light" || s == "kino_human_first_light" || s == "be_08" || s == "first_light") return ShowcaseSceneId::KinoHumanFirstLight;

    // Codex 01a261e9 — 8 Toyota RAV4 & 2AZ-FE Kino Scene Suites
    if (s == "kino_rav4_feature" || s == "rav4_feature" || s == "rav4_eventide") return ShowcaseSceneId::KinoRav4Feature;
    if (s == "kino_rav4_noir" || s == "rav4_noir") return ShowcaseSceneId::KinoRav4Noir;
    if (s == "kino_rav4_premiere" || s == "rav4_premiere") return ShowcaseSceneId::KinoRav4Premiere;
    if (s == "kino_rav4_loft" || s == "rav4_loft") return ShowcaseSceneId::KinoRav4Loft;
    if (s == "kino_rav4_atlas" || s == "rav4_atlas" || s == "2az_atlas") return ShowcaseSceneId::KinoRav4Atlas;
    if (s == "kino_rav4_fine" || s == "rav4_fine" || s == "rav4_foundry") return ShowcaseSceneId::KinoRav4Fine;
    if (s == "kino_rav4_bench" || s == "rav4_bench") return ShowcaseSceneId::KinoRav4Bench;
    if (s == "kino_rav4_garage" || s == "rav4_garage" || s == "rav4_service") return ShowcaseSceneId::KinoRav4Garage;

    // Codex 01a261e9 — 7 Willys MB & Go-Devil L134 Kino Scene Suites
    if (s == "kino_willys_vigil" || s == "willys_vigil" || s == "willys_blue") return ShowcaseSceneId::KinoWillysVigil;
    if (s == "kino_willys_horizon" || s == "willys_horizon" || s == "willys_salt") return ShowcaseSceneId::KinoWillysHorizon;
    if (s == "kino_willys_timber" || s == "willys_timber" || s == "willys_pine") return ShowcaseSceneId::KinoWillysTimber;
    if (s == "kino_willys_chassis" || s == "willys_chassis" || s == "willys_rolling") return ShowcaseSceneId::KinoWillysChassis;
    if (s == "kino_willys_motor" || s == "willys_motor" || s == "godevil") return ShowcaseSceneId::KinoWillysMotor;
    if (s == "kino_willys_rods" || s == "willys_rods") return ShowcaseSceneId::KinoWillysRods;
    if (s == "kino_willys_rails" || s == "willys_rails") return ShowcaseSceneId::KinoWillysRails;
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
        MessageBoxA(nullptr, msg, "CYBRVYBE Engine — Startup Error", MB_OK | MB_ICONERROR);
    }
#else
    (void)msg;
#endif
}

const char* showcaseTitle(ShowcaseSceneId id) {
    ensureBuiltInWorldsRegistered();
    if (const IWorldModule* wm = WorldRegistry::instance().find(id)) {
        return wm->profile().displayName.c_str();
    }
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
    case ShowcaseSceneId::KinoDeakinsArchive: return "Kino: Blade Runner 2049 Water Archive";
    case ShowcaseSceneId::KinoNoirRainAlley:  return "Kino: Midnight Neon Rain Alley (1969 Charger)";
    case ShowcaseSceneId::KinoVenetianNoir:   return "Kino: Venetian Blind Noir Office";
    case ShowcaseSceneId::KinoFireSanctuary:  return "Kino: Sanctuary of Fire & Moon";
    case ShowcaseSceneId::KinoHumanBreach:    return "Kino Human 01: The Breach (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanNightTrain:return "Kino Human 02: Night Train (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanAfterHours:return "Kino Human 03: After Hours (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanTheCall:   return "Kino Human 04: The Call (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanUnderpass: return "Kino Human 05: Underpass (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanBelowDeck: return "Kino Human 06: Below Deck (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanChallenge: return "Kino Human 07: Challenge (Codex 01a26228)";
    case ShowcaseSceneId::KinoHumanFirstLight:return "Kino Human 08: First Light (Codex 01a26228)";
    case ShowcaseSceneId::KinoRav4Feature:    return "Kino RAV4: Eventide, Surge & Cinder Sets";
    case ShowcaseSceneId::KinoRav4Noir:       return "Kino RAV4: Nocturne, Optics & Exploded Noir";
    case ShowcaseSceneId::KinoRav4Premiere:   return "Kino RAV4: Premiere, Unlatched & Driver";
    case ShowcaseSceneId::KinoRav4Loft:       return "Kino RAV4: Overhead Exploded Loft";
    case ShowcaseSceneId::KinoRav4Atlas:      return "Kino RAV4: Architectural & 2AZ-FE Cutaway Atlas";
    case ShowcaseSceneId::KinoRav4Fine:       return "Kino RAV4: Garnet, Tide & 2AZ-FE Foundry";
    case ShowcaseSceneId::KinoRav4Bench:      return "Kino RAV4: After-Hours Service Bay & Intake";
    case ShowcaseSceneId::KinoRav4Garage:     return "Kino RAV4: Midnight Service Open-Hood Garage";
    case ShowcaseSceneId::KinoWillysVigil:    return "Kino Willys MB: Night Hangar Vigil";
    case ShowcaseSceneId::KinoWillysHorizon:  return "Kino Willys MB: Desert Salt Horizon";
    case ShowcaseSceneId::KinoWillysTimber:   return "Kino Willys MB: Pine Forest Timber";
    case ShowcaseSceneId::KinoWillysChassis:  return "Kino Willys MB: Rolling Chassis & Undercarriage";
    case ShowcaseSceneId::KinoWillysMotor:    return "Kino Willys MB: Go-Devil L134 Flathead Engine";
    case ShowcaseSceneId::KinoWillysRods:     return "Kino Willys MB: Crankshaft, Rods & Valve Train";
    case ShowcaseSceneId::KinoWillysRails:    return "Kino Willys MB: Boxed Double-Drop Ladder Frame";
    }
    return "CYBRVYBE Scene";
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
    ImGui::Begin("##CybrvybeLoading", nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize);

    ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "CYBRVYBE ENGINE // VULKAN 1.3 PATH TRACING");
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
        if (fbW >= 16 && fbH >= 16 && glfwGetWindowAttrib(window,GLFW_VISIBLE)) {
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
        if (fbW >= 16 && fbH >= 16 && glfwGetWindowAttrib(window,GLFW_VISIBLE)) {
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
        glfwPollEvents();
        auto gpuStart=std::chrono::steady_clock::now();
        renderer.syncSceneResources(scene);
        AETHER_INFO("Startup","Scene GPU sync %.1f ms", std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-gpuStart).count());
        glfwPollEvents();
    }
}

void settleScenePhysicsIfDynamic(Scene& sc, PhysicsWorld& phys, int steps) {
    phys.snapshotPrevTransforms(sc);
    bool hasActive = !sc.registry().view<ClothBody>().empty();
    if (!hasActive) {
        for (Entity e : sc.registry().view<RigidBody>()) {
            const auto& rb = sc.registry().get<RigidBody>(e);
            if (!rb.isStatic && rb.invMass > 0.0f) {
                hasActive = true;
                break;
            }
        }
    }
    if (hasActive) {
        for (int i = 0; i < steps; ++i) {
            phys.step(sc, 1.0f / 60.0f, static_cast<f32>(i) / 60.0f);
        }
    }
}


} // namespace aether
