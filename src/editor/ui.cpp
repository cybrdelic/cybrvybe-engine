#include "editor/ui.hpp"

#include <imgui.h>
#include <algorithm>
#include <cstdio>

namespace aether {

void StudioUI::draw(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
                    Renderer& renderer, RendererSettings& settings,
                    GameplayController& controller, SceneModifiers& modifiers,
                    f32 fps, EngineActions& actions) {
    if (!visible) return;

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.84f);
    ImGuiWindowFlags flags = ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings;
    if (!ImGui::Begin("CYBRVYBE Studio", &visible, flags)) {
        ImGui::End();
        return;
    }

    const bool isRealtime = settings.restirDIEnabled;
    ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%s", renderer.context().deviceName().c_str());
    if (isRealtime) {
        const char* upLabel = (settings.upscalerMode == UpscalerMode::DLSS_RR && renderer.isDlssRRAvailable()) ? "DLSS-RR"
                            : (settings.upscalerMode == UpscalerMode::DLSS_SR && renderer.isDlssSRAvailable()) ? "DLSS-SR"
                                                                                                               : "TSR";
        if (renderer.isDlssFGActive()) {
            ImGui::Text("%.1f FPS (2x FG | %.1f real) | %ux%u (%s)",
                fps * 2.0f, fps, renderer.width(), renderer.height(), upLabel);
        } else {
            ImGui::Text("%.1f FPS (%.1f ms) | %ux%u (%s)",
                fps, 1000.0f / std::max(1.0f, fps), renderer.width(), renderer.height(), upLabel);
        }
    } else {
        ImGui::Text("%.1f FPS (%.1f ms) | Reference Samples: %u",
            fps, 1000.0f / std::max(1.0f, fps), renderer.accumFrameCount() * settings.spp);
    }

    ImGui::Separator();

    // 1. Real-Time / Reference Mode Toggle (routed via EngineActions)
    const f32 btnW = 132.0f;
    if (isRealtime) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.50f, 0.82f, 1.0f));
    if (ImGui::Button("Real-Time", ImVec2(btnW, 28.0f))) {
        if (!isRealtime) {
            actions.setRenderMode = 1;
            if (!debugMode) settings.debugView = DebugViewMode::Beauty;
        }
    }
    if (isRealtime) ImGui::PopStyleColor();

    ImGui::SameLine();

    if (!isRealtime) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.76f, 0.48f, 0.14f, 1.0f));
    if (ImGui::Button("Reference", ImVec2(btnW, 28.0f))) {
        if (isRealtime) {
            actions.setRenderMode = 0;
            if (!debugMode) settings.debugView = DebugViewMode::Beauty;
        }
    }
    if (!isRealtime) ImGui::PopStyleColor();

    // 2. Scene Switcher Dropdown
    struct SceneOpt { const char* label; ShowcaseSceneId id; };
    const SceneOpt sceneOpts[] = {
        {"Full-Fledged Sponza",  ShowcaseSceneId::Sponza},
        {"Motion Sandbox",       ShowcaseSceneId::MotionSandbox},
        {"Jungle Ruins",         ShowcaseSceneId::JungleRuins},
        {"Spectrocity Gems",     ShowcaseSceneId::SpectrocityGems},
        {"Firearms Studio",      ShowcaseSceneId::FirearmsStudio},
        {"Automotive Showroom",  ShowcaseSceneId::AutomotiveShowroom},
    };
    const int numScenes = static_cast<int>(sizeof(sceneOpts) / sizeof(sceneOpts[0]));
    int curSceneIdx = 0;
    for (int i = 0; i < numScenes; ++i) {
        if (sceneOpts[i].id == scene.activeShowcase()) { curSceneIdx = i; break; }
    }
    const f32 fullW = btnW * 2.0f + ImGui::GetStyle().ItemSpacing.x;
    ImGui::SetNextItemWidth(fullW);
    if (ImGui::BeginCombo("##SceneSwitcher", sceneOpts[curSceneIdx].label)) {
        for (int i = 0; i < numScenes; ++i) {
            bool sel = (i == curSceneIdx);
            if (ImGui::Selectable(sceneOpts[i].label, sel)) {
                actions.switchScene = true;
                actions.targetScene = sceneOpts[i].id;
                activeCameraPreset = 0;
            }
            if (sel) ImGui::SetItemDefaultFocus();
        }
        ImGui::EndCombo();
    }

    // 3. Per-Scene Camera Location Presets (cars, firearms, gems, architecture vantages)
    if (lastPresetScene != scene.activeShowcase()) {
        lastPresetScene = scene.activeShowcase();
        activeCameraPreset = 0;
    }
    const auto& presets = scene.environment().cameraPresets;
    if (!presets.empty()) {
        if (activeCameraPreset < 0 || activeCameraPreset >= static_cast<int>(presets.size())) {
            activeCameraPreset = 0;
        }
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::BeginCombo("##CameraPreset", presets[activeCameraPreset].name.c_str())) {
            for (int i = 0; i < static_cast<int>(presets.size()); ++i) {
                bool sel = (i == activeCameraPreset);
                if (ImGui::Selectable(presets[i].name.c_str(), sel)) {
                    activeCameraPreset = i;
                    if (controller.playMode) actions.exitPlayMode = true;
                    actions.applyPresetIdx = i;
                }
                if (sel) ImGui::SetItemDefaultFocus();
            }
            ImGui::EndCombo();
        }
    }

    // 4. Playable Character Mode Toggle + 76-Muscle Active Ragdoll Controls + Debug Mode Toggle
    if (controller.playMode) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.62f, 0.36f, 1.0f));
    if (ImGui::Button(controller.playMode ? "Exit Play [Tab]" : "Play Character [F3]", ImVec2(fullW, 26.0f))) {
        actions.togglePlayCharacter = true;
    }
    if (controller.playMode) ImGui::PopStyleColor();

    if (controller.character.active) {
        bool ragOn = controller.character.useActiveRagdoll;
        if (ImGui::Checkbox("cybr::motion Active Ragdoll [T]", &ragOn)) {
            CharacterInput ci{};
            ci.toggleRagdoll = true;
            controller.character.step(scene, physics, camera, ci, 1.0f / 60.0f);
        }
        if (controller.character.isRagdollRunning()) {
            ImGui::Checkbox("Phase 2 Zero-Root RL (0N/0Nm) [Z]", &controller.character.useZeroRootPolicy);
            ImGui::Checkbox("Parkour Auto-Vault/Slide [B]", &controller.character.enableParkour);
            ImGui::Checkbox("Combat Strafe-Lock [Q]", &controller.character.strafeLock);
            const auto tel = controller.character.ragdollTelemetry();
            ImGui::TextDisabled("%s | %.2f ms/step",
                controller.character.isNativeMotionCpp()
                    ? (controller.character.useZeroRootPolicy ? "Phase 2 Zero-Root RL (MuJoCo 3.3.7)" : "V7 AAA PhysAnim + 7-DOF IK (MuJoCo 3.3.7)")
                    : "Python IPC",
                controller.character.motionLastStepMs());
            ImGui::TextColored(ImVec4(0.45f, 0.96f, 0.72f, 1.0f), "State: %s", tel.phaseLabel.c_str());
            ImGui::Text("Spd: %.1fm/s | B-Hop: x%d | GRF: %3.0fN | Frac: %d",
                        tel.speed, tel.bhopChain, tel.totalGrfN, tel.fractureCount);
            const f32 thirdW = (fullW - ImGui::GetStyle().ItemSpacing.x * 2.0f) / 3.0f;
            if (ImGui::Button("Shove [J]", ImVec2(thirdW, 24.0f))) {
                controller.character.triggerShove(0.0f);
            }
            ImGui::SameLine();
            if (ImGui::Button("KO [K]", ImVec2(thirdW, 24.0f))) {
                controller.character.triggerKnockdown(940.0f);
            }
            ImGui::SameLine();
            if (ImGui::Button("Stand", ImVec2(thirdW, 24.0f))) {
                controller.character.resetRagdollPose(scene);
            }
        }
    }

    // 5. Interactive Scene Modifiers (Crystal Glass Balls, Sweeping Lights Study, Atmosphere, Look-Dev & Physics)
    if (ImGui::CollapsingHeader("Scene Modifiers")) {
        const f32 halfW = (fullW - ImGui::GetStyle().ItemSpacing.x) * 0.5f;

        ImGui::TextColored(ImVec4(0.55f, 0.88f, 1.0f, 1.0f), "Crystal Glass & Physics");
        if (ImGui::Button("Drop 100 Glass", ImVec2(halfW, 24.0f))) {
            modifiers.spawnCrystalBalls(scene, camera, 100, false, actions);
        }
        ImGui::SameLine();
        if (ImGui::Button("Drop 1,000 Glass", ImVec2(halfW, 24.0f))) {
            modifiers.spawnCrystalBalls(scene, camera, 1000, false, actions);
        }
        if (ImGui::Button("Drop 150 Gems", ImVec2(halfW, 24.0f))) {
            modifiers.spawnCrystalBalls(scene, camera, 150, true, actions);
        }
        ImGui::SameLine();
        if (ImGui::Button("Explode Balls", ImVec2(halfW, 24.0f))) {
            modifiers.triggerExplosion(scene, camera, actions);
        }
        ImGui::Checkbox("Zero-G", &modifiers.zeroGravity);
        ImGui::SameLine();
        ImGui::Checkbox("Pause Phys", &physics.paused);
        if (scene.dynamicProjectileCount() > 0) {
            char clearLbl[64];
            std::snprintf(clearLbl, sizeof(clearLbl), "Clear %zu Balls", scene.dynamicProjectileCount());
            if (ImGui::Button(clearLbl, ImVec2(fullW, 22.0f))) {
                modifiers.clearBalls(scene, actions);
            }
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.45f, 1.0f), "Sweeping Lights Study");
        const char* studyNames[] = {
            "Off (Scene Default)",
            "180 deg Sun Sweep",
            "Fast-Light Whip & Cuts",
            "Sweeping Neon Spots",
            "Firefly Swarm (16)"
        };
        int studyIdx = static_cast<int>(modifiers.lightStudy);
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::Combo("##LightStudy", &studyIdx, studyNames, 5)) {
            modifiers.setLightStudy(scene, settings, static_cast<LightStudyMode>(studyIdx), actions);
        }
        if (modifiers.lightStudy != LightStudyMode::Off) {
            ImGui::SetNextItemWidth(fullW - 76.0f);
            ImGui::SliderFloat("##StudySpeed", &modifiers.studySpeed, 0.25f, 3.0f, "Speed %.2fx");
            ImGui::SameLine();
            ImGui::Checkbox("Hold", &modifiers.studyPaused);
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.62f, 0.94f, 0.72f, 1.0f), "Atmosphere & Look-Dev");
        const char* moodNames[] = {
            "Mood: Scene Default",
            "Mood: Golden Hour",
            "Mood: Cyber Night + Neon",
            "Mood: Heavy God-Rays",
            "Mood: Overcast Softbox"
        };
        int moodIdx = static_cast<int>(modifiers.mood);
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::Combo("##AtmoMood", &moodIdx, moodNames, 5)) {
            modifiers.applyAtmosphereMood(scene, settings, static_cast<AtmosphereMood>(moodIdx), actions);
        }

        const char* matNames[] = {
            "Material: Authored PBR",
            "Material: Clay / White GI",
            "Material: Chrome Mirror",
            "Material: Brushed Gold",
            "Material: Wet Obsidian"
        };
        int matIdx = static_cast<int>(modifiers.materialStudy);
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::Combo("##MatStudy", &matIdx, matNames, 5)) {
            modifiers.applyMaterialStudy(scene, static_cast<MaterialStudyMode>(matIdx), actions);
        }

        if (modifiers.lightStudy == LightStudyMode::Off) {
            bool sunChanged = false;
            ImGui::SetNextItemWidth(fullW);
            sunChanged |= ImGui::SliderFloat("##SunAz", &modifiers.sunAzimuthDeg, -180.0f, 180.0f, "Sun Azimuth %.0f deg");
            ImGui::SetNextItemWidth(fullW);
            sunChanged |= ImGui::SliderFloat("##SunEl", &modifiers.sunElevationDeg, 4.0f, 86.0f, "Sun Elevation %.0f deg");
            ImGui::SetNextItemWidth(fullW);
            sunChanged |= ImGui::SliderFloat("##FogDen", &modifiers.fogDensity, 0.0f, 0.08f, "Fog Density %.3f");
            if (sunChanged) {
                modifiers.applyManualSunAndFog(scene, settings, actions);
            }
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "Rain, Puddles & Bokeh Optics");
        ImGui::SetNextItemWidth(fullW);
        ImGui::SliderFloat("##RainWet", &settings.rainWetness, 0.0f, 1.0f, "Rain Wetness %.2f");
        if (settings.rainWetness > 0.01f) {
            ImGui::SetNextItemWidth(fullW);
            ImGui::SliderFloat("##Puddles", &settings.puddleCoverage, 0.0f, 1.0f, "Puddle Coverage %.2f");
            ImGui::SetNextItemWidth(fullW);
            ImGui::SliderFloat("##RainFall", &settings.rainIntensity, 0.0f, 1.0f, "Falling Rain %.2f");
        }
        ImGui::SetNextItemWidth(fullW);
        ImGui::SliderFloat("##Caustics", &settings.waterCausticsStrength, 0.0f, 1.0f, "Water Caustics %.2f");
        ImGui::Checkbox("GPU Fire & Embers", &settings.fireParticlesEnabled);
        ImGui::SameLine();
        ImGui::Checkbox("Bokeh DoF", &settings.dofEnabled);
        if (settings.dofEnabled) {
            f32 prevFStop = camera.fStop;
            ImGui::SetNextItemWidth(halfW);
            if (ImGui::SliderFloat("##DofFStop", &camera.fStop, 1.2f, 16.0f, "f/%.1f")) {
                f32 ratio = prevFStop / std::max(0.5f, camera.fStop);
                camera.shutterSpeedInv = std::clamp(camera.shutterSpeedInv * ratio * ratio, 1.0f, 32000.0f);
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##DofFocus", &camera.focusDistance, 0.5f, 25.0f, "Focus %.1fm");
        }

        if (ImGui::Button("Reset All Modifiers", ImVec2(fullW, 24.0f))) {
            modifiers.resetAll(scene, physics, settings, actions);
            settings.rainWetness = 0.0f;
            settings.rainIntensity = 0.0f;
            settings.waterCausticsStrength = 0.0f;
            settings.dofEnabled = false;
        }
        ImGui::Separator();
    }

    if (ImGui::Checkbox("Debug Mode", &debugMode)) {
        if (!debugMode && settings.debugView != DebugViewMode::Beauty) {
            settings.debugView = DebugViewMode::Beauty;
            renderer.resetAccumulation();
        }
    }

    if (debugMode) {
        ImGui::Separator();

        const char* dbgNames[] = {"Beauty", "Albedo", "World Normal", "Depth", "Motion Vectors", "Variance", "Raw Noisy"};
        int dbg = static_cast<int>(settings.debugView);
        ImGui::SetNextItemWidth(btnW * 2.0f + ImGui::GetStyle().ItemSpacing.x);
        if (ImGui::Combo("##DebugView", &dbg, dbgNames, 7)) {
            settings.debugView = static_cast<DebugViewMode>(dbg);
            renderer.resetAccumulation();
        }

        if (isRealtime) {
            const char* upOpts[] = {"Native TSR", "DLSS-SR", "DLSS-RR"};
            int upIdx = (settings.upscalerMode == UpscalerMode::DLSS_RR && renderer.isDlssRRAvailable()) ? 2
                      : (settings.upscalerMode == UpscalerMode::DLSS_SR && renderer.isDlssSRAvailable()) ? 1 : 0;
            ImGui::SetNextItemWidth(fullW);
            if (ImGui::Combo("##UpscalerMode", &upIdx, upOpts, 3)) {
                actions.setUpscalerMode = upIdx;
            }
            const char* scaleOpts[] = {"Performance (0.50x)", "Balanced (0.60x)", "Quality (0.67x)", "DLAA / Native (1.0x)"};
            const f32 scaleVals[] = {0.50f, 0.60f, 0.67f, 1.00f};
            int scIdx = (settings.renderScale >= 0.90f) ? 3
                      : (settings.renderScale >= 0.64f) ? 2
                      : (settings.renderScale >= 0.55f) ? 1 : 0;
            ImGui::SetNextItemWidth(fullW);
            if (ImGui::Combo("##DlssScale", &scIdx, scaleOpts, 4)) {
                actions.setRenderScale = scaleVals[scIdx];
            }
            if (renderer.isDlssFGAvailable()) {
                bool fgOn = settings.dlssFrameGenEnabled;
                if (ImGui::Checkbox("DLSS 4 Frame Gen (2x)", &fgOn)) {
                    actions.setFrameGen = fgOn ? 1 : 0;
                }
            }
            bool drsOn = settings.dynamicResEnabled;
            if (ImGui::Checkbox("Dynamic Resolution (DRS)", &drsOn)) {
                actions.setDrsEnabled = drsOn ? 1 : 0;
            }
            if (settings.dynamicResEnabled) {
                const char* fpsOpts[] = {"Target: 60 FPS", "Target: 90 FPS", "Target: 120 FPS", "Target: 144 FPS"};
                const f32 fpsVals[] = {60.0f, 90.0f, 120.0f, 144.0f};
                int fi = (settings.targetFps >= 132.0f) ? 3
                       : (settings.targetFps >= 105.0f) ? 2
                       : (settings.targetFps >= 75.0f)  ? 1 : 0;
                ImGui::SetNextItemWidth(fullW);
                if (ImGui::Combo("##DrsTargetFps", &fi, fpsOpts, 4)) {
                    actions.setTargetFps = fpsVals[fi];
                }
            }
            if (renderer.supportsReflex()) {
                const char* rfxOpts[] = {"Reflex: Off", "Reflex: On", "Reflex: On + Boost"};
                int ri = !settings.reflexEnabled ? 0 : (settings.reflexBoost ? 2 : 1);
                ImGui::SetNextItemWidth(fullW);
                if (ImGui::Combo("##ReflexMode", &ri, rfxOpts, 3)) {
                    actions.setReflexMode = ri;
                }
                const char* capOpts[] = {"FPS Cap: Uncapped", "FPS Cap: 60", "FPS Cap: 90", "FPS Cap: 120", "FPS Cap: 144"};
                const int capVals[] = {0, 60, 90, 120, 144};
                int ci = (settings.maxFps == 0u) ? 0
                       : (settings.maxFps <= 65u) ? 1
                       : (settings.maxFps <= 95u) ? 2
                       : (settings.maxFps <= 125u) ? 3 : 4;
                ImGui::SetNextItemWidth(fullW);
                if (ImGui::Combo("##ReflexFpsCap", &ci, capOpts, 5)) {
                    actions.setMaxFps = capVals[ci];
                }
            }
        }

        // Camera Rig quick switch (properly spawns character & updates cursor lock via EngineActions)
        auto rigBtn = [&](const char* label, CameraMode m) {
            bool active = (camera.mode == m);
            if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.78f, 1.0f));
            if (ImGui::Button(label)) {
                if (m == CameraMode::Play) {
                    if (!controller.playMode) actions.togglePlayCharacter = true;
                } else {
                    if (controller.playMode) actions.exitPlayMode = true;
                    actions.setCameraMode = true;
                    actions.targetCameraMode = m;
                }
                renderer.resetAccumulation();
            }
            if (active) ImGui::PopStyleColor();
        };
        rigBtn("Orbit [F1]", CameraMode::Orbit);
        ImGui::SameLine();
        rigBtn("Drone [F2]", CameraMode::Drone);
        ImGui::SameLine();
        rigBtn("Play [F3]",  CameraMode::Play);

        if (ImGui::Button("Reload Shaders [F5]")) actions.reloadShaders = true;
        ImGui::SameLine();
        if (ImGui::Button("Save PNG [F12]")) actions.captureScreenshot = true;

        ImGui::Separator();
        ImGui::Text("RT Internal: %ux%u | Scale: %.2fx%s",
            renderer.renderWidth(), renderer.renderHeight(), renderer.activeRenderScale(),
            settings.dynamicResEnabled ? " (DRS)" : "");
        if (renderer.supportsReflex() && settings.reflexEnabled && renderer.reflexPcLatencyMs() > 0.1f) {
            ImGui::Text("Reflex PC Latency: %.1f ms%s", renderer.reflexPcLatencyMs(),
                settings.reflexBoost ? " [Boost]" : "");
        }
        f32 totalGpu = 0.0f;
        for (const auto& pt : renderer.passTimings()) {
            ImGui::Text("  %-15s %6.2f ms", pt.name.c_str(), pt.gpuMs);
            totalGpu += pt.gpuMs;
        }
        ImGui::Text("  %-15s %6.2f ms (%.0f FPS)", "Total GPU", totalGpu,
            totalGpu > 0.01f ? 1000.0f / totalGpu : 0.0f);
    } else {
        ImGui::TextDisabled("WASD Move | Drag Look | F1-F3 Cam | F12 PNG");
    }

    ImGui::End();

    if (controller.playMode) {
        ImVec2 c = vp->GetCenter();
        ImDrawList* dl = ImGui::GetForegroundDrawList();
        dl->AddCircle(c, 7.0f, IM_COL32(255, 255, 255, 175), 20, 1.5f);
        dl->AddCircleFilled(c, 2.0f, IM_COL32(255, 215, 95, 220));

        // Compact bottom gameplay bar
        ImGui::SetNextWindowPos(ImVec2(vp->GetCenter().x, vp->Size.y - 18.0f), ImGuiCond_Always, ImVec2(0.5f, 1.0f));
        ImGui::SetNextWindowBgAlpha(0.72f);
        ImGui::Begin("##PlayHint", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
            ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings);
        const char* viewStr = controller.character.firstPerson ? "1st-Person" : "3rd-Person";
        if (controller.character.isRagdollRunning()) {
            const auto tel = controller.character.ragdollTelemetry();
            ImGui::Text("[%s | %s%s | Mus %.0f%% | GRF %.0fN]  WASD Move | Shift Sprint | Space Jump | Ctrl/C Slide | Q Strafe | Z Zero-Root | J Shove | K KO | V View | Tab Exit",
                controller.character.stateLabel(), viewStr,
                controller.character.strafeLock ? " Strafe" : "",
                tel.muscleTorqueShare * 100.0f, tel.totalGrfN);
        } else {
            ImGui::Text("[%s | %s]  WASD Move | Shift Sprint | Space Jump | E Wave | T Ragdoll | F Flashlight | V View | LMB Throw | Tab Exit",
                controller.character.stateLabel(), viewStr);
        }
        ImGui::End();
    }
}

} // namespace aether
