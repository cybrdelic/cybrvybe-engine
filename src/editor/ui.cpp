#include "editor/ui.hpp"
#include "scene/gltf_loader.hpp"

#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace aether {

void StudioUI::draw(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
                    Renderer& renderer, RendererSettings& settings,
                    GameplayController& controller, f32 fps, EngineActions& actions) {
    if (!visible) return;

    const ImGuiViewport* vp = ImGui::GetMainViewport();
    f32 maxH = std::max(260.0f, vp->WorkSize.y - 28.0f);
    ImGui::SetNextWindowPos(ImVec2(14, 14), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(395, std::min(680.0f, maxH)), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(340.0f, 240.0f), ImVec2(540.0f, maxH));
    if (!ImGui::Begin("Aether Studio // Vulkan 1.3 Zorah RT", &visible)) {
        ImGui::End();
        return;
    }

    ImGui::TextColored(ImVec4(0.45f, 0.85f, 1.0f, 1.0f), "%s", renderer.context().deviceName().c_str());
    ImGui::Text("FPS: %.1f (%.2f ms) | Out %ux%u | RT %ux%u | Accum: %u",
        fps, 1000.0f / std::max(1.0f, fps),
        renderer.width(), renderer.height(),
        renderer.renderWidth(), renderer.renderHeight(),
        renderer.accumFrameCount() * settings.spp);

    // Camera Rig Selector Bar
    if (ImGui::CollapsingHeader("Camera Rig & Controls [F1 / F2 / F3]", ImGuiTreeNodeFlags_DefaultOpen)) {
        const bool isOrbit = (camera.mode == CameraMode::Orbit);
        const bool isDrone = (camera.mode == CameraMode::Drone);
        const bool isPlay  = (camera.mode == CameraMode::Play);

        auto modeBtn = [&](const char* label, bool active, CameraMode m, bool playVal) {
            if (active) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.78f, 1.0f));
            if (ImGui::Button(label)) {
                camera.setMode(m);
                controller.playMode = playVal;
                renderer.resetAccumulation();
            }
            if (active) ImGui::PopStyleColor();
        };

        modeBtn("Orbit [F1]", isOrbit, CameraMode::Orbit, false);
        ImGui::SameLine();
        modeBtn("Drone [F2]", isDrone, CameraMode::Drone, false);
        ImGui::SameLine();
        modeBtn("Play [F3]",  isPlay,  CameraMode::Play,  true);

        if (isOrbit) {
            ImGui::TextWrapped("Orbit: WASD / Arrows move | Q/E up/down | LMB/RMB drag orbit | MMB pan | Wheel zoom | Space/G Shoot");
            if (ImGui::DragFloat3("Orbit Pivot", &camera.orbitTarget.x, 0.05f)) {
                camera.targetOrbitPoint = camera.orbitTarget;
                renderer.resetAccumulation();
            }
        } else if (isDrone) {
            ImGui::TextWrapped("Drone: LMB/RMB drag or [TAB] look | WASD fly | Space/E up | Ctrl/Q down | Shift boost | G Shoot");
            ImGui::SliderFloat("Cruise Speed (m/s)", &camera.droneCruiseSpeed, 1.0f, 40.0f);
            ImGui::Checkbox("Cinema Stabilizer (Banking + Smooth)", &camera.droneCinemaStabilizer);
            ImGui::Text("Live Horizon Bank: %.1f deg | Speed: %.1f m/s",
                camera.droneRollDeg, glm::length(camera.droneVelocity));
        } else {
            ImGui::TextWrapped("Play [ESC/TAB unlock]: WASD move | LMB/G Shoot | RMB Grab | Space/E up | Ctrl/Q down");
        }
        ImGui::SliderFloat("Walk / Move Speed (m/s)", &camera.moveSpeed, 1.5f, 25.0f);
    }

    if (ImGui::CollapsingHeader("GPU Pass Timings", ImGuiTreeNodeFlags_DefaultOpen)) {
        f32 totalGpu = 0.0f;
        for (const auto& pt : renderer.passTimings()) {
            ImGui::Text("  %-14s : %6.3f ms", pt.name.c_str(), pt.gpuMs);
            totalGpu += pt.gpuMs;
        }
        ImGui::Text("  Total GPU      : %6.3f ms (%.1f FPS budget)", totalGpu, totalGpu > 0.01f ? 1000.0f / totalGpu : 0.0f);
    }

    if (ImGui::CollapsingHeader("Showcase Scene & glTF", ImGuiTreeNodeFlags_DefaultOpen)) {
        const char* scenes[] = {
            "1: Sunlit Courtyard",
            "2: Cornell Optical Lab",
            "3: Calibration Arena",
            "4: Intel Sponza + Curtains",
            "5: Intel Sponza Base Scene",
            "6: Intel Sponza + Ivy Growth",
            "7: Intel Jungle Ruins (Pyramid)"
        };
        int cur = static_cast<int>(scene.activeShowcase());
        if (ImGui::Combo("Scene", &cur, scenes, 7)) {
            actions.switchScene = true;
            actions.targetScene = static_cast<ShowcaseSceneId>(cur);
        }
        static char gltfPath[256] = "";
        ImGui::InputText("glTF/GLB Path", gltfPath, sizeof(gltfPath));
        ImGui::SameLine();
        if (ImGui::Button("Import") && gltfPath[0] != '\0') {
            if (loadGltfScene(gltfPath, scene, {0.0f, 0.5f, 0.0f}, 1.0f)) {
                renderer.resetCacheAndExposure(camera.computeManualEV100());
            }
        }
    }

    if (ImGui::CollapsingHeader("NVIDIA Zorah Real-Time Path Tracing", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Zorah 60+ FPS Preset")) {
            settings.applyZorahRealtimePreset();
            renderer.resetAccumulation();
        }
        ImGui::SameLine();
        if (ImGui::Button("Unbiased Reference Preset")) {
            settings.applyUnbiasedReferencePreset();
            renderer.resetAccumulation();
        }

        const char* presets[] = {
            "Ultra (0.75x, 3b, 6-pass)",
            "High - FSR Quality (0.67x, 3b, 6-pass)",
            "Medium - FSR Balanced (0.58x, 2b, 4-pass)",
            "Low - FSR Performance (0.50x, 2b, 4-pass)"
        };
        int curPreset = static_cast<int>(settings.qualityPreset);
        if (ImGui::Combo("Quality Preset", &curPreset, presets, 4)) {
            settings.applyQualityPreset(static_cast<QualityPreset>(curPreset));
            renderer.resetAccumulation();
        }
        const char* upscalers[] = {
            "Native FSR-Grade TSR + SVGF",
            "NVIDIA DLSS 4.5 Super Resolution (Transformer)",
            "NVIDIA DLSS 4.5 Ray Reconstruction (RR2 AI Denoiser)"
        };
        int curUp = static_cast<int>(settings.upscalerMode);
        if (ImGui::Combo("Upscaler / Denoiser", &curUp, upscalers, 3)) {
            settings.upscalerMode = static_cast<UpscalerMode>(curUp);
            renderer.resetAccumulation();
        }
        ImGui::Text("  Hardware DLSS 4.5: SR=%s | RR=%s",
            renderer.isDlssSRAvailable() ? "Ready" : "N/A",
            renderer.isDlssRRAvailable() ? "Ready" : "N/A");
        bool changed = false;
        changed |= ImGui::Checkbox("Dynamic Resolution (DRS)", &settings.dynamicResEnabled);
        if (settings.dynamicResEnabled) {
            ImGui::SameLine();
            ImGui::SetNextItemWidth(110.0f);
            ImGui::SliderFloat("Target FPS", &settings.targetFps, 30.0f, 120.0f, "%.0f");
        }
        changed |= ImGui::Checkbox("ReSTIR DI (Sun + Local)", &settings.restirDIEnabled);
        if (ImGui::Checkbox("ReSTIR GI (Spatiotemporal)", &settings.restirGIEnabled)) {
            if (settings.restirGIEnabled) settings.restirDIEnabled = true;
            changed = true;
        }
        changed |= ImGui::Checkbox("Hash-Grid Radiance Cache (NRC)", &settings.radianceCacheEnabled);
        changed |= ImGui::SliderFloat("RT Render Scale", &settings.renderScale, 0.50f, 1.00f, "%.2f");

        int spp = static_cast<int>(settings.spp);
        int bounces = static_cast<int>(settings.maxBounces);
        if (ImGui::SliderInt("SPP / Frame", &spp, 1, 8)) { settings.spp = static_cast<u32>(spp); changed = true; }
        if (ImGui::SliderInt("Max Bounces", &bounces, 1, 16)) { settings.maxBounces = static_cast<u32>(bounces); changed = true; }

        changed |= ImGui::Checkbox("SVGF Denoiser", &settings.denoiserEnabled);
        ImGui::SameLine();
        changed |= ImGui::Checkbox("Progressive Accum", &settings.progressiveAccum);
        changed |= ImGui::Checkbox("Thin-Lens DoF", &settings.dofEnabled);
        ImGui::SameLine();
        changed |= ImGui::Checkbox("Volumetrics", &settings.volumetricEnabled);
        changed |= ImGui::Checkbox("Glass Dispersion", &settings.dispersionEnabled);
        ImGui::SameLine();
        changed |= ImGui::Checkbox("HDR Bloom##Zorah", &settings.bloomEnabled);
        changed |= ImGui::Checkbox("Player Flashlight (Spot)", &settings.flashlightEnabled);
        if (settings.flashlightEnabled) {
            if (ImGui::SliderFloat("Beam Width (deg)", &settings.flashlightBeamDeg, 6.0f, 34.0f, "%.1f")) {
                settings.flashlightSpillDeg = std::clamp(settings.flashlightBeamDeg * 2.1f, 14.0f, 56.0f);
                changed = true;
            }
            changed |= ImGui::SliderFloat("Flashlight Power", &settings.flashlightIntensity, 15000.0f, 180000.0f, "%.0f");
        }

        if (changed) renderer.resetAccumulation();
    }

    if (ImGui::CollapsingHeader("Calibrated Physical Camera (ISO 2720)", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button("Sunny-16"))  { camera.autoExposure = false; camera.applyExposurePreset(0); renderer.resetCacheAndExposure(camera.computeManualEV100()); }
        ImGui::SameLine();
        if (ImGui::Button("Golden Hr")) { camera.autoExposure = false; camera.applyExposurePreset(1); renderer.resetCacheAndExposure(camera.computeManualEV100()); }
        ImGui::SameLine();
        if (ImGui::Button("Studio"))    { camera.autoExposure = false; camera.applyExposurePreset(2); renderer.resetCacheAndExposure(camera.computeManualEV100()); }
        ImGui::SameLine();
        if (ImGui::Button("Bokeh"))     { camera.autoExposure = false; camera.applyExposurePreset(3); renderer.resetCacheAndExposure(camera.computeManualEV100()); }

        const char* sensors[] = {"Full Frame 35mm (36x24)", "Super 35 Cinema (24.9x14)", "Medium Format (44x33)"};
        int sf = static_cast<int>(camera.sensorFormat);
        if (ImGui::Combo("Sensor Format", &sf, sensors, 3)) {
            camera.setSensorFormat(static_cast<SensorFormat>(sf));
            renderer.resetAccumulation();
        }

        bool opticsChanged = false;
        opticsChanged |= ImGui::SliderFloat("Focal Length (mm)", &camera.focalLengthMm, 18.0f, 135.0f);
        opticsChanged |= ImGui::SliderFloat("Aperture (f-Stop)", &camera.fStop, 1.2f, 22.0f, "f/%.1f");
        if (ImGui::SliderFloat("Shutter Speed (1/s)", &camera.shutterSpeedInv, 1.0f, 4000.0f, "1/%.0f s", ImGuiSliderFlags_Logarithmic)) {
            camera.autoExposure = false;
        }
        if (ImGui::SliderFloat("ISO Sensitivity", &camera.iso, 50.0f, 6400.0f, "ISO %.0f", ImGuiSliderFlags_Logarithmic)) {
            camera.autoExposure = false;
        }
        ImGui::SliderFloat("Exposure Comp (EV)", &camera.exposureCompensation, -3.0f, 3.0f, "%+.2f EV");
        opticsChanged |= ImGui::SliderFloat("Focus Distance (m)", &camera.focusDistance, 0.35f, 40.0f);
        ImGui::SameLine();
        if (ImGui::Button("AF [C]")) actions.autofocus = true;

        ImGui::Checkbox("GPU Auto-Exposure Metering", &camera.autoExposure);
        const ExposureStateGPU expState = renderer.readExposureState();
        const f32 manualEV = camera.computeManualEV100();
        ImGui::Text("Manual EV100: %.2f | Adapted EV100: %.2f | Target: %.2f",
            manualEV, expState.adaptedEV100, expState.targetEV100);
        ImGui::Text("Metered SceneAvg: %.1f cd/m2 (nits)", expState.avgLum);

        const char* tmNames[] = {"AgX (Filmic)", "ACES", "Neutral"};
        int tm = static_cast<int>(settings.toneMapper);
        if (ImGui::Combo("Tone Mapper", &tm, tmNames, 3)) settings.toneMapper = static_cast<ToneMapperMode>(tm);

        const char* dbgNames[] = {"Beauty", "Albedo", "World Normal", "Depth", "Motion Vectors", "Variance", "Raw Noisy"};
        int dbg = static_cast<int>(settings.debugView);
        if (ImGui::Combo("Debug View", &dbg, dbgNames, 7)) settings.debugView = static_cast<DebugViewMode>(dbg);

        if (ImGui::Button("Hot-Reload Shaders (F5)")) actions.reloadShaders = true;
        ImGui::SameLine();
        if (ImGui::Button("Save PNG (F12)")) actions.captureScreenshot = true;
        if (opticsChanged) renderer.resetAccumulation();
    }

    if (ImGui::CollapsingHeader("HDR Display & AAA Game Post-FX", ImGuiTreeNodeFlags_DefaultOpen)) {
        const HdrDisplayMode hMode = renderer.hdrDisplayMode();
        const char* hStr = (hMode == HdrDisplayMode::HDR10_PQ) ? "HDR10 ST.2084 PQ (10-bit Display)"
                         : (hMode == HdrDisplayMode::SCRGB_Linear) ? "scRGB Linear HDR (16-bit Display)"
                                                                   : "SDR sRGB (16F Internal + HDR Auto-Ready)";
        ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.35f, 1.0f), "Display: %s", hStr);

        if (ImGui::Button("AAA Game Cinema")) {
            settings.applyGameEffectsPreset();
            camera.autoExposure = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Clean Reference")) {
            settings.applyCleanPostFxPreset();
            camera.autoExposure = false;
        }

        const bool hdrActive = (hMode != HdrDisplayMode::SDR);
        ImGui::BeginDisabled(!hdrActive);
        ImGui::Checkbox("HDR Display Output", &settings.hdrOutputEnabled);
        ImGui::SliderFloat("HDR Peak Luminance (nits)", &settings.hdrPeakNits, 300.0f, 2000.0f, "%.0f nits");
        ImGui::SliderFloat("HDR Paper White (nits)", &settings.hdrPaperWhiteNits, 100.0f, 400.0f, "%.0f nits");
        ImGui::EndDisabled();
        if (!hdrActive) {
            ImGui::TextDisabled("(Enable Windows HDR Display to unlock 10-bit PQ / scRGB output)");
        }

        ImGui::Separator();
        ImGui::Checkbox("HDR Bloom", &settings.bloomEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##BloomStr", &settings.bloomStrength, 0.0f, 0.25f, "Strength %.3f");

        ImGui::Checkbox("Anamorphic Lens Flare", &settings.lensFlareEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##FlareStr", &settings.lensFlareStrength, 0.0f, 0.80f, "Flare %.2f");

        ImGui::Checkbox("Velocity Motion Blur", &settings.motionBlurEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##MBStr", &settings.motionBlurStrength, 0.0f, 1.25f, "Blur %.2f");

        ImGui::Checkbox("Chromatic Aberration", &settings.chromaticAberrationEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##CAStr", &settings.chromaticAberration, 0.0f, 0.008f, "CA %.4f");

        ImGui::Checkbox("Optical Vignette", &settings.vignetteEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##VigStr", &settings.vignetteStrength, 0.0f, 0.80f, "Vignette %.2f");

        ImGui::Checkbox("Filmic Grain", &settings.filmGrainEnabled);
        ImGui::SameLine();
        ImGui::SliderFloat("##GrainStr", &settings.filmGrainStrength, 0.0f, 0.05f, "Grain %.3f");

        ImGui::SliderFloat("FidelityFX CAS Sharp", &settings.sharpenStrength, 0.0f, 1.0f, "%.2f");

        ImGui::Checkbox("Filmic Color Grading", &settings.colorGradingEnabled);
        if (settings.colorGradingEnabled) {
            ImGui::SliderFloat("White Temp", &settings.colorTemperature, -0.50f, 0.50f, "%+.2f");
            ImGui::SliderFloat("Green/Magenta Tint", &settings.colorTint, -0.50f, 0.50f, "%+.2f");
            ImGui::SliderFloat("Contrast", &settings.colorContrast, 0.70f, 1.40f, "%.2f");
            ImGui::SliderFloat("Saturation", &settings.colorSaturation, 0.50f, 1.60f, "%.2f");
        }
    }

    if (ImGui::CollapsingHeader("Atmosphere & Radiometry (SI)")) {
        auto& env = scene.environment();
        bool changed = false;
        f32 elev = glm::degrees(std::asin(std::clamp(env.sunDir.y, -1.0f, 1.0f)));
        f32 azim = glm::degrees(std::atan2(env.sunDir.z, env.sunDir.x));
        if (ImGui::SliderFloat("Sun Elevation", &elev, -2.0f, 85.0f)) changed = true;
        if (ImGui::SliderFloat("Sun Azimuth", &azim, -180.0f, 180.0f)) changed = true;
        if (changed) {
            f32 er = glm::radians(elev);
            f32 ar = glm::radians(azim);
            env.sunDir = glm::normalize(glm::vec3(std::cos(er) * std::cos(ar), std::sin(er), std::cos(er) * std::sin(ar)));
        }
        changed |= ImGui::SliderFloat("Sun Illuminance (lux)", &env.sunIntensity, 0.0f, 140000.0f, "%.0f lux");
        changed |= ImGui::SliderFloat("Sky Turbidity", &env.skyTurbidity, 1.0f, 7.0f);
        changed |= ImGui::SliderFloat("Fog Density", &env.fogDensity, 0.0f, 0.04f, "%.4f");
        changed |= ImGui::SliderFloat("God-Ray Strength", &env.godRayStrength, 0.0f, 2.5f);
        if (changed) renderer.resetAccumulation();
    }

    if (ImGui::CollapsingHeader("Physics & Sphere Shooter", ImGuiTreeNodeFlags_DefaultOpen)) {
        if (ImGui::Button(physics.paused ? "Resume Simulation (P)" : "Pause Simulation (P)")) {
            physics.paused = !physics.paused;
        }
        ImGui::SameLine();
        if (ImGui::Button("Reset Scene (R)")) actions.resetScene = true;
        ImGui::SliderFloat("Cloth Wind", &physics.windStrength, 0.0f, 3.0f);
        const char* projNames[] = {"Crystal Glass Ball", "Brushed Gold Ball", "Glowing Tungsten Ball"};
        ImGui::Combo("Projectile Material", &controller.projectileType, projNames, 3);
        ImGui::SliderFloat("Launch Speed (m/s)", &controller.projectileSpeed, 4.0f, 36.0f, "%.1f m/s");
        ImGui::SliderFloat("Sphere Radius (m)", &controller.projectileRadius, 0.12f, 0.55f, "%.2f m");
        if (ImGui::Button("Fire Sphere [G]")) controller.fireRequested = true;
        ImGui::SameLine();
        if (ImGui::Button("Burst x3")) controller.burstRequested = true;
        ImGui::SameLine();
        if (ImGui::Button("Clear Spheres")) controller.clearProjectilesRequested = true;
        ImGui::Text("Active Projectiles: %zu (Full 3D Mesh BVH Collisions)", scene.dynamicProjectileCount());
    }

    if (ImGui::CollapsingHeader("Material Inspector")) {
        auto& mats = scene.materials();
        if (!mats.empty()) {
            selectedMaterialIdx = std::clamp(selectedMaterialIdx, 0, static_cast<int>(mats.size()) - 1);
            const char* curMatName = mats[selectedMaterialIdx].name.empty() ? "Unnamed Material" : mats[selectedMaterialIdx].name.c_str();
            if (ImGui::BeginCombo("Material", curMatName)) {
                for (int i = 0; i < static_cast<int>(mats.size()); ++i) {
                    ImGui::PushID(i);
                    bool sel = (i == selectedMaterialIdx);
                    const char* itemName = mats[i].name.empty() ? "Unnamed Material" : mats[i].name.c_str();
                    if (ImGui::Selectable(itemName, sel)) selectedMaterialIdx = i;
                    ImGui::PopID();
                }
                ImGui::EndCombo();
            }
            auto& mg = mats[selectedMaterialIdx].gpu;
            bool mc = false;
            mc |= ImGui::ColorEdit3("Base Color", &mg.baseColor.x);
            mc |= ImGui::SliderFloat("Roughness", &mg.roughness, 0.01f, 1.0f);
            mc |= ImGui::SliderFloat("Metallic", &mg.metallic, 0.0f, 1.0f);
            mc |= ImGui::SliderFloat("Transmission", &mg.transmission, 0.0f, 1.0f);
            mc |= ImGui::SliderFloat("IOR", &mg.ior, 1.0f, 2.4f);
            mc |= ImGui::SliderFloat("Dispersion", &mg.absorptionSigma.w, 0.0f, 0.12f);
            mc |= ImGui::SliderFloat("Clearcoat", &mg.clearcoat, 0.0f, 1.0f);
            mc |= ImGui::SliderFloat("Subsurface", &mg.subsurfaceColor.w, 0.0f, 1.0f);
            mc |= ImGui::SliderFloat("Emissive (nits)", &mg.emissive.w, 0.0f, 25000.0f, "%.0f nits");
            if (mc) {
                scene.markMaterialsDirty();
                renderer.resetAccumulation();
            }
        }
    }

    ImGui::End();

    if (controller.playMode) {
        ImVec2 c = vp->GetCenter();
        ImDrawList* dl = ImGui::GetForegroundDrawList();
        dl->AddCircle(c, 8.0f, IM_COL32(255, 255, 255, 190), 20, 1.5f);
        dl->AddCircleFilled(c, 2.0f, IM_COL32(255, 210, 90, 230));
    }
}

} // namespace aether
