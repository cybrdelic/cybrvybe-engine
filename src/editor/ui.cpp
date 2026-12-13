#include "editor/ui.hpp"

#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

namespace aether {

namespace {

bool computeScreenToWorldRay(const PhysicalCamera& camera, const ImGuiViewport* vp, ImVec2 mousePos,
                             glm::vec3& outOrigin, glm::vec3& outDir) {
    if (vp->Size.x <= 1.0f || vp->Size.y <= 1.0f) return false;
    f32 u = (mousePos.x - vp->Pos.x) / vp->Size.x;
    f32 v = (mousePos.y - vp->Pos.y) / vp->Size.y;
    if (u < 0.0f || u > 1.0f || v < 0.0f || v > 1.0f) return false;

    glm::vec2 ndc(u * 2.0f - 1.0f, v * 2.0f - 1.0f);
    glm::mat4 invProj = glm::inverse(camera.projMatrix());
    glm::mat4 invView = glm::inverse(camera.viewMatrix());
    glm::vec4 viewT = invProj * glm::vec4(ndc.x, ndc.y, 1.0f, 1.0f);
    glm::vec3 dirCam = glm::normalize(glm::vec3(viewT) / std::max(1e-6f, viewT.w));
    outOrigin = camera.position;
    outDir = glm::normalize(glm::vec3(invView * glm::vec4(dirCam, 0.0f)));
    return true;
}

bool projectWorldToScreen(const PhysicalCamera& camera, const ImGuiViewport* vp, const glm::vec3& worldPos, ImVec2& outScreen) {
    glm::vec4 clip = camera.projMatrix() * camera.viewMatrix() * glm::vec4(worldPos, 1.0f);
    if (clip.w <= 0.03f) return false;
    glm::vec2 ndc(clip.x / clip.w, clip.y / clip.w);
    if (std::abs(ndc.x) > 3.5f || std::abs(ndc.y) > 3.5f) return false;
    glm::vec2 uv = (ndc + 1.0f) * 0.5f;
    outScreen = ImVec2(vp->Pos.x + uv.x * vp->Size.x, vp->Pos.y + uv.y * vp->Size.y);
    return true;
}

PhysicsRayHit raycastPlacementSurface(const Scene& scene, const PhysicsWorld& physics,
                                      glm::vec3 origin, glm::vec3 dir, f32 fallbackPlaneY,
                                      const Entity* ignoreEntities = nullptr, std::size_t ignoreCount = 0) {
    glm::vec3 d = glm::normalize(dir);
    PhysicsRayHit hit = physics.raycast(scene, origin, d, 180.0f, true, ignoreEntities, ignoreCount, true);

    // Also test analytical horizontal Plane colliders if closer or if static mesh BVH missed
    for (Entity e : scene.registry().view<Collider>()) {
        const auto& col = scene.registry().get<Collider>(e);
        if (col.shape == ColliderShape::Plane && std::abs(glm::dot(col.planeNormal, d)) > 1e-4f) {
            f32 t = (col.planeOffset - glm::dot(col.planeNormal, origin)) / glm::dot(col.planeNormal, d);
            if (t > 0.05f && t < 120.0f && (!hit.hit || t < hit.distance)) {
                hit.hit = true;
                hit.distance = t;
                hit.point = origin + d * t;
                hit.normal = glm::normalize(col.planeNormal);
                hit.entity = e;
            }
        }
    }

    if (!hit.hit) {
        if (std::abs(d.y) > 0.015f) {
            f32 t = (fallbackPlaneY - origin.y) / d.y;
            if (t > 0.1f && t < 80.0f) {
                hit.hit = true;
                hit.distance = t;
                hit.point = origin + d * t;
                hit.normal = glm::vec3(0.0f, 1.0f, 0.0f);
                return hit;
            }
        }
        hit.hit = true;
        hit.distance = 3.2f;
        hit.point = origin + d * 3.2f;
        hit.normal = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    return hit;
}

glm::vec3 computeRotationFromNormalAndYaw(glm::vec3 surfNormal, f32 yawDeg) {
    glm::vec3 up = glm::normalize(surfNormal);
    glm::quat alignUp = glm::rotation(glm::vec3(0.0f, 1.0f, 0.0f), up);
    glm::quat spinY = glm::angleAxis(glm::radians(yawDeg), glm::vec3(0.0f, 1.0f, 0.0f));
    glm::vec3 eul = glm::degrees(glm::eulerAngles(glm::normalize(alignUp * spinY)));
    return eul;
}

} // namespace

void StudioUI::draw(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
                    Renderer& renderer, RendererSettings& settings,
                    GameplayController& controller, SceneModifiers& modifiers,
                    f32 fps, EngineActions& actions) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    if (selectedPlacedAsset >= static_cast<int>(scene.placedAssets().size())) {
        selectedPlacedAsset = static_cast<int>(scene.placedAssets().size()) - 1;
    }
    if (!visible) {
        controller.blockViewportLmbOrbit = false;
        controller.blockViewportWheelZoom = false;
        return;
    }

    ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f), ImVec2(392.0f, std::max(320.0f, vp->WorkSize.y - 28.0f)));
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

    // 2. Scene Switcher Dropdown (All 23 Codex Kino Scenes + 4 CYBRVYBE Kino Sets + 5 Showcase Stages)
    struct SceneOpt { const char* group; const char* label; ShowcaseSceneId id; };
    const SceneOpt sceneOpts[] = {
        // Original CYBRVYBE Kino Sets
        {"CYBRVYBE Kino Sets", "Kino: Blade Runner 2049 Archive",                ShowcaseSceneId::KinoDeakinsArchive},
        {"CYBRVYBE Kino Sets", "Kino: Midnight Neon Rain Alley (1969 Charger)",  ShowcaseSceneId::KinoNoirRainAlley},
        {"CYBRVYBE Kino Sets", "Kino: Venetian Blind Noir Office",               ShowcaseSceneId::KinoVenetianNoir},
        {"CYBRVYBE Kino Sets", "Kino: Sanctuary of Fire & Moon",                 ShowcaseSceneId::KinoFireSanctuary},

        // Codex Thread 01a26228 — Sculta Human Performance Study (8 Kino Portrait Scenes)
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 01: The Breach (War Cry)",        ShowcaseSceneId::KinoHumanBreach},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 02: Night Train (Passing Sodium)",ShowcaseSceneId::KinoHumanNightTrain},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 03: After Hours (Amber Bar)",     ShowcaseSceneId::KinoHumanAfterHours},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 04: The Call (North Window)",     ShowcaseSceneId::KinoHumanTheCall},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 05: Underpass (Sun-Slit Eyes)",   ShowcaseSceneId::KinoHumanUnderpass},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 06: Below Deck (Hatch & Stairs)", ShowcaseSceneId::KinoHumanBelowDeck},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 07: Challenge (Amber Shutters)",  ShowcaseSceneId::KinoHumanChallenge},
        {"Codex 01a26228 — Human Kino (8)", "Kino Human 08: First Light (Morning Pine)",  ShowcaseSceneId::KinoHumanFirstLight},

        // Codex Thread 01a261e9 — 2007 Toyota RAV4 + 2AZ-FE Engine (8 Kino Scene Suites)
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Eventide, Surge & Cinder (12 cams)", ShowcaseSceneId::KinoRav4Feature},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Nocturne, Optics & Noir (18 cams)",  ShowcaseSceneId::KinoRav4Noir},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Premiere, Unlatched & Driver (9)",   ShowcaseSceneId::KinoRav4Premiere},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Overhead Exploded Loft",             ShowcaseSceneId::KinoRav4Loft},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Architectural & 2AZ-FE Atlas (14)",  ShowcaseSceneId::KinoRav4Atlas},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Garnet, Tide & 2AZ-FE Foundry (12)", ShowcaseSceneId::KinoRav4Fine},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: After-Hours Service Bay (8 cams)",   ShowcaseSceneId::KinoRav4Bench},
        {"Codex 01a261e9 — RAV4 & 2AZ-FE Kino (8)", "Kino RAV4: Midnight Open-Hood Garage (4 cams)", ShowcaseSceneId::KinoRav4Garage},

        // Codex Thread 01a261e9 — 1944 Willys MB Jeep + Go-Devil L134 (7 Kino Scene Suites)
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Night Hangar Vigil (5 cams)",     ShowcaseSceneId::KinoWillysVigil},
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Desert Salt Horizon (6 cams)",    ShowcaseSceneId::KinoWillysHorizon},
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Pine Forest Timber (4 cams)",     ShowcaseSceneId::KinoWillysTimber},
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Rolling Chassis & Axles (4)",     ShowcaseSceneId::KinoWillysChassis},
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Go-Devil Flathead Engine (4)",    ShowcaseSceneId::KinoWillysMotor},
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Crank, Rods & Valve Train (3)",   ShowcaseSceneId::KinoWillysRods},
        {"Codex 01a261e9 — Willys MB Kino (7)", "Kino Willys MB: Boxed Double-Drop Frame (2)",     ShowcaseSceneId::KinoWillysRails},

        // Technical Showcase Stages
        {"Engine Showcases", "Full-Fledged Sponza",     ShowcaseSceneId::Sponza},
        {"Engine Showcases", "Motion Sandbox",          ShowcaseSceneId::MotionSandbox},
        {"Engine Showcases", "Jungle Ruins",            ShowcaseSceneId::JungleRuins},
        {"Engine Showcases", "Spectrocity Gems",        ShowcaseSceneId::SpectrocityGems},
        {"Engine Showcases", "Firearms Studio",         ShowcaseSceneId::FirearmsStudio},
        {"Engine Showcases", "Automotive Showroom",     ShowcaseSceneId::AutomotiveShowroom},
        {"Engine Showcases", "Sunlit Courtyard",        ShowcaseSceneId::Courtyard},
        {"Engine Showcases", "Cornell Box",             ShowcaseSceneId::Cornell},
    };
    const int numScenes = static_cast<int>(sizeof(sceneOpts) / sizeof(sceneOpts[0]));
    int curSceneIdx = 0;
    for (int i = 0; i < numScenes; ++i) {
        if (sceneOpts[i].id == scene.activeShowcase()) { curSceneIdx = i; break; }
    }
    const f32 fullW = 288.0f;
    ImGui::SetNextItemWidth(fullW);
    if (ImGui::BeginCombo("##SceneSwitcher", sceneOpts[curSceneIdx].label)) {
        const char* lastGrp = nullptr;
        for (int i = 0; i < numScenes; ++i) {
            if (!lastGrp || std::strcmp(lastGrp, sceneOpts[i].group) != 0) {
                if (lastGrp) ImGui::Separator();
                ImGui::TextColored(ImVec4(0.48f, 0.85f, 1.0f, 1.0f), "%s", sceneOpts[i].group);
                lastGrp = sceneOpts[i].group;
            }
            bool sel = (i == curSceneIdx);
            if (ImGui::Selectable(sceneOpts[i].label, sel)) {
                actions.switchScene = true;
                actions.targetScene = sceneOpts[i].id;
                activeCameraPreset = 0;
                selectedPlacedAsset = -1;
                placeOnViewportClick = false;
                isDraggingPlacedAsset = false;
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

    // 5. Categorized Asset Spawner Dropdown & Interactive 3D Viewport Placement System
    const f32 halfW = (fullW - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
    if (ImGui::CollapsingHeader("Asset Spawner & 3D Placement", ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto& catalog = Scene::assetCatalog();
        if (!catalog.empty()) {
            selectedCatalogAsset = std::clamp(selectedCatalogAsset, 0, static_cast<int>(catalog.size()) - 1);
            ImGui::TextColored(ImVec4(0.55f, 0.92f, 1.0f, 1.0f), "Add Human, Car, Engine, Prop or Live FX");
            ImGui::SetNextItemWidth(fullW);
            if (ImGui::BeginCombo("##AssetSpawnerCombo", catalog[selectedCatalogAsset].label.c_str())) {
                std::string prevCat{};
                for (int i = 0; i < static_cast<int>(catalog.size()); ++i) {
                    if (catalog[i].category != prevCat) {
                        if (!prevCat.empty()) ImGui::Separator();
                        ImGui::TextColored(ImVec4(1.0f, 0.84f, 0.44f, 1.0f), "%s", catalog[i].category.c_str());
                        prevCat = catalog[i].category;
                    }
                    bool sel = (i == selectedCatalogAsset);
                    if (ImGui::Selectable(catalog[i].label.c_str(), sel)) {
                        selectedCatalogAsset = i;
                    }
                    if (sel) ImGui::SetItemDefaultFocus();
                }
                ImGui::EndCombo();
            }

            auto spawnSelectedAt = [&](glm::vec3 hitPt, glm::vec3 hitNormal, f32 faceYawDeg) -> int {
                const std::size_t prevMeshes = scene.meshes().size();
                const std::size_t prevTex    = scene.textures().size();
                glm::vec3 spawnPos = hitPt + glm::vec3(0.0f, placementVerticalOffset, 0.0f);
                int idx = scene.spawnCatalogAsset(selectedCatalogAsset, spawnPos, faceYawDeg, spawnScale);
                if (idx >= 0) {
                    if (alignToSurfaceNormal) {
                        scene.placedAssets()[idx].userYawDeg = faceYawDeg;
                        scene.placedAssets()[idx].rotationDeg = computeRotationFromNormalAndYaw(hitNormal, faceYawDeg);
                        scene.updatePlacedAssetTransform(idx, true);
                    }
                    selectedPlacedAsset = idx;
                    viewportDragMoveMode = true;
                    if (scene.meshes().size() != prevMeshes || scene.textures().size() != prevTex) {
                        actions.sceneGeometryAdded = true;
                    }
                    actions.sceneMutated = true;
                    spawnerStatusMsg = "Placed " + scene.placedAssets()[idx].label;
                } else {
                    spawnerStatusMsg = "Asset file not found on disk.";
                }
                return idx;
            };

            // Row 1: [+ Add in View]  |  [Click Viewport to Place]
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.54f, 0.34f, 1.0f));
            if (ImGui::Button("+ Add in View", ImVec2(halfW, 27.0f))) {
                PhysicsRayHit hit = raycastPlacementSurface(scene, physics, camera.position, camera.forward(), 0.0f);
                glm::vec3 toCam = camera.position - hit.point;
                f32 faceYaw = glm::degrees(std::atan2(toCam.x, toCam.z));
                spawnSelectedAt(hit.point, hit.normal, faceYaw);
            }
            ImGui::PopStyleColor();

            ImGui::SameLine();

            if (placeOnViewportClick) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.86f, 0.52f, 0.12f, 1.0f));
            if (ImGui::Button(placeOnViewportClick ? "Click 3D View..." : "Place on Click", ImVec2(halfW, 27.0f))) {
                placeOnViewportClick = !placeOnViewportClick;
                if (placeOnViewportClick) viewportDragMoveMode = true;
            }
            if (placeOnViewportClick) ImGui::PopStyleColor();

            // Row 2: Interactive Viewport Drag-to-Move / Click-to-Select Mode toggle
            if (viewportDragMoveMode) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.82f, 1.0f));
            if (ImGui::Button(viewportDragMoveMode ? "3D Viewport Drag/Select: ON [Esc]" : "Enable 3D Viewport Drag & Select", ImVec2(fullW, 25.0f))) {
                viewportDragMoveMode = !viewportDragMoveMode;
                if (!viewportDragMoveMode) {
                    placeOnViewportClick = false;
                    isDraggingPlacedAsset = false;
                }
            }
            if (viewportDragMoveMode) ImGui::PopStyleColor();

            // Spawn scale + Height offset + Surface normal alignment
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##SpawnScale", &spawnScale, 0.10f, 5.0f, "Spawn %.2fx");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            ImGui::DragFloat("##PlaceYOff", &placementVerticalOffset, 0.02f, -3.0f, 5.0f, "Y-Off %+.2fm");

            ImGui::Checkbox("Align Normal", &alignToSurfaceNormal);
            ImGui::SameLine();
            if (ImGui::SmallButton("Floor 0m")) placementVerticalOffset = 0.0f;
            ImGui::SameLine();
            if (ImGui::SmallButton("Bust +1.3m")) placementVerticalOffset = 1.30f;

            // Custom .glb / .gltf File Spawner
            if (ImGui::TreeNode("Load Custom .glb / .gltf File")) {
                ImGui::SetNextItemWidth(fullW);
                ImGui::InputTextWithHint("##CustomGltf", "C:/path/to/asset.glb or .gltf", customGltfPath, sizeof(customGltfPath));
                if (ImGui::Button("Spawn Custom File in View", ImVec2(fullW, 24.0f)) && customGltfPath[0] != '\0') {
                    const std::size_t prevMeshes = scene.meshes().size();
                    const std::size_t prevTex    = scene.textures().size();
                    PhysicsRayHit hit = raycastPlacementSurface(scene, physics, camera.position, camera.forward(), 0.0f);
                    glm::vec3 toCam = camera.position - hit.point;
                    f32 faceYaw = glm::degrees(std::atan2(toCam.x, toCam.z));
                    int idx = scene.spawnCustomGltfAsset(customGltfPath, hit.point + glm::vec3(0.0f, placementVerticalOffset, 0.0f), faceYaw, spawnScale, true);
                    if (idx >= 0) {
                        selectedPlacedAsset = idx;
                        viewportDragMoveMode = true;
                        if (scene.meshes().size() != prevMeshes || scene.textures().size() != prevTex) {
                            actions.sceneGeometryAdded = true;
                        }
                        actions.sceneMutated = true;
                        spawnerStatusMsg = "Loaded custom " + scene.placedAssets()[idx].label;
                    } else {
                        spawnerStatusMsg = "Failed to load custom glTF/GLB path.";
                    }
                }
                ImGui::TreePop();
            }

            // Interactive 3D Viewport Mouse Handling (Click-to-Place, Click-to-Select, LMB Surface Drag, Wheel Yaw/Scale)
            const ImGuiIO& io = ImGui::GetIO();
            if (!io.WantCaptureKeyboard && ImGui::IsKeyPressed(ImGuiKey_Escape) && (placeOnViewportClick || viewportDragMoveMode)) {
                placeOnViewportClick = false;
                viewportDragMoveMode = false;
                isDraggingPlacedAsset = false;
            }

            const bool viewportInteractive = (placeOnViewportClick || viewportDragMoveMode) && !controller.playMode;
            controller.blockViewportLmbOrbit = viewportInteractive;
            controller.blockViewportWheelZoom = viewportInteractive && (selectedPlacedAsset >= 0);

            glm::vec3 hoverRayOrig(0.0f), hoverRayDir(0.0f, 0.0f, -1.0f);
            const bool validViewportRay = !io.WantCaptureMouse && computeScreenToWorldRay(camera, vp, io.MousePos, hoverRayOrig, hoverRayDir);

            // Draw live green 3D landing preview ring under cursor when Place-on-Click is armed
            if (placeOnViewportClick && validViewportRay) {
                PhysicsRayHit previewHit = raycastPlacementSurface(scene, physics, hoverRayOrig, hoverRayDir, 0.0f);
                glm::vec3 landPt = previewHit.point + glm::vec3(0.0f, placementVerticalOffset, 0.0f);
                ImDrawList* bgDl = ImGui::GetBackgroundDrawList();
                ImVec2 c2d;
                if (projectWorldToScreen(camera, vp, landPt, c2d)) {
                    ImVec2 prevPt{};
                    bool hasPrev = false;
                    const f32 ringR = 0.42f * spawnScale;
                    for (int s = 0; s <= 28; ++s) {
                        f32 ang = (static_cast<f32>(s) / 28.0f) * glm::two_pi<f32>();
                        glm::vec3 rp = landPt + glm::vec3(std::cos(ang) * ringR, 0.015f, std::sin(ang) * ringR);
                        ImVec2 sp2;
                        if (projectWorldToScreen(camera, vp, rp, sp2)) {
                            if (hasPrev) bgDl->AddLine(prevPt, sp2, IM_COL32(80, 255, 150, 235), 2.2f);
                            prevPt = sp2;
                            hasPrev = true;
                        } else {
                            hasPrev = false;
                        }
                    }
                    ImVec2 nTip;
                    if (projectWorldToScreen(camera, vp, landPt + previewHit.normal * (0.45f * spawnScale), nTip)) {
                        bgDl->AddLine(c2d, nTip, IM_COL32(255, 220, 90, 230), 2.0f);
                    }
                    bgDl->AddCircleFilled(c2d, 4.0f, IM_COL32(80, 255, 150, 255));
                }
            }

            if (viewportInteractive && validViewportRay) {
                if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                    if (placeOnViewportClick) {
                        PhysicsRayHit hit = raycastPlacementSurface(scene, physics, hoverRayOrig, hoverRayDir, 0.0f);
                        glm::vec3 toCam = camera.position - hit.point;
                        f32 faceYaw = glm::degrees(std::atan2(toCam.x, toCam.z));
                        int spawned = spawnSelectedAt(hit.point, hit.normal, faceYaw);
                        placeOnViewportClick = io.KeyShift; // Hold Shift to stamp multiple copies rapidly!
                        isDraggingPlacedAsset = (spawned >= 0 && !io.KeyShift);
                    } else {
                        int picked = scene.pickPlacedAsset(hoverRayOrig, hoverRayDir, 180.0f);
                        if (picked >= 0) {
                            selectedPlacedAsset = picked;
                            isDraggingPlacedAsset = true;
                        } else if (selectedPlacedAsset >= 0) {
                            // Clicking an open surface moves the currently selected asset directly there & starts dragging!
                            isDraggingPlacedAsset = true;
                        }
                    }
                }

                if (isDraggingPlacedAsset && ImGui::IsMouseDown(ImGuiMouseButton_Left) &&
                    selectedPlacedAsset >= 0 && selectedPlacedAsset < static_cast<int>(scene.placedAssets().size())) {
                    auto& grp = scene.placedAssets()[selectedPlacedAsset];
                    f32 basePlaneY = grp.position.y - placementVerticalOffset;
                    PhysicsRayHit dragHit = raycastPlacementSurface(
                        scene, physics, hoverRayOrig, hoverRayDir, basePlaneY,
                        grp.entities.data(), grp.entities.size());
                    grp.position = dragHit.point + glm::vec3(0.0f, placementVerticalOffset, 0.0f);
                    if (alignToSurfaceNormal) {
                        grp.rotationDeg = computeRotationFromNormalAndYaw(dragHit.normal, grp.userYawDeg);
                    }
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, false);
                    actions.sceneMutated = true;
                }

                if (selectedPlacedAsset >= 0 && selectedPlacedAsset < static_cast<int>(scene.placedAssets().size()) &&
                    std::abs(io.MouseWheel) > 0.001f) {
                    auto& grp = scene.placedAssets()[selectedPlacedAsset];
                    if (io.KeyShift) {
                        grp.scale = std::clamp(grp.scale * std::pow(1.09f, io.MouseWheel), 0.03f, 15.0f);
                    } else {
                        grp.userYawDeg = std::remainder(grp.userYawDeg + io.MouseWheel * 7.5f, 360.0f);
                        grp.rotationDeg.y = grp.userYawDeg;
                    }
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }
            }

            if (isDraggingPlacedAsset && !ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                isDraggingPlacedAsset = false;
                if (selectedPlacedAsset >= 0 && selectedPlacedAsset < static_cast<int>(scene.placedAssets().size())) {
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }
            }

            // Alt+LMB quick-pick in viewport even when Drag Mode isn't toggled
            if (!viewportInteractive && !controller.playMode && validViewportRay && io.KeyAlt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                int picked = scene.pickPlacedAsset(hoverRayOrig, hoverRayDir, 180.0f);
                if (picked >= 0) selectedPlacedAsset = picked;
            }
        }

        // Placed Assets Outliner & Live 3D Transform Inspector
        auto& placed = scene.placedAssets();
        if (!placed.empty()) {
            ImGui::Separator();
            ImGui::TextColored(ImVec4(0.65f, 0.96f, 0.74f, 1.0f), "Placed Assets in Scene (%zu)", placed.size());
            ImGui::BeginChild("##PlacedAssetsList", ImVec2(fullW, std::min(112.0f, 24.0f * static_cast<f32>(placed.size()) + 8.0f)), true);
            for (int i = 0; i < static_cast<int>(placed.size()); ++i) {
                ImGui::PushID(static_cast<int>(placed[i].uid));
                bool vis = placed[i].visible;
                if (ImGui::Checkbox("##vis", &vis)) {
                    scene.setPlacedAssetVisible(i, vis);
                    actions.sceneMutated = true;
                }
                ImGui::SameLine();
                bool isSel = (i == selectedPlacedAsset);
                if (ImGui::Selectable(placed[i].label.c_str(), isSel)) {
                    selectedPlacedAsset = i;
                }
                ImGui::PopID();
            }
            ImGui::EndChild();

            if (selectedPlacedAsset >= 0 && selectedPlacedAsset < static_cast<int>(placed.size())) {
                PlacedAssetGroup& sel = placed[selectedPlacedAsset];
                bool tfChanged = false;

                ImGui::SetNextItemWidth(fullW);
                tfChanged |= ImGui::DragFloat3("##AssetPos", &sel.position.x, 0.025f, -2000.0f, 2000.0f, "Pos %.2f");

                ImGui::SetNextItemWidth(halfW);
                if (ImGui::SliderFloat("##AssetYaw", &sel.rotationDeg.y, -180.0f, 180.0f, "Yaw %.1f deg")) {
                    sel.userYawDeg = sel.rotationDeg.y;
                    tfChanged = true;
                }
                ImGui::SameLine();
                ImGui::SetNextItemWidth(halfW);
                tfChanged |= ImGui::SliderFloat("##AssetScale", &sel.scale, 0.05f, 8.0f, "Scale %.2fx");

                ImGui::SetNextItemWidth(halfW);
                tfChanged |= ImGui::DragFloat("##AssetPitch", &sel.rotationDeg.x, 0.5f, -180.0f, 180.0f, "Pitch %.1f");
                ImGui::SameLine();
                ImGui::SetNextItemWidth(halfW);
                tfChanged |= ImGui::DragFloat("##AssetRoll", &sel.rotationDeg.z, 0.5f, -180.0f, 180.0f, "Roll %.1f");

                if (tfChanged) {
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }

                const f32 thirdW = (fullW - ImGui::GetStyle().ItemSpacing.x * 2.0f) / 3.0f;
                if (ImGui::Button("Snap Floor", ImVec2(thirdW, 23.0f))) {
                    glm::vec3 probeOrig = sel.position + glm::vec3(0.0f, std::max(1.5f, sel.localBoundsMax.y * sel.scale + 0.5f), 0.0f);
                    PhysicsRayHit gHit = raycastPlacementSurface(scene, physics, probeOrig, {0.0f, -1.0f, 0.0f}, 0.0f,
                                                                 sel.entities.data(), sel.entities.size());
                    sel.position.y = gHit.point.y + placementVerticalOffset;
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Face Cam", ImVec2(thirdW, 23.0f))) {
                    glm::vec3 toCam = camera.position - sel.position;
                    sel.rotationDeg.y = glm::degrees(std::atan2(toCam.x, toCam.z));
                    sel.userYawDeg = sel.rotationDeg.y;
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Focus Cam", ImVec2(thirdW, 23.0f))) {
                    glm::vec3 localCenter = (sel.localBoundsMin + sel.localBoundsMax) * 0.5f * sel.scale;
                    f32 radius = std::max(0.45f, glm::length(sel.localBoundsMax - sel.localBoundsMin) * 0.5f * sel.scale);
                    camera.setMode(CameraMode::Orbit);
                    camera.targetOrbitPoint = sel.position + glm::vec3(0.0f, localCenter.y, 0.0f);
                    camera.targetOrbitDist = std::clamp(radius * 2.35f, 0.65f, 24.0f);
                    camera.focusDistance = camera.targetOrbitDist;
                    camera.markMoved();
                }

                if (ImGui::Button("Duplicate", ImVec2(thirdW, 23.0f))) {
                    f32 spanX = std::max(0.55f, (sel.localBoundsMax.x - sel.localBoundsMin.x) * sel.scale * 1.15f);
                    int dup = scene.duplicatePlacedAsset(selectedPlacedAsset, camera.right() * spanX);
                    if (dup >= 0) {
                        selectedPlacedAsset = dup;
                        actions.sceneMutated = true;
                    }
                }
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.20f, 0.20f, 1.0f));
                if (ImGui::Button("Delete", ImVec2(thirdW, 23.0f))) {
                    scene.removePlacedAsset(selectedPlacedAsset);
                    selectedPlacedAsset = std::min(selectedPlacedAsset, static_cast<int>(scene.placedAssets().size()) - 1);
                    actions.sceneMutated = true;
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();
                if (ImGui::Button("Clear All", ImVec2(thirdW, 23.0f))) {
                    scene.clearPlacedAssets();
                    selectedPlacedAsset = -1;
                    actions.sceneMutated = true;
                }
            }
        }

        if (!spawnerStatusMsg.empty()) {
            ImGui::TextColored(ImVec4(0.75f, 0.88f, 1.0f, 1.0f), "%s", spawnerStatusMsg.c_str());
        }
    }

    // 6. Kino Lighting, Director Look-Dev & Cinema Optics
    if (ImGui::CollapsingHeader("Kino Lighting & Film Look")) {
        ImGui::TextColored(ImVec4(1.0f, 0.82f, 0.45f, 1.0f), "Animated Kino Light Study");
        const char* studyNames[] = {
            "Off (Static Rig / Mood)",
            "180 deg Time-of-Day Sun Arc",
            "Fast-Light Whip & Hard Cuts",
            "Kino: Deakins Chiaroscuro Blades",
            "Kino: Heli Searchlight & Strobes",
            "Kino: Thunderstorm & Lightning",
            "Kino: Passing Night Train Slats",
            "Kino: Wong Kar-Wai Emerald/Crimson",
            "Kino: Cathedral Torch Procession",
            "Kino: Suspiria 1977 Technicolor",
            "Sweeping Neon Stage Spots",
            "Bioluminescent Firefly Swarm (20)"
        };
        int studyIdx = static_cast<int>(modifiers.lightStudy);
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::Combo("##LightStudy", &studyIdx, studyNames, 12)) {
            modifiers.setLightStudy(scene, camera, settings, static_cast<LightStudyMode>(studyIdx), actions);
        }
        if (modifiers.lightStudy != LightStudyMode::Off) {
            ImGui::SetNextItemWidth(fullW - 76.0f);
            ImGui::SliderFloat("##StudySpeed", &modifiers.studySpeed, 0.15f, 3.0f, "Speed %.2fx");
            ImGui::SameLine();
            if (ImGui::Checkbox("Hold", &modifiers.studyPaused) && !isRealtime) {
                actions.sceneMutated = true;
            }
        }

        ImGui::TextColored(ImVec4(0.62f, 0.94f, 0.72f, 1.0f), "Director Atmosphere & Film Look");
        const char* moodNames[] = {
            "Mood: Scene Default",
            "Kino: Deakins Golden Dust (2049)",
            "Kino: Fincher Rain-Slicked Noir",
            "Kino: Blade Runner Cyber Storm",
            "Kino: Wong Kar-Wai Step-Print",
            "Kino: Villeneuve Arrakis Bleach",
            "Kino: Kubrick Candlelit Lyndon",
            "Kino: Mann Collateral Sodium",
            "Kino: Tarkovsky Stalker Mist",
            "Mood: Golden Hour Sunbeams",
            "Mood: Cathedral Heavy God-Rays",
            "Mood: Overcast Studio Softbox"
        };
        int moodIdx = static_cast<int>(modifiers.mood);
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::Combo("##AtmoMood", &moodIdx, moodNames, 12)) {
            modifiers.applyAtmosphereMood(scene, camera, settings, static_cast<AtmosphereMood>(moodIdx), actions);
            if (modifiers.lightStudy != LightStudyMode::Off) {
                modifiers.setLightStudy(scene, camera, settings, modifiers.lightStudy, actions);
            }
        }

        if (modifiers.lightStudy == LightStudyMode::Off) {
            bool sunChanged = false;
            ImGui::SetNextItemWidth(halfW);
            sunChanged |= ImGui::SliderFloat("##SunAz", &modifiers.sunAzimuthDeg, -180.0f, 180.0f, "Az %.0f deg");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            sunChanged |= ImGui::SliderFloat("##SunEl", &modifiers.sunElevationDeg, 2.0f, 88.0f, "El %.0f deg");
            ImGui::SetNextItemWidth(fullW);
            sunChanged |= ImGui::SliderFloat("##FogDen", &modifiers.fogDensity, 0.0f, 0.08f, "Volumetric Fog %.3f");
            if (sunChanged) {
                modifiers.applyManualSunAndFog(scene, settings, actions);
            }
        }

        ImGui::TextColored(ImVec4(0.84f, 0.76f, 1.0f, 1.0f), "Cinema Lens & Film Stock");
        ImGui::SetNextItemWidth(halfW);
        if (ImGui::SliderFloat("##KinoFocal", &camera.focalLengthMm, 14.0f, 105.0f, "%.0f mm")) {
            camera.markMoved();
            if (!isRealtime) actions.sceneMutated = true;
        }
        ImGui::SameLine();
        ImGui::SetNextItemWidth(halfW);
        ImGui::SliderFloat("##KinoEvComp", &camera.exposureCompensation, -2.5f, 2.5f, "EV %+.2f");

        // Physical Bokeh DoF + e-ND Exposure-Locked Aperture slider (adjusts CoC bokeh without 16x brightness blowout!)
        if (ImGui::Checkbox("Bokeh", &settings.dofEnabled)) {
            if (settings.dofEnabled) {
                camera.focusDistance = std::clamp(glm::length(camera.orbitTarget - camera.position), 0.35f, 40.0f);
            }
            if (!isRealtime) actions.sceneMutated = true;
        }
        ImGui::SameLine();
        f32 prevFStop = camera.fStop;
        ImGui::SetNextItemWidth(fullW - 108.0f);
        if (ImGui::SliderFloat("##KinoFStop", &camera.fStop, 1.2f, 11.0f, "f/%.1f")) {
            f32 ratio = prevFStop / std::max(1.0f, camera.fStop);
            camera.shutterSpeedInv = std::clamp(camera.shutterSpeedInv * ratio * ratio, 4.0f, 32000.0f);
            settings.dofEnabled = (camera.fStop < 8.0f);
            camera.markMoved();
            if (!isRealtime) actions.sceneMutated = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("AF", ImVec2(34.0f, 0.0f))) {
            actions.autofocus = true;
        }

        if (ImGui::Button("1-Click Kino Prime (50mm f/1.6 Bokeh)", ImVec2(fullW, 22.0f))) {
            f32 oldF = camera.fStop;
            camera.focalLengthMm = 50.0f;
            camera.fStop = 1.6f;
            f32 ratio = oldF / 1.6f;
            camera.shutterSpeedInv = std::clamp(camera.shutterSpeedInv * ratio * ratio, 4.0f, 32000.0f);
            camera.focusDistance = std::clamp(glm::length(camera.orbitTarget - camera.position), 0.35f, 40.0f);
            settings.dofEnabled = true;
            camera.markMoved();
            actions.autofocus = true;
            if (!isRealtime) actions.sceneMutated = true;
        }

        const char* tmNames[] = {"Tone: AgX Cinema", "Tone: ACES Filmic", "Tone: PBR Neutral"};
        int tmIdx = std::clamp(static_cast<int>(settings.toneMapper), 0, 2);
        ImGui::SetNextItemWidth(halfW);
        if (ImGui::Combo("##ToneMap", &tmIdx, tmNames, 3)) {
            settings.toneMapper = static_cast<ToneMapperMode>(tmIdx);
        }
        ImGui::SameLine();
        const char* fmtNames[] = {"35mm FF", "Super35", "65mm IMAX"};
        int fmtIdx = std::clamp(static_cast<int>(camera.sensorFormat), 0, 2);
        ImGui::SetNextItemWidth(halfW);
        if (ImGui::Combo("##SensorFmt", &fmtIdx, fmtNames, 3)) {
            camera.setSensorFormat(static_cast<SensorFormat>(fmtIdx));
            if (!isRealtime) actions.sceneMutated = true;
        }

        ImGui::Checkbox("Color Grade", &settings.colorGradingEnabled);
        ImGui::SameLine(halfW + 12.0f);
        ImGui::Checkbox("Anamorphic Flare", &settings.lensFlareEnabled);
        ImGui::Checkbox("Vignette", &settings.vignetteEnabled);
        ImGui::SameLine(halfW + 12.0f);
        ImGui::Checkbox("35mm Grain", &settings.filmGrainEnabled);

        if (settings.colorGradingEnabled) {
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##GradeTemp", &settings.colorTemperature, -0.35f, 0.35f, "Temp %+.2f");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##GradeSat", &settings.colorSaturation, 0.0f, 1.60f, "Sat %.2f");
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##GradeCont", &settings.colorContrast, 0.75f, 1.45f, "Cont %.2f");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##GradeBloom", &settings.bloomStrength, 0.0f, 0.06f, "Halation %.3f");
        }

        if (modifiers.lightStudy != LightStudyMode::Off || modifiers.mood != AtmosphereMood::SceneDefault) {
            if (ImGui::Button("Reset Kino Look to Scene Default", ImVec2(fullW, 22.0f))) {
                modifiers.resetAll(scene, camera, physics, settings, actions);
            }
        }
        ImGui::Separator();
    }

    // 6. Interactive Scene Modifiers (Crystal Glass Balls, Material Look-Dev, Firebending, Weather & Bokeh)
    if (ImGui::CollapsingHeader("Scene Modifiers & FX")) {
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
        ImGui::TextColored(ImVec4(0.62f, 0.94f, 0.72f, 1.0f), "Material Look-Dev Override");
        const char* matNames[] = {
            "Material: Authored PBR",
            "Material: Clay / White GI",
            "Material: Chrome Mirror",
            "Material: Brushed Anisotropic Gold",
            "Material: Wet Clearcoat Obsidian",
            "Material: Subsurface Imperial Jade",
            "Material: Satin Anodized Titanium",
            "Material: Crimson Candy Clearcoat"
        };
        int matIdx = static_cast<int>(modifiers.materialStudy);
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::Combo("##MatStudy", &matIdx, matNames, 8)) {
            modifiers.applyMaterialStudy(scene, static_cast<MaterialStudyMode>(matIdx), actions);
        }

        ImGui::Separator();
        ImGui::TextColored(ImVec4(1.0f, 0.56f, 0.18f, 1.0f), "Firebending Powers & Forces");
        if (ImGui::Button("Fireball [1/B]", ImVec2(halfW, 24.0f))) {
            controller.castFireballRequested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Flame Jet [2/Q]", ImVec2(halfW, 24.0f))) {
            controller.castFlameJetRequested = true;
        }
        if (ImGui::Button("Fire Nova [3/X]", ImVec2(halfW, 24.0f))) {
            controller.castFireNovaRequested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Fire Vortex [4/Z]", ImVec2(halfW, 24.0f))) {
            controller.castFireVortexRequested = true;
        }
        if (ImGui::Button("Spawn 4 Courtyard Braziers", ImVec2(fullW, 22.0f))) {
            scene.clearLightFixtures();
            scene.spawnFireBrazierFixture(glm::vec3( 3.4f, 0.0f,  2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
            scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f,  2.35f), glm::vec3(1.0f, 0.36f, 0.06f), 6500.0f);
            scene.spawnFireBrazierFixture(glm::vec3( 3.4f, 0.0f, -2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
            scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, -2.35f), glm::vec3(1.0f, 0.32f, 0.04f), 6500.0f);
            actions.sceneGeometryAdded = true;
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
            modifiers.resetAll(scene, camera, physics, settings, actions);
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

    // 3D Viewport Selected-Asset Gizmo Ring, Forward Heading Vector, Wireframe OBB & Placement HUD Banner
    if (!controller.playMode) {
        ImDrawList* bgDl = ImGui::GetBackgroundDrawList();
        const auto& placed = scene.placedAssets();
        if (selectedPlacedAsset >= 0 && selectedPlacedAsset < static_cast<int>(placed.size()) && placed[selectedPlacedAsset].visible) {
            const PlacedAssetGroup& sel = placed[selectedPlacedAsset];
            const glm::quat rotQ = glm::quat(glm::radians(glm::vec3(sel.rotationDeg.x, sel.rotationDeg.y, sel.rotationDeg.z)));
            const glm::mat4 grpM = glm::translate(glm::mat4(1.0f), sel.position)
                                 * glm::mat4_cast(rotQ)
                                 * glm::scale(glm::mat4(1.0f), glm::vec3(std::max(0.01f, sel.scale)));

            const glm::vec3 bMin = sel.localBoundsMin;
            const glm::vec3 bMax = sel.localBoundsMax;
            const f32 radXZ = std::max(0.24f, 0.52f * std::max(bMax.x - bMin.x, bMax.z - bMin.z));

            // Base ground-contact selection ring
            ImVec2 prevP{};
            bool hasPrev = false;
            for (int s = 0; s <= 36; ++s) {
                f32 a = (static_cast<f32>(s) / 36.0f) * glm::two_pi<f32>();
                glm::vec3 wp = glm::vec3(grpM * glm::vec4(std::cos(a) * radXZ, 0.01f, std::sin(a) * radXZ, 1.0f));
                ImVec2 sp2;
                if (projectWorldToScreen(camera, vp, wp, sp2)) {
                    if (hasPrev) bgDl->AddLine(prevP, sp2, IM_COL32(70, 215, 255, 225), 2.0f);
                    prevP = sp2;
                    hasPrev = true;
                } else {
                    hasPrev = false;
                }
            }

            // Forward (+Z) heading arrow + Up (+Y) & Right (+X) local axis triad
            ImVec2 pOrig, pFwd, pRgt, pUp;
            if (projectWorldToScreen(camera, vp, sel.position, pOrig)) {
                if (projectWorldToScreen(camera, vp, glm::vec3(grpM * glm::vec4(0.0f, 0.015f, radXZ * 1.32f, 1.0f)), pFwd)) {
                    bgDl->AddLine(pOrig, pFwd, IM_COL32(85, 185, 255, 240), 2.6f);
                    bgDl->AddCircleFilled(pFwd, 4.0f, IM_COL32(85, 185, 255, 255));
                }
                if (projectWorldToScreen(camera, vp, glm::vec3(grpM * glm::vec4(radXZ * 0.65f, 0.015f, 0.0f, 1.0f)), pRgt)) {
                    bgDl->AddLine(pOrig, pRgt, IM_COL32(255, 95, 95, 215), 2.0f);
                }
                if (projectWorldToScreen(camera, vp, glm::vec3(grpM * glm::vec4(0.0f, std::max(0.35f, bMax.y * 0.55f), 0.0f, 1.0f)), pUp)) {
                    bgDl->AddLine(pOrig, pUp, IM_COL32(110, 245, 130, 215), 2.0f);
                }
            }

            // Subtle 12-edge 3D OBB wireframe around selected asset
            glm::vec3 corners[8];
            ImVec2 sc[8];
            bool okC[8];
            for (int c = 0; c < 8; ++c) {
                glm::vec3 lc((c & 1) ? bMax.x : bMin.x, (c & 2) ? bMax.y : bMin.y, (c & 4) ? bMax.z : bMin.z);
                corners[c] = glm::vec3(grpM * glm::vec4(lc, 1.0f));
                okC[c] = projectWorldToScreen(camera, vp, corners[c], sc[c]);
            }
            const int edges[12][2] = {
                {0,1},{2,3},{4,5},{6,7}, {0,2},{1,3},{4,6},{5,7}, {0,4},{1,5},{2,6},{3,7}
            };
            for (const auto& ed : edges) {
                if (okC[ed[0]] && okC[ed[1]]) {
                    bgDl->AddLine(sc[ed[0]], sc[ed[1]], IM_COL32(255, 215, 110, 120), 1.2f);
                }
            }
        }

        if (placeOnViewportClick || viewportDragMoveMode) {
            ImGui::SetNextWindowPos(ImVec2(vp->GetCenter().x, 14.0f), ImGuiCond_Always, ImVec2(0.5f, 0.0f));
            ImGui::SetNextWindowBgAlpha(0.78f);
            ImGui::Begin("##PlacementHudPill", nullptr,
                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoInputs |
                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoSavedSettings);
            if (placeOnViewportClick) {
                ImGui::TextColored(ImVec4(0.45f, 1.0f, 0.65f, 1.0f),
                    "[PLACE ASSET]  LMB Click: Spawn on 3D Surface (Shift+Click: Multi-Stamp)  |  RMB Drag: Orbit Cam  |  Esc: Cancel");
            } else {
                ImGui::TextColored(ImVec4(0.48f, 0.88f, 1.0f, 1.0f),
                    "[3D PLACEMENT]  LMB Click/Drag: Select & Slide on Surface  |  Wheel: Yaw  |  Shift+Wheel: Scale  |  RMB: Orbit Cam  |  Esc: Done");
            }
            ImGui::End();
        }
    }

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
            ImGui::Text("[%s | %s%s | Mus %.0f%% | GRF %.0fN]  WASD Move | Shift Sprint | Space Jump | Ctrl/C Slide | N Strafe | U Zero-Root | H Parkour | J Shove | K KO | V View | Tab Exit",
                controller.character.stateLabel(), viewStr,
                controller.character.strafeLock ? " Strafe" : "",
                tel.muscleTorqueShare * 100.0f, tel.totalGrfN);
        } else {
            ImGui::Text("[%s | %s]  WASD Move | 1/B Fireball | 2/Q Flame Jet | 3/X Nova | 4/Z Vortex | LMB Orb | F Flashlight | V View | Tab Exit",
                controller.character.stateLabel(), viewStr);
        }
        ImGui::End();
    }
}

} // namespace aether
