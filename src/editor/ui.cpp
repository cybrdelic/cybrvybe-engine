#include "editor/studio_shell.hpp"
#include "editor/play_hints.hpp"
#include "editor/street_hud.hpp"
#include "scene/wind_breeze.hpp"
#include <chrono>

#include <imgui.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/quaternion.hpp>

namespace aether {

void SceneModifiers::drawLightingControls(Scene& scene, PhysicalCamera& camera,
                                           RendererSettings& settings, EngineActions& actions) {
    if (!ImGui::CollapsingHeader("Daylight & materials", ImGuiTreeNodeFlags_DefaultOpen)) return;
    ImGui::PushID("daylight");
    const float w = ImGui::GetContentRegionAvail().x;
    auto slider = [w](const char* label, float& v, float lo, float hi, const char* fmt) {
        ImGui::SetNextItemWidth(w);
        return ImGui::SliderFloat(label, &v, lo, hi, fmt, ImGuiSliderFlags_AlwaysClamp);
    };
    if (ImGui::Button("Reset lighting and materials", ImVec2(w,0))) {
        lightStudy = LightStudyMode::Off;
        mood = AtmosphereMood::SceneDefault;
        materialStudy = MaterialStudyMode::AuthoredPBR;
        customSunOverride = false;
        restoreBaselineEnvironment(scene);
        restoreBaselineMaterials(scene);
        restoreCleanLookSettings(camera, settings);
        if (scene.isCoastalStudy()) aether::wind::windSpeed = 3.6f;
        actions.sceneMutated = true;
    }
    auto& env = scene.environment();
    if (lightStudy != LightStudyMode::Off) {
        ImGui::TextWrapped("The animated light study controls the sky.");
        if (ImGui::Button("Stop light study"))
            setLightStudy(scene,camera,settings,LightStudyMode::Off,actions);
    } else {
        bool change = false;
        ImGui::TextUnformatted("Sun and sky");
        const bool coastal = scene.isCoastalStudy();
        if (coastal) {
            ImGui::TextDisabled("Coastal air   /   14 scattering orders");
            change |= slider("##wind",aether::wind::windSpeed,0.f,10.f,"Sea breeze  %.1f m/s");
            float gain = env.envMapIntensity / 16000.f;
            if (slider("##skyGain",gain,0.f,2.f,"Diffuse sky  %.2fx")) {
                env.envMapIntensity = gain*16000.f;
                change = true;
            }
            change |= slider("##grad",env.skyExposure,0,2,"Grad ND  %.2f stops");
        } else if (!env.envMapPath.empty()) {
            change |= slider("##fill",env.envMapIntensity,0.f,std::max(45000.f,m_baseEnv.envMapIntensity*2),"Sky fill  %.1f");
            change |= slider("##rot",env.envMapRotationDeg,-180,180,"Sky rotation  %.1f deg");
        } else {
            change |= slider("##sky",env.skyExposure,0,3,"Sky fill  %.3f");
            change |= slider("##dust",env.skyTurbidity,1,10,"Turbidity  %.2f");
        }
        change |= slider("##lux",env.sunIntensity,0,160000,coastal ? "Above air  %.0f lux" : "Sunlight  %.0f lux");
        bool moved = slider("##heading",sunAzimuthDeg,-180,180,"Azimuth  %.1f deg");
        moved |= slider("##height",sunElevationDeg,0,89,"Elevation  %.1f deg");
        if (moved) applyManualSunAndFog(scene,settings,actions);
        change |= ImGui::ColorEdit3("Sun tint",&env.sunColor.x,ImGuiColorEditFlags_NoInputs);
        bool custom = env.cloudCover >= 0;
        if (ImGui::Checkbox("Adjust clouds",&custom)) {env.cloudCover = custom ? .45f : -1.f; change = true;}
        if (custom) {
            change |= slider("##cover",env.cloudCover,0,1,"Cloud cover  %.2f");
            change |= slider("##opacity",env.cloudOpacity,0,1,"Cloud opacity  %.2f");
            change |= slider("##size",env.cloudScale,.25f,5,"Cloud scale  %.2f");
            change |= slider("##shift",env.cloudOffset,-4,4,"Cloud position  %.2f");
            if (!coastal) ImGui::TextDisabled("Filtered sun  %.0f lux",env.sunIntensity*(1-env.cloudCover*env.cloudOpacity));
        }
        if (slider("##fog",fogDensity,0,.08f,"Fog density  %.4f")) {
            env.fogDensity = fogDensity;
            if (fogDensity > .004f) settings.volumetricEnabled = true;
            change = true;
        }
        if (ImGui::TreeNode("Atmosphere and exposure")) {
            change |= ImGui::Checkbox("Volumetrics",&settings.volumetricEnabled);
            change |= slider("##falloff",env.fogHeightFalloff,.001f,.25f,"Fog height falloff  %.3f");
            change |= slider("##scattering",env.hgG,-.85f,.95f,"Fog anisotropy  %.2f");
            change |= slider("##shafts",env.godRayStrength,0,2,"Light shafts  %.2f");
            change |= slider("##ev",camera.exposureCompensation,-5,5,"Exposure  %+.2f EV");
            change |= slider("##contrast",settings.colorContrast,.5f,2,"Contrast  %.2f");
            change |= slider("##sat",settings.colorSaturation,0,2,"Saturation  %.2f");
            ImGui::TreePop();
        }
        if (change) actions.sceneMutated=true;
    }
    auto& materials=scene.materials();
    if (materialStudy!=MaterialStudyMode::AuthoredPBR) {
        ImGui::TextWrapped("Switch back to authored materials to edit a surface.");
    } else if (!materials.empty() && ImGui::TreeNode("Surface response")) {
        if (inspectedMaterial<0 || (size_t)inspectedMaterial>=materials.size()) {
            inspectedMaterial=0;
            for (size_t i=0;i<materials.size();++i)
                if (materials[i].gpu.transmission>.5f) {inspectedMaterial=(int)i; break;}
        }
        ImGui::SetNextItemWidth(w);
        if (ImGui::BeginCombo("##material",materials[inspectedMaterial].name.c_str(),ImGuiComboFlags_HeightLarge)) {
            static ImGuiTextFilter search;
            if (ImGui::IsWindowAppearing()) search.Clear();
            search.Draw("Filter");
            for (int i=0;i<(int)materials.size();++i) {
                const char* name=materials[i].name.c_str();
                if (!search.PassFilter(name)) continue;
                ImGui::PushID(i);
                if (ImGui::Selectable(name,inspectedMaterial==i)) inspectedMaterial=i;
                ImGui::PopID();
            }
            ImGui::EndCombo();
        }
        ImGui::TextDisabled("Applies to every use of this material");
        auto& g=materials[inspectedMaterial].gpu;
        bool dirty=false;
        if ((size_t)inspectedMaterial<m_baseMaterials.size() && ImGui::Button("Reset surface",ImVec2(w,0))) {
            g=m_baseMaterials[inspectedMaterial]; dirty=true;
        }
        dirty |= slider("##glass",g.transmission,0,1,"Glass transmission  %.3f");
        dirty |= slider("##ior",g.ior,1.02f,2.5f,"Refractive index  %.3f");
        dirty |= slider("##thin",g.flags,0,1,"Thin leaf transmission  %.2f");
        if (g.flags>.08f && (g.transmission>=.05f || g.metallic>=.1f))
            ImGui::TextWrapped("For thin diffuse transmission use glass below 0.05 and metal below 0.10.");
        dirty |= slider("##sss",g.subsurfaceColor.w,0,1,"Subsurface scattering  %.2f");
        dirty |= ImGui::ColorEdit3("Scatter tint",&g.subsurfaceColor.x,ImGuiColorEditFlags_NoInputs);
        dirty |= slider("##rough",g.roughness,0,1,"Roughness  %.3f");
        dirty |= slider("##metal",g.metallic,0,1,"Metalness  %.2f");
        if (g.normalTex>=0) dirty |= slider("##normal",g.normalStrength,0,3,"Normal strength  %.2f");
        dirty |= slider("##coat",g.clearcoat,0,1,"Clear coat  %.2f");
        dirty |= slider("##cr",g.clearcoatRoughness,0,1,"Coat roughness  %.3f");
        dirty |= slider("##sheen",g.sheen,0,1,"Sheen  %.2f");
        dirty |= slider("##aniso",g.anisotropy,0,.95f,"Anisotropy  %.2f");
        if (dirty) {scene.markMaterialsDirty();actions.sceneMutated=true;}
        ImGui::TreePop();
    }
    ImGui::PopID();
}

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
    using namespace studio;
    const bool streetScene = scene.worldProfile().hasStreetNpcsAndTraffic;
    IWorldLiveHost* liveHost = scene.activeWorldModule() ? scene.activeWorldModule()->liveHost() : nullptr;
    const bool isRealtime = settings.restirDIEnabled;
    controller.blockViewportLmbOrbit = controller.blockViewportWheelZoom = false;
    if (ImGui::IsKeyPressed(ImGuiKey_F4,false) && !ImGui::GetIO().WantTextInput)
        visible=!visible;
    auto cancelPlacement = [&] {
        if (isDraggingPlacedAsset && selectedPlacedAsset>=0) {
            scene.updatePlacedAssetTransform(selectedPlacedAsset,true);
            scene.bumpTopologyVersion();
            actions.sceneMutated=true;
        }
        isDraggingPlacedAsset=viewportDragMoveMode=placeOnViewportClick=false;
    };
    if (!visible || controller.playMode) cancelPlacement();
    if (controller.todNoticeTimer > 0.0f && !controller.todNoticeText.empty()) {
        auto* fg = ImGui::GetForegroundDrawList();
        const float alpha = std::clamp(controller.todNoticeTimer / 0.65f, 0.0f, 1.0f);
        const ImVec2 sz = ImGui::CalcTextSize(controller.todNoticeText.c_str());
        const float px = vp->Pos.x + (vp->Size.x - sz.x) * 0.5f;
        const float py = vp->Pos.y + 18.0f;
        fg->AddRectFilled({px - 14.f, py - 6.f}, {px + sz.x + 14.f, py + sz.y + 6.f},
                          IM_COL32(12, 16, 22, static_cast<int>(210.f * alpha)), 7.f);
        fg->AddRect({px - 14.f, py - 6.f}, {px + sz.x + 14.f, py + sz.y + 6.f},
                    IM_COL32(255, 206, 118, static_cast<int>(185.f * alpha)), 7.f, 0, 1.2f);
        fg->AddText({px, py}, IM_COL32(255, 245, 222, static_cast<int>(255.f * alpha)), controller.todNoticeText.c_str());
    }
    if (controller.playMode && controller.street.active()) {
        // Count real completed pairs once. No generated multiplier or simulation dt clamp.
        static double sampleStart=0;
        static uint64_t firstFrame=0;
        static float realFps=0;
        const double now=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if(sampleStart==0 || now-sampleStart>1.25 || renderer.completedFrames<firstFrame){
            sampleStart=now;firstFrame=renderer.completedFrames;realFps=0;
        } else if(now-sampleStart>=.34){
            realFps=float((renderer.completedFrames-firstFrame)/(now-sampleStart));
            sampleStart=now;firstFrame=renderer.completedFrames;
        }
        street_hud::draw(scene,controller,camera,visible,realFps,renderer.isDlssFGActive());
        return;
    }
    if (!visible) {
        if (!controller.playMode && ImGui::GetIO().MousePos.y<54 && ImGui::GetIO().MousePos.y>=0) {
            ImGui::SetNextWindowPos({vp->Pos.x+10,vp->Pos.y+8});
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{5,4});
            ImGui::Begin("##ShowEditor",nullptr,fixed|ImGuiWindowFlags_AlwaysAutoResize);
            if (ImGui::Button("Show Studio   F4")) visible=true;
            ImGui::End();
            ImGui::PopStyleVar();
        }
        return;
    }
    if (controller.playMode) {
        const auto& player=controller.character;
        auto* fg = ImGui::GetForegroundDrawList();
        // Suppress the legacy editor center crosshair whenever in Street Play, driving, or 1st-person optical ADS
        if (!controller.street.active() && !controller.vehicles.isInVehicle() && !(player.firstPerson && player.adsAlpha() > 0.25f)) {
            fg->AddCircle(vp->GetCenter(),7,IM_COL32(255,255,255,175),20,1.5f);
            fg->AddCircleFilled(vp->GetCenter(),2,accent);
        }
        // Scene-agnostic interactive vehicle prompt & compact speedometer HUD (works in ANY scene with drivable vehicles!)
        if (!controller.doorPromptText.empty()) {
            const ImVec2 sz = ImGui::CalcTextSize(controller.doorPromptText.c_str());
            const float px = vp->Pos.x + (vp->Size.x - sz.x) * 0.5f;
            const float py = vp->Pos.y + vp->Size.y - 96.0f;
            fg->AddRectFilled({px - 14.f, py - 7.f}, {px + sz.x + 14.f, py + sz.y + 7.f}, IM_COL32(14, 18, 22, 208), 7.f);
            fg->AddRect({px - 14.f, py - 7.f}, {px + sz.x + 14.f, py + sz.y + 7.f}, IM_COL32(255, 210, 130, 175), 7.f, 0, 1.2f);
            fg->AddText({px, py}, IM_COL32(255, 244, 218, 255), controller.doorPromptText.c_str());
        }
        if (const auto* av = controller.vehicles.isInVehicle() ? controller.vehicles.activeVehicle() : nullptr) {
            const float kmh = std::hypot(av->vx, av->vz) * 3.6f;
            char hudBuf[160];
            const char* gearStr = (av->range == 'R') ? "R" : (av->range == 'P') ? "P" : (av->range == 'N') ? "N" : nullptr;
            char gearBuf[8];
            if (!gearStr) { std::snprintf(gearBuf, sizeof(gearBuf), "D%d", av->gear + 1); gearStr = gearBuf; }
            std::snprintf(hudBuf, sizeof(hudBuf), "%s   |   %.0f km/h   |   %s   |   %.0f RPM   |   [W/S] Gas/Brake  [A/D] Steer  [Space] Handbrake  [H] Lights  [V] View  [E] Horn  [F] Exit",
                          av->profile.displayName.c_str(), kmh, gearStr, av->rpm);
            const ImVec2 sz = ImGui::CalcTextSize(hudBuf);
            const float px = vp->Pos.x + (vp->Size.x - sz.x) * 0.5f;
            const float py = vp->Pos.y + vp->Size.y - 44.0f;
            fg->AddRectFilled({px - 14.f, py - 7.f}, {px + sz.x + 14.f, py + sz.y + 7.f}, IM_COL32(12, 16, 20, 215), 7.f);
            fg->AddText({px, py}, IM_COL32(240, 246, 252, 255), hudBuf);
        }
        if (ImGui::IsKeyPressed(ImGuiKey_F6,false)) fullPlayGuide=!fullPlayGuide;
        if (fullPlayGuide)
            play_hints::draw(player.firstPerson,player.isRagdollRunning(),player.enableParkour,player.hasWaveClip);
        else if (showPlayHints && !controller.vehicles.isInVehicle()) play_hints::compact();
        return;
    }

    struct SceneOpt { const char* group; std::string label; ShowcaseSceneId id; };
    ensureBuiltInWorldsRegistered();
    std::vector<SceneOpt> sceneOpts = {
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
    for (const auto& wm : WorldRegistry::instance().modules()) {
        sceneOpts.push_back({"CYBRVYBE Worlds", wm->profile().displayName, wm->id()});
    }
    const int numScenes = static_cast<int>(sceneOpts.size());
    int curSceneIdx = 0;
    for (int i = 0; i < numScenes; ++i) {
        if (sceneOpts[i].id == scene.activeShowcase()) { curSceneIdx = i; break; }
    }
    const Layout layout{};
    if (!controller.droneCursorLocked)
        chrome(*this,layout,camera,renderer,fps,actions,streetScene);
    if (ImGui::IsKeyPressed(ImGuiKey_Escape,false) && !ImGui::GetIO().WantTextInput &&
        !ImGui::IsPopupOpen(nullptr,ImGuiPopupFlags_AnyPopup) &&
        !placeOnViewportClick && !viewportDragMoveMode) inspectorOpen=false;
    if (!inspectorOpen || tool!=Assets || !visible) cancelPlacement();
    if (!inspectorOpen || !visible || controller.droneCursorLocked) return;
    if (lastPresetScene!=scene.activeShowcase()) {
        lastPresetScene=scene.activeShowcase();
        activeCameraPreset=0;
        viewSearch[0]=0;
        revealPreset=true;
    }

    // A distinct window per tool keeps its scroll position when switching.
    ImGui::SetNextWindowPos({layout.edgeX(layout.panelW,rightDock),layout.top});
    const float maxH=std::min(layout.height,540.f);
    ImGui::SetNextWindowSizeConstraints({layout.panelW,80},{layout.panelW,maxH});
    ImGui::SetNextWindowSize({layout.panelW,tool==SceneTab ? maxH : 0.f});
    char id[40]; std::snprintf(id,sizeof(id),"##Inspector%d",tool);
    ImGui::Begin(id,nullptr,(fixed & ~ImGuiWindowFlags_NoScrollbar) | ImGuiWindowFlags_AlwaysAutoResize);
    const float fullW=ImGui::GetContentRegionAvail().x;
    const float halfW=(fullW-ImGui::GetStyle().ItemSpacing.x)*.5f;
    const bool shortPanel=maxH<365.f;
    title(headings[tool]);
    if (shortPanel && liveHost && scene.worldProfile().allowStudioAutoReload && tool==SceneTab) {
        ImGui::SameLine(fullW-152);
        liveHost->drawStudioSceneHeaderControls(true);
    }
    ImGui::SameLine(ImGui::GetStyle().WindowPadding.x+fullW-54);
    if (ImGui::InvisibleButton("##MoveSide",{24,24})) rightDock=!rightDock;
    auto sidePos=ImGui::GetItemRectMin();
    icon(*ImGui::GetWindowDrawList(),rightDock?Back:Forward,{sidePos.x+12,sidePos.y+12},ImGui::IsItemHovered()?text:quiet);
    tip(rightDock?"Move tools to left":"Move tools to right");
    ImGui::SameLine(0,6);
    if(ImGui::InvisibleButton("##Dismiss",{24,24})) {
        inspectorOpen=false;
        cancelPlacement();
    }
    auto closePos=ImGui::GetItemRectMin();
    icon(*ImGui::GetWindowDrawList(),Close,{closePos.x+12,closePos.y+12},ImGui::IsItemHovered()?text:quiet);
    tip("Close panel   Esc");
    ImGui::Separator();
    if (tool==SceneTab) {
        if (!shortPanel) label("Environment");
        ImGui::SetNextItemWidth(fullW);
        if (ImGui::BeginCombo("##SceneSwitcher", sceneOpts[curSceneIdx].label.c_str())) {
            const char* lastGrp = nullptr;
            for (int i = 0; i < numScenes; ++i) {
                if (!lastGrp || std::strcmp(lastGrp, sceneOpts[i].group) != 0) {
                    if (lastGrp) ImGui::Separator();
                    ImGui::TextColored(ImVec4(0.48f, 0.85f, 1.0f, 1.0f), "%s", sceneOpts[i].group);
                    lastGrp = sceneOpts[i].group;
                }
                bool sel = (i == curSceneIdx);
                if (ImGui::Selectable(sceneOpts[i].label.c_str(), sel)) {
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
        if (liveHost && scene.worldProfile().allowStudioAutoReload && !shortPanel) {
            liveHost->drawStudioSceneHeaderControls(false);
        }
        if (liveHost) {
            liveHost->drawStudioSceneStatusControls(renderer);
        }
        if (previousViewHeight!=maxH) revealPreset=true;
        previousViewHeight=maxH;
        cameraViews(*this,scene,camera,actions,shortPanel);
    }

    if (tool==Character) {
        auto& pad=controller.gamepad;
        if (ImGui::Button("Enter Play    F3 / Options",{fullW,34})) actions.togglePlayCharacter=true;
        ImGui::Checkbox("Show shortcut hints in Play",&showPlayHints);
        ImGui::Checkbox("Full control guide   F6",&fullPlayGuide);
        label("Controller");
        ImGui::TextWrapped("%s",pad.name()?pad.name():"No controller connected");
        ImGui::SetNextItemWidth(fullW);
        ImGui::SliderFloat("##Sensitivity",&pad.sensitivity,.35f,2.f,"Look speed    %.2fx");
        ImGui::Checkbox("Invert vertical look",&pad.invertY);
        if (streetScene) {
            ImGui::SetNextItemWidth(fullW);
            if (ImGui::SliderFloat("##Rumble",&pad.strength,0.f,1.f,"Vibration    %.2f") && pad.strength==0.f) pad.stop();
            ImGui::BeginDisabled(!pad.rumbleAvailable());
            if (ImGui::Button("Test vibration",{fullW,0})) pad.play(Feedback::Landing);
            ImGui::EndDisabled();
        }
        ImGui::Separator();
        label("Controls");
        if (streetScene) ImGui::TextWrapped("Triangle or V starts third person. Press again to switch views.");
        if (ImGui::BeginTable("##Mappings",3,ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn("Action",ImGuiTableColumnFlags_WidthStretch,1.35f);
            ImGui::TableSetupColumn("PS5",ImGuiTableColumnFlags_WidthStretch,1.15f);
            ImGui::TableSetupColumn("PC",ImGuiTableColumnFlags_WidthStretch,.85f);
            ImGui::TableHeadersRow();
            auto row=[](const play_hints::Binding& b) {
                ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::TextWrapped("%s",b.action);
                ImGui::TableNextColumn(); ImGui::TextColored(rgba(accent),"%s",b.pad);
                ImGui::TableNextColumn(); ImGui::TextDisabled("%s",b.key);
            };
            for(const auto& b:play_hints::common) row(b);
            row(play_hints::parkour);
            if (!controller.character.isRagdollRunning() && controller.character.hasWaveClip) row(play_hints::wave);
            row(play_hints::leave);
            ImGui::EndTable();
        }
        if (controller.character.active) {
            bool ragOn = controller.character.useActiveRagdoll;
            if (ImGui::Checkbox("Active ragdoll [T]", &ragOn)) {
                CharacterInput ci{};
                ci.toggleRagdoll = true;
                controller.character.step(scene, physics, camera, ci, 1.0f / 60.0f);
            }
            if (controller.character.isRagdollRunning()) {
                ImGui::Checkbox("Zero-root motion [U]", &controller.character.useZeroRootPolicy);
                ImGui::Checkbox(streetScene ? "Parkour [D-pad left / H]" : "Parkour Auto-Vault/Slide [H]", &controller.character.enableParkour);
                ImGui::Checkbox("Combat Strafe-Lock [N]", &controller.character.strafeLock);
                const auto tel = controller.character.ragdollTelemetry();
                ImGui::TextWrapped("%s | %.2f ms/step",
                    controller.character.isNativeMotionCpp()
                        ? (controller.character.useZeroRootPolicy ? "Phase 2 Zero-Root RL (MuJoCo 3.3.7)" : "V7 AAA PhysAnim + 7-DOF IK (MuJoCo 3.3.7)")
                        : "Python IPC",
                    controller.character.motionLastStepMs());
                ImGui::TextColored(ImVec4(0.45f, 0.96f, 0.72f, 1.0f), "State: %s", tel.phaseLabel.c_str());
                ImGui::TextWrapped("Spd: %.1fm/s | B-Hop: x%d | GRF: %3.0fN | Frac: %d",
                            tel.speed, tel.bhopChain, tel.totalGrfN, tel.fractureCount);
                const f32 thirdW = (fullW - ImGui::GetStyle().ItemSpacing.x * 2.0f) / 3.0f;
                if (ImGui::Button("Shove [J]", ImVec2(thirdW, 29.0f))) {
                    controller.character.triggerShove(0.0f);
                }
                ImGui::SameLine();
                if (ImGui::Button("KO [K]", ImVec2(thirdW, 29.0f))) {
                    controller.character.triggerKnockdown(940.0f);
                }
                ImGui::SameLine();
                if (ImGui::Button("Stand", ImVec2(thirdW, 29.0f))) {
                    controller.character.resetRagdollPose(scene);
                }
            }
        }
    }
    if (tool==Assets) {
        const auto& catalog = Scene::assetCatalog();
        if (!catalog.empty()) {
            selectedCatalogAsset = std::clamp(selectedCatalogAsset, 0, static_cast<int>(catalog.size()) - 1);
            label("Asset library");
            ImGui::SetNextItemWidth(fullW);
            if (ImGui::BeginCombo("##AssetSpawnerCombo", catalog[selectedCatalogAsset].label.c_str())) {
                if (ImGui::IsWindowAppearing()) assetSearch[0]=0;
                ImGui::SetNextItemWidth(-1);
                ImGui::InputTextWithHint("##SearchAssets","Find an object",assetSearch,sizeof(assetSearch));
                std::string prevCat{};
                for (int i = 0; i < static_cast<int>(catalog.size()); ++i) {
                    if (!contains(catalog[i].label.c_str(),assetSearch) &&
                        !contains(catalog[i].category.c_str(),assetSearch)) continue;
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
            if (ImGui::Button("+ Add in View", ImVec2(halfW, 29.0f))) {
                PhysicsRayHit hit = raycastPlacementSurface(scene, physics, camera.position, camera.forward(), 0.0f);
                glm::vec3 toCam = camera.position - hit.point;
                f32 faceYaw = glm::degrees(std::atan2(toCam.x, toCam.z));
                spawnSelectedAt(hit.point, hit.normal, faceYaw);
            }
            ImGui::PopStyleColor();

            ImGui::SameLine();

            const bool wasPlacing=placeOnViewportClick;
            if (wasPlacing) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.86f, 0.52f, 0.12f, 1.0f));
            if (ImGui::Button(placeOnViewportClick ? "Click 3D View..." : "Place on Click", ImVec2(halfW, 29.0f))) {
                placeOnViewportClick = !placeOnViewportClick;
                if (placeOnViewportClick) viewportDragMoveMode = true;
            }
            if (wasPlacing) ImGui::PopStyleColor();

            // Row 2: Interactive Viewport Drag-to-Move / Click-to-Select Mode toggle
            const bool wasMoving=viewportDragMoveMode;
            if (wasMoving) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.18f, 0.48f, 0.82f, 1.0f));
            if (ImGui::Button(viewportDragMoveMode ? "Finish moving    Esc" : "Select and move objects", ImVec2(fullW, 29.0f))) {
                viewportDragMoveMode = !viewportDragMoveMode;
                if (!viewportDragMoveMode) {
                    placeOnViewportClick = false;
                    isDraggingPlacedAsset = false;
                }
            }
            if (wasMoving) ImGui::PopStyleColor();

            // Spawn scale + Height offset + Surface normal alignment
            ImGui::SetNextItemWidth(halfW);
            ImGui::SliderFloat("##SpawnScale", &spawnScale, 0.10f, 5.0f, "Spawn %.2fx");
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            ImGui::DragFloat("##PlaceYOff", &placementVerticalOffset, 0.02f, -3.0f, 5.0f, "Y-Off %+.2fm");

            ImGui::Checkbox("Align to surface", &alignToSurfaceNormal);
            ImGui::SameLine();
            if (ImGui::SmallButton("Floor")) placementVerticalOffset = 0.0f;
            ImGui::SameLine();
            if (ImGui::SmallButton("+1.3 m")) placementVerticalOffset = 1.30f;

            // Custom .glb / .gltf File Spawner
            if (ImGui::TreeNode("Import a GLB or glTF file")) {
                ImGui::SetNextItemWidth(fullW);
                ImGui::InputTextWithHint("##CustomGltf", "C:/path/to/asset.glb or .gltf", customGltfPath, sizeof(customGltfPath));
                if (ImGui::Button("Add file to scene", ImVec2(fullW, 29.0f)) && customGltfPath[0] != '\0') {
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
            if (!io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Escape) && (placeOnViewportClick || viewportDragMoveMode)) {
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
                if (ImGui::Button("Snap Floor", ImVec2(thirdW, 29.0f))) {
                    glm::vec3 probeOrig = sel.position + glm::vec3(0.0f, std::max(1.5f, sel.localBoundsMax.y * sel.scale + 0.5f), 0.0f);
                    PhysicsRayHit gHit = raycastPlacementSurface(scene, physics, probeOrig, {0.0f, -1.0f, 0.0f}, 0.0f,
                                                                 sel.entities.data(), sel.entities.size());
                    sel.position.y = gHit.point.y + placementVerticalOffset;
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Face Cam", ImVec2(thirdW, 29.0f))) {
                    glm::vec3 toCam = camera.position - sel.position;
                    sel.rotationDeg.y = glm::degrees(std::atan2(toCam.x, toCam.z));
                    sel.userYawDeg = sel.rotationDeg.y;
                    scene.updatePlacedAssetTransform(selectedPlacedAsset, true);
                    scene.bumpTopologyVersion();
                    actions.sceneMutated = true;
                }
                ImGui::SameLine();
                if (ImGui::Button("Focus Cam", ImVec2(thirdW, 29.0f))) {
                    glm::vec3 localCenter = (sel.localBoundsMin + sel.localBoundsMax) * 0.5f * sel.scale;
                    f32 radius = std::max(0.45f, glm::length(sel.localBoundsMax - sel.localBoundsMin) * 0.5f * sel.scale);
                    camera.setMode(CameraMode::Orbit);
                    camera.targetOrbitPoint = sel.position + glm::vec3(0.0f, localCenter.y, 0.0f);
                    camera.targetOrbitDist = std::clamp(radius * 2.35f, 0.65f, 24.0f);
                    camera.focusDistance = camera.targetOrbitDist;
                    camera.markMoved();
                }

                if (ImGui::Button("Duplicate", ImVec2(thirdW, 29.0f))) {
                    f32 spanX = std::max(0.55f, (sel.localBoundsMax.x - sel.localBoundsMin.x) * sel.scale * 1.15f);
                    int dup = scene.duplicatePlacedAsset(selectedPlacedAsset, camera.right() * spanX);
                    if (dup >= 0) {
                        selectedPlacedAsset = dup;
                        actions.sceneMutated = true;
                    }
                }
                ImGui::SameLine();
                ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.20f, 0.20f, 1.0f));
                if (ImGui::Button("Delete", ImVec2(thirdW, 29.0f))) {
                    scene.removePlacedAsset(selectedPlacedAsset);
                    selectedPlacedAsset = std::min(selectedPlacedAsset, static_cast<int>(scene.placedAssets().size()) - 1);
                    actions.sceneMutated = true;
                }
                ImGui::PopStyleColor();
                ImGui::SameLine();
                if (ImGui::Button("Clear All", ImVec2(thirdW, 29.0f))) {
                    scene.clearPlacedAssets();
                    selectedPlacedAsset = -1;
                    actions.sceneMutated = true;
                }
            }
        }

        if (!spawnerStatusMsg.empty()) {
            ImGui::TextWrapped("%s", spawnerStatusMsg.c_str());
        }
    }

    if (tool==Lighting) {
        label("Lighting animation");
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
        label("Atmosphere");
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
        label("Material override");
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
        modifiers.drawLightingControls(scene,camera,settings,actions);
        if (modifiers.lightStudy != LightStudyMode::Off || modifiers.mood != AtmosphereMood::SceneDefault) {
            if (ImGui::Button("Reset Kino Look to Scene Default", ImVec2(fullW, 29.0f))) {
                modifiers.resetAll(scene, camera, physics, settings, actions);
            }
        }
    }
    if (tool==Lens) {
        label("Focal length and exposure");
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
        ImGui::SetNextItemWidth(fullW - 123.0f);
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

        if (ImGui::Button("Portrait preset    50 mm  f/1.6", ImVec2(fullW, 29.0f))) {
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

        label("Tone and sensor");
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

    }
    if (tool==Effects) {
        label("Weather and depth of field");
        ImGui::SetNextItemWidth(fullW);
        ImGui::SliderFloat("##RainWet", &settings.rainWetness, 0.0f, 1.0f, "Rain Wetness %.2f");
        if (settings.rainWetness > 0.01f) {
            ImGui::SetNextItemWidth(fullW);
            ImGui::SliderFloat("##Puddles", &settings.puddleCoverage, 0.0f, 1.0f, "Puddle Coverage %.2f");
        }
        ImGui::SetNextItemWidth(fullW);
        ImGui::SliderFloat("##RainFall", &settings.rainIntensity, 0.0f, 1.0f, "Falling Rain %.2f");
        ImGui::SetNextItemWidth(fullW);
        ImGui::SliderFloat("##Caustics", &settings.waterCausticsStrength, 0.0f, 1.0f, "Water Caustics %.2f");
        ImGui::Checkbox("GPU Fire & Embers", &settings.fireParticlesEnabled);
        ImGui::SameLine();
        if (ImGui::Checkbox("Bokeh DoF", &settings.dofEnabled)) camera.markMoved();
        if (settings.dofEnabled) {
            f32 prevFStop = camera.fStop;
            ImGui::SetNextItemWidth(halfW);
            if (ImGui::SliderFloat("##DofFStop", &camera.fStop, 1.2f, 16.0f, "f/%.1f")) {
                camera.markMoved();
                f32 ratio = prevFStop / std::max(0.5f, camera.fStop);
                camera.shutterSpeedInv = std::clamp(camera.shutterSpeedInv * ratio * ratio, 1.0f, 32000.0f);
            }
            ImGui::SameLine();
            ImGui::SetNextItemWidth(halfW);
            if (ImGui::SliderFloat("##DofFocus", &camera.focusDistance, 0.5f, 25.0f, "Focus %.1fm"))
                camera.markMoved();
        }
        ImGui::Separator();
        label("Physics");
        if (ImGui::Button("Drop 100 Glass", ImVec2(halfW, 29.0f))) {
            modifiers.spawnCrystalBalls(scene, camera, 100, false, actions);
        }
        ImGui::SameLine();
        if (ImGui::Button("Drop 1,000 Glass", ImVec2(halfW, 29.0f))) {
            modifiers.spawnCrystalBalls(scene, camera, 1000, false, actions);
        }
        if (ImGui::Button("Drop 150 Gems", ImVec2(halfW, 29.0f))) {
            modifiers.spawnCrystalBalls(scene, camera, 150, true, actions);
        }
        ImGui::SameLine();
        if (ImGui::Button("Explode Balls", ImVec2(halfW, 29.0f))) {
            modifiers.triggerExplosion(scene, camera, actions);
        }
        ImGui::Checkbox("Zero-G", &modifiers.zeroGravity);
        ImGui::SameLine();
        ImGui::Checkbox("Pause Phys", &physics.paused);
        if (scene.dynamicProjectileCount() > 0) {
            char clearLbl[64];
            std::snprintf(clearLbl, sizeof(clearLbl), "Clear %zu Balls", scene.dynamicProjectileCount());
            if (ImGui::Button(clearLbl, ImVec2(fullW, 29.0f))) {
                modifiers.clearBalls(scene, actions);
            }
        }

        ImGui::Separator();
        label("Fire effects");
        if (ImGui::Button("Fireball [1/B]", ImVec2(halfW, 29.0f))) {
            controller.castFireballRequested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Flame Jet [2/Q]", ImVec2(halfW, 29.0f))) {
            controller.castFlameJetRequested = true;
        }
        if (ImGui::Button("Fire Nova [3/X]", ImVec2(halfW, 29.0f))) {
            controller.castFireNovaRequested = true;
        }
        ImGui::SameLine();
        if (ImGui::Button("Fire Vortex [4/Z]", ImVec2(halfW, 29.0f))) {
            controller.castFireVortexRequested = true;
        }
        if (ImGui::Button("Spawn 4 Courtyard Braziers", ImVec2(fullW, 29.0f))) {
            scene.clearLightFixtures();
            scene.spawnFireBrazierFixture(glm::vec3( 3.4f, 0.0f,  2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
            scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f,  2.35f), glm::vec3(1.0f, 0.36f, 0.06f), 6500.0f);
            scene.spawnFireBrazierFixture(glm::vec3( 3.4f, 0.0f, -2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
            scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, -2.35f), glm::vec3(1.0f, 0.32f, 0.04f), 6500.0f);
            actions.sceneGeometryAdded = true;
        }
        if (ImGui::Button("Reset All Modifiers", ImVec2(fullW, 29.0f))) {
            modifiers.resetAll(scene, camera, physics, settings, actions);
        }
        ImGui::Separator();
    }

    if (tool==Render) {
        label("Render mode");
        if (control(-1,"Real-time",halfW,isRealtime) && !isRealtime) actions.setRenderMode=1;
        ImGui::SameLine();
        if (control(-2,"Reference",halfW,!isRealtime) && isRealtime) actions.setRenderMode=0;
        if (actions.setRenderMode>=0 && !debugMode) settings.debugView=DebugViewMode::Beauty;
        if (isRealtime) label("Upscaling and resolution");
        else ImGui::Text("%u accumulated samples",renderer.accumFrameCount()*settings.spp);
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
            label("Latency and frame rate");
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
        ImGui::Separator();
        if (ImGui::Button("Reload shaders    F5",{fullW,0})) actions.reloadShaders=true;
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
            ImGui::SetNextItemWidth(fullW);
            if (ImGui::Combo("##DebugView", &dbg, dbgNames, 7)) {
                settings.debugView = static_cast<DebugViewMode>(dbg);
                renderer.resetAccumulation();
            }
        }
        if(ImGui::CollapsingHeader("GPU timings")) {
            ImGui::TextWrapped("%s",renderer.context().deviceName().c_str());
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
        }
    }
    ImGui::End();

    // 3D Viewport Selected-Asset Gizmo Ring, Forward Heading Vector, Wireframe OBB & Placement HUD Banner
    if (tool==Assets && inspectorOpen) {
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
    }
}

} // namespace aether
