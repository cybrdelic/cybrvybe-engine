#include "editor/scene_modifiers.hpp"
#include "core/log.hpp"

#include <glm/gtc/constants.hpp>
#include <algorithm>
#include <cmath>

namespace aether {

namespace {

glm::vec3 sphericalSunDir(f32 azimuthDeg, f32 elevationDeg) {
    f32 az = glm::radians(azimuthDeg);
    f32 el = glm::radians(std::clamp(elevationDeg, -12.0f, 89.0f));
    f32 ce = std::cos(el);
    return glm::normalize(glm::vec3(std::cos(az) * ce, std::sin(el), std::sin(az) * ce));
}

f32 turbulentFlameFlicker(f32 t, f32 seed) {
    f32 w1 = std::sin(t * 7.3f + seed * 2.1f);
    f32 w2 = std::sin(t * 13.7f + seed * 4.7f) * 0.55f;
    f32 w3 = std::cos(t * 23.1f + seed * 7.3f) * 0.28f;
    return std::clamp(0.84f + 0.16f * (w1 + w2 + w3), 0.48f, 1.28f);
}

} // namespace

void SceneModifiers::onSceneLoaded(const Scene& scene, PhysicsWorld& physics) {
    m_baseEnv = scene.environment();
    inspectedMaterial = -1;
    m_baseDynLights = scene.dynamicLights();
    m_baseMaterials.clear();
    m_baseMaterials.reserve(scene.materials().size());
    for (const auto& m : scene.materials()) {
        m_baseMaterials.push_back(m.gpu);
    }
    m_hasBaseline = true;
    m_softboxesScaled = false;

    lightStudy = LightStudyMode::Off;
    studyPaused = false;
    studySpeed = 1.0f;
    mood = AtmosphereMood::SceneDefault;
    materialStudy = MaterialStudyMode::AuthoredPBR;
    zeroGravity = false;
    customSunOverride = false;
    m_studyTime = 0.0f;
    m_lastFastLightPhase = -1;

    physics.gravity = glm::vec3(0.0f, -9.81f, 0.0f);
    physics.paused = false;
    physics.grabbedEntity = INVALID_ENTITY;

    glm::vec3 sd = glm::normalize(m_baseEnv.sunDir);
    sunElevationDeg = glm::degrees(std::asin(std::clamp(sd.y, -1.0f, 1.0f)));
    sunAzimuthDeg = glm::degrees(std::atan2(sd.z, sd.x));
    fogDensity = m_baseEnv.fogDensity;
}

void SceneModifiers::rebaseLoadedMaterials(const Scene& previous, Scene& next) {
    // Keep only sliders explicitly edited since load. Texture handles and all
    // other fields must come from the incoming pack, even when indices change.
    auto old = std::move(m_baseMaterials);
    m_baseMaterials.clear();
    m_baseEnv = next.environment();
    m_baseDynLights = next.dynamicLights();
    int selected = -1;
    for (auto& m : next.materials()) {
        m_baseMaterials.push_back(m.gpu);
        for (size_t i = 0; i < old.size() && i < previous.materials().size(); ++i) {
            if (previous.materials()[i].name != m.name) continue;
            if (int(i) == inspectedMaterial) selected = int(m_baseMaterials.size()) - 1;
            const auto& edit = previous.materials()[i].gpu;
            const auto keep = [&](auto field) {
                if (old[i].*field != edit.*field) m.gpu.*field = edit.*field;
            };
            keep(&MaterialGPU::roughness); keep(&MaterialGPU::metallic);
            keep(&MaterialGPU::transmission); keep(&MaterialGPU::ior);
            keep(&MaterialGPU::flags); keep(&MaterialGPU::subsurfaceColor);
            keep(&MaterialGPU::normalStrength); keep(&MaterialGPU::clearcoat);
            keep(&MaterialGPU::clearcoatRoughness); keep(&MaterialGPU::sheen);
            keep(&MaterialGPU::anisotropy);
            break;
        }
    }
    inspectedMaterial = selected;
    auto& env = next.environment();
    const auto& prev = previous.environment();
    env.sunDir = prev.sunDir;
    env.sunColor = prev.sunColor;
    env.sunIntensity = prev.sunIntensity;
    env.skyTurbidity = prev.skyTurbidity;
    env.skyExposure = prev.skyExposure;
    env.envMapIntensity = prev.envMapIntensity;
    env.envMapRotationDeg = prev.envMapRotationDeg;
    env.cloudCover = prev.cloudCover;
    env.cloudOffset = prev.cloudOffset;
    env.cloudOpacity = prev.cloudOpacity;
    env.cloudScale = prev.cloudScale;
    env.fogDensity = prev.fogDensity;
    env.fogHeightFalloff = prev.fogHeightFalloff;
    env.godRayStrength = prev.godRayStrength;
    env.hgG = prev.hgG;
    next.markMaterialsDirty();
}

SceneModifiers::StageRigFrame SceneModifiers::computeStageRig(const Scene& scene, const PhysicalCamera& camera) const {
    StageRigFrame rig{};
    const ShowcaseSceneId sc = scene.activeShowcase();
    if (sc == ShowcaseSceneId::Sponza) {
        rig.center = glm::vec3(0.0f, 1.8f, 0.0f);
        rig.spanX = 6.4f;
        rig.spanZ = 2.6f;
        rig.ceilY = 6.8f;
    } else if (sc == ShowcaseSceneId::JungleRuins) {
        glm::vec3 fwd = camera.forward();
        glm::vec3 flatFwd(fwd.x, 0.0f, fwd.z);
        f32 len = glm::length(flatFwd);
        flatFwd = (len > 1e-4f) ? (flatFwd / len) : glm::vec3(-0.62f, 0.0f, -0.78f);
        rig.center = camera.position + flatFwd * 15.0f + glm::vec3(0.0f, 1.6f, 0.0f);
        rig.spanX = 11.0f;
        rig.spanZ = 8.5f;
        rig.ceilY = 12.5f;
    } else if (sc == ShowcaseSceneId::SpectrocityGems) {
        rig.center = glm::vec3(0.0f, 0.28f, 0.02f);
        rig.spanX = 1.45f;
        rig.spanZ = 1.15f;
        rig.ceilY = 2.15f;
    } else if (sc == ShowcaseSceneId::FirearmsStudio) {
        rig.center = camera.orbitTarget;
        rig.spanX = 1.85f;
        rig.spanZ = 1.35f;
        rig.ceilY = 2.45f;
    } else if (sc == ShowcaseSceneId::AutomotiveShowroom) {
        rig.center = camera.orbitTarget;
        rig.spanX = 6.2f;
        rig.spanZ = 4.6f;
        rig.ceilY = 6.6f;
    } else if (sc == ShowcaseSceneId::KinoDeakinsArchive) {
        rig.center = glm::vec3(0.0f, 1.55f, -3.20f);
        rig.spanX = 5.4f;
        rig.spanZ = 4.8f;
        rig.ceilY = 8.8f;
    } else if (sc == ShowcaseSceneId::KinoNoirRainAlley) {
        rig.center = glm::vec3(-0.55f, 1.05f, -1.80f);
        rig.spanX = 4.2f;
        rig.spanZ = 4.8f;
        rig.ceilY = 5.4f;
    } else if (sc == ShowcaseSceneId::KinoVenetianNoir) {
        rig.center = glm::vec3(-0.65f, 1.05f, -0.20f);
        rig.spanX = 2.4f;
        rig.spanZ = 2.6f;
        rig.ceilY = 3.2f;
    } else if (sc == ShowcaseSceneId::KinoFireSanctuary) {
        rig.center = glm::vec3(-1.10f, 1.45f, -0.06f);
        rig.spanX = 5.6f;
        rig.spanZ = 2.5f;
        rig.ceilY = 6.6f;
    } else {
        rig.center = m_baseEnv.defaultOrbitTarget;
        rig.spanX = 3.4f;
        rig.spanZ = 2.8f;
        rig.ceilY = 4.3f;
    }

    glm::vec3 toCenter = rig.center - camera.position;
    glm::vec3 flatF(toCenter.x, 0.0f, toCenter.z);
    f32 flatLen = glm::length(flatF);
    if (flatLen < 1e-3f) {
        glm::vec3 cf = camera.forward();
        flatF = glm::vec3(cf.x, 0.0f, cf.z);
        flatLen = glm::length(flatF);
    }
    rig.camFwdFlat = (flatLen > 1e-4f) ? (flatF / flatLen) : glm::vec3(0.0f, 0.0f, -1.0f);
    rig.camRightFlat = glm::normalize(glm::cross(rig.camFwdFlat, glm::vec3(0.0f, 1.0f, 0.0f)));

    // Physical EV100 + inverse-square stage-radius calibration so candela presets produce matched exposure across all 5 showcases
    const f32 ev100 = camera.computeManualEV100();
    const f32 evMult = std::clamp(std::exp2(ev100 - 8.0f), 0.25f, 180.0f);
    const f32 distRatio = rig.spanX / 6.0f;
    const f32 areaMult = std::clamp(distRatio * distRatio, 0.09f, 3.6f);
    rig.powerScale = evMult * areaMult;
    return rig;
}

void SceneModifiers::setStudioSoftboxScale(Scene& scene, f32 emissiveScale) {
    if (!m_hasBaseline) return;
    const ShowcaseSceneId sc = scene.activeShowcase();
    const bool isStudioStage = (sc == ShowcaseSceneId::AutomotiveShowroom
                             || sc == ShowcaseSceneId::SpectrocityGems
                             || sc == ShowcaseSceneId::FirearmsStudio
                             || sc == ShowcaseSceneId::Calibration);
    if (!isStudioStage && !m_softboxesScaled) return;

    auto& mats = scene.materials();
    const std::size_t n = std::min(mats.size(), m_baseMaterials.size());
    bool changed = false;
    for (std::size_t i = 0; i < n; ++i) {
        const auto& baseG = m_baseMaterials[i];
        if (baseG.emissive.w > 0.5f && glm::length(glm::vec3(baseG.emissive)) > 0.2f) {
            f32 desiredW = baseG.emissive.w * emissiveScale;
            if (std::abs(mats[i].gpu.emissive.w - desiredW) > 1e-3f) {
                mats[i].gpu.emissive = glm::vec4(glm::vec3(baseG.emissive), desiredW);
                changed = true;
            }
        }
    }
    m_softboxesScaled = (emissiveScale < 0.999f) && isStudioStage;
    if (changed) {
        scene.markMaterialsDirty();
        scene.rebuildEmissiveLights();
    }
}

void SceneModifiers::restoreBaselineEnvironment(Scene& scene) {
    if (!m_hasBaseline) return;
    scene.environment() = m_baseEnv;
    scene.clearDynamicLights();
    for (const auto& dl : m_baseDynLights) {
        if (scene.dynamicLights().size() < MAX_DYNAMIC_LIGHTS) {
            scene.dynamicLights().push_back(dl);
        }
    }
    setStudioSoftboxScale(scene, 1.0f);
    glm::vec3 sd = glm::normalize(m_baseEnv.sunDir);
    sunElevationDeg = glm::degrees(std::asin(std::clamp(sd.y, -1.0f, 1.0f)));
    sunAzimuthDeg = glm::degrees(std::atan2(sd.z, sd.x));
    fogDensity = m_baseEnv.fogDensity;
}

void SceneModifiers::restoreCleanLookSettings(PhysicalCamera& camera, RendererSettings& settings) const {
    settings.applyCleanPostFxPreset();
    settings.toneMapper = ToneMapperMode::AgX;
    settings.applySceneEnvironmentFX(m_baseEnv);
    camera.exposureCompensation = m_baseEnv.defaultExpComp;
}

void SceneModifiers::restoreBaselineMaterials(Scene& scene) {
    if (!m_hasBaseline) return;
    auto& mats = scene.materials();
    const std::size_t n = std::min(mats.size(), m_baseMaterials.size());
    for (std::size_t i = 0; i < n; ++i) {
        mats[i].gpu = m_baseMaterials[i];
    }
    scene.markMaterialsDirty();
    if (m_softboxesScaled) {
        m_softboxesScaled = false;
        scene.rebuildEmissiveLights();
    }
}

glm::vec3 SceneModifiers::computeDropOrigin(const Scene& scene, const PhysicalCamera& camera, f32 heightLift) const {
    if (scene.activeShowcase() == ShowcaseSceneId::Sponza) {
        return glm::vec3(-1.0f, 1.4f + heightLift, 0.0f);
    }
    glm::vec3 fwd = camera.forward();
    glm::vec3 flatFwd(fwd.x, 0.0f, fwd.z);
    f32 len = glm::length(flatFwd);
    flatFwd = (len > 1e-4f) ? (flatFwd / len) : glm::vec3(0.0f, 0.0f, -1.0f);
    glm::vec3 origin = camera.position + flatFwd * 3.8f;
    origin.y = std::max(camera.position.y + 0.6f, m_baseEnv.defaultOrbitTarget.y + 1.0f) + heightLift;
    return origin;
}

void SceneModifiers::spawnCrystalBalls(Scene& scene, const PhysicalCamera& camera,
                                       int count, bool rainbowMix, EngineActions& actions) {
    if (count <= 0) return;
    if (static_cast<int>(scene.dynamicProjectileCount()) + count > 1500) {
        scene.clearDynamicProjectiles();
    }
    const std::size_t prevMeshCount = scene.meshes().size();
    scene.ensureProjectileAssets();
    const bool addedNewMesh = (scene.meshes().size() != prevMeshCount);

    if (m_hasBaseline && scene.materials().size() > m_baseMaterials.size()) {
        for (std::size_t i = m_baseMaterials.size(); i < scene.materials().size(); ++i) {
            m_baseMaterials.push_back(scene.materials()[i].gpu);
        }
    }

    const u32 gemMats[6] = {
        scene.glassBallMaterialId(),
        scene.emeraldGlassMaterialId(),
        scene.sapphireGlassMaterialId(),
        scene.amberGlassMaterialId(),
        scene.goldBallMaterialId(),
        scene.emissiveBallMaterialId()
    };

    const bool bigPile = (count >= 500);
    const int nx = bigPile ? 10 : (count >= 120 ? 6 : 5);
    const int nz = bigPile ? 10 : (count >= 120 ? 5 : 5);
    const f32 rad = bigPile ? 0.135f : 0.155f;
    const f32 spacing = rad * 2.18f;
    const glm::vec3 center = bigPile
        ? computeDropOrigin(scene, camera, 1.15f)
        : computeDropOrigin(scene, camera, 0.55f);

    int spawned = 0;
    for (int i = 0; i < count; ++i) {
        int ix = i % nx;
        int iz = (i / nx) % nz;
        int iy = i / (nx * nz);

        u32 h = static_cast<u32>(i * 747796405u + 2891336453u);
        h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
        f32 jx = (static_cast<f32>((h) & 255u) / 255.0f - 0.5f) * (rad * 0.42f);
        f32 jz = (static_cast<f32>((h >> 8u) & 255u) / 255.0f - 0.5f) * (rad * 0.42f);
        f32 jy = (static_cast<f32>((h >> 16u) & 255u) / 255.0f) * (rad * 0.35f);

        glm::vec3 pos(
            center.x + (static_cast<f32>(ix) - 0.5f * static_cast<f32>(nx - 1)) * spacing + jx,
            center.y + static_cast<f32>(iy) * spacing + jy,
            center.z + (static_cast<f32>(iz) - 0.5f * static_cast<f32>(nz - 1)) * spacing + jz
        );
        glm::vec3 vel(jx * 2.4f, -0.35f - 0.12f * static_cast<f32>(iy), jz * 2.4f);

        u32 matId = scene.glassBallMaterialId();
        if (rainbowMix) {
            int pick = static_cast<int>((h >> 20u) % 20u);
            if (pick < 7)       matId = gemMats[0];
            else if (pick < 10) matId = gemMats[1];
            else if (pick < 13) matId = gemMats[2];
            else if (pick < 16) matId = gemMats[3];
            else if (pick < 18) matId = gemMats[4];
            else                matId = gemMats[5];
        }
        scene.spawnPhysicsSphere(pos, vel, rad, matId, bigPile ? 0.55f : 0.85f);
        ++spawned;
    }

    if (addedNewMesh) {
        actions.sceneGeometryAdded = true;
    }
    actions.sceneMutated = true;
    AETHER_INFO("Modifiers", "Spawned %d %s physics spheres (total active: %zu)",
        spawned, rainbowMix ? "rainbow crystal/gem" : "optical crystal glass",
        scene.dynamicProjectileCount());
}

void SceneModifiers::clearBalls(Scene& scene, EngineActions& actions) {
    scene.clearDynamicProjectiles();
    actions.sceneMutated = true;
    AETHER_INFO("Modifiers", "Cleared spawned physics spheres.");
}

void SceneModifiers::triggerExplosion(Scene& scene, const PhysicalCamera& camera, EngineActions& actions) {
    auto& reg = scene.registry();
    auto view = reg.view<RigidBody>();
    glm::vec3 centroid(0.0f);
    int dynCount = 0;
    for (Entity e : view) {
        if (!reg.has<Transform>(e)) continue;
        const auto& rb = reg.get<RigidBody>(e);
        if (rb.isStatic) continue;
        centroid += reg.get<Transform>(e).position;
        ++dynCount;
    }
    if (dynCount == 0) return;
    centroid /= static_cast<f32>(dynCount);
    centroid.y -= 0.45f;

    int affected = 0;
    for (Entity e : view) {
        if (!reg.has<Transform>(e)) continue;
        auto& rb = reg.get<RigidBody>(e);
        if (rb.isStatic) continue;
        glm::vec3 p = reg.get<Transform>(e).position;
        glm::vec3 diff = p - centroid;
        f32 dist = glm::length(diff);
        glm::vec3 dir = (dist > 0.05f) ? (diff / dist) : glm::normalize(glm::vec3(0.1f, 1.0f, 0.1f));
        f32 strength = std::clamp(11.5f / (0.65f + dist * 0.45f), 4.0f, 14.0f);
        rb.velocity += dir * strength + glm::vec3(0.0f, 3.2f, 0.0f);
        rb.angularVelocity += glm::cross(dir, glm::vec3(0.0f, 1.0f, 0.0f)) * 8.0f;
        ++affected;
    }
    (void)camera;
    actions.sceneMutated = true;
    AETHER_INFO("Modifiers", "Applied radial explosion impulse to %d physics bodies.", affected);
}

void SceneModifiers::applyAtmosphereMood(Scene& scene, PhysicalCamera& camera, RendererSettings& settings,
                                         AtmosphereMood newMood, EngineActions& actions) {
    mood = newMood;
    customSunOverride = false;
    restoreBaselineEnvironment(scene);
    restoreCleanLookSettings(camera, settings);

    auto& env = scene.environment();
    const StageRigFrame rig = computeStageRig(scene, camera);
    const glm::vec3 c = rig.center;
    const f32 sx = rig.spanX;
    const f32 sz = rig.spanZ;
    const f32 cy = rig.ceilY;
    const f32 pwr = rig.powerScale;
    const f32 reach = std::max(16.0f, sx * 4.5f);
    const f32 baseSun = (m_baseEnv.sunIntensity > 1000.0f) ? m_baseEnv.sunIntensity : 38000.0f;
    const f32 baseSky = (m_baseEnv.skyExposure > 0.05f) ? m_baseEnv.skyExposure : 1.0f;

    switch (mood) {
        case AtmosphereMood::SceneDefault:
            break;

        case AtmosphereMood::DeakinsGoldenDust: {
            // Roger Deakins (Blade Runner 2049): True 30:1 chiaroscuro — blazing golden backlight aimed toward lens, zero front fill!
            setStudioSoftboxScale(scene, 0.015f);
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.03f;
            env.sunDir = glm::normalize(rig.camFwdFlat * 0.78f - rig.camRightFlat * 0.34f + glm::vec3(0.0f, 0.52f, 0.0f));
            env.sunColor = glm::vec3(1.0f, 0.48f, 0.12f);
            env.sunIntensity = baseSun * 1.18f;
            env.skyTurbidity = 6.8f;
            env.skyExposure = baseSky * 0.055f;
            env.fogDensity = 0.030f;
            env.fogHeightFalloff = 0.12f;
            env.godRayStrength = 1.0f;
            env.hgG = 0.86f;
            settings.volumetricEnabled = true;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = 0.12f;
            settings.colorTint = -0.02f;
            settings.colorContrast = 1.18f;
            settings.colorSaturation = 1.08f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.26f;
            settings.bloomStrength = 0.022f;
            scene.clearDynamicLights();
            // Single razor 3/4-rear golden architectural key slicing forward toward the camera (zero opposing wash!)
            glm::vec3 backKey = c + rig.camFwdFlat * (sz * 1.15f) - rig.camRightFlat * (sx * 0.48f) + glm::vec3(0.0f, cy * 0.96f, 0.0f);
            scene.addSpotLight(backKey, (c - glm::vec3(0.0f, 0.45f, 0.0f)) - backKey,
                               glm::vec3(1.0f, 0.50f, 0.14f), 195000.0f * pwr, 8.5f, 19.5f, 0.09f, reach * 1.25f);
            break;
        }

        case AtmosphereMood::FincherRainNoir: {
            // David Fincher / Gordon Willis (Se7en / Zodiac): Ink-black negative fill + single top-down sodium pool + faint steel-cyan rim
            setStudioSoftboxScale(scene, 0.015f);
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.015f;
            env.sunDir = glm::normalize(rig.camFwdFlat * 0.72f + rig.camRightFlat * 0.40f + glm::vec3(0.0f, 0.56f, 0.0f));
            env.sunColor = glm::vec3(0.32f, 0.56f, 0.92f);
            env.sunIntensity = baseSun * 0.025f;
            env.skyExposure = baseSky * 0.014f;
            env.fogDensity = 0.020f;
            env.fogHeightFalloff = 0.18f;
            env.godRayStrength = 0.95f;
            env.hgG = 0.82f;
            settings.volumetricEnabled = true;
            settings.rainWetness = 0.92f;
            settings.puddleCoverage = 0.72f;
            settings.rainIntensity = 0.38f;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = -0.05f;
            settings.colorTint = -0.03f;
            settings.colorContrast = 1.20f;
            settings.colorSaturation = 0.84f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.30f;
            settings.filmGrainEnabled = true;
            settings.filmGrainStrength = 0.009f;
            scene.clearDynamicLights();
            // Gordon Willis overhead streetlamp pool dropping nearly straight down + subtle distant cold alley rim
            glm::vec3 topPool = c - rig.camRightFlat * (sx * 0.16f) + glm::vec3(0.0f, cy * 0.92f, 0.0f);
            scene.addSpotLight(topPool, (c - rig.camRightFlat * (sx * 0.10f) - glm::vec3(0.0f, 0.9f, 0.0f)) - topPool,
                               glm::vec3(1.0f, 0.64f, 0.24f), 145000.0f * pwr, 10.5f, 24.0f, 0.08f, reach);
            glm::vec3 backRim = c + rig.camFwdFlat * (sz * 1.25f) + rig.camRightFlat * (sx * 0.62f) + glm::vec3(0.0f, cy * 0.70f, 0.0f);
            scene.addSpotLight(backRim, c - backRim,
                               glm::vec3(0.28f, 0.72f, 0.96f), 42000.0f * pwr, 11.0f, 25.0f, 0.09f, reach);
            break;
        }

        case AtmosphereMood::BladeRunnerCyberStorm: {
            // Ridley Scott / Jordan Cronenweth Midnight Storm: Blazing cyan 3/4-backlight beam vs low crimson-amber wet-puddle kicker
            setStudioSoftboxScale(scene, 0.015f);
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.012f;
            env.sunDir = glm::normalize(rig.camFwdFlat * 0.80f + glm::vec3(0.0f, 0.60f, 0.0f));
            env.sunColor = glm::vec3(0.18f, 0.45f, 1.0f);
            env.sunIntensity = baseSun * 0.018f;
            env.skyExposure = baseSky * 0.012f;
            env.fogDensity = 0.025f;
            env.fogHeightFalloff = 0.16f;
            env.godRayStrength = 1.0f;
            env.hgG = 0.85f;
            settings.volumetricEnabled = true;
            settings.rainWetness = 0.96f;
            settings.puddleCoverage = 0.78f;
            settings.rainIntensity = 0.78f;
            settings.lensFlareEnabled = true;
            settings.lensFlareStrength = 0.22f;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = -0.04f;
            settings.colorContrast = 1.18f;
            settings.colorSaturation = 1.14f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.24f;
            scene.clearDynamicLights();
            glm::vec3 cyanShaft = c + rig.camFwdFlat * (sz * 1.20f) + rig.camRightFlat * (sx * 0.52f) + glm::vec3(0.0f, cy * 0.94f, 0.0f);
            scene.addSpotLight(cyanShaft, (c - glm::vec3(0.0f, 0.5f, 0.0f)) - cyanShaft,
                               glm::vec3(0.06f, 0.90f, 1.0f), 175000.0f * pwr, 9.5f, 21.0f, 0.08f, reach * 1.2f);
            // Low raking crimson/sodium puddle practical on opposite rear flank (preserves dark front silhouette!)
            glm::vec3 neonLow = c + rig.camFwdFlat * (sz * 0.45f) - rig.camRightFlat * (sx * 0.78f) + glm::vec3(0.0f, 0.45f, 0.0f);
            scene.addSpotLight(neonLow, (c - glm::vec3(0.0f, 0.65f, 0.0f)) - neonLow,
                               glm::vec3(1.0f, 0.08f, 0.36f), 64000.0f * pwr, 14.0f, 32.0f, 0.12f, reach * 0.9f);
            break;
        }

        case AtmosphereMood::WongKarWaiNight: {
            // Christopher Doyle / Wong Kar-Wai (In the Mood for Love): Lush emerald-jade corridor shaft vs single warm crimson/tungsten doorway
            setStudioSoftboxScale(scene, 0.015f);
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.015f;
            env.sunDir = glm::normalize(rig.camFwdFlat * 0.75f - rig.camRightFlat * 0.42f + glm::vec3(0.0f, 0.50f, 0.0f));
            env.sunColor = glm::vec3(0.10f, 0.85f, 0.48f);
            env.sunIntensity = baseSun * 0.018f;
            env.skyExposure = baseSky * 0.014f;
            env.fogDensity = 0.020f;
            env.fogHeightFalloff = 0.20f;
            env.godRayStrength = 0.95f;
            env.hgG = 0.80f;
            settings.volumetricEnabled = true;
            settings.rainWetness = 0.68f;
            settings.puddleCoverage = 0.50f;
            settings.bloomStrength = 0.026f;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = 0.06f;
            settings.colorTint = -0.04f;
            settings.colorContrast = 1.20f;
            settings.colorSaturation = 1.22f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.28f;
            settings.filmGrainEnabled = true;
            settings.filmGrainStrength = 0.011f;
            scene.clearDynamicLights();
            glm::vec3 jadeBack = c + rig.camFwdFlat * (sz * 1.05f) - rig.camRightFlat * (sx * 0.55f) + glm::vec3(0.0f, cy * 0.82f, 0.0f);
            scene.addSpotLight(jadeBack, c - jadeBack, glm::vec3(0.06f, 0.94f, 0.44f), 125000.0f * pwr, 11.5f, 26.0f, 0.10f, reach);
            glm::vec3 crimSide = c + rig.camFwdFlat * (sz * 0.30f) + rig.camRightFlat * (sx * 0.72f) + glm::vec3(0.0f, 0.95f, 0.0f);
            scene.addSpotLight(crimSide, (c - glm::vec3(0.0f, 0.35f, 0.0f)) - crimSide,
                               glm::vec3(1.0f, 0.16f, 0.14f), 58000.0f * pwr, 13.0f, 28.0f, 0.12f, reach * 0.85f);
            break;
        }

        case AtmosphereMood::VilleneuveArrakis: {
            // Denis Villeneuve / Greig Fraser (Dune): brutalist desert dust-glare & desaturated bleach-bypass contrast
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.55f;
            env.sunDir = sphericalSunDir(-112.0f, 42.0f);
            env.sunColor = glm::vec3(1.0f, 0.84f, 0.60f);
            env.sunIntensity = baseSun * 1.32f;
            env.skyTurbidity = 7.2f;
            env.skyExposure = baseSky * 0.82f;
            env.fogDensity = 0.022f;
            env.fogHeightFalloff = 0.10f;
            env.godRayStrength = 0.92f;
            env.hgG = 0.82f;
            settings.volumetricEnabled = true;
            settings.toneMapper = ToneMapperMode::ACES;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = 0.09f;
            settings.colorContrast = 1.20f;
            settings.colorSaturation = 0.72f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.18f;
            break;
        }

        case AtmosphereMood::KubrickCandlelight: {
            // Stanley Kubrick (Barry Lyndon 50mm f/0.7) & Gordon Willis (The Godfather): pitch-black hall + single warm 1900K table/candelabra cluster
            setStudioSoftboxScale(scene, 0.008f);
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.005f;
            env.sunDir = sphericalSunDir(-90.0f, 20.0f);
            env.sunColor = glm::vec3(0.42f, 0.54f, 0.88f);
            env.sunIntensity = baseSun * 0.004f;
            env.skyExposure = baseSky * 0.004f;
            env.fogDensity = 0.012f;
            env.fogHeightFalloff = 0.22f;
            settings.volumetricEnabled = true;
            settings.bloomStrength = 0.028f;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = 0.12f;
            settings.colorContrast = 1.16f;
            settings.colorSaturation = 1.08f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.34f;
            scene.clearDynamicLights();
            // Gordon Willis overhead Godfather practical pool + localized asymmetric beeswax candelabra cluster (other half plunges into velvet black!)
            glm::vec3 topGodfather = c + glm::vec3(0.0f, cy * 0.86f, 0.0f);
            scene.addSpotLight(topGodfather, glm::vec3(0.0f, -1.0f, 0.0f),
                               glm::vec3(1.0f, 0.54f, 0.16f), 115000.0f * pwr, 9.5f, 21.0f, 0.07f, reach);
            glm::vec3 candCluster = c - rig.camRightFlat * (sx * 0.34f) + rig.camFwdFlat * (sz * 0.18f);
            scene.addPointLight(candCluster + glm::vec3( 0.00f, 0.25f, 0.00f), glm::vec3(1.0f, 0.46f, 0.10f), 18500.0f * pwr, 0.05f, reach * 0.7f);
            scene.addPointLight(candCluster + glm::vec3( 0.18f, 0.34f, 0.14f), glm::vec3(1.0f, 0.54f, 0.15f), 13500.0f * pwr, 0.05f, reach * 0.7f);
            break;
        }

        case AtmosphereMood::MannSodiumNight: {
            // Michael Mann (Collateral / Thief): Raking behind-side urban sodium freeway lamp across damp asphalt + cool mercury edge rim
            setStudioSoftboxScale(scene, 0.015f);
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.02f;
            env.sunDir = glm::normalize(rig.camFwdFlat * 0.82f + rig.camRightFlat * 0.38f + glm::vec3(0.0f, 0.42f, 0.0f));
            env.sunColor = glm::vec3(1.0f, 0.52f, 0.12f);
            env.sunIntensity = baseSun * 0.025f;
            env.skyTurbidity = 5.8f;
            env.skyExposure = baseSky * 0.028f;
            env.fogDensity = 0.016f;
            env.fogHeightFalloff = 0.18f;
            env.godRayStrength = 0.92f;
            env.hgG = 0.82f;
            settings.volumetricEnabled = true;
            settings.rainWetness = 0.55f;
            settings.puddleCoverage = 0.42f;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = 0.04f;
            settings.colorTint = 0.02f;
            settings.colorContrast = 1.16f;
            settings.colorSaturation = 1.06f;
            settings.filmGrainEnabled = true;
            settings.filmGrainStrength = 0.012f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.24f;
            scene.clearDynamicLights();
            glm::vec3 sodiumRake = c + rig.camFwdFlat * (sz * 1.15f) + rig.camRightFlat * (sx * 0.68f) + glm::vec3(0.0f, cy * 0.76f, 0.0f);
            scene.addSpotLight(sodiumRake, (c - glm::vec3(0.0f, 0.45f, 0.0f)) - sodiumRake,
                               glm::vec3(1.0f, 0.52f, 0.12f), 155000.0f * pwr, 11.5f, 26.0f, 0.10f, reach * 1.15f);
            glm::vec3 mercuryRim = c - rig.camRightFlat * (sx * 0.75f) + glm::vec3(0.0f, cy * 0.62f, 0.0f);
            scene.addSpotLight(mercuryRim, c - mercuryRim,
                               glm::vec3(0.62f, 0.86f, 1.0f), 34000.0f * pwr, 13.0f, 28.0f, 0.10f, reach);
            break;
        }

        case AtmosphereMood::TarkovskyStalkerMist: {
            // Andrei Tarkovsky (Stalker / Nostalghia): poetic damp morning mist, soft zenith sky, muted sepia-sage film stock
            env.envMapAutoPeakDir = false;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.65f;
            env.sunDir = sphericalSunDir(-82.0f, 52.0f);
            env.sunColor = glm::vec3(0.94f, 0.96f, 0.90f);
            env.sunIntensity = baseSun * 0.30f;
            env.skyTurbidity = 4.4f;
            env.skyExposure = baseSky * 1.05f;
            env.fogDensity = 0.028f;
            env.fogHeightFalloff = 0.24f;
            env.godRayStrength = 0.85f;
            env.hgG = 0.72f;
            settings.volumetricEnabled = true;
            settings.rainWetness = 0.58f;
            settings.puddleCoverage = 0.62f;
            settings.colorGradingEnabled = true;
            settings.colorTemperature = 0.03f;
            settings.colorTint = -0.04f;
            settings.colorContrast = 1.08f;
            settings.colorSaturation = 0.68f;
            settings.vignetteEnabled = true;
            settings.vignetteStrength = 0.20f;
            break;
        }

        case AtmosphereMood::GoldenHour:
            env.envMapAutoPeakDir = false;
            env.sunDir = sphericalSunDir(-142.0f, 16.0f);
            env.sunColor = glm::vec3(1.0f, 0.68f, 0.38f);
            env.sunIntensity = baseSun * 0.95f;
            env.skyExposure = baseSky * 0.72f;
            env.fogDensity = std::max(0.020f, m_baseEnv.fogDensity);
            env.fogHeightFalloff = 0.22f;
            env.hgG = 0.74f;
            settings.volumetricEnabled = true;
            break;

        case AtmosphereMood::HeavyGodRays:
            env.envMapAutoPeakDir = false;
            env.sunDir = sphericalSunDir(-120.0f, 34.0f);
            env.sunColor = glm::vec3(1.0f, 0.90f, 0.76f);
            env.sunIntensity = baseSun * 1.15f;
            env.skyExposure = baseSky * 0.90f;
            env.fogDensity = 0.036f;
            env.fogHeightFalloff = 0.16f;
            env.hgG = 0.80f;
            env.godRayStrength = 0.95f;
            settings.volumetricEnabled = true;
            break;

        case AtmosphereMood::OvercastSoftbox:
            env.envMapAutoPeakDir = false;
            env.sunDir = sphericalSunDir(-90.0f, 74.0f);
            env.sunColor = glm::vec3(0.92f, 0.95f, 1.0f);
            env.sunIntensity = baseSun * 0.18f;
            env.skyExposure = baseSky * 1.35f;
            env.fogDensity = 0.010f;
            break;
    }

    glm::vec3 sd = glm::normalize(env.sunDir);
    sunElevationDeg = glm::degrees(std::asin(std::clamp(sd.y, -1.0f, 1.0f)));
    sunAzimuthDeg = glm::degrees(std::atan2(sd.z, sd.x));
    fogDensity = env.fogDensity;
    actions.sceneMutated = true;
}

void SceneModifiers::applyMaterialStudy(Scene& scene, MaterialStudyMode newMode, EngineActions& actions) {
    const bool hadDimmedSoftboxes = m_softboxesScaled;
    materialStudy = newMode;
    restoreBaselineMaterials(scene);
    if (hadDimmedSoftboxes) {
        setStudioSoftboxScale(scene, 0.04f);
    }
    if (newMode == MaterialStudyMode::AuthoredPBR) {
        actions.sceneMutated = true;
        return;
    }

    auto& mats = scene.materials();
    for (std::size_t i = 0; i < mats.size(); ++i) {
        auto& g = mats[i].gpu;
        if (m_baseMaterials[i].emissive.w > 0.5f && glm::length(glm::vec3(m_baseMaterials[i].emissive)) > 0.2f) continue;
        const bool isAlphaCutout = (g.gltfAlphaMode >= 2u) || (g.baseColor.a > 0.001f && g.baseColor.a < 0.999f) || (g.baseColor.a < -0.001f);

        if (newMode == MaterialStudyMode::ClayWhiteGI) {
            g.baseColor = glm::vec4(0.70f, 0.70f, 0.69f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 0.0f;
            g.roughness = 0.86f;
            g.clearcoat = 0.0f;
            g.transmission = 0.0f;
            g.subsurfaceColor.w = 0.0f;
            g.sheen = 0.0f;
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::ChromeMirror) {
            g.baseColor = glm::vec4(0.92f, 0.93f, 0.96f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 1.0f;
            g.roughness = 0.07f;
            g.clearcoat = 0.0f;
            g.transmission = 0.0f;
            g.subsurfaceColor.w = 0.0f;
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::BrushedGold) {
            g.baseColor = glm::vec4(0.95f, 0.76f, 0.34f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 1.0f;
            g.roughness = 0.16f;
            g.anisotropy = 0.55f;
            g.clearcoat = 0.0f;
            g.transmission = 0.0f;
            g.subsurfaceColor.w = 0.0f;
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::WetObsidian) {
            g.baseColor = glm::vec4(0.08f, 0.09f, 0.11f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 0.0f;
            g.roughness = 0.28f;
            g.clearcoat = 1.0f;
            g.clearcoatRoughness = 0.04f;
            g.transmission = 0.0f;
            g.subsurfaceColor.w = 0.0f;
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::SubsurfaceJade) {
            g.baseColor = glm::vec4(0.20f, 0.66f, 0.45f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 0.0f;
            g.roughness = 0.22f;
            g.clearcoat = 0.35f;
            g.clearcoatRoughness = 0.06f;
            g.transmission = 0.0f;
            g.subsurfaceColor = glm::vec4(0.16f, 0.86f, 0.44f, 0.88f);
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::SatinTitanium) {
            g.baseColor = glm::vec4(0.54f, 0.56f, 0.60f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 0.94f;
            g.roughness = 0.24f;
            g.anisotropy = 0.68f;
            g.clearcoat = 0.0f;
            g.transmission = 0.0f;
            g.subsurfaceColor.w = 0.0f;
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::CrimsonClearcoat) {
            g.baseColor = glm::vec4(0.56f, 0.024f, 0.045f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 0.32f;
            g.roughness = 0.26f;
            g.clearcoat = 1.0f;
            g.clearcoatRoughness = 0.018f;
            g.transmission = 0.0f;
            g.subsurfaceColor.w = 0.0f;
            g.proceduralType = 0u;
        }
    }
    scene.markMaterialsDirty();
    actions.sceneMutated = true;
}

void SceneModifiers::setLightStudy(Scene& scene, PhysicalCamera& camera, RendererSettings& settings,
                                   LightStudyMode newMode, EngineActions& actions) {
    // Always re-anchor to the active AtmosphereMood baseline first so switching between Light Studies never leaks stale fog/rain/softbox state!
    applyAtmosphereMood(scene, camera, settings, mood, actions);

    lightStudy = newMode;
    m_studyTime = 0.0f;
    m_lastFastLightPhase = -1;
    studyPaused = false;

    if (newMode == LightStudyMode::Off) {
        return;
    }

    auto& env = scene.environment();
    switch (newMode) {
        case LightStudyMode::DeakinsChiaroscuro:
            setStudioSoftboxScale(scene, 0.04f);
            env.fogDensity = std::max(env.fogDensity, 0.024f);
            env.fogHeightFalloff = 0.16f;
            env.godRayStrength = 1.0f;
            env.hgG = 0.85f;
            settings.volumetricEnabled = true;
            break;
        case LightStudyMode::HeliSearchlightChase:
            setStudioSoftboxScale(scene, 0.03f);
            env.fogDensity = std::max(env.fogDensity, 0.022f);
            env.fogHeightFalloff = 0.18f;
            env.godRayStrength = 1.0f;
            env.hgG = 0.84f;
            settings.volumetricEnabled = true;
            settings.rainWetness = std::max(settings.rainWetness, 0.82f);
            settings.puddleCoverage = 0.64f;
            break;
        case LightStudyMode::ThunderstormLightning:
            setStudioSoftboxScale(scene, 0.03f);
            env.fogDensity = std::max(env.fogDensity, 0.018f);
            env.fogHeightFalloff = 0.16f;
            env.godRayStrength = 0.95f;
            env.hgG = 0.80f;
            settings.volumetricEnabled = true;
            settings.rainWetness = std::max(settings.rainWetness, 0.92f);
            settings.puddleCoverage = 0.72f;
            settings.rainIntensity = std::max(settings.rainIntensity, 0.65f);
            break;
        case LightStudyMode::PassingTrainSlats:
        case LightStudyMode::WongKarWaiNeon:
        case LightStudyMode::CathedralTorchProcession:
        case LightStudyMode::SuspiriaGialloGels:
            setStudioSoftboxScale(scene, 0.04f);
            env.fogDensity = std::max(env.fogDensity, 0.018f);
            env.fogHeightFalloff = 0.20f;
            env.godRayStrength = 0.95f;
            env.hgG = 0.80f;
            settings.volumetricEnabled = true;
            break;
        case LightStudyMode::SweepingNeonSpots:
        case LightStudyMode::FireflySwarm:
            setStudioSoftboxScale(scene, 0.08f);
            env.sunIntensity = std::min(m_baseEnv.sunIntensity, 12000.0f);
            env.skyExposure = std::min(m_baseEnv.skyExposure, 0.18f);
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.12f;
            break;
        default:
            break;
    }
    fogDensity = env.fogDensity;
    actions.sceneMutated = true;
}

void SceneModifiers::applyManualSunAndFog(Scene& scene, RendererSettings& settings, EngineActions& actions) {
    customSunOverride = true;
    auto& env = scene.environment();
    env.envMapAutoPeakDir = false;
    env.sunDir = sphericalSunDir(sunAzimuthDeg, sunElevationDeg);
    env.fogDensity = fogDensity;
    if (fogDensity > 0.004f) settings.volumetricEnabled = true;
    actions.sceneMutated = true;
}

void SceneModifiers::resetAll(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
                              RendererSettings& settings, EngineActions& actions) {
    lightStudy = LightStudyMode::Off;
    studyPaused = false;
    studySpeed = 1.0f;
    mood = AtmosphereMood::SceneDefault;
    materialStudy = MaterialStudyMode::AuthoredPBR;
    zeroGravity = false;
    customSunOverride = false;
    m_studyTime = 0.0f;
    m_lastFastLightPhase = -1;

    physics.gravity = glm::vec3(0.0f, -9.81f, 0.0f);
    physics.paused = false;
    physics.grabbedEntity = INVALID_ENTITY;

    scene.clearDynamicProjectiles();
    restoreBaselineMaterials(scene);
    restoreBaselineEnvironment(scene);
    restoreCleanLookSettings(camera, settings);

    actions.sceneMutated = true;
    AETHER_INFO("Modifiers", "Reset all scene modifiers to authored scene baseline.");
}

bool SceneModifiers::update(Scene& scene, const PhysicalCamera& camera, PhysicsWorld& physics,
                            RendererSettings& settings, f32 dt, EngineActions& actions) {
    (void)settings;
    (void)actions;
    physics.gravity = zeroGravity ? glm::vec3(0.0f) : glm::vec3(0.0f, -9.81f, 0.0f);

    if (lightStudy == LightStudyMode::Off || !m_hasBaseline) {
        return false;
    }

    if (!studyPaused) {
        m_studyTime += std::min(dt, 0.05f) * studySpeed;
    }

    auto& env = scene.environment();
    const StageRigFrame rig = computeStageRig(scene, camera);
    const glm::vec3 center = rig.center;
    const f32 sx = rig.spanX;
    const f32 sz = rig.spanZ;
    const f32 cy = rig.ceilY;
    const f32 pwr = rig.powerScale;
    const f32 reach = std::max(16.0f, sx * 4.5f);

    const f32 baseSun = (m_baseEnv.sunIntensity > 1000.0f) ? m_baseEnv.sunIntensity : 38000.0f;
    const f32 baseSky = (m_baseEnv.skyExposure > 0.05f) ? m_baseEnv.skyExposure : 1.0f;

    if (lightStudy == LightStudyMode::SunSweep180) {
        env.envMapAutoPeakDir = false;
        f32 cyc = std::fmod(m_studyTime / 12.0f, 1.0f);
        f32 az = -175.0f + cyc * 350.0f;
        f32 el = 10.0f + 62.0f * std::sin(cyc * glm::pi<f32>());
        env.sunDir = sphericalSunDir(az, el);
        f32 warmT = 1.0f - std::clamp((el - 10.0f) / 38.0f, 0.0f, 1.0f);
        env.sunColor = glm::mix(m_baseEnv.sunColor, glm::vec3(1.0f, 0.62f, 0.32f), warmT);
        env.sunIntensity = baseSun * (0.55f + 0.55f * std::sin(cyc * glm::pi<f32>()));
        env.skyExposure = baseSky * (0.45f + 0.65f * std::sin(cyc * glm::pi<f32>()));
        env.envMapIntensity = m_baseEnv.envMapIntensity * (0.45f + 0.65f * std::sin(cyc * glm::pi<f32>()));
        sunAzimuthDeg = az;
        sunElevationDeg = el;
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::FastLightWhipCuts) {
        env.envMapAutoPeakDir = false;
        f32 t = std::fmod(m_studyTime, 6.0f);
        scene.clearDynamicLights();
        if (t < 2.0f) {
            f32 u = t / 2.0f;
            f32 az = -160.0f + u * 300.0f;
            f32 el = 16.0f + 56.0f * std::sin(u * glm::pi<f32>());
            env.sunDir = sphericalSunDir(az, el);
            env.sunColor = glm::mix(glm::vec3(1.0f, 0.72f, 0.44f), glm::vec3(1.0f, 0.96f, 0.90f), std::sin(u * glm::pi<f32>()));
            env.sunIntensity = baseSun * 1.05f;
            env.skyExposure = baseSky;
            env.envMapIntensity = m_baseEnv.envMapIntensity;
            sunAzimuthDeg = az;
            sunElevationDeg = el;
            m_lastFastLightPhase = 0;
        } else if (t < 4.0f) {
            int cutIdx = std::clamp(static_cast<int>((t - 2.0f) / 0.5f), 0, 3);
            static const f32 cutAz[4] = { -35.0f, 145.0f, -135.0f, 35.0f };
            static const f32 cutEl[4] = {  58.0f,  26.0f,   44.0f, 18.0f };
            static const glm::vec3 cutCol[4] = {
                {1.0f, 0.95f, 0.88f}, {1.0f, 0.72f, 0.42f},
                {0.92f, 0.96f, 1.0f}, {1.0f, 0.58f, 0.30f}
            };
            env.sunDir = sphericalSunDir(cutAz[cutIdx], cutEl[cutIdx]);
            env.sunColor = cutCol[cutIdx];
            env.sunIntensity = baseSun * 1.08f;
            env.skyExposure = baseSky;
            env.envMapIntensity = m_baseEnv.envMapIntensity;
            sunAzimuthDeg = cutAz[cutIdx];
            sunElevationDeg = cutEl[cutIdx];
            m_lastFastLightPhase = 1 + cutIdx;
        } else {
            f32 u = (t - 4.0f) / 2.0f;
            env.sunDir = sphericalSunDir(25.0f, 18.0f);
            env.sunIntensity = baseSun * 0.03f;
            env.skyExposure = baseSky * 0.06f;
            env.envMapIntensity = m_baseEnv.envMapIntensity * 0.05f;
            f32 ang = u * glm::two_pi<f32>() * 1.5f;
            scene.addPointLight(center + glm::vec3(std::cos(ang) * sx * 0.70f, 1.9f + 0.7f * std::sin(ang * 2.0f), std::sin(ang) * sz * 0.90f),
                                glm::vec3(1.0f, 0.35f, 0.08f), 16000.0f * pwr, 0.14f, reach);
            scene.addPointLight(center + glm::vec3(-std::cos(ang) * sx * 0.70f, 2.2f + 0.6f * std::cos(ang * 2.0f), -std::sin(ang) * sz * 0.90f),
                                glm::vec3(0.06f, 0.88f, 1.0f), 16000.0f * pwr, 0.14f, reach);
            scene.addPointLight(center + glm::vec3(std::sin(ang * 1.3f) * sx * 0.60f, cy * 0.52f, std::cos(ang * 1.3f) * sz * 1.1f),
                                glm::vec3(1.0f, 0.12f, 0.68f), 14000.0f * pwr, 0.14f, reach);
            m_lastFastLightPhase = 5;
        }
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::DeakinsChiaroscuro) {
        // Roger Deakins Wallace Archive Chiaroscuro: Twin razor-narrow golden-amber backlight blades behind the subject sweeping toward the lens (zero front fill!)
        env.envMapAutoPeakDir = false;
        f32 t = m_studyTime;
        f32 sweep = std::sin(t * 0.28f);
        env.sunDir = glm::normalize(rig.camFwdFlat * 0.82f + rig.camRightFlat * (0.42f * sweep) + glm::vec3(0.0f, 0.44f, 0.0f));
        env.sunColor = glm::vec3(1.0f, 0.48f, 0.12f);
        env.sunIntensity = baseSun * 0.14f;
        env.skyTurbidity = 6.4f;
        env.skyExposure = baseSky * 0.025f;
        env.envMapIntensity = m_baseEnv.envMapIntensity * 0.02f;
        glm::vec3 sd = env.sunDir;
        sunElevationDeg = glm::degrees(std::asin(std::clamp(sd.y, -1.0f, 1.0f)));
        sunAzimuthDeg = glm::degrees(std::atan2(sd.z, sd.x));

        scene.clearDynamicLights();
        for (int i = 0; i < 2; ++i) {
            f32 fi = static_cast<f32>(i);
            f32 phase = t * (0.36f + 0.11f * fi) + fi * 2.15f;
            f32 causticPulse = 0.82f + 0.18f * std::sin(t * 2.4f + fi * 1.9f);
            glm::vec3 origin = center + rig.camFwdFlat * (sz * 1.28f)
                             + rig.camRightFlat * ((fi == 0 ? -0.58f : 0.58f) * sx)
                             + glm::vec3(0.0f, cy * 1.02f, 0.0f);
            glm::vec3 target = center + rig.camRightFlat * (std::sin(phase) * sx * 0.62f)
                             - rig.camFwdFlat * (sz * 0.25f)
                             + glm::vec3(0.0f, -0.75f, 0.0f);
            glm::vec3 bladeCol = (i == 0) ? glm::vec3(1.0f, 0.52f, 0.14f) : glm::vec3(1.0f, 0.40f, 0.08f);
            scene.addSpotLight(origin, target - origin, bladeCol, 225000.0f * pwr * causticPulse, 6.5f, 14.8f, 0.07f, reach * 1.35f);
        }
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::HeliSearchlightChase) {
        // High-altitude 6500K xenon helicopter searchlight executing search-and-lock sweeps + distant red/blue alley cruiser strobes
        env.envMapAutoPeakDir = false;
        env.sunDir = sphericalSunDir(48.0f, 28.0f);
        env.sunColor = glm::vec3(0.32f, 0.50f, 0.95f);
        env.sunIntensity = baseSun * 0.015f;
        env.skyExposure = baseSky * 0.018f;
        env.envMapIntensity = m_baseEnv.envMapIntensity * 0.02f;

        scene.clearDynamicLights();
        f32 t = m_studyTime;
        // Nonlinear search-and-dwell motion (lingers on targets before whipping to next sector)
        f32 s1 = t * 0.72f;
        f32 sweepX = std::sin(s1) + 0.28f * std::sin(3.0f * s1);
        f32 sweepZ = std::cos(s1 * 0.83f) + 0.22f * std::cos(2.4f * s1);
        glm::vec3 heliPos = center + glm::vec3(std::cos(t * 0.24f) * sx * 0.45f, cy * 1.45f, std::sin(t * 0.24f) * sz * 0.55f);
        glm::vec3 aimTgt  = center + glm::vec3(sweepX * sx * 0.65f, -0.65f, sweepZ * sz * 0.75f);
        scene.addSpotLight(heliPos, aimTgt - heliPos, glm::vec3(0.88f, 0.95f, 1.0f), 265000.0f * pwr, 6.8f, 15.5f, 0.07f, reach * 1.5f);

        // Asymmetric double-pulse police cruiser bounce strobes at the ends of the alley/courtyard
        f32 strobeCyc = std::fmod(t * 2.4f, 1.0f);
        f32 redPulse  = ((strobeCyc < 0.09f) || (strobeCyc > 0.15f && strobeCyc < 0.24f)) ? 1.0f : 0.08f;
        f32 bluePulse = ((strobeCyc > 0.50f && strobeCyc < 0.59f) || (strobeCyc > 0.65f && strobeCyc < 0.74f)) ? 1.0f : 0.08f;
        scene.addPointLight(center + glm::vec3(-sx * 0.92f, 0.85f,  sz * 0.40f), glm::vec3(1.0f, 0.06f, 0.08f), 24000.0f * pwr * redPulse,  0.16f, reach);
        scene.addPointLight(center + glm::vec3( sx * 0.92f, 0.85f, -sz * 0.40f), glm::vec3(0.06f, 0.32f, 1.0f), 24000.0f * pwr * bluePulse, 0.16f, reach);
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::ThunderstormLightning) {
        // Multi-stroke forked lightning discharge envelope (stepped leader -> main return stroke -> restrike -> cloud sheet afterglow) + warm lantern
        env.envMapAutoPeakDir = false;
        f32 t = m_studyTime;
        const f32 period = 3.0f;
        int boltIdx = static_cast<int>(std::floor(t / period));
        f32 localT = t - static_cast<f32>(boltIdx) * period;

        static const f32 boltAz[5] = { -136.0f, 44.0f, -32.0f, 148.0f, -86.0f };
        static const f32 boltEl[5] = {   46.0f, 38.0f,  54.0f,  34.0f,  48.0f };
        int bi = ((boltIdx % 5) + 5) % 5;

        f32 flash = 0.0f;
        if (localT >= 0.10f && localT < 0.15f) {
            flash = 0.26f; // stepped leader pre-ionization
        } else if (localT >= 0.17f && localT < 0.24f) {
            flash = 1.48f; // blinding 7800K main return stroke
        } else if (localT >= 0.24f && localT < 0.29f) {
            flash = 0.20f; // inter-stroke dip
        } else if (localT >= 0.29f && localT < 0.36f) {
            flash = 1.08f; // secondary dart-leader restrike
        } else if (localT >= 0.36f && localT < 1.05f) {
            flash = 0.42f * std::exp(-(localT - 0.36f) * 5.2f); // upper-cloud sheet reverberation
        }

        env.sunDir = sphericalSunDir(boltAz[bi], boltEl[bi]);
        env.sunColor = glm::mix(glm::vec3(0.42f, 0.56f, 0.92f), glm::vec3(0.80f, 0.90f, 1.0f), std::clamp(flash, 0.0f, 1.0f));
        env.sunIntensity = baseSun * (0.015f + 1.42f * flash);
        env.skyExposure = baseSky * (0.022f + 0.88f * flash);
        env.envMapIntensity = m_baseEnv.envMapIntensity * (0.025f + 0.85f * flash);
        sunAzimuthDeg = boltAz[bi];
        sunElevationDeg = boltEl[bi];

        scene.clearDynamicLights();
        f32 flick = turbulentFlameFlicker(t, 1.7f);
        scene.addPointLight(center + glm::vec3(-sx * 0.52f, 0.65f, sz * 0.42f),
                            glm::vec3(1.0f, 0.48f, 0.12f), 11500.0f * pwr * flick, 0.10f, reach * 0.7f);
        scene.addPointLight(center + glm::vec3( sx * 0.52f, 0.65f, -sz * 0.42f),
                            glm::vec3(1.0f, 0.52f, 0.15f),  9500.0f * pwr * turbulentFlameFlicker(t, 4.3f), 0.10f, reach * 0.7f);
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::PassingTrainSlats) {
        // Kinetic neo-noir elevated subway / passing night-train car windows racing across the architecture
        env.envMapAutoPeakDir = false;
        env.sunDir = sphericalSunDir(-60.0f, 24.0f);
        env.sunColor = glm::vec3(0.35f, 0.52f, 0.92f);
        env.sunIntensity = baseSun * 0.018f;
        env.skyExposure = baseSky * 0.022f;
        env.envMapIntensity = m_baseEnv.envMapIntensity * 0.025f;

        scene.clearDynamicLights();
        f32 t = m_studyTime;
        // 4.2-second train pass cycle (3.1s rapid window parade + 1.1s moody sodium platform interval)
        f32 cyc = std::fmod(t, 4.2f);
        if (cyc < 3.2f) {
            f32 trainProgress = cyc / 3.2f; // 0 -> 1
            const int numCars = 6;
            const f32 windowSpacing = sx * 0.48f;
            const f32 headX = -sx * 1.4f + trainProgress * (sx * 2.8f + numCars * windowSpacing);
            f32 clatter = 0.90f + 0.10f * std::sin(t * 38.0f);
            for (int w = 0; w < numCars; ++w) {
                f32 wx = headX - static_cast<f32>(w) * windowSpacing;
                if (std::abs(wx) > sx * 1.65f) continue;
                f32 edgeEnv = 1.0f - std::clamp((std::abs(wx) - sx * 1.05f) / (sx * 0.60f), 0.0f, 1.0f);
                glm::vec3 winOrigin = center + glm::vec3(wx * 0.55f, cy * 0.72f, -sz * 1.35f);
                glm::vec3 winTarget = center + glm::vec3(wx, -0.45f, sz * 0.85f);
                glm::vec3 carCol = (w == 2 || w == 5)
                    ? glm::vec3(0.76f, 0.92f, 1.0f)   // fluorescent transit car
                    : glm::vec3(1.0f, 0.70f, 0.32f);  // warm tungsten passenger car
                scene.addSpotLight(winOrigin, winTarget - winOrigin, carCol,
                                   108000.0f * pwr * edgeEnv * clatter, 7.5f, 17.0f, 0.09f, reach * 1.2f);
            }
        }
        // Persistent distant sodium platform lamp
        scene.addPointLight(center + glm::vec3(sx * 0.78f, 1.6f, sz * 0.55f),
                            glm::vec3(1.0f, 0.50f, 0.12f), 8500.0f * pwr, 0.16f, reach * 0.85f);
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::WongKarWaiNeon) {
        // Christopher Doyle / Wong Kar-Wai slow-drifting emerald-jade, arterial-crimson, and warm amber neon pulse
        env.envMapAutoPeakDir = false;
        env.sunDir = sphericalSunDir(-75.0f, 22.0f);
        env.sunColor = glm::vec3(0.16f, 0.80f, 0.48f);
        env.sunIntensity = baseSun * 0.02f;
        env.skyExposure = baseSky * 0.02f;
        env.envMapIntensity = m_baseEnv.envMapIntensity * 0.02f;

        scene.clearDynamicLights();
        f32 t = m_studyTime;
        glm::vec3 jadeOrig = center + glm::vec3(-sx * 0.45f, cy * 0.82f, sz * 0.55f);
        glm::vec3 jadeTgt  = center + glm::vec3(std::sin(t * 0.48f) * sx * 0.55f, -0.5f, std::cos(t * 0.37f) * sz * 0.50f);
        scene.addSpotLight(jadeOrig, jadeTgt - jadeOrig, glm::vec3(0.06f, 0.94f, 0.46f),
                           96000.0f * pwr * (0.82f + 0.18f * std::sin(t * 1.3f)), 14.0f, 30.0f, 0.12f, reach);

        glm::vec3 crimOrig = center + glm::vec3(sx * 0.48f, cy * 0.78f, -sz * 0.55f);
        glm::vec3 crimTgt  = center + glm::vec3(-std::sin(t * 0.41f) * sx * 0.55f, -0.4f, -std::cos(t * 0.52f) * sz * 0.50f);
        scene.addSpotLight(crimOrig, crimTgt - crimOrig, glm::vec3(1.0f, 0.08f, 0.22f),
                           98000.0f * pwr * (0.82f + 0.18f * std::cos(t * 1.1f)), 14.0f, 30.0f, 0.12f, reach);

        // Drifting warm tungsten taxi/alley practicals
        scene.addPointLight(center + glm::vec3(std::cos(t * 0.62f) * sx * 0.72f, 1.1f, std::sin(t * 0.45f) * sz * 0.65f),
                            glm::vec3(1.0f, 0.62f, 0.16f), 16500.0f * pwr, 0.14f, reach * 0.85f);
        scene.addPointLight(center + glm::vec3(-std::cos(t * 0.55f) * sx * 0.68f, 2.0f, -std::sin(t * 0.62f) * sz * 0.60f),
                            glm::vec3(0.08f, 0.88f, 0.52f), 13500.0f * pwr, 0.14f, reach * 0.85f);
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::CathedralTorchProcession) {
        // Double-aisle procession of 10 organically flickering 2000K flame torches marching slowly through deep twilight
        env.envMapAutoPeakDir = false;
        env.sunDir = sphericalSunDir(-105.0f, 26.0f);
        env.sunColor = glm::vec3(0.32f, 0.46f, 0.88f);
        env.sunIntensity = baseSun * 0.012f;
        env.skyExposure = baseSky * 0.014f;
        env.envMapIntensity = m_baseEnv.envMapIntensity * 0.015f;

        scene.clearDynamicLights();
        f32 t = m_studyTime;
        for (int i = 0; i < 10; ++i) {
            f32 fi = static_cast<f32>(i);
            int lane = i & 1;
            f32 rowFrac = std::fmod(static_cast<f32>(i / 2) * 0.20f + t * 0.065f, 1.0f);
            // Smooth fade-in/out at aisle ends so torches enter and exit seamlessly without popping
            f32 endFade = std::sin(rowFrac * glm::pi<f32>());
            endFade = std::clamp(endFade * 2.2f, 0.0f, 1.0f);

            f32 x = glm::mix(-sx * 1.05f, sx * 1.05f, rowFrac);
            f32 z = (lane == 0 ? -1.0f : 1.0f) * sz * 0.52f;
            f32 flick = turbulentFlameFlicker(t, fi * 1.91f);
            glm::vec3 flameJitter(
                0.035f * std::sin(t * 11.0f + fi * 3.1f),
                0.045f * std::cos(t * 14.5f + fi * 2.3f),
                0.035f * std::cos(t * 9.8f + fi * 4.7f)
            );
            glm::vec3 flameCol = glm::mix(glm::vec3(1.0f, 0.36f, 0.06f), glm::vec3(1.0f, 0.56f, 0.16f),
                                          std::clamp((flick - 0.55f) * 1.4f, 0.0f, 1.0f));
            scene.addPointLight(center + glm::vec3(x, -0.35f, z) + flameJitter,
                                flameCol, 13500.0f * pwr * flick * endFade, 0.08f, reach * 0.75f);
        }
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::SuspiriaGialloGels) {
        // Dario Argento Suspiria (1977) / Nicolas Winding Refn: 2 opposing razor-edged Technicolor primary gel blades (zero muddy white mix!)
        env.envMapAutoPeakDir = false;
        env.sunDir = sphericalSunDir(0.0f, 20.0f);
        env.sunIntensity = baseSun * 0.004f;
        env.skyExposure = baseSky * 0.004f;
        env.envMapIntensity = m_baseEnv.envMapIntensity * 0.005f;

        scene.clearDynamicLights();
        f32 t = m_studyTime;
        f32 a = t * 0.38f;
        // Dominant Blood-Scarlet 3/4-rear backlight shaft
        glm::vec3 redOrig = center + rig.camFwdFlat * (sz * 1.18f) + rig.camRightFlat * (std::cos(a) * sx * 0.65f) + glm::vec3(0.0f, cy * 0.92f, 0.0f);
        glm::vec3 redTgt  = center - rig.camRightFlat * (std::cos(a) * sx * 0.25f) + glm::vec3(0.0f, -0.55f, 0.0f);
        scene.addSpotLight(redOrig, redTgt - redOrig, glm::vec3(1.00f, 0.02f, 0.10f), 195000.0f * pwr, 8.5f, 19.0f, 0.08f, reach * 1.25f);

        // Counter-raking Electric-Cobalt edge blade
        glm::vec3 blueOrig = center + rig.camFwdFlat * (sz * 0.35f) - rig.camRightFlat * (sx * 0.92f) + glm::vec3(0.0f, cy * 0.72f, 0.0f);
        glm::vec3 blueTgt  = center + rig.camRightFlat * (std::sin(a * 0.8f) * sx * 0.35f) + glm::vec3(0.0f, -0.45f, 0.0f);
        scene.addSpotLight(blueOrig, blueTgt - blueOrig, glm::vec3(0.03f, 0.20f, 1.00f), 115000.0f * pwr, 9.5f, 21.0f, 0.08f, reach * 1.15f);
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::SweepingNeonSpots) {
        scene.clearDynamicLights();
        f32 t = m_studyTime;
        glm::vec3 targetA = center + glm::vec3(std::sin(t * 1.1f) * sx * 0.78f, -0.4f, std::cos(t * 0.85f) * sz * 0.95f);
        glm::vec3 posA    = center + glm::vec3(sx * 0.45f, cy * 0.85f, -sz * 0.82f);
        scene.addSpotLight(posA, targetA - posA, glm::vec3(0.06f, 0.92f, 1.0f), 72000.0f * pwr, 14.0f, 28.0f, 0.08f, reach);

        glm::vec3 targetB = center + glm::vec3(-std::sin(t * 0.95f) * sx * 0.78f, -0.3f, -std::cos(t * 1.15f) * sz * 0.95f);
        glm::vec3 posB    = center + glm::vec3(-sx * 0.45f, cy * 0.85f, sz * 0.82f);
        scene.addSpotLight(posB, targetB - posB, glm::vec3(1.0f, 0.10f, 0.65f), 72000.0f * pwr, 14.0f, 28.0f, 0.08f, reach);

        scene.addPointLight(center + glm::vec3(std::sin(t * 0.75f) * sx * 0.95f, 1.4f,  sz * 1.1f), glm::vec3(1.0f, 0.55f, 0.08f), 11500.0f * pwr, 0.12f, reach * 0.85f);
        scene.addPointLight(center + glm::vec3(-std::sin(t * 0.75f) * sx * 0.95f, 1.4f, -sz * 1.1f), glm::vec3(0.45f, 0.22f, 1.0f), 11500.0f * pwr, 0.12f, reach * 0.85f);
        scene.addPointLight(center + glm::vec3(std::cos(t * 1.4f) * sx * 0.50f, 0.6f + 0.8f * std::sin(t * 2.1f), std::sin(t * 1.4f) * sz * 0.70f),
                            glm::vec3(0.10f, 1.0f, 0.55f), 10500.0f * pwr, 0.10f, reach * 0.8f);
        scene.addPointLight(center + glm::vec3(-sx * 0.90f + std::sin(t * 0.9f) * sx * 0.22f, 1.6f, std::cos(t * 1.2f) * sz * 0.55f),
                            glm::vec3(1.0f, 0.82f, 0.28f), 10500.0f * pwr, 0.12f, reach * 0.8f);
        return !studyPaused;
    }

    if (lightStudy == LightStudyMode::FireflySwarm) {
        scene.clearDynamicLights();
        f32 t = m_studyTime;
        static const glm::vec3 palette[6] = {
            {1.0f, 0.72f, 0.22f}, {0.15f, 0.95f, 1.0f}, {1.0f, 0.24f, 0.62f},
            {0.35f, 1.0f, 0.42f}, {0.65f, 0.32f, 1.0f}, {1.0f, 0.45f, 0.12f}
        };
        for (int i = 0; i < 20; ++i) {
            f32 fi = static_cast<f32>(i);
            f32 ph = fi * 0.93f;
            f32 spd = 0.55f + 0.18f * std::sin(fi * 1.7f);
            f32 x = std::sin(t * spd + ph) * sx * (0.68f + 0.38f * std::cos(fi * 0.8f));
            f32 y = -0.35f + (cy * 0.48f) * (0.5f + 0.5f * std::sin(t * (spd * 1.3f) + fi * 2.1f));
            f32 z = std::cos(t * (spd * 0.85f) + ph * 1.4f) * sz * (0.75f + 0.55f * std::sin(fi * 1.3f));
            f32 pulse = 0.65f + 0.35f * std::sin(t * 3.4f + fi * 1.9f);
            scene.addPointLight(center + glm::vec3(x, y, z), palette[i % 6], 4800.0f * pwr * pulse, 0.07f, reach * 0.65f);
        }
        return !studyPaused;
    }

    return false;
}

} // namespace aether
