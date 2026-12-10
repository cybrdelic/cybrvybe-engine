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

} // namespace

void SceneModifiers::onSceneLoaded(const Scene& scene, PhysicsWorld& physics) {
    m_baseEnv = scene.environment();
    m_baseDynLights = scene.dynamicLights();
    m_baseMaterials.clear();
    m_baseMaterials.reserve(scene.materials().size());
    for (const auto& m : scene.materials()) {
        m_baseMaterials.push_back(m.gpu);
    }
    m_hasBaseline = true;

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

void SceneModifiers::restoreBaselineEnvironment(Scene& scene) {
    if (!m_hasBaseline) return;
    scene.environment() = m_baseEnv;
    scene.clearDynamicLights();
    for (const auto& dl : m_baseDynLights) {
        if (scene.dynamicLights().size() < MAX_DYNAMIC_LIGHTS) {
            scene.dynamicLights().push_back(dl);
        }
    }
    glm::vec3 sd = glm::normalize(m_baseEnv.sunDir);
    sunElevationDeg = glm::degrees(std::asin(std::clamp(sd.y, -1.0f, 1.0f)));
    sunAzimuthDeg = glm::degrees(std::atan2(sd.z, sd.x));
    fogDensity = m_baseEnv.fogDensity;
}

void SceneModifiers::restoreBaselineMaterials(Scene& scene) {
    if (!m_hasBaseline) return;
    auto& mats = scene.materials();
    const std::size_t n = std::min(mats.size(), m_baseMaterials.size());
    for (std::size_t i = 0; i < n; ++i) {
        mats[i].gpu = m_baseMaterials[i];
    }
    scene.markMaterialsDirty();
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
    // Prevent accidental multi-click pileups > 1,500 spheres (keeps interactive FPS smooth)
    if (static_cast<int>(scene.dynamicProjectileCount()) + count > 1500) {
        scene.clearDynamicProjectiles();
    }
    const std::size_t prevMeshCount = scene.meshes().size();
    scene.ensureProjectileAssets();
    const bool addedNewMesh = (scene.meshes().size() != prevMeshCount);

    // Keep material baseline synced if projectile materials were lazily added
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
            // Mix crystal crown glass (35%), emerald/sapphire/amber gems (45%), mirror gold (12%), glowing orb (8%)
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
        actions.sceneGeometryAdded = true; // only rebuild BLAS once when projectile sphere mesh is first created
    }
    actions.sceneMutated = true;
    AETHER_INFO("Modifiers", "Spawned %d %s physics spheres (total active: %zu)",
        spawned, rainbowMix ? "rainbow crystal/gem" : "optical crystal glass",
        scene.dynamicProjectileCount());
}

void SceneModifiers::clearBalls(Scene& scene, EngineActions& actions) {
    scene.clearDynamicProjectiles();
    // Do NOT set sceneGeometryAdded here: removing instances only needs automatic per-frame TLAS update (0 ms, no BLAS rebuild!)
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
    centroid.y -= 0.45f; // bias slightly below pile center for upward fountain burst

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

void SceneModifiers::applyAtmosphereMood(Scene& scene, RendererSettings& settings,
                                         AtmosphereMood newMood, EngineActions& actions) {
    mood = newMood;
    customSunOverride = false;
    restoreBaselineEnvironment(scene);
    auto& env = scene.environment();
    glm::vec3 center = m_baseEnv.defaultOrbitTarget;
    const f32 baseSun = (m_baseEnv.sunIntensity > 1000.0f) ? m_baseEnv.sunIntensity : 38000.0f;
    const f32 baseSky = (m_baseEnv.skyExposure > 0.05f) ? m_baseEnv.skyExposure : 1.0f;

    switch (mood) {
        case AtmosphereMood::SceneDefault:
            break;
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
        case AtmosphereMood::CyberNight:
            env.envMapAutoPeakDir = false;
            env.sunDir = sphericalSunDir(45.0f, 24.0f);
            env.sunColor = glm::vec3(0.38f, 0.56f, 1.0f);
            env.sunIntensity = baseSun * 0.04f;
            env.skyExposure = baseSky * 0.03f;
            env.fogDensity = 0.024f;
            env.fogHeightFalloff = 0.28f;
            env.hgG = 0.68f;
            settings.volumetricEnabled = true;
            scene.clearDynamicLights();
            scene.addPointLight(center + glm::vec3( 2.8f, 2.3f,  1.6f), glm::vec3(0.05f, 0.92f, 1.0f), 11500.0f, 0.14f, 26.0f);
            scene.addPointLight(center + glm::vec3(-2.6f, 2.3f, -1.6f), glm::vec3(1.0f, 0.10f, 0.62f), 11500.0f, 0.14f, 26.0f);
            scene.addPointLight(center + glm::vec3(-5.5f, 1.6f,  0.0f), glm::vec3(1.0f, 0.52f, 0.08f),  9000.0f, 0.16f, 24.0f);
            scene.addPointLight(center + glm::vec3( 5.0f, 2.0f, -3.2f), glm::vec3(0.55f, 0.20f, 1.0f),  8500.0f, 0.14f, 22.0f);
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
    materialStudy = newMode;
    restoreBaselineMaterials(scene);
    if (newMode == MaterialStudyMode::AuthoredPBR) {
        actions.sceneMutated = true;
        return;
    }

    auto& mats = scene.materials();
    for (std::size_t i = 0; i < mats.size(); ++i) {
        auto& g = mats[i].gpu;
        // Preserve emissive light sources & alpha-masked cutouts' alpha channel so foliage never turns into solid cards
        if (g.emissive.w > 0.5f && glm::length(glm::vec3(g.emissive)) > 0.2f) continue;
        const bool isAlphaCutout = (g.gltfAlphaMode >= 2u) || (g.baseColor.a > 0.001f && g.baseColor.a < 0.999f) || (g.baseColor.a < -0.001f);

        if (newMode == MaterialStudyMode::ClayWhiteGI) {
            g.baseColor = glm::vec4(0.70f, 0.70f, 0.69f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 0.0f;
            g.roughness = 0.86f;
            g.clearcoat = 0.0f;
            g.transmission = 0.0f;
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
            g.proceduralType = 0u;
        } else if (newMode == MaterialStudyMode::BrushedGold) {
            g.baseColor = glm::vec4(0.95f, 0.76f, 0.34f, g.baseColor.a);
            if (!isAlphaCutout) g.albedoTex = -1;
            g.mrTex = -1;
            g.metallic = 1.0f;
            g.roughness = 0.16f;
            g.clearcoat = 0.0f;
            g.transmission = 0.0f;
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
            g.proceduralType = 0u;
        }
    }
    scene.markMaterialsDirty();
    actions.sceneMutated = true;
}

void SceneModifiers::setLightStudy(Scene& scene, RendererSettings& settings,
                                   LightStudyMode newMode, EngineActions& actions) {
    lightStudy = newMode;
    m_studyTime = 0.0f;
    m_lastFastLightPhase = -1;
    studyPaused = false;

    if (newMode == LightStudyMode::Off) {
        applyAtmosphereMood(scene, settings, mood, actions);
        return;
    }
    if (newMode == LightStudyMode::SweepingNeonSpots || newMode == LightStudyMode::FireflySwarm) {
        // Dim the sun slightly so sweeping neon/firefly lights pop vividly
        auto& env = scene.environment();
        env.sunIntensity = std::min(m_baseEnv.sunIntensity, 14000.0f);
        env.skyExposure = std::min(m_baseEnv.skyExposure, 0.22f);
    }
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

void SceneModifiers::resetAll(Scene& scene, PhysicsWorld& physics,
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
    settings.volumetricEnabled = (m_baseEnv.fogDensity > 0.004f);

    actions.sceneMutated = true;
    AETHER_INFO("Modifiers", "Reset all scene modifiers to authored scene baseline.");
}

bool SceneModifiers::update(Scene& scene, const PhysicalCamera& camera, PhysicsWorld& physics,
                            RendererSettings& settings, f32 dt, EngineActions& actions) {
    (void)camera;
    (void)settings;
    physics.gravity = zeroGravity ? glm::vec3(0.0f) : glm::vec3(0.0f, -9.81f, 0.0f);

    if (lightStudy == LightStudyMode::Off || !m_hasBaseline) {
        return false;
    }

    if (!studyPaused) {
        m_studyTime += std::min(dt, 0.05f) * studySpeed;
    }

    auto& env = scene.environment();
    glm::vec3 center = m_baseEnv.defaultOrbitTarget;
    if (scene.activeShowcase() == ShowcaseSceneId::Sponza) {
        center = glm::vec3(0.0f, 1.8f, 0.0f);
    }

    const f32 baseSun = (m_baseEnv.sunIntensity > 1000.0f) ? m_baseEnv.sunIntensity : 38000.0f;
    const f32 baseSky = (m_baseEnv.skyExposure > 0.05f) ? m_baseEnv.skyExposure : 1.0f;

    if (lightStudy == LightStudyMode::SunSweep180) {
        // Continuous 180-degree sun orbit across the sky (12-second cycle, exposure-matched to scene baseline!)
        env.envMapAutoPeakDir = false;
        f32 cyc = std::fmod(m_studyTime / 12.0f, 1.0f);
        f32 az = -175.0f + cyc * 350.0f;
        f32 el = 10.0f + 62.0f * std::sin(cyc * glm::pi<f32>());
        env.sunDir = sphericalSunDir(az, el);
        f32 warmT = 1.0f - std::clamp((el - 10.0f) / 38.0f, 0.0f, 1.0f);
        env.sunColor = glm::mix(m_baseEnv.sunColor, glm::vec3(1.0f, 0.62f, 0.32f), warmT);
        env.sunIntensity = baseSun * (0.55f + 0.55f * std::sin(cyc * glm::pi<f32>()));
        env.skyExposure = baseSky * (0.45f + 0.65f * std::sin(cyc * glm::pi<f32>()));
        sunAzimuthDeg = az;
        sunElevationDeg = el;
        actions.sceneMutated = true;
        return true;
    }

    if (lightStudy == LightStudyMode::FastLightWhipCuts) {
        // Live interactive 6-second loop matching the fast-lighting responsiveness showcase:
        // 0..2.0s: rapid 180-deg sun whip | 2.0..4.0s: 4 crisp instant 1-frame sun cuts | 4.0..6.0s: dusk + 3 dancing dynamic lights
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
            sunAzimuthDeg = cutAz[cutIdx];
            sunElevationDeg = cutEl[cutIdx];
            m_lastFastLightPhase = 1 + cutIdx;
        } else {
            f32 u = (t - 4.0f) / 2.0f;
            env.sunDir = sphericalSunDir(25.0f, 18.0f);
            env.sunIntensity = baseSun * 0.03f;
            env.skyExposure = baseSky * 0.06f;
            f32 ang = u * glm::two_pi<f32>() * 1.5f;
            scene.addPointLight(center + glm::vec3(std::cos(ang) * 4.5f, 1.9f + 0.7f * std::sin(ang * 2.0f), std::sin(ang) * 2.4f),
                                glm::vec3(1.0f, 0.35f, 0.08f), 16000.0f, 0.14f, 28.0f);
            scene.addPointLight(center + glm::vec3(-std::cos(ang) * 4.5f, 2.2f + 0.6f * std::cos(ang * 2.0f), -std::sin(ang) * 2.4f),
                                glm::vec3(0.06f, 0.88f, 1.0f), 16000.0f, 0.14f, 28.0f);
            scene.addPointLight(center + glm::vec3(std::sin(ang * 1.3f) * 3.8f, 3.4f, std::cos(ang * 1.3f) * 3.4f),
                                glm::vec3(1.0f, 0.12f, 0.68f), 14000.0f, 0.14f, 26.0f);
            m_lastFastLightPhase = 5;
        }
        actions.sceneMutated = true;
        return true;
    }

    if (lightStudy == LightStudyMode::SweepingNeonSpots) {
        scene.clearDynamicLights();
        f32 t = m_studyTime;
        // 2 high sweeping stage spotlights + 4 orbiting hallway/courtyard neon point lights
        glm::vec3 targetA = center + glm::vec3(std::sin(t * 1.1f) * 5.0f, 0.4f, std::cos(t * 0.85f) * 2.8f);
        glm::vec3 posA    = center + glm::vec3(2.8f, 3.8f, -2.2f);
        scene.addSpotLight(posA, targetA - posA, glm::vec3(0.06f, 0.92f, 1.0f), 32000.0f, 14.0f, 28.0f, 0.08f, 36.0f);

        glm::vec3 targetB = center + glm::vec3(-std::sin(t * 0.95f) * 5.0f, 0.5f, -std::cos(t * 1.15f) * 2.8f);
        glm::vec3 posB    = center + glm::vec3(-2.8f, 3.8f, 2.2f);
        scene.addSpotLight(posB, targetB - posB, glm::vec3(1.0f, 0.10f, 0.65f), 32000.0f, 14.0f, 28.0f, 0.08f, 36.0f);

        // Side-hallway & courtyard sweeping point lights
        scene.addPointLight(center + glm::vec3(std::sin(t * 0.75f) * 6.5f, 1.8f,  4.1f), glm::vec3(1.0f, 0.55f, 0.08f), 10500.0f, 0.12f, 22.0f);
        scene.addPointLight(center + glm::vec3(-std::sin(t * 0.75f) * 6.5f, 1.8f, -4.1f), glm::vec3(0.45f, 0.22f, 1.0f), 10500.0f, 0.12f, 22.0f);
        scene.addPointLight(center + glm::vec3(std::cos(t * 1.4f) * 3.2f, 1.2f + 0.8f * std::sin(t * 2.1f), std::sin(t * 1.4f) * 1.8f),
                            glm::vec3(0.10f, 1.0f, 0.55f), 9500.0f, 0.10f, 20.0f);
        scene.addPointLight(center + glm::vec3(-7.5f + std::sin(t * 0.9f) * 1.5f, 2.2f, std::cos(t * 1.2f) * 1.4f),
                            glm::vec3(1.0f, 0.82f, 0.28f), 9500.0f, 0.12f, 22.0f);
        actions.sceneMutated = true;
        return true;
    }

    if (lightStudy == LightStudyMode::FireflySwarm) {
        scene.clearDynamicLights();
        f32 t = m_studyTime;
        static const glm::vec3 palette[6] = {
            {1.0f, 0.72f, 0.22f}, {0.15f, 0.95f, 1.0f}, {1.0f, 0.24f, 0.62f},
            {0.35f, 1.0f, 0.42f}, {0.65f, 0.32f, 1.0f}, {1.0f, 0.45f, 0.12f}
        };
        for (int i = 0; i < 16; ++i) {
            f32 fi = static_cast<f32>(i);
            f32 ph = fi * 0.93f;
            f32 spd = 0.55f + 0.18f * std::sin(fi * 1.7f);
            f32 x = std::sin(t * spd + ph) * (4.5f + 2.8f * std::cos(fi * 0.8f));
            f32 y = 0.65f + 2.4f * (0.5f + 0.5f * std::sin(t * (spd * 1.3f) + fi * 2.1f));
            f32 z = std::cos(t * (spd * 0.85f) + ph * 1.4f) * (2.2f + 1.8f * std::sin(fi * 1.3f));
            f32 pulse = 0.65f + 0.35f * std::sin(t * 3.4f + fi * 1.9f);
            scene.addPointLight(center + glm::vec3(x, y - 0.8f, z), palette[i % 6], 4200.0f * pulse, 0.07f, 14.0f);
        }
        actions.sceneMutated = true;
        return true;
    }

    return false;
}

} // namespace aether
