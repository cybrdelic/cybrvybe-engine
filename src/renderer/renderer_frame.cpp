#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#include "renderer/renderer.hpp"
#include "scene/wind_breeze.hpp"
#include "gameplay/character_controller.hpp"
#include "physics/physics.hpp"
#include "core/log.hpp"

#include <stb_image.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace aether {

// Same 60 km shell and extinction coefficients as air.py. Midpoints are
// concentrated near sea level to resolve boundary-layer aerosol at low sun.
static glm::vec3 coastalTransmission(double mu) {
    if (mu < 0.) return glm::vec3(0.f);
    static double s_lastMu = -2.0;
    static glm::vec3 s_lastVal(0.f);
    if (std::abs(mu - s_lastMu) < 1e-7) return s_lastVal;
    constexpr double r = 6360., top = 60.;
    const double d = std::sqrt(r*r*mu*mu+top*(2*r+top))-r*mu;
    glm::dvec3 tau(0.);
    constexpr int n = 128;
    for (int i = 0; i < n; ++i) {
        double t = d*(i*i+i+.5)/(n*n);
        double h = std::sqrt(r*r+t*t+2*r*t*mu)-r;
        tau += (glm::dvec3(.005802,.013558,.0331)*std::exp(-h/8.)
              + glm::dvec3(.032*std::exp(-h/1.2))
              + glm::dvec3(.00065,.001881,.000085)*std::max(0.,1.-std::abs(h-25.)/15.))
              * (d*(2*i+1)/(n*n));
    }
    s_lastMu = mu;
    s_lastVal = glm::vec3(glm::exp(-tau));
    return s_lastVal;
}

static bool deviceRain(const Scene& scene, const RendererSettings& settings) {
    static const bool cpuRain=aether::envCStr("IV_CPU_RAIN")!=nullptr;
    return !cpuRain && !street_perf::baseline && !settings.offlineReference &&
        settings.rainIntensity>.01f && scene.isCoastalStudy();
}

void Renderer::stepFrameWeatherSim(Scene& scene, const PhysicalCamera& camera, const RendererSettings& settings, f32 totalTime, f32 dt) {
    const f32 effRain = (settings.offlineReference || deviceRain(scene,settings)) ? 0.0f : settings.rainIntensity;
    const bool wantRain = (effRain > 0.01f) || scene.hasActiveStormRain();
    const bool wantEmbers = (!settings.offlineReference && settings.fireParticlesEnabled) || scene.hasActiveEmbers3D();
    if (!wantRain && !wantEmbers) return;

    glm::vec3 camVel(0.0f);
    if (m_hasLastCamPose && dt > 1e-4f) {
        glm::vec3 delta = camera.position - m_lastCamPos;
        f32 jumpLen = glm::length(delta);
        if (jumpLen < 0.85f) {
            camVel = delta / std::max(0.004f, dt);
            f32 spd = glm::length(camVel);
            if (spd > 15.0f) camVel *= (15.0f / spd);
        }
    }
    const f32 aspect = static_cast<f32>(std::max(1u, m_width)) / static_cast<f32>(std::max(1u, m_height));
    const f32 fovY = 2.0f * std::atan(camera.sensorHeightMm / (2.0f * std::max(10.0f, camera.focalLengthMm)));
    const f32 tanHalfFovX = std::tan(0.5f * fovY) * aspect;
    const f32 clampedDt = std::clamp(dt, 0.0005f, 0.05f);

    // GPU mesh synchronization follows in syncSceneResources or the TLAS update.
    if (wantRain) {
        scene.stepStormRain(m_rainQueryPhysics, camera.position, camera.forward(), camera.right(),
                            camVel, tanHalfFovX, effRain, settings.rainWetness, settings.puddleCoverage,
                            totalTime, clampedDt, float(m_renderWidth));
    }
    if (wantEmbers) {
        scene.stepPhysicalEmbers3D(m_rainQueryPhysics, camera.position,
                                   !settings.offlineReference && settings.fireParticlesEnabled,
                                   settings.rainWetness, settings.puddleCoverage, totalTime, clampedDt);
    }

}

void Renderer::updateSceneBuffers(Scene& scene, const PhysicalCamera& camera, const RendererSettings& settings, f32 totalTime, f32 dt, u32 frameSlot) {
    const u32 slot = frameSlot & 1u;
    CameraUBO camUbo{};
    camera.fillUBO(camUbo);
    {
        const auto& opt = scene.pathTracedOptic();
        camUbo.opticOriginType = glm::vec4(opt.originWorld, opt.opticType);
        camUbo.opticFwdMag     = glm::vec4(opt.fwdWorld, opt.magnification);
        camUbo.opticRightRad   = glm::vec4(opt.rightWorld, opt.apertureRadiusM);
        camUbo.opticUpGlow     = glm::vec4(opt.upWorld, opt.glowIntensity);
    }
    const f32 safeMotionDt = std::clamp(dt, 0.004f, 0.10f);
    if (m_frameIndex > 0u) {
        const f32 uboPosJump = glm::distance(glm::vec3(camUbo.position), glm::vec3(camUbo.prevPosition));
        const f32 maxContinuousMove = std::max(6.5f, 55.0f * safeMotionDt);
        if (uboPosJump > maxContinuousMove) {
            m_dlssNeedsReset = true;
        }
    }
    m_lastCamUbo = camUbo;
    std::memcpy(m_cameraUBO[slot].mapped, &camUbo, sizeof(CameraUBO));
    vmaFlushAllocation(m_ctx.allocator(), m_cameraUBO[slot].allocation, 0, sizeof(CameraUBO));

    f32 manualEV100 = camera.computeManualEV100();
    f32 lMax = 1.2f * std::exp2(manualEV100);

    const auto& env = scene.environment();
    const bool hasEnv = (m_envMap.view != VK_NULL_HANDLE) && (env.envMapIntensity > 0.0f);
    glm::vec3 sunDirWorld = glm::normalize(env.sunDir);
    if (hasEnv && env.envMapPreserveRadiance && env.envMapAutoPeakDir) {
        const float rotRad = glm::radians(env.envMapRotationDeg);
        const float cRot = std::cos(rotRad);
        const float sRot = std::sin(rotRad);
        const glm::vec3& p = m_envPeakDirLocal;
        sunDirWorld = glm::normalize(glm::vec3(cRot * p.x + sRot * p.z, p.y, -sRot * p.x + cRot * p.z));
    }
    RenderSettingsUBO sUbo{};
    // Mean direct transmittance of the cloud layer. At zero cover preserve
    // the exact authored sun, independently of the indirect sky strength.
    const float cover = std::clamp(env.cloudCover, 0.f, 1.f);
    const float tau = std::clamp(env.cloudOpacity, 0.f, 1.f);
    sUbo.clouds = glm::vec4(env.cloudCover, env.cloudScale, tau, env.cloudOffset);
    sUbo.sunDirIntensity = glm::vec4(sunDirWorld, env.sunIntensity * (1.f - tau * cover));
    sUbo.sunColorTurbidity = glm::vec4(env.sunColor, env.skyTurbidity);
    sUbo.fogParams = glm::vec4(env.fogDensity, env.fogHeightFalloff, env.godRayStrength, env.hgG);
    sUbo.width = m_renderWidth;
    sUbo.height = m_renderHeight;
    sUbo.frameIndex = m_frameIndex;
    sUbo.accumFrameCount = m_accumFrameCount;
    sUbo.spp = settings.spp;
    sUbo.maxBounces = settings.maxBounces;
    sUbo.emissiveCount = static_cast<u32>(scene.emissiveTris().size());
    m_emissiveCount = sUbo.emissiveCount;
    const bool hdrPqActive = !m_headless && settings.hdrOutputEnabled && (m_swapchain.hdrMode() == HdrDisplayMode::HDR10_PQ);
    const bool hdrScrgbActive = !m_headless && settings.hdrOutputEnabled && (m_swapchain.hdrMode() == HdrDisplayMode::SCRGB_Linear);

    const bool dlssRRMode = m_dlssActiveThisFrame && (m_dlss.activeMode() == UpscalerMode::DLSS_RR);

    // Upload dynamic analytic point/spot lights (player flashlight FIRST so volumetric light cap never drops it)
    std::vector<DynamicLightGPU> dynLights;
    dynLights.reserve(scene.dynamicLights().size() + 1u);
    if (settings.flashlightEnabled) {
        DynamicLightGPU fl{};
        // Realistic off-axis handheld hold (or forward character shoulder mount in 3rd-person Play Mode) converging ~10 m ahead
        glm::vec3 flPos = settings.useFlashlightOriginOverride
            ? settings.flashlightOriginOverride
            : (camera.position + camera.right() * 0.52f - camera.up() * 0.38f + camera.forward() * 0.30f);
        glm::vec3 aimTarget = camera.position + camera.forward() * 10.5f;
        glm::vec3 flDir = glm::normalize(aimTarget - flPos);
        f32 innerDeg = std::clamp(settings.flashlightBeamDeg, 5.0f, 40.0f);
        f32 outerDeg = std::clamp(std::max(innerDeg + 6.0f, settings.flashlightSpillDeg), 12.0f, 62.0f);
        fl.posRadius = glm::vec4(flPos, 0.026f);
        fl.colorIntensity = glm::vec4(settings.flashlightColor, settings.flashlightIntensity);
        fl.dirSpot = glm::vec4(flDir, std::cos(glm::radians(outerDeg)));
        fl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), 42.0f, 2.0f, 0.0f); // type 2.0 = dual-lobe tactical optics
        dynLights.push_back(fl);
    }
    for (const auto& dl : scene.dynamicLights()) {
        if (dl.colorIntensity.w <= 1e-4f) continue;
        if (dynLights.size() < MAX_DYNAMIC_LIGHTS) dynLights.push_back(dl);
    }
    auto& viewLights=m_viewLights[slot];
    viewLights.regular=dynLights;
    if(viewLights.clear!=scene.clearVersion() || viewLights.rooms.size()!=scene.roomLights.size()){
        viewLights.clear=scene.clearVersion();
        viewLights.rooms=scene.roomLights;
        std::sort(viewLights.rooms.begin(),viewLights.rooms.end(),[](const auto& a,const auto& b){
            if(a.posRadius.x!=b.posRadius.x)return a.posRadius.x<b.posRadius.x;
            if(a.posRadius.z!=b.posRadius.z)return a.posRadius.z<b.posRadius.z;
            return a.posRadius.y<b.posRadius.y;
        });
    }
    if(!viewLights.rooms.empty())dynLights=viewLights.select(camera.position);
    f32 currDynPower = 0.0f;
    glm::vec3 currDynMoment(0.0f);
    for (const auto& dl : dynLights) {
        const f32 pwr = std::max(0.0f, dl.colorIntensity.w);
        currDynPower += pwr;
        currDynMoment += (glm::vec3(dl.posRadius) + glm::vec3(dl.dirSpot) * 3.5f) * pwr;
    }
    if (currDynPower > 1e-3f) {
        currDynMoment /= currDynPower;
    }
    const f32 currEnvInt = hasEnv ? env.envMapIntensity : 0.0f;

    m_lastFogDensity = env.fogDensity;
    bool lightingCut = false;
    if (m_hasLastLighting) {
        const f32 maxSun = std::max(env.sunIntensity, m_lastSunIntensity);
        const f32 maxSky = std::max(env.skyExposure, m_lastSkyExposure);
        const f32 maxEnv = std::max(currEnvInt, m_lastEnvIntensity);
        const f32 maxDyn = std::max(currDynPower, m_lastDynLightPower);
        const f32 sunDot = glm::dot(sunDirWorld, m_lastSunDir);
        const bool sunIntCut = (maxSun > 1000.0f) && (std::abs(env.sunIntensity - m_lastSunIntensity) > std::max(1500.0f, 0.45f * maxSun));
        const bool skyExpCut = (maxSky > 0.03f)   && (std::abs(env.skyExposure - m_lastSkyExposure) > std::max(0.025f, 0.50f * maxSky));
        const bool envIntCut = (maxEnv > 0.05f)   && (std::abs(currEnvInt - m_lastEnvIntensity) > std::max(0.05f, 0.50f * maxEnv));
        // True 1-frame sun-direction step cut (>36.8 deg jump); continuous fast sun whips (~3-18 deg/frame) take the smooth RF_DYNAMIC_LIGHTING path!
        const bool sunDirCut = (maxSun > 2000.0f) && (sunDot < 0.80f);
        const bool darkAmbient = (env.sunIntensity < 2500.0f) && (env.skyExposure < 0.18f) && (currEnvInt < 0.08f);
        const bool dynLightCut = darkAmbient && (maxDyn > 5000.0f) && (std::min(currDynPower, m_lastDynLightPower) < 0.12f * maxDyn);
        if (sunIntCut || skyExpCut || envIntCut || sunDirCut || dynLightCut) {
            lightingCut = true;
            if (settings.radianceCacheEnabled) {
                m_radCacheNeedsClear = true;
                m_radCacheAge = 0;
                m_radCacheFastFrames = 16u;
            }
            m_dynamicLightingHoldFrames = 0u;
            // Reset DLSS-RR/SR/FG & temporal histories immediately on hard illumination cuts (eliminates split-second Transformer lattice ghosting on dark cuts!)
            m_dlssNeedsReset = true;
        } else {
            const bool sunMoving = (maxSun > 1000.0f) && (sunDot < 0.9996f || std::abs(env.sunIntensity - m_lastSunIntensity) > 0.025f * maxSun);
            const bool skyMoving = (maxSky > 0.03f) && (std::abs(env.skyExposure - m_lastSkyExposure) > 0.03f * maxSky);
            // In bright daylight (maxSun > 12k), moving AI traffic headlights (28-52k lm) must NOT invalidate fastDryRR / wetSky every frame!
            const bool dynSignificant = (maxSun < 5000.0f) || ((maxSun < 12000.0f) ? (maxDyn > 0.55f * maxSun) : (maxDyn > 1.35f * maxSun));
            const bool dynMoving = dynSignificant && (maxDyn > 1500.0f) && (
                std::abs(currDynPower - m_lastDynLightPower) > 0.08f * maxDyn ||
                (currDynPower > 1500.0f && m_lastDynLightPower > 1500.0f && glm::distance(currDynMoment, m_lastDynLightMoment) > 0.12f));
            if (sunMoving || skyMoving || dynMoving) {
                m_dynamicLightingHoldFrames = 6u;
            } else if (m_dynamicLightingHoldFrames > 0u) {
                --m_dynamicLightingHoldFrames;
            }
        }
    }
    m_hasLastLighting = true;
    m_lastSunDir = sunDirWorld;
    m_lastSunIntensity = env.sunIntensity;
    m_lastSkyExposure = env.skyExposure;
    m_lastEnvIntensity = currEnvInt;
    m_lastDynLightPower = currDynPower;
    m_lastDynLightMoment = currDynMoment;

    // Detect true unannounced camera teleport / >78-deg 1-frame snap -> reset DLSS temporal history ONLY.
    // NEVER trigger lightingCut on continuous mouse orbit or WASD flight (orbiting at R=8..14m moves >0.85m/frame
    // while keeping orbitTarget centered with 100% valid motion vectors; wiping DLSS/ReSTIR/Volumetric history
    // caused raw 1-SPP boiling during interactive camera motion!).
    if (m_hasLastCamPose) {
        const f32 camJumpDist = glm::length(camera.position - m_lastCamPos);
        const f32 camFwdDot = glm::dot(camera.forward(), m_lastCamFwd);
        const f32 focusR = std::clamp(camera.focusDistance, 0.5f, 30.0f);
        const glm::vec3 prevLookCenter = m_lastCamPos + m_lastCamFwd * focusR;
        const glm::vec3 currLookCenter = camera.position + camera.forward() * focusR;
        const f32 centerJump = glm::length(currLookCenter - prevLookCenter);
        const f32 maxOrbitOrFlyStep = std::max(6.5f, 55.0f * safeMotionDt);
        if ((camJumpDist > maxOrbitOrFlyStep && centerJump > std::max(3.5f, 35.0f * safeMotionDt)) || camFwdDot < 0.20f) {
            m_dlssNeedsReset = true;
        }
    }
    m_hasLastCamPose = true;
    m_lastCamPos = camera.position;
    m_lastCamFwd = camera.forward();
    m_lastSimTime = totalTime;
    m_lightingCutThisFrame = lightingCut;
    const bool volumetricActive = settings.volumetricEnabled && (env.fogDensity > 0.004f);

    // Keep the trail tail separate from the emitter count and fire simulation.
    {
        const auto& traces=scene.tireTraces.gpu;
        const auto offset=MAX_PARTICLE_EMITTERS*sizeof(ParticleEmitterGPU);
        auto& buf=m_particleEmitterSSBO[slot];
        const auto bytes=(traces[0].params.y>0 || traces[0].extra.x>0)?sizeof(traces):sizeof(traces[0]);
        std::memcpy(static_cast<char*>(buf.mapped)+offset,traces.data(),bytes);
        vmaFlushAllocation(m_ctx.allocator(),buf.allocation,offset,bytes);
    }
    // Upload GPU fire/ember/spark particle emitters & classify 3D Navier-Stokes domains (0 cost when none active or disabled)
    u32 emitterCount = 0u;
    u32 brazierCount = 0u;
    bool hasParticleSource = false;
    bool hasHearthEntry = false;
    bool hasBrazierEmitters = false;
    bool hasArenaEmitters = false;
    glm::vec3 emitBoxMin( 1e9f);
    glm::vec3 emitBoxMax(-1e9f);
    f32 arenaMinFloorY = 1e9f;
    if (settings.fireParticlesEnabled && !settings.offlineReference && !scene.particleEmitters().empty()) {
        emitterCount = static_cast<u32>(std::min<std::size_t>(scene.particleEmitters().size(), MAX_PARTICLE_EMITTERS));
        std::memcpy(m_particleEmitterSSBO[slot].mapped, scene.particleEmitters().data(), emitterCount * sizeof(ParticleEmitterGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_particleEmitterSSBO[slot].allocation, 0, emitterCount * sizeof(ParticleEmitterGPU));

        for (u32 ei = 0; ei < emitterCount; ++ei) {
            const auto& em = scene.particleEmitters()[ei];
            if (em.params.x < 5.5f && em.colorPower.w > 0.f) hasParticleSource = true;
            // evalFireVolumesSecondary checks type before any power test. Even
            // an unlit hearth can advance the random stream on a box hit.
            if (!(em.params.x >= 0.5f)) hasHearthEntry = true;
            if (em.colorPower.w <= 1e-3f) continue;
            const f32 emType = em.params.x;
            if (emType < 0.5f) {
                hasBrazierEmitters = true;
                ++brazierCount;
            } else if (emType >= 2.5f && emType < 5.5f) {
                if (std::abs(emType - 3.0f) < 0.5f && em.params.y > 0.90f && m_arenaFluidActive) {
                    // Expiring fireball tail never drags the stationary 9.22m Arena domain away from active combat
                    m_arenaResidualFrames = std::max(m_arenaResidualFrames, 45u);
                    continue;
                }
                hasArenaEmitters = true;
                glm::vec3 p0 = glm::vec3(em.posRadius);
                glm::vec3 p1 = p0;
                f32 padR = std::max(0.95f, em.posRadius.w + 0.75f);
                if (std::abs(emType - 4.0f) < 0.5f) {
                    p1 = p0 + glm::vec3(em.extra); // full pressurized flame jet reach
                    padR = 1.15f;
                } else if (std::abs(emType - 3.0f) < 0.5f) {
                    p1 = p0 - glm::vec3(em.extra) * 0.12f; // swept fireball tail
                    padR = std::max(1.05f, em.posRadius.w * 2.5f);
                }
                emitBoxMin = glm::min(emitBoxMin, glm::min(p0, p1) - glm::vec3(padR, 0.25f, padR));
                emitBoxMax = glm::max(emitBoxMax, glm::max(p0, p1) + glm::vec3(padR, 2.20f, padR));
                arenaMinFloorY = std::min(arenaMinFloorY, em.posRadius.y);
            }
        }
    }
    m_activeParticleEmitterCount = emitterCount;
    m_hasActiveParticleSources = hasParticleSource || hasHearthEntry;

    // Manage World-Anchored 3D Action Arena Grid (192x128x192 @ 0.036m = 6.912m x 4.608m x 6.912m -> 2.37x finer 3D CFD voxel density!)
    // Uses hysteresis AABB containment so local multi-spell fights NEVER whiplash-jump the grid when emitters spawn/despawn,
    // and rate-limited lockstep voxel scrolling (Stage 0 + Stage 3) when projectiles travel outside the domain!
    constexpr f32 kArenaVox = 0.036f;
    const glm::vec3 kArenaSize(ARENA_FLUID_W * kArenaVox, ARENA_FLUID_H * kArenaVox, ARENA_FLUID_D * kArenaVox);
    if (hasArenaEmitters) {
        m_arenaResidualFrames = 75u;
        const f32 minEmitterY = (arenaMinFloorY < 1e8f) ? std::min(0.06f, arenaMinFloorY) : 0.0f;
        // Anchor Grid 1 floor 0.22m below ground/lowest emitter (keeps y=0 vortex bases 100% inside grid from frame 0 even after mid-air fireballs, with 4.39m clear headroom!):
        const f32 desiredFloorY = std::floor((minEmitterY - 0.22f) / kArenaVox) * kArenaVox;

        if (!m_arenaFluidActive || m_arenaNeedsClear) {
            // Anchor initial box around active emitter AABB blended slightly toward camera forward stage center
            // so the entire upcoming room/temple battle fits inside the 9.22m domain without ever needing to scroll!
            glm::vec3 flatFwd(camera.forward().x, 0.0f, camera.forward().z);
            f32 fLen = glm::length(flatFwd);
            flatFwd = (fLen > 1e-4f) ? (flatFwd / fLen) : glm::vec3(-1.0f, 0.0f, 0.0f);
            glm::vec3 stageFocus = camera.position + flatFwd * 5.2f;
            glm::vec3 emitCenter = 0.5f * (emitBoxMin + emitBoxMax);
            glm::vec3 initCenter = glm::mix(emitCenter, stageFocus, (glm::distance(glm::vec2(emitCenter.x, emitCenter.z), glm::vec2(stageFocus.x, stageFocus.z)) < 4.2f) ? 0.45f : 0.0f);
            m_arenaBoxMin = glm::vec3(
                std::floor((initCenter.x - 0.5f * kArenaSize.x) / kArenaVox) * kArenaVox,
                desiredFloorY,
                std::floor((initCenter.z - 0.5f * kArenaSize.z) / kArenaVox) * kArenaVox
            );
            m_arenaScrollDelta = glm::ivec3(0);
            m_arenaFluidActive = true;
            m_arenaNeedsClear = true;
        } else {
            // Only scroll if active emitters push outside the inner safe margin of the existing 9.22m world box!
            glm::vec3 curMax = m_arenaBoxMin + kArenaSize;
            f32 dx = 0.0f, dz = 0.0f;
            if (emitBoxMin.x < m_arenaBoxMin.x + 0.45f && emitBoxMax.x <= curMax.x - 0.45f) {
                dx = emitBoxMin.x - (m_arenaBoxMin.x + 0.65f);
            } else if (emitBoxMax.x > curMax.x - 0.45f && emitBoxMin.x >= m_arenaBoxMin.x + 0.45f) {
                dx = emitBoxMax.x - (curMax.x - 0.65f);
            } else if ((emitBoxMax.x - emitBoxMin.x) > kArenaSize.x - 0.90f) {
                dx = 0.5f * (emitBoxMin.x + emitBoxMax.x) - (m_arenaBoxMin.x + 0.5f * kArenaSize.x);
            }

            if (emitBoxMin.z < m_arenaBoxMin.z + 0.45f && emitBoxMax.z <= curMax.z - 0.45f) {
                dz = emitBoxMin.z - (m_arenaBoxMin.z + 0.65f);
            } else if (emitBoxMax.z > curMax.z - 0.45f && emitBoxMin.z >= m_arenaBoxMin.z + 0.45f) {
                dz = emitBoxMax.z - (curMax.z - 0.65f);
            } else if ((emitBoxMax.z - emitBoxMin.z) > kArenaSize.z - 0.90f) {
                dz = 0.5f * (emitBoxMin.z + emitBoxMax.z) - (m_arenaBoxMin.z + 0.5f * kArenaSize.z);
            }

            f32 dy = (std::abs(desiredFloorY - m_arenaBoxMin.y) > 0.14f) ? (desiredFloorY - m_arenaBoxMin.y) : 0.0f;
            glm::ivec3 rawShift(
                static_cast<i32>( std::round(dx / kArenaVox)),
                static_cast<i32>( std::round(dy / kArenaVox)),
                static_cast<i32>( std::round(dz / kArenaVox))
            );

            if (std::abs(rawShift.x) >= 140 || std::abs(rawShift.y) >= 92 || std::abs(rawShift.z) >= 140) {
                // True cross-map teleport (>6.7m instant jump): clear cleanly at new destination
                glm::vec3 emitCenter = 0.5f * (emitBoxMin + emitBoxMax);
                m_arenaBoxMin = glm::vec3(
                    std::floor((emitCenter.x - 0.5f * kArenaSize.x) / kArenaVox) * kArenaVox,
                    desiredFloorY,
                    std::floor((emitCenter.z - 0.5f * kArenaSize.z) / kArenaVox) * kArenaVox
                );
                m_arenaScrollDelta = glm::ivec3(0);
                m_arenaNeedsClear = true;
            } else if (rawShift.x != 0 || rawShift.y != 0 || rawShift.z != 0) {
                // Smoothly rate-limit grid scroll (<=6 voxels = 28.8cm/frame) with exact Stage 0 + Stage 3 voxel lockstep!
                glm::ivec3 shiftVox = glm::clamp(rawShift, glm::ivec3(-6, -4, -6), glm::ivec3(6, 4, 6));
                m_arenaBoxMin += glm::vec3(shiftVox) * kArenaVox;
                m_arenaScrollDelta = shiftVox;
            } else {
                m_arenaScrollDelta = glm::ivec3(0);
            }
        }
    } else if (m_arenaResidualFrames > 0u && settings.fireParticlesEnabled && !settings.offlineReference) {
        --m_arenaResidualFrames;
        m_arenaScrollDelta = glm::ivec3(0);
        if (m_arenaResidualFrames == 0u) {
            m_arenaFluidActive = false;
        }
    } else {
        m_arenaFluidActive = false;
        m_arenaResidualFrames = 0u;
        m_arenaScrollDelta = glm::ivec3(0);
    }

    m_hasBrazierFluidThisFrame = !settings.offlineReference && settings.fireParticlesEnabled && hasBrazierEmitters;
    if (brazierCount > m_prevBrazierCount) {
        m_fluidNeedsWarmup = true;
    }
    m_prevBrazierCount = brazierCount;
    m_activeBrazierCount = brazierCount;
    m_hasArenaFluidThisFrame   = !settings.offlineReference && settings.fireParticlesEnabled && m_arenaFluidActive;
    const bool pyroVolActive   = m_hasBrazierFluidThisFrame || m_hasArenaFluidThisFrame;
    const bool wasWaterWaveActive = m_hasWaterWaveThisFrame;
    m_hasWaterWaveThisFrame    = !settings.offlineReference
                              && (settings.rainWetness > 0.001f || settings.rainIntensity > 0.01f || scene.hasWaterPoolMaterial());
    if (m_hasWaterWaveThisFrame && !wasWaterWaveActive) {
        m_waterWaveNeedsClear = true;
    }
    // Preallocate the pair of 24 MiB grids on entry, unless the heap
    // is close to its OS budget. Never evict an active simulation.
    if((m_budgetTicks++ & 63u)==0u) {
        VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
        vmaGetHeapBudgets(m_ctx.allocator(),budgets);
        VkPhysicalDeviceMemoryProperties props{};
        vkGetPhysicalDeviceMemoryProperties(m_ctx.physicalDevice(),&props);
        VkDeviceSize room=~VkDeviceSize(0);
        for(u32 i=0;i<props.memoryHeapCount;++i)
            if((props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && budgets[i].budget)
                room=std::min(room,budgets[i].budget-std::min(budgets[i].usage,budgets[i].budget));
        m_localPressure=room<(m_localPressure?512ull:192ull)*1024*1024;
    }
    const bool primeWater=!m_localPressure && (scene.stormPrepared() ||
        (!settings.offlineReference && settings.restirDIEnabled && scene.isCoastalStudy()));
    if (ensureEffectImages(m_hasBrazierFluidThisFrame, m_hasArenaFluidThisFrame,
                           m_hasWaterWaveThisFrame || primeWater, settings.restirDIEnabled && volumetricActive)) {
        updateStaticDescriptorBindings();
    }

    const bool postDofActive = settings.dofEnabled && !settings.offlineReference && (m_dlssActiveThisFrame || settings.restirDIEnabled);
    m_particleWork.plan(emitterCount != 0, hasParticleSource, postDofActive, pyroVolActive,
                        settings.restirDIEnabled && volumetricActive, m_dlssActiveThisFrame, referenceFrameWork);
    const bool fxPrepActive = m_particleWork.prepare;

    updateSceneMaterialFlags(scene);
    const bool envDomeRisActive = (m_envMap.view != VK_NULL_HANDLE) && (m_envMipLevels > 1u)
                               && (env.envMapIntensity > 0.0f) && (env.sunIntensity <= 0.01f);
    const bool needDiRes = settings.restirDIEnabled && (m_emissiveCount > 0u || pyroVolActive || envDomeRisActive);
    const bool needNonRr = !dlssRRMode || (static_cast<u32>(settings.debugView) != 0u) || (m_accumFrameCount > 1u);
    const bool needTaa   = !m_dlssActiveThisFrame;
    const bool needFg    = m_dlssFGActiveThisFrame;
    const bool needFx    = fxPrepActive || postDofActive;
    if (ensureLazyResolutionResources(needNonRr, needTaa, needFg, needFx, needDiRes)) {
        updateStaticDescriptorBindings();
    }

    // Same-frame RadCache_CutPrewarm populates radCache before PathTrace_Spec & PathTrace_GI on mid-stream lighting cuts, so RF_CACHE_COLD is 0 on cuts!
    const u32 coldFrames = (m_radCacheFastFrames > 0u && settings.radianceCacheEnabled) ? 0u : ((m_radCacheFastFrames > 0u) ? 1u : 3u);
    const bool dynamicLightingActive = (m_dynamicLightingHoldFrames > 0u) && !settings.offlineReference;
    // The LUTs describe atmosphere only. Keep full wet material evaluation
    // and the unsplit GI pass when using them in a storm.
    const bool wetSkyReady = m_lastSunDir.y > -.02f && !m_sceneHasBlendMats && m_restirDIWetCoastalPipe && m_pathtraceSpecWetCoastalRt.pipe && m_pathtraceGiWetCoastalRt.pipe && m_useRtSpec && m_useRtGi && m_pathtraceSpecRt.pipe && m_pathtraceGiRt.pipe && m_ctx.supportsRayTracingPipeline();
    const bool useMarineLutsThisFrame = dlssRRMode && settings.restirDIEnabled
                                     && std::string_view(m_loadedEnvMapPath).ends_with("-air-v1.hdr")
                                     && aether::wind::weatherEnabled()
                                     && (m_marineSkyPipe != VK_NULL_HANDLE)
                                     && (m_accumFrameCount <= 1u)
                                     && (m_emissiveCount == 0u)
                                     && !pyroVolActive
                                     && !m_hasActiveParticleSources
                                     && (wetSkyReady || (!m_hasWaterWaveThisFrame && settings.rainWetness <= 1e-4f))
                                     && !m_sceneHasProcedural
                                     && !m_sceneHasSubsurface
                                     && !m_sceneHasStaticAlphaTest
                                     && !envDomeRisActive
                                     && (m_lastSunIntensity > 0.01f)
                                     && !lightingCut
                                     && (m_radCacheAge >= 14u)
                                     && (m_dynamicLightingHoldFrames == 0u);
    sUbo.flags = (settings.denoiserEnabled ? RF_DENOISER : 0u)
               | ((settings.dofEnabled && !postDofActive) ? RF_DOF : 0u)
               | (volumetricActive ? RF_VOLUMETRIC : 0u)
               | (settings.bloomEnabled ? RF_BLOOM : 0u)
               | (settings.vignetteEnabled ? RF_VIGNETTE : 0u)
               | (settings.dispersionEnabled ? RF_DISPERSION : 0u)
               | (settings.restirDIEnabled ? RF_RESTIR_DI : 0u)
               | ((settings.restirDIEnabled && settings.restirGIEnabled && !dlssRRMode) ? RF_RESTIR_GI : 0u)
               | (settings.radianceCacheEnabled ? RF_RADIANCE_CACHE : 0u)
               | (camera.autoExposure ? RF_AUTO_EXPOSURE : 0u)
               | (settings.chromaticAberrationEnabled ? RF_CHROMATIC_ABERRATION : 0u)
               | (settings.filmGrainEnabled ? RF_FILM_GRAIN : 0u)
               | (settings.lensFlareEnabled ? RF_LENS_FLARE : 0u)
               | (settings.motionBlurEnabled ? RF_MOTION_BLUR : 0u)
               | (settings.colorGradingEnabled ? RF_COLOR_GRADING : 0u)
               | (hdrPqActive ? RF_HDR_PQ : 0u)
               | (hdrScrgbActive ? RF_HDR_SCRGB : 0u)
               | (settings.offlineReference && !settings.restirDIEnabled ? RF_OFFLINE_REFERENCE : 0u)
               | (m_dlssActiveThisFrame ? RF_DLSS_ACTIVE : 0u)
               | (dlssRRMode ? RF_DLSS_RR : 0u)
               | (lightingCut ? RF_LIGHTING_CUT : 0u)
               | ((m_radCacheAge < 14u) ? RF_CACHE_WARMING : 0u)
               | ((m_radCacheAge < coldFrames) ? RF_CACHE_COLD : 0u)
               | ((fxPrepActive && !postDofActive) ? RF_POST_FX_HDR : 0u)
               | (postDofActive ? RF_POST_DOF_HDR : 0u)
               | (pyroVolActive ? RF_PYRO_VOL_ACTIVE : 0u)
               | (dynamicLightingActive ? RF_DYNAMIC_LIGHTING : 0u)
               | (!m_particleWork.simulate ? RF_NO_SPARKS : 0u)
               | (!referenceFrameWork && settings.radianceCacheEnabled ? RF_SPARSE_GI : 0u)
               | (!referenceFrameWork && !hasHearthEntry && !pyroVolActive ? RF_NO_SECONDARY_VOLUME : 0u)
               | (useMarineLutsThisFrame ? RF_MARINE_LUT_ACTIVE : 0u);
    if (m_radCacheAge < 1000000u) ++m_radCacheAge;
    if (m_radCacheFastFrames > 0u) --m_radCacheFastFrames;
    if(deviceRain(scene,settings)) sUbo.flags |= 0x80000000u;
    sUbo.time = totalTime;
    sUbo.exposureEV100 = manualEV100;
    sUbo.bloomStrength = settings.bloomStrength;
    sUbo.fireflyClamp = settings.fireflyClamp * lMax;
    sUbo.toneMapper = static_cast<u32>(settings.toneMapper);
    sUbo.debugView = static_cast<u32>(settings.debugView);
    sUbo.skyExposure = !env.envMapPath.empty() && env.envMapIntensity == 0.f ? 0.f : env.skyExposure;
    sUbo.totalEmissivePower = scene.totalEmissivePower();
    sUbo.exposureCompensation = camera.exposureCompensation;
    sUbo.deltaTime = dt;
    m_lastFrameDtMs = std::clamp(dt * 1000.0f, 1.0f, 100.0f);
    sUbo.renderScale = m_activeRenderScale;
    sUbo.postFxA = glm::vec4(settings.chromaticAberration, settings.filmGrainStrength, settings.vignetteStrength, settings.lensFlareStrength);
    sUbo.postFxB = glm::vec4(settings.motionBlurStrength, settings.sharpenStrength, settings.hdrPeakNits, settings.hdrPaperWhiteNits);
    sUbo.colorGrade = glm::vec4(settings.colorTemperature, settings.colorTint, settings.colorContrast, settings.colorSaturation);
    sUbo.envMapParams = glm::vec4(hasEnv ? env.envMapIntensity * m_envStorageScale : 0.0f,
        glm::radians(env.envMapRotationDeg),
        (env.envMapPreserveRadiance && m_envHasSolarPeak) ? std::cos(glm::radians(5.5f)) : 0.0f,
        static_cast<f32>(m_envMipLevels));
    if (std::string_view(m_loadedEnvMapPath).ends_with("-air-v1.hdr")) {
        // A negative cone marks transport data, never an equirectangular HDRI.
        sUbo.envMapParams.z = -1.f;
        sUbo.envMapParams.x *= (sunDirWorld.y >= 0.f ? env.sunIntensity : 0.f)/16000.f;
        sUbo.envMapParams.w = 1.f; // no HDRI mip-tree importance sampling
        sUbo.skyExposure = env.skyExposure;
        if (aether::wind::weatherEnabled()) {
            // Use the same incident flux for direct hits and indirect paths.
            // Transmission through the cloud deck is sampled at each shading point.
            sUbo.envMapParams.z = -2.f;
            sUbo.envMapParams.y = aether::wind::windSpeed;
            sUbo.sunDirIntensity.w = env.sunIntensity;
        }
        sUbo.sunColorTurbidity = glm::vec4(env.sunColor*coastalTransmission(sunDirWorld.y),env.skyTurbidity);
    }

    sUbo.dynamicLightCount = static_cast<u32>(dynLights.size());
    sUbo.particleEmitterCount = m_activeParticleEmitterCount;
    sUbo.weatherFx = glm::vec4(settings.rainWetness, settings.puddleCoverage, settings.rainIntensity, settings.waterCausticsStrength);
    sUbo.prevWidth = (m_frameIndex > 0u && m_prevRenderWidth > 0u) ? m_prevRenderWidth : m_renderWidth;
    sUbo.prevHeight = (m_frameIndex > 0u && m_prevRenderHeight > 0u) ? m_prevRenderHeight : m_renderHeight;
    m_prevRenderWidth = m_renderWidth;
    m_prevRenderHeight = m_renderHeight;
    if (!dynLights.empty()) {
        std::memcpy(m_dynamicLightSSBO[slot].mapped, dynLights.data(), dynLights.size() * sizeof(DynamicLightGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_dynamicLightSSBO[slot].allocation, 0, dynLights.size() * sizeof(DynamicLightGPU));
    }

    // Size ReSTIR GI buffers on first use (wait all in-flight if pipelined).
    if ((sUbo.flags & RF_RESTIR_GI) && m_giReservoirCurr.size == sizeof(GIReservoirGPU)) {
        waitAllInFlight();
        const VkDeviceSize bytes = VkDeviceSize(m_allocRenderWidth) * m_allocRenderHeight * sizeof(GIReservoirGPU);
        constexpr auto usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        destroyBuffer(m_ctx, m_giReservoirCurr);
        destroyBuffer(m_ctx, m_giReservoirPrev);
        m_giReservoirCurr = createBuffer(m_ctx, bytes, usage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                         VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
        m_giReservoirPrev = createBuffer(m_ctx, bytes, usage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
        m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            vkCmdFillBuffer(cmd, m_giReservoirCurr.buffer, 0, bytes, 0);
            vkCmdFillBuffer(cmd, m_giReservoirPrev.buffer, 0, bytes, 0);
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            barrier.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &barrier;
            vkCmdPipelineBarrier2(cmd,&dep);
        });
        m_boundScene = {};
        AETHER_INFO("Renderer","Allocated ReSTIR GI history for %ux%u",m_allocRenderWidth,m_allocRenderHeight);
    }
    std::memcpy(m_settingsUBO[slot].mapped, &sUbo, sizeof(RenderSettingsUBO));
    vmaFlushAllocation(m_ctx.allocator(), m_settingsUBO[slot].allocation, 0, sizeof(RenderSettingsUBO));

    if (m_fxSimStateSSBO[slot].mapped) {
        constexpr f32 kCoarseSpan = 25.6f;
        constexpr f32 kFineSpan   = 4.4f;
        const f32 coarseDx = kCoarseSpan / static_cast<f32>(WATER_WAVE_RES);
        const f32 fineDx   = kFineSpan   / static_cast<f32>(WATER_WAVE_RES);

        glm::vec2 fwdXZ(camera.forward().x, camera.forward().z);
        if (glm::dot(fwdXZ, fwdXZ) > 1e-4f) fwdXZ = glm::normalize(fwdXZ);
        else fwdXZ = glm::vec2(0.0f, -1.0f);

        glm::vec2 desiredCoarseMin = glm::vec2(camera.position.x, camera.position.z) + fwdXZ * 3.8f - glm::vec2(kCoarseSpan * 0.5f);
        glm::vec2 desiredFineMin   = glm::vec2(camera.position.x, camera.position.z) + fwdXZ * 1.1f - glm::vec2(kFineSpan * 0.5f);
        glm::vec2 snappedCoarseMin = glm::floor(desiredCoarseMin / coarseDx) * coarseDx;
        glm::vec2 snappedFineMin   = glm::floor(desiredFineMin   / fineDx)   * fineDx;

        m_waterCoarseScroll = glm::ivec2(0);
        m_waterFineScroll   = glm::ivec2(0);
        if (!m_hasWaterOrigin || m_waterWaveNeedsClear) {
            m_waterCoarseMin = snappedCoarseMin;
            m_waterFineMin   = snappedFineMin;
            m_hasWaterOrigin = true;
        } else {
            glm::ivec2 dC = glm::ivec2(glm::round((snappedCoarseMin - m_waterCoarseMin) / coarseDx));
            glm::ivec2 dF = glm::ivec2(glm::round((snappedFineMin   - m_waterFineMin)   / fineDx));
            if (std::abs(dC.x) >= 512 || std::abs(dC.y) >= 512) {
                m_waterCoarseMin = snappedCoarseMin;
                m_waterFineMin   = snappedFineMin;
                m_waterWaveNeedsClear = true;
            } else {
                if (std::abs(dC.x) >= 8 || std::abs(dC.y) >= 8) {
                    m_waterCoarseScroll = dC;
                    m_waterCoarseMin += glm::vec2(dC) * coarseDx;
                }
                if (std::abs(dF.x) >= 12 || std::abs(dF.y) >= 12) {
                    m_waterFineScroll = dF;
                    m_waterFineMin += glm::vec2(dF) * fineDx;
                }
            }
        }

        FxSimStateGPU fx{};
        fx.arenaBoxMinActive = glm::vec4(m_arenaBoxMin, m_hasArenaFluidThisFrame ? 1.0f : 0.0f);
        fx.arenaBoxSizeVoxel = glm::vec4(kArenaSize, kArenaVox);
        std::vector<WaterImpulseGPU> imps;
        scene.consumeWaterImpulses(imps);
        const u32 impCount = static_cast<u32>(std::min<std::size_t>(imps.size(), MAX_WATER_IMPULSES));
        fx.arenaScrollCount = glm::ivec4(m_arenaScrollDelta, static_cast<i32>(impCount));
        fx.waterSimParams   = glm::vec4(kCoarseSpan, kFineSpan, std::clamp(dt, 0.001f, 0.05f), totalTime);
        fx.waterWorldOrigin = glm::vec4(m_waterCoarseMin, m_waterFineMin);
        fx.waterScrollDelta = glm::ivec4(m_waterCoarseScroll, m_waterFineScroll);
        if (impCount > 0u) {
            std::memcpy(fx.waterImpulses, imps.data(), impCount * sizeof(WaterImpulseGPU));
        }
        const VkDeviceSize flushBytes = 96u + static_cast<VkDeviceSize>(impCount) * sizeof(WaterImpulseGPU);
        std::memcpy(m_fxSimStateSSBO[slot].mapped, &fx, static_cast<std::size_t>(flushBytes));
        vmaFlushAllocation(m_ctx.allocator(), m_fxSimStateSSBO[slot].allocation, 0, flushBytes);
    }

    u32 matCount = static_cast<u32>(scene.materials().size());
    const auto texCount = static_cast<i32>(std::min<std::size_t>(m_sceneTextures.size(), m_maxBindlessTextures));
    if (matCount > m_materialCap[slot] || m_materialUpload[slot].hasChanges(scene.materials(), texCount, referenceFrameWork)) {
        if (matCount > m_materialCap[slot]) {
            m_materialUpload[slot].source.clear();
            m_materialCap[slot] = matCount * 2;
            destroyBuffer(m_ctx, m_materialSSBO[slot]);
            m_materialSSBO[slot] = createBuffer(m_ctx, m_materialCap[slot] * sizeof(MaterialGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        }
        const auto dirty = m_materialUpload[slot].write(scene.materials(), texCount, m_materialSSBO[slot].mapped, referenceFrameWork);
        if (dirty.first < dirty.end) {
            vmaFlushAllocation(m_ctx.allocator(), m_materialSSBO[slot].allocation,
                               dirty.first * sizeof(MaterialGPU), (dirty.end - dirty.first) * sizeof(MaterialGPU));
        }
    }

    u32 emCount = static_cast<u32>(scene.emissiveTris().size());
    if (emCount > m_emissiveCap[slot]) {
        m_emissiveCap[slot] = emCount * 2;
        destroyBuffer(m_ctx, m_emissiveSSBO[slot]);
        m_emissiveSSBO[slot] = createBuffer(m_ctx, m_emissiveCap[slot] * sizeof(EmissiveTriGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
    }
    if (emCount > 0) {
        std::memcpy(m_emissiveSSBO[slot].mapped, scene.emissiveTris().data(), emCount * sizeof(EmissiveTriGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_emissiveSSBO[slot].allocation, 0, emCount * sizeof(EmissiveTriGPU));
    }
}


void Renderer::prepareDlssFeature(const RendererSettings& settings) {
    bool wantDlss = (settings.upscalerMode != UpscalerMode::NativeTSR)
                 && !settings.offlineReference
                 && settings.restirDIEnabled
                 && (m_accumFrameCount <= 1u)
                 && (settings.debugView == DebugViewMode::Beauty);
    if (!wantDlss) {
        m_dlssActiveThisFrame = false;
        m_dlssFGActiveThisFrame = false;
        m_dlssFGHasValidInterp = false;
        return;
    }
    UpscalerMode prevMode = m_dlss.activeMode();
    u32 featureW = m_renderWidth, featureH = m_renderHeight;
    if (settings.dynamicResEnabled)
        m_dlss.dynamicFeatureSize(settings.upscalerMode, m_width, m_height, featureW, featureH);
    bool wasReady = m_dlss.isFeatureReady(settings.upscalerMode, featureW, featureH, m_width, m_height);
    if (!wasReady) waitAllInFlight();
    if (m_dlss.ensureFeature(m_ctx, settings.upscalerMode, featureW, featureH, m_width, m_height)) {
        m_dlssActiveThisFrame = true;
        if (!wasReady || prevMode != settings.upscalerMode) {
            m_dlssNeedsReset = true;
        }
    } else {
        m_dlssActiveThisFrame = false;
    }

    bool wantFG = settings.dlssFrameGenEnabled && m_dlssActiveThisFrame && m_dlss.isFGAvailable();
    if (wantFG) {
        bool wasFgReady = m_dlss.isFGReady(m_renderWidth, m_renderHeight, m_width, m_height, m_outputLDR.format);
        if (!wasFgReady) waitAllInFlight();
        if (m_dlss.ensureFrameGen(m_ctx, m_renderWidth, m_renderHeight, m_width, m_height, m_outputLDR.format)) {
            m_dlssFGActiveThisFrame = true;
            if (!wasFgReady) {
                m_dlssFGFrameId = 0;
                m_dlssFGHasValidInterp = false;
                m_fgHasPrevReal = false;
            }
        } else {
            m_dlssFGActiveThisFrame = false;
            m_dlssFGHasValidInterp = false;
            m_fgHasPrevReal = false;
        }
    } else {
        m_dlssFGActiveThisFrame = false;
        m_dlssFGHasValidInterp = false;
        m_fgHasPrevReal = false;
    }
}

void Renderer::recordComputeGraph(VkCommandBuffer cmd, const PhysicalCamera& camera, const RendererSettings& settings,
                                  bool simOnly, u32 frameSlot,
                                  const std::function<VkCommandBuffer()>& midFrameSplit,
                                  bool copyPrevReal) {
    const u32 rgSlot = frameSlot & 1u;
    RenderGraph& rg = m_renderGraphs[rgSlot];
    u32 gx = (m_renderWidth + 7) / 8;
    u32 gy = (m_renderHeight + 7) / 8;
    u32 outGx = (m_width + 7) / 8;
    u32 outGy = (m_height + 7) / 8;

    const u32 p = m_frameIndex & 1u;
    VkDescriptorSet s0 = m_set0[p];
    VkDescriptorSet s1 = m_set1[p];
    GpuImage* ndRead    = (p == 0) ? &m_prevNormalDepth : &m_currNormalDepthOut;
    GpuImage* ndWrite   = (p == 0) ? &m_currNormalDepthOut : &m_prevNormalDepth;
    GpuImage* histRead  = (p == 0) ? &m_historyRadiancePrev : &m_historyRadiance;
    GpuImage* histWrite = (p == 0) ? &m_historyRadiance : &m_historyRadiancePrev;
    GpuImage* specRead  = (p == 0) ? &m_specHistoryPrev : &m_specHistory;
    GpuImage* specWrite = (p == 0) ? &m_specHistory : &m_specHistoryPrev;
    GpuImage* momRead   = (p == 0) ? &m_historyMomentsPrev : &m_historyMoments;
    GpuImage* momWrite  = (p == 0) ? &m_historyMoments : &m_historyMomentsPrev;
    GpuImage* volRead   = (p == 0) ? &m_volFroxelPrev : &m_volFroxelCurr;
    GpuImage* volWrite  = (p == 0) ? &m_volFroxelCurr : &m_volFroxelPrev;
    const bool volumetricActive = settings.restirDIEnabled && settings.volumetricEnabled && (m_lastFogDensity > 0.004f);

    f32 ev100 = camera.autoExposure ? readExposureState().adaptedEV100 : camera.computeManualEV100();
    f32 bloomThresholdNits = 3.2f * 1.2f * std::exp2(ev100);

    const bool dlssSR = m_dlssActiveThisFrame && (m_dlss.activeMode() == UpscalerMode::DLSS_SR);
    const bool dlssRR = m_dlssActiveThisFrame && (m_dlss.activeMode() == UpscalerMode::DLSS_RR);
    const bool dlssActive = dlssSR || dlssRR;

    if (!settings.restirDIEnabled) {
        ensurePathtraceRefPipeline();
    }
    // Reference still dispatches temporal accumulation and the atrous resolve.
    // Match the pass guards below even when ReSTIR is disabled.
    if (!dlssRR) {
        ensureNonRrPipelines(settings.restirDIEnabled && settings.restirGIEnabled);
    }

    const bool pyroVolActive   = m_hasBrazierFluidThisFrame || m_hasArenaFluidThisFrame;
    const bool postDofActive   = settings.dofEnabled && !settings.offlineReference && (m_dlssActiveThisFrame || settings.restirDIEnabled);
    const bool particlesActive = m_particleWork.simulate;
    const bool fxPrepActive = m_particleWork.prepare;
    const VkPipelineStageFlags2 rtOrCompStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        | (m_ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
    const f32 simTimeBase = m_lastSimTime;
    const f32 frameDt = std::clamp(m_lastFrameDtMs * 0.001f, 0.003f, 0.036f);

    const bool perPassTimestamps = m_headless || street_perf::enabled;
    rg.beginFrame(m_ctx, cmd, rgSlot * RenderGraph::kQueriesPerSlot, perPassTimestamps);

    // 1. Dual-Domain 3D GPU Navier-Stokes Pyro & Combustion Solver + 3D Solid Voxelizer + Coarse Emissive Pyro CDF
    if (pyroVolActive) {
        const bool runBrazier = m_hasBrazierFluidThisFrame;
        const bool runArena   = m_hasArenaFluidThisFrame;
        const bool doBrazierWarmup = runBrazier && m_fluidNeedsWarmup;
        if (runBrazier) m_fluidNeedsWarmup = false;
        const bool doArenaClear = runArena && m_arenaNeedsClear;
        if (runArena) m_arenaNeedsClear = false;
        const bool hasArenaScroll = runArena && !doArenaClear
            && (m_arenaScrollDelta.x != 0 || m_arenaScrollDelta.y != 0 || m_arenaScrollDelta.z != 0);
        const bool refreshArenaSolid = doArenaClear || ((m_frameIndex & 15u) == 0u);

        const VkAccessFlags2 fluidRw = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        std::vector<PassResourceAccess> fluidAccess;
        if (runBrazier) {
            fluidAccess.push_back({&m_fluidVelA,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, fluidRw});
            fluidAccess.push_back({&m_fluidFieldA, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, fluidRw});
        }
        if (runArena) {
            fluidAccess.push_back({&m_arenaVelA,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, fluidRw});
            fluidAccess.push_back({&m_arenaFieldA, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, fluidRw});
        }

        rg.addPass("FireFluidSim", fluidAccess,
            [&, s0, s1, runBrazier, runArena, doBrazierWarmup, doArenaClear, hasArenaScroll, refreshArenaSolid, simTimeBase, frameDt, rtOrCompStage](VkCommandBuffer c) {
                struct FluidPC { i32 stage; i32 stepIdx; i32 gridId; f32 dt; f32 simTime; };
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_fireFluidPipe);

                auto fluidBarrier = [&]() {
                    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers = &mb;
                    vkCmdPipelineBarrier2(c, &dep);
                };
                auto dispatchGrid = [&](const std::array<VkDescriptorSet, 2>& gridSets, i32 gridId,
                                        u32 gxF, u32 gyF, u32 gzF, u32 setIdx, i32 stage, i32 stepIdx, f32 subDt, f32 subT) {
                    VkDescriptorSet sets[2] = {s0, gridSets[setIdx]};
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_fluidPipeLayout, 0, 2, sets, 0, nullptr);
                    FluidPC pc{stage, stepIdx, gridId, subDt, subT};
                    vkCmdPushConstants(c, m_fluidPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                    vkCmdDispatch(c, gxF, gyF, gzF);
                    fluidBarrier();
                };

                if (runBrazier) {
                    // Cap interactive FireFluidSim to 1 substep (eliminates the >19ms 2-substep feedback spiral into 6.5 FPS!).
                    // On initial cold warmup, simulate ~1.06 s of real 3D Navier-Stokes buoyancy & vortex shedding so frame 0 has organic turbulent flames!
                    const int substeps = doBrazierWarmup ? 44 : 1;
                    const f32 subDt = doBrazierWarmup ? 0.024f : std::min(frameDt, 0.033f);
                    const u32 gxF = (m_activeBrazierCount <= 1u) ? (FLUID_W / 16u) : (FLUID_W / 8u);
                    const u32 gyF = FLUID_H / 8u;
                    const u32 gzF = (m_activeBrazierCount <= 2u) ? (FLUID_D / 16u) : (FLUID_D / 8u);
                    if (doBrazierWarmup) {
                        // Stage -1: Voxelize 3D brazier iron bowls & charred wood logs into m_fluidSolidMask!
                        dispatchGrid(m_fluidSet, 0, gxF, gyF, gzF, 0u, -1, 0, subDt, simTimeBase);
                    }
                    for (int sub = 0; sub < substeps; ++sub) {
                        const f32 subT = simTimeBase - static_cast<f32>(substeps - 1 - sub) * subDt;
                        const i32 resetFlag = (doBrazierWarmup && sub == 0) ? 1 : 0;
                        dispatchGrid(m_fluidSet, 0, gxF, gyF, gzF, 0u, 0, resetFlag, subDt, subT);
                        dispatchGrid(m_fluidSet, 0, gxF, gyF, gzF, 1u, 1, 0, subDt, subT);
                        for (i32 it = 0; it < 8; ++it) {
                            dispatchGrid(m_fluidSet, 0, gxF, gyF, gzF, static_cast<u32>(it & 1), 2, it, subDt, subT);
                        }
                        dispatchGrid(m_fluidSet, 0, gxF, gyF, gzF, 0u, 3, 0, subDt, subT);
                        dispatchGrid(m_fluidSet, 0, gxF, gyF, gzF, 1u, 4, resetFlag, subDt, subT);
                    }
                    transitionImageLayout(c, m_fluidVelA.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        rtOrCompStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                    m_fluidVelA.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    transitionImageLayout(c, m_fluidFieldA.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        rtOrCompStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                    m_fluidFieldA.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }

                if (runArena) {
                    const int substeps = 1;
                    const f32 subDt = frameDt;
                    const u32 gxA = ARENA_FLUID_W / 8u, gyA = ARENA_FLUID_H / 8u, gzA = ARENA_FLUID_D / 8u;
                    if (refreshArenaSolid) {
                        // Stage -1: True 3D bidirectional uTLAS solid-obstacle voxelization (preserves open air under cars & arches!)
                        dispatchGrid(m_arenaFluidSet, 1, gxA, gyA, gzA, 0u, -1, 0, subDt, simTimeBase);
                    }
                    for (int sub = 0; sub < substeps; ++sub) {
                        const f32 subT = simTimeBase - static_cast<f32>(substeps - 1 - sub) * subDt;
                        const i32 resetFlag = (doArenaClear && sub == 0) ? 1 : 0;
                        const i32 initFlag  = (resetFlag != 0) ? 1 : ((hasArenaScroll && sub == 0) ? 2 : 0);
                        dispatchGrid(m_arenaFluidSet, 1, gxA, gyA, gzA, 0u, 0, initFlag, subDt, subT);
                        dispatchGrid(m_arenaFluidSet, 1, gxA, gyA, gzA, 1u, 1, 0, subDt, subT);
                        for (i32 it = 0; it < 8; ++it) {
                            dispatchGrid(m_arenaFluidSet, 1, gxA, gyA, gzA, static_cast<u32>(it & 1), 2, it, subDt, subT);
                        }
                        dispatchGrid(m_arenaFluidSet, 1, gxA, gyA, gzA, 0u, 3, initFlag, subDt, subT);
                        dispatchGrid(m_arenaFluidSet, 1, gxA, gyA, gzA, 1u, 4, resetFlag, subDt, subT);
                    }
                    transitionImageLayout(c, m_arenaVelA.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        rtOrCompStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                    m_arenaVelA.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    transitionImageLayout(c, m_arenaFieldA.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        rtOrCompStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                    m_arenaFieldA.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }

                // Build exact 2048-cell Coarse Emissive Pyro Power & Prefix-Sum CDF (0% empty-box miss rate, gain=1.0 exact!)
                if (!simOnly && m_pyroCdfPipe != VK_NULL_HANDLE && m_pyroEmissiveCdfSSBO.buffer != VK_NULL_HANDLE) {
                    vkCmdFillBuffer(c, m_pyroEmissiveCdfSSBO.buffer, 0, 16, 0);
                    VkMemoryBarrier2 mbClr{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mbClr.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    mbClr.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    mbClr.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mbClr.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    VkDependencyInfo depClr{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    depClr.memoryBarrierCount = 1;
                    depClr.pMemoryBarriers = &mbClr;
                    vkCmdPipelineBarrier2(c, &depClr);

                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pyroCdfPipe);
                    VkDescriptorSet cdfSets[2] = {s0, s1};
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, cdfSets, 0, nullptr);
                    i32 pass0 = 0;
                    vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass0);
                    vkCmdDispatch(c, PYRO_CDF_MAX_CELLS / 64u, 1u, 1u);
                    fluidBarrier();

                    i32 pass1 = 1;
                    vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass1);
                    vkCmdDispatch(c, 1u, 1u, 1u);

                    VkMemoryBarrier2 mbDone{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mbDone.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mbDone.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    mbDone.dstStageMask = rtOrCompStage;
                    mbDone.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                    VkDependencyInfo depDone{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    depDone.memoryBarrierCount = 1;
                    depDone.pMemoryBarriers = &mbDone;
                    vkCmdPipelineBarrier2(c, &depDone);
                }
            });
    }

    // 2. World-Anchored 2D GPU Shallow-Water Runoff + Gravity-Capillary Wave PDE (1024x1024x3) AFTER FireFluidSim (reads live flame T for evaporation!)
    if (m_hasWaterWaveThisFrame) {
        const bool doWaveClear = m_waterWaveNeedsClear;
        m_waterWaveNeedsClear = false;
        rg.addPass("WaterWavePDE", {
            {&m_waterWaveA, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, doWaveClear, frameDt, rtOrCompStage](VkCommandBuffer c) {
            struct WaterWavePC { i32 substep; i32 resetFlag; f32 dt; f32 coarseDt; };
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_waterWavePipe);
            // Fixed 2 substeps at 512x512 (fineLimit=13.37ms) prevents the 4-substep feedback spiral during rain.
            const f32 clampedWaveDt = std::min(frameDt, 0.025f);
            const i32 waveSubsteps = 2;
            const f32 subDt = clampedWaveDt * 0.5f;
            const u32 wg = WATER_WAVE_RES / 16u;
            for (i32 sub = 0; sub < waveSubsteps; ++sub) {
                VkDescriptorSet sets[2] = {s0, m_waterWaveSet[static_cast<u32>(sub & 1)]};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_waterWavePipeLayout, 0, 2, sets, 0, nullptr);
                const i32 rst = (doWaveClear && sub < 2) ? 1 : ((sub == 0) ? 2 : 0);
                WaterWavePC pc{sub, rst, subDt, clampedWaveDt*.5f};
                vkCmdPushConstants(c, m_waterWavePipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, wg, wg, sub<2 ? WATER_WAVE_LAYERS : 1u);
                if (sub + 1 < waveSubsteps) {
                    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers = &mb;
                    vkCmdPipelineBarrier2(c, &dep);
                }
            }
            transitionImageLayout(c, m_waterWaveA.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                rtOrCompStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            m_waterWaveA.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        });
    }

    if (simOnly) {
        rg.execute(m_ctx, cmd);
        return;
    }

    const bool coastalMarineSky = std::string_view(m_loadedEnvMapPath).ends_with("-air-v1.hdr")
                               && aether::wind::weatherEnabled()
                               && (m_marineSkyPipe != VK_NULL_HANDLE);
    const bool envDomeRisActive = (m_envMap.view != VK_NULL_HANDLE) && (m_envMipLevels > 1u)
                               && (m_lastEnvIntensity > 0.0f) && (m_lastSunIntensity <= 0.01f);
    const bool fastDryScene = (m_accumFrameCount <= 1u)
                           && (m_emissiveCount == 0u)
                           && !pyroVolActive
                           && !m_hasActiveParticleSources
                           && !m_hasWaterWaveThisFrame
                           && (settings.rainWetness <= 1e-4f)
                           && !m_sceneHasProcedural
                           && !m_sceneHasSubsurface
                           && !m_sceneHasStaticAlphaTest
                           && !envDomeRisActive;
    const bool fastDryRR = dlssRR && fastDryScene
                        && (m_lastSunIntensity > 0.01f)
                        && !m_lightingCutThisFrame
                        && (m_radCacheAge > 14u)
                        && (m_dynamicLightingHoldFrames == 0u);
    const bool wetSky = !fastDryRR && coastalMarineSky && dlssRR && settings.restirDIEnabled
                       && (settings.rainWetness > 1e-4f || m_hasWaterWaveThisFrame)
                       && m_lastSunDir.y > -.02f && !m_sceneHasBlendMats && m_restirDIWetCoastalPipe && m_pathtraceSpecWetCoastalRt.pipe && m_pathtraceGiWetCoastalRt.pipe
                       && m_useRtSpec && m_useRtGi && m_pathtraceSpecRt.pipe && m_pathtraceGiRt.pipe && m_ctx.supportsRayTracingPipeline()
                       && m_accumFrameCount <= 1u && m_emissiveCount == 0u && !pyroVolActive && !m_hasActiveParticleSources
                       && !m_sceneHasProcedural && !m_sceneHasSubsurface && !m_sceneHasStaticAlphaTest && !envDomeRisActive
                       && m_lastSunIntensity > .01f && !m_lightingCutThisFrame && m_radCacheAge > 14u && m_dynamicLightingHoldFrames == 0u;
    const bool useMarineLuts = wetSky || (coastalMarineSky && fastDryRR && settings.restirDIEnabled);
    GpuImage* skyVisWrite = &m_marineSkyVis[p];
    GpuImage* skyVisRead  = &m_marineSkyVis[1u - p];

    if (settings.restirDIEnabled) {
        const bool useRtGbuf = m_useRtGbuf && m_ctx.supportsRayTracingPipeline() && (m_gbufferRt.pipe != VK_NULL_HANDLE);
        const RtRayGenPass* gbufRt = &m_gbufferRt;
        if (useRtGbuf && fastDryScene) {
            if (!m_sceneHasBlendMats && m_gbufferFastNoBlendRt.pipe != VK_NULL_HANDLE) gbufRt = &m_gbufferFastNoBlendRt;
            else if (m_gbufferFastRt.pipe != VK_NULL_HANDLE) gbufRt = &m_gbufferFastRt;
        } else if (useRtGbuf && !m_sceneHasProcedural && !m_sceneHasSubsurface && !m_sceneHasStaticAlphaTest && !m_sceneHasBlendMats
                   && m_gbufferWetNoBlendRt.pipe != VK_NULL_HANDLE) {
            gbufRt = &m_gbufferWetNoBlendRt;
        }
        const VkPipelineStageFlags2 gbufStage = useRtGbuf
            ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        rg.addPass(useRtGbuf ? "GBufferRT_Pipe" : "GBufferRT", {
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specRaw,     VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, useRtGbuf, gbufRt, s0, s1, gx, gy](VkCommandBuffer c) {
            VkDescriptorSet sets[2] = {s0, s1};
            if (useRtGbuf) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, gbufRt->pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                VkStridedDeviceAddressRegionKHR empty{};
                vkCmdTraceRaysKHR(c, &gbufRt->rgen, &empty, &empty, &empty, m_renderWidth, m_renderHeight, 1);
            } else {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_gbufferPipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                vkCmdDispatch(c, gx, gy, 1);
            }
        });

        if (useMarineLuts) {
            const glm::ivec2 beamAnchor(
                static_cast<i32>(std::floor(camera.position.x * 0.125f)),
                static_cast<i32>(std::floor(camera.position.z * 0.125f)));
            const bool needBasePrep = !m_marinePrepValid || m_lightingCutThisFrame;
            const bool anchorMoved = (beamAnchor != m_lastBeamAnchor);
            const bool fullStage0 = needBasePrep || anchorMoved;
            const bool runStage1 = needBasePrep || ((m_frameIndex & 15u) == 4u);
            const i32 stage0Code = fullStage0 ? 0 : (4 + static_cast<i32>(m_frameIndex & 7u));
            m_marinePrepValid = true;
            m_lastBeamAnchor = beamAnchor;
            std::vector<PassResourceAccess> prepAccess;
            prepAccess.push_back({&m_cloudBeamMap, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            if (runStage1) prepAccess.push_back({&m_marineSkyInd, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            rg.addPass("MarineSkyPrep", prepAccess, [&, s0, s1, fullStage0, stage0Code, runStage1](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_marineSkyPipe);
                VkDescriptorSet sets[2] = {s0, s1};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
                i32 st0 = stage0Code;
                vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &st0);
                const u32 beamGy = fullStage0 ? ((CLOUD_BEAM_RES + 7u) / 8u) : ((CLOUD_BEAM_RES / 8u + 7u) / 8u);
                vkCmdDispatch(c, (CLOUD_BEAM_RES + 7u) / 8u, beamGy, 1u);
                if (runStage1) {
                    i32 stage1 = 1;
                    vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &stage1);
                    vkCmdDispatch(c, (MARINE_IND_W + 7u) / 8u, (MARINE_IND_H + 7u) / 8u, 1u);
                }
            });
        }

        if (m_emissiveCount > 0u || pyroVolActive || envDomeRisActive) {
            rg.addPass("ReSTIR_DI_Init", {
                {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {ndRead,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
            }, [&](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirDIPipe);
                VkDescriptorSet sets[2] = {s0, s1};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
                i32 pass = 0;
                vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass);
                vkCmdDispatch(c, gx, gy, 1);

                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(c, &dep);
            });
        }

        std::vector<PassResourceAccess> diAccess = {
            {&m_specRaw,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_directSpec,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        };
        if (useMarineLuts) {
            diAccess.push_back({&m_cloudBeamMap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        }
        VkPipeline diPipe = wetSky ? m_restirDIWetCoastalPipe : (useMarineLuts && m_restirDICoastalPipe != VK_NULL_HANDLE)
            ? m_restirDICoastalPipe
            : ((fastDryRR && m_restirDIFastPipe != VK_NULL_HANDLE) ? m_restirDIFastPipe : m_restirDIPipe);
        rg.addPass("ReSTIR_DI_Spat", diAccess, [&, diPipe, s0, s1, gx, gy](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, diPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 pass = 1;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass);
            vkCmdDispatch(c, gx, gy, 1);
        });
    }

    if (!settings.restirDIEnabled) {
        rg.addPass("PathTrace_Ref", {
            {&m_rawRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specRaw,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pathtraceRefPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, gx, gy, 1);
        });
    } else {
        const bool useRtSpec = m_useRtSpec && m_ctx.supportsRayTracingPipeline() && (m_pathtraceSpecRt.pipe != VK_NULL_HANDLE);
        const VkPipelineStageFlags2 specStage = useRtSpec
            ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        const bool useRtGI = m_useRtGi && m_ctx.supportsRayTracingPipeline() && (m_pathtraceGiRt.pipe != VK_NULL_HANDLE);
        const VkPipelineStageFlags2 giStage = useRtGI
            ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        const bool clearRadCacheNow = m_radCacheNeedsClear;
        m_radCacheNeedsClear = false;
        const bool prewarmRadCacheOnCut = clearRadCacheNow && settings.radianceCacheEnabled && (m_radianceCacheSSBO.buffer != VK_NULL_HANDLE);

        std::vector<PassResourceAccess> giAccess = {
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,         VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_rawRadiance,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specRaw,        VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        };

        if (prewarmRadCacheOnCut) {
            // Same-frame Radiance Cache Pre-Warm on hard 1-frame lighting cuts (0.00 ms on all non-cut frames!):
            // Flushes stale radCache, traces 100%-pixel 2-bounce + coarse LOD 2/3 prewarm, and resolves 360K+ fresh samples
            // BEFORE PathTrace_Spec_RT and PathTrace_GI_RT execute so Frame 0 of every lighting cut queries a warm cache!
            rg.addPass("RadCache_CutPrewarm", giAccess, [&, useRtGI, specStage, giStage, s0, s1, gx, gy](VkCommandBuffer c) {
                vkCmdFillBuffer(c, m_radianceCacheSSBO.buffer, 0, m_radianceCacheSSBO.size, 0);
                VkMemoryBarrier2 mbClr{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mbClr.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                mbClr.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mbClr.dstStageMask = giStage | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mbClr.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo depClr{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                depClr.memoryBarrierCount = 1;
                depClr.pMemoryBarriers = &mbClr;
                vkCmdPipelineBarrier2(c, &depClr);

                VkDescriptorSet sets[2] = {s0, s1};
                if (useRtGI) {
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pathtraceGiRt.pipe);
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                    VkStridedDeviceAddressRegionKHR empty{};
                    vkCmdTraceRaysKHR(c, &m_pathtraceGiRt.rgen, &empty, &empty, &empty, m_renderWidth, m_renderHeight, 1);
                } else {
                    vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pathtracePipe);
                    vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                    vkCmdDispatch(c, gx, gy, 1);
                }

                VkMemoryBarrier2 mbGi{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mbGi.srcStageMask = giStage;
                mbGi.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mbGi.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mbGi.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo depGi{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                depGi.memoryBarrierCount = 1;
                depGi.pMemoryBarriers = &mbGi;
                vkCmdPipelineBarrier2(c, &depGi);

                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_cacheResolvePipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                vkCmdDispatch(c, RADIANCE_CACHE_SIZE / 64, 1, 1);

                VkMemoryBarrier2 mbRes{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mbRes.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mbRes.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mbRes.dstStageMask = specStage | giStage;
                mbRes.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo depRes{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                depRes.memoryBarrierCount = 1;
                depRes.pMemoryBarriers = &mbRes;
                vkCmdPipelineBarrier2(c, &depRes);
            });
        }

        std::vector<PassResourceAccess> specAccess = {
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directSpec,  VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_specRaw,     VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        };
        if (useMarineLuts) {
            specAccess.push_back({&m_cloudBeamMap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, specStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            specAccess.push_back({&m_marineSkyInd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, specStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        }
        const RtRayGenPass* specRt = &m_pathtraceSpecRt;
        if (useRtSpec) {
            if (wetSky) specRt = &m_pathtraceSpecWetCoastalRt;
            else if (useMarineLuts && m_pathtraceSpecCoastalRt.pipe != VK_NULL_HANDLE) specRt = &m_pathtraceSpecCoastalRt;
            else if (fastDryRR && m_pathtraceSpecFastRt.pipe != VK_NULL_HANDLE)   specRt = &m_pathtraceSpecFastRt;
        }
        rg.addPass(useRtSpec ? "PathTrace_Spec_RT" : "PathTrace_Spec", specAccess, [&, useRtSpec, specRt, clearRadCacheNow, prewarmRadCacheOnCut, specStage, giStage, s0, s1, gx, gy](VkCommandBuffer c) {
            if (clearRadCacheNow && !prewarmRadCacheOnCut && m_radianceCacheSSBO.buffer) {
                vkCmdFillBuffer(c, m_radianceCacheSSBO.buffer, 0, m_radianceCacheSSBO.size, 0);
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                mb.dstStageMask = specStage | giStage;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(c, &dep);
            }
            VkDescriptorSet sets[2] = {s0, s1};
            if (useRtSpec) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, specRt->pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                VkStridedDeviceAddressRegionKHR empty{};
                vkCmdTraceRaysKHR(c, &specRt->rgen, &empty, &empty, &empty, m_renderWidth, m_renderHeight, 1);
            } else {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pathtraceSpecPipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                vkCmdDispatch(c, gx, gy, 1);
            }
        });

        const bool splitGiFast = fastDryRR && settings.radianceCacheEnabled
                              && !clearRadCacheNow && !prewarmRadCacheOnCut && useRtGI;
        const RtRayGenPass* giQueryRt = &m_pathtraceGiRt;
        const RtRayGenPass* giUpdateRt = nullptr;
        bool giSkippedCoastalSky = false;
        if (wetSky && useRtGI) {
            giAccess.push_back({&m_directSpec,VK_IMAGE_LAYOUT_GENERAL,giStage,VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            giQueryRt = &m_pathtraceGiWetCoastalRt;
            static const bool combined=aether::envCStr("IV_COMBINED_WET_GI")!=nullptr;
            if(!combined && settings.radianceCacheEnabled && !clearRadCacheNow && !prewarmRadCacheOnCut &&
               m_wetQuery.pipe && m_wetUpdate.pipe){
                giQueryRt=&m_wetQuery;
                giUpdateRt=&m_wetUpdate;
            }
            giSkippedCoastalSky = true;
        } else if (splitGiFast) {
            if (useMarineLuts && m_pathtraceGiCoastalQueryRt.pipe != VK_NULL_HANDLE && m_pathtraceGiCoastalUpdateRt.pipe != VK_NULL_HANDLE) {
                giQueryRt = &m_pathtraceGiCoastalQueryRt;
                giUpdateRt = &m_pathtraceGiCoastalUpdateRt;
                giSkippedCoastalSky = true;
            } else if (!useMarineLuts && m_pathtraceGiFastQueryRt.pipe != VK_NULL_HANDLE && m_pathtraceGiFastUpdateRt.pipe != VK_NULL_HANDLE) {
                giQueryRt = &m_pathtraceGiFastQueryRt;
                giUpdateRt = &m_pathtraceGiFastUpdateRt;
            }
        }
        if (giSkippedCoastalSky) {
            giAccess.push_back({&m_cloudBeamMap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, giStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            giAccess.push_back({&m_marineSkyInd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, giStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        }

        rg.addPass(useRtGI ? "PathTrace_GI_RT" : "PathTrace_GI", giAccess, [&, useRtGI, giQueryRt, s0, s1, gx, gy](VkCommandBuffer c) {
            VkDescriptorSet sets[2] = {s0, s1};
            if (useRtGI) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, giQueryRt->pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                VkStridedDeviceAddressRegionKHR empty{};
                vkCmdTraceRaysKHR(c, &giQueryRt->rgen, &empty, &empty, &empty, m_renderWidth, m_renderHeight, 1);
            } else {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pathtracePipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                vkCmdDispatch(c, gx, gy, 1);
            }
        });

        if (giUpdateRt) {
            std::vector<PassResourceAccess> updAccess = {
                {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
            };
            if (giSkippedCoastalSky) {
                updAccess.push_back({&m_cloudBeamMap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, giStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
                updAccess.push_back({&m_marineSkyInd, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, giStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            }
            rg.addPass("RadCache_Update", updAccess, [&, giUpdateRt, s0, s1](VkCommandBuffer c) {
                VkDescriptorSet sets[2] = {s0, s1};
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, giUpdateRt->pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                VkStridedDeviceAddressRegionKHR empty{};
                vkCmdTraceRaysKHR(c, &giUpdateRt->rgen, &empty, &empty, &empty,
                                  (m_renderWidth + 7u) / 8u, (m_renderHeight + 7u) / 8u, 1u);
            });
        }

        if (giSkippedCoastalSky) {
            rg.addPass("MarineSkyCloud", {
                {&m_gPosDepth,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_marineCloudTile, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
            }, [&, s0, s1](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_marineSkyPipe);
                VkDescriptorSet sets[2] = {s0, s1};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
                i32 stage2 = 2;
                vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &stage2);
                const u32 tileW = (m_renderWidth + 7u) / 8u;
                const u32 tileH = (m_renderHeight + 3u) / 4u;
                vkCmdDispatch(c, (tileW + 7u) / 8u, (tileH + 7u) / 8u, 1u);
            });

            rg.addPass("MarineSky", {
                {&m_gPosDepth,       VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_motionId,        VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_marineCloudTile, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
                {skyVisRead,         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
                {skyVisWrite,        VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
                {&m_rawRadiance,     VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
            }, [&, s0, s1, gx, gy](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_marineSkyPipe);
                VkDescriptorSet sets[2] = {s0, s1};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
                i32 stage3 = 3;
                vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &stage3);
                vkCmdDispatch(c, gx, gy, 1u);
            });
        }

        // Note: 3D Temporal Froxel Volumetric passes run right after CacheResolve so they sample fresh radCache GI!
    }

    const VkPipelineStageFlags2 giProducerStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        | (m_ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);

    if (settings.radianceCacheEnabled) {
        rg.addPass("CacheResolve", {}, [&, giProducerStage](VkCommandBuffer c) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = giProducerStage;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(c, &dep);

            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_cacheResolvePipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, RADIANCE_CACHE_SIZE / 64, 1, 1);
        });
    }

    // Temporal fog, with exponential radial depth, multi-scatter and cache lighting.
    if (volumetricActive) {
        rg.addPass("VolFroxelInject", {
            {&m_gPosDepth, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {volRead,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {volWrite,     VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, s1](VkCommandBuffer c) {
            if (settings.radianceCacheEnabled) {
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(c, &dep);
            }
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_volInjectPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, (VOL_FROXEL_W + 7u) / 8u, (VOL_FROXEL_H + 7u) / 8u, (VOL_FROXEL_D + 3u) / 4u);
        });

        rg.addPass("VolFroxelInteg", {
            {volWrite,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_volFroxelAccum, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, s1](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_volIntegratePipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, (VOL_FROXEL_W + 7u) / 8u, (VOL_FROXEL_H + 7u) / 8u, 1u);
        });
    }

    // Pre-DLSS Path-Traced Heterogeneous Volumetric Fire & Smoke (render resolution, Planckian emission + multi-scatter NEE + 3D fluid MVs)
    if (pyroVolActive) {
        rg.addPass("VolPyroRT", {
            {&m_gPosDepth,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_pyroVolRadTrans,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_pyroVolMotionDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, s1, gx, gy, volumetricActive](VkCommandBuffer c) {
            if (settings.radianceCacheEnabled && !volumetricActive) {
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(c, &dep);
            }
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_volPyroRtPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, gx, gy, 1u);
        });
    }

    // Run ReSTIR GI (temporal + spatial) ONLY for SVGF / DLSS-SR.
    // Under DLSS 4.5 Ray Reconstruction, feed pure 100% full-res uncorrelated 1-SPP GI + world-space radiance cache
    // directly into DLSS-RR (0 spatial/temporal correlation -> eliminates low-frequency dark-hallway/alcove boiling!).
    if (settings.restirDIEnabled && settings.restirGIEnabled && !dlssRR) {
        rg.addPass("ReSTIR_GI_Temp", {
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {ndRead,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
        }, [&, giProducerStage](VkCommandBuffer c) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = giProducerStage;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(c, &dep);

            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirGIPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 pass = 0;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass);
            vkCmdDispatch(c, gx, gy, 1);
        });

        rg.addPass(dlssRR ? "ReSTIR_GI_RIS" : "ReSTIR_GI_Spat", {
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_rawRadiance,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specRaw,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
        }, [&, giProducerStage](VkCommandBuffer c) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | giProducerStage;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(c, &dep);

            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirGIPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 pass = 1;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass);
            vkCmdDispatch(c, gx, gy, 1);
        });
    }

    if (!dlssRR) {
        rg.addPass("TemporalSVGF", {
            {&m_rawRadiance,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_specRaw,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_albedoHistory, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_gPosDepth,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {histRead,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {specRead,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {momRead,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {ndRead,           VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {histWrite,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {specWrite,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {momWrite,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {ndWrite,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_denoisePong,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specPong,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_currMoments,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_temporalPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, gx, gy, 1);
        });

        rg.addPass("AtrousDenoise", {
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_currMoments, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_denoisePing, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_denoisePong, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specPing,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specPong,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_atrousPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_atrousPipeLayout, 0, 2, sets, 0, nullptr);
            const int steps6[6] = {1, 2, 4, 8, 12, 3};
            const int steps4[4] = {1, 2, 4, 8};
            const int passCount = (settings.atrousPasses <= 4u) ? 4 : 6;
            const int* steps = (passCount == 4) ? steps4 : steps6;
            for (int p = 0; p < passCount; ++p) {
                i32 pc[2] = {steps[p], p};
                vkCmdPushConstants(c, m_atrousPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), pc);
                vkCmdDispatch(c, gx, gy, 1);
                if (p < passCount - 1) {
                    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                    mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                    mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                    dep.memoryBarrierCount = 1;
                    dep.pMemoryBarriers = &mb;
                    vkCmdPipelineBarrier2(c, &dep);
                }
            }
        });
    }

    std::size_t splitPassIdx = 0;
    if (midFrameSplit && dlssActive && m_dlssFGActiveThisFrame) {
        splitPassIdx = rg.passCount();
        rg.executeRange(m_ctx, cmd, 0u, splitPassIdx, false);
        VkCommandBuffer backCmd = midFrameSplit();
        if (backCmd == VK_NULL_HANDLE) {
            return;
        }
        cmd = backCmd;
    }

    if (dlssActive) {
        const bool doReset = (m_frameIndex == 0u) || m_dlssNeedsReset;
        m_dlssNeedsReset = false;
        if (doReset) {
            m_dlssFGFrameId = 0;
            m_dlssFGHasValidInterp = false;
            m_fgHasPrevReal = false;
        }
        i32 cutStabStep = 0;
        if (dlssRR) {
            if (m_lightingCutThisFrame || (doReset && m_frameIndex > 0u)) {
                cutStabStep = 12;
            } else if (m_radCacheFastFrames >= 5u) {
                cutStabStep = std::clamp(static_cast<i32>(m_radCacheFastFrames) - 4, 1, 11);
            }
        }
        const i32 dlssPrepPackedMode = (dlssRR ? 1 : 0) | (cutStabStep << 8);

        std::vector<PassResourceAccess> prepAccess = {
            {&m_rawRadiance,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directRadiance,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_specRaw,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,           VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gPosDepth,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_dlssColor,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_dlssMotion,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_dlssDepth,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        };
        if (dlssSR) {
            prepAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            prepAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        } else {
            prepAccess.push_back({ndRead,             VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            prepAccess.push_back({ndWrite,            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({&m_dlssDiffAlbedo,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({&m_dlssSpecAlbedo,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({&m_dlssNormalsRough,VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({&m_dlssSpecHitDist, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({&m_dlssSpecMotion,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
        }
        if (pyroVolActive) {
            prepAccess.push_back({&m_pyroVolRadTrans,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            prepAccess.push_back({&m_pyroVolMotionDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        }
        rg.addPass("DlssPrep", prepAccess, [&, dlssPrepPackedMode, s0, s1, gx, gy](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_dlssPrepPipe);
            VkDescriptorSet sets[3] = {s0, s1, m_dlssPrepSet};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_dlssPrepPipeLayout, 0, 3, sets, 0, nullptr);
            i32 mode = dlssPrepPackedMode;
            vkCmdPushConstants(c, m_dlssPrepPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &mode);
            vkCmdDispatch(c, gx, gy, 1);
        });

        // Match GPU halton23_32(m_frameIndex) jitter to the exact bit
        auto halton32 = [](u32 i) -> glm::vec2 {
            u32 idx = (i & 31u) + 1u;
            f32 x = 0.0f, f = 0.5f; u32 n = idx;
            while (n > 0u) { x += f * static_cast<f32>(n & 1u); n >>= 1u; f *= 0.5f; }
            f32 y = 0.0f, g = 1.0f / 3.0f; n = idx;
            while (n > 0u) { y += g * static_cast<f32>(n % 3u); n /= 3u; g /= 3.0f; }
            return {x, y};
        };
        glm::vec2 jit = halton32(m_frameIndex);
        f32 jitterX = 0.5f - jit.x;
        f32 jitterY = 0.5f - jit.y;

        constexpr VkPipelineStageFlags2 kDlssStages =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        constexpr VkAccessFlags2 kDlssReadAccess =
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_TRANSFER_READ_BIT;
        constexpr VkAccessFlags2 kDlssWriteAccess =
            VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        std::vector<PassResourceAccess> dlssAccess = {
            {&m_dlssColor,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess},
            {&m_dlssMotion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess},
            {&m_dlssDepth,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess},
            {&m_dlssOutput, VK_IMAGE_LAYOUT_GENERAL,                  kDlssStages, kDlssWriteAccess}
        };
        if (dlssRR) {
            dlssAccess.push_back({&m_dlssDiffAlbedo,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess});
            dlssAccess.push_back({&m_dlssSpecAlbedo,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess});
            dlssAccess.push_back({&m_dlssNormalsRough, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess});
            dlssAccess.push_back({&m_dlssSpecHitDist,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess});
            dlssAccess.push_back({&m_dlssSpecMotion,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kDlssStages, kDlssReadAccess});
        }
        rg.addPass(dlssRR ? "NVIDIA_DLSS_RR" : "NVIDIA_DLSS_SR", dlssAccess,
            [&, dlssRR, jitterX, jitterY, doReset](VkCommandBuffer c) {
                if (dlssRR) {
                    DlssRRInputs rr{};
                    rr.color = &m_dlssColor;
                    rr.output = &m_dlssOutput;
                    rr.depth = &m_dlssDepth;
                    rr.motionVectors = &m_dlssMotion;
                    rr.diffuseAlbedo = &m_dlssDiffAlbedo;
                    rr.specularAlbedo = &m_dlssSpecAlbedo;
                    rr.normalsRough = &m_dlssNormalsRough;
                    rr.specHitDist = &m_dlssSpecHitDist;
                    rr.specMotionVectors = &m_dlssSpecMotion;
                    rr.worldToView = camera.viewMatrix();
                    rr.viewToClip = camera.projMatrix();
                    rr.renderWidth = m_renderWidth;
                    rr.renderHeight = m_renderHeight;
                    rr.jitterOffsetX = jitterX;
                    rr.jitterOffsetY = jitterY;
                    rr.frameTimeMs = m_lastFrameDtMs;
                    rr.reset = doReset;
                    m_dlss.evaluateRR(c, rr);
                } else {
                    DlssSRInputs sr{};
                    sr.color = &m_dlssColor;
                    sr.output = &m_dlssOutput;
                    sr.depth = &m_dlssDepth;
                    sr.motionVectors = &m_dlssMotion;
                    sr.renderWidth = m_renderWidth;
                    sr.renderHeight = m_renderHeight;
                    sr.jitterOffsetX = jitterX;
                    sr.jitterOffsetY = jitterY;
                    sr.frameTimeMs = m_lastFrameDtMs;
                    sr.reset = doReset;
                    m_dlss.evaluateSR(c, sr);
                }
            });
    }

    {
        std::vector<PassResourceAccess> aeAccess;
        if (dlssActive) {
            aeAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        } else {
            if (settings.denoiserEnabled) {
                aeAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
                aeAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
                aeAccess.push_back({&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            } else {
                aeAccess.push_back({&m_rawRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
                aeAccess.push_back({&m_specRaw,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            }
            if (pyroVolActive) {
                aeAccess.push_back({&m_pyroVolRadTrans, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            }
        }
        rg.addPass("AutoExposure", aeAccess, [&, s0, s1, deferExposureBarrier = (!particlesActive && !fxPrepActive && settings.bloomEnabled)](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_autoExposurePipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, 1, 1, 1);

            // When Bloom runs immediately after AutoExposure (and Bloom does not read uExposure),
            // defer the m_exposureSSBO barrier until ToneMap so AutoExposure overlaps with BloomDown!
            if (!deferExposureBarrier) {
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
                mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
                mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.memoryBarrierCount = 1;
                dep.pMemoryBarriers = &mb;
                vkCmdPipelineBarrier2(c, &dep);
            }
        });
    }

    if (particlesActive) {
        m_particleWork.dispatched(m_lastFrameDtMs * .001f);
        rg.addPass("ParticlesSim", {}, [&, s0, s1](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_particlesSimPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, (GPU_PARTICLE_COUNT + 63u) / 64u, 1u, 1u);

            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(c, &dep);
        });
    }

    if (fxPrepActive) {
        std::vector<PassResourceAccess> fxAccess = {
            {&m_gPosDepth,          VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,           VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_specRaw,            VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_volFroxelAccum,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {&m_pyroVolRadTrans,    VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_pyroVolMotionDepth, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {&m_fxHDR,              VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        };
        if (dlssActive) {
            fxAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        } else {
            fxAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            fxAccess.push_back({&m_albedo,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            fxAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        }
        rg.addPass("SceneFxPrep", fxAccess, [&, s0, s1](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_sceneFxPrepPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 passIdx = 1;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &passIdx);
            vkCmdDispatch(c, (m_width + 15u) / 16u, (m_height + 15u) / 16u, 1u);
        });
    }

    if (postDofActive) {
        rg.addPass("DofBokeh_Gather", {
            {&m_fxHDR,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {&m_dofHDR, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, s1, outGx, outGy](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_dofBokehPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 passIdx = 0;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &passIdx);
            vkCmdDispatch(c, outGx, outGy, 1u);
        });
        rg.addPass("DofBokeh_Smooth", {
            {&m_dofHDR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {&m_fxHDR,  VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, s1, outGx, outGy](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_dofBokehPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 passIdx = 1;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &passIdx);
            vkCmdDispatch(c, outGx, outGy, 1u);
        });
    }

    if (settings.bloomEnabled) {
        for (u32 i = 0; i < BLOOM_MIPS; ++i) {
            GpuImage* srcImg = (i == 0)
                ? (fxPrepActive ? &m_fxHDR : (dlssActive ? &m_dlssOutput : &m_denoisePong))
                : &m_bloomMips[i - 1];
            GpuImage* dstImg = &m_bloomMips[i];
            const bool fullResSrc = (i == 0) && (postDofActive || fxPrepActive || dlssActive);
            i32 srcW = (i == 0 && !fullResSrc) ? static_cast<i32>(m_renderWidth) : static_cast<i32>(srcImg->width);
            i32 srcH = (i == 0 && !fullResSrc) ? static_cast<i32>(m_renderHeight) : static_cast<i32>(srcImg->height);

            std::vector<PassResourceAccess> bAccess = {
                {srcImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
                {dstImg, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
            };
            if (i == 0 && !fxPrepActive) {
                bAccess.push_back({&m_specPong,        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
                bAccess.push_back({&m_gPosDepth,       VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
                bAccess.push_back({&m_volFroxelAccum,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
                if (!dlssActive) {
                    bAccess.push_back({&m_albedo, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
                }
            }
            rg.addPass("BloomDown", bAccess, [&, i, srcW, srcH, dstImg, bloomThresholdNits, s0, s1](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_bloomDownPipe);
                VkDescriptorSet sets[3] = {s0, s1, m_bloomDownSets[i]};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_bloomPipeLayout, 0, 3, sets, 0, nullptr);
                struct { i32 mip, sw, sh; f32 thresh; } pc{static_cast<i32>(i), srcW, srcH, bloomThresholdNits};
                vkCmdPushConstants(c, m_bloomPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, (dstImg->width + 7) / 8, (dstImg->height + 7) / 8, 1);
            });
        }

        for (i32 i = static_cast<i32>(BLOOM_MIPS) - 2; i >= 0; --i) {
            GpuImage* srcImg = &m_bloomMips[i + 1];
            GpuImage* dstImg = &m_bloomMips[i];
            i32 srcW = static_cast<i32>(srcImg->width);
            i32 srcH = static_cast<i32>(srcImg->height);

            rg.addPass("BloomUp", {
                {srcImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
                {dstImg, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
            }, [&, i, srcW, srcH, dstImg, s0, s1](VkCommandBuffer c) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_bloomUpPipe);
                VkDescriptorSet sets[3] = {s0, s1, m_bloomUpSets[i]};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_bloomPipeLayout, 0, 3, sets, 0, nullptr);
                struct { i32 mip, sw, sh; f32 radius; } pc{i, srcW, srcH, 1.3f};
                vkCmdPushConstants(c, m_bloomPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, (dstImg->width + 7) / 8, (dstImg->height + 7) / 8, 1);
            });
        }
    }

    const bool fastDlssTonemap = !referenceFrameWork && dlssActive && !fxPrepActive
        && settings.debugView == DebugViewMode::Beauty && m_accumFrameCount <= 1u;
    std::vector<PassResourceAccess> tmAccess;
    tmAccess.reserve(17);
    if (!fastDlssTonemap) {
        tmAccess.push_back({&m_albedo,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        tmAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        tmAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        tmAccess.push_back({&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        tmAccess.push_back({&m_currMoments, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        tmAccess.push_back({&m_rawRadiance, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        tmAccess.push_back({&m_specRaw,     VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        tmAccess.push_back({&m_taaHistory,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        tmAccess.push_back({&m_taaCurr,     VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
    }
    tmAccess.push_back({&m_motionId,        VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
    tmAccess.push_back({&m_gPosDepth,       VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
    tmAccess.push_back({&m_bloomMips[0],    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    tmAccess.push_back({&m_volFroxelAccum,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    tmAccess.push_back({&m_outputLDR,       VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
    if (dlssActive) {
        tmAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    }
    if (fxPrepActive) {
        tmAccess.push_back({&m_fxHDR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    }
    if (useMarineLuts) {
        tmAccess.push_back({&m_cloudBeamMap, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    }
    const bool needDeferredExposureBarrier = !particlesActive && !fxPrepActive && settings.bloomEnabled;
    rg.addPass("ToneMap", tmAccess, [&, needDeferredExposureBarrier](VkCommandBuffer c) {
        if (needDeferredExposureBarrier) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(c, &dep);
        }
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_tonemapPipe);
        VkDescriptorSet sets[2] = {s0, s1};
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
        vkCmdDispatch(c, outGx, outGy, 1);
    });

    if (copyPrevReal && m_outputLDRPrev.width == m_width && m_outputLDRPrev.height == m_height) {
        rg.addPass("FgCopyPrevReal", {
            {&m_outputLDR,     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT},
            {&m_outputLDRPrev, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.extent = {m_width, m_height, 1};
            VkCopyImageInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
            ci.srcImage = m_outputLDR.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            ci.dstImage = m_outputLDRPrev.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ci.regionCount = 1;
            ci.pRegions = &region;
            vkCmdCopyImage2(c, &ci);
        });
    }

    if (!dlssActive) {
        rg.addPass("TaaHistoryCopy", {
            {&m_taaCurr,    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT},
            {&m_taaHistory, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            VkImageCopy2 region{VK_STRUCTURE_TYPE_IMAGE_COPY_2};
            region.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.extent = {m_width, m_height, 1};
            VkCopyImageInfo2 ci{VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2};
            ci.srcImage = m_taaCurr.image;
            ci.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            ci.dstImage = m_taaHistory.image;
            ci.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            ci.regionCount = 1;
            ci.pRegions = &region;
            vkCmdCopyImage2(c, &ci);
        });
    }

    if (m_dlssFGActiveThisFrame) {
        auto halton32Fg = [](u32 i) -> glm::vec2 {
            u32 idx = (i & 31u) + 1u;
            f32 x = 0.0f, f = 0.5f; u32 n = idx;
            while (n > 0u) { x += f * static_cast<f32>(n & 1u); n >>= 1u; f *= 0.5f; }
            f32 y = 0.0f, g = 1.0f / 3.0f; n = idx;
            while (n > 0u) { y += g * static_cast<f32>(n % 3u); n /= 3u; g /= 3.0f; }
            return {x, y};
        };
        glm::vec2 fgJit = halton32Fg(m_frameIndex);
        const f32 fgJitX = 0.5f - fgJit.x;
        const f32 fgJitY = 0.5f - fgJit.y;
        const bool fgReset = (m_dlssFGFrameId == 0u);
        const u64 fgFrameId = m_dlssFGFrameId++;

        const glm::mat4 currVP = m_lastCamUbo.proj * m_lastCamUbo.view;
        const glm::mat4 clipToPrev = m_lastCamUbo.prevViewProj * glm::inverse(currVP);
        const glm::mat4 prevToClip = currVP * glm::inverse(m_lastCamUbo.prevViewProj);
        const f32 fovY = 2.0f * std::atan(camera.sensorHeightMm / (2.0f * std::max(10.0f, camera.focalLengthMm)));
        const f32 aspect = static_cast<f32>(std::max(1u, m_width)) / static_cast<f32>(std::max(1u, m_height));

        rg.addPass("NVIDIA_DLSS_FG", {
            {&m_outputLDR,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT},
            {&m_dlssDepth,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT},
            {&m_dlssMotion,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT},
            {&m_dlssgInterp, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT}
        }, [&, fgJitX, fgJitY, fgReset, fgFrameId, clipToPrev, prevToClip, fovY, aspect](VkCommandBuffer c) {
            DlssFGInputs fg{};
            fg.backbuffer = &m_outputLDR;
            fg.outputInterp = &m_dlssgInterp;
            fg.depth = &m_dlssDepth;
            fg.motionVectors = &m_dlssMotion;
            fg.renderWidth = m_renderWidth;
            fg.renderHeight = m_renderHeight;
            fg.outputWidth = m_width;
            fg.outputHeight = m_height;
            fg.viewToClip = m_lastCamUbo.proj;
            fg.clipToView = m_lastCamUbo.invProj;
            fg.clipToPrevClip = clipToPrev;
            fg.prevClipToClip = prevToClip;
            fg.camPos = camera.position;
            fg.camUp = camera.up();
            fg.camRight = camera.right();
            fg.camFwd = camera.forward();
            fg.camNear = 0.05f;
            fg.camFar = 1000.0f;
            fg.camFovRad = fovY;
            fg.camAspect = aspect;
            fg.jitterOffsetX = fgJitX;
            fg.jitterOffsetY = fgJitY;
            fg.pinholeOffsetX = 0.0f;
            fg.pinholeOffsetY = -camera.lensShiftUpNdc * 0.5f;
            fg.frameId = fgFrameId;
            fg.reset = fgReset;
            fg.isHdr = !m_headless && settings.hdrOutputEnabled && (m_swapchain.hdrMode() != HdrDisplayMode::SDR);
            m_dlssFGHasValidInterp = m_dlss.evaluateFG(c, fg) && !fgReset;
        });
    } else {
        m_dlssFGHasValidInterp = false;
    }

    if (splitPassIdx > 0u) {
        rg.executeRange(m_ctx, cmd, splitPassIdx, rg.passCount());
    } else {
        rg.execute(m_ctx, cmd);
    }
}

void Renderer::renderLoadingFrame(const std::function<void(VkCommandBuffer)>& drawImGuiOverlay) {
    if (m_headless) return;
    flushPendingFgPresent();
    waitAllInFlight();
    VkCommandBuffer cmd = m_cmds[0];

    uint32_t imgIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, m_imgAvailSems[0], VK_NULL_HANDLE, &imgIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w >= 16 && h >= 16) resize(static_cast<u32>(w), static_cast<u32>(h));
        return;
    }
    const bool swapSuboptimal = (acq == VK_SUBOPTIMAL_KHR);

    AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFences[0]));
    AETHER_CHECK_VK(vkResetCommandBuffer(cmd, 0));

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    AETHER_CHECK_VK(vkBeginCommandBuffer(cmd, &bi));

    VkImage swapImg = m_swapchain.image(imgIndex);
    transitionImageLayout(cmd, swapImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    colorAtt.imageView = m_swapchain.imageView(imgIndex);
    colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    colorAtt.clearValue.color = {{0.045f, 0.055f, 0.075f, 1.0f}};

    VkRenderingInfo rendInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendInfo.renderArea = {{0, 0}, m_swapchain.extent()};
    rendInfo.layerCount = 1;
    rendInfo.colorAttachmentCount = 1;
    rendInfo.pColorAttachments = &colorAtt;

    vkCmdBeginRendering(cmd, &rendInfo);
    if (m_imguiInitialized && drawImGuiOverlay) {
        drawImGuiOverlay(cmd);
    }
    vkCmdEndRendering(cmd);

    transitionImageLayout(cmd, swapImg, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE);

    AETHER_CHECK_VK(vkEndCommandBuffer(cmd));

    VkSemaphore renderDoneSem = m_renderDoneSems[imgIndex % m_renderDoneSems.size()];
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &m_imgAvailSems[0];
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderDoneSem;
    AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFences[0]));

    VkSwapchainKHR sc = m_swapchain.handle();
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &renderDoneSem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc;
    pi.pImageIndices = &imgIndex;
    VkResult pres = vkQueuePresentKHR(m_ctx.graphicsQueue(), &pi);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || swapSuboptimal) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w > 0 && h > 0) resize(static_cast<u32>(w), static_cast<u32>(h));
    }
}

void Renderer::updateDynamicResolution(const RendererSettings& settings, f64 lastGpuMs) {
    if (!settings.dynamicResEnabled || lastGpuMs <= 0.1 || settings.targetFps < 15.0f) return;
    m_drsAvgGpuMs = (m_drsAvgGpuMs <= 0.1f) ? static_cast<f32>(lastGpuMs)
                                            : (m_drsAvgGpuMs * 0.84f + static_cast<f32>(lastGpuMs) * 0.16f);
    if (m_drsCooldown > 0u) {
        // Cooldown is elapsed time, not a frame count that stretches
        // during stalls. Clamp exceptional frames (e.g. loading).
        const u32 elapsed=static_cast<u32>(std::clamp(m_lastFrameDtMs,1.f,50.f));
        m_drsCooldown-=std::min(m_drsCooldown,elapsed);
        if(m_drsCooldown) return;
    }

    static constexpr f32 kScaleLadder[7] = {0.50f, 0.55f, 0.60f, 0.67f, 0.75f, 0.85f, 1.00f};
    // When DLSS 4 Frame Gen (2x) is active, each real rendered frame yields 2 displayed frames.
    const f32 effectiveTargetRealFps = m_dlssFGActiveThisFrame ? (settings.targetFps * 0.5f) : settings.targetFps;
    const f32 budgetMs = 1000.0f / std::max(15.0f, effectiveTargetRealFps);
    const f32 minS = std::clamp(settings.minRenderScale, 0.50f, 1.00f);
    const f32 maxS = std::clamp(settings.maxRenderScale, minS, 1.00f);

    int curIdx = 0;
    f32 bestDist = 1e9f;
    for (int i = 0; i < 7; ++i) {
        f32 d = std::abs(kScaleLadder[i] - m_activeRenderScale);
        if (d < bestDist) { bestDist = d; curIdx = i; }
    }

    int nextIdx = curIdx;
    bool steppingDown = false;
    if (m_drsAvgGpuMs > budgetMs * 1.08f && curIdx > 0) {
        nextIdx = curIdx - 1;
        // A large overshoot need not walk every rung. Bound the
        // pixel-cost estimate to two steps in case of fixed GPU costs.
        const float forecast=m_activeRenderScale*std::sqrt(budgetMs/m_drsAvgGpuMs);
        if(nextIdx>0 && forecast<.5f*(kScaleLadder[nextIdx-1]+kScaleLadder[nextIdx])) --nextIdx;
        steppingDown = true;
    } else if (m_drsAvgGpuMs < budgetMs * 0.78f && curIdx < 6) {
        nextIdx = curIdx + 1;
    }

    f32 desired = std::clamp(kScaleLadder[nextIdx], minS, maxS);
    // An off-ladder min/max is a real operating point. Do not snap it
    // every cooldown, or promote when the predicted pixel cost will demote it.
    if(nextIdx==curIdx && m_activeRenderScale>=minS && m_activeRenderScale<=maxS) return;
    if(desired>m_activeRenderScale && m_activeRenderScale>=minS) {
        if(m_localPressure && (m_width*desired>m_allocRenderWidth || m_height*desired>m_allocRenderHeight)) return;
        const float ratio=desired/std::max(.01f,m_activeRenderScale);
        if(m_drsAvgGpuMs*ratio*ratio>budgetMs*.96f) return;
    }
    if (std::abs(desired - m_activeRenderScale) > 0.01f) {
        const f32 triggerGpuMs = m_drsAvgGpuMs;
        const u32 newRW = std::max(64u, static_cast<u32>(std::round(m_width * desired)) & ~1u);
        const u32 newRH = std::max(64u, static_cast<u32>(std::round(m_height * desired)) & ~1u);

        // Zero-flicker, zero-stall Subrect DRS for DLSS-RR, DLSS-SR, AND Native TSR:
        // keep backing render targets & DLSS feature handle alive (prevWidth/prevHeight handles shader reprojection!)
        if (newRW <= m_allocRenderWidth && newRH <= m_allocRenderHeight) {
            m_activeRenderScale = desired;
            m_renderWidth = newRW;
            m_renderHeight = newRH;
        } else {
            vkDeviceWaitIdle(m_ctx.device());
            destroyResolutionImages();
            const f32 allocScale = std::max(desired, maxS);
            createResolutionImages(m_width, m_height, allocScale);
            m_activeRenderScale = desired;
            m_renderWidth = newRW;
            m_renderHeight = newRH;
            m_dlssNeedsReset = true;
            m_dlssFGFrameId = 0;
            m_dlssFGHasValidInterp = false;
        }
        m_drsAvgGpuMs = budgetMs * 0.92f;
        m_drsCooldown = steppingDown ? 180u : 600u;
        AETHER_INFO("DRS", "Adjusted render scale -> %.2f (%ux%u subrect / %ux%u alloc, avg GPU %.2f ms vs %.1f ms real budget%s)",
            m_activeRenderScale, m_renderWidth, m_renderHeight, m_allocRenderWidth, m_allocRenderHeight,
            triggerGpuMs, budgetMs, m_dlssFGActiveThisFrame ? " [2x FG]" : "");
    }
}

void Renderer::beginInteractiveFrame(const RendererSettings& settings) {
    if (!supportsReflex() || m_swapchain.handle() == VK_NULL_HANDLE) return;

    const u32 effectiveCap = (settings.maxFps > 0u && m_dlssFGActiveThisFrame)
        ? std::max(15u, settings.maxFps / 2u)
        : settings.maxFps;

    if (m_reflexModeDirty ||
        m_lastReflexEnabled != settings.reflexEnabled ||
        m_lastReflexBoost != settings.reflexBoost ||
        m_lastMaxFps != effectiveCap) {
        VkLatencySleepModeInfoNV modeInfo{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
        modeInfo.lowLatencyMode = settings.reflexEnabled ? VK_TRUE : VK_FALSE;
        modeInfo.lowLatencyBoost = (settings.reflexEnabled && settings.reflexBoost) ? VK_TRUE : VK_FALSE;
        modeInfo.minimumIntervalUs = (effectiveCap > 0u) ? (1000000u / effectiveCap) : 0u;
        if (vkSetLatencySleepModeNV(m_ctx.device(), m_swapchain.handle(), &modeInfo) == VK_SUCCESS) {
            m_reflexModeDirty = false;
            m_lastReflexEnabled = settings.reflexEnabled;
            m_lastReflexBoost = settings.reflexBoost;
            m_lastMaxFps = effectiveCap;
        }
    }

    if (settings.reflexEnabled) {
        // Under 2-frames-in-flight uncapped mode, skip Reflex CPU sleep so the GPU pipeline stays 100% saturated (0 ms idle bubble)
        // while keeping lowLatencyBoost=TRUE (peak GPU clocks), latency markers, and FPS-cap pacing intact.
        if (!m_pipelinedActive || effectiveCap > 0u) {
            const u64 waitVal = ++m_reflexSleepVal;
            VkLatencySleepInfoNV sleepInfo{VK_STRUCTURE_TYPE_LATENCY_SLEEP_INFO_NV};
            sleepInfo.signalSemaphore = m_reflexSleepSem;
            sleepInfo.value = waitVal;
            if (vkLatencySleepNV(m_ctx.device(), m_swapchain.handle(), &sleepInfo) == VK_SUCCESS) {
                VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
                wi.semaphoreCount = 1;
                wi.pSemaphores = &m_reflexSleepSem;
                wi.pValues = &waitVal;
                vkWaitSemaphores(m_ctx.device(), &wi, UINT64_MAX);
            }
        }

        VkSetLatencyMarkerInfoNV simStart{VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV};
        simStart.presentID = m_reflexPresentId;
        simStart.marker = VK_LATENCY_MARKER_SIMULATION_START_NV;
        vkSetLatencyMarkerNV(m_ctx.device(), m_swapchain.handle(), &simStart);

        VkSetLatencyMarkerInfoNV inp{VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV};
        inp.presentID = m_reflexPresentId;
        inp.marker = VK_LATENCY_MARKER_INPUT_SAMPLE_NV;
        vkSetLatencyMarkerNV(m_ctx.device(), m_swapchain.handle(), &inp);
    }
}

void Renderer::renderInteractiveFrame(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                                      f32 totalTime, f32 dt, bool sceneSimulating,
                                      const std::function<void(VkCommandBuffer)>& drawImGuiOverlay) {
    // The two images need ordered presentation. MAILBOX may discard the first.
    const bool pairedOutput=settings.dlssFrameGenEnabled && m_dlss.isFGAvailable() &&
        settings.upscalerMode!=UpscalerMode::NativeTSR && !street_perf::baseline;
    // A hidden HWND has no scanout. Waiting on FIFO there can take a second
    // per pair. Recreate in FIFO on reveal, before the first visible pair.
    const bool ordered=pairedOutput && glfwGetWindowAttrib(m_window,GLFW_VISIBLE);
    if (ordered!=m_swapchain.ordered) {
        m_swapchain.ordered=ordered;
        resize(m_width,m_height);
    }
    const bool reflexActive = supportsReflex() && settings.reflexEnabled && (m_swapchain.handle() != VK_NULL_HANDLE);
    const u64 presentId = m_reflexPresentId;
    auto emitReflexMarker = [&](VkLatencyMarkerNV marker) {
        if (!reflexActive) return;
        VkSetLatencyMarkerInfoNV mi{VK_STRUCTURE_TYPE_SET_LATENCY_MARKER_INFO_NV};
        mi.presentID = presentId;
        mi.marker = marker;
        vkSetLatencyMarkerNV(m_ctx.device(), m_swapchain.handle(), &mi);
    };
    emitReflexMarker(VK_LATENCY_MARKER_SIMULATION_END_NV);

    const bool coastal=scene.isCoastalStudy() && settings.restirDIEnabled;
    const bool overlap=coastal && !street_perf::baseline;
    auto& staged=m_accel.interactiveBatch();
    if(overlap) {
        // Scene state here is CPU-owned. All GPU writes and refits stay after the fence.
        stepFrameWeatherSim(scene,camera,settings,totalTime,dt);
        const glm::vec3 camFwd = camera.forward();
        if(aether::wind::weatherEnabled()) aether::wind::stepBreeze(scene,totalTime,dt,camera.position,&camFwd);
        street_perf::split("wind");
        m_accel.collectInstances(scene,staged);
        street_perf::split("collect");
    }

    const u32 slot = m_frameIndex & 1u;
    const u32 prevSlot = 1u - slot;
    const bool wantPipeline = overlap && !pairedOutput && !captureHud && !m_headless
                           && (m_swapchain.imageCount() >= 3u)
                           && !aether::envCStr("CYBRVYBE_DISABLE_PIPELINING");

    bool genPresentedThisFrame = false;
    street_perf::Clock::time_point genReturn{};
    bool needResizeFromGen = false;

    if (wantPipeline) {
        if (m_pendingFgPresent.valid) flushPendingFgPresent();
        const auto waited=vkWaitForFences(m_ctx.device(), 1, &m_inFlightFences[slot], VK_TRUE, UINT64_MAX);
        if(waited!=VK_SUCCESS)
            AETHER_ERROR("Frame","Fence failed frame=%llu slot=%u completedSlot=%u size=%ux%u waves=%d alpha=%d blend=%d meshes=%zu",
                (unsigned long long)m_frameIndex,slot,m_lastCompletedSlot,m_width,m_height,
                int(m_hasWaterWaveThisFrame),int(m_sceneHasStaticAlphaTest),int(m_sceneHasBlendMats),scene.meshes().size());
        AETHER_CHECK_VK(waited);
    } else {
        // Wait for the previous frame first so any deferred FG generated frame presents at the exact completion instant.
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFences[prevSlot], VK_TRUE, UINT64_MAX));
        if (m_pendingFgPresent.valid) {
            VkSwapchainKHR scGen = m_swapchain.handle();
            VkPresentInfoKHR piGen{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            piGen.waitSemaphoreCount = 1;
            piGen.pWaitSemaphores = &m_pendingFgPresent.renderDoneSem;
            piGen.swapchainCount = 1;
            piGen.pSwapchains = &scGen;
            piGen.pImageIndices = &m_pendingFgPresent.imageIndex;
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV);
            VkResult pGen = vkQueuePresentKHR(m_ctx.graphicsQueue(), &piGen);
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV);
            genPresentedThisFrame = (pGen == VK_SUCCESS || pGen == VK_SUBOPTIMAL_KHR);
            if (street_perf::enabled && genPresentedThisFrame) {
                genReturn = street_perf::Clock::now();
            }
            needResizeFromGen = (pGen == VK_ERROR_OUT_OF_DATE_KHR || pGen == VK_SUBOPTIMAL_KHR);
            m_pendingFgPresent = {};
        }
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFences[slot], VK_TRUE, UINT64_MAX));
        m_pipelinedActive = false;
    }

    street_perf::split("frame_fence");
    if (needResizeFromGen) {
        if (overlap) staged.valid = false;
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w >= 16 && h >= 16) resize(static_cast<u32>(w), static_cast<u32>(h));
        return;
    }
    if (!settings.dynamicResEnabled && std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        waitAllInFlight();
        vkDeviceWaitIdle(m_ctx.device());
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }

    uint32_t imgIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, m_imgAvailSems[slot], VK_NULL_HANDLE, &imgIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        // This collection never reached the SSBO. Refill after a resize.
        if (overlap) staged.valid = false;
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w >= 16 && h >= 16) resize(static_cast<u32>(w), static_cast<u32>(h));
        return;
    }
    const bool swapSuboptimal = (acq == VK_SUBOPTIMAL_KHR);

    street_perf::split("fence_acquire");

    const u32 resolveSlot = wantPipeline ? slot : (m_slotSubmitted[prevSlot] ? prevSlot : slot);
    if (m_slotSubmitted[resolveSlot]) {
        m_renderGraphs[resolveSlot].resolveTimings(m_ctx);
        m_lastCompletedSlot = resolveSlot;
        m_slotSubmitted[resolveSlot] = false;
        if (settings.dynamicResEnabled) {
            f64 lastMs = 0.0;
            for (const auto& pt : m_renderGraphs[resolveSlot].timings()) lastMs += static_cast<f64>(pt.gpuMs);
            updateDynamicResolution(settings, lastMs);
        }
    }

    if(!overlap) stepFrameWeatherSim(scene, camera, settings, totalTime, dt);
    syncSceneResources(scene);

    // Real-time DLSS mode stays locked at 1-SPP continuously (zero start/stop mode-flip glitching);
    // Reference mode accumulates immediately whenever the camera is still.
    const bool allowAccum = settings.progressiveAccum && (!settings.restirDIEnabled || settings.upscalerMode == UpscalerMode::NativeTSR);
    if (!allowAccum || camera.movedSinceLastFrame() || sceneSimulating) {
        m_stillFrames = 0;
        m_accumFrameCount = 1;
    } else {
        ++m_stillFrames;
        if (!settings.restirDIEnabled) {
            ++m_accumFrameCount;
        } else if (m_stillFrames > 6u) {
            ++m_accumFrameCount;
        } else {
            m_accumFrameCount = 1;
        }
    }
    camera.clearMotionFlag();
    prepareDlssFeature(settings);

    VkCommandBuffer cmd = m_cmds[slot];
    AETHER_CHECK_VK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    AETHER_CHECK_VK(vkBeginCommandBuffer(cmd, &bi));

    if (m_pipelinedActive) {
        // Order compute/RT/AS/transfer resources of frame N after frame N-1 without stalling behind swapchain ImGui COLOR_ATTACHMENT_OUTPUT.
        const VkPipelineStageFlags2 gpuWorkStages =
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
            VK_PIPELINE_STAGE_2_TRANSFER_BIT |
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR |
            (m_ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
        VkMemoryBarrier2 frameDep{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        frameDep.srcStageMask  = gpuWorkStages;
        frameDep.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        frameDep.dstStageMask  = gpuWorkStages;
        frameDep.dstAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &frameDep;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    auto& instances=m_accel.interactiveMetadata();
    street_perf::split("sync");
    if (!overlap && coastal && aether::wind::weatherEnabled()) {
        const glm::vec3 camFwd = camera.forward();
        aether::wind::stepBreeze(scene,totalTime,dt,camera.position,&camFwd);
    }
    if (!overlap) street_perf::split("wind");
    const bool forestStaged = !overlap && !street_perf::baseline && scene.worldProfile().useStagedBreezeFlush;
    if (forestStaged) {
        m_accel.setStreamEye(camera.position);
        m_accel.collectInstances(scene, staged);
    }
    const bool useStaged = overlap || forestStaged;
    const bool dualStaged = wantPipeline || forestStaged;
    m_accel.updateDynamicMeshesAndBuildTLAS(m_ctx, cmd, scene, instances, useStaged ? &staged : nullptr, slot, dualStaged);
    street_perf::split("instances");

    if(overlap) m_accel.streamGeometry(m_ctx,cmd,camera.position,slot,m_localPressure);
    if (!useStaged) {
        // Non-staged interactive frames wait on both fences above and may take VkAccelManager's
        // static TLAS skip on subsequent frames (which returns an empty instances vector).
        // Mirror freshly collected metadata to both frame-slot SSBOs so the opposite slot never
        // binds an uninitialized / zero-BDA instance buffer on the next static frame.
        if (!instances.empty()) {
            const VkDeviceSize fullBytes = static_cast<VkDeviceSize>(instances.size()) * sizeof(InstanceGPU);
            for (u32 s = 0; s < 2u; ++s) {
                if (instances.size() > m_instanceCap[s]) {
                    m_instanceCap[s] = static_cast<u32>(instances.size() * 2);
                    destroyBuffer(m_ctx, m_instanceSSBO[s]);
                    m_instanceSSBO[s] = createBuffer(m_ctx, m_instanceCap[s] * sizeof(InstanceGPU),
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
                    m_boundScene[s] = {};
                }
                std::memcpy(m_instanceSSBO[s].mapped, instances.data(), static_cast<std::size_t>(fullBytes));
                vmaFlushAllocation(m_ctx.allocator(), m_instanceSSBO[s].allocation, 0, fullBytes);
                m_instanceSlotSynced[s] = false;
            }
            if (street_perf::enabled) street_perf::append("metadataBytes", double(fullBytes * 2u));
        }
    } else {
        const bool growMetadata = instances.size() > m_instanceCap[slot];
        if (growMetadata) {
            m_instanceCap[slot] = static_cast<u32>(instances.size() * 2);
            destroyBuffer(m_ctx, m_instanceSSBO[slot]);
            m_instanceSSBO[slot] = createBuffer(m_ctx, m_instanceCap[slot] * sizeof(InstanceGPU),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
            m_boundScene[slot] = {};
        }
        const bool forceFullMeta = growMetadata || !m_instanceSlotSynced[slot];
        const bool alreadyUploaded = !forceFullMeta && staged.valid && staged.allStaticUnchanged && (!dualStaged || !staged.prevAnyChanged);
        if (!alreadyUploaded && !instances.empty()) {
            VkDeviceSize metaMinOff = 0, metaMaxEnd = 0;
            const auto written = staged.upload(m_instanceSSBO[slot].mapped, instances, forceFullMeta, dualStaged, 0x02u, &metaMinOff, &metaMaxEnd);
            if(street_perf::enabled) street_perf::append("metadataBytes", double(written));
            if (metaMaxEnd > metaMinOff) {
                vmaFlushAllocation(m_ctx.allocator(), m_instanceSSBO[slot].allocation, metaMinOff, metaMaxEnd - metaMinOff);
            }
        }
        m_instanceSlotSynced[slot] = staged.valid;
        if (staged.valid) {
            staged.commitSlotChanges();
        }
    }

    updateSceneBuffers(scene, camera, settings, totalTime, dt, slot);
    updateSet0Bindings(wantPipeline ? slot : ~0u);

    auto recordBlitAndUi = [&](VkCommandBuffer c, GpuImage& srcImg, uint32_t scIdx) {
        VkImage swapImg = m_swapchain.image(scIdx);
        transitionImageLayout(c, srcImg.image, srcImg.currentLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        srcImg.currentLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

        transitionImageLayout(c, swapImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<i32>(m_width), static_cast<i32>(m_height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {static_cast<i32>(m_swapchain.extent().width), static_cast<i32>(m_swapchain.extent().height), 1};
        VkBlitImageInfo2 blitInfo{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
        blitInfo.srcImage = srcImg.image;
        blitInfo.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blitInfo.dstImage = swapImg;
        blitInfo.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        blitInfo.regionCount = 1;
        blitInfo.pRegions = &blit;
        blitInfo.filter = VK_FILTER_NEAREST;
        vkCmdBlitImage2(c, &blitInfo);

        transitionImageLayout(c, swapImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        if (m_imguiInitialized && drawImGuiOverlay) {
            VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
            colorAtt.imageView = m_swapchain.imageView(scIdx);
            colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

            VkRenderingInfo rendInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
            rendInfo.renderArea = {{0, 0}, m_swapchain.extent()};
            rendInfo.layerCount = 1;
            rendInfo.colorAttachmentCount = 1;
            rendInfo.pColorAttachments = &colorAtt;

            vkCmdBeginRendering(c, &rendInfo);
            drawImGuiOverlay(c);
            vkCmdEndRendering(c);
        }

        // Optional, final-frame readback only in a private proof run.
        if (captureHud && m_swapchain.canReadBack && &srcImg==&m_outputLDR &&
            m_swapchain.hdrMode()==HdrDisplayMode::SDR) {
            transitionImageLayout(c,swapImg,VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,VK_ACCESS_2_TRANSFER_READ_BIT);
            transitionImageLayout(c,srcImg.image,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,VK_ACCESS_2_TRANSFER_WRITE_BIT);
            blitInfo.srcImage=swapImg;
            blitInfo.dstImage=srcImg.image;
            vkCmdBlitImage2(c,&blitInfo);
            srcImg.currentLayout=VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            transitionImageLayout(c,swapImg,VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT,VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT,VK_ACCESS_2_NONE);
            return;
        }
        transitionImageLayout(c, swapImg, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE);
    };

    const bool wantCopyPrevReal = pairedOutput && m_dlssFGActiveThisFrame && !captureHud
                               && m_outputLDRPrev.width == m_width && m_outputLDRPrev.height == m_height
                               && m_halfCmd != VK_NULL_HANDLE && m_fgHalfFence != VK_NULL_HANDLE
                               && !aether::envCStr("CYBRVYBE_DISABLE_PACED_FG");
    const bool doPacedFg = wantCopyPrevReal && m_fgHasPrevReal && !m_dlssNeedsReset
                        && (m_frameIndex > 0u) && (m_dlssFGFrameId > 0u);

    VkLatencySubmissionPresentIdNV latencySubId{VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV};
    latencySubId.presentID = presentId;

    bool needResize = false;
    bool framePresentedOk = false;

    if (doPacedFg) {
        // Half-frame paced DLSS 4 FG:
        //  1) Generated frame I_{N-1.5} just presented at frame start (~6.2 ms after R_{N-2}).
        //  2) Half 1 (TLAS + RT + CacheResolve ~5.5 ms) executes on GPU, followed immediately by R_{N-1} blit & present at midpoint (~6.3 ms after I_{N-1.5}).
        //  3) Half 2 (DlssPrep + DLSS-RR + ToneMap + CopyPrevReal + DLSS-FG + I_{N-0.5} blit ~6.2 ms) submits immediately so next frame overlaps CPU world/wind/collect while GPU finishes I_{N-0.5}!
        uint32_t imgIndex2 = 0;
        bool pacedBackReady = false;
        bool realPresented = false;
        VkSwapchainKHR sc = m_swapchain.handle();

        auto midFrameSplit = [&]() -> VkCommandBuffer {
            AETHER_CHECK_VK(vkEndCommandBuffer(cmd));

            // Submit Half 1 (signals m_fgHalfSem)
            VkSubmitInfo si1{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            if (reflexActive) si1.pNext = &latencySubId;
            si1.commandBufferCount = 1;
            si1.pCommandBuffers = &cmd;
            si1.signalSemaphoreCount = 1;
            si1.pSignalSemaphores = &m_fgHalfSem;
            emitReflexMarker(VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
            AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si1, VK_NULL_HANDLE));

            // Record & submit R_{N-1} blit immediately behind Half 1 (signals renderDoneSem1 + m_fgHalfFence)
            AETHER_CHECK_VK(vkResetCommandBuffer(m_realCmd, 0));
            VkCommandBufferBeginInfo biReal{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            biReal.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            AETHER_CHECK_VK(vkBeginCommandBuffer(m_realCmd, &biReal));
            recordBlitAndUi(m_realCmd, m_outputLDRPrev, imgIndex);
            AETHER_CHECK_VK(vkEndCommandBuffer(m_realCmd));

            AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_fgHalfFence));
            VkSemaphore waitSems[2] = {m_imgAvailSems[slot], m_fgHalfSem};
            VkPipelineStageFlags waitStages[2] = {VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT};
            VkSemaphore renderDoneSem1 = m_renderDoneSems[imgIndex % m_renderDoneSems.size()];
            VkSubmitInfo siReal{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            siReal.waitSemaphoreCount = 2;
            siReal.pWaitSemaphores = waitSems;
            siReal.pWaitDstStageMask = waitStages;
            siReal.commandBufferCount = 1;
            siReal.pCommandBuffers = &m_realCmd;
            siReal.signalSemaphoreCount = 1;
            siReal.pSignalSemaphores = &renderDoneSem1;
            AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &siReal, m_fgHalfFence));
            emitReflexMarker(VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);

            street_perf::split("record");

            // Wait for Half 1 + R_{N-1} blit (~5.5 ms midpoint) so R_{N-1} presents halfway between I_{N-1.5} and I_{N-0.5}!
            AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_fgHalfFence, VK_TRUE, UINT64_MAX));

            VkPresentInfoKHR piReal{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
            piReal.waitSemaphoreCount = 1;
            piReal.pWaitSemaphores = &renderDoneSem1;
            piReal.swapchainCount = 1;
            piReal.pSwapchains = &sc;
            piReal.pImageIndices = &imgIndex;
            emitReflexMarker(VK_LATENCY_MARKER_PRESENT_START_NV);
            VkResult presReal = vkQueuePresentKHR(m_ctx.graphicsQueue(), &piReal);
            emitReflexMarker(VK_LATENCY_MARKER_PRESENT_END_NV);
            realPresented = (presReal == VK_SUCCESS || presReal == VK_SUBOPTIMAL_KHR);
            if (street_perf::enabled && genPresentedThisFrame && realPresented) {
                const auto realReturn = street_perf::Clock::now();
                street_perf::append("generatedToReal", street_perf::elapsed(genReturn, realReturn));
                if (street_perf::previous != street_perf::Clock::time_point{}) {
                    street_perf::append("realToGenerated", street_perf::elapsed(street_perf::previous, genReturn));
                }
            }
            if (presReal == VK_ERROR_OUT_OF_DATE_KHR || presReal == VK_SUBOPTIMAL_KHR || swapSuboptimal) {
                needResize = true;
                return VK_NULL_HANDLE;
            }

            VkResult acq2 = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, m_realAvailable, VK_NULL_HANDLE, &imgIndex2);
            if (acq2 != VK_SUCCESS && acq2 != VK_SUBOPTIMAL_KHR) {
                needResize = true;
                return VK_NULL_HANDLE;
            }
            if (acq2 == VK_SUBOPTIMAL_KHR) needResize = true;

            AETHER_CHECK_VK(vkResetCommandBuffer(m_halfCmd, 0));
            VkCommandBufferBeginInfo biHalf{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            biHalf.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            AETHER_CHECK_VK(vkBeginCommandBuffer(m_halfCmd, &biHalf));
            pacedBackReady = true;
            return m_halfCmd;
        };

        recordComputeGraph(cmd, camera, settings, false, slot, midFrameSplit, true);

        if (pacedBackReady) {
            GpuImage& backImg = m_dlssFGHasValidInterp ? m_dlssgInterp : m_outputLDR;
            recordBlitAndUi(m_halfCmd, backImg, imgIndex2);
            AETHER_CHECK_VK(vkEndCommandBuffer(m_halfCmd));

            VkSemaphore renderDoneSem2 = m_renderDoneSems[imgIndex2 % m_renderDoneSems.size()];
            VkPipelineStageFlags waitStage2 = VK_PIPELINE_STAGE_TRANSFER_BIT;
            VkSubmitInfo si2{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si2.waitSemaphoreCount = 1;
            si2.pWaitSemaphores = &m_realAvailable;
            si2.pWaitDstStageMask = &waitStage2;
            si2.commandBufferCount = 1;
            si2.pCommandBuffers = &m_halfCmd;
            si2.signalSemaphoreCount = 1;
            si2.pSignalSemaphores = &renderDoneSem2;
            AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFences[slot]));
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV);
            AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si2, m_inFlightFences[slot]));
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV);

            m_slotSubmitted[slot] = true;
            m_fgHasPrevReal = true;
            m_pendingFgPresent = {true, imgIndex2, renderDoneSem2};
        }
        framePresentedOk = realPresented;
        if (realPresented) ++completedFrames;
    } else {
        recordComputeGraph(cmd, camera, settings, false, slot, nullptr, wantCopyPrevReal);
        street_perf::split("record");

        const bool presentDualFG = m_dlssFGActiveThisFrame && m_dlssFGHasValidInterp;
        // On the very first valid FG frame when pacing is enabled, present I_{0.5} now and hold R_1 in m_outputLDRPrev for next frame's midpoint!
        const bool seedPacedFg = presentDualFG && wantCopyPrevReal && !m_fgHasPrevReal;
        recordBlitAndUi(cmd, presentDualFG ? m_dlssgInterp : m_outputLDR, imgIndex);

        AETHER_CHECK_VK(vkEndCommandBuffer(cmd));

        VkSemaphore renderDoneSem1 = m_renderDoneSems[imgIndex % m_renderDoneSems.size()];
        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        if (reflexActive) {
            si.pNext = &latencySubId;
        }
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &m_imgAvailSems[slot];
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &renderDoneSem1;

        AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFences[slot]));
        emitReflexMarker(VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
        const bool pair = presentDualFG && pairedOutput && !seedPacedFg;
        bool submittedReal = false;
        bool realPresented = false;
        AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, pair ? VK_NULL_HANDLE : m_inFlightFences[slot]));
        emitReflexMarker(VK_LATENCY_MARKER_RENDERSUBMIT_END_NV);

        VkSwapchainKHR sc = m_swapchain.handle();
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &renderDoneSem1;
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc;
        pi.pImageIndices = &imgIndex;
        emitReflexMarker(VK_LATENCY_MARKER_PRESENT_START_NV);
        VkResult pres = vkQueuePresentKHR(m_ctx.graphicsQueue(), &pi);
        emitReflexMarker(VK_LATENCY_MARKER_PRESENT_END_NV);
        needResize = (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || swapSuboptimal);

        const auto firstReturn = street_perf::enabled && presentDualFG ? street_perf::Clock::now() : street_perf::Clock::time_point{};
        if (seedPacedFg) {
            m_fgHasPrevReal = true;
            realPresented = (pres == VK_SUCCESS || pres == VK_SUBOPTIMAL_KHR);
        } else if (presentDualFG && !needResize) {
            if (!pair) AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFences[slot], VK_TRUE, UINT64_MAX));
            const VkCommandBuffer realCmd = pair ? m_realCmd : cmd;
            VkSemaphore available = pair ? m_realAvailable : m_imgAvailSems[slot];
            uint32_t imgIndex2 = 0;
            VkResult acq2 = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, available, VK_NULL_HANDLE, &imgIndex2);
            if (acq2 == VK_SUCCESS || acq2 == VK_SUBOPTIMAL_KHR) {
                if(!pair) AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFences[slot]));
                AETHER_CHECK_VK(vkResetCommandBuffer(realCmd, 0));
                VkCommandBufferBeginInfo bi2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                bi2.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                AETHER_CHECK_VK(vkBeginCommandBuffer(realCmd, &bi2));
                recordBlitAndUi(realCmd, m_outputLDR, imgIndex2);
                AETHER_CHECK_VK(vkEndCommandBuffer(realCmd));
                VkSemaphore renderDoneSem2 = m_renderDoneSems[imgIndex2 % m_renderDoneSems.size()];
                si.pNext = nullptr;
                si.pWaitSemaphores = &available;
                si.pCommandBuffers = &realCmd;
                si.pSignalSemaphores = &renderDoneSem2;
                emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV);
                AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFences[slot]));
                submittedReal = true;
                emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV);
                pi.pWaitSemaphores = &renderDoneSem2;
                pi.pImageIndices = &imgIndex2;
                emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV);
                VkResult pres2 = vkQueuePresentKHR(m_ctx.graphicsQueue(), &pi);
                realPresented = (pres2 == VK_SUCCESS || pres2 == VK_SUBOPTIMAL_KHR);
                if (street_perf::enabled && (pres == VK_SUCCESS || pres == VK_SUBOPTIMAL_KHR) && realPresented) {
                    const auto secondReturn = street_perf::Clock::now();
                    street_perf::append("generatedToReal", street_perf::elapsed(firstReturn, secondReturn));
                    if (street_perf::previous != street_perf::Clock::time_point{})
                        street_perf::append("realToGenerated", street_perf::elapsed(street_perf::previous, firstReturn));
                }
                emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV);
                if (pres2 == VK_ERROR_OUT_OF_DATE_KHR || pres2 == VK_SUBOPTIMAL_KHR || acq2 == VK_SUBOPTIMAL_KHR) {
                    needResize = true;
                }
            } else if (acq2 == VK_ERROR_OUT_OF_DATE_KHR) {
                needResize = true;
            }
        }

        if (pair && !submittedReal) {
            AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 0, nullptr, m_inFlightFences[slot]));
        }
        m_slotSubmitted[slot] = true;
        m_pipelinedActive = wantPipeline;
        framePresentedOk = (pres == VK_SUCCESS || pres == VK_SUBOPTIMAL_KHR);
        if (presentDualFG ? realPresented : framePresentedOk) ++completedFrames;
    }

    if (reflexActive && vkGetLatencyTimingsNV && ((m_frameIndex & 15u) == 0u || m_reflexPcLatencyMs <= 0.05f)) {
        VkLatencyTimingsFrameReportNV reports[64]{};
        for (auto& r : reports) r.sType = VK_STRUCTURE_TYPE_LATENCY_TIMINGS_FRAME_REPORT_NV;
        VkGetLatencyMarkerInfoNV getInfo{VK_STRUCTURE_TYPE_GET_LATENCY_MARKER_INFO_NV};
        getInfo.timingCount = 64;
        getInfo.pTimings = reports;
        vkGetLatencyTimingsNV(m_ctx.device(), m_swapchain.handle(), &getInfo);
        for (int i = static_cast<int>(getInfo.timingCount) - 1; i >= 0; --i) {
            if (reports[i].simStartTimeUs > 0 && reports[i].gpuRenderEndTimeUs > reports[i].simStartTimeUs) {
                f32 latMs = static_cast<f32>(reports[i].gpuRenderEndTimeUs - reports[i].simStartTimeUs) * 0.001f;
                if (latMs > 0.1f && latMs < 500.0f) {
                    m_reflexPcLatencyMs = (m_reflexPcLatencyMs <= 0.05f) ? latMs : (m_reflexPcLatencyMs * 0.85f + latMs * 0.15f);
                    break;
                }
            }
        }
    }
    street_perf::split("submit");
    // Bounded desktop telemetry. Use completed timestamps only, never
    // drain the queue for measurements. Keep private measurement I/O separate.
    if(framePresentedOk && coastal && !street_perf::enabled) {
        static u32 count=0;
        static double sum=0., peak=0.;
        double gpu=0.;
        for(const auto& pass:m_renderGraphs[m_lastCompletedSlot & 1u].timings()) gpu+=pass.gpuMs;
        sum+=gpu; peak=std::max(peak,gpu);
        if(++count>=300){
            VmaBudget heaps[VK_MAX_MEMORY_HEAPS]{};
            vmaGetHeapBudgets(m_ctx.allocator(),heaps);
            VkPhysicalDeviceMemoryProperties props{};
            vkGetPhysicalDeviceMemoryProperties(m_ctx.physicalDevice(),&props);
            for(u32 i=0;i<props.memoryHeapCount;++i) if(props.memoryHeaps[i].flags&VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                AETHER_INFO("Frame","300 frames GPU passes avg %.2f peak %.2f ms, local heap %u usage/budget %.0f/%.0f MiB, scale %.2f wet %.2f",
                    sum/count,peak,i,heaps[i].usage/1048576.,heaps[i].budget/1048576.,m_activeRenderScale,settings.rainWetness);
            count=0; sum=peak=0.;
        }
    }
    if (framePresentedOk) street_perf::presented(m_renderGraphs[m_lastCompletedSlot & 1u].timings());
    ++m_reflexPresentId;

    if (needResize) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w >= 16 && h >= 16) resize(static_cast<u32>(w), static_cast<u32>(h));
    }

    ++m_frameIndex;
}


} // namespace aether
