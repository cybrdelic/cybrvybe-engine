#include "renderer/renderer.hpp"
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

void Renderer::updateSceneBuffers(Scene& scene, const PhysicalCamera& camera, const RendererSettings& settings, f32 totalTime, f32 dt) {
    CameraUBO camUbo{};
    camera.fillUBO(camUbo);
    if (m_frameIndex > 0u && glm::distance(glm::vec3(camUbo.position), glm::vec3(camUbo.prevPosition)) > 1.35f) {
        m_dlssNeedsReset = true;
    }
    m_lastCamUbo = camUbo;
    std::memcpy(m_cameraUBO.mapped, &camUbo, sizeof(CameraUBO));
    vmaFlushAllocation(m_ctx.allocator(), m_cameraUBO.allocation, 0, sizeof(CameraUBO));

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
    sUbo.sunDirIntensity = glm::vec4(sunDirWorld, env.sunIntensity);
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
        if (dynLights.size() < MAX_DYNAMIC_LIGHTS) dynLights.push_back(dl);
    }
    f32 currDynPower = 0.0f;
    for (const auto& dl : dynLights) {
        currDynPower += std::max(0.0f, dl.colorIntensity.w);
    }
    const f32 currEnvInt = hasEnv ? env.envMapIntensity : 0.0f;

    m_lastFogDensity = env.fogDensity;
    bool lightingCut = false;
    if (m_hasLastLighting) {
        const f32 maxSun = std::max(env.sunIntensity, m_lastSunIntensity);
        const f32 maxSky = std::max(env.skyExposure, m_lastSkyExposure);
        const f32 maxEnv = std::max(currEnvInt, m_lastEnvIntensity);
        const f32 maxDyn = std::max(currDynPower, m_lastDynLightPower);
        const bool sunIntCut = (maxSun > 1000.0f) && (std::abs(env.sunIntensity - m_lastSunIntensity) > std::max(1500.0f, 0.45f * maxSun));
        const bool skyExpCut = (maxSky > 0.03f)   && (std::abs(env.skyExposure - m_lastSkyExposure) > std::max(0.025f, 0.50f * maxSky));
        const bool envIntCut = (maxEnv > 0.05f)   && (std::abs(currEnvInt - m_lastEnvIntensity) > std::max(0.05f, 0.50f * maxEnv));
        const bool sunDirCut = (maxSun > 2000.0f) && (glm::dot(sunDirWorld, m_lastSunDir) < 0.94f);
        const bool darkAmbient = (env.sunIntensity < 500.0f) && (env.skyExposure < 0.12f) && (currEnvInt < 0.05f);
        const bool dynLightCut = darkAmbient && (maxDyn > 5000.0f) && (std::min(currDynPower, m_lastDynLightPower) < 0.12f * maxDyn);
        if (sunIntCut || skyExpCut || envIntCut || sunDirCut || dynLightCut) {
            lightingCut = true;
            if (settings.radianceCacheEnabled) {
                m_radCacheNeedsClear = true;
                m_radCacheAge = 0;
            }
            // Reset DLSS-RR/SR/FG & temporal histories immediately on hard illumination cuts (eliminates split-second Transformer lattice ghosting on dark cuts!)
            m_dlssNeedsReset = true;
        }
    }
    m_hasLastLighting = true;
    m_lastSunDir = sunDirWorld;
    m_lastSunIntensity = env.sunIntensity;
    m_lastSkyExposure = env.skyExposure;
    m_lastEnvIntensity = currEnvInt;
    m_lastDynLightPower = currDynPower;

    // Detect camera teleport / hard cut / extreme 1-frame snap into dark corners -> immediately reset DLSS & temporal history
    // (eliminates split-second 8x8 Transformer ViT lattice & bright-courtyard ghosting when cutting to pitch black!)
    if (m_hasLastCamPose) {
        const f32 camJumpDist = glm::length(camera.position - m_lastCamPos);
        const f32 camFwdDot = glm::dot(camera.forward(), m_lastCamFwd);
        if (camJumpDist > 0.85f || camFwdDot < 0.72f) {
            lightingCut = true;
            m_dlssNeedsReset = true;
        }
    }
    m_hasLastCamPose = true;
    m_lastCamPos = camera.position;
    m_lastCamFwd = camera.forward();
    m_lastSimTime = totalTime;
    m_lightingCutThisFrame = lightingCut;
    const bool volumetricActive = settings.volumetricEnabled && (env.fogDensity > 0.004f);

    // Upload GPU fire/ember/spark particle emitters (0 cost when none active or disabled)
    u32 emitterCount = 0u;
    if (settings.fireParticlesEnabled && !settings.offlineReference && !scene.particleEmitters().empty()) {
        emitterCount = static_cast<u32>(std::min<std::size_t>(scene.particleEmitters().size(), MAX_PARTICLE_EMITTERS));
        std::memcpy(m_particleEmitterSSBO.mapped, scene.particleEmitters().data(), emitterCount * sizeof(ParticleEmitterGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_particleEmitterSSBO.allocation, 0, emitterCount * sizeof(ParticleEmitterGPU));
    }
    m_activeParticleEmitterCount = emitterCount;
    const bool postDofActive = settings.dofEnabled && !settings.offlineReference && (m_dlssActiveThisFrame || settings.restirDIEnabled);
    const bool fxPrepActive  = !settings.offlineReference && (postDofActive || emitterCount > 0u || settings.rainIntensity > 0.01f);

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
               | ((m_radCacheAge < 3u) ? RF_CACHE_COLD : 0u)
               | ((fxPrepActive && !postDofActive) ? RF_POST_FX_HDR : 0u)
               | (postDofActive ? RF_POST_DOF_HDR : 0u);
    if (m_radCacheAge < 1000000u) ++m_radCacheAge;
    sUbo.time = totalTime;
    sUbo.exposureEV100 = manualEV100;
    sUbo.bloomStrength = settings.bloomStrength;
    sUbo.fireflyClamp = settings.fireflyClamp * lMax;
    sUbo.toneMapper = static_cast<u32>(settings.toneMapper);
    sUbo.debugView = static_cast<u32>(settings.debugView);
    sUbo.skyExposure = env.skyExposure;
    sUbo.totalEmissivePower = scene.totalEmissivePower();
    sUbo.exposureCompensation = camera.exposureCompensation;
    sUbo.deltaTime = dt;
    m_lastFrameDtMs = std::clamp(dt * 1000.0f, 1.0f, 100.0f);
    sUbo.renderScale = m_activeRenderScale;
    sUbo.postFxA = glm::vec4(settings.chromaticAberration, settings.filmGrainStrength, settings.vignetteStrength, settings.lensFlareStrength);
    sUbo.postFxB = glm::vec4(settings.motionBlurStrength, settings.sharpenStrength, settings.hdrPeakNits, settings.hdrPaperWhiteNits);
    sUbo.colorGrade = glm::vec4(settings.colorTemperature, settings.colorTint, settings.colorContrast, settings.colorSaturation);
    sUbo.envMapParams = glm::vec4(hasEnv ? env.envMapIntensity * m_envStorageScale : 0.0f,
        glm::radians(env.envMapRotationDeg), env.envMapPreserveRadiance ? std::cos(glm::radians(2.0f)) : 0.0f,
        static_cast<f32>(m_envMipLevels));

    sUbo.dynamicLightCount = static_cast<u32>(dynLights.size());
    sUbo.particleEmitterCount = m_activeParticleEmitterCount;
    sUbo.weatherFx = glm::vec4(settings.rainWetness, settings.puddleCoverage, settings.rainIntensity, settings.waterCausticsStrength);
    sUbo.prevWidth = (m_frameIndex > 0u && m_prevRenderWidth > 0u) ? m_prevRenderWidth : m_renderWidth;
    sUbo.prevHeight = (m_frameIndex > 0u && m_prevRenderHeight > 0u) ? m_prevRenderHeight : m_renderHeight;
    m_prevRenderWidth = m_renderWidth;
    m_prevRenderHeight = m_renderHeight;
    if (!dynLights.empty()) {
        std::memcpy(m_dynamicLightSSBO.mapped, dynLights.data(), dynLights.size() * sizeof(DynamicLightGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_dynamicLightSSBO.allocation, 0, dynLights.size() * sizeof(DynamicLightGPU));
    }

    std::memcpy(m_settingsUBO.mapped, &sUbo, sizeof(RenderSettingsUBO));
    vmaFlushAllocation(m_ctx.allocator(), m_settingsUBO.allocation, 0, sizeof(RenderSettingsUBO));

    u32 matCount = static_cast<u32>(scene.materials().size());
    if (matCount > m_materialCap) {
        m_materialCap = matCount * 2;
        destroyBuffer(m_ctx, m_materialSSBO);
        m_materialSSBO = createBuffer(m_ctx, m_materialCap * sizeof(MaterialGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    }
    if (matCount > 0) {
        const i32 maxValidTex = static_cast<i32>(std::min<std::size_t>(m_sceneTextures.size(), m_maxBindlessTextures));
        auto clampTex = [maxValidTex](i32 idx) -> i32 {
            return (idx >= 0 && idx < maxValidTex) ? idx : -1;
        };
        std::vector<MaterialGPU> gpuMats(matCount);
        for (u32 i = 0; i < matCount; ++i) {
            MaterialGPU mg = scene.materials()[i].gpu;
            mg.albedoTex   = clampTex(mg.albedoTex);
            mg.normalTex   = clampTex(mg.normalTex);
            mg.mrTex       = clampTex(mg.mrTex);
            mg.emissiveTex = clampTex(mg.emissiveTex);
            gpuMats[i] = mg;
        }
        std::memcpy(m_materialSSBO.mapped, gpuMats.data(), matCount * sizeof(MaterialGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_materialSSBO.allocation, 0, matCount * sizeof(MaterialGPU));
    }

    u32 emCount = static_cast<u32>(scene.emissiveTris().size());
    if (emCount > m_emissiveCap) {
        m_emissiveCap = emCount * 2;
        destroyBuffer(m_ctx, m_emissiveSSBO);
        m_emissiveSSBO = createBuffer(m_ctx, m_emissiveCap * sizeof(EmissiveTriGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    }
    if (emCount > 0) {
        std::memcpy(m_emissiveSSBO.mapped, scene.emissiveTris().data(), emCount * sizeof(EmissiveTriGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_emissiveSSBO.allocation, 0, emCount * sizeof(EmissiveTriGPU));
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
    bool wasReady = m_dlss.isFeatureReady(settings.upscalerMode, m_allocRenderWidth, m_allocRenderHeight, m_width, m_height);
    if (m_dlss.ensureFeature(m_ctx, settings.upscalerMode, m_allocRenderWidth, m_allocRenderHeight, m_width, m_height)) {
        m_dlssActiveThisFrame = true;
        if (!wasReady || prevMode != settings.upscalerMode) {
            m_dlssNeedsReset = true;
        }
    } else {
        m_dlssActiveThisFrame = false;
    }

    bool wantFG = settings.dlssFrameGenEnabled && m_dlssActiveThisFrame && m_dlss.isFGAvailable();
    if (wantFG) {
        bool wasFgReady = m_dlss.isFGReady(m_allocRenderWidth, m_allocRenderHeight, m_width, m_height, m_outputLDR.format);
        if (m_dlss.ensureFrameGen(m_ctx, m_allocRenderWidth, m_allocRenderHeight, m_width, m_height, m_outputLDR.format)) {
            m_dlssFGActiveThisFrame = true;
            if (!wasFgReady) {
                m_dlssFGFrameId = 0;
                m_dlssFGHasValidInterp = false;
            }
        } else {
            m_dlssFGActiveThisFrame = false;
            m_dlssFGHasValidInterp = false;
        }
    } else {
        m_dlssFGActiveThisFrame = false;
        m_dlssFGHasValidInterp = false;
    }
}

void Renderer::recordComputeGraph(VkCommandBuffer cmd, const PhysicalCamera& camera, const RendererSettings& settings) {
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

    m_renderGraph.beginFrame(m_ctx, cmd);

    if (settings.restirDIEnabled) {
        const bool useRtGbuf = m_useRtGbuf && m_ctx.supportsRayTracingPipeline() && (m_gbufferRt.pipe != VK_NULL_HANDLE);
        const VkPipelineStageFlags2 gbufStage = useRtGbuf
            ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR
            : VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        m_renderGraph.addPass(useRtGbuf ? "GBufferRT_Pipe" : "GBufferRT", {
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, gbufStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, useRtGbuf, s0, s1, gx, gy](VkCommandBuffer c) {
            VkDescriptorSet sets[2] = {s0, s1};
            if (useRtGbuf) {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_gbufferRt.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                VkStridedDeviceAddressRegionKHR empty{};
                vkCmdTraceRaysKHR(c, &m_gbufferRt.rgen, &empty, &empty, &empty, m_renderWidth, m_renderHeight, 1);
            } else {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_gbufferPipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                vkCmdDispatch(c, gx, gy, 1);
            }
        });

        if (m_emissiveCount > 0u) {
            m_renderGraph.addPass("ReSTIR_DI_Init", {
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

        m_renderGraph.addPass("ReSTIR_DI_Spat", {
            {&m_albedo,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_directSpec,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirDIPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_restirPipeLayout, 0, 2, sets, 0, nullptr);
            i32 pass = 1;
            vkCmdPushConstants(c, m_restirPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32), &pass);
            vkCmdDispatch(c, gx, gy, 1);
        });
    }

    const bool dlssSR = m_dlssActiveThisFrame && (m_dlss.activeMode() == UpscalerMode::DLSS_SR);
    const bool dlssRR = m_dlssActiveThisFrame && (m_dlss.activeMode() == UpscalerMode::DLSS_RR);
    const bool dlssActive = dlssSR || dlssRR;

    if (!settings.restirDIEnabled) {
        m_renderGraph.addPass("PathTrace_Ref", {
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

        m_renderGraph.addPass(useRtSpec ? "PathTrace_Spec_RT" : "PathTrace_Spec", {
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directSpec,  VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_specRaw,     VK_IMAGE_LAYOUT_GENERAL, specStage, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, useRtSpec, clearRadCacheNow, specStage, giStage, s0, s1, gx, gy](VkCommandBuffer c) {
            if (clearRadCacheNow && m_radianceCacheSSBO.buffer) {
                // Flush stale world-space radiance cache BEFORE PathTrace_Spec & PathTrace_GI on hard lighting cuts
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
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_pathtraceSpecRt.pipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                VkStridedDeviceAddressRegionKHR empty{};
                vkCmdTraceRaysKHR(c, &m_pathtraceSpecRt.rgen, &empty, &empty, &empty, m_renderWidth, m_renderHeight, 1);
            } else {
                vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pathtraceSpecPipe);
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
                vkCmdDispatch(c, gx, gy, 1);
            }
        });

        m_renderGraph.addPass(useRtGI ? "PathTrace_GI_RT" : "PathTrace_GI", {
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_albedo,         VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_rawRadiance,    VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specRaw,        VK_IMAGE_LAYOUT_GENERAL, giStage, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, useRtGI, dlssRR, giStage, s0, s1, gx, gy](VkCommandBuffer c) {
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
        });

        // Note: 3D Temporal Froxel Volumetric passes run right after CacheResolve so they sample fresh radCache GI!
    }

    const VkPipelineStageFlags2 giProducerStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        | (m_ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);

    if (settings.radianceCacheEnabled) {
        m_renderGraph.addPass("CacheResolve", {}, [&, giProducerStage](VkCommandBuffer c) {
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

    // 3D Temporal Froxel Volumetric Fog (160x90x64 exponential radial depth + multi-scatter + Beer-Powder + radCache GI)
    if (volumetricActive) {
        m_renderGraph.addPass("VolFroxelInject", {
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

        m_renderGraph.addPass("VolFroxelInteg", {
            {volWrite,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_volFroxelAccum, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&, s0, s1](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_volIntegratePipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, (VOL_FROXEL_W + 7u) / 8u, (VOL_FROXEL_H + 7u) / 8u, 1u);
        });
    }

    // Run ReSTIR GI (temporal + spatial) ONLY for SVGF / DLSS-SR.
    // Under DLSS 4.5 Ray Reconstruction, feed pure 100% full-res uncorrelated 1-SPP GI + world-space radiance cache
    // directly into DLSS-RR (0 spatial/temporal correlation -> eliminates low-frequency dark-hallway/alcove boiling!).
    if (settings.restirDIEnabled && settings.restirGIEnabled && !dlssRR) {
        m_renderGraph.addPass("ReSTIR_GI_Temp", {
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

        m_renderGraph.addPass(dlssRR ? "ReSTIR_GI_RIS" : "ReSTIR_GI_Spat", {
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
        m_renderGraph.addPass("TemporalSVGF", {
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

        m_renderGraph.addPass("AtrousDenoise", {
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

    if (dlssActive) {
        std::vector<PassResourceAccess> prepAccess = {
            {&m_rawRadiance,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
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
        }
        m_renderGraph.addPass("DlssPrep", prepAccess, [&, dlssRR, s0, s1, gx, gy](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_dlssPrepPipe);
            VkDescriptorSet sets[3] = {s0, s1, m_dlssPrepSet};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_dlssPrepPipeLayout, 0, 3, sets, 0, nullptr);
            i32 mode = dlssRR ? 1 : 0;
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
        bool doReset = (m_frameIndex == 0u) || m_dlssNeedsReset;
        m_dlssNeedsReset = false;
        if (doReset) {
            m_dlssFGFrameId = 0;
            m_dlssFGHasValidInterp = false;
        }

        std::vector<PassResourceAccess> dlssAccess = {
            {&m_dlssColor,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT},
            {&m_dlssMotion, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT},
            {&m_dlssDepth,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT},
            {&m_dlssOutput, VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT}
        };
        if (dlssRR) {
            dlssAccess.push_back({&m_dlssDiffAlbedo,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT});
            dlssAccess.push_back({&m_dlssSpecAlbedo,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT});
            dlssAccess.push_back({&m_dlssNormalsRough, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT});
            dlssAccess.push_back({&m_dlssSpecHitDist,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_SHADER_READ_BIT});
        }
        m_renderGraph.addPass(dlssRR ? "NVIDIA_DLSS_RR" : "NVIDIA_DLSS_SR", dlssAccess,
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
        if (dlssRR) {
            aeAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        } else {
            aeAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            aeAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            aeAccess.push_back({&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
        }
        m_renderGraph.addPass("AutoExposure", aeAccess, [&, s0, s1](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_autoExposurePipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, 1, 1, 1);

            // Make m_exposureSSBO write visible to ParticlesSim / ToneMap compute pass (RenderGraph only emits image barriers)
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

    const bool postDofActive   = settings.dofEnabled && !settings.offlineReference && (m_dlssActiveThisFrame || settings.restirDIEnabled);
    const bool hasFireFluid    = !settings.offlineReference && (m_activeParticleEmitterCount > 0u);
    const bool particlesActive = !settings.offlineReference && (m_activeParticleEmitterCount > 0u || settings.rainIntensity > 0.01f);
    const bool fxPrepActive    = !settings.offlineReference && (postDofActive || m_activeParticleEmitterCount > 0u || settings.rainIntensity > 0.01f);

    if (hasFireFluid) {
        const bool doFluidWarmup = m_fluidNeedsWarmup || m_lightingCutThisFrame;
        m_fluidNeedsWarmup = false;
        const f32 simTimeBase = m_lastSimTime;
        const f32 frameDt = std::clamp(m_lastFrameDtMs * 0.001f, 0.010f, 0.035f);
        m_renderGraph.addPass("FireFluidSim", {
            {&m_fluidFieldA, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
             VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT}
        }, [&, s0, doFluidWarmup, simTimeBase, frameDt](VkCommandBuffer c) {
            const int substeps = doFluidWarmup ? 48 : 1;
            const u32 gxF = FLUID_W / 8u;
            const u32 gyF = FLUID_H / 8u;
            const u32 gzF = FLUID_D / 8u;
            struct FluidPC { i32 stage; i32 stepIdx; f32 dt; f32 simTime; };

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
            auto dispatchFluid = [&](u32 setIdx, i32 stage, i32 stepIdx, f32 subDt, f32 subT) {
                VkDescriptorSet sets[2] = {s0, m_fluidSet[setIdx]};
                vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_fluidPipeLayout, 0, 2, sets, 0, nullptr);
                FluidPC pc{stage, stepIdx, subDt, subT};
                vkCmdPushConstants(c, m_fluidPipeLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
                vkCmdDispatch(c, gxF, gyF, gzF);
                fluidBarrier();
            };

            for (int sub = 0; sub < substeps; ++sub) {
                const f32 subDt = doFluidWarmup ? 0.032f : frameDt;
                const f32 subT  = simTimeBase - static_cast<f32>(substeps - 1 - sub) * subDt;
                const i32 resetFlag = (doFluidWarmup && sub == 0) ? 1 : 0;
                dispatchFluid(0u, 0, resetFlag, subDt, subT);
                dispatchFluid(1u, 1, 0, subDt, subT);
                for (i32 it = 0; it < 8; ++it) {
                    dispatchFluid(static_cast<u32>(it & 1), 2, it, subDt, subT);
                }
                dispatchFluid(0u, 3, 0, subDt, subT);
                dispatchFluid(1u, 4, resetFlag, subDt, subT);
            }
        });
    }

    if (particlesActive) {
        m_renderGraph.addPass("ParticlesSim", {}, [&, s0, s1](VkCommandBuffer c) {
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
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_volFroxelAccum, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {&m_fluidFieldA,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
            {&m_fxHDR,          VK_IMAGE_LAYOUT_GENERAL,                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        };
        if (dlssActive) {
            fxAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        } else {
            fxAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            fxAccess.push_back({&m_albedo,      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            fxAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        }
        m_renderGraph.addPass("SceneFxPrep", fxAccess, [&, s0, s1](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_sceneFxPrepPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, (m_width + 15u) / 16u, (m_height + 15u) / 16u, 1u);
        });
    }

    if (postDofActive) {
        m_renderGraph.addPass("DofBokeh_Gather", {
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
        m_renderGraph.addPass("DofBokeh_Smooth", {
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
            m_renderGraph.addPass("BloomDown", bAccess, [&, i, srcW, srcH, dstImg, bloomThresholdNits, s0, s1](VkCommandBuffer c) {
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

            m_renderGraph.addPass("BloomUp", {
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

    std::vector<PassResourceAccess> tmAccess = {
        {&m_albedo,       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_denoisePong,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_specPong,     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_normalDepth,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_motionId,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_currMoments,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_gPosDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_rawRadiance,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_specRaw,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_bloomMips[0],     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_volFroxelAccum,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_taaHistory,       VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_taaCurr,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_outputLDR,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
    };
    if (dlssActive) {
        tmAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    }
    if (fxPrepActive) {
        tmAccess.push_back({&m_fxHDR, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
    }
    m_renderGraph.addPass("ToneMap", tmAccess, [&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_tonemapPipe);
        VkDescriptorSet sets[2] = {s0, s1};
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
        vkCmdDispatch(c, outGx, outGy, 1);
    });

    if (!dlssActive) {
        m_renderGraph.addPass("TaaHistoryCopy", {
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

        m_renderGraph.addPass("NVIDIA_DLSS_FG", {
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
            fg.frameId = fgFrameId;
            fg.reset = fgReset;
            fg.isHdr = !m_headless && settings.hdrOutputEnabled && (m_swapchain.hdrMode() != HdrDisplayMode::SDR);
            m_dlssFGHasValidInterp = m_dlss.evaluateFG(c, fg) && !fgReset;
        });
    } else {
        m_dlssFGHasValidInterp = false;
    }

    m_renderGraph.execute(m_ctx, cmd);
}

void Renderer::renderLoadingFrame(const std::function<void(VkCommandBuffer)>& drawImGuiOverlay) {
    if (m_headless) return;
    AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));

    uint32_t imgIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, m_imgAvailSem, VK_NULL_HANDLE, &imgIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w > 0 && h > 0) resize(static_cast<u32>(w), static_cast<u32>(h));
        return;
    }
    const bool swapSuboptimal = (acq == VK_SUBOPTIMAL_KHR);

    AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
    AETHER_CHECK_VK(vkResetCommandBuffer(m_cmd, 0));

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    AETHER_CHECK_VK(vkBeginCommandBuffer(m_cmd, &bi));

    VkImage swapImg = m_swapchain.image(imgIndex);
    transitionImageLayout(m_cmd, swapImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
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

    vkCmdBeginRendering(m_cmd, &rendInfo);
    if (m_imguiInitialized && drawImGuiOverlay) {
        drawImGuiOverlay(m_cmd);
    }
    vkCmdEndRendering(m_cmd);

    transitionImageLayout(m_cmd, swapImg, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE);

    AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));

    VkSemaphore renderDoneSem = m_renderDoneSems[imgIndex % m_renderDoneSems.size()];
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &m_imgAvailSem;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m_cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderDoneSem;
    AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));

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
    if (m_drsCooldown > 0u) { --m_drsCooldown; return; }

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
        steppingDown = true;
    } else if (m_drsAvgGpuMs < budgetMs * 0.78f && curIdx < 6) {
        nextIdx = curIdx + 1;
    }

    f32 desired = std::clamp(kScaleLadder[nextIdx], minS, maxS);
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
        m_drsCooldown = steppingDown ? 24u : 60u;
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

    AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));

    if (!settings.dynamicResEnabled && std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        vkDeviceWaitIdle(m_ctx.device());
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }

    uint32_t imgIndex = 0;
    VkResult acq = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, m_imgAvailSem, VK_NULL_HANDLE, &imgIndex);
    if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w > 0 && h > 0) resize(static_cast<u32>(w), static_cast<u32>(h));
        return;
    }
    const bool swapSuboptimal = (acq == VK_SUBOPTIMAL_KHR);

    AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
    m_renderGraph.resolveTimings(m_ctx);
    if (settings.dynamicResEnabled) {
        f64 lastMs = 0.0;
        for (const auto& pt : m_renderGraph.timings()) lastMs += static_cast<f64>(pt.gpuMs);
        updateDynamicResolution(settings, lastMs);
    }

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

    AETHER_CHECK_VK(vkResetCommandBuffer(m_cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    AETHER_CHECK_VK(vkBeginCommandBuffer(m_cmd, &bi));

    std::vector<InstanceGPU> instances;
    m_accel.updateDynamicMeshesAndBuildTLAS(m_ctx, m_cmd, scene, instances);

    if (instances.size() > m_instanceCap) {
        m_instanceCap = static_cast<u32>(instances.size() * 2);
        destroyBuffer(m_ctx, m_instanceSSBO);
        m_instanceSSBO = createBuffer(m_ctx, m_instanceCap * sizeof(InstanceGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    }
    if (!instances.empty()) {
        std::memcpy(m_instanceSSBO.mapped, instances.data(), instances.size() * sizeof(InstanceGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_instanceSSBO.allocation, 0, instances.size() * sizeof(InstanceGPU));
    }

    updateSceneBuffers(scene, camera, settings, totalTime, dt);
    updateSet0Bindings();

    recordComputeGraph(m_cmd, camera, settings);

    auto recordBlitAndUi = [&](VkCommandBuffer c, GpuImage& srcImg, uint32_t scIdx) {
        VkImage swapImg = m_swapchain.image(scIdx);
        transitionImageLayout(c, srcImg.image, srcImg.currentLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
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

        transitionImageLayout(c, swapImg, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
            VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE);
    };

    const bool presentDualFG = m_dlssFGActiveThisFrame && m_dlssFGHasValidInterp;
    recordBlitAndUi(m_cmd, presentDualFG ? m_dlssgInterp : m_outputLDR, imgIndex);

    AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));

    VkLatencySubmissionPresentIdNV latencySubId{VK_STRUCTURE_TYPE_LATENCY_SUBMISSION_PRESENT_ID_NV};
    latencySubId.presentID = presentId;

    VkSemaphore renderDoneSem1 = m_renderDoneSems[imgIndex % m_renderDoneSems.size()];
    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    if (reflexActive) {
        si.pNext = &latencySubId;
    }
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &m_imgAvailSem;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m_cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &renderDoneSem1;

    emitReflexMarker(VK_LATENCY_MARKER_RENDERSUBMIT_START_NV);
    AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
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
    bool needResize = (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || swapSuboptimal);

    // DLSS 4 Frame Generation (2x): immediately present the real frame N right after AI-interpolated frame N-0.5
    if (presentDualFG && !needResize) {
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));
        uint32_t imgIndex2 = 0;
        VkResult acq2 = vkAcquireNextImageKHR(m_ctx.device(), m_swapchain.handle(), UINT64_MAX, m_imgAvailSem, VK_NULL_HANDLE, &imgIndex2);
        if (acq2 == VK_SUCCESS || acq2 == VK_SUBOPTIMAL_KHR) {
            AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
            AETHER_CHECK_VK(vkResetCommandBuffer(m_cmd, 0));
            VkCommandBufferBeginInfo bi2{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi2.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            AETHER_CHECK_VK(vkBeginCommandBuffer(m_cmd, &bi2));
            recordBlitAndUi(m_cmd, m_outputLDR, imgIndex2);
            AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));
            VkSemaphore renderDoneSem2 = m_renderDoneSems[imgIndex2 % m_renderDoneSems.size()];
            si.pNext = nullptr;
            si.pSignalSemaphores = &renderDoneSem2;
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_START_NV);
            AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_RENDERSUBMIT_END_NV);
            pi.pWaitSemaphores = &renderDoneSem2;
            pi.pImageIndices = &imgIndex2;
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_START_NV);
            VkResult pres2 = vkQueuePresentKHR(m_ctx.graphicsQueue(), &pi);
            emitReflexMarker(VK_LATENCY_MARKER_OUT_OF_BAND_PRESENT_END_NV);
            if (pres2 == VK_ERROR_OUT_OF_DATE_KHR || pres2 == VK_SUBOPTIMAL_KHR || acq2 == VK_SUBOPTIMAL_KHR) {
                needResize = true;
            }
        } else if (acq2 == VK_ERROR_OUT_OF_DATE_KHR) {
            needResize = true;
        }
    }

    if (reflexActive && vkGetLatencyTimingsNV) {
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
    ++m_reflexPresentId;

    if (needResize) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w > 0 && h > 0) resize(static_cast<u32>(w), static_cast<u32>(h));
    }

    ++m_frameIndex;
}


} // namespace aether
