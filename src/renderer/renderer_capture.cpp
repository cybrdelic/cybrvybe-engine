#include "renderer/renderer.hpp"
#include "gameplay/character_controller.hpp"
#include "gameplay/sandbox_course.hpp"
#include "physics/physics.hpp"
#include "core/log.hpp"

#include <stb_image.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

namespace aether {

namespace {

// Deterministic 1D smooth value noise for irregular, non-periodic campfire light dancing
inline f32 fireValueNoise1D(f32 x) {
    f32 xi = std::floor(x);
    f32 xf = x - xi;
    f32 u = xf * xf * (3.0f - 2.0f * xf);
    auto h = [](f32 k) {
        f32 s = std::sin(k * 127.1f + 311.7f) * 43758.5453f;
        return s - std::floor(s);
    };
    return glm::mix(h(xi), h(xi + 1.0f), u);
}

// Evaluates haphazard flame brightness, color-temperature shift, 3D positional jitter, and source radius
inline void evalHaphazardFire(f32 t, f32 seed, glm::vec3& outOffset, glm::vec3& outColor, f32& outIntensityMul, f32& outRadius) {
    // Bi-modal chaotic flame envelope (avoids CLT averaging -> lingers moody & dim, then erupts unpredictably!)
    f32 slowWave = fireValueNoise1D(t * 1.15f + seed * 11.7f);
    f32 medBurst = fireValueNoise1D(t * 3.85f + seed * 17.3f);
    f32 fastWhip = fireValueNoise1D(t * 9.40f + seed * 31.9f);
    f32 crackle  = fireValueNoise1D(t * 19.3f + seed * 53.7f);

    // Non-linear exponential skew: spends half its time low (~0.18-0.45x) and spikes sharply up to ~2.40x!
    f32 raw = std::clamp(slowWave * 0.55f + medBurst * 0.30f + fastWhip * 0.15f, 0.0f, 1.0f);
    f32 skew = std::pow(raw, 2.35f);
    f32 snapFlare = std::pow(std::clamp((fastWhip * 0.6f + crackle * 0.4f - 0.50f) * 2.2f, 0.0f, 1.0f), 1.4f);
    outIntensityMul = std::clamp(0.16f + skew * 1.75f + snapFlare * 0.72f, 0.16f, 2.40f);

    // Blackbody temperature tracks instantaneous energy: deep crimson-ember on dips -> blazing golden-amber on flares
    f32 heatFrac = std::clamp((outIntensityMul - 0.16f) / 2.24f, 0.0f, 1.0f);
    glm::vec3 deepEmber(1.0f, 0.13f, 0.008f);
    glm::vec3 hotAmber(1.0f, 0.58f, 0.13f);
    outColor = glm::mix(deepEmber, hotAmber, heatFrac);

    // Wide haphazard 3D spatial wander -> charred logs & brazier rim cast razor-crisp sweeping shadows!
    f32 jx = (fireValueNoise1D(t * 3.7f + seed * 19.1f) - 0.5f) * 2.0f * 0.16f
           + (fireValueNoise1D(t * 11.3f + seed * 43.3f) - 0.5f) * 2.0f * 0.05f;
    f32 jz = (fireValueNoise1D(t * 3.3f + seed * 29.7f) - 0.5f) * 2.0f * 0.16f
           + (fireValueNoise1D(t * 10.7f + seed * 61.9f) - 0.5f) * 2.0f * 0.05f;
    f32 jy = (heatFrac - 0.25f) * 0.18f + (crackle - 0.5f) * 0.05f;
    outOffset = glm::vec3(jx, jy, jz);
    outRadius = glm::mix(0.042f, 0.078f, heatFrac);
}

} // namespace

bool Renderer::renderHeadlessToPNG(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                                   u32 totalSamples, const std::string& outPngPath) {
    if (std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }
    syncSceneResources(scene);
    resetCacheAndExposure(camera.computeManualEV100());
    camera.updateBasis(m_width, m_height);

    u32 samplesPerPass = settings.restirDIEnabled ? 1u : std::min(4u, std::max(1u, totalSamples));
    // Reference batches must be equal-sized and total exactly the requested spp.
    if (settings.offlineReference)
        while (totalSamples % samplesPerPass != 0u) --samplesPerPass;
    u32 passes = std::max(1u, (totalSamples + samplesPerPass - 1) / samplesPerPass);

    RendererSettings passSettings = settings;
    passSettings.spp = samplesPerPass;
    m_dlssActiveThisFrame = false;
    m_dlssFGActiveThisFrame = false;
    m_dlssFGHasValidInterp = false;

    for (u32 pass = 0; pass < passes; ++pass) {
        m_accumFrameCount = pass + 1;

        AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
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

        updateSceneBuffers(scene, camera, passSettings, 1.8f, 0.016f);
        updateSet0Bindings();
        recordComputeGraph(m_cmd, camera, passSettings);
        AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &m_cmd;
        AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));

        m_renderGraph.resolveTimings(m_ctx);
        ++m_frameIndex;
    }

    for (const auto& pt : m_renderGraph.timings()) {
        AETHER_INFO("Profile", "  %-16s : %.3f ms", pt.name.c_str(), pt.gpuMs);
    }
    return captureOutputPNG(outPngPath);
}

bool Renderer::runRealtimeBenchmark(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings, u32 frames) {
    if (std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }
    syncSceneResources(scene);
    resetCacheAndExposure(camera.computeManualEV100());

    // Warm up 8 frames first so caches & temporal reservoirs fill, then average across all measured frames
    const f32 baseOrbitYaw = camera.orbitYawDeg;
    std::vector<f64> sumPassMs;
    std::vector<std::string> passNames;
    u32 measuredFrames = 0;

    for (u32 f = 0; f < frames + 8; ++f) {
        if (f == 8) m_frameIndex = 8; // clear start
        camera.orbitYawDeg = baseOrbitYaw + std::sin(static_cast<f32>(f) * 0.05f) * 5.0f;
        camera.targetOrbitYawDeg = camera.orbitYawDeg;
        f32 ry = glm::radians(camera.orbitYawDeg);
        f32 rp = glm::radians(camera.orbitPitchDeg);
        camera.position = camera.orbitTarget + glm::vec3(
            camera.orbitDistance * std::cos(rp) * std::sin(ry),
            camera.orbitDistance * std::sin(rp),
            camera.orbitDistance * std::cos(rp) * std::cos(ry)
        );
        glm::vec3 fwd = glm::normalize(camera.orbitTarget - camera.position);
        camera.yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
        camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
        camera.updateBasis(m_width, m_height);

        m_accumFrameCount = 1; // moving camera real-time 1 SPP!
        prepareDlssFeature(settings);

        AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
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

        updateSceneBuffers(scene, camera, settings, 1.8f + static_cast<f32>(f) * 0.016f, 0.016f);
        updateSet0Bindings();
        recordComputeGraph(m_cmd, camera, settings);
        AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &m_cmd;
        AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));

        m_renderGraph.resolveTimings(m_ctx);
        if (f >= 8) {
            const auto& timings = m_renderGraph.timings();
            if (sumPassMs.empty()) {
                sumPassMs.resize(timings.size(), 0.0);
                passNames.reserve(timings.size());
                for (const auto& pt : timings) passNames.push_back(pt.name);
            }
            for (std::size_t pi = 0; pi < timings.size() && pi < sumPassMs.size(); ++pi) {
                sumPassMs[pi] += static_cast<f64>(timings[pi].gpuMs);
            }
            ++measuredFrames;
        }
        ++m_frameIndex;
    }

    f64 totalGpuMs = 0.0;
    f64 denom = static_cast<f64>(std::max(1u, measuredFrames));
    AETHER_INFO("Benchmark", "=== Realtime 1-SPP Frame Profile (%ux%u internal -> %ux%u output, scale=%.2f, avg of %u frames) ===",
        m_renderWidth, m_renderHeight, m_width, m_height, m_activeRenderScale, measuredFrames);
    for (std::size_t pi = 0; pi < sumPassMs.size(); ++pi) {
        f64 avgMs = sumPassMs[pi] / denom;
        AETHER_INFO("Benchmark", "  %-16s : %.3f ms", passNames[pi].c_str(), avgMs);
        totalGpuMs += avgMs;
    }
    f64 gpuFps = (totalGpuMs > 0.01) ? (1000.0 / totalGpuMs) : 0.0;
    AETHER_INFO("Benchmark", "  Total GPU Frame  : %.3f ms (%.1f FPS)", totalGpuMs, gpuFps);
    return true;
}

bool Renderer::runVerifyGate(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                             u32 frames, VerifyGateMetrics& outMetrics) {
    outMetrics = {};
    frames = std::max(4u, frames);
    if (std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        vkDeviceWaitIdle(m_ctx.device());
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }
    syncSceneResources(scene);
    resetCacheAndExposure(camera.computeManualEV100());

    camera.updateBasis(m_width, m_height);

    const bool isRgba16f = (m_outputLDR.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    const u32 bpp = isRgba16f ? 8u : 4u;
    const u32 outW = m_outputLDR.width;
    const u32 outH = m_outputLDR.height;
    const u32 pxCount = outW * outH;
    const VkDeviceSize byteSize = static_cast<VkDeviceSize>(pxCount) * bpp;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = byteSize;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VkBuffer readbackBuf = VK_NULL_HANDLE;
    VmaAllocation readbackAlloc = VK_NULL_HANDLE;
    VmaAllocationInfo allocInfo{};
    AETHER_CHECK_VK(vmaCreateBuffer(m_ctx.allocator(), &bci, &aci, &readbackBuf, &readbackAlloc, &allocInfo));

    std::vector<u8> frameA(static_cast<std::size_t>(pxCount) * 4u);
    std::vector<u8> frameB(static_cast<std::size_t>(pxCount) * 4u);
    const u32 capIdxA = std::min(42u, frames - 2u);
    const u32 capIdxB = capIdxA + 1u;

    auto stepStaticFrame = [&](u32 simFrame, u8* captureDst) -> f64 {
        m_accumFrameCount = 1;
        prepareDlssFeature(settings);
        AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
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

        updateSceneBuffers(scene, camera, settings, 1.8f + static_cast<f32>(simFrame) * 0.016f, 0.016f);
        updateSet0Bindings();
        recordComputeGraph(m_cmd, camera, settings);

        if (captureDst) {
            VkImageLayout prev = m_outputLDR.currentLayout;
            transitionImageLayout(m_cmd, m_outputLDR.image, prev, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
            VkBufferImageCopy copy{};
            copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            copy.imageExtent = {outW, outH, 1};
            vkCmdCopyImageToBuffer(m_cmd, m_outputLDR.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf, 1, &copy);
            transitionImageLayout(m_cmd, m_outputLDR.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prev,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        }

        AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &m_cmd;
        AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));

        m_renderGraph.resolveTimings(m_ctx);
        f64 frameGpuMs = 0.0;
        for (const auto& pt : m_renderGraph.timings()) frameGpuMs += static_cast<f64>(pt.gpuMs);

        if (captureDst) {
            vmaInvalidateAllocation(m_ctx.allocator(), readbackAlloc, 0, byteSize);
            if (isRgba16f) {
                convertRgba16fToRgba8(static_cast<const u16*>(allocInfo.pMappedData), captureDst, pxCount);
            } else {
                std::memcpy(captureDst, allocInfo.pMappedData, static_cast<std::size_t>(pxCount) * 4u);
            }
        }
        ++m_frameIndex;
        return frameGpuMs;
    };

    // Match recordRealtimeRaw --cam-motion static warmup (16 frames) + measured frames, ZERO disk I/O!
    for (u32 w = 0; w < 16u; ++w) {
        stepStaticFrame(w, nullptr);
    }
    f64 sumGpuMs = 0.0;
    for (u32 f = 0; f < frames; ++f) {
        u8* dst = (f == capIdxA) ? frameA.data() : ((f == capIdxB) ? frameB.data() : nullptr);
        sumGpuMs += stepStaticFrame(f + 16u, dst);
    }
    vmaDestroyBuffer(m_ctx.allocator(), readbackBuf, readbackAlloc);

    f64 sumL0 = 0.0, sumDiff = 0.0;
    u64 gt20 = 0;
    f64 sumLCurt = 0.0, sumRCurt = 0.0, sumLCol = 0.0;
    u64 nLCurt = 0, nRCurt = 0, nLCol = 0;

    for (u32 y = 0; y < outH; ++y) {
        for (u32 x = 0; x < outW; ++x) {
            const std::size_t off = (static_cast<std::size_t>(y) * outW + x) * 4u;
            const f64 l0 = 0.2126 * frameA[off + 0] + 0.7152 * frameA[off + 1] + 0.0722 * frameA[off + 2];
            const f64 l1 = 0.2126 * frameB[off + 0] + 0.7152 * frameB[off + 1] + 0.0722 * frameB[off + 2];
            const f64 d = std::abs(l1 - l0);
            sumL0 += l0;
            sumDiff += d;
            if (d > 20.0) ++gt20;
            if (y >= 400 && y < 700 && x < 160) { sumLCurt += l0; ++nLCurt; }
            if (y >= 400 && y < 700 && x >= 1760 && x < 1920) { sumRCurt += l0; ++nRCurt; }
            if (y >= 450 && y < 900 && x >= 220 && x < 360) { sumLCol += l0; ++nLCol; }
        }
    }

    const f64 invPx = 1.0 / static_cast<f64>(std::max(1u, pxCount));
    outMetrics.avgMs = sumGpuMs / static_cast<f64>(frames);
    outMetrics.fps = (outMetrics.avgMs > 0.01) ? (1000.0 / outMetrics.avgMs) : 0.0;
    outMetrics.meanLuma = sumL0 * invPx;
    outMetrics.meanDiff = sumDiff * invPx;
    outMetrics.pctGt20 = static_cast<f64>(gt20) * invPx * 100.0;
    outMetrics.leftCurtLuma = nLCurt > 0 ? (sumLCurt / static_cast<f64>(nLCurt)) : 0.0;
    outMetrics.rightCurtLuma = nRCurt > 0 ? (sumRCurt / static_cast<f64>(nRCurt)) : 0.0;
    outMetrics.leftColLuma = nLCol > 0 ? (sumLCol / static_cast<f64>(nLCol)) : 0.0;
    outMetrics.nanCount = 0;
    outMetrics.framesMeasured = frames;
    return true;
}

bool Renderer::recordRealtimeRaw(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                                 u32 frames, const std::string& outRawPath,
                                 const std::string& camMotionMode,
                                 const std::string& courseConfigPath) {
    const auto recordWallT0 = std::chrono::steady_clock::now();
    if (std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }
    SandboxCourseConfig sbCfg{};
    if (camMotionMode == "sandbox-parkour") {
        loadSandboxCourseConfig(courseConfigPath, sbCfg);
    }
    const bool isGameplayDemo = (camMotionMode == "gameplay-sponza" || camMotionMode == "gameplay-night"
                               || camMotionMode == "gameplay-jungle" || camMotionMode == "ragdoll-sponza"
                               || camMotionMode == "cybr-motion-gameplay" || camMotionMode == "sandbox-parkour");
    const bool isCinemaMode = (camMotionMode.rfind("cinema-", 0) == 0)
                           || (camMotionMode.rfind("fog-", 0) == 0)
                           || (camMotionMode.rfind("nextgen-", 0) == 0)
                           || (camMotionMode.rfind("photo-", 0) == 0);
    if (camMotionMode == "glass-throw" || camMotionMode == "glass-pile" || camMotionMode == "cinema-glass-hero" || isGameplayDemo) {
        scene.ensureProjectileAssets();
    }
    Scene::LightFixture neonSpotA{}, neonSpotB{};
    Scene::LightFixture flashLanternA{}, flashLanternB{}, flashLanternC{};
    Scene::SkinnedCharacterHandle sentinel{};
    PlayableCharacterController charCtrl{};
    const bool isSkinnedWalk = (camMotionMode == "skinned-walk" || camMotionMode == "skinned-neon"
                             || camMotionMode == "character-walk" || camMotionMode == "character-neon"
                             || camMotionMode == "character-orbit" || camMotionMode == "character-sunset"
                             || camMotionMode == "character-sweep" || camMotionMode == "character-jungle");
    const bool isExternalChar = isSkinnedWalk && !scene.skeletons().empty();
    glm::mat4 extCharRotScale(1.0f);
    glm::vec3 extCharStartPos(4.2f, 0.0f, 0.0f);
    glm::vec3 extCharWalkDir(-1.0f, 0.0f, 0.0f);
    if (isGameplayDemo) {
        glm::vec3 gpStart(6.0f, 0.0f, 0.0f);
        f32 gpYaw = -glm::half_pi<f32>();
        if (camMotionMode == "ragdoll-sponza") {
            gpStart = glm::vec3(5.2f, 0.0f, 0.0f);
            gpYaw = -glm::half_pi<f32>();
        } else if (camMotionMode == "cybr-motion-gameplay") {
            gpStart = glm::vec3(6.4f, 0.0f, -0.10f);
            gpYaw = -glm::half_pi<f32>();
        } else if (camMotionMode == "sandbox-parkour") {
            gpStart = glm::vec3(sbCfg.startX, sbCfg.startY, sbCfg.startZ);
            gpYaw = glm::radians(sbCfg.startYawDeg); // facing +X toward Circle-Run Plaza & East Parkour Obstacle Course
        } else if (camMotionMode == "gameplay-night") {
            gpStart = glm::vec3(5.4f, 0.0f, 0.0f);
            gpYaw = -glm::half_pi<f32>();
        } else if (camMotionMode == "gameplay-jungle") {
            gpStart = glm::vec3(-10.5f, -2.2f, -11.5f);
            gpYaw = glm::radians(-162.0f);
        }
        charCtrl.useActiveRagdoll = (camMotionMode == "ragdoll-sponza" || camMotionMode == "cybr-motion-gameplay" || camMotionMode == "sandbox-parkour");
        // Sandbox-Parkour runs Phase 3 V3 Pure Procedural-IK -> Zero-Root (0.0 N / 0.0 Nm) RL (configurable in sandbox_course.json)!
        charCtrl.useZeroRootPolicy = (camMotionMode == "sandbox-parkour") ? sbCfg.useZeroRoot : false;
        charCtrl.spawnOrAttach(scene, gpStart, gpYaw);
        if (camMotionMode == "gameplay-sponza") {
            charCtrl.camYawRad = glm::radians(-82.0f); // center-aisle wave framing (zero foreground curtain edge clipping!)
            charCtrl.camPitchRad = -0.10f;
            charCtrl.springArmDist = 2.85f;
        } else if (camMotionMode == "ragdoll-sponza") {
            // Stay squarely inside Sponza's open sunlit central aisle (z in [-1.5, +1.5]) -> zero curtain/pillar occlusion!
            charCtrl.camYawRad = glm::radians(-74.0f);
            charCtrl.camPitchRad = -0.15f;
            charCtrl.springArmDist = 2.90f;
        } else if (camMotionMode == "cybr-motion-gameplay") {
            // Rock-steady AAA 3rd-person over-the-shoulder gameplay camera inside Sponza's sunlit central nave
            charCtrl.camYawRad = glm::radians(-86.0f);
            charCtrl.camPitchRad = -0.13f;
            charCtrl.springArmDist = 2.85f;
        } else if (camMotionMode == "sandbox-parkour") {
            // Dynamic AAA 3/4 side-rear chase camera showing full stride profile, pumping arms, jumps & power-slides!
            charCtrl.camYawRad = glm::radians(sbCfg.camInitYawDeg);
            charCtrl.camPitchRad = sbCfg.camInitPitchRad;
            charCtrl.springArmDist = sbCfg.camSpringArmDist;
        } else if (camMotionMode == "gameplay-night") {
            charCtrl.camYawRad = gpYaw;
            charCtrl.camPitchRad = -0.06f;
            charCtrl.springArmDist = 2.65f;
        } else if (camMotionMode == "gameplay-jungle") {
            charCtrl.camYawRad = gpYaw + glm::radians(22.0f);
            charCtrl.camPitchRad = -0.06f;
            charCtrl.springArmDist = 3.15f;
        }
        charCtrl.currArmDist = charCtrl.springArmDist;
    }
    if (isSkinnedWalk) {
        if (!isExternalChar) {
            sentinel = scene.spawnSkinnedSentinel(glm::vec3(4.2f, 0.0f, 0.0f), -glm::half_pi<f32>());
        } else {
            // Preserve the imported external character's orientation & scale while walking across Sponza or Jungle Ruins
            auto skViews = scene.registry().view<SkinnedMesh>();
            auto anViews = scene.registry().view<AnimatedNode>();
            glm::mat4 baseM(1.0f);
            if (!anViews.empty()) {
                baseM = scene.registry().get<AnimatedNode>(anViews[0]).rootTransform;
            } else if (!skViews.empty() && scene.registry().has<Transform>(skViews[0])) {
                baseM = scene.registry().get<Transform>(skViews[0]).matrix();
            }
            extCharStartPos = glm::vec3(baseM[3]);
            extCharRotScale = baseM;
            extCharRotScale[3] = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            glm::vec3 fwd = glm::vec3(extCharRotScale * glm::vec4(0.0f, 0.0f, 1.0f, 0.0f));
            fwd.y = 0.0f;
            if (glm::length(fwd) > 1e-4f) extCharWalkDir = glm::normalize(fwd);

            // Place character at mode-specific starting location before initial BLAS build
            if (camMotionMode == "character-sunset") {
                extCharStartPos = glm::vec3(5.2f, 0.0f, 1.15f);
            } else if (camMotionMode == "character-sweep") {
                extCharStartPos = glm::vec3(2.8f, 0.0f, -0.75f);
            } else if (camMotionMode == "character-jungle") {
                extCharStartPos = glm::vec3(-14.5f, -3.35f, -15.0f);
            }
            glm::mat4 initRoot = glm::translate(glm::mat4(1.0f), extCharStartPos) * extCharRotScale;
            scene.setCharacterRootTransform(0u, initRoot, false);
        }
        scene.stepAnimations(0.0f); // apply initial t=0 pose before initial BLAS build
    }
    scene.clearLightFixtures();
    if (camMotionMode == "neon" || camMotionMode == "skinned-neon" || camMotionMode == "character-neon" || camMotionMode == "cinema-neon-low" || camMotionMode == "fog-cyberpunk-storm" || camMotionMode == "nextgen-cyber-rain") {
        // Real 3D physical stage spotlights, anodized neon light bars & floor uplight trough (rich saturated AgX emissive cores)
        neonSpotA = scene.spawnSpotlightFixture(glm::vec3(2.2f, 5.4f, -3.4f), glm::normalize(glm::vec3(-2.8f, 0.6f, 2.2f) - glm::vec3(2.2f, 5.4f, -3.4f)), glm::vec3(0.06f, 0.92f, 1.0f), 14000.0f);
        neonSpotB = scene.spawnSpotlightFixture(glm::vec3(-1.6f, 5.4f, 3.4f), glm::normalize(glm::vec3(2.0f, 0.6f, -2.2f) - glm::vec3(-1.6f, 5.4f, 3.4f)), glm::vec3(1.0f, 0.10f, 0.68f), 14000.0f);
        scene.spawnNeonTubeFixture(glm::vec3(2.8f, 2.2f, 2.85f),  glm::vec3(0.0f, 1.0f, 0.0f), 2.1f, 0.045f, glm::vec3(1.0f, 0.12f, 0.58f), 9500.0f);
        scene.spawnNeonTubeFixture(glm::vec3(-1.4f, 2.2f, -2.85f),glm::vec3(0.0f, 1.0f, 0.0f), 2.1f, 0.045f, glm::vec3(0.05f, 0.88f, 1.0f), 9500.0f);
        // Horizontal amber architectural floor uplight bar tucked cleanly at the base of the far lion-head relief
        scene.spawnNeonTubeFixture(glm::vec3(-9.35f, 0.14f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), 1.8f, 0.048f, glm::vec3(1.0f, 0.55f, 0.06f), 8500.0f);
        // Horizontal UV neon bar mounted cleanly along the upper balcony arch lintel behind the ivy
        scene.spawnNeonTubeFixture(glm::vec3(-4.2f, 5.55f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), 2.4f, 0.042f, glm::vec3(0.55f, 0.18f, 1.0f), 8000.0f);
        if (camMotionMode == "nextgen-cyber-rain") {
            // Crackling neon electric spark emitters arcing off the rain-soaked neon tubes!
            scene.addParticleEmitter(glm::vec3(2.8f, 2.15f, 2.68f), 0.14f, glm::vec3(1.0f, 0.16f, 0.68f), 18000.0f, 1.0f, 1.25f, 1.10f, 1.15f, 1.0f);
            scene.addParticleEmitter(glm::vec3(-1.4f, 2.15f, -2.68f), 0.14f, glm::vec3(0.08f, 0.94f, 1.0f), 18000.0f, 1.0f, 1.25f, 1.10f, 1.15f, 1.0f);
        }
    } else if (camMotionMode == "sunset-fire" || camMotionMode == "character-sunset" || camMotionMode == "fog-density-sweep" || camMotionMode == "fog-brazier-crane" || camMotionMode == "nextgen-fire-embers" || camMotionMode == "photo-brazier-closeup") {
        // 4 grounded medieval wrought-iron standing fire braziers resting solidly on the stone tiles along both colonnades
        scene.spawnFireBrazierFixture(glm::vec3(3.4f, 0.0f, 2.35f),  glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
        scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, 2.35f), glm::vec3(1.0f, 0.36f, 0.06f), 6500.0f);
        scene.spawnFireBrazierFixture(glm::vec3(3.4f, 0.0f, -2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
        scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, -2.35f),glm::vec3(1.0f, 0.32f, 0.04f), 6500.0f);
    } else if (camMotionMode == "flash-wide" || camMotionMode == "fog-noir-flashlight") {
        // Grounded wrought-iron ember brazier inside the far dark apse
        scene.spawnFireBrazierFixture(glm::vec3(-9.5f, 0.0f, 0.0f), glm::vec3(1.0f, 0.32f, 0.05f), 5500.0f);
    } else if (camMotionMode == "gameplay-night") {
        // Grounded medieval wrought-iron ember braziers for atmospheric midnight contrast
        scene.spawnFireBrazierFixture(glm::vec3(-8.8f, 0.0f, 0.0f), glm::vec3(1.0f, 0.34f, 0.06f), 6200.0f);
        scene.spawnFireBrazierFixture(glm::vec3(-1.8f, 0.0f, 2.35f), glm::vec3(1.0f, 0.38f, 0.08f), 5800.0f);
    } else if (camMotionMode == "flashlight") {
        flashLanternA = scene.spawnLanternFixture(glm::vec3(4.5f, 2.35f, 2.15f), glm::vec3(1.0f, 0.44f, 0.10f), 7500.0f);
        flashLanternB = scene.spawnLanternFixture(glm::vec3(-4.0f, 2.55f, -2.05f), glm::vec3(1.0f, 0.56f, 0.18f), 7500.0f);
        flashLanternC = scene.spawnLanternFixture(glm::vec3(-1.2f, 4.65f, 0.2f), glm::vec3(0.24f, 0.78f, 1.0f), 7500.0f);
    } else if (camMotionMode == "sandbox-parkour" && sbCfg.kinoCamera) {
        // EXTREME KINO AUTOMOTIVE STUDIO LED LIGHT-TUNNEL & NEON ARCHITECTURE RIG!
        // Real ray-traced 3D anodized-black LED overhead softbox bars, vertical cyan/magenta neon pillars & wet floor-curb rails!
        const glm::vec3 cIceWhite(0.88f, 0.96f, 1.00f);
        const glm::vec3 cCyberCyan(0.05f, 0.92f, 1.00f);
        const glm::vec3 cNeonMag(1.00f, 0.12f, 0.48f);
        const glm::vec3 cWarmAmber(1.00f, 0.48f, 0.08f);
        auto spawnLedArch = [&](f32 cx, f32 cz, f32 spanZ, f32 archY, bool swapColors, bool addFloorRails) {
            const glm::vec3 topCol = swapColors ? cCyberCyan : cIceWhite;
            const glm::vec3 leftCol = swapColors ? cWarmAmber : cCyberCyan;
            const glm::vec3 rightCol = swapColors ? cCyberCyan : cNeonMag;
            // Overhead horizontal automotive studio LED gantry bar (crisp mirror-floor reflection!)
            scene.spawnNeonTubeFixture(glm::vec3(cx, archY, cz), glm::vec3(0.0f, 0.0f, 1.0f), spanZ, 0.055f, topCol, 15500.0f);
            // Flanking vertical neon LED edge pillars (clear of lanes & camera!)
            scene.spawnNeonTubeFixture(glm::vec3(cx, archY * 0.48f, cz - spanZ * 0.52f), glm::vec3(0.0f, 1.0f, 0.0f), archY - 0.50f, 0.042f, leftCol, 12000.0f);
            scene.spawnNeonTubeFixture(glm::vec3(cx, archY * 0.48f, cz + spanZ * 0.52f), glm::vec3(0.0f, 1.0f, 0.0f), archY - 0.50f, 0.042f, rightCol, 12000.0f);
            if (addFloorRails) {
                // Low tarmac-edge converging perspective LED rails for dramatic asphalt-skimming dolly shots!
                scene.spawnNeonTubeFixture(glm::vec3(cx, 0.10f, cz - spanZ * 0.46f), glm::vec3(1.0f, 0.0f, 0.0f), 2.8f, 0.028f, leftCol, 9500.0f);
                scene.spawnNeonTubeFixture(glm::vec3(cx, 0.10f, cz + spanZ * 0.46f), glm::vec3(1.0f, 0.0f, 0.0f), 2.8f, 0.028f, rightCol, 9500.0f);
            }
        };
        if (sbCfg.verticalSliceDemo) {
            // Full Automotive-Commercial LED Light Tunnel spanning South Boulevard (x=30..54, z=13.0)!
            for (int i = 0; i < 6; ++i) {
                spawnLedArch(31.5f + 4.2f * static_cast<f32>(i), 13.0f, 7.6f, 4.35f, (i % 2) == 1, true);
            }
            // Dramatic far-boulevard glowing crimson/cyan vanishing-point accent tubes in f/1.6 bokeh!
            scene.spawnNeonTubeFixture(glm::vec3(56.5f, 1.85f, 11.4f), glm::vec3(0.0f, 1.0f, 0.0f), 3.4f, 0.055f, cNeonMag, 16000.0f);
            scene.spawnNeonTubeFixture(glm::vec3(56.5f, 1.85f, 14.6f), glm::vec3(0.0f, 1.0f, 0.0f), 3.4f, 0.055f, cCyberCyan, 16000.0f);
        } else {
            // Full 6-Act Showcase: Studio LED Light Arches across every hero zone (Emotes/Combat, Charger Lane, Seven Vault Tunnel, Parkour Wing!)
            spawnLedArch(-6.2f, 4.5f, 7.8f, 4.45f, false, false);
            spawnLedArch(-1.2f, 4.5f, 7.8f, 4.45f, true,  false);
            spawnLedArch( 3.8f, 4.5f, 7.8f, 4.45f, false, false);
            // Charger & Lotus Seven Automotive Boulevard LED Tunnel (z=13.0)
            for (int i = 0; i < 5; ++i) {
                spawnLedArch(-1.5f + 4.8f * static_cast<f32>(i), 13.0f, 8.2f, 4.60f, (i % 2) == 1, false);
            }
            for (int i = 0; i < 5; ++i) {
                spawnLedArch(29.5f + 4.5f * static_cast<f32>(i), 13.0f, 8.0f, 4.50f, (i % 2) == 0, true);
            }
            // Act 6 Parkour Wing overhead neon gantries (Wall-Run, Ledge-Hang, Zipline, Rope Swing)
            for (int i = 0; i < 5; ++i) {
                const f32 wx = 12.0f + 7.2f * static_cast<f32>(i);
                scene.spawnNeonTubeFixture(glm::vec3(wx, 5.55f, 20.4f), glm::vec3(0.0f, 0.0f, 1.0f), 6.2f, 0.055f, (i % 2 == 0) ? cCyberCyan : cNeonMag, 15000.0f);
            }
        }
    }
    syncSceneResources(scene);
    resetCacheAndExposure(camera.computeManualEV100());
    m_dlssNeedsReset = true;
    m_dlssFGFrameId = 0;
    m_dlssFGHasValidInterp = false;

    std::filesystem::path rawP(outRawPath);
    if (rawP.has_parent_path()) {
        std::filesystem::create_directories(rawP.parent_path());
    }
    auto toLowerStr = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    const bool isAuditMode = (camMotionMode.rfind("audit:", 0) == 0);
    const std::string outExt = toLowerStr(rawP.extension().string());
    const bool isVideoPipe = (!isAuditMode && (outExt == ".mp4" || outExt == ".mkv" || outExt == ".mov"));
    const u32 pipeFps = settings.dlssFrameGenEnabled ? 60u : 30u;

    const bool isRgba16f = (m_outputLDR.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    const u32 bpp = isRgba16f ? 8u : 4u;
    const u32 pxCount = m_outputLDR.width * m_outputLDR.height;
    const std::size_t rgba8Bytes = static_cast<std::size_t>(pxCount) * 4u;
    VkDeviceSize byteSize = static_cast<VkDeviceSize>(pxCount) * bpp;
    std::vector<u8> rgba8Scratch(isRgba16f ? rgba8Bytes : 0u);

    // Async 6-slot ring-buffered writer: pipes RGBA straight into GPU h264_nvenc (zero raw SSD writes, zero GPU stalls!)
    struct AsyncFrameWriter {
        std::FILE* fp = nullptr;
        bool isPipe = false;
        bool asyncEnabled = false;
        std::size_t frameBytes = 0;
        std::vector<std::vector<u8>> pool;
        std::deque<u32> freeQ;
        std::deque<u32> readyQ;
        std::mutex mtx;
        std::condition_variable cv;
        bool stop = false;
        bool writeError = false;
        std::thread worker;

        bool open(const std::string& path, bool usePipe, u32 w, u32 h, u32 fps, std::size_t bytes, bool useAsync) {
            isPipe = usePipe;
            asyncEnabled = useAsync;
            frameBytes = bytes;
            if (isPipe) {
                std::string genericPath = std::filesystem::path(path).generic_string();
                std::string cmd = "ffmpeg -y -hide_banner -loglevel error -f rawvideo -pix_fmt rgba -s "
                    + std::to_string(w) + "x" + std::to_string(h) + " -r " + std::to_string(fps)
                    + " -i - -c:v h264_nvenc -preset p4 -tune hq -rc vbr -cq 16 -b:v 0 -pix_fmt yuv420p -movflags +faststart \""
                    + genericPath + "\"";
#ifdef _WIN32
                fp = _popen(cmd.c_str(), "wb");
#else
                fp = popen(cmd.c_str(), "w");
#endif
                if (!fp) {
                    AETHER_ERROR("Video", "Failed to launch ffmpeg NVENC pipe for: %s", path.c_str());
                    return false;
                }
            } else {
                fp = std::fopen(path.c_str(), "wb");
                if (!fp) {
                    AETHER_ERROR("Video", "Failed to open raw output file: %s", path.c_str());
                    return false;
                }
            }
            if (asyncEnabled) {
                constexpr u32 kSlots = 6u;
                pool.resize(kSlots);
                for (u32 i = 0; i < kSlots; ++i) {
                    pool[i].resize(frameBytes);
                    freeQ.push_back(i);
                }
                worker = std::thread([this]() {
                    for (;;) {
                        u32 slot = 0;
                        {
                            std::unique_lock<std::mutex> lk(mtx);
                            cv.wait(lk, [&]() { return !readyQ.empty() || stop; });
                            if (readyQ.empty() && stop) break;
                            slot = readyQ.front();
                            readyQ.pop_front();
                        }
                        if (!writeError && fp) {
                            if (std::fwrite(pool[slot].data(), 1, frameBytes, fp) != frameBytes) {
                                writeError = true;
                            }
                        }
                        {
                            std::lock_guard<std::mutex> lk(mtx);
                            freeQ.push_back(slot);
                        }
                        cv.notify_one();
                    }
                });
            }
            return true;
        }

        void enqueueRgba(const void* src, bool srcRgba16f, u32 pixels) {
            if (!fp) return;
            if (!asyncEnabled) {
                if (srcRgba16f) {
                    std::vector<u8> tmp(frameBytes);
                    convertRgba16fToRgba8(static_cast<const u16*>(src), tmp.data(), pixels);
                    std::fwrite(tmp.data(), 1, frameBytes, fp);
                } else {
                    std::fwrite(src, 1, frameBytes, fp);
                }
                return;
            }
            u32 slot = 0;
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [&]() { return !freeQ.empty(); });
                slot = freeQ.front();
                freeQ.pop_front();
            }
            if (srcRgba16f) {
                convertRgba16fToRgba8(static_cast<const u16*>(src), pool[slot].data(), pixels);
            } else {
                std::memcpy(pool[slot].data(), src, frameBytes);
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                readyQ.push_back(slot);
            }
            cv.notify_one();
        }

        int close() {
            if (asyncEnabled && worker.joinable()) {
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    stop = true;
                }
                cv.notify_all();
                worker.join();
            }
            int rc = 0;
            if (fp) {
                if (isPipe) {
#ifdef _WIN32
                    rc = _pclose(fp);
#else
                    rc = pclose(fp);
#endif
                } else {
                    std::fclose(fp);
                }
                fp = nullptr;
            }
            return rc;
        }

        ~AsyncFrameWriter() { close(); }
    } frameWriter;

    if (!frameWriter.open(outRawPath, isVideoPipe, m_outputLDR.width, m_outputLDR.height, pipeFps, rgba8Bytes, !isAuditMode)) {
        return false;
    }
    std::FILE* rawFile = frameWriter.fp;
    std::FILE* csvFile = nullptr;
    if (!isVideoPipe) {
        std::string csvPath = outRawPath + ".csv";
        csvFile = std::fopen(csvPath.c_str(), "w");
        if (csvFile) {
            std::fprintf(csvFile, "frame,gpu_ms,fps\n");
        }
    }

    // 2-slot host-cached staging buffer (slot 0 = m_dlssgInterp, slot 1 = m_outputLDR) fused into main frame cmdbuf!
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = byteSize * 2u;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO;
    aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;

    VkBuffer readbackBuf = VK_NULL_HANDLE;
    VmaAllocation readbackAlloc = VK_NULL_HANDLE;
    VmaAllocationInfo allocInfo{};
    AETHER_CHECK_VK(vmaCreateBuffer(m_ctx.allocator(), &bci, &aci, &readbackBuf, &readbackAlloc, &allocInfo));

    const glm::vec3 basePos = camera.position;
    const glm::vec3 baseTarget = camera.orbitTarget;
    const f32 baseOrbitYaw = camera.orbitYawDeg;
    const ShowcaseSceneId activeSc = scene.activeShowcase();
    std::vector<f64> sumPassMs;
    std::vector<std::string> passNames;
    std::vector<f64> frameMsList;
    frameMsList.reserve(frames);
    RendererSettings runSettings = settings;
    u32 rawFramesWritten = 0;
    const auto wallT0 = std::chrono::steady_clock::now();

    auto stepFrame = [&](u32 simFrame, bool capture) -> f64 {
        m_accumFrameCount = 1; // strictly 1-SPP real-time moving frame
        prepareDlssFeature(runSettings);
        AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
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

        updateSceneBuffers(scene, camera, runSettings, 1.8f + static_cast<f32>(simFrame) * 0.016f, 0.016f);
        updateSet0Bindings();
        recordComputeGraph(m_cmd, camera, runSettings);

        // Fuse readback copy directly into m_cmd (eliminates 2x per-frame immediateSubmit + vkQueueWaitIdle stalls!)
        const bool copyInterp = capture && m_dlssFGActiveThisFrame && m_dlssFGHasValidInterp;
        if (capture) {
            auto recordImgCopy = [&](GpuImage& img, VkDeviceSize dstOffset) {
                VkImageLayout prev = img.currentLayout;
                transitionImageLayout(m_cmd, img.image, prev, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

                VkBufferImageCopy copy{};
                copy.bufferOffset = dstOffset;
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {img.width, img.height, 1};
                vkCmdCopyImageToBuffer(m_cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf, 1, &copy);

                transitionImageLayout(m_cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prev,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            };
            if (copyInterp) recordImgCopy(m_dlssgInterp, 0);
            recordImgCopy(m_outputLDR, byteSize);
        }
        AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));

        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &m_cmd;
        AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));

        m_renderGraph.resolveTimings(m_ctx);
        const auto& timings = m_renderGraph.timings();
        f64 frameGpuMs = 0.0;
        if (capture) {
            if (sumPassMs.empty()) {
                sumPassMs.resize(timings.size(), 0.0);
                passNames.reserve(timings.size());
                for (const auto& pt : timings) passNames.push_back(pt.name);
            }
            for (std::size_t pi = 0; pi < timings.size() && pi < sumPassMs.size(); ++pi) {
                sumPassMs[pi] += static_cast<f64>(timings[pi].gpuMs);
            }
        }
        for (const auto& pt : timings) {
            frameGpuMs += static_cast<f64>(pt.gpuMs);
        }

        if (capture) {
            vmaInvalidateAllocation(m_ctx.allocator(), readbackAlloc, copyInterp ? 0 : byteSize, copyInterp ? (byteSize * 2u) : byteSize);
            const u8* mappedBase = static_cast<const u8*>(allocInfo.pMappedData);
            if (copyInterp) {
                frameWriter.enqueueRgba(mappedBase, isRgba16f, pxCount);
                ++rawFramesWritten;
            }
            frameWriter.enqueueRgba(mappedBase + byteSize, isRgba16f, pxCount);
            ++rawFramesWritten;
        }

        ++m_frameIndex;
        return frameGpuMs;
    };

    const glm::vec3 savedSunDir = scene.environment().sunDir;
    const glm::vec3 savedSunColor = scene.environment().sunColor;
    const f32 savedSunIntensity = scene.environment().sunIntensity;
    const f32 savedSkyExp = scene.environment().skyExposure;
    const f32 savedFogDensity = scene.environment().fogDensity;
    const f32 savedFogFalloff = scene.environment().fogHeightFalloff;
    const f32 savedGodRay = scene.environment().godRayStrength;
    const f32 savedHgG = scene.environment().hgG;
    const f32 savedExpComp = camera.exposureCompensation;
    const f32 savedFocalMm = camera.focalLengthMm;
    const f32 savedFStop = camera.fStop;
    const f32 savedShutterInv = camera.shutterSpeedInv;
    const f32 savedFocusDist = camera.focusDistance;
    // Aperture-priority exposure lock helper: adjusts f-stop for bokeh while preserving exact scene EV100!
    auto setBokehAperture = [&](f32 targetFStop) {
        f32 oldF = std::max(0.7f, camera.fStop);
        f32 newF = std::clamp(targetFStop, 1.0f, 22.0f);
        f32 ratio = oldF / newF;
        camera.fStop = newF;
        camera.shutterSpeedInv = std::clamp(camera.shutterSpeedInv * ratio * ratio, 1.0f, 64000.0f);
    };
    const bool isNightFlash = (camMotionMode == "flash-narrow" || camMotionMode == "flash-zoom" || camMotionMode == "flash-wide");
    if (camMotionMode == "sandbox-parkour" && sbCfg.kinoCamera) {
        // EXTREME KINO DARK AUTOMOTIVE STUDIO LED LIGHTING: pitch-black obsidian night + volumetric god-rays + rain-slicked mirror asphalt + f/1.6 anamorphic bokeh & lens flares!
        runSettings.dofEnabled = true;
        runSettings.bloomEnabled = true;
        runSettings.volumetricEnabled = true;
        runSettings.rainWetness = std::max(runSettings.rainWetness, 0.86f);
        runSettings.puddleCoverage = std::max(runSettings.puddleCoverage, 0.68f);
        runSettings.rainIntensity = std::max(runSettings.rainIntensity, 0.25f);
        runSettings.lensFlareStrength = 0.30f;
        scene.environment().fogDensity = std::max(scene.environment().fogDensity, 0.017f);
        scene.environment().fogHeightFalloff = 0.14f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.78f;
        // Kill flat daytime sun/sky -> deep inky-black midnight studio so LED bars, volumetric spotlights & muzzle flashes POP!
        scene.environment().sunDir = glm::normalize(glm::vec3(-0.25f, 0.78f, -0.57f));
        scene.environment().sunColor = glm::vec3(0.22f, 0.36f, 0.92f);
        scene.environment().sunIntensity = 380.0f;
        scene.environment().skyExposure = 0.004f;
        camera.focalLengthMm = 34.0f;
        camera.exposureCompensation = -0.15f;
        setBokehAperture(1.6f);
    }
    if (isCinemaMode) {
        // Subtle theatrical AgX filmic grade: deep shadow contrast, rich color separation, clean anamorphic highlights
        runSettings.bloomEnabled = true;
        runSettings.bloomStrength = 0.018f;
        runSettings.colorGradingEnabled = true;
        runSettings.colorTemperature = 0.02f;
        runSettings.colorTint = 0.0f;
        runSettings.colorContrast = 1.12f;
        runSettings.colorSaturation = 1.08f;
        runSettings.vignetteEnabled = true;
        runSettings.vignetteStrength = 0.14f;
        runSettings.lensFlareEnabled = true;
        runSettings.lensFlareStrength = 0.16f;
    }
    if (camMotionMode == "sun-sweep" || camMotionMode == "fast-light" || camMotionMode == "cinema-fast-whip") {
        // Calibrated to Sponza EV100=8.0 (prevents +1.7-stop stone floor clipping!)
        f32 azR = glm::radians(-72.0f), elR = glm::radians(32.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.82f, 0.56f);
        scene.environment().sunIntensity = 48000.0f;
        scene.environment().skyExposure = 2.25f;
        if (camMotionMode == "cinema-fast-whip") {
            camera.exposureCompensation = -0.35f;
            camera.focalLengthMm = 30.0f;
            camera.position = glm::vec3(6.6f, 2.25f, -1.75f);
            camera.orbitTarget = glm::vec3(-4.2f, 2.20f, 0.85f);
        }
    } else if (camMotionMode == "cinema-sponza-crane") {
        // Chiaroscuro golden-hour 2nd-floor ivy crane dive into sunlit arches & velvet drapes
        f32 azR = glm::radians(-48.0f), elR = glm::radians(22.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.68f, 0.34f);
        scene.environment().sunIntensity = 48000.0f;
        scene.environment().skyExposure = 1.25f;
        scene.environment().fogDensity = 0.010f;
        scene.environment().godRayStrength = 0.90f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        camera.exposureCompensation = -0.30f;
        camera.focalLengthMm = 24.0f;
        camera.position = glm::vec3(5.6f, 6.10f, -2.15f);
        camera.orbitTarget = glm::vec3(-2.5f, 3.60f, 1.90f);
    } else if (camMotionMode == "glass-throw" || camMotionMode == "glass-pile" || camMotionMode == "cinema-glass-hero") {
        // Calibrated diagonal golden sun (EV100=8.0) so glass balls keep deep dark internal refractions & crisp specular caustics (zero whiteout!)
        f32 azR = glm::radians(25.0f), elR = glm::radians(56.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.92f, 0.80f);
        scene.environment().sunIntensity = 44000.0f;
        scene.environment().skyExposure = 1.85f;
        if (camMotionMode == "cinema-glass-hero") {
            camera.exposureCompensation = -0.45f;
            camera.focalLengthMm = 35.0f;
            camera.position = glm::vec3(5.4f, 2.00f, -1.65f);
            camera.orbitTarget = glm::vec3(-0.5f, 0.90f, 0.0f);
        }
    } else if (camMotionMode == "flashlight") {
        // Moonlit twilight Sponza: dim cool moonlight so dynamic flashlight + moving fire torches drive live shadows & multi-bounce GI
        f32 azR = glm::radians(-35.0f), elR = glm::radians(46.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.48f, 0.65f, 1.0f);
        scene.environment().sunIntensity = 4200.0f;
        scene.environment().skyExposure = 0.045f;
        runSettings.flashlightEnabled = true;
    } else if (camMotionMode == "neon" || camMotionMode == "skinned-neon" || camMotionMode == "character-neon" || camMotionMode == "cinema-neon-low") {
        // Cyberpunk Neon Midnight Sponza: deep inky-black midnight + crisp volumetric cyan/magenta spotlights & neon colonnade tubes
        scene.environment().sunDir = glm::normalize(glm::vec3(-0.25f, 0.78f, -0.57f));
        scene.environment().sunColor = glm::vec3(0.28f, 0.42f, 0.95f);
        scene.environment().sunIntensity = 450.0f;
        scene.environment().skyExposure = 0.003f;
        scene.environment().fogDensity = 0.016f;
        scene.environment().godRayStrength = 1.0f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        if (camMotionMode == "cinema-neon-low") {
            camera.exposureCompensation = -0.20f;
            camera.focalLengthMm = 32.0f;
            camera.position = glm::vec3(7.6f, 0.62f, -1.45f);
            camera.orbitTarget = glm::vec3(-3.8f, 2.10f, 0.45f);
            runSettings.lensFlareStrength = 0.28f;
        }
    } else if (camMotionMode == "cinema-cars-sweep") {
        camera.exposureCompensation = -0.10f;
        camera.focalLengthMm = 46.0f;
        camera.position = glm::vec3(-8.4f, 0.95f, 2.9f);
        camera.orbitTarget = glm::vec3(-5.2f, 0.72f, -1.4f);
        runSettings.lensFlareStrength = 0.24f;
    } else if (camMotionMode == "cinema-jungle-reveal") {
        scene.environment().fogDensity = 0.011f;
        scene.environment().godRayStrength = 1.0f;
        runSettings.volumetricEnabled = true;
        camera.exposureCompensation = -0.18f;
        camera.focalLengthMm = 34.0f;
        camera.position = glm::vec3(-8.5f, -0.5f, -9.2f);
        camera.orbitTarget = glm::vec3(-22.0f, 2.8f, -24.0f);
    } else if (camMotionMode == "cinema-firearms-macro") {
        camera.exposureCompensation = -0.05f;
        camera.focalLengthMm = 52.0f;
        camera.position = glm::vec3(-1.05f, 1.12f, 1.65f);
        camera.orbitTarget = glm::vec3(-0.55f, 0.92f, 0.02f);
        runSettings.lensFlareStrength = 0.20f;
    } else if (camMotionMode == "fog-cathedral-godrays") {
        f32 azR = glm::radians(164.0f), elR = glm::radians(54.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.74f, 0.38f);
        scene.environment().sunIntensity = 62000.0f;
        scene.environment().skyExposure = 1.15f;
        scene.environment().fogDensity = 0.028f;
        scene.environment().fogHeightFalloff = 0.12f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.86f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        camera.exposureCompensation = -0.35f;
        camera.focalLengthMm = 25.0f;
        camera.position = glm::vec3(7.2f, 1.00f, -1.95f);
        camera.orbitTarget = glm::vec3(-4.8f, 4.10f, 1.35f);
    } else if (camMotionMode == "fog-density-sweep") {
        f32 azR = glm::radians(-34.0f), elR = glm::radians(36.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.86f, 0.62f);
        scene.environment().sunIntensity = 52000.0f;
        scene.environment().skyExposure = 1.80f;
        scene.environment().fogDensity = 0.005f;
        scene.environment().fogHeightFalloff = 0.18f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.80f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        camera.exposureCompensation = -0.25f;
        camera.focalLengthMm = 28.0f;
        camera.position = glm::vec3(7.4f, 2.05f, -0.55f);
        camera.orbitTarget = glm::vec3(-5.5f, 2.30f, 0.10f);
    } else if (camMotionMode == "fog-cyberpunk-storm") {
        scene.environment().sunDir = glm::normalize(glm::vec3(-0.25f, 0.78f, -0.57f));
        scene.environment().sunColor = glm::vec3(0.22f, 0.36f, 0.92f);
        scene.environment().sunIntensity = 150.0f;
        scene.environment().skyExposure = 0.002f;
        scene.environment().fogDensity = 0.022f;
        scene.environment().fogHeightFalloff = 0.16f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.82f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        runSettings.lensFlareStrength = 0.28f;
        camera.exposureCompensation = -0.15f;
        camera.focalLengthMm = 30.0f;
        camera.position = glm::vec3(7.6f, 0.60f, -1.50f);
        camera.orbitTarget = glm::vec3(-3.5f, 2.35f, 0.35f);
    } else if (camMotionMode == "fog-noir-flashlight") {
        f32 azR = glm::radians(-28.0f), elR = glm::radians(54.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.45f, 0.62f, 1.0f);
        scene.environment().sunIntensity = 900.0f;
        scene.environment().skyExposure = 0.003f;
        scene.environment().fogDensity = 0.024f;
        scene.environment().fogHeightFalloff = 0.22f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.78f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = true;
        runSettings.flashlightBeamDeg = 8.0f;
        runSettings.flashlightSpillDeg = 18.0f;
        runSettings.flashlightIntensity = 200000.0f;
        runSettings.flashlightColor = glm::vec3(0.96f, 0.95f, 0.90f);
        camera.exposureCompensation = -0.10f;
        camera.focalLengthMm = 28.0f;
        camera.position = glm::vec3(7.8f, 1.65f, -0.55f);
        camera.orbitTarget = glm::vec3(-4.0f, 1.85f, 0.20f);
    } else if (camMotionMode == "fog-brazier-crane") {
        f32 azR = glm::radians(138.0f), elR = glm::radians(34.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.48f, 0.16f);
        scene.environment().sunIntensity = 48000.0f;
        scene.environment().skyExposure = 0.14f;
        scene.environment().fogDensity = 0.018f;
        scene.environment().fogHeightFalloff = 0.20f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.84f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        camera.exposureCompensation = -0.28f;
        camera.focalLengthMm = 28.0f;
        camera.position = glm::vec3(6.0f, 5.20f, -2.00f);
        camera.orbitTarget = glm::vec3(-3.2f, 2.00f, 0.55f);
    } else if (camMotionMode == "fog-prism-lights") {
        f32 azR = glm::radians(150.0f), elR = glm::radians(48.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.32f, 0.48f, 1.0f);
        scene.environment().sunIntensity = 750.0f;
        scene.environment().skyExposure = 0.004f;
        scene.environment().fogDensity = 0.024f;
        scene.environment().fogHeightFalloff = 0.15f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.82f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        runSettings.lensFlareStrength = 0.26f;
        camera.exposureCompensation = -0.10f;
        camera.focalLengthMm = 28.0f;
        camera.position = glm::vec3(7.2f, 1.35f, 1.40f);
        camera.orbitTarget = glm::vec3(-4.5f, 2.55f, -0.25f);
    } else if (camMotionMode == "fog-jungle-mist") {
        f32 azR = glm::radians(175.0f), elR = glm::radians(22.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.78f, 0.46f);
        scene.environment().fogDensity = 0.020f;
        scene.environment().fogHeightFalloff = 0.06f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.85f;
        runSettings.volumetricEnabled = true;
        camera.exposureCompensation = -0.18f;
        camera.focalLengthMm = 32.0f;
        camera.position = glm::vec3(-9.0f, -0.7f, -9.8f);
        camera.orbitTarget = glm::vec3(-22.0f, 2.8f, -24.0f);
    } else if (camMotionMode == "fog-cars-noir") {
        scene.environment().fogDensity = 0.030f;
        scene.environment().fogHeightFalloff = 0.24f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.82f;
        runSettings.volumetricEnabled = true;
        runSettings.lensFlareStrength = 0.26f;
        camera.exposureCompensation = -0.22f;
        camera.focalLengthMm = 44.0f;
        camera.position = glm::vec3(-8.4f, 0.95f, 2.90f);
        camera.orbitTarget = glm::vec3(-5.2f, 0.72f, -1.40f);
    } else if (camMotionMode == "nextgen-cyber-rain") {
        // Pouring Midnight Neon Rain + Mirror Puddles + Concentric Ripples + Electric Sparks + f/1.8 Bokeh!
        scene.environment().sunDir = glm::normalize(glm::vec3(-0.25f, 0.78f, -0.57f));
        scene.environment().sunColor = glm::vec3(0.22f, 0.36f, 0.92f);
        scene.environment().sunIntensity = 180.0f;
        scene.environment().skyExposure = 0.002f;
        scene.environment().fogDensity = 0.017f;
        scene.environment().fogHeightFalloff = 0.16f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.82f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        runSettings.rainWetness = 1.0f;
        runSettings.puddleCoverage = 0.72f;
        runSettings.rainIntensity = 0.88f;
        runSettings.fireParticlesEnabled = true;
        runSettings.dofEnabled = true;
        runSettings.lensFlareStrength = 0.26f;
        camera.exposureCompensation = -0.15f;
        camera.focalLengthMm = 34.0f;
        setBokehAperture(1.8f);
        camera.focusDistance = 5.8f;
        camera.position = glm::vec3(7.4f, 0.50f, -1.35f);
        camera.orbitTarget = glm::vec3(-3.6f, 1.45f, 0.35f);
    } else if (camMotionMode == "nextgen-fire-embers") {
        // Twilight Rain-Soaked Courtyard + 4 Roaring Fire Braziers + Swirling Embers + Wet Puddle Reflections + f/1.8 Bokeh!
        f32 azR = glm::radians(144.0f), elR = glm::radians(22.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.36f, 0.55f, 1.0f);
        scene.environment().sunIntensity = 5400.0f;
        scene.environment().skyExposure = 0.035f;
        scene.environment().fogDensity = 0.009f;
        scene.environment().fogHeightFalloff = 0.20f;
        scene.environment().godRayStrength = 0.90f;
        scene.environment().hgG = 0.80f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
        runSettings.rainWetness = 0.92f;
        runSettings.puddleCoverage = 0.68f;
        runSettings.rainIntensity = 0.25f;
        runSettings.fireParticlesEnabled = true;
        runSettings.dofEnabled = true;
        runSettings.bloomStrength = 0.022f;
        camera.exposureCompensation = -0.25f;
        camera.focalLengthMm = 34.0f;
        setBokehAperture(1.8f);
        camera.focusDistance = 4.6f;
        camera.position = glm::vec3(6.4f, 1.05f, -0.65f);
        camera.orbitTarget = glm::vec3(-1.6f, 1.55f, 0.20f);
    } else if (camMotionMode == "nextgen-cars-bokeh") {
        // 54mm f/1.8 DLSS-Compatible Physical Bokeh + Live Rack Focus across Charger -> Stratos -> Lotus Seven!
        scene.environment().fogDensity = 0.0085f;
        scene.environment().fogHeightFalloff = 0.22f;
        scene.environment().godRayStrength = 0.90f;
        scene.environment().hgG = 0.80f;
        runSettings.volumetricEnabled = true;
        runSettings.rainWetness = 0.45f;
        runSettings.puddleCoverage = 0.30f;
        runSettings.rainIntensity = 0.0f;
        runSettings.dofEnabled = true;
        runSettings.lensFlareStrength = 0.22f;
        camera.exposureCompensation = -0.15f;
        camera.focalLengthMm = 54.0f;
        setBokehAperture(1.8f);
        camera.position = glm::vec3(-8.2f, 0.82f, 2.75f);
        camera.orbitTarget = glm::vec3(-5.2f, 0.72f, -1.35f);
        camera.focusDistance = std::max(1.8f, glm::length(camera.orbitTarget - camera.position) - 0.95f);
    } else if (camMotionMode == "nextgen-firearms-bokeh") {
        // 64mm f/1.6 Razor-Sharp Macro 2-Beat Rack-Focus Glide across Fore-Optic -> MK18 -> M4 Shotgun!
        runSettings.dofEnabled = true;
        runSettings.lensFlareStrength = 0.16f;
        camera.exposureCompensation = -0.05f;
        camera.focalLengthMm = 64.0f;
        setBokehAperture(1.6f);
        camera.position = glm::vec3(-1.12f, 1.08f, 1.56f);
        camera.orbitTarget = glm::vec3(-0.55f, 0.92f, 0.02f);
        camera.focusDistance = std::max(0.75f, glm::length(camera.orbitTarget - camera.position) - 0.52f);
    } else if (camMotionMode == "nextgen-jungle-monsoon") {
        // Tropical Monsoon Rain + Wet Glistening Mayan Stone + Golden Sunbeams + Water Caustics + f/2.0 Bokeh!
        f32 azR = glm::radians(172.0f), elR = glm::radians(28.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.84f, 0.56f);
        scene.environment().fogDensity = 0.011f;
        scene.environment().fogHeightFalloff = 0.06f;
        scene.environment().godRayStrength = 1.0f;
        scene.environment().hgG = 0.84f;
        runSettings.volumetricEnabled = true;
        runSettings.rainWetness = 0.98f;
        runSettings.puddleCoverage = 0.68f;
        runSettings.rainIntensity = 0.85f;
        runSettings.waterCausticsStrength = 0.50f;
        runSettings.dofEnabled = true;
        camera.exposureCompensation = -0.15f;
        camera.focalLengthMm = 34.0f;
        setBokehAperture(2.0f);
        camera.focusDistance = 12.0f;
        camera.position = glm::vec3(-9.4f, -1.1f, -9.8f);
        camera.orbitTarget = glm::vec3(-22.0f, 2.2f, -24.0f);
    } else if (camMotionMode == "nextgen-courtyard-caustics") {
        // Sunlit Mediterranean Reflecting Pool: Animated Ripples + Dancing Golden Caustics + Full Emerald Crystal w/ f/1.8 Bokeh!
        f32 azR = glm::radians(-42.0f), elR = glm::radians(36.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.88f, 0.66f);
        scene.environment().sunIntensity = 94000.0f;
        scene.environment().skyExposure = 1.20f;
        scene.environment().fogDensity = 0.006f;
        scene.environment().godRayStrength = 0.80f;
        runSettings.volumetricEnabled = true;
        runSettings.rainWetness = 0.22f;
        runSettings.puddleCoverage = 0.35f;
        runSettings.rainIntensity = 0.0f;
        runSettings.waterCausticsStrength = 1.0f;
        runSettings.dofEnabled = true;
        camera.exposureCompensation = -0.10f;
        camera.focalLengthMm = 40.0f;
        setBokehAperture(1.8f);
        camera.position = glm::vec3(3.8f, 2.05f, 6.2f);
        camera.orbitTarget = glm::vec3(0.0f, 1.15f, -0.3f);
        camera.focusDistance = 6.6f;
    } else if (camMotionMode == "photo-gems-macro") {
        // 56mm f/1.5 Luxury Jewelry Macro Rack-Focus: FULL Round-Brilliant Diamond, Moissanite & Emerald cleanly framed!
        runSettings.volumetricEnabled = false;
        runSettings.dofEnabled = true;
        runSettings.dispersionEnabled = true;
        runSettings.bloomStrength = 0.016f;
        runSettings.lensFlareStrength = 0.14f;
        camera.exposureCompensation = 0.0f;
        camera.focalLengthMm = 56.0f;
        setBokehAperture(1.5f);
        camera.position = glm::vec3(-0.92f, 0.48f, 1.32f);
        camera.orbitTarget = glm::vec3(-0.36f, 0.25f, 0.12f);
        camera.focusDistance = glm::length(camera.orbitTarget - camera.position);
    } else if (camMotionMode == "photo-sponza-rain-arch") {
        // Brand-new open-courtyard diagonal storm angle: hardware ray-queried 3D rain pouring into open atrium (0 indoor rain!) + splash crowns on puddles!
        f32 azR = glm::radians(135.0f), elR = glm::radians(42.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.38f, 0.58f, 1.00f);
        scene.environment().sunIntensity = 5800.0f;
        scene.environment().skyExposure = 0.022f;
        scene.environment().fogDensity = 0.0030f; // crystal-clear dark night air, deep wet blacks!
        scene.environment().fogHeightFalloff = 0.20f;
        scene.environment().godRayStrength = 0.50f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
        runSettings.rainWetness = 1.0f;
        runSettings.puddleCoverage = 0.76f;
        runSettings.rainIntensity = 0.92f;
        runSettings.dofEnabled = true;
        runSettings.bloomStrength = 0.016f;
        runSettings.colorContrast = 1.16f;
        camera.exposureCompensation = -0.14f;
        camera.focalLengthMm = 40.0f;
        setBokehAperture(1.6f);
        camera.position = glm::vec3(5.6f, 0.72f, 2.15f);
        camera.orbitTarget = glm::vec3(-3.8f, 1.65f, -2.05f);
        camera.focusDistance = 5.4f;
    } else if (camMotionMode == "photo-brazier-closeup") {
        // Intimate 40mm f/1.8 hero arc framing wet puddle floor -> gnarled charred wood brazier -> roaring 3D flames -> billowing smoke!
        f32 azR = glm::radians(146.0f), elR = glm::radians(32.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.28f, 0.48f, 1.0f);
        scene.environment().sunIntensity = 1800.0f;
        scene.environment().skyExposure = 0.008f;
        scene.environment().fogDensity = 0.0035f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
        runSettings.rainWetness = 0.88f;
        runSettings.puddleCoverage = 0.62f;
        runSettings.rainIntensity = 0.0f;
        runSettings.fireParticlesEnabled = true;
        runSettings.dofEnabled = true;
        runSettings.bloomStrength = 0.018f;
        runSettings.colorContrast = 1.15f;
        camera.exposureCompensation = -0.32f;
        camera.focalLengthMm = 38.0f;
        setBokehAperture(1.8f);
        camera.position = glm::vec3(6.65f, 1.48f, -0.05f);
        camera.orbitTarget = glm::vec3(3.15f, 1.62f, 2.30f);
        camera.focusDistance = glm::length(glm::vec3(3.4f, 1.38f, 2.35f) - camera.position);
    } else if (camMotionMode == "photo-cars-rear-track") {
        // Crisp dark-studio rear-3/4 Charger R/T -> FULL Lancia Stratos Bertone wedge -> scarlet Lotus Seven!
        scene.environment().fogDensity = 0.0f;
        runSettings.volumetricEnabled = false;
        runSettings.rainWetness = 0.0f;
        runSettings.dofEnabled = true;
        runSettings.bloomStrength = 0.014f;
        runSettings.lensFlareStrength = 0.14f;
        runSettings.colorContrast = 1.14f;
        camera.exposureCompensation = -0.10f;
        camera.focalLengthMm = 46.0f;
        setBokehAperture(1.7f);
        camera.position = glm::vec3(-2.4f, 0.92f, -4.8f);
        camera.orbitTarget = glm::vec3(-5.6f, 0.72f, -1.6f);
        camera.focusDistance = std::max(2.0f, glm::length(camera.orbitTarget - camera.position) - 0.80f);
    } else if (camMotionMode == "photo-firearms-barrel") {
        // Dramatic low diagonal 60mm f/1.6 macro: 2011 Competition Pistol slide -> sweeping straight onto MK18 FDE quad-rail & optic!
        runSettings.volumetricEnabled = false;
        runSettings.dofEnabled = true;
        runSettings.bloomStrength = 0.014f;
        runSettings.lensFlareStrength = 0.10f;
        runSettings.colorContrast = 1.14f;
        camera.exposureCompensation = -0.04f;
        camera.focalLengthMm = 60.0f;
        setBokehAperture(1.6f);
        camera.position = glm::vec3(-0.62f, 1.04f, 0.68f);
        camera.orbitTarget = glm::vec3(-1.02f, 0.96f, 0.12f);
        camera.focusDistance = glm::length(camera.orbitTarget - camera.position);
    } else if (camMotionMode == "photo-jungle-sunlit-rain") {
        // Brand-new elevated canopy-to-temple-steps sunlit tropical rain sweep: zero grey fog blanket, glistening wet stone & 3D backlit rain!
        f32 azR = glm::radians(148.0f), elR = glm::radians(28.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.86f, 0.62f);
        scene.environment().fogDensity = 0.0045f;
        scene.environment().fogHeightFalloff = 0.07f;
        scene.environment().godRayStrength = 0.85f;
        scene.environment().hgG = 0.80f;
        runSettings.volumetricEnabled = true;
        runSettings.rainWetness = 0.95f;
        runSettings.puddleCoverage = 0.68f;
        runSettings.rainIntensity = 0.86f;
        runSettings.waterCausticsStrength = 0.55f;
        runSettings.dofEnabled = true;
        runSettings.colorContrast = 1.14f;
        camera.exposureCompensation = -0.10f;
        camera.focalLengthMm = 34.0f;
        setBokehAperture(1.8f);
        camera.position = glm::vec3(2.2f, 5.8f, 1.8f);
        camera.orbitTarget = glm::vec3(-20.0f, 2.4f, -22.0f);
        camera.focusDistance = 26.0f;
    } else if (camMotionMode == "skinned-walk" || camMotionMode == "character-walk") {
        // High warm golden sun shining directly into Sponza's central courtyard so articulated reflections & live animated floor shadows pop dramatically
        f32 azR = glm::radians(-26.0f), elR = glm::radians(68.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.93f, 0.82f);
        scene.environment().sunIntensity = 108000.0f;
        scene.environment().skyExposure = 1.25f;
        scene.environment().fogDensity = 0.0f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "character-orbit") {
        // High cross-lit afternoon sun calibrated cleanly to Sponza EV100=8.0 (crisp sunlit stone & zero highlight clipping)
        f32 azR = glm::radians(42.0f), elR = glm::radians(66.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.92f, 0.80f);
        scene.environment().sunIntensity = 52000.0f;
        scene.environment().skyExposure = 2.85f;
        scene.environment().fogDensity = 0.0f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "character-sunset") {
        // Low 22-deg molten golden-hour sunset cutting through north colonnade arches + glowing courtyard fire braziers
        f32 azR = glm::radians(-20.0f), elR = glm::radians(22.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.56f, 0.24f);
        scene.environment().sunIntensity = 68000.0f;
        scene.environment().skyExposure = 0.95f;
        scene.environment().fogDensity = 0.012f;
        scene.environment().godRayStrength = 0.95f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "character-sweep") {
        // Live 170-deg sun azimuth sweep (-75 -> +95 deg) calibrated cleanly to Sponza EV100=8.0 (rich marble texture & natural hair/skin highlights)
        f32 azR = glm::radians(-75.0f), elR = glm::radians(60.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.88f, 0.70f);
        scene.environment().sunIntensity = 54000.0f;
        scene.environment().skyExposure = 2.85f;
        scene.environment().fogDensity = 0.0f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "character-jungle") {
        // Preserve Intel Jungle Ruins 8K kloppenheim HDRI sky + elevated tropical sun illuminating both character & towering mossy Mayan pyramid
        scene.environment().sunDir = glm::normalize(glm::vec3(0.76f, 0.46f, 0.34f));
        scene.environment().sunColor = glm::vec3(1.0f, 0.89f, 0.70f);
        scene.environment().fogDensity = 0.0040f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "sunset-fire") {
        // Low 16-deg molten golden-hour sunset cutting through dark arches + flickering warm courtyard fire braziers (EV100=8.0 calibrated)
        f32 azR = glm::radians(-24.0f), elR = glm::radians(16.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.52f, 0.20f);
        scene.environment().sunIntensity = 58000.0f;
        scene.environment().skyExposure = 0.20f;
        scene.environment().fogDensity = 0.015f;
        scene.environment().godRayStrength = std::max(savedGodRay, 1.0f);
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "gameplay-sponza" || camMotionMode == "ragdoll-sponza") {
        // High cross-lit afternoon sun calibrated cleanly to Sponza EV100=8.0
        f32 azR = glm::radians(36.0f), elR = glm::radians(62.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.93f, 0.82f);
        scene.environment().sunIntensity = 54000.0f;
        scene.environment().skyExposure = 2.80f;
        scene.environment().fogDensity = 0.0f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "cybr-motion-gameplay") {
        // High golden afternoon sun flooding Sponza's full central nave (z in [-1.2, +1.2]) with rich stone grain & crisp moving shadows!
        f32 azR = glm::radians(16.0f), elR = glm::radians(72.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.93f, 0.82f);
        scene.environment().sunIntensity = 42000.0f;
        scene.environment().skyExposure = 2.55f;
        scene.environment().fogDensity = 0.0f;
        runSettings.volumetricEnabled = false;
        runSettings.flashlightEnabled = false;
    } else if (camMotionMode == "gameplay-night") {
        // Moonlit midnight Sponza with live over-the-shoulder volumetric tactical flashlight + ember braziers
        f32 azR = glm::radians(-28.0f), elR = glm::radians(54.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.52f, 0.68f, 1.0f);
        scene.environment().sunIntensity = 2200.0f;
        scene.environment().skyExposure = 0.008f;
        scene.environment().fogDensity = 0.015f;
        scene.environment().godRayStrength = 0.90f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = true;
        runSettings.flashlightBeamDeg = 12.5f;
        runSettings.flashlightSpillDeg = 30.0f;
        runSettings.flashlightIntensity = 185000.0f;
        runSettings.flashlightColor = glm::vec3(0.98f, 0.94f, 0.86f);
    } else if (camMotionMode == "gameplay-jungle") {
        // Tropical golden sunlight illuminating playable character & towering mossy Mayan pyramid
        scene.environment().sunDir = glm::normalize(glm::vec3(0.76f, 0.46f, 0.34f));
        scene.environment().sunColor = glm::vec3(1.0f, 0.89f, 0.70f);
        scene.environment().fogDensity = 0.0040f;
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
    } else if (isNightFlash) {
        // Cinematic midnight Sponza: cool oblique silver-blue moonlight rimming upper arches + dark colonnade
        // so the off-axis handheld flashlight carves bold cast shadows, raking relief & warm/cool depth separation.
        f32 azR = glm::radians(-28.0f), elR = glm::radians(56.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.56f, 0.70f, 1.0f);
        scene.environment().sunIntensity = 2200.0f;
        scene.environment().skyExposure = 0.005f;
        scene.environment().fogDensity = std::max(savedFogDensity, (camMotionMode == "flash-narrow") ? 0.014f : 0.011f);
        scene.environment().godRayStrength = std::max(savedGodRay, 0.85f);
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = true;
        if (camMotionMode == "flash-narrow") {
            // High-candela tactical LED thrower (8 deg tight hotspot / 18 deg spill, crisp 6200K cold white)
            runSettings.flashlightBeamDeg = 8.0f;
            runSettings.flashlightSpillDeg = 18.0f;
            runSettings.flashlightIntensity = 215000.0f;
            runSettings.flashlightColor = glm::vec3(0.92f, 0.96f, 1.0f);
        } else if (camMotionMode == "flash-zoom") {
            // Live zoom-focus beam (animates smoothly 7.5 deg narrow -> 28 deg wide flood -> 8 deg narrow)
            runSettings.flashlightBeamDeg = 7.5f;
            runSettings.flashlightSpillDeg = 17.0f;
            runSettings.flashlightIntensity = 200000.0f;
            runSettings.flashlightColor = glm::vec3(0.99f, 0.95f, 0.88f);
        } else {
            // Wide warm halogen exploration beam (16 deg punchy hotspot / 42 deg wide spill, 3400K warm halogen)
            runSettings.flashlightBeamDeg = 16.0f;
            runSettings.flashlightSpillDeg = 42.0f;
            runSettings.flashlightIntensity = 128000.0f;
            runSettings.flashlightColor = glm::vec3(1.0f, 0.80f, 0.52f);
        }
    }

    if (isSkinnedWalk) {
        glm::vec3 startCharPos = isExternalChar ? extCharStartPos : glm::vec3(4.2f, 0.0f, 0.0f);
        if (camMotionMode == "character-orbit") {
            camera.position = startCharPos + glm::vec3(-1.45f, 1.54f, 0.65f);
            camera.orbitTarget = startCharPos + glm::vec3(0.0f, 1.48f, 0.0f);
        } else if (camMotionMode == "character-sunset") {
            camera.position = startCharPos + glm::vec3(1.95f, 1.12f, -2.05f);
            camera.orbitTarget = startCharPos + glm::vec3(0.0f, 1.15f, 0.0f);
        } else if (camMotionMode == "character-sweep") {
            camera.position = startCharPos + glm::vec3(-2.15f, 2.75f, 2.45f);
            camera.orbitTarget = startCharPos + glm::vec3(0.0f, 1.05f, 0.0f);
        } else if (camMotionMode == "character-jungle") {
            // Keep camera on the SE side looking NW so the towering sunlit Mayan pyramid & lush palm canopy frame her all 150 frames!
            camera.position = startCharPos + glm::vec3(1.85f, 1.56f, 1.45f);
            camera.orbitTarget = startCharPos + glm::vec3(-0.35f, 1.48f, -0.45f);
        } else {
            camera.position = startCharPos + glm::vec3(-2.65f, 1.48f, 2.25f);
            camera.orbitTarget = startCharPos + glm::vec3(0.05f, 1.04f, 0.0f);
        }
        glm::vec3 fwd = glm::normalize(camera.orbitTarget - camera.position);
        camera.yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
        camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
        if (camMotionMode == "character-sunset") {
            scene.clearDynamicLights();
            scene.addPointLight(glm::vec3(3.4f, 1.40f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.06f), 16000.0f, 0.12f, 13.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.08f), 16000.0f, 0.12f, 13.0f);
            scene.addPointLight(glm::vec3(3.4f, 1.40f, -2.35f), glm::vec3(1.0f, 0.38f, 0.07f), 14000.0f, 0.12f, 13.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.40f, -2.35f),glm::vec3(1.0f, 0.34f, 0.05f), 14000.0f, 0.12f, 13.0f);
        } else if (camMotionMode == "skinned-neon" || camMotionMode == "character-neon") {
            scene.clearDynamicLights();
            glm::vec3 cyanPos(2.2f, 5.4f, -3.4f);
            glm::vec3 cyanDir = glm::normalize((startCharPos + glm::vec3(0.0f, 1.1f, 0.0f)) - cyanPos);
            scene.aimSpotlightFixture(neonSpotA, cyanDir);
            scene.addSpotLight(cyanPos + cyanDir * 0.10f, cyanDir, glm::vec3(0.06f, 0.92f, 1.0f), 165000.0f, 12.0f, 24.0f, 0.08f, 28.0f);
            glm::vec3 magPos(-1.6f, 5.4f, 3.4f);
            glm::vec3 magDir = glm::normalize((startCharPos + glm::vec3(-0.3f, 1.0f, 0.0f)) - magPos);
            scene.aimSpotlightFixture(neonSpotB, magDir);
            scene.addSpotLight(magPos + magDir * 0.10f, magDir, glm::vec3(1.0f, 0.10f, 0.68f), 165000.0f, 12.0f, 24.0f, 0.08f, 28.0f);
            scene.addPointLight(glm::vec3(2.8f, 2.2f, 2.65f), glm::vec3(1.0f, 0.12f, 0.58f), 15000.0f, 0.16f, 16.0f);
            scene.addPointLight(glm::vec3(-1.4f, 2.2f, -2.65f), glm::vec3(0.05f, 0.88f, 1.0f), 15000.0f, 0.16f, 16.0f);
            scene.addPointLight(glm::vec3(-9.15f, 0.42f, 0.0f), glm::vec3(1.0f, 0.56f, 0.06f), 16000.0f, 0.15f, 15.0f);
            scene.addPointLight(glm::vec3(-4.2f, 5.35f, 0.0f), glm::vec3(0.55f, 0.18f, 1.0f), 13000.0f, 0.20f, 16.0f);
        }
    }

    PhysicsWorld simPhysics;

    if (isGameplayDemo) {
        // Settle capsule cleanly onto static BVH floor/terrain (especially Jungle Ruins uneven mossy ground) before frame 0
        CharacterInput settleInp{};
        for (u32 s = 0; s < 24; ++s) {
            charCtrl.step(scene, simPhysics, camera, settleInp, 1.0f / 30.0f);
            if (charCtrl.isRagdollRunning()) {
                charCtrl.postPhysicsUpdate(scene, simPhysics, camera, 1.0f / 30.0f);
            }
        }
        scene.stepAnimations(0.0f);
        if (camMotionMode == "gameplay-night") {
            scene.clearDynamicLights();
            scene.addPointLight(glm::vec3(-8.8f, 1.40f, 0.0f), glm::vec3(1.0f, 0.36f, 0.07f), 17000.0f, 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(-1.8f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.09f), 15000.0f, 0.12f, 13.0f);
            glm::vec3 aimFwd = glm::normalize(camera.orbitTarget - camera.position);
            glm::vec3 aimRight = glm::normalize(glm::cross(aimFwd, glm::vec3(0.0f, 1.0f, 0.0f)));
            runSettings.useFlashlightOriginOverride = !charCtrl.firstPerson;
            runSettings.flashlightOriginOverride = charCtrl.position + glm::vec3(0.0f, 1.32f, 0.0f) + aimFwd * 0.48f + aimRight * 0.24f;
        }
    }

    // Fast multi-spot RT + Reference artifact audit tour (--cam-motion audit:<manifest.txt>)
    // Loads the scene ONCE, captures N shots (static / moving / cut-to-black) + matched unbiased reference ground truth!
    if (camMotionMode.rfind("audit:", 0) == 0) {
        std::string manifestPath = camMotionMode.substr(6);
        std::ifstream mf(manifestPath);
        if (!mf.is_open()) {
            AETHER_ERROR("Audit", "Failed to open audit manifest: %s", manifestPath.c_str());
            frameWriter.close();
            if (csvFile) std::fclose(csvFile);
            vmaDestroyBuffer(m_ctx.allocator(), readbackBuf, readbackAlloc);
            return false;
        }
        struct AuditShot {
            std::string tag;
            glm::vec3 pos, tgt, moveDelta;
            f32 focal = 28.0f;
            u32 warmup = 16, rec = 16, refSpp = 16;
            int resetCache = 1;
            int flashlight = 0;
            f32 envRotDeg = 0.0f;
            glm::vec3 sunDir{0.0f, 1.0f, 0.0f};
            bool hasEnvRot = false;
            bool hasSunDir = false;
        };
        std::vector<AuditShot> shots;
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            char tagBuf[128]{};
            AuditShot s{};
            int n = std::sscanf(line.c_str(), "%127s %f %f %f %f %f %f %f %u %u %u %f %f %f %d %d %f %f %f %f",
                tagBuf, &s.pos.x, &s.pos.y, &s.pos.z, &s.tgt.x, &s.tgt.y, &s.tgt.z,
                &s.focal, &s.warmup, &s.rec, &s.refSpp,
                &s.moveDelta.x, &s.moveDelta.y, &s.moveDelta.z, &s.resetCache, &s.flashlight,
                &s.envRotDeg, &s.sunDir.x, &s.sunDir.y, &s.sunDir.z);
            if (n >= 11) {
                s.tag = tagBuf;
                if (n >= 17) s.hasEnvRot = true;
                if (n >= 20 && glm::length(s.sunDir) > 1e-4f) {
                    s.hasSunDir = true;
                    s.sunDir = glm::normalize(s.sunDir);
                }
                shots.push_back(s);
            }
        }
        auto dumpImage = [&](GpuImage& img, std::FILE* fp) {
            m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                VkImageLayout prev = img.currentLayout;
                transitionImageLayout(cmd, img.image, prev, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {img.width, img.height, 1};
                vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf, 1, &copy);
                transitionImageLayout(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prev,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
            });
            vmaInvalidateAllocation(m_ctx.allocator(), readbackAlloc, 0, byteSize);
            if (isRgba16f) {
                convertRgba16fToRgba8(static_cast<const u16*>(allocInfo.pMappedData), rgba8Scratch.data(), pxCount);
                std::fwrite(rgba8Scratch.data(), 1, rgba8Scratch.size(), fp);
            } else {
                std::fwrite(allocInfo.pMappedData, 1, static_cast<std::size_t>(byteSize), fp);
            }
        };

        // Pass 1: Real-time captures for all shots (zero resolution reallocations)
        u32 simTick = 0;
        for (const auto& s : shots) {
            runSettings = settings;
            runSettings.flashlightEnabled = (s.flashlight != 0);
            if (s.hasEnvRot) scene.environment().envMapRotationDeg = s.envRotDeg;
            if (s.hasSunDir) scene.environment().sunDir = s.sunDir;
            camera.focalLengthMm = s.focal;
            if (s.resetCache != 0) {
                resetCacheAndExposure(camera.computeManualEV100());
                m_dlssNeedsReset = true;
            }
            auto setPose = [&](f32 t01) {
                camera.position = s.pos + s.moveDelta * t01;
                camera.orbitTarget = s.tgt + s.moveDelta * t01;
                glm::vec3 fwd = glm::normalize(camera.orbitTarget - camera.position);
                camera.yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
                camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
                camera.updateBasis(m_width, m_height);
            };
            setPose(0.0f);
            // Update camera basis each warmup frame so prevViewProj == viewProj (zero stale previous-shot MVs during warmup!)
            for (u32 w = 0; w < s.warmup; ++w) {
                setPose(0.0f);
                stepFrame(simTick++, false);
            }
            u32 startWritten = rawFramesWritten;
            for (u32 f = 0; f < s.rec; ++f) {
                f32 t01 = (s.rec > 1u) ? (static_cast<f32>(f) / static_cast<f32>(s.rec - 1u)) : 0.0f;
                setPose(t01);
                f64 ms = stepFrame(simTick++, true);
                if (csvFile) std::fprintf(csvFile, "%u,%.3f,%.1f\n", simTick, ms, ms > 0.01 ? 1000.0 / ms : 0.0);
            }
            AETHER_INFO("Audit", "RT shot %-24s (%u warmup + %u rec frames, written=%u) done",
                s.tag.c_str(), s.warmup, s.rec, rawFramesWritten - startWritten);
        }

        // Pass 2: Unbiased Reference ground truth for every shot with refSpp > 0 (single 1.0x resize)
        bool hasAnyRef = false;
        for (const auto& s : shots) {
            if (s.refSpp > 0u) { hasAnyRef = true; break; }
        }
        std::string refPath = outRawPath + ".ref.raw";
        std::FILE* refFile = hasAnyRef ? std::fopen(refPath.c_str(), "wb") : nullptr;
        if (refFile) {
            bool resizedRef = false;
            for (const auto& s : shots) {
                if (s.refSpp == 0u) continue;
                if (s.hasEnvRot) scene.environment().envMapRotationDeg = s.envRotDeg;
                if (s.hasSunDir) scene.environment().sunDir = s.sunDir;
                if (!resizedRef && std::abs(1.0f - m_activeRenderScale) > 0.01f) {
                    vkDeviceWaitIdle(m_ctx.device());
                    destroyResolutionImages();
                    createResolutionImages(m_width, m_height, 1.0f);
                    resizedRef = true;
                }
                RendererSettings refSet = settings;
                refSet.applyUnbiasedReferencePreset();
                refSet.offlineReference = true;
                refSet.flashlightEnabled = (s.flashlight != 0);
                refSet.spp = std::min(4u, s.refSpp);
                refSet.renderScale = 1.0f;
                u32 passes = std::max(1u, (s.refSpp + refSet.spp - 1u) / refSet.spp);
                m_dlssActiveThisFrame = false;
                m_dlssFGActiveThisFrame = false;
                m_dlssFGHasValidInterp = false;

                camera.focalLengthMm = s.focal;
                camera.position = s.pos + s.moveDelta;
                camera.orbitTarget = s.tgt + s.moveDelta;
                glm::vec3 fwd = glm::normalize(camera.orbitTarget - camera.position);
                camera.yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
                camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
                camera.updateBasis(m_width, m_height);
                resetCacheAndExposure(camera.computeManualEV100());

                for (u32 p = 0; p < passes; ++p) {
                    m_accumFrameCount = p + 1;
                    AETHER_CHECK_VK(vkResetFences(m_ctx.device(), 1, &m_inFlightFence));
                    AETHER_CHECK_VK(vkResetCommandBuffer(m_cmd, 0));
                    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    AETHER_CHECK_VK(vkBeginCommandBuffer(m_cmd, &bi));
                    updateSceneBuffers(scene, camera, refSet, 1.8f, 0.016f);
                    updateSet0Bindings();
                    recordComputeGraph(m_cmd, camera, refSet);
                    AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));
                    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
                    si.commandBufferCount = 1;
                    si.pCommandBuffers = &m_cmd;
                    AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));
                    AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), 1, &m_inFlightFence, VK_TRUE, UINT64_MAX));
                    ++m_frameIndex;
                }
                dumpImage(m_outputLDR, refFile);
                AETHER_INFO("Audit", "REF shot %-23s (%u spp) done", s.tag.c_str(), s.refSpp);
            }
            std::fclose(refFile);
        }

        frameWriter.close();
        if (csvFile) std::fclose(csvFile);
        vmaDestroyBuffer(m_ctx.allocator(), readbackBuf, readbackAlloc);
        return true;
    }

    // Warm up 16 real-time frames at stationary hero pose so NRC & temporal reservoirs initialize cleanly
    if (isCinemaMode) {
        glm::vec3 cFwd = glm::normalize(camera.orbitTarget - camera.position);
        camera.yawDeg = glm::degrees(std::atan2(cFwd.z, cFwd.x));
        camera.pitchDeg = glm::degrees(std::asin(std::clamp(cFwd.y, -0.99f, 0.99f)));
        if (camMotionMode == "cinema-neon-low" || camMotionMode == "fog-cyberpunk-storm" || camMotionMode == "nextgen-cyber-rain") {
            scene.clearDynamicLights();
            glm::vec3 cyanPos(2.2f, 5.4f, -3.4f);
            glm::vec3 cyanDir = glm::normalize(glm::vec3(-2.8f, 0.6f, 2.2f) - cyanPos);
            scene.aimSpotlightFixture(neonSpotA, cyanDir);
            scene.addSpotLight(cyanPos + cyanDir * 0.10f, cyanDir, glm::vec3(0.06f, 0.92f, 1.0f), 155000.0f * 0.88f, 10.0f, 20.0f, 0.08f, 28.0f);
            glm::vec3 magPos(-1.6f, 5.4f, 3.4f);
            glm::vec3 magDir = glm::normalize(glm::vec3(4.2f, 0.6f, -2.2f) - magPos);
            scene.aimSpotlightFixture(neonSpotB, magDir);
            scene.addSpotLight(magPos + magDir * 0.10f, magDir, glm::vec3(1.0f, 0.10f, 0.68f), 155000.0f, 10.0f, 20.0f, 0.08f, 28.0f);
            scene.addPointLight(glm::vec3(2.8f, 2.2f, 2.65f), glm::vec3(1.0f, 0.12f, 0.58f), 15000.0f * 0.88f, 0.16f, 16.0f);
            scene.addPointLight(glm::vec3(-1.4f, 2.2f, -2.65f), glm::vec3(0.05f, 0.88f, 1.0f), 15000.0f, 0.16f, 16.0f);
            scene.addPointLight(glm::vec3(-9.15f, 0.42f, 0.0f), glm::vec3(1.0f, 0.56f, 0.06f), 16000.0f * 0.90f, 0.15f, 15.0f);
            scene.addPointLight(glm::vec3(-4.2f, 5.35f, 0.0f), glm::vec3(0.55f, 0.18f, 1.0f), 13000.0f, 0.20f, 16.0f);
        } else if (camMotionMode == "fog-brazier-crane" || camMotionMode == "nextgen-fire-embers" || camMotionMode == "photo-brazier-closeup") {
            scene.clearDynamicLights();
            scene.addPointLight(glm::vec3(3.4f, 1.48f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.05f), 20000.0f, 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.48f, 2.35f), glm::vec3(1.0f, 0.40f, 0.07f), 20000.0f, 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(3.4f, 1.48f, -2.35f), glm::vec3(1.0f, 0.38f, 0.06f), 20000.0f, 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.48f, -2.35f),glm::vec3(1.0f, 0.34f, 0.04f), 20000.0f, 0.12f, 15.0f);
        } else if (camMotionMode == "photo-sponza-rain-arch") {
            scene.clearDynamicLights();
            // Warm architectural 2800K colonnade uplights vs cool moonlit cyan rain reflections (Roger Deakins contrast!)
            scene.addPointLight(glm::vec3(-1.2f, 2.6f, -3.4f), glm::vec3(1.0f, 0.56f, 0.18f), 26000.0f, 0.18f, 18.0f);
            scene.addPointLight(glm::vec3(-6.2f, 2.4f, -3.2f), glm::vec3(1.0f, 0.48f, 0.14f), 24000.0f, 0.18f, 18.0f);
            scene.addPointLight(glm::vec3(-8.8f, 1.8f,  0.0f), glm::vec3(1.0f, 0.62f, 0.24f), 22000.0f, 0.20f, 18.0f);
            scene.addPointLight(glm::vec3( 2.8f, 3.6f,  3.2f), glm::vec3(0.32f, 0.62f, 1.0f), 16000.0f, 0.22f, 18.0f);
        } else if (camMotionMode == "photo-firearms-barrel") {
            scene.clearDynamicLights();
            scene.addSpotLight(glm::vec3(-1.6f, 2.1f, 0.8f), glm::normalize(glm::vec3(-0.3f, 0.95f, 0.0f) - glm::vec3(-1.6f, 2.1f, 0.8f)),
                               glm::vec3(1.0f, 0.88f, 0.72f), 22000.0f, 14.0f, 32.0f, 0.06f, 10.0f);
        } else if (camMotionMode == "fog-prism-lights") {
            scene.clearDynamicLights();
            auto addW = [&](glm::vec3 origin, glm::vec3 baseTgt, f32 phase, glm::vec3 col, f32 inten) {
                glm::vec3 tgt = baseTgt + glm::vec3(2.6f * std::sin(phase), 0.35f * std::cos(phase), 1.4f * std::cos(phase));
                scene.addSpotLight(origin, glm::normalize(tgt - origin), col, inten, 9.5f, 20.0f, 0.08f, 28.0f);
            };
            addW(glm::vec3(-1.2f, 6.6f, -2.25f), glm::vec3(-3.0f, 0.2f,  1.8f), 0.0f, glm::vec3(0.06f, 1.0f, 0.54f), 210000.0f);
            addW(glm::vec3(-4.2f, 6.6f,  2.25f), glm::vec3(-0.8f, 0.2f, -1.8f), 1.5f, glm::vec3(0.14f, 0.56f, 1.0f), 210000.0f);
            addW(glm::vec3(-5.8f, 6.6f, -2.25f), glm::vec3(-2.4f, 0.4f,  1.8f), 3.1f, glm::vec3(1.0f, 0.68f, 0.08f), 205000.0f);
            addW(glm::vec3( 0.8f, 6.6f,  2.25f), glm::vec3(-4.8f, 0.4f, -1.6f), 4.7f, glm::vec3(1.0f, 0.12f, 0.42f), 205000.0f);
            scene.addPointLight(glm::vec3(-8.8f, 1.45f, 0.0f), glm::vec3(0.55f, 0.24f, 1.0f), 9500.0f, 0.18f, 16.0f);
        } else if (camMotionMode == "fog-cars-noir" || camMotionMode == "nextgen-cars-bokeh") {
            scene.clearDynamicLights();
            glm::vec3 s1(-6.8f, 5.2f, -5.6f), s2(1.8f, 5.4f, -7.2f), s3(6.8f, 5.2f, -5.6f);
            scene.addSpotLight(s1, glm::normalize(glm::vec3(-5.6f, 0.5f, -1.2f) - s1), glm::vec3(0.28f, 0.78f, 1.0f), 1800000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
            scene.addSpotLight(s2, glm::normalize(glm::vec3( 0.0f, 0.4f, -2.6f) - s2), glm::vec3(1.0f, 0.76f, 0.36f), 1800000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
            scene.addSpotLight(s3, glm::normalize(glm::vec3( 5.4f, 0.4f, -1.2f) - s3), glm::vec3(1.0f, 0.26f, 0.22f), 1800000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
        }
    }
    camera.updateBasis(m_width, m_height);
    for (u32 w = 0; w < 16; ++w) {
        stepFrame(w, false);
    }

    const glm::vec3 toTgt0 = baseTarget - basePos;
    const glm::vec3 fwd0 = glm::normalize(glm::vec3(toTgt0.x, 0.0f, toTgt0.z) + glm::vec3(1e-5f, 0.0f, 0.0f));
    const glm::vec3 right0 = glm::normalize(glm::cross(fwd0, glm::vec3(0.0f, 1.0f, 0.0f)));
    const f32 baseYawRad0 = std::atan2(fwd0.z, fwd0.x);

    auto smooth01 = [](f32 x) -> f32 {
        x = std::clamp(x, 0.0f, 1.0f);
        return x * x * (3.0f - 2.0f * x);
    };

    SandboxParkourState sbState{};

    f64 sumGpuMs = 0.0;
    for (u32 f = 0; f < frames; ++f) {
        f32 u = static_cast<f32>(f) / static_cast<f32>(std::max(1u, frames));
        f32 ang = u * 6.2831853f;
        f32 ease = 0.5f - 0.5f * std::cos(ang);
        f32 sway = std::sin(ang);

        bool explicitAngles = false;
        if (camMotionMode == "orbit") {
            glm::vec3 off = basePos - baseTarget;
            f32 rx = std::max(1.5f, std::hypot(off.x, off.z));
            f32 rz = (rx > 3.5f) ? std::min(rx, 2.2f) : rx;
            f32 ang0 = std::atan2(off.z / std::max(0.1f, rz), off.x / std::max(0.1f, rx));
            f32 a = ang0 + ang;
            camera.position = glm::vec3(
                baseTarget.x + rx * std::cos(a),
                basePos.y + 0.70f * std::sin(2.0f * ang),
                baseTarget.z + rz * std::sin(a)
            );
            camera.orbitTarget = baseTarget + glm::vec3(0.0f, 0.35f * sway, 0.0f);
        } else if (camMotionMode == "sun-sweep") {
            // Dynamic real-time time-of-day sweep: azimuth -65 -> +105 deg, elevation 34 -> 72 -> 34 deg
            // Keeps golden sunbeams visibly sweeping across Sponza's walls, curtains, ivy & stone tiles all 6 seconds
            f32 azDeg = -65.0f + 170.0f * u;
            f32 elevWave = std::sin(u * 3.14159265f);
            f32 elDeg = 34.0f + 38.0f * elevWave;
            f32 azR = glm::radians(azDeg);
            f32 elR = glm::radians(elDeg);
            scene.environment().sunDir = glm::normalize(glm::vec3(
                std::cos(elR) * std::cos(azR),
                std::sin(elR),
                std::cos(elR) * std::sin(azR)
            ));
            // Physical warm morning/evening -> crisp midday color & intensity (calibrated to Sponza EV100=8.0)
            f32 noonT = std::clamp((elDeg - 34.0f) / 36.0f, 0.0f, 1.0f);
            scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.76f, 0.48f), glm::vec3(1.0f, 0.96f, 0.90f), noonT);
            scene.environment().sunIntensity = glm::mix(42000.0f, 56000.0f, noonT);
            scene.environment().skyExposure = glm::mix(1.85f, 2.55f, noonT);
            // Gentle slow courtyard dolly so shadows + GI sweep dramatically across curtains, arches & floor
            f32 s = smooth01(u);
            camera.position = basePos + glm::vec3(-2.4f * s, 0.35f * std::sin(u * 3.14159265f), 0.75f * std::sin(u * 3.14159265f));
            camera.orbitTarget = baseTarget + glm::vec3(-0.8f * s, 0.55f * std::sin(u * 3.14159265f), -0.35f * std::sin(u * 3.14159265f));
        } else if (camMotionMode == "fast-light" || camMotionMode == "cinema-fast-whip") {
            // Static or diagonal-raking cinematic fast-lighting stress test (properly exposed at EV100=8.0):
            // Phase 1 (0.0-0.38): Rapid 180-deg sun whip & return across courtyard
            // Phase 2 (0.38-0.58): Hard 1-frame step cuts (Twilight -> Opposite Sun -> Pitch Midnight)
            // Phase 3 (0.58-1.00): High-speed dynamic colored point lights + whipping spotlight in dark courtyard
            if (camMotionMode == "cinema-fast-whip") {
                f32 s = smooth01(u);
                camera.position = glm::mix(glm::vec3(6.6f, 2.25f, -1.75f), glm::vec3(3.4f, 1.45f, -0.75f), s);
                camera.orbitTarget = glm::mix(glm::vec3(-4.2f, 2.20f, 0.85f), glm::vec3(-5.0f, 2.05f, 0.25f), s);
                camera.focalLengthMm = glm::mix(30.0f, 36.0f, s);
            } else {
                camera.position = basePos;
                camera.orbitTarget = baseTarget;
            }
            scene.clearDynamicLights();
            runSettings.flashlightEnabled = false;
            if (u < 0.36f) {
                f32 p = u / 0.36f; // full out-and-back whip
                f32 tri = (p < 0.5f) ? (p * 2.0f) : ((1.0f - p) * 2.0f);
                f32 azDeg = -72.0f + 180.0f * tri;
                f32 elDeg = 28.0f + 44.0f * std::sin(tri * 3.14159265f);
                f32 azR = glm::radians(azDeg);
                f32 elR = glm::radians(elDeg);
                scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
                f32 noonT = std::clamp((elDeg - 28.0f) / 40.0f, 0.0f, 1.0f);
                scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.72f, 0.40f), glm::vec3(1.0f, 0.96f, 0.90f), noonT);
                scene.environment().sunIntensity = glm::mix(44000.0f, 56000.0f, noonT);
                scene.environment().skyExposure = glm::mix(1.75f, 2.45f, noonT);
            } else if (u < 0.45f) {
                // Hard 1-frame sun OFF -> deep blue twilight
                scene.environment().sunIntensity = 0.0f;
                scene.environment().skyExposure = 0.025f;
            } else if (u < 0.54f) {
                // Hard 1-frame opposite golden sun ON (properly calibrated!)
                f32 azR = glm::radians(78.0f), elR = glm::radians(36.0f);
                scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
                scene.environment().sunColor = glm::vec3(1.0f, 0.78f, 0.48f);
                scene.environment().sunIntensity = 54000.0f;
                scene.environment().skyExposure = 2.05f;
            } else if (u < 0.62f) {
                // Hard 1-frame cut to midnight
                scene.environment().sunIntensity = 0.0f;
                scene.environment().skyExposure = 0.008f;
            } else {
                // Rapid whipping colored point lights + fast sweeping spotlight in night courtyard
                f32 p = (u - 0.62f) / 0.38f;
                scene.environment().sunIntensity = 0.0f;
                scene.environment().skyExposure = 0.008f;
                f32 w1 = p * 6.2831853f * 2.2f;
                f32 w2 = p * 6.2831853f * 2.8f + 1.4f;
                glm::vec3 pA(-2.0f + 5.8f * std::sin(w1), 2.1f + 1.1f * std::cos(w1 * 1.5f), 1.9f * std::cos(w1));
                glm::vec3 pB(-1.5f - 5.5f * std::cos(w2), 2.3f + 0.9f * std::sin(w2 * 1.3f), -2.0f * std::sin(w2));
                scene.addPointLight(pA, glm::vec3(0.06f, 0.88f, 1.0f), 58000.0f, 0.16f, 18.0f);
                scene.addPointLight(pB, glm::vec3(1.0f, 0.22f, 0.06f), 64000.0f, 0.16f, 18.0f);
                glm::vec3 spOrigin = camera.position + glm::vec3(0.0f, 0.55f, 0.0f);
                f32 swYaw = std::sin(p * 6.2831853f * 2.5f) * 0.62f;
                f32 swPitch = 0.04f + 0.16f * std::cos(p * 6.2831853f * 3.0f);
                glm::vec3 spDir = glm::normalize(glm::vec3(-std::cos(swYaw), swPitch, std::sin(swYaw)));
                scene.addSpotLight(spOrigin, spDir, glm::vec3(1.0f, 0.96f, 0.86f), 185000.0f, 9.0f, 22.0f, 0.04f, 28.0f);
            }
        } else if (camMotionMode == "balcony") {
            // 2nd-floor inner gallery overlook gliding cleanly in open courtyard air (z = -2.25..-2.10, >1.1m clear of column line at z=-3.35!)
            f32 s = smooth01(u);
            f32 walkX = 6.0f - 8.2f * s;
            f32 leanZ = -2.25f + 0.15f * std::sin(u * 3.14159265f);
            f32 bobY  = 0.020f * std::sin(u * 2.0f * 3.14159265f * 6.0f);
            camera.position = glm::vec3(walkX, 6.95f + bobY, leanZ);
            // Sweep look target smoothly across the sunlit opposite arches, curtains, volumetric god-rays, and courtyard floor
            f32 lookX = glm::mix(0.4f, -4.4f, s) + 1.1f * std::sin(u * 6.2831853f);
            f32 lookY = glm::mix(4.2f, 3.1f, std::sin(u * 3.14159265f)) + 0.4f * s;
            f32 lookZ = glm::mix(2.8f, 2.0f, s);
            camera.orbitTarget = glm::vec3(lookX, lookY, lookZ);
        } else if (camMotionMode == "glass-throw") {
            // Real-time interactive physics test: throw 10 dispersive crystal glass & gold balls across Sponza courtyard
            f32 s = smooth01(u);
            camera.position = basePos + glm::vec3(-1.4f * s, 0.08f * std::sin(u * 6.2831853f * 2.0f), 0.45f * std::sin(u * 3.14159265f));
            camera.orbitTarget = baseTarget + glm::vec3(-1.2f * s, -0.35f * smooth01(u * 1.4f), -0.25f * std::sin(u * 3.14159265f));

            // Throw a glass/gold sphere every 14 frames (10 balls total)
            if (f >= 4 && f <= 130 && ((f - 4) % 14 == 0)) {
                u32 idx = (f - 4) / 14;
                glm::vec3 aimFwd = glm::normalize(camera.orbitTarget - camera.position);
                glm::vec3 aimRight = glm::normalize(glm::cross(aimFwd, glm::vec3(0.0f, 1.0f, 0.0f)));
                f32 sideSign = (idx % 2 == 0) ? 1.0f : -1.0f;
                f32 spread = (static_cast<f32>(idx % 5) - 2.0f) * 0.42f;
                glm::vec3 spawnPos = camera.position + aimFwd * 1.15f + aimRight * (0.38f * sideSign) + glm::vec3(0.0f, -0.22f, 0.0f);
                f32 speed = 7.4f + static_cast<f32>(idx % 3) * 1.35f;
                glm::vec3 throwVel = aimFwd * speed + aimRight * spread + glm::vec3(0.0f, 2.5f + static_cast<f32>(idx % 4) * 0.45f, 0.0f);
                f32 radius = 0.24f + static_cast<f32>(idx % 3) * 0.035f;

                u32 matIds[5] = {
                    scene.glassBallMaterialId(),
                    scene.emeraldGlassMaterialId(),
                    scene.sapphireGlassMaterialId(),
                    scene.amberGlassMaterialId(),
                    scene.goldBallMaterialId()
                };
                Entity ball = scene.spawnPhysicsSphere(spawnPos, throwVel, radius, matIds[idx % 5], 2.2f);
                if (scene.registry().has<RigidBody>(ball)) {
                    auto& rb = scene.registry().get<RigidBody>(ball);
                    rb.restitution = 0.68f;
                    rb.friction = 0.35f;
                    rb.angularVelocity = glm::vec3(sideSign * 5.0f, 2.5f, -4.0f);
                }
            }
            simPhysics.step(scene, 1.0f / 30.0f, static_cast<f32>(f) / 30.0f);
        } else if (camMotionMode == "glass-pile" || camMotionMode == "cinema-glass-hero") {
            // Drop 1,000 refractive crystal glass balls simultaneously into Sponza's sunlit central courtyard!
            if (f == 0u) {
                u32 clearMat = scene.glassBallMaterialId();
                u32 tintMats[3] = {
                    scene.emeraldGlassMaterialId(),
                    scene.sapphireGlassMaterialId(),
                    scene.amberGlassMaterialId()
                };
                // 1000 spheres in a dense 10x10x10 jittered lattice pouring straight into the sunlit courtyard aisle
                u32 rng = 20261209u;
                auto nextF = [&]() -> f32 {
                    rng = rng * 1664525u + 1013904223u;
                    return static_cast<f32>((rng >> 8) & 0xFFFFu) / 65535.0f;
                };
                for (u32 i = 0; i < 1000u; ++i) {
                    u32 ix = i % 10u;
                    u32 iz = (i / 10u) % 10u;
                    u32 iy = i / 100u;
                    f32 r = 0.135f + nextF() * 0.035f;
                    f32 x = -2.4f + static_cast<f32>(ix) * 0.42f + (nextF() - 0.5f) * 0.14f;
                    f32 z = -1.65f + static_cast<f32>(iz) * 0.37f + (nextF() - 0.5f) * 0.14f;
                    f32 y = 0.55f + static_cast<f32>(iy) * 0.44f + nextF() * 0.16f;
                    glm::vec3 vel((nextF() - 0.5f) * 1.4f, -1.5f - nextF() * 2.5f, (nextF() - 0.5f) * 1.4f);
                    // 60% pure clear dispersive crystal glass + 40% jewel emerald/sapphire/amber glass for rich color contrast!
                    u32 matId = ((i % 5u) < 2u) ? tintMats[(i * 7u) % 3u] : clearMat;
                    Entity ball = scene.spawnPhysicsSphere(glm::vec3(x, y, z), vel, r, matId, 1.8f);
                    if (scene.registry().has<RigidBody>(ball)) {
                        auto& rb = scene.registry().get<RigidBody>(ball);
                        rb.restitution = 0.42f;
                        rb.friction = 0.45f;
                        rb.linearDamping = 0.35f;
                        rb.angularDamping = 0.45f;
                    }
                }
                AETHER_INFO("GlassPile", "Spawned 1,000 refractive glass spheres simultaneously in Sponza courtyard!");
            }
            // Smooth cinematic low-angle hero orbit around the cascading & settling 1,000-ball crystal pile
            f32 s = smooth01(u);
            glm::vec3 pileCenter(-0.5f, 0.72f, 0.0f);
            if (camMotionMode == "cinema-glass-hero") {
                f32 orbAng = -0.32f + 1.05f * s;
                f32 dist = glm::mix(6.2f, 3.35f, s);
                camera.position = pileCenter + glm::vec3(std::cos(orbAng) * dist, glm::mix(1.35f, 0.42f, s), std::sin(orbAng) * dist * 0.58f);
                camera.orbitTarget = pileCenter + glm::vec3(-0.35f * s, glm::mix(0.45f, -0.25f, s), 0.0f);
                camera.focalLengthMm = glm::mix(34.0f, 44.0f, s);
                f32 azR = glm::radians(25.0f + 45.0f * s), elR = glm::radians(56.0f - 14.0f * s);
                scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            } else {
                f32 orbAng = -0.35f + 0.85f * s;
                f32 dist = glm::mix(7.6f, 4.4f, s);
                camera.position = pileCenter + glm::vec3(std::cos(orbAng) * dist, glm::mix(2.6f, 1.35f, s), std::sin(orbAng) * dist * 0.65f);
                camera.orbitTarget = pileCenter + glm::vec3(0.0f, glm::mix(0.75f, 0.12f, s), 0.0f);
            }
            simPhysics.step(scene, 1.0f / 60.0f, static_cast<f32>(f) / 60.0f);
        } else if (camMotionMode == "flashlight") {
            // Player walking through moonlit Sponza sweeping a live tactical spotlight flashlight across curtains & columns,
            // accompanied by 3 moving dynamic fire/arcane point lights casting live soft shadows & multi-bounce colored GI
            f32 s = smooth01(u);
            f32 fwdDist = 6.6f * s;
            f32 strafe  = 0.95f * std::sin(u * 3.14159265f * 2.0f);
            f32 bobY    = 0.036f * std::sin(u * 2.0f * 3.14159265f * 8.0f);
            camera.position = basePos + fwd0 * fwdDist + right0 * strafe + glm::vec3(0.0f, bobY, 0.0f);

            // Sweep flashlight aim smoothly across left curtains -> sunlit ivy arch -> right blue/red curtains
            f32 sweepYaw = -32.0f * std::sin(u * 6.2831853f) + 12.0f * std::sin(u * 12.56637f);
            f32 sweepPitch = 4.0f + 10.0f * std::sin(u * 3.14159265f * 2.0f);
            camera.yawDeg = glm::degrees(baseYawRad0) + sweepYaw;
            camera.pitchDeg = std::clamp(sweepPitch, -60.0f, 60.0f);
            f32 yr = glm::radians(camera.yawDeg);
            f32 pr = glm::radians(camera.pitchDeg);
            glm::vec3 lookDir(std::cos(pr) * std::cos(yr), std::sin(pr), std::cos(pr) * std::sin(yr));
            camera.orbitTarget = camera.position + lookDir * 5.0f;
            explicitAngles = true;

            scene.clearDynamicLights();
            f32 t = static_cast<f32>(f) / 30.0f;
            f32 flicker1 = 1.0f + 0.10f * std::sin(t * 17.3f) + 0.06f * std::cos(t * 29.1f);
            f32 flicker2 = 1.0f + 0.09f * std::cos(t * 19.7f) + 0.05f * std::sin(t * 31.4f);
            // Moving warm fire torch gliding along left colonnade (casts warm amber GI & shadows through red/blue drapes)
            glm::vec3 lPosA(4.5f - 9.5f * s, 2.35f + 0.35f * std::sin(t * 2.8f), 2.15f + 0.45f * std::cos(t * 2.1f));
            scene.moveLanternFixture(flashLanternA, lPosA);
            scene.addPointLight(lPosA, glm::vec3(1.0f, 0.48f, 0.14f), 24000.0f * flicker1, 0.14f, 20.0f);
            // Moving warm golden brazier/orb orbiting right colonnade & curtains
            glm::vec3 lPosB(-4.0f + 8.5f * s, 2.55f + 0.40f * std::cos(t * 2.5f), -2.05f + 0.45f * std::sin(t * 1.9f));
            scene.moveLanternFixture(flashLanternB, lPosB);
            scene.addPointLight(lPosB, glm::vec3(1.0f, 0.62f, 0.22f), 22000.0f * flicker2, 0.14f, 20.0f);
            // Cool cyan arcane lantern floating high near the center arches & ivy
            glm::vec3 lPosC(-1.2f + 2.8f * std::sin(t * 1.4f), 4.65f + 0.55f * std::sin(t * 2.2f), 0.2f + 1.1f * std::cos(t * 1.7f));
            scene.moveLanternFixture(flashLanternC, lPosC);
            scene.addPointLight(lPosC, glm::vec3(0.28f, 0.78f, 1.0f), 19000.0f, 0.18f, 24.0f);
        } else if (camMotionMode == "neon" || camMotionMode == "cinema-neon-low" || camMotionMode == "fog-cyberpunk-storm" || camMotionMode == "nextgen-cyber-rain") {
            // Cyberpunk Neon Sponza: dramatic courtyard dolly through crossing cyan/magenta volumetric spotlight shafts + physical housings
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            if (camMotionMode == "nextgen-cyber-rain") {
                // Ultra-low puddle-skimming midnight rain dolly showing crisp neon puddle reflections, ripples & electric sparks!
                camera.position = glm::vec3(
                    glm::mix(7.4f, 0.2f, s),
                    glm::mix(0.50f, 0.92f, s) + 0.08f * std::sin(u * 3.14159265f),
                    glm::mix(-1.35f, 1.05f, s) + 0.25f * std::sin(u * 6.2831853f));
                camera.orbitTarget = glm::vec3(
                    glm::mix(-3.6f, -7.2f, s),
                    glm::mix(1.45f, 1.35f, s) + 0.25f * std::sin(u * 3.14159265f),
                    glm::mix(0.35f, -0.20f, s));
                camera.focalLengthMm = glm::mix(34.0f, 42.0f, s);
                camera.focusDistance = glm::mix(5.8f, 4.2f, s);
            } else if (camMotionMode == "cinema-neon-low" || camMotionMode == "fog-cyberpunk-storm") {
                // Ultra-low heroic floor-skim sweeping diagonally across specular tiles & soaring neon spotlights!
                camera.position = glm::vec3(
                    glm::mix(7.6f, -0.8f, s),
                    glm::mix(0.60f, 1.55f, s) + 0.12f * std::sin(u * 3.14159265f),
                    glm::mix(-1.50f, 1.35f, s) + 0.35f * std::sin(u * 6.2831853f));
                camera.orbitTarget = glm::vec3(
                    glm::mix(-3.5f, -7.5f, s),
                    glm::mix(2.35f, 1.85f, s) + 0.45f * std::sin(u * 3.14159265f),
                    glm::mix(0.35f, -0.25f, s));
                camera.focalLengthMm = glm::mix(30.0f, 38.0f, s);
            } else {
                camera.position = basePos + glm::vec3(-5.2f * s, 0.25f * std::sin(u * 3.14159265f), 0.75f * std::sin(u * 6.2831853f));
                camera.orbitTarget = baseTarget + glm::vec3(-1.2f * s, 0.45f * std::sin(u * 3.14159265f), -0.65f * std::sin(u * 6.2831853f));
            }

            scene.clearDynamicLights();
            f32 pulseA = 0.88f + 0.12f * std::sin(t * 4.2f);
            f32 pulseB = 0.88f + 0.12f * std::cos(t * 3.7f);
            // 1. Overhead sweeping Electric Cyan stage spotlight (physical canister aims live with beam!)
            glm::vec3 cyanPos(2.2f, 5.4f, -3.4f);
            glm::vec3 cyanTgt(-2.8f + 2.4f * std::sin(t * 1.1f), 0.6f, 2.2f);
            glm::vec3 cyanDir = glm::normalize(cyanTgt - cyanPos);
            scene.aimSpotlightFixture(neonSpotA, cyanDir);
            scene.addSpotLight(cyanPos + cyanDir * 0.10f, cyanDir,
                               glm::vec3(0.06f, 0.92f, 1.0f), 155000.0f * pulseA, 10.0f, 20.0f, 0.08f, 28.0f);
            // 2. Crossing Hot Magenta stage spotlight from opposite upper arch
            glm::vec3 magPos(-1.6f, 5.4f, 3.4f);
            glm::vec3 magTgt(2.0f + 2.2f * std::cos(t * 1.3f), 0.6f, -2.2f);
            glm::vec3 magDir = glm::normalize(magTgt - magPos);
            scene.aimSpotlightFixture(neonSpotB, magDir);
            scene.addSpotLight(magPos + magDir * 0.10f, magDir,
                               glm::vec3(1.0f, 0.10f, 0.68f), 155000.0f * pulseB, 10.0f, 20.0f, 0.08f, 28.0f);
            // 3. Hot Pink vertical neon light bar in left colonnade
            scene.addPointLight(glm::vec3(2.8f, 2.2f, 2.65f), glm::vec3(1.0f, 0.12f, 0.58f), 15000.0f * pulseA, 0.16f, 16.0f);
            // 4. Electric Cyan vertical neon light bar in right colonnade
            scene.addPointLight(glm::vec3(-1.4f, 2.2f, -2.65f), glm::vec3(0.05f, 0.88f, 1.0f), 15000.0f * pulseB, 0.16f, 16.0f);
            // 5. Molten Gold/Amber architectural floor uplight trough right at the base of the far lion-head relief
            scene.addPointLight(glm::vec3(-9.15f, 0.42f, 0.0f), glm::vec3(1.0f, 0.56f, 0.06f), 16000.0f * (0.90f + 0.10f * std::sin(t * 6.5f)), 0.15f, 15.0f);
            // 6. Ultraviolet horizontal neon bar mounted on upper balcony lintel behind ivy
            scene.addPointLight(glm::vec3(-4.2f, 5.35f, 0.0f), glm::vec3(0.55f, 0.18f, 1.0f), 13000.0f, 0.20f, 16.0f);
        } else if (isSkinnedWalk) {
            // Skinned / bone-attached character striding across Sponza or Jungle Ruins with live 4-bone LBS + hardware BLAS refit
            f32 t = static_cast<f32>(f) / 30.0f;
            f32 s = smooth01(u);
            f32 walkSpeed = (camMotionMode == "character-jungle") ? 1.15f : 1.32f;
            glm::vec3 charPos = (isExternalChar ? extCharStartPos : glm::vec3(4.2f, 0.0f, 0.0f)) + extCharWalkDir * (walkSpeed * t);
            if (camMotionMode == "character-jungle") {
                // Smoothly follow Intel Jungle Ruins clearing terrain elevation (-3.35 m -> -2.92 m walking SE out from pyramid)
                charPos.y = glm::mix(-3.35f, -2.92f, u);
            }
            if (!isExternalChar) {
                auto updateSentinelTf = [&](Entity ent) {
                    if (ent == INVALID_ENTITY || !scene.registry().has<Transform>(ent)) return;
                    auto& tf = scene.registry().get<Transform>(ent);
                    if (scene.registry().has<PrevTransform>(ent)) {
                        scene.registry().get<PrevTransform>(ent).matrix = tf.matrix();
                    }
                    tf.position = charPos;
                };
                updateSentinelTf(sentinel.armorEntity);
                updateSentinelTf(sentinel.visorEntity);
            } else {
                glm::mat4 charRoot = glm::translate(glm::mat4(1.0f), charPos) * extCharRotScale;
                scene.setCharacterRootTransform(0u, charRoot, true);
            }
            scene.stepAnimations(1.0f / 30.0f);

            if (camMotionMode == "character-orbit") {
                // Full 360-deg azimuth orbit starting at crisp face/eye close-up -> side profile -> rear -> full-body hero
                f32 startAng = std::atan2(0.65f, -1.45f);
                f32 orbitAng = startAng + u * 6.2831853f;
                f32 radius   = glm::mix(1.59f, 2.75f, std::sin(u * 3.14159265f));
                f32 camH     = glm::mix(1.54f, 1.32f, std::sin(u * 3.14159265f)) + 0.16f * std::sin(u * 6.2831853f);
                f32 tgtH     = glm::mix(1.48f, 1.08f, std::sin(u * 3.14159265f));
                camera.position    = charPos + glm::vec3(std::cos(orbitAng) * radius, camH, std::sin(orbitAng) * radius);
                camera.orbitTarget = charPos + glm::vec3(0.0f, tgtH, 0.0f);
                f32 azR = glm::radians(42.0f + 68.0f * s), elR = glm::radians(66.0f + 5.0f * std::sin(u * 3.14159265f));
                scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            } else if (camMotionMode == "character-sunset") {
                // Low side-rear -> dramatic front close-up gliding along Sponza's golden-hour colonnade & fire braziers
                f32 camX = glm::mix(1.95f, -1.85f, s);
                f32 camZ = glm::mix(-2.05f, -1.35f, s) - 0.55f * std::sin(u * 3.14159265f);
                f32 camY = glm::mix(1.12f, 1.48f, s);
                f32 tgtY = glm::mix(1.15f, 1.36f, s);
                camera.position    = charPos + glm::vec3(camX, camY, camZ);
                camera.orbitTarget = charPos + glm::vec3(0.0f, tgtY, 0.0f);
                f32 azR = glm::radians(-20.0f + 34.0f * s), elR = glm::radians(22.0f - 4.0f * s);
                scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
                scene.clearDynamicLights();
                auto fFlick = [&](f32 phase) {
                    return 1.0f + 0.14f * std::sin(t * 16.5f + phase) + 0.08f * std::cos(t * 27.3f + phase * 1.7f);
                };
                scene.addPointLight(glm::vec3(3.4f, 1.40f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.06f), 16000.0f * fFlick(0.0f), 0.12f, 13.0f);
                scene.addPointLight(glm::vec3(-2.6f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.08f), 16000.0f * fFlick(1.9f), 0.12f, 13.0f);
                scene.addPointLight(glm::vec3(3.4f, 1.40f, -2.35f), glm::vec3(1.0f, 0.38f, 0.07f), 14000.0f * fFlick(3.4f), 0.12f, 13.0f);
                scene.addPointLight(glm::vec3(-2.6f, 1.40f, -2.35f),glm::vec3(1.0f, 0.34f, 0.05f), 14000.0f * fFlick(5.1f), 0.12f, 13.0f);
            } else if (camMotionMode == "character-sweep") {
                // High crane -> eye-level front/side tracking while sun sweeps 170 deg in azimuth (-75 -> +95 deg) across sunlit courtyard
                f32 camX = glm::mix(-2.15f, -1.75f, s) - 0.50f * std::sin(u * 3.14159265f);
                f32 camY = glm::mix(2.75f, 1.36f, s);
                f32 camZ = glm::mix(2.45f, -1.25f, s);
                camera.position    = charPos + glm::vec3(camX, camY, camZ);
                camera.orbitTarget = charPos + glm::vec3(0.0f, glm::mix(1.05f, 1.28f, s), 0.0f);
                f32 azDeg = -75.0f + 170.0f * u;
                f32 elDeg = 60.0f + 14.0f * std::sin(u * 3.14159265f);
                f32 azR = glm::radians(azDeg), elR = glm::radians(elDeg);
                scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
                f32 noonT = std::clamp((elDeg - 60.0f) / 14.0f, 0.0f, 1.0f);
                scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.84f, 0.62f), glm::vec3(1.0f, 0.96f, 0.90f), noonT);
                scene.environment().sunIntensity = glm::mix(48000.0f, 58000.0f, noonT);
            } else if (camMotionMode == "character-jungle") {
                // Heroic Jungle Ruins tracking shot: character walks SE out from the Mayan pyramid while camera glides SE-front -> E-side -> S-front
                // keeping the towering sunlit mossy Mayan pyramid & tropical jungle canopy framed behind her the entire shot!
                f32 offX = glm::mix(1.85f, 2.95f, s) + 0.45f * std::sin(u * 3.14159265f);
                f32 offZ = glm::mix(1.45f, 0.55f, s) + 1.65f * std::sin(u * 3.14159265f);
                f32 camH = glm::mix(1.56f, 1.95f, s);
                f32 tgtH = glm::mix(1.48f, 1.75f, s);
                camera.position    = charPos + glm::vec3(offX, camH, offZ);
                camera.orbitTarget = charPos + glm::vec3(-0.35f - 1.2f * s, tgtH, -0.45f - 1.4f * s);
            } else {
                // Smooth cinematic 3/4 hero tracking dolly that glides from right-front to left-front of the striding character
                f32 camSideZ = glm::mix(2.25f, -1.85f, s);
                f32 camLeadX = -2.65f - 0.35f * std::sin(u * 3.14159265f);
                f32 camY     = 1.48f + 0.14f * std::sin(u * 3.14159265f);
                camera.position = charPos + glm::vec3(camLeadX, camY, camSideZ);
                camera.orbitTarget = charPos + glm::vec3(0.05f, 1.04f, 0.0f);
            }

            if (camMotionMode == "skinned-neon" || camMotionMode == "character-neon") {
                scene.clearDynamicLights();
                f32 pulseA = 0.88f + 0.12f * std::sin(t * 4.2f);
                f32 pulseB = 0.88f + 0.12f * std::cos(t * 3.7f);
                glm::vec3 cyanPos(2.2f, 5.4f, -3.4f);
                glm::vec3 cyanDir = glm::normalize((charPos + glm::vec3(0.0f, 1.1f, 0.0f)) - cyanPos);
                scene.aimSpotlightFixture(neonSpotA, cyanDir);
                scene.addSpotLight(cyanPos + cyanDir * 0.10f, cyanDir,
                                   glm::vec3(0.06f, 0.92f, 1.0f), 165000.0f * pulseA, 12.0f, 24.0f, 0.08f, 28.0f);
                glm::vec3 magPos(-1.6f, 5.4f, 3.4f);
                glm::vec3 magDir = glm::normalize((charPos + glm::vec3(-0.3f, 1.0f, 0.0f)) - magPos);
                scene.aimSpotlightFixture(neonSpotB, magDir);
                scene.addSpotLight(magPos + magDir * 0.10f, magDir,
                                   glm::vec3(1.0f, 0.10f, 0.68f), 165000.0f * pulseB, 12.0f, 24.0f, 0.08f, 28.0f);
                scene.addPointLight(glm::vec3(2.8f, 2.2f, 2.65f), glm::vec3(1.0f, 0.12f, 0.58f), 15000.0f * pulseA, 0.16f, 16.0f);
                scene.addPointLight(glm::vec3(-1.4f, 2.2f, -2.65f), glm::vec3(0.05f, 0.88f, 1.0f), 15000.0f * pulseB, 0.16f, 16.0f);
                scene.addPointLight(glm::vec3(-9.15f, 0.42f, 0.0f), glm::vec3(1.0f, 0.56f, 0.06f), 16000.0f, 0.15f, 15.0f);
                scene.addPointLight(glm::vec3(-4.2f, 5.35f, 0.0f), glm::vec3(0.55f, 0.18f, 1.0f), 13000.0f, 0.20f, 16.0f);
            }
        } else if (camMotionMode == "sunset-fire") {
            // Golden-hour low sunset shafts + 4 grounded wrought-iron courtyard fire braziers
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            f32 azR = glm::radians(-24.0f + 22.0f * s);
            f32 elR = glm::radians(16.0f + 6.0f * std::sin(u * 3.14159265f));
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            camera.position = basePos + glm::vec3(-4.2f * s, 0.20f * std::sin(u * 3.14159265f), -0.55f * std::sin(u * 3.14159265f));
            camera.orbitTarget = baseTarget + glm::vec3(-1.2f * s, 0.35f * std::sin(u * 3.14159265f), 0.35f * std::sin(u * 3.14159265f));

            scene.clearDynamicLights();
            auto fFlick = [&](f32 phase) {
                return 1.0f + 0.14f * std::sin(t * 16.5f + phase) + 0.08f * std::cos(t * 27.3f + phase * 1.7f);
            };
            // Analytic firelight origins sit cleanly 0.26 m above the glowing coal bed (y = 1.40 m) inside each iron brazier
            scene.addPointLight(glm::vec3(3.4f, 1.40f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.06f), 13500.0f * fFlick(0.0f), 0.12f, 13.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.08f), 13500.0f * fFlick(1.9f), 0.12f, 13.0f);
            scene.addPointLight(glm::vec3(3.4f, 1.40f, -2.35f), glm::vec3(1.0f, 0.38f, 0.07f), 13500.0f * fFlick(3.4f), 0.12f, 13.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.40f, -2.35f),glm::vec3(1.0f, 0.34f, 0.05f), 13500.0f * fFlick(5.1f), 0.12f, 13.0f);
        } else if (isNightFlash) {
            // Pitch-dark midnight horror/survival walk sweeping flashlight across dark curtains, pillars, vines & lion relief
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            f32 fwdDist = 6.2f * s;
            f32 strafe  = 0.85f * std::sin(u * 3.14159265f * 2.0f);
            f32 bobY    = 0.032f * std::sin(u * 2.0f * 3.14159265f * 7.5f);
            camera.position = basePos + fwd0 * fwdDist + right0 * strafe + glm::vec3(0.0f, bobY, 0.0f);

            // Deliberate investigative flashlight sweep: left crimson/blue curtain -> floor -> vines/arches -> right curtains -> far lion relief
            f32 sweepYaw = -34.0f * std::sin(u * 6.2831853f) + 8.0f * std::sin(u * 12.56637f);
            f32 sweepPitch = 2.0f + 13.0f * std::sin(u * 3.14159265f * 2.0f - 0.5f);
            camera.yawDeg = glm::degrees(baseYawRad0) + sweepYaw;
            camera.pitchDeg = std::clamp(sweepPitch, -60.0f, 60.0f);
            f32 yr = glm::radians(camera.yawDeg);
            f32 pr = glm::radians(camera.pitchDeg);
            glm::vec3 lookDir(std::cos(pr) * std::cos(yr), std::sin(pr), std::cos(pr) * std::sin(yr));
            camera.orbitTarget = camera.position + lookDir * 5.0f;
            explicitAngles = true;

            scene.clearDynamicLights();
            if (camMotionMode == "flash-zoom") {
                // Smoothly zoom flashlight optics live from tight 7.5 deg spot -> wide 26 deg flood -> tight 7.5 deg spot
                f32 zoomWave = 0.5f - 0.5f * std::cos(u * 6.2831853f);
                runSettings.flashlightBeamDeg = glm::mix(7.5f, 26.0f, zoomWave);
                runSettings.flashlightSpillDeg = glm::mix(17.0f, 46.0f, zoomWave);
                // Conserve luminous flux feel: tighter beam = higher peak candela, wide beam = softer broader flood
                runSettings.flashlightIntensity = glm::mix(210000.0f, 115000.0f, zoomWave);
            } else if (camMotionMode == "flash-wide") {
                // Subtle realistic incandescent battery micro-flicker + single distant warm ember brazier inside far dark apse
                f32 batFlicker = 1.0f + 0.04f * std::sin(t * 23.0f);
                if (f >= 74 && f <= 82) batFlicker = ((f % 2) == 0) ? 0.35f : 0.92f; // dramatic brief survival-horror flicker
                runSettings.flashlightIntensity = 128000.0f * batFlicker;
                scene.addPointLight(glm::vec3(-9.5f, 1.35f, 0.0f), glm::vec3(1.0f, 0.36f, 0.07f),
                                    16000.0f * (1.0f + 0.12f * std::sin(t * 14.0f)), 0.12f, 16.0f);
            }
        } else if (camMotionMode == "fps") {
            // Authentic C1-continuous first-person player walkthrough: smooth WASD stride + gentle natural look-around (zero yaw snaps or whip-pan stutter!)
            f32 s = smooth01(u);
            f32 fwdDist = 8.8f * s;
            f32 strafe  = 0.72f * std::sin(u * 6.2831853f);
            f32 lookYawDeg = -28.0f * std::sin(u * 6.2831853f) + 10.0f * std::sin(u * 3.14159265f);
            f32 lookPitchDeg = 3.0f + 11.0f * std::sin(u * 3.14159265f) + 4.0f * std::sin(u * 6.2831853f);
            f32 headBob = 0.032f * std::sin(u * 2.0f * 3.14159265f * 7.0f);
            camera.position = basePos + fwd0 * fwdDist + right0 * strafe + glm::vec3(0.0f, headBob, 0.0f);
            camera.yawDeg   = glm::degrees(baseYawRad0) + lookYawDeg;
            camera.pitchDeg = std::clamp(lookPitchDeg, -75.0f, 75.0f);
            f32 yr = glm::radians(camera.yawDeg);
            f32 pr = glm::radians(camera.pitchDeg);
            glm::vec3 lookDir(std::cos(pr) * std::cos(yr), std::sin(pr), std::cos(pr) * std::sin(yr));
            camera.orbitTarget = camera.position + lookDir * 5.0f;
            explicitAngles = true;
        } else if (isGameplayDemo) {
            // Milestone 3A Real-Time Playable Character Gameplay Loop:
            // Identical PlayableCharacterController + capsule BVH collision + smooth animation cross-fades + physics orbs + 3rd/1st person toggle
            const f32 dt = 1.0f / 30.0f;
            const f32 t = static_cast<f32>(f) * dt;
            CharacterInput inp{};
            auto throwOrb = [&](u32 idx) {
                glm::vec3 aimFwd = glm::normalize(camera.orbitTarget - camera.position);
                glm::vec3 aimRight = glm::normalize(glm::cross(aimFwd, glm::vec3(0.0f, 1.0f, 0.0f)));
                glm::vec3 origin = charCtrl.firstPerson
                    ? (camera.position + aimFwd * 0.95f + aimRight * 0.16f - glm::vec3(0.0f, 0.16f, 0.0f))
                    : (charCtrl.position + glm::vec3(0.0f, 1.38f, 0.0f) + aimFwd * 0.65f + aimRight * 0.28f);
                f32 spread = (static_cast<f32>(idx % 3) - 1.0f) * 0.45f;
                glm::vec3 throwVel = aimFwd * 9.5f + aimRight * spread + glm::vec3(0.0f, 2.8f, 0.0f);
                u32 matIds[5] = {
                    scene.glassBallMaterialId(),
                    scene.emeraldGlassMaterialId(),
                    scene.sapphireGlassMaterialId(),
                    scene.amberGlassMaterialId(),
                    scene.goldBallMaterialId()
                };
                Entity ball = scene.spawnPhysicsSphere(origin, throwVel, 0.21f, matIds[idx % 5], 2.0f);
                if (scene.registry().has<RigidBody>(ball)) {
                    auto& rb = scene.registry().get<RigidBody>(ball);
                    rb.restitution = 0.68f;
                    rb.friction = 0.35f;
                    rb.angularVelocity = glm::vec3(3.5f, 2.0f, -4.5f);
                }
            };

            if (camMotionMode == "sandbox-parkour") {
                stepSandboxCourse(sbCfg, sbState, charCtrl, inp, f, t);
            } else if (camMotionMode == "cybr-motion-gameplay") {
                // Crisp, athletic, zero-drunk AAA Gameplay Camera showcase (Phase 1 Sober VCR Full-Gravity 76-Muscle VMC):
                // 0.00-0.90s: Calm poised upright idle
                // 0.90-3.30s: Confident straight Walk (1.48 m/s) down sunlit Sponza (ZERO zig-zag weaving!)
                // 3.30-5.10s: Athletic Sprint (3.15 m/s) with dynamic spring-arm pullback & smooth 3/4 rear camera angle
                // 5.10-8.65s: Crisp Combat Strafe-Lock (Strafe Left -> clean plant -> Strafe Right -> Backpedal)
                // 8.65-10.60s: Crisp Walk + 620N physical shove stagger catch ([J] at f=280) & composed recovery
                // 10.60-15.10s: 940N knockdown tackle ([K] at f=318) -> 0% active ragdoll fall -> floor get-up -> stand recovery
                // 15.10-17.00s: Confident recovered walk-out straight down sunlit Sponza
                // 17.00-18.00s: Smooth deceleration -> calm arrow-straight idle stop
                auto aimCamYawDeg = [&](f32 targetDeg, f32 maxStepDeg = 0.45f) {
                    f32 errRad = glm::radians(targetDeg) - charCtrl.camYawRad;
                    while (errRad >  glm::pi<f32>()) errRad -= glm::two_pi<f32>();
                    while (errRad < -glm::pi<f32>()) errRad += glm::two_pi<f32>();
                    inp.lookDeltaYawDeg = -std::clamp(glm::degrees(errRad) * 0.09f, -maxStepDeg, maxStepDeg);
                };
                auto steerNaveZ = [&](f32 targetZ) -> f32 {
                    return std::clamp((charCtrl.position.z - targetZ) * 0.40f, -0.22f, 0.22f);
                };

                if (t < 0.85f) {
                    aimCamYawDeg(-90.0f, 0.30f);
                } else if (t < 3.15f) {
                    // Crisp, confident straight walk down sunlit Sponza courtyard
                    inp.moveForward = 1.0f;
                    inp.moveRight = steerNaveZ(0.0f);
                    aimCamYawDeg(-90.0f, 0.30f);
                } else if (t < 4.90f) {
                    // Full athletic sprint with smooth 3/4 rear-right camera framing
                    inp.moveForward = 1.0f;
                    inp.sprint = true;
                    inp.moveRight = steerNaveZ(-0.10f);
                    aimCamYawDeg(-82.0f, 0.35f);
                } else if (t < 5.75f) {
                    // Smooth athletic deceleration out of sprint into balanced ready stance
                    inp.moveForward = (t < 5.25f) ? 0.45f : 0.0f;
                    aimCamYawDeg(-88.0f, 0.40f);
                } else if (t < 8.75f) {
                    // Combat Strafe-Lock: crisp upright Strafe Left -> plant -> Strafe Right -> Backpedal
                    inp.strafeLock = true;
                    if (t < 6.75f) {
                        inp.moveRight = -1.0f; // A: Strafe Left (+Z)
                        aimCamYawDeg(-88.0f, 0.30f);
                    } else if (t < 7.05f) {
                        aimCamYawDeg(-90.0f, 0.30f);
                    } else if (t < 8.05f) {
                        inp.moveRight = +1.0f; // D: Strafe Right (-Z)
                        aimCamYawDeg(-90.0f, 0.30f);
                    } else {
                        inp.moveForward = -1.0f; // S: Athletic Backpedal (+X)
                        aimCamYawDeg(-90.0f, 0.30f);
                    }
                } else if (t < 10.60f) {
                    // Confident steady walk -> crisp 340N physical shoulder shove catch ([J] at f=276) & instant athletic recovery!
                    inp.moveForward = 1.0f;
                    inp.moveRight = steerNaveZ(0.0f);
                    aimCamYawDeg(-84.0f, 0.40f);
                    if (f == 276) inp.shovePressed = true;
                } else if (t < 15.20f) {
                    // 940N knockdown tackle ([K] at f=318) -> active ragdoll fall -> crisp single floor get-up
                    if (f == 318) inp.knockdownPressed = true;
                    if (t < 13.00f) aimCamYawDeg(-96.0f, 0.28f);
                    else            aimCamYawDeg(-88.0f, 0.28f);
                } else if (t < 18.60f) {
                    // Clean 180-deg LIPM turn-in-place pivot + confident recovered walk-out straight down sunlit Sponza!
                    inp.moveForward = 1.0f;
                    inp.moveRight = steerNaveZ(0.0f);
                    aimCamYawDeg(-90.0f, 0.35f);
                } else {
                    // Calm arrow-straight idle stop
                    aimCamYawDeg(-84.0f, 0.28f);
                }
            } else if (camMotionMode == "ragdoll-sponza") {
                // Full 76-Muscle Full-Gravity Active Ragdoll showcase inside sunlit Sponza:
                // Idle -> natural walk -> athletic jog -> 620N shove stagger -> 940N knockdown -> floor get-up -> natural walk-out!
                // Camera stays cleanly inside Sponza's open central nave so full body, foot grip & reflections stay 100% unobstructed.
                glm::vec3 worldWalkDir(-1.0f, 0.0f, 0.0f); // down Sponza central nave (-X)
                glm::vec3 camFlatFwd(std::sin(charCtrl.camYawRad), 0.0f, std::cos(charCtrl.camYawRad));
                glm::vec3 camFlatRight(-camFlatFwd.z, 0.0f, camFlatFwd.x);
                f32 fwdComp = glm::dot(worldWalkDir, camFlatFwd);
                f32 rgtComp = glm::dot(worldWalkDir, camFlatRight);
                if (t < 0.40f) {
                    // Calm breathing idle
                } else if (t < 2.30f) {
                    inp.moveForward = fwdComp;
                    inp.moveRight = rgtComp;
                } else if (t < 3.40f) {
                    inp.moveForward = fwdComp;
                    inp.moveRight = rgtComp;
                    inp.sprint = true;
                } else if (t < 4.70f) {
                    inp.moveForward = fwdComp;
                    inp.moveRight = rgtComp;
                    if (f == 102) inp.shovePressed = true;     // 620N lateral stagger at t=3.40s!
                    if (f == 140) inp.knockdownPressed = true; // 940N knockdown tackle at t=4.67s!
                } else if (t < 8.60f) {
                    // Pure 0%-balance active ragdoll fall -> settle -> foot-tuck floor get-up -> standing recovery
                    inp.lookDeltaYawDeg = 0.22f; // gentle slow orbit across central aisle during floor get-up
                } else {
                    // Natural hip-twisting full-gravity walk-out down sunlit Sponza!
                    inp.moveForward = fwdComp;
                    inp.moveRight = rgtComp;
                }
            } else if (camMotionMode == "gameplay-sponza") {
                if (f == 2) inp.wavePressed = true;
                if (t < 1.30f) {
                    // Subtle heroic shoulder glide from -82 deg to -90 deg during Wave emote
                    inp.lookDeltaYawDeg = 8.0f / 39.0f;
                } else if (t < 3.20f) {
                    // Smooth walk weaving gently down sunlit Sponza courtyard
                    inp.moveForward = 1.0f;
                    inp.moveRight = 0.26f * std::sin((t - 1.30f) * 3.2f);
                    inp.lookDeltaYawDeg = 0.18f * std::cos((t - 1.30f) * 2.5f);
                } else if (t < 5.33f) {
                    // Sprint + mid-air Jump + throw crystal/gold physics orbs
                    inp.moveForward = 1.0f;
                    inp.sprint = true;
                    inp.moveRight = -0.18f * std::sin((t - 3.20f) * 2.8f);
                    if (f == 110) inp.jumpPressed = true;
                    if (f == 130 || f == 140 || f == 150) throwOrb((f - 130) / 10);
                } else if (t < 6.73f) {
                    // Stay smoothly in 3rd-person while jogging & tossing crystal orbs (zero jarring 1-frame camera vanish!)
                    inp.moveForward = 0.85f;
                    inp.lookDeltaYawDeg = 0.45f * std::sin((t - 5.33f) * 3.2f);
                    if (f == 165) throwOrb(3);
                } else {
                    inp.moveForward = (t < 7.20f) ? 0.45f : 0.0f;
                    inp.lookDeltaYawDeg = -0.65f;
                }
            } else if (camMotionMode == "gameplay-night") {
                if (t < 1.00f) {
                    // Sweep shoulder flashlight beam left & right across dark curtains & pillars
                    inp.lookDeltaYawDeg = 1.55f * std::cos(t * 6.2831853f);
                } else if (t < 3.00f) {
                    inp.moveForward = 1.0f;
                    inp.moveRight = 0.22f * std::sin((t - 1.00f) * 3.0f);
                    inp.lookDeltaYawDeg = 1.15f * std::sin((t - 1.00f) * 3.8f);
                    inp.lookDeltaPitchDeg = 0.22f * std::cos((t - 1.00f) * 3.1f);
                } else if (t < 5.00f) {
                    inp.moveForward = 1.0f;
                    inp.sprint = true;
                    if (f == 104) inp.jumpPressed = true;
                    inp.lookDeltaYawDeg = 0.55f * std::cos((t - 3.00f) * 3.4f);
                    if (f == 120 || f == 130 || f == 140) throwOrb((f - 120) / 10);
                } else if (t < 6.10f) {
                    if (f == 150) inp.toggleFirstPerson = true;
                    inp.moveForward = 0.70f;
                    inp.lookDeltaYawDeg = -1.25f * std::sin((t - 5.00f) * 4.5f);
                    if (f == 168) throwOrb(4);
                } else {
                    if (f == 183) inp.toggleFirstPerson = true;
                    inp.moveForward = 0.35f;
                    inp.lookDeltaYawDeg = -0.65f;
                }
                scene.clearDynamicLights();
                f32 f1 = 1.0f + 0.14f * std::sin(t * 17.5f) + 0.08f * std::cos(t * 28.3f);
                f32 f2 = 1.0f + 0.12f * std::cos(t * 19.1f) + 0.07f * std::sin(t * 31.2f);
                scene.addPointLight(glm::vec3(-8.8f, 1.40f, 0.0f), glm::vec3(1.0f, 0.36f, 0.07f), 17000.0f * f1, 0.12f, 15.0f);
                scene.addPointLight(glm::vec3(-1.8f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.09f), 15000.0f * f2, 0.12f, 13.0f);
            } else if (camMotionMode == "gameplay-jungle") {
                if (f == 2) inp.wavePressed = true;
                if (t < 1.15f) {
                    // Smooth hero shoulder pan framing character + Mayan pyramid & palm canopy across the clearing
                    inp.lookDeltaYawDeg = -10.0f / 34.0f;
                } else if (t < 3.15f) {
                    inp.moveForward = 1.0f;
                    inp.moveRight = 0.20f * std::sin((t - 1.15f) * 2.5f);
                    inp.lookDeltaYawDeg = 0.18f * std::sin((t - 1.15f) * 2.2f);
                } else if (t < 5.35f) {
                    inp.moveForward = 1.0f;
                    inp.sprint = true;
                    if (f == 106) inp.jumpPressed = true;
                    inp.lookDeltaYawDeg = 0.35f;
                } else {
                    inp.moveForward = (t < 5.90f) ? 0.45f : 0.0f;
                    inp.lookDeltaYawDeg = -0.55f;
                }
            }

            if (camMotionMode == "sandbox-parkour" && sbCfg.kinoCamera) {
                // LIVE 3-POINT AUTOMOTIVE/JOHN-WICK STUDIO SPOTLIGHT RIG (cleared BEFORE charCtrl.step so MK18 muzzle flashes layer right on top!)
                scene.clearDynamicLights();
                const glm::vec3 cp = charCtrl.position;
                const glm::vec3 tgtChest(cp.x, std::max(cp.y + 0.85f, charCtrl.headWorldPos.y - 0.35f), cp.z);
                // 1. Overhead Ice-White Automotive Studio Key Softbox Spot (crisp modeling & floor shadows!)
                const glm::vec3 keyP = cp + glm::vec3(1.2f, 4.9f, 2.3f);
                scene.addSpotLight(keyP, glm::normalize(tgtChest - keyP),
                                   glm::vec3(0.88f, 0.95f, 1.00f), 115000.0f, 20.0f, 46.0f, 0.16f, 26.0f);
                // 2. Back-Side Hot Neon-Magenta/Crimson Rim Spot (razor-sharp silhouette edge + volumetric god-ray shaft!)
                const glm::vec3 rimMagP = cp + glm::vec3(-3.4f, 3.2f, -3.1f);
                scene.addSpotLight(rimMagP, glm::normalize(tgtChest - rimMagP),
                                   glm::vec3(1.00f, 0.16f, 0.50f), 175000.0f, 14.0f, 34.0f, 0.10f, 28.0f);
                // 3. Opposite Electric Cyber-Cyan Counter-Rim & Puddle Streak Spot (dual-tone John Wick contrast!)
                const glm::vec3 rimCyanP = cp + glm::vec3(3.6f, 2.7f, -2.9f);
                scene.addSpotLight(rimCyanP, glm::normalize(tgtChest - rimCyanP),
                                   glm::vec3(0.05f, 0.92f, 1.00f), 155000.0f, 16.0f, 38.0f, 0.10f, 28.0f);
            }
            charCtrl.step(scene, simPhysics, camera, inp, dt);
            if (camMotionMode == "gameplay-night") {
                glm::vec3 aimFwd = glm::normalize(camera.orbitTarget - camera.position);
                glm::vec3 aimRight = glm::normalize(glm::cross(aimFwd, glm::vec3(0.0f, 1.0f, 0.0f)));
                runSettings.useFlashlightOriginOverride = !charCtrl.firstPerson;
                runSettings.flashlightOriginOverride = charCtrl.position + glm::vec3(0.0f, 1.32f, 0.0f) + aimFwd * 0.48f + aimRight * 0.24f;
            }
            simPhysics.step(scene, dt, t);
            if (charCtrl.isRagdollRunning()) {
                charCtrl.postPhysicsUpdate(scene, simPhysics, camera, dt);
                if (camMotionMode == "sandbox-parkour") {
                    recordSandboxCourseMetrics(sbState, charCtrl);
                    if (sbCfg.kinoCamera) {
                        const auto telK = charCtrl.ragdollTelemetry();
                        const glm::vec3 cp = charCtrl.position;
                        const glm::vec3 charFocusPos(cp.x,
                            std::clamp(charCtrl.headWorldPos.y - 0.36f, cp.y + 0.35f, cp.y + 1.38f),
                            cp.z);
                        if (sbCfg.verticalSliceDemo) {
                            // BRAND-NEW BOLD CINEMA DOLLY & HERO ORBIT ONER (car-commercial low-angle sweeping rig!)
                            // 0.00-2.15s: Low Front-3/4 Reverse-Dolly (charging TOWARD camera down the glowing LED tunnel!)
                            // 2.15-3.95s: Sweeping 115-deg Low-Angle Hero Orbit around flank during Earth-gravity 360 Back-Flip!
                            // 3.95-5.70s: Asphalt-Skimming Low Crane (y=0.44m!) racing right across wet neon puddles on Parkour Roll!
                            // 5.70-10.0s: Intimate Low Front-3/4 Hero Tracking Push-In on Low Tactical Crouch-Walk Firing!
                            static glm::vec3 sKinoPos(0.0f);
                            static glm::vec3 sKinoTgt(0.0f);
                            auto sstep = [](f32 e0, f32 e1, f32 x) {
                                f32 v = std::clamp((x - e0) / std::max(e1 - e0, 1e-4f), 0.0f, 1.0f);
                                return v * v * (3.0f - 2.0f * v);
                            };
                            glm::vec3 desPos, desTgt;
                            f32 tgtFocal = 34.0f;
                            if (t < 2.15f) {
                                f32 u0 = sstep(0.0f, 2.15f, t);
                                desPos = cp + glm::vec3(glm::mix(3.65f, 3.05f, u0), glm::mix(0.76f, 0.70f, u0), glm::mix(1.95f, 2.45f, u0));
                                desTgt = glm::vec3(cp.x - 0.15f, charFocusPos.y + 0.05f, cp.z);
                                tgtFocal = 34.0f;
                            } else if (t < 3.95f) {
                                f32 u1 = sstep(2.15f, 3.95f, t);
                                f32 ang = glm::radians(glm::mix(38.0f, 124.0f, u1));
                                f32 rad = glm::mix(4.10f, 4.45f, std::sin(u1 * 3.14159265f));
                                desPos = cp + glm::vec3(std::cos(ang) * rad, 0.78f, std::sin(ang) * rad);
                                desTgt = glm::vec3(cp.x, std::max(charFocusPos.y + 0.18f, cp.y + 1.05f), cp.z);
                                tgtFocal = 30.0f;
                            } else if (t < 5.70f) {
                                f32 u2 = sstep(3.95f, 5.70f, t);
                                desPos = cp + glm::vec3(glm::mix(0.65f, 1.95f, u2), glm::mix(0.46f, 0.56f, u2), glm::mix(3.55f, 3.15f, u2));
                                desTgt = glm::vec3(cp.x + 0.25f, std::max(charFocusPos.y - 0.05f, cp.y + 0.52f), cp.z);
                                tgtFocal = 34.0f;
                            } else {
                                f32 u3 = sstep(5.70f, 10.0f, t);
                                desPos = cp + glm::vec3(glm::mix(2.95f, 2.60f, u3), glm::mix(0.76f, 0.68f, u3), glm::mix(2.25f, 1.95f, u3));
                                desTgt = glm::vec3(cp.x + 0.35f, charFocusPos.y - 0.02f, cp.z);
                                tgtFocal = 38.0f;
                            }
                            if (f == 0) { sKinoPos = desPos; sKinoTgt = desTgt; }
                            else {
                                sKinoPos = glm::mix(sKinoPos, desPos, 0.14f);
                                sKinoTgt = glm::mix(sKinoTgt, desTgt, 0.18f);
                            }
                            camera.position = sKinoPos;
                            camera.orbitTarget = sKinoTgt;
                            const glm::vec3 fwdK = glm::normalize(camera.orbitTarget - camera.position);
                            camera.yawDeg = glm::degrees(std::atan2(fwdK.z, fwdK.x));
                            camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwdK.y, -0.99f, 0.99f)));
                            camera.focusDistance = std::max(1.10f, glm::length(charFocusPos - camera.position));
                            camera.focalLengthMm += (tgtFocal - camera.focalLengthMm) * 0.09f;
                        } else {
                            // Full 6-Act Showcase: Live CinemaScope 35mm Anamorphic rigging + razor-sharp character autofocus + subtle low hero angle!
                            const f32 lowBias = (telK.phaseLabel.find("ROLL") != std::string::npos || telK.phaseLabel.find("CROUCH") != std::string::npos || telK.phaseLabel.find("SLIDE") != std::string::npos) ? 0.24f : 0.16f;
                            const f32 floorMinY = cp.y + 0.48f;
                            if (camera.position.y > floorMinY + lowBias) {
                                camera.position.y -= lowBias;
                            }
                            camera.orbitTarget.y = glm::mix(camera.orbitTarget.y, charFocusPos.y, 0.35f);
                            const glm::vec3 fwdK = glm::normalize(camera.orbitTarget - camera.position);
                            camera.yawDeg = glm::degrees(std::atan2(fwdK.z, fwdK.x));
                            camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwdK.y, -0.99f, 0.99f)));
                            camera.focusDistance = std::max(1.10f, glm::length(charFocusPos - camera.position));
                            f32 tgtFocal = 34.0f;
                            if (telK.phaseLabel.find("FLIP") != std::string::npos || telK.phaseLabel.find("WALL") != std::string::npos || telK.phaseLabel.find("ZIPLINE") != std::string::npos || telK.phaseLabel.find("ROPE") != std::string::npos || telK.phaseLabel.find("LADDER") != std::string::npos) {
                                tgtFocal = 30.0f;
                            } else if (telK.phaseLabel.find("CROUCH") != std::string::npos || telK.phaseLabel.find("ADS") != std::string::npos || telK.phaseLabel.find("RELOAD") != std::string::npos || telK.phaseLabel.find("BOXING") != std::string::npos || telK.phaseLabel.find("INSPECT") != std::string::npos) {
                                tgtFocal = 38.0f;
                            } else if (telK.phaseLabel.find("ROLL") != std::string::npos || telK.phaseLabel.find("DIVE") != std::string::npos) {
                                tgtFocal = 35.0f;
                            }
                            camera.focalLengthMm += (tgtFocal - camera.focalLengthMm) * 0.08f;
                        }
                    }
                }
                if ((camMotionMode == "cybr-motion-gameplay" && (f % 30 == 0 || f == frames - 1)) ||
                    (camMotionMode == "sandbox-parkour" && (((sbState.phase == 3) ? (f % 15 == 0) : (f % 30 == 0)) || f == frames - 1))) {
                    const auto tel = charCtrl.ragdollTelemetry();
                    AETHER_INFO("CybrMotion",
                        "f=%3u (t=%5.2fs) pos=(%5.2f,%4.2f,%5.2f) headY=%4.2f spd=%4.2f bal=%3.0f%% mus=%2.0f%% grf=%4.0fN frac=%d | %s",
                        f, t, charCtrl.position.x, charCtrl.position.y, charCtrl.position.z,
                        charCtrl.headWorldPos.y, tel.speed, tel.balanceIntegrity * 100.0f,
                        tel.muscleTorqueShare * 100.0f, tel.totalGrfN, tel.fractureCount,
                        tel.phaseLabel.c_str());
                }
            }
            scene.stepAnimations(dt);
            explicitAngles = true;
        } else if (camMotionMode == "cinema-sponza-crane") {
            // Sweeping 2nd-floor ivy-arch crane dive -> dramatic low diagonal glide with live golden-hour sun sweep!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            // Smooth quadratic Bezier crane arc cleanly inside open courtyard air (zero column/curtain clipping!)
            glm::vec3 p0(5.6f, 6.10f, -2.15f), p1(1.4f, 2.35f, -0.45f), p2(-3.2f, 1.05f, 1.35f);
            glm::vec3 t0(-2.5f, 3.60f, 1.90f), t1(-4.2f, 2.85f, 0.40f), t2(-8.8f, 2.15f, -0.15f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(24.0f, 36.0f, s);
            f32 azDeg = -48.0f + 96.0f * s;
            f32 elDeg = 22.0f + 14.0f * std::sin(u * 3.14159265f);
            f32 azR = glm::radians(azDeg), elR = glm::radians(elDeg);
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            f32 warmT = std::sin(u * 3.14159265f);
            scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.62f, 0.28f), glm::vec3(1.0f, 0.84f, 0.56f), warmT);
            scene.environment().sunIntensity = glm::mix(46000.0f, 54000.0f, warmT);
        } else if (camMotionMode == "cinema-cars-sweep") {
            // Gran Turismo / Porsche Commercial low-angle 46mm tracking glide across Charger -> Stratos -> Lotus Seven!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            glm::vec3 p0(-8.4f, 0.95f, 2.90f), p1(-1.4f, 0.70f, 1.35f), p2(6.9f, 1.05f, 2.65f);
            glm::vec3 t0(-5.2f, 0.72f, -1.40f), t1(0.0f, 0.62f, -3.15f), t2(5.2f, 0.58f, -1.50f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(44.0f, 50.0f, std::sin(u * 3.14159265f));
        } else if (camMotionMode == "cinema-jungle-reveal") {
            // Rising tropical canopy crane sweep revealing the towering mossy Mayan pyramid + sweeping golden sunbeams!
            f32 s = smooth01(u);
            camera.position = glm::mix(glm::vec3(-8.5f, -0.5f, -9.2f), glm::vec3(-1.2f, 4.4f, -2.6f), s)
                            + glm::vec3(0.0f, 0.55f * std::sin(u * 3.14159265f), 0.0f);
            camera.orbitTarget = glm::mix(glm::vec3(-22.0f, 2.8f, -24.0f), glm::vec3(-24.0f, 6.2f, -26.0f), s);
            camera.focalLengthMm = glm::mix(32.0f, 38.0f, s);
            f32 azR = glm::radians(16.0f + 22.0f * s), elR = glm::radians(15.0f + 12.0f * s);
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        } else if (camMotionMode == "cinema-firearms-macro") {
            // Sleek dark-armory 52mm macro tracking glide catching softbox specular reflections across machined steel & optics!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            glm::vec3 p0(-1.05f, 1.12f, 1.65f), p1(0.18f, 1.04f, 1.28f), p2(1.38f, 1.24f, 1.46f);
            glm::vec3 t0(-0.55f, 0.92f, 0.02f), t1(0.22f, 0.93f, 0.02f), t2(0.88f, 0.92f, 0.02f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(50.0f, 56.0f, std::sin(u * 3.14159265f));
        } else if (camMotionMode == "fog-cathedral-godrays") {
            f32 s = smooth01(u);
            camera.position = glm::mix(glm::vec3(7.2f, 1.00f, -1.95f), glm::vec3(0.4f, 1.65f, 1.15f), s)
                            + glm::vec3(0.0f, 0.18f * std::sin(u * 3.14159265f), 0.25f * std::sin(u * 6.2831853f));
            camera.orbitTarget = glm::mix(glm::vec3(-4.8f, 4.10f, 1.35f), glm::vec3(-7.4f, 3.80f, 0.10f), s);
            camera.focalLengthMm = glm::mix(25.0f, 31.0f, s);
            // High forward-scattering golden sun pouring down Sponza's open courtyard roof & slicing through hanging ivy & arches!
            f32 azDeg = 164.0f + 30.0f * u;
            f32 elDeg = 54.0f + 12.0f * std::sin(u * 3.14159265f);
            f32 azR = glm::radians(azDeg), elR = glm::radians(elDeg);
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            f32 warmT = std::sin(u * 3.14159265f);
            scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.70f, 0.34f), glm::vec3(1.0f, 0.88f, 0.58f), warmT);
            scene.environment().sunIntensity = glm::mix(58000.0f, 66000.0f, warmT);
        } else if (camMotionMode == "fog-density-sweep") {
            // Live continuous fog density ramp (0.005 -> 0.036) + golden-hour sunset -> dusk ember braziers!
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            camera.position = glm::mix(glm::vec3(7.4f, 2.05f, -0.55f), glm::vec3(1.8f, 1.45f, 0.45f), s);
            camera.orbitTarget = glm::mix(glm::vec3(-5.5f, 2.30f, 0.10f), glm::vec3(-6.8f, 2.10f, -0.15f), s);
            camera.focalLengthMm = glm::mix(28.0f, 34.0f, s);
            scene.environment().fogDensity = glm::mix(0.0045f, 0.036f, s);
            f32 azR = glm::radians(-34.0f + 24.0f * s), elR = glm::radians(glm::mix(36.0f, 11.0f, s));
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.88f, 0.66f), glm::vec3(1.0f, 0.44f, 0.14f), s);
            scene.environment().sunIntensity = glm::mix(52000.0f, 28000.0f, s);
            scene.environment().skyExposure = glm::mix(1.80f, 0.10f, s);
            scene.clearDynamicLights();
            f32 bGain = smooth01((u - 0.22f) / 0.55f);
            if (bGain > 0.01f) {
                auto fFlick = [&](f32 phase) { return 1.0f + 0.14f * std::sin(t * 16.5f + phase) + 0.08f * std::cos(t * 27.3f + phase * 1.7f); };
                scene.addPointLight(glm::vec3(3.4f, 1.40f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.06f), 17500.0f * bGain * fFlick(0.0f), 0.12f, 14.0f);
                scene.addPointLight(glm::vec3(-2.6f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.08f), 17500.0f * bGain * fFlick(1.9f), 0.12f, 14.0f);
                scene.addPointLight(glm::vec3(3.4f, 1.40f, -2.35f), glm::vec3(1.0f, 0.38f, 0.07f), 17500.0f * bGain * fFlick(3.4f), 0.12f, 14.0f);
                scene.addPointLight(glm::vec3(-2.6f, 1.40f, -2.35f),glm::vec3(1.0f, 0.34f, 0.05f), 17500.0f * bGain * fFlick(5.1f), 0.12f, 14.0f);
            }
        } else if (camMotionMode == "fog-noir-flashlight") {
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            camera.position = glm::mix(glm::vec3(7.8f, 1.65f, -0.55f), glm::vec3(1.2f, 1.55f, 0.45f), s)
                            + glm::vec3(0.0f, 0.025f * std::sin(u * 12.56637f * 2.5f), 0.45f * std::sin(u * 6.2831853f));
            f32 sweepYaw = -26.0f * std::sin(u * 6.2831853f) + 7.0f * std::sin(u * 12.56637f);
            f32 sweepPitch = -1.0f + 9.0f * std::sin(u * 6.2831853f - 0.6f);
            camera.yawDeg = 180.0f + sweepYaw;
            camera.pitchDeg = std::clamp(sweepPitch, -45.0f, 45.0f);
            f32 yr = glm::radians(camera.yawDeg), pr = glm::radians(camera.pitchDeg);
            glm::vec3 lookDir(std::cos(pr) * std::cos(yr), std::sin(pr), std::cos(pr) * std::sin(yr));
            camera.orbitTarget = camera.position + lookDir * 6.0f;
            explicitAngles = true;
            f32 zoomWave = 0.5f - 0.5f * std::cos(u * 6.2831853f);
            runSettings.flashlightBeamDeg = glm::mix(7.5f, 22.0f, zoomWave);
            runSettings.flashlightSpillDeg = glm::mix(16.0f, 38.0f, zoomWave);
            runSettings.flashlightIntensity = glm::mix(210000.0f, 130000.0f, zoomWave);
            scene.clearDynamicLights();
            scene.addPointLight(glm::vec3(-9.5f, 1.35f, 0.0f), glm::vec3(1.0f, 0.36f, 0.07f),
                18500.0f * (1.0f + 0.14f * std::sin(t * 15.0f)), 0.12f, 16.0f);
        } else if (camMotionMode == "fog-brazier-crane") {
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            f32 t = static_cast<f32>(f) / 30.0f;
            glm::vec3 p0(6.0f, 5.20f, -2.00f), p1(2.2f, 2.25f, -0.55f), p2(-1.4f, 1.25f, 0.95f);
            glm::vec3 t0(-3.2f, 2.00f, 0.55f), t1(-4.8f, 1.80f, 0.10f), t2(-8.2f, 1.65f, -0.10f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(28.0f, 38.0f, s);
            f32 azR = glm::radians(138.0f + 30.0f * s), elR = glm::radians(34.0f + 8.0f * std::sin(u * 3.14159265f));
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
            scene.clearDynamicLights();
            auto fFlick = [&](f32 phase) { return 1.0f + 0.15f * std::sin(t * 17.0f + phase) + 0.08f * std::cos(t * 28.0f + phase * 1.6f); };
            scene.addPointLight(glm::vec3(3.4f, 1.40f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.06f), 17000.0f * fFlick(0.0f), 0.12f, 14.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.40f, 2.35f), glm::vec3(1.0f, 0.40f, 0.08f), 17000.0f * fFlick(1.9f), 0.12f, 14.0f);
            scene.addPointLight(glm::vec3(3.4f, 1.40f, -2.35f), glm::vec3(1.0f, 0.38f, 0.07f), 17000.0f * fFlick(3.4f), 0.12f, 14.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.40f, -2.35f),glm::vec3(1.0f, 0.34f, 0.05f), 17000.0f * fFlick(5.1f), 0.12f, 14.0f);
        } else if (camMotionMode == "fog-prism-lights") {
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            camera.position = glm::mix(glm::vec3(7.2f, 1.35f, 1.40f), glm::vec3(2.2f, 2.15f, -1.10f), s);
            camera.orbitTarget = glm::mix(glm::vec3(-4.5f, 2.55f, -0.25f), glm::vec3(-6.0f, 2.25f, 0.25f), s);
            camera.focalLengthMm = glm::mix(28.0f, 34.0f, s);
            scene.clearDynamicLights();
            // Positioned cleanly inside open courtyard air (z=+-2.25, y=6.6) so all 4 beams criss-cross unobstructed in swirling smoke!
            auto addSweeper = [&](glm::vec3 origin, glm::vec3 baseTgt, f32 freq, f32 phase, glm::vec3 col, f32 inten) {
                glm::vec3 tgt = baseTgt + glm::vec3(2.6f * std::sin(t * freq + phase), 0.35f * std::cos(t * freq * 0.7f), 1.4f * std::cos(t * freq + phase));
                scene.addSpotLight(origin, glm::normalize(tgt - origin), col, inten, 9.5f, 20.0f, 0.08f, 28.0f);
            };
            addSweeper(glm::vec3(-1.2f, 6.6f, -2.25f), glm::vec3(-3.0f, 0.2f,  1.8f), 1.35f, 0.0f, glm::vec3(0.06f, 1.0f, 0.54f), 210000.0f);
            addSweeper(glm::vec3(-4.2f, 6.6f,  2.25f), glm::vec3(-0.8f, 0.2f, -1.8f), 1.55f, 1.5f, glm::vec3(0.14f, 0.56f, 1.0f), 210000.0f);
            addSweeper(glm::vec3(-5.8f, 6.6f, -2.25f), glm::vec3(-2.4f, 0.4f,  1.8f), 1.25f, 3.1f, glm::vec3(1.0f, 0.68f, 0.08f), 205000.0f);
            addSweeper(glm::vec3( 0.8f, 6.6f,  2.25f), glm::vec3(-4.8f, 0.4f, -1.6f), 1.45f, 4.7f, glm::vec3(1.0f, 0.12f, 0.42f), 205000.0f);
            // Subtle warm violet apse rim so distant colonnade depth reads cleanly behind the intersecting beams
            scene.addPointLight(glm::vec3(-8.8f, 1.45f, 0.0f), glm::vec3(0.55f, 0.24f, 1.0f), 9500.0f, 0.18f, 16.0f);
        } else if (camMotionMode == "fog-jungle-mist") {
            f32 s = smooth01(u);
            camera.position = glm::mix(glm::vec3(-9.0f, -0.7f, -9.8f), glm::vec3(-1.0f, 4.6f, -2.4f), s)
                            + glm::vec3(0.0f, 0.50f * std::sin(u * 3.14159265f), 0.0f);
            camera.orbitTarget = glm::mix(glm::vec3(-22.0f, 2.8f, -24.0f), glm::vec3(-24.0f, 6.2f, -26.0f), s);
            camera.focalLengthMm = glm::mix(32.0f, 38.0f, s);
            // Forward-scattering golden morning sun sweeping through left palm canopy & behind Mayan pyramid crown!
            f32 azR = glm::radians(175.0f + 58.0f * s), elR = glm::radians(22.0f + 11.0f * s);
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        } else if (camMotionMode == "fog-cars-noir") {
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            f32 t = static_cast<f32>(f) / 30.0f;
            glm::vec3 p0(-8.4f, 0.95f, 2.90f), p1(-1.4f, 0.72f, 1.35f), p2(6.9f, 1.05f, 2.65f);
            glm::vec3 t0(-5.2f, 0.72f, -1.40f), t1(0.0f, 0.62f, -3.15f), t2(5.2f, 0.58f, -1.50f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(42.0f, 48.0f, std::sin(u * 3.14159265f));
            scene.clearDynamicLights();
            // Backlit commercial studio spotlights behind & above each car (forward-scattering beams + clearcoat rim highlights!)
            glm::vec3 s1(-6.8f + 1.6f * std::sin(t * 1.1f), 5.2f, -5.6f);
            glm::vec3 s2( 0.0f + 1.8f * std::cos(t * 1.2f), 5.4f, -7.2f);
            glm::vec3 s3( 6.8f - 1.6f * std::sin(t * 1.3f), 5.2f, -5.6f);
            scene.addSpotLight(s1, glm::normalize(glm::vec3(-5.6f, 0.5f, -1.2f) - s1), glm::vec3(0.28f, 0.78f, 1.0f), 1800000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
            scene.addSpotLight(s2, glm::normalize(glm::vec3( 0.0f, 0.4f, -2.6f) - s2), glm::vec3(1.0f, 0.76f, 0.36f), 1800000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
            scene.addSpotLight(s3, glm::normalize(glm::vec3( 5.4f, 0.4f, -1.2f) - s3), glm::vec3(1.0f, 0.26f, 0.22f), 1800000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
        } else if (camMotionMode == "nextgen-fire-embers") {
            // Low wet-stone dolly framing ALL 4 roaring wrought-iron fire braziers + swirling pinpoint embers + mirror puddles!
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            camera.position = glm::vec3(
                glm::mix(6.4f, 1.8f, s),
                glm::mix(1.05f, 1.38f, s) + 0.08f * std::sin(u * 3.14159265f),
                glm::mix(-0.65f, 0.55f, s) + 0.18f * std::sin(u * 6.2831853f));
            camera.orbitTarget = glm::vec3(
                glm::mix(-1.6f, -3.8f, s),
                glm::mix(1.55f, 1.65f, s),
                glm::mix(0.20f, -0.10f, s));
            camera.focalLengthMm = glm::mix(34.0f, 38.0f, s);
            // Smooth rack focus from foreground braziers (3.4, 1.35, +-2.35) to midground braziers (-2.6, 1.35, +-2.35)
            f32 dNear = glm::length(glm::vec3(3.4f, 1.35f, 2.35f) - camera.position);
            f32 dFar  = glm::length(glm::vec3(-2.6f, 1.35f, 2.35f) - camera.position);
            camera.focusDistance = glm::mix(dNear, dFar, smooth01((u - 0.18f) / 0.65f));
            scene.clearDynamicLights();
            auto fFlick = [&](f32 phase) { return 1.0f + 0.16f * std::sin(t * 17.5f + phase) + 0.09f * std::cos(t * 29.0f + phase * 1.6f); };
            scene.addPointLight(glm::vec3(3.4f, 1.48f, 2.35f),  glm::vec3(1.0f, 0.36f, 0.05f), 22000.0f * fFlick(0.0f), 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.48f, 2.35f), glm::vec3(1.0f, 0.40f, 0.07f), 22000.0f * fFlick(1.9f), 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(3.4f, 1.48f, -2.35f), glm::vec3(1.0f, 0.38f, 0.06f), 22000.0f * fFlick(3.4f), 0.12f, 15.0f);
            scene.addPointLight(glm::vec3(-2.6f, 1.48f, -2.35f),glm::vec3(1.0f, 0.34f, 0.04f), 22000.0f * fFlick(5.1f), 0.12f, 15.0f);
        } else if (camMotionMode == "nextgen-cars-bokeh") {
            // 54mm f/1.8 commercial tracking sweep with razor-sharp hero car focus & creamy adjacent car bokeh!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            f32 t = static_cast<f32>(f) / 30.0f;
            glm::vec3 p0(-8.2f, 0.82f, 2.75f), p1(-1.4f, 0.68f, 1.25f), p2(6.8f, 0.96f, 2.55f);
            glm::vec3 t0(-5.2f, 0.72f, -1.35f), t1(0.0f, 0.62f, -3.15f), t2(5.2f, 0.58f, -1.50f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(52.0f, 58.0f, std::sin(u * 3.14159265f));
            // Lock focal plane tightly onto the front bumper / hood of whichever car is center-frame!
            camera.focusDistance = std::max(1.8f, glm::length(camera.orbitTarget - camera.position) - 0.95f);
            scene.clearDynamicLights();
            glm::vec3 s1(-6.8f + 1.4f * std::sin(t * 1.1f), 5.2f, -5.6f);
            glm::vec3 s2( 0.0f + 1.6f * std::cos(t * 1.2f), 5.4f, -7.2f);
            glm::vec3 s3( 6.8f - 1.4f * std::sin(t * 1.3f), 5.2f, -5.6f);
            scene.addSpotLight(s1, glm::normalize(glm::vec3(-5.6f, 0.5f, -1.2f) - s1), glm::vec3(0.28f, 0.78f, 1.0f), 1650000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
            scene.addSpotLight(s2, glm::normalize(glm::vec3( 0.0f, 0.4f, -2.6f) - s2), glm::vec3(1.0f, 0.76f, 0.36f), 1650000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
            scene.addSpotLight(s3, glm::normalize(glm::vec3( 5.4f, 0.4f, -1.2f) - s3), glm::vec3(1.0f, 0.26f, 0.22f), 1650000.0f, 10.0f, 24.0f, 0.14f, 26.0f);
        } else if (camMotionMode == "nextgen-firearms-bokeh") {
            // 64mm f/1.6 dark-armory macro 2-beat rack-focus glide: crisp fore-optic -> smooth focus pull -> razor-sharp MK18 & M4!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            glm::vec3 p0(-1.12f, 1.08f, 1.56f), p1(0.16f, 1.02f, 1.22f), p2(1.36f, 1.18f, 1.42f);
            glm::vec3 t0(-0.55f, 0.92f, 0.02f), t1(0.22f, 0.93f, 0.02f), t2(0.88f, 0.92f, 0.02f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(60.0f, 68.0f, std::sin(u * 3.14159265f));
            f32 baseDist = glm::length(camera.orbitTarget - camera.position);
            // Smooth 2-beat cinema focus pull: near foreground optic -> crisp MK18 receiver & M4 barrel!
            f32 pull = smooth01((u - 0.32f) / 0.22f);
            camera.focusDistance = std::max(0.75f, baseDist + glm::mix(-0.52f, -0.05f, pull));
        } else if (camMotionMode == "nextgen-jungle-monsoon") {
            // Tropical monsoon crane reveal: razor-thin vertical rain, glistening wet stone, puddles & golden sunbeams!
            f32 s = smooth01(u);
            camera.position = glm::mix(glm::vec3(-9.4f, -1.1f, -9.8f), glm::vec3(-1.8f, 3.0f, -3.2f), s)
                            + glm::vec3(0.0f, 0.35f * std::sin(u * 3.14159265f), 0.0f);
            camera.orbitTarget = glm::mix(glm::vec3(-22.0f, 2.2f, -24.0f), glm::vec3(-24.0f, 5.4f, -26.0f), s);
            camera.focalLengthMm = glm::mix(34.0f, 38.0f, s);
            camera.focusDistance = glm::mix(11.5f, 18.5f, s);
            f32 azR = glm::radians(172.0f + 50.0f * s), elR = glm::radians(28.0f + 10.0f * s);
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        } else if (camMotionMode == "nextgen-courtyard-caustics") {
            // Heroic sweep framing FULL emerald crystal torus knot + wide sunlit reflecting pool caustics + f/1.8 colonnade bokeh!
            f32 s = smooth01(u);
            camera.position = glm::mix(glm::vec3(3.8f, 2.05f, 6.2f), glm::vec3(-3.5f, 1.80f, 5.4f), s)
                            + glm::vec3(0.0f, 0.14f * std::sin(u * 3.14159265f), -0.45f * std::sin(u * 3.14159265f));
            camera.orbitTarget = glm::mix(glm::vec3(0.0f, 1.15f, -0.3f), glm::vec3(0.0f, 1.18f, -0.3f), s);
            camera.focalLengthMm = glm::mix(38.0f, 44.0f, std::sin(u * 3.14159265f));
            camera.focusDistance = std::max(2.5f, glm::length(camera.orbitTarget - camera.position) - 0.15f);
            f32 azR = glm::radians(-42.0f + 26.0f * s), elR = glm::radians(36.0f + 6.0f * std::sin(u * 3.14159265f));
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        } else if (camMotionMode == "photo-gems-macro") {
            // 56mm f/2.0 Luxury Macro Slider framing FULL Moissanite -> Round-Brilliant Diamond -> Colombian Emerald cleanly!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            f32 t = static_cast<f32>(f) / 30.0f;
            glm::vec3 p0(-0.92f, 0.48f, 1.32f), p1(0.02f, 0.50f, 1.12f), p2(0.90f, 0.48f, 1.30f);
            glm::vec3 t0(-0.42f, 0.26f, 0.14f), t1(0.00f, 0.32f, 0.00f), t2(0.45f, 0.26f, 0.14f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(54.0f, 60.0f, std::sin(u * 3.14159265f));
            camera.focusDistance = std::max(0.45f, glm::length(camera.orbitTarget - camera.position));
            scene.clearDynamicLights();
            glm::vec3 l1(-1.2f + 1.8f * s, 2.05f, 1.15f + 0.25f * std::sin(t * 1.6f));
            glm::vec3 l2( 1.2f - 1.5f * s, 1.95f, 0.95f - 0.20f * std::cos(t * 1.4f));
            scene.addSpotLight(l1, glm::normalize(glm::vec3(0.0f, 0.24f, 0.0f) - l1), glm::vec3(1.0f, 0.97f, 0.92f), 21000.0f, 16.0f, 34.0f, 0.03f, 12.0f);
            scene.addSpotLight(l2, glm::normalize(glm::vec3(0.0f, 0.24f, 0.0f) - l2), glm::vec3(0.86f, 0.93f, 1.0f), 16000.0f, 16.0f, 34.0f, 0.03f, 12.0f);
        } else if (camMotionMode == "photo-sponza-rain-arch") {
            // Diagonal open-courtyard glide: hardware ray-queried 3D storm rain pouring into atrium (0 indoor rain!) + splash crowns on mirror puddles!
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            camera.position = glm::vec3(
                glm::mix(5.6f, 1.2f, s),
                glm::mix(0.72f, 0.88f, s) + 0.04f * std::sin(u * 3.14159265f),
                glm::mix(2.15f, 1.55f, s));
            camera.orbitTarget = glm::vec3(
                glm::mix(-3.8f, -6.0f, s),
                glm::mix(1.65f, 1.50f, s),
                glm::mix(-2.05f, -1.85f, s));
            camera.focalLengthMm = glm::mix(38.0f, 44.0f, s);
            camera.focusDistance = glm::mix(5.2f, 4.2f, s);
            scene.clearDynamicLights();
            glm::vec3 tOff1, tCol1, tOff2, tCol2, tOff3, tCol3;
            f32 tMul1 = 1.0f, tRad1 = 0.16f, tMul2 = 1.0f, tRad2 = 0.16f, tMul3 = 1.0f, tRad3 = 0.16f;
            evalHaphazardFire(t, 2.3f, tOff1, tCol1, tMul1, tRad1);
            evalHaphazardFire(t, 4.7f, tOff2, tCol2, tMul2, tRad2);
            evalHaphazardFire(t, 8.1f, tOff3, tCol3, tMul3, tRad3);
            auto scaleTorch = [](f32 mul) { return std::clamp(0.72f + (mul - 0.38f) * 0.366f, 0.72f, 1.35f); };
            scene.addPointLight(glm::vec3(-1.2f, 2.6f, -3.4f) + tOff1 * 0.5f, glm::mix(glm::vec3(1.0f, 0.56f, 0.18f), tCol1, 0.45f), 26000.0f * scaleTorch(tMul1), 0.18f, 18.0f);
            scene.addPointLight(glm::vec3(-6.2f, 2.4f, -3.2f) + tOff2 * 0.5f, glm::mix(glm::vec3(1.0f, 0.48f, 0.14f), tCol2, 0.45f), 24000.0f * scaleTorch(tMul2), 0.18f, 18.0f);
            scene.addPointLight(glm::vec3(-8.8f, 1.8f,  0.0f) + tOff3 * 0.5f, glm::mix(glm::vec3(1.0f, 0.62f, 0.24f), tCol3, 0.45f), 22000.0f * scaleTorch(tMul3), 0.20f, 18.0f);
            scene.addPointLight(glm::vec3( 2.8f, 3.6f,  3.2f), glm::vec3(0.32f, 0.62f, 1.0f), 16000.0f, 0.22f, 18.0f);
        } else if (camMotionMode == "photo-brazier-closeup") {
            // Smooth heroic arc framing wet floor firelight -> gnarled charred wood brazier -> roaring 3D flames -> billowing smoke plume!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            f32 t = static_cast<f32>(f) / 30.0f;
            glm::vec3 p0(6.65f, 1.48f, -0.05f), p1(3.85f, 1.56f, -1.25f), p2(0.85f, 1.44f, -0.05f);
            glm::vec3 t0(3.15f, 1.62f,  2.30f), t1(3.30f, 1.68f,  2.30f), t2(3.55f, 1.60f,  2.30f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(36.0f, 40.0f, std::sin(u * 3.14159265f));
            camera.focusDistance = std::max(1.4f, glm::length(glm::vec3(3.4f, 1.38f, 2.35f) - camera.position));
            scene.clearDynamicLights();

            // Dual coupled haphazard firelight lobes on foreground hero brazier:
            // Lower core sits right inside the charred log bed (y=1.24m) so dish rim & logs cast dramatic moving shadows;
            // Upper leaping tongue whips wide above to throw chaotic golden flashes onto columns, arches & curtains!
            glm::vec3 coreOff, coreCol, tongueOff, tongueCol;
            f32 coreMul = 1.0f, coreRad = 0.05f, tongueMul = 1.0f, tongueRad = 0.08f;
            evalHaphazardFire(t, 0.7f, coreOff, coreCol, coreMul, coreRad);
            evalHaphazardFire(t, 3.1f, tongueOff, tongueCol, tongueMul, tongueRad);
            tongueOff.x *= 1.90f;
            tongueOff.z *= 1.90f;
            tongueOff.y = std::max(0.0f, tongueOff.y * 1.4f + 0.10f);
            f32 coupledTongue = std::clamp(coreMul * (0.35f + 0.90f * (tongueMul / 2.40f)), 0.14f, 2.50f);
            scene.addPointLight(glm::vec3(3.4f, 1.24f, 2.35f) + coreOff * 0.75f, coreCol, 15000.0f * coreMul, coreRad, 16.0f);
            scene.addPointLight(glm::vec3(3.4f, 1.62f, 2.35f) + tongueOff, tongueCol, 14000.0f * coupledTongue, 0.085f, 16.0f);

            // Out-of-phase haphazard firelight on the 3 background colonnade braziers
            const glm::vec3 bgBraziers[3] = {
                glm::vec3(-2.6f, 1.56f,  2.35f),
                glm::vec3( 3.4f, 1.56f, -2.35f),
                glm::vec3(-2.6f, 1.56f, -2.35f),
            };
            const f32 bgSeeds[3] = {1.9f, 3.7f, 5.3f};
            for (int bi = 0; bi < 3; ++bi) {
                glm::vec3 bOff, bCol;
                f32 bMul = 1.0f, bRad = 0.06f;
                evalHaphazardFire(t, bgSeeds[bi], bOff, bCol, bMul, bRad);
                scene.addPointLight(bgBraziers[bi] + bOff, bCol, 13500.0f * bMul, bRad, 16.0f);
            }
        } else if (camMotionMode == "photo-cars-rear-track") {
            // Crisp dark-studio rear-3/4 Charger R/T -> FULL Lancia Stratos Bertone wedge -> scarlet Lotus Seven!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            glm::vec3 p0(-2.4f, 0.92f, -4.8f), p1(-1.2f, 1.18f, 1.05f), p2(2.6f, 0.82f, 0.95f);
            glm::vec3 t0(-5.6f, 0.72f, -1.6f), t1( 0.0f, 0.64f, -3.35f), t2(5.5f, 0.56f, -1.55f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(44.0f, 50.0f, std::sin(u * 3.14159265f));
            camera.focusDistance = std::max(1.8f, glm::length(camera.orbitTarget - camera.position) - 0.85f);
        } else if (camMotionMode == "photo-firearms-barrel") {
            // Dramatic low diagonal 60mm macro: 2011 Pistol slide -> directly onto MK18 brass bolt, holo optic & FDE rail!
            f32 s = smooth01(u);
            f32 invS = 1.0f - s;
            glm::vec3 p0(-0.62f, 1.04f, 0.68f), p1(-0.18f, 1.09f, 1.06f), p2(0.48f, 1.06f, 0.78f);
            glm::vec3 t0(-1.02f, 0.96f, 0.12f), t1( 0.02f, 1.00f, -0.04f), t2(0.18f, 0.99f, -0.04f);
            camera.position = invS * invS * p0 + 2.0f * invS * s * p1 + s * s * p2;
            camera.orbitTarget = invS * invS * t0 + 2.0f * invS * s * t1 + s * s * t2;
            camera.focalLengthMm = glm::mix(58.0f, 64.0f, std::sin(u * 3.14159265f));
            camera.focusDistance = std::max(0.45f, glm::length(camera.orbitTarget - camera.position));
            scene.clearDynamicLights();
            glm::vec3 keyP(glm::mix(-1.8f, 1.6f, s), 2.15f, 0.85f);
            scene.addSpotLight(keyP, glm::normalize(camera.orbitTarget - keyP),
                               glm::vec3(1.0f, 0.88f, 0.72f), 24000.0f, 14.0f, 34.0f, 0.06f, 10.0f);
        } else if (camMotionMode == "photo-jungle-sunlit-rain") {
            // Descending canopy-to-temple-steps sunlit tropical rain sweep!
            f32 s = smooth01(u);
            camera.position = glm::mix(glm::vec3(2.2f, 5.8f, 1.8f), glm::vec3(-9.8f, -0.6f, -10.5f), s)
                            + glm::vec3(0.0f, 0.35f * std::sin(u * 3.14159265f), 0.0f);
            camera.orbitTarget = glm::mix(glm::vec3(-20.0f, 2.4f, -22.0f), glm::vec3(-22.5f, 4.2f, -24.5f), s);
            camera.focalLengthMm = glm::mix(32.0f, 38.0f, s);
            camera.focusDistance = std::max(6.0f, glm::length(camera.orbitTarget - camera.position) - 4.0f);
            f32 azR = glm::radians(148.0f + 34.0f * s), elR = glm::radians(28.0f + 6.0f * std::sin(u * 3.14159265f));
            scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        } else if (camMotionMode.rfind("glide:", 0) == 0) {
            glm::vec3 endP = basePos, endT = baseTarget;
            if (std::sscanf(camMotionMode.c_str() + 6, "%f,%f,%f:%f,%f,%f",
                            &endP.x, &endP.y, &endP.z, &endT.x, &endT.y, &endT.z) == 6) {
                camera.position = glm::mix(basePos, endP, ease);
                camera.orbitTarget = glm::mix(baseTarget, endT, ease);
            } else {
                camera.position = basePos;
                camera.orbitTarget = baseTarget;
            }
        } else if (camMotionMode == "static") {
            camera.position = basePos;
            camera.orbitTarget = baseTarget;
        } else if (activeSc == ShowcaseSceneId::SponzaBase || activeSc == ShowcaseSceneId::Sponza) {
            camera.position = basePos + glm::vec3(5.2f * ease, 0.30f * sway, 0.65f * sway);
            camera.orbitTarget = baseTarget + glm::vec3(1.8f * ease, 0.20f * sway, 0.0f);
        } else if (activeSc == ShowcaseSceneId::SponzaIvy) {
            camera.position = basePos + glm::vec3(0.45f * sway, -0.30f * ease, 0.30f * ease);
            camera.orbitTarget = baseTarget + glm::vec3(0.15f * sway, -0.10f * ease, 0.10f * ease);
        } else if (activeSc == ShowcaseSceneId::JungleRuins) {
            camera.position = basePos + glm::vec3(-2.2f * ease + 0.9f * sway, 0.45f * ease, -3.2f * ease);
            camera.orbitTarget = baseTarget + glm::vec3(0.0f, 0.35f * ease, 0.0f);
        } else {
            camera.orbitYawDeg = baseOrbitYaw + sway * 8.0f;
            camera.targetOrbitYawDeg = camera.orbitYawDeg;
            f32 ry = glm::radians(camera.orbitYawDeg);
            f32 rp = glm::radians(camera.orbitPitchDeg);
            camera.position = baseTarget + glm::vec3(
                camera.orbitDistance * std::cos(rp) * std::sin(ry),
                camera.orbitDistance * std::sin(rp),
                camera.orbitDistance * std::cos(rp) * std::cos(ry)
            );
            camera.orbitTarget = baseTarget;
        }

        if (!isSkinnedWalk && !isGameplayDemo && !scene.skeletons().empty()) {
            scene.stepAnimations(1.0f / 30.0f);
        }

        if (!explicitAngles) {
            glm::vec3 fwd = glm::normalize(camera.orbitTarget - camera.position);
            camera.yawDeg = glm::degrees(std::atan2(fwd.z, fwd.x));
            camera.pitchDeg = glm::degrees(std::asin(std::clamp(fwd.y, -0.99f, 0.99f)));
        }
        camera.updateBasis(m_width, m_height);

        f64 ms = stepFrame(f + 16, true);
        if (settings.dynamicResEnabled) {
            updateDynamicResolution(settings, ms);
        }
        sumGpuMs += ms;
        frameMsList.push_back(ms);
        if (csvFile) {
            f64 fps = (ms > 0.01) ? (1000.0 / ms) : 0.0;
            std::fprintf(csvFile, "%u,%.3f,%.1f\n", f, ms, fps);
        }
    }

    if (isCinemaMode || camMotionMode == "sun-sweep" || camMotionMode == "fast-light" || camMotionMode == "glass-throw" || camMotionMode == "glass-pile" || camMotionMode == "flashlight" || isNightFlash || isSkinnedWalk || isGameplayDemo || camMotionMode == "neon" || camMotionMode == "sunset-fire") {
        scene.environment().sunDir = savedSunDir;
        scene.environment().sunColor = savedSunColor;
        scene.environment().sunIntensity = savedSunIntensity;
        scene.environment().skyExposure = savedSkyExp;
        scene.environment().fogDensity = savedFogDensity;
        scene.environment().fogHeightFalloff = savedFogFalloff;
        scene.environment().godRayStrength = savedGodRay;
        scene.environment().hgG = savedHgG;
        camera.exposureCompensation = savedExpComp;
        camera.focalLengthMm = savedFocalMm;
        camera.fStop = savedFStop;
        camera.shutterSpeedInv = savedShutterInv;
        camera.focusDistance = savedFocusDist;
    }
    if (isCinemaMode || camMotionMode == "fast-light" || camMotionMode == "flashlight" || isNightFlash || camMotionMode == "neon" || camMotionMode == "skinned-neon" || camMotionMode == "character-neon" || camMotionMode == "sunset-fire" || camMotionMode == "gameplay-night") {
        scene.clearDynamicLights();
    }
    if (camMotionMode == "glass-throw" || camMotionMode == "glass-pile" || camMotionMode == "cinema-glass-hero" || isGameplayDemo) {
        scene.clearDynamicProjectiles();
    }
    scene.clearLightFixtures();
    camera.position = basePos;
    camera.orbitTarget = baseTarget;
    camera.orbitYawDeg = baseOrbitYaw;

    int writerRc = frameWriter.close();
    if (csvFile) std::fclose(csvFile);
    vmaDestroyBuffer(m_ctx.allocator(), readbackBuf, readbackAlloc);
    const f64 wallSec = std::chrono::duration<f64>(std::chrono::steady_clock::now() - wallT0).count();
    if (writerRc != 0 || frameWriter.writeError) {
        AETHER_ERROR("Video", "Video encoder pipe exited with rc=%d (writeError=%d) for %s", writerRc, frameWriter.writeError ? 1 : 0, outRawPath.c_str());
        return false;
    }

    const f64 wallMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - recordWallT0).count();
    if (camMotionMode == "sandbox-parkour") {
        printSandboxCourseScorecard(sbState, frames, wallMs);
    }

    f64 denom = static_cast<f64>(std::max(1u, frames));
    f64 avgMs = sumGpuMs / denom;
    f64 avgFps = (avgMs > 0.01) ? (1000.0 / avgMs) : 0.0;
    std::vector<f64> sortedMs = frameMsList;
    std::sort(sortedMs.begin(), sortedMs.end());
    f64 minMs = sortedMs.empty() ? 0.0 : sortedMs.front();
    f64 maxMs = sortedMs.empty() ? 0.0 : sortedMs.back();
    f64 p95Ms = sortedMs.empty() ? 0.0 : sortedMs[std::min(sortedMs.size() - 1, static_cast<std::size_t>(sortedMs.size() * 0.95))];
    f64 p99Ms = sortedMs.empty() ? 0.0 : sortedMs[std::min(sortedMs.size() - 1, static_cast<std::size_t>(sortedMs.size() * 0.99))];

    AETHER_INFO("Video", "Recorded %u real (%u output) frames [%s] in %.2f s wall (%ux%u -> %ux%u, scale=%.2f%s%s) -> %s",
        frames, rawFramesWritten, camMotionMode.c_str(), wallSec, m_renderWidth, m_renderHeight, m_outputLDR.width, m_outputLDR.height,
        m_activeRenderScale, m_dlssFGActiveThisFrame ? ", DLSS-FG 2x" : "", isVideoPipe ? ", NVENC" : "", outRawPath.c_str());
    if (m_dlssFGActiveThisFrame) {
        AETHER_INFO("Video", "  GPU Frame: avg=%.3f ms (%.1f real FPS -> %.1f FPS w/ DLSS-G 2x) | min=%.3f ms | p95=%.3f ms (%.1f FPS) | max=%.3f ms",
            avgMs, avgFps, avgFps * 2.0, minMs, p95Ms, (p95Ms > 0.01 ? 1000.0 / p95Ms : 0.0), maxMs);
    } else {
        AETHER_INFO("Video", "  GPU Frame: avg=%.3f ms (%.1f FPS) | min=%.3f ms | p95=%.3f ms (%.1f FPS) | p99=%.3f ms | max=%.3f ms",
            avgMs, avgFps, minMs, p95Ms, (p95Ms > 0.01 ? 1000.0 / p95Ms : 0.0), p99Ms, maxMs);
    }
    for (std::size_t pi = 0; pi < sumPassMs.size(); ++pi) {
        AETHER_INFO("Video", "    %-16s : %.3f ms", passNames[pi].c_str(), sumPassMs[pi] / denom);
    }
    return true;
}

bool Renderer::captureOutputPNG(const std::string& outPngPath) {
    vkDeviceWaitIdle(m_ctx.device());
    return saveImageToPNG(m_ctx, m_outputLDR, outPngPath);
}


} // namespace aether
