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
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace aether {

bool Renderer::renderHeadlessToPNG(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                                   u32 totalSamples, const std::string& outPngPath) {
    if (std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }
    syncSceneResources(scene);
    resetCacheAndExposure(camera.computeManualEV100());
    camera.updateBasis(m_renderWidth, m_renderHeight);

    u32 samplesPerPass = settings.restirDIEnabled ? 1u : std::min(4u, std::max(1u, totalSamples));
    // Reference batches must be equal-sized and total exactly the requested spp.
    if (settings.offlineReference)
        while (totalSamples % samplesPerPass != 0u) --samplesPerPass;
    u32 passes = std::max(1u, (totalSamples + samplesPerPass - 1) / samplesPerPass);

    RendererSettings passSettings = settings;
    passSettings.spp = samplesPerPass;
    m_dlssActiveThisFrame = false;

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
        camera.updateBasis(m_renderWidth, m_renderHeight);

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
    AETHER_INFO("Benchmark", "=== Zorah Real-Time 1-SPP Frame Profile (%ux%u internal -> %ux%u output, scale=%.2f, avg of %u frames) ===",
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
    if (camMotionMode == "glass-throw" || isGameplayDemo) {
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
            gpStart = glm::vec3(-11.8f, -2.2f, -12.4f);
            gpYaw = glm::radians(-135.0f);
        }
        charCtrl.useActiveRagdoll = (camMotionMode == "ragdoll-sponza" || camMotionMode == "cybr-motion-gameplay" || camMotionMode == "sandbox-parkour");
        // Sandbox-Parkour runs Phase 3 V3 Pure Procedural-IK -> Zero-Root (0.0 N / 0.0 Nm) RL (configurable in sandbox_course.json)!
        charCtrl.useZeroRootPolicy = (camMotionMode == "sandbox-parkour") ? sbCfg.useZeroRoot : false;
        charCtrl.spawnOrAttach(scene, gpStart, gpYaw);
        if (camMotionMode == "gameplay-sponza") {
            charCtrl.camYawRad = glm::radians(60.0f); // start front-3/4 to frame wave emote, then swing behind shoulder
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
            charCtrl.camYawRad = gpYaw + glm::radians(16.0f);
            charCtrl.camPitchRad = 0.03f;
            charCtrl.springArmDist = 3.10f;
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
    if (camMotionMode == "neon" || camMotionMode == "skinned-neon" || camMotionMode == "character-neon") {
        // Real 3D physical stage spotlights, anodized neon light bars & floor uplight trough (rich saturated AgX emissive cores)
        neonSpotA = scene.spawnSpotlightFixture(glm::vec3(2.2f, 5.4f, -3.4f), glm::normalize(glm::vec3(-2.8f, 0.6f, 2.2f) - glm::vec3(2.2f, 5.4f, -3.4f)), glm::vec3(0.06f, 0.92f, 1.0f), 14000.0f);
        neonSpotB = scene.spawnSpotlightFixture(glm::vec3(-1.6f, 5.4f, 3.4f), glm::normalize(glm::vec3(2.0f, 0.6f, -2.2f) - glm::vec3(-1.6f, 5.4f, 3.4f)), glm::vec3(1.0f, 0.10f, 0.68f), 14000.0f);
        scene.spawnNeonTubeFixture(glm::vec3(2.8f, 2.2f, 2.85f),  glm::vec3(0.0f, 1.0f, 0.0f), 2.1f, 0.045f, glm::vec3(1.0f, 0.12f, 0.58f), 9500.0f);
        scene.spawnNeonTubeFixture(glm::vec3(-1.4f, 2.2f, -2.85f),glm::vec3(0.0f, 1.0f, 0.0f), 2.1f, 0.045f, glm::vec3(0.05f, 0.88f, 1.0f), 9500.0f);
        // Horizontal amber architectural floor uplight bar tucked cleanly at the base of the far lion-head relief
        scene.spawnNeonTubeFixture(glm::vec3(-9.35f, 0.14f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), 1.8f, 0.048f, glm::vec3(1.0f, 0.55f, 0.06f), 8500.0f);
        // Horizontal UV neon bar mounted cleanly along the upper balcony arch lintel behind the ivy
        scene.spawnNeonTubeFixture(glm::vec3(-4.2f, 5.55f, 0.0f), glm::vec3(0.0f, 0.0f, 1.0f), 2.4f, 0.042f, glm::vec3(0.55f, 0.18f, 1.0f), 8000.0f);
    } else if (camMotionMode == "sunset-fire" || camMotionMode == "character-sunset") {
        // 4 grounded medieval wrought-iron standing fire braziers resting solidly on the stone tiles along both colonnades
        scene.spawnFireBrazierFixture(glm::vec3(3.4f, 0.0f, 2.35f),  glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
        scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, 2.35f), glm::vec3(1.0f, 0.36f, 0.06f), 6500.0f);
        scene.spawnFireBrazierFixture(glm::vec3(3.4f, 0.0f, -2.35f), glm::vec3(1.0f, 0.34f, 0.05f), 6500.0f);
        scene.spawnFireBrazierFixture(glm::vec3(-2.6f, 0.0f, -2.35f),glm::vec3(1.0f, 0.32f, 0.04f), 6500.0f);
    } else if (camMotionMode == "flash-wide") {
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
    }
    syncSceneResources(scene);
    resetCacheAndExposure(camera.computeManualEV100());

    std::filesystem::path rawP(outRawPath);
    if (rawP.has_parent_path()) {
        std::filesystem::create_directories(rawP.parent_path());
    }
    std::string extLower = rawP.extension().string();
    for (char& ch : extLower) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    const bool isMp4Pipe = (extLower == ".mp4" || extLower == ".mkv" || extLower == ".mov");
    bool usedNvenc = false;
    std::string ffmpegLogPath = outRawPath + ".ffmpeg.log";
    std::FILE* rawFile = nullptr;
    if (isMp4Pipe) {
        const u32 pipeFps = (settings.dlssFrameGenEnabled && m_dlss.isFGAvailable()) ? 60u : 30u;
#ifdef _WIN32
        usedNvenc = (std::system("ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=256x144:d=0.04 -c:v h264_nvenc -f null - >nul 2>nul") == 0);
#else
        usedNvenc = (std::system("ffmpeg -hide_banner -loglevel error -f lavfi -i color=c=black:s=256x144:d=0.04 -c:v h264_nvenc -f null - >/dev/null 2>&1") == 0);
#endif
        std::string ffCmd = "ffmpeg -y -hide_banner -loglevel error "
                            "-f rawvideo -pixel_format rgba -video_size " +
                            std::to_string(m_outputLDR.width) + "x" + std::to_string(m_outputLDR.height) +
                            " -framerate " + std::to_string(pipeFps) + " -i - " +
                            (usedNvenc
                                ? "-c:v h264_nvenc -preset p4 -rc vbr -cq 19 -b:v 0 "
                                : "-c:v libx264 -preset fast -crf 18 ") +
                            "-pix_fmt yuv420p -movflags +faststart \"" + outRawPath + "\" 2>\"" + ffmpegLogPath + "\"";
#ifdef _WIN32
        rawFile = _popen(ffCmd.c_str(), "wb");
#else
        rawFile = popen(ffCmd.c_str(), "w");
#endif
        if (!rawFile) {
            AETHER_ERROR("Video", "Failed to open direct ffmpeg MP4 pipe for: %s", outRawPath.c_str());
            return false;
        }
        AETHER_INFO("Video", "Streaming direct RGBA -> %s MP4 pipe (%ux%u @ %u fps, 0 GB temp raw) -> %s",
                    usedNvenc ? "GPU h264_nvenc" : "CPU libx264",
                    m_outputLDR.width, m_outputLDR.height, pipeFps, outRawPath.c_str());
    } else {
        rawFile = std::fopen(outRawPath.c_str(), "wb");
        if (!rawFile) {
            AETHER_ERROR("Video", "Failed to open raw output file: %s", outRawPath.c_str());
            return false;
        }
    }
    std::string csvPath = outRawPath + ".csv";
    std::FILE* csvFile = std::fopen(csvPath.c_str(), "w");
    if (csvFile) {
        std::fprintf(csvFile, "frame,gpu_ms,fps\n");
    }

    const bool isRgba16f = (m_outputLDR.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    const u32 bpp = isRgba16f ? 8u : 4u;
    const u32 pxCount = m_outputLDR.width * m_outputLDR.height;
    VkDeviceSize byteSize = static_cast<VkDeviceSize>(pxCount) * bpp;
    std::vector<u8> rgba8Scratch(isRgba16f ? static_cast<std::size_t>(pxCount) * 4u : 0u);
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

    const glm::vec3 basePos = camera.position;
    const glm::vec3 baseTarget = camera.orbitTarget;
    const f32 baseOrbitYaw = camera.orbitYawDeg;
    const ShowcaseSceneId activeSc = scene.activeShowcase();
    std::vector<f64> sumPassMs;
    std::vector<std::string> passNames;
    std::vector<f64> frameMsList;
    frameMsList.reserve(frames);
    RendererSettings runSettings = settings;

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
            auto writeGpuImageToRaw = [&](GpuImage& img) {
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
                    std::fwrite(rgba8Scratch.data(), 1, rgba8Scratch.size(), rawFile);
                } else {
                    std::fwrite(allocInfo.pMappedData, 1, static_cast<std::size_t>(byteSize), rawFile);
                }
            };
            if (m_dlssFGActiveThisFrame && m_dlssFGHasValidInterp) {
                writeGpuImageToRaw(m_dlssgInterp);
            }
            writeGpuImageToRaw(m_outputLDR);
        }

        ++m_frameIndex;
        return frameGpuMs;
    };

    const glm::vec3 savedSunDir = scene.environment().sunDir;
    const glm::vec3 savedSunColor = scene.environment().sunColor;
    const f32 savedSunIntensity = scene.environment().sunIntensity;
    const f32 savedSkyExp = scene.environment().skyExposure;
    const f32 savedFogDensity = scene.environment().fogDensity;
    const f32 savedGodRay = scene.environment().godRayStrength;
    const bool isNightFlash = (camMotionMode == "flash-narrow" || camMotionMode == "flash-zoom" || camMotionMode == "flash-wide");
    if (camMotionMode == "sun-sweep") {
        f32 azR = glm::radians(-65.0f), elR = glm::radians(34.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.78f, 0.50f);
        scene.environment().sunIntensity = 76000.0f;
    } else if (camMotionMode == "glass-throw") {
        // High golden diagonal sun flooding Sponza's stone floor so bouncing glass balls catch bright caustics & reflections
        f32 azR = glm::radians(25.0f), elR = glm::radians(58.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.94f, 0.85f);
        scene.environment().sunIntensity = 98000.0f;
    } else if (camMotionMode == "flashlight") {
        // Moonlit twilight Sponza: dim cool moonlight so dynamic flashlight + moving fire torches drive live shadows & multi-bounce GI
        f32 azR = glm::radians(-35.0f), elR = glm::radians(46.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(0.48f, 0.65f, 1.0f);
        scene.environment().sunIntensity = 4200.0f;
        scene.environment().skyExposure = 0.045f;
        runSettings.flashlightEnabled = true;
    } else if (camMotionMode == "neon" || camMotionMode == "skinned-neon" || camMotionMode == "character-neon") {
        // Cyberpunk Neon Midnight Sponza: pitch-dark indigo night + crossing volumetric cyan/magenta spotlights & neon colonnade tubes
        scene.environment().sunDir = glm::normalize(glm::vec3(-0.25f, 0.78f, -0.57f));
        scene.environment().sunColor = glm::vec3(0.32f, 0.45f, 0.95f);
        scene.environment().sunIntensity = 1200.0f;
        scene.environment().skyExposure = 0.008f;
        scene.environment().fogDensity = std::max(savedFogDensity, 0.036f);
        scene.environment().godRayStrength = std::max(savedGodRay, 1.0f);
        runSettings.volumetricEnabled = true;
        runSettings.flashlightEnabled = false;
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
        // Low 14-deg molten golden-hour sunset cutting through arches + flickering warm courtyard fire braziers
        f32 azR = glm::radians(-24.0f), elR = glm::radians(16.0f);
        scene.environment().sunDir = glm::normalize(glm::vec3(std::cos(elR) * std::cos(azR), std::sin(elR), std::cos(elR) * std::sin(azR)));
        scene.environment().sunColor = glm::vec3(1.0f, 0.52f, 0.20f);
        scene.environment().sunIntensity = 135000.0f;
        scene.environment().skyExposure = 0.35f;
        scene.environment().fogDensity = std::max(savedFogDensity, 0.032f);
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

    // Warm up 16 real-time frames at stationary hero pose so NRC & temporal reservoirs initialize cleanly
    camera.updateBasis(m_renderWidth, m_renderHeight);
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
            // Physical warm morning/evening -> crisp midday color & intensity
            f32 noonT = std::clamp((elDeg - 34.0f) / 36.0f, 0.0f, 1.0f);
            scene.environment().sunColor = glm::mix(glm::vec3(1.0f, 0.76f, 0.48f), glm::vec3(1.0f, 0.96f, 0.90f), noonT);
            scene.environment().sunIntensity = glm::mix(76000.0f, 104000.0f, noonT);
            // Gentle slow courtyard dolly so shadows + GI sweep dramatically across curtains, arches & floor
            f32 s = smooth01(u);
            camera.position = basePos + glm::vec3(-2.4f * s, 0.35f * std::sin(u * 3.14159265f), 0.75f * std::sin(u * 3.14159265f));
            camera.orbitTarget = baseTarget + glm::vec3(-0.8f * s, 0.55f * std::sin(u * 3.14159265f), -0.35f * std::sin(u * 3.14159265f));
        } else if (camMotionMode == "balcony") {
            // 2nd-floor colonnade balcony walkthrough + leaning over stone railing looking down into courtyard
            // Stays cleanly along the balustrade gap (x: 6.2 -> -2.6, z: -3.95 -> -2.85) with zero column occlusion
            f32 s = smooth01(u);
            f32 walkX = 6.2f - 8.8f * s;
            f32 leanZ = -3.95f + 1.10f * std::sin(u * 3.14159265f);
            f32 bobY  = 0.028f * std::sin(u * 2.0f * 3.14159265f * 8.0f);
            camera.position = glm::vec3(walkX, 6.90f + bobY, leanZ);
            // Sweep look target smoothly across the courtyard floor, opposite curtains, and sunlit upper arches
            f32 lookX = glm::mix(0.4f, -3.2f, s) + 1.6f * std::sin(u * 6.2831853f);
            f32 lookY = glm::mix(3.4f, 2.0f, std::sin(u * 3.14159265f)) + 0.6f * s;
            f32 lookZ = glm::mix(2.6f, 2.0f, s);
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
        } else if (camMotionMode == "neon") {
            // Cyberpunk Neon Sponza: smooth courtyard dolly through crossing cyan/magenta volumetric spotlight shafts + physical housings
            f32 s = smooth01(u);
            f32 t = static_cast<f32>(f) / 30.0f;
            camera.position = basePos + glm::vec3(-5.2f * s, 0.25f * std::sin(u * 3.14159265f), 0.75f * std::sin(u * 6.2831853f));
            camera.orbitTarget = baseTarget + glm::vec3(-1.2f * s, 0.45f * std::sin(u * 3.14159265f), -0.65f * std::sin(u * 6.2831853f));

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
            // Authentic first-person player walkthrough: WASD walk/strafe + mouse look-around + natural footstep bob
            f32 fwdDist = 0.0f;
            f32 strafe  = 0.0f;
            f32 lookYawDeg   = 0.0f;
            f32 lookPitchDeg = 2.0f;
            f32 moveSpeed = 1.0f;

            if (u < 0.32f) {
                f32 s = smooth01(u / 0.32f);
                fwdDist = 5.2f * s;
                strafe  = 0.85f * s;
                lookYawDeg = -34.0f * std::sin(s * 3.14159265f * 0.85f);
                lookPitchDeg = 2.0f + 7.0f * s;
            } else if (u < 0.56f) {
                f32 s = smooth01((u - 0.32f) / 0.24f);
                fwdDist = 5.2f + 1.6f * s;
                strafe  = 0.85f - 0.35f * s;
                lookYawDeg = -30.0f + 72.0f * s;
                lookPitchDeg = 9.0f + 17.0f * std::sin(s * 3.14159265f);
                moveSpeed = 0.45f;
            } else if (u < 0.80f) {
                f32 s = smooth01((u - 0.56f) / 0.24f);
                fwdDist = 6.8f + 3.4f * s;
                strafe  = 0.50f - 1.55f * s;
                lookYawDeg = 42.0f * (1.0f - s) - 10.0f * std::sin(s * 3.14159265f);
                lookPitchDeg = 9.0f - 7.0f * s;
                moveSpeed = 1.05f;
            } else {
                f32 s = smooth01((u - 0.80f) / 0.20f);
                fwdDist = 10.2f - 1.6f * s;
                strafe  = -1.05f + 0.95f * s;
                lookYawDeg = 148.0f * s;
                lookPitchDeg = 2.0f + 5.0f * std::sin(s * 3.14159265f);
                moveSpeed = 0.75f;
            }
            f32 headBob = 0.042f * moveSpeed * std::sin(u * 2.0f * 3.14159265f * 9.0f);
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
                    // Swing smoothly from front-3/4 (+60 deg) around behind right shoulder (-90 deg) during Wave emote
                    inp.lookDeltaYawDeg = 150.0f / 39.0f;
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
                    // Live First-Person toggle: walk & look across sunlit curtains/arches while tossing crystal orbs
                    if (f == 160) inp.toggleFirstPerson = true;
                    inp.moveForward = 0.85f;
                    inp.lookDeltaYawDeg = 1.45f * std::sin((t - 5.33f) * 4.2f);
                    inp.lookDeltaPitchDeg = -0.25f * std::cos((t - 5.33f) * 3.5f);
                    if (f == 176 || f == 190) throwOrb(3 + (f - 176) / 14);
                } else {
                    // Return to 3rd-Person, slow to Idle & subtle heroic camera glide
                    if (f == 202) inp.toggleFirstPerson = true;
                    inp.moveForward = (t < 7.20f) ? 0.45f : 0.0f;
                    inp.lookDeltaYawDeg = -0.95f;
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
                    // Gently pan camera behind right shoulder framing character + towering sunlit Mayan pyramid ahead
                    inp.lookDeltaYawDeg = 18.0f / 34.0f;
                } else if (t < 3.15f) {
                    inp.moveForward = 1.0f;
                    inp.moveRight = 0.24f * std::sin((t - 1.15f) * 2.8f);
                    inp.lookDeltaYawDeg = 0.22f * std::sin((t - 1.15f) * 2.4f);
                } else if (t < 5.35f) {
                    inp.moveForward = 1.0f;
                    inp.sprint = true;
                    if (f == 106 || f == 142) inp.jumpPressed = true;
                    if (f == 124 || f == 134 || f == 152) throwOrb((f - 124) / 10);
                } else {
                    inp.moveForward = (t < 5.90f) ? 0.45f : 0.0f;
                    inp.lookDeltaYawDeg = -0.85f;
                    inp.lookDeltaPitchDeg = -0.22f; // tilt slightly upward toward towering Mayan pyramid & canopy
                }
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
        camera.updateBasis(m_renderWidth, m_renderHeight);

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

    if (camMotionMode == "sun-sweep" || camMotionMode == "glass-throw" || camMotionMode == "flashlight" || isNightFlash || isSkinnedWalk || isGameplayDemo || camMotionMode == "neon" || camMotionMode == "sunset-fire") {
        scene.environment().sunDir = savedSunDir;
        scene.environment().sunColor = savedSunColor;
        scene.environment().sunIntensity = savedSunIntensity;
        scene.environment().skyExposure = savedSkyExp;
        scene.environment().fogDensity = savedFogDensity;
        scene.environment().godRayStrength = savedGodRay;
    }
    if (camMotionMode == "flashlight" || isNightFlash || camMotionMode == "neon" || camMotionMode == "skinned-neon" || camMotionMode == "character-neon" || camMotionMode == "sunset-fire" || camMotionMode == "gameplay-night") {
        scene.clearDynamicLights();
    }
    if (camMotionMode == "glass-throw" || isGameplayDemo) {
        scene.clearDynamicProjectiles();
    }

    bool outputOk = true;
    if (isMp4Pipe) {
        std::fflush(rawFile);
#ifdef _WIN32
        int rc = _pclose(rawFile);
#else
        int rc = pclose(rawFile);
#endif
        std::error_code ec;
        if (rc != 0 || !std::filesystem::exists(outRawPath, ec) || std::filesystem::file_size(outRawPath, ec) == 0) {
            AETHER_ERROR("Video", "Direct ffmpeg MP4 pipe exited with code %d (see %s)", rc, ffmpegLogPath.c_str());
            outputOk = false;
        } else {
            std::filesystem::remove(ffmpegLogPath, ec);
        }
    } else {
        std::fclose(rawFile);
    }
    if (csvFile) std::fclose(csvFile);
    vmaDestroyBuffer(m_ctx.allocator(), readbackBuf, readbackAlloc);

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

    AETHER_INFO("Video", "Recorded %u 1-SPP real-time frames [%s] (%ux%u internal -> %ux%u output, scale=%.2f%s%s) in %.2f s wall (%.1f end-to-end FPS) -> %s",
        frames, camMotionMode.c_str(), m_renderWidth, m_renderHeight, m_outputLDR.width, m_outputLDR.height, m_activeRenderScale,
        m_dlssFGActiveThisFrame ? ", DLSS-FG 2x" : "",
        isMp4Pipe ? (usedNvenc ? ", NVENC MP4" : ", x264 MP4") : ", RAW",
        wallMs * 0.001, (wallMs > 1.0 ? (static_cast<f64>(frames) * 1000.0 / wallMs) : 0.0),
        outRawPath.c_str());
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
    return outputOk;
}

bool Renderer::captureOutputPNG(const std::string& outPngPath) {
    vkDeviceWaitIdle(m_ctx.device());
    return saveImageToPNG(m_ctx, m_outputLDR, outPngPath);
}


} // namespace aether
