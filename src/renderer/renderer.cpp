#include "core/engine_config.hpp"
#include "editor/studio_theme.hpp"
#include "renderer/renderer.hpp"
#include "gameplay/character_controller.hpp"
#include "physics/physics.hpp"
#include "core/log.hpp"

#include <stb_image.h>
#include <stb_dxt.h>
#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>

namespace aether {

bool Renderer::runShaderCompileSelfTest() {
    ShaderCompiler compiler;
    struct TestJob {
        const char* name;
        VkShaderStageFlagBits stage;
        bool enableSer = false;
        const char* tag = "";
        std::size_t wordCount = 0;
        std::string err;
        bool ok = false;
    };
    std::vector<TestJob> jobs = {
        {"gbuffer.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"restir_di.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"marine_sky.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"pathtrace_spec.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"pathtrace.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"pathtrace_ref.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"agent_view.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"volumetrics.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"vol_inject.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"vol_integrate.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"vol_pyro_rt.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"restir_gi.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"cache_resolve.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"temporal.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"atrous.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"auto_exposure.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"particles_sim.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"fire_fluid.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"pyro_cdf.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"water_wave.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"scene_fx_prep.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"dof_bokeh.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"bloom_down.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"bloom_up.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"tonemap.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"dlss_prep.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"deform.comp", VK_SHADER_STAGE_COMPUTE_BIT},
        {"gbuffer.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR, false, " [base]"},
        {"pathtrace_spec.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR, false, " [base]"},
        {"pathtrace_gi.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR, false, " [base]"},
        {"gbuffer.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR, true, " [SER]"},
        {"pathtrace_spec.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR, true, " [SER]"},
        {"pathtrace_gi.rgen", VK_SHADER_STAGE_RAYGEN_BIT_KHR, true, " [SER]"},
    };

    std::atomic<std::size_t> nextIdx{0};
    const u32 nThreads = std::max(1u, std::min<u32>(static_cast<u32>(jobs.size()), std::thread::hardware_concurrency()));
    std::vector<std::thread> workers;
    workers.reserve(nThreads);
    for (u32 ti = 0; ti < nThreads; ++ti) {
        workers.emplace_back([&]() {
            for (;;) {
                std::size_t idx = nextIdx.fetch_add(1);
                if (idx >= jobs.size()) break;
                std::vector<u32> spv;
                jobs[idx].ok = compiler.compileToSpirv(jobs[idx].name, jobs[idx].stage, spv, jobs[idx].err, jobs[idx].enableSer);
                jobs[idx].wordCount = spv.size();
            }
        });
    }
    for (auto& w : workers) w.join();

    bool allOk = true;
    for (const auto& jb : jobs) {
        if (!jb.ok) {
            AETHER_ERROR("SelfTest", "Shader %s%s failed: %s", jb.name, jb.tag, jb.err.c_str());
            allOk = false;
        } else {
            const std::string display = std::string(jb.name) + jb.tag;
            AETHER_INFO("SelfTest", "Shader %-25s compiled (%zu SPIR-V words)", display.c_str(), jb.wordCount);
        }
    }
    return allOk;
}

bool Renderer::init(GLFWwindow* window, u32 width, u32 height, bool headless, bool enableDlss,
                    std::future<void>* pendingNgx, float initialScale) {
    m_window = window;
    m_headless = headless;
    m_width = std::max(64u, width);
    m_height = std::max(64u, height);

    if (!m_ctx.init(window, headless, enableDlss)) return false;
    m_maxBindlessTextures = m_ctx.maxBindlessTextures();
    auto envOff = [](const char* k) -> bool {
        const char* v = aether::envCStr(k);
        return v && v[0] == '1';
    };
    if (envOff("AETHER_COMPUTE_RT")) {
        m_useRtGbuf = false;
        m_useRtSpec = false;
        m_useRtGi   = false;
    }
    if (envOff("AETHER_DISABLE_RT_GBUF")) m_useRtGbuf = false;
    if (envOff("AETHER_DISABLE_RT_SPEC")) m_useRtSpec = false;
    if (envOff("AETHER_DISABLE_RT_GI"))   m_useRtGi   = false;

    if (!headless) {
        if (!m_swapchain.init(m_ctx, m_width, m_height)) return false;
        m_width = m_swapchain.extent().width;
        m_height = m_swapchain.extent().height;
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.maxLod = 12.0f;
    sci.maxAnisotropy = 16.0f;
    sci.anisotropyEnable = VK_TRUE;
    AETHER_CHECK_VK(vkCreateSampler(m_ctx.device(), &sci, nullptr, &m_linearSampler));

    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;
    sci.anisotropyEnable = VK_FALSE;
    AETHER_CHECK_VK(vkCreateSampler(m_ctx.device(), &sci, nullptr, &m_clampSampler));

    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    AETHER_CHECK_VK(vkCreateSampler(m_ctx.device(), &sci, nullptr, &m_envSampler));

    {
        const u16 zeroHalf[4] = {0, 0, 0, floatToHalfBits(1.0f)};
        m_defaultEnvMap = uploadTextureRGBA16F(m_ctx, 1, 1, zeroHalf);
    }

    m_materialCap = {128u, 128u};
    m_instanceCap = {512u, 512u};
    m_instanceSlotSynced = {false, false};
    m_emissiveCap = {2048u, 2048u};
    for (u32 s = 0; s < 2u; ++s) {
        m_materialUpload[s].source.clear();
        m_materialSSBO[s] = createBuffer(m_ctx, m_materialCap[s] * sizeof(MaterialGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_emissiveSSBO[s] = createBuffer(m_ctx, m_emissiveCap[s] * sizeof(EmissiveTriGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_cameraUBO[s] = createBuffer(m_ctx, sizeof(CameraUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_settingsUBO[s] = createBuffer(m_ctx, sizeof(RenderSettingsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_instanceSSBO[s] = createBuffer(m_ctx, m_instanceCap[s] * sizeof(InstanceGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_dynamicLightSSBO[s] = createBuffer(m_ctx, MAX_DYNAMIC_LIGHTS * sizeof(DynamicLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_particleEmitterSSBO[s] = createBuffer(m_ctx, (MAX_PARTICLE_EMITTERS + TireTraces::words) * sizeof(ParticleEmitterGPU),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        m_fxSimStateSSBO[s] = createBuffer(m_ctx, sizeof(FxSimStateGPU),
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, true);
        if (m_fxSimStateSSBO[s].mapped) {
            FxSimStateGPU initFx{};
            std::memcpy(m_fxSimStateSSBO[s].mapped, &initFx, sizeof(FxSimStateGPU));
            vmaFlushAllocation(m_ctx.allocator(), m_fxSimStateSSBO[s].allocation, 0, sizeof(FxSimStateGPU));
        }
    }

    m_radianceCacheSSBO = createBuffer(m_ctx, RADIANCE_CACHE_SIZE * sizeof(RadianceCacheCellGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    // Preserve the exposure prefix for readback and shader-only reloads.
    static_assert(sizeof(ExposureStateGPU) == 16);
    const auto exposureBytes = sizeof(ExposureStateGPU) + (referenceFrameWork ? 0 : sizeof(glm::vec4));
    m_exposureSSBO = createBuffer(m_ctx, exposureBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    m_particleSSBO = createBuffer(m_ctx, GPU_PARTICLE_COUNT * sizeof(ParticleGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_projParticleSSBO = createBuffer(m_ctx, GPU_PARTICLE_COUNT * sizeof(ProjectedParticleGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_pyroEmissiveCdfSSBO = createBuffer(m_ctx, sizeof(PyroEmissiveCdfBufferGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);

    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, m_pyroEmissiveCdfSSBO.buffer, 0, m_pyroEmissiveCdfSSBO.size, 0);
    });

    resetCacheAndExposure(13.5f);

    if (!createDescriptorsAndPipelines()) return false;
    createResolutionImages(m_width, m_height, initialScale);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = m_ctx.commandPool();
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2;
    AETHER_CHECK_VK(vkAllocateCommandBuffers(m_ctx.device(), &cbai, m_cmds.data()));

    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (u32 s = 0; s < 2u; ++s) {
        AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &semInfo, nullptr, &m_imgAvailSems[s]));
    }
    if(!headless) {
        cbai.commandBufferCount = 1;
        AETHER_CHECK_VK(vkAllocateCommandBuffers(m_ctx.device(), &cbai, &m_realCmd));
        AETHER_CHECK_VK(vkAllocateCommandBuffers(m_ctx.device(), &cbai, &m_halfCmd));
        AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &semInfo, nullptr, &m_realAvailable));
        AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &semInfo, nullptr, &m_fgHalfSem));
        VkFenceCreateInfo halfFenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        AETHER_CHECK_VK(vkCreateFence(m_ctx.device(), &halfFenceInfo, nullptr, &m_fgHalfFence));
    }
    recreateSwapchainSemaphores();

    if (!headless && m_ctx.supportsLowLatency2()) {
        VkSemaphoreTypeCreateInfo tlInfo{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        tlInfo.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        tlInfo.initialValue = 0;
        VkSemaphoreCreateInfo tlSemInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        tlSemInfo.pNext = &tlInfo;
        AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &tlSemInfo, nullptr, &m_reflexSleepSem));
        m_reflexModeDirty = true;
    }

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for (u32 s = 0; s < 2u; ++s) {
        AETHER_CHECK_VK(vkCreateFence(m_ctx.device(), &fenceInfo, nullptr, &m_inFlightFences[s]));
    }

    if (!headless && window) {
        VkDescriptorPoolSize poolSizes[] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 128}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
        dpci.maxSets = 128;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = poolSizes;
        AETHER_CHECK_VK(vkCreateDescriptorPool(m_ctx.device(), &dpci, nullptr, &m_imguiPool));

        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        studio::setup();

        ImGui_ImplGlfw_InitForVulkan(window, true);
        ImGui_ImplVulkan_LoadFunctions([](const char* name, void* userData) -> PFN_vkVoidFunction {
            return vkGetInstanceProcAddr(static_cast<VkInstance>(userData), name);
        }, m_ctx.instance());

        VkFormat colorFmt = m_swapchain.format();
        ImGui_ImplVulkan_InitInfo initInfo{};
        initInfo.Instance = m_ctx.instance();
        initInfo.PhysicalDevice = m_ctx.physicalDevice();
        initInfo.Device = m_ctx.device();
        initInfo.QueueFamily = m_ctx.graphicsQueueFamily();
        initInfo.Queue = m_ctx.graphicsQueue();
        initInfo.DescriptorPool = m_imguiPool;
        initInfo.MinImageCount = std::max(2u, m_swapchain.imageCount());
        initInfo.ImageCount = std::max(2u, m_swapchain.imageCount());
        initInfo.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
        initInfo.UseDynamicRendering = true;
        initInfo.PipelineRenderingCreateInfo = {VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        initInfo.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
        initInfo.PipelineRenderingCreateInfo.pColorAttachmentFormats = &colorFmt;

        ImGui_ImplVulkan_Init(&initInfo);
        m_imguiInitialized = true;
    }

    auto paintStartupSplash = [&](const char* statusText, f32 progress) {
        if (headless || !window || !m_imguiInitialized) return;
        glfwPollEvents();
        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW <= 0 || fbH <= 0) return;
        if (static_cast<u32>(fbW) != m_width || static_cast<u32>(fbH) != m_height) {
            resize(static_cast<u32>(fbW), static_cast<u32>(fbH));
        }
        ImGui_ImplVulkan_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(vp->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        ImGui::SetNextWindowSize(ImVec2(540.0f, 0.0f), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(24.0f, 20.0f));
        ImGui::Begin("##CybrvybeStartupSplash", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::TextColored(ImVec4(0.45f, 0.78f, 1.0f, 1.0f), "CYBRVYBE ENGINE // VULKAN 1.3 PATH TRACING");
        ImGui::Separator();
        ImGui::Spacing();
        ImGui::Text("Starting CYBRVYBE Studio...");
        ImGui::Spacing();
        char barText[64];
        std::snprintf(barText, sizeof(barText), "%d%%", static_cast<int>(std::clamp(progress, 0.0f, 1.0f) * 100.0f));
        ImGui::ProgressBar(std::clamp(progress, 0.0f, 1.0f), ImVec2(-1.0f, 22.0f), barText);
        ImGui::Spacing();
        ImGui::TextWrapped("%s", statusText);
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();

        renderLoadingFrame([](VkCommandBuffer cmd) {
            ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
        });
        glfwPollEvents();
    };

    // If the navigation renderer owns presentation, preparation needs no
    // splash frames. NGX only uses the published Vulkan device handles here.
    // Join before capability queries or the first frame use that context.
    const bool background = !headless && window && !glfwGetWindowAttrib(window,GLFW_VISIBLE);
    std::future<void> ngx;
    if (enableDlss && !headless && !envOff("CYBRVYBE_SERIAL_NGX")) {
        ngx=std::async(std::launch::async,[this]{m_dlss.init(m_ctx);});
    } else if (enableDlss) {
        if (!headless && window) {
            paintStartupSplash("Initializing NVIDIA NGX DLSS 4.5 & Reflex Low-Latency SDK...", 0.14f);
            vkDeviceWaitIdle(m_ctx.device());
            glfwPollEvents();
        }
        m_dlss.init(m_ctx);
        if (!headless && window) {
            glfwPollEvents();
        }
    }

    if (!headless && window && !background) {
        paintStartupSplash("Compiling Vulkan 1.3 Hardware RT RayGen Pipelines...", 0.34f);
        vkDeviceWaitIdle(m_ctx.device());
    }

    if (!reloadShaders([&](u32 done, u32 total, const char* phase) {
        if (headless || !window || background) return;
        const f32 frac = (total > 0u) ? (static_cast<f32>(done) / static_cast<f32>(total)) : 0.0f;
        paintStartupSplash(phase, 0.34f + 0.30f * std::clamp(frac, 0.0f, 1.0f));
        vkDeviceWaitIdle(m_ctx.device());
    })) {
        return false;
    }

    // Device-only NGX discovery may overlap scene uploads. The caller must
    // join before querying features, submitting a game frame or tearing down.
    if (pendingNgx) *pendingNgx=std::move(ngx);
    else if (ngx.valid()) ngx.get();
    return true;
}

void Renderer::resetCacheAndExposure(f32 initialEV100) {
    m_particleWork = {};
    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        if (m_radianceCacheSSBO.buffer) vkCmdFillBuffer(cmd, m_radianceCacheSSBO.buffer, 0, m_radianceCacheSSBO.size, 0);
        if (m_diReservoirCurr.buffer)   vkCmdFillBuffer(cmd, m_diReservoirCurr.buffer, 0, m_diReservoirCurr.size, 0);
        if (m_diReservoirPrev.buffer)   vkCmdFillBuffer(cmd, m_diReservoirPrev.buffer, 0, m_diReservoirPrev.size, 0);
        if (m_giReservoirCurr.buffer)   vkCmdFillBuffer(cmd, m_giReservoirCurr.buffer, 0, m_giReservoirCurr.size, 0);
        if (m_giReservoirPrev.buffer)   vkCmdFillBuffer(cmd, m_giReservoirPrev.buffer, 0, m_giReservoirPrev.size, 0);
        if (m_particleSSBO.buffer)      vkCmdFillBuffer(cmd, m_particleSSBO.buffer, 0, m_particleSSBO.size, 0);
        if (m_projParticleSSBO.buffer)  vkCmdFillBuffer(cmd, m_projParticleSSBO.buffer, 0, m_projParticleSSBO.size, 0);
        if (m_pyroEmissiveCdfSSBO.buffer) vkCmdFillBuffer(cmd, m_pyroEmissiveCdfSSBO.buffer, 0, 16, 0);
    });
    if (m_exposureSSBO.mapped) {
        ExposureStateGPU es{};
        es.avgLum = 12.5f * std::exp2(initialEV100) / 100.0f;
        es.adaptedEV100 = initialEV100;
        es.targetEV100 = initialEV100;
        std::memcpy(m_exposureSSBO.mapped, &es, sizeof(ExposureStateGPU));
        vmaFlushAllocation(m_ctx.allocator(), m_exposureSSBO.allocation, 0, sizeof(ExposureStateGPU));
    }
    m_frameIndex = 0;
    m_accumFrameCount = 1;
    m_stillFrames = 0;
    m_dlssNeedsReset = true;
    m_hasLastLighting = false;
    m_hasLastCamPose = false;
    m_dynamicLightingHoldFrames = 0;
    m_radCacheFastFrames = 0;
    m_lastDynLightMoment = glm::vec3(0.0f);
    m_radCacheNeedsClear = false;
    m_radCacheAge = 0;
    m_fluidNeedsWarmup = true;
    m_arenaNeedsClear = true;
    m_arenaFluidActive = false;
    m_arenaResidualFrames = 0;
    m_waterWaveNeedsClear = true;
    m_hasWaterOrigin = false;
    m_marinePrepValid = false;
}

ExposureStateGPU Renderer::readExposureState() const {
    ExposureStateGPU out{};
    if (m_exposureSSBO.mapped) {
        vmaInvalidateAllocation(m_ctx.allocator(), m_exposureSSBO.allocation, 0, sizeof(ExposureStateGPU));
        std::memcpy(&out, m_exposureSSBO.mapped, sizeof(ExposureStateGPU));
    }
    return out;
}

bool Renderer::createDescriptorsAndPipelines() {
    // Set 0: Global scene & Realtime persistent buffers
    const VkShaderStageFlags s0Stage = m_ctx.supportsRayTracingPipeline()
        ? (VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR)
        : VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutBinding s0Bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, s0Stage, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, s0Stage, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {5, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, s0Stage, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_maxBindlessTextures, s0Stage, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s0Stage, nullptr},
        {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {15, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {16, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {17, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {18, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr},
        {19, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, s0Stage, nullptr}
    };
    VkDescriptorBindingFlags s0Flags[20] = {0, 0, 0, 0, 0, 0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo s0FlagsCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    s0FlagsCI.bindingCount = 20;
    s0FlagsCI.pBindingFlags = s0Flags;

    VkDescriptorSetLayoutCreateInfo s0CI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s0CI.pNext = &s0FlagsCI;
    s0CI.bindingCount = 20;
    s0CI.pBindings = s0Bindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &s0CI, nullptr, &m_set0Layout));

    // Set 1: Storage & sampled pipeline images (Diffuse + Specular Split NRD)
    const VkShaderStageFlags s1Stage = m_ctx.supportsRayTracingPipeline()
        ? (VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR)
        : VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutBinding s1Bindings[] = {
        {0,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {1,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {2,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {3,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {4,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {5,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {6,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {7,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {8,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {9,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {12, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {22, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {26, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {27, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {28, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {29, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {30, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {31, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {32, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {33, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {34, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {35, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {36, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {37, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {38, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {39, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {40, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {41, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {42, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {43, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {44, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {45, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {46, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {47, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {48, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {49, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {50, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {51, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {52, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr},
        {53, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, s1Stage, nullptr},
        {54, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, s1Stage, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo s1CI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s1CI.bindingCount = static_cast<u32>(std::size(s1Bindings));
    s1CI.pBindings = s1Bindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &s1CI, nullptr, &m_set1Layout));

    // Set 2: Bloom per-mip source sampler + dst storage image
    VkDescriptorSetLayoutBinding s2Bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo s2CI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s2CI.bindingCount = 2;
    s2CI.pBindings = s2Bindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &s2CI, nullptr, &m_set2Layout));

    // Set 2 (DLSS Prep): 8 writeonly storage images (color, motion, depth, diffAlbedo, specAlbedo, normalsRough, specHitDist, specMotion)
    VkDescriptorSetLayoutBinding dlssPrepBindings[8]{};
    for (u32 i = 0; i < 8; ++i) {
        dlssPrepBindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dlssPrepCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlssPrepCI.bindingCount = 8;
    dlssPrepCI.pBindings = dlssPrepBindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &dlssPrepCI, nullptr, &m_dlssPrepSetLayout));

    // Set 1 (Fluid Solver): 3D ping-pong samplers & storage images (uVelRead/Write, uFieldRead/Write, uPressRead/Write, uSolidMask)
    VkDescriptorSetLayoutBinding fluidBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo fluidCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    fluidCI.bindingCount = static_cast<u32>(std::size(fluidBindings));
    fluidCI.pBindings = fluidBindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &fluidCI, nullptr, &m_fluidSetLayout));

    VkDescriptorSetLayoutBinding waveBindings[] = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorSetLayoutCreateInfo waveCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    waveCI.bindingCount = static_cast<u32>(std::size(waveBindings));
    waveCI.pBindings = waveBindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &waveCI, nullptr, &m_waterWaveSetLayout));

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 24},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 128},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 8},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_maxBindlessTextures * 2u + 380u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 320}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 72;
    dpci.poolSizeCount = static_cast<u32>(std::size(poolSizes));
    dpci.pPoolSizes = poolSizes;
    AETHER_CHECK_VK(vkCreateDescriptorPool(m_ctx.device(), &dpci, nullptr, &m_descPool));

    VkDescriptorSetLayout s0Layouts[2] = {m_set0Layout, m_set0Layout};
    VkDescriptorSetLayout s1Layouts[2] = {m_set1Layout, m_set1Layout};
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = m_descPool;
    dsai.descriptorSetCount = 2;
    dsai.pSetLayouts = s0Layouts;
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, m_set0.data()));
    m_boundScene = {};
    m_texturesDirty = true;

    dsai.pSetLayouts = s1Layouts;
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, m_set1.data()));

    VkDescriptorSetLayout fluidLayouts[2] = {m_fluidSetLayout, m_fluidSetLayout};
    dsai.pSetLayouts = fluidLayouts;
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, m_fluidSet.data()));
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, m_arenaFluidSet.data()));

    VkDescriptorSetLayout waveLayouts[2] = {m_waterWaveSetLayout, m_waterWaveSetLayout};
    dsai.pSetLayouts = waveLayouts;
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, m_waterWaveSet.data()));

    dsai.descriptorSetCount = 1;

    for (u32 i = 0; i < BLOOM_MIPS; ++i) {
        dsai.pSetLayouts = &m_set2Layout;
        AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, &m_bloomDownSets[i]));
        AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, &m_bloomUpSets[i]));
    }
    dsai.pSetLayouts = &m_dlssPrepSetLayout;
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, &m_dlssPrepSet));

    VkDescriptorSetLayout layoutsMain[2] = {m_set0Layout, m_set1Layout};
    VkPipelineLayoutCreateInfo plMain{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plMain.setLayoutCount = 2;
    plMain.pSetLayouts = layoutsMain;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plMain, nullptr, &m_mainPipeLayout));

    VkPushConstantRange pcRestir{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32)};
    VkPipelineLayoutCreateInfo plRestir{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plRestir.setLayoutCount = 2;
    plRestir.pSetLayouts = layoutsMain;
    plRestir.pushConstantRangeCount = 1;
    plRestir.pPushConstantRanges = &pcRestir;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plRestir, nullptr, &m_restirPipeLayout));

    VkPushConstantRange pcAtrous{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32) * 2};
    VkPipelineLayoutCreateInfo plAtrous{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plAtrous.setLayoutCount = 2;
    plAtrous.pSetLayouts = layoutsMain;
    plAtrous.pushConstantRangeCount = 1;
    plAtrous.pPushConstantRanges = &pcAtrous;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plAtrous, nullptr, &m_atrousPipeLayout));

    VkDescriptorSetLayout layoutsBloom[3] = {m_set0Layout, m_set1Layout, m_set2Layout};
    VkPushConstantRange pcBloom{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32) * 3 + sizeof(f32)};
    VkPipelineLayoutCreateInfo plBloom{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plBloom.setLayoutCount = 3;
    plBloom.pSetLayouts = layoutsBloom;
    plBloom.pushConstantRangeCount = 1;
    plBloom.pPushConstantRanges = &pcBloom;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plBloom, nullptr, &m_bloomPipeLayout));

    VkDescriptorSetLayout layoutsDlssPrep[3] = {m_set0Layout, m_set1Layout, m_dlssPrepSetLayout};
    VkPushConstantRange pcDlssPrep{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32)};
    VkPipelineLayoutCreateInfo plDlssPrep{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plDlssPrep.setLayoutCount = 3;
    plDlssPrep.pSetLayouts = layoutsDlssPrep;
    plDlssPrep.pushConstantRangeCount = 1;
    plDlssPrep.pPushConstantRanges = &pcDlssPrep;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plDlssPrep, nullptr, &m_dlssPrepPipeLayout));

    VkDescriptorSetLayout layoutsFluid[2] = {m_set0Layout, m_fluidSetLayout};
    VkPushConstantRange pcFluid{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32) * 3 + sizeof(f32) * 2};
    VkPipelineLayoutCreateInfo plFluid{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plFluid.setLayoutCount = 2;
    plFluid.pSetLayouts = layoutsFluid;
    plFluid.pushConstantRangeCount = 1;
    plFluid.pPushConstantRanges = &pcFluid;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plFluid, nullptr, &m_fluidPipeLayout));

    VkDescriptorSetLayout layoutsWave[2] = {m_set0Layout, m_waterWaveSetLayout};
    VkPushConstantRange pcWave{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(i32) * 2 + sizeof(f32) * 2};
    VkPipelineLayoutCreateInfo plWave{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plWave.setLayoutCount = 2;
    plWave.pSetLayouts = layoutsWave;
    plWave.pushConstantRangeCount = 1;
    plWave.pPushConstantRanges = &pcWave;
    AETHER_CHECK_VK(vkCreatePipelineLayout(m_ctx.device(), &plWave, nullptr, &m_waterWavePipeLayout));

    // Keep the last successful cache until a replacement is fully written.
    {
        static constexpr std::streamsize kMaxPipelineCacheBytes = 192ll * 1024ll * 1024ll;
        std::vector<u8> cacheBytes;
        auto tryReadCache = [&](const std::filesystem::path& p) -> bool {
            std::error_code ec;
            if (!std::filesystem::exists(p, ec)) return false;
            std::ifstream ifs(p, std::ios::binary | std::ios::ate);
            if (!ifs) return false;
            std::streamsize sz = ifs.tellg();
            if (sz > kMaxPipelineCacheBytes) return false;
            if (sz > 0) {
                ifs.seekg(0, std::ios::beg);
                cacheBytes.resize(static_cast<std::size_t>(sz));
                if (ifs.read(reinterpret_cast<char*>(cacheBytes.data()), sz)) {
                    AETHER_INFO("Startup", "Read %.1f MiB Vulkan pipeline cache", double(sz)/1048576.);
                    return true;
                }
                cacheBytes.clear();
            }
            return false;
        };
        std::filesystem::path pipeCachePath = m_shaderCompiler.shaderDir() / ".cache" / "vulkan_pipelines.bin";
        if (!aether::envCStr("CYBRVYBE_FRESH_PIPELINES") && !tryReadCache(pipeCachePath)) {
#ifdef AETHER_SHADER_DIR
            tryReadCache(std::filesystem::path(AETHER_SHADER_DIR) / ".cache" / "vulkan_pipelines.bin");
#endif
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        pcci.initialDataSize = cacheBytes.size();
        pcci.pInitialData = cacheBytes.empty() ? nullptr : cacheBytes.data();
        AETHER_CHECK_VK(vkCreatePipelineCache(m_ctx.device(), &pcci, nullptr, &m_pipelineCache));
        m_accel.setPipelineCache(m_pipelineCache);
    }

    return true;
}

void Renderer::persistPipelineCache() {
    if (!m_pipelineCache) return;
    std::size_t dataSize = 0;
    if (vkGetPipelineCacheData(m_ctx.device(), m_pipelineCache, &dataSize, nullptr) == VK_SUCCESS && dataSize > 0) {
        std::vector<u8> data(dataSize);
        if (vkGetPipelineCacheData(m_ctx.device(), m_pipelineCache, &dataSize, data.data()) == VK_SUCCESS) {
            std::error_code ec;
            std::filesystem::path cacheDir = m_shaderCompiler.shaderDir() / ".cache";
            std::filesystem::create_directories(cacheDir, ec);
            std::filesystem::path outPath = cacheDir / "vulkan_pipelines.bin";
            std::filesystem::path tmpPath = outPath;
            tmpPath += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
            std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
            if (ofs) {
                ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(dataSize));
                ofs.close();
                if (ofs) std::filesystem::rename(tmpPath, outPath, ec);
                if (!ofs || ec) std::filesystem::remove(tmpPath, ec);
            }
        }
    }
}

bool Renderer::ensurePathtraceRefPipeline(bool agent) {
    auto& pipeline = agent ? m_agentPipe : m_pathtraceRefPipe;
    if (pipeline != VK_NULL_HANDLE) return true;
    if (agent && m_agent.build.valid()) {
        if (m_agent.build.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        pipeline = m_agent.build.get();
        return pipeline != VK_NULL_HANDLE;
    }
    const char* file = agent ? "agent_view.comp" : "pathtrace_ref.comp";
    const u64 h = m_shaderCompiler.computeShaderHash(file, VK_SHADER_STAGE_COMPUTE_BIT);
    // The normal Vulkan cache is internally synchronized. Keep renderer maps,
    // pipeline ownership and all command buffer recording on the main thread.
    auto create = [this, file, agent]() -> VkPipeline {
        auto t0 = std::chrono::steady_clock::now();
        VkShaderModule mod = m_shaderCompiler.createComputeShaderModule(m_ctx.device(), file);
        if (!mod) return VK_NULL_HANDLE;
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        if (agent) cpci.flags = VK_PIPELINE_CREATE_DISPATCH_BASE_BIT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = m_mainPipeLayout;
        VkPipeline handle{};
        VkResult res = vkCreateComputePipelines(m_ctx.device(), m_pipelineCache, 1, &cpci, nullptr, &handle);
        vkDestroyShaderModule(m_ctx.device(), mod, nullptr);
        if (res != VK_SUCCESS) return VK_NULL_HANDLE;
        f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
        AETHER_INFO("Renderer", "Lazily built %s pipeline in %.1f ms", file, ms);
        return handle;
    };
    if (agent) {
        m_loadedShaderHashes[std::string("C:") + file] = h;
        m_agent.build = std::async(std::launch::async, create);
        return false;
    }
    pipeline = create();
    if (!pipeline) return false;
    m_loadedShaderHashes[std::string("C:") + file] = h;
    persistPipelineCache();
    return true;
}

bool Renderer::ensureNonRrPipelines(bool needRestirGI) {
    struct LazySpec {
        const char* file;
        VkPipelineLayout layout;
        VkPipeline* target;
        u64 hash = 0;
        VkPipeline newPipe = VK_NULL_HANDLE;
        bool ok = false;
    };
    std::vector<LazySpec> jobs;
    if (needRestirGI && m_restirGIPipe == VK_NULL_HANDLE) {
        jobs.push_back({"restir_gi.comp", m_restirPipeLayout, &m_restirGIPipe});
    }
    if (m_temporalPipe == VK_NULL_HANDLE) {
        jobs.push_back({"temporal.comp", m_mainPipeLayout, &m_temporalPipe});
    }
    if (m_atrousPipe == VK_NULL_HANDLE) {
        jobs.push_back({"atrous.comp", m_atrousPipeLayout, &m_atrousPipe});
    }
    if (jobs.empty()) return true;

    auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(jobs.size());
    for (auto& jb : jobs) {
        workers.emplace_back([&]() {
            jb.hash = m_shaderCompiler.computeShaderHash(jb.file, VK_SHADER_STAGE_COMPUTE_BIT);
            VkShaderModule mod = m_shaderCompiler.createComputeShaderModule(m_ctx.device(), jb.file);
            if (!mod) return;
            VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            cpci.stage.module = mod;
            cpci.stage.pName = "main";
            cpci.layout = jb.layout;
            VkResult res = vkCreateComputePipelines(m_ctx.device(), m_pipelineCache, 1, &cpci, nullptr, &jb.newPipe);
            vkDestroyShaderModule(m_ctx.device(), mod, nullptr);
            jb.ok = (res == VK_SUCCESS && jb.newPipe != VK_NULL_HANDLE);
        });
    }
    for (auto& w : workers) w.join();

    bool allOk = true;
    for (auto& jb : jobs) {
        if (!jb.ok) {
            allOk = false;
        } else {
            *jb.target = jb.newPipe;
            m_loadedShaderHashes[std::string("C:") + jb.file] = jb.hash;
        }
    }
    if (allOk) {
        persistPipelineCache();
        f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
        AETHER_INFO("Renderer", "Lazily built %zu non-RR SVGF/ReSTIR-GI pipelines in %.1f ms", jobs.size(), ms);
    }
    return allOk;
}

bool Renderer::reloadShaders(const std::function<void(u32 done, u32 total, const char* phase)>& onProgress) {
    if (m_agent.build.valid()) releaseAgentView();
    vkDeviceWaitIdle(m_ctx.device());
    auto t0 = std::chrono::steady_clock::now();
    u32 rebuiltCount = 0;
    u32 totalChecked = 0;

    // A live publication can finish offline while this device still holds
    // an older in-memory cache. Import it before testing the changed shaders.
    if (!m_loadedShaderHashes.empty() && m_pipelineCache) {
        const auto path = m_shaderCompiler.shaderDir()/".cache"/"vulkan_pipelines.bin";
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const std::streamsize bytes = file ? std::streamsize(file.tellg()) : 0;
        if (bytes >= 32 && bytes <= (192ll<<20)) {
            std::vector<u8> data(static_cast<std::size_t>(bytes));
            file.seekg(0);
            if (file.read(reinterpret_cast<char*>(data.data()), bytes)) {
                VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
                info.initialDataSize = data.size();
                info.pInitialData = data.data();
                VkPipelineCache prepared = VK_NULL_HANDLE;
                if (vkCreatePipelineCache(m_ctx.device(), &info, nullptr, &prepared)==VK_SUCCESS) {
                    const auto result = vkMergePipelineCaches(m_ctx.device(),m_pipelineCache,1,&prepared);
                    vkDestroyPipelineCache(m_ctx.device(),prepared,nullptr);
                    AETHER_INFO("Pipelines","Live cache merge result %d", int(result));
                }
            }
        }
    }

    // Probe the actual driver, not file timestamps. A successful probe IS
    // the finished pipeline. Only a miss may enter the compiler.
    VkPhysicalDeviceVulkan13Features features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    query.pNext = &features;
    vkGetPhysicalDeviceFeatures2(m_ctx.physicalDevice(), &query);
    const bool probe = features.pipelineCreationCacheControl && !aether::envCStr("CYBRVYBE_LEGACY_PIPELINES");
    std::atomic<unsigned> hits{0}, misses{0};
    auto build = [&](const char* file, auto& desc, auto create) {
        auto start = std::chrono::steady_clock::now();
        VkResult result = VK_PIPELINE_COMPILE_REQUIRED;
        if (probe) {
            auto flags = desc.flags;
            desc.flags |= VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
            result = create();
            desc.flags = flags;
            if (result == VK_SUCCESS) ++hits;
        }
        bool compile = result == VK_PIPELINE_COMPILE_REQUIRED;
        if (compile) {
            ++misses;
            result = create();
        }
        const double ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        if (compile || ms > 100.0 || result != VK_SUCCESS)
            AETHER_INFO("Pipelines","%s %s %.1f ms result %d",file,
                        !probe ? "unprobed" : compile ? "compile" : "cache",ms,int(result));
        return result;
    };

    // 1. Invalidate lazy pipelines if their source/header hash changed so next use rebuilds them
    auto invalidateLazyIfDirty = [&](const char* file, VkPipeline& target) {
        if (target == VK_NULL_HANDLE) return;
        const std::string key = std::string("C:") + file;
        const u64 h = m_shaderCompiler.computeShaderHash(file, VK_SHADER_STAGE_COMPUTE_BIT);
        auto it = m_loadedShaderHashes.find(key);
        if (it == m_loadedShaderHashes.end() || it->second != h) {
            vkDestroyPipeline(m_ctx.device(), target, nullptr);
            target = VK_NULL_HANDLE;
            m_loadedShaderHashes.erase(key);
        }
    };
    invalidateLazyIfDirty("pathtrace_ref.comp", m_pathtraceRefPipe);
    invalidateLazyIfDirty("agent_view.comp", m_agentPipe);
    invalidateLazyIfDirty("restir_gi.comp",     m_restirGIPipe);
    invalidateLazyIfDirty("temporal.comp",      m_temporalPipe);
    invalidateLazyIfDirty("atrous.comp",        m_atrousPipe);

    // 2. Parallel Hardware RT RayGen + active Real-Time Compute pipeline compilation across CPU threads
    struct RtBuildJob {
        const char* file;
        VkPipelineLayout layout;
        RtRayGenPass* target;
        std::array<u32, 3> specVals{0u, 0u, 0u};
        u32 specCount = 0u;
        std::string key;
        std::string label;
        u64 hash = 0;
        VkShaderModule mod = VK_NULL_HANDLE;
        VkPipeline newPipe = VK_NULL_HANDLE;
        std::vector<u8> sbtBytes;
        u32 sbtSz = 0;
        u32 bAlign = 0;
        bool built = false;
    };
    const char* serOff = aether::envCStr("AETHER_DISABLE_NV_SER");
    const bool useNvSer = m_ctx.supportsInvocationReorder() && !(serOff && serOff[0] == '1');
    std::vector<RtBuildJob> rtJobs;
    if (m_ctx.supportsRayTracingPipeline()) {
        auto enqueueRt = [&](const char* file, VkPipelineLayout layout, RtRayGenPass& target,
                             std::initializer_list<u32> specs = {}) {
            ++totalChecked;
            std::string label(file);
            if (specs.size() > 0) {
                label += "#";
                u32 idx = 0;
                for (u32 v : specs) {
                    if (idx++ > 0) label += ",";
                    label += std::to_string(v);
                }
            }
            const std::string key = std::string("R:") + label;
            const u64 h = m_shaderCompiler.computeShaderHash(file, VK_SHADER_STAGE_RAYGEN_BIT_KHR, useNvSer);
            if (target.pipe != VK_NULL_HANDLE) {
                auto it = m_loadedShaderHashes.find(key);
                if (it != m_loadedShaderHashes.end() && it->second == h) return;
            }
            RtBuildJob jb{};
            jb.file = file;
            jb.layout = layout;
            jb.target = &target;
            jb.specCount = static_cast<u32>(std::min<std::size_t>(specs.size(), 3u));
            {
                u32 si = 0;
                for (u32 v : specs) {
                    if (si < 3u) jb.specVals[si++] = v;
                }
            }
            jb.key = key;
            jb.label = label;
            jb.hash = h;
            rtJobs.push_back(std::move(jb));
        };
        if (m_useRtGbuf) {
            enqueueRt("gbuffer.rgen", m_mainPipeLayout, m_gbufferRt);
            enqueueRt("gbuffer.rgen", m_mainPipeLayout, m_gbufferFastRt,        {1u, 0u});
            enqueueRt("gbuffer.rgen", m_mainPipeLayout, m_gbufferFastNoBlendRt, {1u, 1u});
            enqueueRt("gbuffer.rgen", m_mainPipeLayout, m_gbufferWetNoBlendRt,  {2u, 1u});
        }
        if (m_useRtSpec) {
            enqueueRt("pathtrace_spec.rgen", m_mainPipeLayout, m_pathtraceSpecRt);
            enqueueRt("pathtrace_spec.rgen", m_mainPipeLayout, m_pathtraceSpecFastRt,    {1u, 0u});
            enqueueRt("pathtrace_spec.rgen", m_mainPipeLayout, m_pathtraceSpecCoastalRt, {1u, 1u});
            enqueueRt("pathtrace_spec.rgen", m_mainPipeLayout, m_pathtraceSpecWetCoastalRt, {2u, 1u});
        }
        if (m_useRtGi) {
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_pathtraceGiRt);
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_pathtraceGiFastQueryRt,     {1u, 0u, 1u});
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_pathtraceGiFastUpdateRt,    {1u, 0u, 2u});
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_pathtraceGiCoastalQueryRt,  {1u, 1u, 1u});
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_wetQuery, {2u,1u,1u});
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_wetUpdate, {2u,1u,2u});
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_pathtraceGiWetCoastalRt,  {2u, 1u, 0u});
            enqueueRt("pathtrace_gi.rgen", m_mainPipeLayout, m_pathtraceGiCoastalUpdateRt, {1u, 1u, 2u});
        }
    }

    if (!rtJobs.empty()) {
        // Compile each unique RT source file once into a shared immutable VkShaderModule.
        std::vector<std::string> uniqueRtFiles;
        for (const auto& jb : rtJobs) {
            if (std::find(uniqueRtFiles.begin(), uniqueRtFiles.end(), jb.file) == uniqueRtFiles.end()) {
                uniqueRtFiles.emplace_back(jb.file);
            }
        }
        std::vector<VkShaderModule> uniqueRtMods(uniqueRtFiles.size(), VK_NULL_HANDLE);
        {
            std::vector<std::thread> modWorkers;
            modWorkers.reserve(uniqueRtFiles.size());
            for (std::size_t mi = 0; mi < uniqueRtFiles.size(); ++mi) {
                modWorkers.emplace_back([&, mi]() {
                    uniqueRtMods[mi] = m_shaderCompiler.createShaderModule(
                        m_ctx.device(), uniqueRtFiles[mi], VK_SHADER_STAGE_RAYGEN_BIT_KHR, useNvSer);
                });
            }
            for (auto& w : modWorkers) w.join();
        }
        for (auto& jb : rtJobs) {
            for (std::size_t mi = 0; mi < uniqueRtFiles.size(); ++mi) {
                if (uniqueRtFiles[mi] == jb.file) { jb.mod = uniqueRtMods[mi]; break; }
            }
        }

        std::atomic<std::size_t> nextRtJob{0};
        std::atomic<std::size_t> rtDone{0};
        const std::size_t rtWorkerCount = std::min<std::size_t>(
            rtJobs.size(),
            std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2u, 2u, 6u));
        std::vector<std::thread> rtWorkers;
        rtWorkers.reserve(rtWorkerCount);
        for (std::size_t wi = 0; wi < rtWorkerCount; ++wi) {
            rtWorkers.emplace_back([&]() {
                for (;;) {
                    const std::size_t ji = nextRtJob.fetch_add(1, std::memory_order_relaxed);
                    if (ji >= rtJobs.size()) break;
                    auto& jb = rtJobs[ji];
                    struct DoneGuard {
                        std::atomic<std::size_t>& c;
                        ~DoneGuard() { c.fetch_add(1, std::memory_order_release); }
                    } guard{rtDone};
                    if (!jb.mod) continue;

                    VkSpecializationMapEntry specEntries[3]{};
                    VkSpecializationInfo specInfo{};
                    if (jb.specCount > 0u) {
                        for (u32 si = 0; si < jb.specCount; ++si) {
                            specEntries[si] = {si, si * static_cast<u32>(sizeof(u32)), sizeof(u32)};
                        }
                        specInfo.mapEntryCount = jb.specCount;
                        specInfo.pMapEntries = specEntries;
                        specInfo.dataSize = jb.specCount * sizeof(u32);
                        specInfo.pData = jb.specVals.data();
                    }

                    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
                    stage.stage  = VK_SHADER_STAGE_RAYGEN_BIT_KHR;
                    stage.module = jb.mod;
                    stage.pName  = "main";
                    stage.pSpecializationInfo = (jb.specCount > 0u) ? &specInfo : nullptr;

                    VkRayTracingShaderGroupCreateInfoKHR group{VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR};
                    group.type               = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR;
                    group.generalShader      = 0;
                    group.closestHitShader   = VK_SHADER_UNUSED_KHR;
                    group.anyHitShader       = VK_SHADER_UNUSED_KHR;
                    group.intersectionShader = VK_SHADER_UNUSED_KHR;

                    VkRayTracingPipelineCreateInfoKHR rtpci{VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR};
                    rtpci.flags = m_ctx.supportsOpacityMicromap() ? VK_PIPELINE_CREATE_RAY_TRACING_OPACITY_MICROMAP_BIT_EXT : 0u;
                    rtpci.stageCount = 1;
                    rtpci.pStages = &stage;
                    rtpci.groupCount = 1;
                    rtpci.pGroups = &group;
                    rtpci.maxPipelineRayRecursionDepth = 0;
                    rtpci.layout = jb.layout;

                    VkResult rtRes = build(jb.label.c_str(), rtpci, [&]{
                        return vkCreateRayTracingPipelinesKHR(
                            m_ctx.device(), VK_NULL_HANDLE, m_pipelineCache, 1, &rtpci, nullptr, &jb.newPipe);
                    });
                    if (rtRes != VK_SUCCESS || jb.newPipe == VK_NULL_HANDLE) {
                        AETHER_WARN("Renderer", "vkCreateRayTracingPipelinesKHR(%s) failed (%d)", jb.label.c_str(), static_cast<int>(rtRes));
                        continue;
                    }

                    auto alignUp = [](u32 v, u32 a) -> u32 { return (v + a - 1u) & ~(a - 1u); };
                    const u32 hSize = m_ctx.rtShaderGroupHandleSize();
                    jb.bAlign = m_ctx.rtShaderGroupBaseAlignment();
                    jb.sbtSz  = alignUp(hSize, jb.bAlign);
                    jb.sbtBytes.assign(jb.sbtSz, 0);
                    AETHER_CHECK_VK(vkGetRayTracingShaderGroupHandlesKHR(
                        m_ctx.device(), jb.newPipe, 0, 1, hSize, jb.sbtBytes.data()));
                    jb.built = true;
                }
            });
        }
        // Never submit swapchain frames on main thread while nvoglv64 compiles RT pipelines on worker threads;
        // pump Win32/GLFW events only so window stays 100% responsive with zero driver lock contention.
        if (!m_headless && m_window) {
            const auto start = std::chrono::steady_clock::now();
            int lastSecond = -1;
            while (rtDone.load(std::memory_order_acquire) < rtJobs.size()) {
                const auto sec = int(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count());
                if (sec >= 1 && sec != lastSecond) {
                    lastSecond = sec;
                    auto title = "CYBRVYBE Studio | Preparing ray tracing " + std::to_string(rtDone.load()) +
                                 "/" + std::to_string(rtJobs.size()) + " | " + std::to_string(sec) + " s";
                    glfwSetWindowTitle(m_window, title.c_str());
                }
                glfwPollEvents();
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            if (lastSecond >= 0) glfwSetWindowTitle(m_window, "CYBRVYBE Engine // Vulkan 1.3 Real-Time Path Tracing");
        }
        for (auto& w : rtWorkers) w.join();
        for (VkShaderModule mod : uniqueRtMods) {
            if (mod) vkDestroyShaderModule(m_ctx.device(), mod, nullptr);
        }

        const u32 beforeRt = rebuiltCount;
        for (auto& jb : rtJobs) {
            if (!jb.built) continue;
            if (jb.target->pipe) vkDestroyPipeline(m_ctx.device(), jb.target->pipe, nullptr);
            jb.target->pipe = jb.newPipe;
            destroyBuffer(m_ctx, jb.target->sbt);
            jb.target->sbt = createBuffer(m_ctx, jb.sbtSz,
                VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, jb.bAlign);
            uploadBufferStaged(m_ctx, jb.target->sbt, jb.sbtBytes.data(), jb.sbtSz);
            jb.target->rgen = {jb.target->sbt.address, jb.sbtSz, jb.sbtSz};
            m_loadedShaderHashes[jb.key] = jb.hash;
            ++rebuiltCount;
        }
        if (rebuiltCount > beforeRt) {
            AETHER_INFO("Renderer", "Built Hardware RT RayGen pipelines (GBuf=%d Spec=%d GI=%d, OMM=%s, SER=%s)",
                m_gbufferRt.pipe != VK_NULL_HANDLE ? 1 : 0,
                m_pathtraceSpecRt.pipe != VK_NULL_HANDLE ? 1 : 0,
                m_pathtraceGiRt.pipe != VK_NULL_HANDLE ? 1 : 0,
                m_ctx.supportsOpacityMicromap() ? "ON" : "OFF",
                useNvSer ? "ON" : (m_ctx.supportsInvocationReorder() ? "READY" : "OFF"));
        }
    }

    struct CompBuildJob {
        const char* file;
        VkPipelineLayout layout;
        VkPipeline* target;
        std::array<u32, 2> specVals{0u, 0u};
        u32 specCount = 0u;
        std::string key;
        std::string label;
        u64 hash = 0;
        VkShaderModule mod = VK_NULL_HANDLE;
        VkPipeline newPipe = VK_NULL_HANDLE;
        bool ok = false;
    };
    std::vector<CompBuildJob> compJobs;
    auto enqueueCompute = [&](const char* file, VkPipelineLayout layout, VkPipeline& target,
                              std::initializer_list<u32> specs = {}) {
        ++totalChecked;
        std::string label(file);
        if (specs.size() > 0) {
            label += "#";
            u32 idx = 0;
            for (u32 v : specs) {
                if (idx++ > 0) label += ",";
                label += std::to_string(v);
            }
        }
        const std::string key = std::string("C:") + label;
        const u64 h = m_shaderCompiler.computeShaderHash(file, VK_SHADER_STAGE_COMPUTE_BIT);
        if (target != VK_NULL_HANDLE) {
            auto it = m_loadedShaderHashes.find(key);
            if (it != m_loadedShaderHashes.end() && it->second == h) return;
        }
        CompBuildJob jb{};
        jb.file = file;
        jb.layout = layout;
        jb.target = &target;
        jb.specCount = static_cast<u32>(std::min<std::size_t>(specs.size(), 2u));
        {
            u32 si = 0;
            for (u32 v : specs) {
                if (si < 2u) jb.specVals[si++] = v;
            }
        }
        jb.key = key;
        jb.label = label;
        jb.hash = h;
        compJobs.push_back(std::move(jb));
    };

    if (!m_useRtGbuf || m_gbufferRt.pipe == VK_NULL_HANDLE)       enqueueCompute("gbuffer.comp", m_mainPipeLayout, m_gbufferPipe);
    enqueueCompute("restir_di.comp", m_restirPipeLayout, m_restirDIPipe);
    enqueueCompute("restir_di.comp", m_restirPipeLayout, m_restirDIFastPipe,    {1u, 0u});
    enqueueCompute("restir_di.comp", m_restirPipeLayout, m_restirDICoastalPipe, {1u, 1u});
    enqueueCompute("restir_di.comp", m_restirPipeLayout, m_restirDIWetCoastalPipe, {2u, 1u});
    enqueueCompute("marine_sky.comp", m_restirPipeLayout, m_marineSkyPipe);
    if (!m_useRtSpec || m_pathtraceSpecRt.pipe == VK_NULL_HANDLE) enqueueCompute("pathtrace_spec.comp", m_mainPipeLayout, m_pathtraceSpecPipe);
    if (!m_useRtGi   || m_pathtraceGiRt.pipe == VK_NULL_HANDLE)   enqueueCompute("pathtrace.comp", m_mainPipeLayout, m_pathtracePipe);
    enqueueCompute("vol_inject.comp", m_mainPipeLayout, m_volInjectPipe);
    enqueueCompute("vol_integrate.comp", m_mainPipeLayout, m_volIntegratePipe);
    enqueueCompute("cache_resolve.comp", m_mainPipeLayout, m_cacheResolvePipe);
    enqueueCompute("auto_exposure.comp", m_mainPipeLayout, m_autoExposurePipe);
    enqueueCompute("particles_sim.comp", m_mainPipeLayout, m_particlesSimPipe);
    enqueueCompute("fire_fluid.comp", m_fluidPipeLayout, m_fireFluidPipe);
    enqueueCompute("pyro_cdf.comp", m_restirPipeLayout, m_pyroCdfPipe);
    enqueueCompute("water_wave.comp", m_waterWavePipeLayout, m_waterWavePipe);
    enqueueCompute("vol_pyro_rt.comp", m_mainPipeLayout, m_volPyroRtPipe);
    enqueueCompute("scene_fx_prep.comp", m_restirPipeLayout, m_sceneFxPrepPipe);
    enqueueCompute("dof_bokeh.comp", m_restirPipeLayout, m_dofBokehPipe);
    enqueueCompute("bloom_down.comp", m_bloomPipeLayout, m_bloomDownPipe);
    enqueueCompute("bloom_up.comp", m_bloomPipeLayout, m_bloomUpPipe);
    enqueueCompute("tonemap.comp", m_mainPipeLayout, m_tonemapPipe);
    enqueueCompute("dlss_prep.comp", m_dlssPrepPipeLayout, m_dlssPrepPipe);

    if (!compJobs.empty() && onProgress && !m_headless && m_window) {
        onProgress(static_cast<u32>(rtJobs.size()),
                   static_cast<u32>(rtJobs.size() + compJobs.size()),
                   "Compiling Vulkan 1.3 Compute & Denoiser Pipelines...");
    }

    bool ok = true;
    if (!compJobs.empty()) {
        std::vector<std::string> uniqueCompFiles;
        for (const auto& jb : compJobs) {
            if (std::find(uniqueCompFiles.begin(), uniqueCompFiles.end(), jb.file) == uniqueCompFiles.end()) {
                uniqueCompFiles.emplace_back(jb.file);
            }
        }
        std::vector<VkShaderModule> uniqueCompMods(uniqueCompFiles.size(), VK_NULL_HANDLE);
        {
            std::atomic<std::size_t> nextMod{0};
            const u32 nModThreads = std::max(1u, std::min<u32>(static_cast<u32>(uniqueCompFiles.size()), std::thread::hardware_concurrency()));
            std::vector<std::thread> modWorkers;
            modWorkers.reserve(nModThreads);
            for (u32 ti = 0; ti < nModThreads; ++ti) {
                modWorkers.emplace_back([&]() {
                    for (;;) {
                        std::size_t mi = nextMod.fetch_add(1);
                        if (mi >= uniqueCompFiles.size()) break;
                        uniqueCompMods[mi] = m_shaderCompiler.createComputeShaderModule(m_ctx.device(), uniqueCompFiles[mi]);
                    }
                });
            }
            for (auto& w : modWorkers) w.join();
        }
        for (auto& jb : compJobs) {
            for (std::size_t mi = 0; mi < uniqueCompFiles.size(); ++mi) {
                if (uniqueCompFiles[mi] == jb.file) { jb.mod = uniqueCompMods[mi]; break; }
            }
        }

        std::atomic<std::size_t> nextComp{0};
        std::atomic<u32> workersDone{0};
        const u32 nThreads = std::max(1u, std::min<u32>(static_cast<u32>(compJobs.size()), std::thread::hardware_concurrency()));
        std::vector<std::thread> workers;
        workers.reserve(nThreads);
        for (u32 ti = 0; ti < nThreads; ++ti) {
            workers.emplace_back([&]() {
                for (;;) {
                    std::size_t idx = nextComp.fetch_add(1);
                    if (idx >= compJobs.size()) break;
                    auto& jb = compJobs[idx];
                    if (jb.mod) {
                        VkSpecializationMapEntry specEntries[2]{};
                        VkSpecializationInfo specInfo{};
                        if (jb.specCount > 0u) {
                            for (u32 si = 0; si < jb.specCount; ++si) {
                                specEntries[si] = {si, si * static_cast<u32>(sizeof(u32)), sizeof(u32)};
                            }
                            specInfo.mapEntryCount = jb.specCount;
                            specInfo.pMapEntries = specEntries;
                            specInfo.dataSize = jb.specCount * sizeof(u32);
                            specInfo.pData = jb.specVals.data();
                        }
                        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
                        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
                        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
                        cpci.stage.module = jb.mod;
                        cpci.stage.pName = "main";
                        cpci.stage.pSpecializationInfo = (jb.specCount > 0u) ? &specInfo : nullptr;
                        cpci.layout = jb.layout;

                        VkResult res = build(jb.label.c_str(), cpci, [&]{
                            return vkCreateComputePipelines(m_ctx.device(), m_pipelineCache, 1, &cpci, nullptr, &jb.newPipe);
                        });
                        jb.ok = (res == VK_SUCCESS && jb.newPipe != VK_NULL_HANDLE);
                    }
                }
                workersDone.fetch_add(1, std::memory_order_release);
            });
        }
        if (!m_headless && m_window) {
            while (workersDone.load(std::memory_order_acquire) < nThreads) {
                glfwPollEvents();
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
        }
        for (auto& w : workers) w.join();
        for (VkShaderModule mod : uniqueCompMods) {
            if (mod) vkDestroyShaderModule(m_ctx.device(), mod, nullptr);
        }

        for (auto& jb : compJobs) {
            if (!jb.ok) {
                ok = false;
            } else {
                if (*jb.target) vkDestroyPipeline(m_ctx.device(), *jb.target, nullptr);
                *jb.target = jb.newPipe;
                m_loadedShaderHashes[jb.key] = jb.hash;
                ++rebuiltCount;
            }
        }
    }

    if (ok) {
        if (rebuiltCount > 0) {
            AETHER_INFO("Pipelines", "No-compile creations %u, normal creations %u, probe %s",
                        hits.load(), misses.load(), probe ? "on" : "off");
            // Skip serializing tens of MiB when the driver used existing binaries.
            std::error_code ec;
            if (misses.load() || aether::envCStr("CYBRVYBE_FRESH_PIPELINES") ||
                !std::filesystem::is_regular_file(m_shaderCompiler.shaderDir()/".cache"/"vulkan_pipelines.bin",ec))
                persistPipelineCache();
        }
        f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
        AETHER_INFO("Renderer", "Reloaded %u/%u pipelines in %.1f ms from %s",
            rebuiltCount, totalChecked, ms, m_shaderCompiler.shaderDir().string().c_str());
        if (rebuiltCount > 0) resetAccumulation();
    }
    return ok;
}

void Renderer::destroyPipelines() {
    m_loadedShaderHashes.clear();
    auto killPipe = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(m_ctx.device(), p, nullptr); p = VK_NULL_HANDLE; } };
    killPipe(m_gbufferPipe);
    killPipe(m_restirDIPipe);
    killPipe(m_restirDIFastPipe);
    killPipe(m_restirDICoastalPipe);
    killPipe(m_restirDIWetCoastalPipe);
    killPipe(m_marineSkyPipe);
    killPipe(m_pathtraceSpecPipe);
    killPipe(m_pathtracePipe);
    killPipe(m_pathtraceRefPipe);
    killPipe(m_agentPipe);
    killPipe(m_gbufferRt.pipe);
    killPipe(m_gbufferFastRt.pipe);
    killPipe(m_gbufferFastNoBlendRt.pipe);
    killPipe(m_gbufferWetNoBlendRt.pipe);
    killPipe(m_pathtraceSpecRt.pipe);
    killPipe(m_pathtraceSpecFastRt.pipe);
    killPipe(m_pathtraceSpecCoastalRt.pipe);
    killPipe(m_pathtraceSpecWetCoastalRt.pipe);
    killPipe(m_pathtraceGiRt.pipe);
    killPipe(m_pathtraceGiFastQueryRt.pipe);
    killPipe(m_pathtraceGiFastUpdateRt.pipe);
    killPipe(m_pathtraceGiCoastalQueryRt.pipe);
    killPipe(m_wetQuery.pipe);killPipe(m_wetUpdate.pipe);
    killPipe(m_pathtraceGiWetCoastalRt.pipe);
    killPipe(m_pathtraceGiCoastalUpdateRt.pipe);
    killPipe(m_volumetricsPipe);
    killPipe(m_volInjectPipe);
    killPipe(m_volIntegratePipe);
    killPipe(m_restirGIPipe);
    killPipe(m_cacheResolvePipe);
    killPipe(m_temporalPipe);
    killPipe(m_atrousPipe);
    killPipe(m_autoExposurePipe);
    killPipe(m_particlesSimPipe);
    killPipe(m_fireFluidPipe);
    killPipe(m_pyroCdfPipe);
    killPipe(m_waterWavePipe);
    killPipe(m_volPyroRtPipe);
    killPipe(m_sceneFxPrepPipe);
    killPipe(m_dofBokehPipe);
    killPipe(m_bloomDownPipe);
    killPipe(m_bloomUpPipe);
    killPipe(m_tonemapPipe);
    killPipe(m_dlssPrepPipe);
}

// The previous frame has retired and no effect descriptor is bound yet.
// Keep zero/identity images of the correct view type for dormant effects.
// Promote each domain independently on first use, retaining its simulation
// state across toggles. A resolution change resets only fog history.
bool Renderer::ensureEffectImages(bool fire, bool arena, bool waves, bool fog) {
    const auto needs = [](const GpuImage& image, bool active) {
        return !image.image || (active && image.width == 1);
    };
    const bool hearth = needs(m_fluidVelA, fire);
    const bool plume = needs(m_arenaVelA, arena);
    const bool water = needs(m_waterWaveA, waves) ||
        (m_localPressure && !waves && m_waterWaveA.width>1u);
    const bool volume = needs(m_volFroxelCurr, fog);
    if (!hearth && !plume && !water && !volume) return false;
    waitAllInFlight();

    constexpr auto rgba = VK_FORMAT_R16G16B16A16_SFLOAT;
    constexpr auto usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    constexpr auto sampled = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        auto clear = [&](GpuImage& image, bool read, float alpha = 0.f) {
            const VkImageSubresourceRange range{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
            const VkClearColorValue value = {{0.f, 0.f, 0.f, alpha}};
            transitionImageLayout(cmd, image.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &range);
            image.currentLayout = read ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
            transitionImageLayout(cmd, image.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, image.currentLayout,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                read ? VK_ACCESS_2_SHADER_SAMPLED_READ_BIT :
                    (VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT));
        };
        auto grid = [&](GpuImage& image, bool active, u32 w, u32 h, u32 d, VkFormat format, bool read, float alpha = 0.f) {
            destroyImage(m_ctx, image);
            image = createImage3D(m_ctx, active ? w : 1, active ? h : 1, active ? d : 1, format,
                                  format == VK_FORMAT_R8_UINT ? usage : sampled);
            clear(image, read, alpha);
        };
        auto fluid = [&](bool active, u32 w, u32 h, u32 d, GpuImage& velA, GpuImage& velB,
                         GpuImage& fieldA, GpuImage& fieldB, GpuImage& pressA, GpuImage& pressB, GpuImage& mask) {
            grid(velA, active, w, h, d, rgba, true);
            grid(velB, active, w, h, d, rgba, false);
            grid(fieldA, active, w, h, d, rgba, true);
            grid(fieldB, active, w, h, d, rgba, false);
            grid(pressA, active, w, h, d, VK_FORMAT_R16G16_SFLOAT, false);
            grid(pressB, active, w, h, d, VK_FORMAT_R16G16_SFLOAT, false);
            grid(mask, active, w, h, d, VK_FORMAT_R8_UINT, false);
        };
        if (hearth) {
            fluid(fire, FLUID_W, FLUID_H, FLUID_D, m_fluidVelA, m_fluidVelB, m_fluidFieldA,
                  m_fluidFieldB, m_fluidPressA, m_fluidPressB, m_fluidSolidMask);
            m_fluidNeedsWarmup = true;
        }
        if (plume) {
            fluid(arena, ARENA_FLUID_W, ARENA_FLUID_H, ARENA_FLUID_D, m_arenaVelA, m_arenaVelB,
                  m_arenaFieldA, m_arenaFieldB, m_arenaPressA, m_arenaPressB, m_arenaSolidMask);
            m_arenaNeedsClear = true;
        }
        if (water) {
            const u32 side = waves ? WATER_WAVE_RES : 1;
            for (GpuImage* image : {&m_waterWaveA, &m_waterWaveB}) {
                destroyImage(m_ctx, *image);
                *image = createImage2DArray(m_ctx, side, side, WATER_WAVE_LAYERS, rgba, sampled);
                clear(*image, image == &m_waterWaveA);
            }
            m_waterWaveNeedsClear = true;
        }
        if (volume) {
            for (GpuImage* image : {&m_volFroxelCurr, &m_volFroxelPrev, &m_volFroxelAccum}) {
                grid(*image, fog, VOL_FROXEL_W, VOL_FROXEL_H, VOL_FROXEL_D, rgba, true,
                     image == &m_volFroxelAccum ? 1.f : 0.f);
            }
        }
    });
    AETHER_INFO("Effects", "Grid widths: hearth=%u arena=%u water=%u fog=%u",
                m_fluidVelA.width, m_arenaVelA.width, m_waterWaveA.width, m_volFroxelCurr.width);
    return true;
}

bool Renderer::ensureLazyResolutionResources(bool needNonRr, bool needTaa, bool needFg, bool needFx, bool needDiRes) {
    const auto needsImg = [](const GpuImage& img, bool active) {
        return active && img.image != VK_NULL_HANDLE && img.width <= 1u;
    };
    const bool doNonRr = needsImg(m_historyRadiance, needNonRr);
    const bool doTaa   = needsImg(m_taaCurr, needTaa);
    const bool doFg    = needsImg(m_dlssgInterp, needFg);
    const bool doFx    = needsImg(m_fxHDR, needFx);
    const bool doDiRes = needDiRes && m_diReservoirCurr.buffer != VK_NULL_HANDLE
                      && m_diReservoirCurr.size <= sizeof(DIReservoirGPU);
    if (!doNonRr && !doTaa && !doFg && !doFx && !doDiRes) return false;
    waitAllInFlight();

    const u32 rw = m_allocRenderWidth;
    const u32 rh = m_allocRenderHeight;
    const u32 outW = m_width;
    const u32 outH = m_height;
    const VkImageUsageFlags rwStorage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
                                      | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    std::vector<GpuImage*> clearGeneral;
    std::vector<GpuImage*> clearSampled;
    auto promote = [&](GpuImage& img, u32 w, u32 h, VkFormat fmt, bool sampled) {
        destroyImage(m_ctx, img);
        img = createImage2D(m_ctx, w, h, fmt, rwStorage);
        (sampled ? clearSampled : clearGeneral).push_back(&img);
    };

    if (doNonRr) {
        promote(m_historyRadiance,     rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_historyRadiancePrev, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_specHistory,         rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_specHistoryPrev,     rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_historyMoments,      rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_historyMomentsPrev,  rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_denoisePing,         rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        promote(m_denoisePong,         rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        promote(m_specPing,            rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        promote(m_specPong,            rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        promote(m_currMoments,         rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, false);
        promote(m_albedoHistory,       rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, false);
    }
    if (doTaa) {
        promote(m_taaCurr,    outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        promote(m_taaHistory, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, true);
    }
    if (doFg) {
        promote(m_dlssgInterp, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        promote(m_outputLDRPrev, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, false);
        m_fgHasPrevReal = false;
    }
    if (doFx) {
        promote(m_fxHDR,  outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, true);
        promote(m_dofHDR, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, true);
    }
    VkDeviceSize diResSz = 0;
    if (doDiRes) {
        diResSz = static_cast<VkDeviceSize>(rw) * rh * sizeof(DIReservoirGPU);
        destroyBuffer(m_ctx, m_diReservoirCurr);
        destroyBuffer(m_ctx, m_diReservoirPrev);
        m_diReservoirCurr = createBuffer(m_ctx, diResSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
        m_diReservoirPrev = createBuffer(m_ctx, diResSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
        m_boundScene = {};
    }

    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        if (doDiRes) {
            vkCmdFillBuffer(cmd, m_diReservoirCurr.buffer, 0, diResSz, 0);
            vkCmdFillBuffer(cmd, m_diReservoirPrev.buffer, 0, diResSz, 0);
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            mb.dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }
        const VkClearColorValue zeroColor = {{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange colorRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        auto clearAndTransition = [&](GpuImage* img, VkImageLayout finalLayout, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            transitionImageLayout(cmd, img->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroColor, 1, &colorRange);
            transitionImageLayout(cmd, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dstStage, dstAccess);
            img->currentLayout = finalLayout;
        };
        for (GpuImage* img : clearGeneral) {
            clearAndTransition(img, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        for (GpuImage* img : clearSampled) {
            clearAndTransition(img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
    });

    AETHER_INFO("Renderer", "Promoted lazy targets (nonRR=%d taa=%d fg=%d fx=%d diRes=%d) for %ux%u/%ux%u",
                doNonRr ? 1 : 0, doTaa ? 1 : 0, doFg ? 1 : 0, doFx ? 1 : 0, doDiRes ? 1 : 0, rw, rh, outW, outH);
    return doNonRr || doTaa || doFg || doFx;
}

void Renderer::updateSceneMaterialFlags(const Scene& scene) {
    const u32 clearVer = scene.clearVersion();
    const u32 topoVer  = scene.topologyVersion();
    const std::size_t matCount = scene.materials().size();
    if (m_materialFlagActiveRev == scene.activeMaterialRevision && m_materialFlagSyncClearVer == clearVer &&
        m_materialFlagSyncTopoVer == topoVer &&
        m_materialFlagSyncCount == matCount) {
        return;
    }
    bool hasProc = false;
    bool hasSss = false;
    bool hasBlend = false;
    bool hasStaticAlpha = false;
    std::string procName, sssName, blendName, alphaName;
    const auto& mats = scene.materials();
    const auto& reg = scene.registry();
    const auto* mrs = reg.components<MeshRenderer>();
    const auto* skins = reg.components<SkinnedMesh>();
    const auto* animNodes = reg.components<AnimatedNode>();
    if (mrs) {
        for (Entity e : reg.view<MeshRenderer>()) {
            const auto& mr = mrs->get(e);
            if (!mr.visible || mr.materialId >= mats.size()) continue;
            const auto& mat = mats[mr.materialId];
            if (mat.gpu.proceduralType != 0u && !hasProc) { hasProc = true; procName = mat.name; }
            if (mat.gpu.subsurfaceColor.w > 0.25f && !hasSss) { hasSss = true; sssName = mat.name; }
            if ((mat.gpu.gltfAlphaMode == 3u || (mat.gpu.gltfAlphaMode == 0u && mat.gpu.baseColor.a < -0.001f)) && !hasBlend) {
                hasBlend = true;
                blendName = mat.name;
            }
            const bool isCharPart = (skins && skins->has(e)) || (animNodes && animNodes->has(e));
            const bool isMatAlphaCutout = (mat.gpu.gltfAlphaMode == 2u)
                                       || (mat.gpu.gltfAlphaMode == 0u && mat.gpu.baseColor.a > 0.001f)
                                       || (mat.gpu.transmission > 0.5f && mat.gpu.transmission <= 0.7f);
            if (!hasStaticAlpha && !isCharPart && mr.secondaryVisible && isMatAlphaCutout) {
                hasStaticAlpha = true;
                alphaName = mat.name;
            }
            if (hasProc && hasSss && hasBlend && hasStaticAlpha) break;
        }
    }
    m_sceneHasProcedural = hasProc;
    m_sceneHasSubsurface = hasSss;
    m_sceneHasBlendMats  = hasBlend;
    m_sceneHasStaticAlphaTest = hasStaticAlpha;
    m_materialFlagActiveRev=scene.activeMaterialRevision;
    m_materialFlagSyncClearVer = clearVer;
    m_materialFlagSyncTopoVer  = topoVer;
    m_materialFlagSyncCount    = matCount;
    AETHER_INFO("Renderer", "Scene active material flags (mats=%zu): procedural=%d(%s) sss=%d(%s) blend=%d(%s) staticAlpha=%d(%s)",
                m_materialFlagSyncCount,
                hasProc ? 1 : 0, procName.c_str(),
                hasSss ? 1 : 0, sssName.c_str(),
                hasBlend ? 1 : 0, blendName.c_str(),
                hasStaticAlpha ? 1 : 0, alphaName.c_str());
}

void Renderer::createResolutionImages(u32 outW, u32 outH, f32 renderScale) {
    m_activeRenderScale = std::clamp(renderScale, 0.5f, 1.0f);
    m_renderWidth  = std::max(64u, static_cast<u32>(std::round(outW * m_activeRenderScale)) & ~1u);
    m_renderHeight = std::max(64u, static_cast<u32>(std::round(outH * m_activeRenderScale)) & ~1u);
    m_allocRenderWidth  = m_renderWidth;
    m_allocRenderHeight = m_renderHeight;
    m_prevRenderWidth   = m_renderWidth;
    m_prevRenderHeight  = m_renderHeight;

    u32 rw = m_renderWidth;
    u32 rh = m_renderHeight;
    VkImageUsageFlags rwStorage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    m_gPosDepth       = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_gGeomNormal     = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_directRadiance  = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_directSpec      = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_rawRadiance     = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_specRaw         = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_albedo          = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_normalDepth     = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_prevNormalDepth = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_motionId        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_currNormalDepthOut = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    // Defer SVGF/TAA/FG/FX/DoF targets as 1x1 placeholders until non-RR, native TSR, FG, or Post-FX is actually used.
    m_historyRadiance    = createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_historyRadiancePrev= createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_specHistory        = createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_specHistoryPrev    = createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_historyMoments     = createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_historyMomentsPrev = createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_denoisePing        = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_denoisePong     = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_specPing        = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_specPong        = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_currMoments     = createImage2D(m_ctx, 1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_albedoHistory   = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_outputLDR       = createImage2D(m_ctx, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_outputLDRPrev   = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_taaCurr         = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_taaHistory      = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);

    // DLSS 4.5 (SR + RR) prepared inputs & full-res HDR output
    m_dlssColor        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssMotion       = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16_SFLOAT, rwStorage);
    m_dlssDepth        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32_SFLOAT, rwStorage);
    m_dlssDiffAlbedo   = createImage2D(m_ctx, rw, rh, VK_FORMAT_A2B10G10R10_UNORM_PACK32, rwStorage);
    m_dlssSpecAlbedo   = createImage2D(m_ctx, rw, rh, VK_FORMAT_A2B10G10R10_UNORM_PACK32, rwStorage);
    m_dlssNormalsRough = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssSpecHitDist  = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16_SFLOAT, rwStorage);
    m_dlssSpecMotion   = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16_SFLOAT, rwStorage);
    m_dlssOutput       = createImage2D(m_ctx, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssgInterp      = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_fxHDR            = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dofHDR           = createImage2D(m_ctx, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_cloudBeamMap     = createImage2D(m_ctx, CLOUD_BEAM_RES, CLOUD_BEAM_RES, VK_FORMAT_R16_SFLOAT, rwStorage);
    m_marineSkyInd     = createImage2D(m_ctx, MARINE_IND_W, MARINE_IND_H, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_marineCloudTile  = createImage2D(m_ctx, (rw + 7u) / 8u, (rh + 3u) / 4u, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_marineSkyVis[0]  = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_marineSkyVis[1]  = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_pyroVolRadTrans    = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_pyroVolMotionDepth = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);

    m_dlssNeedsReset   = true;
    m_dlssFGFrameId    = 0;
    m_dlssFGHasValidInterp = false;
    m_fgHasPrevReal = false;

    // Defer DI/GI reservoir SSBOs as 1-element placeholders until local emissives, pyro, or HDRI dome RIS / ReSTIR-GI is active.
    constexpr VkDeviceSize resBufSz = sizeof(DIReservoirGPU);
    m_diReservoirCurr = createBuffer(m_ctx, resBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_diReservoirPrev = createBuffer(m_ctx, resBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    constexpr VkDeviceSize giBufSz = sizeof(GIReservoirGPU);
    m_giReservoirCurr = createBuffer(m_ctx, giBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_giReservoirPrev = createBuffer(m_ctx, giBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, m_diReservoirCurr.buffer, 0, resBufSz, 0);
        vkCmdFillBuffer(cmd, m_diReservoirPrev.buffer, 0, resBufSz, 0);
        vkCmdFillBuffer(cmd, m_giReservoirCurr.buffer, 0, giBufSz, 0);
        vkCmdFillBuffer(cmd, m_giReservoirPrev.buffer, 0, giBufSz, 0);

        // Clear all persistent history/denoiser/output targets so recycled VRAM NaNs/garbage are never sampled on frame 0
        GpuImage* clearGeneral[] = {
            &m_rawRadiance, &m_specRaw, &m_prevNormalDepth, &m_currNormalDepthOut,
            &m_historyRadiance, &m_historyRadiancePrev, &m_specHistory, &m_specHistoryPrev,
            &m_historyMoments, &m_historyMomentsPrev, &m_denoisePing, &m_denoisePong,
            &m_specPing, &m_specPong, &m_currMoments, &m_albedoHistory, &m_taaCurr, &m_dlssgInterp, &m_outputLDRPrev
        };
        GpuImage* clearSampled[] = {
            &m_taaHistory, &m_dlssOutput, &m_fxHDR, &m_dofHDR,
            &m_cloudBeamMap, &m_marineSkyInd, &m_marineCloudTile, &m_marineSkyVis[0], &m_marineSkyVis[1]
        };
        const VkClearColorValue zeroColor = {{0.0f, 0.0f, 0.0f, 0.0f}};
        const VkImageSubresourceRange colorRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

        auto clearAndTransition = [&](GpuImage* img, VkImageLayout finalLayout, VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
            transitionImageLayout(cmd, img->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zeroColor, 1, &colorRange);
            transitionImageLayout(cmd, img->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, finalLayout,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                dstStage, dstAccess);
            img->currentLayout = finalLayout;
        };

        for (GpuImage* img : clearGeneral) {
            clearAndTransition(img, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }
        for (GpuImage* img : clearSampled) {
            clearAndTransition(img, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }
        {
            const VkClearColorValue identityVol = {{0.0f, 0.0f, 0.0f, 1.0f}};
            transitionImageLayout(cmd, m_pyroVolRadTrans.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, m_pyroVolRadTrans.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &identityVol, 1, &colorRange);
            transitionImageLayout(cmd, m_pyroVolRadTrans.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            m_pyroVolRadTrans.currentLayout = VK_IMAGE_LAYOUT_GENERAL;

            const VkClearColorValue identityMD = {{0.0f, 0.0f, 1000000.0f, 0.0f}};
            transitionImageLayout(cmd, m_pyroVolMotionDepth.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
            vkCmdClearColorImage(cmd, m_pyroVolMotionDepth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &identityMD, 1, &colorRange);
            transitionImageLayout(cmd, m_pyroVolMotionDepth.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            m_pyroVolMotionDepth.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
    });

    u32 bw = std::max(2u, rw / 2);
    u32 bh = std::max(2u, rh / 2);
    for (u32 i = 0; i < BLOOM_MIPS; ++i) {
        m_bloomMips[i] = createImage2D(m_ctx, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
        bw = std::max(2u, bw / 2);
        bh = std::max(2u, bh / 2);
    }

    ensureEffectImages(false, false, false, false);
    updateStaticDescriptorBindings();
    resetAccumulation();
}

void Renderer::destroyResolutionImages() {
    m_boundScene = {}; // reservoir buffers can be recreated at the same size
    destroyBuffer(m_ctx, m_diReservoirCurr);
    destroyBuffer(m_ctx, m_diReservoirPrev);
    destroyBuffer(m_ctx, m_giReservoirCurr);
    destroyBuffer(m_ctx, m_giReservoirPrev);
    destroyImage(m_ctx, m_gPosDepth);
    destroyImage(m_ctx, m_gGeomNormal);
    destroyImage(m_ctx, m_directRadiance);
    destroyImage(m_ctx, m_directSpec);
    destroyImage(m_ctx, m_rawRadiance);
    destroyImage(m_ctx, m_specRaw);
    destroyImage(m_ctx, m_albedo);
    destroyImage(m_ctx, m_normalDepth);
    destroyImage(m_ctx, m_prevNormalDepth);
    destroyImage(m_ctx, m_motionId);
    destroyImage(m_ctx, m_historyRadiance);
    destroyImage(m_ctx, m_historyRadiancePrev);
    destroyImage(m_ctx, m_specHistory);
    destroyImage(m_ctx, m_specHistoryPrev);
    destroyImage(m_ctx, m_historyMoments);
    destroyImage(m_ctx, m_historyMomentsPrev);
    destroyImage(m_ctx, m_currNormalDepthOut);
    destroyImage(m_ctx, m_denoisePing);
    destroyImage(m_ctx, m_denoisePong);
    destroyImage(m_ctx, m_specPing);
    destroyImage(m_ctx, m_specPong);
    destroyImage(m_ctx, m_currMoments);
    destroyImage(m_ctx, m_albedoHistory);
    destroyImage(m_ctx, m_outputLDR);
    destroyImage(m_ctx, m_outputLDRPrev);
    m_fgHasPrevReal = false;
    destroyImage(m_ctx, m_taaCurr);
    destroyImage(m_ctx, m_taaHistory);
    destroyImage(m_ctx, m_dlssColor);
    destroyImage(m_ctx, m_dlssMotion);
    destroyImage(m_ctx, m_dlssDepth);
    destroyImage(m_ctx, m_dlssDiffAlbedo);
    destroyImage(m_ctx, m_dlssSpecAlbedo);
    destroyImage(m_ctx, m_dlssNormalsRough);
    destroyImage(m_ctx, m_dlssSpecHitDist);
    destroyImage(m_ctx, m_dlssSpecMotion);
    destroyImage(m_ctx, m_dlssOutput);
    destroyImage(m_ctx, m_dlssgInterp);
    destroyImage(m_ctx, m_cloudBeamMap);
    destroyImage(m_ctx, m_marineSkyInd);
    destroyImage(m_ctx, m_marineCloudTile);
    destroyImage(m_ctx, m_marineSkyVis[0]);
    destroyImage(m_ctx, m_marineSkyVis[1]);
    destroyImage(m_ctx, m_fxHDR);
    destroyImage(m_ctx, m_dofHDR);
    destroyImage(m_ctx, m_pyroVolRadTrans);
    destroyImage(m_ctx, m_pyroVolMotionDepth);
    destroyImage(m_ctx, m_volFroxelCurr);
    destroyImage(m_ctx, m_volFroxelPrev);
    destroyImage(m_ctx, m_volFroxelAccum);
    for (auto& b : m_bloomMips) destroyImage(m_ctx, b);
}

void Renderer::updateStaticDescriptorBindings() {
    for (u32 p = 0; p < 2; ++p) {
        VkImageView histWriteV = (p == 0) ? m_historyRadiance.view : m_historyRadiancePrev.view;
        VkImageView histReadV  = (p == 0) ? m_historyRadiancePrev.view : m_historyRadiance.view;
        VkImageView momWriteV  = (p == 0) ? m_historyMoments.view : m_historyMomentsPrev.view;
        VkImageView momReadV   = (p == 0) ? m_historyMomentsPrev.view : m_historyMoments.view;
        VkImageView specWriteV = (p == 0) ? m_specHistory.view : m_specHistoryPrev.view;
        VkImageView specReadV  = (p == 0) ? m_specHistoryPrev.view : m_specHistory.view;
        VkImageView ndWriteV   = (p == 0) ? m_currNormalDepthOut.view : m_prevNormalDepth.view;
        VkImageView ndReadV    = (p == 0) ? m_prevNormalDepth.view : m_currNormalDepthOut.view;
        VkImageView volWriteV  = (p == 0) ? m_volFroxelCurr.view : m_volFroxelPrev.view;
        VkImageView volPrevV   = (p == 0) ? m_volFroxelPrev.view : m_volFroxelCurr.view;
        VkImageView skyVisWriteV = m_marineSkyVis[p].view;
        VkImageView skyVisReadV  = m_marineSkyVis[1u - p].view;

        struct ImgBind { u32 binding; VkImageView view; };
        ImgBind storageBinds[] = {
            {0,  m_rawRadiance.view}, {1,  m_albedo.view},       {2,  m_normalDepth.view},
            {3,  m_motionId.view},    {4,  histWriteV},          {5,  momWriteV},
            {6,  m_denoisePing.view}, {7,  m_denoisePong.view},  {8,  m_currMoments.view},
            {9,  m_outputLDR.view},   {11, m_gPosDepth.view},    {12, m_gGeomNormal.view},
            {13, ndReadV},            {14, m_directRadiance.view},
            {17, m_specRaw.view},     {18, specWriteV},          {19, m_specPing.view},
            {20, m_specPong.view},    {22, m_directSpec.view},   {23, m_albedoHistory.view},
            {25, m_taaCurr.view},     {26, histReadV},
            {27, specReadV},          {28, momReadV},
            {29, ndWriteV},           {31, volWriteV},           {33, m_volFroxelAccum.view},
            {35, m_fxHDR.view},       {37, m_dofHDR.view},
            {44, m_pyroVolRadTrans.view}, {45, m_pyroVolMotionDepth.view},
            {47, m_cloudBeamMap.view}, {49, m_marineSkyInd.view}, {51, skyVisWriteV}, {53, m_marineCloudTile.view}
        };
        VkDescriptorImageInfo imgInfos[80]{};
        VkWriteDescriptorSet writes[80]{};
        u32 wc = 0;
        for (const auto& sb : storageBinds) {
            imgInfos[wc] = {VK_NULL_HANDLE, sb.view, VK_IMAGE_LAYOUT_GENERAL};
            writes[wc].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[wc].dstSet = m_set1[p];
            writes[wc].dstBinding = sb.binding;
            writes[wc].descriptorCount = 1;
            writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            writes[wc].pImageInfo = &imgInfos[wc];
            ++wc;
        }

        auto addSampler = [&](u32 binding, VkImageView view, VkSampler samp = VK_NULL_HANDLE) {
            imgInfos[wc] = {samp ? samp : m_clampSampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            writes[wc].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[wc].dstSet = m_set1[p];
            writes[wc].dstBinding = binding;
            writes[wc].descriptorCount = 1;
            writes[wc].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            writes[wc].pImageInfo = &imgInfos[wc];
            ++wc;
        };
        addSampler(10, m_bloomMips[0].view);
        addSampler(15, m_denoisePong.view);
        addSampler(16, m_albedo.view);
        addSampler(21, m_specPong.view);
        addSampler(24, m_taaHistory.view);
        addSampler(30, m_dlssOutput.view);
        addSampler(32, volPrevV);
        addSampler(34, m_volFroxelAccum.view);
        addSampler(36, m_fxHDR.view);
        addSampler(38, m_dofHDR.view);
        addSampler(39, m_fluidFieldA.view);
        addSampler(40, m_fluidVelA.view);
        addSampler(41, m_arenaFieldA.view);
        addSampler(42, m_arenaVelA.view);
        addSampler(43, m_waterWaveA.view, m_clampSampler);
        addSampler(46, m_pyroVolMotionDepth.view);
        addSampler(48, m_cloudBeamMap.view, m_clampSampler);
        addSampler(50, m_marineSkyInd.view, m_envSampler);
        addSampler(52, skyVisReadV, m_clampSampler);
        addSampler(54, m_marineCloudTile.view, m_clampSampler);

        vkUpdateDescriptorSets(m_ctx.device(), wc, writes, 0, nullptr);
    }

    // Bind 3D Fire & Smoke Fluid Solver ping-pong sets (Grid 0 4-Chamber Hearth + Grid 1 Action Arena + 3D Solid Voxel Mask)
    auto bindFluidPair = [&](std::array<VkDescriptorSet, 2>& dstSets,
                             GpuImage& vA, GpuImage& vB, GpuImage& fA, GpuImage& fB, GpuImage& pA, GpuImage& pB, GpuImage& solidMask) {
        for (u32 f = 0; f < 2; ++f) {
            VkImageView velR   = (f == 0) ? vA.view : vB.view;
            VkImageView velW   = (f == 0) ? vB.view : vA.view;
            VkImageView fldR   = (f == 0) ? fA.view : fB.view;
            VkImageView fldW   = (f == 0) ? fB.view : fA.view;
            VkImageView pressR = (f == 0) ? pA.view : pB.view;
            VkImageView pressW = (f == 0) ? pB.view : pA.view;

            VkDescriptorImageInfo fInfos[7] = {
                {m_clampSampler, velR,           VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, velW,           VK_IMAGE_LAYOUT_GENERAL},
                {m_clampSampler, fldR,           VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, fldW,           VK_IMAGE_LAYOUT_GENERAL},
                {m_clampSampler, pressR,         VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, pressW,         VK_IMAGE_LAYOUT_GENERAL},
                {VK_NULL_HANDLE, solidMask.view, VK_IMAGE_LAYOUT_GENERAL}
            };
            VkWriteDescriptorSet fWrites[7]{};
            for (u32 b = 0; b < 7; ++b) {
                fWrites[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                fWrites[b].dstSet = dstSets[f];
                fWrites[b].dstBinding = b;
                fWrites[b].descriptorCount = 1;
                fWrites[b].descriptorType = (b < 6u && (b % 2u == 0u)) ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                fWrites[b].pImageInfo = &fInfos[b];
            }
            vkUpdateDescriptorSets(m_ctx.device(), 7, fWrites, 0, nullptr);
        }
    };
    bindFluidPair(m_fluidSet, m_fluidVelA, m_fluidVelB, m_fluidFieldA, m_fluidFieldB, m_fluidPressA, m_fluidPressB, m_fluidSolidMask);
    bindFluidPair(m_arenaFluidSet, m_arenaVelA, m_arenaVelB, m_arenaFieldA, m_arenaFieldB, m_arenaPressA, m_arenaPressB, m_arenaSolidMask);

    // Bind 2D World-Anchored Shallow-Water + Wave PDE ping-pong sets + 3D Fire Fluid temperature samplers for puddle evaporation!
    for (u32 w = 0; w < 2; ++w) {
        VkImageView waveR = (w == 0) ? m_waterWaveA.view : m_waterWaveB.view;
        VkImageView waveW = (w == 0) ? m_waterWaveB.view : m_waterWaveA.view;
        VkDescriptorImageInfo wInfos[4] = {
            {VK_NULL_HANDLE, waveR,               VK_IMAGE_LAYOUT_GENERAL},
            {VK_NULL_HANDLE, waveW,               VK_IMAGE_LAYOUT_GENERAL},
            {m_clampSampler, m_fluidFieldA.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {m_clampSampler, m_arenaFieldA.view,  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}
        };
        VkWriteDescriptorSet wWrites[4]{};
        wWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_waterWaveSet[w], 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &wInfos[0]};
        wWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_waterWaveSet[w], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &wInfos[1]};
        wWrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_waterWaveSet[w], 2, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &wInfos[2]};
        wWrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_waterWaveSet[w], 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &wInfos[3]};
        vkUpdateDescriptorSets(m_ctx.device(), 4, wWrites, 0, nullptr);
    }

    // Bind DLSS Prep output images (set 2, bindings 0..7)
    {
        VkImageView prepViews[8] = {
            m_dlssColor.view, m_dlssMotion.view, m_dlssDepth.view,
            m_dlssDiffAlbedo.view, m_dlssSpecAlbedo.view, m_dlssNormalsRough.view, m_dlssSpecHitDist.view,
            m_dlssSpecMotion.view
        };
        VkDescriptorImageInfo pInfos[8]{};
        VkWriteDescriptorSet pWrites[8]{};
        for (u32 i = 0; i < 8; ++i) {
            pInfos[i] = {VK_NULL_HANDLE, prepViews[i], VK_IMAGE_LAYOUT_GENERAL};
            pWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            pWrites[i].dstSet = m_dlssPrepSet;
            pWrites[i].dstBinding = i;
            pWrites[i].descriptorCount = 1;
            pWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            pWrites[i].pImageInfo = &pInfos[i];
        }
        vkUpdateDescriptorSets(m_ctx.device(), 8, pWrites, 0, nullptr);
    }

    for (u32 i = 0; i < BLOOM_MIPS; ++i) {
        VkImageView downSrc = (i == 0) ? m_denoisePong.view : m_bloomMips[i - 1].view;
        VkImageView downDst = m_bloomMips[i].view;

        VkDescriptorImageInfo dInfos[2] = {
            {m_clampSampler, downSrc, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
            {VK_NULL_HANDLE, downDst, VK_IMAGE_LAYOUT_GENERAL}
        };
        VkWriteDescriptorSet dWrites[2]{};
        dWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_bloomDownSets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dInfos[0]};
        dWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_bloomDownSets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &dInfos[1]};
        vkUpdateDescriptorSets(m_ctx.device(), 2, dWrites, 0, nullptr);

        if (i + 1 < BLOOM_MIPS) {
            VkDescriptorImageInfo uInfos[2] = {
                {m_clampSampler, m_bloomMips[i + 1].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
                {VK_NULL_HANDLE, m_bloomMips[i].view, VK_IMAGE_LAYOUT_GENERAL}
            };
            VkWriteDescriptorSet uWrites[2]{};
            uWrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_bloomUpSets[i], 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &uInfos[0]};
            uWrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, m_bloomUpSets[i], 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &uInfos[1]};
            vkUpdateDescriptorSets(m_ctx.device(), 2, uWrites, 0, nullptr);
        }
    }
}

void Renderer::recreateSwapchainSemaphores() {
    for (VkSemaphore sem : m_renderDoneSems) {
        if (sem) vkDestroySemaphore(m_ctx.device(), sem, nullptr);
    }
    m_renderDoneSems.clear();
    const u32 count = m_headless ? 1u : std::max(1u, m_swapchain.imageCount());
    m_renderDoneSems.resize(count, VK_NULL_HANDLE);
    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    for (u32 i = 0; i < count; ++i) {
        AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &semInfo, nullptr, &m_renderDoneSems[i]));
    }
}

void Renderer::waitAllInFlight() {
    VkFence fences[2]{};
    u32 n = 0;
    for (u32 s = 0; s < 2u; ++s) {
        if (m_slotSubmitted[s] && m_inFlightFences[s]) fences[n++] = m_inFlightFences[s];
    }
    if (n > 0u) {
        AETHER_CHECK_VK(vkWaitForFences(m_ctx.device(), n, fences, VK_TRUE, UINT64_MAX));
    }
    m_pipelinedActive = false;
}

void Renderer::flushPendingFgPresent() {
    if (!m_pendingFgPresent.valid) return;
    waitAllInFlight();
    if (!m_headless && m_swapchain.handle() != VK_NULL_HANDLE) {
        VkSwapchainKHR sc = m_swapchain.handle();
        VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &m_pendingFgPresent.renderDoneSem;
        pi.swapchainCount = 1;
        pi.pSwapchains = &sc;
        pi.pImageIndices = &m_pendingFgPresent.imageIndex;
        vkQueuePresentKHR(m_ctx.graphicsQueue(), &pi);
    }
    m_pendingFgPresent = {};
}

void Renderer::uploadInstancesSync(u32 /*slot*/, const std::vector<InstanceGPU>& instances) {
    for (u32 s = 0; s < 2u; ++s) {
        if (instances.size() > m_instanceCap[s]) {
            m_instanceCap[s] = static_cast<u32>(instances.size() * 2);
            destroyBuffer(m_ctx, m_instanceSSBO[s]);
            m_instanceSSBO[s] = createBuffer(m_ctx, m_instanceCap[s] * sizeof(InstanceGPU),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
            m_boundScene[s] = {};
        }
        if (!instances.empty()) {
            std::memcpy(m_instanceSSBO[s].mapped, instances.data(), instances.size() * sizeof(InstanceGPU));
            vmaFlushAllocation(m_ctx.allocator(), m_instanceSSBO[s].allocation, 0, instances.size() * sizeof(InstanceGPU));
        }
        m_instanceSlotSynced[s] = false;
    }
}

void Renderer::resize(u32 width, u32 height) {
    if (width < 16 || height < 16) return;
    flushPendingFgPresent();
    vkDeviceWaitIdle(m_ctx.device());
    m_slotSubmitted = {false, false};
    m_pipelinedActive = false;
    m_fgHasPrevReal = false;
    if (!m_headless) {
        if (!m_swapchain.recreate(m_ctx, width, height)) {
            return; // Window minimized; retain previous valid swapchain/images cleanly
        }
        if (m_swapchain.extent().width < 16 || m_swapchain.extent().height < 16) return;
        recreateSwapchainSemaphores();
        m_width = m_swapchain.extent().width;
        m_height = m_swapchain.extent().height;
        m_reflexModeDirty = true;
    } else {
        m_width = width;
        m_height = height;
    }
    destroyResolutionImages();
    createResolutionImages(m_width, m_height, m_activeRenderScale);
}

void Renderer::syncSceneResources(Scene& scene) {
    m_accel.syncSceneMeshes(m_ctx, scene);

    if (m_syncedClearVersion != scene.clearVersion() || m_syncedTexVersion != scene.textureVersion() ||
        m_syncedTexCount != scene.textures().size() || m_sceneTextures.empty()) {
        m_texturesDirty = true;
        auto texT0 = std::chrono::steady_clock::now();
        const bool incremental = (m_syncedClearVersion == scene.clearVersion())
                              && !m_sceneTextures.empty()
                              && (scene.textures().size() >= m_sceneTextures.size());
        std::size_t uploadStart = 0;
        if (incremental) {
            uploadStart = m_sceneTextures.size();
        } else {
            vkDeviceWaitIdle(m_ctx.device());
            for (auto& t : m_sceneTextures) destroyImage(m_ctx, t);
            m_sceneTextures.clear();
            m_fluidNeedsWarmup = true;
            m_instanceSlotSynced = {false, false};
        }

        auto& mutTexs = scene.mutableTextures();
        // Retain tiny 16x16 linear RGB emissive thumbnails (<3 KB) BEFORE any BC compression or CPU pixel release!
        for (const auto& mat : scene.materials()) {
            const i32 et = mat.gpu.emissiveTex;
            if (et >= 1 && static_cast<std::size_t>(et) < mutTexs.size()) {
                mutTexs[static_cast<std::size_t>(et)].ensureLinearThumb();
            }
        }

        // Full-resolution BC1/BC3/BC5 compression with persistent disk cache (out/tex-bc) for large RGBA8 textures:
        // Cuts VRAM by 4x-8x with zero downsampling and <50 ms warm load time; OMM baking already completed in syncSceneMeshes().
        if (m_ctx.supportsBC() && !aether::envCStr("AETHER_DISABLE_RUNTIME_BC")) {
            std::vector<u8> usedNormal(mutTexs.size(), 0u);
            std::vector<u8> usedOther(mutTexs.size(), 0u);
            for (const auto& mat : scene.materials()) {
                auto mark = [&](i32 idx, std::vector<u8>& dst) {
                    if (idx >= 1 && static_cast<std::size_t>(idx) < dst.size()) dst[static_cast<std::size_t>(idx)] = 1u;
                };
                mark(mat.gpu.normalTex,   usedNormal);
                mark(mat.gpu.albedoTex,   usedOther);
                mark(mat.gpu.mrTex,       usedOther);
                mark(mat.gpu.emissiveTex, usedOther);
            }

            std::vector<std::size_t> bcCandidates;
            for (std::size_t i = std::max<std::size_t>(1u, uploadStart); i < mutTexs.size(); ++i) {
                const auto& td = mutTexs[i];
                const std::size_t expectBytes = static_cast<std::size_t>(td.width) * td.height * 4u;
                if (td.format == TextureFormat::RGBA8 && td.width >= 64u && td.height >= 64u && td.pixels.size() == expectBytes) {
                    bcCandidates.push_back(i);
                }
            }

            if (!bcCandidates.empty()) {
                std::filesystem::path bcDir;
                std::error_code ec;
#ifdef AETHER_SHADER_DIR
                bcDir = std::filesystem::path(AETHER_SHADER_DIR).parent_path() / "out" / "tex-bc";
#else
                bcDir = std::filesystem::path("out") / "tex-bc";
#endif
                std::filesystem::create_directories(bcDir, ec);

                static const std::array<f32, 256> kSrgbToLin = []() {
                    std::array<f32, 256> t{};
                    for (u32 i = 0; i < 256; ++i) {
                        const f32 c = static_cast<f32>(i) / 255.0f;
                        t[i] = (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
                    }
                    return t;
                }();
                auto linToSrgbU8 = [](f32 c) -> u8 {
                    c = std::clamp(c, 0.0f, 1.0f);
                    const f32 s = (c <= 0.0031308f) ? (c * 12.92f) : (1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f);
                    return static_cast<u8>(std::clamp(static_cast<int>(std::lround(s * 255.0f)), 0, 255));
                };
                auto encodeBC4 = [](u8 dst[8], const u8 vals[16]) {
                    u8 mn = 255u, mx = 0u;
                    for (int k = 0; k < 16; ++k) {
                        if (vals[k] < mn) mn = vals[k];
                        if (vals[k] > mx) mx = vals[k];
                    }
                    dst[0] = mx;
                    dst[1] = mn;
                    if (mx == mn) {
                        std::memset(dst + 2, 0, 6);
                        return;
                    }
                    const u32 span = static_cast<u32>(mx - mn);
                    u64 bits = 0ull;
                    for (int k = 0; k < 16; ++k) {
                        const u32 q = (static_cast<u32>(vals[k] - mn) * 7u + (span >> 1u)) / span;
                        const u64 code = (q == 7u) ? 0ull : ((q == 0u) ? 1ull : static_cast<u64>(8u - q));
                        bits |= (code << (3u * static_cast<u32>(k)));
                    }
                    for (int b = 0; b < 6; ++b) {
                        dst[2 + b] = static_cast<u8>((bits >> (8u * static_cast<u32>(b))) & 0xFFu);
                    }
                };
                auto downsampleMip = [&](const std::vector<u8>& src, u32 sw, u32 sh,
                                         std::vector<u8>& dst, u32& dw, u32& dh, bool srgb, bool isNorm) {
                    dw = std::max(1u, sw / 2u);
                    dh = std::max(1u, sh / 2u);
                    dst.resize(static_cast<std::size_t>(dw) * dh * 4u);
                    for (u32 y = 0; y < dh; ++y) {
                        const u32 sy0 = std::min(sh - 1u, y * 2u);
                        const u32 sy1 = std::min(sh - 1u, y * 2u + 1u);
                        for (u32 x = 0; x < dw; ++x) {
                            const u32 sx0 = std::min(sw - 1u, x * 2u);
                            const u32 sx1 = std::min(sw - 1u, x * 2u + 1u);
                            const u8* p00 = &src[(static_cast<std::size_t>(sy0) * sw + sx0) * 4u];
                            const u8* p10 = &src[(static_cast<std::size_t>(sy0) * sw + sx1) * 4u];
                            const u8* p01 = &src[(static_cast<std::size_t>(sy1) * sw + sx0) * 4u];
                            const u8* p11 = &src[(static_cast<std::size_t>(sy1) * sw + sx1) * 4u];
                            u8* o = &dst[(static_cast<std::size_t>(y) * dw + x) * 4u];
                            if (isNorm) {
                                auto toN = [](const u8* p) -> glm::vec3 {
                                    return glm::vec3(p[0] / 127.5f - 1.0f, p[1] / 127.5f - 1.0f, p[2] / 127.5f - 1.0f);
                                };
                                glm::vec3 n = toN(p00) + toN(p10) + toN(p01) + toN(p11);
                                const f32 l2 = glm::dot(n, n);
                                n = (l2 > 1e-8f) ? (n / std::sqrt(l2)) : glm::vec3(0.0f, 0.0f, 1.0f);
                                o[0] = static_cast<u8>(std::clamp(static_cast<int>(std::lround((n.x * 0.5f + 0.5f) * 255.0f)), 0, 255));
                                o[1] = static_cast<u8>(std::clamp(static_cast<int>(std::lround((n.y * 0.5f + 0.5f) * 255.0f)), 0, 255));
                                o[2] = static_cast<u8>(std::clamp(static_cast<int>(std::lround((n.z * 0.5f + 0.5f) * 255.0f)), 0, 255));
                                o[3] = 255u;
                            } else if (srgb) {
                                o[0] = linToSrgbU8(0.25f * (kSrgbToLin[p00[0]] + kSrgbToLin[p10[0]] + kSrgbToLin[p01[0]] + kSrgbToLin[p11[0]]));
                                o[1] = linToSrgbU8(0.25f * (kSrgbToLin[p00[1]] + kSrgbToLin[p10[1]] + kSrgbToLin[p01[1]] + kSrgbToLin[p11[1]]));
                                o[2] = linToSrgbU8(0.25f * (kSrgbToLin[p00[2]] + kSrgbToLin[p10[2]] + kSrgbToLin[p01[2]] + kSrgbToLin[p11[2]]));
                                o[3] = static_cast<u8>((u32(p00[3]) + u32(p10[3]) + u32(p01[3]) + u32(p11[3]) + 2u) >> 2u);
                            } else {
                                for (int c = 0; c < 4; ++c) {
                                    o[c] = static_cast<u8>((u32(p00[c]) + u32(p10[c]) + u32(p01[c]) + u32(p11[c]) + 2u) >> 2u);
                                }
                            }
                        }
                    }
                };

                struct BcCacheHdr { char magic[4]; u32 fmt; u32 w; u32 h; u32 mips; u32 payloadBytes; };
                std::atomic<std::size_t> nextCand{0};
                std::atomic<u32> cacheHits{0}, cacheBuilt{0};
                const u32 nThreads = std::max(1u, std::min<u32>(static_cast<u32>(bcCandidates.size()), std::thread::hardware_concurrency()));
                std::vector<std::thread> workers;
                workers.reserve(nThreads);
                for (u32 ti = 0; ti < nThreads; ++ti) {
                    workers.emplace_back([&]() {
                        for (;;) {
                            const std::size_t ci = nextCand.fetch_add(1);
                            if (ci >= bcCandidates.size()) break;
                            const std::size_t idx = bcCandidates[ci];
                            TextureData& td = mutTexs[idx];
                            const bool isNormOnly = (usedNormal[idx] != 0u) && (usedOther[idx] == 0u);
                            bool hasAlpha = false;
                            if (!isNormOnly && td.srgb) {
                                const std::size_t pxN = static_cast<std::size_t>(td.width) * td.height;
                                for (std::size_t p = 0; p < pxN; ++p) {
                                    if (td.pixels[p * 4u + 3u] < 252u) { hasAlpha = true; break; }
                                }
                            }
                            const TextureFormat dstFmt = isNormOnly ? TextureFormat::BC5
                                : ((td.srgb && !hasAlpha) ? TextureFormat::BC1 : TextureFormat::BC3);
                            const u32 blockBytes = (dstFmt == TextureFormat::BC1) ? 8u : 16u;
                            const u32 mipLevels = static_cast<u32>(std::floor(std::log2(static_cast<f32>(std::max(td.width, td.height))))) + 1u;

                            // 128-bit fast content hash over metadata + 64-bit pixel words
                            u64 h1 = 14695981039346656037ull ^ (static_cast<u64>(dstFmt) << 48u)
                                   ^ (static_cast<u64>(td.width) << 24u) ^ static_cast<u64>(td.height) ^ (td.srgb ? 0x13579bull : 0ull);
                            u64 h2 = 0x9e3779b97f4a7c15ull ^ static_cast<u64>(td.pixels.size());
                            const u64* words = reinterpret_cast<const u64*>(td.pixels.data());
                            const std::size_t nWords = td.pixels.size() / sizeof(u64);
                            for (std::size_t wi = 0; wi < nWords; ++wi) {
                                const u64 v = words[wi];
                                h1 = (h1 ^ v) * 1099511628211ull;
                                h2 = ((h2 + v) * 0xbf58476d1ce4e5b9ull) ^ (h2 >> 30u);
                            }
                            char keyBuf[40];
                            std::snprintf(keyBuf, sizeof(keyBuf), "%016llx_%016llx.bc",
                                          static_cast<unsigned long long>(h1), static_cast<unsigned long long>(h2));
                            const std::filesystem::path cachePath = bcDir / keyBuf;

                            std::size_t expectedPayload = 0;
                            {
                                u32 mw = td.width, mh = td.height;
                                for (u32 m = 0; m < mipLevels; ++m) {
                                    expectedPayload += static_cast<std::size_t>((mw + 3u) / 4u) * ((mh + 3u) / 4u) * blockBytes;
                                    mw = std::max(1u, mw / 2u);
                                    mh = std::max(1u, mh / 2u);
                                }
                            }

                            bool loaded = false;
                            if (!ec) {
                                std::ifstream ifs(cachePath, std::ios::binary);
                                BcCacheHdr hdr{};
                                if (ifs && ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) &&
                                    std::memcmp(hdr.magic, "ATBC", 4) == 0 &&
                                    hdr.fmt == static_cast<u32>(dstFmt) &&
                                    hdr.w == td.width && hdr.h == td.height &&
                                    hdr.mips == mipLevels && hdr.payloadBytes == expectedPayload) {
                                    std::vector<u8> buf(expectedPayload);
                                    if (ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(expectedPayload))) {
                                        td.format = dstFmt;
                                        if (dstFmt == TextureFormat::BC5) td.srgb = false;
                                        td.mipLevels = mipLevels;
                                        td.pixels = std::move(buf);
                                        cacheHits.fetch_add(1u, std::memory_order_relaxed);
                                        loaded = true;
                                    }
                                }
                            }
                            if (loaded) continue;

                            std::vector<u8> cooked(expectedPayload);
                            std::vector<u8> cur = std::move(td.pixels);
                            std::vector<u8> next;
                            u32 mw = td.width, mh = td.height;
                            std::size_t outOff = 0;
                            for (u32 m = 0; m < mipLevels; ++m) {
                                const u32 bxCount = (mw + 3u) / 4u;
                                const u32 byCount = (mh + 3u) / 4u;
                                u8 block[64];
                                u8 chR[16], chG[16];
                                for (u32 by = 0; by < byCount; ++by) {
                                    for (u32 bx = 0; bx < bxCount; ++bx) {
                                        for (u32 py = 0; py < 4u; ++py) {
                                            const u32 sy = std::min(mh - 1u, by * 4u + py);
                                            for (u32 px = 0; px < 4u; ++px) {
                                                const u32 sx = std::min(mw - 1u, bx * 4u + px);
                                                const u8* sp = &cur[(static_cast<std::size_t>(sy) * mw + sx) * 4u];
                                                const u32 bi = py * 4u + px;
                                                if (dstFmt == TextureFormat::BC5) {
                                                    chR[bi] = sp[0];
                                                    chG[bi] = sp[1];
                                                } else {
                                                    u8* dp = &block[bi * 4u];
                                                    dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2];
                                                    dp[3] = (dstFmt == TextureFormat::BC1) ? 255u : sp[3];
                                                }
                                            }
                                        }
                                        if (dstFmt == TextureFormat::BC5) {
                                            encodeBC4(&cooked[outOff], chR);
                                            encodeBC4(&cooked[outOff + 8u], chG);
                                        } else {
                                            stb_compress_dxt_block(&cooked[outOff], block, dstFmt == TextureFormat::BC3 ? 1 : 0, STB_DXT_HIGHQUAL);
                                        }
                                        outOff += blockBytes;
                                    }
                                }
                                if (m + 1u < mipLevels) {
                                    u32 nw = 1u, nh = 1u;
                                    downsampleMip(cur, mw, mh, next, nw, nh, td.srgb && !isNormOnly, isNormOnly);
                                    cur.swap(next);
                                    mw = nw;
                                    mh = nh;
                                }
                            }

                            if (!ec) {
                                std::filesystem::path tmpPath = cachePath;
                                tmpPath += ".tmp." + std::to_string(ci);
                                std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
                                BcCacheHdr hdr{{'A','T','B','C'}, static_cast<u32>(dstFmt), td.width, td.height, mipLevels, static_cast<u32>(expectedPayload)};
                                if (ofs && ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr)) &&
                                    ofs.write(reinterpret_cast<const char*>(cooked.data()), static_cast<std::streamsize>(cooked.size()))) {
                                    ofs.close();
                                    std::error_code rec;
                                    std::filesystem::rename(tmpPath, cachePath, rec);
                                    if (rec) std::filesystem::remove(tmpPath, rec);
                                } else {
                                    ofs.close();
                                    std::error_code rec;
                                    std::filesystem::remove(tmpPath, rec);
                                }
                            }

                            td.format = dstFmt;
                            if (dstFmt == TextureFormat::BC5) td.srgb = false;
                            td.mipLevels = mipLevels;
                            td.pixels = std::move(cooked);
                            cacheBuilt.fetch_add(1u, std::memory_order_relaxed);
                        }
                    });
                }
                for (auto& w : workers) w.join();
                AETHER_INFO("Renderer", "Runtime BC texture cache: %u hits, %u encoded (out/tex-bc)",
                            cacheHits.load(), cacheBuilt.load());
            }
        }

        u64 totalVramBytes = 0;
        u32 bc1Count = 0, bc3Count = 0, bc5Count = 0;
        for (std::size_t i = uploadStart; i < mutTexs.size(); ++i) {
            totalVramBytes += mutTexs[i].pixels.size();
            if (mutTexs[i].format == TextureFormat::BC1) ++bc1Count;
            else if (mutTexs[i].format == TextureFormat::BC3) ++bc3Count;
            else if (mutTexs[i].format == TextureFormat::BC5) ++bc5Count;
        }
        uploadTexturesBatched(m_ctx, mutTexs, uploadStart, m_sceneTextures);

        // Release CPU texture pixel buffers immediately after batched GPU upload (reclaims ~769 MB RAM on large scenes)
        u64 freedCpuBytes = 0;
        for (std::size_t i = std::max<std::size_t>(1u, uploadStart); i < mutTexs.size(); ++i) {
            freedCpuBytes += mutTexs[i].pixels.size();
            std::vector<u8>().swap(mutTexs[i].pixels);
        }

        m_syncedClearVersion = scene.clearVersion();
        m_syncedTexCount = static_cast<u32>(m_sceneTextures.size());
        m_syncedTexVersion = scene.textureVersion();
        f64 texMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - texT0).count();
        AETHER_INFO("Renderer", "Uploaded %zu textures (%s, total=%u, BC1=%u, BC3=%u, BC5=%u, %.1f MB VRAM, freed %.1f MB CPU RAM) in %.1f ms",
            m_sceneTextures.size() - uploadStart, incremental ? "incremental" : "batched",
            m_syncedTexCount, bc1Count, bc3Count, bc5Count,
            static_cast<f64>(totalVramBytes) / (1024.0 * 1024.0),
            static_cast<f64>(freedCpuBytes) / (1024.0 * 1024.0), texMs);
        if (m_syncedTexCount > m_maxBindlessTextures) {
            AETHER_WARN("Renderer", "Scene has %u textures exceeding bindless cap (%u); extra textures will clamp safely to untextured fallback",
                m_syncedTexCount, m_maxBindlessTextures);
        }
    }

    namespace fs = std::filesystem;
    std::string resolvedEnvPath;
    const auto& envPathRaw = scene.environment().envMapPath;
    const bool preserveRadiance = scene.environment().envMapPreserveRadiance;
    // The live watcher clears m_loadedEnvMapPath on a texture change. Avoid
    // resolving the same absolute sky path on the post-fence thread each frame.
    // Recheck periodically for an external deletion even without the watcher.
    if (!m_loadedEnvMapPath.empty() && envPathRaw == m_lastEnvPathRaw &&
        preserveRadiance == m_loadedEnvPreservesRadiance && m_envMap.view &&
        (m_headless || (m_frameIndex % 600u) != 0u)) {
        return;
    }
    if (!m_headless && scene.worldProfile().hasCoastalAtmosphere &&
        m_envMap.view && !envPathRaw.empty() && preserveRadiance == m_loadedEnvPreservesRadiance &&
        (m_frameIndex % 120u) != 0 && fs::path(envPathRaw) == fs::path(m_loadedEnvMapPath)) {
        m_lastEnvPathRaw = envPathRaw;
        return;
    }
    if (!envPathRaw.empty()) {
        std::vector<fs::path> candidates = {
            fs::path(envPathRaw),
            fs::path("..") / envPathRaw,
            fs::path(AETHER_SHADER_DIR).parent_path() / envPathRaw
        };
        for (const auto& c : candidates) {
            if (fs::exists(c)) {
                resolvedEnvPath = fs::weakly_canonical(c).string();
                break;
            }
        }
        if (resolvedEnvPath.empty()) {
            AETHER_WARN("Renderer", "Environment HDRI not found: %s (falling back to analytic sky)", envPathRaw.c_str());
        }
    }

    m_lastEnvPathRaw = envPathRaw;
    if (resolvedEnvPath != m_loadedEnvMapPath || preserveRadiance != m_loadedEnvPreservesRadiance) {
        m_loadedEnvPreservesRadiance = preserveRadiance;
        m_envStorageScale = 1.0f;
        vkDeviceWaitIdle(m_ctx.device());
        m_boundScene = {};
        destroyImage(m_ctx, m_envMap);
        m_envMipLevels = 1;
        m_loadedEnvMapPath = resolvedEnvPath;

        if (!resolvedEnvPath.empty()) {
            int w = 0, h = 0, comp = 0;
            float* rawF = stbi_loadf(resolvedEnvPath.c_str(), &w, &h, &comp, 4);
            if (rawF && w > 0 && h > 0) {
                const bool isCoastalLut = std::string_view(resolvedEnvPath).ends_with("-air-v1.hdr");
                if (isCoastalLut) {
                    const u32 cw = static_cast<u32>(w);
                    const u32 ch = static_cast<u32>(h);
                    std::vector<u16> halfData(static_cast<std::size_t>(cw) * ch * 4u);
                    const u16 oneHalf = floatToHalfBits(1.0f);
                    for (std::size_t i = 0; i < static_cast<std::size_t>(cw) * ch; ++i) {
                        halfData[i * 4u + 0] = floatToHalfBits(std::max(0.0f, rawF[i * 4u + 0]));
                        halfData[i * 4u + 1] = floatToHalfBits(std::max(0.0f, rawF[i * 4u + 1]));
                        halfData[i * 4u + 2] = floatToHalfBits(std::max(0.0f, rawF[i * 4u + 2]));
                        halfData[i * 4u + 3] = oneHalf;
                    }
                    stbi_image_free(rawF);
                    m_envMap = uploadTextureRGBA16F(m_ctx, cw, ch, halfData.data(), false);
                    m_envMipLevels = m_envMap.mipLevels;
                    m_envPeakDirLocal = glm::vec3(0.0f, 1.0f, 0.0f);
                    m_envHasSolarPeak = false;
                    AETHER_INFO("Renderer", "Loaded coastal sky LUT (%ux%u, mip0 direct)", cw, ch);
                } else {
                std::vector<float> cur(rawF, rawF + static_cast<std::size_t>(w) * h * 4u);
                stbi_image_free(rawF);
                u32 cw = static_cast<u32>(w);
                u32 ch = static_cast<u32>(h);
                while (!preserveRadiance && cw > 2048u && ch > 1024u) {
                    u32 nw = cw / 2u;
                    u32 nh = ch / 2u;
                    std::vector<float> next(static_cast<std::size_t>(nw) * nh * 4u);
                    for (u32 y = 0; y < nh; ++y) {
                        for (u32 x = 0; x < nw; ++x) {
                            const std::size_t i00 = (static_cast<std::size_t>(2 * y) * cw + (2 * x)) * 4u;
                            const std::size_t i10 = (static_cast<std::size_t>(2 * y) * cw + (2 * x + 1)) * 4u;
                            const std::size_t i01 = (static_cast<std::size_t>(2 * y + 1) * cw + (2 * x)) * 4u;
                            const std::size_t i11 = (static_cast<std::size_t>(2 * y + 1) * cw + (2 * x + 1)) * 4u;
                            const std::size_t dst = (static_cast<std::size_t>(y) * nw + x) * 4u;
                            for (int k = 0; k < 3; ++k) {
                                next[dst + k] = 0.25f * (cur[i00 + k] + cur[i10 + k] + cur[i01 + k] + cur[i11 + k]);
                            }
                            next[dst + 3] = 1.0f;
                        }
                    }
                    cur.swap(next);
                    cw = nw;
                    ch = nh;
                }

                // Compute upper-hemisphere average sky luminance and peak direction; softly clamp solar disk spikes
                // so analytic Sun NEE + includeSunDisk handles direct sun cleanly without double-counting fireflies.
                double skyLumSum = 0.0;
                u64 skyPxCount = 0;
                float peakLum = 0.0f;
                u32 peakX = 0, peakY = 0;
                for (u32 y = 0; y < ch / 2u; ++y) {
                    for (u32 x = 0; x < cw; ++x) {
                        const std::size_t idx = (static_cast<std::size_t>(y) * cw + x) * 4u;
                        float r = std::max(0.0f, cur[idx + 0]);
                        float g = std::max(0.0f, cur[idx + 1]);
                        float b = std::max(0.0f, cur[idx + 2]);
                        float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        if (l > peakLum) {
                            peakLum = l;
                            peakX = x;
                            peakY = y;
                        }
                        if (l < 16.0f) {
                            skyLumSum += static_cast<double>(l);
                            ++skyPxCount;
                        }
                    }
                }
                const float avgSkyL = (skyPxCount > 0) ? static_cast<float>(skyLumSum / static_cast<double>(skyPxCount)) : 0.7f;
                const float spikeClampL = std::max(24.0f * avgSkyL, 18.0f);

                std::vector<float> envLum(static_cast<std::size_t>(cw) * ch, 0.0f);
                {
                    float peakChannel = 1.0f;
                    for (u32 i = 0; i < cw * ch; ++i) {
                        float r = std::max(0.0f, cur[i * 4u + 0]);
                        float g = std::max(0.0f, cur[i * 4u + 1]);
                        float b = std::max(0.0f, cur[i * 4u + 2]);
                        float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        if (!preserveRadiance && l > spikeClampL) {
                            const float sc = spikeClampL / l;
                            r *= sc;
                            g *= sc;
                            b *= sc;
                        }
                        peakChannel = std::max(peakChannel, std::max(r, std::max(g, b)));
                        envLum[i] = std::max(0.2126f * r + 0.7152f * g + 0.0722f * b,
                                             std::max(r, std::max(g, b)) * 0.25f);
                    }
                    if (preserveRadiance) {
                        m_envStorageScale = std::max(1.0f, peakChannel / 30000.0f);
                    }
                }
                std::vector<u16> halfData(static_cast<std::size_t>(cw) * ch * 4u);
                for (u32 y = 0; y < ch; ++y) {
                    const float rowSin = std::sin(((static_cast<float>(y) + 0.5f) / static_cast<float>(ch)) * 3.14159265359f);
                    for (u32 x = 0; x < cw; ++x) {
                        const u32 i = y * cw + x;
                        float r = std::max(0.0f, cur[i * 4u + 0]);
                        float g = std::max(0.0f, cur[i * 4u + 1]);
                        float b = std::max(0.0f, cur[i * 4u + 2]);
                        float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                        if (!preserveRadiance && l > spikeClampL) {
                            float sc = spikeClampL / l;
                            r *= sc;
                            g *= sc;
                            b *= sc;
                        }
                        halfData[i * 4u + 0] = floatToHalfBits(r / m_envStorageScale);
                        halfData[i * 4u + 1] = floatToHalfBits(g / m_envStorageScale);
                        halfData[i * 4u + 2] = floatToHalfBits(b / m_envStorageScale);
                        // Alpha stores spherical-area-weighted importance for the hierarchical mip quadtree on ALL HDRIs.
                        // Dilate by 3x3 max so piecewise-constant texel PDFs strictly upper-bound
                        // bilinearly filtered HDR lookups at sharp solar-disk & softbox boundaries (zero bias).
                        float maxL = envLum[i];
                        for (int dy = -1; dy <= 1; ++dy) {
                            const u32 ny = static_cast<u32>(std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(ch) - 1));
                            for (int dx = -1; dx <= 1; ++dx) {
                                const u32 nx = static_cast<u32>((static_cast<int>(x) + dx + static_cast<int>(cw)) % static_cast<int>(cw));
                                maxL = std::max(maxL, envLum[static_cast<std::size_t>(ny) * cw + nx]);
                            }
                        }
                        const float importance = std::max(1e-6f, maxL * rowSin / m_envStorageScale);
                        halfData[i * 4u + 3] = floatToHalfBits(importance);
                    }
                }

                m_envMap = uploadTextureRGBA16F(m_ctx, cw, ch, halfData.data());
                m_envMipLevels = m_envMap.mipLevels;

                const float u = (static_cast<float>(peakX) + 0.5f) / static_cast<float>(cw);
                const float v = (static_cast<float>(peakY) + 0.5f) / static_cast<float>(ch);
                const float theta = (u - 0.5f) * 6.28318530718f;
                const float phi = v * 3.14159265359f;
                const glm::vec3 peakRaw(std::sin(phi) * std::cos(theta), std::cos(phi), -std::sin(phi) * std::sin(theta));
                glm::dvec3 centroid(0.0);
                const float minPeakLum = peakLum * 0.5f;
                const float cosWin = std::cos(glm::radians(3.0f));
                if (peakLum > 1e-4f) {
                    for (u32 y = 0; y < ch / 2u; ++y) {
                        const float vy = (static_cast<float>(y) + 0.5f) / static_cast<float>(ch);
                        const float ph = vy * 3.14159265359f;
                        const float sinPh = std::sin(ph);
                        const float cosPh = std::cos(ph);
                        for (u32 x = 0; x < cw; ++x) {
                            const std::size_t idx = (static_cast<std::size_t>(y) * cw + x) * 4u;
                            float r = std::max(0.0f, cur[idx + 0]);
                            float g = std::max(0.0f, cur[idx + 1]);
                            float b = std::max(0.0f, cur[idx + 2]);
                            float l = 0.2126f * r + 0.7152f * g + 0.0722f * b;
                            if (l < minPeakLum) continue;
                            const float ux = (static_cast<float>(x) + 0.5f) / static_cast<float>(cw);
                            const float th = (ux - 0.5f) * 6.28318530718f;
                            const glm::vec3 d(sinPh * std::cos(th), cosPh, -sinPh * std::sin(th));
                            if (glm::dot(d, peakRaw) >= cosWin) {
                                centroid += glm::dvec3(d) * static_cast<double>(l * sinPh);
                            }
                        }
                    }
                }
                const double cLen = glm::length(centroid);
                m_envPeakDirLocal = (cLen > 1e-8) ? glm::vec3(centroid / cLen) : peakRaw;
                m_envHasSolarPeak = (peakLum > std::max(35.0f * avgSkyL, 25.0f));
                AETHER_INFO("Renderer", "Loaded HDRI dome (%ux%u, %u mips): avgSkyL=%.3f, peakL=%.1f @ dir=(%.3f,%.3f,%.3f), solarPeak=%d, clamp=%.1f",
                            cw, ch, m_envMipLevels, avgSkyL, peakLum, m_envPeakDirLocal.x, m_envPeakDirLocal.y, m_envPeakDirLocal.z, m_envHasSolarPeak ? 1 : 0, preserveRadiance ? 0.0f : spikeClampL);
                if (preserveRadiance) AETHER_INFO("Renderer", "Authored HDR preserved at source resolution; half storage reciprocal gain=%.6g", m_envStorageScale);
                }
            } else {
                if (rawF) stbi_image_free(rawF);
                AETHER_WARN("Renderer", "Failed to decode HDRI dome: %s", resolvedEnvPath.c_str());
            }
        }
    }
}

void Renderer::resetAccumulation() {
    m_frameIndex = 0;
    m_accumFrameCount = 1;
    m_stillFrames = 0;
    m_dlssNeedsReset = true;
    m_fluidNeedsWarmup = true;
    m_arenaNeedsClear = true;
    m_arenaResidualFrames = 0;
    m_waterWaveNeedsClear = true;
}


void Renderer::updateSet0Bindings(u32 onlySlot) {
    VkAccelerationStructureKHR tlasHandle = m_accel.tlas();
    VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    asWrite.accelerationStructureCount = 1;
    asWrite.pAccelerationStructures = &tlasHandle;

    const u32 texCount = std::min<u32>(m_maxBindlessTextures, static_cast<u32>(m_sceneTextures.size()));
    // syncSceneResources owns texture uploads, including same-handle replacements.
    const bool texturesChanged = referenceFrameWork || m_texturesDirty ||
        m_boundTextures.size() != texCount || (texCount && m_boundTextures[0].sampler != m_linearSampler);
    if (texturesChanged) {
        if (onlySlot < 2u) {
            waitAllInFlight();
            onlySlot = ~0u;
        }
        m_boundTextures.resize(texCount);
        for (u32 i = 0; i < texCount; ++i)
            m_boundTextures[i] = {m_linearSampler, m_sceneTextures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    VkDescriptorImageInfo envInfo{m_envSampler, (m_envMap.view ? m_envMap.view : m_defaultEnvMap.view), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    for (u32 p = 0; p < 2; ++p) {
        if (onlySlot < 2u && p != onlySlot) continue;
        const GpuBuffer& giCurr = (p == 0) ? m_giReservoirCurr : m_giReservoirPrev;
        const GpuBuffer& giPrev = (p == 0) ? m_giReservoirPrev : m_giReservoirCurr;

        VkDescriptorBufferInfo bufInfos[17] = {
            {m_cameraUBO[p].buffer, 0, sizeof(CameraUBO)},
            {m_settingsUBO[p].buffer, 0, sizeof(RenderSettingsUBO)},
            {m_materialSSBO[p].buffer, 0, m_materialSSBO[p].size},
            {m_instanceSSBO[p].buffer, 0, m_instanceSSBO[p].size},
            {m_emissiveSSBO[p].buffer, 0, m_emissiveSSBO[p].size},
            {m_diReservoirCurr.buffer, 0, m_diReservoirCurr.size},
            {m_diReservoirPrev.buffer, 0, m_diReservoirPrev.size},
            {m_radianceCacheSSBO.buffer, 0, m_radianceCacheSSBO.size},
            {m_exposureSSBO.buffer, 0, m_exposureSSBO.size},
            {giCurr.buffer, 0, giCurr.size},
            {giPrev.buffer, 0, giPrev.size},
            {m_dynamicLightSSBO[p].buffer, 0, m_dynamicLightSSBO[p].size},
            {m_particleSSBO.buffer, 0, m_particleSSBO.size},
            {m_projParticleSSBO.buffer, 0, m_projParticleSSBO.size},
            {m_particleEmitterSSBO[p].buffer, 0, m_particleEmitterSSBO[p].size},
            {m_fxSimStateSSBO[p].buffer, 0, m_fxSimStateSSBO[p].size},
            {m_pyroEmissiveCdfSSBO.buffer, 0, m_pyroEmissiveCdfSSBO.size}
        };
        VkDescriptorSet s0 = m_set0[p];
        SceneBindings key{};
        key.set = s0;
        key.tlas = tlasHandle;
        key.generation = m_accel.tlasGeneration();
        key.environment = envInfo.imageView;
        key.sampler = envInfo.sampler;
        static_assert(std::size(bufInfos) == key.buffers.size());
        for (size_t i = 0; i < key.buffers.size(); ++i)
            key.buffers[i] = {bufInfos[i].buffer, bufInfos[i].offset, bufInfos[i].range};
        if (!texturesChanged && m_boundScene[p] == key) continue;
        VkWriteDescriptorSet s0Writes[20]{};
        u32 wc = 0;
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufInfos[0]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufInfos[1]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[2]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[3]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[4]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, s0, 5, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
        if (texCount && (texturesChanged || m_boundScene[p].set != s0)) {
            s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 6, 0, texCount, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, m_boundTextures.data()};
        }
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[5]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[6]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[7]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[8]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[9]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[10]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 13, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envInfo};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[11]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 15, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[12]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 16, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[13]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 17, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[14]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 18, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[15]};
        s0Writes[wc++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 19, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[16]};

        vkUpdateDescriptorSets(m_ctx.device(), wc, s0Writes, 0, nullptr);
        m_boundScene[p] = key;
    }
    m_texturesDirty = false;
}


void Renderer::shutdown() {
    if (m_ctx.device() == VK_NULL_HANDLE) return;

    if (!m_headless && m_swapchain.handle() != VK_NULL_HANDLE && supportsReflex()) {
        VkLatencySleepModeInfoNV modeInfo{VK_STRUCTURE_TYPE_LATENCY_SLEEP_MODE_INFO_NV};
        modeInfo.lowLatencyMode = VK_FALSE;
        modeInfo.lowLatencyBoost = VK_FALSE;
        modeInfo.minimumIntervalUs = 0u;
        vkSetLatencySleepModeNV(m_ctx.device(), m_swapchain.handle(), &modeInfo);
    }
    flushPendingFgPresent();
    for (u32 s = 0; s < 2u; ++s) {
        if (m_inFlightFences[s]) {
            vkWaitForFences(m_ctx.device(), 1, &m_inFlightFences[s], VK_TRUE, 2000000000ull);
        }
    }
    vkQueueWaitIdle(m_ctx.graphicsQueue());
    vkDeviceWaitIdle(m_ctx.device());
    releaseAgentView();

    if (m_imguiInitialized) {
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        m_imguiInitialized = false;
    }
    if (m_imguiPool) { vkDestroyDescriptorPool(m_ctx.device(), m_imguiPool, nullptr); m_imguiPool = VK_NULL_HANDLE; }

    m_dlss.shutdown(m_ctx);

    for (u32 s = 0; s < 2u; ++s) {
        if (m_inFlightFences[s]) { vkDestroyFence(m_ctx.device(), m_inFlightFences[s], nullptr); m_inFlightFences[s] = VK_NULL_HANDLE; }
        if (m_imgAvailSems[s]) { vkDestroySemaphore(m_ctx.device(), m_imgAvailSems[s], nullptr); m_imgAvailSems[s] = VK_NULL_HANDLE; }
    }
    if (m_fgHalfFence) { vkDestroyFence(m_ctx.device(), m_fgHalfFence, nullptr); m_fgHalfFence = VK_NULL_HANDLE; }
    if (m_fgHalfSem) { vkDestroySemaphore(m_ctx.device(), m_fgHalfSem, nullptr); m_fgHalfSem = VK_NULL_HANDLE; }
    if (m_realAvailable) { vkDestroySemaphore(m_ctx.device(), m_realAvailable, nullptr); m_realAvailable = VK_NULL_HANDLE; }
    for (VkSemaphore sem : m_renderDoneSems) {
        if (sem) vkDestroySemaphore(m_ctx.device(), sem, nullptr);
    }
    m_renderDoneSems.clear();

    destroyPipelines();
    destroyBuffer(m_ctx, m_gbufferRt.sbt);
    destroyBuffer(m_ctx, m_gbufferFastRt.sbt);
    destroyBuffer(m_ctx, m_gbufferFastNoBlendRt.sbt);
    destroyBuffer(m_ctx, m_gbufferWetNoBlendRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceSpecRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceSpecFastRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceSpecCoastalRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceSpecWetCoastalRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceGiRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceGiFastQueryRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceGiFastUpdateRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceGiCoastalQueryRt.sbt);
    destroyBuffer(m_ctx,m_wetQuery.sbt);destroyBuffer(m_ctx,m_wetUpdate.sbt);
    destroyBuffer(m_ctx, m_pathtraceGiWetCoastalRt.sbt);
    destroyBuffer(m_ctx, m_pathtraceGiCoastalUpdateRt.sbt);
    if (m_pipelineCache) { vkDestroyPipelineCache(m_ctx.device(), m_pipelineCache, nullptr); m_pipelineCache = VK_NULL_HANDLE; }
    if (m_mainPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_mainPipeLayout, nullptr);
    if (m_restirPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_restirPipeLayout, nullptr);
    if (m_atrousPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_atrousPipeLayout, nullptr);
    if (m_bloomPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_bloomPipeLayout, nullptr);
    if (m_dlssPrepPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_dlssPrepPipeLayout, nullptr);
    if (m_fluidPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_fluidPipeLayout, nullptr);
    if (m_waterWavePipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_waterWavePipeLayout, nullptr);
    if (m_descPool) vkDestroyDescriptorPool(m_ctx.device(), m_descPool, nullptr);
    if (m_set0Layout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_set0Layout, nullptr);
    if (m_set1Layout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_set1Layout, nullptr);
    if (m_set2Layout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_set2Layout, nullptr);
    if (m_dlssPrepSetLayout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_dlssPrepSetLayout, nullptr);
    if (m_fluidSetLayout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_fluidSetLayout, nullptr);
    if (m_waterWaveSetLayout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_waterWaveSetLayout, nullptr);

    destroyResolutionImages();
    destroyImage(m_ctx, m_fluidVelA);
    destroyImage(m_ctx, m_fluidVelB);
    destroyImage(m_ctx, m_fluidFieldA);
    destroyImage(m_ctx, m_fluidFieldB);
    destroyImage(m_ctx, m_fluidPressA);
    destroyImage(m_ctx, m_fluidPressB);
    destroyImage(m_ctx, m_fluidSolidMask);
    destroyImage(m_ctx, m_arenaVelA);
    destroyImage(m_ctx, m_arenaVelB);
    destroyImage(m_ctx, m_arenaFieldA);
    destroyImage(m_ctx, m_arenaFieldB);
    destroyImage(m_ctx, m_arenaPressA);
    destroyImage(m_ctx, m_arenaPressB);
    destroyImage(m_ctx, m_arenaSolidMask);
    destroyImage(m_ctx, m_waterWaveA);
    destroyImage(m_ctx, m_waterWaveB);
    destroyImage(m_ctx, m_envMap);
    destroyImage(m_ctx, m_defaultEnvMap);
    for (auto& t : m_sceneTextures) destroyImage(m_ctx, t);
    m_sceneTextures.clear();

    for (u32 s = 0; s < 2u; ++s) {
        destroyBuffer(m_ctx, m_cameraUBO[s]);
        destroyBuffer(m_ctx, m_settingsUBO[s]);
        destroyBuffer(m_ctx, m_materialSSBO[s]);
        destroyBuffer(m_ctx, m_instanceSSBO[s]);
        destroyBuffer(m_ctx, m_dynamicLightSSBO[s]);
        destroyBuffer(m_ctx, m_particleEmitterSSBO[s]);
        destroyBuffer(m_ctx, m_fxSimStateSSBO[s]);
        destroyBuffer(m_ctx, m_emissiveSSBO[s]);
    }
    destroyBuffer(m_ctx, m_radianceCacheSSBO);
    destroyBuffer(m_ctx, m_exposureSSBO);
    destroyBuffer(m_ctx, m_particleSSBO);
    destroyBuffer(m_ctx, m_projParticleSSBO);
    destroyBuffer(m_ctx, m_pyroEmissiveCdfSSBO);

    if (m_linearSampler) vkDestroySampler(m_ctx.device(), m_linearSampler, nullptr);
    if (m_clampSampler) vkDestroySampler(m_ctx.device(), m_clampSampler, nullptr);
    if (m_envSampler) vkDestroySampler(m_ctx.device(), m_envSampler, nullptr);

    m_accel.shutdown(m_ctx);
    if (!m_headless) m_swapchain.shutdown(m_ctx);
    if (m_reflexSleepSem) { vkDestroySemaphore(m_ctx.device(), m_reflexSleepSem, nullptr); m_reflexSleepSem = VK_NULL_HANDLE; }
    m_ctx.shutdown();
}

} // namespace aether
