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

bool Renderer::runShaderCompileSelfTest() {
    ShaderCompiler compiler;
    const char* shaders[] = {
        "gbuffer.comp", "restir_di.comp", "pathtrace.comp", "restir_gi.comp", "cache_resolve.comp",
        "temporal.comp", "atrous.comp", "auto_exposure.comp",
        "bloom_down.comp", "bloom_up.comp", "tonemap.comp", "dlss_prep.comp"
    };
    bool allOk = true;
    for (const char* name : shaders) {
        std::vector<u32> spv;
        std::string err;
        if (!compiler.compileComputeToSpirv(name, spv, err)) {
            AETHER_ERROR("SelfTest", "Shader %s failed: %s", name, err.c_str());
            allOk = false;
        } else {
            AETHER_INFO("SelfTest", "Shader %-18s compiled (%zu SPIR-V words)", name, spv.size());
        }
    }
    return allOk;
}

bool Renderer::init(GLFWwindow* window, u32 width, u32 height, bool headless) {
    m_window = window;
    m_headless = headless;
    m_width = std::max(64u, width);
    m_height = std::max(64u, height);

    if (!m_ctx.init(window, headless)) return false;
    m_dlss.init(m_ctx);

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
    sci.maxAnisotropy = 8.0f;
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

    m_cameraUBO = createBuffer(m_ctx, sizeof(CameraUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    m_settingsUBO = createBuffer(m_ctx, sizeof(RenderSettingsUBO), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);

    m_materialCap = 128;
    m_instanceCap = 512;
    m_emissiveCap = 2048;
    m_materialSSBO = createBuffer(m_ctx, m_materialCap * sizeof(MaterialGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    m_instanceSSBO = createBuffer(m_ctx, m_instanceCap * sizeof(InstanceGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    m_emissiveSSBO = createBuffer(m_ctx, m_emissiveCap * sizeof(EmissiveTriGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    m_dynamicLightSSBO = createBuffer(m_ctx, MAX_DYNAMIC_LIGHTS * sizeof(DynamicLightGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);

    m_radianceCacheSSBO = createBuffer(m_ctx, RADIANCE_CACHE_SIZE * sizeof(RadianceCacheCellGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_exposureSSBO = createBuffer(m_ctx, sizeof(ExposureStateGPU), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO, true);
    resetCacheAndExposure(13.5f);

    if (!createDescriptorsAndPipelines()) return false;
    createResolutionImages(m_width, m_height, 1.0f);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = m_ctx.commandPool();
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    AETHER_CHECK_VK(vkAllocateCommandBuffers(m_ctx.device(), &cbai, &m_cmd));

    VkSemaphoreCreateInfo semInfo{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &semInfo, nullptr, &m_imgAvailSem));
    AETHER_CHECK_VK(vkCreateSemaphore(m_ctx.device(), &semInfo, nullptr, &m_renderDoneSem));

    VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    fenceInfo.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    AETHER_CHECK_VK(vkCreateFence(m_ctx.device(), &fenceInfo, nullptr, &m_inFlightFence));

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
        ImGui::StyleColorsDark();
        ImGuiStyle& style = ImGui::GetStyle();
        style.WindowRounding = 8.0f;
        style.FrameRounding = 5.0f;
        style.GrabRounding = 4.0f;
        style.Colors[ImGuiCol_WindowBg] = ImVec4(0.07f, 0.08f, 0.10f, 0.86f);
        style.Colors[ImGuiCol_Header] = ImVec4(0.20f, 0.36f, 0.56f, 0.65f);
        style.Colors[ImGuiCol_Button] = ImVec4(0.20f, 0.38f, 0.60f, 0.80f);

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

    return true;
}

void Renderer::resetCacheAndExposure(f32 initialEV100) {
    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        if (m_radianceCacheSSBO.buffer) vkCmdFillBuffer(cmd, m_radianceCacheSSBO.buffer, 0, m_radianceCacheSSBO.size, 0);
        if (m_diReservoirCurr.buffer)   vkCmdFillBuffer(cmd, m_diReservoirCurr.buffer, 0, m_diReservoirCurr.size, 0);
        if (m_diReservoirPrev.buffer)   vkCmdFillBuffer(cmd, m_diReservoirPrev.buffer, 0, m_diReservoirPrev.size, 0);
        if (m_giReservoirCurr.buffer)   vkCmdFillBuffer(cmd, m_giReservoirCurr.buffer, 0, m_giReservoirCurr.size, 0);
        if (m_giReservoirPrev.buffer)   vkCmdFillBuffer(cmd, m_giReservoirPrev.buffer, 0, m_giReservoirPrev.size, 0);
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
    // Set 0: Global scene & Zorah persistent buffers
    VkDescriptorSetLayoutBinding s0Bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 512, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {13, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {14, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
    };
    VkDescriptorBindingFlags s0Flags[15] = {0, 0, 0, 0, 0, 0, VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT, 0, 0, 0, 0, 0, 0, 0, 0};
    VkDescriptorSetLayoutBindingFlagsCreateInfo s0FlagsCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    s0FlagsCI.bindingCount = 15;
    s0FlagsCI.pBindingFlags = s0Flags;

    VkDescriptorSetLayoutCreateInfo s0CI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    s0CI.pNext = &s0FlagsCI;
    s0CI.bindingCount = 15;
    s0CI.pBindings = s0Bindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &s0CI, nullptr, &m_set0Layout));

    // Set 1: Storage & sampled pipeline images (Diffuse + Specular Split NRD)
    VkDescriptorSetLayoutBinding s1Bindings[] = {
        {0,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9,  VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {12, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {13, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {15, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {16, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {17, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {18, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {19, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {20, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {21, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {22, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {23, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {24, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {25, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {26, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {27, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {28, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {29, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {30, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr}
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

    // Set 2 (DLSS Prep): 7 writeonly storage images (color, motion, depth, diffAlbedo, specAlbedo, normalsRough, specHitDist)
    VkDescriptorSetLayoutBinding dlssPrepBindings[7]{};
    for (u32 i = 0; i < 7; ++i) {
        dlssPrepBindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dlssPrepCI{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlssPrepCI.bindingCount = 7;
    dlssPrepCI.pBindings = dlssPrepBindings;
    AETHER_CHECK_VK(vkCreateDescriptorSetLayout(m_ctx.device(), &dlssPrepCI, nullptr, &m_dlssPrepSetLayout));

    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 64},
        {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 8},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2048},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 128}
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 48;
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

    dsai.pSetLayouts = s1Layouts;
    AETHER_CHECK_VK(vkAllocateDescriptorSets(m_ctx.device(), &dsai, m_set1.data()));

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

    // Load persistent Vulkan driver pipeline cache from disk
    {
        std::vector<u8> cacheBytes;
        std::filesystem::path pipeCachePath = m_shaderCompiler.shaderDir() / ".cache" / "vulkan_pipelines.bin";
        if (std::filesystem::exists(pipeCachePath)) {
            std::ifstream ifs(pipeCachePath, std::ios::binary | std::ios::ate);
            if (ifs) {
                std::streamsize sz = ifs.tellg();
                if (sz > 0) {
                    ifs.seekg(0, std::ios::beg);
                    cacheBytes.resize(static_cast<std::size_t>(sz));
                    if (!ifs.read(reinterpret_cast<char*>(cacheBytes.data()), sz)) cacheBytes.clear();
                }
            }
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        pcci.initialDataSize = cacheBytes.size();
        pcci.pInitialData = cacheBytes.empty() ? nullptr : cacheBytes.data();
        AETHER_CHECK_VK(vkCreatePipelineCache(m_ctx.device(), &pcci, nullptr, &m_pipelineCache));
    }

    return reloadShaders();
}

bool Renderer::reloadShaders() {
    vkDeviceWaitIdle(m_ctx.device());
    auto t0 = std::chrono::steady_clock::now();

    auto buildCompute = [&](const char* file, VkPipelineLayout layout, VkPipeline& target) -> bool {
        VkShaderModule mod = m_shaderCompiler.createComputeShaderModule(m_ctx.device(), file);
        if (!mod) return false;

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = layout;

        VkPipeline newPipe = VK_NULL_HANDLE;
        VkResult res = vkCreateComputePipelines(m_ctx.device(), m_pipelineCache, 1, &cpci, nullptr, &newPipe);
        vkDestroyShaderModule(m_ctx.device(), mod, nullptr);
        if (res != VK_SUCCESS) return false;

        if (target) vkDestroyPipeline(m_ctx.device(), target, nullptr);
        target = newPipe;
        return true;
    };

    bool ok = true;
    ok &= buildCompute("gbuffer.comp", m_mainPipeLayout, m_gbufferPipe);
    ok &= buildCompute("restir_di.comp", m_restirPipeLayout, m_restirDIPipe);
    ok &= buildCompute("pathtrace.comp", m_mainPipeLayout, m_pathtracePipe);
    ok &= buildCompute("restir_gi.comp", m_restirPipeLayout, m_restirGIPipe);
    ok &= buildCompute("cache_resolve.comp", m_mainPipeLayout, m_cacheResolvePipe);
    ok &= buildCompute("temporal.comp", m_mainPipeLayout, m_temporalPipe);
    ok &= buildCompute("atrous.comp", m_atrousPipeLayout, m_atrousPipe);
    ok &= buildCompute("auto_exposure.comp", m_mainPipeLayout, m_autoExposurePipe);
    ok &= buildCompute("bloom_down.comp", m_bloomPipeLayout, m_bloomDownPipe);
    ok &= buildCompute("bloom_up.comp", m_bloomPipeLayout, m_bloomUpPipe);
    ok &= buildCompute("tonemap.comp", m_mainPipeLayout, m_tonemapPipe);
    ok &= buildCompute("dlss_prep.comp", m_dlssPrepPipeLayout, m_dlssPrepPipe);

    if (ok) {
        // Persist updated driver pipeline cache back to disk
        if (m_pipelineCache) {
            std::size_t dataSize = 0;
            if (vkGetPipelineCacheData(m_ctx.device(), m_pipelineCache, &dataSize, nullptr) == VK_SUCCESS && dataSize > 0) {
                std::vector<u8> data(dataSize);
                if (vkGetPipelineCacheData(m_ctx.device(), m_pipelineCache, &dataSize, data.data()) == VK_SUCCESS) {
                    std::error_code ec;
                    std::filesystem::path cacheDir = m_shaderCompiler.shaderDir() / ".cache";
                    std::filesystem::create_directories(cacheDir, ec);
                    std::filesystem::path outPath = cacheDir / "vulkan_pipelines.bin";
                    std::filesystem::path tmpPath = outPath;
                    tmpPath += ".tmp";
                    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
                    if (ofs) {
                        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(dataSize));
                        ofs.close();
                        std::filesystem::rename(tmpPath, outPath, ec);
                    }
                }
            }
        }
        f64 ms = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - t0).count();
        AETHER_INFO("Renderer", "All 11 Zorah/RT compute pipelines loaded in %.1f ms from %s",
            ms, m_shaderCompiler.shaderDir().string().c_str());
        resetAccumulation();
    }
    return ok;
}

void Renderer::destroyPipelines() {
    auto killPipe = [&](VkPipeline& p) { if (p) { vkDestroyPipeline(m_ctx.device(), p, nullptr); p = VK_NULL_HANDLE; } };
    killPipe(m_gbufferPipe);
    killPipe(m_restirDIPipe);
    killPipe(m_pathtracePipe);
    killPipe(m_restirGIPipe);
    killPipe(m_cacheResolvePipe);
    killPipe(m_temporalPipe);
    killPipe(m_atrousPipe);
    killPipe(m_autoExposurePipe);
    killPipe(m_bloomDownPipe);
    killPipe(m_bloomUpPipe);
    killPipe(m_tonemapPipe);
    killPipe(m_dlssPrepPipe);
}

void Renderer::createResolutionImages(u32 outW, u32 outH, f32 renderScale) {
    m_activeRenderScale = std::clamp(renderScale, 0.5f, 1.0f);
    m_renderWidth  = std::max(64u, static_cast<u32>(std::round(outW * m_activeRenderScale)));
    m_renderHeight = std::max(64u, static_cast<u32>(std::round(outH * m_activeRenderScale)));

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
    m_historyRadiance    = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_historyRadiancePrev= createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_specHistory        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_specHistoryPrev    = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_historyMoments     = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_historyMomentsPrev = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_currNormalDepthOut = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_denoisePing        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_denoisePong     = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_specPing        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_specPong        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_currMoments     = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32G32B32A32_SFLOAT, rwStorage);
    m_albedoHistory   = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_outputLDR       = createImage2D(m_ctx, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_taaCurr         = createImage2D(m_ctx, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_taaHistory      = createImage2D(m_ctx, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);

    // DLSS 4.5 (SR + RR) prepared inputs & full-res HDR output
    m_dlssColor        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssMotion       = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16_SFLOAT, rwStorage);
    m_dlssDepth        = createImage2D(m_ctx, rw, rh, VK_FORMAT_R32_SFLOAT, rwStorage);
    m_dlssDiffAlbedo   = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssSpecAlbedo   = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssNormalsRough = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssSpecHitDist  = createImage2D(m_ctx, rw, rh, VK_FORMAT_R16_SFLOAT, rwStorage);
    m_dlssOutput       = createImage2D(m_ctx, outW, outH, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
    m_dlssNeedsReset   = true;

    VkDeviceSize resBufSz = static_cast<VkDeviceSize>(rw) * rh * sizeof(DIReservoirGPU);
    m_diReservoirCurr = createBuffer(m_ctx, resBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_diReservoirPrev = createBuffer(m_ctx, resBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    VkDeviceSize giBufSz = static_cast<VkDeviceSize>(rw) * rh * sizeof(GIReservoirGPU);
    m_giReservoirCurr = createBuffer(m_ctx, giBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_giReservoirPrev = createBuffer(m_ctx, giBufSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);
    m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdFillBuffer(cmd, m_diReservoirCurr.buffer, 0, resBufSz, 0);
        vkCmdFillBuffer(cmd, m_diReservoirPrev.buffer, 0, resBufSz, 0);
        vkCmdFillBuffer(cmd, m_giReservoirCurr.buffer, 0, giBufSz, 0);
        vkCmdFillBuffer(cmd, m_giReservoirPrev.buffer, 0, giBufSz, 0);
        transitionImageLayout(cmd, m_taaHistory.image, m_taaHistory.currentLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        m_taaHistory.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        transitionImageLayout(cmd, m_dlssOutput.image, m_dlssOutput.currentLayout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        m_dlssOutput.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    });

    u32 bw = std::max(2u, rw / 2);
    u32 bh = std::max(2u, rh / 2);
    for (u32 i = 0; i < BLOOM_MIPS; ++i) {
        m_bloomMips[i] = createImage2D(m_ctx, bw, bh, VK_FORMAT_R16G16B16A16_SFLOAT, rwStorage);
        bw = std::max(2u, bw / 2);
        bh = std::max(2u, bh / 2);
    }

    updateStaticDescriptorBindings();
    resetAccumulation();
}

void Renderer::destroyResolutionImages() {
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
    destroyImage(m_ctx, m_taaCurr);
    destroyImage(m_ctx, m_taaHistory);
    destroyImage(m_ctx, m_dlssColor);
    destroyImage(m_ctx, m_dlssMotion);
    destroyImage(m_ctx, m_dlssDepth);
    destroyImage(m_ctx, m_dlssDiffAlbedo);
    destroyImage(m_ctx, m_dlssSpecAlbedo);
    destroyImage(m_ctx, m_dlssNormalsRough);
    destroyImage(m_ctx, m_dlssSpecHitDist);
    destroyImage(m_ctx, m_dlssOutput);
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
            {29, ndWriteV}
        };
        VkDescriptorImageInfo imgInfos[40]{};
        VkWriteDescriptorSet writes[40]{};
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

        auto addSampler = [&](u32 binding, VkImageView view) {
            imgInfos[wc] = {m_clampSampler, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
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

        vkUpdateDescriptorSets(m_ctx.device(), wc, writes, 0, nullptr);
    }

    // Bind DLSS Prep output images (set 2, bindings 0..6)
    {
        VkImageView prepViews[7] = {
            m_dlssColor.view, m_dlssMotion.view, m_dlssDepth.view,
            m_dlssDiffAlbedo.view, m_dlssSpecAlbedo.view, m_dlssNormalsRough.view, m_dlssSpecHitDist.view
        };
        VkDescriptorImageInfo pInfos[7]{};
        VkWriteDescriptorSet pWrites[7]{};
        for (u32 i = 0; i < 7; ++i) {
            pInfos[i] = {VK_NULL_HANDLE, prepViews[i], VK_IMAGE_LAYOUT_GENERAL};
            pWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            pWrites[i].dstSet = m_dlssPrepSet;
            pWrites[i].dstBinding = i;
            pWrites[i].descriptorCount = 1;
            pWrites[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            pWrites[i].pImageInfo = &pInfos[i];
        }
        vkUpdateDescriptorSets(m_ctx.device(), 7, pWrites, 0, nullptr);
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

void Renderer::resize(u32 width, u32 height) {
    if (width < 16 || height < 16) return;
    vkDeviceWaitIdle(m_ctx.device());
    if (!m_headless) {
        m_swapchain.recreate(m_ctx, width, height);
        m_width = m_swapchain.extent().width;
        m_height = m_swapchain.extent().height;
    } else {
        m_width = width;
        m_height = height;
    }
    destroyResolutionImages();
    createResolutionImages(m_width, m_height, m_activeRenderScale);
}

void Renderer::syncSceneResources(Scene& scene) {
    m_accel.syncSceneMeshes(m_ctx, scene);

    if (m_syncedTexVersion != scene.textureVersion() || m_syncedTexCount != scene.textures().size() || m_sceneTextures.empty()) {
        auto texT0 = std::chrono::steady_clock::now();
        vkDeviceWaitIdle(m_ctx.device());
        for (auto& t : m_sceneTextures) destroyImage(m_ctx, t);
        m_sceneTextures.clear();

        u64 totalVramBytes = 0;
        u32 bc1Count = 0, bc3Count = 0;
        for (const auto& td : scene.textures()) {
            m_sceneTextures.push_back(uploadTexture(m_ctx, td));
            totalVramBytes += td.pixels.size();
            if (td.format == TextureFormat::BC1) ++bc1Count;
            else if (td.format == TextureFormat::BC3) ++bc3Count;
        }
        m_syncedTexCount = static_cast<u32>(m_sceneTextures.size());
        m_syncedTexVersion = scene.textureVersion();
        f64 texMs = std::chrono::duration<f64, std::milli>(std::chrono::steady_clock::now() - texT0).count();
        AETHER_INFO("Renderer", "Uploaded %u textures (BC1=%u, BC3=%u, %.1f MB VRAM) in %.1f ms",
            m_syncedTexCount, bc1Count, bc3Count, static_cast<f64>(totalVramBytes) / (1024.0 * 1024.0), texMs);
    }

    namespace fs = std::filesystem;
    std::string resolvedEnvPath;
    const auto& envPathRaw = scene.environment().envMapPath;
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

    const bool preserveRadiance = scene.environment().envMapPreserveRadiance;
    if (resolvedEnvPath != m_loadedEnvMapPath || preserveRadiance != m_loadedEnvPreservesRadiance) {
        m_loadedEnvPreservesRadiance = preserveRadiance;
        m_envStorageScale = 1.0f;
        vkDeviceWaitIdle(m_ctx.device());
        destroyImage(m_ctx, m_envMap);
        m_envMipLevels = 1;
        m_loadedEnvMapPath = resolvedEnvPath;

        if (!resolvedEnvPath.empty()) {
            int w = 0, h = 0, comp = 0;
            float* rawF = stbi_loadf(resolvedEnvPath.c_str(), &w, &h, &comp, 4);
            if (rawF && w > 0 && h > 0) {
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

                std::vector<float> envLum;
                if (preserveRadiance) {
                    float peakChannel = 1.0f;
                    envLum.resize(static_cast<std::size_t>(cw) * ch);
                    for (u32 i = 0; i < cw * ch; ++i) {
                        const float r = std::max(0.0f, cur[i * 4u + 0]);
                        const float g = std::max(0.0f, cur[i * 4u + 1]);
                        const float b = std::max(0.0f, cur[i * 4u + 2]);
                        peakChannel = std::max(peakChannel, std::max(r, std::max(g, b)));
                        envLum[i] = std::max(0.2126f * r + 0.7152f * g + 0.0722f * b,
                                             std::max(r, std::max(g, b)) * 0.25f);
                    }
                    m_envStorageScale = std::max(1.0f, peakChannel / 30000.0f);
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
                        // Alpha stores spherical-area-weighted importance for the mip hierarchy.
                        // Dilate by 3x3 max so piecewise-constant texel PDFs strictly upper-bound
                        // bilinearly filtered HDR lookups at sharp solar-disk boundaries (zero bias).
                        float importance = 1.0f;
                        if (preserveRadiance) {
                            float maxL = envLum[i];
                            for (int dy = -1; dy <= 1; ++dy) {
                                const u32 ny = static_cast<u32>(std::clamp(static_cast<int>(y) + dy, 0, static_cast<int>(ch) - 1));
                                for (int dx = -1; dx <= 1; ++dx) {
                                    const u32 nx = static_cast<u32>((static_cast<int>(x) + dx + static_cast<int>(cw)) % static_cast<int>(cw));
                                    maxL = std::max(maxL, envLum[static_cast<std::size_t>(ny) * cw + nx]);
                                }
                            }
                            importance = maxL * rowSin / m_envStorageScale;
                        }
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
                AETHER_INFO("Renderer", "Loaded HDRI dome (%ux%u, %u mips): avgSkyL=%.3f, peakL=%.1f @ dir=(%.3f,%.3f,%.3f), clamp=%.1f",
                            cw, ch, m_envMipLevels, avgSkyL, peakLum, m_envPeakDirLocal.x, m_envPeakDirLocal.y, m_envPeakDirLocal.z, preserveRadiance ? 0.0f : spikeClampL);
                if (preserveRadiance) AETHER_INFO("Renderer", "Authored HDR preserved at source resolution; half storage reciprocal gain=%.6g", m_envStorageScale);
            } else {
                if (rawF) stbi_image_free(rawF);
                AETHER_WARN("Renderer", "Failed to decode HDRI dome: %s", resolvedEnvPath.c_str());
            }
        }
    }
}

void Renderer::resetAccumulation() {
    m_accumFrameCount = 1;
    m_stillFrames = 0;
}

void Renderer::updateSceneBuffers(Scene& scene, const PhysicalCamera& camera, const RendererSettings& settings, f32 totalTime, f32 dt) {
    CameraUBO camUbo{};
    camera.fillUBO(camUbo);
    if (m_frameIndex > 0u && glm::distance(glm::vec3(camUbo.position), glm::vec3(camUbo.prevPosition)) > 1.35f) {
        m_dlssNeedsReset = true;
    }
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

    sUbo.flags = (settings.denoiserEnabled ? RF_DENOISER : 0u)
               | ((settings.dofEnabled && !m_dlssActiveThisFrame) ? RF_DOF : 0u)
               | (settings.volumetricEnabled ? RF_VOLUMETRIC : 0u)
               | (settings.bloomEnabled ? RF_BLOOM : 0u)
               | (settings.vignetteEnabled ? RF_VIGNETTE : 0u)
               | (settings.dispersionEnabled ? RF_DISPERSION : 0u)
               | (settings.restirDIEnabled ? RF_RESTIR_DI : 0u)
               | ((settings.restirDIEnabled && settings.restirGIEnabled) ? RF_RESTIR_GI : 0u)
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
               | (dlssRRMode ? RF_DLSS_RR : 0u);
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

    // Upload dynamic analytic point/spot lights (+ optional camera-mounted player flashlight)
    std::vector<DynamicLightGPU> dynLights;
    dynLights.reserve(scene.dynamicLights().size() + 1u);
    for (const auto& dl : scene.dynamicLights()) {
        if (dynLights.size() < MAX_DYNAMIC_LIGHTS) dynLights.push_back(dl);
    }
    if (settings.flashlightEnabled && dynLights.size() < MAX_DYNAMIC_LIGHTS) {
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
    sUbo.dynamicLightCount = static_cast<u32>(dynLights.size());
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
        std::vector<MaterialGPU> gpuMats(matCount);
        for (u32 i = 0; i < matCount; ++i) gpuMats[i] = scene.materials()[i].gpu;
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

void Renderer::updateSet0Bindings() {
    VkAccelerationStructureKHR tlasHandle = m_accel.tlas();
    VkWriteDescriptorSetAccelerationStructureKHR asWrite{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR};
    asWrite.accelerationStructureCount = 1;
    asWrite.pAccelerationStructures = &tlasHandle;

    std::vector<VkDescriptorImageInfo> texInfos;
    u32 texCount = std::min<u32>(512, static_cast<u32>(m_sceneTextures.size()));
    for (u32 i = 0; i < texCount; ++i) {
        texInfos.push_back({m_linearSampler, m_sceneTextures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL});
    }
    VkDescriptorImageInfo envInfo{m_envSampler, (m_envMap.view ? m_envMap.view : m_defaultEnvMap.view), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    for (u32 p = 0; p < 2; ++p) {
        const GpuBuffer& giCurr = (p == 0) ? m_giReservoirCurr : m_giReservoirPrev;
        const GpuBuffer& giPrev = (p == 0) ? m_giReservoirPrev : m_giReservoirCurr;

        VkDescriptorBufferInfo bufInfos[12] = {
            {m_cameraUBO.buffer, 0, sizeof(CameraUBO)},
            {m_settingsUBO.buffer, 0, sizeof(RenderSettingsUBO)},
            {m_materialSSBO.buffer, 0, m_materialSSBO.size},
            {m_instanceSSBO.buffer, 0, m_instanceSSBO.size},
            {m_emissiveSSBO.buffer, 0, m_emissiveSSBO.size},
            {m_diReservoirCurr.buffer, 0, m_diReservoirCurr.size},
            {m_diReservoirPrev.buffer, 0, m_diReservoirPrev.size},
            {m_radianceCacheSSBO.buffer, 0, m_radianceCacheSSBO.size},
            {m_exposureSSBO.buffer, 0, m_exposureSSBO.size},
            {giCurr.buffer, 0, giCurr.size},
            {giPrev.buffer, 0, giPrev.size},
            {m_dynamicLightSSBO.buffer, 0, m_dynamicLightSSBO.size}
        };
        VkDescriptorSet s0 = m_set0[p];
        VkWriteDescriptorSet s0Writes[15]{};
        s0Writes[0]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 0,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufInfos[0]};
        s0Writes[1]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 1,  0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &bufInfos[1]};
        s0Writes[2]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 2,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[2]};
        s0Writes[3]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 3,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[3]};
        s0Writes[4]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 4,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[4]};
        s0Writes[5]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &asWrite, s0, 5, 0, 1, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR};
        s0Writes[6]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 6,  0, texCount, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, texInfos.data()};
        s0Writes[7]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 7,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[5]};
        s0Writes[8]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 8,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[6]};
        s0Writes[9]  = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 9,  0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[7]};
        s0Writes[10] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[8]};
        s0Writes[11] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[9]};
        s0Writes[12] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[10]};
        s0Writes[13] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 13, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &envInfo};
        s0Writes[14] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, s0, 14, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &bufInfos[11]};

        vkUpdateDescriptorSets(m_ctx.device(), 15, s0Writes, 0, nullptr);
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
        return;
    }
    UpscalerMode prevMode = m_dlss.activeMode();
    bool wasReady = m_dlss.isFeatureReady(settings.upscalerMode);
    if (m_dlss.ensureFeature(m_ctx, settings.upscalerMode, m_renderWidth, m_renderHeight, m_width, m_height)) {
        m_dlssActiveThisFrame = true;
        if (!wasReady || prevMode != settings.upscalerMode) {
            m_dlssNeedsReset = true;
        }
    } else {
        m_dlssActiveThisFrame = false;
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

    f32 ev100 = camera.autoExposure ? readExposureState().adaptedEV100 : camera.computeManualEV100();
    f32 bloomThresholdNits = 3.2f * 1.2f * std::exp2(ev100);

    m_renderGraph.beginFrame(m_ctx, cmd);

    if (settings.restirDIEnabled) {
        m_renderGraph.addPass("GBufferRT", {
            {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_albedo,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
        }, [&](VkCommandBuffer c) {
            vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_gbufferPipe);
            VkDescriptorSet sets[2] = {s0, s1};
            vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
            vkCmdDispatch(c, gx, gy, 1);
        });

        if (m_emissiveCount > 0u) {
            m_renderGraph.addPass("ReSTIR_DI_Init", {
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

    std::vector<PassResourceAccess> ptAccess = {
        {&m_rawRadiance,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_specRaw,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_albedo,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_directSpec,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
    };
    if (dlssRR) {
        ptAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
    }
    m_renderGraph.addPass("PathTrace_GI", ptAccess, [&](VkCommandBuffer c) {
        vkCmdBindPipeline(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_pathtracePipe);
        VkDescriptorSet sets[2] = {s0, s1};
        vkCmdBindDescriptorSets(c, VK_PIPELINE_BIND_POINT_COMPUTE, m_mainPipeLayout, 0, 2, sets, 0, nullptr);
        vkCmdDispatch(c, gx, gy, 1);
    });

    if (settings.radianceCacheEnabled) {
        m_renderGraph.addPass("CacheResolve", {}, [&](VkCommandBuffer c) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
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

    // Run ReSTIR GI: full temporal+spatial for SVGF/DLSS-SR; SINGLE temporally-independent non-persistent wide-ring
    // spatial RIS pass ONLY (Pass 0 skipped -> 0.0 temporal correlation, <0.5% spatial overlap -> zero clouds,
    // zero moving temporal noise, AND zero dark-alcove white firefly boiling) under DLSS-RR!
    if (settings.restirDIEnabled && settings.restirGIEnabled) {
        if (!dlssRR) {
            m_renderGraph.addPass("ReSTIR_GI_Temp", {
                {&m_gPosDepth,   VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_gGeomNormal, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_normalDepth, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {&m_motionId,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
                {ndRead,         VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
            }, [&](VkCommandBuffer c) {
                VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
                mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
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
        }

        m_renderGraph.addPass(dlssRR ? "ReSTIR_GI_RIS" : "ReSTIR_GI_Spat", {
            {&m_gPosDepth,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_gGeomNormal,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_normalDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_motionId,       VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
            {&m_rawRadiance,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_specRaw,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
            {&m_directRadiance, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT}
        }, [&](VkCommandBuffer c) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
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
            prepAccess.push_back({&m_denoisePong,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            prepAccess.push_back({ndRead,             VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            prepAccess.push_back({ndWrite,            VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({specRead,           VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT});
            prepAccess.push_back({specWrite,          VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
            prepAccess.push_back({&m_specPong,        VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT});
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
        });
    }

    if (settings.bloomEnabled) {
        for (u32 i = 0; i < BLOOM_MIPS; ++i) {
            GpuImage* srcImg = (i == 0) ? (dlssActive ? &m_dlssOutput : &m_denoisePong) : &m_bloomMips[i - 1];
            GpuImage* dstImg = &m_bloomMips[i];
            i32 srcW = static_cast<i32>(srcImg->width);
            i32 srcH = static_cast<i32>(srcImg->height);

            std::vector<PassResourceAccess> bAccess = {
                {srcImg, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
                {dstImg, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
            };
            if (i == 0 && !dlssActive) {
                bAccess.push_back({&m_albedo, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
                bAccess.push_back({&m_specPong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
            } else if (i == 0 && dlssRR) {
                bAccess.push_back({&m_specPong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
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
        {&m_normalDepth,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_motionId,     VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_currMoments,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_gPosDepth,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_rawRadiance,  VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT},
        {&m_bloomMips[0], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_taaHistory,   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT},
        {&m_taaCurr,      VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT},
        {&m_outputLDR,    VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT}
    };
    if (dlssActive) {
        tmAccess.push_back({&m_dlssOutput, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        if (dlssRR) {
            tmAccess.push_back({&m_specPong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        }
    } else {
        tmAccess.push_back({&m_denoisePong, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
        tmAccess.push_back({&m_specPong,    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT});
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
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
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

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &m_imgAvailSem;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m_cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &m_renderDoneSem;
    AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));

    VkSwapchainKHR sc = m_swapchain.handle();
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &m_renderDoneSem;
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
                                            : (m_drsAvgGpuMs * 0.82f + static_cast<f32>(lastGpuMs) * 0.18f);
    if (m_drsCooldown > 0u) { --m_drsCooldown; return; }

    static constexpr f32 kScaleLadder[7] = {0.50f, 0.55f, 0.60f, 0.67f, 0.75f, 0.85f, 1.00f};
    const f32 budgetMs = 1000.0f / std::max(15.0f, settings.targetFps);
    const f32 minS = std::clamp(settings.minRenderScale, 0.50f, 1.00f);
    const f32 maxS = std::clamp(settings.maxRenderScale, minS, 1.00f);

    int curIdx = 0;
    f32 bestDist = 1e9f;
    for (int i = 0; i < 7; ++i) {
        f32 d = std::abs(kScaleLadder[i] - m_activeRenderScale);
        if (d < bestDist) { bestDist = d; curIdx = i; }
    }

    int nextIdx = curIdx;
    if (m_drsAvgGpuMs > budgetMs * 1.06f && curIdx > 0) {
        nextIdx = curIdx - 1;
    } else if (m_drsAvgGpuMs < budgetMs * 0.82f && curIdx < 6) {
        nextIdx = curIdx + 1;
    }

    f32 desired = std::clamp(kScaleLadder[nextIdx], minS, maxS);
    if (std::abs(desired - m_activeRenderScale) > 0.01f) {
        vkDeviceWaitIdle(m_ctx.device());
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, desired);
        m_drsCooldown = 18u;
        AETHER_INFO("DRS", "Adjusted render scale -> %.2f (%ux%u internal, avg GPU %.2f ms vs %.1f ms target)",
            m_activeRenderScale, m_renderWidth, m_renderHeight, m_drsAvgGpuMs, budgetMs);
    }
}

void Renderer::renderInteractiveFrame(Scene& scene, PhysicalCamera& camera, const RendererSettings& settings,
                                      f32 totalTime, f32 dt, bool sceneSimulating,
                                      const std::function<void(VkCommandBuffer)>& drawImGuiOverlay) {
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

    VkImage swapImg = m_swapchain.image(imgIndex);
    transitionImageLayout(m_cmd, m_outputLDR.image, m_outputLDR.currentLayout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    m_outputLDR.currentLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

    transitionImageLayout(m_cmd, swapImg, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, VK_ACCESS_2_NONE,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

    VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[1] = {static_cast<i32>(m_width), static_cast<i32>(m_height), 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstOffsets[1] = {static_cast<i32>(m_swapchain.extent().width), static_cast<i32>(m_swapchain.extent().height), 1};
    VkBlitImageInfo2 blitInfo{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
    blitInfo.srcImage = m_outputLDR.image;
    blitInfo.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    blitInfo.dstImage = swapImg;
    blitInfo.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    blitInfo.regionCount = 1;
    blitInfo.pRegions = &blit;
    blitInfo.filter = VK_FILTER_NEAREST;
    vkCmdBlitImage2(m_cmd, &blitInfo);

    transitionImageLayout(m_cmd, swapImg, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

    if (m_imguiInitialized && drawImGuiOverlay) {
        VkRenderingAttachmentInfo colorAtt{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        colorAtt.imageView = m_swapchain.imageView(imgIndex);
        colorAtt.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        colorAtt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        colorAtt.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        VkRenderingInfo rendInfo{VK_STRUCTURE_TYPE_RENDERING_INFO};
        rendInfo.renderArea = {{0, 0}, m_swapchain.extent()};
        rendInfo.layerCount = 1;
        rendInfo.colorAttachmentCount = 1;
        rendInfo.pColorAttachments = &colorAtt;

        vkCmdBeginRendering(m_cmd, &rendInfo);
        drawImGuiOverlay(m_cmd);
        vkCmdEndRendering(m_cmd);
    }

    transitionImageLayout(m_cmd, swapImg, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
        VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE);

    AETHER_CHECK_VK(vkEndCommandBuffer(m_cmd));

    VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &m_imgAvailSem;
    si.pWaitDstStageMask = &waitStage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &m_cmd;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &m_renderDoneSem;
    AETHER_CHECK_VK(vkQueueSubmit(m_ctx.graphicsQueue(), 1, &si, m_inFlightFence));

    VkSwapchainKHR sc = m_swapchain.handle();
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &m_renderDoneSem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &sc;
    pi.pImageIndices = &imgIndex;
    VkResult pres = vkQueuePresentKHR(m_ctx.graphicsQueue(), &pi);
    if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR || swapSuboptimal) {
        int w = 0, h = 0;
        glfwGetFramebufferSize(m_window, &w, &h);
        if (w > 0 && h > 0) resize(static_cast<u32>(w), static_cast<u32>(h));
    }

    ++m_frameIndex;
}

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
                                 const std::string& camMotionMode) {
    if (std::abs(settings.renderScale - m_activeRenderScale) > 0.01f) {
        destroyResolutionImages();
        createResolutionImages(m_width, m_height, settings.renderScale);
    }
    const bool isGameplayDemo = (camMotionMode == "gameplay-sponza" || camMotionMode == "gameplay-night"
                               || camMotionMode == "gameplay-jungle" || camMotionMode == "ragdoll-sponza");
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
        } else if (camMotionMode == "gameplay-night") {
            gpStart = glm::vec3(5.4f, 0.0f, 0.0f);
            gpYaw = -glm::half_pi<f32>();
        } else if (camMotionMode == "gameplay-jungle") {
            gpStart = glm::vec3(-11.8f, -2.2f, -12.4f);
            gpYaw = glm::radians(-135.0f);
        }
        charCtrl.useActiveRagdoll = (camMotionMode == "ragdoll-sponza");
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
    std::FILE* rawFile = std::fopen(outRawPath.c_str(), "wb");
    if (!rawFile) {
        AETHER_ERROR("Video", "Failed to open raw output file: %s", outRawPath.c_str());
        return false;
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
            m_ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                VkImageLayout prev = m_outputLDR.currentLayout;
                transitionImageLayout(cmd, m_outputLDR.image, prev, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

                VkBufferImageCopy copy{};
                copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                copy.imageExtent = {m_outputLDR.width, m_outputLDR.height, 1};
                vkCmdCopyImageToBuffer(cmd, m_outputLDR.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf, 1, &copy);

                transitionImageLayout(cmd, m_outputLDR.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prev,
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

            if (camMotionMode == "ragdoll-sponza") {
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

    std::fclose(rawFile);
    if (csvFile) std::fclose(csvFile);
    vmaDestroyBuffer(m_ctx.allocator(), readbackBuf, readbackAlloc);

    f64 denom = static_cast<f64>(std::max(1u, frames));
    f64 avgMs = sumGpuMs / denom;
    f64 avgFps = (avgMs > 0.01) ? (1000.0 / avgMs) : 0.0;
    std::vector<f64> sortedMs = frameMsList;
    std::sort(sortedMs.begin(), sortedMs.end());
    f64 minMs = sortedMs.empty() ? 0.0 : sortedMs.front();
    f64 maxMs = sortedMs.empty() ? 0.0 : sortedMs.back();
    f64 p95Ms = sortedMs.empty() ? 0.0 : sortedMs[std::min(sortedMs.size() - 1, static_cast<std::size_t>(sortedMs.size() * 0.95))];
    f64 p99Ms = sortedMs.empty() ? 0.0 : sortedMs[std::min(sortedMs.size() - 1, static_cast<std::size_t>(sortedMs.size() * 0.99))];

    AETHER_INFO("Video", "Recorded %u 1-SPP real-time frames [%s] (%ux%u internal -> %ux%u output, scale=%.2f) -> %s",
        frames, camMotionMode.c_str(), m_renderWidth, m_renderHeight, m_outputLDR.width, m_outputLDR.height, m_activeRenderScale, outRawPath.c_str());
    AETHER_INFO("Video", "  GPU Frame: avg=%.3f ms (%.1f FPS) | min=%.3f ms | p95=%.3f ms (%.1f FPS) | p99=%.3f ms | max=%.3f ms",
        avgMs, avgFps, minMs, p95Ms, (p95Ms > 0.01 ? 1000.0 / p95Ms : 0.0), p99Ms, maxMs);
    for (std::size_t pi = 0; pi < sumPassMs.size(); ++pi) {
        AETHER_INFO("Video", "    %-16s : %.3f ms", passNames[pi].c_str(), sumPassMs[pi] / denom);
    }
    return true;
}

bool Renderer::captureOutputPNG(const std::string& outPngPath) {
    vkDeviceWaitIdle(m_ctx.device());
    return saveImageToPNG(m_ctx, m_outputLDR, outPngPath);
}

void Renderer::shutdown() {
    if (m_ctx.device() == VK_NULL_HANDLE) return;
    vkDeviceWaitIdle(m_ctx.device());

    if (m_imguiInitialized) {
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        m_imguiInitialized = false;
    }
    if (m_imguiPool) vkDestroyDescriptorPool(m_ctx.device(), m_imguiPool, nullptr);

    if (m_inFlightFence) vkDestroyFence(m_ctx.device(), m_inFlightFence, nullptr);
    if (m_imgAvailSem) vkDestroySemaphore(m_ctx.device(), m_imgAvailSem, nullptr);
    if (m_renderDoneSem) vkDestroySemaphore(m_ctx.device(), m_renderDoneSem, nullptr);

    m_dlss.shutdown(m_ctx);

    destroyPipelines();
    if (m_pipelineCache) { vkDestroyPipelineCache(m_ctx.device(), m_pipelineCache, nullptr); m_pipelineCache = VK_NULL_HANDLE; }
    if (m_mainPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_mainPipeLayout, nullptr);
    if (m_restirPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_restirPipeLayout, nullptr);
    if (m_atrousPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_atrousPipeLayout, nullptr);
    if (m_bloomPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_bloomPipeLayout, nullptr);
    if (m_dlssPrepPipeLayout) vkDestroyPipelineLayout(m_ctx.device(), m_dlssPrepPipeLayout, nullptr);
    if (m_descPool) vkDestroyDescriptorPool(m_ctx.device(), m_descPool, nullptr);
    if (m_set0Layout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_set0Layout, nullptr);
    if (m_set1Layout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_set1Layout, nullptr);
    if (m_set2Layout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_set2Layout, nullptr);
    if (m_dlssPrepSetLayout) vkDestroyDescriptorSetLayout(m_ctx.device(), m_dlssPrepSetLayout, nullptr);

    destroyResolutionImages();
    destroyImage(m_ctx, m_envMap);
    destroyImage(m_ctx, m_defaultEnvMap);
    for (auto& t : m_sceneTextures) destroyImage(m_ctx, t);
    m_sceneTextures.clear();

    destroyBuffer(m_ctx, m_cameraUBO);
    destroyBuffer(m_ctx, m_settingsUBO);
    destroyBuffer(m_ctx, m_materialSSBO);
    destroyBuffer(m_ctx, m_instanceSSBO);
    destroyBuffer(m_ctx, m_emissiveSSBO);
    destroyBuffer(m_ctx, m_dynamicLightSSBO);
    destroyBuffer(m_ctx, m_radianceCacheSSBO);
    destroyBuffer(m_ctx, m_exposureSSBO);

    if (m_linearSampler) vkDestroySampler(m_ctx.device(), m_linearSampler, nullptr);
    if (m_clampSampler) vkDestroySampler(m_ctx.device(), m_clampSampler, nullptr);
    if (m_envSampler) vkDestroySampler(m_ctx.device(), m_envSampler, nullptr);

    m_accel.shutdown(m_ctx);
    if (!m_headless) m_swapchain.shutdown(m_ctx);
    m_ctx.shutdown();
}

} // namespace aether
