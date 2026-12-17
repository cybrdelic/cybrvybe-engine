#define VMA_IMPLEMENTATION
#include <volk.h>
#include <vk_mem_alloc.h>

#include "gpu/vk_context.hpp"
#include "gpu/dlss_context.hpp"
#include "core/log.hpp"

#include <cstring>
#include <functional>
#include <vector>

namespace aether {

static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT,
    const VkDebugUtilsMessengerCallbackDataEXT* data,
    void*) {
    if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        AETHER_ERROR("VKValidation", "%s", data->pMessage);
    } else if (severity >= VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        AETHER_WARN("VKValidation", "%s", data->pMessage);
    }
    return VK_FALSE;
}

bool VkContext::init(GLFWwindow* window, bool headless, bool enableDlss) {
    m_headless = headless;
    VkResult vr = volkInitialize();
    if (vr != VK_SUCCESS) {
        AETHER_ERROR("Vulkan", "volkInitialize() failed (%d). Ensure vulkan-1.dll / Vulkan runtime is installed.", static_cast<int>(vr));
        return false;
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "CYBRVYBE Engine";
    appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.pEngineName = "CYBRVYBE";
    appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> instanceExts;
    if (!headless && window) {
        uint32_t glfwCount = 0;
        const char** glfwExts = glfwGetRequiredInstanceExtensions(&glfwCount);
        for (uint32_t i = 0; i < glfwCount; ++i) {
            instanceExts.push_back(glfwExts[i]);
        }
        uint32_t extCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> availExts(extCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availExts.data());
        for (const auto& ep : availExts) {
            if (std::strcmp(ep.extensionName, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0) {
                instanceExts.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
                break;
            }
        }
    }

    // Check optional validation layer
    uint32_t layerCount = 0;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availLayers(layerCount);
    vkEnumerateInstanceLayerProperties(&layerCount, availLayers.data());

    std::vector<const char*> enabledLayers;
    bool hasDebugUtils = false;
#ifdef _DEBUG
    for (const auto& lp : availLayers) {
        if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
            enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
            break;
        }
    }
    if (!enabledLayers.empty()) {
        uint32_t extCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> availExts(extCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availExts.data());
        for (const auto& ep : availExts) {
            if (std::strcmp(ep.extensionName, VK_EXT_DEBUG_UTILS_EXTENSION_NAME) == 0) {
                instanceExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
                hasDebugUtils = true;
                break;
            }
        }
    }
#endif

    // Append optional NVIDIA NGX / DLSS required instance extensions if supported
    std::vector<std::string> ngxInstExtStorage = enableDlss ? DlssContext::queryRequiredInstanceExtensions() : std::vector<std::string>{};
    if (!ngxInstExtStorage.empty()) {
        uint32_t extCount = 0;
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> availExts(extCount);
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availExts.data());
        for (const auto& req : ngxInstExtStorage) {
            bool already = false;
            for (const char* e : instanceExts) {
                if (std::strcmp(e, req.c_str()) == 0) { already = true; break; }
            }
            if (already) continue;
            for (const auto& ep : availExts) {
                if (std::strcmp(ep.extensionName, req.c_str()) == 0) {
                    instanceExts.push_back(req.c_str());
                    break;
                }
            }
        }
    }

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    ici.enabledExtensionCount = static_cast<uint32_t>(instanceExts.size());
    ici.ppEnabledExtensionNames = instanceExts.data();
    ici.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    ici.ppEnabledLayerNames = enabledLayers.data();

    AETHER_CHECK_VK(vkCreateInstance(&ici, nullptr, &m_instance));
    volkLoadInstance(m_instance);

    if (hasDebugUtils && vkCreateDebugUtilsMessengerEXT) {
        VkDebugUtilsMessengerCreateInfoEXT dci{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
        dci.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dci.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dci.pfnUserCallback = debugCallback;
        vkCreateDebugUtilsMessengerEXT(m_instance, &dci, nullptr, &m_debugMessenger);
    }

    if (!headless && window) {
        AETHER_CHECK_VK(glfwCreateWindowSurface(m_instance, window, nullptr, &m_surface));
    }

    // Enumerate physical devices and choose best RT-capable GPU
    uint32_t gpuCount = 0;
    vkEnumeratePhysicalDevices(m_instance, &gpuCount, nullptr);
    if (gpuCount == 0) {
        AETHER_ERROR("Vulkan", "No Vulkan physical devices found.");
        return false;
    }
    std::vector<VkPhysicalDevice> gpus(gpuCount);
    vkEnumeratePhysicalDevices(m_instance, &gpuCount, gpus.data());

    int bestScore = -1;
    for (VkPhysicalDevice pd : gpus) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);

        uint32_t extCount = 0;
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, nullptr);
        std::vector<VkExtensionProperties> exts(extCount);
        vkEnumerateDeviceExtensionProperties(pd, nullptr, &extCount, exts.data());

        auto hasExt = [&](const char* name) {
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };

        if (!hasExt(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) ||
            !hasExt(VK_KHR_RAY_QUERY_EXTENSION_NAME) ||
            !hasExt(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)) {
            continue;
        }
        if (!headless && !hasExt(VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
            continue;
        }

        uint32_t qCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qProps(qCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qCount, qProps.data());

        int chosenFamily = -1;
        for (uint32_t qi = 0; qi < qCount; ++qi) {
            bool gfx = (qProps[qi].queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0;
            bool cmp = (qProps[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0;
            if (!gfx || !cmp) continue;
            if (!headless && m_surface != VK_NULL_HANDLE) {
                VkBool32 present = VK_FALSE;
                vkGetPhysicalDeviceSurfaceSupportKHR(pd, qi, m_surface, &present);
                if (!present) continue;
            }
            chosenFamily = static_cast<int>(qi);
            break;
        }
        if (chosenFamily < 0) continue;

        int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 1000 : 100;
        if (score > bestScore) {
            bestScore = score;
            m_physicalDevice = pd;
            m_graphicsFamily = static_cast<u32>(chosenFamily);
            m_deviceName = props.deviceName;
            m_timestampPeriodNs = props.limits.timestampPeriod;
        }
    }

    if (m_physicalDevice == VK_NULL_HANDLE) {
        AETHER_ERROR("Vulkan", "No GPU supporting Vulkan 1.3 + VK_KHR_ray_query + VK_KHR_acceleration_structure found.");
        return false;
    }

    // Query available device extensions on chosen GPU
    uint32_t devExtCount = 0;
    vkEnumerateDeviceExtensionProperties(m_physicalDevice, nullptr, &devExtCount, nullptr);
    std::vector<VkExtensionProperties> availDevExts(devExtCount);
    vkEnumerateDeviceExtensionProperties(m_physicalDevice, nullptr, &devExtCount, availDevExts.data());
    auto hasChosenDevExt = [&](const char* name) {
        for (const auto& ep : availDevExts) {
            if (std::strcmp(ep.extensionName, name) == 0) return true;
        }
        return false;
    };

    // Query AS + optional Ada Hardware Opacity Micromap + VK_KHR_ray_tracing_pipeline + VK_NV_ray_tracing_invocation_reorder + VK_NV_low_latency2 properties
    const bool hasOmmExt = hasChosenDevExt(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    const bool hasRtPipeExt = hasChosenDevExt(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
#ifdef VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME
    const bool hasSerExt = hasRtPipeExt && hasChosenDevExt(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    VkPhysicalDeviceRayTracingInvocationReorderPropertiesNV serProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_PROPERTIES_NV};
#endif
    const bool hasLowLatency2Ext = !headless && hasChosenDevExt(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);

    VkPhysicalDeviceOpacityMicromapPropertiesEXT ommProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_PROPERTIES_EXT};
    VkPhysicalDeviceRayTracingPipelinePropertiesKHR rtPipeProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR};
    VkPhysicalDeviceAccelerationStructurePropertiesKHR asProps{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    {
        void** tail = &props2.pNext;
        *tail = &asProps; tail = &asProps.pNext;
        if (hasOmmExt) { *tail = &ommProps; tail = &ommProps.pNext; }
        if (hasRtPipeExt) { *tail = &rtPipeProps; tail = &rtPipeProps.pNext; }
#ifdef VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME
        if (hasSerExt) { *tail = &serProps; tail = &serProps.pNext; }
#endif
    }
    vkGetPhysicalDeviceProperties2(m_physicalDevice, &props2);
    m_minScratchAlignment = std::max(128u, asProps.minAccelerationStructureScratchOffsetAlignment);
    {
        const u32 maxSamplerLim = std::min(
            props2.properties.limits.maxPerStageDescriptorSampledImages,
            props2.properties.limits.maxDescriptorSetSampledImages);
        m_maxBindlessTextures = std::clamp(maxSamplerLim > 128u ? (maxSamplerLim - 128u) : 512u, 512u, 4096u);
    }

    // Check optional Hardware Opacity Micromap + RT Pipeline feature support
    VkPhysicalDeviceOpacityMicromapFeaturesEXT ommFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
    if (hasOmmExt) {
        VkPhysicalDeviceOpacityMicromapFeaturesEXT availOmm{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 checkFeat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        checkFeat2.pNext = &availOmm;
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &checkFeat2);
        if (availOmm.micromap == VK_TRUE && ommProps.maxOpacity4StateSubdivisionLevel >= 3u) {
            m_supportsOpacityMicromap = true;
            m_maxOmm4StateSubdiv = ommProps.maxOpacity4StateSubdivisionLevel;
            ommFeat.micromap = VK_TRUE;
        }
    }

    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtPipeFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
    if (hasRtPipeExt) {
        VkPhysicalDeviceRayTracingPipelineFeaturesKHR availRtPipe{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR};
        VkPhysicalDeviceFeatures2 checkFeat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        checkFeat2.pNext = &availRtPipe;
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &checkFeat2);
        if (availRtPipe.rayTracingPipeline == VK_TRUE) {
            m_supportsRayTracingPipeline = true;
            m_rtShaderGroupHandleSize = std::max(1u, rtPipeProps.shaderGroupHandleSize);
            m_rtShaderGroupHandleAlignment = std::max(1u, rtPipeProps.shaderGroupHandleAlignment);
            m_rtShaderGroupBaseAlignment = std::max(1u, rtPipeProps.shaderGroupBaseAlignment);
            rtPipeFeat.rayTracingPipeline = VK_TRUE;
        }
    }

#ifdef VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME
    VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV serFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV};
    if (m_supportsRayTracingPipeline && hasSerExt) {
        VkPhysicalDeviceRayTracingInvocationReorderFeaturesNV availSer{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV};
        VkPhysicalDeviceFeatures2 checkFeat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        checkFeat2.pNext = &availSer;
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &checkFeat2);
        if (availSer.rayTracingInvocationReorder == VK_TRUE) {
            m_supportsInvocationReorder = true;
            m_serReordersHardware = (serProps.rayTracingInvocationReorderReorderingHint == VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_NV);
            serFeat.rayTracingInvocationReorder = VK_TRUE;
        }
    }
#endif

    // Append optional NVIDIA NGX / DLSS required device extensions if supported by the chosen GPU
    std::vector<const char*> deviceExts = {
        VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME,
        VK_KHR_RAY_QUERY_EXTENSION_NAME,
        VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME
    };
    if (!headless) {
        deviceExts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    if (m_supportsOpacityMicromap) {
        deviceExts.push_back(VK_EXT_OPACITY_MICROMAP_EXTENSION_NAME);
    }
    if (m_supportsRayTracingPipeline) {
        deviceExts.push_back(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
    }
#ifdef VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME
    if (m_supportsInvocationReorder) {
        deviceExts.push_back(VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME);
    }
#endif
    if (hasLowLatency2Ext) {
        deviceExts.push_back(VK_NV_LOW_LATENCY_2_EXTENSION_NAME);
    }

    std::vector<std::string> ngxDevExtStorage = enableDlss ? DlssContext::queryRequiredDeviceExtensions(m_instance, m_physicalDevice) : std::vector<std::string>{};
    if (!ngxDevExtStorage.empty()) {
        for (const auto& req : ngxDevExtStorage) {
            bool already = false;
            for (const char* e : deviceExts) {
                if (std::strcmp(e, req.c_str()) == 0) { already = true; break; }
            }
            if (already) continue;
            if (hasChosenDevExt(req.c_str())) {
                deviceExts.push_back(req.c_str());
            }
        }
    }

    auto hasEnabledDevExt = [&](const char* name) {
        for (const char* e : deviceExts) {
            if (std::strcmp(e, name) == 0) return true;
        }
        return false;
    };

    // Query supported Vulkan 1.1 / 1.2 / NGX extension features so NGX-requested extensions have matching feature structs enabled
    VkPhysicalDeviceVulkan11Features availVk11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    VkPhysicalDeviceVulkan12Features availVk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features availVk13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceFeatures2 availFeat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
#ifdef VK_NV_OPTICAL_FLOW_EXTENSION_NAME
    const bool enableOpticalFlowExt = hasEnabledDevExt(VK_NV_OPTICAL_FLOW_EXTENSION_NAME);
    VkPhysicalDeviceOpticalFlowFeaturesNV availOptFlow{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV};
    VkPhysicalDeviceOpticalFlowFeaturesNV optFlowFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV};
#endif
    {
        void** tail = &availFeat2.pNext;
        *tail = &availVk11; tail = &availVk11.pNext;
        *tail = &availVk12; tail = &availVk12.pNext;
        *tail = &availVk13; tail = &availVk13.pNext;
#ifdef VK_NV_OPTICAL_FLOW_EXTENSION_NAME
        if (enableOpticalFlowExt) { *tail = &availOptFlow; tail = &availOptFlow.pNext; }
#endif
        vkGetPhysicalDeviceFeatures2(m_physicalDevice, &availFeat2);
    }

    // Feature chain
    VkPhysicalDeviceRayQueryFeaturesKHR rayQueryFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    rayQueryFeat.rayQuery = VK_TRUE;
    {
        void** tail = &rayQueryFeat.pNext;
        if (m_supportsOpacityMicromap) { *tail = &ommFeat; tail = &ommFeat.pNext; }
        if (m_supportsRayTracingPipeline) { *tail = &rtPipeFeat; tail = &rtPipeFeat.pNext; }
#ifdef VK_NV_RAY_TRACING_INVOCATION_REORDER_EXTENSION_NAME
        if (m_supportsInvocationReorder) { *tail = &serFeat; tail = &serFeat.pNext; }
#endif
#ifdef VK_NV_OPTICAL_FLOW_EXTENSION_NAME
        if (enableOpticalFlowExt && availOptFlow.opticalFlow == VK_TRUE) {
            optFlowFeat.opticalFlow = VK_TRUE;
            *tail = &optFlowFeat; tail = &optFlowFeat.pNext;
        }
#endif
    }

    VkPhysicalDeviceAccelerationStructureFeaturesKHR asFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    asFeat.accelerationStructure = VK_TRUE;
    asFeat.pNext = &rayQueryFeat;

    VkPhysicalDeviceVulkan13Features vk13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    vk13.pipelineCreationCacheControl = availVk13.pipelineCreationCacheControl;
    vk13.dynamicRendering = VK_TRUE;
    vk13.synchronization2 = VK_TRUE;
    vk13.pNext = &asFeat;

    VkPhysicalDeviceVulkan12Features vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    vk12.bufferDeviceAddress = VK_TRUE;
    vk12.scalarBlockLayout = VK_TRUE;
    vk12.descriptorIndexing = VK_TRUE;
    vk12.runtimeDescriptorArray = VK_TRUE;
    vk12.shaderSampledImageArrayNonUniformIndexing = VK_TRUE;
    vk12.descriptorBindingPartiallyBound = VK_TRUE;
    vk12.hostQueryReset = VK_TRUE;
    vk12.timelineSemaphore = VK_TRUE;
    vk12.shaderFloat16 = availVk12.shaderFloat16;
    vk12.shaderInt8 = availVk12.shaderInt8;
    vk12.storageBuffer8BitAccess = availVk12.storageBuffer8BitAccess;
    vk12.uniformAndStorageBuffer8BitAccess = availVk12.uniformAndStorageBuffer8BitAccess;
    vk12.shaderBufferInt64Atomics = availVk12.shaderBufferInt64Atomics;
    vk12.pNext = &vk13;

    VkPhysicalDeviceVulkan11Features vk11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES};
    vk11.storageBuffer16BitAccess = availVk11.storageBuffer16BitAccess;
    vk11.uniformAndStorageBuffer16BitAccess = availVk11.uniformAndStorageBuffer16BitAccess;
    vk11.pNext = &vk12;

    m_supportsBC = (availFeat2.features.textureCompressionBC == VK_TRUE);

    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.features.shaderInt64 = VK_TRUE;
    feat2.features.samplerAnisotropy = VK_TRUE;
    feat2.features.textureCompressionBC = m_supportsBC ? VK_TRUE : VK_FALSE;
    feat2.features.shaderStorageImageExtendedFormats = availFeat2.features.shaderStorageImageExtendedFormats;
    feat2.pNext = &vk11;

    f32 queuePriority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = m_graphicsFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &queuePriority;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(deviceExts.size());
    dci.ppEnabledExtensionNames = deviceExts.data();

    AETHER_CHECK_VK(vkCreateDevice(m_physicalDevice, &dci, nullptr, &m_device));
    volkLoadDevice(m_device);
    if (m_supportsOpacityMicromap && (!vkCreateMicromapEXT || !vkDestroyMicromapEXT || !vkCmdBuildMicromapsEXT || !vkGetMicromapBuildSizesEXT)) {
        m_supportsOpacityMicromap = false;
    }
    if (m_supportsOpacityMicromap) {
        AETHER_INFO("Vulkan", "Ada Hardware Opacity Micromaps (VK_EXT_opacity_micromap) enabled (max 4-state subdiv=%u)", m_maxOmm4StateSubdiv);
    }
    if (m_supportsRayTracingPipeline && (!vkCreateRayTracingPipelinesKHR || !vkGetRayTracingShaderGroupHandlesKHR || !vkCmdTraceRaysKHR)) {
        m_supportsRayTracingPipeline = false;
    }
    if (m_supportsRayTracingPipeline) {
        AETHER_INFO("Vulkan", "Hardware RT Pipeline (VK_KHR_ray_tracing_pipeline) enabled (handle=%u align=%u base=%u)",
            m_rtShaderGroupHandleSize, m_rtShaderGroupHandleAlignment, m_rtShaderGroupBaseAlignment);
    }
    if (m_supportsInvocationReorder && !m_supportsRayTracingPipeline) {
        m_supportsInvocationReorder = false;
    }
    if (m_supportsInvocationReorder) {
        AETHER_INFO("Vulkan", "Ada Shader Execution Reordering (VK_NV_ray_tracing_invocation_reorder) enabled (mode=%s)",
            m_serReordersHardware ? "HARDWARE_REORDER" : "HINT_ONLY");
    }
    if (hasLowLatency2Ext && vkSetLatencySleepModeNV && vkLatencySleepNV && vkSetLatencyMarkerNV) {
        m_supportsLowLatency2 = true;
        AETHER_INFO("Vulkan", "NVIDIA Reflex Low Latency (VK_NV_low_latency2) enabled");
    }
    vkGetDeviceQueue(m_device, m_graphicsFamily, 0, &m_graphicsQueue);

    // VMA Allocator with BDA + dynamic volk pointers
    VmaVulkanFunctions vmaFuncs{};
    vmaFuncs.vkGetInstanceProcAddr = vkGetInstanceProcAddr;
    vmaFuncs.vkGetDeviceProcAddr = vkGetDeviceProcAddr;

    VmaAllocatorCreateInfo aci{};
    aci.flags = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    aci.physicalDevice = m_physicalDevice;
    aci.device = m_device;
    aci.instance = m_instance;
    aci.vulkanApiVersion = VK_API_VERSION_1_3;
    aci.pVulkanFunctions = &vmaFuncs;
    AETHER_CHECK_VK(vmaCreateAllocator(&aci, &m_allocator));

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = m_graphicsFamily;
    AETHER_CHECK_VK(vkCreateCommandPool(m_device, &cpci, nullptr, &m_commandPool));

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 128;
    AETHER_CHECK_VK(vkCreateQueryPool(m_device, &qpci, nullptr, &m_timestampPool));

    AETHER_INFO("Vulkan", "Initialized device: %s (minScratchAlign=%u, VK_KHR_ray_query active)",
        m_deviceName.c_str(), m_minScratchAlignment);
    return true;
}

void VkContext::immediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const {
    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = m_commandPool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    AETHER_CHECK_VK(vkAllocateCommandBuffers(m_device, &ai, &cmd));

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    AETHER_CHECK_VK(vkBeginCommandBuffer(cmd, &bi));
    fn(cmd);
    AETHER_CHECK_VK(vkEndCommandBuffer(cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    AETHER_CHECK_VK(vkCreateFence(m_device, &fci, nullptr, &fence));

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    AETHER_CHECK_VK(vkQueueSubmit(m_graphicsQueue, 1, &si, fence));
    AETHER_CHECK_VK(vkWaitForFences(m_device, 1, &fence, VK_TRUE, UINT64_MAX));

    vkDestroyFence(m_device, fence, nullptr);
    vkFreeCommandBuffers(m_device, m_commandPool, 1, &cmd);
}

void VkContext::shutdown() {
    if (m_device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(m_device);
        if (m_timestampPool) vkDestroyQueryPool(m_device, m_timestampPool, nullptr);
        if (m_commandPool) vkDestroyCommandPool(m_device, m_commandPool, nullptr);
        if (m_allocator) vmaDestroyAllocator(m_allocator);
        vkDestroyDevice(m_device, nullptr);
        m_device = VK_NULL_HANDLE;
    }
    if (m_surface != VK_NULL_HANDLE && m_instance != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(m_instance, m_surface, nullptr);
        m_surface = VK_NULL_HANDLE;
    }
    if (m_debugMessenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT) {
        vkDestroyDebugUtilsMessengerEXT(m_instance, m_debugMessenger, nullptr);
        m_debugMessenger = VK_NULL_HANDLE;
    }
    if (m_instance != VK_NULL_HANDLE) {
        vkDestroyInstance(m_instance, nullptr);
        m_instance = VK_NULL_HANDLE;
    }
}

} // namespace aether
