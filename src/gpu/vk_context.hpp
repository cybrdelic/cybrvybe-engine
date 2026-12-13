#pragma once

#include <volk.h>
#include <vk_mem_alloc.h>
#include <GLFW/glfw3.h>

#include "core/types.hpp"
#include <functional>
#include <string>

namespace aether {

class VkContext {
public:
    bool init(GLFWwindow* window, bool headless, bool enableDlss = true);
    void shutdown();

    VkInstance instance() const { return m_instance; }
    VkPhysicalDevice physicalDevice() const { return m_physicalDevice; }
    VkDevice device() const { return m_device; }
    VkQueue graphicsQueue() const { return m_graphicsQueue; }
    u32 graphicsQueueFamily() const { return m_graphicsFamily; }
    VkSurfaceKHR surface() const { return m_surface; }
    VmaAllocator allocator() const { return m_allocator; }
    VkCommandPool commandPool() const { return m_commandPool; }
    VkQueryPool timestampPool() const { return m_timestampPool; }

    f32 timestampPeriodNs() const { return m_timestampPeriodNs; }
    u32 minScratchAlignment() const { return m_minScratchAlignment; }
    const std::string& deviceName() const { return m_deviceName; }
    bool isHeadless() const { return m_headless; }
    bool supportsBC() const { return m_supportsBC; }
    bool supportsOpacityMicromap() const { return m_supportsOpacityMicromap; }
    u32 maxOmm4StateSubdiv() const { return m_maxOmm4StateSubdiv; }
    bool supportsRayTracingPipeline() const { return m_supportsRayTracingPipeline; }
    bool supportsInvocationReorder() const { return m_supportsInvocationReorder; }
    bool serReordersHardware() const { return m_serReordersHardware; }
    bool supportsLowLatency2() const { return m_supportsLowLatency2; }
    u32 rtShaderGroupHandleSize() const { return m_rtShaderGroupHandleSize; }
    u32 rtShaderGroupHandleAlignment() const { return m_rtShaderGroupHandleAlignment; }
    u32 rtShaderGroupBaseAlignment() const { return m_rtShaderGroupBaseAlignment; }
    u32 maxBindlessTextures() const { return m_maxBindlessTextures; }

    void immediateSubmit(const std::function<void(VkCommandBuffer)>& fn) const;

private:
    bool m_headless = false;
    bool m_supportsBC = false;
    bool m_supportsOpacityMicromap = false;
    u32 m_maxOmm4StateSubdiv = 0;
    bool m_supportsRayTracingPipeline = false;
    bool m_supportsInvocationReorder = false;
    bool m_serReordersHardware = false;
    bool m_supportsLowLatency2 = false;
    u32 m_rtShaderGroupHandleSize = 32;
    u32 m_rtShaderGroupHandleAlignment = 32;
    u32 m_rtShaderGroupBaseAlignment = 64;
    VkInstance m_instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT m_debugMessenger = VK_NULL_HANDLE;
    VkSurfaceKHR m_surface = VK_NULL_HANDLE;
    VkPhysicalDevice m_physicalDevice = VK_NULL_HANDLE;
    VkDevice m_device = VK_NULL_HANDLE;
    VkQueue m_graphicsQueue = VK_NULL_HANDLE;
    u32 m_graphicsFamily = 0;
    VmaAllocator m_allocator = VK_NULL_HANDLE;
    VkCommandPool m_commandPool = VK_NULL_HANDLE;
    VkQueryPool m_timestampPool = VK_NULL_HANDLE;

    f32 m_timestampPeriodNs = 1.0f;
    u32 m_minScratchAlignment = 256;
    u32 m_maxBindlessTextures = 4096;
    std::string m_deviceName = "Unknown GPU";
};

} // namespace aether
