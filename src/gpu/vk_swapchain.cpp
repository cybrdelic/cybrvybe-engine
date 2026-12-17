#include "core/engine_config.hpp"
#include "gpu/vk_swapchain.hpp"
#include "core/log.hpp"

#include <algorithm>

namespace aether {

bool VkSwapchain::init(const VkContext& ctx, u32 width, u32 height, bool preferHdr) {
    if (width == 0 || height == 0) return false;
    VkSurfaceCapabilitiesKHR caps{};
    AETHER_CHECK_VK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physicalDevice(), ctx.surface(), &caps));
    if (caps.currentExtent.width == 0 || caps.currentExtent.height == 0) {
        return false; // Window is minimized; skip swapchain creation cleanly
    }

    uint32_t fmtCount = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice(), ctx.surface(), &fmtCount, nullptr);
    std::vector<VkSurfaceFormatKHR> formats(fmtCount);
    vkGetPhysicalDeviceSurfaceFormatsKHR(ctx.physicalDevice(), ctx.surface(), &fmtCount, formats.data());

    VkSurfaceFormatKHR chosen = formats[0];
    m_hdrMode = HdrDisplayMode::SDR;

    auto findFormat = [&](VkFormat fmt, VkColorSpaceKHR cs, VkSurfaceFormatKHR& out) {
        for (const auto& f : formats) {
            if (f.format == fmt && f.colorSpace == cs) {
                out = f;
                return true;
            }
        }
        return false;
    };

    if (preferHdr && findFormat(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT, chosen)) {
        m_hdrMode = HdrDisplayMode::HDR10_PQ;
    } else if (preferHdr && findFormat(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT, chosen)) {
        m_hdrMode = HdrDisplayMode::SCRGB_Linear;
    } else if (findFormat(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, chosen)) {
        m_hdrMode = HdrDisplayMode::SDR;
    }

    m_format = chosen.format;
    m_colorSpace = chosen.colorSpace;
    const char* modeLabel = (m_hdrMode == HdrDisplayMode::HDR10_PQ) ? "HDR10 ST.2084 PQ (10-bit)"
                          : (m_hdrMode == HdrDisplayMode::SCRGB_Linear) ? "scRGB Linear HDR (16-bit)"
                                                                        : "SDR sRGB (8-bit)";
    AETHER_INFO("Swapchain", "Display Mode: %s (vkFormat=%d, colorSpace=%d)",
        modeLabel, static_cast<int>(m_format), static_cast<int>(m_colorSpace));

    if (caps.currentExtent.width != UINT32_MAX) {
        m_extent = caps.currentExtent;
    } else {
        m_extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        m_extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (m_extent.width == 0 || m_extent.height == 0) {
        return false;
    }

    uint32_t pmCount = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physicalDevice(), ctx.surface(), &pmCount, nullptr);
    std::vector<VkPresentModeKHR> modes(pmCount);
    vkGetPhysicalDeviceSurfacePresentModesKHR(ctx.physicalDevice(), ctx.surface(), &pmCount, modes.data());

    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    const bool preferImmediate = !ordered && aether::envCStr("CYBRVYBE_AGENT_SESSION") && !aether::envCStr("IV_MATCH_DESKTOP");
    if (preferImmediate) {
        for (auto m : modes) {
            if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                presentMode = m;
                break;
            }
        }
    }
    if (presentMode == VK_PRESENT_MODE_FIFO_KHR && !ordered) {
        for (auto m : modes) {
            if (m == VK_PRESENT_MODE_MAILBOX_KHR) {
                presentMode = m;
                break;
            }
        }
    }

    u32 imgCount = std::max(3u, caps.minImageCount + 1u);
    if (caps.maxImageCount > 0 && imgCount > caps.maxImageCount) {
        imgCount = caps.maxImageCount;
    }
    const char* pmLabel = (presentMode == VK_PRESENT_MODE_IMMEDIATE_KHR) ? "IMMEDIATE"
                        : (presentMode == VK_PRESENT_MODE_MAILBOX_KHR)   ? "MAILBOX"
                                                                          : "FIFO";
    AETHER_INFO("Swapchain", "Present Mode: %s (ordered=%d, requestedImages=%u)",
        pmLabel, ordered ? 1 : 0, imgCount);

    VkSwapchainLatencyCreateInfoNV latencyCI{VK_STRUCTURE_TYPE_SWAPCHAIN_LATENCY_CREATE_INFO_NV};
    latencyCI.latencyModeEnable = VK_TRUE;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    if (ctx.supportsLowLatency2()) {
        sci.pNext = &latencyCI;
    }
    sci.surface = ctx.surface();
    sci.minImageCount = imgCount;
    sci.imageFormat = chosen.format;
    sci.imageColorSpace = chosen.colorSpace;
    sci.imageExtent = m_extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    canReadBack = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
        aether::envCStr("CYBRVYBE_AGENT_SESSION") && aether::envCStr("CYBRVYBE_CAPTURE_HUD");
    if(canReadBack) sci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = caps.currentTransform;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = presentMode;
    sci.clipped = VK_TRUE;

    AETHER_CHECK_VK(vkCreateSwapchainKHR(ctx.device(), &sci, nullptr, &m_swapchain));

    uint32_t actualCount = 0;
    vkGetSwapchainImagesKHR(ctx.device(), m_swapchain, &actualCount, nullptr);
    m_images.resize(actualCount);
    vkGetSwapchainImagesKHR(ctx.device(), m_swapchain, &actualCount, m_images.data());

    m_views.resize(actualCount);
    for (uint32_t i = 0; i < actualCount; ++i) {
        VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vci.image = m_images[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = m_format;
        vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        AETHER_CHECK_VK(vkCreateImageView(ctx.device(), &vci, nullptr, &m_views[i]));
    }
    return true;
}

bool VkSwapchain::recreate(const VkContext& ctx, u32 width, u32 height, bool preferHdr) {
    if (width == 0 || height == 0) return false;
    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(ctx.physicalDevice(), ctx.surface(), &caps) != VK_SUCCESS ||
        caps.currentExtent.width == 0 || caps.currentExtent.height == 0) {
        return false;
    }
    vkDeviceWaitIdle(ctx.device());
    shutdown(ctx);
    return init(ctx, width, height, preferHdr);
}

void VkSwapchain::shutdown(const VkContext& ctx) {
    for (VkImageView v : m_views) {
        if (v) vkDestroyImageView(ctx.device(), v, nullptr);
    }
    m_views.clear();
    m_images.clear();
    if (m_swapchain) {
        vkDestroySwapchainKHR(ctx.device(), m_swapchain, nullptr);
        m_swapchain = VK_NULL_HANDLE;
    }
}

} // namespace aether
