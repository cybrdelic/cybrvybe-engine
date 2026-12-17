#pragma once

#include "gpu/vk_context.hpp"
#include <vector>

namespace aether {

enum class HdrDisplayMode : u32 {
    SDR = 0,
    HDR10_PQ = 1,
    SCRGB_Linear = 2
};

class VkSwapchain {
public:
    bool init(const VkContext& ctx, u32 width, u32 height, bool preferHdr = true);
    bool recreate(const VkContext& ctx, u32 width, u32 height, bool preferHdr = true);
    void shutdown(const VkContext& ctx);

    bool ordered=false, canReadBack=false;
    VkSwapchainKHR handle() const { return m_swapchain; }
    VkFormat format() const { return m_format; }
    VkColorSpaceKHR colorSpace() const { return m_colorSpace; }
    HdrDisplayMode hdrMode() const { return m_hdrMode; }
    bool isHdr() const { return m_hdrMode != HdrDisplayMode::SDR; }
    VkExtent2D extent() const { return m_extent; }
    u32 imageCount() const { return static_cast<u32>(m_images.size()); }
    VkImage image(u32 idx) const { return m_images[idx]; }
    VkImageView imageView(u32 idx) const { return m_views[idx]; }

private:
    VkSwapchainKHR m_swapchain = VK_NULL_HANDLE;
    VkFormat m_format = VK_FORMAT_B8G8R8A8_UNORM;
    VkColorSpaceKHR m_colorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    HdrDisplayMode m_hdrMode = HdrDisplayMode::SDR;
    VkExtent2D m_extent{1280, 720};
    std::vector<VkImage> m_images;
    std::vector<VkImageView> m_views;
};

} // namespace aether
