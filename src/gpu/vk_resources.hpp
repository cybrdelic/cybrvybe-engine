#pragma once

#include "gpu/vk_context.hpp"
#include <string>
#include <vector>

namespace aether {

struct GpuBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceAddress address = 0;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
};

struct GpuImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    u32 width = 1;
    u32 height = 1;
    u32 depth = 1;
    u32 mipLevels = 1;
    VkImageLayout currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;
};

GpuBuffer createBuffer(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                       VmaMemoryUsage memUsage, bool hostVisible = false, VkDeviceSize minAlign = 0);
void destroyBuffer(const VkContext& ctx, GpuBuffer& buf);

void uploadBufferStaged(const VkContext& ctx, GpuBuffer& dst, const void* data, VkDeviceSize size);

GpuImage createImage2D(const VkContext& ctx, u32 width, u32 height, VkFormat format, VkImageUsageFlags usage, u32 mipLevels = 1);
GpuImage createImage2DArray(const VkContext& ctx, u32 width, u32 height, u32 layers, VkFormat format, VkImageUsageFlags usage);
GpuImage createImage3D(const VkContext& ctx, u32 width, u32 height, u32 depth, VkFormat format, VkImageUsageFlags usage);
void destroyImage(const VkContext& ctx, GpuImage& img);

struct TextureData;

GpuImage uploadTextureRGBA8(const VkContext& ctx, u32 width, u32 height, const u8* pixels, bool srgb);
GpuImage uploadTexture(const VkContext& ctx, const TextureData& td);
void uploadTexturesBatched(const VkContext& ctx, const std::vector<TextureData>& srcTextures,
                           std::size_t startIndex, std::vector<GpuImage>& outImages);
GpuImage uploadTextureRGBA16F(const VkContext& ctx, u32 width, u32 height, const u16* halfPixels, bool generateMips = true);
u16 floatToHalfBits(f32 f);

void convertRgba16fToRgba8(const u16* srcHalf, u8* dstU8, u32 pixelCount);
bool saveImageToPNG(const VkContext& ctx, GpuImage& srcImage, const std::string& outPath);

void transitionImageLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                           VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                           VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess);

} // namespace aether
