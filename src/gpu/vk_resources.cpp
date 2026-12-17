#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include "gpu/vk_resources.hpp"
#include "scene/scene.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <mutex>

namespace aether {

GpuBuffer createBuffer(const VkContext& ctx, VkDeviceSize size, VkBufferUsageFlags usage,
                       VmaMemoryUsage memUsage, bool hostVisible, VkDeviceSize minAlign) {
    GpuBuffer out{};
    out.size = size;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = std::max<VkDeviceSize>(size, 16);
    bci.usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo aci{};
    aci.usage = memUsage;
    if (hostVisible) {
        aci.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    }

    VmaAllocationInfo allocInfo{};
    if (minAlign > 0) {
        AETHER_CHECK_VK(vmaCreateBufferWithAlignment(ctx.allocator(), &bci, &aci, minAlign, &out.buffer, &out.allocation, &allocInfo));
    } else {
        AETHER_CHECK_VK(vmaCreateBuffer(ctx.allocator(), &bci, &aci, &out.buffer, &out.allocation, &allocInfo));
    }
    out.mapped = allocInfo.pMappedData;

    VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
    bdai.buffer = out.buffer;
    out.address = vkGetBufferDeviceAddress(ctx.device(), &bdai);
    return out;
}

void destroyBuffer(const VkContext& ctx, GpuBuffer& buf) {
    if (buf.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator(), buf.buffer, buf.allocation);
        buf = GpuBuffer{};
    }
}

void uploadBufferStaged(const VkContext& ctx, GpuBuffer& dst, const void* data, VkDeviceSize size) {
    if (size == 0 || !data) return;
    GpuBuffer staging = createBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
    std::memcpy(staging.mapped, data, static_cast<std::size_t>(size));
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, size);

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy region{0, 0, size};
        vkCmdCopyBuffer(cmd, staging.buffer, dst.buffer, 1, &region);
    });
    destroyBuffer(ctx, staging);
}

GpuImage createImage2D(const VkContext& ctx, u32 width, u32 height, VkFormat format, VkImageUsageFlags usage, u32 mipLevels) {
    GpuImage img{};
    img.width = std::max(1u, width);
    img.height = std::max(1u, height);
    img.mipLevels = std::max(1u, mipLevels);
    img.format = format;
    img.currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {img.width, img.height, 1};
    ici.mipLevels = img.mipLevels;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    AETHER_CHECK_VK(vmaCreateImage(ctx.allocator(), &ici, &aci, &img.image, &img.allocation, nullptr));

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = img.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, img.mipLevels, 0, 1};
    AETHER_CHECK_VK(vkCreateImageView(ctx.device(), &vci, nullptr, &img.view));
    return img;
}

GpuImage createImage2DArray(const VkContext& ctx, u32 width, u32 height, u32 layers, VkFormat format, VkImageUsageFlags usage) {
    GpuImage img{};
    img.width = std::max(1u, width);
    img.height = std::max(1u, height);
    img.depth = std::max(1u, layers);
    img.mipLevels = 1;
    img.format = format;
    img.currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {img.width, img.height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = img.depth;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    AETHER_CHECK_VK(vmaCreateImage(ctx.allocator(), &ici, &aci, &img.image, &img.allocation, nullptr));

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = img.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.depth};
    AETHER_CHECK_VK(vkCreateImageView(ctx.device(), &vci, nullptr, &img.view));
    return img;
}

GpuImage createImage3D(const VkContext& ctx, u32 width, u32 height, u32 depth, VkFormat format, VkImageUsageFlags usage) {
    GpuImage img{};
    img.width = std::max(1u, width);
    img.height = std::max(1u, height);
    img.depth = std::max(1u, depth);
    img.mipLevels = 1;
    img.format = format;
    img.currentLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = format;
    ici.extent = {img.width, img.height, img.depth};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo aci{};
    aci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    AETHER_CHECK_VK(vmaCreateImage(ctx.allocator(), &ici, &aci, &img.image, &img.allocation, nullptr));

    VkImageViewCreateInfo vci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vci.image = img.image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    vci.format = format;
    vci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    AETHER_CHECK_VK(vkCreateImageView(ctx.device(), &vci, nullptr, &img.view));
    return img;
}

void destroyImage(const VkContext& ctx, GpuImage& img) {
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(ctx.device(), img.view, nullptr);
    }
    if (img.image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.allocator(), img.image, img.allocation);
    }
    img = GpuImage{};
}

void transitionImageLayout(VkCommandBuffer cmd, VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout,
                           VkPipelineStageFlags2 srcStage, VkAccessFlags2 srcAccess,
                           VkPipelineStageFlags2 dstStage, VkAccessFlags2 dstAccess) {
    VkImageMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
    barrier.srcStageMask = srcStage;
    barrier.srcAccessMask = srcAccess;
    barrier.dstStageMask = dstStage;
    barrier.dstAccessMask = dstAccess;
    barrier.oldLayout = oldLayout;
    barrier.newLayout = newLayout;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};

    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

GpuImage uploadTextureRGBA8(const VkContext& ctx, u32 width, u32 height, const u8* pixels, bool srgb) {
    VkFormat fmt = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
    u32 mipLevels = static_cast<u32>(std::floor(std::log2(static_cast<f32>(std::max(1u, std::max(width, height)))))) + 1u;
    GpuImage img = createImage2D(ctx, width, height, fmt,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mipLevels);

    VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * 4;
    GpuBuffer staging = createBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
    std::memcpy(staging.mapped, pixels, static_cast<std::size_t>(byteSize));
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, byteSize);

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        auto barrierMip = [&](u32 baseMip, u32 levelCount, VkImageLayout oldL, VkImageLayout newL,
                              VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                              VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = srcS;
            b.srcAccessMask = srcA;
            b.dstStageMask = dstS;
            b.dstAccessMask = dstA;
            b.oldLayout = oldL;
            b.newLayout = newL;
            b.image = img.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, levelCount, 0, 1};
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &dep);
        };

        barrierMip(0, mipLevels, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        const VkPipelineStageFlags2 texDstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | (ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
        i32 mipW = static_cast<i32>(width);
        i32 mipH = static_cast<i32>(height);
        for (u32 m = 1; m < mipLevels; ++m) {
            barrierMip(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

            i32 nextW = std::max(1, mipW / 2);
            i32 nextH = std::max(1, mipH / 2);
            VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
            blit.srcOffsets[1] = {mipW, mipH, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            blit.dstOffsets[1] = {nextW, nextH, 1};

            VkBlitImageInfo2 bi{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
            bi.srcImage = img.image;
            bi.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bi.dstImage = img.image;
            bi.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bi.regionCount = 1;
            bi.pRegions = &blit;
            bi.filter = VK_FILTER_LINEAR;
            vkCmdBlitImage2(cmd, &bi);

            barrierMip(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                texDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

            mipW = nextW;
            mipH = nextH;
        }

        barrierMip(mipLevels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            texDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
    img.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    destroyBuffer(ctx, staging);
    return img;
}

GpuImage uploadTexture(const VkContext& ctx, const TextureData& td) {
    if (td.format == TextureFormat::RGBA8 || !ctx.supportsBC()) {
        return uploadTextureRGBA8(ctx, td.width, td.height, td.pixels.data(), td.srgb);
    }

    VkFormat fmt = VK_FORMAT_UNDEFINED;
    u32 blockBytes = 16u;
    if (td.format == TextureFormat::BC1) {
        fmt = td.srgb ? VK_FORMAT_BC1_RGB_SRGB_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK;
        blockBytes = 8u;
    } else if (td.format == TextureFormat::BC5) {
        fmt = VK_FORMAT_BC5_UNORM_BLOCK;
        blockBytes = 16u;
    } else {
        fmt = td.srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
        blockBytes = 16u;
    }

    u32 mipLevels = std::max(1u, td.mipLevels);
    GpuImage img = createImage2D(ctx, td.width, td.height, fmt,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mipLevels);

    VkDeviceSize totalBytes = static_cast<VkDeviceSize>(td.pixels.size());
    GpuBuffer staging = createBuffer(ctx, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
    std::memcpy(staging.mapped, td.pixels.data(), static_cast<std::size_t>(totalBytes));
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, totalBytes);

    std::vector<VkBufferImageCopy> copies;
    copies.reserve(mipLevels);
    VkDeviceSize offset = 0;
    u32 mw = td.width;
    u32 mh = td.height;
    for (u32 m = 0; m < mipLevels; ++m) {
        u32 bx = (mw + 3u) / 4u;
        u32 by = (mh + 3u) / 4u;
        VkDeviceSize mipBytes = static_cast<VkDeviceSize>(bx) * by * blockBytes;
        if (offset + mipBytes > totalBytes) break;

        VkBufferImageCopy c{};
        c.bufferOffset = offset;
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
        c.imageExtent = {mw, mh, 1};
        copies.push_back(c);

        offset += mipBytes;
        mw = std::max(1u, mw / 2u);
        mh = std::max(1u, mh / 2u);
    }

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkImageMemoryBarrier2 b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b0.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        b0.srcAccessMask = VK_ACCESS_2_NONE;
        b0.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b0.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b0.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b0.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b0.image = img.image;
        b0.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1};
        VkDependencyInfo d0{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        d0.imageMemoryBarrierCount = 1;
        d0.pImageMemoryBarriers = &b0;
        vkCmdPipelineBarrier2(cmd, &d0);

        if (!copies.empty()) {
            vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                static_cast<u32>(copies.size()), copies.data());
        }

        VkImageMemoryBarrier2 b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
        b1.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        b1.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b1.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                        | (ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
        b1.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b1.image = img.image;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mipLevels, 0, 1};
        VkDependencyInfo d1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        d1.imageMemoryBarrierCount = 1;
        d1.pImageMemoryBarriers = &b1;
        vkCmdPipelineBarrier2(cmd, &d1);
    });
    img.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    destroyBuffer(ctx, staging);
    return img;
}

void uploadTexturesBatched(const VkContext& ctx, const std::vector<TextureData>& srcTextures,
                           std::size_t startIndex, std::vector<GpuImage>& outImages) {
    if (startIndex >= srcTextures.size()) return;
    const VkPipelineStageFlags2 texDstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
        | (ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);

    struct PendingTexUpload {
        GpuImage img{};
        GpuBuffer staging{};
        bool generateMips = false;
        std::vector<VkBufferImageCopy> copies;
    };

    constexpr VkDeviceSize kMaxBatchBytes = 64ull * 1024ull * 1024ull;
    constexpr std::size_t kMaxBatchCount = 64u;
    const u8 fallbackWhite[4] = {255, 255, 255, 255};

    std::size_t cursor = startIndex;
    while (cursor < srcTextures.size()) {
        std::vector<PendingTexUpload> batch;
        batch.reserve(std::min(kMaxBatchCount, srcTextures.size() - cursor));
        VkDeviceSize batchBytes = 0;

        while (cursor < srcTextures.size() && batch.size() < kMaxBatchCount) {
            const TextureData& td = srcTextures[cursor];
            const bool isCompressed = (td.format != TextureFormat::RGBA8) && ctx.supportsBC() && !td.pixels.empty();
            const VkDeviceSize estBytes = isCompressed
                ? static_cast<VkDeviceSize>(td.pixels.size())
                : (td.pixels.empty() ? 4ull : static_cast<VkDeviceSize>(std::max(1u, td.width)) * std::max(1u, td.height) * 4ull);
            if (!batch.empty() && (batchBytes + estBytes) > kMaxBatchBytes) break;

            PendingTexUpload up{};
            if (!isCompressed) {
                const bool useFallback = td.pixels.empty() ||
                    td.pixels.size() < static_cast<std::size_t>(std::max(1u, td.width)) * std::max(1u, td.height) * 4u;
                const u32 w = useFallback ? 1u : std::max(1u, td.width);
                const u32 h = useFallback ? 1u : std::max(1u, td.height);
                const u8* srcPtr = useFallback ? fallbackWhite : td.pixels.data();
                VkFormat fmt = td.srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;
                u32 mipLevels = static_cast<u32>(std::floor(std::log2(static_cast<f32>(std::max(1u, std::max(w, h)))))) + 1u;
                up.img = createImage2D(ctx, w, h, fmt,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mipLevels);
                VkDeviceSize byteSize = static_cast<VkDeviceSize>(w) * h * 4u;
                up.staging = createBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
                std::memcpy(up.staging.mapped, srcPtr, static_cast<std::size_t>(byteSize));
                vmaFlushAllocation(ctx.allocator(), up.staging.allocation, 0, byteSize);
                VkBufferImageCopy c{};
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageExtent = {w, h, 1};
                up.copies.push_back(c);
                up.generateMips = (mipLevels > 1u);
                batchBytes += byteSize;
            } else {
                VkFormat fmt = (td.format == TextureFormat::BC1)
                    ? (td.srgb ? VK_FORMAT_BC1_RGB_SRGB_BLOCK : VK_FORMAT_BC1_RGB_UNORM_BLOCK)
                    : ((td.format == TextureFormat::BC5)
                        ? VK_FORMAT_BC5_UNORM_BLOCK
                        : (td.srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK));
                u32 blockBytes = (td.format == TextureFormat::BC1) ? 8u : 16u;
                u32 mipLevels = std::max(1u, td.mipLevels);
                up.img = createImage2D(ctx, td.width, td.height, fmt,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, mipLevels);
                VkDeviceSize totalBytes = static_cast<VkDeviceSize>(td.pixels.size());
                up.staging = createBuffer(ctx, totalBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
                std::memcpy(up.staging.mapped, td.pixels.data(), static_cast<std::size_t>(totalBytes));
                vmaFlushAllocation(ctx.allocator(), up.staging.allocation, 0, totalBytes);
                up.copies.reserve(mipLevels);
                VkDeviceSize offset = 0;
                u32 mw = td.width, mh = td.height;
                for (u32 m = 0; m < mipLevels; ++m) {
                    VkDeviceSize mipBytes = static_cast<VkDeviceSize>((mw + 3u) / 4u) * ((mh + 3u) / 4u) * blockBytes;
                    if (offset + mipBytes > totalBytes) break;
                    VkBufferImageCopy c{};
                    c.bufferOffset = offset;
                    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                    c.imageExtent = {mw, mh, 1};
                    up.copies.push_back(c);
                    offset += mipBytes;
                    mw = std::max(1u, mw / 2u);
                    mh = std::max(1u, mh / 2u);
                }
                up.generateMips = false;
                batchBytes += totalBytes;
            }
            batch.push_back(std::move(up));
            ++cursor;
        }

        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            std::vector<VkImageMemoryBarrier2> initBarriers;
            initBarriers.reserve(batch.size());
            for (const auto& up : batch) {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
                b.srcAccessMask = VK_ACCESS_2_NONE;
                b.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                b.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                b.image = up.img.image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, up.img.mipLevels, 0, 1};
                initBarriers.push_back(b);
            }
            VkDependencyInfo initDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            initDep.imageMemoryBarrierCount = static_cast<u32>(initBarriers.size());
            initDep.pImageMemoryBarriers = initBarriers.data();
            vkCmdPipelineBarrier2(cmd, &initDep);

            std::vector<VkImageMemoryBarrier2> finalBarriers;
            finalBarriers.reserve(batch.size());
            for (const auto& up : batch) {
                if (!up.copies.empty()) {
                    vkCmdCopyBufferToImage(cmd, up.staging.buffer, up.img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        static_cast<u32>(up.copies.size()), up.copies.data());
                }
                if (up.generateMips) {
                    i32 mipW = static_cast<i32>(up.img.width);
                    i32 mipH = static_cast<i32>(up.img.height);
                    for (u32 m = 1; m < up.img.mipLevels; ++m) {
                        VkImageMemoryBarrier2 bSrc{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                        bSrc.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        bSrc.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                        bSrc.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        bSrc.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        bSrc.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        bSrc.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        bSrc.image = up.img.image;
                        bSrc.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1, 0, 1};
                        VkDependencyInfo dSrc{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                        dSrc.imageMemoryBarrierCount = 1;
                        dSrc.pImageMemoryBarriers = &bSrc;
                        vkCmdPipelineBarrier2(cmd, &dSrc);

                        i32 nextW = std::max(1, mipW / 2);
                        i32 nextH = std::max(1, mipH / 2);
                        VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
                        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
                        blit.srcOffsets[1] = {mipW, mipH, 1};
                        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
                        blit.dstOffsets[1] = {nextW, nextH, 1};
                        VkBlitImageInfo2 bi{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
                        bi.srcImage = up.img.image;
                        bi.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        bi.dstImage = up.img.image;
                        bi.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        bi.regionCount = 1;
                        bi.pRegions = &blit;
                        bi.filter = VK_FILTER_LINEAR;
                        vkCmdBlitImage2(cmd, &bi);

                        VkImageMemoryBarrier2 bDone{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                        bDone.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                        bDone.srcAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
                        bDone.dstStageMask = texDstStage;
                        bDone.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                        bDone.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        bDone.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        bDone.image = up.img.image;
                        bDone.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 1, 0, 1};
                        finalBarriers.push_back(bDone);

                        mipW = nextW;
                        mipH = nextH;
                    }
                    VkImageMemoryBarrier2 bLast{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    bLast.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    bLast.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    bLast.dstStageMask = texDstStage;
                    bLast.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    bLast.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    bLast.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    bLast.image = up.img.image;
                    bLast.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, up.img.mipLevels - 1, 1, 0, 1};
                    finalBarriers.push_back(bLast);
                } else {
                    VkImageMemoryBarrier2 bAll{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    bAll.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
                    bAll.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
                    bAll.dstStageMask = texDstStage;
                    bAll.dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
                    bAll.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    bAll.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    bAll.image = up.img.image;
                    bAll.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, up.img.mipLevels, 0, 1};
                    finalBarriers.push_back(bAll);
                }
            }

            if (!finalBarriers.empty()) {
                VkDependencyInfo finDep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                finDep.imageMemoryBarrierCount = static_cast<u32>(finalBarriers.size());
                finDep.pImageMemoryBarriers = finalBarriers.data();
                vkCmdPipelineBarrier2(cmd, &finDep);
            }
        });

        for (auto& up : batch) {
            up.img.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            destroyBuffer(ctx, up.staging);
            outImages.push_back(up.img);
        }
    }
}

u16 floatToHalfBits(f32 f) {
    if (!(f >= 0.0f)) f = 0.0f;
    if (f > 65504.0f) f = 65504.0f;
    u32 bits = 0;
    std::memcpy(&bits, &f, sizeof(f32));
    u32 sign = (bits >> 16) & 0x8000u;
    i32 exp = static_cast<i32>((bits >> 23) & 0xFFu) - 127 + 15;
    u32 mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<u16>(sign);
        mant |= 0x00800000u;
        u32 shift = static_cast<u32>(14 - exp);
        return static_cast<u16>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<u16>(sign | 0x7BFFu);
    }
    return static_cast<u16>(sign | (static_cast<u32>(exp) << 10) | (mant >> 13));
}

GpuImage uploadTextureRGBA16F(const VkContext& ctx, u32 width, u32 height, const u16* halfPixels, bool generateMips) {
    u32 mipLevels = generateMips
        ? (static_cast<u32>(std::floor(std::log2(static_cast<f32>(std::max(1u, std::max(width, height)))))) + 1u)
        : 1u;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT
        | (mipLevels > 1u ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0u);
    GpuImage img = createImage2D(ctx, width, height, VK_FORMAT_R16G16B16A16_SFLOAT, usage, mipLevels);

    VkDeviceSize byteSize = static_cast<VkDeviceSize>(width) * height * 8u;
    GpuBuffer staging = createBuffer(ctx, byteSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
    std::memcpy(staging.mapped, halfPixels, static_cast<std::size_t>(byteSize));
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, byteSize);

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        auto barrierMip = [&](u32 baseMip, u32 levelCount, VkImageLayout oldL, VkImageLayout newL,
                              VkPipelineStageFlags2 srcS, VkAccessFlags2 srcA,
                              VkPipelineStageFlags2 dstS, VkAccessFlags2 dstA) {
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = srcS;
            b.srcAccessMask = srcA;
            b.dstStageMask = dstS;
            b.dstAccessMask = dstA;
            b.oldLayout = oldL;
            b.newLayout = newL;
            b.image = img.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, baseMip, levelCount, 0, 1};
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = 1;
            dep.pImageMemoryBarriers = &b;
            vkCmdPipelineBarrier2(cmd, &dep);
        };

        barrierMip(0, mipLevels, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(cmd, staging.buffer, img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

        const VkPipelineStageFlags2 texDstStage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
            | (ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
        i32 mipW = static_cast<i32>(width);
        i32 mipH = static_cast<i32>(height);
        for (u32 m = 1; m < mipLevels; ++m) {
            barrierMip(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

            i32 nextW = std::max(1, mipW / 2);
            i32 nextH = std::max(1, mipH / 2);
            VkImageBlit2 blit{VK_STRUCTURE_TYPE_IMAGE_BLIT_2};
            blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1, 0, 1};
            blit.srcOffsets[1] = {mipW, mipH, 1};
            blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, 1};
            blit.dstOffsets[1] = {nextW, nextH, 1};

            VkBlitImageInfo2 bi{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2};
            bi.srcImage = img.image;
            bi.srcImageLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            bi.dstImage = img.image;
            bi.dstImageLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            bi.regionCount = 1;
            bi.pRegions = &blit;
            bi.filter = VK_FILTER_LINEAR;
            vkCmdBlitImage2(cmd, &bi);

            barrierMip(m - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                texDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

            mipW = nextW;
            mipH = nextH;
        }

        barrierMip(mipLevels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            texDstStage, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });
    img.currentLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    destroyBuffer(ctx, staging);
    return img;
}

static inline f32 halfBitsToFloat(u16 h) {
    u32 sign = (static_cast<u32>(h & 0x8000u)) << 16;
    u32 exp = (h >> 10) & 0x1Fu;
    u32 mant = h & 0x03FFu;
    u32 bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    f32 out = 0.0f;
    std::memcpy(&out, &bits, sizeof(f32));
    return out;
}

void convertRgba16fToRgba8(const u16* srcHalf, u8* dstU8, u32 pixelCount) {
    static std::once_flag s_lutOnce;
    alignas(64) static u8 s_fp16ToUnorm8[65536];
    std::call_once(s_lutOnce, []() {
        for (u32 h = 0; h < 65536u; ++h) {
            f32 v = halfBitsToFloat(static_cast<u16>(h));
            if (!(v >= 0.0f)) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            s_fp16ToUnorm8[h] = static_cast<u8>(v * 255.0f + 0.5f);
        }
    });

    const std::size_t n = static_cast<std::size_t>(pixelCount) * 4u;
    std::size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        dstU8[i + 0u] = s_fp16ToUnorm8[srcHalf[i + 0u]];
        dstU8[i + 1u] = s_fp16ToUnorm8[srcHalf[i + 1u]];
        dstU8[i + 2u] = s_fp16ToUnorm8[srcHalf[i + 2u]];
        dstU8[i + 3u] = s_fp16ToUnorm8[srcHalf[i + 3u]];
        dstU8[i + 4u] = s_fp16ToUnorm8[srcHalf[i + 4u]];
        dstU8[i + 5u] = s_fp16ToUnorm8[srcHalf[i + 5u]];
        dstU8[i + 6u] = s_fp16ToUnorm8[srcHalf[i + 6u]];
        dstU8[i + 7u] = s_fp16ToUnorm8[srcHalf[i + 7u]];
    }
    for (; i < n; ++i) {
        dstU8[i] = s_fp16ToUnorm8[srcHalf[i]];
    }
}

bool saveImageToPNG(const VkContext& ctx, GpuImage& srcImage, const std::string& outPath) {
    const bool isRgba16f = (srcImage.format == VK_FORMAT_R16G16B16A16_SFLOAT);
    const u32 bpp = isRgba16f ? 8u : 4u;
    VkDeviceSize byteSize = static_cast<VkDeviceSize>(srcImage.width) * srcImage.height * bpp;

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
    AETHER_CHECK_VK(vmaCreateBuffer(ctx.allocator(), &bci, &aci, &readbackBuf, &readbackAlloc, &allocInfo));

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkImageLayout prev = srcImage.currentLayout;
        transitionImageLayout(cmd, srcImage.image, prev, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {srcImage.width, srcImage.height, 1};
        vkCmdCopyImageToBuffer(cmd, srcImage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readbackBuf, 1, &copy);

        transitionImageLayout(cmd, srcImage.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, prev,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    });

    vmaInvalidateAllocation(ctx.allocator(), readbackAlloc, 0, byteSize);

    std::filesystem::path p(outPath);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }

    int ok = 0;
    if (isRgba16f) {
        u32 pxCount = srcImage.width * srcImage.height;
        std::vector<u8> rgba8(static_cast<std::size_t>(pxCount) * 4u);
        convertRgba16fToRgba8(static_cast<const u16*>(allocInfo.pMappedData), rgba8.data(), pxCount);
        ok = stbi_write_png(outPath.c_str(), static_cast<int>(srcImage.width), static_cast<int>(srcImage.height),
                            4, rgba8.data(), static_cast<int>(srcImage.width * 4));
    } else {
        ok = stbi_write_png(outPath.c_str(), static_cast<int>(srcImage.width), static_cast<int>(srcImage.height),
                            4, allocInfo.pMappedData, static_cast<int>(srcImage.width * 4));
    }
    vmaDestroyBuffer(ctx.allocator(), readbackBuf, readbackAlloc);
    if (ok) {
        AETHER_INFO("Capture", "Saved PNG (%ux%u) -> %s", srcImage.width, srcImage.height, outPath.c_str());
    } else {
        AETHER_ERROR("Capture", "Failed to write PNG -> %s", outPath.c_str());
    }
    return ok != 0;
}

} // namespace aether
