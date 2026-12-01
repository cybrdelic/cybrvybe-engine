#pragma once

#include "gpu/vk_context.hpp"
#include "gpu/vk_resources.hpp"

#include <functional>
#include <string>
#include <vector>

namespace aether {

struct PassTiming {
    std::string name;
    f32 gpuMs = 0.0f;
};

struct PassResourceAccess {
    GpuImage* image = nullptr;
    VkImageLayout targetLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkPipelineStageFlags2 stage = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    VkAccessFlags2 access = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
};

class RenderGraph {
public:
    void beginFrame(const VkContext& ctx, VkCommandBuffer cmd);

    void addPass(const std::string& name,
                 const std::vector<PassResourceAccess>& accesses,
                 std::function<void(VkCommandBuffer)> recordFn);

    void execute(const VkContext& ctx, VkCommandBuffer cmd);
    void resolveTimings(const VkContext& ctx);

    const std::vector<PassTiming>& timings() const { return m_lastTimings; }

private:
    struct RecordedPass {
        std::string name;
        std::vector<PassResourceAccess> accesses;
        std::function<void(VkCommandBuffer)> fn;
        u32 startQuery = 0;
        u32 endQuery = 0;
    };

    std::vector<RecordedPass> m_passes;
    std::vector<PassTiming> m_lastTimings;
    u32 m_queryCursor = 0;
};

} // namespace aether
