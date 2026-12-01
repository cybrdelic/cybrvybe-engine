#include "gpu/render_graph.hpp"

namespace aether {

void RenderGraph::beginFrame(const VkContext& ctx, VkCommandBuffer cmd) {
    m_passes.clear();
    m_queryCursor = 0;
    vkCmdResetQueryPool(cmd, ctx.timestampPool(), 0, 64);
}

void RenderGraph::addPass(const std::string& name,
                          const std::vector<PassResourceAccess>& accesses,
                          std::function<void(VkCommandBuffer)> recordFn) {
    RecordedPass pass;
    pass.name = name;
    pass.accesses = accesses;
    pass.fn = std::move(recordFn);
    pass.startQuery = m_queryCursor++;
    pass.endQuery = m_queryCursor++;
    m_passes.push_back(std::move(pass));
}

void RenderGraph::execute(const VkContext& ctx, VkCommandBuffer cmd) {
    std::vector<VkImageMemoryBarrier2> barriers;

    for (const auto& pass : m_passes) {
        barriers.clear();
        for (const auto& acc : pass.accesses) {
            if (!acc.image || acc.image->image == VK_NULL_HANDLE) continue;
            VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
            b.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT;
            b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
            b.dstStageMask = acc.stage;
            b.dstAccessMask = acc.access;
            b.oldLayout = acc.image->currentLayout;
            b.newLayout = acc.targetLayout;
            b.image = acc.image->image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            barriers.push_back(b);
            acc.image->currentLayout = acc.targetLayout;
        }

        if (!barriers.empty()) {
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = static_cast<u32>(barriers.size());
            dep.pImageMemoryBarriers = barriers.data();
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        if (pass.endQuery < 64) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ctx.timestampPool(), pass.startQuery);
        }

        pass.fn(cmd);

        if (pass.endQuery < 64) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, ctx.timestampPool(), pass.endQuery);
        }
    }
}

void RenderGraph::resolveTimings(const VkContext& ctx) {
    m_lastTimings.clear();
    if (m_queryCursor == 0 || m_queryCursor > 64) return;

    std::vector<u64> timestamps(m_queryCursor, 0);
    VkResult res = vkGetQueryPoolResults(
        ctx.device(), ctx.timestampPool(), 0, m_queryCursor,
        timestamps.size() * sizeof(u64), timestamps.data(), sizeof(u64),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
    );
    if (res != VK_SUCCESS) return;

    const f64 nsToMs = 1e-6 * static_cast<f64>(ctx.timestampPeriodNs());
    for (const auto& pass : m_passes) {
        if (pass.endQuery < m_queryCursor) {
            u64 delta = timestamps[pass.endQuery] >= timestamps[pass.startQuery]
                ? (timestamps[pass.endQuery] - timestamps[pass.startQuery]) : 0;
            m_lastTimings.push_back({pass.name, static_cast<f32>(static_cast<f64>(delta) * nsToMs)});
        }
    }
}

} // namespace aether
