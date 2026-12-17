#include "core/street_perf.hpp"
#include "gpu/render_graph.hpp"

#include <algorithm>
#include <array>

namespace aether {

void RenderGraph::beginFrame(const VkContext& ctx, VkCommandBuffer cmd, u32 queryBase, bool perPassTimestamps) {
    m_passes.clear();
    m_queryBase = queryBase;
    m_queryCursor = 0;
    m_perPassTimestamps = perPassTimestamps;
    const u32 resetCount = perPassTimestamps ? kQueriesPerSlot : 2u;
    vkCmdResetQueryPool(cmd, ctx.timestampPool(), m_queryBase, resetCount);
}

void RenderGraph::addPass(const std::string& name,
                          const std::vector<PassResourceAccess>& accesses,
                          std::function<void(VkCommandBuffer)> recordFn) {
    RecordedPass pass;
    pass.name = name;
    pass.accesses = accesses;
    pass.fn = std::move(recordFn);
    if (m_perPassTimestamps) {
        pass.startQuery = m_queryCursor++;
        pass.endQuery = m_queryCursor++;
    } else {
        pass.startQuery = 0u;
        pass.endQuery = 1u;
        m_queryCursor = 2u;
    }
    m_passes.push_back(std::move(pass));
}

void RenderGraph::execute(const VkContext& ctx, VkCommandBuffer cmd) {
    executeRange(ctx, cmd, 0u, m_passes.size(), true);
}

void RenderGraph::executeRange(const VkContext& ctx, VkCommandBuffer cmd, std::size_t firstPass, std::size_t endPass, bool isFinalRange) {
    if (firstPass >= endPass || firstPass >= m_passes.size()) return;
    endPass = std::min(endPass, m_passes.size());
    struct ImageSyncState {
        VkImage image = VK_NULL_HANDLE;
        VkPipelineStageFlags2 writeStages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 writeAccess = VK_ACCESS_2_NONE;
        VkPipelineStageFlags2 readStages = VK_PIPELINE_STAGE_2_NONE;
        bool dirtyWrite = false;
        VkPipelineStageFlags2 visibleReadStages = VK_PIPELINE_STAGE_2_NONE;
        VkAccessFlags2 visibleReadAccess = VK_ACCESS_2_NONE;
    };
    constexpr VkAccessFlags2 kWriteMask =
        VK_ACCESS_2_SHADER_WRITE_BIT |
        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
        VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
        VK_ACCESS_2_TRANSFER_WRITE_BIT |
        VK_ACCESS_2_HOST_WRITE_BIT |
        VK_ACCESS_2_MEMORY_WRITE_BIT;

    std::array<ImageSyncState, 64> states{};
    u32 stateCount = 0;
    auto findOrInsert = [&](VkImage img, bool& inserted) -> ImageSyncState* {
        for (u32 i = 0; i < stateCount; ++i) {
            if (states[i].image == img) {
                inserted = false;
                return &states[i];
            }
        }
        inserted = true;
        if (stateCount < states.size()) {
            ImageSyncState& slot = states[stateCount++];
            slot = ImageSyncState{};
            slot.image = img;
            return &slot;
        }
        return nullptr;
    };

    std::array<VkImageMemoryBarrier2, 32> barriers{};

    for (std::size_t pi = firstPass; pi < endPass; ++pi) {
        const auto& pass = m_passes[pi];
        u32 barrierCount = 0;
        auto pushBarrier = [&](const VkImageMemoryBarrier2& b) {
            if (barrierCount == barriers.size()) {
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
                dep.imageMemoryBarrierCount = barrierCount;
                dep.pImageMemoryBarriers = barriers.data();
                vkCmdPipelineBarrier2(cmd, &dep);
                barrierCount = 0;
            }
            barriers[barrierCount++] = b;
        };

        for (const auto& acc : pass.accesses) {
            if (!acc.image || acc.image->image == VK_NULL_HANDLE) continue;
            const bool isWrite = (acc.access & kWriteMask) != 0;
            const bool layoutChange = (acc.image->currentLayout != acc.targetLayout);
            bool inserted = false;
            ImageSyncState* stPtr = findOrInsert(acc.image->image, inserted);
            if (!stPtr) {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                b.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
                b.dstStageMask = acc.stage;
                b.dstAccessMask = acc.access;
                b.oldLayout = acc.image->currentLayout;
                b.newLayout = acc.targetLayout;
                b.image = acc.image->image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
                pushBarrier(b);
                acc.image->currentLayout = acc.targetLayout;
                continue;
            }
            ImageSyncState& st = *stPtr;

            if (inserted) {
                if (layoutChange) {
                    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    b.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.srcAccessMask = VK_ACCESS_2_NONE;
                    b.dstStageMask = acc.stage;
                    b.dstAccessMask = acc.access;
                    b.oldLayout = acc.image->currentLayout;
                    b.newLayout = acc.targetLayout;
                    b.image = acc.image->image;
                    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
                    pushBarrier(b);
                    acc.image->currentLayout = acc.targetLayout;
                }
                if (isWrite) {
                    st.writeStages = acc.stage;
                    st.writeAccess = acc.access & kWriteMask;
                    st.dirtyWrite = true;
                    st.readStages = ((acc.access & ~kWriteMask) != 0) ? acc.stage : VK_PIPELINE_STAGE_2_NONE;
                    st.visibleReadStages = VK_PIPELINE_STAGE_2_NONE;
                    st.visibleReadAccess = VK_ACCESS_2_NONE;
                } else {
                    // Preserve cross-stage visibility after a first-use layout transition (e.g. COMPUTE -> RAY_TRACING).
                    st.writeStages = layoutChange ? acc.stage : VK_PIPELINE_STAGE_2_NONE;
                    st.writeAccess = VK_ACCESS_2_NONE;
                    st.dirtyWrite = layoutChange;
                    st.readStages = acc.stage;
                    st.visibleReadStages = acc.stage;
                    st.visibleReadAccess = acc.access;
                }
            } else if (!isWrite && !layoutChange) {
                const bool needVisibility = st.dirtyWrite
                    && (((acc.stage & ~st.visibleReadStages) != 0) || ((acc.access & ~st.visibleReadAccess) != 0));
                if (needVisibility) {
                    VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                    b.srcStageMask = st.writeStages ? st.writeStages : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
                    b.srcAccessMask = st.writeAccess;
                    b.dstStageMask = acc.stage;
                    b.dstAccessMask = acc.access;
                    b.oldLayout = acc.image->currentLayout;
                    b.newLayout = acc.targetLayout;
                    b.image = acc.image->image;
                    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
                    pushBarrier(b);
                    st.visibleReadStages |= acc.stage;
                    st.visibleReadAccess |= acc.access;
                }
                st.readStages |= acc.stage;
            } else {
                VkImageMemoryBarrier2 b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2};
                const VkPipelineStageFlags2 priorStages = st.writeStages | st.readStages;
                b.srcStageMask = priorStages ? priorStages : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT;
                b.srcAccessMask = st.dirtyWrite ? st.writeAccess : VK_ACCESS_2_NONE;
                b.dstStageMask = acc.stage;
                b.dstAccessMask = acc.access;
                b.oldLayout = acc.image->currentLayout;
                b.newLayout = acc.targetLayout;
                b.image = acc.image->image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS};
                pushBarrier(b);
                acc.image->currentLayout = acc.targetLayout;

                if (isWrite) {
                    st.writeStages = acc.stage;
                    st.writeAccess = acc.access & kWriteMask;
                    st.dirtyWrite = true;
                    st.readStages = ((acc.access & ~kWriteMask) != 0) ? acc.stage : VK_PIPELINE_STAGE_2_NONE;
                    st.visibleReadStages = VK_PIPELINE_STAGE_2_NONE;
                    st.visibleReadAccess = VK_ACCESS_2_NONE;
                } else {
                    // A layout-transition barrier makes prior writes visible only to acc.stage; keep dirtyWrite=true
                    // so subsequent readers in a DIFFERENT stage (RAY_TRACING / ALL_COMMANDS) emit a visibility barrier,
                    // while same-stage readers still skip via (acc.stage & ~st.visibleReadStages) == 0.
                    st.writeStages = acc.stage;
                    st.writeAccess = VK_ACCESS_2_NONE;
                    st.dirtyWrite = true;
                    st.readStages = acc.stage;
                    st.visibleReadStages = acc.stage;
                    st.visibleReadAccess = acc.access;
                }
            }
        }

        if (barrierCount > 0) {
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.imageMemoryBarrierCount = barrierCount;
            dep.pImageMemoryBarriers = barriers.data();
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        if (m_perPassTimestamps) {
            if (pass.endQuery < kQueriesPerSlot) {
                vkCmdWriteTimestamp2(cmd, street_perf::enabled ? VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ctx.timestampPool(), m_queryBase + pass.startQuery);
            }
        } else if (pi == 0u) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, ctx.timestampPool(), m_queryBase + 0u);
        }

        pass.fn(cmd);

        if (m_perPassTimestamps) {
            if (pass.endQuery < kQueriesPerSlot) {
                vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, ctx.timestampPool(), m_queryBase + pass.endQuery);
            }
        } else if (isFinalRange && pi + 1u == endPass) {
            vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, ctx.timestampPool(), m_queryBase + 1u);
        }
    }
}

void RenderGraph::resolveTimings(const VkContext& ctx) {
    m_lastTimings.clear();
    if (m_queryCursor == 0 || m_queryCursor > kQueriesPerSlot) return;

    std::array<u64, kQueriesPerSlot> timestamps{};
    VkResult res = vkGetQueryPoolResults(
        ctx.device(), ctx.timestampPool(), m_queryBase, m_queryCursor,
        static_cast<std::size_t>(m_queryCursor) * sizeof(u64), timestamps.data(), sizeof(u64),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT
    );
    if (res != VK_SUCCESS) return;

    const f64 nsToMs = 1e-6 * static_cast<f64>(ctx.timestampPeriodNs());
    if (!m_perPassTimestamps) {
        if (m_queryCursor >= 2u && !m_passes.empty()) {
            const u64 delta = timestamps[1] >= timestamps[0] ? (timestamps[1] - timestamps[0]) : 0u;
            m_lastTimings.push_back({"GPU Frame", static_cast<f32>(static_cast<f64>(delta) * nsToMs)});
        }
        return;
    }
    for (const auto& pass : m_passes) {
        if (pass.endQuery < m_queryCursor) {
            u64 delta = timestamps[pass.endQuery] >= timestamps[pass.startQuery]
                ? (timestamps[pass.endQuery] - timestamps[pass.startQuery]) : 0;
            m_lastTimings.push_back({pass.name, static_cast<f32>(static_cast<f64>(delta) * nsToMs)});
        }
    }
}

} // namespace aether
