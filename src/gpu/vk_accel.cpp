#include "core/street_perf.hpp"
#include "core/engine_config.hpp"
#include "core/spike_watchdog.hpp"
#include "renderer/frame_work.hpp"
#include "gpu/vk_accel.hpp"
#include "gpu/vk_deform.hpp"
#include "gpu/mesh_clusters.hpp"
#include "scene/wind_breeze.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <array>
#include <execution>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>

#include "gpu/vk_accel_internal.hpp"

namespace aether {

namespace accel_detail {
void releaseMesh(const VkContext& ctx, GpuMeshBLAS& m) {
    for(auto& part:m.parts) releaseMesh(ctx,part);
    if (m.blas) vkDestroyAccelerationStructureKHR(ctx.device(), m.blas, nullptr);
    if (m.omm && vkDestroyMicromapEXT) vkDestroyMicromapEXT(ctx.device(), m.omm, nullptr);
    destroyBuffer(ctx, m.vertexBuffer);
    destroyBuffer(ctx, m.prevVertexBuffer);
    destroyBuffer(ctx, m.thirdVertexBuffer);
    destroyBuffer(ctx, m.indexBuffer);
    destroyBuffer(ctx, m.blasBuffer);
    destroyBuffer(ctx, m.scratchBuffer);
    destroyBuffer(ctx, m.ommBuffer);
    deformation::release(ctx,m);
}

} // namespace accel_detail

using accel_detail::releaseMesh;

void VkAccelManager::shutdown(const VkContext& ctx) {
    m_pages.clear();m_remoteBytes=0;
    for(auto& list:m_retiredPages){
        for(auto& buf:list) destroyBuffer(ctx,buf);
        list.clear();
    }
    deformation::checks.clear();
    if(m_deformPipeline) vkDestroyPipeline(ctx.device(),m_deformPipeline,nullptr);
    if(m_deformLayout) vkDestroyPipelineLayout(ctx.device(),m_deformLayout,nullptr);
    m_deformPipeline=VK_NULL_HANDLE;
    m_deformLayout=VK_NULL_HANDLE;
    m_deformTried=false;
    m_interactiveBatch={};
    if (m_tlasRebuildTotal + m_tlasRefitTotal + m_tlasSkipTotal > 0 || m_blasRefitTotal > 0) {
        AETHER_INFO("Accel", "TLAS summary: builds=%llu, in-place refits=%llu, static skips=%llu | BLAS in-place refits=%llu (ocean=%llu, resident=%llu, player=%llu, foliage=%llu, vehicle=%llu, other=%llu)",
            static_cast<unsigned long long>(m_tlasRebuildTotal),
            static_cast<unsigned long long>(m_tlasRefitTotal),
            static_cast<unsigned long long>(m_tlasSkipTotal),
            static_cast<unsigned long long>(m_blasRefitTotal),
            static_cast<unsigned long long>(m_blasRefitOcean),
            static_cast<unsigned long long>(m_blasRefitResident),
            static_cast<unsigned long long>(m_blasRefitPlayer),
            static_cast<unsigned long long>(m_blasRefitFoliage),
            static_cast<unsigned long long>(m_blasRefitVehicle),
            static_cast<unsigned long long>(m_blasRefitOther));
    }
    {
        VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
        vmaGetHeapBudgets(ctx.allocator(), budgets);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(ctx.physicalDevice(), &mp);
        u64 devUsage = 0, devBudget = 0;
        for (u32 hi = 0; hi < mp.memoryHeapCount; ++hi) {
            if (mp.memoryHeaps[hi].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
                devUsage += budgets[hi].usage;
                devBudget += budgets[hi].budget;
            }
        }
        AETHER_INFO("VRAM", "Shutdown device-local heap: usage=%.1f MiB / budget=%.1f MiB",
            static_cast<f64>(devUsage) / (1024.0 * 1024.0),
            static_cast<f64>(devBudget) / (1024.0 * 1024.0));
    }
    if (m_tlas) {
        vkDestroyAccelerationStructureKHR(ctx.device(), m_tlas, nullptr);
        m_tlas = VK_NULL_HANDLE;
    }
    destroyBuffer(ctx, m_instanceBuffer[0]);
    destroyBuffer(ctx, m_instanceBuffer[1]);
    destroyBuffer(ctx, m_tlasBuffer);
    destroyBuffer(ctx, m_tlasScratch);
    m_tlasCapacity = {0u, 0u};
    m_tlasSlotSynced = {false, false};
    m_tlasBuiltCount = 0;
    m_tlasRefitsSinceBuild = 0;
    m_tlasAllowsUpdate = false;
    m_tlasHasDynamic = true;
    m_lastMeshRendererCount = 0;
    m_lastTlasHash = 0;
    m_lastTlasTopoHash = 0;

    for(auto& m:m_meshes) releaseMesh(ctx,m);
    m_meshes.clear();
    m_syncedClearVersion = 0;
    m_syncedTopologyVersion = 0;
}

} // namespace aether
