#pragma once

#include "gpu/vk_context.hpp"
#include "gpu/vk_resources.hpp"
#include "scene/scene.hpp"

#include <vector>

namespace aether {

struct GpuMeshBLAS {
    GpuBuffer vertexBuffer{};
    GpuBuffer indexBuffer{};
    GpuBuffer blasBuffer{};
    GpuBuffer scratchBuffer{};
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkDeviceAddress blasAddress = 0;
    u32 vertexCount = 0;
    u32 indexCount = 0;
    bool dynamic = false;
};

class VkAccelManager {
public:
    void syncSceneMeshes(const VkContext& ctx, Scene& scene);
    void updateDynamicMeshesAndBuildTLAS(const VkContext& ctx, VkCommandBuffer cmd, Scene& scene,
                                         std::vector<InstanceGPU>& outInstances);
    void shutdown(const VkContext& ctx);

    VkAccelerationStructureKHR tlas() const { return m_tlas; }
    const std::vector<GpuMeshBLAS>& meshes() const { return m_meshes; }

private:
    void buildSingleBLAS(const VkContext& ctx, const MeshData& meshData, GpuMeshBLAS& gpuMesh);

    std::vector<GpuMeshBLAS> m_meshes;
    u32 m_syncedTopologyVersion = 0;

    GpuBuffer m_instanceBuffer{};
    GpuBuffer m_tlasBuffer{};
    GpuBuffer m_tlasScratch{};
    VkAccelerationStructureKHR m_tlas = VK_NULL_HANDLE;
    u32 m_tlasCapacity = 0;
    u32 m_tlasBuiltCount = 0;
    u32 m_tlasRefitsSinceBuild = 0;
    bool m_tlasAllowsUpdate = false;
    u64 m_lastTlasHash = 0;
    u64 m_tlasRefitTotal = 0;
    u64 m_tlasRebuildTotal = 0;
    u64 m_tlasSkipTotal = 0;
};

} // namespace aether
