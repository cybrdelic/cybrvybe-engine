#include "gpu/vk_accel.hpp"
#include "core/log.hpp"

#include <cstring>

namespace aether {

void VkAccelManager::shutdown(const VkContext& ctx) {
    if (m_tlas) {
        vkDestroyAccelerationStructureKHR(ctx.device(), m_tlas, nullptr);
        m_tlas = VK_NULL_HANDLE;
    }
    destroyBuffer(ctx, m_instanceBuffer);
    destroyBuffer(ctx, m_tlasBuffer);
    destroyBuffer(ctx, m_tlasScratch);
    m_tlasCapacity = 0;

    for (auto& m : m_meshes) {
        if (m.blas) vkDestroyAccelerationStructureKHR(ctx.device(), m.blas, nullptr);
        destroyBuffer(ctx, m.vertexBuffer);
        destroyBuffer(ctx, m.indexBuffer);
        destroyBuffer(ctx, m.blasBuffer);
        destroyBuffer(ctx, m.scratchBuffer);
    }
    m_meshes.clear();
    m_syncedTopologyVersion = 0;
}

void VkAccelManager::buildSingleBLAS(const VkContext& ctx, const MeshData& meshData, GpuMeshBLAS& gpuMesh) {
    gpuMesh.vertexCount = static_cast<u32>(meshData.vertices.size());
    gpuMesh.indexCount = static_cast<u32>(meshData.indices.size());
    gpuMesh.dynamic = meshData.dynamic;

    VkDeviceSize vbSize = gpuMesh.vertexCount * sizeof(VertexGPU);
    VkDeviceSize ibSize = gpuMesh.indexCount * sizeof(u32);

    VkBufferUsageFlags rtInputUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    gpuMesh.vertexBuffer = createBuffer(ctx, vbSize, rtInputUsage,
        meshData.dynamic ? VMA_MEMORY_USAGE_AUTO : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, meshData.dynamic);
    gpuMesh.indexBuffer = createBuffer(ctx, ibSize, rtInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);

    if (meshData.dynamic) {
        std::memcpy(gpuMesh.vertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
        vmaFlushAllocation(ctx.allocator(), gpuMesh.vertexBuffer.allocation, 0, vbSize);
    } else {
        uploadBufferStaged(ctx, gpuMesh.vertexBuffer, meshData.vertices.data(), vbSize);
    }
    uploadBufferStaged(ctx, gpuMesh.indexBuffer, meshData.indices.data(), ibSize);

    VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triData.vertexData.deviceAddress = gpuMesh.vertexBuffer.address;
    triData.vertexStride = sizeof(VertexGPU);
    triData.maxVertex = gpuMesh.vertexCount > 0 ? gpuMesh.vertexCount - 1 : 0;
    triData.indexType = VK_INDEX_TYPE_UINT32;
    triData.indexData.deviceAddress = gpuMesh.indexBuffer.address;

    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = meshData.alphaTested ? 0u : VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = triData;

    VkBuildAccelerationStructureFlagsKHR buildFlags = meshData.dynamic
        ? (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)
        : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = buildFlags;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geom;

    u32 primitiveCount = gpuMesh.indexCount / 3;
    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &buildInfo, &primitiveCount, &sizeInfo);

    gpuMesh.blasBuffer = createBuffer(ctx, sizeInfo.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = gpuMesh.blasBuffer.buffer;
    asci.size = sizeInfo.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    AETHER_CHECK_VK(vkCreateAccelerationStructureKHR(ctx.device(), &asci, nullptr, &gpuMesh.blas));

    VkDeviceSize scratchSz = std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize);
    GpuBuffer scratch = createBuffer(ctx, scratchSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, ctx.minScratchAlignment());

    buildInfo.dstAccelerationStructure = gpuMesh.blas;
    buildInfo.scratchData.deviceAddress = scratch.address;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = primitiveCount;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
    });

    if (meshData.dynamic) {
        gpuMesh.scratchBuffer = scratch;
    } else {
        destroyBuffer(ctx, scratch);
    }

    VkAccelerationStructureDeviceAddressInfoKHR addrInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
    addrInfo.accelerationStructure = gpuMesh.blas;
    gpuMesh.blasAddress = vkGetAccelerationStructureDeviceAddressKHR(ctx.device(), &addrInfo);
}

void VkAccelManager::syncSceneMeshes(const VkContext& ctx, Scene& scene) {
    if (m_syncedTopologyVersion == scene.topologyVersion()) return;

    // Wait idle before rebuilding static/topology BLASes
    vkDeviceWaitIdle(ctx.device());
    for (auto& m : m_meshes) {
        if (m.blas) vkDestroyAccelerationStructureKHR(ctx.device(), m.blas, nullptr);
        destroyBuffer(ctx, m.vertexBuffer);
        destroyBuffer(ctx, m.indexBuffer);
        destroyBuffer(ctx, m.blasBuffer);
        destroyBuffer(ctx, m.scratchBuffer);
    }
    m_meshes.clear();

    auto& sceneMeshes = scene.meshes();
    m_meshes.resize(sceneMeshes.size());
    for (std::size_t i = 0; i < sceneMeshes.size(); ++i) {
        buildSingleBLAS(ctx, sceneMeshes[i], m_meshes[i]);
        sceneMeshes[i].gpuDirty = false;
    }

    m_syncedTopologyVersion = scene.topologyVersion();
    AETHER_INFO("Accel", "Built %zu BLASes", m_meshes.size());
}

void VkAccelManager::updateDynamicMeshesAndBuildTLAS(const VkContext& ctx, VkCommandBuffer cmd, Scene& scene,
                                                     std::vector<InstanceGPU>& outInstances) {
    syncSceneMeshes(ctx, scene);

    // 1. Refit any dirty dynamic BLAS (e.g. XPBD cloth)
    auto& sceneMeshes = scene.meshes();
    bool anyRefit = false;
    for (std::size_t i = 0; i < sceneMeshes.size(); ++i) {
        if (!sceneMeshes[i].dynamic || !sceneMeshes[i].gpuDirty) continue;
        auto& gm = m_meshes[i];
        VkDeviceSize vbSize = gm.vertexCount * sizeof(VertexGPU);
        std::memcpy(gm.vertexBuffer.mapped, sceneMeshes[i].vertices.data(), static_cast<std::size_t>(vbSize));
        vmaFlushAllocation(ctx.allocator(), gm.vertexBuffer.allocation, 0, vbSize);

        VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triData.vertexData.deviceAddress = gm.vertexBuffer.address;
        triData.vertexStride = sizeof(VertexGPU);
        triData.maxVertex = gm.vertexCount - 1;
        triData.indexType = VK_INDEX_TYPE_UINT32;
        triData.indexData.deviceAddress = gm.indexBuffer.address;

        VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
        geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
        geom.flags = sceneMeshes[i].alphaTested ? 0u : VK_GEOMETRY_OPAQUE_BIT_KHR;
        geom.geometry.triangles = triData;

        VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
        buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
        buildInfo.srcAccelerationStructure = gm.blas;
        buildInfo.dstAccelerationStructure = gm.blas;
        buildInfo.geometryCount = 1;
        buildInfo.pGeometries = &geom;
        buildInfo.scratchData.deviceAddress = gm.scratchBuffer.address;

        VkAccelerationStructureBuildRangeInfoKHR range{};
        range.primitiveCount = gm.indexCount / 3;
        const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

        sceneMeshes[i].gpuDirty = false;
        anyRefit = true;
    }

    if (anyRefit) {
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // 2. Collect TLAS instances & InstanceGPU metadata
    outInstances.clear();
    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    const auto& reg = scene.registry();

    for (Entity e : reg.view<MeshRenderer>()) {
        const auto& mr = reg.get<MeshRenderer>(e);
        if (!mr.visible || mr.meshId >= m_meshes.size()) continue;

        glm::mat4 model = reg.has<Transform>(e) ? reg.get<Transform>(e).matrix() : glm::mat4(1.0f);
        glm::mat4 prevModel = reg.has<PrevTransform>(e) ? reg.get<PrevTransform>(e).matrix : model;

        u32 idx = static_cast<u32>(outInstances.size());

        InstanceGPU instGpu{};
        instGpu.model = model;
        instGpu.prevModel = prevModel;
        instGpu.vertexAddress = m_meshes[mr.meshId].vertexBuffer.address;
        instGpu.indexAddress = m_meshes[mr.meshId].indexBuffer.address;
        instGpu.materialId = mr.materialId;
        instGpu.entityId = e + 1; // 0 reserved for sky miss
        instGpu.flags = mr.castShadows ? 1u : 0u;
        outInstances.push_back(instGpu);

        VkAccelerationStructureInstanceKHR vkInst{};
        // Convert column-major glm::mat4 -> 3x4 row-major VkTransformMatrixKHR
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                vkInst.transform.matrix[r][c] = model[c][r];
            }
        }
        vkInst.instanceCustomIndex = idx;
        vkInst.mask = mr.castShadows ? 0xFF : 0x01; // primary visibility bit 0, shadow mask bit 1
        vkInst.instanceShaderBindingTableRecordOffset = 0;
        // Disable backface culling on refractive/double-sided cloth meshes
        vkInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        vkInst.accelerationStructureReference = m_meshes[mr.meshId].blasAddress;
        vkInstances.push_back(vkInst);
    }

    u32 count = static_cast<u32>(vkInstances.size());
    if (count == 0) return;

    if (count > m_tlasCapacity) {
        m_tlasCapacity = std::max(count * 2, 64u);
        destroyBuffer(ctx, m_instanceBuffer);
        m_instanceBuffer = createBuffer(ctx, m_tlasCapacity * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, VMA_MEMORY_USAGE_AUTO, true);
    }

    std::memcpy(m_instanceBuffer.mapped, vkInstances.data(), count * sizeof(VkAccelerationStructureInstanceKHR));
    vmaFlushAllocation(ctx.allocator(), m_instanceBuffer.allocation, 0, count * sizeof(VkAccelerationStructureInstanceKHR));

    VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = m_instanceBuffer.address;

    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &buildInfo, &count, &sizeInfo);

    if (m_tlasBuffer.size < sizeInfo.accelerationStructureSize) {
        if (m_tlas) {
            vkDestroyAccelerationStructureKHR(ctx.device(), m_tlas, nullptr);
            m_tlas = VK_NULL_HANDLE;
        }
        destroyBuffer(ctx, m_tlasBuffer);
        m_tlasBuffer = createBuffer(ctx, sizeInfo.accelerationStructureSize * 2,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

        VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
        asci.buffer = m_tlasBuffer.buffer;
        asci.size = m_tlasBuffer.size;
        asci.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
        AETHER_CHECK_VK(vkCreateAccelerationStructureKHR(ctx.device(), &asci, nullptr, &m_tlas));
    }

    if (m_tlasScratch.size < sizeInfo.buildScratchSize) {
        destroyBuffer(ctx, m_tlasScratch);
        m_tlasScratch = createBuffer(ctx, sizeInfo.buildScratchSize * 2,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, ctx.minScratchAlignment());
    }

    buildInfo.dstAccelerationStructure = m_tlas;
    buildInfo.scratchData.deviceAddress = m_tlasScratch.address;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace aether
