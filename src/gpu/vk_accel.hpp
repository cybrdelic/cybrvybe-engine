#pragma once

#include "gpu/vk_context.hpp"
#include "gpu/vk_resources.hpp"
#include "scene/scene.hpp"

#include <array>
#include <vector>
#include <cstring>
#include <algorithm>

namespace aether {

struct GpuMeshBLAS {
    // Additional ray tracing pieces share one ECS entity and material.
    // The original mesh remains intact for collision, editing and picking.
    std::vector<GpuMeshBLAS> parts;
    GpuBuffer vertexBuffer{};
    GpuBuffer deformFixed{};
    std::array<GpuBuffer, 2> deformFrame{};
    u32 deformRevision=0;
    u32 deformKind=0;
    GpuBuffer prevVertexBuffer{};  // slot 1 of 3-slot dynamic VB ring (2-in-flight safe per-vertex MVs)
    GpuBuffer thirdVertexBuffer{}; // slot 2 of 3-slot dynamic VB ring (2-in-flight safe per-vertex MVs)
    GpuBuffer indexBuffer{};
    GpuBuffer blasBuffer{};
    GpuBuffer scratchBuffer{};
    GpuBuffer ommBuffer{};
    VkAccelerationStructureKHR blas = VK_NULL_HANDLE;
    VkMicromapEXT omm = VK_NULL_HANDLE;
    VkDeviceAddress blasAddress = 0;
    u32 vertexCount = 0;
    u32 indexCount = 0;
    u32 currVbIdx = 0;
    std::array<u32,3> uploadedPrefix{};
    bool dynamic = false;
    bool hasPrevVb = false;
    bool refitThisFrame = false;
    bool packedVertices = false;
    u8 blasCategory = 0; // 0=other, 1=ocean, 2=resident, 3=foliage, 4=vehicle, 5=player

    u32 ringSize() const { return (dynamic && thirdVertexBuffer.address != 0ull) ? 3u : 2u; }
    const GpuBuffer& vbSlot(u32 idx) const {
        return (idx == 0u) ? vertexBuffer : ((idx == 1u) ? prevVertexBuffer : thirdVertexBuffer);
    }
    GpuBuffer& vbSlot(u32 idx) {
        return (idx == 0u) ? vertexBuffer : ((idx == 1u) ? prevVertexBuffer : thirdVertexBuffer);
    }
    const GpuBuffer& currVB() const { return dynamic ? vbSlot(currVbIdx % ringSize()) : vertexBuffer; }
    GpuBuffer& currVB() { return dynamic ? vbSlot(currVbIdx % ringSize()) : vertexBuffer; }
    const GpuBuffer& prevVB() const {
        if (!dynamic) return prevVertexBuffer;
        const u32 n = ringSize();
        return vbSlot((currVbIdx + n - 1u) % n);
    }
    GpuBuffer& prevVB() {
        if (!dynamic) return prevVertexBuffer;
        const u32 n = ringSize();
        return vbSlot((currVbIdx + n - 1u) % n);
    }
};

class VkAccelManager {
public:
    void syncSceneMeshes(const VkContext& ctx, Scene& scene);
    struct InstanceBatch {
        std::vector<VkAccelerationStructureInstanceKHR> vk;
        std::vector<InstanceGPU> metadata;
        std::vector<std::pair<u32,u32>> dynamicSlots;
        std::vector<u8> masks;
        // One persistent renderer snapshot per ordered partition. Shapes
        // and addresses are immutable until the next acceleration sync.
        std::vector<MeshRenderer> layout;
        std::array<std::vector<Entity>,6> membership;
        std::array<u32,16> counts{};
        std::vector<u8> glass;
        u32 stormKey=~0u;
        u64 layoutTopology=0;
        std::array<std::vector<std::pair<u32,u32>>,16> localDynamic;
        struct ActiveSlot { u32 mrIdx; u32 outIdx; };
        std::vector<ActiveSlot> activeSlots;
        std::array<u64, 8> poolVersions{};
        u32 colliderVersion = ~0u;
        u32 dirtyColliderRev = ~0u;
        // One byte bitmask per retained output record: bit0 (0x01) = TLAS dirty, bit1 (0x02) = Metadata dirty.
        std::vector<u8> changed;
        std::vector<u8> prevChanged;
        bool prevAnyChanged=true;
        void commitSlotChanges() {
            prevAnyChanged = !allStaticUnchanged;
            prevChanged = changed;
        }
        template<class T>
        size_t upload(void* mapped,const std::vector<T>& data,bool resized=false,bool dualSlot=false,
                      u8 maskBits=0x03u, VkDeviceSize* outMinOff=nullptr, VkDeviceSize* outMaxEnd=nullptr) const {
            if(data.empty()) {
                if (outMinOff) *outMinOff = 0;
                if (outMaxEnd) *outMaxEnd = 0;
                return 0;
            }
            if(resized || !valid || changed.size()!=data.size() || (dualSlot && prevChanged.size()!=data.size())){
                const size_t fullBytes = data.size() * sizeof(T);
                std::memcpy(mapped,data.data(),fullBytes);
                if (outMinOff) *outMinOff = 0;
                if (outMaxEnd) *outMaxEnd = static_cast<VkDeviceSize>(fullBytes);
                return fullBytes;
            }
            // Exact dirty-run coalescing with 8-byte fast zero-skip (eliminates 32-slot WC PCIe amplification!)
            const u8* cPtr = changed.data();
            const u8* pPtr = dualSlot ? prevChanged.data() : nullptr;
            const size_t n = data.size();
            const u64 mask64 = 0x0101010101010101ull * static_cast<u64>(maskBits);
            size_t bytes = 0;
            size_t minIdx = n, maxIdx = 0;
            size_t i = 0;
            while (i < n) {
                // Fast skip clean 8-slot chunks
                while (i + 8 <= n) {
                    u64 w = 0;
                    std::memcpy(&w, cPtr + i, 8);
                    if (pPtr) {
                        u64 pw = 0;
                        std::memcpy(&pw, pPtr + i, 8);
                        w |= pw;
                    }
                    if ((w & mask64) != 0ull) break;
                    i += 8;
                }
                while (i < n && (((cPtr[i] | (pPtr ? pPtr[i] : 0u)) & maskBits) == 0u)) ++i;
                if (i >= n) break;
                const size_t runStart = i;
                ++i;
                // Coalesce tiny <=1 clean gaps between adjacent dirty slots
                while (i < n) {
                    if (((cPtr[i] | (pPtr ? pPtr[i] : 0u)) & maskBits) != 0u) {
                        ++i;
                    } else if (i + 1 < n && (((cPtr[i + 1] | (pPtr ? pPtr[i + 1] : 0u)) & maskBits) != 0u)) {
                        i += 2;
                    } else {
                        break;
                    }
                }
                const size_t runBytes = (i - runStart) * sizeof(T);
                std::memcpy(static_cast<u8*>(mapped) + runStart * sizeof(T), data.data() + runStart, runBytes);
                bytes += runBytes;
                if (runStart < minIdx) minIdx = runStart;
                if (i > maxIdx) maxIdx = i;
            }
            if (outMinOff) *outMinOff = (minIdx < maxIdx) ? static_cast<VkDeviceSize>(minIdx * sizeof(T)) : 0;
            if (outMaxEnd) *outMaxEnd = (minIdx < maxIdx) ? static_cast<VkDeviceSize>(maxIdx * sizeof(T)) : 0;
            return bytes;
        }
        // The converted records already live in vk and metadata. Store only
        // their missing source data, never a pointer into an ECS pool.
        struct StaticInput {
            Transform transform{};
            u32 meshId=INVALID_ENTITY;
            u32 breezeVersion=0u;
        };
        std::vector<StaticInput> staticInputs;
        bool allStaticUnchanged=false;
        bool dynamic=false, motion=false, valid=false;
        u32 clearVersion=0, topology=0, transforms=0;
        u64 topoHash=0;
    };
    // One producer owns both CPU arrays until it has copied the resulting metadata to the SSBO.
    InstanceBatch& interactiveBatch() { return m_interactiveBatch; }
    std::vector<InstanceGPU>& interactiveMetadata() { return m_interactiveBatch.metadata; }
    // CPU staging only. No device access while the previous frame owns the buffers.
    void collectInstances(const Scene& scene, InstanceBatch& batch) const;
    void updateDynamicMeshesAndBuildTLAS(const VkContext& ctx, VkCommandBuffer cmd, Scene& scene,
                                         std::vector<InstanceGPU>& outInstances, InstanceBatch* prepared=nullptr,
                                         u32 frameSlot=0u, bool dualSlot=false);
    void streamGeometry(const VkContext& ctx,VkCommandBuffer cmd,glm::vec3 eye,u32 slot,bool pressure);
    void setStreamEye(const glm::vec3& eye) { m_streamEye = eye; m_hasStreamEye = true; }
    void setPipelineCache(VkPipelineCache cache) { m_deformPipelineCache = cache; }
    void shutdown(const VkContext& ctx);

    VkAccelerationStructureKHR tlas() const { return m_tlas; }
    u64 tlasGeneration() const { return m_tlasGeneration; }
    const std::vector<GpuMeshBLAS>& meshes() const { return m_meshes; }

private:
    void buildSingleBLAS(const VkContext& ctx, const Scene& scene, const MeshData& meshData, i32 singleMatId, GpuMeshBLAS& gpuMesh);

    VkPipeline m_deformPipeline=VK_NULL_HANDLE;
    VkPipelineLayout m_deformLayout=VK_NULL_HANDLE;
    VkPipelineCache m_deformPipelineCache=VK_NULL_HANDLE;
    bool m_deformTried=false;
    struct StreetPage {
        u32 mesh,part;
        glm::vec3 center;
        float radius;
        bool remote=false;
        bool coast=false;
    };
    std::vector<StreetPage> m_pages;
    std::array<std::vector<GpuBuffer>,2> m_retiredPages;
    size_t m_pageCursor=0;
    VkDeviceSize m_remoteBytes=0;
    glm::vec3 m_streamEye{88.f, 2.f, 30.f};
    bool m_hasStreamEye = false;
    InstanceBatch m_interactiveBatch;
    std::vector<GpuMeshBLAS> m_meshes;
    std::vector<u32> m_dynamicMeshIndices;
    std::vector<f32> m_meshMaxDist;
    u32 m_cachedTlasSizeCount = ~0u;
    VkBuildAccelerationStructureFlagsKHR m_cachedTlasSizeFlags = 0;
    VkBuildAccelerationStructureModeKHR m_cachedTlasSizeMode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    VkAccelerationStructureBuildSizesInfoKHR m_cachedTlasSizeInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    u32 m_syncedClearVersion = 0;
    u32 m_syncedTopologyVersion = 0;

    std::array<GpuBuffer, 2> m_instanceBuffer{};
    GpuBuffer m_tlasBuffer{};
    GpuBuffer m_tlasScratch{};
    VkAccelerationStructureKHR m_tlas = VK_NULL_HANDLE;
    u64 m_tlasGeneration = 0;
    std::array<u32, 2> m_tlasCapacity{0u, 0u};
    std::array<bool, 2> m_tlasSlotSynced{false, false};
    u32 m_tlasBuiltCount = 0;
    u32 m_tlasRefitsSinceBuild = 0;
    bool m_tlasAllowsUpdate = false;
    bool m_tlasHasDynamic = true;
    bool m_hadMotionLastFrame = false;
    std::size_t m_lastMeshRendererCount = 0;
    u32 m_lastTransformVersion = 0;
    u64 m_lastTlasHash = 0;
    u64 m_lastTlasTopoHash = 0;
    u64 m_tlasRefitTotal = 0;
    u64 m_tlasRebuildTotal = 0;
    u64 m_tlasSkipTotal = 0;
    u64 m_blasRefitTotal = 0;
    u64 m_blasRefitOcean = 0;
    u64 m_blasRefitResident = 0;
    u64 m_blasRefitPlayer = 0;
    u64 m_blasRefitFoliage = 0;
    u64 m_blasRefitVehicle = 0;
    u64 m_blasRefitOther = 0;
};

} // namespace aether
