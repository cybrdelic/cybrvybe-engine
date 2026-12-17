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

using accel_detail::releaseMesh;

namespace {

// Official Vulkan VK_EXT_opacity_micromap bird-curve space-filling barycentric mapping
u32 barycentricsToOmmCurveIndex(f32 u, f32 v, u32 level) {
    u = std::clamp(u, 0.0f, 1.0f);
    v = std::clamp(v, 0.0f, 1.0f);
    const u32 N = 1u << level;
    f32 fu = u * static_cast<f32>(N);
    f32 fv = v * static_cast<f32>(N);
    u32 iu = static_cast<u32>(fu);
    u32 iv = static_cast<u32>(fv);
    f32 uf = fu - static_cast<f32>(iu);
    f32 vf = fv - static_cast<f32>(iv);
    if (iu >= N) iu = N - 1u;
    if (iv >= N) iv = N - 1u;
    u32 iuv = iu + iv;
    if (iuv >= N) iu -= (iuv - N + 1u);
    u32 iw = ~(iu + iv);
    if (uf + vf >= 1.0f && iuv < N - 1u) --iw;

    u32 b0 = ~(iu ^ iw);
    b0 &= (N - 1u);
    u32 t = (iu ^ iv) & b0;
    u32 f = t;
    f ^= f >> 1u;
    f ^= f >> 2u;
    f ^= f >> 4u;
    f ^= f >> 8u;
    u32 b1 = ((f ^ iu) & ~b0) | t;

    b0 = (b0 | (b0 << 8u)) & 0x00ff00ffu;
    b0 = (b0 | (b0 << 4u)) & 0x0f0f0f0fu;
    b0 = (b0 | (b0 << 2u)) & 0x33333333u;
    b0 = (b0 | (b0 << 1u)) & 0x55555555u;

    b1 = (b1 | (b1 << 8u)) & 0x00ff00ffu;
    b1 = (b1 | (b1 << 4u)) & 0x0f0f0f0fu;
    b1 = (b1 | (b1 << 2u)) & 0x33333333u;
    b1 = (b1 | (b1 << 1u)) & 0x55555555u;

    return b0 | (b1 << 1u);
}

struct OmmMicroTriBary {
    u32 curveIdx;
    f32 u0, v0, u1, v1, u2, v2;
};

const std::vector<OmmMicroTriBary>& getOmmMicroTriTable(u32 level) {
    static std::vector<OmmMicroTriBary> tables[6];
    if (tables[level].empty()) {
        const u32 N = 1u << level;
        const f32 invN = 1.0f / static_cast<f32>(N);
        auto& tbl = tables[level];
        tbl.reserve(std::size_t(1) << (2u * level));
        for (u32 iu = 0; iu < N; ++iu) {
            for (u32 iv = 0; iv < N - iu; ++iv) {
                f32 u0 = static_cast<f32>(iu) * invN;
                f32 v0 = static_cast<f32>(iv) * invN;
                f32 u1 = static_cast<f32>(iu + 1u) * invN;
                f32 v1 = static_cast<f32>(iv + 1u) * invN;
                f32 cu = (static_cast<f32>(iu) + 1.0f / 3.0f) * invN;
                f32 cv = (static_cast<f32>(iv) + 1.0f / 3.0f) * invN;
                tbl.push_back({barycentricsToOmmCurveIndex(cu, cv, level), u0, v0, u1, v0, u0, v1});
                if (iu + iv + 1u < N) {
                    f32 cu2 = (static_cast<f32>(iu) + 2.0f / 3.0f) * invN;
                    f32 cv2 = (static_cast<f32>(iv) + 2.0f / 3.0f) * invN;
                    tbl.push_back({barycentricsToOmmCurveIndex(cu2, cv2, level), u1, v1, u1, v0, u0, v1});
                }
            }
        }
    }
    return tables[level];
}

inline f32 sampleTexAlpha01(const TextureData& tex, i32 tx, i32 ty) {
    const i32 W = static_cast<i32>(tex.width);
    const i32 H = static_cast<i32>(tex.height);
    if (W <= 0 || H <= 0 || tex.pixels.empty()) return 1.0f;
    i32 x = tx % W; if (x < 0) x += W;
    i32 y = ty % H; if (y < 0) y += H;

    if (tex.format == TextureFormat::RGBA8) {
        std::size_t idx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(W) + static_cast<std::size_t>(x)) * 4u + 3u;
        return (idx < tex.pixels.size()) ? (static_cast<f32>(tex.pixels[idx]) * (1.0f / 255.0f)) : 1.0f;
    }
    if (tex.format == TextureFormat::BC3) {
        const u32 blocksX = (tex.width + 3u) >> 2u;
        const u32 bx = static_cast<u32>(x) >> 2u;
        const u32 by = static_cast<u32>(y) >> 2u;
        const u32 lx = static_cast<u32>(x) & 3u;
        const u32 ly = static_cast<u32>(y) & 3u;
        const std::size_t off = (static_cast<std::size_t>(by) * blocksX + bx) * 16u;
        if (off + 8u > tex.pixels.size()) return 1.0f;
        const u8* blk = tex.pixels.data() + off;
        const u32 a0 = blk[0];
        const u32 a1 = blk[1];
        u64 bits = 0;
        for (int k = 0; k < 6; ++k) bits |= (static_cast<u64>(blk[2 + k]) << (8 * k));
        const u32 code = static_cast<u32>((bits >> (3u * (ly * 4u + lx))) & 7u);
        u32 a = a0;
        if (code == 0u) a = a0;
        else if (code == 1u) a = a1;
        else if (a0 > a1) a = ((8u - code) * a0 + (code - 1u) * a1) / 7u;
        else if (code == 6u) a = 0u;
        else if (code == 7u) a = 255u;
        else a = ((6u - code) * a0 + (code - 1u) * a1) / 5u;
        return static_cast<f32>(a) * (1.0f / 255.0f);
    }
    return 1.0f; // BC1 has no alpha
}

// O(1) 2D Summed-Area Table (Integral Image) for alpha-pass / alpha-fail queries on RGBA8 or BC3 textures
struct OmmAlphaSAT {
    i32 W = 0;
    i32 H = 0;
    std::vector<u32> passSat; // (W+1) x (H+1) prefix sum of texels passing cutoff
    std::vector<u32> failSat; // (W+1) x (H+1) prefix sum of texels failing cutoff

    void build(const TextureData& tex, f32 alphaFactor, f32 cutoff) {
        W = static_cast<i32>(tex.width);
        H = static_cast<i32>(tex.height);
        const std::size_t stride = static_cast<std::size_t>(W) + 1u;
        passSat.assign(stride * (static_cast<std::size_t>(H) + 1u), 0u);
        failSat.assign(stride * (static_cast<std::size_t>(H) + 1u), 0u);
        for (i32 y = 0; y < H; ++y) {
            u32 rowP = 0, rowF = 0;
            const std::size_t rowOff = static_cast<std::size_t>(y + 1) * stride;
            const std::size_t prevOff = static_cast<std::size_t>(y) * stride;
            for (i32 x = 0; x < W; ++x) {
                f32 a = sampleTexAlpha01(tex, x, y) * alphaFactor;
                if (a >= cutoff) ++rowP;
                else ++rowF;
                passSat[rowOff + x + 1] = passSat[prevOff + x + 1] + rowP;
                failSat[rowOff + x + 1] = failSat[prevOff + x + 1] + rowF;
            }
        }
    }

    inline u32 queryRect(const std::vector<u32>& sat, i32 x0, i32 y0, i32 x1, i32 y1) const {
        const std::size_t stride = static_cast<std::size_t>(W) + 1u;
        return sat[static_cast<std::size_t>(y1 + 1) * stride + static_cast<std::size_t>(x1 + 1)]
             - sat[static_cast<std::size_t>(y0)     * stride + static_cast<std::size_t>(x1 + 1)]
             - sat[static_cast<std::size_t>(y1 + 1) * stride + static_cast<std::size_t>(x0)]
             + sat[static_cast<std::size_t>(y0)     * stride + static_cast<std::size_t>(x0)];
    }

    // O(1) exact conservative query over any wrapped integer texel box [minX..maxX] x [minY..maxY]
    inline void queryWrapped(i32 minX, i32 maxX, i32 minY, i32 maxY, bool& anyPass, bool& anyFail) const {
        if (W <= 0 || H <= 0 || minX > maxX || minY > maxY) {
            anyPass = true;
            anyFail = true;
            return;
        }
        const i64 spanX = static_cast<i64>(maxX) - static_cast<i64>(minX) + 1;
        const i64 spanY = static_cast<i64>(maxY) - static_cast<i64>(minY) + 1;
        i32 xs0[2], xs1[2], nX = 0;
        if (spanX >= W) {
            xs0[0] = 0; xs1[0] = W - 1; nX = 1;
        } else {
            i32 a = minX % W; if (a < 0) a += W;
            i32 b = maxX % W; if (b < 0) b += W;
            if (a <= b) { xs0[0] = a; xs1[0] = b; nX = 1; }
            else        { xs0[0] = a; xs1[0] = W - 1; xs0[1] = 0; xs1[1] = b; nX = 2; }
        }
        i32 ys0[2], ys1[2], nY = 0;
        if (spanY >= H) {
            ys0[0] = 0; ys1[0] = H - 1; nY = 1;
        } else {
            i32 a = minY % H; if (a < 0) a += H;
            i32 b = maxY % H; if (b < 0) b += H;
            if (a <= b) { ys0[0] = a; ys1[0] = b; nY = 1; }
            else        { ys0[0] = a; ys1[0] = H - 1; ys0[1] = 0; ys1[1] = b; nY = 2; }
        }
        u32 pSum = 0, fSum = 0;
        for (i32 iy = 0; iy < nY; ++iy) {
            for (i32 ix = 0; ix < nX; ++ix) {
                pSum += queryRect(passSat, xs0[ix], ys0[iy], xs1[ix], ys1[iy]);
                fSum += queryRect(failSat, xs0[ix], ys0[iy], xs1[ix], ys1[iy]);
            }
        }
        anyPass = (pSum > 0u);
        anyFail = (fSum > 0u);
    }
};

bool canBuildOmmForMaterial(const MaterialGPU& mat, f32& outCutoff, f32& outFactor, bool& outUseVertAlpha) {
    if (mat.transmission > 0.5f) return false;
    if (mat.albedoTex < 0) return false;
    if (mat.gltfAlphaMode == 2u) {
        outCutoff = mat.gltfAlphaCutoff;
        outFactor = mat.gltfAlphaFactor;
        outUseVertAlpha = true;
        return true;
    }
    if (mat.gltfAlphaMode == 0u && mat.baseColor.a > 0.001f) {
        outCutoff = mat.baseColor.a;
        outFactor = 1.0f;
        outUseVertAlpha = false;
        return true;
    }
    return false;
}

} // namespace

namespace {

struct PendingCopyOp {
    GpuBuffer staging{};
    VkBuffer dst = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct PendingBlasWork {
    GpuMeshBLAS* target = nullptr;
    std::size_t meshIdx = 0;
    bool dynamic = false;
    bool hasOmmBuild = false;
    bool attachOmm = false;
    bool ommFromCache = false;
    bool wantCompact = false;
    u32 compactQueryIdx = 0;
    VkDeviceSize origBlasSize = 0;

    std::vector<PendingCopyOp> copies;
    GpuBuffer ommDataBuf{};
    GpuBuffer ommTriDescBuf{};
    GpuBuffer ommScratch{};
    GpuBuffer ommIndexBuf{};
    GpuBuffer blasScratch{};

    VkMicromapUsageEXT ommUsage{};
    VkMicromapBuildInfoEXT mmBuild{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
    VkAccelerationStructureTrianglesOpacityMicromapEXT triOmm{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT};
    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    VkAccelerationStructureBuildRangeInfoKHR range{};
};

void enqueueStagedCopy(const VkContext& ctx, std::vector<PendingCopyOp>& copies, VkDeviceSize& accumStagingBytes,
                       const GpuBuffer& dst, const void* data, VkDeviceSize size) {
    if (size == 0 || !data) return;
    GpuBuffer stg = createBuffer(ctx, size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VMA_MEMORY_USAGE_AUTO, true);
    std::memcpy(stg.mapped, data, static_cast<std::size_t>(size));
    vmaFlushAllocation(ctx.allocator(), stg.allocation, 0, size);
    copies.push_back(PendingCopyOp{stg, dst.buffer, size});
    accumStagingBytes += size;
}

struct OmmCacheHeader {
    char magic[8]; // "AETHOMM1"
    u64 keyHash;
    u32 primitiveCount;
    u32 subdiv;
    u32 numIndexed;
    u32 rawDataBytes;
    u32 triDescCount;
    u32 status; // 0 = skipped, 1 = promotedFullyOpaque, 2 = ommBuilt
    u64 cntOpaque;
    u64 cntTrans;
    u64 cntUnk;
};

u64 hashOmmInputs(const MeshData& meshData, const TextureData& tex, u32 subdiv, f32 alphaFactor, f32 alphaCutoff, bool useVertAlpha) {
    auto fnv = [](u64 h, const void* p, std::size_t n) -> u64 {
        const auto* b = static_cast<const u8*>(p);
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<u64>(b[i]);
            h *= 1099511628211ull;
        }
        return h;
    };
    u64 h = 14695981039346656037ull;
    const u32 meta[7] = {
        subdiv, tex.width, tex.height, static_cast<u32>(tex.format),
        static_cast<u32>(useVertAlpha ? 1u : 0u),
        static_cast<u32>(meshData.indices.size()),
        static_cast<u32>(meshData.vertices.size())
    };
    h = fnv(h, meta, sizeof(meta));
    h = fnv(h, &meshData.aabbMin, sizeof(meshData.aabbMin));
    h = fnv(h, &meshData.aabbMax, sizeof(meshData.aabbMax));
    h = fnv(h, &alphaFactor, sizeof(alphaFactor));
    h = fnv(h, &alphaCutoff, sizeof(alphaCutoff));
    if (!tex.pixels.empty()) {
        const std::size_t step = (tex.pixels.size() > (256u << 10)) ? 64u : 16u;
        for (std::size_t i = 0; i < tex.pixels.size(); i += step) {
            h = fnv(h, &tex.pixels[i], std::min<std::size_t>(16u, tex.pixels.size() - i));
        }
        const std::size_t tail = std::min<std::size_t>(16u, tex.pixels.size());
        h = fnv(h, tex.pixels.data() + (tex.pixels.size() - tail), tail);
    }
    if (!meshData.indices.empty()) {
        const std::size_t nIdx = meshData.indices.size();
        const std::size_t idxStep = std::max<std::size_t>(1u, nIdx / 4096u);
        for (std::size_t i = 0; i < nIdx; i += idxStep) {
            h = fnv(h, &meshData.indices[i], sizeof(u32));
        }
        h = fnv(h, &meshData.indices[nIdx - 1u], sizeof(u32));
    }
    if (!meshData.vertices.empty()) {
        const std::size_t nVert = meshData.vertices.size();
        const std::size_t vertStep = std::max<std::size_t>(1u, nVert / 4096u);
        for (std::size_t i = 0; i < nVert; i += vertStep) {
            const auto& v = meshData.vertices[i];
            const f32 uva[3] = {v.u, v.v, v.color.a};
            h = fnv(h, uva, sizeof(uva));
        }
        const auto& vl = meshData.vertices[nVert - 1u];
        const f32 uval[3] = {vl.u, vl.v, vl.color.a};
        h = fnv(h, uval, sizeof(uval));
    }
    return h;
}

std::filesystem::path ommCachePathFor(u64 keyHash) {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "aether_omm";
    if (ec) dir = std::filesystem::current_path() / ".omm_cache";
    std::filesystem::create_directories(dir, ec);
    std::ostringstream ss;
    ss << std::hex << std::setfill('0') << std::setw(16) << keyHash << ".omm";
    return dir / ss.str();
}

void prepareMeshWork(const VkContext& ctx, const Scene& scene, const MeshData& meshData, i32 singleMatId,
                     GpuMeshBLAS& gpuMesh, PendingBlasWork& work, VkDeviceSize& accumStagingBytes) {
    gpuMesh.vertexCount = static_cast<u32>(meshData.vertices.size());
    gpuMesh.uploadedPrefix.fill(std::min(meshData.livePrefix,gpuMesh.vertexCount));
    gpuMesh.indexCount = static_cast<u32>(meshData.indices.size());
    gpuMesh.dynamic = meshData.dynamic;
    gpuMesh.packedVertices = false;
    work.dynamic = meshData.dynamic;

    bool usePackedVb = !meshData.dynamic && gpuMesh.vertexCount > 0 && !aether::envCStr("AETHER_DISABLE_PACKED_VB");
    if (usePackedVb) {
        for (const auto& v : meshData.vertices) {
            if (v.color.r < -1e-4f || v.color.r > 1.0001f ||
                v.color.g < -1e-4f || v.color.g > 1.0001f ||
                v.color.b < -1e-4f || v.color.b > 1.0001f ||
                v.color.a < -1e-4f || v.color.a > 1.0001f) {
                usePackedVb = false;
                break;
            }
        }
    }
    gpuMesh.packedVertices = usePackedVb;

    VkDeviceSize vbSize = gpuMesh.vertexCount * (usePackedVb ? sizeof(PackedVertexGPU) : sizeof(VertexGPU));
    VkDeviceSize ibSize = gpuMesh.indexCount * sizeof(u32);

    VkBufferUsageFlags rtInputUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
                                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBufferUsageFlags dynVbUsage = rtInputUsage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

    // Keep CPU-mapped triple-buffered dynamic VBs on VMA_MEMORY_USAGE_AUTO so destruction/vehicle pools
    // NEVER evict dense grass/world BLASes & textures out of 8 GB DEVICE_LOCAL VRAM!
    const VmaMemoryUsage dynUsage = VMA_MEMORY_USAGE_AUTO;
    gpuMesh.vertexBuffer = createBuffer(ctx, vbSize, meshData.dynamic ? dynVbUsage : rtInputUsage,
        meshData.dynamic ? dynUsage : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, meshData.dynamic);
    if (meshData.dynamic) {
        gpuMesh.prevVertexBuffer = createBuffer(ctx, vbSize, dynVbUsage, dynUsage, true);
        gpuMesh.thirdVertexBuffer = createBuffer(ctx, vbSize, dynVbUsage, dynUsage, true);
    }
    gpuMesh.indexBuffer = createBuffer(ctx, ibSize, rtInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);

    if (meshData.dynamic) {
        if(meshData.deform.ready && (meshData.deform.kind==5 || meshData.deform.kind==6)){
            const auto& d=meshData.deform;
            gpuMesh.deformFixed=createBuffer(ctx,d.fixed.size(),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,false,16);
            enqueueStagedCopy(ctx,work.copies,accumStagingBytes,gpuMesh.deformFixed,d.fixed.data(),d.fixed.size());
            gpuMesh.deformKind=d.kind;
            gpuMesh.deformRevision=d.revision;
            for(auto& slot:gpuMesh.deformFrame)
                slot=createBuffer(ctx,d.frame.size(),VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,true,16);
        }
        if(meshData.deform.ready && meshData.deform.kind==1){
            gpuMesh.deformFixed=createBuffer(ctx,vbSize,VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT,VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,false,16);
            enqueueStagedCopy(ctx,work.copies,accumStagingBytes,gpuMesh.deformFixed,meshData.vertices.data(),vbSize);
        }
        if (vbSize > 0) {
            std::memcpy(gpuMesh.vertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
            vmaFlushAllocation(ctx.allocator(), gpuMesh.vertexBuffer.allocation, 0, vbSize);
            std::memcpy(gpuMesh.prevVertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
            vmaFlushAllocation(ctx.allocator(), gpuMesh.prevVertexBuffer.allocation, 0, vbSize);
            std::memcpy(gpuMesh.thirdVertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
            vmaFlushAllocation(ctx.allocator(), gpuMesh.thirdVertexBuffer.allocation, 0, vbSize);
        }
        gpuMesh.currVbIdx = 0;
        gpuMesh.hasPrevVb = true;
    } else if (usePackedVb) {
        std::vector<PackedVertexGPU> packed(gpuMesh.vertexCount);
        for (u32 vi = 0; vi < gpuMesh.vertexCount; ++vi) {
            packed[vi] = packVertexGPU(meshData.vertices[vi]);
        }
        enqueueStagedCopy(ctx, work.copies, accumStagingBytes, gpuMesh.vertexBuffer, packed.data(), vbSize);
    } else {
        enqueueStagedCopy(ctx, work.copies, accumStagingBytes, gpuMesh.vertexBuffer, meshData.vertices.data(), vbSize);
    }
    enqueueStagedCopy(ctx, work.copies, accumStagingBytes, gpuMesh.indexBuffer, meshData.indices.data(), ibSize);

    u32 primitiveCount = gpuMesh.indexCount / 3;

    // Ada Hardware Opacity Micromap (VK_EXT_opacity_micromap) for static alpha-tested foliage/cutout meshes
    bool promotedFullyOpaque = false;
    if (meshData.alphaTested && !meshData.dynamic && primitiveCount > 0 && ctx.supportsOpacityMicromap()
        && singleMatId >= 0 && static_cast<std::size_t>(singleMatId) < scene.materials().size()) {
        const MaterialGPU& mat = scene.materials()[singleMatId].gpu;
        f32 alphaCutoff = 0.5f, alphaFactor = 1.0f;
        bool useVertAlpha = false;
        if (canBuildOmmForMaterial(mat, alphaCutoff, alphaFactor, useVertAlpha)
            && static_cast<std::size_t>(mat.albedoTex) < scene.textures().size()) {
            const TextureData& tex = scene.textures()[mat.albedoTex];
            if ((tex.format == TextureFormat::RGBA8 || tex.format == TextureFormat::BC3)
                && tex.width > 1 && tex.height > 1 && !tex.pixels.empty()) {
                // O(1) 2D Summed-Area Table + L2-cache-friendly subdivision (L=3 on >80k-tri trees fits in Ada 32MB L2!)
                const u32 subdiv = (primitiveCount > 80000u) ? 3u : std::min(4u, ctx.maxOmm4StateSubdiv());
                const u32 numMicro = 1u << (2u * subdiv);
                const u32 bytesPerTri = (numMicro * 2u + 7u) / 8u;

                const u64 ommKey = hashOmmInputs(meshData, tex, subdiv, alphaFactor, alphaCutoff, useVertAlpha);
                const std::filesystem::path ommCacheFile = ommCachePathFor(ommKey);

                std::vector<i32> triIndices;
                std::vector<u8> ommRawData;
                std::vector<VkMicromapTriangleEXT> ommTris;
                u32 numIndexed = 0;
                u32 ommStatus = 0; // 0 = skip, 1 = promotedFullyOpaque, 2 = ommBuilt
                u64 cntOpaque = 0, cntTrans = 0, cntUnk = 0;
                bool cacheHit = false;

                {
                    std::ifstream ifs(ommCacheFile, std::ios::binary);
                    OmmCacheHeader hdr{};
                    if (ifs && ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) &&
                        std::memcmp(hdr.magic, "AETHOMM1", 8) == 0 &&
                        hdr.keyHash == ommKey && hdr.primitiveCount == primitiveCount && hdr.subdiv == subdiv) {
                        ommStatus = hdr.status;
                        numIndexed = hdr.numIndexed;
                        cntOpaque = hdr.cntOpaque;
                        cntTrans = hdr.cntTrans;
                        cntUnk = hdr.cntUnk;
                        if (ommStatus == 2u) {
                            triIndices.resize(primitiveCount);
                            ommRawData.resize(hdr.rawDataBytes);
                            ommTris.resize(hdr.triDescCount);
                            bool rdOk = ifs.read(reinterpret_cast<char*>(triIndices.data()), static_cast<std::streamsize>(triIndices.size() * sizeof(i32)))
                                     && (hdr.rawDataBytes == 0 || ifs.read(reinterpret_cast<char*>(ommRawData.data()), static_cast<std::streamsize>(hdr.rawDataBytes)))
                                     && (hdr.triDescCount == 0 || ifs.read(reinterpret_cast<char*>(ommTris.data()), static_cast<std::streamsize>(hdr.triDescCount * sizeof(VkMicromapTriangleEXT))));
                            cacheHit = rdOk;
                        } else {
                            cacheHit = true;
                        }
                    }
                }

                if (!cacheHit) {
                    const auto& microTable = getOmmMicroTriTable(subdiv);
                    OmmAlphaSAT sat;
                    sat.build(tex, alphaFactor, alphaCutoff);

                    triIndices.assign(primitiveCount, VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT);
                    std::vector<u8> perTriPacked(static_cast<std::size_t>(primitiveCount) * bytesPerTri, 0u);
                    std::vector<u8> triKind(primitiveCount, 0u); // 1=allOpaque, 2=allTrans, 3=allUnk, 4=indexed

                    const f32 texWf = static_cast<f32>(tex.width);
                    const f32 texHf = static_cast<f32>(tex.height);
                    const std::size_t vCount = meshData.vertices.size();

                    const u32 nThreads = (primitiveCount >= 2048u)
                        ? std::max(1u, std::min(16u, std::thread::hardware_concurrency()))
                        : 1u;
                    std::vector<u64> thOpaque(nThreads, 0), thTrans(nThreads, 0), thUnk(nThreads, 0);

                    auto bakeRange = [&](u32 tid, u32 tBegin, u32 tEnd) {
                        u64 cOp = 0, cTr = 0, cUn = 0;
                        for (u32 t = tBegin; t < tEnd; ++t) {
                            const u32 idx0 = meshData.indices[t * 3u + 0u];
                            const u32 idx1 = meshData.indices[t * 3u + 1u];
                            const u32 idx2 = meshData.indices[t * 3u + 2u];
                            if (idx0 >= vCount || idx1 >= vCount || idx2 >= vCount) {
                                triKind[t] = 3u;
                                cUn += microTable.size();
                                continue;
                            }
                            const VertexGPU& v0 = meshData.vertices[idx0];
                            const VertexGPU& v1 = meshData.vertices[idx1];
                            const VertexGPU& v2 = meshData.vertices[idx2];
                            bool varyingVertAlpha = useVertAlpha && (v0.color.a < 0.999f || v1.color.a < 0.999f || v2.color.a < 0.999f);
                            f32 minVA = varyingVertAlpha ? std::min({v0.color.a, v1.color.a, v2.color.a}) : 1.0f;
                            f32 maxVA = varyingVertAlpha ? std::max({v0.color.a, v1.color.a, v2.color.a}) : 1.0f;

                            u8* triBuf = perTriPacked.data() + static_cast<std::size_t>(t) * bytesPerTri;
                            bool tAllOpaque = true, tAllTrans = true, tAllUnk = true;

                            for (const auto& mt : microTable) {
                                f32 w0 = 1.0f - mt.u0 - mt.v0;
                                f32 w1 = 1.0f - mt.u1 - mt.v1;
                                f32 w2 = 1.0f - mt.u2 - mt.v2;
                                f32 cu0 = v0.u * w0 + v1.u * mt.u0 + v2.u * mt.v0;
                                f32 cv0 = v0.v * w0 + v1.v * mt.u0 + v2.v * mt.v0;
                                f32 cu1 = v0.u * w1 + v1.u * mt.u1 + v2.u * mt.v1;
                                f32 cv1 = v0.v * w1 + v1.v * mt.u1 + v2.v * mt.v1;
                                f32 cu2 = v0.u * w2 + v1.u * mt.u2 + v2.u * mt.v2;
                                f32 cv2 = v0.v * w2 + v1.v * mt.u2 + v2.v * mt.v2;

                                f32 tx0 = cu0 * texWf - 0.5f, ty0 = cv0 * texHf - 0.5f;
                                f32 tx1 = cu1 * texWf - 0.5f, ty1 = cv1 * texHf - 0.5f;
                                f32 tx2 = cu2 * texWf - 0.5f, ty2 = cv2 * texHf - 0.5f;

                                bool anyPass = true, anyFail = true;
                                const bool finiteUv = std::isfinite(tx0) && std::isfinite(ty0) &&
                                                      std::isfinite(tx1) && std::isfinite(ty1) &&
                                                      std::isfinite(tx2) && std::isfinite(ty2) &&
                                                      std::abs(tx0) < 1e7f && std::abs(ty0) < 1e7f &&
                                                      std::abs(tx1) < 1e7f && std::abs(ty1) < 1e7f &&
                                                      std::abs(tx2) < 1e7f && std::abs(ty2) < 1e7f;
                                if (finiteUv) {
                                    i32 minX = static_cast<i32>(std::floor(std::min({tx0, tx1, tx2}))) - 1;
                                    i32 maxX = static_cast<i32>(std::ceil(std::max({tx0, tx1, tx2}))) + 1;
                                    i32 minY = static_cast<i32>(std::floor(std::min({ty0, ty1, ty2}))) - 1;
                                    i32 maxY = static_cast<i32>(std::ceil(std::max({ty0, ty1, ty2}))) + 1;

                                    if (!varyingVertAlpha) {
                                        sat.queryWrapped(minX, maxX, minY, maxY, anyPass, anyFail);
                                    } else {
                                        if (maxVA <= 0.0f) { anyPass = false; anyFail = true; }
                                        else {
                                            sat.queryWrapped(minX, maxX, minY, maxY, anyPass, anyFail);
                                            if (minVA < 0.999f) anyFail = true;
                                        }
                                    }
                                }

                                // VK_EXT_opacity_micromap 4-state: 0=transparent, 1=opaque, 3=unknown-opaque
                                u32 state = 3u;
                                if (anyPass && !anyFail) {
                                    state = 1u;
                                    tAllTrans = false; tAllUnk = false;
                                    ++cOp;
                                } else if (!anyPass && anyFail) {
                                    state = 0u;
                                    tAllOpaque = false; tAllUnk = false;
                                    ++cTr;
                                } else {
                                    tAllOpaque = false; tAllTrans = false;
                                    ++cUn;
                                }

                                const u32 bitOff = mt.curveIdx * 2u;
                                triBuf[bitOff >> 3u] |= static_cast<u8>(state << (bitOff & 7u));
                            }

                            if (tAllOpaque)     triKind[t] = 1u;
                            else if (tAllTrans) triKind[t] = 2u;
                            else if (tAllUnk)   triKind[t] = 3u;
                            else                triKind[t] = 4u;
                        }
                        thOpaque[tid] = cOp;
                        thTrans[tid]  = cTr;
                        thUnk[tid]    = cUn;
                    };

                    if (nThreads == 1u) {
                        bakeRange(0, 0, primitiveCount);
                    } else {
                        std::vector<std::thread> workers;
                        workers.reserve(nThreads);
                        u32 chunk = (primitiveCount + nThreads - 1u) / nThreads;
                        for (u32 ti = 0; ti < nThreads; ++ti) {
                            u32 b = ti * chunk;
                            u32 e = std::min(primitiveCount, b + chunk);
                            if (b < e) workers.emplace_back(bakeRange, ti, b, e);
                        }
                        for (auto& w : workers) w.join();
                    }

                    for (u32 ti = 0; ti < nThreads; ++ti) {
                        cntOpaque += thOpaque[ti];
                        cntTrans  += thTrans[ti];
                        cntUnk    += thUnk[ti];
                    }

                    bool allTrisOpaque = true;
                    for (u32 t = 0; t < primitiveCount; ++t) {
                        if (triKind[t] != 1u) allTrisOpaque = false;
                        if (triKind[t] == 4u) ++numIndexed;
                    }

                    const u64 totalMicro = cntOpaque + cntTrans + cntUnk;
                    const f32 hwPct = (totalMicro > 0) ? (100.0f * static_cast<f32>(cntOpaque + cntTrans) / static_cast<f32>(totalMicro)) : 0.0f;
                    constexpr f32 kMinOmmHwResolvedPct = 35.0f;

                    if (allTrisOpaque) {
                        ommStatus = 1u;
                    } else if (cntOpaque + cntTrans > 0 && hwPct >= kMinOmmHwResolvedPct) {
                        ommStatus = 2u;
                        if (numIndexed > 0) {
                            ommRawData.reserve(static_cast<std::size_t>(numIndexed) * bytesPerTri);
                            ommTris.reserve(numIndexed);
                        }
                        u32 curIdx = 0;
                        for (u32 t = 0; t < primitiveCount; ++t) {
                            if (triKind[t] == 1u) {
                                triIndices[t] = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_OPAQUE_EXT;
                            } else if (triKind[t] == 2u) {
                                triIndices[t] = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_TRANSPARENT_EXT;
                            } else if (triKind[t] == 3u) {
                                triIndices[t] = VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT;
                            } else {
                                VkMicromapTriangleEXT mmTri{};
                                mmTri.dataOffset = static_cast<u32>(ommRawData.size());
                                mmTri.subdivisionLevel = static_cast<u16>(subdiv);
                                mmTri.format = VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT;
                                ommTris.push_back(mmTri);
                                const u8* src = perTriPacked.data() + static_cast<std::size_t>(t) * bytesPerTri;
                                ommRawData.insert(ommRawData.end(), src, src + bytesPerTri);
                                triIndices[t] = static_cast<i32>(curIdx++);
                            }
                        }
                    }

                    // Save baked OMM result to disk cache so future runs skip CPU microtriangle baking
                    OmmCacheHeader hdr{};
                    std::memcpy(hdr.magic, "AETHOMM1", 8);
                    hdr.keyHash = ommKey;
                    hdr.primitiveCount = primitiveCount;
                    hdr.subdiv = subdiv;
                    hdr.numIndexed = numIndexed;
                    hdr.rawDataBytes = static_cast<u32>(ommRawData.size());
                    hdr.triDescCount = static_cast<u32>(ommTris.size());
                    hdr.status = ommStatus;
                    hdr.cntOpaque = cntOpaque;
                    hdr.cntTrans = cntTrans;
                    hdr.cntUnk = cntUnk;
                    std::error_code ec;
                    std::filesystem::path tmpP = ommCacheFile;
                    tmpP += ".tmp";
                    std::ofstream ofs(tmpP, std::ios::binary | std::ios::trunc);
                    if (ofs) {
                        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                        if (ommStatus == 2u) {
                            ofs.write(reinterpret_cast<const char*>(triIndices.data()), static_cast<std::streamsize>(triIndices.size() * sizeof(i32)));
                            if (!ommRawData.empty()) ofs.write(reinterpret_cast<const char*>(ommRawData.data()), static_cast<std::streamsize>(ommRawData.size()));
                            if (!ommTris.empty()) ofs.write(reinterpret_cast<const char*>(ommTris.data()), static_cast<std::streamsize>(ommTris.size() * sizeof(VkMicromapTriangleEXT)));
                        }
                        ofs.close();
                        if (ofs) std::filesystem::rename(tmpP, ommCacheFile, ec);
                    }
                }

                const u64 totalMicro = cntOpaque + cntTrans + cntUnk;
                const f32 hwPct = (totalMicro > 0) ? (100.0f * static_cast<f32>(cntOpaque + cntTrans) / static_cast<f32>(totalMicro)) : 0.0f;
                constexpr f32 kMinOmmHwResolvedPct = 35.0f;

                if (ommStatus == 1u) {
                    promotedFullyOpaque = true;
                } else if (ommStatus == 2u) {

                    if (numIndexed > 0) {
                        work.ommUsage.count = numIndexed;
                        work.ommUsage.subdivisionLevel = subdiv;
                        work.ommUsage.format = VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT;

                        work.mmBuild.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
                        work.mmBuild.flags = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT;
                        work.mmBuild.mode = VK_BUILD_MICROMAP_MODE_BUILD_EXT;
                        work.mmBuild.usageCountsCount = 1;
                        work.mmBuild.pUsageCounts = &work.ommUsage;

                        VkMicromapBuildSizesInfoEXT mmSizes{VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT};
                        vkGetMicromapBuildSizesEXT(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &work.mmBuild, &mmSizes);

                        // VUID-vkCmdBuildMicromapsEXT-pInfos-07515: OMM storage, data, triangleArray & scratch MUST be 256-byte aligned!
                        gpuMesh.ommBuffer = createBuffer(ctx, mmSizes.micromapSize,
                            VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, 256u);

                        VkMicromapCreateInfoEXT mmCi{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
                        mmCi.buffer = gpuMesh.ommBuffer.buffer;
                        mmCi.offset = 0;
                        mmCi.size = mmSizes.micromapSize;
                        mmCi.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
                        AETHER_CHECK_VK(vkCreateMicromapEXT(ctx.device(), &mmCi, nullptr, &gpuMesh.omm));

                        work.ommDataBuf = createBuffer(ctx, ommRawData.size(),
                            VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, 256u);
                        enqueueStagedCopy(ctx, work.copies, accumStagingBytes, work.ommDataBuf, ommRawData.data(), ommRawData.size());

                        work.ommTriDescBuf = createBuffer(ctx, ommTris.size() * sizeof(VkMicromapTriangleEXT),
                            VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, 256u);
                        enqueueStagedCopy(ctx, work.copies, accumStagingBytes, work.ommTriDescBuf, ommTris.data(), ommTris.size() * sizeof(VkMicromapTriangleEXT));

                        work.ommScratch = createBuffer(ctx, std::max<VkDeviceSize>(256, mmSizes.buildScratchSize),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false,
                            std::max(256u, ctx.minScratchAlignment()));

                        work.mmBuild.dstMicromap = gpuMesh.omm;
                        work.mmBuild.data.deviceAddress = work.ommDataBuf.address;
                        work.mmBuild.scratchData.deviceAddress = work.ommScratch.address;
                        work.mmBuild.triangleArray.deviceAddress = work.ommTriDescBuf.address;
                        work.mmBuild.triangleArrayStride = sizeof(VkMicromapTriangleEXT);
                        work.hasOmmBuild = true;
                    }

                    work.ommIndexBuf = createBuffer(ctx, triIndices.size() * sizeof(i32),
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, 16u);
                    enqueueStagedCopy(ctx, work.copies, accumStagingBytes, work.ommIndexBuf, triIndices.data(), triIndices.size() * sizeof(i32));

                    work.triOmm.indexType = VK_INDEX_TYPE_UINT32;
                    work.triOmm.indexBuffer.deviceAddress = work.ommIndexBuf.address;
                    work.triOmm.indexStride = sizeof(i32);
                    work.triOmm.baseTriangle = 0;
                    work.triOmm.usageCountsCount = (numIndexed > 0) ? 1u : 0u;
                    work.triOmm.pUsageCounts = (numIndexed > 0) ? &work.ommUsage : nullptr;
                    work.triOmm.micromap = gpuMesh.omm;
                    work.attachOmm = true;
                    work.ommFromCache = cacheHit;

                    if (!cacheHit) {
                        AETHER_INFO("OMM", "Built L=%u 4-state OMM for '%s' (%u tris, %u indexed): %.1f%% HW-resolved (%.1f%% opaque, %.1f%% trans, %.1f%% unk)",
                            subdiv, meshData.name.c_str(), primitiveCount, numIndexed, hwPct,
                            100.0f * static_cast<f32>(cntOpaque) / std::max<u64>(1, totalMicro),
                            100.0f * static_cast<f32>(cntTrans)  / std::max<u64>(1, totalMicro),
                            100.0f * static_cast<f32>(cntUnk)    / std::max<u64>(1, totalMicro));
                    }
                } else if (totalMicro > 0 && !cacheHit) {
                    AETHER_INFO("OMM", "Skipped OMM for '%s' (%u tris): %.1f%% HW-resolved (< %.0f%% threshold; keeping any-hit alpha test)",
                        meshData.name.c_str(), primitiveCount, hwPct, kMinOmmHwResolvedPct);
                }
            }
        }
    }

    VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    triData.pNext = work.attachOmm ? &work.triOmm : nullptr;
    triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triData.vertexData.deviceAddress = gpuMesh.vertexBuffer.address;
    triData.vertexStride = gpuMesh.packedVertices ? sizeof(PackedVertexGPU) : sizeof(VertexGPU);
    triData.maxVertex = gpuMesh.vertexCount > 0 ? gpuMesh.vertexCount - 1 : 0;
    triData.indexType = VK_INDEX_TYPE_UINT32;
    triData.indexData.deviceAddress = gpuMesh.indexBuffer.address;

    work.geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    work.geom.flags = (meshData.alphaTested && !promotedFullyOpaque) ? 0u : VK_GEOMETRY_OPAQUE_BIT_KHR;
    work.geom.geometry.triangles = triData;

    VkBuildAccelerationStructureFlagsKHR buildFlags = meshData.dynamic
        ? (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
        : (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);

    work.buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    work.buildInfo.flags = buildFlags;
    work.buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    work.buildInfo.geometryCount = 1;
    work.buildInfo.pGeometries = &work.geom;

    VkAccelerationStructureBuildSizesInfoKHR sizeInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR};
    vkGetAccelerationStructureBuildSizesKHR(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                                            &work.buildInfo, &primitiveCount, &sizeInfo);

    gpuMesh.blasBuffer = createBuffer(ctx, sizeInfo.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    VkAccelerationStructureCreateInfoKHR asci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
    asci.buffer = gpuMesh.blasBuffer.buffer;
    asci.size = sizeInfo.accelerationStructureSize;
    asci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    AETHER_CHECK_VK(vkCreateAccelerationStructureKHR(ctx.device(), &asci, nullptr, &gpuMesh.blas));

    VkDeviceSize scratchSz = std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize);
    work.blasScratch = createBuffer(ctx, scratchSz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, ctx.minScratchAlignment());

    work.buildInfo.dstAccelerationStructure = gpuMesh.blas;
    work.buildInfo.scratchData.deviceAddress = work.blasScratch.address;
    work.range.primitiveCount = primitiveCount;
    work.origBlasSize = sizeInfo.accelerationStructureSize;
    work.wantCompact = (!meshData.dynamic && sizeInfo.accelerationStructureSize >= 8192);
}

void flushMeshBatch(const VkContext& ctx, std::deque<PendingBlasWork>& batch, std::vector<GpuMeshBLAS>* fallbackMeshes = nullptr) {
    if (batch.empty()) return;

    auto targetOf = [&](const PendingBlasWork& w) -> GpuMeshBLAS& {
        return w.target ? *w.target : (*fallbackMeshes)[w.meshIdx];
    };

    u32 compactCount = 0;
    bool anyOmmBuild = false;
    bool anyCopy = false;
    for (auto& w : batch) {
        if (!w.copies.empty()) anyCopy = true;
        if (w.hasOmmBuild) anyOmmBuild = true;
        if (w.wantCompact) w.compactQueryIdx = compactCount++;
    }

    VkQueryPool qpool = VK_NULL_HANDLE;
    if (compactCount > 0) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qpci.queryCount = compactCount;
        AETHER_CHECK_VK(vkCreateQueryPool(ctx.device(), &qpci, nullptr, &qpool));
    }

    std::vector<VkAccelerationStructureBuildGeometryInfoKHR> buildInfos;
    std::vector<const VkAccelerationStructureBuildRangeInfoKHR*> buildRangePtrs;
    buildInfos.reserve(batch.size());
    buildRangePtrs.reserve(batch.size());
    for (auto& w : batch) {
        buildInfos.push_back(w.buildInfo);
        buildRangePtrs.push_back(&w.range);
    }
    std::vector<VkAccelerationStructureKHR> compactAsList;
    if (compactCount > 0) {
        compactAsList.reserve(compactCount);
        for (const auto& w : batch) {
            if (w.wantCompact) compactAsList.push_back(targetOf(w).blas);
        }
    }

    // Submit 1: staged VB/IB/OMM copies -> barrier -> OMM builds -> barrier -> BLAS builds -> compaction queries
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        if (anyCopy) {
            for (const auto& w : batch) {
                for (const auto& cp : w.copies) {
                    VkBufferCopy region{0, 0, cp.size};
                    vkCmdCopyBuffer(cmd, cp.staging.buffer, cp.dst, 1, &region);
                }
            }
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
            mb.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR
                            | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                            | (anyOmmBuild ? VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT : 0ull);
            mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR
                             | (anyOmmBuild ? VK_ACCESS_2_MICROMAP_READ_BIT_EXT : 0ull);
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        if (anyOmmBuild) {
            for (const auto& w : batch) {
                if (w.hasOmmBuild) {
                    vkCmdBuildMicromapsEXT(cmd, 1, &w.mmBuild);
                }
            }
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_MICROMAP_BUILD_BIT_EXT;
            mb.srcAccessMask = VK_ACCESS_2_MICROMAP_WRITE_BIT_EXT;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_2_MICROMAP_READ_BIT_EXT | VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);
        }

        if (qpool != VK_NULL_HANDLE) {
            vkCmdResetQueryPool(cmd, qpool, 0, compactCount);
        }

        if (!buildInfos.empty()) {
            vkCmdBuildAccelerationStructuresKHR(cmd, static_cast<u32>(buildInfos.size()), buildInfos.data(), buildRangePtrs.data());
        }

        if (qpool != VK_NULL_HANDLE && !compactAsList.empty()) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);

            vkCmdWriteAccelerationStructuresPropertiesKHR(
                cmd, static_cast<u32>(compactAsList.size()), compactAsList.data(),
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qpool, 0u);
        }
    });

    // Release staging + temporary OMM build inputs + static BLAS scratch immediately
    for (auto& w : batch) {
        for (auto& cp : w.copies) destroyBuffer(ctx, cp.staging);
        destroyBuffer(ctx, w.ommDataBuf);
        destroyBuffer(ctx, w.ommTriDescBuf);
        destroyBuffer(ctx, w.ommScratch);
        destroyBuffer(ctx, w.ommIndexBuf);
        if (w.dynamic) {
            targetOf(w).scratchBuffer = w.blasScratch;
        } else {
            destroyBuffer(ctx, w.blasScratch);
        }
    }

    // Submit 2 (optional): compact all eligible static BLASes in this batch in a single submit
    if (qpool != VK_NULL_HANDLE) {
        std::vector<VkDeviceSize> compSizes(compactCount, 0);
        if (vkGetQueryPoolResults(ctx.device(), qpool, 0, compactCount,
                                  compSizes.size() * sizeof(VkDeviceSize), compSizes.data(), sizeof(VkDeviceSize),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            struct CompactEntry {
                GpuMeshBLAS* target;
                GpuBuffer compBuf;
                VkAccelerationStructureKHR compBlas;
            };
            std::vector<CompactEntry> toCompact;
            toCompact.reserve(compactCount);
            for (const auto& w : batch) {
                if (!w.wantCompact) continue;
                VkDeviceSize csz = compSizes[w.compactQueryIdx];
                if (csz > 0 && csz < w.origBlasSize) {
                    GpuBuffer compBuf = createBuffer(ctx, csz,
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
                    VkAccelerationStructureCreateInfoKHR cci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
                    cci.buffer = compBuf.buffer;
                    cci.size = csz;
                    cci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
                    VkAccelerationStructureKHR compBlas = VK_NULL_HANDLE;
                    AETHER_CHECK_VK(vkCreateAccelerationStructureKHR(ctx.device(), &cci, nullptr, &compBlas));
                    toCompact.push_back({&targetOf(w), compBuf, compBlas});
                }
            }
            if (!toCompact.empty()) {
                ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                    for (const auto& ce : toCompact) {
                        VkCopyAccelerationStructureInfoKHR copyInfo{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
                        copyInfo.src = ce.target->blas;
                        copyInfo.dst = ce.compBlas;
                        copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                        vkCmdCopyAccelerationStructureKHR(cmd, &copyInfo);
                    }
                });
                for (auto& ce : toCompact) {
                    vkDestroyAccelerationStructureKHR(ctx.device(), ce.target->blas, nullptr);
                    destroyBuffer(ctx, ce.target->blasBuffer);
                    ce.target->blas = ce.compBlas;
                    ce.target->blasBuffer = ce.compBuf;
                }
            }
        }
        vkDestroyQueryPool(ctx.device(), qpool, nullptr);
    }

    for (const auto& w : batch) {
        auto& dst = targetOf(w);
        VkAccelerationStructureDeviceAddressInfoKHR addrInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        addrInfo.accelerationStructure = dst.blas;
        dst.blasAddress = vkGetAccelerationStructureDeviceAddressKHR(ctx.device(), &addrInfo);
    }

    batch.clear();
}

} // namespace

void VkAccelManager::buildSingleBLAS(const VkContext& ctx, const Scene& scene, const MeshData& meshData, i32 singleMatId, GpuMeshBLAS& gpuMesh) {
    std::vector<GpuMeshBLAS> tmp(1);
    std::deque<PendingBlasWork> batch;
    batch.emplace_back();
    batch.back().target = &tmp[0];
    batch.back().meshIdx = 0;
    VkDeviceSize stgBytes = 0;
    prepareMeshWork(ctx, scene, meshData, singleMatId, tmp[0], batch.back(), stgBytes);
    flushMeshBatch(ctx, batch, &tmp);
    gpuMesh = tmp[0];
}

void VkAccelManager::syncSceneMeshes(const VkContext& ctx, Scene& scene) {
    if (m_syncedClearVersion == scene.clearVersion() && m_syncedTopologyVersion == scene.topologyVersion()) return;

    auto& sceneMeshes = scene.meshes();
    const bool incrementalAppend = (m_syncedClearVersion == scene.clearVersion())
                                && (m_meshes.size() <= sceneMeshes.size())
                                && !m_meshes.empty();

    std::size_t startIdx = 0;
    if (incrementalAppend) {
        vkDeviceWaitIdle(ctx.device());
        startIdx = m_meshes.size();
    } else {
        // Wait idle before rebuilding all static/topology BLASes
        vkDeviceWaitIdle(ctx.device());
        for(auto& m:m_meshes) releaseMesh(ctx,m);
        m_meshes.clear();
        m_pages.clear();m_remoteBytes=0;m_pageCursor=0;
    }

    std::vector<Entity> owner(sceneMeshes.size(),INVALID_ENTITY);
    std::vector<u8> shared(sceneMeshes.size(),0);
    std::vector<i32> meshSingleMat(sceneMeshes.size(), -1);
    std::vector<u8> keepFullCpuVerts(sceneMeshes.size(), 0u);
    const auto mrView = scene.registry().view<MeshRenderer>();
    const auto* clothComp = scene.registry().components<ClothBody>();
    const auto* skinComp  = scene.registry().components<SkinnedMesh>();
    for (Entity e : mrView) {
        const auto& mr = scene.registry().get<MeshRenderer>(e);
        if (mr.meshId < sceneMeshes.size()) {
            if(owner[mr.meshId]!=INVALID_ENTITY) shared[mr.meshId]=1;
            owner[mr.meshId]=e;
            i32 mid = static_cast<i32>(mr.materialId);
            if (meshSingleMat[mr.meshId] == -1) meshSingleMat[mr.meshId] = mid;
            else if (meshSingleMat[mr.meshId] != mid) meshSingleMat[mr.meshId] = -2;
            if (mr.materialId < scene.materials().size()) {
                const auto& mg = scene.materials()[mr.materialId].gpu;
                if (mg.emissive.w > 1e-4f || mg.emissiveTex >= 0) keepFullCpuVerts[mr.meshId] = 1u;
                // Cutting a textured pane or prop needs the original UVs and
                // vertex colours even after the static BLAS has been uploaded.
                const auto& cut=sceneMeshes[mr.meshId];
                if(scene.worldProfile().hasStreetClusters && cut.indices.size()<=32768*3 &&
                   !cut.dynamic && !cut.name.starts_with("G | Formation"))
                    keepFullCpuVerts[mr.meshId]=1u;
            }
            if ((clothComp && clothComp->has(e)) || (skinComp && skinComp->has(e))) {
                keepFullCpuVerts[mr.meshId] = 1u;
            }
        }
    }

    const bool enableGpuDeform = !referenceFrameWork && !engineConfig().gpu.cpuDeform &&
        (scene.worldProfile().isOpenWorld || !scene.skeletons().empty());
    const bool street = scene.worldProfile().hasStreetClusters &&
        scene.isCoastalStudy() && !referenceFrameWork && !engineConfig().gpu.cpuDeform;
    if (enableGpuDeform && !m_deformTried) {
        m_deformTried = true;
        deformation::create(ctx, m_deformLayout, m_deformPipeline, m_deformPipelineCache);
    }
    const bool validate = street_perf::enabled && engineConfig().gpu.verifyDeform;
    m_meshes.resize(sceneMeshes.size());
    m_meshMaxDist.resize(sceneMeshes.size(), 0.f);
    for (std::size_t mi = startIdx; mi < sceneMeshes.size(); ++mi) {
        const std::string_view mnm(sceneMeshes[mi].name);
        if (mnm.starts_with("Micro/")) m_meshMaxDist[mi] = 38.f;
        else if (mnm.starts_with("MicroMid/")) m_meshMaxDist[mi] = 90.f;
        else if (mnm.starts_with("MicroFar/")) m_meshMaxDist[mi] = 260.f;
        else m_meshMaxDist[mi] = 0.f;
    }

    constexpr std::size_t kMaxBatchMeshes = 512u;
    constexpr VkDeviceSize kMaxBatchStagingBytes = 192ull * 1024ull * 1024ull;
    std::deque<PendingBlasWork> batch;
    std::vector<std::size_t> pendingCompact;
    VkDeviceSize batchStagingBytes = 0;
    u32 cachedOmmCount = 0;
    size_t tiledMeshes=0, extraPieces=0;
    u64 compactedCpuBytes = 0;
    u64 packedVbSavedBytes = 0;
    const bool allowCpuCompact = !engineConfig().gpu.disableCpuVertCompact;

    auto compactFlushed = [&]() {
        if (!allowCpuCompact) { pendingCompact.clear(); return; }
        for (std::size_t mi : pendingCompact) {
            if (mi < sceneMeshes.size() && !sceneMeshes[mi].dynamic && !keepFullCpuVerts[mi] && sceneMeshes[mi].vertices.size() >= 256u) {
                compactedCpuBytes += sceneMeshes[mi].compactCpuVertices();
            }
        }
        pendingCompact.clear();
    };

    for (std::size_t i = startIdx; i < sceneMeshes.size(); ++i) {
        auto& d=sceneMeshes[i].deform;
        d.ready = enableGpuDeform && m_deformPipeline && sceneMeshes[i].dynamic;
        d.validate=d.ready && validate;
        std::vector<MeshData> pieces;
        if (street && meshSingleMat[i]>=0 && static_cast<size_t>(meshSingleMat[i])<scene.materials().size() &&
            scene.materials()[meshSingleMat[i]].gpu.transmission==0.f &&
            aether::mesh_clusters::splitWideStaticMesh(sceneMeshes[i],pieces)) {
            if(!shared[i] && owner[i]!=INVALID_ENTITY && !aether::envCStr("IV_FIXED_GEOMETRY") &&
               (aether::envCStr("IV_STREAM_GEOMETRY") || aether::envCStr("IV_EAGER_GEOMETRY"))){
                auto& reg=scene.registry();
                const auto e=owner[i];
                const auto world=reg.has<Transform>(e)?reg.get<Transform>(e).matrix():glm::mat4(1);
                for(u32 k=0;k<pieces.size();++k){
                    const auto& piece=pieces[k];
                    const auto center=glm::vec3(world*glm::vec4(.5f*(piece.aabbMin+piece.aabbMax),1));
                    auto ext=.5f*(piece.aabbMax-piece.aabbMin);
                    const auto radius=glm::length(glm::abs(glm::vec3(world[0]))*ext.x+
                        glm::abs(glm::vec3(world[1]))*ext.y+glm::abs(glm::vec3(world[2]))*ext.z);
                    if(radius<48.f && piece.vertices.size()>=1024)
                        m_pages.push_back({u32(i),k,center,radius});
                }
            }
            auto& extra=m_meshes[i].parts;
            extra.resize(pieces.size()-1);
            ++tiledMeshes;
            extraPieces+=extra.size();
            for(size_t p=0;p<extra.size();++p) {
                auto& entry=batch.emplace_back();
                entry.target=&extra[p];
                entry.meshIdx=p;
                prepareMeshWork(ctx,scene,pieces[p+1],meshSingleMat[i],extra[p],entry,batchStagingBytes);
                if (extra[p].packedVertices) packedVbSavedBytes += static_cast<u64>(extra[p].vertexCount) * (sizeof(VertexGPU) - sizeof(PackedVertexGPU));
                if (batch.size() >= kMaxBatchMeshes || batchStagingBytes >= kMaxBatchStagingBytes) {
                    flushMeshBatch(ctx, batch, &m_meshes);
                    compactFlushed();
                    batchStagingBytes = 0;
                }
            }
        }
        // Baked district cells are already partitioned. Shared templates stay local.
        if(street && pieces.empty() && !sceneMeshes[i].dynamic && !shared[i] && owner[i]!=INVALID_ENTITY &&
           !aether::envCStr("IV_FIXED_GEOMETRY") && (sceneMeshes[i].name.starts_with("IVC/") ||
              sceneMeshes[i].name.find(".IVC.")!=std::string::npos)){
            const auto& mesh=sceneMeshes[i];
            auto& reg=scene.registry();
            const auto world=reg.get<Transform>(owner[i]).matrix();
            const auto center=glm::vec3(world*glm::vec4(.5f*(mesh.aabbMin+mesh.aabbMax),1));
            float radius=.5f*glm::length(mesh.aabbMax-mesh.aabbMin)*glm::length(glm::vec3(world[0]));
            if(radius<48.f)m_pages.push_back({u32(i),0,center,radius,false,true});
        }
        auto& mainWork = batch.emplace_back();
        mainWork.target = &m_meshes[i];
        mainWork.meshIdx = i;
        prepareMeshWork(ctx, scene, pieces.empty()?sceneMeshes[i]:pieces.front(),
                        meshSingleMat[i], m_meshes[i], mainWork, batchStagingBytes);
        if (m_meshes[i].packedVertices) packedVbSavedBytes += static_cast<u64>(m_meshes[i].vertexCount) * (sizeof(VertexGPU) - sizeof(PackedVertexGPU));
        pendingCompact.push_back(i);
        if (mainWork.attachOmm && mainWork.ommFromCache) {
            ++cachedOmmCount;
        }
        sceneMeshes[i].gpuDirty = d.ready && d.pending;
        if (batch.size() >= kMaxBatchMeshes || batchStagingBytes >= kMaxBatchStagingBytes) {
            flushMeshBatch(ctx, batch, &m_meshes);
            compactFlushed();
            batchStagingBytes = 0;
        }
    }
    if (!batch.empty()) {
        flushMeshBatch(ctx, batch, &m_meshes);
        compactFlushed();
    }
    if (packedVbSavedBytes > 0 || compactedCpuBytes > 0) {
        AETHER_INFO("Accel", "Static mesh compaction: packed 32B VB saved %.1f MB VRAM, CPU vertex->position saved %.1f MB RAM",
            static_cast<f64>(packedVbSavedBytes) / (1024.0 * 1024.0),
            static_cast<f64>(compactedCpuBytes) / (1024.0 * 1024.0));
    }
    if(tiledMeshes) AETHER_INFO("Residency","%zu street pages eligible",m_pages.size());
    if(tiledMeshes) AETHER_INFO("Accel","Spatially grouped %zu source meshes into %zu ray tracing pieces",tiledMeshes,tiledMeshes+extraPieces);
    if (cachedOmmCount > 0) {
        AETHER_INFO("OMM", "Attached %u cached 4-state Ada OMMs", cachedOmmCount);
    }

    m_syncedClearVersion = scene.clearVersion();
    m_syncedTopologyVersion = scene.topologyVersion();
    m_tlasBuiltCount = 0;
    m_tlasRefitsSinceBuild = 0;
    m_tlasAllowsUpdate = false;
    m_tlasHasDynamic = true;
    m_lastMeshRendererCount = 0;
    m_lastTlasHash = 0;
    m_lastTlasTopoHash = 0;
    m_tlasSlotSynced = {false, false};
    m_cachedTlasSizeCount = ~0u;
    m_dynamicMeshIndices.clear();
    size_t physicalBlasCount = 0;
    for (std::size_t mi = 0; mi < m_meshes.size(); ++mi) {
        auto& gm = m_meshes[mi];
        if (gm.dynamic) {
            m_dynamicMeshIndices.push_back(static_cast<u32>(mi));
            const std::string_view mnm(sceneMeshes[mi].name);
            if (mnm.find("Pacific") != std::string_view::npos || mnm.find("Channel") != std::string_view::npos || sceneMeshes[mi].deform.kind == 4)
                gm.blasCategory = 1;
            else if (mnm.find("resident") != std::string_view::npos || mnm.find("Resident") != std::string_view::npos)
                gm.blasCategory = 2;
            else if (mnm.find("crown") != std::string_view::npos || hasRole(sceneMeshes[mi].roleFlags, MeshRoleFlags::Foliage) || sceneMeshes[mi].deform.kind == 1)
                gm.blasCategory = 3;
            else if (mnm.starts_with("Chassis_") || mnm.starts_with("Door_"))
                gm.blasCategory = 4;
            else if (mnm.find("vitruvian") != std::string_view::npos || mnm.find("Body") != std::string_view::npos ||
                     mnm.find("Shirt") != std::string_view::npos || mnm.find("Pants") != std::string_view::npos ||
                     mnm.find("Hair") != std::string_view::npos || mnm.find("hs_") != std::string_view::npos)
                gm.blasCategory = 5;
            else
                gm.blasCategory = 0;
        }
        if (gm.blas != VK_NULL_HANDLE) ++physicalBlasCount;
        for (const auto& pt : gm.parts) {
            if (pt.blas != VK_NULL_HANDLE) ++physicalBlasCount;
        }
    }
    AETHER_INFO("Accel", "Built %zu BLASes (%s, total=%zu, physicalBLAS=%zu)",
        sceneMeshes.size() - startIdx, incrementalAppend ? "incremental" : "full", m_meshes.size(), physicalBlasCount);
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
        AETHER_INFO("VRAM", "Post-sync device-local heap: usage=%.1f MiB / budget=%.1f MiB (remote=%.1f MiB)",
            static_cast<f64>(devUsage) / (1024.0 * 1024.0),
            static_cast<f64>(devBudget) / (1024.0 * 1024.0),
            static_cast<f64>(m_remoteBytes) / (1024.0 * 1024.0));
    }
}

} // namespace aether
