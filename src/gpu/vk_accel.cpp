#include "gpu/vk_accel.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>

namespace aether {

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

void VkAccelManager::shutdown(const VkContext& ctx) {
    if (m_tlasRebuildTotal + m_tlasRefitTotal + m_tlasSkipTotal > 0 || m_blasRefitTotal > 0) {
        AETHER_INFO("Accel", "TLAS summary: builds=%llu, in-place refits=%llu, static skips=%llu | BLAS in-place refits=%llu",
            static_cast<unsigned long long>(m_tlasRebuildTotal),
            static_cast<unsigned long long>(m_tlasRefitTotal),
            static_cast<unsigned long long>(m_tlasSkipTotal),
            static_cast<unsigned long long>(m_blasRefitTotal));
    }
    if (m_tlas) {
        vkDestroyAccelerationStructureKHR(ctx.device(), m_tlas, nullptr);
        m_tlas = VK_NULL_HANDLE;
    }
    destroyBuffer(ctx, m_instanceBuffer);
    destroyBuffer(ctx, m_tlasBuffer);
    destroyBuffer(ctx, m_tlasScratch);
    m_tlasCapacity = 0;
    m_tlasBuiltCount = 0;
    m_tlasRefitsSinceBuild = 0;
    m_tlasAllowsUpdate = false;
    m_tlasHasDynamic = true;
    m_lastMeshRendererCount = 0;
    m_lastTlasHash = 0;
    m_lastTlasTopoHash = 0;

    for (auto& m : m_meshes) {
        if (m.blas) vkDestroyAccelerationStructureKHR(ctx.device(), m.blas, nullptr);
        if (m.omm && vkDestroyMicromapEXT) vkDestroyMicromapEXT(ctx.device(), m.omm, nullptr);
        destroyBuffer(ctx, m.vertexBuffer);
        destroyBuffer(ctx, m.prevVertexBuffer);
        destroyBuffer(ctx, m.indexBuffer);
        destroyBuffer(ctx, m.blasBuffer);
        destroyBuffer(ctx, m.scratchBuffer);
        destroyBuffer(ctx, m.ommBuffer);
    }
    m_meshes.clear();
    m_syncedClearVersion = 0;
    m_syncedTopologyVersion = 0;
}

namespace {

struct PendingCopyOp {
    GpuBuffer staging{};
    VkBuffer dst = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
};

struct PendingBlasWork {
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
    gpuMesh.indexCount = static_cast<u32>(meshData.indices.size());
    gpuMesh.dynamic = meshData.dynamic;
    work.dynamic = meshData.dynamic;

    VkDeviceSize vbSize = gpuMesh.vertexCount * sizeof(VertexGPU);
    VkDeviceSize ibSize = gpuMesh.indexCount * sizeof(u32);

    VkBufferUsageFlags rtInputUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
                                    | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR
                                    | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    gpuMesh.vertexBuffer = createBuffer(ctx, vbSize, rtInputUsage,
        meshData.dynamic ? VMA_MEMORY_USAGE_AUTO : VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, meshData.dynamic);
    if (meshData.dynamic) {
        gpuMesh.prevVertexBuffer = createBuffer(ctx, vbSize, rtInputUsage, VMA_MEMORY_USAGE_AUTO, true);
    }
    gpuMesh.indexBuffer = createBuffer(ctx, ibSize, rtInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);

    if (meshData.dynamic) {
        if (vbSize > 0) {
            std::memcpy(gpuMesh.vertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
            vmaFlushAllocation(ctx.allocator(), gpuMesh.vertexBuffer.allocation, 0, vbSize);
            std::memcpy(gpuMesh.prevVertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
            vmaFlushAllocation(ctx.allocator(), gpuMesh.prevVertexBuffer.allocation, 0, vbSize);
        }
        gpuMesh.currVbIdx = 0;
        gpuMesh.hasPrevVb = true;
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
    triData.vertexStride = sizeof(VertexGPU);
    triData.maxVertex = gpuMesh.vertexCount > 0 ? gpuMesh.vertexCount - 1 : 0;
    triData.indexType = VK_INDEX_TYPE_UINT32;
    triData.indexData.deviceAddress = gpuMesh.indexBuffer.address;

    work.geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    work.geom.flags = (meshData.alphaTested && !promotedFullyOpaque) ? 0u : VK_GEOMETRY_OPAQUE_BIT_KHR;
    work.geom.geometry.triangles = triData;

    VkBuildAccelerationStructureFlagsKHR buildFlags = meshData.dynamic
        ? (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)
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
    work.wantCompact = (!meshData.dynamic && sizeInfo.accelerationStructureSize >= 65536);
}

void flushMeshBatch(const VkContext& ctx, std::deque<PendingBlasWork>& batch, std::vector<GpuMeshBLAS>& meshes) {
    if (batch.empty()) return;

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

        for (const auto& w : batch) {
            const VkAccelerationStructureBuildRangeInfoKHR* pRange = &w.range;
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &w.buildInfo, &pRange);
        }

        if (qpool != VK_NULL_HANDLE) {
            VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
            mb.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
            mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
            dep.memoryBarrierCount = 1;
            dep.pMemoryBarriers = &mb;
            vkCmdPipelineBarrier2(cmd, &dep);

            for (const auto& w : batch) {
                if (w.wantCompact) {
                    vkCmdWriteAccelerationStructuresPropertiesKHR(
                        cmd, 1, &meshes[w.meshIdx].blas,
                        VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qpool, w.compactQueryIdx);
                }
            }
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
            meshes[w.meshIdx].scratchBuffer = w.blasScratch;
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
                std::size_t meshIdx;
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
                    toCompact.push_back({w.meshIdx, compBuf, compBlas});
                }
            }
            if (!toCompact.empty()) {
                ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                    for (const auto& ce : toCompact) {
                        VkCopyAccelerationStructureInfoKHR copyInfo{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
                        copyInfo.src = meshes[ce.meshIdx].blas;
                        copyInfo.dst = ce.compBlas;
                        copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                        vkCmdCopyAccelerationStructureKHR(cmd, &copyInfo);
                    }
                });
                for (auto& ce : toCompact) {
                    vkDestroyAccelerationStructureKHR(ctx.device(), meshes[ce.meshIdx].blas, nullptr);
                    destroyBuffer(ctx, meshes[ce.meshIdx].blasBuffer);
                    meshes[ce.meshIdx].blas = ce.compBlas;
                    meshes[ce.meshIdx].blasBuffer = ce.compBuf;
                }
            }
        }
        vkDestroyQueryPool(ctx.device(), qpool, nullptr);
    }

    for (const auto& w : batch) {
        VkAccelerationStructureDeviceAddressInfoKHR addrInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR};
        addrInfo.accelerationStructure = meshes[w.meshIdx].blas;
        meshes[w.meshIdx].blasAddress = vkGetAccelerationStructureDeviceAddressKHR(ctx.device(), &addrInfo);
    }

    batch.clear();
}

} // namespace

void VkAccelManager::buildSingleBLAS(const VkContext& ctx, const Scene& scene, const MeshData& meshData, i32 singleMatId, GpuMeshBLAS& gpuMesh) {
    std::vector<GpuMeshBLAS> tmp(1);
    std::deque<PendingBlasWork> batch;
    batch.emplace_back();
    batch.back().meshIdx = 0;
    VkDeviceSize stgBytes = 0;
    prepareMeshWork(ctx, scene, meshData, singleMatId, tmp[0], batch.back(), stgBytes);
    flushMeshBatch(ctx, batch, tmp);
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
        startIdx = m_meshes.size();
    } else {
        // Wait idle before rebuilding all static/topology BLASes
        vkDeviceWaitIdle(ctx.device());
        for (auto& m : m_meshes) {
            if (m.blas) vkDestroyAccelerationStructureKHR(ctx.device(), m.blas, nullptr);
            if (m.omm && vkDestroyMicromapEXT) vkDestroyMicromapEXT(ctx.device(), m.omm, nullptr);
            destroyBuffer(ctx, m.vertexBuffer);
            destroyBuffer(ctx, m.prevVertexBuffer);
            destroyBuffer(ctx, m.indexBuffer);
            destroyBuffer(ctx, m.blasBuffer);
            destroyBuffer(ctx, m.scratchBuffer);
            destroyBuffer(ctx, m.ommBuffer);
        }
        m_meshes.clear();
    }

    std::vector<i32> meshSingleMat(sceneMeshes.size(), -1);
    const auto mrView = scene.registry().view<MeshRenderer>();
    for (Entity e : mrView) {
        const auto& mr = scene.registry().get<MeshRenderer>(e);
        if (mr.meshId < sceneMeshes.size()) {
            i32 mid = static_cast<i32>(mr.materialId);
            if (meshSingleMat[mr.meshId] == -1) meshSingleMat[mr.meshId] = mid;
            else if (meshSingleMat[mr.meshId] != mid) meshSingleMat[mr.meshId] = -2;
        }
    }

    m_meshes.resize(sceneMeshes.size());

    constexpr std::size_t kMaxBatchMeshes = 64u;
    constexpr VkDeviceSize kMaxBatchStagingBytes = 192ull * 1024ull * 1024ull;
    std::deque<PendingBlasWork> batch;
    VkDeviceSize batchStagingBytes = 0;
    u32 cachedOmmCount = 0;

    for (std::size_t i = startIdx; i < sceneMeshes.size(); ++i) {
        batch.emplace_back();
        batch.back().meshIdx = i;
        prepareMeshWork(ctx, scene, sceneMeshes[i], meshSingleMat[i], m_meshes[i], batch.back(), batchStagingBytes);
        if (batch.back().attachOmm && batch.back().ommFromCache) {
            ++cachedOmmCount;
        }
        sceneMeshes[i].gpuDirty = false;
        if (batch.size() >= kMaxBatchMeshes || batchStagingBytes >= kMaxBatchStagingBytes) {
            flushMeshBatch(ctx, batch, m_meshes);
            batchStagingBytes = 0;
        }
    }
    if (!batch.empty()) {
        flushMeshBatch(ctx, batch, m_meshes);
    }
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
    AETHER_INFO("Accel", "Built %zu BLASes (%s, total=%zu)",
        sceneMeshes.size() - startIdx, incrementalAppend ? "incremental" : "full", m_meshes.size());
}

void VkAccelManager::updateDynamicMeshesAndBuildTLAS(const VkContext& ctx, VkCommandBuffer cmd, Scene& scene,
                                                     std::vector<InstanceGPU>& outInstances) {
    syncSceneMeshes(ctx, scene);

    // 1. Refit any dirty dynamic BLAS (skinned characters & XPBD cloth) with double-buffered previous-frame vertices
    auto& sceneMeshes = scene.meshes();
    bool anyRefit = false;
    for (auto& gm : m_meshes) gm.refitThisFrame = false;
    for (std::size_t i = 0; i < sceneMeshes.size(); ++i) {
        if (!sceneMeshes[i].dynamic || !sceneMeshes[i].gpuDirty) continue;
        auto& gm = m_meshes[i];
        gm.currVbIdx ^= 1u;
        gm.refitThisFrame = true;
        GpuBuffer& dstVB = gm.currVB();
        VkDeviceSize vbSize = gm.vertexCount * sizeof(VertexGPU);
        std::memcpy(dstVB.mapped, sceneMeshes[i].vertices.data(), static_cast<std::size_t>(vbSize));
        vmaFlushAllocation(ctx.allocator(), dstVB.allocation, 0, vbSize);
        if (sceneMeshes[i].resetPrevVb) {
            const GpuBuffer& prevVB = gm.prevVB();
            std::memcpy(prevVB.mapped, sceneMeshes[i].vertices.data(), static_cast<std::size_t>(vbSize));
            vmaFlushAllocation(ctx.allocator(), prevVB.allocation, 0, vbSize);
            sceneMeshes[i].resetPrevVb = false;
        }

        VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
        triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
        triData.vertexData.deviceAddress = dstVB.address;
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
        ++m_blasRefitTotal;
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

    // 2. Collect TLAS instances & InstanceGPU metadata (0.00 ms fast-path when static scene is already built)
    outInstances.clear();
    const auto& reg = scene.registry();
    const auto mrView = reg.view<MeshRenderer>();
    if (m_tlas != VK_NULL_HANDLE && !anyRefit && !m_tlasHasDynamic && !m_hadMotionLastFrame &&
        !scene.materialsDirty() && m_lastTransformVersion == scene.transformVersion() &&
        scene.heroDroplets().empty() && !scene.hasActiveStormRain() && mrView.size() == m_lastMeshRendererCount) {
        ++m_tlasSkipTotal;
        return;
    }
    scene.clearMaterialsDirty();

    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    vkInstances.reserve(mrView.size());
    outInstances.reserve(mrView.size());
    bool hasDynamicObjects = anyRefit || !scene.heroDroplets().empty() || scene.hasActiveStormRain();
    bool anyMotionThisFrame = false;

    for (Entity e : mrView) {
        const auto& mr = reg.get<MeshRenderer>(e);
        if (!mr.visible || mr.meshId >= m_meshes.size()) continue;
        if (!hasDynamicObjects && (reg.has<RigidBody>(e) || reg.has<ClothBody>(e) || reg.has<SkinnedMesh>(e) || reg.has<AnimatedNode>(e))) {
            hasDynamicObjects = true;
        }

        glm::mat4 model = reg.has<Transform>(e) ? reg.get<Transform>(e).matrix() : glm::mat4(1.0f);
        glm::mat4 prevModel = reg.has<PrevTransform>(e) ? reg.get<PrevTransform>(e).matrix : model;

        u32 idx = static_cast<u32>(outInstances.size());

        const auto& gm = m_meshes[mr.meshId];
        InstanceGPU instGpu{};
        instGpu.model = model;
        instGpu.prevModel = prevModel;
        instGpu.vertexAddress = gm.currVB().address;
        instGpu.indexAddress = gm.indexBuffer.address;
        instGpu.materialId = mr.materialId;
        instGpu.entityId = e + 1; // 0 reserved for sky miss
        bool isDynEnt = gm.dynamic || reg.has<RigidBody>(e) || reg.has<SkinnedMesh>(e) || reg.has<AnimatedNode>(e) || (prevModel != model);
        if (prevModel != model) anyMotionThisFrame = true;
        instGpu.flags = (mr.castShadows ? 1u : 0u) | (isDynEnt ? 2u : 0u);
        instGpu.prevVertexAddress = (gm.dynamic && gm.hasPrevVb && gm.refitThisFrame) ? gm.prevVB().address : 0ull;
        outInstances.push_back(instGpu);

        VkAccelerationStructureInstanceKHR vkInst{};
        // Convert column-major glm::mat4 -> 3x4 row-major VkTransformMatrixKHR
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 4; ++c) {
                vkInst.transform.matrix[r][c] = model[c][r];
            }
        }
        const bool isTransparentGlass = (mr.materialId < scene.materials().size())
                                     && (scene.materials()[mr.materialId].gpu.transmission > 0.70f);
        vkInst.instanceCustomIndex = idx;
        // Bit 0x08: Primary camera | Bit 0x01: Specular/Refraction | Bit 0x02: Shadow rays | Bit 0x04: Diffuse GI indirect rays
        // Transparent glass transmits direct shadows and diffuse GI rays; shadow-only gobos (!primaryVisible) set 0x02 only;
        // camera-only backdrop cards (!secondaryVisible) set 0x08 only so they never flood characters with stray bounce light!
        const u8 camBits  = mr.primaryVisible ? 0x08u : 0x00u;
        const u8 secBits  = mr.secondaryVisible ? (isTransparentGlass ? 0x01u : 0xF5u) : 0x00u;
        const u8 shadBits = (!isTransparentGlass && mr.castShadows) ? 0x02u : 0x00u;
        vkInst.mask = camBits | secBits | shadBits;
        if (vkInst.mask == 0u) {
            outInstances.pop_back();
            continue;
        }
        vkInst.instanceShaderBindingTableRecordOffset = 0;
        // Disable backface culling on refractive/double-sided cloth meshes
        vkInst.flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
        vkInst.accelerationStructureReference = m_meshes[mr.meshId].blasAddress;
        vkInstances.push_back(vkInst);
    }

    u32 count = static_cast<u32>(vkInstances.size());
    if (count == 0) return;

    // Fast FNV-1a 64-bit hash of TLAS instances so static scenes skip redundant TLAS builds (0.00 ms)
    // and dynamic scenes use fast in-place VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR refits.
    u64 instHash = 14695981039346656037ull;
    const auto* hBytes = reinterpret_cast<const u8*>(vkInstances.data());
    const std::size_t hLen = static_cast<std::size_t>(count) * sizeof(VkAccelerationStructureInstanceKHR);
    for (std::size_t bi = 0; bi < hLen; bi += 4u) {
        u32 word = 0;
        std::memcpy(&word, hBytes + bi, sizeof(u32));
        instHash ^= static_cast<u64>(word);
        instHash *= 1099511628211ull;
    }

    if (m_tlas != VK_NULL_HANDLE && !anyRefit && count == m_tlasBuiltCount && instHash == m_lastTlasHash) {
        m_tlasHasDynamic = hasDynamicObjects;
        m_hadMotionLastFrame = anyMotionThisFrame;
        m_lastMeshRendererCount = mrView.size();
        m_lastTransformVersion = scene.transformVersion();
        ++m_tlasSkipTotal;
        return;
    }
    m_hadMotionLastFrame = anyMotionThisFrame;
    m_lastTransformVersion = scene.transformVersion();

    if (count > m_tlasCapacity) {
        m_tlasCapacity = std::max(count * 2, 64u);
        destroyBuffer(ctx, m_instanceBuffer);
        // VUID-vkCmdBuildAccelerationStructuresKHR-pInfos-03715: instance buffer BDA must be 16-byte aligned
        m_instanceBuffer = createBuffer(ctx, m_tlasCapacity * sizeof(VkAccelerationStructureInstanceKHR),
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR, VMA_MEMORY_USAGE_AUTO, true, 16u);
    }

    std::memcpy(m_instanceBuffer.mapped, vkInstances.data(), count * sizeof(VkAccelerationStructureInstanceKHR));
    vmaFlushAllocation(ctx.allocator(), m_instanceBuffer.allocation, 0, count * sizeof(VkAccelerationStructureInstanceKHR));

    VkAccelerationStructureGeometryInstancesDataKHR instData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR};
    instData.arrayOfPointers = VK_FALSE;
    instData.data.deviceAddress = m_instanceBuffer.address;

    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.geometry.instances = instData;

    u64 topoHash = 14695981039346656037ull;
    for (u32 ii = 0; ii < count; ++ii) {
        topoHash ^= vkInstances[ii].accelerationStructureReference;
        topoHash *= 1099511628211ull;
        topoHash ^= static_cast<u64>(vkInstances[ii].mask);
        topoHash *= 1099511628211ull;
    }

    const bool canRefit = (m_tlas != VK_NULL_HANDLE)
                       && m_tlasAllowsUpdate
                       && (count == m_tlasBuiltCount)
                       && (topoHash == m_lastTlasTopoHash)
                       && (m_tlasRefitsSinceBuild < 16u);
    const bool wantUpdatable = hasDynamicObjects || canRefit;

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    buildInfo.flags = wantUpdatable
        ? (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR)
        : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    buildInfo.mode = canRefit ? VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR
                              : VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.srcAccelerationStructure = canRefit ? m_tlas : VK_NULL_HANDLE;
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
        buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
        buildInfo.srcAccelerationStructure = VK_NULL_HANDLE;
    }

    VkDeviceSize needScratch = std::max(sizeInfo.buildScratchSize, sizeInfo.updateScratchSize);
    if (m_tlasScratch.size < needScratch) {
        destroyBuffer(ctx, m_tlasScratch);
        m_tlasScratch = createBuffer(ctx, needScratch * 2,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false, ctx.minScratchAlignment());
    }

    buildInfo.dstAccelerationStructure = m_tlas;
    buildInfo.scratchData.deviceAddress = m_tlasScratch.address;

    VkAccelerationStructureBuildRangeInfoKHR range{};
    range.primitiveCount = count;
    const VkAccelerationStructureBuildRangeInfoKHR* pRange = &range;
    vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);

    if (buildInfo.mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR) {
        ++m_tlasRefitsSinceBuild;
        ++m_tlasRefitTotal;
    } else {
        m_tlasBuiltCount = count;
        m_tlasRefitsSinceBuild = 0;
        m_tlasAllowsUpdate = wantUpdatable;
        ++m_tlasRebuildTotal;
    }
    m_tlasHasDynamic = hasDynamicObjects;
    m_lastMeshRendererCount = mrView.size();
    m_lastTlasHash = instHash;
    m_lastTlasTopoHash = topoHash;

    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    mb.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                    | (ctx.supportsRayTracingPipeline() ? VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR : 0ull);
    mb.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

} // namespace aether
