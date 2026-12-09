#include "gpu/vk_accel.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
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
        i32 xs0[2], xs1[2], nX = 0;
        if (maxX - minX + 1 >= W) {
            xs0[0] = 0; xs1[0] = W - 1; nX = 1;
        } else {
            i32 a = minX % W; if (a < 0) a += W;
            i32 b = maxX % W; if (b < 0) b += W;
            if (a <= b) { xs0[0] = a; xs1[0] = b; nX = 1; }
            else        { xs0[0] = a; xs1[0] = W - 1; xs0[1] = 0; xs1[1] = b; nX = 2; }
        }
        i32 ys0[2], ys1[2], nY = 0;
        if (maxY - minY + 1 >= H) {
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
    m_syncedTopologyVersion = 0;
}

void VkAccelManager::buildSingleBLAS(const VkContext& ctx, const Scene& scene, const MeshData& meshData, i32 singleMatId, GpuMeshBLAS& gpuMesh) {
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
    if (meshData.dynamic) {
        gpuMesh.prevVertexBuffer = createBuffer(ctx, vbSize, rtInputUsage, VMA_MEMORY_USAGE_AUTO, true);
    }
    gpuMesh.indexBuffer = createBuffer(ctx, ibSize, rtInputUsage, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false);

    if (meshData.dynamic) {
        std::memcpy(gpuMesh.vertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
        vmaFlushAllocation(ctx.allocator(), gpuMesh.vertexBuffer.allocation, 0, vbSize);
        std::memcpy(gpuMesh.prevVertexBuffer.mapped, meshData.vertices.data(), static_cast<std::size_t>(vbSize));
        vmaFlushAllocation(ctx.allocator(), gpuMesh.prevVertexBuffer.allocation, 0, vbSize);
        gpuMesh.currVbIdx = 0;
        gpuMesh.hasPrevVb = true;
    } else {
        uploadBufferStaged(ctx, gpuMesh.vertexBuffer, meshData.vertices.data(), vbSize);
    }
    uploadBufferStaged(ctx, gpuMesh.indexBuffer, meshData.indices.data(), ibSize);

    u32 primitiveCount = gpuMesh.indexCount / 3;

    // Ada Hardware Opacity Micromap (VK_EXT_opacity_micromap) for static alpha-tested foliage/cutout meshes
    bool promotedFullyOpaque = false;
    bool attachOmm = false;
    GpuBuffer ommIndexBuf{};
    VkMicromapUsageEXT ommUsage{};
    VkAccelerationStructureTrianglesOpacityMicromapEXT triOmm{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_TRIANGLES_OPACITY_MICROMAP_EXT};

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
                const auto& microTable = getOmmMicroTriTable(subdiv);
                const u32 numMicro = 1u << (2u * subdiv);
                const u32 bytesPerTri = (numMicro * 2u + 7u) / 8u;

                OmmAlphaSAT sat;
                sat.build(tex, alphaFactor, alphaCutoff);

                std::vector<i32> triIndices(primitiveCount, VK_OPACITY_MICROMAP_SPECIAL_INDEX_FULLY_UNKNOWN_OPAQUE_EXT);
                std::vector<u8> perTriPacked(static_cast<std::size_t>(primitiveCount) * bytesPerTri, 0u);
                std::vector<u8> triKind(primitiveCount, 0u); // 1=allOpaque, 2=allTrans, 3=allUnk, 4=indexed

                const f32 texWf = static_cast<f32>(tex.width);
                const f32 texHf = static_cast<f32>(tex.height);

                const u32 nThreads = (primitiveCount >= 2048u)
                    ? std::max(1u, std::min(16u, std::thread::hardware_concurrency()))
                    : 1u;
                std::vector<u64> thOpaque(nThreads, 0), thTrans(nThreads, 0), thUnk(nThreads, 0);

                auto bakeRange = [&](u32 tid, u32 tBegin, u32 tEnd) {
                    u64 cOp = 0, cTr = 0, cUn = 0;
                    for (u32 t = tBegin; t < tEnd; ++t) {
                        const VertexGPU& v0 = meshData.vertices[meshData.indices[t * 3u + 0u]];
                        const VertexGPU& v1 = meshData.vertices[meshData.indices[t * 3u + 1u]];
                        const VertexGPU& v2 = meshData.vertices[meshData.indices[t * 3u + 2u]];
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

                            i32 minX = static_cast<i32>(std::floor(std::min({tx0, tx1, tx2}))) - 1;
                            i32 maxX = static_cast<i32>(std::ceil(std::max({tx0, tx1, tx2}))) + 1;
                            i32 minY = static_cast<i32>(std::floor(std::min({ty0, ty1, ty2}))) - 1;
                            i32 maxY = static_cast<i32>(std::ceil(std::max({ty0, ty1, ty2}))) + 1;

                            bool anyPass = false, anyFail = false;
                            if (!varyingVertAlpha) {
                                sat.queryWrapped(minX, maxX, minY, maxY, anyPass, anyFail);
                            } else {
                                // Conservative fallback when vertex alpha < 1 modulates alpha
                                if (maxVA <= 0.0f) { anyPass = false; anyFail = true; }
                                else {
                                    sat.queryWrapped(minX, maxX, minY, maxY, anyPass, anyFail);
                                    if (minVA < 0.999f) anyFail = true;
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

                u64 cntOpaque = 0, cntTrans = 0, cntUnk = 0;
                for (u32 ti = 0; ti < nThreads; ++ti) {
                    cntOpaque += thOpaque[ti];
                    cntTrans  += thTrans[ti];
                    cntUnk    += thUnk[ti];
                }

                u32 numIndexed = 0;
                bool allTrisOpaque = true;
                for (u32 t = 0; t < primitiveCount; ++t) {
                    if (triKind[t] != 1u) allTrisOpaque = false;
                    if (triKind[t] == 4u) ++numIndexed;
                }

                std::vector<u8> ommRawData;
                std::vector<VkMicromapTriangleEXT> ommTris;
                if (!allTrisOpaque && numIndexed > 0) {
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

                const u64 totalMicro = cntOpaque + cntTrans + cntUnk;
                if (allTrisOpaque) {
                    promotedFullyOpaque = true;
                } else if (cntOpaque + cntTrans > 0) {
                    if (numIndexed > 0) {
                        ommUsage.count = numIndexed;
                        ommUsage.subdivisionLevel = subdiv;
                        ommUsage.format = VK_OPACITY_MICROMAP_FORMAT_4_STATE_EXT;

                        VkMicromapBuildInfoEXT mmBuild{VK_STRUCTURE_TYPE_MICROMAP_BUILD_INFO_EXT};
                        mmBuild.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
                        mmBuild.flags = VK_BUILD_MICROMAP_PREFER_FAST_TRACE_BIT_EXT;
                        mmBuild.mode = VK_BUILD_MICROMAP_MODE_BUILD_EXT;
                        mmBuild.usageCountsCount = 1;
                        mmBuild.pUsageCounts = &ommUsage;

                        VkMicromapBuildSizesInfoEXT mmSizes{VK_STRUCTURE_TYPE_MICROMAP_BUILD_SIZES_INFO_EXT};
                        vkGetMicromapBuildSizesEXT(ctx.device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &mmBuild, &mmSizes);

                        gpuMesh.ommBuffer = createBuffer(ctx, mmSizes.micromapSize,
                            VK_BUFFER_USAGE_MICROMAP_STORAGE_BIT_EXT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

                        VkMicromapCreateInfoEXT mmCi{VK_STRUCTURE_TYPE_MICROMAP_CREATE_INFO_EXT};
                        mmCi.buffer = gpuMesh.ommBuffer.buffer;
                        mmCi.offset = 0;
                        mmCi.size = mmSizes.micromapSize;
                        mmCi.type = VK_MICROMAP_TYPE_OPACITY_MICROMAP_EXT;
                        AETHER_CHECK_VK(vkCreateMicromapEXT(ctx.device(), &mmCi, nullptr, &gpuMesh.omm));

                        GpuBuffer dataBuf = createBuffer(ctx, ommRawData.size(),
                            VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
                        uploadBufferStaged(ctx, dataBuf, ommRawData.data(), ommRawData.size());

                        GpuBuffer triDescBuf = createBuffer(ctx, ommTris.size() * sizeof(VkMicromapTriangleEXT),
                            VK_BUFFER_USAGE_MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
                        uploadBufferStaged(ctx, triDescBuf, ommTris.data(), ommTris.size() * sizeof(VkMicromapTriangleEXT));

                        GpuBuffer mmScratch = createBuffer(ctx, std::max<VkDeviceSize>(256, mmSizes.buildScratchSize),
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, false,
                            std::max(256u, ctx.minScratchAlignment()));

                        mmBuild.dstMicromap = gpuMesh.omm;
                        mmBuild.data.deviceAddress = dataBuf.address;
                        mmBuild.scratchData.deviceAddress = mmScratch.address;
                        mmBuild.triangleArray.deviceAddress = triDescBuf.address;
                        mmBuild.triangleArrayStride = sizeof(VkMicromapTriangleEXT);

                        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                            vkCmdBuildMicromapsEXT(cmd, 1, &mmBuild);
                        });

                        destroyBuffer(ctx, dataBuf);
                        destroyBuffer(ctx, triDescBuf);
                        destroyBuffer(ctx, mmScratch);
                    }

                    ommIndexBuf = createBuffer(ctx, triIndices.size() * sizeof(i32),
                        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
                    uploadBufferStaged(ctx, ommIndexBuf, triIndices.data(), triIndices.size() * sizeof(i32));

                    triOmm.indexType = VK_INDEX_TYPE_UINT32;
                    triOmm.indexBuffer.deviceAddress = ommIndexBuf.address;
                    triOmm.indexStride = sizeof(i32);
                    triOmm.baseTriangle = 0;
                    triOmm.usageCountsCount = (numIndexed > 0) ? 1u : 0u;
                    triOmm.pUsageCounts = (numIndexed > 0) ? &ommUsage : nullptr;
                    triOmm.micromap = gpuMesh.omm;
                    attachOmm = true;

                    f32 hwPct = (totalMicro > 0) ? (100.0f * static_cast<f32>(cntOpaque + cntTrans) / static_cast<f32>(totalMicro)) : 0.0f;
                    AETHER_INFO("OMM", "Built L=%u 4-state OMM for '%s' (%u tris, %u indexed): %.1f%% HW-resolved (%.1f%% opaque, %.1f%% trans, %.1f%% unk)",
                        subdiv, meshData.name.c_str(), primitiveCount, numIndexed, hwPct,
                        100.0f * static_cast<f32>(cntOpaque) / std::max<u64>(1, totalMicro),
                        100.0f * static_cast<f32>(cntTrans)  / std::max<u64>(1, totalMicro),
                        100.0f * static_cast<f32>(cntUnk)    / std::max<u64>(1, totalMicro));
                }
            }
        }
    }

    VkAccelerationStructureGeometryTrianglesDataKHR triData{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR};
    triData.pNext = attachOmm ? &triOmm : nullptr;
    triData.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triData.vertexData.deviceAddress = gpuMesh.vertexBuffer.address;
    triData.vertexStride = sizeof(VertexGPU);
    triData.maxVertex = gpuMesh.vertexCount > 0 ? gpuMesh.vertexCount - 1 : 0;
    triData.indexType = VK_INDEX_TYPE_UINT32;
    triData.indexData.deviceAddress = gpuMesh.indexBuffer.address;

    VkAccelerationStructureGeometryKHR geom{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR};
    geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags = (meshData.alphaTested && !promotedFullyOpaque) ? 0u : VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = triData;

    VkBuildAccelerationStructureFlagsKHR buildFlags = meshData.dynamic
        ? (VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR)
        : (VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR);

    VkAccelerationStructureBuildGeometryInfoKHR buildInfo{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR};
    buildInfo.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    buildInfo.flags = buildFlags;
    buildInfo.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    buildInfo.geometryCount = 1;
    buildInfo.pGeometries = &geom;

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

    if (!meshData.dynamic && sizeInfo.accelerationStructureSize >= 65536) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
        qpci.queryCount = 1;
        VkQueryPool qpool = VK_NULL_HANDLE;
        AETHER_CHECK_VK(vkCreateQueryPool(ctx.device(), &qpci, nullptr, &qpool));

        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            vkCmdResetQueryPool(cmd, qpool, 0, 1);
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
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
                cmd, 1, &gpuMesh.blas, VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qpool, 0);
        });

        VkDeviceSize compactedSize = 0;
        if (vkGetQueryPoolResults(ctx.device(), qpool, 0, 1, sizeof(VkDeviceSize), &compactedSize, sizeof(VkDeviceSize),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS
            && compactedSize > 0 && compactedSize < sizeInfo.accelerationStructureSize) {
            GpuBuffer compBuf = createBuffer(ctx, compactedSize,
                VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
            VkAccelerationStructureCreateInfoKHR cci{VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR};
            cci.buffer = compBuf.buffer;
            cci.size = compactedSize;
            cci.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
            VkAccelerationStructureKHR compBlas = VK_NULL_HANDLE;
            AETHER_CHECK_VK(vkCreateAccelerationStructureKHR(ctx.device(), &cci, nullptr, &compBlas));

            ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                VkCopyAccelerationStructureInfoKHR copyInfo{VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR};
                copyInfo.src = gpuMesh.blas;
                copyInfo.dst = compBlas;
                copyInfo.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
                vkCmdCopyAccelerationStructureKHR(cmd, &copyInfo);
            });

            vkDestroyAccelerationStructureKHR(ctx.device(), gpuMesh.blas, nullptr);
            destroyBuffer(ctx, gpuMesh.blasBuffer);
            gpuMesh.blas = compBlas;
            gpuMesh.blasBuffer = compBuf;
        }
        vkDestroyQueryPool(ctx.device(), qpool, nullptr);
    } else {
        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            vkCmdBuildAccelerationStructuresKHR(cmd, 1, &buildInfo, &pRange);
        });
    }

    if (meshData.dynamic) {
        gpuMesh.scratchBuffer = scratch;
    } else {
        destroyBuffer(ctx, scratch);
    }
    if (attachOmm) {
        destroyBuffer(ctx, ommIndexBuf);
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
        if (m.omm && vkDestroyMicromapEXT) vkDestroyMicromapEXT(ctx.device(), m.omm, nullptr);
        destroyBuffer(ctx, m.vertexBuffer);
        destroyBuffer(ctx, m.prevVertexBuffer);
        destroyBuffer(ctx, m.indexBuffer);
        destroyBuffer(ctx, m.blasBuffer);
        destroyBuffer(ctx, m.scratchBuffer);
        destroyBuffer(ctx, m.ommBuffer);
    }
    m_meshes.clear();

    auto& sceneMeshes = scene.meshes();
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
    for (std::size_t i = 0; i < sceneMeshes.size(); ++i) {
        buildSingleBLAS(ctx, scene, sceneMeshes[i], meshSingleMat[i], m_meshes[i]);
        sceneMeshes[i].gpuDirty = false;
    }

    m_syncedTopologyVersion = scene.topologyVersion();
    m_tlasBuiltCount = 0;
    m_tlasRefitsSinceBuild = 0;
    m_tlasAllowsUpdate = false;
    m_tlasHasDynamic = true;
    m_lastMeshRendererCount = 0;
    m_lastTlasHash = 0;
    AETHER_INFO("Accel", "Built %zu BLASes", m_meshes.size());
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
    if (m_tlas != VK_NULL_HANDLE && !anyRefit && !m_tlasHasDynamic && mrView.size() == m_lastMeshRendererCount) {
        ++m_tlasSkipTotal;
        return;
    }

    std::vector<VkAccelerationStructureInstanceKHR> vkInstances;
    vkInstances.reserve(mrView.size());
    outInstances.reserve(mrView.size());
    bool hasDynamicObjects = anyRefit;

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
        bool isDynEnt = gm.dynamic || reg.has<SkinnedMesh>(e) || reg.has<AnimatedNode>(e);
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
        m_lastMeshRendererCount = mrView.size();
        ++m_tlasSkipTotal;
        return;
    }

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

    const bool canRefit = (m_tlas != VK_NULL_HANDLE)
                       && m_tlasAllowsUpdate
                       && (count == m_tlasBuiltCount)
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
