#include "scene/aether_pack_io.hpp"
#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#include "core/job_system.hpp"
#include "core/log.hpp"

#define STB_DXT_IMPLEMENTATION
#include <stb_dxt.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace aether {

static std::string toLowerCopy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

static void downsampleOneLevel(const std::vector<u8>& src, u32 w, u32 h,
                               std::vector<u8>& dst, u32& nw, u32& nh, bool srgb) {
    nw = std::max(1u, w / 2u);
    nh = std::max(1u, h / 2u);
    dst.resize(static_cast<std::size_t>(nw) * nh * 4u);
    for (u32 y = 0; y < nh; ++y) {
        u32 y0 = std::min(h - 1u, y * 2u);
        u32 y1 = std::min(h - 1u, y * 2u + 1u);
        for (u32 x = 0; x < nw; ++x) {
            u32 x0 = std::min(w - 1u, x * 2u);
            u32 x1 = std::min(w - 1u, x * 2u + 1u);
            const u8* p00 = &src[(static_cast<std::size_t>(y0) * w + x0) * 4u];
            const u8* p10 = &src[(static_cast<std::size_t>(y0) * w + x1) * 4u];
            const u8* p01 = &src[(static_cast<std::size_t>(y1) * w + x0) * 4u];
            const u8* p11 = &src[(static_cast<std::size_t>(y1) * w + x1) * 4u];
            u8* d = &dst[(static_cast<std::size_t>(y) * nw + x) * 4u];
            for (int c = 0; c < 4; ++c) {
                if (srgb && c < 3) {
                    u32 s = static_cast<u32>(p00[c]) * p00[c]
                          + static_cast<u32>(p10[c]) * p10[c]
                          + static_cast<u32>(p01[c]) * p01[c]
                          + static_cast<u32>(p11[c]) * p11[c];
                    d[c] = static_cast<u8>(std::min<u32>(255u, static_cast<u32>(std::sqrt(s * 0.25f) + 0.5f)));
                } else {
                    d[c] = static_cast<u8>((static_cast<u32>(p00[c]) + p10[c] + p01[c] + p11[c] + 2u) >> 2u);
                }
            }
        }
    }
}

void downsampleBox2x(std::vector<u8>& pixels, u32& w, u32& h, bool srgb) {
    while (std::max(w, h) > 2048u) {
        std::vector<u8> dst;
        u32 nw = 1u, nh = 1u;
        downsampleOneLevel(pixels, w, h, dst, nw, nh, srgb);
        pixels = std::move(dst);
        w = nw;
        h = nh;
    }
}

// Block-compress RGBA8 texture + pre-bake full mip chain into GPU-ready BC1 (opaque sRGB, 8x) or BC3 (alpha/linear, 4x)
void cookTextureToBC(TextureData& td) {
    if (td.width < 16u || td.height < 16u || td.pixels.size() != static_cast<std::size_t>(td.width) * td.height * 4u) {
        td.format = TextureFormat::RGBA8;
        td.mipLevels = 1u;
        return;
    }

    bool hasAlpha = false;
    const std::size_t pxCount = static_cast<std::size_t>(td.width) * td.height;
    for (std::size_t i = 0; i < pxCount; ++i) {
        if (td.pixels[i * 4u + 3u] < 252u) {
            hasAlpha = true;
            break;
        }
    }

    const bool useBC1 = td.srgb && !hasAlpha;
    const u32 blockBytes = useBC1 ? 8u : 16u;
    const int dxtAlpha = useBC1 ? 0 : 1;
    const u32 mipLevels = static_cast<u32>(std::floor(std::log2(static_cast<f32>(std::max(td.width, td.height))))) + 1u;

    std::size_t totalBytes = 0;
    {
        u32 mw = td.width, mh = td.height;
        for (u32 m = 0; m < mipLevels; ++m) {
            totalBytes += static_cast<std::size_t>((mw + 3u) / 4u) * ((mh + 3u) / 4u) * blockBytes;
            mw = std::max(1u, mw / 2u);
            mh = std::max(1u, mh / 2u);
        }
    }

    std::vector<u8> cooked(totalBytes);
    std::vector<u8> cur = std::move(td.pixels);
    std::vector<u8> next;
    u32 mw = td.width, mh = td.height;
    std::size_t outOff = 0;

    for (u32 m = 0; m < mipLevels; ++m) {
        const u32 bxCount = (mw + 3u) / 4u;
        const u32 byCount = (mh + 3u) / 4u;
        u8 block[64];
        for (u32 by = 0; by < byCount; ++by) {
            for (u32 bx = 0; bx < bxCount; ++bx) {
                for (u32 py = 0; py < 4u; ++py) {
                    u32 sy = std::min(mh - 1u, by * 4u + py);
                    for (u32 px = 0; px < 4u; ++px) {
                        u32 sx = std::min(mw - 1u, bx * 4u + px);
                        const u8* sp = &cur[(static_cast<std::size_t>(sy) * mw + sx) * 4u];
                        u8* dp = &block[(py * 4u + px) * 4u];
                        dp[0] = sp[0]; dp[1] = sp[1]; dp[2] = sp[2]; dp[3] = useBC1 ? 255u : sp[3];
                    }
                }
                stb_compress_dxt_block(&cooked[outOff], block, dxtAlpha, STB_DXT_HIGHQUAL);
                outOff += blockBytes;
            }
        }
        if (m + 1u < mipLevels) {
            u32 nw = 1u, nh = 1u;
            downsampleOneLevel(cur, mw, mh, next, nw, nh, td.srgb);
            cur.swap(next);
            mw = nw;
            mh = nh;
        }
    }

    td.format = useBC1 ? TextureFormat::BC1 : TextureFormat::BC3;
    td.mipLevels = mipLevels;
    td.pixels = std::move(cooked);
}

// Binary .aether cooked scene pack header (version 1)
struct AetherPackHeader {
    char magic[8];        // "AETHPACK"
    u32 version;          // 1
    u32 authored;         // 0 or 1
    u64 srcFileSize;
    i64 srcWriteTimeTicks;
    f32 offset[3];
    f32 uniformScale;
    u32 texCount;
    u32 matCount;
    u32 meshCount;
    u32 entityCount;
    f32 sceneMin[3];
    f32 sceneMax[3];
};

static std::filesystem::path cookedPackPathFor(const std::string& gltfPath, bool authored) {
    std::filesystem::path p(gltfPath);
    p += authored ? ".authored.aether" : ".aether";
    return p;
}

static bool writeStringBin(std::ofstream& ofs, const std::string& s) {
    u32 len = static_cast<u32>(s.size());
    ofs.write(reinterpret_cast<const char*>(&len), sizeof(len));
    if (len > 0) ofs.write(s.data(), len);
    return static_cast<bool>(ofs);
}

static bool readStringBin(std::ifstream& ifs, std::string& s) {
    u32 len = 0;
    if (!ifs.read(reinterpret_cast<char*>(&len), sizeof(len))) return false;
    if (len > (1u << 20)) return false;
    s.resize(len);
    if (len > 0 && !ifs.read(s.data(), len)) return false;
    return true;
}

struct FastPackReader {
#ifdef _WIN32
    HANDLE hFile = INVALID_HANDLE_VALUE;
#else
    std::FILE* fp = nullptr;
#endif
    std::vector<u8> buf;
    std::size_t bufPos = 0;
    std::size_t bufLen = 0;
    u64 fileRemaining = 0;
    static constexpr std::size_t kChunkSize = 8u * 1024u * 1024u;

    bool open(const std::filesystem::path& path) {
#ifdef _WIN32
        hFile = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hFile == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER li{};
        if (!GetFileSizeEx(hFile, &li) || li.QuadPart <= 0) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
            return false;
        }
        fileRemaining = static_cast<u64>(li.QuadPart);
        buf.resize(kChunkSize);
        bufPos = 0;
        bufLen = 0;
        return true;
#else
        fp = std::fopen(path.string().c_str(), "rb");
        if (!fp) return false;
        std::fseek(fp, 0, SEEK_END);
        long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (sz <= 0) { std::fclose(fp); fp = nullptr; return false; }
        fileRemaining = static_cast<u64>(sz);
        buf.resize(kChunkSize);
        bufPos = 0;
        bufLen = 0;
        return true;
#endif
    }

    void close() {
#ifdef _WIN32
        if (hFile != INVALID_HANDLE_VALUE) {
            CloseHandle(hFile);
            hFile = INVALID_HANDLE_VALUE;
        }
#else
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
        }
#endif
    }

    ~FastPackReader() { close(); }

    bool rawOsRead(void* dst, std::size_t nBytes) {
        u8* out = static_cast<u8*>(dst);
        std::size_t left = nBytes;
        while (left > 0) {
            if (fileRemaining == 0) return false;
#ifdef _WIN32
            const DWORD ask = static_cast<DWORD>(std::min<u64>({left, fileRemaining, 64ull * 1024ull * 1024ull}));
            DWORD got = 0;
            if (!ReadFile(hFile, out, ask, &got, nullptr) || got == 0) return false;
            out += got;
            left -= got;
            fileRemaining -= got;
#else
            const std::size_t ask = static_cast<std::size_t>(std::min<u64>(left, fileRemaining));
            const std::size_t got = std::fread(out, 1, ask, fp);
            if (got == 0) return false;
            out += got;
            left -= got;
            fileRemaining -= got;
#endif
        }
        return true;
    }

    bool readBytes(void* dst, u64 nBytes64) {
        if (nBytes64 == 0) return true;
        std::size_t left = static_cast<std::size_t>(nBytes64);
        u8* out = static_cast<u8*>(dst);

        // Drain any bytes already sitting in the 8 MB read-ahead buffer
        const std::size_t avail = bufLen - bufPos;
        if (avail > 0) {
            const std::size_t take = std::min(left, avail);
            std::memcpy(out, buf.data() + bufPos, take);
            bufPos += take;
            out += take;
            left -= take;
            if (left == 0) return true;
        }

        // Large payloads (>= 256 KB textures / vertex / index buffers): DMA directly into destination vector (ZERO extra copy, ZERO page-fault traps!)
        if (left >= (256u * 1024u)) {
            return rawOsRead(out, left);
        }

        // Refill 8 MB sequential read-ahead chunk for small headers / strings / materials
        const std::size_t refill = static_cast<std::size_t>(std::min<u64>(kChunkSize, fileRemaining));
        if (refill < left) return false;
        if (!rawOsRead(buf.data(), refill)) return false;
        bufPos = left;
        bufLen = refill;
        std::memcpy(out, buf.data(), left);
        return true;
    }

    const u8* readView(u64 nBytes, std::vector<u8>& scratchBuf) {
        if (nBytes == 0) return reinterpret_cast<const u8*>("");
        const std::size_t nb = static_cast<std::size_t>(nBytes);
        if ((bufLen - bufPos) >= nb) {
            const u8* ptr = buf.data() + bufPos;
            bufPos += nb;
            return ptr;
        }
        scratchBuf.resize(nb);
        if (!readBytes(scratchBuf.data(), nBytes)) return nullptr;
        return scratchBuf.data();
    }

    bool readString(std::string& s) {
        u32 len = 0;
        if (!readBytes(&len, sizeof(len))) return false;
        if (len > (1u << 20)) return false;
        s.resize(len);
        return (len == 0) || readBytes(s.data(), len);
    }
};

void saveCookedPack(const std::string& gltfPath, const Scene& scene,
                           u32 texBase, u32 matBase, u32 meshBase,
                           const std::vector<AetherPackEntity>& entities,
                           glm::vec3 offset, f32 uniformScale, bool authored,
                           glm::vec3 sceneMin, glm::vec3 sceneMax);
void saveCookedSkeletalPack(const std::string& gltfPath, const Scene& scene,
                                   u32 texBase, u32 matBase, u32 meshBase,
                                   u32 unifiedSkelId,
                                   const std::vector<AetherPackSkeletalEntity>& entities,
                                   bool authored, glm::vec3 sceneMin, glm::vec3 sceneMax);

u64 compactMeshVertices(MeshData& mesh) {
    if (mesh.dynamic || mesh.indices.empty() || mesh.vertices.size() <= 64u) return 0ull;
    const std::size_t oldV = mesh.vertices.size();
    std::vector<u32> remap(oldV, UINT32_MAX);
    u32 usedCount = 0;
    for (u32 idx : mesh.indices) {
        if (idx < oldV && remap[idx] == UINT32_MAX) {
            remap[idx] = usedCount++;
        }
    }
    if (usedCount == 0u || usedCount + 256u >= oldV ||
        static_cast<u64>(usedCount) * 20ull >= static_cast<u64>(oldV) * 17ull) {
        return 0ull;
    }
    std::vector<VertexGPU> compactVerts(usedCount);
    for (std::size_t oi = 0; oi < oldV; ++oi) {
        if (remap[oi] != UINT32_MAX) {
            compactVerts[remap[oi]] = mesh.vertices[oi];
        }
    }
    for (u32& idx : mesh.indices) {
        idx = (idx < oldV && remap[idx] != UINT32_MAX) ? remap[idx] : 0u;
    }
    mesh.vertices = std::move(compactVerts);
    computeBounds(mesh);
    return static_cast<u64>(oldV - usedCount) * sizeof(VertexGPU);
}

void decomposeWorldMatrixToTransform(const glm::mat4& world, Transform& tf) {
    tf.position = glm::vec3(world[3]);
    glm::vec3 sx(glm::length(glm::vec3(world[0])), glm::length(glm::vec3(world[1])), glm::length(glm::vec3(world[2])));
    if (glm::determinant(glm::mat3(world)) < 0.0f) sx.x = -sx.x;
    tf.scale = sx;
    glm::mat3 rotM(
        glm::vec3(world[0]) / (std::abs(sx.x) > 1e-6f ? sx.x : 1.0f),
        glm::vec3(world[1]) / (std::abs(sx.y) > 1e-6f ? sx.y : 1.0f),
        glm::vec3(world[2]) / (std::abs(sx.z) > 1e-6f ? sx.z : 1.0f)
    );
    tf.rotation = glm::normalize(glm::quat_cast(rotM));
}

bool tryLoadCookedPack(const std::string& gltfPath, Scene& scene, glm::vec3 offset,
                              f32 uniformScale, const GltfImportOptions& importOptions) {
    const bool authored = importOptions.authoredMaterialsOnly;
    const f32 yawRad = importOptions.yawRad;
    std::error_code ec;
    if (!std::filesystem::exists(gltfPath, ec)) return false;
    std::filesystem::path packPath = cookedPackPathFor(gltfPath, authored);
    if (!std::filesystem::exists(packPath, ec)) return false;

    u64 srcSize = static_cast<u64>(std::filesystem::file_size(gltfPath, ec));
    i64 srcMtime = static_cast<i64>(std::filesystem::last_write_time(gltfPath, ec).time_since_epoch().count());
    i64 packMtime = static_cast<i64>(std::filesystem::last_write_time(packPath, ec).time_since_epoch().count());
    if (ec) return false;

    // Also invalidate if a companion .bin buffer file was modified after the cooked .aether pack was written
    {
        std::filesystem::path gp(gltfPath);
        if (gp.extension() == ".gltf") {
            std::filesystem::path binCand = gp;
            binCand.replace_extension(".bin");
            std::error_code binEc;
            if (std::filesystem::exists(binCand, binEc)) {
                i64 binMtime = static_cast<i64>(std::filesystem::last_write_time(binCand, binEc).time_since_epoch().count());
                if (!binEc && binMtime > packMtime) {
                    return false;
                }
            }
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    FastPackReader reader;
    // The street exporter already compacts the indexed streams before writing.
    // Repeating that migration on every launch scans 134 million indices.
    const auto blockName = std::filesystem::path(gltfPath).filename();
    const bool preparedBlock=authored && (blockName=="block.gltf" || blockName=="block_opt.gltf") &&
        !street_perf::baseline;
    if (!reader.open(packPath)) return false;

    AetherPackHeader hdr{};
    if (!reader.readBytes(&hdr, sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "AETHPACK", 8) != 0 || (hdr.version != 1u && hdr.version != 2u)) return false;
    if (hdr.authored != (authored ? 1u : 0u)) return false;
    if (hdr.srcFileSize != srcSize || hdr.srcWriteTimeTicks != srcMtime) return false;

    const glm::vec3 hdrOff(hdr.offset[0], hdr.offset[1], hdr.offset[2]);
    const f32 hdrScale = (std::abs(hdr.uniformScale) > 1e-6f) ? hdr.uniformScale : 1.0f;
    const bool sameTransform = (glm::length(hdrOff - offset) <= 1e-5f) &&
                               (std::abs(hdrScale - uniformScale) <= 1e-5f) &&
                               (std::abs(yawRad) <= 1e-5f);
    const glm::mat4 deltaRoot = sameTransform ? glm::mat4(1.0f)
        : (glm::translate(glm::mat4(1.0f), offset)
           * glm::mat4_cast(glm::angleAxis(yawRad, glm::vec3(0.0f, 1.0f, 0.0f)))
           * glm::scale(glm::mat4(1.0f), glm::vec3(uniformScale / hdrScale))
           * glm::translate(glm::mat4(1.0f), -hdrOff));

    if (hdr.texCount > 65536u || hdr.matCount > 262144u || hdr.meshCount > 262144u || hdr.entityCount > 10000000u) {
        return false;
    }

    const i32 texBase = static_cast<i32>(scene.textures().size());
    const u32 matBase = static_cast<u32>(scene.materials().size());
    const u32 meshBase = static_cast<u32>(scene.meshes().size());

    // Stage all deserialized data locally first so a truncated/corrupt .aether pack NEVER partially mutates scene!
    std::vector<TextureData> tmpTextures;
    tmpTextures.reserve(hdr.texCount);
    u64 totalTexBytes = 0;
    for (u32 i = 0; i < hdr.texCount; ++i) {
        TextureData td{};
        if (!reader.readString(td.name)) return false;
        u8 flags[2] = {0, 0};
        u64 dataBytes = 0;
        if (!reader.readBytes(&td.width, sizeof(td.width))) return false;
        if (!reader.readBytes(&td.height, sizeof(td.height))) return false;
        if (!reader.readBytes(&td.mipLevels, sizeof(td.mipLevels))) return false;
        if (!reader.readBytes(flags, sizeof(flags))) return false;
        if (!reader.readBytes(&dataBytes, sizeof(dataBytes))) return false;
        if (td.width == 0 || td.height == 0 || td.width > 16384u || td.height > 16384u ||
            dataBytes > (256ull * 1024ull * 1024ull) || flags[1] > static_cast<u8>(TextureFormat::BC5)) {
            return false;
        }
        td.srgb = (flags[0] != 0);
        td.format = static_cast<TextureFormat>(flags[1]);
        td.pixels.resize(static_cast<std::size_t>(dataBytes));
        if (dataBytes > 0 && !reader.readBytes(td.pixels.data(), dataBytes)) return false;
        totalTexBytes += dataBytes;
        tmpTextures.push_back(std::move(td));
    }

    // Migrate legacy uncompressed RGBA8 authored textures into GPU-ready BC1/BC3+mips (~2.2-2.5 GiB VRAM saved on 8 GB GPUs!)
    u64 bcMigratedSavedBytes = 0;
    {
        std::vector<u32> rgbaIndices;
        for (u32 i = 0; i < static_cast<u32>(tmpTextures.size()); ++i) {
            const auto& td = tmpTextures[i];
            if (td.format == TextureFormat::RGBA8 && td.width >= 32u && td.height >= 32u &&
                td.pixels.size() == static_cast<std::size_t>(td.width) * td.height * 4u) {
                rgbaIndices.push_back(i);
            }
        }
        if (!rgbaIndices.empty()) {
            std::atomic<u64> savedAtomic{0};
            const std::size_t nThr = std::min<std::size_t>(
                std::max<std::size_t>(4u, static_cast<std::size_t>(std::thread::hardware_concurrency())),
                rgbaIndices.size());
            JobSystem jobs(nThr);
            jobs.parallelFor(0, rgbaIndices.size(), [&](std::size_t idx) {
                TextureData& td = tmpTextures[rgbaIndices[idx]];
                const u64 before = static_cast<u64>(td.pixels.size());
                cookTextureToBC(td);
                const u64 after = static_cast<u64>(td.pixels.size());
                if (before > after) savedAtomic.fetch_add(before - after, std::memory_order_relaxed);
            }, 1);
            bcMigratedSavedBytes = savedAtomic.load(std::memory_order_relaxed);
            if (bcMigratedSavedBytes > 0) {
                totalTexBytes = 0;
                for (const auto& td : tmpTextures) totalTexBytes += static_cast<u64>(td.pixels.size());
            }
        }
    }

    // 2. Materials (re-base local texture indices -> global scene texture indices)
    std::vector<MaterialEntry> tmpMaterials;
    tmpMaterials.reserve(hdr.matCount);
    const i32 localTexLim = static_cast<i32>(hdr.texCount);
    auto rebaseTex = [texBase, localTexLim](i32& idx) -> bool {
        if (idx < -1 || idx >= localTexLim) return false;
        if (idx >= 0) idx += texBase;
        return true;
    };
    for (u32 i = 0; i < hdr.matCount; ++i) {
        MaterialEntry entry{};
        if (!reader.readString(entry.name)) return false;
        if (!reader.readBytes(&entry.gpu, sizeof(entry.gpu))) return false;
        if (!rebaseTex(entry.gpu.albedoTex) || !rebaseTex(entry.gpu.normalTex) ||
            !rebaseTex(entry.gpu.mrTex) || !rebaseTex(entry.gpu.emissiveTex)) {
            return false;
        }
        tmpMaterials.push_back(std::move(entry));
    }

    // 3. Meshes (precomputed vertices, tangents, indices, AABBs + shared-accessor dead-vertex compaction)
    std::vector<MeshData> tmpMeshes;
    tmpMeshes.reserve(hdr.meshCount);
    u64 totalTris = 0;
    u64 compactedDeadVertBytes = 0;
    for (u32 i = 0; i < hdr.meshCount; ++i) {
        MeshData mesh{};
        if (!reader.readString(mesh.name)) return false;
        u8 flags[2] = {0, 0};
        u32 vCount = 0, iCount = 0;
        if (!reader.readBytes(flags, sizeof(flags))) return false;
        if (!reader.readBytes(&mesh.aabbMin, sizeof(mesh.aabbMin))) return false;
        if (!reader.readBytes(&mesh.aabbMax, sizeof(mesh.aabbMax))) return false;
        if (!reader.readBytes(&vCount, sizeof(vCount))) return false;
        if (!reader.readBytes(&iCount, sizeof(iCount))) return false;
        if (vCount > 50000000u || iCount > 150000000u) return false;
        mesh.dynamic = (flags[0] != 0);
        mesh.alphaTested = (flags[1] != 0);
        mesh.vertices.resize(vCount);
        mesh.indices.resize(iCount);
        if (vCount > 0 && !reader.readBytes(mesh.vertices.data(), static_cast<u64>(vCount) * sizeof(VertexGPU))) return false;
        if (iCount > 0 && !reader.readBytes(mesh.indices.data(), static_cast<u64>(iCount) * sizeof(u32))) return false;
        if (!preparedBlock || hdr.version!=1u) compactedDeadVertBytes += compactMeshVertices(mesh);
        totalTris += iCount / 3u;
        tmpMeshes.push_back(std::move(mesh));
    }

    bool hasAnyEmissiveMat = false;
    for (const auto& mat : tmpMaterials) {
        if (glm::dot(mat.gpu.emissive, mat.gpu.emissive) > 1e-6f) {
            hasAnyEmissiveMat = true;
            break;
        }
    }
    std::vector<AetherPackEntity> migratedEnts;
    std::vector<AetherPackSkeletalEntity> migratedSkelEnts;
    u32 migratedSkelId = UINT32_MAX;
    if (hdr.version == 1u) {
        // 4. Entities (v1 — zero-copy mapped span validation + contiguous bulk ECS population)
        if (hdr.entityCount == 0) return false;
        std::vector<u8> entsFallbackBuf;
        const u64 entsBytes = static_cast<u64>(hdr.entityCount) * sizeof(AetherPackEntity);
        const u8* entsRaw = reader.readView(entsBytes, entsFallbackBuf);
        if (!entsRaw) return false;
        for (u32 i = 0; i < hdr.entityCount; ++i) {
            AetherPackEntity pe{};
            std::memcpy(&pe, entsRaw + static_cast<std::size_t>(i) * sizeof(AetherPackEntity), sizeof(AetherPackEntity));
            if (pe.localMeshId >= hdr.meshCount || pe.localMatId >= hdr.matCount) return false;
        }

        // Atomic commit after complete read & validation
        for (auto& td : tmpTextures) scene.addTexture(std::move(td));
        for (auto& mat : tmpMaterials) scene.addMaterial(std::move(mat));
        for (auto& mesh : tmpMeshes) scene.addMesh(std::move(mesh));

        auto& reg = scene.registry();
        const Entity firstEnt = reg.createContiguous(hdr.entityCount);
        reg.emplaceContiguous<Transform>(firstEnt, hdr.entityCount, [&](u32 i, Entity) {
            if (sameTransform) {
                Transform tf{};
                std::memcpy(&tf, entsRaw + static_cast<std::size_t>(i) * sizeof(AetherPackEntity) + offsetof(AetherPackEntity, tf), sizeof(Transform));
                return tf;
            }
            glm::mat4 origW(1.0f);
            std::memcpy(&origW, entsRaw + static_cast<std::size_t>(i) * sizeof(AetherPackEntity) + offsetof(AetherPackEntity, prevWorld), sizeof(glm::mat4));
            Transform tf{};
            decomposeWorldMatrixToTransform(deltaRoot * origW, tf);
            return tf;
        });
        reg.emplaceContiguous<PrevTransform>(firstEnt, hdr.entityCount, [&](u32 i, Entity) {
            PrevTransform pt{};
            std::memcpy(&pt.matrix, entsRaw + static_cast<std::size_t>(i) * sizeof(AetherPackEntity) + offsetof(AetherPackEntity, prevWorld), sizeof(glm::mat4));
            if (!sameTransform) {
                pt.matrix = deltaRoot * pt.matrix;
            }
            return pt;
        });
        reg.emplaceContiguous<MeshRenderer>(firstEnt, hdr.entityCount, [&](u32 i, Entity) {
            AetherPackEntity pe{};
            std::memcpy(&pe, entsRaw + static_cast<std::size_t>(i) * sizeof(AetherPackEntity), sizeof(AetherPackEntity));
            const bool vis  = (pe.visible & 1u) != 0u;
            const bool pVis = (pe.visible & 2u) == 0u;
            const bool sVis = (pe.visible & 4u) == 0u;
            const bool cShd = (pe.castShadows != 0u);
            return MeshRenderer{
                meshBase + pe.localMeshId, matBase + pe.localMatId, vis, cShd, pVis, sVis
            };
        });

        // Copy entsVec only if we need to persist a newly compacted or BC-compressed .aether pack before closing reader's view
        if (compactedDeadVertBytes >= (16ull << 20) || bcMigratedSavedBytes >= (4ull << 20)) {
            migratedEnts.resize(hdr.entityCount);
            std::memcpy(migratedEnts.data(), entsRaw, static_cast<std::size_t>(entsBytes));
        }
    } else {
        // 4. Skeletal Rig + Dynamic Entities (v2 — transform-independent canonical character/rig cache!)
        compactedDeadVertBytes = 0ull;
        for (auto& td : tmpTextures) scene.addTexture(std::move(td));
        for (auto& mat : tmpMaterials) scene.addMaterial(std::move(mat));
        for (auto& mesh : tmpMeshes) scene.addMesh(std::move(mesh));

        u32 hasSkel = 0;
        if (!reader.readBytes(&hasSkel, sizeof(hasSkel))) return false;
        u32 unifiedSkelId = UINT32_MAX;
        u32 initialClipIdx = 0u;
        const std::string wantClip = toLowerCopy(importOptions.initialClipName);
        if (hasSkel != 0u) {
            SkeletonData skel{};
            if (!reader.readString(skel.name)) return false;
            u32 jCount = 0;
            if (!reader.readBytes(&jCount, sizeof(jCount))) return false;
            skel.joints.resize(jCount);
            for (u32 ji = 0; ji < jCount; ++ji) {
                Joint& j = skel.joints[ji];
                if (!reader.readString(j.name)) return false;
                if (!reader.readBytes(&j.parentIndex, sizeof(j.parentIndex))) return false;
                if (!reader.readBytes(&j.bindTranslation, sizeof(j.bindTranslation))) return false;
                if (!reader.readBytes(&j.bindRotation, sizeof(j.bindRotation))) return false;
                if (!reader.readBytes(&j.bindScale, sizeof(j.bindScale))) return false;
                if (!reader.readBytes(&j.inverseBindMatrix, sizeof(j.inverseBindMatrix))) return false;
            }
            u32 clipCount = 0;
            if (!reader.readBytes(&clipCount, sizeof(clipCount))) return false;
            skel.clips.resize(clipCount);
            for (u32 ci = 0; ci < clipCount; ++ci) {
                AnimationClip& clip = skel.clips[ci];
                if (!reader.readString(clip.name)) return false;
                if (!reader.readBytes(&clip.duration, sizeof(clip.duration))) return false;
                u32 chCount = 0;
                if (!reader.readBytes(&chCount, sizeof(chCount))) return false;
                clip.channels.resize(chCount);
                for (u32 chi = 0; chi < chCount; ++chi) {
                    AnimationChannel& ch = clip.channels[chi];
                    u8 meta[2] = {0, 0};
                    u32 tCount = 0, v3Count = 0, qCount = 0;
                    if (!reader.readBytes(&ch.targetJoint, sizeof(ch.targetJoint))) return false;
                    if (!reader.readBytes(meta, sizeof(meta))) return false;
                    if (!reader.readBytes(&tCount, sizeof(tCount))) return false;
                    if (!reader.readBytes(&v3Count, sizeof(v3Count))) return false;
                    if (!reader.readBytes(&qCount, sizeof(qCount))) return false;
                    ch.path = static_cast<AnimationPath>(meta[0]);
                    ch.interp = static_cast<AnimationInterp>(meta[1]);
                    ch.times.resize(tCount);
                    ch.vec3Values.resize(v3Count);
                    ch.quatValues.resize(qCount);
                    if (tCount > 0 && !reader.readBytes(ch.times.data(), static_cast<u64>(tCount) * sizeof(f32))) return false;
                    if (v3Count > 0 && !reader.readBytes(ch.vec3Values.data(), static_cast<u64>(v3Count) * sizeof(glm::vec3))) return false;
                    if (qCount > 0 && !reader.readBytes(ch.quatValues.data(), static_cast<u64>(qCount) * sizeof(glm::quat))) return false;
                }
                if (!wantClip.empty() && toLowerCopy(clip.name).find(wantClip) != std::string::npos) {
                    initialClipIdx = ci;
                }
            }
            unifiedSkelId = scene.addSkeleton(std::move(skel));
        }

        glm::mat4 rootAdjust = glm::translate(glm::mat4(1.0f), offset)
                             * glm::mat4_cast(glm::angleAxis(yawRad, glm::vec3(0.0f, 1.0f, 0.0f)))
                             * glm::scale(glm::mat4(1.0f), glm::vec3(uniformScale));
        migratedSkelId = unifiedSkelId;
        const bool recordSkelMigration = (bcMigratedSavedBytes >= (4ull << 20));
        if (recordSkelMigration) migratedSkelEnts.reserve(hdr.entityCount);

        for (u32 ei = 0; ei < hdr.entityCount; ++ei) {
            glm::mat4 localWorld(1.0f);
            u32 localMeshId = 0, localMatId = 0;
            u8 flags[3] = {0, 1, 1}; // kind, castShadows, visible
            if (!reader.readBytes(&localWorld, sizeof(localWorld))) return false;
            if (!reader.readBytes(&localMeshId, sizeof(localMeshId))) return false;
            if (!reader.readBytes(&localMatId, sizeof(localMatId))) return false;
            if (!reader.readBytes(flags, sizeof(flags))) return false;

            glm::mat4 world = rootAdjust * localWorld;
            Transform tf{};
            decomposeWorldMatrixToTransform(world, tf);

            const u32 meshId = meshBase + localMeshId;
            const u32 matId  = matBase  + localMatId;
            Entity e = scene.registry().create();
            scene.registry().emplace<Transform>(e, tf);
            scene.registry().emplace<PrevTransform>(e, PrevTransform{world});
            scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, flags[2] != 0u, flags[1] != 0u});

            u32 recAnimNode = 0u;
            if (flags[0] == 1u) {
                SkinnedMesh sk{};
                sk.meshId = meshId;
                sk.skeletonId = unifiedSkelId;
                sk.activeClip = initialClipIdx;
                u32 jnmCount = 0, ibmCount = 0, vCount = 0;
                if (!reader.readBytes(&sk.invMeshWorldBind, sizeof(sk.invMeshWorldBind))) return false;
                if (!reader.readBytes(&jnmCount, sizeof(jnmCount))) return false;
                if (!reader.readBytes(&ibmCount, sizeof(ibmCount))) return false;
                if (!reader.readBytes(&vCount, sizeof(vCount))) return false;
                sk.jointNodeMap.resize(jnmCount);
                sk.inverseBindMats.resize(ibmCount);
                sk.joints.resize(vCount);
                sk.weights.resize(vCount);
                if (jnmCount > 0 && !reader.readBytes(sk.jointNodeMap.data(), static_cast<u64>(jnmCount) * sizeof(u32))) return false;
                if (ibmCount > 0 && !reader.readBytes(sk.inverseBindMats.data(), static_cast<u64>(ibmCount) * sizeof(glm::mat4))) return false;
                if (vCount > 0 && !reader.readBytes(sk.joints.data(), static_cast<u64>(vCount) * sizeof(glm::uvec4))) return false;
                if (vCount > 0 && !reader.readBytes(sk.weights.data(), static_cast<u64>(vCount) * sizeof(glm::vec4))) return false;
                const auto& mv = scene.meshes()[meshId].vertices;
                sk.bindPositions.resize(mv.size());
                sk.bindNormals.resize(mv.size());
                sk.bindTangents.resize(mv.size());
                for (std::size_t vi = 0; vi < mv.size(); ++vi) {
                    sk.bindPositions[vi] = mv[vi].position;
                    sk.bindNormals[vi] = mv[vi].normal;
                    sk.bindTangents[vi] = mv[vi].tangent;
                }
                scene.registry().emplace<SkinnedMesh>(e, std::move(sk));
            } else if (flags[0] == 2u) {
                u32 nodeIndex = 0;
                if (!reader.readBytes(&nodeIndex, sizeof(nodeIndex))) return false;
                recAnimNode = nodeIndex;
                AnimatedNode an{};
                an.skeletonId = unifiedSkelId;
                an.nodeIndex = nodeIndex;
                an.activeClip = initialClipIdx;
                an.rootTransform = rootAdjust;
                scene.registry().emplace<AnimatedNode>(e, std::move(an));
            }
            if (recordSkelMigration) {
                migratedSkelEnts.push_back({localWorld, localMeshId, localMatId, flags[0], flags[1], flags[2], recAnimNode, e});
            }
        }
    }

    reader.close();
    if (!migratedSkelEnts.empty() && bcMigratedSavedBytes >= (4ull << 20)) {
        const glm::vec3 scMin(hdr.sceneMin[0], hdr.sceneMin[1], hdr.sceneMin[2]);
        const glm::vec3 scMax(hdr.sceneMax[0], hdr.sceneMax[1], hdr.sceneMax[2]);
        AETHER_INFO("glTF", "Migrated skeletal .aether pack (v2, saved %.1f MB BC textures across %u BLASes); re-saving slim pack...",
                    static_cast<f64>(bcMigratedSavedBytes) / (1024.0 * 1024.0), hdr.meshCount);
        saveCookedSkeletalPack(gltfPath, scene, static_cast<u32>(texBase), matBase, meshBase,
                               migratedSkelId, migratedSkelEnts, authored, scMin, scMax);
    }
    if (!migratedEnts.empty() && (compactedDeadVertBytes >= (16ull << 20) || bcMigratedSavedBytes >= (4ull << 20))) {
        glm::vec3 scMin( std::numeric_limits<f32>::max());
        glm::vec3 scMax(-std::numeric_limits<f32>::max());
        for (const auto& pe : migratedEnts) {
            const MeshData& mRef = scene.meshes()[meshBase + pe.localMeshId];
            for (int c = 0; c < 8; ++c) {
                glm::vec3 corner(
                    (c & 1) ? mRef.aabbMax.x : mRef.aabbMin.x,
                    (c & 2) ? mRef.aabbMax.y : mRef.aabbMin.y,
                    (c & 4) ? mRef.aabbMax.z : mRef.aabbMin.z
                );
                glm::vec3 wc = glm::vec3(pe.prevWorld * glm::vec4(corner, 1.0f));
                scMin = glm::min(scMin, wc);
                scMax = glm::max(scMax, wc);
            }
        }
        AETHER_INFO("glTF", "Migrated .aether pack (saved %.1f MB BC textures, %.1f MB dead verts across %u BLASes); re-saving slim pack...",
                    static_cast<f64>(bcMigratedSavedBytes) / (1024.0 * 1024.0),
                    static_cast<f64>(compactedDeadVertBytes) / (1024.0 * 1024.0), hdr.meshCount);
        saveCookedPack(gltfPath, scene, static_cast<u32>(texBase), matBase, meshBase,
                       migratedEnts, hdrOff, hdrScale, authored, scMin, scMax);
    }
    if (hasAnyEmissiveMat) {
        scene.rebuildEmissiveLights();
    }
    f64 loadSec = std::chrono::duration<f64>(std::chrono::steady_clock::now() - t0).count();
    AETHER_INFO("glTF", "Loaded cooked .aether pack (v%u) in %.3f s (%u primitives, %llu tris, %u BLASes, %u textures [%.1f MB]) from %s",
                hdr.version, loadSec, hdr.entityCount, static_cast<unsigned long long>(totalTris), hdr.meshCount, hdr.texCount,
                static_cast<f64>(totalTexBytes) / (1024.0 * 1024.0), packPath.string().c_str());
    return true;
}

void saveCookedPack(const std::string& gltfPath, const Scene& scene,
                           u32 texBase, u32 matBase, u32 meshBase,
                           const std::vector<AetherPackEntity>& entities,
                           glm::vec3 offset, f32 uniformScale, bool authored,
                           glm::vec3 sceneMin, glm::vec3 sceneMax) {
    std::error_code ec;
    u64 srcSize = static_cast<u64>(std::filesystem::file_size(gltfPath, ec));
    i64 srcMtime = static_cast<i64>(std::filesystem::last_write_time(gltfPath, ec).time_since_epoch().count());
    if (ec) return;

    std::filesystem::path packPath = cookedPackPathFor(gltfPath, authored);
    {
        std::error_code spEc;
        auto spInfo = std::filesystem::space(packPath.parent_path(), spEc);
        if (!spEc && spInfo.available < (10ull * 1024ull * 1024ull * 1024ull)) {
            // The old street cache is still allocated until atomic replacement.
            // Bound the new file from the actual payload plus metadata and leave
            // at least 2 GiB free. A changed scene can grow or shrink considerably.
            if (!authored || !std::filesystem::exists(packPath,spEc) || spEc) return;
            u64 bytes = sizeof(AetherPackHeader) + entities.size()*sizeof(AetherPackEntity);
            for (auto i=texBase; i<scene.textures().size(); ++i)
                bytes += scene.textures()[i].pixels.size()+scene.textures()[i].name.size()+64;
            for (auto i=matBase; i<scene.materials().size(); ++i)
                bytes += scene.materials()[i].name.size()+sizeof(MaterialGPU)+32;
            for (auto i=meshBase; i<scene.meshes().size(); ++i) {
                const auto& m=scene.meshes()[i];
                bytes += m.name.size()+128+m.vertices.size()*sizeof(VertexGPU)+m.indices.size()*sizeof(u32);
            }
            if (spInfo.available < bytes + (2ull << 30)) return;
        }
    }
    std::filesystem::path tmpPath = packPath;
    tmpPath += ".tmp." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());

    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
    if (!ofs) return;

    const auto& textures = scene.textures();
    const auto& materials = scene.materials();
    const auto& meshes = scene.meshes();

    AetherPackHeader hdr{};
    std::memcpy(hdr.magic, "AETHPACK", 8);
    hdr.version = 1u;
    hdr.authored = authored ? 1u : 0u;
    hdr.srcFileSize = srcSize;
    hdr.srcWriteTimeTicks = srcMtime;
    hdr.offset[0] = offset.x; hdr.offset[1] = offset.y; hdr.offset[2] = offset.z;
    hdr.uniformScale = uniformScale;
    hdr.texCount = static_cast<u32>(textures.size() - texBase);
    hdr.matCount = static_cast<u32>(materials.size() - matBase);
    hdr.meshCount = static_cast<u32>(meshes.size() - meshBase);
    hdr.entityCount = static_cast<u32>(entities.size());
    hdr.sceneMin[0] = sceneMin.x; hdr.sceneMin[1] = sceneMin.y; hdr.sceneMin[2] = sceneMin.z;
    hdr.sceneMax[0] = sceneMax.x; hdr.sceneMax[1] = sceneMax.y; hdr.sceneMax[2] = sceneMax.z;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    for (std::size_t i = texBase; i < textures.size(); ++i) {
        const auto& td = textures[i];
        writeStringBin(ofs, td.name);
        u8 flags[2] = { static_cast<u8>(td.srgb ? 1 : 0), static_cast<u8>(td.format) };
        u64 dataBytes = static_cast<u64>(td.pixels.size());
        ofs.write(reinterpret_cast<const char*>(&td.width), sizeof(td.width));
        ofs.write(reinterpret_cast<const char*>(&td.height), sizeof(td.height));
        ofs.write(reinterpret_cast<const char*>(&td.mipLevels), sizeof(td.mipLevels));
        ofs.write(reinterpret_cast<const char*>(flags), sizeof(flags));
        ofs.write(reinterpret_cast<const char*>(&dataBytes), sizeof(dataBytes));
        if (dataBytes > 0) ofs.write(reinterpret_cast<const char*>(td.pixels.data()), static_cast<std::streamsize>(dataBytes));
    }

    for (std::size_t i = matBase; i < materials.size(); ++i) {
        const auto& m = materials[i];
        writeStringBin(ofs, m.name);
        MaterialGPU g = m.gpu;
        if (g.albedoTex >= static_cast<i32>(texBase)) g.albedoTex -= static_cast<i32>(texBase);
        if (g.normalTex >= static_cast<i32>(texBase)) g.normalTex -= static_cast<i32>(texBase);
        if (g.mrTex >= static_cast<i32>(texBase)) g.mrTex -= static_cast<i32>(texBase);
        if (g.emissiveTex >= static_cast<i32>(texBase)) g.emissiveTex -= static_cast<i32>(texBase);
        ofs.write(reinterpret_cast<const char*>(&g), sizeof(g));
    }

    for (std::size_t i = meshBase; i < meshes.size(); ++i) {
        const auto& mesh = meshes[i];
        writeStringBin(ofs, mesh.name);
        u8 flags[2] = { static_cast<u8>(mesh.dynamic ? 1 : 0), static_cast<u8>(mesh.alphaTested ? 1 : 0) };
        u32 vCount = static_cast<u32>(mesh.vertices.size());
        u32 iCount = static_cast<u32>(mesh.indices.size());
        ofs.write(reinterpret_cast<const char*>(flags), sizeof(flags));
        ofs.write(reinterpret_cast<const char*>(&mesh.aabbMin), sizeof(mesh.aabbMin));
        ofs.write(reinterpret_cast<const char*>(&mesh.aabbMax), sizeof(mesh.aabbMax));
        ofs.write(reinterpret_cast<const char*>(&vCount), sizeof(vCount));
        ofs.write(reinterpret_cast<const char*>(&iCount), sizeof(iCount));
        if (vCount > 0) ofs.write(reinterpret_cast<const char*>(mesh.vertices.data()), static_cast<std::streamsize>(vCount * sizeof(VertexGPU)));
        if (iCount > 0) ofs.write(reinterpret_cast<const char*>(mesh.indices.data()), static_cast<std::streamsize>(iCount * sizeof(u32)));
    }

    if (!entities.empty()) {
        ofs.write(reinterpret_cast<const char*>(entities.data()), static_cast<std::streamsize>(entities.size() * sizeof(AetherPackEntity)));
    }
    ofs.close();
    if (ofs) {
        if (std::filesystem::last_write_time(gltfPath, ec).time_since_epoch().count() != srcMtime || ec) {
            std::filesystem::remove(tmpPath, ec);
            return;
        }
        std::filesystem::rename(tmpPath, packPath, ec);
        if (!ec) {
            f64 mb = static_cast<f64>(std::filesystem::file_size(packPath, ec)) / (1024.0 * 1024.0);
            AETHER_INFO("glTF", "Saved cooked .aether pack (v1, %.1f MB) -> %s", mb, packPath.string().c_str());
        }
    }
    if (!ofs || ec) std::filesystem::remove(tmpPath,ec);
}

void saveCookedSkeletalPack(const std::string& gltfPath, const Scene& scene,
                                   u32 texBase, u32 matBase, u32 meshBase,
                                   u32 unifiedSkelId,
                                   const std::vector<AetherPackSkeletalEntity>& entities,
                                   bool authored, glm::vec3 sceneMin, glm::vec3 sceneMax) {
    std::error_code ec;
    u64 srcSize = static_cast<u64>(std::filesystem::file_size(gltfPath, ec));
    i64 srcMtime = static_cast<i64>(std::filesystem::last_write_time(gltfPath, ec).time_since_epoch().count());
    if (ec) return;

    std::filesystem::path packPath = cookedPackPathFor(gltfPath, authored);
    std::filesystem::path tmpPath = packPath;
    tmpPath += ".tmp";

    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
    if (!ofs) return;

    const auto& textures = scene.textures();
    const auto& materials = scene.materials();
    const auto& meshes = scene.meshes();

    AetherPackHeader hdr{};
    std::memcpy(hdr.magic, "AETHPACK", 8);
    hdr.version = 2u;
    hdr.authored = authored ? 1u : 0u;
    hdr.srcFileSize = srcSize;
    hdr.srcWriteTimeTicks = srcMtime;
    hdr.offset[0] = 0.0f; hdr.offset[1] = 0.0f; hdr.offset[2] = 0.0f;
    hdr.uniformScale = 1.0f;
    hdr.texCount = static_cast<u32>(textures.size() - texBase);
    hdr.matCount = static_cast<u32>(materials.size() - matBase);
    hdr.meshCount = static_cast<u32>(meshes.size() - meshBase);
    hdr.entityCount = static_cast<u32>(entities.size());
    hdr.sceneMin[0] = sceneMin.x; hdr.sceneMin[1] = sceneMin.y; hdr.sceneMin[2] = sceneMin.z;
    hdr.sceneMax[0] = sceneMax.x; hdr.sceneMax[1] = sceneMax.y; hdr.sceneMax[2] = sceneMax.z;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));

    for (std::size_t i = texBase; i < textures.size(); ++i) {
        const auto& td = textures[i];
        writeStringBin(ofs, td.name);
        u8 flags[2] = { static_cast<u8>(td.srgb ? 1 : 0), static_cast<u8>(td.format) };
        u64 dataBytes = static_cast<u64>(td.pixels.size());
        ofs.write(reinterpret_cast<const char*>(&td.width), sizeof(td.width));
        ofs.write(reinterpret_cast<const char*>(&td.height), sizeof(td.height));
        ofs.write(reinterpret_cast<const char*>(&td.mipLevels), sizeof(td.mipLevels));
        ofs.write(reinterpret_cast<const char*>(flags), sizeof(flags));
        ofs.write(reinterpret_cast<const char*>(&dataBytes), sizeof(dataBytes));
        if (dataBytes > 0) ofs.write(reinterpret_cast<const char*>(td.pixels.data()), static_cast<std::streamsize>(dataBytes));
    }

    for (std::size_t i = matBase; i < materials.size(); ++i) {
        const auto& m = materials[i];
        writeStringBin(ofs, m.name);
        MaterialGPU g = m.gpu;
        if (g.albedoTex >= static_cast<i32>(texBase)) g.albedoTex -= static_cast<i32>(texBase);
        if (g.normalTex >= static_cast<i32>(texBase)) g.normalTex -= static_cast<i32>(texBase);
        if (g.mrTex >= static_cast<i32>(texBase)) g.mrTex -= static_cast<i32>(texBase);
        if (g.emissiveTex >= static_cast<i32>(texBase)) g.emissiveTex -= static_cast<i32>(texBase);
        ofs.write(reinterpret_cast<const char*>(&g), sizeof(g));
    }

    for (std::size_t i = meshBase; i < meshes.size(); ++i) {
        const auto& mesh = meshes[i];
        writeStringBin(ofs, mesh.name);
        u8 flags[2] = { static_cast<u8>(mesh.dynamic ? 1 : 0), static_cast<u8>(mesh.alphaTested ? 1 : 0) };
        u32 vCount = static_cast<u32>(mesh.vertices.size());
        u32 iCount = static_cast<u32>(mesh.indices.size());
        ofs.write(reinterpret_cast<const char*>(flags), sizeof(flags));
        ofs.write(reinterpret_cast<const char*>(&mesh.aabbMin), sizeof(mesh.aabbMin));
        ofs.write(reinterpret_cast<const char*>(&mesh.aabbMax), sizeof(mesh.aabbMax));
        ofs.write(reinterpret_cast<const char*>(&vCount), sizeof(vCount));
        ofs.write(reinterpret_cast<const char*>(&iCount), sizeof(iCount));
        if (vCount > 0) ofs.write(reinterpret_cast<const char*>(mesh.vertices.data()), static_cast<std::streamsize>(vCount * sizeof(VertexGPU)));
        if (iCount > 0) ofs.write(reinterpret_cast<const char*>(mesh.indices.data()), static_cast<std::streamsize>(iCount * sizeof(u32)));
    }

    const u32 hasSkel = (unifiedSkelId < scene.skeletons().size()) ? 1u : 0u;
    ofs.write(reinterpret_cast<const char*>(&hasSkel), sizeof(hasSkel));
    if (hasSkel != 0u) {
        const auto& skel = scene.skeletons()[unifiedSkelId];
        writeStringBin(ofs, skel.name);
        u32 jCount = static_cast<u32>(skel.joints.size());
        ofs.write(reinterpret_cast<const char*>(&jCount), sizeof(jCount));
        for (const auto& j : skel.joints) {
            writeStringBin(ofs, j.name);
            ofs.write(reinterpret_cast<const char*>(&j.parentIndex), sizeof(j.parentIndex));
            ofs.write(reinterpret_cast<const char*>(&j.bindTranslation), sizeof(j.bindTranslation));
            ofs.write(reinterpret_cast<const char*>(&j.bindRotation), sizeof(j.bindRotation));
            ofs.write(reinterpret_cast<const char*>(&j.bindScale), sizeof(j.bindScale));
            ofs.write(reinterpret_cast<const char*>(&j.inverseBindMatrix), sizeof(j.inverseBindMatrix));
        }
        u32 clipCount = static_cast<u32>(skel.clips.size());
        ofs.write(reinterpret_cast<const char*>(&clipCount), sizeof(clipCount));
        for (const auto& clip : skel.clips) {
            writeStringBin(ofs, clip.name);
            ofs.write(reinterpret_cast<const char*>(&clip.duration), sizeof(clip.duration));
            u32 chCount = static_cast<u32>(clip.channels.size());
            ofs.write(reinterpret_cast<const char*>(&chCount), sizeof(chCount));
            for (const auto& ch : clip.channels) {
                u8 meta[2] = { static_cast<u8>(ch.path), static_cast<u8>(ch.interp) };
                u32 tCount = static_cast<u32>(ch.times.size());
                u32 v3Count = static_cast<u32>(ch.vec3Values.size());
                u32 qCount = static_cast<u32>(ch.quatValues.size());
                ofs.write(reinterpret_cast<const char*>(&ch.targetJoint), sizeof(ch.targetJoint));
                ofs.write(reinterpret_cast<const char*>(meta), sizeof(meta));
                ofs.write(reinterpret_cast<const char*>(&tCount), sizeof(tCount));
                ofs.write(reinterpret_cast<const char*>(&v3Count), sizeof(v3Count));
                ofs.write(reinterpret_cast<const char*>(&qCount), sizeof(qCount));
                if (tCount > 0) ofs.write(reinterpret_cast<const char*>(ch.times.data()), static_cast<std::streamsize>(tCount * sizeof(f32)));
                if (v3Count > 0) ofs.write(reinterpret_cast<const char*>(ch.vec3Values.data()), static_cast<std::streamsize>(v3Count * sizeof(glm::vec3)));
                if (qCount > 0) ofs.write(reinterpret_cast<const char*>(ch.quatValues.data()), static_cast<std::streamsize>(qCount * sizeof(glm::quat)));
            }
        }
    }

    for (const auto& pe : entities) {
        u8 flags[3] = { pe.kind, pe.castShadows, pe.visible };
        ofs.write(reinterpret_cast<const char*>(&pe.localWorld), sizeof(pe.localWorld));
        ofs.write(reinterpret_cast<const char*>(&pe.localMeshId), sizeof(pe.localMeshId));
        ofs.write(reinterpret_cast<const char*>(&pe.localMatId), sizeof(pe.localMatId));
        ofs.write(reinterpret_cast<const char*>(flags), sizeof(flags));
        if (pe.kind == 1u && scene.registry().has<SkinnedMesh>(pe.entity)) {
            const auto& sk = scene.registry().get<SkinnedMesh>(pe.entity);
            u32 jnmCount = static_cast<u32>(sk.jointNodeMap.size());
            u32 ibmCount = static_cast<u32>(sk.inverseBindMats.size());
            u32 vCount = static_cast<u32>(sk.joints.size());
            ofs.write(reinterpret_cast<const char*>(&sk.invMeshWorldBind), sizeof(sk.invMeshWorldBind));
            ofs.write(reinterpret_cast<const char*>(&jnmCount), sizeof(jnmCount));
            ofs.write(reinterpret_cast<const char*>(&ibmCount), sizeof(ibmCount));
            ofs.write(reinterpret_cast<const char*>(&vCount), sizeof(vCount));
            if (jnmCount > 0) ofs.write(reinterpret_cast<const char*>(sk.jointNodeMap.data()), static_cast<std::streamsize>(jnmCount * sizeof(u32)));
            if (ibmCount > 0) ofs.write(reinterpret_cast<const char*>(sk.inverseBindMats.data()), static_cast<std::streamsize>(ibmCount * sizeof(glm::mat4)));
            if (vCount > 0) ofs.write(reinterpret_cast<const char*>(sk.joints.data()), static_cast<std::streamsize>(vCount * sizeof(glm::uvec4)));
            if (vCount > 0) ofs.write(reinterpret_cast<const char*>(sk.weights.data()), static_cast<std::streamsize>(vCount * sizeof(glm::vec4)));
        } else if (pe.kind == 2u) {
            ofs.write(reinterpret_cast<const char*>(&pe.animNodeIndex), sizeof(pe.animNodeIndex));
        }
    }

    ofs.close();
    if (ofs) {
        std::filesystem::rename(tmpPath, packPath, ec);
        if (!ec) {
            f64 mb = static_cast<f64>(std::filesystem::file_size(packPath, ec)) / (1024.0 * 1024.0);
            AETHER_INFO("glTF", "Saved cooked skeletal .aether pack (v2, %.1f MB) -> %s", mb, packPath.string().c_str());
        }
    }
}

} // namespace aether
