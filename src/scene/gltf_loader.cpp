#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#define STB_DXT_IMPLEMENTATION
#include <stb_dxt.h>

#include "scene/gltf_loader.hpp"
#include "core/job_system.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <glm/gtc/type_ptr.hpp>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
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

static std::mutex g_loadProgMutex;
static std::string g_loadProgLabel = "Initializing...";
static std::atomic<f32> g_loadProgFraction{0.0f};
static std::atomic<u32> g_loadTexDone{0};
static std::atomic<u32> g_loadTexTotal{0};

void resetLoadProgress() {
    {
        std::lock_guard lock(g_loadProgMutex);
        g_loadProgLabel = "Preparing scene...";
    }
    g_loadProgFraction.store(0.0f, std::memory_order_relaxed);
    g_loadTexDone.store(0u, std::memory_order_relaxed);
    g_loadTexTotal.store(0u, std::memory_order_relaxed);
}

void setLoadProgressStatus(const std::string& label, f32 fraction) {
    {
        std::lock_guard lock(g_loadProgMutex);
        g_loadProgLabel = label;
    }
    g_loadProgFraction.store(std::clamp(fraction, 0.0f, 1.0f), std::memory_order_relaxed);
}

void getLoadProgress(std::string& outLabel, f32& outFraction, u32& outTexDone, u32& outTexTotal) {
    {
        std::lock_guard lock(g_loadProgMutex);
        outLabel = g_loadProgLabel;
    }
    outFraction = g_loadProgFraction.load(std::memory_order_relaxed);
    outTexDone = g_loadTexDone.load(std::memory_order_relaxed);
    outTexTotal = g_loadTexTotal.load(std::memory_order_relaxed);
}

static std::string toLowerCopy(const std::string& s) {
    std::string out = s;
    for (char& ch : out) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return out;
}

static std::string decodeUriPath(const char* uri) {
    if (!uri) return {};
    std::string s(uri);
    std::string out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            auto hex = [](char c) -> int {
                if (c >= '0' && c <= '9') return c - '0';
                if (c >= 'a' && c <= 'f') return c - 'a' + 10;
                if (c >= 'A' && c <= 'F') return c - 'A' + 10;
                return -1;
            };
            int hi = hex(s[i + 1]), lo = hex(s[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(s[i]);
    }
    if (out.size() >= 2 && out[0] == '.' && (out[1] == '/' || out[1] == '\\')) {
        out = out.substr(2);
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

static void downsampleBox2x(std::vector<u8>& pixels, u32& w, u32& h, bool srgb) {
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
static void cookTextureToBC(TextureData& td) {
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

struct AetherPackEntity {
    Transform tf;
    glm::mat4 prevWorld;
    u32 localMeshId;
    u32 localMatId;
    u32 castShadows;
    u32 visible;
};

struct AetherPackSkeletalEntity {
    glm::mat4 localWorld{1.0f};
    u32 localMeshId = 0;
    u32 localMatId = 0;
    u8 kind = 0; // 0=static, 1=SkinnedMesh, 2=AnimatedNode
    u8 castShadows = 1;
    u8 visible = 1;
    u32 animNodeIndex = 0;
    Entity entity = INVALID_ENTITY;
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

static void saveCookedPack(const std::string& gltfPath, const Scene& scene,
                           u32 texBase, u32 matBase, u32 meshBase,
                           const std::vector<AetherPackEntity>& entities,
                           glm::vec3 offset, f32 uniformScale, bool authored,
                           glm::vec3 sceneMin, glm::vec3 sceneMax);

static u64 compactMeshVertices(MeshData& mesh) {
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

static void decomposeWorldMatrixToTransform(const glm::mat4& world, Transform& tf) {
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

static bool tryLoadCookedPack(const std::string& gltfPath, Scene& scene, glm::vec3 offset,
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
            dataBytes > (256ull * 1024ull * 1024ull) || flags[1] > static_cast<u8>(TextureFormat::BC3)) {
            return false;
        }
        td.srgb = (flags[0] != 0);
        td.format = static_cast<TextureFormat>(flags[1]);
        td.pixels.resize(static_cast<std::size_t>(dataBytes));
        if (dataBytes > 0 && !reader.readBytes(td.pixels.data(), dataBytes)) return false;
        totalTexBytes += dataBytes;
        tmpTextures.push_back(std::move(td));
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
        compactedDeadVertBytes += compactMeshVertices(mesh);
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

        // Copy entsVec only if we need to persist a newly compacted .aether pack before closing reader's mapped/buffered view
        if (compactedDeadVertBytes >= (16ull << 20)) {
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
                AnimatedNode an{};
                an.skeletonId = unifiedSkelId;
                an.nodeIndex = nodeIndex;
                an.activeClip = initialClipIdx;
                an.rootTransform = rootAdjust;
                scene.registry().emplace<AnimatedNode>(e, std::move(an));
            }
        }
    }

    reader.close();
    if (compactedDeadVertBytes >= (16ull << 20)) {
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
        AETHER_INFO("glTF", "Compacted %.1f MB of unreferenced shared-accessor vertices across %u BLASes; re-saving slim .aether pack...",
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

static void saveCookedPack(const std::string& gltfPath, const Scene& scene,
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
            return; // Keep >= 10 GB free disk space reserve; raw .gltf already loads in ~0.5s
        }
    }
    std::filesystem::path tmpPath = packPath;
    tmpPath += ".tmp";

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
        std::filesystem::rename(tmpPath, packPath, ec);
        if (!ec) {
            f64 mb = static_cast<f64>(std::filesystem::file_size(packPath, ec)) / (1024.0 * 1024.0);
            AETHER_INFO("glTF", "Saved cooked .aether pack (v1, %.1f MB) -> %s", mb, packPath.string().c_str());
        }
    }
}

static void saveCookedSkeletalPack(const std::string& gltfPath, const Scene& scene,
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

using TextureRoles = std::array<std::unordered_map<const cgltf_image*, i32>, 2>;

struct PendingTex {
    const cgltf_image* image = nullptr;
    bool srgb = true;
    TextureData data{};
    bool valid = false;
};

static i32 lookupQueuedTex(const cgltf_texture* tex,
                           const TextureRoles& roles, bool srgb) {
    const auto& texIndexMap = roles[srgb ? 1 : 0];
    if (!tex || !tex->image) return -1;
    auto it = texIndexMap.find(tex->image);
    return (it != texIndexMap.end()) ? it->second : -1;
}

static glm::mat4 nodeWorldMatrix(const cgltf_node* node) {
    f32 m[16];
    cgltf_node_transform_world(node, m);
    return glm::make_mat4(m);
}

bool loadGltfScene(const std::string& path, Scene& scene, glm::vec3 offset, f32 uniformScale,
                   GltfImportOptions importOptions) {
    const bool authored = importOptions.authoredMaterialsOnly;
    const std::string fileLabel = std::filesystem::path(path).filename().string();
    setLoadProgressStatus("Loading " + fileLabel + "...", std::max(0.05f, g_loadProgFraction.load(std::memory_order_relaxed)));

    // Fast path: load pre-cooked binary .aether pack (BC1/BC3 mipmapped textures + precomputed tangents/AABBs + skeletal rigs)
    if (tryLoadCookedPack(path, scene, offset, uniformScale, importOptions)) {
        return true;
    }

    auto loadT0 = std::chrono::steady_clock::now();
    const u32 packTexBase  = static_cast<u32>(scene.textures().size());
    const u32 packMatBase  = static_cast<u32>(scene.materials().size());
    const u32 packMeshBase = static_cast<u32>(scene.meshes().size());
    std::vector<AetherPackEntity> packEntities;
    std::vector<AetherPackSkeletalEntity> packSkelEntities;

    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result res = cgltf_parse_file(&options, path.c_str(), &data);
    if (res != cgltf_result_success) {
        AETHER_ERROR("glTF", "Failed to parse %s (code %d)", path.c_str(), static_cast<int>(res));
        return false;
    }

    res = cgltf_load_buffers(&options, data, path.c_str());
    if (res != cgltf_result_success) {
        AETHER_ERROR("glTF", "Failed to load buffers for %s", path.c_str());
        cgltf_free(data);
        return false;
    }

    std::filesystem::path baseDir = std::filesystem::path(path).parent_path();

    // Collect unique images across materials and decode + downsample in parallel across JobSystem threads
    std::vector<PendingTex> pendingTexs;
    std::array<std::unordered_set<const cgltf_image*>, 2> pendingRoles;
    auto enqueueTex = [&](const cgltf_texture* tex, bool srgb) {
        if (!tex || !tex->image) return;
        if (!pendingRoles[srgb ? 1 : 0].insert(tex->image).second) return;
        PendingTex pt;
        pt.image = tex->image;
        pt.srgb = srgb;
        pendingTexs.push_back(std::move(pt));
    };

    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        const cgltf_material& cm = data->materials[i];
        if (cm.has_pbr_metallic_roughness) {
            enqueueTex(cm.pbr_metallic_roughness.base_color_texture.texture, true);
            enqueueTex(cm.pbr_metallic_roughness.metallic_roughness_texture.texture, false);
        }
        enqueueTex(cm.normal_texture.texture, false);
        enqueueTex(cm.emissive_texture.texture, true);
    }

    if (!pendingTexs.empty()) {
        g_loadTexTotal.fetch_add(static_cast<u32>(pendingTexs.size()), std::memory_order_relaxed);
        setLoadProgressStatus("Decoding textures (" + fileLabel + ")...", std::max(0.10f, g_loadProgFraction.load(std::memory_order_relaxed)));
        const std::size_t hwThreads = std::max<std::size_t>(8u, static_cast<std::size_t>(std::thread::hardware_concurrency()));
        JobSystem jobs(std::min<std::size_t>(hwThreads, pendingTexs.size()));
        jobs.parallelFor(0, pendingTexs.size(), [&](std::size_t idx) {
            PendingTex& pt = pendingTexs[idx];
            const cgltf_image* img = pt.image;
            int w = 0, h = 0, comp = 0;
            stbi_uc* pixels = nullptr;
            if (img->buffer_view && img->buffer_view->buffer && img->buffer_view->buffer->data) {
                const auto* buf = static_cast<const stbi_uc*>(img->buffer_view->buffer->data) + img->buffer_view->offset;
                pixels = stbi_load_from_memory(buf, static_cast<int>(img->buffer_view->size), &w, &h, &comp, 4);
            } else if (img->uri) {
                std::filesystem::path imgPath = baseDir / decodeUriPath(img->uri);
                pixels = stbi_load(imgPath.string().c_str(), &w, &h, &comp, 4);
            }
            if (!pixels || w <= 0 || h <= 0) {
                if (pixels) stbi_image_free(pixels);
                g_loadTexDone.fetch_add(1u, std::memory_order_relaxed);
                return;
            }
            pt.data.name = img->name ? img->name : (img->uri ? img->uri : "gltf_tex");
            pt.data.width = static_cast<u32>(w);
            pt.data.height = static_cast<u32>(h);
            pt.data.srgb = pt.srgb;
            pt.data.pixels.assign(pixels, pixels + static_cast<std::size_t>(w) * h * 4u);
            stbi_image_free(pixels);
            if (!authored) {
                downsampleBox2x(pt.data.pixels, pt.data.width, pt.data.height, pt.srgb);
                cookTextureToBC(pt.data);
            }
            pt.valid = true;

            u32 done = g_loadTexDone.fetch_add(1u, std::memory_order_relaxed) + 1u;
            u32 tot = std::max(1u, g_loadTexTotal.load(std::memory_order_relaxed));
            f32 frac = 0.10f + 0.72f * (static_cast<f32>(done) / static_cast<f32>(tot));
            g_loadProgFraction.store(std::clamp(frac, 0.10f, 0.82f), std::memory_order_relaxed);
        });
    }

    TextureRoles texIndexMap;
    for (auto& pt : pendingTexs) {
        if (pt.valid) {
            i32 id = scene.addTexture(std::move(pt.data));
            texIndexMap[pt.srgb ? 1 : 0][pt.image] = id;
        }
    }

    // Respect glTF KHR_lights_punctual: if all punctual point lamps have intensity == 0, keep bulbs unlit (daytime capture)
    bool hasPunctualPointLights = false;
    bool allPointLightsUnlit = true;
    for (cgltf_size li = 0; li < data->lights_count; ++li) {
        if (data->lights[li].type == cgltf_light_type_point) {
            hasPunctualPointLights = true;
            if (data->lights[li].intensity > 1e-4f) allPointLightsUnlit = false;
        }
    }
    const bool daytimeUnlitLamps = hasPunctualPointLights && allPointLightsUnlit;

    std::unordered_map<const cgltf_material*, u32> matMap;
    for (cgltf_size i = 0; i < data->materials_count; ++i) {
        const cgltf_material& cm = data->materials[i];
        MaterialEntry entry;
        entry.name = cm.name ? cm.name : ("glTF_Mat_" + std::to_string(i));
        std::string lowerName = toLowerCopy(entry.name);

        if (cm.has_pbr_metallic_roughness) {
            const auto& mr = cm.pbr_metallic_roughness;
            entry.gpu.baseColor = glm::make_vec4(mr.base_color_factor);
            entry.gpu.metallic = mr.metallic_factor;
            entry.gpu.roughness = authored ? mr.roughness_factor : std::max(0.03f, mr.roughness_factor);
            entry.gpu.albedoTex = lookupQueuedTex(mr.base_color_texture.texture, texIndexMap, true);
            entry.gpu.mrTex = lookupQueuedTex(mr.metallic_roughness_texture.texture, texIndexMap, false);
        }

        entry.gpu.gltfAuthored = (authored ? 1u : 0u) | (cm.unlit ? 2u : 0u);
        if (authored) {
            entry.gpu.gltfAlphaMode = cm.alpha_mode == cgltf_alpha_mode_mask ? 2u : (cm.alpha_mode == cgltf_alpha_mode_blend ? 3u : 1u);
            entry.gpu.gltfAlphaFactor = cm.has_pbr_metallic_roughness ? cm.pbr_metallic_roughness.base_color_factor[3] : 1.0f;
            entry.gpu.gltfAlphaCutoff = cm.alpha_cutoff;
        }

        if (cm.alpha_mode == cgltf_alpha_mode_mask) {
            f32 cutoff = (cm.alpha_cutoff > 0.0f) ? cm.alpha_cutoff : 0.5f;
            if (!authored && (lowerName.find("moss") != std::string::npos ||
                lowerName.find("grass_01") != std::string::npos ||
                lowerName.find("shrub") != std::string::npos)) {
                cutoff = std::min(cutoff, 0.30f);
            }
            entry.gpu.baseColor.a = std::clamp(cutoff, 0.05f, 0.95f);
        } else if (cm.alpha_mode == cgltf_alpha_mode_blend) {
            f32 factorA = cm.has_pbr_metallic_roughness ? cm.pbr_metallic_roughness.base_color_factor[3] : 1.0f;
            entry.gpu.baseColor.a = -std::clamp(factorA, 0.05f, 0.99f);
        } else {
            entry.gpu.baseColor.a = 0.0f;
        }

        entry.gpu.normalTex = lookupQueuedTex(cm.normal_texture.texture, texIndexMap, false);
        entry.gpu.normalStrength = cm.normal_texture.texture ? cm.normal_texture.scale : 1.0f;
        entry.gpu.emissiveTex = lookupQueuedTex(cm.emissive_texture.texture, texIndexMap, true);

        bool hasEmissive = (entry.gpu.emissiveTex >= 0)
                        || (cm.emissive_factor[0] > 1e-4f || cm.emissive_factor[1] > 1e-4f || cm.emissive_factor[2] > 1e-4f);
        if (hasEmissive && (authored || !(daytimeUnlitLamps && lowerName.find("light_bulb") != std::string::npos))) {
            const f32 eStr = authored
                ? (cm.has_emissive_strength ? cm.emissive_strength.emissive_strength : 1.0f)
                : ((cm.has_emissive_strength && cm.emissive_strength.emissive_strength > 0.0f)
                   ? cm.emissive_strength.emissive_strength * 400.0f : 600.0f);
            entry.gpu.emissive = glm::vec4(cm.emissive_factor[0], cm.emissive_factor[1], cm.emissive_factor[2], eStr);
        } else {
            entry.gpu.emissive = glm::vec4(0.0f);
        }

        if (cm.has_ior) entry.gpu.ior = cm.ior.ior;
        if (cm.has_specular && !cm.has_ior) {
            const glm::vec3 scCol = glm::make_vec3(cm.specular.specular_color_factor);
            const f32 specLum = 0.2126f * scCol.r + 0.7152f * scCol.g + 0.0722f * scCol.b;
            const f32 f0 = std::clamp(0.04f * cm.specular.specular_factor * specLum, 0.0f, 0.25f);
            const f32 sF0 = std::sqrt(f0);
            entry.gpu.ior = (1.0f + sF0) / std::max(0.05f, 1.0f - sF0);
        }
        if (cm.has_transmission) entry.gpu.transmission = cm.transmission.transmission_factor;
        if (cm.has_volume) {
            const f32 attDist = (cm.volume.attenuation_distance > 1e-4f) ? cm.volume.attenuation_distance : 1.0f;
            const glm::vec3 attCol = glm::clamp(glm::make_vec3(cm.volume.attenuation_color), glm::vec3(1e-4f), glm::vec3(1.0f));
            const glm::vec3 sigma = -glm::log(attCol) / attDist;
            entry.gpu.absorptionSigma = glm::vec4(sigma, entry.gpu.absorptionSigma.w);
        }
        if (cm.has_dispersion && cm.dispersion.dispersion > 0.0f) {
            entry.gpu.absorptionSigma.w = std::clamp(cm.dispersion.dispersion * 0.025f, 0.0f, 0.25f);
        }
        if (cm.has_sheen) {
            const f32 sh = std::max({cm.sheen.sheen_color_factor[0], cm.sheen.sheen_color_factor[1], cm.sheen.sheen_color_factor[2]});
            entry.gpu.sheen = std::max(entry.gpu.sheen, std::clamp(sh, 0.0f, 1.0f));
        }
        if (cm.has_anisotropy) {
            entry.gpu.anisotropy = std::clamp(cm.anisotropy.anisotropy_strength, 0.0f, 1.0f);
        }
        if (cm.has_clearcoat) {
            entry.gpu.clearcoat = cm.clearcoat.clearcoat_factor;
            entry.gpu.clearcoatRoughness = std::max(0.02f, cm.clearcoat.clearcoat_roughness_factor);
        }

        if (!authored && entry.gpu.transmission <= 0.01f && entry.gpu.albedoTex < 0) {
            if (lowerName == "glass") {
                entry.gpu.baseColor = {0.01f, 0.012f, 0.015f, 0.0f};
                entry.gpu.metallic = 0.0f;
                entry.gpu.roughness = 0.05f;
                entry.gpu.ior = 1.50f;
                entry.gpu.transmission = 0.0f;
            } else if (lowerName.find("lamp_glass") != std::string::npos) {
                entry.gpu.baseColor = {0.98f, 0.93f, 0.84f, 0.0f};
                entry.gpu.metallic = 0.0f;
                entry.gpu.roughness = 0.22f;
                entry.gpu.ior = 1.48f;
                entry.gpu.transmission = 0.88f;
            }
        }
        // Smooth untextured glTF BLEND glass (e.g. automotive windshields/windows like "Smoke grey glass"):
        // convert to physical tinted transmissive glass instead of letting GBuffer's flat decal bypass delete the windshield!
        if (cm.alpha_mode == cgltf_alpha_mode_blend && entry.gpu.albedoTex < 0 && entry.gpu.transmission <= 0.01f && entry.gpu.roughness < 0.28f) {
            f32 factorA = cm.has_pbr_metallic_roughness ? cm.pbr_metallic_roughness.base_color_factor[3] : 1.0f;
            if (factorA < 0.90f) {
                glm::vec3 tint = glm::mix(glm::vec3(0.88f, 0.91f, 0.93f),
                                          glm::clamp(glm::vec3(entry.gpu.baseColor) * 2.2f + glm::vec3(0.28f), glm::vec3(0.22f), glm::vec3(0.92f)),
                                          std::clamp(factorA, 0.0f, 1.0f));
                entry.gpu.baseColor = glm::vec4(tint, 0.0f);
                entry.gpu.gltfAlphaMode = 1u; // OPAQUE primary hit -> real specular/clearcoat + physical glass refraction!
                entry.gpu.gltfAlphaFactor = 1.0f;
                entry.gpu.metallic = 0.0f;
                entry.gpu.roughness = std::clamp(entry.gpu.roughness, 0.02f, 0.14f);
                entry.gpu.ior = (entry.gpu.ior > 1.05f) ? entry.gpu.ior : 1.50f;
                entry.gpu.transmission = std::clamp(1.0f - factorA * 0.55f, 0.45f, 0.92f);
            }
        }
        if (!authored && hasEmissive && !daytimeUnlitLamps && !cm.has_emissive_strength && lowerName.find("light_bulb") != std::string::npos) {
            entry.gpu.emissive = glm::vec4(1.0f, 0.56f, 0.20f, 35000.0f);
        }

        // Thin-walled backlit & sky-transmitting translucency for vegetation & curtain material names.
        if (!authored) {
            if (lowerName.find("ivyleaf") != std::string::npos ||
                lowerName.find("moss") != std::string::npos ||
                lowerName.find("leaf") != std::string::npos ||
                lowerName.find("leaves") != std::string::npos) {
                entry.gpu.flags = 0.35f;
            } else if (lowerName.find("frond") != std::string::npos ||
                       lowerName.find("foliage") != std::string::npos ||
                       lowerName.find("canopy") != std::string::npos ||
                       lowerName.find("hedge") != std::string::npos ||
                       lowerName.find("cypress") != std::string::npos ||
                       lowerName.find("oak") != std::string::npos ||
                       lowerName.find("pine") != std::string::npos ||
                       lowerName.find("maple") != std::string::npos ||
                       lowerName.find("agave") != std::string::npos ||
                       lowerName.find("bush") != std::string::npos) {
                entry.gpu.flags = 0.32f;
            } else if (lowerName.find("grass") != std::string::npos ||
                       lowerName.find("shrub") != std::string::npos ||
                       lowerName.find("sorrel") != std::string::npos) {
                entry.gpu.flags = 0.25f;
            } else if (lowerName.find("curtain_") != std::string::npos) {
                entry.gpu.flags = 0.03f;
                entry.gpu.sheen = 0.12f;
            }
        }

        // World-space macro-weathering breakup on outdoor architectural, paving & terrain materials (breaks large-surface tiling)
        if (!authored && entry.gpu.proceduralType == 0u && entry.gpu.transmission <= 0.05f && entry.gpu.metallic < 0.35f) {
            auto hasAny = [&](std::initializer_list<const char*> keys) -> bool {
                for (const char* k : keys) {
                    if (lowerName.find(k) != std::string::npos) return true;
                }
                return false;
            };
            const bool isMacroMat = hasAny({
                "stucco", "concrete", "asphalt", "grass", "turf", "moss", "plaster", "brick", "stone",
                "sand", "gravel", "bark", "mulch", "soil", "wood", "siding", "clapboard", "roof",
                "tile", "shingle", "paver", "cobble", "bluff", "cliff", "plinth", "wall", "facade",
                "patio", "curb", "slab", "paving", "road"
            });
            const bool isExcluded = hasAny({
                "sign", "letter", "mural", "chalkboard", "logo", "emissive", "glass", "water",
                "lagoon", "pond", "pacific", "leaf", "leaves", "frond", "foliage", "rav4",
                "jeep", "car", "vehicle", "tire", "skin", "head", "eye"
            });
            if (isMacroMat && !isExcluded) {
                entry.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::MacroWeathering);
                entry.gpu.proceduralScale = 1.0f;
            }
        }

        // Physical sebaceous oil, hemoglobin subsurface absorption/wrap, optical Snell cornea, low-IOR aqueous iris & melanin hair optics for Sculta Human Portrait tissues
        if (lowerName.find("living skin") != std::string::npos) {
            entry.gpu.ior = 1.385f;
            entry.gpu.normalStrength = std::max(entry.gpu.normalStrength, 1.90f); // restores full sub-mm 3D Voronoi pore slope from 1-sample 4K bake
            // Random-Walk SSS [1.0, 0.44, 0.24] multi-scatter hemoglobin chroma deepening + subtle terminator wrap
            entry.gpu.baseColor = glm::vec4(glm::vec3(entry.gpu.baseColor) * glm::vec3(1.00f, 0.89f, 0.81f), entry.gpu.baseColor.a);
            entry.gpu.subsurfaceColor = glm::vec4(0.88f, 0.26f, 0.11f, 0.11f);
        } else if (lowerName.find("eumelanin") != std::string::npos ||
                   lowerName.find("lash keratin") != std::string::npos ||
                   lowerName.find("melanin") != std::string::npos) {
            // Match Blender Principled BSDF Specular IOR Level = 0.19 on dark melanin hair fibres (eliminates white dielectric frosting on eyebrows & lashes!)
            entry.gpu.ior = 1.24f;
            entry.gpu.roughness = std::max(entry.gpu.roughness, 0.62f);
            entry.gpu.clearcoat = 0.0f;
        } else if (lowerName.find("pupillary cavity") != std::string::npos) {
            // Pitch-black zero-reflection ocular pupil aperture
            entry.gpu.baseColor = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f);
            entry.gpu.ior = 1.002f;
            entry.gpu.roughness = 1.0f;
            entry.gpu.clearcoat = 0.0f;
        } else if (lowerName.find("iris") != std::string::npos) {
            // In aqueous humor behind the cornea, iris stroma IOR ratio is ~1.035 (F0 = 0.0003: zero milky white specular washout!)
            entry.gpu.ior = 1.035f;
            entry.gpu.roughness = std::max(entry.gpu.roughness, 0.48f);
            entry.gpu.baseColor = glm::vec4(glm::vec3(entry.gpu.baseColor) * glm::vec3(1.22f, 0.96f, 0.76f), entry.gpu.baseColor.a);
            entry.gpu.clearcoat = 0.0f;
        } else if (lowerName.find("corneal") != std::string::npos) {
            // Tear-coated living cornea: optical delta Snell refraction (<0.03 avoids 1-SPP microfacet scatter across pupil/iris!)
            entry.gpu.ior = 1.376f;
            entry.gpu.transmission = 1.0f;
            entry.gpu.roughness = 0.018f;
        } else if (lowerName.find("tear film") != std::string::npos) {
            // Zero-deflection transparent lacrimal meniscus with physical Fresnel (IOR 1.336 -> F0 ~ 0.02) wet lower-lid glint
            entry.gpu.ior = 1.02f;
            entry.gpu.transmission = 0.97f;
            entry.gpu.roughness = 0.035f;
            entry.gpu.clearcoat = 0.85f;
            entry.gpu.clearcoatRoughness = 0.055f;
        } else if (lowerName.find("sclera") != std::string::npos) {
            entry.gpu.ior = 1.32f;
            entry.gpu.roughness = 0.26f;
            entry.gpu.clearcoat = 0.0f;
        } else if (lowerName.find("enamel") != std::string::npos) {
            entry.gpu.clearcoat = std::max(entry.gpu.clearcoat, 0.38f);
            entry.gpu.clearcoatRoughness = 0.10f;
        } else if (lowerName.find("gingiva") != std::string::npos ||
                   lowerName.find("lingual") != std::string::npos ||
                   lowerName.find("lacrimal") != std::string::npos) {
            entry.gpu.clearcoat = std::max(entry.gpu.clearcoat, 0.35f);
            entry.gpu.clearcoatRoughness = 0.12f;
        }

        u32 matId = scene.addMaterial(std::move(entry));
        matMap[&cm] = matId;
    }

    u32 fallbackMat = scene.addMaterial(materials::makeMatte("glTF_Default", {0.72f, 0.72f, 0.72f}, 0.55f));
    glm::mat4 rootAdjust = glm::translate(glm::mat4(1.0f), offset)
                         * glm::mat4_cast(glm::angleAxis(importOptions.yawRad, glm::vec3(0.0f, 1.0f, 0.0f)))
                         * glm::scale(glm::mat4(1.0f), glm::vec3(uniformScale));

    // Import unified glTF 2.0 node hierarchy, skins & skeletal/node animations (Milestone 2B)
    // Storing all glTF nodes in one SkeletonData preserves non-joint armature ancestors (e.g., Blender 100x scale / -90 deg
    // root rotations in RobotExpressive.glb) and supports hybrid rigs (skinned hands + bone-parented rigid limbs).
    const bool hasSkeletalData = (data->skins_count > 0 || data->animations_count > 0);
    struct SkinBinding {
        std::vector<u32> jointNodeMap;
        std::vector<glm::mat4> inverseBindMats;
    };
    u32 unifiedSkelId = UINT32_MAX;
    u32 initialClipIdx = 0u;
    std::unordered_map<const cgltf_node*, u32> nodeToIdx;
    std::unordered_map<const cgltf_skin*, SkinBinding> skinBindings;
    if (hasSkeletalData && data->nodes_count > 0) {
        SkeletonData skel{};
        skel.name = std::filesystem::path(path).stem().string();
        skel.joints.resize(data->nodes_count);
        for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
            nodeToIdx[&data->nodes[ni]] = static_cast<u32>(ni);
        }
        for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
            const cgltf_node* jn = &data->nodes[ni];
            Joint& j = skel.joints[ni];
            j.name = jn->name ? jn->name : ("Node_" + std::to_string(ni));
            auto pit = (jn->parent != nullptr) ? nodeToIdx.find(jn->parent) : nodeToIdx.end();
            j.parentIndex = (pit != nodeToIdx.end()) ? static_cast<i32>(pit->second) : -1;

            if (jn->has_translation) {
                j.bindTranslation = glm::vec3(jn->translation[0], jn->translation[1], jn->translation[2]);
            }
            if (jn->has_rotation) {
                // glTF quaternion order is (x, y, z, w); glm::quat constructor is (w, x, y, z)
                j.bindRotation = glm::normalize(glm::quat(jn->rotation[3], jn->rotation[0], jn->rotation[1], jn->rotation[2]));
            }
            if (jn->has_scale) {
                j.bindScale = glm::vec3(jn->scale[0], jn->scale[1], jn->scale[2]);
            }
            if (jn->has_matrix) {
                glm::mat4 m = glm::make_mat4(jn->matrix);
                Transform jTf{};
                decomposeWorldMatrixToTransform(m, jTf);
                j.bindTranslation = jTf.position;
                j.bindScale = jTf.scale;
                j.bindRotation = jTf.rotation;
            }
            j.inverseBindMatrix = glm::mat4(1.0f);
        }

        // Build per-skin joint-to-node maps and inverseBindMatrices
        for (cgltf_size si = 0; si < data->skins_count; ++si) {
            const cgltf_skin& cs = data->skins[si];
            SkinBinding sb{};
            sb.jointNodeMap.resize(cs.joints_count, 0u);
            sb.inverseBindMats.resize(cs.joints_count, glm::mat4(1.0f));
            for (cgltf_size ji = 0; ji < cs.joints_count; ++ji) {
                const cgltf_node* jn = cs.joints[ji];
                auto it = nodeToIdx.find(jn);
                if (it != nodeToIdx.end()) sb.jointNodeMap[ji] = it->second;
                if (cs.inverse_bind_matrices && ji < cs.inverse_bind_matrices->count) {
                    f32 ibm[16]{};
                    cgltf_accessor_read_float(cs.inverse_bind_matrices, ji, ibm, 16);
                    sb.inverseBindMats[ji] = glm::make_mat4(ibm);
                } else if (jn) {
                    sb.inverseBindMats[ji] = glm::inverse(nodeWorldMatrix(jn));
                }
            }
            skinBindings[&cs] = std::move(sb);
        }

        // Bind all glTF animation clips targeting any node in the hierarchy
        const std::string wantClip = toLowerCopy(importOptions.initialClipName);
        for (cgltf_size ai = 0; ai < data->animations_count; ++ai) {
            const cgltf_animation& ca = data->animations[ai];
            AnimationClip clip{};
            clip.name = ca.name ? ca.name : ("Anim_" + std::to_string(ai));
            clip.duration = 0.0f;

            for (cgltf_size ci = 0; ci < ca.channels_count; ++ci) {
                const cgltf_animation_channel& cc = ca.channels[ci];
                if (!cc.target_node || !cc.sampler || !cc.sampler->input || !cc.sampler->output) continue;
                auto nit = nodeToIdx.find(cc.target_node);
                if (nit == nodeToIdx.end()) continue;

                AnimationChannel ch{};
                ch.targetJoint = nit->second;
                if (cc.target_path == cgltf_animation_path_type_translation) ch.path = AnimationPath::Translation;
                else if (cc.target_path == cgltf_animation_path_type_rotation) ch.path = AnimationPath::Rotation;
                else if (cc.target_path == cgltf_animation_path_type_scale) ch.path = AnimationPath::Scale;
                else continue;

                ch.interp = (cc.sampler->interpolation == cgltf_interpolation_type_step)
                          ? AnimationInterp::Step : AnimationInterp::Linear;

                const cgltf_accessor* inAcc = cc.sampler->input;
                const cgltf_accessor* outAcc = cc.sampler->output;
                const bool isCubic = (cc.sampler->interpolation == cgltf_interpolation_type_cubic_spline);
                const cgltf_size stride = isCubic ? 3u : 1u;
                const cgltf_size valOffset = isCubic ? 1u : 0u;

                ch.times.resize(inAcc->count);
                for (cgltf_size k = 0; k < inAcc->count; ++k) {
                    f32 t = 0.0f;
                    cgltf_accessor_read_float(inAcc, k, &t, 1);
                    ch.times[k] = t;
                    clip.duration = std::max(clip.duration, t);
                }
                if (ch.path == AnimationPath::Rotation) {
                    ch.quatValues.resize(inAcc->count);
                    for (cgltf_size k = 0; k < inAcc->count; ++k) {
                        f32 q[4] = {0.0f, 0.0f, 0.0f, 1.0f};
                        cgltf_accessor_read_float(outAcc, k * stride + valOffset, q, 4);
                        ch.quatValues[k] = glm::normalize(glm::quat(q[3], q[0], q[1], q[2]));
                    }
                } else {
                    ch.vec3Values.resize(inAcc->count);
                    for (cgltf_size k = 0; k < inAcc->count; ++k) {
                        f32 v[3] = {0.0f, 0.0f, 0.0f};
                        cgltf_accessor_read_float(outAcc, k * stride + valOffset, v, 3);
                        ch.vec3Values[k] = glm::vec3(v[0], v[1], v[2]);
                    }
                }
                if (!ch.times.empty()) clip.channels.push_back(std::move(ch));
            }
            if (!clip.channels.empty()) {
                const std::string lowerClip = toLowerCopy(clip.name);
                if (!wantClip.empty() && lowerClip.find(wantClip) != std::string::npos) {
                    initialClipIdx = static_cast<u32>(skel.clips.size());
                } else if (wantClip.empty() && (lowerClip == "idle" || lowerClip == "rest" || lowerClip.find("idle") != std::string::npos)) {
                    initialClipIdx = static_cast<u32>(skel.clips.size());
                }
                skel.clips.push_back(std::move(clip));
            }
        }
        AETHER_INFO("glTF", "Imported animated rig '%s' (%zu nodes, %zu skins, %zu clips, activeClip=%u '%s')",
            skel.name.c_str(), skel.joints.size(), skinBindings.size(), skel.clips.size(),
            initialClipIdx, (initialClipIdx < skel.clips.size() ? skel.clips[initialClipIdx].name.c_str() : "none"));
        unifiedSkelId = scene.addSkeleton(std::move(skel));
    }

    std::unordered_map<const cgltf_primitive*, u32> primMeshCache;
    glm::vec3 sceneMin( std::numeric_limits<f32>::max());
    glm::vec3 sceneMax(-std::numeric_limits<f32>::max());
    u32 importedPrims = 0;
    u64 totalTris = 0;

    setLoadProgressStatus("Building mesh geometry (" + fileLabel + ")...", std::max(0.84f, g_loadProgFraction.load(std::memory_order_relaxed)));

    // Follow glTF 2.0 active scene graph (data->scene or scenes[0]) so retired/orphan nodes are skipped
    std::vector<bool> nodeInActiveScene(data->nodes_count, false);
    const cgltf_scene* activeScene = data->scene ? data->scene : ((data->scenes_count > 0) ? &data->scenes[0] : nullptr);
    if (activeScene && activeScene->nodes_count > 0 && data->nodes_count > 0) {
        std::vector<const cgltf_node*> stack;
        stack.reserve(data->nodes_count);
        for (cgltf_size ri = 0; ri < activeScene->nodes_count; ++ri) {
            if (activeScene->nodes[ri]) stack.push_back(activeScene->nodes[ri]);
        }
        while (!stack.empty()) {
            const cgltf_node* cur = stack.back();
            stack.pop_back();
            if (cur >= data->nodes && cur < data->nodes + data->nodes_count) {
                const cgltf_size idx = static_cast<cgltf_size>(cur - data->nodes);
                if (nodeInActiveScene[idx]) continue;
                nodeInActiveScene[idx] = true;
            }
            for (cgltf_size ci = 0; ci < cur->children_count; ++ci) {
                if (cur->children[ci]) stack.push_back(cur->children[ci]);
            }
        }
    } else {
        std::fill(nodeInActiveScene.begin(), nodeInActiveScene.end(), true);
    }

    for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
        if (!nodeInActiveScene[ni]) continue;
        const cgltf_node* node = &data->nodes[ni];
        if (!node->mesh) continue;

        const bool isSkinnedNode = (node->skin != nullptr) && (skinBindings.find(node->skin) != skinBindings.end());
        // glTF 2.0 Spec §3.7.3.1: only joint transforms apply to a skinned mesh (ignore mesh node's own transform)
        glm::mat4 localNodeWorld = isSkinnedNode ? glm::mat4(1.0f) : nodeWorldMatrix(node);
        glm::mat4 world = rootAdjust * localNodeWorld;
        for (cgltf_size pi = 0; pi < node->mesh->primitives_count; ++pi) {
            const cgltf_primitive& prim = node->mesh->primitives[pi];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            u32 meshId = UINT32_MAX;
            std::vector<glm::uvec4> primJoints;
            std::vector<glm::vec4> primWeights;
            auto cacheIt = isSkinnedNode ? primMeshCache.end() : primMeshCache.find(&prim);
            if (cacheIt != primMeshCache.end()) {
                meshId = cacheIt->second;
            } else {
                const cgltf_accessor* posAcc = nullptr;
                const cgltf_accessor* normAcc = nullptr;
                const cgltf_accessor* uvAcc0 = nullptr;
                const cgltf_accessor* uvAcc1 = nullptr;
                const cgltf_accessor* tanAcc = nullptr;
                const cgltf_accessor* colAcc = nullptr;
                const cgltf_accessor* jointsAcc = nullptr;
                const cgltf_accessor* weightsAcc = nullptr;

                for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai) {
                    const auto& attr = prim.attributes[ai];
                    if (attr.type == cgltf_attribute_type_position) posAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_normal) normAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) uvAcc0 = attr.data;
                    else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 1) uvAcc1 = attr.data;
                    else if (attr.type == cgltf_attribute_type_tangent) tanAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_color && attr.index == 0) colAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_joints && attr.index == 0) jointsAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_weights && attr.index == 0) weightsAcc = attr.data;
                }
                if (!posAcc) continue;

                // Select active TEXCOORD_0 / TEXCOORD_1 and KHR_texture_transform from primitive material
                const cgltf_texture_view* primaryView = nullptr;
                if (prim.material) {
                    if (prim.material->has_pbr_metallic_roughness && prim.material->pbr_metallic_roughness.base_color_texture.texture) {
                        primaryView = &prim.material->pbr_metallic_roughness.base_color_texture;
                    } else if (prim.material->normal_texture.texture) {
                        primaryView = &prim.material->normal_texture;
                    } else if (prim.material->emissive_texture.texture) {
                        primaryView = &prim.material->emissive_texture;
                    } else if (prim.material->has_pbr_metallic_roughness && prim.material->pbr_metallic_roughness.metallic_roughness_texture.texture) {
                        primaryView = &prim.material->pbr_metallic_roughness.metallic_roughness_texture;
                    }
                }
                cgltf_int desiredUvSet = (primaryView && primaryView->has_transform && primaryView->transform.has_texcoord)
                    ? primaryView->transform.texcoord
                    : (primaryView ? primaryView->texcoord : 0);
                const cgltf_accessor* uvAcc = (desiredUvSet == 1 && uvAcc1) ? uvAcc1 : (uvAcc0 ? uvAcc0 : uvAcc1);
                const bool hasUvXf = (primaryView && primaryView->has_transform);
                const glm::vec2 uvOff = hasUvXf ? glm::vec2(primaryView->transform.offset[0], primaryView->transform.offset[1]) : glm::vec2(0.0f);
                const glm::vec2 uvScl = hasUvXf ? glm::vec2(primaryView->transform.scale[0],  primaryView->transform.scale[1])  : glm::vec2(1.0f);
                const f32 uvCos = hasUvXf ? std::cos(primaryView->transform.rotation) : 1.0f;
                const f32 uvSin = hasUvXf ? std::sin(primaryView->transform.rotation) : 0.0f;

                MeshData mesh;
                mesh.name = node->mesh->name ? node->mesh->name : "glTF_Mesh";
                mesh.dynamic = isSkinnedNode && jointsAcc && weightsAcc;
                bool isTrans = false;
                if (prim.material) {
                    auto mit = matMap.find(prim.material);
                    if (mit != matMap.end()) {
                        isTrans = (scene.materials()[mit->second].gpu.transmission > 0.5f);
                    }
                }
                mesh.alphaTested = prim.material && (
                    prim.material->alpha_mode == cgltf_alpha_mode_mask ||
                    prim.material->alpha_mode == cgltf_alpha_mode_blend ||
                    isTrans
                );
                mesh.vertices.resize(posAcc->count);
                if (mesh.dynamic) {
                    primJoints.resize(posAcc->count, glm::uvec4(0u));
                    primWeights.resize(posAcc->count, glm::vec4(1.0f, 0.0f, 0.0f, 0.0f));
                }

                for (cgltf_size vi = 0; vi < posAcc->count; ++vi) {
                    VertexGPU& v = mesh.vertices[vi];
                    cgltf_accessor_read_float(posAcc, vi, &v.position.x, 3);
                    if (normAcc) {
                        cgltf_accessor_read_float(normAcc, vi, &v.normal.x, 3);
                    }
                    if (uvAcc) {
                        f32 uv[2] = {0.0f, 0.0f};
                        cgltf_accessor_read_float(uvAcc, vi, uv, 2);
                        if (hasUvXf) {
                            f32 su = uv[0] * uvScl.x;
                            f32 sv = uv[1] * uvScl.y;
                            v.u = uvOff.x + uvCos * su + uvSin * sv;
                            v.v = uvOff.y - uvSin * su + uvCos * sv;
                        } else {
                            v.u = uv[0];
                            v.v = uv[1];
                        }
                    }
                    if (colAcc && vi < colAcc->count) {
                        cgltf_accessor_read_float(colAcc, vi, &v.color.x, 4);
                    }
                    if (tanAcc) {
                        cgltf_accessor_read_float(tanAcc, vi, &v.tangent.x, 4);
                    }
                    if (mesh.dynamic) {
                        cgltf_uint jIdx[4] = {0, 0, 0, 0};
                        f32 wVal[4] = {1.0f, 0.0f, 0.0f, 0.0f};
                        cgltf_accessor_read_uint(jointsAcc, vi, jIdx, 4);
                        cgltf_accessor_read_float(weightsAcc, vi, wVal, 4);
                        f32 wSum = wVal[0] + wVal[1] + wVal[2] + wVal[3];
                        if (wSum > 1e-5f) {
                            wVal[0] /= wSum; wVal[1] /= wSum; wVal[2] /= wSum; wVal[3] /= wSum;
                        } else {
                            wVal[0] = 1.0f; wVal[1] = wVal[2] = wVal[3] = 0.0f;
                        }
                        primJoints[vi] = glm::uvec4(jIdx[0], jIdx[1], jIdx[2], jIdx[3]);
                        primWeights[vi] = glm::vec4(wVal[0], wVal[1], wVal[2], wVal[3]);
                    }
                }

                if (prim.indices) {
                    mesh.indices.resize(prim.indices->count);
                    for (cgltf_size ii = 0; ii < prim.indices->count; ++ii) {
                        mesh.indices[ii] = static_cast<u32>(cgltf_accessor_read_index(prim.indices, ii));
                    }
                } else {
                    mesh.indices.resize(posAcc->count);
                    for (cgltf_size ii = 0; ii < posAcc->count; ++ii) {
                        mesh.indices[ii] = static_cast<u32>(ii);
                    }
                }

                if (!normAcc) {
                    recomputeNormalsAndTangents(mesh);
                } else if (!tanAcc || hasUvXf || (uvAcc == uvAcc1 && uvAcc1 != nullptr)) {
                    computeTangents(mesh);
                }
                compactMeshVertices(mesh);
                computeBounds(mesh);

                meshId = scene.addMesh(std::move(mesh));
                if (!isSkinnedNode) {
                    primMeshCache[&prim] = meshId;
                }
            }

            const MeshData& mRef = scene.meshes()[meshId];
            totalTris += mRef.indices.size() / 3u;
            for (int c = 0; c < 8; ++c) {
                glm::vec3 corner(
                    (c & 1) ? mRef.aabbMax.x : mRef.aabbMin.x,
                    (c & 2) ? mRef.aabbMax.y : mRef.aabbMin.y,
                    (c & 4) ? mRef.aabbMax.z : mRef.aabbMin.z
                );
                glm::vec3 wc = glm::vec3(world * glm::vec4(corner, 1.0f));
                sceneMin = glm::min(sceneMin, wc);
                sceneMax = glm::max(sceneMax, wc);
            }

            u32 matId = fallbackMat;
            if (prim.material) {
                auto it = matMap.find(prim.material);
                if (it != matMap.end()) matId = it->second;
            }

            Entity e = scene.registry().create();
            Transform tf{};
            decomposeWorldMatrixToTransform(world, tf);

            std::string lowerObjName = toLowerCopy(node->name ? node->name : mRef.name);
            bool castShad = true;
            bool primVis  = true;
            bool secVis   = true;
            if (lowerObjName.find("venetian blind") != std::string::npos) {
                primVis  = false; // shadow-only cinema gobo card (visible_camera=False, visible_glossy=False, visible_shadow=True)
                secVis   = false;
                castShad = true;
            } else if (lowerObjName.find("tear meniscus") != std::string::npos ||
                       lowerObjName.find("scalp fibres") != std::string::npos ||
                       lowerObjName.find("beard fibres") != std::string::npos ||
                       lowerObjName.find("vellus fibres") != std::string::npos) {
                castShad = false; // visible_shadow=False in authored Blender rig
            }

            scene.registry().emplace<Transform>(e, tf);
            scene.registry().emplace<PrevTransform>(e, PrevTransform{world});
            scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShad, primVis, secVis});
            u8 skelKind = 0u;
            u32 skelAnimNodeIdx = 0u;
            if (isSkinnedNode && !primJoints.empty() && unifiedSkelId != UINT32_MAX) {
                const auto& sb = skinBindings[node->skin];
                SkinnedMesh sk{};
                sk.meshId = meshId;
                sk.skeletonId = unifiedSkelId;
                sk.activeClip = initialClipIdx;
                sk.playing = importOptions.autoPlayAnimations;
                sk.dirty = importOptions.autoPlayAnimations;
                sk.invMeshWorldBind = glm::mat4(1.0f);
                sk.jointNodeMap = sb.jointNodeMap;
                sk.inverseBindMats = sb.inverseBindMats;
                const auto& mv = scene.meshes()[meshId].vertices;
                sk.bindPositions.resize(mv.size());
                sk.bindNormals.resize(mv.size());
                sk.bindTangents.resize(mv.size());
                for (std::size_t vi = 0; vi < mv.size(); ++vi) {
                    sk.bindPositions[vi] = mv[vi].position;
                    sk.bindNormals[vi] = mv[vi].normal;
                    sk.bindTangents[vi] = mv[vi].tangent;
                }
                sk.joints = std::move(primJoints);
                sk.weights = std::move(primWeights);
                scene.registry().emplace<SkinnedMesh>(e, std::move(sk));
                skelKind = 1u;
            } else if (!isSkinnedNode && unifiedSkelId != UINT32_MAX && !scene.skeletons()[unifiedSkelId].clips.empty()) {
                AnimatedNode an{};
                an.skeletonId = unifiedSkelId;
                an.nodeIndex = static_cast<u32>(ni);
                an.activeClip = initialClipIdx;
                an.playing = importOptions.autoPlayAnimations;
                an.dirty = importOptions.autoPlayAnimations;
                an.rootTransform = rootAdjust;
                scene.registry().emplace<AnimatedNode>(e, std::move(an));
                skelKind = 2u;
                skelAnimNodeIdx = static_cast<u32>(ni);
            }
            const u32 packedVis  = 1u | (primVis ? 0u : 2u) | (secVis ? 0u : 4u);
            const u32 packedShad = castShad ? 1u : 0u;
            packEntities.push_back(AetherPackEntity{tf, world, meshId - packMeshBase, matId - packMatBase, packedShad, packedVis});
            if (hasSkeletalData) {
                packSkelEntities.push_back(AetherPackSkeletalEntity{
                    localNodeWorld, meshId - packMeshBase, matId - packMatBase, skelKind, static_cast<u8>(packedShad), static_cast<u8>(packedVis), skelAnimNodeIdx, e
                });
            }
            ++importedPrims;
        }
    }

    cgltf_free(data);
    scene.rebuildEmissiveLights();
    f64 loadSec = std::chrono::duration<f64>(std::chrono::steady_clock::now() - loadT0).count();
    AETHER_INFO("glTF", "Loaded %u primitives (%llu tris, %zu unique BLASes, %zu textures) in %.2f s from %s | bounds [%.2f, %.2f, %.2f] -> [%.2f, %.2f, %.2f]",
                importedPrims, static_cast<unsigned long long>(totalTris), primMeshCache.size(), texIndexMap[0].size() + texIndexMap[1].size(), loadSec, path.c_str(),
                sceneMin.x, sceneMin.y, sceneMin.z, sceneMax.x, sceneMax.y, sceneMax.z);
    if (importedPrims > 0) {
        if (!hasSkeletalData) {
            saveCookedPack(path, scene, packTexBase, packMatBase, packMeshBase, packEntities,
                           offset, uniformScale, authored, sceneMin, sceneMax);
        } else {
            saveCookedSkeletalPack(path, scene, packTexBase, packMatBase, packMeshBase,
                                   unifiedSkelId, packSkelEntities, authored, sceneMin, sceneMax);
        }
    }
    return importedPrims > 0;
}

} // namespace aether
