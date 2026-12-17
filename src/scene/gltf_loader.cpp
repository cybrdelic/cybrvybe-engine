#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>


#include "scene/gltf_loader.hpp"
#include "scene/aether_pack_io.hpp"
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

struct PendingTex {
    const cgltf_image* image = nullptr;
    bool srgb = true;
    TextureData data{};
    bool valid = false;
};

using TextureRoles = std::array<std::unordered_map<const cgltf_image*, i32>, 2>;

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

#ifdef _WIN32
// Keep the source image file-backed. Windows can reclaim already-consumed
// pages while decoded vertices are resident. A missing or short buffer falls
// through to cgltf's normal validation and error reporting.
struct StreetBuffer {
    void* view = nullptr;
    bool open(const std::filesystem::path& dir, cgltf_data* data) {
        if (data->buffers_count != 1 || !data->buffers[0].uri ||
            std::strcmp(data->buffers[0].uri, "block.bin") != 0) return false;
        auto& buf = data->buffers[0];
        HANDLE f = CreateFileW((dir / L"block.bin").c_str(), GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER size{};
        HANDLE mapping = nullptr;
        if (GetFileSizeEx(f, &size) && size.QuadPart > 0 && static_cast<u64>(size.QuadPart) == buf.size)
            mapping = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(f);
        if (!mapping) return false;
        view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, buf.size);
        CloseHandle(mapping);
        if (!view) return false;
        buf.data = view;
        buf.data_free_method = cgltf_data_free_method_none;
        return true;
    }
    ~StreetBuffer() { if (view) UnmapViewOfFile(view); }
};
#endif

bool loadGltfScene(const std::string& path, Scene& scene, glm::vec3 offset, f32 uniformScale,
                   GltfImportOptions importOptions) {
    const bool authored = importOptions.authoredMaterialsOnly;
    const std::string fileLabel = std::filesystem::path(path).filename().string();
    setLoadProgressStatus("Loading " + fileLabel + "...", std::max(0.05f, g_loadProgFraction.load(std::memory_order_relaxed)));

    // Fast path: load pre-cooked binary .aether pack (BC1/BC3 mipmapped textures + precomputed tangents/AABBs + skeletal rigs)
    if (!importOptions.bypassCooked && tryLoadCookedPack(path, scene, offset, uniformScale, importOptions)) {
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

    const bool fastStreet = authored && (fileLabel == "block.gltf" || fileLabel == "block_opt.gltf") &&
        aether::envCStr("CYBRVYBE_SERIAL_IMPORT")==nullptr;
#ifdef _WIN32
    StreetBuffer mapped;
    if (fastStreet && mapped.open(std::filesystem::path(path).parent_path(),data))
        AETHER_INFO("Startup", "Mapped street geometry (%.1f MiB)", data->buffers[0].size/1048576.);
#endif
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
        JobSystem jobs(std::min<std::size_t>(fastStreet?std::min<std::size_t>(hwThreads,6):hwThreads, pendingTexs.size()));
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
            }
            cookTextureToBC(pt.data);
            pt.valid = true;

            u32 done = g_loadTexDone.fetch_add(1u, std::memory_order_relaxed) + 1u;
            u32 tot = std::max(1u, g_loadTexTotal.load(std::memory_order_relaxed));
            f32 frac = 0.10f + 0.72f * (static_cast<f32>(done) / static_cast<f32>(tot));
            g_loadProgFraction.store(std::clamp(frac, 0.10f, 0.82f), std::memory_order_relaxed);
        },fastStreet?1:64);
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

    if (fastStreet) AETHER_INFO("Startup","Street materials ready in %.3f s", std::chrono::duration<double>(std::chrono::steady_clock::now()-loadT0).count());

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

    auto decode=[&](const cgltf_mesh& source, const cgltf_primitive& prim, bool isSkinnedNode,
                    std::vector<glm::uvec4>& primJoints, std::vector<glm::vec4>& primWeights,
                    MeshData& mesh, const char* fallbackNodeName = nullptr) {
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
        if (!posAcc) return false;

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

        const bool hasMeshName = (source.name != nullptr && source.name[0] != '\0');
        const bool hasNodeName = (fallbackNodeName != nullptr && fallbackNodeName[0] != '\0');
        mesh.name = hasMeshName ? source.name : (hasNodeName ? fallbackNodeName : "glTF_Mesh");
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
        return true;
    };

    // Workers only decode immutable input. Commit results on the main loader
    // thread in first-use order so mesh IDs and the pack layout stay stable.
    if (fastStreet && !hasSkeletalData) {
        struct Task { const cgltf_mesh* owner; const cgltf_primitive* prim; const char* nodeName; MeshData mesh; };
        std::vector<Task> tasks;
        std::unordered_set<const cgltf_mesh*> seen;
        for (cgltf_size i=0; i<data->nodes_count; ++i) {
            const auto* m=data->nodes[i].mesh;
            if (!nodeInActiveScene[i] || !m || !seen.insert(m).second) continue;
            for (cgltf_size j=0; j<m->primitives_count; ++j)
                if (m->primitives[j].type==cgltf_primitive_type_triangles)
                    tasks.push_back({m, &m->primitives[j], data->nodes[i].name, {}});
        }
        std::vector<std::size_t> order(tasks.size());
        for (std::size_t i=0; i<order.size(); ++i) order[i]=i;
        // The pool consumes from the back. Begin with the largest surfaces.
        auto cost=[&](std::size_t i) { auto* a=tasks[i].prim->indices; return a?a->count:0; };
        std::sort(order.begin(),order.end(),[&](auto a,auto b){return cost(a)<cost(b);});
        JobSystem workers(std::clamp(std::thread::hardware_concurrency()/2,2u,6u));
        workers.parallelFor(0, order.size(), [&](std::size_t i) {
            auto& job=tasks[order[i]];
            std::vector<glm::uvec4> joints;
            std::vector<glm::vec4> weights;
            decode(*job.owner,*job.prim,false,joints,weights,job.mesh,job.nodeName);
        },1);
        for (auto& job:tasks) {
            if (!job.mesh.vertices.empty()) primMeshCache[job.prim]=scene.addMesh(std::move(job.mesh));
        }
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
                MeshData mesh;
                if (!decode(*node->mesh,prim,isSkinnedNode,primJoints,primWeights,mesh,node->name)) continue;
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
