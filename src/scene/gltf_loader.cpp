#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "scene/gltf_loader.hpp"
#include "core/job_system.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <filesystem>
#include <glm/gtc/type_ptr.hpp>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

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

static void downsampleBox2x(std::vector<u8>& pixels, u32& w, u32& h, bool srgb) {
    while (std::max(w, h) > 2048u) {
        u32 nw = std::max(1u, w / 2u);
        u32 nh = std::max(1u, h / 2u);
        std::vector<u8> dst(static_cast<std::size_t>(nw) * nh * 4u);
        for (u32 y = 0; y < nh; ++y) {
            u32 y0 = std::min(h - 1u, y * 2u);
            u32 y1 = std::min(h - 1u, y * 2u + 1u);
            for (u32 x = 0; x < nw; ++x) {
                u32 x0 = std::min(w - 1u, x * 2u);
                u32 x1 = std::min(w - 1u, x * 2u + 1u);
                const u8* p00 = &pixels[(static_cast<std::size_t>(y0) * w + x0) * 4u];
                const u8* p10 = &pixels[(static_cast<std::size_t>(y0) * w + x1) * 4u];
                const u8* p01 = &pixels[(static_cast<std::size_t>(y1) * w + x0) * 4u];
                const u8* p11 = &pixels[(static_cast<std::size_t>(y1) * w + x1) * 4u];
                u8* d = &dst[(static_cast<std::size_t>(y) * nw + x) * 4u];
                for (int c = 0; c < 4; ++c) {
                    if (srgb && c < 3) {
                        // Approximate sRGB gamma-2.0 averaging for crisp albedo downsample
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
        pixels = std::move(dst);
        w = nw;
        h = nh;
    }
}

struct PendingTex {
    const cgltf_image* image = nullptr;
    bool srgb = true;
    TextureData data{};
    bool valid = false;
};

static i32 lookupQueuedTex(const cgltf_texture* tex,
                           const std::unordered_map<const cgltf_image*, i32>& texIndexMap) {
    if (!tex || !tex->image) return -1;
    auto it = texIndexMap.find(tex->image);
    return (it != texIndexMap.end()) ? it->second : -1;
}

static glm::mat4 nodeWorldMatrix(const cgltf_node* node) {
    f32 m[16];
    cgltf_node_transform_world(node, m);
    return glm::make_mat4(m);
}

bool loadGltfScene(const std::string& path, Scene& scene, glm::vec3 offset, f32 uniformScale) {
    const std::string fileLabel = std::filesystem::path(path).filename().string();
    setLoadProgressStatus("Parsing " + fileLabel + "...", std::max(0.05f, g_loadProgFraction.load(std::memory_order_relaxed)));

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
    std::unordered_map<const cgltf_image*, std::size_t> pendingSlot;
    auto enqueueTex = [&](const cgltf_texture* tex, bool srgb) {
        if (!tex || !tex->image) return;
        if (pendingSlot.find(tex->image) != pendingSlot.end()) return;
        pendingSlot[tex->image] = pendingTexs.size();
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
            downsampleBox2x(pt.data.pixels, pt.data.width, pt.data.height, pt.srgb);
            pt.valid = true;

            u32 done = g_loadTexDone.fetch_add(1u, std::memory_order_relaxed) + 1u;
            u32 tot = std::max(1u, g_loadTexTotal.load(std::memory_order_relaxed));
            f32 frac = 0.10f + 0.72f * (static_cast<f32>(done) / static_cast<f32>(tot));
            g_loadProgFraction.store(std::clamp(frac, 0.10f, 0.82f), std::memory_order_relaxed);
        });
    }

    std::unordered_map<const cgltf_image*, i32> texIndexMap;
    for (auto& pt : pendingTexs) {
        if (pt.valid) {
            i32 id = scene.addTexture(std::move(pt.data));
            texIndexMap[pt.image] = id;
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
            entry.gpu.roughness = std::max(0.03f, mr.roughness_factor);
            entry.gpu.albedoTex = lookupQueuedTex(mr.base_color_texture.texture, texIndexMap);
            entry.gpu.mrTex = lookupQueuedTex(mr.metallic_roughness_texture.texture, texIndexMap);
        }

        if (cm.alpha_mode == cgltf_alpha_mode_mask) {
            f32 cutoff = (cm.alpha_cutoff > 0.0f) ? cm.alpha_cutoff : 0.5f;
            if (lowerName.find("moss") != std::string::npos ||
                lowerName.find("grass_01") != std::string::npos ||
                lowerName.find("shrub") != std::string::npos) {
                cutoff = std::min(cutoff, 0.30f);
            }
            entry.gpu.baseColor.a = std::clamp(cutoff, 0.05f, 0.95f);
        } else if (cm.alpha_mode == cgltf_alpha_mode_blend) {
            f32 factorA = cm.has_pbr_metallic_roughness ? cm.pbr_metallic_roughness.base_color_factor[3] : 1.0f;
            entry.gpu.baseColor.a = -std::clamp(factorA, 0.05f, 0.99f);
        } else {
            entry.gpu.baseColor.a = 0.0f;
        }

        entry.gpu.normalTex = lookupQueuedTex(cm.normal_texture.texture, texIndexMap);
        entry.gpu.normalStrength = cm.normal_texture.scale > 0.0f ? cm.normal_texture.scale : 1.0f;
        entry.gpu.emissiveTex = lookupQueuedTex(cm.emissive_texture.texture, texIndexMap);

        bool hasEmissive = (entry.gpu.emissiveTex >= 0)
                        || (cm.emissive_factor[0] > 1e-4f || cm.emissive_factor[1] > 1e-4f || cm.emissive_factor[2] > 1e-4f);
        if (hasEmissive && !(daytimeUnlitLamps && lowerName.find("light_bulb") != std::string::npos)) {
            f32 eStr = (cm.has_emissive_strength && cm.emissive_strength.emissive_strength > 0.0f)
                     ? cm.emissive_strength.emissive_strength * 400.0f
                     : 600.0f;
            entry.gpu.emissive = glm::vec4(cm.emissive_factor[0], cm.emissive_factor[1], cm.emissive_factor[2], eStr);
        } else {
            entry.gpu.emissive = glm::vec4(0.0f);
        }

        if (cm.has_ior) entry.gpu.ior = cm.ior.ior;
        if (cm.has_transmission) entry.gpu.transmission = cm.transmission.transmission_factor;
        if (cm.has_clearcoat) {
            entry.gpu.clearcoat = cm.clearcoat.clearcoat_factor;
            entry.gpu.clearcoatRoughness = std::max(0.02f, cm.clearcoat.clearcoat_roughness_factor);
        }

        if (entry.gpu.transmission <= 0.01f && entry.gpu.albedoTex < 0) {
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
        if (hasEmissive && !daytimeUnlitLamps && !cm.has_emissive_strength && lowerName.find("light_bulb") != std::string::npos) {
            entry.gpu.emissive = glm::vec4(1.0f, 0.56f, 0.20f, 35000.0f);
        }

        // Thin-walled backlit & sky-transmitting translucency for foliage & woven fabric curtains
        if (lowerName.find("ivyleaf") != std::string::npos) {
            entry.gpu.flags = 0.56f;
            entry.gpu.baseColor *= glm::vec4(1.16f, 1.22f, 0.60f, 1.0f);
        } else if (lowerName.find("liana") != std::string::npos) {
            entry.gpu.flags = 0.16f;
            entry.gpu.baseColor = glm::max(entry.gpu.baseColor, glm::vec4(0.18f, 0.10f, 0.05f, 1.0f));
        } else if (lowerName.find("moss") != std::string::npos) {
            entry.gpu.flags = 0.58f;
            entry.gpu.baseColor *= glm::vec4(1.18f, 1.32f, 0.70f, 1.0f);
        } else if (lowerName.find("grass") != std::string::npos ||
                   lowerName.find("shrub") != std::string::npos ||
                   lowerName.find("sorrel") != std::string::npos) {
            entry.gpu.flags = 0.24f;
            entry.gpu.baseColor *= glm::vec4(0.55f, 0.95f, 1.18f, 1.0f);
        } else if (lowerName.find("leaf") != std::string::npos ||
                   lowerName.find("leaves") != std::string::npos) {
            entry.gpu.flags = 0.36f;
            entry.gpu.baseColor *= glm::vec4(0.92f, 1.04f, 0.94f, 1.0f);
        } else if (lowerName.find("mi_terrain") != std::string::npos) {
            entry.gpu.baseColor *= glm::vec4(0.28f, 0.55f, 0.48f, 1.0f);
        } else if (lowerName.find("pyramid") != std::string::npos) {
            entry.gpu.baseColor *= glm::vec4(0.84f, 0.86f, 0.90f, 1.0f);
        } else if (lowerName.find("riverfamily_trunk") != std::string::npos ||
                   lowerName.find("riverfamily_branches") != std::string::npos) {
            entry.gpu.baseColor *= glm::vec4(0.45f, 0.42f, 0.36f, 1.0f);
        } else if (lowerName.find("curtain_") != std::string::npos) {
            entry.gpu.flags = 0.03f;
            entry.gpu.sheen = 0.10f;
        }

        u32 matId = scene.addMaterial(std::move(entry));
        matMap[&cm] = matId;
    }

    u32 fallbackMat = scene.addMaterial(materials::makeMatte("glTF_Default", {0.72f, 0.72f, 0.72f}, 0.55f));
    glm::mat4 rootAdjust = glm::translate(glm::mat4(1.0f), offset) * glm::scale(glm::mat4(1.0f), glm::vec3(uniformScale));

    std::unordered_map<const cgltf_primitive*, u32> primMeshCache;
    std::unordered_set<u32> vcolBakedMats;
    glm::vec3 sceneMin( std::numeric_limits<f32>::max());
    glm::vec3 sceneMax(-std::numeric_limits<f32>::max());
    u32 importedPrims = 0;
    u64 totalTris = 0;

    setLoadProgressStatus("Building mesh geometry (" + fileLabel + ")...", std::max(0.84f, g_loadProgFraction.load(std::memory_order_relaxed)));

    for (cgltf_size ni = 0; ni < data->nodes_count; ++ni) {
        const cgltf_node* node = &data->nodes[ni];
        if (!node->mesh) continue;

        glm::mat4 world = rootAdjust * nodeWorldMatrix(node);
        for (cgltf_size pi = 0; pi < node->mesh->primitives_count; ++pi) {
            const cgltf_primitive& prim = node->mesh->primitives[pi];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            u32 meshId = UINT32_MAX;
            auto cacheIt = primMeshCache.find(&prim);
            if (cacheIt != primMeshCache.end()) {
                meshId = cacheIt->second;
            } else {
                const cgltf_accessor* posAcc = nullptr;
                const cgltf_accessor* normAcc = nullptr;
                const cgltf_accessor* uvAcc = nullptr;
                const cgltf_accessor* tanAcc = nullptr;
                const cgltf_accessor* colAcc = nullptr;

                for (cgltf_size ai = 0; ai < prim.attributes_count; ++ai) {
                    const auto& attr = prim.attributes[ai];
                    if (attr.type == cgltf_attribute_type_position) posAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_normal) normAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) uvAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_tangent) tanAcc = attr.data;
                    else if (attr.type == cgltf_attribute_type_color && attr.index == 0) colAcc = attr.data;
                }
                if (!posAcc) continue;

                if (colAcc && colAcc->count > 0 && prim.material) {
                    auto mit = matMap.find(prim.material);
                    if (mit != matMap.end() && vcolBakedMats.find(mit->second) == vcolBakedMats.end()) {
                        auto& gmat = scene.materials()[mit->second].gpu;
                        if (gmat.albedoTex < 0) {
                            glm::vec3 meanCol(0.0f);
                            for (cgltf_size vi = 0; vi < colAcc->count; ++vi) {
                                f32 rgba[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                                cgltf_accessor_read_float(colAcc, vi, rgba, 3);
                                meanCol += glm::vec3(rgba[0], rgba[1], rgba[2]);
                            }
                            meanCol /= static_cast<f32>(colAcc->count);
                            gmat.baseColor.r *= meanCol.r;
                            gmat.baseColor.g *= meanCol.g;
                            gmat.baseColor.b *= meanCol.b;
                        }
                        vcolBakedMats.insert(mit->second);
                    }
                }

                MeshData mesh;
                mesh.name = node->mesh->name ? node->mesh->name : "glTF_Mesh";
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

                for (cgltf_size vi = 0; vi < posAcc->count; ++vi) {
                    VertexGPU& v = mesh.vertices[vi];
                    cgltf_accessor_read_float(posAcc, vi, &v.position.x, 3);
                    if (normAcc) {
                        cgltf_accessor_read_float(normAcc, vi, &v.normal.x, 3);
                    }
                    if (uvAcc) {
                        f32 uv[2] = {0.0f, 0.0f};
                        cgltf_accessor_read_float(uvAcc, vi, uv, 2);
                        v.u = uv[0];
                        v.v = uv[1];
                    }
                    if (tanAcc) {
                        cgltf_accessor_read_float(tanAcc, vi, &v.tangent.x, 4);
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
                } else if (!tanAcc) {
                    computeTangents(mesh);
                } else {
                    computeBounds(mesh);
                }

                meshId = scene.addMesh(std::move(mesh));
                primMeshCache[&prim] = meshId;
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
            tf.position = glm::vec3(world[3]);
            glm::vec3 sx(glm::length(glm::vec3(world[0])), glm::length(glm::vec3(world[1])), glm::length(glm::vec3(world[2])));
            tf.scale = sx;
            glm::mat3 rotM(
                glm::vec3(world[0]) / std::max(1e-6f, sx.x),
                glm::vec3(world[1]) / std::max(1e-6f, sx.y),
                glm::vec3(world[2]) / std::max(1e-6f, sx.z)
            );
            tf.rotation = glm::quat_cast(rotM);

            scene.registry().emplace<Transform>(e, tf);
            scene.registry().emplace<PrevTransform>(e, PrevTransform{world});
            scene.registry().emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
            ++importedPrims;
        }
    }

    cgltf_free(data);
    scene.rebuildEmissiveLights();
    AETHER_INFO("glTF", "Loaded %u primitives (%llu tris, %zu unique BLASes, %zu textures) from %s | bounds [%.2f, %.2f, %.2f] -> [%.2f, %.2f, %.2f]",
                importedPrims, static_cast<unsigned long long>(totalTris), primMeshCache.size(), texIndexMap.size(), path.c_str(),
                sceneMin.x, sceneMin.y, sceneMin.z, sceneMax.x, sceneMax.y, sceneMax.z);
    return importedPrims > 0;
}

} // namespace aether
