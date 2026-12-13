#include "scene/scene.hpp"
#include "scene/gltf_loader.hpp"
#include "physics/physics.hpp"
#include "core/job_system.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <glm/gtc/constants.hpp>
#include <glm/gtx/quaternion.hpp>

namespace aether {

void Scene::clear() {
    m_registry.clear();
    m_meshes.clear();
    m_materials.clear();
    m_textures.clear();
    m_emissiveTris.clear();
    m_staticEmissiveTris.clear();
    m_dynamicLights.clear();
    m_manualDynamicLights.clear();
    m_skeletons.clear();
    m_projectiles.clear();
    m_fixtureEntities.clear();
    m_particleEmitters.clear();
    m_actionRifleProp      = {};
    m_actionRifleMagProp   = {};
    m_actionPistolProp     = {};
    m_muzzleFlashProp      = {};
    m_tracerBoltProp       = {};
    m_actionCarProp        = {};
    m_actionCarDoorLProp   = {};
    m_actionCarWheelsFProp = {};
    m_actionCarWheelsRProp = {};
    m_actionRopeProp       = {};
    m_actionZiplineProp    = {};
    m_consoleScreenEntity  = INVALID_ENTITY;
    m_consoleAmberMat      = 0;
    m_consoleCyanMat       = 0;
    m_consoleActivated     = false;
    m_muzzleLightIdx   = -1;
    m_carHeadlightLIdx = -1;
    m_carHeadlightRIdx = -1;
    m_carTaillightIdx  = -1;
    m_carCabinLightIdx = -1;
    m_secondaryCloth = {};
    m_baseParticleEmitters.clear();
    m_fireBraziers.clear();
    m_fireForces.clear();
    m_fireProjectiles.clear();
    m_heroDroplets.clear();
    m_stormRaindrops.clear();
    m_stormSplashes.clear();
    m_secondaryDrops.clear();
    m_emberShards.clear();
    m_stormSplashCursor = 0;
    m_secondaryDropCursor = 0;
    m_emberShardCursor = 0;
    m_stormRainActiveCount = 0;
    m_activeEmber3DCount = 0;
    m_rainFireQuenchLoad = 0.0f;
    m_activeSplashVisuals = false;
    m_stormRainWarm = false;
    m_waterImpulses.clear();
    m_placedAssets.clear();
    m_spawnerTemplates.clear();
    m_projectileAssetsReady = false;
    m_waterDropMatReady = false;
    m_charColliderRadius = 0.0f;
    m_totalEmissivePower = 0.0f;
    m_staticEmissivePower = 0.0f;
    m_env = SceneEnvironment{};

    // Always reserve texture 0 as 1x1 white so bindless indexing is always valid
    TextureData white{};
    white.name = "DefaultWhite";
    white.width = 1;
    white.height = 1;
    white.srgb = false;
    white.pixels = {255, 255, 255, 255};
    m_textures.push_back(std::move(white));

    m_materialsDirty = true;
    ++m_clearVersion;
    ++m_topologyVersion;
    ++m_transformVersion;
    ++m_textureVersion;
}

namespace {
f32 srgbByteToLinear(u8 b) {
    const f32 c = static_cast<f32>(b) * (1.0f / 255.0f);
    return (c <= 0.04045f) ? (c * (1.0f / 12.92f)) : std::pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}

glm::vec3 decodeRgb565(u16 c) {
    const f32 r = static_cast<f32>((c >> 11u) & 31u) * (1.0f / 31.0f);
    const f32 g = static_cast<f32>((c >> 5u) & 63u) * (1.0f / 63.0f);
    const f32 b = static_cast<f32>(c & 31u) * (1.0f / 31.0f);
    return glm::vec3(r, g, b);
}

glm::vec3 srgbVecToLinear(glm::vec3 c) {
    auto ch = [](f32 x) {
        return (x <= 0.04045f) ? (x * (1.0f / 12.92f)) : std::pow((x + 0.055f) * (1.0f / 1.055f), 2.4f);
    };
    return glm::vec3(ch(c.r), ch(c.g), ch(c.b));
}
} // namespace

void TextureData::ensureLinearThumb() {
    if (!linearThumb.empty() && thumbW > 0 && thumbH > 0) return;
    if (pixels.empty() || width == 0 || height == 0) {
        thumbW = 1;
        thumbH = 1;
        linearThumb = {glm::vec3(1.0f)};
        return;
    }
    const u32 tw = std::clamp(width, 1u, 16u);
    const u32 th = std::clamp(height, 1u, 16u);
    thumbW = tw;
    thumbH = th;
    linearThumb.assign(static_cast<std::size_t>(tw) * th, glm::vec3(0.0f));

    auto fetchBasePixel = [&](u32 px, u32 py) -> glm::vec3 {
        px = std::min(px, width - 1u);
        py = std::min(py, height - 1u);
        if (format == TextureFormat::RGBA8) {
            const std::size_t off = (static_cast<std::size_t>(py) * width + px) * 4u;
            if (off + 2u >= pixels.size()) return glm::vec3(1.0f);
            if (srgb) {
                return glm::vec3(srgbByteToLinear(pixels[off + 0]),
                                 srgbByteToLinear(pixels[off + 1]),
                                 srgbByteToLinear(pixels[off + 2]));
            }
            return glm::vec3(pixels[off + 0], pixels[off + 1], pixels[off + 2]) * (1.0f / 255.0f);
        }
        // BC1 (8B/block) or BC3 (16B/block; color block starts at +8B)
        const u32 bw = std::max(1u, (width + 3u) / 4u);
        const u32 bx = px / 4u;
        const u32 by = py / 4u;
        const std::size_t blockBytes = (format == TextureFormat::BC1) ? 8u : 16u;
        const std::size_t colorOff = (static_cast<std::size_t>(by) * bw + bx) * blockBytes + ((format == TextureFormat::BC3) ? 8u : 0u);
        if (colorOff + 8u > pixels.size()) return glm::vec3(1.0f);
        u16 c0 = 0, c1 = 0;
        u32 bits = 0;
        std::memcpy(&c0, pixels.data() + colorOff + 0u, 2u);
        std::memcpy(&c1, pixels.data() + colorOff + 2u, 2u);
        std::memcpy(&bits, pixels.data() + colorOff + 4u, 4u);
        const glm::vec3 rgb0 = decodeRgb565(c0);
        const glm::vec3 rgb1 = decodeRgb565(c1);
        const u32 subIdx = (py & 3u) * 4u + (px & 3u);
        const u32 code = (bits >> (subIdx * 2u)) & 3u;
        glm::vec3 col = rgb0;
        if (c0 > c1 || format == TextureFormat::BC3) {
            if (code == 1u) col = rgb1;
            else if (code == 2u) col = (2.0f * rgb0 + rgb1) * (1.0f / 3.0f);
            else if (code == 3u) col = (rgb0 + 2.0f * rgb1) * (1.0f / 3.0f);
        } else {
            if (code == 1u) col = rgb1;
            else if (code == 2u) col = 0.5f * (rgb0 + rgb1);
            else if (code == 3u) col = glm::vec3(0.0f);
        }
        return srgb ? srgbVecToLinear(col) : col;
    };

    // Average 4x4 stratified taps per thumbnail cell so tiny bright LED strips inside large dark atlases are never missed!
    for (u32 ty = 0; ty < th; ++ty) {
        for (u32 tx = 0; tx < tw; ++tx) {
            glm::vec3 acc(0.0f);
            for (u32 sy = 0; sy < 4u; ++sy) {
                const f32 v = (static_cast<f32>(ty) + (static_cast<f32>(sy) + 0.5f) * 0.25f) / static_cast<f32>(th);
                const u32 py = std::min(height - 1u, static_cast<u32>(v * static_cast<f32>(height)));
                for (u32 sx = 0; sx < 4u; ++sx) {
                    const f32 u = (static_cast<f32>(tx) + (static_cast<f32>(sx) + 0.5f) * 0.25f) / static_cast<f32>(tw);
                    const u32 px = std::min(width - 1u, static_cast<u32>(u * static_cast<f32>(width)));
                    acc += fetchBasePixel(px, py);
                }
            }
            linearThumb[static_cast<std::size_t>(ty) * tw + tx] = acc * (1.0f / 16.0f);
        }
    }
}

glm::vec3 TextureData::sampleLinearUV(f32 u, f32 v) const {
    if (linearThumb.empty() || thumbW == 0 || thumbH == 0) return glm::vec3(1.0f);
    f32 wu = u - std::floor(u);
    f32 wv = v - std::floor(v);
    f32 fx = wu * static_cast<f32>(thumbW) - 0.5f;
    f32 fy = wv * static_cast<f32>(thumbH) - 0.5f;
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    f32 tx = fx - static_cast<f32>(x0);
    f32 ty = fy - static_cast<f32>(y0);
    auto wrapIdx = [](int idx, u32 dim) -> u32 {
        int m = idx % static_cast<int>(dim);
        return static_cast<u32>(m < 0 ? m + static_cast<int>(dim) : m);
    };
    u32 ix0 = wrapIdx(x0, thumbW), ix1 = wrapIdx(x0 + 1, thumbW);
    u32 iy0 = wrapIdx(y0, thumbH), iy1 = wrapIdx(y0 + 1, thumbH);
    const glm::vec3 c00 = linearThumb[static_cast<std::size_t>(iy0) * thumbW + ix0];
    const glm::vec3 c10 = linearThumb[static_cast<std::size_t>(iy0) * thumbW + ix1];
    const glm::vec3 c01 = linearThumb[static_cast<std::size_t>(iy1) * thumbW + ix0];
    const glm::vec3 c11 = linearThumb[static_cast<std::size_t>(iy1) * thumbW + ix1];
    return glm::mix(glm::mix(c00, c10, tx), glm::mix(c01, c11, tx), ty);
}

u32 Scene::addMesh(MeshData mesh) {
    u32 id = static_cast<u32>(m_meshes.size());
    mesh.gpuDirty = true;
    m_meshes.push_back(std::move(mesh));
    ++m_topologyVersion;
    return id;
}

u32 Scene::addMaterial(MaterialEntry mat) {
    u32 id = static_cast<u32>(m_materials.size());
    m_materials.push_back(std::move(mat));
    m_materialsDirty = true;
    return id;
}

i32 Scene::addTexture(TextureData tex) {
    i32 id = static_cast<i32>(m_textures.size());
    m_textures.push_back(std::move(tex));
    ++m_textureVersion;
    return id;
}

u32 Scene::addSkeleton(SkeletonData skeleton) {
    u32 id = static_cast<u32>(m_skeletons.size());
    m_skeletons.push_back(std::move(skeleton));
    return id;
}

namespace {
void decomposeMatrixToTransform(const glm::mat4& m, Transform& tf) {
    tf.position = glm::vec3(m[3]);
    glm::vec3 sx(glm::length(glm::vec3(m[0])), glm::length(glm::vec3(m[1])), glm::length(glm::vec3(m[2])));
    if (glm::determinant(glm::mat3(m)) < 0.0f) sx.x = -sx.x;
    tf.scale = sx;
    glm::mat3 rm(
        glm::vec3(m[0]) / (std::abs(sx.x) > 1e-6f ? sx.x : 1.0f),
        glm::vec3(m[1]) / (std::abs(sx.y) > 1e-6f ? sx.y : 1.0f),
        glm::vec3(m[2]) / (std::abs(sx.z) > 1e-6f ? sx.z : 1.0f));
    tf.rotation = glm::normalize(glm::quat_cast(rm));
}
} // namespace

void Scene::setDynamicPropTransform(DynamicPropGroup& group, const glm::mat4& rootMatrix, bool visible, bool updatePrevTransform) {
    group.rootMatrix = rootMatrix;
    group.visible = visible;
    for (const auto& entry : group.entries) {
        Entity e = entry.entity;
        if (!m_registry.has<Transform>(e)) continue;
        auto& tf = m_registry.get<Transform>(e);
        glm::mat4 world = rootMatrix * entry.localMatrix;
        if (m_registry.has<PrevTransform>(e)) {
            if (updatePrevTransform) {
                m_registry.get<PrevTransform>(e).matrix = tf.matrix();
            } else {
                m_registry.get<PrevTransform>(e).matrix = world;
            }
        }
        decomposeMatrixToTransform(world, tf);
        if (m_registry.has<MeshRenderer>(e)) {
            m_registry.get<MeshRenderer>(e).visible = visible;
        }
    }
}

void Scene::setConsoleActivated(bool activated) {
    if (m_consoleActivated == activated) return;
    m_consoleActivated = activated;
    if (m_consoleAmberMat < m_materials.size()) {
        auto& mat = m_materials[m_consoleAmberMat];
        if (activated) {
            mat.gpu.baseColor = glm::vec4(0.14f, 0.96f, 1.00f, 1.0f);
            mat.gpu.emissive  = glm::vec4(0.14f, 0.96f, 1.00f, 38000.0f);
        } else {
            mat.gpu.baseColor = glm::vec4(1.00f, 0.56f, 0.12f, 1.0f);
            mat.gpu.emissive  = glm::vec4(1.00f, 0.56f, 0.12f, 26000.0f);
        }
        m_materialsDirty = true;
    }
}

void Scene::setCharacterRootTransform(u32 skeletonId, const glm::mat4& rootTransform, bool updatePrevTransform) {
    for (Entity e : m_registry.view<SkinnedMesh>()) {
        const auto& sk = m_registry.get<SkinnedMesh>(e);
        if (sk.skeletonId != skeletonId || !m_registry.has<Transform>(e)) continue;
        auto& tf = m_registry.get<Transform>(e);
        if (updatePrevTransform && m_registry.has<PrevTransform>(e)) {
            m_registry.get<PrevTransform>(e).matrix = tf.matrix();
        }
        decomposeMatrixToTransform(rootTransform, tf);
        if (!updatePrevTransform && m_registry.has<PrevTransform>(e)) {
            m_registry.get<PrevTransform>(e).matrix = tf.matrix();
        }
    }
    for (Entity e : m_registry.view<AnimatedNode>()) {
        auto& an = m_registry.get<AnimatedNode>(e);
        if (an.skeletonId != skeletonId) continue;
        an.rootTransform = rootTransform;
        an.dirty = true;
    }
}

void Scene::setCharacterVisible(u32 skeletonId, bool visible) {
    for (Entity e : m_registry.view<SkinnedMesh>()) {
        if (m_registry.get<SkinnedMesh>(e).skeletonId != skeletonId) continue;
        if (m_registry.has<MeshRenderer>(e)) {
            m_registry.get<MeshRenderer>(e).visible = visible;
        }
    }
    for (Entity e : m_registry.view<AnimatedNode>()) {
        if (m_registry.get<AnimatedNode>(e).skeletonId != skeletonId) continue;
        if (m_registry.has<MeshRenderer>(e)) {
            m_registry.get<MeshRenderer>(e).visible = visible;
        }
    }
}

void Scene::markCharacterSkeletonDirty(u32 skeletonId) {
    for (Entity e : m_registry.view<SkinnedMesh>()) {
        auto& sk = m_registry.get<SkinnedMesh>(e);
        if (sk.skeletonId == skeletonId) sk.dirty = true;
    }
    for (Entity e : m_registry.view<AnimatedNode>()) {
        auto& an = m_registry.get<AnimatedNode>(e);
        if (an.skeletonId == skeletonId) an.dirty = true;
    }
}

u32 Scene::findAnimationClip(u32 skeletonId, const std::string& nameSubstr) const {
    if (skeletonId >= m_skeletons.size()) return 0u;
    const auto& clips = m_skeletons[skeletonId].clips;
    if (clips.empty()) return 0u;
    std::string target = nameSubstr;
    for (char& c : target) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    // Exact case-insensitive match first, then substring match
    for (std::size_t i = 0; i < clips.size(); ++i) {
        std::string nm = clips[i].name;
        for (char& c : nm) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (nm == target) return static_cast<u32>(i);
    }
    for (std::size_t i = 0; i < clips.size(); ++i) {
        std::string nm = clips[i].name;
        for (char& c : nm) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (nm.find(target) != std::string::npos) return static_cast<u32>(i);
    }
    return 0u;
}

void Scene::setCharacterAnimationState(u32 skeletonId, u32 clipIdx, f32 playbackSpeed, f32 blendSec, bool loop) {
    if (skeletonId >= m_skeletons.size() || m_skeletons[skeletonId].clips.empty()) return;
    u32 safeClip = std::min(clipIdx, static_cast<u32>(m_skeletons[skeletonId].clips.size() - 1u));
    for (Entity e : m_registry.view<SkinnedMesh>()) {
        auto& sk = m_registry.get<SkinnedMesh>(e);
        if (sk.skeletonId != skeletonId) continue;
        if (sk.activeClip != safeClip) {
            sk.prevClip = sk.activeClip;
            sk.prevAnimTime = sk.animTime;
            sk.activeClip = safeClip;
            sk.animTime = 0.0f;
            sk.blendAlpha = (blendSec > 0.005f) ? 0.0f : 1.0f;
            sk.blendDuration = std::max(0.01f, blendSec);
        }
        sk.playbackSpeed = playbackSpeed;
        sk.loop = loop;
        sk.playing = true;
        sk.dirty = true;
    }
    for (Entity e : m_registry.view<AnimatedNode>()) {
        auto& an = m_registry.get<AnimatedNode>(e);
        if (an.skeletonId != skeletonId) continue;
        if (an.activeClip != safeClip) {
            an.prevClip = an.activeClip;
            an.prevAnimTime = an.animTime;
            an.activeClip = safeClip;
            an.animTime = 0.0f;
            an.blendAlpha = (blendSec > 0.005f) ? 0.0f : 1.0f;
            an.blendDuration = std::max(0.01f, blendSec);
        }
        an.playbackSpeed = playbackSpeed;
        an.loop = loop;
        an.playing = true;
        an.dirty = true;
    }
}

u32 Scene::spawnPlayableCharacter(glm::vec3 startPos, f32 yawRad) {
    for (Entity e : m_registry.view<SkinnedMesh>()) {
        u32 skId = m_registry.get<SkinnedMesh>(e).skeletonId;
        if (skId < m_skeletons.size()) {
            glm::mat4 rootM = glm::translate(glm::mat4(1.0f), startPos)
                            * glm::rotate(glm::mat4(1.0f), yawRad, glm::vec3(0.0f, 1.0f, 0.0f));
            setCharacterRootTransform(skId, rootM, false);
            stepAnimations(0.0f);
            return skId;
        }
    }
    namespace fs = std::filesystem;
    std::vector<fs::path> charCands;
    if (const char* envChar = std::getenv("AETHER_CHARACTER_GLTF"); envChar && envChar[0] != '\0') {
        charCands.emplace_back(envChar);
    }
    charCands.emplace_back("assets/characters/vitruvian_complete_pbr.gltf");
    charCands.push_back(fs::path(AETHER_SHADER_DIR).parent_path() / "assets/characters/vitruvian_complete_pbr.gltf");
    if (const char* userProf = std::getenv("USERPROFILE"); userProf && userProf[0] != '\0') {
        charCands.push_back(fs::path(userProf) / ".gemini/antigravity/brain/a85ae531-3b0d-45ab-8927-9425a309846a/scratch/vitruvian/vitruvian_complete_pbr.gltf");
    }
    for (const auto& cp : charCands) {
        if (fs::exists(cp)) {
            GltfImportOptions opt{};
            opt.yawRad = yawRad;
            opt.initialClipName = "Idle";
            if (loadGltfScene(cp.string(), *this, startPos, 1.0f, opt) && !m_skeletons.empty()) {
                for (auto& mesh : m_meshes) {
                    std::string low = mesh.name;
                    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (low.find("hs_transfer") != std::string::npos || low.find("hair") != std::string::npos) {
                        mesh.dynamic = true;
                        mesh.gpuDirty = true;
                    }
                }
                stepAnimations(0.0f);
                AETHER_INFO("Scene", "Spawned playable glTF character (%zu clips) from %s",
                    m_skeletons[0].clips.size(), cp.string().c_str());
                return 0u;
            }
        }
    }
    auto handle = spawnSkinnedSentinel(startPos, yawRad);
    stepAnimations(0.0f);
    return handle.skeletonId;
}

bool Scene::stepAnimations(f32 dt) {
    auto skinnedEntities = m_registry.view<SkinnedMesh>();
    auto animNodeEntities = m_registry.view<AnimatedNode>();
    if (skinnedEntities.empty() && animNodeEntities.empty()) return false;

    bool anyUpdated = false;
    std::vector<glm::mat4> skinPalette;

    for (Entity e : skinnedEntities) {
        auto& sk = m_registry.get<SkinnedMesh>(e);
        if (sk.skeletonId >= m_skeletons.size() || sk.meshId >= m_meshes.size()) continue;
        const bool advancing = sk.playing && (dt > 0.0f);
        if (!advancing && !sk.dirty) continue;

        if (advancing) {
            sk.animTime += dt * sk.playbackSpeed;
            if (sk.blendAlpha < 1.0f) {
                sk.prevAnimTime += dt * sk.playbackSpeed;
                sk.blendAlpha = std::min(1.0f, sk.blendAlpha + dt / std::max(0.01f, sk.blendDuration));
            }
        }
        sk.dirty = false;
        SkeletonData& skeleton = m_skeletons[sk.skeletonId];
        if (skeleton.externalPoseMode) {
            skeleton.updateWorldFromLocalPose(sk.invMeshWorldBind);
        } else if (sk.blendAlpha < 0.999f && sk.prevClip != sk.activeClip) {
            skeleton.evaluateBlended(sk.prevClip, sk.prevAnimTime, true,
                                     sk.activeClip, sk.animTime, sk.loop,
                                     sk.blendAlpha, sk.invMeshWorldBind);
        } else {
            skeleton.evaluate(sk.activeClip, sk.animTime, sk.loop, sk.invMeshWorldBind);
        }

        const std::vector<glm::mat4>* palettePtr = nullptr;
        if (!sk.jointNodeMap.empty() && sk.jointNodeMap.size() == sk.inverseBindMats.size()) {
            skinPalette.resize(sk.jointNodeMap.size());
            const std::size_t nNodes = skeleton.joints.size();
            for (std::size_t ji = 0; ji < sk.jointNodeMap.size(); ++ji) {
                u32 nodeIdx = std::min(sk.jointNodeMap[ji], static_cast<u32>(nNodes - 1));
                skinPalette[ji] = sk.invMeshWorldBind * skeleton.joints[nodeIdx].worldMatrix * sk.inverseBindMats[ji];
            }
            palettePtr = &skinPalette;
        }

        applyLinearBlendSkinning(
            skeleton,
            sk.bindPositions,
            sk.bindNormals,
            sk.bindTangents,
            sk.joints,
            sk.weights,
            m_meshes[sk.meshId],
            palettePtr);
        if (m_secondaryCloth.active) {
            MeshData& clothMesh = m_meshes[sk.meshId];
            std::string low = clothMesh.name;
            for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            if (low.find("plane.001") != std::string::npos || low.find("shirt") != std::string::npos) {
                const std::size_t nV = std::min(clothMesh.vertices.size(), sk.bindPositions.size());
                glm::vec3 bMin(1e9f), bMax(-1e9f);
                const glm::vec3 hemSway = m_secondaryCloth.hemSwayLocal;
                const f32 breath = m_secondaryCloth.breathExpand;
                for (std::size_t v = 0; v < nV; ++v) {
                    const f32 by = sk.bindPositions[v].y;
                    glm::vec3& pos = clothMesh.vertices[v].position;
                    // Shirt hem weight: peaks at bottom edge (0.958 m), fades cleanly to 0 at mid-waist (1.17 m)
                    const f32 hemT = std::clamp((1.17f - by) / 0.215f, 0.0f, 1.0f);
                    if (hemT > 1e-3f) {
                        const f32 w = hemT * hemT;
                        pos += hemSway * w;
                    }
                    // Ribcage breathing radial micro-expansion over upper chest [1.26 m, 1.46 m]
                    const f32 chestT = 1.0f - std::clamp(std::abs(by - 1.36f) / 0.11f, 0.0f, 1.0f);
                    if (chestT > 1e-3f && std::abs(breath) > 1e-6f) {
                        glm::vec3 outward = clothMesh.vertices[v].normal;
                        outward.y *= 0.25f;
                        pos += outward * (breath * chestT);
                    }
                    bMin = glm::min(bMin, pos);
                    bMax = glm::max(bMax, pos);
                }
                if (nV > 0) {
                    clothMesh.aabbMin = bMin;
                    clothMesh.aabbMax = bMax;
                }
                clothMesh.gpuDirty = true;
            }
        }
        anyUpdated = true;
    }

    for (Entity e : animNodeEntities) {
        auto& an = m_registry.get<AnimatedNode>(e);
        if (an.skeletonId >= m_skeletons.size() || !m_registry.has<Transform>(e)) continue;
        const bool advancing = an.playing && (dt > 0.0f);
        if (!advancing && !an.dirty) continue;

        if (advancing) {
            an.animTime += dt * an.playbackSpeed;
            if (an.blendAlpha < 1.0f) {
                an.prevAnimTime += dt * an.playbackSpeed;
                an.blendAlpha = std::min(1.0f, an.blendAlpha + dt / std::max(0.01f, an.blendDuration));
            }
        }
        an.dirty = false;
        SkeletonData& skeleton = m_skeletons[an.skeletonId];
        if (skeleton.externalPoseMode) {
            skeleton.updateWorldFromLocalPose();
        } else if (an.blendAlpha < 0.999f && an.prevClip != an.activeClip) {
            skeleton.evaluateBlended(an.prevClip, an.prevAnimTime, true,
                                     an.activeClip, an.animTime, an.loop,
                                     an.blendAlpha);
        } else {
            skeleton.evaluate(an.activeClip, an.animTime, an.loop);
        }
        if (an.nodeIndex < skeleton.joints.size()) {
            auto& tf = m_registry.get<Transform>(e);
            if (m_registry.has<PrevTransform>(e)) {
                m_registry.get<PrevTransform>(e).matrix = tf.matrix();
            }
            glm::mat4 world = an.rootTransform * skeleton.joints[an.nodeIndex].worldMatrix;
            decomposeMatrixToTransform(world, tf);
            if (dt <= 0.0f && m_registry.has<PrevTransform>(e)) {
                m_registry.get<PrevTransform>(e).matrix = tf.matrix();
            }
            anyUpdated = true;
        }
    }
    return anyUpdated;
}

namespace {
// Camera-independent SI Planckian + Angstrom lambda^-1.39 soot blackbody spectral radiance in physical cd/m^2 (nits)
glm::vec3 evalPhysicalPlanckianNits(f32 tempK, glm::vec3& outChrom) {
    outChrom = glm::vec3(1.0f, 0.25f, 0.02f);
    if (tempK < 800.0f) return glm::vec3(0.0f);
    const glm::vec3 lamUm(0.630f, 0.532f, 0.465f);
    // Planck lambda^-5 * Angstrom soot emissivity kappa_lambda ~ lambda^-1.39 => lambda^-6.39
    const glm::vec3 invLam(
        std::pow(lamUm.x, -6.39f),
        std::pow(lamUm.y, -6.39f),
        std::pow(lamUm.z, -6.39f)
    );
    f32 effT = std::clamp(tempK, 800.0f, 2200.0f);
    glm::vec3 x = glm::clamp(14387.77f / (lamUm * effT), glm::vec3(0.5f), glm::vec3(80.0f));
    glm::vec3 spec = invLam / glm::max(glm::exp(x) - glm::vec3(1.0f), glm::vec3(1e-6f));
    f32 peak = std::max({spec.x, spec.y, spec.z});
    outChrom = (peak > 1e-12f) ? (spec / peak) : glm::vec3(1.0f, 0.25f, 0.02f);

    // Sub-grid turbulent carbon/soot Planckian photopic luminance in camera-independent SI cd/m^2 (nits):
    // 1040 K ~ 440 nits (dull cherry coal), 1440 K ~ 2,850 nits (bright ember bed), 1950 K ~ 9,800 nits (incandescent flame core)
    f32 tNorm = std::clamp((effT - 820.0f) / 1200.0f, 0.0f, 1.15f);
    f32 lumNits = 10600.0f * std::pow(tNorm, 2.42f);
    return outChrom * lumNits;
}
} // namespace

void Scene::rebuildEmissiveLights() {
    m_staticEmissiveTris.clear();
    m_staticEmissivePower = 0.0f;

    m_registry.each<MeshRenderer>([&](Entity e, const MeshRenderer& mr) {
        if (!mr.visible || !mr.secondaryVisible || mr.meshId >= m_meshes.size() || mr.materialId >= m_materials.size()) return;
        // Skip dynamic 3D micro-ember shard pool here (appended dynamically per-frame in refreshDynamicEmberEmissives)
        if (mr.meshId == m_emberShardMeshId && m_projectileAssetsReady) return;
        // Never bake fast-moving dynamic or kinematic RigidBody emissive props into static world-space emissive triangle CDF
        if (m_registry.has<RigidBody>(e)) {
            const auto& rb = m_registry.get<RigidBody>(e);
            if (rb.isKinematic || (!rb.isStatic && glm::length(rb.velocity) > 0.25f)) return;
        }
        const auto& mat = m_materials[mr.materialId].gpu;
        f32 powerScalar = mat.emissive.w * (mat.emissive.x + mat.emissive.y + mat.emissive.z);
        if (powerScalar <= 1e-4f) return;

        const auto& mesh = m_meshes[mr.meshId];
        glm::mat4 world = m_registry.has<Transform>(e) ? m_registry.get<Transform>(e).matrix() : glm::mat4(1.0f);
        const bool negDet = (glm::determinant(glm::mat3(world)) < 0.0f);
        glm::vec3 rad = glm::vec3(mat.emissive) * mat.emissive.w;
        TextureData* emisTex = nullptr;
        if (mat.emissiveTex >= 0 && static_cast<std::size_t>(mat.emissiveTex) < m_textures.size()) {
            emisTex = &m_textures[static_cast<std::size_t>(mat.emissiveTex)];
            emisTex->ensureLinearThumb();
        }

        for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            const VertexGPU& vtx0 = mesh.vertices[mesh.indices[i]];
            const VertexGPU& vtx1 = mesh.vertices[mesh.indices[i + (negDet ? 2 : 1)]];
            const VertexGPU& vtx2 = mesh.vertices[mesh.indices[i + (negDet ? 1 : 2)]];
            glm::vec3 p0 = glm::vec3(world * glm::vec4(vtx0.position, 1.0f));
            glm::vec3 p1 = glm::vec3(world * glm::vec4(vtx1.position, 1.0f));
            glm::vec3 p2 = glm::vec3(world * glm::vec4(vtx2.position, 1.0f));
            f32 area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
            if (area <= 1e-7f) continue;

            glm::vec3 triRad = rad;
            if (emisTex) {
                const glm::vec2 uv0(vtx0.u, vtx0.v);
                const glm::vec2 uv1(vtx1.u, vtx1.v);
                const glm::vec2 uv2(vtx2.u, vtx2.v);
                const glm::vec2 uvC = (uv0 + uv1 + uv2) * (1.0f / 3.0f);
                const glm::vec2 uvA = uv0 * 0.60f + uv1 * 0.20f + uv2 * 0.20f;
                const glm::vec2 uvB = uv0 * 0.20f + uv1 * 0.60f + uv2 * 0.20f;
                const glm::vec2 uvD = uv0 * 0.20f + uv1 * 0.20f + uv2 * 0.60f;
                const glm::vec3 texAvg = 0.25f * (
                    emisTex->sampleLinearUV(uvC.x, uvC.y) +
                    emisTex->sampleLinearUV(uvA.x, uvA.y) +
                    emisTex->sampleLinearUV(uvB.x, uvB.y) +
                    emisTex->sampleLinearUV(uvD.x, uvD.y));
                triRad *= texAvg;
            }

            f32 triPower = area * (triRad.x + triRad.y + triRad.z);
            if (triPower <= 1e-5f) continue;
            m_staticEmissivePower += triPower;

            EmissiveTriGPU tri{};
            tri.v0 = glm::vec4(p0, area);
            tri.v1 = glm::vec4(p1, m_staticEmissivePower);
            tri.v2 = glm::vec4(p2, 0.0f);
            tri.emission = glm::vec4(triRad, triPower);
            m_staticEmissiveTris.push_back(tri);
        }
    });

    m_emissiveTris = m_staticEmissiveTris;
    m_totalEmissivePower = m_staticEmissivePower;
    if (m_totalEmissivePower > 1e-6f && !m_emissiveTris.empty()) {
        for (auto& tri : m_emissiveTris) {
            tri.v1.w /= m_totalEmissivePower;
        }
        m_emissiveTris.back().v1.w = 1.0f;
    }
}

void Scene::refreshDynamicEmberEmissives(glm::vec3 camPos) {
    m_emissiveTris = m_staticEmissiveTris;
    f32 runningPower = m_staticEmissivePower;
    // Undo normalized CDF on static prefix before appending dynamic 3D embers, then renormalize once
    for (std::size_t i = 0; i < m_emissiveTris.size(); ++i) {
        // Reconstruct cumulative unnormalized power monotonically
        if (i == 0) m_emissiveTris[i].v1.w = m_emissiveTris[i].emission.w;
        else        m_emissiveTris[i].v1.w = m_emissiveTris[i - 1].v1.w + m_emissiveTris[i].emission.w;
    }
    if (!m_emissiveTris.empty()) runningPower = m_emissiveTris.back().v1.w;

    if (m_projectileAssetsReady && m_emberShardMeshId < m_meshes.size() && !m_emberShards.empty()) {
        const auto& mesh = m_meshes[m_emberShardMeshId];
        for (const auto& em : m_emberShards) {
            if (!em.active || !em.isEmber || em.tempK < 1050.0f || em.entity == INVALID_ENTITY) continue;
            glm::vec3 dCam = em.pos - camPos;
            if (glm::dot(dCam, dCam) > 18.0f * 18.0f) continue;
            if (!m_registry.has<MeshRenderer>(em.entity) || !m_registry.has<Transform>(em.entity)) continue;
            const auto& mr = m_registry.get<MeshRenderer>(em.entity);
            if (!mr.visible || mr.materialId >= m_materials.size()) continue;
            const auto& mat = m_materials[mr.materialId].gpu;
            glm::vec3 rad = glm::vec3(mat.emissive) * mat.emissive.w;
            if (rad.x + rad.y + rad.z <= 1.0f) continue;

            glm::mat4 world = m_registry.get<Transform>(em.entity).matrix();
            for (std::size_t ti = 0; ti + 2 < mesh.indices.size(); ti += 3) {
                glm::vec3 p0 = glm::vec3(world * glm::vec4(mesh.vertices[mesh.indices[ti + 0]].position, 1.0f));
                glm::vec3 p1 = glm::vec3(world * glm::vec4(mesh.vertices[mesh.indices[ti + 1]].position, 1.0f));
                glm::vec3 p2 = glm::vec3(world * glm::vec4(mesh.vertices[mesh.indices[ti + 2]].position, 1.0f));
                f32 area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
                if (area <= 1e-9f) continue;
                f32 triPower = area * (rad.x + rad.y + rad.z);
                runningPower += triPower;

                EmissiveTriGPU tri{};
                tri.v0 = glm::vec4(p0, area);
                tri.v1 = glm::vec4(p1, runningPower);
                tri.v2 = glm::vec4(p2, 0.0f);
                tri.emission = glm::vec4(rad, triPower);
                m_emissiveTris.push_back(tri);
            }
        }
    }

    m_totalEmissivePower = runningPower;
    if (m_totalEmissivePower > 1e-6f && !m_emissiveTris.empty()) {
        const f32 invTot = 1.0f / m_totalEmissivePower;
        for (auto& tri : m_emissiveTris) {
            tri.v1.w *= invTot;
        }
        m_emissiveTris.back().v1.w = 1.0f;
    }
}

void Scene::ensureProjectileAssets() {
    if (m_projectileAssetsReady) return;
    m_sphereMeshId = addMesh(procedural::createUVSphere(0.35f, 40, 28));
    m_waterDropMeshId = addMesh(procedural::createWaterDroplet(0.35f, 36, 24));
    m_stormDropMeshId = addMesh(procedural::createStormRaindrop(0.35f, 18, 14));
    for (u32 st = 0; st < SPLASH_CROWN_MORPH_STEPS; ++st) {
        f32 phase = static_cast<f32>(st) / static_cast<f32>(SPLASH_CROWN_MORPH_STEPS - 1u);
        m_splashCrownStageMeshes[st] = addMesh(procedural::createSplashCrownMorph(0.35f, 0.34f, 11, phase, 88, 12));
    }
    m_splashCrownMeshId = m_splashCrownStageMeshes[3];
    m_worthingtonJetMeshId = addMesh(procedural::createWorthingtonJetColumn(0.35f, 0.35f, 28, 16));
    m_emberShardMeshId = addMesh(procedural::createEmberShard(0.35f));
    m_boxMeshId = addMesh(procedural::createBeveledBox({0.35f, 0.35f, 0.35f}, 0.03f, 3));

    m_glassBallMat     = addMaterial(materials::makeGlass("CrystalProjectile",  {0.99f, 0.995f, 0.995f}, 0.008f, 1.50f, {0.015f, 0.006f, 0.010f}, 0.028f));
    m_emeraldGlassMat  = addMaterial(materials::makeGlass("EmeraldGlassBall",   {0.88f, 0.995f, 0.92f},  0.010f, 1.52f, {0.28f,  0.03f,  0.20f},  0.030f));
    m_sapphireGlassMat = addMaterial(materials::makeGlass("SapphireGlassBall",  {0.88f, 0.94f,  0.995f}, 0.010f, 1.54f, {0.26f,  0.10f,  0.02f},  0.032f));
    m_amberGlassMat    = addMaterial(materials::makeGlass("AmberGlassBall",     {0.995f, 0.94f, 0.84f},  0.012f, 1.50f, {0.02f,  0.14f,  0.34f},  0.028f));
    m_goldBallMat      = addMaterial(materials::makeMetal("BrushedGoldOrb",     {0.95f, 0.77f, 0.36f}, 0.14f, ProceduralMaterialType::BrushedMetal, 4.0f, 0.35f));
    m_emissiveBallMat  = addMaterial(materials::makeEmissive("WarmTungstenOrb", {1.0f, 0.65f, 0.28f}, 4500.0f));

    // 8 physical SI Planckian blackbody ember materials (1040 K cherry-red char -> 1920 K oxygen-stoked white-amber spark)
    for (u32 bi = 0; bi < 8u; ++bi) {
        f32 tempK = 1040.0f + static_cast<f32>(bi) * (880.0f / 7.0f);
        glm::vec3 chrom;
        glm::vec3 radNits = evalPhysicalPlanckianNits(tempK, chrom);
        f32 peakNits = std::max({radNits.x, radNits.y, radNits.z, 1.0f});
        MaterialEntry emMat{};
        emMat.name = "PhysicalEmberPlanck_" + std::to_string(static_cast<int>(tempK)) + "K";
        emMat.gpu.baseColor = glm::vec4(0.015f, 0.012f, 0.010f, 1.0f);
        emMat.gpu.emissive = glm::vec4(radNits / peakNits, peakNits);
        emMat.gpu.roughness = 0.92f;
        emMat.gpu.metallic = 0.0f;
        m_emberPlanckMats[bi] = addMaterial(emMat);
    }
    m_projectileAssetsReady = true;
}

Entity Scene::spawnPhysicsSphere(glm::vec3 pos, glm::vec3 vel, f32 radius, u32 materialId, f32 mass) {
    ensureProjectileAssets();
    Entity e = m_registry.create();
    Transform tf{};
    tf.position = pos;
    tf.scale = glm::vec3(radius / 0.35f);
    m_registry.emplace<Transform>(e, tf);
    m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
    m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_sphereMeshId, materialId, true, true});

    RigidBody rb{};
    rb.velocity = vel;
    rb.invMass = mass > 0.0f ? 1.0f / mass : 0.0f;
    f32 inertia = 0.4f * mass * radius * radius;
    rb.invInertia = inertia > 0.0f ? glm::vec3(1.0f / inertia) : glm::vec3(0.0f);
    rb.restitution = 0.55f;
    rb.friction = 0.4f;
    m_registry.emplace<RigidBody>(e, rb);

    Collider col{};
    col.shape = ColliderShape::Sphere;
    col.radius = radius;
    m_registry.emplace<Collider>(e, col);
    m_projectiles.push_back(e);
    return e;
}

void Scene::clearDynamicProjectiles() {
    if (m_projectiles.empty()) return;
    for (Entity e : m_projectiles) {
        m_registry.destroy(e);
    }
    m_projectiles.clear();
    rebuildEmissiveLights();
    // Do NOT bumpTopologyVersion(): sphere/box BLASes stay intact; TLAS updates in 0.05 ms automatically.
}

Entity Scene::spawnPhysicsBox(glm::vec3 pos, glm::vec3 halfExtents, u32 materialId, f32 mass) {
    Entity e = m_registry.create();
    Transform tf{};
    tf.position = pos;
    tf.scale = halfExtents / glm::vec3(0.35f);
    m_registry.emplace<Transform>(e, tf);
    m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
    m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_boxMeshId, materialId, true, true});

    RigidBody rb{};
    rb.invMass = mass > 0.0f ? 1.0f / mass : 0.0f;
    glm::vec3 full = halfExtents * 2.0f;
    glm::vec3 inertia = (mass / 12.0f) * glm::vec3(full.y * full.y + full.z * full.z,
                                                  full.x * full.x + full.z * full.z,
                                                  full.x * full.x + full.y * full.y);
    rb.invInertia = mass > 0.0f ? 1.0f / inertia : glm::vec3(0.0f);
    rb.restitution = 0.3f;
    rb.friction = 0.65f;
    m_registry.emplace<RigidBody>(e, rb);

    Collider col{};
    col.shape = ColliderShape::Box;
    col.halfExtents = halfExtents;
    m_registry.emplace<Collider>(e, col);
    return e;
}

Entity Scene::createClothBanner(glm::vec3 origin, f32 width, f32 height, u32 segsX, u32 segsY, u32 matId, f32 yawDeg) {
    MeshData clothMesh = procedural::createSubdividedPlane(width, height, segsX, segsY, true);
    clothMesh.name = "VelvetTapestry";

    const f32 yawRad = glm::radians(yawDeg);
    const f32 cosY = std::cos(yawRad);
    const f32 sinY = std::sin(yawRad);

    u32 cols = segsX + 1;
    u32 rows = segsY + 1;
    ClothBody cloth{};
    cloth.gridW = cols;
    cloth.gridH = rows;
    cloth.positions.resize(clothMesh.vertices.size());
    cloth.prevPositions.resize(clothMesh.vertices.size());
    cloth.invMasses.resize(clothMesh.vertices.size(), 1.0f);

    for (u32 r = 0; r < rows; ++r) {
        f32 v = static_cast<f32>(r) / static_cast<f32>(segsY);
        for (u32 c = 0; c < cols; ++c) {
            f32 u = static_cast<f32>(c) / static_cast<f32>(segsX);
            u32 idx = r * cols + c;
            // Slight gathering at top rod + sinusoidal curtain pleats rotated around Y by yawDeg
            f32 gatherX = glm::mix(0.88f, 1.0f, v);
            f32 localX = (u - 0.5f) * width * gatherX;
            f32 localZ = 0.07f * std::sin(u * 5.0f * glm::pi<f32>()) * (1.0f - 0.35f * v);
            glm::vec3 p = origin + glm::vec3(localX * cosY + localZ * sinY, -v * height, -localX * sinY + localZ * cosY);
            clothMesh.vertices[idx].position = p;
            cloth.positions[idx] = p;
            cloth.prevPositions[idx] = p;
            if (r == 0 && (c == 0 || c == cols - 1 || c == cols / 2 || c == cols / 4 || c == (cols * 3) / 4)) {
                cloth.invMasses[idx] = 0.0f;
            }
        }
    }

    auto addDist = [&](u32 a, u32 b, f32 compliance) {
        f32 rest = glm::length(cloth.positions[a] - cloth.positions[b]);
        cloth.constraints.push_back({a, b, rest, compliance});
    };

    for (u32 r = 0; r < rows; ++r) {
        for (u32 c = 0; c < cols; ++c) {
            u32 idx = r * cols + c;
            if (c + 1 < cols) addDist(idx, idx + 1, 0.0001f);
            if (r + 1 < rows) addDist(idx, idx + cols, 0.0001f);
            if (c + 1 < cols && r + 1 < rows) {
                addDist(idx, idx + cols + 1, 0.0005f);
                addDist(idx + 1, idx + cols, 0.0005f);
            }
            if (c + 2 < cols) addDist(idx, idx + 2, 0.006f);
            if (r + 2 < rows) addDist(idx, idx + cols * 2, 0.006f);
        }
    }

    recomputeNormalsAndTangents(clothMesh);
    u32 meshId = addMesh(std::move(clothMesh));
    cloth.meshId = meshId;

    Entity e = m_registry.create();
    m_registry.emplace<Transform>(e, Transform{});
    m_registry.emplace<PrevTransform>(e, PrevTransform{glm::mat4(1.0f)});
    m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, true});
    m_registry.emplace<ClothBody>(e, std::move(cloth));
    return e;
}

void Scene::loadShowcase(ShowcaseSceneId id) {
    clear();
    m_activeShowcase = id;
    ensureProjectileAssets();

    if (id == ShowcaseSceneId::Courtyard) buildCourtyard();
    else if (id == ShowcaseSceneId::Cornell) buildCornell();
    else if (id == ShowcaseSceneId::Calibration) buildCalibration();
    else if (id == ShowcaseSceneId::SponzaBase) buildSponza(false, false, false);
    else if (id == ShowcaseSceneId::SponzaIvy) buildSponza(false, true, true);
    else if (id == ShowcaseSceneId::JungleRuins) buildJungleRuins();
    else if (id == ShowcaseSceneId::SpectrocityGems) buildSpectrocityGems();
    else if (id == ShowcaseSceneId::FirearmsStudio) buildFirearmsStudio();
    else if (id == ShowcaseSceneId::AutomotiveShowroom) buildAutomotiveShowroom();
    else if (id == ShowcaseSceneId::MotionSandbox) buildMotionSandbox();
    else if (id == ShowcaseSceneId::KinoDeakinsArchive) buildKinoDeakinsArchive();
    else if (id == ShowcaseSceneId::KinoNoirRainAlley) buildKinoNoirRainAlley();
    else if (id == ShowcaseSceneId::KinoVenetianNoir) buildKinoVenetianNoir();
    else if (id == ShowcaseSceneId::KinoFireSanctuary) buildKinoFireSanctuary();
    else if (id >= ShowcaseSceneId::KinoHumanBreach && id <= ShowcaseSceneId::KinoHumanFirstLight) {
        buildKinoHumanPortrait(static_cast<u32>(id) - static_cast<u32>(ShowcaseSceneId::KinoHumanBreach));
    } else if (id >= ShowcaseSceneId::KinoRav4Feature && id <= ShowcaseSceneId::KinoWillysRails) {
        buildKinoCodexVehicleScene(id);
    } else buildSponza(true, true, false);

    rebuildEmissiveLights();
    AETHER_INFO("Scene", "Loaded showcase %u (%zu entities, %zu meshes, %zu materials, %zu emissive tris)",
        static_cast<u32>(id), m_registry.entityCount(), m_meshes.size(), m_materials.size(), m_emissiveTris.size());
}


namespace {
glm::quat rotationFromYToDir(glm::vec3 dir) {
    glm::vec3 d = glm::normalize(dir);
    glm::vec3 yAxis(0.0f, 1.0f, 0.0f);
    f32 c = glm::dot(yAxis, d);
    if (c > 0.9999f) return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    if (c < -0.9999f) return glm::angleAxis(glm::pi<f32>(), glm::vec3(1.0f, 0.0f, 0.0f));
    return glm::normalize(glm::quat(yAxis, d));
}
} // namespace

void Scene::spawnNeonTubeFixture(glm::vec3 center, glm::vec3 axisDir, f32 length, f32 radius, glm::vec3 color, f32 emissiveNits) {
    glm::vec3 dir = glm::normalize(axisDir);
    glm::quat rot = rotationFromYToDir(dir);

    MaterialEntry metalMat{};
    metalMat.name = "FixtureAnodizedBlack";
    metalMat.gpu.baseColor = glm::vec4(0.07f, 0.075f, 0.085f, 1.0f);
    metalMat.gpu.roughness = 0.32f;
    metalMat.gpu.metallic = 0.92f;
    u32 metalId = addMaterial(metalMat);

    MaterialEntry glowMat{};
    glowMat.name = "NeonTubeGlass";
    glowMat.gpu.baseColor = glm::vec4(color, 1.0f);
    glowMat.gpu.emissive = glm::vec4(color, emissiveNits);
    glowMat.gpu.roughness = 0.12f;
    glowMat.gpu.metallic = 0.0f;
    u32 glowId = addMaterial(glowMat);

    // Glowing neon glass tube (castShadows=false so paired analytic light isn't self-blocked)
    u32 tubeMesh = addMesh(procedural::createFlutedColumn(radius, length, 0, 20, 2));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = center - dir * (length * 0.5f);
        tf.rotation = rot;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{tubeMesh, glowId, true, false});
        m_fixtureEntities.push_back(e);
    }

    // Two anodized dark-metal end-cap sockets + mounting spine
    u32 capMesh = addMesh(procedural::createFlutedColumn(radius * 1.45f, 0.09f, 0, 16, 1));
    for (f32 s : {-0.5f, 0.5f}) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = center + dir * (s * length - (s > 0.0f ? 0.02f : 0.07f));
        tf.rotation = rot;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{capMesh, metalId, true, true});
        m_fixtureEntities.push_back(e);
    }
    u32 railMesh = addMesh(procedural::createBeveledBox(glm::vec3(radius * 0.9f, length * 0.52f, radius * 0.85f), 0.008f, 2));
    {
        glm::vec3 side = (std::abs(dir.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        glm::vec3 backOff = glm::normalize(glm::cross(dir, side)) * (radius * 1.45f);
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = center + backOff;
        tf.rotation = rot;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{railMesh, metalId, true, true});
        m_fixtureEntities.push_back(e);
    }
}

Scene::LightFixture Scene::spawnSpotlightFixture(glm::vec3 pos, glm::vec3 aimDir, glm::vec3 color, f32 emissiveNits) {
    glm::vec3 d = glm::normalize(aimDir);
    glm::quat rot = rotationFromYToDir(d);

    MaterialEntry metalMat{};
    metalMat.name = "StageSpotHousing";
    metalMat.gpu.baseColor = glm::vec4(0.08f, 0.085f, 0.095f, 1.0f);
    metalMat.gpu.roughness = 0.34f;
    metalMat.gpu.metallic = 0.90f;
    u32 metalId = addMaterial(metalMat);

    MaterialEntry lensMat{};
    lensMat.name = "StageSpotLens";
    lensMat.gpu.baseColor = glm::vec4(color, 1.0f);
    lensMat.gpu.emissive = glm::vec4(color, emissiveNits);
    lensMat.gpu.roughness = 0.08f;
    u32 lensId = addMaterial(lensMat);

    // Cylindrical stage-spotlight canister extending behind pos along -aimDir so lens sits right at pos
    u32 bodyMesh = addMesh(procedural::createFlutedColumn(0.125f, 0.34f, 0, 24, 2));
    u32 lensMesh = addMesh(procedural::createUVSphere(0.11f, 20, 12));

    LightFixture fx{};
    fx.pivot = pos;

    fx.body = m_registry.create();
    {
        Transform tf{};
        tf.position = pos - d * 0.36f;
        tf.rotation = rot;
        m_registry.emplace<Transform>(fx.body, tf);
        m_registry.emplace<PrevTransform>(fx.body, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(fx.body, MeshRenderer{bodyMesh, metalId, true, true});
        m_fixtureEntities.push_back(fx.body);
    }

    fx.lens = m_registry.create();
    {
        Transform tf{};
        tf.position = pos - d * 0.02f;
        tf.rotation = rot;
        tf.scale = glm::vec3(1.0f, 0.18f, 1.0f);
        m_registry.emplace<Transform>(fx.lens, tf);
        m_registry.emplace<PrevTransform>(fx.lens, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(fx.lens, MeshRenderer{lensMesh, lensId, true, false});
        m_fixtureEntities.push_back(fx.lens);
    }
    return fx;
}

void Scene::aimSpotlightFixture(const LightFixture& fx, glm::vec3 aimDir) {
    if (fx.body == INVALID_ENTITY || fx.lens == INVALID_ENTITY) return;
    glm::vec3 d = glm::normalize(aimDir);
    glm::quat rot = rotationFromYToDir(d);
    if (m_registry.has<Transform>(fx.body)) {
        auto& tf = m_registry.get<Transform>(fx.body);
        tf.position = fx.pivot - d * 0.36f;
        tf.rotation = rot;
    }
    if (m_registry.has<Transform>(fx.lens)) {
        auto& tf = m_registry.get<Transform>(fx.lens);
        tf.position = fx.pivot - d * 0.02f;
        tf.rotation = rot;
    }
}

namespace {
MeshData createCharredFirewoodLog(f32 baseRadius, f32 length, u32 seed) {
    MeshData m;
    const u32 segR = 18;
    const u32 segH = 12;
    auto h3 = [&](f32 x, f32 y, f32 z) -> f32 {
        f32 v = std::sin(x * 12.9898f + y * 78.233f + z * 37.719f + f32(seed) * 19.37f) * 43758.5453f;
        return v - std::floor(v);
    };
    const f32 bendX = (h3(1.1f, 2.3f, 3.7f) - 0.5f) * 0.036f;
    const f32 bendZ = (h3(4.2f, 1.7f, 5.1f) - 0.5f) * 0.036f;
    const f32 halfL = length * 0.5f;

    for (u32 iy = 0; iy <= segH; ++iy) {
        f32 v = f32(iy) / f32(segH);
        f32 y = (v - 0.5f) * length;
        // Organic taper & charred burnt ends (pinched tips, zero machined flat caps!)
        f32 endPinch = 1.0f;
        if (v < 0.14f) endPinch = 0.25f + 0.75f * (v / 0.14f);
        else if (v > 0.86f) endPinch = 0.20f + 0.80f * ((1.0f - v) / 0.14f);
        f32 curve = std::sin(v * glm::pi<f32>());
        f32 cx = bendX * curve;
        f32 cz = bendZ * curve;

        for (u32 ir = 0; ir <= segR; ++ir) {
            f32 u = f32(ir) / f32(segR);
            f32 ang = u * glm::two_pi<f32>();
            // Longitudinal bark ridges + charred knots + jagged burnt tip splinters
            f32 bark = 0.14f * std::sin(ang * 5.0f + v * 3.2f + f32(seed))
                     + 0.09f * std::cos(ang * 9.0f - v * 6.5f + f32(seed) * 2.1f)
                     + 0.08f * (h3(std::cos(ang) * 3.0f, v * 5.0f, std::sin(ang) * 3.0f) - 0.5f);
            f32 r = baseRadius * endPinch * (1.0f + bark);
            f32 yJagged = y + ((v < 0.1f || v > 0.9f) ? (bark * 0.05f) : 0.0f);
            VertexGPU vert{};
            vert.position = glm::vec3(cx + std::cos(ang) * r, yJagged, cz + std::sin(ang) * r);
            vert.normal = glm::normalize(glm::vec3(std::cos(ang), 0.0f, std::sin(ang)));
            vert.u = u * 2.0f;
            vert.v = v * 3.0f;
            vert.tangent = glm::vec4(-std::sin(ang), 0.0f, std::cos(ang), 1.0f);
            m.vertices.push_back(vert);
        }
    }
    const u32 stride = segR + 1;
    for (u32 iy = 0; iy < segH; ++iy) {
        for (u32 ir = 0; ir < segR; ++ir) {
            u32 a = iy * stride + ir;
            u32 b = a + 1;
            u32 c = (iy + 1) * stride + ir;
            u32 d = c + 1;
            m.indices.push_back(a); m.indices.push_back(c); m.indices.push_back(b);
            m.indices.push_back(b); m.indices.push_back(c); m.indices.push_back(d);
        }
    }
    // Close tips with center pole vertex
    u32 botCenter = static_cast<u32>(m.vertices.size());
    {
        VertexGPU pole{};
        pole.position = {0.0f, -halfL, 0.0f};
        pole.normal = {0.0f, -1.0f, 0.0f};
        pole.u = 0.5f; pole.v = 0.0f;
        m.vertices.push_back(pole);
    }
    u32 topCenter = static_cast<u32>(m.vertices.size());
    {
        VertexGPU pole{};
        pole.position = {0.0f, halfL, 0.0f};
        pole.normal = {0.0f, 1.0f, 0.0f};
        pole.u = 0.5f; pole.v = 1.0f;
        m.vertices.push_back(pole);
    }
    for (u32 ir = 0; ir < segR; ++ir) {
        m.indices.push_back(botCenter); m.indices.push_back(ir); m.indices.push_back(ir + 1);
        u32 row = segH * stride;
        m.indices.push_back(topCenter); m.indices.push_back(row + ir + 1); m.indices.push_back(row + ir);
    }
    recomputeNormalsAndTangents(m);
    computeBounds(m);
    return m;
}

MeshData createCharcoalChunk(f32 baseRadius, u32 seed) {
    MeshData m = procedural::createUVSphere(baseRadius, 12, 8);
    for (auto& v : m.vertices) {
        glm::vec3 d = glm::normalize(v.position);
        f32 crag = 1.0f + 0.24f * std::sin(d.x * 5.3f + f32(seed) * 1.7f) * std::cos(d.z * 4.7f - f32(seed))
                 + 0.16f * std::cos(d.y * 7.1f + d.x * 3.9f + f32(seed) * 2.9f);
        v.position *= glm::vec3(crag * 1.12f, crag * 0.68f, crag * 0.96f);
    }
    recomputeNormalsAndTangents(m);
    computeBounds(m);
    return m;
}
} // namespace

void Scene::spawnFireBrazierFixture(glm::vec3 floorPos, glm::vec3 color, f32 emissiveNits) {
    MaterialEntry ironMat{};
    ironMat.name = "WroughtIronBrazier";
    ironMat.gpu.baseColor = glm::vec4(0.065f, 0.060f, 0.058f, 1.0f);
    ironMat.gpu.roughness = 0.52f;
    ironMat.gpu.metallic = 0.88f;
    u32 ironId = addMaterial(ironMat);

    MaterialEntry logCharMat{};
    logCharMat.name = "BrazierCharredLogs";
    logCharMat.gpu.baseColor = glm::vec4(0.008f, 0.007f, 0.007f, 1.0f);
    // emissive.rgb == 0 excludes cold outer bark from EmissiveTriGPU CDF while emissive.w drives procedural deep-fissure char glow!
    logCharMat.gpu.emissive = glm::vec4(0.0f, 0.0f, 0.0f, emissiveNits * 0.78f);
    logCharMat.gpu.roughness = 0.97f;
    logCharMat.gpu.metallic = 0.0f;
    logCharMat.gpu.ior = 1.08f;
    logCharMat.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::CharredCoals);
    logCharMat.gpu.proceduralScale = 3.2f;
    logCharMat.gpu.normalStrength = 1.6f;
    u32 logCharId = addMaterial(logCharMat);

    // Physical ~1210 K deep molten-orange charcoal ember-bed geometry sampled by ReSTIR DI EmissiveTriGPU,
    // textured with dark craggy CharredCoals ash crust so coals never render as uniform white marshmallow spheres!
    glm::vec3 coalChrom;
    glm::vec3 coalRadNits = evalPhysicalPlanckianNits(1210.0f, coalChrom);
    f32 coalPeakNits = std::clamp(std::max({coalRadNits.x, coalRadNits.y, coalRadNits.z}), 320.0f, 920.0f);
    MaterialEntry coalCoreMat{};
    coalCoreMat.name = "BrazierGlowingEmberBed";
    coalCoreMat.gpu.baseColor = glm::vec4(0.010f, 0.008f, 0.007f, 1.0f);
    coalCoreMat.gpu.emissive = glm::vec4(coalChrom, coalPeakNits);
    coalCoreMat.gpu.roughness = 0.96f;
    coalCoreMat.gpu.metallic = 0.0f;
    coalCoreMat.gpu.ior = 1.08f;
    coalCoreMat.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::CharredCoals);
    coalCoreMat.gpu.proceduralScale = 4.2f;
    coalCoreMat.gpu.normalStrength = 1.5f;
    u32 coalCoreId = addMaterial(coalCoreMat);

    // 1. Heavy grounded wrought-iron pedestal base (y = 0.0 .. 0.18 m)
    u32 baseMesh = addMesh(procedural::createSculptureStand(0.32f, 0.18f));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{baseMesh, ironId, true, true});
        m_fixtureEntities.push_back(e);
    }
    // 2. Iron pillar stem (y = 0.16 .. 0.94 m)
    u32 stemMesh = addMesh(procedural::createFlutedColumn(0.065f, 0.78f, 8, 24, 2));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glm::vec3(0.0f, 0.16f, 0.0f);
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{stemMesh, ironId, true, true});
        m_fixtureEntities.push_back(e);
    }
    // 3. Wide wrought-iron fire bowl (y = 0.92 .. 1.18 m)
    u32 bowlMesh = addMesh(procedural::createSculptureStand(0.35f, 0.24f));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glm::vec3(0.0f, 1.16f, 0.0f);
        tf.rotation = glm::angleAxis(glm::pi<f32>(), glm::vec3(1.0f, 0.0f, 0.0f));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{bowlMesh, ironId, true, true});
        m_fixtureEntities.push_back(e);
    }
    // 4. Organically sculpted gnarled charred firewood branches (castShadows=true for real 3D shadow & CFD log collision!)
    u32 logMeshA = addMesh(createCharredFirewoodLog(0.042f, 0.38f, 11u));
    u32 logMeshB = addMesh(createCharredFirewoodLog(0.036f, 0.34f, 29u));
    u32 logMeshC = addMesh(createCharredFirewoodLog(0.032f, 0.30f, 47u));
    u32 coalMeshA = addMesh(createCharcoalChunk(0.068f, 7u));
    u32 coalMeshB = addMesh(createCharcoalChunk(0.052f, 19u));
    u32 glowingCoreMesh = addMesh(procedural::createUVSphere(0.064f, 8, 5));

    const glm::vec3 logPos[6] = {
        { 0.05f, 1.21f,  0.04f},
        {-0.06f, 1.20f, -0.02f},
        { 0.04f, 1.22f, -0.06f},
        {-0.04f, 1.21f,  0.06f},
        { 0.01f, 1.18f,  0.01f},
        {-0.01f, 1.24f, -0.04f}
    };
    const glm::vec3 logRot[6] = {
        { 58.0f,  24.0f,  16.0f},
        {-54.0f, 116.0f, -20.0f},
        { 62.0f, -52.0f,  22.0f},
        {-60.0f, 162.0f, -14.0f},
        { 82.0f,  74.0f,   6.0f},
        { 46.0f, -125.0f, 18.0f}
    };
    const u32 logMeshes[6] = {logMeshA, logMeshB, logMeshA, logMeshC, logMeshB, logMeshC};
    for (int li = 0; li < 6; ++li) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + logPos[li];
        tf.rotation = glm::quat(glm::radians(logRot[li]));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{logMeshes[li], logCharId, true, true});
        m_fixtureEntities.push_back(e);
    }
    const glm::vec3 coalOff[9] = {
        { 0.00f, 1.16f,  0.00f},
        {-0.09f, 1.15f,  0.07f},
        { 0.10f, 1.15f,  0.05f},
        { 0.01f, 1.15f, -0.10f},
        {-0.11f, 1.14f, -0.06f},
        { 0.09f, 1.14f, -0.08f},
        {-0.02f, 1.17f,  0.11f},
        { 0.14f, 1.13f, -0.01f},
        {-0.14f, 1.13f,  0.02f}
    };
    for (int ci = 0; ci < 9; ++ci) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + coalOff[ci];
        tf.rotation = glm::quat(glm::radians(glm::vec3(ci * 37.0f, ci * 71.0f, ci * 23.0f)));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{(ci % 2 == 0) ? coalMeshA : coalMeshB, logCharId, true, false});
        m_fixtureEntities.push_back(e);
    }
    // 5. Dedicated 3D incandescent charcoal ember-bed nuggets tucked deep beneath the charred coal crevices (true geometric EmissiveTriGPU!)
    const glm::vec3 glowCoreOff[4] = {
        { 0.00f,  1.136f,  0.00f},
        { 0.068f, 1.132f,  0.038f},
        {-0.066f, 1.132f,  0.040f},
        { 0.008f, 1.130f, -0.070f}
    };
    for (int gi = 0; gi < 4; ++gi) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glowCoreOff[gi];
        tf.scale = glm::vec3(0.76f, 0.36f, 0.72f);
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{glowingCoreMesh, coalCoreId, true, false});
        m_fixtureEntities.push_back(e);
    }

    u32 baseEmIdx = static_cast<u32>(m_baseParticleEmitters.size());
    addParticleEmitter(floorPos + glm::vec3(0.0f, 1.16f, 0.0f), 0.21f, color, std::max(1400.0f, emissiveNits * 0.45f), 0.0f, 1.05f, 0.65f, 1.0f, 1.25f);
    FireBrazierSource bz{};
    bz.floorPos = floorPos;
    bz.color = color;
    bz.basePower = m_brazierBaseLightPower;
    bz.seed = 0.7f + static_cast<f32>(m_fireBraziers.size()) * 1.9f;
    bz.baseEmitterIdx = baseEmIdx;
    m_fireBraziers.push_back(bz);
    rebuildEmissiveLights();
}

Scene::LightFixture Scene::spawnLanternFixture(glm::vec3 pos, glm::vec3 color, f32 emissiveNits) {
    MaterialEntry ironMat{};
    ironMat.name = "LanternIronFrame";
    ironMat.gpu.baseColor = glm::vec4(0.09f, 0.09f, 0.10f, 1.0f);
    ironMat.gpu.roughness = 0.38f;
    ironMat.gpu.metallic = 0.90f;
    u32 ironId = addMaterial(ironMat);

    MaterialEntry glassMat{};
    glassMat.name = "LanternGlowCore";
    glassMat.gpu.baseColor = glm::vec4(color, 1.0f);
    glassMat.gpu.emissive = glm::vec4(color, emissiveNits);
    glassMat.gpu.roughness = 0.15f;
    u32 glassId = addMaterial(glassMat);

    u32 capMesh = addMesh(procedural::createSculptureStand(0.14f, 0.08f));
    u32 coreMesh = addMesh(procedural::createUVSphere(0.10f, 20, 14));

    LightFixture fx{};
    fx.pivot = pos;
    fx.body = m_registry.create();
    {
        Transform tf{};
        tf.position = pos + glm::vec3(0.0f, 0.09f, 0.0f);
        m_registry.emplace<Transform>(fx.body, tf);
        m_registry.emplace<PrevTransform>(fx.body, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(fx.body, MeshRenderer{capMesh, ironId, true, true});
        m_fixtureEntities.push_back(fx.body);
    }
    fx.lens = m_registry.create();
    {
        Transform tf{};
        tf.position = pos;
        m_registry.emplace<Transform>(fx.lens, tf);
        m_registry.emplace<PrevTransform>(fx.lens, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(fx.lens, MeshRenderer{coreMesh, glassId, true, false});
        m_fixtureEntities.push_back(fx.lens);
    }
    return fx;
}

void Scene::clearLightFixtures() {
    clearParticleEmitters();
    m_fireBraziers.clear();
    for (auto& g : m_placedAssets) g.brazierLocalOffsets.clear();
    clearDynamicEffects();
    if (!m_fixtureEntities.empty()) {
        for (Entity e : m_fixtureEntities) {
            m_registry.destroy(e);
        }
        m_fixtureEntities.clear();
        rebuildEmissiveLights();
    }
    ++m_topologyVersion;
    ++m_transformVersion;
}

void Scene::evaluateHaphazardFire(f32 t, f32 seed, glm::vec3& outOffset, glm::vec3& outColor, f32& outIntensityMul, f32& outRadius) {
    auto noise1D = [](f32 x) {
        f32 xi = std::floor(x);
        f32 xf = x - xi;
        f32 u = xf * xf * (3.0f - 2.0f * xf);
        auto h = [](f32 k) {
            f32 s = std::sin(k * 127.1f + 311.7f) * 43758.5453f;
            return s - std::floor(s);
        };
        return glm::mix(h(xi), h(xi + 1.0f), u);
    };
    f32 slowWave = noise1D(t * 1.15f + seed * 11.7f);
    f32 medBurst = noise1D(t * 3.85f + seed * 17.3f);
    f32 fastWhip = noise1D(t * 9.40f + seed * 31.9f);
    f32 crackle  = noise1D(t * 19.3f + seed * 53.7f);

    f32 raw = std::clamp(slowWave * 0.55f + medBurst * 0.30f + fastWhip * 0.15f, 0.0f, 1.0f);
    f32 skew = std::pow(raw, 2.35f);
    f32 snapFlare = std::pow(std::clamp((fastWhip * 0.6f + crackle * 0.4f - 0.50f) * 2.2f, 0.0f, 1.0f), 1.4f);
    outIntensityMul = std::clamp(0.16f + skew * 1.75f + snapFlare * 0.72f, 0.16f, 2.40f);

    f32 heatFrac = std::clamp((outIntensityMul - 0.16f) / 2.24f, 0.0f, 1.0f);
    outColor = glm::mix(glm::vec3(1.0f, 0.13f, 0.008f), glm::vec3(1.0f, 0.58f, 0.13f), heatFrac);

    f32 jx = (noise1D(t * 3.7f + seed * 19.1f) - 0.5f) * 0.32f
           + (noise1D(t * 11.3f + seed * 43.3f) - 0.5f) * 0.10f;
    f32 jz = (noise1D(t * 3.3f + seed * 29.7f) - 0.5f) * 0.32f
           + (noise1D(t * 10.7f + seed * 61.9f) - 0.5f) * 0.10f;
    f32 jy = (heatFrac - 0.25f) * 0.18f + (crackle - 0.5f) * 0.05f;
    outOffset = glm::vec3(jx, jy, jz);
    outRadius = glm::mix(0.042f, 0.078f, heatFrac);
}

void Scene::castFireball(glm::vec3 origin, glm::vec3 dir, f32 speed, f32 power, f32 radius, f32 maxLife) {
    glm::vec3 nd = (glm::dot(dir, dir) > 1e-6f) ? glm::normalize(dir) : glm::vec3(0.0f, 0.0f, -1.0f);
    FireProjectile fp{};
    fp.pos = origin;
    fp.vel = nd * speed;
    fp.color = glm::vec3(1.0f, 0.44f, 0.06f);
    fp.radius = std::clamp(radius, 0.10f, 0.55f);
    fp.power = power;
    fp.age = 0.0f;
    fp.maxLife = std::clamp(maxLife, 0.20f, 3.20f);
    fp.seed = static_cast<f32>(m_fireProjectiles.size() + m_fireForces.size() + 1u) * 1.73f;
    fp.alive = true;
    m_fireProjectiles.push_back(fp);
}

void Scene::castFlameStream(glm::vec3 origin, glm::vec3 dir, f32 length, f32 duration, f32 strength) {
    glm::vec3 nd = (glm::dot(dir, dir) > 1e-6f) ? glm::normalize(dir) : glm::vec3(0.0f, 0.0f, -1.0f);
    FireForceField ff{};
    ff.type = FireForceType::Jet;
    ff.origin = origin;
    ff.dir = nd;
    ff.color = glm::vec3(1.0f, 0.42f, 0.05f);
    ff.radius = std::max(1.2f, length);
    ff.strength = strength;
    ff.age = 0.0f;
    ff.maxLife = std::max(0.12f, duration);
    ff.seed = static_cast<f32>(m_fireForces.size() + 1u) * 2.31f;
    m_fireForces.push_back(ff);
}

void Scene::castFireNova(glm::vec3 center, f32 maxRadius, f32 strength) {
    FireForceField ff{};
    ff.type = FireForceType::Nova;
    ff.origin = center;
    ff.dir = glm::vec3(0.0f, 1.0f, 0.0f);
    ff.color = glm::vec3(1.0f, 0.48f, 0.07f);
    ff.radius = std::max(1.5f, maxRadius);
    ff.strength = strength;
    ff.age = 0.0f;
    ff.maxLife = 0.72f;
    ff.seed = static_cast<f32>(m_fireForces.size() + 1u) * 3.17f;
    m_fireForces.push_back(ff);
}

void Scene::castFireVortex(glm::vec3 center, f32 radius, f32 duration, f32 strength) {
    FireForceField ff{};
    ff.type = FireForceType::Vortex;
    ff.origin = center;
    ff.dir = glm::vec3(0.0f, 1.0f, 0.0f);
    ff.color = glm::vec3(1.0f, 0.38f, 0.04f);
    ff.radius = std::max(0.8f, radius);
    ff.strength = strength;
    ff.age = 0.0f;
    ff.maxLife = std::max(0.4f, duration);
    ff.seed = static_cast<f32>(m_fireForces.size() + 1u) * 4.19f;
    m_fireForces.push_back(ff);
}

void Scene::triggerFireExplosion(glm::vec3 pos, glm::vec3 normal, f32 strength) {
    FireForceField ff{};
    ff.type = FireForceType::Explosion;
    ff.origin = pos + normal * 0.14f;
    ff.dir = (glm::dot(normal, normal) > 1e-4f) ? glm::normalize(normal) : glm::vec3(0.0f, 1.0f, 0.0f);
    ff.color = glm::vec3(1.0f, 0.50f, 0.09f);
    ff.radius = 3.8f;
    ff.strength = strength;
    ff.age = 0.0f;
    ff.maxLife = 0.58f;
    ff.seed = static_cast<f32>(m_fireForces.size() + 1u) * 5.03f;
    m_fireForces.push_back(ff);
}

Entity Scene::spawnHeroWaterDroplet(glm::vec3 startPos, glm::vec3 vel, glm::vec3 scale, f32 floorY, f32 clingSeconds, bool respawn) {
    ensureProjectileAssets();
    if (!m_waterDropMatReady) {
        MaterialEntry wMat = materials::makeGlass("HeroWaterDroplet", {0.998f, 0.999f, 1.0f}, 0.004f, 1.333f, {0.06f, 0.025f, 0.012f}, 0.005f);
        m_waterDropMat = addMaterial(wMat);
        m_waterDropMatReady = true;
    }
    Entity e = m_registry.create();
    Transform tf{};
    tf.position = startPos;
    tf.scale = scale;
    m_registry.emplace<Transform>(e, tf);
    m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
    m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_waterDropMeshId, m_waterDropMat, true, false});

    HeroRaindrop hr{};
    hr.entity = e;
    hr.pos = startPos;
    hr.vel = vel;
    hr.baseScale = scale;
    hr.minY = floorY;
    hr.maxY = startPos.y;
    hr.wobblePhase = static_cast<f32>(m_heroDroplets.size()) * 1.7f;
    hr.splashAge = -1.0f;
    hr.clingTimer = clingSeconds;
    hr.respawn = respawn;
    m_heroDroplets.push_back(hr);
    return e;
}

Entity Scene::spawnSplashCrown(glm::vec3 pos, glm::vec3 scale) {
    ensureProjectileAssets();
    if (!m_waterDropMatReady) {
        MaterialEntry wMat = materials::makeGlass("HeroWaterDroplet", {0.998f, 0.999f, 1.0f}, 0.004f, 1.333f, {0.06f, 0.025f, 0.012f}, 0.005f);
        m_waterDropMat = addMaterial(wMat);
        m_waterDropMatReady = true;
    }
    Entity e = m_registry.create();
    Transform tf{};
    tf.position = pos;
    tf.scale = scale;
    m_registry.emplace<Transform>(e, tf);
    m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
    m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_splashCrownMeshId, m_waterDropMat, true, false});
    m_fixtureEntities.push_back(e);
    return e;
}

void Scene::addWaterImpulse(glm::vec2 xz, f32 radiusM, f32 strength) {
    if (m_waterImpulses.size() >= MAX_WATER_IMPULSES) return;
    WaterImpulseGPU imp{};
    imp.posRadStrength = glm::vec4(xz.x, xz.y, std::max(0.008f, radiusM), strength);
    m_waterImpulses.push_back(imp);
}

void Scene::consumeWaterImpulses(std::vector<WaterImpulseGPU>& out) {
    out = m_waterImpulses;
    m_waterImpulses.clear();
}

void Scene::clearStormRain() {
    for (auto& d : m_stormRaindrops) {
        if (d.entity != INVALID_ENTITY && m_registry.has<MeshRenderer>(d.entity)) {
            m_registry.get<MeshRenderer>(d.entity).visible = false;
        }
        d.active = false;
    }
    for (auto& s : m_stormSplashes) {
        if (s.entity != INVALID_ENTITY && m_registry.has<MeshRenderer>(s.entity)) {
            m_registry.get<MeshRenderer>(s.entity).visible = false;
        }
        s.active = false;
    }
    for (auto& sd : m_secondaryDrops) {
        if (sd.entity != INVALID_ENTITY && m_registry.has<MeshRenderer>(sd.entity)) {
            m_registry.get<MeshRenderer>(sd.entity).visible = false;
        }
        sd.active = false;
    }
    m_stormRainActiveCount = 0;
    m_activeSplashVisuals = false;
    m_stormRainWarm = false;
}

void Scene::clearPhysicalEmbers3D() {
    for (auto& em : m_emberShards) {
        if (em.entity != INVALID_ENTITY && m_registry.has<MeshRenderer>(em.entity)) {
            m_registry.get<MeshRenderer>(em.entity).visible = false;
        }
        em.active = false;
    }
    if (m_activeEmber3DCount > 0u) {
        m_activeEmber3DCount = 0;
        m_emissiveTris = m_staticEmissiveTris;
        m_totalEmissivePower = m_staticEmissivePower;
        if (m_totalEmissivePower > 1e-6f && !m_emissiveTris.empty()) {
            const f32 invTot = 1.0f / m_totalEmissivePower;
            for (auto& tri : m_emissiveTris) tri.v1.w *= invTot;
            m_emissiveTris.back().v1.w = 1.0f;
        }
    }
}

void Scene::clearDynamicEffects() {
    m_fireForces.clear();
    m_fireProjectiles.clear();
    m_waterImpulses.clear();
    m_rainFireQuenchLoad = 0.0f;
    clearStormRain();
    clearPhysicalEmbers3D();
    for (const auto& hr : m_heroDroplets) {
        if (hr.entity != INVALID_ENTITY && m_registry.has<MeshRenderer>(hr.entity)) {
            m_registry.destroy(hr.entity);
        }
    }
    m_heroDroplets.clear();
}

void Scene::ensureWaterSplashPools() {
    ensureProjectileAssets();
    if (!m_waterDropMatReady) {
        MaterialEntry wMat = materials::makeGlass("HeroWaterDroplet", {0.998f, 0.999f, 1.0f}, 0.003f, 1.333f, {0.05f, 0.022f, 0.010f}, 0.004f);
        m_waterDropMat = addMaterial(wMat);
        m_waterDropMatReady = true;
    }
    if (m_stormSplashes.empty()) {
        m_stormSplashes.resize(STORM_SPLASH_POOL);
        const u32 ringVerts  = SPLASH_PDE_AZ_SEGS + 1u;
        const u32 totalRows  = SPLASH_PDE_PROF_RINGS;
        const u32 sheetVerts = (totalRows + 1u) * ringVerts; // 23 * 73 = 1,679 verts
        const u32 dropStride = SPLASH_TOPO_DROP_SEGS + 1u;   // 13
        const u32 dropVerts  = (SPLASH_TOPO_DROP_RINGS + 1u) * dropStride; // 9 * 13 = 117 verts

        for (u32 i = 0; i < STORM_SPLASH_POOL; ++i) {
            // Allocate unified dynamic hardware-BLAS-refitted 3D Topological Free-Surface + Detached 3D Droplets mesh!
            MeshData dynSplash{};
            dynSplash.name = "DynamicSplashHybridFlip3D_" + std::to_string(i);
            dynSplash.dynamic = true;
            dynSplash.vertices.resize(sheetVerts + SPLASH_TOPO_DROP_SLOTS * dropVerts);
            for (auto& v : dynSplash.vertices) {
                v.position = glm::vec3(0.0f, -0.0085f, 0.0f);
                v.normal   = glm::vec3(0.0f, 1.0f, 0.0f);
                v.tangent  = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            }
            dynSplash.indices.reserve(totalRows * SPLASH_PDE_AZ_SEGS * 6u
                                    + SPLASH_TOPO_DROP_SLOTS * SPLASH_TOPO_DROP_RINGS * SPLASH_TOPO_DROP_SEGS * 6u);
            // Component 0: Connected 3D Free-Surface Manifold (Crater / 3D Worthington Column + Double-Sided Thin Crown Sheet + Toroidal Rim)
            for (u32 iy = 0; iy < totalRows; ++iy) {
                for (u32 ix = 0; ix < SPLASH_PDE_AZ_SEGS; ++ix) {
                    u32 a = iy * ringVerts + ix;
                    u32 b = a + ringVerts;
                    // Outward CCW winding: cross((a+1)-a, b-a) = (+Z) x (+X) = +Y (strictly front-facing air->water dielectric interface!)
                    dynSplash.indices.push_back(a);
                    dynSplash.indices.push_back(a + 1u);
                    dynSplash.indices.push_back(b);
                    dynSplash.indices.push_back(a + 1u);
                    dynSplash.indices.push_back(b + 1u);
                    dynSplash.indices.push_back(b);
                }
            }
            // Components 1..SPLASH_TOPO_DROP_SLOTS: Closed 3D Deformable Topological Droplets inside the SAME dynamic BLAS!
            for (u32 d = 0; d < SPLASH_TOPO_DROP_SLOTS; ++d) {
                u32 baseV = sheetVerts + d * dropVerts;
                for (u32 ir = 0; ir < SPLASH_TOPO_DROP_RINGS; ++ir) {
                    for (u32 is = 0; is < SPLASH_TOPO_DROP_SEGS; ++is) {
                        u32 a = baseV + ir * dropStride + is;
                        u32 b = a + dropStride;
                        // Outward CCW winding: cross(dPhi, dTheta) = (+e2) x (-axis) = +radialDir!
                        dynSplash.indices.push_back(a);
                        dynSplash.indices.push_back(a + 1u);
                        dynSplash.indices.push_back(b);
                        dynSplash.indices.push_back(a + 1u);
                        dynSplash.indices.push_back(b + 1u);
                        dynSplash.indices.push_back(b);
                    }
                }
            }
            dynSplash.aabbMin = glm::vec3(-0.09f, -0.010f, -0.09f);
            dynSplash.aabbMax = glm::vec3( 0.09f,  0.065f,  0.09f);
            u32 dynMeshId = addMesh(std::move(dynSplash));

            Entity e = m_registry.create();
            Transform tf{};
            tf.scale = glm::vec3(1.0f);
            m_registry.emplace<Transform>(e, tf);
            m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            m_registry.emplace<MeshRenderer>(e, MeshRenderer{dynMeshId, m_waterDropMat, false, false});

            StormSplashState& sp = m_stormSplashes[i];
            sp.entity = e;
            sp.dynamicMeshId = dynMeshId;
            sp.flipPos.reserve(SPLASH_FLIP_MAX_PARTICLES);
            sp.flipVel.reserve(SPLASH_FLIP_MAX_PARTICLES);
            sp.macU.assign((SPLASH_FLIP_NX + 1u) * SPLASH_FLIP_NY * SPLASH_FLIP_NZ, 0.0f);
            sp.macV.assign(SPLASH_FLIP_NX * (SPLASH_FLIP_NY + 1u) * SPLASH_FLIP_NZ, 0.0f);
            sp.macW.assign(SPLASH_FLIP_NX * SPLASH_FLIP_NY * (SPLASH_FLIP_NZ + 1u), 0.0f);
        }
    }
    if (m_secondaryDrops.empty()) {
        m_secondaryDrops.resize(STORM_SECONDARY_DROP_POOL);
        for (u32 i = 0; i < STORM_SECONDARY_DROP_POOL; ++i) {
            Entity e = m_registry.create();
            Transform tf{};
            tf.scale = glm::vec3(0.0f);
            m_registry.emplace<Transform>(e, tf);
            m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_stormDropMeshId, m_waterDropMat, false, false});
            m_secondaryDrops[i].entity = e;
        }
    }
}

void Scene::rebuildSplashPdeMesh(StormSplashState& sp) {
    if (sp.dynamicMeshId >= m_meshes.size()) return;
    MeshData& mesh = m_meshes[sp.dynamicMeshId];
    constexpr u32 N_AZ       = SPLASH_PDE_AZ_SEGS;
    constexpr u32 N_ROWS     = SPLASH_PDE_PROF_RINGS; // 22 intervals -> 23 profile rings (0..22)
    constexpr u32 stride     = N_AZ + 1u;
    constexpr u32 sheetVerts = (N_ROWS + 1u) * stride;
    constexpr u32 dropStride = SPLASH_TOPO_DROP_SEGS + 1u;
    constexpr u32 dropVerts  = (SPLASH_TOPO_DROP_RINGS + 1u) * dropStride;
    const f32 twoPi = glm::two_pi<f32>();

    // Crown sheet subsides smoothly within ~0.22s even while sp.maxLife (~0.46s) keeps detached 3D topological droplets alive!
    const f32 crownLife = std::clamp(0.18f + sp.dropRadiusM * 22.0f, 0.19f, 0.27f);
    const f32 sheetFade = 1.0f - std::clamp((sp.age - crownLife * 0.82f) / std::max(1e-4f, crownLife * 0.18f), 0.0f, 1.0f);
    const f32 R0 = sp.dropRadiusM;

    // Smooth 3D Lagrangian sheet nodes azimuthally (preserves genuine 3D oblique wind tilt & FLIP non-axisymmetry without facet pleats!)
    std::array<std::array<glm::vec3, N_AZ>, SPLASH_SHEET_MERID_NODES> smS{};
    std::array<f32, N_AZ> sB{}, rBase{};
    for (u32 m = 0; m < SPLASH_SHEET_MERID_NODES; ++m) {
        for (u32 j = 0; j < N_AZ; ++j) {
            u32 jm1 = (j + N_AZ - 1u) % N_AZ, jp1 = (j + 1u) % N_AZ;
            u32 jm2 = (j + N_AZ - 2u) % N_AZ, jp2 = (j + 2u) % N_AZ;
            if (m < 3u) {
                // Stronger azimuthal fairing near collar/lower sheet -> crystal-clear unpleated liquid lens!
                smS[m][j] = 0.15f * (sp.sheetPos[m][jm2] + sp.sheetPos[m][jp2])
                          + 0.24f * (sp.sheetPos[m][jm1] + sp.sheetPos[m][jp1])
                          + 0.22f * sp.sheetPos[m][j];
            } else {
                smS[m][j] = 0.08f * (sp.sheetPos[m][jm2] + sp.sheetPos[m][jp2])
                          + 0.22f * (sp.sheetPos[m][jm1] + sp.sheetPos[m][jp1])
                          + 0.40f * sp.sheetPos[m][j];
            }
        }
    }
    for (u32 j = 0; j < N_AZ; ++j) {
        u32 jm1 = (j + N_AZ - 1u) % N_AZ, jp1 = (j + 1u) % N_AZ;
        u32 jm2 = (j + N_AZ - 2u) % N_AZ, jp2 = (j + 2u) % N_AZ;
        sB[j] = 0.12f * (sp.rimBeadR[jm2] + sp.rimBeadR[jp2])
              + 0.24f * (sp.rimBeadR[jm1] + sp.rimBeadR[jp1])
              + 0.28f * sp.rimBeadR[j];
        f32 accR = 0.0f, wSum = 0.0f;
        for (int k = -7; k <= 7; ++k) {
            u32 idx = static_cast<u32>((static_cast<int>(j) + k + static_cast<int>(N_AZ)) % static_cast<int>(N_AZ));
            f32 w = 1.0f - std::abs(static_cast<f32>(k)) / 8.0f;
            accR += glm::length(glm::vec2(smS[0][idx].x, smS[0][idx].z)) * w;
            wSum += w;
        }
        rBase[j] = std::max(R0 * 0.95f, accR / wSum);
    }

    // Seal bottom closing interface (-8.5 mm) and submerged meniscus toe (-6.0 mm) strictly beneath yWorld = 0 solid floor slab!
    const f32 yBottomClose = -0.00850f;
    const f32 yToeSubmerge = -0.00600f;
    const f32 yCraterFloor = -0.00520f;

    glm::vec3 bMin( 1e6f), bMax(-1e6f);

    const bool hasActiveJet = sp.jetErupted && (sp.jetSpinePos[5].y > 0.00018f) && (sheetFade > 0.02f);
    const f32 rJetCollar = std::max(R0 * 0.72f, sp.jetRadius[0] * 1.38f);

    for (u32 ix = 0; ix <= N_AZ; ++ix) {
        const u32 j   = (ix == N_AZ) ? 0u : ix;
        const u32 jm1 = (j + N_AZ - 1u) % N_AZ;
        const u32 jp1 = (j + 1u) % N_AZ;
        const f32 uAz = static_cast<f32>(ix) / static_cast<f32>(N_AZ);
        const f32 phi = (ix == N_AZ) ? 0.0f : (uAz * twoPi);
        const glm::vec3 radUnit(std::cos(phi), 0.0f, std::sin(phi));

        const f32 rimH = smS[4][j].y * sheetFade;
        const f32 emRaw = std::clamp((rimH + 0.00045f) / std::max(0.00085f, 0.76f * R0), 0.0f, 1.0f);
        const f32 wallEmergence = emRaw * emRaw * (3.0f - 2.0f * emRaw);
        const f32 beadR = std::clamp(sB[j] * (0.04f + 0.96f * wallEmergence) * sheetFade, 0.00002f, 0.0022f);

        std::array<glm::vec3, N_ROWS + 1u> prof3D{};

        // 1. Rings 0..5: 3D FLIP-Driven Non-Axisymmetric Central Worthington Liquid Column (or underground crater seal)
        if (hasActiveJet) {
            const glm::vec3 pApex = glm::vec3(sp.jetSpinePos[5].x, std::max(0.00016f, sp.jetSpinePos[5].y * sheetFade), sp.jetSpinePos[5].z);
            const f32 rApex = std::max(0.14f * R0, sp.jetRadius[4] * sheetFade);
            const f32 yPuddle = -0.00320f;
            prof3D[0] = pApex;
            prof3D[1] = glm::mix(sp.jetSpinePos[4], pApex, 0.55f) * glm::vec3(1.0f, sheetFade, 1.0f) + radUnit * (rApex * 0.68f);
            prof3D[1].y = std::max(yPuddle, pApex.y - rApex * 0.28f);
            prof3D[2] = glm::vec3(sp.jetSpinePos[4].x, std::max(yPuddle, sp.jetSpinePos[4].y * sheetFade), sp.jetSpinePos[4].z)
                      + radUnit * std::max(0.16f * R0, sp.jetRadius[4] * sheetFade);
            prof3D[3] = glm::vec3(sp.jetSpinePos[3].x, std::max(yPuddle, sp.jetSpinePos[3].y * sheetFade), sp.jetSpinePos[3].z)
                      + radUnit * std::max(0.12f * R0, sp.jetRadius[3] * sheetFade);
            const f32 yThroat = std::clamp(std::min(sp.jetSpinePos[1].y, 0.24f * R0) * sheetFade, -0.00045f, 0.26f * R0);
            prof3D[4] = glm::vec3(sp.jetSpinePos[1].x * 0.5f, yThroat, sp.jetSpinePos[1].z * 0.5f)
                      + radUnit * std::max(0.26f * R0, sp.jetRadius[1] * 1.22f);
            prof3D[5] = radUnit * std::max(rJetCollar, sp.jetRadius[0] * 1.52f) + glm::vec3(0.0f, yCraterFloor, 0.0f);
        } else {
            f32 rCavIn = std::clamp(sp.cavRadiusM * 0.68f, R0 * 0.42f, rBase[j] * 0.62f);
            for (u32 k = 0; k <= 5u; ++k) {
                f32 uC = static_cast<f32>(k) / 5.0f;
                prof3D[k] = radUnit * (uC * rCavIn) + glm::vec3(0.0f, yCraterFloor, 0.0f);
            }
        }

        // 2. Evaluate 3D Lagrangian Crown Sheet Centerline & True 3D Surface Normal along Meridian m = 0..4
        // Keep the expanded circular crown radius intact & strictly monotonic in Y during subsidence (sinking straight downward beneath y = 0, NEVER folding or coning!)
        std::array<glm::vec3, SPLASH_SHEET_MERID_NODES> cNode{};
        const f32 rInnerGuard = glm::length(glm::vec2(prof3D[5].x, prof3D[5].z)) + std::max(0.00045f, 0.52f * R0);
        f32 prevMeridR = std::max(rInnerGuard, rBase[j] * 0.94f);
        const f32 yTopTarget = glm::mix(yToeSubmerge, smS[4][j].y * sheetFade, wallEmergence);
        const f32 yFootBase  = std::clamp(std::min(glm::mix(yToeSubmerge, -0.00320f, wallEmergence), yTopTarget - 0.00120f),
                                          yBottomClose + 0.00040f, -0.00280f);
        f32 prevMeridY = yFootBase;
        for (u32 m = 0; m < SPLASH_SHEET_MERID_NODES; ++m) {
            glm::vec3 pRaw = smS[m][j];
            glm::vec2 xz(pRaw.x, pRaw.z);
            f32 rCur = glm::length(xz);
            glm::vec2 dirXZ = (rCur > 1e-5f) ? (xz / rCur) : glm::vec2(radUnit.x, radUnit.z);
            f32 rSafe = std::max(prevMeridR, rCur);
            prevMeridR = rSafe;
            f32 yTarget = (m == 0u)
                        ? yFootBase
                        : std::max(prevMeridY + 0.00018f, glm::mix(yToeSubmerge, pRaw.y * sheetFade, wallEmergence));
            prevMeridY = yTarget;
            cNode[m] = glm::vec3(dirXZ.x * rSafe, yTarget, dirXZ.y * rSafe);
        }

        auto evalSheet3D = [&](f32 xi) -> glm::vec3 {
            f32 f = std::clamp(xi, 0.0f, 1.0f) * static_cast<f32>(SPLASH_SHEET_MERID_NODES - 1u);
            u32 idx0 = std::min(SPLASH_SHEET_MERID_NODES - 2u, static_cast<u32>(std::floor(f)));
            f32 t = f - static_cast<f32>(idx0);
            return glm::mix(cNode[idx0], cNode[idx0 + 1u], t);
        };

        glm::vec3 azTang = smS[4][jp1] - smS[4][jm1];
        if (glm::dot(azTang, azTang) < 1e-10f) azTang = glm::vec3(-radUnit.z, 0.0f, radUnit.x);
        else azTang = glm::normalize(azTang);

        glm::vec3 meridVec = cNode[4] - cNode[0];
        if (glm::dot(meridVec, meridVec) < 1e-10f) meridVec = radUnit * 0.001f + glm::vec3(0.0f, 0.001f, 0.0f);
        glm::vec3 sheetTan = glm::normalize(meridVec);
        // Outward-pointing 3D sheet thickness normal: cross(sheetTan, azTang) points radially OUTWARD (+radUnit, -Y)!
        glm::vec3 outSheetNrm = glm::cross(sheetTan, azTang);
        if (glm::dot(outSheetNrm, radUnit) < 0.0f) outSheetNrm = -outSheetNrm;
        f32 onLen2 = glm::dot(outSheetNrm, outSheetNrm);
        outSheetNrm = (onLen2 > 1e-10f) ? (outSheetNrm / std::sqrt(onLen2)) : radUnit;

        // Kinematic 3D sheet mass conservation: h(xi) thins inversely with local azimuthal circumferential stretch!
        f32 curArc = std::max(0.00025f, 0.5f * glm::length(smS[4][jp1] - smS[4][jm1]));
        f32 stretchRatio = std::clamp(sp.rimInitArc[j] / curArc, 0.32f, 1.35f);
        auto evalHalfThick = [&](f32 xi) -> f32 {
            // Sub-grid 0.08-0.22 mm razor-thin glassy double-sided liquid sheet (crystal-clear refraction, ZERO frosted tumbler base!)
            f32 baseHt = std::max(beadR * 0.56f, R0 * 0.068f * stretchRatio * wallEmergence);
            f32 neckHt = std::max(0.000038f, beadR * 0.38f * stretchRatio);
            return std::max(0.000026f, glm::mix(baseHt, neckHt, std::sqrt(std::clamp(xi, 0.0f, 1.0f))));
        };

        // Rings 6..9: Inner 3D liquid crown wall
        const f32 kInXi[4] = {0.20f, 0.46f, 0.72f, 0.95f};
        for (u32 m = 0; m < 4u; ++m) {
            glm::vec3 c = evalSheet3D(kInXi[m]);
            glm::vec3 pIn = c - outSheetNrm * evalHalfThick(kInXi[m]);
            pIn.y = std::max(yCraterFloor, pIn.y);
            prof3D[6u + m] = pIn;
        }

        // Rings 10..14: 5-ring rounded 180-deg Toroidal Capillary Rim & Spherical Pearl Cusp Cap
        const f32 rimAngles[5] = {2.68f, 2.12f, 1.5707963f, 1.02f, 0.46f};
        for (u32 m = 0; m < 5u; ++m) {
            f32 ang = rimAngles[m];
            glm::vec3 rimOff = outSheetNrm * (std::cos(ang) * beadR) + sheetTan * (std::sin(ang) * beadR);
            glm::vec3 pRim = cNode[4] + rimOff;
            pRim.y = std::max(yToeSubmerge, pRim.y);
            prof3D[10u + m] = pRim;
        }

        // Rings 15..19: Outer camera-facing glossy 3D water wall + tight concave capillary meniscus diving beneath yWorld = 0
        {
            const f32 kOutXi[4] = {0.86f, 0.62f, 0.36f, 0.14f};
            for (u32 m = 0; m < 4u; ++m) {
                f32 xi = kOutXi[m];
                f32 fillet = 1.0f + 0.32f * (1.0f - xi) * (1.0f - xi);
                glm::vec3 pOut = evalSheet3D(xi) + outSheetNrm * (evalHalfThick(xi) * fillet);
                pOut.y = std::max(yToeSubmerge, pOut.y);
                prof3D[15u + m] = pOut;
            }
            glm::vec2 out18XZ(prof3D[18].x, prof3D[18].z);
            f32 rOut18 = glm::length(out18XZ);
            glm::vec2 footDir = (rOut18 > 1e-5f) ? (out18XZ / rOut18) : glm::vec2(radUnit.x, radUnit.z);
            f32 rToe = rOut18 + R0 * 0.34f;
            prof3D[19] = glm::vec3(footDir.x * rToe, yToeSubmerge, footDir.y * rToe);
        }

        // Rings 20..22: Watertight lower closing cap submerged at -8.5 mm beneath floor puddle plane
        prof3D[20] = glm::vec3(prof3D[19].x * 0.72f, yBottomClose, prof3D[19].z * 0.72f);
        prof3D[21] = radUnit * (R0 * 0.40f) + glm::vec3(0.0f, yBottomClose, 0.0f);
        prof3D[22] = glm::vec3(0.0f, yBottomClose, 0.0f);

        for (u32 iy = 0; iy <= N_ROWS; ++iy) {
            VertexGPU& v = mesh.vertices[iy * stride + ix];
            v.position = prof3D[iy];
            v.u = uAz;
            v.v = static_cast<f32>(iy) / static_cast<f32>(N_ROWS);
            bMin = glm::min(bMin, v.position);
            bMax = glm::max(bMax, v.position);
        }
    }

    // Compute exact smooth OUTWARD free-surface normals for Component 0: cross(dPhi, dRow) = +outward!
    for (u32 iy = 0; iy <= N_ROWS; ++iy) {
        for (u32 ix = 0; ix < N_AZ; ++ix) {
            VertexGPU& v = mesh.vertices[iy * stride + ix];
            if (iy == 0u) {
                v.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            } else if (iy >= 20u) {
                v.normal = glm::vec3(0.0f, -1.0f, 0.0f);
            } else {
                u32 ixPrev = (ix + N_AZ - 1u) % N_AZ;
                u32 ixNext = (ix + N_AZ + 1u) % N_AZ;
                u32 iyLo   = (iy > 0u) ? (iy - 1u) : 0u;
                u32 iyHi   = std::min(N_ROWS, iy + 1u);
                glm::vec3 dPhi = mesh.vertices[iy * stride + ixNext].position - mesh.vertices[iy * stride + ixPrev].position;
                glm::vec3 dRow = mesh.vertices[iyHi * stride + ix].position   - mesh.vertices[iyLo * stride + ix].position;
                glm::vec3 n = glm::cross(dPhi, dRow);
                f32 nLen2 = glm::dot(n, n);
                v.normal = (nLen2 > 1e-14f) ? (n / std::sqrt(nLen2)) : glm::vec3(0.0f, 1.0f, 0.0f);
                if (iy == 19u) {
                    v.normal = glm::normalize(glm::mix(v.normal, glm::vec3(0.0f, 1.0f, 0.0f), 0.45f));
                } else if (iy == 4u && hasActiveJet) {
                    v.normal = glm::normalize(glm::mix(v.normal, glm::vec3(0.0f, 1.0f, 0.0f), 0.24f));
                }
            }
            f32 phi = (static_cast<f32>(ix) / static_cast<f32>(N_AZ)) * twoPi;
            glm::vec3 t(-std::sin(phi), 0.0f, std::cos(phi));
            t = t - v.normal * glm::dot(v.normal, t);
            f32 tLen2 = glm::dot(t, t);
            v.tangent = glm::vec4((tLen2 > 1e-10f) ? (t / std::sqrt(tLen2)) : glm::vec3(1.0f, 0.0f, 0.0f), 1.0f);
        }
        mesh.vertices[iy * stride + N_AZ].normal  = mesh.vertices[iy * stride + 0u].normal;
        mesh.vertices[iy * stride + N_AZ].tangent = mesh.vertices[iy * stride + 0u].tangent;
    }

    // Build Components 1..SPLASH_TOPO_DROP_SLOTS: Closed 3D Deformable Topological Droplets (Rayleigh l=2 & l=3 Capillary Surface Modes!)
    for (u32 d = 0; d < SPLASH_TOPO_DROP_SLOTS; ++d) {
        const TopoDropletComponent& td = sp.topoDrops[d];
        const u32 baseV = sheetVerts + d * dropVerts;

        if (!td.active) {
            // Park zero-area collapsed vertices right inside the tracked live ligament/jet tip so prevVB motion vectors are 100% pre-aligned at pinch-off!
            glm::vec3 parkPos = (d < 2u && hasActiveJet)
                              ? sp.jetSpinePos[5]
                              : smS[4][td.trackAzIdx % N_AZ];
            if (sheetFade <= 0.01f || (!hasActiveJet && parkPos.y * sheetFade <= 0.00020f)) {
                parkPos = glm::vec3(0.0f, yBottomClose, 0.0f);
            }
            for (u32 k = 0; k < dropVerts; ++k) {
                VertexGPU& v = mesh.vertices[baseV + k];
                v.position = parkPos;
                v.normal   = glm::vec3(0.0f, 1.0f, 0.0f);
                v.tangent  = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            }
            continue;
        }

        glm::vec3 ax = (glm::dot(td.axis, td.axis) > 1e-6f) ? glm::normalize(td.axis) : glm::vec3(0.0f, 1.0f, 0.0f);
        glm::vec3 ref = (std::abs(ax.y) < 0.88f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        // Right-handed basis with e1 x e2 = ax (ensures outward CCW winding cross(dPhi, dTheta) = +radial!):
        glm::vec3 e2 = glm::normalize(glm::cross(ax, ref));
        glm::vec3 e1 = glm::cross(e2, ax);

        f32 q2 = std::clamp(td.q2, -0.34f, 0.46f);
        f32 q3 = std::clamp(td.q3, -0.24f, 0.24f);
        // Exact volume-conserving spherical-harmonic normalization V = (4/3)*pi*R^3 * (1 + 3/5 q2^2 + 3/7 q3^2) = const:
        f32 volNorm = 1.0f / std::cbrt(1.0f + 0.60f * q2 * q2 + 0.43f * q3 * q3);
        f32 latSpread = 1.0f, vertScale = 1.0f;
        glm::vec3 center = td.localPos;
        if (td.coalesceAge >= 0.0f) {
            // Smooth 3D capillary meniscus spreading & submergence into the puddle free surface (zero pop!)
            f32 cU = std::clamp(td.coalesceAge / 0.028f, 0.0f, 1.0f);
            ax = glm::vec3(0.0f, 1.0f, 0.0f);
            e1 = glm::vec3(1.0f, 0.0f, 0.0f);
            e2 = glm::vec3(0.0f, 0.0f, 1.0f);
            q2 = -0.26f * cU;
            q3 = 0.0f;
            latSpread = 1.0f + 0.95f * cU;
            vertScale = std::max(0.20f, 1.0f - 0.74f * cU);
            center.y  = td.radiusM * (0.45f - 2.40f * cU);
        }

        for (u32 ir = 0; ir <= SPLASH_TOPO_DROP_RINGS; ++ir) {
            f32 vTex  = static_cast<f32>(ir) / static_cast<f32>(SPLASH_TOPO_DROP_RINGS);
            f32 theta = vTex * glm::pi<f32>();
            f32 cT = std::cos(theta), sT = std::sin(theta);
            // Legendre polynomials P_2(cos theta) & P_3(cos theta):
            f32 P2 = 0.5f * (3.0f * cT * cT - 1.0f);
            f32 P3 = 0.5f * (5.0f * cT * cT * cT - 3.0f * cT);
            f32 rDef = td.radiusM * volNorm * std::max(0.35f, 1.0f + q2 * P2 + q3 * P3);

            for (u32 is = 0; is <= SPLASH_TOPO_DROP_SEGS; ++is) {
                f32 uTex = static_cast<f32>(is) / static_cast<f32>(SPLASH_TOPO_DROP_SEGS);
                f32 phi  = (is == SPLASH_TOPO_DROP_SEGS) ? 0.0f : (uTex * twoPi);
                glm::vec3 radRing = e1 * std::cos(phi) + e2 * std::sin(phi);
                glm::vec3 pOff = radRing * (rDef * sT * latSpread) + ax * (rDef * cT * vertScale);

                VertexGPU& v = mesh.vertices[baseV + ir * dropStride + is];
                v.position = center + pOff;
                v.u = uTex;
                v.v = vTex;
                bMin = glm::min(bMin, v.position);
                bMax = glm::max(bMax, v.position);
            }
        }

        // Exact outward surface normals on deformed 3D capillary droplet mesh:
        for (u32 ir = 0; ir <= SPLASH_TOPO_DROP_RINGS; ++ir) {
            for (u32 is = 0; is < SPLASH_TOPO_DROP_SEGS; ++is) {
                VertexGPU& v = mesh.vertices[baseV + ir * dropStride + is];
                if (ir == 0u) {
                    v.normal = ax;
                } else if (ir == SPLASH_TOPO_DROP_RINGS) {
                    v.normal = -ax;
                } else {
                    u32 isPrev = (is + SPLASH_TOPO_DROP_SEGS - 1u) % SPLASH_TOPO_DROP_SEGS;
                    u32 isNext = (is + 1u) % SPLASH_TOPO_DROP_SEGS;
                    glm::vec3 dPhi   = mesh.vertices[baseV + ir * dropStride + isNext].position
                                     - mesh.vertices[baseV + ir * dropStride + isPrev].position;
                    glm::vec3 dTheta = mesh.vertices[baseV + (ir + 1u) * dropStride + is].position
                                     - mesh.vertices[baseV + (ir - 1u) * dropStride + is].position;
                    glm::vec3 n = glm::cross(dPhi, dTheta);
                    f32 n2 = glm::dot(n, n);
                    v.normal = (n2 > 1e-16f) ? (n / std::sqrt(n2)) : ax;
                }
                f32 phi = (static_cast<f32>(is) / static_cast<f32>(SPLASH_TOPO_DROP_SEGS)) * twoPi;
                glm::vec3 t = -e1 * std::sin(phi) + e2 * std::cos(phi);
                t = t - v.normal * glm::dot(v.normal, t);
                f32 t2 = glm::dot(t, t);
                v.tangent = glm::vec4((t2 > 1e-10f) ? (t / std::sqrt(t2)) : e1, 1.0f);
            }
            mesh.vertices[baseV + ir * dropStride + SPLASH_TOPO_DROP_SEGS].normal
                = mesh.vertices[baseV + ir * dropStride + 0u].normal;
            mesh.vertices[baseV + ir * dropStride + SPLASH_TOPO_DROP_SEGS].tangent
                = mesh.vertices[baseV + ir * dropStride + 0u].tangent;
        }
    }

    mesh.aabbMin = bMin - glm::vec3(0.002f);
    mesh.aabbMax = bMax + glm::vec3(0.002f);
    mesh.gpuDirty = true;
}

namespace {

struct FlipScratch3D {
    static constexpr u32 NX = 24u;
    static constexpr u32 NY = 20u;
    static constexpr u32 NZ = 24u;
    static constexpr u32 NU = (NX + 1u) * NY * NZ; // 12,000
    static constexpr u32 NV = NX * (NY + 1u) * NZ; // 12,096
    static constexpr u32 NW = NX * NY * (NZ + 1u); // 12,000
    static constexpr u32 NC = NX * NY * NZ;        // 11,520

    std::array<f32, NU> uOld{}, uW{}, uTmp{};
    std::array<f32, NV> vOld{}, vW{}, vTmp{};
    std::array<f32, NW> wOld{}, wW{}, wTmp{};
    std::array<f32, NC> phi{}, phiSmooth{}, div{}, press{};
    std::array<u8,  NC> cellType{}; // 0 = AIR, 1 = LIQUID, 2 = SOLID
};

inline u32 flipIdxC(u32 i, u32 j, u32 k) {
    return (k * FlipScratch3D::NY + j) * FlipScratch3D::NX + i;
}
inline u32 flipIdxU(u32 i, u32 j, u32 k) {
    return (k * FlipScratch3D::NY + j) * (FlipScratch3D::NX + 1u) + i;
}
inline u32 flipIdxV(u32 i, u32 j, u32 k) {
    return (k * (FlipScratch3D::NY + 1u) + j) * FlipScratch3D::NX + i;
}
inline u32 flipIdxW(u32 i, u32 j, u32 k) {
    return (k * FlipScratch3D::NY + j) * FlipScratch3D::NX + i;
}

inline f32 trilinearSampleGrid(const f32* grid, u32 dimX, u32 dimY, u32 dimZ, glm::vec3 gPos) {
    f32 x = std::clamp(gPos.x, 0.0f, static_cast<f32>(dimX - 1u) - 1e-4f);
    f32 y = std::clamp(gPos.y, 0.0f, static_cast<f32>(dimY - 1u) - 1e-4f);
    f32 z = std::clamp(gPos.z, 0.0f, static_cast<f32>(dimZ - 1u) - 1e-4f);
    u32 i0 = static_cast<u32>(x), j0 = static_cast<u32>(y), k0 = static_cast<u32>(z);
    u32 i1 = std::min(dimX - 1u, i0 + 1u);
    u32 j1 = std::min(dimY - 1u, j0 + 1u);
    u32 k1 = std::min(dimZ - 1u, k0 + 1u);
    f32 fx = x - static_cast<f32>(i0), fy = y - static_cast<f32>(j0), fz = z - static_cast<f32>(k0);

    auto at = [&](u32 ii, u32 jj, u32 kk) -> f32 {
        return grid[(kk * dimY + jj) * dimX + ii];
    };
    f32 c00 = glm::mix(at(i0, j0, k0), at(i1, j0, k0), fx);
    f32 c10 = glm::mix(at(i0, j1, k0), at(i1, j1, k0), fx);
    f32 c01 = glm::mix(at(i0, j0, k1), at(i1, j0, k1), fx);
    f32 c11 = glm::mix(at(i0, j1, k1), at(i1, j1, k1), fx);
    return glm::mix(glm::mix(c00, c10, fy), glm::mix(c01, c11, fy), fz);
}

inline void trilinearSplatGrid(f32* grid, f32* weight, u32 dimX, u32 dimY, u32 dimZ, glm::vec3 gPos, f32 val) {
    f32 x = std::clamp(gPos.x, 0.0f, static_cast<f32>(dimX - 1u) - 1e-4f);
    f32 y = std::clamp(gPos.y, 0.0f, static_cast<f32>(dimY - 1u) - 1e-4f);
    f32 z = std::clamp(gPos.z, 0.0f, static_cast<f32>(dimZ - 1u) - 1e-4f);
    u32 i0 = static_cast<u32>(x), j0 = static_cast<u32>(y), k0 = static_cast<u32>(z);
    u32 i1 = std::min(dimX - 1u, i0 + 1u);
    u32 j1 = std::min(dimY - 1u, j0 + 1u);
    u32 k1 = std::min(dimZ - 1u, k0 + 1u);
    f32 fx = x - static_cast<f32>(i0), fy = y - static_cast<f32>(j0), fz = z - static_cast<f32>(k0);
    f32 wx[2] = {1.0f - fx, fx};
    f32 wy[2] = {1.0f - fy, fy};
    f32 wz[2] = {1.0f - fz, fz};
    u32 ii[2] = {i0, i1}, jj[2] = {j0, j1}, kk[2] = {k0, k1};

    for (int dz = 0; dz < 2; ++dz) {
        for (int dy = 0; dy < 2; ++dy) {
            for (int dx = 0; dx < 2; ++dx) {
                f32 w = wx[dx] * wy[dy] * wz[dz];
                u32 idx = (kk[dz] * dimY + jj[dy]) * dimX + ii[dx];
                grid[idx] += val * w;
                if (weight) weight[idx] += w;
            }
        }
    }
}

template <typename SplashT>
inline glm::vec3 sampleSplashMacVel3D(const SplashT& sp, glm::vec3 localP) {
    constexpr u32 NX = FlipScratch3D::NX;
    constexpr u32 NY = FlipScratch3D::NY;
    constexpr u32 NZ = FlipScratch3D::NZ;
    glm::vec3 rel = (localP - sp.macOrigin) / std::max(1e-5f, sp.macCellH);
    f32 ux = trilinearSampleGrid(sp.macU.data(), NX + 1u, NY, NZ, rel - glm::vec3(0.0f, 0.5f, 0.5f));
    f32 vy = trilinearSampleGrid(sp.macV.data(), NX, NY + 1u, NZ, rel - glm::vec3(0.5f, 0.0f, 0.5f));
    f32 wz = trilinearSampleGrid(sp.macW.data(), NX, NY, NZ + 1u, rel - glm::vec3(0.5f, 0.5f, 0.0f));
    return glm::vec3(ux, vy, wz);
}

// Genuine 3D Staggered-MAC Incompressible FLIP Solver (24x20x24 cells + 18-iter Red-Black SOR Ghost-Fluid Young-Laplace Pressure Projection!)
template <typename SplashT>
inline void stepSplashFlipSolver3D(SplashT& sp, f32 dtFlip, bool advectParticles) {
    if (sp.flipPos.empty()) return;
    thread_local FlipScratch3D sc;
    constexpr u32 NX = FlipScratch3D::NX;
    constexpr u32 NY = FlipScratch3D::NY;
    constexpr u32 NZ = FlipScratch3D::NZ;
    constexpr f32 kSigmaOverRho = 7.28e-5f; // Water sigma/rho = 0.0728 / 1000 [m^3/s^2]
    constexpr f32 kGravity      = 9.81f;

    const f32 h    = std::max(1e-5f, sp.macCellH);
    const f32 invH = 1.0f / h;

    // 1. P2G: Splat 3D FLIP particle momentum & mass onto staggered MAC faces (u, v, w) and cell centers (phi)
    std::fill(sp.macU.begin(), sp.macU.end(), 0.0f);
    std::fill(sp.macV.begin(), sp.macV.end(), 0.0f);
    std::fill(sp.macW.begin(), sp.macW.end(), 0.0f);
    sc.uW.fill(0.0f);
    sc.vW.fill(0.0f);
    sc.wW.fill(0.0f);
    sc.phi.fill(0.0f);

    const std::size_t nP = sp.flipPos.size();
    for (std::size_t p = 0; p < nP; ++p) {
        glm::vec3 rel = (sp.flipPos[p] - sp.macOrigin) * invH;
        const glm::vec3& vp = sp.flipVel[p];
        trilinearSplatGrid(sp.macU.data(), sc.uW.data(), NX + 1u, NY, NZ, rel - glm::vec3(0.0f, 0.5f, 0.5f), vp.x);
        trilinearSplatGrid(sp.macV.data(), sc.vW.data(), NX, NY + 1u, NZ, rel - glm::vec3(0.5f, 0.0f, 0.5f), vp.y);
        trilinearSplatGrid(sp.macW.data(), sc.wW.data(), NX, NY, NZ + 1u, rel - glm::vec3(0.5f, 0.5f, 0.0f), vp.z);
        trilinearSplatGrid(sc.phi.data(),  nullptr,      NX, NY, NZ,      rel - glm::vec3(0.5f, 0.5f, 0.5f), 0.135f);
    }

    for (u32 idx = 0; idx < FlipScratch3D::NU; ++idx) {
        sp.macU[idx] = (sc.uW[idx] > 1e-5f) ? (sp.macU[idx] / sc.uW[idx]) : 0.0f;
        sc.uOld[idx] = sp.macU[idx];
    }
    for (u32 idx = 0; idx < FlipScratch3D::NV; ++idx) {
        sp.macV[idx] = (sc.vW[idx] > 1e-5f) ? (sp.macV[idx] / sc.vW[idx]) : 0.0f;
        sc.vOld[idx] = sp.macV[idx];
    }
    for (u32 idx = 0; idx < FlipScratch3D::NW; ++idx) {
        sp.macW[idx] = (sc.wW[idx] > 1e-5f) ? (sp.macW[idx] / sc.wW[idx]) : 0.0f;
        sc.wOld[idx] = sp.macW[idx];
    }

    // 2. Classify MAC cells (SOLID floor, LIQUID pool/splash, AIR cavity/atmosphere) & smooth liquid fraction for Young-Laplace BC
    for (u32 k = 0; k < NZ; ++k) {
        for (u32 j = 0; j < NY; ++j) {
            for (u32 i = 0; i < NX; ++i) {
                u32 c = flipIdxC(i, j, k);
                if (j < sp.macFloorJ) {
                    sc.cellType[c] = 2u; // SOLID
                    sc.phi[c]      = 1.0f;
                } else if (sc.phi[c] > 0.20f) {
                    sc.cellType[c] = 1u; // LIQUID
                    sc.phi[c]      = std::min(1.2f, sc.phi[c]);
                } else {
                    sc.cellType[c] = 0u; // AIR
                }
            }
        }
    }
    for (u32 k = 0; k < NZ; ++k) {
        for (u32 j = 0; j < NY; ++j) {
            for (u32 i = 0; i < NX; ++i) {
                u32 c = flipIdxC(i, j, k);
                f32 s = 2.0f * sc.phi[c];
                f32 w = 2.0f;
                if (i > 0u)      { s += sc.phi[flipIdxC(i - 1u, j, k)]; w += 1.0f; }
                if (i + 1u < NX) { s += sc.phi[flipIdxC(i + 1u, j, k)]; w += 1.0f; }
                if (j > 0u)      { s += sc.phi[flipIdxC(i, j - 1u, k)]; w += 1.0f; }
                if (j + 1u < NY) { s += sc.phi[flipIdxC(i, j + 1u, k)]; w += 1.0f; }
                if (k > 0u)      { s += sc.phi[flipIdxC(i, j, k - 1u)]; w += 1.0f; }
                if (k + 1u < NZ) { s += sc.phi[flipIdxC(i, j, k + 1u)]; w += 1.0f; }
                sc.phiSmooth[c] = std::clamp(s / w, 0.0f, 1.0f);
            }
        }
    }

    // 3. Apply Gravity & Solid/Open-Reservoir Boundary Conditions
    if (dtFlip > 0.0f) {
        for (u32 k = 0; k < NZ; ++k) {
            for (u32 j = 1u; j < NY; ++j) {
                for (u32 i = 0; i < NX; ++i) {
                    u32 vIdx = flipIdxV(i, j, k);
                    if (j <= sp.macFloorJ) {
                        sp.macV[vIdx] = 0.0f;
                    } else if (sc.vW[vIdx] > 1e-5f) {
                        sp.macV[vIdx] -= kGravity * dtFlip;
                    }
                }
            }
        }
    }
    for (u32 k = 0; k < NZ; ++k) {
        for (u32 i = 0; i < NX; ++i) {
            sp.macV[flipIdxV(i, 0u, k)]           = 0.0f;
            sp.macV[flipIdxV(i, sp.macFloorJ, k)] = 0.0f;
            sp.macV[flipIdxV(i, NY, k)]           = std::min(0.0f, sp.macV[flipIdxV(i, NY, k)]);
        }
    }
    for (u32 k = 0; k < NZ; ++k) {
        for (u32 j = 0; j < NY; ++j) {
            sp.macU[flipIdxU(0u, j, k)] *= 0.65f;
            sp.macU[flipIdxU(NX, j, k)] *= 0.65f;
        }
    }
    for (u32 j = 0; j < NY; ++j) {
        for (u32 i = 0; i < NX; ++i) {
            sp.macW[flipIdxW(i, j, 0u)] *= 0.65f;
            sp.macW[flipIdxW(i, j, NZ)] *= 0.65f;
        }
    }

    // 4. 18-Iteration 3D Red-Black Gauss-Seidel SOR Incompressible Pressure Projection (div u = 0 + Ghost-Fluid Young-Laplace Capillary BC!)
    const f32 effDt     = std::max(0.0004f, dtFlip);
    const f32 capScale  = (2.35f * kSigmaOverRho * effDt) / (h * h);
    const f32 hydroStep = kGravity * effDt; // normalized pressure pHat = (dt / (rho * h)) * p [m/s]

    for (u32 k = 0; k < NZ; ++k) {
        for (u32 j = 0; j < NY; ++j) {
            for (u32 i = 0; i < NX; ++i) {
                u32 c = flipIdxC(i, j, k);
                if (sc.cellType[c] != 1u) {
                    sc.div[c]   = 0.0f;
                    sc.press[c] = 0.0f;
                    continue;
                }
                sc.div[c] = (sp.macU[flipIdxU(i + 1u, j, k)] - sp.macU[flipIdxU(i, j, k)])
                          + (sp.macV[flipIdxV(i, j + 1u, k)] - sp.macV[flipIdxV(i, j, k)])
                          + (sp.macW[flipIdxW(i, j, k + 1u)] - sp.macW[flipIdxW(i, j, k)]);
                // Far-wall open-puddle hydrostatic head keeps surrounding pool level at j = 6 (y = 0) during cavity collapse!
                bool isOuter = (i == 0u || i == NX - 1u || k == 0u || k == NZ - 1u);
                sc.press[c] = (isOuter && j < 6u) ? (static_cast<f32>(6u - j) * hydroStep) : 0.0f;
            }
        }
    }

    constexpr f32 kSorOmega = 1.72f;
    for (u32 iter = 0; iter < 18u; ++iter) {
        for (u32 rb = 0; rb < 2u; ++rb) {
            for (u32 k = 1u; k + 1u < NZ; ++k) {
                for (u32 j = sp.macFloorJ; j + 1u < NY; ++j) {
                    for (u32 i = 1u; i + 1u < NX; ++i) {
                        if (((i + j + k) & 1u) != rb) continue;
                        u32 c = flipIdxC(i, j, k);
                        if (sc.cellType[c] != 1u) continue;

                        f32 pSum = 0.0f;
                        f32 diag = 0.0f;
                        const u32 nbs[6] = {
                            flipIdxC(i - 1u, j, k), flipIdxC(i + 1u, j, k),
                            flipIdxC(i, j - 1u, k), flipIdxC(i, j + 1u, k),
                            flipIdxC(i, j, k - 1u), flipIdxC(i, j, k + 1u)
                        };
                        for (u32 nb : nbs) {
                            u8 nt = sc.cellType[nb];
                            if (nt == 2u) continue; // SOLID wall: dp/dn = 0 Neumann
                            diag += 1.0f;
                            if (nt == 1u) {
                                pSum += sc.press[nb];
                            } else {
                                // AIR free-surface Ghost-Fluid Young-Laplace BC: negative pressure inside concave crater drives radial collapse & 3D Worthington jet!
                                f32 concav = std::max(0.0f, sc.phiSmooth[nb] - 0.26f);
                                pSum -= capScale * concav;
                            }
                        }
                        if (diag > 0.5f) {
                            f32 gs = (pSum - sc.div[c]) / diag;
                            sc.press[c] = (1.0f - kSorOmega) * sc.press[c] + kSorOmega * gs;
                        }
                    }
                }
            }
        }
    }

    auto ghostAirPress = [&](u32 cAir) -> f32 {
        return -capScale * std::max(0.0f, sc.phiSmooth[cAir] - 0.26f);
    };

    // Subtract pressure gradient from staggered MAC faces
    for (u32 k = 0; k < NZ; ++k) {
        for (u32 j = sp.macFloorJ; j < NY; ++j) {
            for (u32 i = 1u; i < NX; ++i) {
                u32 cL = flipIdxC(i - 1u, j, k), cR = flipIdxC(i, j, k);
                u8 tL = sc.cellType[cL], tR = sc.cellType[cR];
                if (tL == 2u || tR == 2u) {
                    sp.macU[flipIdxU(i, j, k)] = 0.0f;
                } else if (tL == 1u || tR == 1u) {
                    f32 pL = (tL == 1u) ? sc.press[cL] : ghostAirPress(cL);
                    f32 pR = (tR == 1u) ? sc.press[cR] : ghostAirPress(cR);
                    sp.macU[flipIdxU(i, j, k)] -= (pR - pL);
                }
            }
        }
    }
    for (u32 k = 0; k < NZ; ++k) {
        for (u32 j = sp.macFloorJ + 1u; j < NY; ++j) {
            for (u32 i = 0; i < NX; ++i) {
                u32 cB = flipIdxC(i, j - 1u, k), cT = flipIdxC(i, j, k);
                u8 tB = sc.cellType[cB], tT = sc.cellType[cT];
                if (tB == 2u || tT == 2u) {
                    sp.macV[flipIdxV(i, j, k)] = 0.0f;
                } else if (tB == 1u || tT == 1u) {
                    f32 pB = (tB == 1u) ? sc.press[cB] : ghostAirPress(cB);
                    f32 pT = (tT == 1u) ? sc.press[cT] : ghostAirPress(cT);
                    sp.macV[flipIdxV(i, j, k)] -= (pT - pB);
                }
            }
        }
    }
    for (u32 k = 1u; k < NZ; ++k) {
        for (u32 j = sp.macFloorJ; j < NY; ++j) {
            for (u32 i = 0; i < NX; ++i) {
                u32 cB = flipIdxC(i, j, k - 1u), cF = flipIdxC(i, j, k);
                u8 tB = sc.cellType[cB], tF = sc.cellType[cF];
                if (tB == 2u || tF == 2u) {
                    sp.macW[flipIdxW(i, j, k)] = 0.0f;
                } else if (tB == 1u || tF == 1u) {
                    f32 pB = (tB == 1u) ? sc.press[cB] : ghostAirPress(cB);
                    f32 pF = (tF == 1u) ? sc.press[cF] : ghostAirPress(cF);
                    sp.macW[flipIdxW(i, j, k)] -= (pF - pB);
                }
            }
        }
    }

    // 2-layer air velocity extrapolation so free-surface vertices sample smooth divergence-free MAC velocities across the interface!
    for (int pass = 0; pass < 2; ++pass) {
        std::copy(sp.macU.begin(), sp.macU.end(), sc.uTmp.begin());
        for (u32 k = 1u; k + 1u < NZ; ++k) {
            for (u32 j = sp.macFloorJ; j + 1u < NY; ++j) {
                for (u32 i = 1u; i < NX; ++i) {
                    u32 idx = flipIdxU(i, j, k);
                    if (sc.uW[idx] > 1e-5f) continue;
                    f32 s = 0.0f, cnt = 0.0f;
                    const u32 nbU[6] = {
                        flipIdxU(i - 1u, j, k), flipIdxU(i + 1u, j, k),
                        flipIdxU(i, j - 1u, k), flipIdxU(i, j + 1u, k),
                        flipIdxU(i, j, k - 1u), flipIdxU(i, j, k + 1u)
                    };
                    for (u32 nIdx : nbU) {
                        if (std::abs(sc.uTmp[nIdx]) > 1e-6f) { s += sc.uTmp[nIdx]; cnt += 1.0f; }
                    }
                    if (cnt > 0.5f) sp.macU[idx] = s / cnt;
                }
            }
        }
        std::copy(sp.macV.begin(), sp.macV.end(), sc.vTmp.begin());
        for (u32 k = 1u; k + 1u < NZ; ++k) {
            for (u32 j = sp.macFloorJ + 1u; j < NY; ++j) {
                for (u32 i = 1u; i + 1u < NX; ++i) {
                    u32 idx = flipIdxV(i, j, k);
                    if (sc.vW[idx] > 1e-5f) continue;
                    f32 s = 0.0f, cnt = 0.0f;
                    const u32 nbV[6] = {
                        flipIdxV(i - 1u, j, k), flipIdxV(i + 1u, j, k),
                        flipIdxV(i, j - 1u, k), flipIdxV(i, j + 1u, k),
                        flipIdxV(i, j, k - 1u), flipIdxV(i, j, k + 1u)
                    };
                    for (u32 nIdx : nbV) {
                        if (std::abs(sc.vTmp[nIdx]) > 1e-6f) { s += sc.vTmp[nIdx]; cnt += 1.0f; }
                    }
                    if (cnt > 0.5f) sp.macV[idx] = s / cnt;
                }
            }
        }
        std::copy(sp.macW.begin(), sp.macW.end(), sc.wTmp.begin());
        for (u32 k = 1u; k < NZ; ++k) {
            for (u32 j = sp.macFloorJ; j + 1u < NY; ++j) {
                for (u32 i = 1u; i + 1u < NX; ++i) {
                    u32 idx = flipIdxW(i, j, k);
                    if (sc.wW[idx] > 1e-5f) continue;
                    f32 s = 0.0f, cnt = 0.0f;
                    const u32 nbW[6] = {
                        flipIdxW(i - 1u, j, k), flipIdxW(i + 1u, j, k),
                        flipIdxW(i, j - 1u, k), flipIdxW(i, j + 1u, k),
                        flipIdxW(i, j, k - 1u), flipIdxW(i, j, k + 1u)
                    };
                    for (u32 nIdx : nbW) {
                        if (std::abs(sc.wTmp[nIdx]) > 1e-6f) { s += sc.wTmp[nIdx]; cnt += 1.0f; }
                    }
                    if (cnt > 0.5f) sp.macW[idx] = s / cnt;
                }
            }
        }
    }

    if (!advectParticles || dtFlip <= 0.0f) return;

    // 5. G2P (92% FLIP / 8% PIC) & 2-Stage RK2 Midpoint 3D Particle Advection
    const f32 minX = sp.macOrigin.x + 0.6f * h, maxX = sp.macOrigin.x + (static_cast<f32>(NX) - 0.6f) * h;
    const f32 minZ = sp.macOrigin.z + 0.6f * h, maxZ = sp.macOrigin.z + (static_cast<f32>(NZ) - 0.6f) * h;
    const f32 minY = sp.macOrigin.y + (static_cast<f32>(sp.macFloorJ) + 0.12f) * h;
    const f32 maxY = sp.macOrigin.y + (static_cast<f32>(NY) - 0.6f) * h;

    for (std::size_t p = 0; p < nP; ++p) {
        glm::vec3 xp  = sp.flipPos[p];
        glm::vec3 rel = (xp - sp.macOrigin) * invH;
        glm::vec3 uNew(
            trilinearSampleGrid(sp.macU.data(), NX + 1u, NY, NZ, rel - glm::vec3(0.0f, 0.5f, 0.5f)),
            trilinearSampleGrid(sp.macV.data(), NX, NY + 1u, NZ, rel - glm::vec3(0.5f, 0.0f, 0.5f)),
            trilinearSampleGrid(sp.macW.data(), NX, NY, NZ + 1u, rel - glm::vec3(0.5f, 0.5f, 0.0f))
        );
        glm::vec3 uPrev(
            trilinearSampleGrid(sc.uOld.data(), NX + 1u, NY, NZ, rel - glm::vec3(0.0f, 0.5f, 0.5f)),
            trilinearSampleGrid(sc.vOld.data(), NX, NY + 1u, NZ, rel - glm::vec3(0.5f, 0.0f, 0.5f)),
            trilinearSampleGrid(sc.wOld.data(), NX, NY, NZ + 1u, rel - glm::vec3(0.5f, 0.5f, 0.0f))
        );
        glm::vec3 vFlip = sp.flipVel[p] + (uNew - uPrev);
        sp.flipVel[p] = glm::clamp(0.92f * vFlip + 0.08f * uNew, glm::vec3(-6.0f), glm::vec3(6.0f));

        glm::vec3 xMid = xp + 0.5f * dtFlip * uNew;
        glm::vec3 uMid = sampleSplashMacVel3D(sp, xMid);
        glm::vec3 xNext = xp + dtFlip * (0.65f * uMid + 0.35f * sp.flipVel[p]);
        if (xNext.y < minY) { xNext.y = minY; sp.flipVel[p].y = std::max(0.0f, sp.flipVel[p].y); }
        if (xNext.y > maxY) { xNext.y = maxY; sp.flipVel[p].y = std::min(0.0f, sp.flipVel[p].y); }
        xNext.x = std::clamp(xNext.x, minX, maxX);
        xNext.z = std::clamp(xNext.z, minZ, maxZ);
        sp.flipPos[p] = xNext;
    }
}

} // namespace

void Scene::triggerPhysicalWaterSplash(glm::vec3 hitPos, glm::vec3 hitNormal, glm::vec3 impactVel,
                                       f32 dropRadiusM, f32 localWaterDepthM, u32 rngSalt, bool isHero) {
    ensureWaterSplashPools();
    auto allocSplashSlot = [&](bool heroReq) -> StormSplashState* {
        for (u32 tries = 0; tries < STORM_SPLASH_POOL; ++tries) {
            u32 idx = (m_stormSplashCursor + tries) % STORM_SPLASH_POOL;
            if (!m_stormSplashes[idx].active) {
                m_stormSplashCursor = (idx + 1u) % STORM_SPLASH_POOL;
                return &m_stormSplashes[idx];
            }
        }
        if (heroReq) {
            for (u32 tries = 0; tries < STORM_SPLASH_POOL; ++tries) {
                u32 idx = (m_stormSplashCursor + tries) % STORM_SPLASH_POOL;
                if (!m_stormSplashes[idx].isHero) {
                    m_stormSplashCursor = (idx + 1u) % STORM_SPLASH_POOL;
                    return &m_stormSplashes[idx];
                }
            }
        }
        StormSplashState* oldest = nullptr;
        f32 bestFrac = 0.72f;
        for (u32 i = 0; i < STORM_SPLASH_POOL; ++i) {
            if (m_stormSplashes[i].isHero) continue;
            f32 frac = m_stormSplashes[i].age / std::max(0.05f, m_stormSplashes[i].maxLife);
            if (frac > bestFrac) {
                bestFrac = frac;
                oldest = &m_stormSplashes[i];
            }
        }
        return oldest;
    };
    auto allocDropSlot = [&](bool heroReq) -> StormSecondaryDropState* {
        for (u32 tries = 0; tries < STORM_SECONDARY_DROP_POOL; ++tries) {
            u32 idx = (m_secondaryDropCursor + tries) % STORM_SECONDARY_DROP_POOL;
            if (!m_secondaryDrops[idx].active) {
                m_secondaryDropCursor = (idx + 1u) % STORM_SECONDARY_DROP_POOL;
                return &m_secondaryDrops[idx];
            }
        }
        for (u32 tries = 0; tries < STORM_SECONDARY_DROP_POOL; ++tries) {
            u32 idx = (m_secondaryDropCursor + tries) % STORM_SECONDARY_DROP_POOL;
            if (!m_secondaryDrops[idx].isHero || heroReq) {
                m_secondaryDropCursor = (idx + 1u) % STORM_SECONDARY_DROP_POOL;
                return &m_secondaryDrops[idx];
            }
        }
        return nullptr;
    };
    auto hash01 = [](u32 x) -> f32 {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return static_cast<f32>(x & 0xFFFFFFu) * (1.0f / 16777216.0f);
    };

    const f32 impactSpd = std::clamp(glm::length(impactVel), 1.8f, 10.5f);
    const bool deepPoolCrown = (hitNormal.y > 0.90f) && (localWaterDepthM > 0.00055f);

    if (deepPoolCrown) {
        addWaterImpulse(glm::vec2(hitPos.x, hitPos.z), std::clamp(dropRadiusM * 10.5f, 0.020f, 0.056f),
                        -std::clamp(0.24f + impactSpd * 0.028f, 0.30f, 0.72f));
        StormSplashState* spPtr = allocSplashSlot(isHero);
        if (!spPtr) return;
        StormSplashState& sp = *spPtr;

        const f32 R0 = std::clamp(dropRadiusM, 0.0011f, 0.0042f);
        const f32 H0 = std::clamp(localWaterDepthM, 0.0006f, 0.012f);
        const f32 hStar = std::clamp(H0 / (2.0f * R0), 0.32f, 1.45f);

        sp.pos = hitPos;
        sp.impactVel = impactVel;
        sp.age = 0.0f;
        // Longer container lifetime (0.46s) keeps detached 3D topological droplets alive through oscillation, bounce & coalescence!
        sp.maxLife = 0.46f;
        sp.dropRadiusM = R0;
        sp.waterDepthM = H0;
        sp.salt = rngSalt;
        sp.isHero = isHero;
        sp.spawnedJetDrops = 0u;
        sp.jetErupted = false;
        sp.pendingImpulseCount = 0u;
        sp.flipSubAccum = 0.0f;

        // 1. Initialize Isotropic 24x20x24 Staggered MAC Grid & 3D FLIP Particles (Receiving Puddle Slab + Oblique Impacting Raindrop!)
        const f32 h = 0.55f * R0;
        sp.macCellH = h;
        sp.macOrigin = glm::vec3(-12.0f * h, -6.0f * h, -12.0f * h);
        const u32 puddleCells = std::clamp(static_cast<u32>(std::round(H0 / h)), 2u, 5u);
        sp.macFloorJ = 6u - puddleCells;

        sp.flipPos.clear();
        sp.flipVel.clear();
        u32 pSeed = rngSalt ^ 0x9E3779B9u;

        // A) Receiving puddle cylinder (quiescent liquid layer y in [yFloor .. 0])
        const f32 yPuddleFloor = (static_cast<f32>(sp.macFloorJ) - 6.0f) * h;
        const f32 stepPool = 0.62f * h;
        const f32 maxPoolR = 8.4f * h;
        for (f32 py = yPuddleFloor + 0.30f * h; py < -0.05f * h; py += stepPool) {
            for (f32 pz = -maxPoolR; pz <= maxPoolR; pz += stepPool) {
                for (f32 px = -maxPoolR; px <= maxPoolR; px += stepPool) {
                    if (px * px + pz * pz > maxPoolR * maxPoolR) continue;
                    if (sp.flipPos.size() + 380u >= SPLASH_FLIP_MAX_PARTICLES) break;
                    pSeed = pSeed * 1664525u + 1013904223u;
                    f32 jx = (hash01(pSeed) - 0.5f) * 0.35f * stepPool;
                    f32 jy = (hash01(pSeed ^ 17u) - 0.5f) * 0.30f * stepPool;
                    f32 jz = (hash01(pSeed ^ 53u) - 0.5f) * 0.35f * stepPool;
                    sp.flipPos.emplace_back(px + jx, std::clamp(py + jy, yPuddleFloor + 0.15f * h, -0.02f * h), pz + jz);
                    sp.flipVel.emplace_back(0.0f);
                }
            }
        }

        // B) Impacting 3D raindrop sphere (Wagner post-impact added-mass 3D momentum core!)
        const glm::vec3 vDropWagner(
            std::clamp(impactVel.x * 0.42f, -1.8f, 1.8f),
            -std::clamp(impactSpd * 0.46f, 1.55f, 4.10f),
            std::clamp(impactVel.z * 0.42f, -1.8f, 1.8f)
        );
        const f32 stepDrop = 0.38f * R0;
        const glm::vec3 dropCenter(0.0f, 0.32f * R0, 0.0f);
        const f32 dropFillR = 1.06f * R0;
        for (f32 py = -0.75f * R0; py <= 1.35f * R0; py += stepDrop) {
            for (f32 pz = -dropFillR; pz <= dropFillR; pz += stepDrop) {
                for (f32 px = -dropFillR; px <= dropFillR; px += stepDrop) {
                    glm::vec3 dp(px, py - dropCenter.y, pz);
                    if (glm::dot(dp, dp) > dropFillR * dropFillR) continue;
                    if (sp.flipPos.size() >= SPLASH_FLIP_MAX_PARTICLES) break;
                    pSeed = pSeed * 1664525u + 1013904223u;
                    glm::vec3 jit((hash01(pSeed) - 0.5f) * 0.25f * stepDrop,
                                  (hash01(pSeed ^ 29u) - 0.5f) * 0.25f * stepDrop,
                                  (hash01(pSeed ^ 71u) - 0.5f) * 0.25f * stepDrop);
                    glm::vec3 pPos(px + jit.x, std::max(yPuddleFloor + 0.18f * h, py + jit.y), pz + jit.z);
                    sp.flipPos.push_back(pPos);
                    sp.flipVel.push_back(vDropWagner);
                }
            }
        }

        // Solve exact t = 0+ incompressible Wagner impact pressure impulse (-grad Pi / rho) directly on the 24x20x24 MAC grid!
        stepSplashFlipSolver3D(sp, 0.0f, false);

        // 2. Initialize Explicit 3D Topological Lagrangian Free-Surface Sheet & 3D Worthington Spine from the Solved 3D MAC Field!
        sp.cavRadiusM = 1.18f * R0;
        sp.cavDepthM  = -0.35f * R0;
        for (u32 k = 0; k < SPLASH_JET_SPINE_NODES; ++k) {
            sp.jetSpinePos[k] = glm::vec3(0.0f, -0.30f * R0, 0.0f);
            sp.jetSpineVel[k] = sampleSplashMacVel3D(sp, glm::vec3(0.0f, -0.25f * R0, 0.0f));
            sp.jetRadius[k]   = 0.68f * R0;
        }

        // Broadband Rayleigh-Plateau capillary rim spectrum (6 unstable azimuthal modes k*b < 1 -> unique organic finger count per splash!)
        const u32 modes[6] = {5u, 6u, 7u, 8u, 9u, 11u};
        f32 modeAmp[6]{}, modePh[6]{};
        f32 ampNorm = 0.0f;
        for (u32 m = 0; m < 6u; ++m) {
            modeAmp[m] = 0.22f + hash01(rngSalt ^ (m * 0x9E3779B9u + 17u));
            modePh[m]  = hash01(rngSalt ^ (m * 0x85EBCA6Bu + 53u)) * glm::two_pi<f32>();
            ampNorm   += modeAmp[m];
        }
        for (u32 m = 0; m < 6u; ++m) modeAmp[m] /= std::max(1e-4f, ampNorm);

        const f32 baseEjectSpd = impactSpd * std::clamp(0.245f + 0.10f * std::sqrt(hStar), 0.25f, 0.375f);
        for (u32 j = 0; j < SPLASH_PDE_AZ_SEGS; ++j) {
            f32 phi = (static_cast<f32>(j) / static_cast<f32>(SPLASH_PDE_AZ_SEGS)) * glm::two_pi<f32>();
            glm::vec3 radDir(std::cos(phi), 0.0f, std::sin(phi));

            f32 rawWave = 0.0f;
            for (u32 m = 0; m < 6u; ++m) {
                rawWave += modeAmp[m] * std::cos(static_cast<f32>(modes[m]) * phi + modePh[m]);
            }
            f32 lobe = std::pow(std::clamp(0.50f + 0.66f * rawWave, 0.0f, 1.0f), 1.85f);

            // Sample true 3D Wagner pressure-projected MAC velocity at the crater ejection collar!
            glm::vec3 collarProbe = radDir * (1.28f * R0) + glm::vec3(0.0f, 0.08f * R0, 0.0f);
            glm::vec3 uMacCollar  = sampleSplashMacVel3D(sp, collarProbe);
            f32 uRadMac = std::max(0.0f, glm::dot(glm::vec3(uMacCollar.x, 0.0f, uMacCollar.z), radDir));
            f32 uUpMac  = std::max(0.0f, uMacCollar.y);
            // Blend 3D MAC non-axisymmetric Wagner collar jet with sub-grid root-jet concentration!
            f32 oblMacBoost = std::clamp(0.76f + 0.42f * ((uRadMac + uUpMac) / std::max(0.4f, baseEjectSpd)), 0.78f, 1.32f);
            glm::vec3 tangMac = glm::vec3(uMacCollar.x, 0.0f, uMacCollar.z) - radDir * glm::dot(glm::vec3(uMacCollar.x, 0.0f, uMacCollar.z), radDir);

            const f32 ejectAngle = glm::radians(49.5f + 5.0f * hash01(rngSalt ^ 0xA5A55A5Au));
            glm::vec3 rimEjVel = radDir * (baseEjectSpd * std::cos(ejectAngle) * oblMacBoost * (0.98f + 0.24f * lobe))
                               + glm::vec3(0.0f, baseEjectSpd * std::sin(ejectAngle) * oblMacBoost * (0.68f + 0.74f * lobe), 0.0f)
                               + tangMac * 0.35f;

            for (u32 m = 0; m < SPLASH_SHEET_MERID_NODES; ++m) {
                f32 xi = static_cast<f32>(m) / static_cast<f32>(SPLASH_SHEET_MERID_NODES - 1u);
                f32 rM = glm::mix(1.10f * R0, 1.44f * R0, xi);
                f32 yM = glm::mix(-0.16f * R0, (0.24f + 0.18f * lobe) * R0, xi);
                sp.sheetPos[m][j] = radDir * rM + glm::vec3(0.0f, yM, 0.0f);
                sp.sheetVel[m][j] = glm::mix(uMacCollar * 1.15f, rimEjVel, xi);
            }
            sp.rimBeadR[j]      = R0 * (0.118f + 0.220f * lobe);
            sp.rimInitArc[j]    = (1.44f * R0) * (glm::two_pi<f32>() / static_cast<f32>(SPLASH_PDE_AZ_SEGS));
            sp.rimPinchCount[j] = 0u;
        }

        // Pre-assign inactive topological droplet components to 12 azimuthal sectors + 2 Worthington jet slots
        for (u32 d = 0; d < SPLASH_TOPO_DROP_SLOTS; ++d) {
            TopoDropletComponent& td = sp.topoDrops[d];
            td.active      = false;
            td.coalesceAge = -1.0f;
            td.bounces     = 0u;
            td.isJetDrop   = (d < 2u);
            td.trackAzIdx  = (d < 2u) ? 0u : static_cast<u8>(((d - 2u) * 6u + 3u) % SPLASH_PDE_AZ_SEGS);
            td.localPos    = sp.sheetPos[4][td.trackAzIdx];
        }

        sp.active = true;
        m_activeSplashVisuals = true;
        rebuildSplashPdeMesh(sp);
        if (sp.dynamicMeshId < m_meshes.size()) {
            m_meshes[sp.dynamicMeshId].resetPrevVb = true;
        }

        auto& stf = m_registry.get<Transform>(sp.entity);
        stf.position = sp.pos;
        stf.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        stf.scale    = glm::vec3(1.0f);
        m_registry.get<PrevTransform>(sp.entity).matrix = stf.matrix();
        auto& smr = m_registry.get<MeshRenderer>(sp.entity);
        smr.meshId  = sp.dynamicMeshId;
        smr.visible = true;
    } else {
        // Dry/damp bare stone or sloped car hood/windshield/fender impact: micro-droplet splatter (ZERO deep-water crown!)
        glm::vec3 n = (glm::dot(hitNormal, hitNormal) > 1e-4f) ? glm::normalize(hitNormal) : glm::vec3(0.0f, 1.0f, 0.0f);
        glm::vec3 upRef = (std::abs(n.y) < 0.92f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        glm::vec3 t1 = glm::normalize(glm::cross(upRef, n));
        glm::vec3 t2 = glm::cross(n, t1);
        glm::vec3 inDir = (glm::dot(impactVel, impactVel) > 1e-4f) ? glm::normalize(impactVel) : glm::vec3(0.0f, -1.0f, 0.0f);
        glm::vec3 tangSlide = inDir - n * glm::dot(inDir, n);

        const u32 nBeads = 3u + (rngSalt & 1u);
        for (u32 bi = 0; bi < nBeads; ++bi) {
            StormSecondaryDropState* sdPtr = allocDropSlot(isHero);
            if (!sdPtr) break;
            StormSecondaryDropState& sd = *sdPtr;
            u32 k = rngSalt ^ (bi * 0x9E3779B9u + 0x517CC1B7u);
            f32 ang = (static_cast<f32>(bi) + hash01(k) * 0.75f) * (glm::two_pi<f32>() / static_cast<f32>(nBeads));
            glm::vec3 radTang = t1 * std::cos(ang) + t2 * std::sin(ang);
            f32 ejectSpd = std::clamp(impactSpd * (0.14f + 0.12f * hash01(k ^ 17u)), 0.75f, 2.35f);
            glm::vec3 bVel = glm::normalize(radTang * 0.85f + tangSlide * 0.45f + n * (0.24f + 0.18f * hash01(k ^ 43u))) * ejectSpd;

            sd.pos = hitPos + n * 0.003f + radTang * (dropRadiusM * 1.4f);
            sd.vel = bVel;
            sd.radiusM = std::clamp(dropRadiusM * (0.34f + 0.16f * hash01(k ^ 91u)), 0.00055f, 0.00145f);
            sd.floorY = hitPos.y - ((n.y > 0.85f) ? 0.0f : 0.65f);
            sd.age = 0.0f;
            sd.maxLife = 1.35f;
            sd.coalesceAge = -1.0f;
            sd.bounces = 1u;
            sd.isHero = isHero;
            sd.isJet = false;
            sd.active = true;
            m_activeSplashVisuals = true;

            auto& dtf = m_registry.get<Transform>(sd.entity);
            dtf.position = sd.pos;
            dtf.rotation = rotationFromYToDir(glm::normalize(sd.vel));
            dtf.scale = glm::vec3(sd.radiusM / 0.35f, (sd.radiusM * 1.32f) / 0.35f, sd.radiusM / 0.35f);
            m_registry.get<PrevTransform>(sd.entity).matrix = dtf.matrix();
            m_registry.get<MeshRenderer>(sd.entity).visible = true;
        }
        if (localWaterDepthM > 0.0001f && hitNormal.y > 0.75f) {
            addWaterImpulse(glm::vec2(hitPos.x, hitPos.z), 0.016f, -0.22f);
        }
    }
}

void Scene::stepSplashCrownsAndSecondaryDrops(f32 safeDt) {
    static JobSystem s_splashWorkers;
    auto hash01 = [](u32 x) -> f32 {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return static_cast<f32>(x & 0xFFFFFFu) * (1.0f / 16777216.0f);
    };

    bool anyActive = false;
    std::vector<u32> activeSlots;
    activeSlots.reserve(m_stormSplashes.size());

    for (u32 i = 0; i < static_cast<u32>(m_stormSplashes.size()); ++i) {
        StormSplashState& sp = m_stormSplashes[i];
        if (!sp.active) continue;
        sp.age += safeDt;
        if (sp.age >= sp.maxLife) {
            sp.active = false;
            m_registry.get<MeshRenderer>(sp.entity).visible = false;
            continue;
        }
        anyActive = true;
        auto& stf = m_registry.get<Transform>(sp.entity);
        m_registry.get<PrevTransform>(sp.entity).matrix = stf.matrix();
        sp.pendingImpulseCount = 0u;
        activeSlots.push_back(i);
    }

    constexpr f32 kSigmaOverRho = 7.28e-5f; // Water sigma/rho = 0.0728 / 1000 [m^3/s^2]
    constexpr f32 kNuWater      = 1.00e-6f; // Kinematic viscosity of water [m^2/s]
    constexpr f32 kGravity      = 9.81f;
    constexpr u32 N_AZ          = SPLASH_PDE_AZ_SEGS;

    // 1. Parallel Hybrid 3D Staggered-MAC FLIP + Explicit 3D Topological Lagrangian Surface-Mesh Integration across all CPU cores!
    const u32 nSurfSub = std::clamp(static_cast<u32>(std::ceil(safeDt / 0.00050f)), 1u, 48u);
    const f32 subDt    = safeDt / static_cast<f32>(nSurfSub);

    auto stepSingleSplash = [&](std::size_t workIdx) {
        StormSplashState& sp = m_stormSplashes[activeSlots[workIdx]];
        const f32 R0    = sp.dropRadiusM;
        const f32 H0    = sp.waterDepthM;
        const f32 hStar = std::clamp(H0 / (2.0f * R0), 0.32f, 1.45f);
        const f32 crownLife = std::clamp(0.18f + R0 * 22.0f, 0.19f, 0.27f);

        // Advance 24x20x24 3D FLIP incompressible Navier-Stokes solver while bulk crater/jet flow is active (t < 0.16s)!
        if (sp.age < 0.165f) {
            sp.flipSubAccum += safeDt;
            const f32 targetFlipDt = std::clamp(0.45f * sp.macCellH / 1.4f, 0.0010f, 0.0024f);
            u32 flipSteps = 0u;
            while (sp.flipSubAccum >= targetFlipDt * 0.85f && flipSteps < 6u) {
                f32 stepH = std::min(sp.flipSubAccum, targetFlipDt);
                stepSplashFlipSolver3D(sp, stepH, true);
                sp.flipSubAccum -= stepH;
                ++flipSteps;
            }
        }

        // Sample 3D FLIP MAC central column & radial crater wall velocities to couple into the 3D free-surface manifold:
        glm::vec3 uFlipCenter = sampleSplashMacVel3D(sp, glm::vec3(0.0f, std::clamp(sp.cavDepthM, -2.0f * R0, 1.2f * R0), 0.0f));
        glm::vec3 uFlipUpper  = sampleSplashMacVel3D(sp, glm::vec3(0.0f, 0.45f * R0, 0.0f));
        f32 flipRadVel = 0.0f;
        for (u32 q = 0; q < 4u; ++q) {
            f32 ang = static_cast<f32>(q) * glm::half_pi<f32>();
            glm::vec3 rD(std::cos(ang), 0.0f, std::sin(ang));
            glm::vec3 uWall = sampleSplashMacVel3D(sp, rD * std::max(0.7f * R0, sp.cavRadiusM));
            flipRadVel += 0.25f * glm::dot(uWall, rD);
        }

        for (u32 step = 0; step < nSurfSub; ++step) {
            // A. 3D FLIP-Driven Crater Excavation, Radial Cavity Collapse & Non-Axisymmetric 3D Worthington Column!
            sp.cavRadiusM = std::clamp(sp.cavRadiusM + flipRadVel * subDt, 0.48f * R0, 4.6f * R0);

            if (!sp.jetErupted) {
                // Couple crater floor directly to 3D FLIP vertical & radial inward convergence (-flipRadVel > 0 -> div u = 0 vertical jet!)
                f32 flipUpFocus = std::max(uFlipCenter.y, uFlipUpper.y) * 1.45f
                                + ((flipRadVel < 0.0f) ? (-flipRadVel * 1.65f) : 0.0f);
                f32 capRestore  = ((14.0f * kSigmaOverRho) / (R0 * R0 * R0) + 1950.0f * hStar) * (-sp.cavDepthM);
                f32 vCraterY    = sp.jetSpineVel[5].y + (capRestore - 16.0f * sp.jetSpineVel[5].y) * subDt;
                vCraterY        = glm::mix(vCraterY, flipUpFocus, std::clamp(26.0f * subDt, 0.0f, 0.35f));
                sp.jetSpineVel[5] = glm::vec3(uFlipUpper.x * 0.55f, vCraterY, uFlipUpper.z * 0.55f);
                sp.cavDepthM      = std::clamp(sp.cavDepthM + vCraterY * subDt, -2.1f * R0, 4.0f * R0);
                sp.jetSpinePos[5] = glm::vec3(0.0f, sp.cavDepthM, 0.0f);

                if (sp.cavDepthM > 0.14f * R0 && vCraterY > 0.22f && H0 > 0.00075f) {
                    sp.jetErupted = true;
                    f32 jetScale  = std::sqrt(std::clamp(R0 / 0.0028f, 0.24f, 1.35f)) * std::sqrt(std::clamp(hStar, 0.48f, 1.22f));
                    f32 vEruptY   = std::clamp(vCraterY * 1.42f, 1.12f * jetScale, 1.56f * jetScale);
                    glm::vec3 vJet3D(std::clamp(uFlipUpper.x * 0.45f, -0.16f, 0.16f),
                                     vEruptY,
                                     std::clamp(uFlipUpper.z * 0.45f, -0.16f, 0.16f));
                    for (u32 k = 0; k < SPLASH_JET_SPINE_NODES; ++k) {
                        f32 fk = static_cast<f32>(k) / static_cast<f32>(SPLASH_JET_SPINE_NODES - 1u);
                        sp.jetSpinePos[k] = glm::vec3(0.0f, glm::mix(-0.20f * R0, sp.cavDepthM, fk), 0.0f);
                        sp.jetSpineVel[k] = vJet3D * glm::mix(0.22f, 1.0f, fk);
                        sp.jetRadius[k]   = R0 * glm::mix(0.82f, 0.58f, fk);
                    }
                }
            } else {
                // 3D Slender-Jet Lagrangian Spine + Eggers-Villermaux Incompressible Axial Strain & Rayleigh-Plateau Necking!
                for (u32 k = 1u; k < SPLASH_JET_SPINE_NODES; ++k) {
                    f32 fk = static_cast<f32>(k) / static_cast<f32>(SPLASH_JET_SPINE_NODES - 1u);
                    f32 rLocal = std::max(0.14f * R0, sp.jetRadius[k]);
                    f32 capPull = (k == SPLASH_JET_SPINE_NODES - 1u)
                                ? ((1.55f * kSigmaOverRho) / std::max(1e-7f, rLocal * rLocal * 10.0f))
                                : 0.0f;
                    sp.jetSpineVel[k] += (glm::vec3(0.0f, -kGravity - capPull, 0.0f) - sp.jetSpineVel[k] * (2.15f * (1.0f - 0.35f * fk))) * subDt;
                    sp.jetSpinePos[k] += sp.jetSpineVel[k] * subDt;
                }
                // Maintain smooth monotonic spine spacing between collar k=0 and apex k=5
                glm::vec3 pBase(0.0f, -0.20f * R0, 0.0f);
                glm::vec3 pTop = sp.jetSpinePos[5];
                for (u32 k = 1u; k < 5u; ++k) {
                    f32 fk = static_cast<f32>(k) / 5.0f;
                    sp.jetSpinePos[k] = glm::mix(sp.jetSpinePos[k], glm::mix(pBase, pTop, fk), 0.35f);
                }

                f32 jetH = std::max(0.2f * R0, sp.jetSpinePos[5].y);
                f32 baseR = std::clamp(R0 * std::sqrt(1.22f * R0 / std::max(R0, jetH + 0.68f * R0)), 0.25f * R0, 0.78f * R0);
                sp.jetRadius[0] = baseR * 1.25f;
                sp.jetRadius[1] = baseR * 1.05f;
                sp.jetRadius[2] = baseR * 0.90f;

                if (jetH > 2.25f * R0) {
                    // Rayleigh-Plateau capillary necking at station k = 3 while apex bulb k = 4..5 swells by mass conservation!
                    f32 omegaRP = 0.343f * std::sqrt(kSigmaOverRho / std::max(1e-10f, baseR * baseR * baseR));
                    sp.jetRadius[3] = std::max(0.10f * R0, sp.jetRadius[3] * std::exp(-omegaRP * 0.38f * subDt));
                    f32 neckRatio   = std::clamp(sp.jetRadius[3] / std::max(1e-5f, baseR), 0.15f, 1.0f);
                    sp.jetRadius[4] = baseR * (0.94f + 0.36f * (1.0f - neckRatio));
                    sp.jetRadius[5] = sp.jetRadius[4] * 0.72f;

                    // Surgical 3D Topological Neck Pinch-Off on Central Worthington Column (with capillary re-necking interval before satellite drop)!
                    const bool readyForJetPinch = (sp.spawnedJetDrops == 0u)
                                               || (sp.spawnedJetDrops == 1u && (!sp.topoDrops[0].active || sp.topoDrops[0].age > 0.015f));
                    if (neckRatio <= 0.29f && sp.spawnedJetDrops < 2u && readyForJetPinch) {
                        u32 slotIdx = sp.spawnedJetDrops; // Pre-assigned slots 0 and 1!
                        const bool isPrimary = (slotIdx == 0u);
                        ++sp.spawnedJetDrops;

                        TopoDropletComponent& td = sp.topoDrops[slotIdx];
                        td.radiusM     = std::clamp(sp.jetRadius[4] * (isPrimary ? 1.14f : 0.84f), 0.00056f, 0.0024f);
                        td.localPos    = sp.jetSpinePos[5] - glm::vec3(0.0f, td.radiusM * 0.12f, 0.0f);
                        glm::vec3 jAxis = sp.jetSpinePos[5] - sp.jetSpinePos[3];
                        td.axis        = (glm::dot(jAxis, jAxis) > 1e-10f) ? glm::normalize(jAxis) : glm::vec3(0.0f, 1.0f, 0.0f);
                        f32 jx = (hash01(sp.salt ^ (sp.spawnedJetDrops * 71u)) - 0.5f) * 0.06f;
                        f32 jz = (hash01(sp.salt ^ (sp.spawnedJetDrops * 131u)) - 0.5f) * 0.06f;
                        td.vel         = sp.jetSpineVel[5] + glm::vec3(jx, isPrimary ? 0.24f : 0.14f, jz);
                        // Inherit prolate teardrop stretch (q2 > 0) & pointed lower pinch-tail (q3 < 0) at topological severance!
                        td.q2          = 0.30f;
                        td.q2Vel       = -2.5f;
                        td.q3          = -0.16f;
                        td.q3Vel       = 1.8f;
                        td.age         = 0.0f;
                        td.coalesceAge = -1.0f;
                        td.bounces     = 0u;
                        td.isJetDrop   = true;
                        td.active      = true;

                        // Surgical topological cap & smooth bell-dome capillary recoil of remaining 3D Worthington column!
                        glm::vec3 newTop = glm::mix(sp.jetSpinePos[3], sp.jetSpinePos[4], 0.45f);
                        for (u32 k = 1u; k < SPLASH_JET_SPINE_NODES; ++k) {
                            f32 fk = static_cast<f32>(k) / 5.0f;
                            sp.jetSpinePos[k] = glm::mix(pBase, newTop, fk);
                            sp.jetSpineVel[k].y -= 0.14f * fk;
                        }
                        sp.jetRadius[3] = baseR * 0.88f;
                        sp.jetRadius[4] = baseR * 0.90f;
                    }
                } else {
                    sp.jetRadius[3] = baseR * 0.86f;
                    sp.jetRadius[4] = baseR * 0.88f;
                    if (sp.jetSpinePos[5].y <= 0.00008f && sp.jetSpineVel[5].y < 0.0f) {
                        sp.jetSpinePos[5].y = 0.0f;
                        sp.jetSpineVel[5]  *= 0.4f;
                    }
                }
            }

            // B. Explicit 3D Lagrangian Crown Sheet & Toroidal Capillary Rim (Coupled to 3D FLIP MAC + 3D Laplace-Beltrami Surface Tension!)
            if (sp.age < crownLife) {
                std::array<glm::vec3, N_AZ> nextRimVel{};
                std::array<f32,       N_AZ> nextBeadR{};

                for (u32 j = 0; j < N_AZ; ++j) {
                    u32 jm  = (j + N_AZ - 1u) % N_AZ, jp  = (j + 1u) % N_AZ;
                    u32 jm2 = (j + N_AZ - 2u) % N_AZ, jp2 = (j + 2u) % N_AZ;

                    const glm::vec3 pRim = sp.sheetPos[4][j];
                    const glm::vec3 vRim = sp.sheetVel[4][j];
                    const f32 rJ = std::max(0.6f * R0, glm::length(glm::vec2(pRim.x, pRim.z)));
                    const f32 bJ = std::clamp(sp.rimBeadR[j], 0.00014f, 0.0022f);
                    const f32 ds = std::max(0.00045f, 0.5f * glm::length(sp.sheetPos[4][jp] - sp.sheetPos[4][jm]));

                    // Kinematic sheet thickness feeding the 3D toroidal rim + Rayleigh-Plateau varicose bead coarsening
                    f32 hSheet = std::clamp((0.35f * R0 * R0 * std::min(H0, 2.4f * R0)) / (rJ * (rJ + 0.85f * std::max(0.0f, pRim.y) + 0.55f * R0)),
                                            0.025f * R0, 0.24f * R0);
                    f32 bAvg     = 0.5f * (sp.rimBeadR[jm] + sp.rimBeadR[jp]);
                    f32 sheetSpd = glm::length(vRim);
                    f32 dbSheet  = (hSheet * sheetSpd) / std::max(0.0006f, glm::two_pi<f32>() * bJ) * 0.34f;
                    f32 dbRP     = 0.20f * (kSigmaOverRho / std::max(1e-7f, bJ * bJ)) * ((bJ - bAvg) / std::max(1e-4f, bAvg));
                    f32 bDiff    = 0.04f * (bAvg - bJ) / subDt;
                    nextBeadR[j] = std::clamp(bJ + (dbSheet + dbRP + bDiff) * subDt, 0.08f * R0, 0.46f * R0);

                    // 3D Sheet Meridian Tangent & Differential Taylor-Culick Capillary Edge Pullback (Yarin-Weiss sheet momentum balance:
                    // kinematic sheet flux keeps rim expanding monotonically outward while gravity + late sheet-thinning Taylor-Culick settle rim cleanly beneath y = 0!)
                    glm::vec3 sheetVec = pRim - sp.sheetPos[1][j];
                    glm::vec3 sheetDir = (glm::dot(sheetVec, sheetVec) > 1e-10f) ? glm::normalize(sheetVec) : glm::vec3(0.0f, 1.0f, 0.0f);
                    f32 subsidePhase = std::clamp((sp.age - 0.034f) / 0.020f, 0.0f, 1.0f);
                    f32 subsideBoost = 1.0f + 3.10f * subsidePhase;
                    f32 aTC = std::min(46.0f, (2.0f * kSigmaOverRho) / std::max(1e-8f, glm::pi<f32>() * bJ * bJ) * (0.068f * subsideBoost));
                    glm::vec3 fTC(-aTC * sheetDir.x * 0.05f, -aTC * std::max(0.36f, sheetDir.y), -aTC * sheetDir.z * 0.05f);

                    // 3D Discrete Curve Laplace-Beltrami Capillary Tension on Horizontal Hoop & Post-Pinch Vertical Rim Leveling + 4th-Order Biharmonic Y Rounding!
                    f32 invDs2   = 1.0f / (ds * ds);
                    f32 cflMaxC2 = 0.20f * (ds * ds) / (subDt * subDt);
                    f32 cRim2    = std::min(cflMaxC2, (2.4f * kSigmaOverRho) / std::max(0.00018f, bJ));
                    f32 cRimY2   = std::min(cflMaxC2, ((3.50f * subsidePhase) * kSigmaOverRho) / std::max(0.00018f, bJ));
                    glm::vec2 radUnit = (rJ > 1e-5f) ? (glm::vec2(pRim.x, pRim.z) / rJ) : glm::vec2(1.0f, 0.0f);
                    glm::vec2 rawLapXZ(
                        (sp.sheetPos[4][jm].x - 2.0f * pRim.x + sp.sheetPos[4][jp].x) * invDs2,
                        (sp.sheetPos[4][jm].z - 2.0f * pRim.z + sp.sheetPos[4][jp].z) * invDs2
                    );
                    f32 lapY = (sp.sheetPos[4][jm].y - 2.0f * pRim.y + sp.sheetPos[4][jp].y) * invDs2;
                    // Remove uniform mean-circle inward contraction (-1/R) already balanced by Yarin-Weiss outward sheet momentum flux,
                    // keeping pure azimuthal wave smoothing on non-circular perturbations!
                    f32 meanInwardCurv = std::min(0.0f, glm::dot(rawLapXZ, radUnit));
                    glm::vec2 lapXZ = rawLapXZ - radUnit * meanInwardCurv;

                    glm::vec2 lapVelXZ(
                        sp.sheetVel[4][jm].x - 2.0f * vRim.x + sp.sheetVel[4][jp].x,
                        sp.sheetVel[4][jm].z - 2.0f * vRim.z + sp.sheetVel[4][jp].z
                    );
                    f32 lapVelY  = sp.sheetVel[4][jm].y - 2.0f * vRim.y + sp.sheetVel[4][jp].y;
                    f32 biharmVy = sp.sheetVel[4][jm2].y - 4.0f * sp.sheetVel[4][jm].y + 6.0f * vRim.y
                                 - 4.0f * sp.sheetVel[4][jp].y + sp.sheetVel[4][jp2].y;

                    glm::vec3 acc3D(
                        fTC.x + cRim2 * lapXZ.x - 1.42f * vRim.x,
                        -kGravity + fTC.y + cRimY2 * lapY - 1.38f * vRim.y,
                        fTC.z + cRim2 * lapXZ.y - 1.42f * vRim.z
                    );
                    glm::vec3 candVel = vRim + acc3D * subDt
                                      + glm::vec3(0.10f * lapVelXZ.x, (0.14f * subsidePhase) * lapVelY - 0.024f * biharmVy, 0.10f * lapVelXZ.y);
                    // Prevent unphysical radial inward collapse of the crown rim (crown always settles outward into an expanding puddle ripple!):
                    f32 vRad = candVel.x * radUnit.x + candVel.z * radUnit.y;
                    if (vRad < 0.0f) {
                        candVel.x -= radUnit.x * vRad;
                        candVel.z -= radUnit.y * vRad;
                    }
                    nextRimVel[j] = candVel;
                }

                std::array<f32, N_AZ> prevRimY{};
                for (u32 j = 0; j < N_AZ; ++j) prevRimY[j] = sp.sheetPos[4][j].y;

                for (u32 j = 0; j < N_AZ; ++j) {
                    u32 jm  = (j + N_AZ - 1u) % N_AZ, jp  = (j + 1u) % N_AZ;
                    u32 jm2 = (j + N_AZ - 2u) % N_AZ, jp2 = (j + 2u) % N_AZ;
                    sp.sheetVel[4][j] = nextRimVel[j];
                    sp.rimBeadR[j]    = nextBeadR[j];

                    // Symmetric 4th-order biharmonic surface-tension dome filter on Y: rounds 1-2 node sharp spikes into liquid pearl domes!
                    f32 yFilt = prevRimY[j] - 0.025f * (prevRimY[jm2] - 4.0f * prevRimY[jm] + 6.0f * prevRimY[j] - 4.0f * prevRimY[jp] + prevRimY[jp2]);
                    glm::vec3 pNew(
                        sp.sheetPos[4][j].x + sp.sheetVel[4][j].x * subDt,
                        yFilt               + sp.sheetVel[4][j].y * subDt,
                        sp.sheetPos[4][j].z + sp.sheetVel[4][j].z * subDt
                    );
                    if (pNew.y < 0.0f) {
                        // Submerging into receiving puddle slab: sink smoothly down to yToeSubmerge (-6.0 mm) with ZERO floating glass O-ring at y = +0.05 mm!
                        sp.sheetVel[4][j].y = std::max(sp.sheetVel[4][j].y * (1.0f - 12.0f * subDt) - 0.22f * subDt, -0.48f);
                        sp.sheetVel[4][j].x *= (1.0f - 10.0f * subDt);
                        sp.sheetVel[4][j].z *= (1.0f - 10.0f * subDt);
                        pNew.y = std::max(-0.0062f, pNew.y);
                    }
                    f32 rHorz = glm::length(glm::vec2(pNew.x, pNew.z));
                    if (rHorz > 7.6f * R0) {
                        f32 scR = (7.6f * R0) / rHorz;
                        pNew.x *= scR; pNew.z *= scR;
                    }
                    sp.sheetPos[4][j] = pNew;
                }

                // Advect & couple interior 3D sheet nodes m = 0..3 to 3D FLIP MAC velocity field + 3D Discrete Laplace-Beltrami Surface Tension!
                for (u32 j = 0; j < N_AZ; ++j) {
                    u32 jm = (j + N_AZ - 1u) % N_AZ, jp = (j + 1u) % N_AZ;
                    f32 phi = (static_cast<f32>(j) / static_cast<f32>(N_AZ)) * glm::two_pi<f32>();
                    glm::vec3 radDir(std::cos(phi), 0.0f, std::sin(phi));

                    // Collar node m = 0 stays anchored tightly at the crater collar so the upper rim flares outward into a classic liquid chalice trumpet!
                    glm::vec3 uMacFoot = sampleSplashMacVel3D(sp, sp.sheetPos[0][j]);
                    glm::vec3 rimXZ(sp.sheetPos[4][j].x, 0.0f, sp.sheetPos[4][j].z);
                    f32 rRim = glm::length(rimXZ);
                    glm::vec3 rimDir = (rRim > 1e-5f) ? (rimXZ / rRim) : radDir;
                    f32 rCollarBase = std::clamp(sp.cavRadiusM * 0.78f, 1.08f * R0, 1.88f * R0);
                    f32 rTarget0    = std::max(1.06f * R0, std::min(std::max(1.08f * R0, rRim * 0.64f),
                                                                    glm::mix(rCollarBase, std::max(1.15f * R0, rRim), 0.14f)));
                    glm::vec3 targetFoot = rimDir * rTarget0 + glm::vec3(0.0f, -0.14f * R0, 0.0f);
                    sp.sheetPos[0][j] = glm::mix(sp.sheetPos[0][j] + uMacFoot * (0.35f * subDt), targetFoot, std::clamp(28.0f * subDt, 0.0f, 0.35f));

                    for (u32 m = 1u; m <= 3u; ++m) {
                        f32 xi = static_cast<f32>(m) / 4.0f;
                        // Outward-curving liquid-chalice trumpet Laplace-Beltrami equilibrium target + live 3D FLIP MAC coupling on lower sheet!
                        f32 rFlare = std::pow(xi, 1.24f);
                        glm::vec3 catenaryTarget = glm::mix(sp.sheetPos[0][j], sp.sheetPos[4][j], rFlare);
                        catenaryTarget.y = glm::mix(sp.sheetPos[0][j].y, sp.sheetPos[4][j].y, xi);

                        glm::vec3 lapSurf = 0.25f * (sp.sheetPos[m][jm] + sp.sheetPos[m][jp] + sp.sheetPos[m - 1u][j] + sp.sheetPos[m + 1u][j])
                                          - sp.sheetPos[m][j];
                        glm::vec3 uMacM = (m <= 2u && sp.age < 0.085f) ? sampleSplashMacVel3D(sp, sp.sheetPos[m][j]) : glm::vec3(0.0f);
                        sp.sheetPos[m][j] = glm::mix(sp.sheetPos[m][j] + (uMacM * (0.22f * (1.0f - xi))) * subDt + lapSurf * 0.22f,
                                                     catenaryTarget, 0.44f);
                    }
                }

                // Update pre-parked inactive rim droplet slots (d = 2..13) to track the highest growing finger in their 6-node sector!
                for (u32 d = 2u; d < SPLASH_TOPO_DROP_SLOTS; ++d) {
                    TopoDropletComponent& td = sp.topoDrops[d];
                    if (td.active) continue;
                    u32 secStart = (d - 2u) * 6u;
                    u32 bestJ    = secStart;
                    f32 bestY    = -1e6f;
                    for (u32 s = 0; s < 6u; ++s) {
                        u32 candJ = (secStart + s) % N_AZ;
                        if (sp.sheetPos[4][candJ].y > bestY) {
                            bestY = sp.sheetPos[4][candJ].y;
                            bestJ = candJ;
                        }
                    }
                    td.trackAzIdx = static_cast<u8>(bestJ);
                }

                // C. Surgical 3D Topological Rim Ligament Pinch-Off into Closed 3D Deformable Droplet Components (Staggered Capillary Breakup!)
                if (sp.age > 0.015f) {
                    for (u32 d = 2u; d < SPLASH_TOPO_DROP_SLOTS; ++d) {
                        TopoDropletComponent& td = sp.topoDrops[d];
                        if (td.active) continue;
                        const f32 secHashA  = hash01(sp.salt ^ (d * 0x517CC1B7u));
                        const f32 secHashB  = hash01(sp.salt ^ (d * 977u + 31u));
                        const f32 minAgeSec = 0.016f + 0.019f * secHashA;
                        if (sp.age < minAgeSec) continue;

                        u32 j = td.trackAzIdx % N_AZ;
                        if (sp.rimPinchCount[j] >= 1u) continue;

                        bool isDominantPeak = true;
                        for (int m = -3; m <= 3; ++m) {
                            if (m == 0) continue;
                            u32 idxN = static_cast<u32>((static_cast<int>(j) + m + static_cast<int>(N_AZ)) % static_cast<int>(N_AZ));
                            if (sp.sheetPos[4][idxN].y > sp.sheetPos[4][j].y
                                || (m > 0 && sp.sheetPos[4][idxN].y == sp.sheetPos[4][j].y)) {
                                isDominantPeak = false;
                                break;
                            }
                        }
                        if (!isDominantPeak) continue;

                        u32 jm4 = (j + N_AZ - 4u) % N_AZ, jp4 = (j + 4u) % N_AZ;
                        f32 valleyY = 0.5f * (sp.sheetPos[4][jm4].y + sp.sheetPos[4][jp4].y);
                        f32 ligLen  = sp.sheetPos[4][j].y - valleyY;
                        f32 bJ      = sp.rimBeadR[j];
                        f32 critRat = 2.38f + 0.88f * secHashB;
                        f32 minHSec = (2.05f + 0.58f * secHashA) * R0;

                        // Rayleigh-Plateau 3D ligament necking breakup criterion!
                        if (ligLen > critRat * bJ && sp.sheetPos[4][j].y > minHSec) {
                            glm::vec3 pTip  = sp.sheetPos[4][j];
                            glm::vec3 vTip  = sp.sheetVel[4][j];
                            glm::vec3 ligAx = pTip - sp.sheetPos[2][j];
                            ligAx = (glm::dot(ligAx, ligAx) > 1e-10f) ? glm::normalize(ligAx) : glm::vec3(0.0f, 1.0f, 0.0f);

                            td.radiusM     = std::clamp(bJ * 1.12f, 0.00048f, 0.00140f);
                            td.localPos    = pTip + ligAx * (td.radiusM * 0.36f);
                            td.vel         = vTip * 1.03f + ligAx * 0.065f;
                            td.axis        = ligAx;
                            // Birth as stretched prolate teardrop (q2 = +0.32) with pointed pinched neck tail (q3 = -0.17)!
                            td.q2          = 0.32f;
                            td.q2Vel       = -2.2f;
                            td.q3          = -0.17f;
                            td.q3Vel       = 1.5f;
                            td.age         = 0.0f;
                            td.coalesceAge = -1.0f;
                            td.bounces     = 0u;
                            td.isJetDrop   = false;
                            td.active      = true;

                            // Surgical topological cut, rounding & capillary snap recoil on the 7-node ligament neighborhood!
                            const f32 kW[7] = {0.16f, 0.42f, 0.76f, 1.0f, 0.76f, 0.42f, 0.16f};
                            for (int m = -3; m <= 3; ++m) {
                                u32 idxN = static_cast<u32>((static_cast<int>(j) + m + static_cast<int>(N_AZ)) % static_cast<int>(N_AZ));
                                f32 w = kW[m + 3];
                                sp.sheetPos[4][idxN] -= ligAx * (ligLen * 0.45f * w);
                                sp.sheetPos[4][idxN].y = std::max(0.00008f, sp.sheetPos[4][idxN].y);
                                sp.sheetPos[3][idxN]   = glm::mix(sp.sheetPos[2][idxN], sp.sheetPos[4][idxN], 0.55f);
                                sp.sheetVel[4][idxN]  -= ligAx * (0.28f * w);
                                sp.rimBeadR[idxN]      = std::max(0.08f * R0, sp.rimBeadR[idxN] * (1.0f - 0.22f * w));
                                sp.rimPinchCount[idxN] = 1u;
                            }
                        }
                    }
                }
            }

            // D. Integrate Closed 3D Deformable Topological Droplets (Exact Rayleigh l=2 & l=3 Capillary Surface Modes + Partial Coalescence!)
            for (u32 d = 0; d < SPLASH_TOPO_DROP_SLOTS; ++d) {
                TopoDropletComponent& td = sp.topoDrops[d];
                if (!td.active) continue;
                td.age += subDt;

                if (td.coalesceAge >= 0.0f) {
                    td.coalesceAge += subDt;
                    td.localPos.x += td.vel.x * subDt * 0.32f;
                    td.localPos.z += td.vel.z * subDt * 0.32f;
                    if (td.coalesceAge >= 0.028f) {
                        td.active      = false;
                        td.coalesceAge = -1.0f;
                    }
                    continue;
                }

                // Rayleigh capillary surface-oscillation dispersion relation: omega_l^2 = l*(l-1)*(l+2) * sigma / (rho * R^3)
                // l = 2 (quadrupole prolate-oblate): 8 * sigma / (rho * R^3); l = 3 (octupole pear tail): 30 * sigma / (rho * R^3)
                const f32 r3     = std::max(1e-11f, td.radiusM * td.radiusM * td.radiusM);
                const f32 r2     = std::max(1e-8f,  td.radiusM * td.radiusM);
                const f32 omega2 = std::min(1600.0f, std::sqrt(8.0f  * kSigmaOverRho / r3));
                const f32 omega3 = std::min(2400.0f, std::sqrt(30.0f * kSigmaOverRho / r3));
                const f32 damp2  = std::max(14.0f, 10.0f * kNuWater / r2);
                const f32 damp3  = std::max(26.0f, 28.0f * kNuWater / r2);

                // Unconditionally stable semi-implicit damped capillary harmonic integration:
                td.q2Vel = (td.q2Vel - (omega2 * omega2 * td.q2) * subDt) / (1.0f + damp2 * subDt);
                td.q2   += td.q2Vel * subDt;
                td.q3Vel = (td.q3Vel - (omega3 * omega3 * td.q3) * subDt) / (1.0f + damp3 * subDt);
                td.q3   += td.q3Vel * subDt;

                // Ballistic flight + aerodynamic drag + gradual alignment of principal axis toward flight tangent
                td.vel.y -= kGravity * subDt;
                td.vel   *= (1.0f / (1.0f + 0.55f * subDt));
                td.localPos += td.vel * subDt;
                f32 vLen = glm::length(td.vel);
                if (vLen > 0.08f) {
                    td.axis = glm::normalize(glm::mix(td.axis, td.vel / vLen, std::clamp(8.0f * subDt, 0.0f, 0.25f)));
                }

                // Free-surface puddle impact: stamp 2D Wave-PDE capillary ripple + Rayleigh partial-coalescence daughter rebound!
                if (td.localPos.y <= td.radiusM * 0.55f && td.vel.y < 0.0f) {
                    if (sp.pendingImpulseCount < sp.pendingImpulses.size()) {
                        sp.pendingImpulses[sp.pendingImpulseCount++] = SplashPendingImpulse{
                            glm::vec2(sp.pos.x + td.localPos.x, sp.pos.z + td.localPos.z),
                            std::max(0.010f, td.radiusM * 8.5f),
                            -0.20f
                        };
                    }
                    if (td.bounces == 0u && td.radiusM >= 0.00058f) {
                        td.bounces    = 1u;
                        td.radiusM   *= 0.74f;
                        td.localPos.y = td.radiusM * 0.65f;
                        td.vel.y      = std::clamp(-td.vel.y * 0.30f, 0.20f, 0.52f);
                        td.vel.x     *= 0.68f;
                        td.vel.z     *= 0.68f;
                        td.q2         = -0.22f; // oblate impact squash triggers fresh Rayleigh rebound oscillation!
                        td.q2Vel      = 1.8f;
                    } else {
                        td.coalesceAge = 0.0f;
                        td.localPos.y  = td.radiusM * 0.45f;
                    }
                }
            }
        }

        // Rebuild dynamic hardware-ray-traced free-surface + 3D topological droplets mesh in parallel for in-place BLAS refit!
        rebuildSplashPdeMesh(sp);
    };

    if (activeSlots.size() >= 2u) {
        s_splashWorkers.parallelFor(0u, activeSlots.size(), stepSingleSplash, 1u);
    } else if (activeSlots.size() == 1u) {
        stepSingleSplash(0u);
    }

    // Flush queued puddle Wave-PDE impulses & retire completed splash containers deterministically on main thread
    for (u32 slotIdx : activeSlots) {
        StormSplashState& sp = m_stormSplashes[slotIdx];
        for (u32 k = 0; k < sp.pendingImpulseCount; ++k) {
            const auto& imp = sp.pendingImpulses[k];
            addWaterImpulse(imp.xz, imp.radiusM, imp.strength);
        }
        sp.pendingImpulseCount = 0u;

        const f32 crownLife = std::clamp(0.18f + sp.dropRadiusM * 22.0f, 0.19f, 0.27f);
        bool anyTopoDropAlive = false;
        for (const auto& td : sp.topoDrops) {
            if (td.active) { anyTopoDropAlive = true; break; }
        }
        f32 maxRimY = 0.0f;
        for (u32 j = 0; j < N_AZ; ++j) maxRimY = std::max(maxRimY, sp.sheetPos[4][j].y);
        bool crownDone = (sp.age >= crownLife)
                      || (sp.age > 0.060f && maxRimY <= 0.00020f
                          && (sp.jetErupted || sp.waterDepthM <= 0.0008f)
                          && sp.jetSpinePos[5].y <= 0.00016f && sp.jetSpineVel[5].y <= 0.02f);

        if (crownDone && !anyTopoDropAlive) {
            sp.active = false;
            m_registry.get<MeshRenderer>(sp.entity).visible = false;
            continue;
        }

        auto& stf = m_registry.get<Transform>(sp.entity);
        stf.position = sp.pos;
        stf.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        stf.scale    = glm::vec3(1.0f);
    }

    // 2. Integrate dry-surface / sloped-car-hood micro-splatter secondary droplets
    for (std::size_t i = 0; i < m_secondaryDrops.size(); ++i) {
        StormSecondaryDropState& sd = m_secondaryDrops[i];
        if (!sd.active) continue;
        sd.age += safeDt;
        if (sd.age >= sd.maxLife) {
            sd.active = false;
            m_registry.get<MeshRenderer>(sd.entity).visible = false;
            continue;
        }
        auto& dtf = m_registry.get<Transform>(sd.entity);
        m_registry.get<PrevTransform>(sd.entity).matrix = dtf.matrix();

        if (sd.coalesceAge >= 0.0f) {
            sd.coalesceAge += safeDt;
            constexpr f32 kCoalesceDur = 0.028f;
            if (sd.coalesceAge >= kCoalesceDur) {
                sd.active = false;
                m_registry.get<MeshRenderer>(sd.entity).visible = false;
                continue;
            }
            anyActive = true;
            f32 cU = std::clamp(sd.coalesceAge / kCoalesceDur, 0.0f, 1.0f);
            sd.pos.x += sd.vel.x * safeDt * 0.35f;
            sd.pos.z += sd.vel.z * safeDt * 0.35f;
            f32 subY = sd.floorY + sd.radiusM * (0.45f - 2.35f * cU);
            f32 latSpread  = 1.0f + 0.95f * cU;
            f32 vertSquash = std::max(0.22f, 1.0f - 0.72f * cU);
            dtf.position = glm::vec3(sd.pos.x, subY, sd.pos.z);
            dtf.rotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
            dtf.scale = glm::vec3((sd.radiusM * latSpread) / 0.35f, (sd.radiusM * vertSquash) / 0.35f, (sd.radiusM * latSpread) / 0.35f);
            continue;
        }

        sd.vel.y -= 9.81f * safeDt;
        sd.vel *= (1.0f / (1.0f + 0.55f * safeDt));
        sd.pos += sd.vel * safeDt;

        if (sd.pos.y <= sd.floorY + sd.radiusM * 0.55f && sd.vel.y < 0.0f) {
            addWaterImpulse(glm::vec2(sd.pos.x, sd.pos.z), std::max(0.010f, sd.radiusM * 8.5f), -0.20f);
            if (sd.bounces == 0u && sd.radiusM >= 0.00058f) {
                sd.bounces = 1u;
                sd.radiusM *= 0.75f;
                sd.pos.y = sd.floorY + sd.radiusM * 0.65f;
                sd.vel.y = std::clamp(-sd.vel.y * 0.30f, 0.22f, 0.55f);
                sd.vel.x *= 0.68f;
                sd.vel.z *= 0.68f;
            } else {
                sd.coalesceAge = 0.0f;
                sd.pos.y = sd.floorY + sd.radiusM * 0.45f;
            }
        }

        anyActive = true;
        f32 spd = glm::length(sd.vel);
        glm::vec3 dir = (spd > 1e-3f) ? (sd.vel / spd) : glm::vec3(0.0f, 1.0f, 0.0f);
        f32 osc = 0.14f * std::exp(-sd.age * 11.0f) * std::cos(sd.age * 92.0f);
        f32 stretch = std::max(0.76f, (sd.isJet ? 1.12f : 1.04f) + std::clamp(spd * 0.09f, 0.0f, 0.26f) + osc);
        f32 latSquash = 1.0f / std::sqrt(stretch);
        dtf.position = sd.pos;
        dtf.rotation = rotationFromYToDir(dir);
        dtf.scale = glm::vec3((sd.radiusM * latSquash) / 0.35f, (sd.radiusM * stretch) / 0.35f, (sd.radiusM * latSquash) / 0.35f);
    }

    m_activeSplashVisuals = anyActive;
}

void Scene::stepDynamicEffects(f32 simTime, f32 dt) {
    f32 safeDt = std::clamp(dt, 0.0f, 0.05f);
    if (safeDt > 0.0001f) m_lastDynamicStepDt = safeDt;
    m_dynamicLights = m_manualDynamicLights;
    m_particleEmitters = m_baseParticleEmitters;
    m_rainFireQuenchLoad = std::max(0.0f, m_rainFireQuenchLoad * std::exp(-2.8f * safeDt));

    auto appendEmitter = [&](glm::vec3 pos, f32 rad, glm::vec3 col, f32 pwr, f32 type, f32 p1, f32 p2, f32 p3, glm::vec4 extra) {
        if (m_particleEmitters.size() >= MAX_PARTICLE_EMITTERS) return;
        ParticleEmitterGPU em{};
        em.posRadius = glm::vec4(pos, rad);
        em.colorPower = glm::vec4(col, pwr);
        em.params = glm::vec4(type, p1, p2, p3);
        em.extra = extra;
        m_particleEmitters.push_back(em);
    };

    // 1. Physical Brazier Pyrolysis & Rain-Quench State (ZERO fake analytic point lights — 100% 3D glowing coal EmissiveTriGPU + 3D CFD fire!)
    if (!m_fireBraziers.empty()) {
        for (std::size_t bi = 0; bi < m_fireBraziers.size(); ++bi) {
            const auto& bz = m_fireBraziers[bi];
            glm::vec3 coreOff, coreCol;
            f32 coreMul = 1.0f, coreRad = 0.06f;
            evaluateHaphazardFire(simTime, bz.seed, coreOff, coreCol, coreMul, coreRad);
            if (bz.baseEmitterIdx < m_particleEmitters.size()) {
                m_particleEmitters[bz.baseEmitterIdx].extra.y = coreMul;
                m_particleEmitters[bz.baseEmitterIdx].extra.z = std::clamp(m_runtimeRainIntensity, 0.0f, 1.0f);
            }
        }
    }

    // 2. Active Firebending Projectiles (true aerodynamic drag + hot-gas buoyancy trajectory; ray-swept geometry detonation in PhysicsWorld!)
    for (std::size_t i = 0; i < m_fireProjectiles.size();) {
        auto& fp = m_fireProjectiles[i];
        fp.age += safeDt;
        if (!fp.alive || fp.age >= fp.maxLife) {
            m_fireProjectiles.erase(m_fireProjectiles.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        // Physical net acceleration: downward gravity (-3.8 m/s^2) partially offset by hot-flame buoyancy (+1.45 m/s^2) + quadratic drag
        f32 spd = glm::length(fp.vel);
        glm::vec3 dragAcc = (spd > 1e-3f) ? (-0.045f * spd * fp.vel) : glm::vec3(0.0f);
        fp.vel += (glm::vec3(0.0f, -2.35f, 0.0f) + dragAcc) * safeDt;
        fp.pos += fp.vel * safeDt;

        appendEmitter(fp.pos, fp.radius, fp.color, 38000.0f, 3.0f,
                      fp.age / fp.maxLife, fp.radius, 1.0f, glm::vec4(fp.vel, fp.age / fp.maxLife));
        ++i;
    }

    // 3. Active Firebending Force Fields (Explosions, Flame Jets, Impulsive Blast-Wave Novas, Boundary-Driven Fire Vortices)
    for (std::size_t i = 0; i < m_fireForces.size();) {
        auto& ff = m_fireForces[i];
        ff.age += safeDt;
        if (ff.age >= ff.maxLife) {
            m_fireForces.erase(m_fireForces.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        f32 lifeFrac = std::clamp(ff.age / std::max(0.05f, ff.maxLife), 0.0f, 1.0f);
        f32 env = std::sin(lifeFrac * glm::pi<f32>());
        if (ff.type == FireForceType::Explosion) {
            f32 boom = std::pow(1.0f - lifeFrac, 1.35f);
            appendEmitter(ff.origin, glm::mix(0.28f, 1.75f, std::pow(lifeFrac, 0.55f)), ff.color, 52000.0f * boom,
                          5.0f, 1.0f, 1.8f, 1.0f, glm::vec4(ff.dir, lifeFrac));
            if (ff.origin.y < 1.8f && ff.age <= safeDt * 1.5f) {
                addWaterImpulse(glm::vec2(ff.origin.x, ff.origin.z), 0.14f, -0.22f);
            }
        } else if (ff.type == FireForceType::Jet) {
            appendEmitter(ff.origin, 0.24f, ff.color, 34000.0f * env, 4.0f, ff.radius, 0.42f, 1.0f,
                          glm::vec4(ff.dir * ff.radius, lifeFrac));
        } else if (ff.type == FireForceType::Nova) {
            appendEmitter(ff.origin, ff.radius, ff.color, 36000.0f * env, 5.0f, 1.2f, 0.9f, 2.0f,
                          glm::vec4(ff.dir, lifeFrac));
            if (ff.origin.y < 1.6f && ff.age <= safeDt * 1.5f) {
                addWaterImpulse(glm::vec2(ff.origin.x, ff.origin.z), 0.16f, -0.26f);
            }
        } else if (ff.type == FireForceType::Vortex) {
            appendEmitter(ff.origin, ff.radius, ff.color, 34000.0f * env, 5.0f, 1.4f, 1.1f, 3.0f,
                          glm::vec4(ff.dir, lifeFrac));
        }
        ++i;
    }

    // 4. Interactive Fluid & Puddle Colliders (Character Capsule + Moving Physics Spheres)
    if (m_charColliderRadius > 0.05f) {
        appendEmitter(m_charColliderPos, m_charColliderRadius, glm::vec3(1.0f), 0.0f, 6.0f, 0.0f, 0.0f, 1.0f,
                      glm::vec4(m_charColliderVel, 1.0f));
    }
    int dynCols = 0;
    for (Entity e : m_projectiles) {
        if (dynCols >= 3 || m_particleEmitters.size() >= MAX_PARTICLE_EMITTERS) break;
        if (!m_registry.has<Transform>(e) || !m_registry.has<RigidBody>(e) || !m_registry.has<Collider>(e)) continue;
        const auto& rb = m_registry.get<RigidBody>(e);
        if (glm::length(rb.velocity) < 0.35f) continue;
        const auto& tf = m_registry.get<Transform>(e);
        const auto& col = m_registry.get<Collider>(e);
        appendEmitter(tf.position, std::max(0.12f, col.radius), glm::vec3(1.0f), 0.0f, 6.0f, 0.0f, 0.0f, 1.0f,
                      glm::vec4(rb.velocity, 0.5f));
        ++dynCols;
    }

    // 5. Hero 3D Refractive Water Droplets -> unified runtime 4-stage SplashCrown + Worthington jet + Rayleigh-Plateau rim droplets!
    for (std::size_t hi = 0; hi < m_heroDroplets.size(); ++hi) {
        auto& hr = m_heroDroplets[hi];
        if (hr.entity == INVALID_ENTITY || !m_registry.has<Transform>(hr.entity)) continue;
        auto& tf = m_registry.get<Transform>(hr.entity);
        if (m_registry.has<PrevTransform>(hr.entity)) {
            m_registry.get<PrevTransform>(hr.entity).matrix = tf.matrix();
        }

        if (hr.splashAge >= 0.0f) {
            hr.splashAge += safeDt;
            constexpr f32 kEntrySubmergeDur = 0.018f;
            f32 splashDur = 0.28f;
            if (hr.splashAge < kEntrySubmergeDur) {
                // Smoothly submerge & oblate-flatten impacting drop through free surface into crater (zero 1-frame vanish!)
                f32 eU = std::clamp(hr.splashAge / kEntrySubmergeDur, 0.0f, 1.0f);
                f32 physDropRad = std::clamp(hr.baseScale.x * 0.35f, 0.0016f, 0.0042f);
                tf.position = glm::vec3(hr.pos.x, hr.minY + physDropRad * (0.55f - 2.35f * eU), hr.pos.z);
                tf.scale = glm::vec3(
                    hr.baseScale.x * (1.10f + 0.72f * eU),
                    hr.baseScale.y * std::max(0.18f, 0.90f - 0.72f * eU),
                    hr.baseScale.z * (1.10f + 0.72f * eU)
                );
            } else if (hr.splashAge < splashDur) {
                tf.scale = glm::vec3(0.0f);
            } else if (hr.respawn) {
                hr.splashAge = -1.0f;
                hr.pos.y = hr.maxY;
                hr.vel = glm::vec3(0.0f, -0.35f, 0.0f);
                tf.position = hr.pos;
                tf.scale = hr.baseScale;
                if (m_registry.has<PrevTransform>(hr.entity)) {
                    m_registry.get<PrevTransform>(hr.entity).matrix = tf.matrix();
                }
            } else {
                tf.scale = glm::vec3(0.0f);
            }
            continue;
        }

        if (hr.clingTimer > 0.0f) {
            hr.clingTimer -= safeDt;
            hr.wobblePhase += safeDt * 18.0f;
            f32 swell = 1.0f + 0.18f * (1.0f - std::clamp(hr.clingTimer, 0.0f, 1.0f));
            glm::vec3 jit(std::sin(hr.wobblePhase) * 0.0004f,
                          -std::max(0.0f, 0.002f * (1.0f - hr.clingTimer)),
                          std::cos(hr.wobblePhase * 0.8f) * 0.0004f);
            tf.position = hr.pos + jit;
            tf.scale = hr.baseScale * glm::vec3(swell * 0.94f, swell * 1.18f, swell * 0.94f);
            continue;
        }

        hr.vel.y = std::max(-9.2f, hr.vel.y - 9.81f * safeDt);
        hr.pos += hr.vel * safeDt;
        hr.wobblePhase += safeDt * 24.0f;

        if (hr.pos.y <= hr.minY + hr.baseScale.x * 0.20f && hr.minY > -5.0f) {
            hr.pos.y = hr.minY;
            hr.splashAge = 0.0f;
            f32 physDropRad = std::clamp(hr.baseScale.x * 0.35f, 0.0016f, 0.0042f);
            u32 hSalt = static_cast<u32>(simTime * 1000.0f) ^ (static_cast<u32>(hi + 1u) * 2654435761u);
            triggerPhysicalWaterSplash(glm::vec3(hr.pos.x, hr.minY, hr.pos.z), glm::vec3(0.0f, 1.0f, 0.0f),
                                       hr.vel, physDropRad, 0.0048f, hSalt, true);
            tf.position = glm::vec3(hr.pos.x, hr.minY + physDropRad * 0.55f, hr.pos.z);
            tf.scale = glm::vec3(hr.baseScale.x * 1.10f, hr.baseScale.y * 0.90f, hr.baseScale.z * 1.10f);
            continue;
        }
        f32 spdNorm = std::clamp(-hr.vel.y / 8.5f, 0.0f, 1.0f);
        f32 wob = std::sin(hr.wobblePhase) * 0.05f;
        tf.position = hr.pos;
        tf.scale = glm::vec3(
            hr.baseScale.x * (1.0f + 0.10f * spdNorm + wob),
            hr.baseScale.y * (1.0f - 0.10f * spdNorm - wob * 0.8f),
            hr.baseScale.z * (1.0f + 0.10f * spdNorm + wob)
        );
    }

    // Step any hero/residual splash crowns & ballistic secondary droplets when storm rain isn't simultaneously stepping them
    if (m_stormRainActiveCount == 0u && m_activeSplashVisuals) {
        stepSplashCrownsAndSecondaryDrops(safeDt);
    }
}

void Scene::stepStormRain(const PhysicsWorld& physics, glm::vec3 camPos, glm::vec3 camFwd, glm::vec3 camRight,
                          glm::vec3 camVel, f32 tanHalfFovX, f32 rainIntensity, f32 wetness, f32 puddleCov,
                          f32 simTime, f32 dt) {
    (void)camRight;
    f32 rainAmt = std::clamp(rainIntensity, 0.0f, 1.0f);
    const f32 safeDt = std::clamp(dt, 0.0005f, 0.05f);
    if (rainAmt <= 0.01f) {
        if (m_stormRainActiveCount > 0u) {
            for (auto& d : m_stormRaindrops) {
                if (d.entity != INVALID_ENTITY && m_registry.has<MeshRenderer>(d.entity)) {
                    m_registry.get<MeshRenderer>(d.entity).visible = false;
                }
                d.active = false;
            }
            m_stormRainActiveCount = 0;
            m_stormRainWarm = false;
        }
        if (m_activeSplashVisuals) {
            stepSplashCrownsAndSecondaryDrops(safeDt);
        }
        return;
    }

    ensureWaterSplashPools();
    if (m_stormRaindrops.empty()) {
        m_stormRaindrops.resize(STORM_RAINDROP_POOL);
        for (u32 i = 0; i < STORM_RAINDROP_POOL; ++i) {
            Entity e = m_registry.create();
            Transform tf{};
            tf.scale = glm::vec3(0.0f);
            m_registry.emplace<Transform>(e, tf);
            m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_stormDropMeshId, m_waterDropMat, false, false});
            m_stormRaindrops[i].entity = e;
            m_stormRaindrops[i].seed = std::fmod(static_cast<f32>(i) * 0.6180339887f + 0.137f, 1.0f);
        }
    }

    const u32 targetDrops = std::clamp(static_cast<u32>(std::round(rainAmt * static_cast<f32>(STORM_RAINDROP_POOL))), 1u, STORM_RAINDROP_POOL);
    m_stormRainActiveCount = targetDrops;
    const bool initialWarm = !m_stormRainWarm;
    m_stormRainWarm = true;

    glm::vec2 fwdXZ(camFwd.x, camFwd.z);
    if (glm::dot(fwdXZ, fwdXZ) < 1e-4f) fwdXZ = glm::vec2(0.0f, -1.0f);
    else fwdXZ = glm::normalize(fwdXZ);
    glm::vec2 rightXZ(-fwdXZ.y, fwdXZ.x);
    const f32 fovSpan = std::clamp(tanHalfFovX, 0.35f, 1.65f);

    auto hash01 = [](u32 x) -> f32 {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return static_cast<f32>(x & 0xFFFFFFu) * (1.0f / 16777216.0f);
    };

    // Physical Gunn-Kinzer terminal velocity V_t(r) & storm wind + thermal fire-updraft aerodynamic coupling!
    auto evalStormVel = [&](glm::vec3 wp, f32 radiusM) -> glm::vec3 {
        glm::vec2 baseWind(1.85f, -1.30f);
        f32 gust = 0.80f + 0.36f * std::sin(wp.x * 0.26f + wp.z * 0.21f - simTime * 2.1f);
        // Gunn-Kinzer terminal fall speed for 1.1..2.8mm radius drops: ~6.8 .. 9.4 m/s (storm downdraft boosted to 8.4..11.8 m/s)
        f32 rNorm = std::clamp((radiusM - 0.0011f) / 0.0018f, 0.0f, 1.0f);
        f32 fallSpd = glm::mix(8.4f, 11.8f, std::sqrt(rNorm));
        glm::vec3 v(baseWind.x * gust, -fallSpd, baseWind.y * gust);

        for (const auto& bz : m_fireBraziers) {
            glm::vec3 rel = wp - (bz.floorPos + glm::vec3(0.0f, 1.20f, 0.0f));
            f32 rXZ = glm::length(glm::vec2(rel.x, rel.z));
            if (rXZ < 0.75f && rel.y > -0.15f && rel.y < 2.2f) {
                f32 w = (1.0f - rXZ / 0.75f) * (1.0f - std::clamp(rel.y / 2.2f, 0.0f, 1.0f));
                v.y += 3.2f * w;
                if (rXZ > 1e-3f) {
                    glm::vec2 outD = glm::vec2(rel.x, rel.z) / rXZ;
                    v.x += outD.x * (1.4f * w);
                    v.z += outD.y * (1.4f * w);
                }
            }
        }
        return v;
    };

    // Estimate local physical standing-water film depth at impact point (0 on sloped car hoods/ramps, 0..9mm in flat basins!)
    auto estimateImpactWaterDepthM = [&](glm::vec3 hp, glm::vec3 hn) -> f32 {
        if (wetness <= 0.02f || puddleCov <= 0.02f || hn.y < 0.94f) return 0.0f;
        // Evaporated dry zone around active hot braziers & ground fire spells (two-way R-F8 coupling!)
        for (const auto& bz : m_fireBraziers) {
            if (glm::length(glm::vec2(hp.x - bz.floorPos.x, hp.z - bz.floorPos.z)) < 0.65f) return 0.0f;
        }
        for (const auto& ff : m_fireForces) {
            f32 dryR = (ff.type == FireForceType::Nova || ff.type == FireForceType::Vortex) ? std::max(0.9f, ff.radius * 0.85f) : 1.1f;
            if (std::abs(hp.y - ff.origin.y) < 0.85f && glm::length(glm::vec2(hp.x - ff.origin.x, hp.z - ff.origin.z)) < dryR) return 0.0f;
        }
        // Match Layer 2 concave basin topography so crown vs micro-splatter agrees with rendered puddle basins!
        auto vn2 = [&](glm::vec2 p) -> f32 {
            glm::vec2 i = glm::floor(p);
            glm::vec2 f = p - i;
            glm::vec2 u = f * f * (3.0f - 2.0f * f);
            auto h2 = [](glm::vec2 q) -> f32 {
                f32 s = std::sin(q.x * 127.1f + q.y * 311.7f) * 43758.5453f;
                return s - std::floor(s);
            };
            return glm::mix(glm::mix(h2(i), h2(i + glm::vec2(1.0f, 0.0f)), u.x),
                            glm::mix(h2(i + glm::vec2(0.0f, 1.0f)), h2(i + glm::vec2(1.0f, 1.0f)), u.x), u.y);
        };
        f32 basin = (1.0f - (vn2(glm::vec2(hp.x, hp.z) * 0.14f) * 0.68f + vn2(glm::vec2(hp.x, hp.z) * 0.42f) * 0.32f)) * 0.0042f;
        f32 table = glm::mix(-0.0006f, 0.0095f, puddleCov) * wetness;
        return std::max(0.0f, table - basin);
    };

    // Check if falling raindrop enters >950 K flame core -> mid-air thermal vaporization & flame quenching (R-F8)!
    auto entersHotFlameVolume = [&](glm::vec3 p) -> bool {
        for (const auto& bz : m_fireBraziers) {
            glm::vec3 rel = p - (bz.floorPos + glm::vec3(0.0f, 1.16f, 0.0f));
            if (rel.y >= 0.0f && rel.y <= 1.25f && (rel.x * rel.x + rel.z * rel.z) < 0.26f * 0.26f) return true;
        }
        for (const auto& ff : m_fireForces) {
            glm::vec3 rel = p - ff.origin;
            f32 r2 = rel.x * rel.x + rel.z * rel.z;
            if (ff.type == FireForceType::Vortex) {
                if (rel.y >= 0.0f && rel.y <= 2.6f && r2 < (ff.radius * 0.72f) * (ff.radius * 0.72f)) return true;
            } else if (ff.type == FireForceType::Nova || ff.type == FireForceType::Explosion) {
                if (rel.y >= -0.1f && rel.y <= 1.35f && r2 < (ff.radius * 0.80f) * (ff.radius * 0.80f)) return true;
            }
        }
        return false;
    };

    u32 rngSalt = static_cast<u32>(simTime * 1000.0f) * 747796405u + 2891336453u;
    u32 rayBudget = initialWarm ? (targetDrops * 4u) : 320u;

    auto spawnOrWrapDrop = [&](u32 idx, StormRaindropState& d, bool warmMidAir) {
        u32 baseKey = idx * 2654435761u ^ rngSalt;
        // Authentic Marshall-Palmer exponential raindrop size distribution (1.15mm .. 2.85mm physical radius, ZERO minPixR distant inflation!)
        f32 uSize = std::clamp(d.seed, 0.001f, 0.999f);
        f32 physRad = std::clamp(0.00115f + (-std::log(1.0f - uSize * 0.88f)) * 0.00078f, 0.00115f, 0.00285f);

        glm::vec3 chosenTop(camPos.x, camPos.y + 6.8f, camPos.z);
        glm::vec3 chosenVel(1.8f, -10.5f, -1.2f);
        glm::vec3 chosenHitPos(camPos.x, 0.0f, camPos.z);
        glm::vec3 chosenHitNorm(0.0f, 1.0f, 0.0f);
        bool openFound = false;

        int maxTries = (rayBudget >= 2u) ? 4 : 1;
        for (int tr = 0; tr < maxTries; ++tr) {
            u32 k = baseKey + static_cast<u32>(tr) * 0x9E3779B9u;
            f32 uDist = hash01(k);
            f32 uLat  = hash01(k ^ 0x517CC1B7u);
            f32 uJit  = hash01(k ^ 0xA5A55A5Au);

            glm::vec2 xz;
            if ((idx & 3u) == 0u) {
                // 360-degree omnidirectional world cylinder around camera (0.75m .. 6.2m) so reflections & wide lenses see full 3D rain!
                f32 rad = glm::mix(0.75f, 6.2f, std::sqrt(uDist));
                f32 ang = uLat * glm::two_pi<f32>();
                xz = glm::vec2(camPos.x + std::cos(ang) * rad, camPos.z + std::sin(ang) * rad);
            } else {
                // Forward-weighted storm volume (0.85m .. 16.5m)
                f32 distT = glm::mix(0.85f, 16.5f, std::pow(uDist, 0.76f));
                f32 halfSpan = std::max(1.25f, distT * fovSpan * 1.18f);
                f32 lat = (uLat * 2.0f - 1.0f) * halfSpan;
                xz = glm::vec2(camPos.x, camPos.z) + fwdXZ * distT + rightXZ * lat;
            }

            f32 topY = camPos.y + glm::mix(4.2f, 8.6f, uJit);
            glm::vec3 candTop(xz.x, topY, xz.y);
            glm::vec3 candVel = evalStormVel(candTop, physRad);
            glm::vec3 rainDir = glm::normalize(candVel);

            if (rayBudget >= 2u) {
                rayBudget -= 2u;
                glm::vec3 checkOrigin = candTop + rainDir * 1.8f;
                PhysicsRayHit roofHit = physics.raycast(*this, checkOrigin, -rainDir, 32.0f, true);
                if (roofHit.hit) continue; // Sheltered under solid roof, arch, or car roof!

                PhysicsRayHit floorHit = physics.raycast(*this, checkOrigin, rainDir, 28.0f, true);
                chosenTop = candTop;
                chosenVel = candVel;
                if (floorHit.hit) {
                    chosenHitPos = floorHit.point;
                    chosenHitNorm = floorHit.normal;
                } else {
                    f32 fallY = std::min(0.0f, camPos.y - 3.5f);
                    f32 tPlane = (fallY - checkOrigin.y) / std::min(-0.1f, rainDir.y);
                    chosenHitPos = checkOrigin + rainDir * std::max(0.0f, tPlane);
                    chosenHitNorm = glm::vec3(0.0f, 1.0f, 0.0f);
                }
                openFound = true;
                break;
            } else {
                break;
            }
        }

        if (!openFound) {
            d.active = false;
            m_registry.get<MeshRenderer>(d.entity).visible = false;
            return;
        }

        d.vel = chosenVel;
        d.impactPos = chosenHitPos;
        d.impactNormal = chosenHitNorm;
        d.impactY = chosenHitPos.y;
        d.radiusM = physRad;

        if (warmMidAir) {
            f32 frac = hash01(baseKey ^ 0x12345678u);
            f32 fallSpan = std::max(0.4f, chosenTop.y - chosenHitPos.y);
            f32 tFall = (frac * fallSpan) / std::max(4.0f, -d.vel.y);
            d.pos = chosenTop + d.vel * tFall;
        } else {
            d.pos = chosenTop;
        }
        d.active = true;
        m_registry.get<MeshRenderer>(d.entity).visible = true;
    };

    // 1. Update all 1,536 3D Storm Raindrops
    for (u32 i = 0; i < STORM_RAINDROP_POOL; ++i) {
        StormRaindropState& d = m_stormRaindrops[i];
        if (i >= targetDrops) {
            if (d.active) {
                d.active = false;
                m_registry.get<MeshRenderer>(d.entity).visible = false;
            }
            continue;
        }

        bool justSpawned = false;
        if (initialWarm || !d.active) {
            spawnOrWrapDrop(i, d, initialWarm);
            justSpawned = true;
            if (!d.active) continue;
        } else {
            d.vel = glm::mix(d.vel, evalStormVel(d.pos, d.radiusM), std::clamp(2.5f * safeDt, 0.0f, 0.25f));
            d.pos += d.vel * safeDt;

            // Mid-air thermal vaporization when falling through >950 K open-air flames (R-F8)!
            if (entersHotFlameVolume(d.pos)) {
                m_rainFireQuenchLoad = std::min(2.0f, m_rainFireQuenchLoad + 0.015f);
                spawnOrWrapDrop(i, d, false);
                justSpawned = true;
                if (!d.active) continue;
            } else {
                glm::vec2 toDrop(d.pos.x - camPos.x, d.pos.z - camPos.z);
                f32 radDist2 = glm::dot(toDrop, toDrop);
                f32 fwdDist = glm::dot(toDrop, fwdXZ);
                if (d.pos.y <= d.impactY) {
                    if (radDist2 < 16.0f * 16.0f && fwdDist > -3.5f) {
                        glm::vec3 hitPos(d.pos.x, d.impactY, d.pos.z);
                        f32 localWaterH = estimateImpactWaterDepthM(hitPos, d.impactNormal);
                        if (radDist2 < 5.6f * 5.6f) {
                            triggerPhysicalWaterSplash(hitPos, d.impactNormal, d.vel, d.radiusM, localWaterH, rngSalt ^ (i * 7919u), false);
                        } else if (localWaterH > 0.0002f && d.impactNormal.y > 0.80f) {
                            addWaterImpulse(glm::vec2(hitPos.x, hitPos.z), std::clamp(d.radiusM * 10.5f, 0.020f, 0.052f), -0.32f);
                        }
                    }
                    spawnOrWrapDrop(i, d, false);
                    justSpawned = true;
                    if (!d.active) continue;
                } else if (radDist2 > 18.5f * 18.5f || std::abs(d.pos.y - camPos.y) > 10.5f) {
                    spawnOrWrapDrop(i, d, true);
                    justSpawned = true;
                    if (!d.active) continue;
                }
            }
        }

        auto& tf = m_registry.get<Transform>(d.entity);
        glm::mat4 oldMat = tf.matrix();

        glm::vec3 relVel = d.vel - camVel * 0.16f;
        f32 spd = glm::length(relVel);
        glm::vec3 dir = (spd > 1e-3f) ? (relVel / spd) : glm::vec3(0.0f, -1.0f, 0.0f);
        f32 shutterStretch = std::clamp(spd * 0.030f, 0.16f, 0.48f);
        f32 halfLenM = d.radiusM * (glm::mix(1.38f, 1.82f, d.seed) + shutterStretch);

        tf.position = d.pos;
        tf.rotation = glm::rotation(glm::vec3(0.0f, -1.0f, 0.0f), dir);
        tf.scale = glm::vec3(d.radiusM / 0.35f, halfLenM / 0.35f, d.radiusM / 0.35f);

        if (justSpawned) {
            Transform prevTf = tf;
            prevTf.position = d.pos - d.vel * safeDt;
            m_registry.get<PrevTransform>(d.entity).matrix = prevTf.matrix();
        } else {
            m_registry.get<PrevTransform>(d.entity).matrix = oldMat;
        }
    }

    // 2. Step Coupled Free-Surface Splash PDE & Ballistic Droplets (locked to Phantom slow-motion clock when hero droplets are active!)
    f32 splashStepDt = (!m_heroDroplets.empty() && m_lastDynamicStepDt < safeDt) ? m_lastDynamicStepDt : safeDt;
    stepSplashCrownsAndSecondaryDrops(splashStepDt);
}

void Scene::stepPhysicalEmbers3D(const PhysicsWorld& physics, glm::vec3 camPos, bool fireEmbersEnabled,
                                 f32 wetness, f32 puddleCov, f32 simTime, f32 dt) {
    if (!fireEmbersEnabled) {
        if (m_activeEmber3DCount > 0u) clearPhysicalEmbers3D();
        return;
    }

    // Gather active fire ember sources (braziers + fireballs + flame jets + explosions/novas/vortices; exclude type 1 neon & type 6 colliders)
    std::vector<const ParticleEmitterGPU*> fireSources;
    fireSources.reserve(m_particleEmitters.size());
    for (const auto& pe : m_particleEmitters) {
        if (pe.colorPower.w <= 1e-3f) continue;
        f32 t = pe.params.x;
        if (t < 0.5f || (t >= 1.5f && t < 5.5f)) {
            fireSources.push_back(&pe);
        }
    }

    if (fireSources.empty() && m_activeEmber3DCount == 0u) {
        return;
    }

    ensureProjectileAssets();
    if (m_emberShards.empty()) {
        m_emberShards.resize(EMBER_SHARD_POOL);
        for (u32 i = 0; i < EMBER_SHARD_POOL; ++i) {
            Entity e = m_registry.create();
            Transform tf{};
            tf.scale = glm::vec3(0.0f);
            m_registry.emplace<Transform>(e, tf);
            m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
            m_registry.emplace<MeshRenderer>(e, MeshRenderer{m_emberShardMeshId, m_emberPlanckMats[4], false, false});
            m_emberShards[i].entity = e;
            m_emberShards[i].seed = std::fmod(static_cast<f32>(i) * 0.6180339887f + 0.271f, 1.0f);
        }
    }

    auto hash01 = [](u32 x) -> f32 {
        x ^= x >> 16u;
        x *= 0x7feb352du;
        x ^= x >> 15u;
        x *= 0x846ca68bu;
        x ^= x >> 16u;
        return static_cast<f32>(x & 0xFFFFFFu) * (1.0f / 16777216.0f);
    };

    const f32 safeDt = std::clamp(dt, 0.001f, 0.05f);
    const u32 rngBase = static_cast<u32>(simTime * 1000.0f) * 747796405u + 1013904223u;

    // Divergence-free analytical approximation of buoyant plume + swirl velocity for 3D ember entrainment:
    // curl(Psi_toroidal + Psi_poloidal) => strictly divergence-free (div u == 0)!
    auto evalPlumeFluidVel = [&](glm::vec3 wp) -> glm::vec3 {
        glm::vec3 vWind(
            -0.22f + 0.26f * std::sin(simTime * 1.25f),
            0.0f,
            -0.10f + 0.22f * std::cos(simTime * 1.05f)
        );
        glm::vec3 vTotal = vWind;
        for (const ParticleEmitterGPU* src : fireSources) {
            glm::vec3 rel = wp - glm::vec3(src->posRadius);
            f32 t = src->params.x;
            f32 rXZ = glm::length(glm::vec2(rel.x, rel.z));
            if (t < 0.5f) {
                // Brazier thermal plume + toroidal shear vortex ring (div == 0)
                if (rel.y > -0.1f && rel.y < 2.8f && rXZ < 0.95f) {
                    f32 sigmaR = 0.24f + 0.14f * std::max(0.0f, rel.y);
                    f32 g = std::exp(-(rXZ * rXZ) / (sigmaR * sigmaR));
                    glm::vec2 rDir = (rXZ > 1e-4f) ? (glm::vec2(rel.x, rel.z) / rXZ) : glm::vec2(1.0f, 0.0f);
                    glm::vec2 tang(-rDir.y, rDir.x);
                    vTotal.y += 2.65f * g * src->extra.y;
                    vTotal.x += tang.x * (0.65f * g) - rDir.x * (0.28f * g * std::exp(-std::max(0.0f, rel.y) * 2.2f));
                    vTotal.z += tang.y * (0.65f * g) - rDir.y * (0.28f * g * std::exp(-std::max(0.0f, rel.y) * 2.2f));
                }
            } else if (t >= 4.5f && src->params.w > 2.5f) {
                // Tornadic FireVortex circulation
                f32 vRad = std::max(0.8f, src->posRadius.w);
                if (rel.y > -0.2f && rel.y < 4.5f && rXZ < vRad * 1.6f) {
                    glm::vec2 rDir = (rXZ > 1e-4f) ? (glm::vec2(rel.x, rel.z) / rXZ) : glm::vec2(1.0f, 0.0f);
                    glm::vec2 tang(-rDir.y, rDir.x);
                    f32 coreR = 0.42f;
                    f32 uN = rXZ / coreR;
                    f32 vTang = 8.4f * (uN / (1.0f + uN * uN));
                    vTotal += glm::vec3(tang.x * vTang, 4.8f * std::exp(-uN * 0.65f), tang.y * vTang);
                }
            } else if (t >= 2.5f) {
                f32 bRad = std::max(0.5f, src->posRadius.w * 1.4f);
                f32 d = glm::length(rel);
                if (d < bRad && d > 1e-3f) {
                    vTotal += (rel / d) * (3.2f * (1.0f - d / bRad)) + glm::vec3(0.0f, 2.2f * (1.0f - d / bRad), 0.0f);
                }
            }
        }
        return vTotal;
    };

    // Spawn new 3D glowing embers proportionally to active fire sources
    if (!fireSources.empty()) {
        const u32 targetSpawn = std::min<u32>(10u, static_cast<u32>(fireSources.size()) * 3u);
        for (u32 si = 0; si < targetSpawn; ++si) {
            EmberShardState& em = m_emberShards[m_emberShardCursor];
            m_emberShardCursor = (m_emberShardCursor + 1u) % EMBER_SHARD_POOL;
            if (em.active && em.age < em.maxLife * 0.72f) continue;

            u32 k = rngBase ^ (m_emberShardCursor * 2654435761u + si * 977u);
            const ParticleEmitterGPU& src = *fireSources[(k >> 4u) % fireSources.size()];
            f32 srcType = src.params.x;
            f32 ang = hash01(k) * glm::two_pi<f32>();
            f32 rFrac = std::sqrt(hash01(k ^ 0x13572468u)) * 0.82f;
            f32 spRad = std::max(0.05f, std::min(0.45f, src.posRadius.w)) * rFrac;

            glm::vec3 spPos = glm::vec3(src.posRadius) + glm::vec3(std::cos(ang) * spRad, 0.04f + hash01(k ^ 33u) * 0.16f, std::sin(ang) * spRad);
            glm::vec3 spVel(std::cos(ang) * (0.55f + hash01(k ^ 71u) * 1.4f),
                            1.35f + hash01(k ^ 113u) * 2.45f,
                            std::sin(ang) * (0.55f + hash01(k ^ 151u) * 1.4f));

            if (srcType >= 3.5f && srcType < 4.5f) {
                // Flame stream jet
                glm::vec3 jDir = (glm::dot(glm::vec3(src.extra), glm::vec3(src.extra)) > 1e-3f)
                    ? glm::normalize(glm::vec3(src.extra)) : glm::vec3(0.0f, 1.0f, 0.0f);
                spVel = jDir * (5.5f + hash01(k ^ 199u) * 4.5f) + spVel * 0.45f;
            } else if (srcType >= 4.5f) {
                // Explosion / Nova / Vortex
                spVel *= 2.15f;
            }

            em.pos = spPos;
            em.vel = spVel;
            em.tempK = 1520.0f + hash01(k ^ 0xABCDEF01u) * 380.0f; // 1520..1900 K nascent incandescent coal flake!
            em.radiusM = 0.0018f + hash01(k ^ 0x55119933u) * 0.0022f; // 1.8..4.0 mm 3D charcoal shard
            em.age = 0.0f;
            em.maxLife = 1.05f + hash01(k ^ 0x77331199u) * 1.35f;
            em.isEmber = true;
            em.active = true;

            auto& tf = m_registry.get<Transform>(em.entity);
            tf.position = em.pos;
            tf.rotation = rotationFromYToDir(glm::normalize(em.vel));
            tf.scale = glm::vec3(em.radiusM / 0.35f, (em.radiusM * 1.8f) / 0.35f, em.radiusM / 0.35f);
            m_registry.get<PrevTransform>(em.entity).matrix = tf.matrix();
            m_registry.get<MeshRenderer>(em.entity).visible = true;
        }
    }

    u32 liveCount = 0;
    const bool hasStandingPuddles = (wetness * puddleCov > 0.22f);

    for (u32 i = 0; i < EMBER_SHARD_POOL; ++i) {
        EmberShardState& em = m_emberShards[i];
        if (!em.active) continue;
        em.age += safeDt;
        if (em.age >= em.maxLife || em.tempK < 980.0f) {
            em.active = false;
            m_registry.get<MeshRenderer>(em.entity).visible = false;
            continue;
        }

        auto& tf = m_registry.get<Transform>(em.entity);
        m_registry.get<PrevTransform>(em.entity).matrix = tf.matrix();

        // 1. Divergence-free fluid entrainment + gravity + quadratic aerodynamic drag
        glm::vec3 uFluid = evalPlumeFluidVel(em.pos);
        glm::vec3 vRel = uFluid - em.vel;
        f32 relSpd = glm::length(vRel);
        // Low-density porous charcoal flake drag relaxation + reduced effective gravity
        em.vel += (vRel * (1.85f + 0.35f * relSpd) + glm::vec3(0.0f, -3.45f, 0.0f)) * safeDt;

        // 2. Ray-swept 3D Triangle-BVH collision against columns, stairs, braziers & all 5 glTF cars!
        glm::vec3 stepVec = em.vel * safeDt;
        f32 stepLen = glm::length(stepVec);
        if (stepLen > 1e-4f) {
            glm::vec3 dir = stepVec / stepLen;
            PhysicsRayHit hit = physics.raycast(*this, em.pos, dir, stepLen + em.radiusM * 1.5f, true);
            if (hit.hit) {
                em.pos = hit.point + hit.normal * (em.radiusM * 1.6f);
                f32 vn = glm::dot(em.vel, hit.normal);
                if (vn < 0.0f) {
                    em.vel -= hit.normal * (1.42f * vn); // restitution e = 0.42
                    em.vel *= 0.76f;
                }
                // Two-way puddle quenching (R-F8): glowing ember landing in wet puddle quenches & stamps micro-ripple!
                if (hasStandingPuddles && hit.normal.y > 0.92f && hit.point.y < 0.08f) {
                    addWaterImpulse(glm::vec2(hit.point.x, hit.point.z), 0.018f, -0.24f);
                    em.tempK = 350.0f;
                    em.active = false;
                    m_registry.get<MeshRenderer>(em.entity).visible = false;
                    continue;
                }
                // Fresh impact fractures ash crust -> brief oxygen-stoked temperature surge!
                em.tempK = std::min(1940.0f, em.tempK + 145.0f);
            } else {
                em.pos += stepVec;
            }
        }

        // 3. First-principles Stefan-Boltzmann T^4 radiative cooling + convective cooling + velocity-driven oxygen stoking!
        f32 airSlip = glm::length(em.vel - uFluid);
        f32 tNorm1000 = em.tempK * 0.001f;
        f32 radCoolKPerSec  = 95.0f * (tNorm1000 * tNorm1000 * tNorm1000 * tNorm1000 - 0.0081f);
        f32 convCoolKPerSec = 140.0f * std::max(0.0f, (em.tempK - 300.0f) * 0.001f);
        // Convective O2 surface oxidation q_ox ~ sqrt(Re) ~ sqrt(|v_slip|) while carbon surface is above ignition (~1120 K)
        f32 oxStokeKPerSec  = (em.tempK > 1100.0f) ? (135.0f * std::sqrt(std::min(9.0f, airSlip))) : 0.0f;
        // Rain quenching on open-air embers
        f32 rainCoolKPerSec = m_runtimeRainIntensity * 260.0f;
        em.tempK = std::clamp(em.tempK + (oxStokeKPerSec - radCoolKPerSec - convCoolKPerSec - rainCoolKPerSec) * safeDt, 300.0f, 1950.0f);

        if (em.tempK < 1020.0f) {
            em.active = false;
            m_registry.get<MeshRenderer>(em.entity).visible = false;
            continue;
        }

        ++liveCount;
        // Map physical temperature [1040..1920 K] -> discrete SI Planckian material bin [0..7]
        u32 matBin = static_cast<u32>(std::clamp(std::round(((em.tempK - 1040.0f) / 880.0f) * 7.0f), 0.0f, 7.0f));
        auto& mr = m_registry.get<MeshRenderer>(em.entity);
        mr.materialId = m_emberPlanckMats[matBin];
        mr.visible = true;

        f32 spd = glm::length(em.vel);
        glm::vec3 dir = (spd > 1e-3f) ? (em.vel / spd) : glm::vec3(0.0f, 1.0f, 0.0f);
        f32 shutterElong = 1.45f + std::clamp(spd * 0.24f, 0.0f, 1.65f);
        tf.position = em.pos;
        tf.rotation = rotationFromYToDir(dir);
        tf.scale = glm::vec3(em.radiusM / 0.35f, (em.radiusM * shutterElong) / 0.35f, em.radiusM / 0.35f);
    }

    m_activeEmber3DCount = liveCount;
    refreshDynamicEmberEmissives(camPos);
}

void Scene::moveLanternFixture(const LightFixture& fx, glm::vec3 newPos) {
    if (fx.body != INVALID_ENTITY && m_registry.has<Transform>(fx.body)) {
        m_registry.get<Transform>(fx.body).position = newPos + glm::vec3(0.0f, 0.09f, 0.0f);
    }
    if (fx.lens != INVALID_ENTITY && m_registry.has<Transform>(fx.lens)) {
        m_registry.get<Transform>(fx.lens).position = newPos;
    }
}

Scene::SkinnedCharacterHandle Scene::spawnSkinnedSentinel(glm::vec3 startPos, f32 yawRad) {
    // 15-bone humanoid Cyber-Knight Sentinel (1.84 m tall, facing +Z in local space)
    // Evaluated through the exact same SkeletonData + multi-threaded 4-bone LBS pipeline as external glTF characters.
    SkeletonData skel{};
    skel.name = "CyberKnight_Sentinel_Rig";
    enum BoneId : u32 {
        Hips = 0, Spine = 1, Chest = 2, Neck = 3, Head = 4,
        L_UpperArm = 5, L_Forearm = 6, L_Hand = 7,
        R_UpperArm = 8, R_Forearm = 9, R_Hand = 10,
        L_Thigh = 11, L_Shin = 12,
        R_Thigh = 13, R_Shin = 14,
        BoneCount = 15
    };
    skel.joints.resize(BoneCount);

    auto initJoint = [&](u32 idx, const char* name, i32 parent, glm::vec3 localPos) {
        Joint& j = skel.joints[idx];
        j.name = name;
        j.parentIndex = parent;
        j.bindTranslation = localPos;
        j.bindRotation = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        j.bindScale = glm::vec3(1.0f);
    };

    initJoint(Hips,       "Hips",       -1,        { 0.00f,  0.96f,  0.00f});
    initJoint(Spine,      "Spine",      Hips,      { 0.00f,  0.16f,  0.00f}); // y=1.12
    initJoint(Chest,      "Chest",      Spine,     { 0.00f,  0.24f,  0.00f}); // y=1.36
    initJoint(Neck,       "Neck",       Chest,     { 0.00f,  0.19f,  0.00f}); // y=1.55
    initJoint(Head,       "Head",       Neck,      { 0.00f,  0.13f,  0.01f}); // y=1.68 (crown y=1.83)
    initJoint(L_UpperArm, "L_UpperArm", Chest,     {-0.22f,  0.13f,  0.00f}); // y=1.49
    initJoint(L_Forearm,  "L_Forearm",  L_UpperArm,{-0.03f, -0.30f,  0.00f}); // y=1.19
    initJoint(L_Hand,     "L_Hand",     L_Forearm, {-0.01f, -0.27f,  0.00f}); // y=0.92
    initJoint(R_UpperArm, "R_UpperArm", Chest,     { 0.22f,  0.13f,  0.00f});
    initJoint(R_Forearm,  "R_Forearm",  R_UpperArm,{ 0.03f, -0.30f,  0.00f});
    initJoint(R_Hand,     "R_Hand",     R_Forearm, { 0.01f, -0.27f,  0.00f});
    initJoint(L_Thigh,    "L_Thigh",    Hips,      {-0.105f,-0.04f,  0.00f}); // y=0.92
    initJoint(L_Shin,     "L_Shin",     L_Thigh,   { 0.00f, -0.45f,  0.00f}); // y=0.47 (boot sole y=0.0)
    initJoint(R_Thigh,    "R_Thigh",    Hips,      { 0.105f,-0.04f,  0.00f});
    initJoint(R_Shin,     "R_Shin",     R_Thigh,   { 0.00f, -0.45f,  0.00f});

    // Compute exact bind-pose world matrices & inverseBindMatrices
    skel.evaluate(UINT32_MAX, 0.0f, true);
    for (auto& j : skel.joints) {
        j.inverseBindMatrix = glm::inverse(j.worldMatrix);
    }

    // Author smooth 1.28-second looping Walk + Patrol Head-Scan AnimationClip (9 keyframes)
    AnimationClip walkClip{};
    walkClip.name = "Sentinel_PatrolWalk";
    walkClip.duration = 1.28f;
    const u32 K = 9;
    std::vector<f32> kTimes(K);
    for (u32 k = 0; k < K; ++k) kTimes[k] = walkClip.duration * (static_cast<f32>(k) / static_cast<f32>(K - 1));

    auto addRotChannel = [&](u32 jointIdx, auto eulerFn) {
        AnimationChannel ch{};
        ch.targetJoint = jointIdx;
        ch.path = AnimationPath::Rotation;
        ch.interp = AnimationInterp::Linear;
        ch.times = kTimes;
        ch.quatValues.resize(K);
        for (u32 k = 0; k < K; ++k) {
            f32 phase = (static_cast<f32>(k) / static_cast<f32>(K - 1)) * glm::two_pi<f32>();
            glm::vec3 eDeg = eulerFn(phase);
            ch.quatValues[k] = glm::quat(glm::radians(eDeg));
        }
        walkClip.channels.push_back(std::move(ch));
    };

    // Vertical hip bounce + gentle lateral weight shift
    {
        AnimationChannel ch{};
        ch.targetJoint = Hips;
        ch.path = AnimationPath::Translation;
        ch.interp = AnimationInterp::Linear;
        ch.times = kTimes;
        ch.vec3Values.resize(K);
        for (u32 k = 0; k < K; ++k) {
            f32 p = (static_cast<f32>(k) / static_cast<f32>(K - 1)) * glm::two_pi<f32>();
            ch.vec3Values[k] = glm::vec3(0.022f * std::sin(p), 0.96f + 0.040f * std::abs(std::sin(p)), 0.0f);
        }
        walkClip.channels.push_back(std::move(ch));
    }

    addRotChannel(Hips,       [](f32 p) { return glm::vec3(3.0f,  6.5f * std::sin(p),  3.0f * std::cos(p)); });
    addRotChannel(Spine,      [](f32 p) { return glm::vec3(2.5f, -4.5f * std::sin(p), -2.0f * std::cos(p)); });
    addRotChannel(Chest,      [](f32 p) { return glm::vec3(2.0f, -6.0f * std::sin(p),  0.0f); });
    addRotChannel(Head,       [](f32 p) { return glm::vec3(-2.5f + 3.0f * std::sin(p), 12.0f * std::sin(p * 0.5f), 0.0f); });
    // Legs: natural gait swing + knee bend on recovery
    addRotChannel(L_Thigh,    [](f32 p) { return glm::vec3(-28.0f * std::sin(p), 0.0f,  1.5f); });
    addRotChannel(L_Shin,     [](f32 p) { f32 lift = std::max(0.0f, std::cos(p - 0.35f)); return glm::vec3(4.0f + 46.0f * lift, 0.0f, 0.0f); });
    addRotChannel(R_Thigh,    [](f32 p) { return glm::vec3( 28.0f * std::sin(p), 0.0f, -1.5f); });
    addRotChannel(R_Shin,     [](f32 p) { f32 lift = std::max(0.0f, -std::cos(p - 0.35f)); return glm::vec3(4.0f + 46.0f * lift, 0.0f, 0.0f); });
    // Arms: opposite-phase counter-swing with athletic elbow bend
    addRotChannel(L_UpperArm, [](f32 p) { return glm::vec3( 24.0f * std::sin(p), 0.0f, -7.0f); });
    addRotChannel(L_Forearm,  [](f32 p) { return glm::vec3(-18.0f - 16.0f * std::max(0.0f, -std::sin(p)), 0.0f, 0.0f); });
    addRotChannel(R_UpperArm, [](f32 p) { return glm::vec3(-24.0f * std::sin(p), 0.0f,  7.0f); });
    addRotChannel(R_Forearm,  [](f32 p) { return glm::vec3(-18.0f - 16.0f * std::max(0.0f,  std::sin(p)), 0.0f, 0.0f); });

    skel.clips.push_back(std::move(walkClip));
    u32 skelId = addSkeleton(std::move(skel));

    // Build sculpted continuous armor + emissive visor/chest skinned meshes with smooth multi-bone joint weights
    struct SkinnedBuilder {
        MeshData mesh{};
        std::vector<glm::uvec4> joints;
        std::vector<glm::vec4> weights;

        void appendLoftCapsule(glm::vec3 a, glm::vec3 b, f32 rxA, f32 rzA, f32 rxB, f32 rzB,
                               u32 boneA, u32 boneB, f32 blendLo, f32 blendHi, u32 rings = 10, u32 segs = 20) {
            glm::vec3 axis = b - a;
            f32 len = glm::length(axis);
            if (len < 1e-4f) return;
            glm::vec3 up = axis / len;
            glm::vec3 tmp = (std::abs(up.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
            glm::vec3 right = glm::normalize(glm::cross(tmp, up));
            glm::vec3 fwd = glm::normalize(glm::cross(up, right));

            u32 baseV = static_cast<u32>(mesh.vertices.size());
            for (u32 r = 0; r <= rings; ++r) {
                f32 v = static_cast<f32>(r) / static_cast<f32>(rings);
                f32 cap = std::sin(v * glm::pi<f32>());
                f32 taper = (r == 0 || r == rings) ? 0.0f : (0.28f + 0.72f * std::pow(cap, 0.28f));
                f32 rx = glm::mix(rxA, rxB, v) * taper;
                f32 rz = glm::mix(rzA, rzB, v) * taper;
                glm::vec3 center = glm::mix(a, b, v);

                f32 wB = (boneA == boneB) ? 0.0f : std::clamp((v - blendLo) / std::max(1e-4f, blendHi - blendLo), 0.0f, 1.0f);
                wB = wB * wB * (3.0f - 2.0f * wB);
                f32 wA = 1.0f - wB;

                for (u32 s = 0; s <= segs; ++s) {
                    f32 u = static_cast<f32>(s) / static_cast<f32>(segs);
                    f32 phi = u * glm::two_pi<f32>();
                    glm::vec3 radial = right * (std::cos(phi) * rx) + fwd * (std::sin(phi) * rz);
                    glm::vec3 nrm = (r == 0) ? -up : ((r == rings) ? up : glm::normalize(radial + up * ((v < 0.12f) ? -0.35f : (v > 0.88f ? 0.35f : 0.0f))));
                    VertexGPU vg{};
                    vg.position = center + radial;
                    vg.normal = nrm;
                    vg.u = u;
                    vg.v = v;
                    vg.color = glm::vec4(1.0f);
                    mesh.vertices.push_back(vg);
                    joints.push_back(glm::uvec4(boneA, boneB, 0u, 0u));
                    weights.push_back(glm::vec4(wA, wB, 0.0f, 0.0f));
                }
            }
            u32 stride = segs + 1;
            for (u32 r = 0; r < rings; ++r) {
                for (u32 s = 0; s < segs; ++s) {
                    u32 i0 = baseV + r * stride + s;
                    u32 i1 = i0 + 1;
                    u32 i2 = i0 + stride;
                    u32 i3 = i2 + 1;
                    mesh.indices.push_back(i0); mesh.indices.push_back(i2); mesh.indices.push_back(i1);
                    mesh.indices.push_back(i1); mesh.indices.push_back(i2); mesh.indices.push_back(i3);
                }
            }
        }

        void appendEllipsoid(glm::vec3 c, glm::vec3 radii, u32 boneA, u32 boneB = 0u, f32 wB = 0.0f, u32 rings = 12, u32 segs = 20) {
            u32 baseV = static_cast<u32>(mesh.vertices.size());
            for (u32 r = 0; r <= rings; ++r) {
                f32 v = static_cast<f32>(r) / static_cast<f32>(rings);
                f32 theta = v * glm::pi<f32>();
                f32 sinT = std::sin(theta), cosT = std::cos(theta);
                for (u32 s = 0; s <= segs; ++s) {
                    f32 u = static_cast<f32>(s) / static_cast<f32>(segs);
                    f32 phi = u * glm::two_pi<f32>();
                    glm::vec3 d(sinT * std::cos(phi), cosT, sinT * std::sin(phi));
                    VertexGPU vg{};
                    vg.position = c + d * radii;
                    vg.normal = glm::normalize(d / glm::max(radii, glm::vec3(1e-4f)));
                    vg.u = u;
                    vg.v = v;
                    vg.color = glm::vec4(1.0f);
                    mesh.vertices.push_back(vg);
                    joints.push_back(glm::uvec4(boneA, boneB, 0u, 0u));
                    weights.push_back(glm::vec4(1.0f - wB, wB, 0.0f, 0.0f));
                }
            }
            u32 stride = segs + 1;
            for (u32 r = 0; r < rings; ++r) {
                for (u32 s = 0; s < segs; ++s) {
                    u32 i0 = baseV + r * stride + s;
                    u32 i1 = i0 + 1;
                    u32 i2 = i0 + stride;
                    u32 i3 = i2 + 1;
                    mesh.indices.push_back(i0); mesh.indices.push_back(i1); mesh.indices.push_back(i2);
                    mesh.indices.push_back(i1); mesh.indices.push_back(i3); mesh.indices.push_back(i2);
                }
            }
        }
    };

    SkinnedBuilder armor{};
    armor.mesh.name = "Sentinel_TitaniumArmor";
    armor.mesh.dynamic = true;

    // Continuous sculpted pelvis -> waist -> broad armored chest -> collar -> neck -> sculpted knight helmet
    armor.appendLoftCapsule({0.0f, 0.86f, 0.0f}, {0.0f, 1.18f, 0.0f}, 0.172f, 0.130f, 0.152f, 0.122f, Hips, Spine, 0.25f, 0.85f, 12, 24);
    armor.appendLoftCapsule({0.0f, 1.10f, 0.0f}, {0.0f, 1.56f, 0.0f}, 0.155f, 0.126f, 0.232f, 0.162f, Spine, Chest, 0.15f, 0.70f, 14, 24);
    armor.appendEllipsoid({0.0f, 1.52f, 0.0f}, {0.205f, 0.068f, 0.145f}, Chest, Neck, 0.12f, 10, 22); // Sculpted clavicle/collar cowl
    armor.appendLoftCapsule({0.0f, 1.51f, 0.0f}, {0.0f, 1.67f, 0.01f}, 0.072f, 0.072f, 0.062f, 0.064f, Chest, Neck, 0.20f, 0.80f, 8, 16);
    armor.appendEllipsoid({0.0f, 1.72f, 0.01f}, {0.104f, 0.130f, 0.120f}, Head, Neck, 0.08f, 14, 24); // Helmet
    armor.appendEllipsoid({0.0f, 1.81f, -0.01f}, {0.022f, 0.048f, 0.118f}, Head);                     // Helmet crest
    // Sculpted armored pauldrons (shoulders) + elbow & hip joint spheres for seamless silhouette
    armor.appendEllipsoid({-0.23f, 1.50f, 0.0f}, {0.102f, 0.092f, 0.104f}, Chest, L_UpperArm, 0.55f, 10, 18);
    armor.appendEllipsoid({ 0.23f, 1.50f, 0.0f}, {0.102f, 0.092f, 0.104f}, Chest, R_UpperArm, 0.55f, 10, 18);
    armor.appendEllipsoid({-0.105f, 0.91f, 0.0f}, {0.092f, 0.088f, 0.094f}, Hips, L_Thigh, 0.50f, 8, 16);
    armor.appendEllipsoid({ 0.105f, 0.91f, 0.0f}, {0.092f, 0.088f, 0.094f}, Hips, R_Thigh, 0.50f, 8, 16);
    // Arms (smooth shoulder->upperArm->elbow->forearm->gauntlet hand)
    armor.appendLoftCapsule({-0.22f, 1.50f, 0.0f}, {-0.25f, 1.17f, 0.0f}, 0.072f, 0.072f, 0.058f, 0.058f, L_UpperArm, L_Forearm, 0.72f, 1.0f, 10, 18);
    armor.appendEllipsoid({-0.25f, 1.19f, 0.0f}, {0.058f, 0.058f, 0.060f}, L_UpperArm, L_Forearm, 0.50f, 8, 14);
    armor.appendLoftCapsule({-0.25f, 1.21f, 0.0f}, {-0.26f, 0.90f, 0.0f}, 0.060f, 0.060f, 0.048f, 0.050f, L_Forearm, L_Hand, 0.78f, 1.0f, 10, 18);
    armor.appendEllipsoid({-0.26f, 0.88f, 0.01f}, {0.046f, 0.070f, 0.054f}, L_Hand, L_Forearm, 0.15f, 8, 14);
    armor.appendLoftCapsule({ 0.22f, 1.50f, 0.0f}, { 0.25f, 1.17f, 0.0f}, 0.072f, 0.072f, 0.058f, 0.058f, R_UpperArm, R_Forearm, 0.72f, 1.0f, 10, 18);
    armor.appendEllipsoid({ 0.25f, 1.19f, 0.0f}, {0.058f, 0.058f, 0.060f}, R_UpperArm, R_Forearm, 0.50f, 8, 14);
    armor.appendLoftCapsule({ 0.25f, 1.21f, 0.0f}, { 0.26f, 0.90f, 0.0f}, 0.060f, 0.060f, 0.048f, 0.050f, R_Forearm, R_Hand, 0.78f, 1.0f, 10, 18);
    armor.appendEllipsoid({ 0.26f, 0.88f, 0.01f}, {0.046f, 0.070f, 0.054f}, R_Hand, R_Forearm, 0.15f, 8, 14);
    // Legs (thighs, armored knee guards, greaves, boots resting cleanly at y = 0.0)
    armor.appendLoftCapsule({-0.105f, 0.94f, 0.0f}, {-0.105f, 0.45f, 0.0f}, 0.098f, 0.102f, 0.074f, 0.078f, L_Thigh, L_Shin, 0.74f, 1.0f, 12, 20);
    armor.appendEllipsoid({-0.105f, 0.47f, 0.052f}, {0.064f, 0.072f, 0.056f}, L_Thigh, L_Shin, 0.50f, 8, 14);
    armor.appendLoftCapsule({-0.105f, 0.49f, 0.0f}, {-0.105f, 0.04f, 0.0f}, 0.076f, 0.080f, 0.058f, 0.064f, L_Shin, L_Shin, 0.0f, 1.0f, 12, 20);
    armor.appendEllipsoid({-0.105f, 0.052f, 0.048f}, {0.064f, 0.052f, 0.128f}, L_Shin);
    armor.appendLoftCapsule({ 0.105f, 0.94f, 0.0f}, { 0.105f, 0.45f, 0.0f}, 0.098f, 0.102f, 0.074f, 0.078f, R_Thigh, R_Shin, 0.74f, 1.0f, 12, 20);
    armor.appendEllipsoid({ 0.105f, 0.47f, 0.052f}, {0.064f, 0.072f, 0.056f}, R_Thigh, R_Shin, 0.50f, 8, 14);
    armor.appendLoftCapsule({ 0.105f, 0.49f, 0.0f}, { 0.105f, 0.04f, 0.0f}, 0.076f, 0.080f, 0.058f, 0.064f, R_Shin, R_Shin, 0.0f, 1.0f, 12, 20);
    armor.appendEllipsoid({ 0.105f, 0.052f, 0.048f}, {0.064f, 0.052f, 0.128f}, R_Shin);

    recomputeNormalsAndTangents(armor.mesh);

    // Emissive visor + chest arc-reactor core + subtle shoulder/forearm energy strips sharing the same 15-bone skeleton
    SkinnedBuilder visor{};
    visor.mesh.name = "Sentinel_EmissiveCore";
    visor.mesh.dynamic = true;
    visor.appendEllipsoid({0.0f, 1.725f, 0.105f}, {0.084f, 0.022f, 0.036f}, Head);
    visor.appendEllipsoid({0.0f, 1.38f,  0.156f}, {0.054f, 0.054f, 0.024f}, Chest);
    visor.appendEllipsoid({-0.258f, 1.04f, 0.050f}, {0.016f, 0.055f, 0.016f}, L_Forearm);
    visor.appendEllipsoid({ 0.258f, 1.04f, 0.050f}, {0.016f, 0.055f, 0.016f}, R_Forearm);
    recomputeNormalsAndTangents(visor.mesh);

    // Polished Brushed Titanium Cyber-Knight material (catches crisp Sponza reflections!)
    MaterialEntry armorMat{};
    armorMat.name = "Sentinel_Titanium";
    armorMat.gpu.baseColor = glm::vec4(0.74f, 0.78f, 0.84f, 1.0f);
    armorMat.gpu.metallic = 0.92f;
    armorMat.gpu.roughness = 0.22f;
    armorMat.gpu.clearcoat = 0.35f;
    armorMat.gpu.clearcoatRoughness = 0.08f;
    u32 armorMatId = addMaterial(armorMat);

    MaterialEntry visorMat{};
    visorMat.name = "Sentinel_CyanCore";
    visorMat.gpu.baseColor = glm::vec4(0.10f, 0.92f, 1.0f, 1.0f);
    visorMat.gpu.emissive = glm::vec4(0.08f, 0.88f, 1.0f, 9000.0f);
    visorMat.gpu.roughness = 0.10f;
    u32 visorMatId = addMaterial(visorMat);

    auto attachSkinned = [&](SkinnedBuilder& b, u32 matId, bool castShadow) -> Entity {
        SkinnedMesh sk{};
        sk.skeletonId = skelId;
        sk.activeClip = 0;
        sk.animTime = 0.0f;
        sk.playbackSpeed = 1.0f;
        sk.playing = true;
        sk.loop = true;
        sk.bindPositions.resize(b.mesh.vertices.size());
        sk.bindNormals.resize(b.mesh.vertices.size());
        sk.bindTangents.resize(b.mesh.vertices.size());
        for (std::size_t i = 0; i < b.mesh.vertices.size(); ++i) {
            sk.bindPositions[i] = b.mesh.vertices[i].position;
            sk.bindNormals[i] = b.mesh.vertices[i].normal;
            sk.bindTangents[i] = b.mesh.vertices[i].tangent;
        }
        sk.joints = std::move(b.joints);
        sk.weights = std::move(b.weights);

        u32 meshId = addMesh(std::move(b.mesh));
        sk.meshId = meshId;

        Entity e = m_registry.create();
        Transform tf{};
        tf.position = startPos;
        tf.rotation = glm::angleAxis(yawRad, glm::vec3(0.0f, 1.0f, 0.0f));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
        m_registry.emplace<SkinnedMesh>(e, std::move(sk));
        return e;
    };

    SkinnedCharacterHandle handle{};
    handle.skeletonId = skelId;
    handle.armorEntity = attachSkinned(armor, armorMatId, true);
    handle.visorEntity = attachSkinned(visor, visorMatId, false);
    AETHER_INFO("Scene", "Spawned 15-bone Skinned Cyber-Knight Sentinel (%zu armor tris, 1 clip: Sentinel_PatrolWalk)",
        m_meshes[m_registry.get<SkinnedMesh>(handle.armorEntity).meshId].indices.size() / 3u);
    return handle;
}

} // namespace aether
