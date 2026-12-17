#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#include "scene/scene.hpp"
#include "scene/door_clearance.hpp"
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
    m_worldProfile = {};
    m_activeWorldModule = nullptr;
    m_meshes.clear();
    m_materials.clear();
    m_textures.clear();
    m_emissiveTris.clear();
    m_staticEmissiveTris.clear();
    eastInstalled=false;
    roomLights.clear();
    persistentVehicleLights.clear();
    fragmentPool.clear(); ++fragmentRevision; ++activeMaterialRevision;
    m_dynamicLights.clear();
    m_manualDynamicLights.clear();
    m_skeletons.clear();
    m_projectiles.clear();
    m_fixtureEntities.clear();
    m_particleEmitters.clear();
    m_streetArt=0;
    for(auto& art:m_alternateArt) for(auto& group:art) group={};
    m_actionRifleBoltProp = {};
    m_actionRifleG33Prop = {};
    m_actionRifleProp      = {};
    m_actionRifleMagProp   = {};
    m_actionShotgunProp    = {};
    m_actionPistolProp     = {};
    m_muzzleFlashProp      = {};
    m_tracerBoltProp       = {};
    m_bulletImpactProp     = {};
    m_shellCasingProp      = {};
    effects={};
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
    tireTraces={};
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
    m_interactiveDoors.clear();
    m_interactiveDoorEntities.clear();
    dirtyStaticColliders.clear();
    ++dirtyStaticColliderRevision;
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
    if (mesh.roleFlags == MeshRoleFlags::None) {
        mesh.roleFlags = classifyMeshRolesOnce(mesh.name);
    }
    m_meshes.push_back(std::move(mesh));
    ++m_topologyVersion;
    return id;
}

u32 Scene::addMaterial(MaterialEntry mat) {
    u32 id = static_cast<u32>(m_materials.size());
    mat.features = computeMaterialFeatures(mat.gpu);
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
        if(m_registry.has<VisualEffect>(e)) return;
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
        // Skip tiny alpha-blended HUD/optic reticle decals from world NEE light sampling (still glow crisply on primary/spec hits).
        if (mat.gltfAlphaMode == 3u && powerScalar < 500.0f) return;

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
            if (triPower <= 0.02f) continue;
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
    ensureBuiltInWorldsRegistered();
    m_activeShowcase = id;
    ensureProjectileAssets();

    if (auto* worldMod = WorldRegistry::instance().find(id)) {
        m_activeWorldModule = worldMod;
        m_worldProfile = worldMod->profile();
        WorldRegistry::instance().setActiveSaveSubdir(m_worldProfile.saveSubdir);
        worldMod->load(*this);
    } else {
        WorldRegistry::instance().setActiveSaveSubdir("OpenWorld");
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
    }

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

void Scene::spawnCampfireRingFixture(glm::vec3 floorPos, f32 emissiveNits) {
    // Authentic ground-level Yosemite river-stone campfire ring + crossed charred logs + glowing coals + 3D CFD fire!
    MaterialEntry stoneMat{};
    stoneMat.name = "CampfireRiverStone";
    stoneMat.gpu.baseColor = glm::vec4(0.062f, 0.056f, 0.049f, 1.0f);
    stoneMat.gpu.roughness = 0.94f;
    stoneMat.gpu.metallic = 0.0f;
    u32 stoneId = addMaterial(stoneMat);

    MaterialEntry logCharMat{};
    logCharMat.name = "CampfireCharredLogs";
    logCharMat.gpu.baseColor = glm::vec4(0.012f, 0.009f, 0.008f, 1.0f);
    logCharMat.gpu.emissive = glm::vec4(0.0f, 0.0f, 0.0f, emissiveNits * 0.85f);
    logCharMat.gpu.roughness = 0.96f;
    logCharMat.gpu.metallic = 0.0f;
    logCharMat.gpu.ior = 1.08f;
    logCharMat.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::CharredCoals);
    logCharMat.gpu.proceduralScale = 3.2f;
    logCharMat.gpu.normalStrength = 1.6f;
    u32 logCharId = addMaterial(logCharMat);

    glm::vec3 coalChrom;
    glm::vec3 coalRadNits = evalPhysicalPlanckianNits(1260.0f, coalChrom);
    f32 coalPeakNits = std::clamp(std::max({coalRadNits.x, coalRadNits.y, coalRadNits.z}), 380.0f, 1100.0f);
    MaterialEntry coalCoreMat{};
    coalCoreMat.name = "CampfireGlowingEmberBed";
    coalCoreMat.gpu.baseColor = glm::vec4(0.012f, 0.008f, 0.006f, 1.0f);
    coalCoreMat.gpu.emissive = glm::vec4(coalChrom, coalPeakNits);
    coalCoreMat.gpu.roughness = 0.96f;
    coalCoreMat.gpu.metallic = 0.0f;
    coalCoreMat.gpu.ior = 1.08f;
    coalCoreMat.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::CharredCoals);
    coalCoreMat.gpu.proceduralScale = 4.2f;
    coalCoreMat.gpu.normalStrength = 1.5f;
    u32 coalCoreId = addMaterial(coalCoreMat);

    // 1. Ring of 12 rounded river boulders resting cleanly on the Yosemite dirt clearing (radius = 0.56 m)
    u32 stoneMeshA = addMesh(createCharcoalChunk(0.145f, 13u));
    u32 stoneMeshB = addMesh(createCharcoalChunk(0.125f, 37u));
    for (int si = 0; si < 12; ++si) {
        const f32 ang = (static_cast<f32>(si) / 12.0f) * glm::two_pi<f32>() + 0.08f * std::sin(si * 2.1f);
        const f32 rad = 0.54f + 0.035f * std::cos(si * 3.3f);
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glm::vec3(std::cos(ang) * rad, 0.075f, std::sin(ang) * rad);
        tf.rotation = glm::quat(glm::radians(glm::vec3(si * 17.0f, glm::degrees(ang), si * 29.0f)));
        tf.scale = glm::vec3(1.15f, 0.72f, 1.05f);
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{(si % 2 == 0) ? stoneMeshA : stoneMeshB, stoneId, true, true});
        m_fixtureEntities.push_back(e);
    }

    // 2. Crossed teepee charred firewood logs + glowing charcoal bed right inside the stone ring
    u32 logMeshA = addMesh(createCharredFirewoodLog(0.052f, 0.52f, 17u));
    u32 logMeshB = addMesh(createCharredFirewoodLog(0.044f, 0.46f, 43u));
    u32 coalMesh = addMesh(createCharcoalChunk(0.072f, 23u));
    u32 glowMesh = addMesh(procedural::createUVSphere(0.082f, 8, 5));

    const glm::vec3 logOff[6] = {
        { 0.08f, 0.14f,  0.06f}, {-0.08f, 0.13f, -0.04f},
        { 0.06f, 0.15f, -0.08f}, {-0.06f, 0.14f,  0.08f},
        { 0.01f, 0.10f,  0.02f}, {-0.02f, 0.16f, -0.02f}
    };
    const glm::vec3 logRot[6] = {
        { 58.0f,  24.0f,  16.0f}, {-54.0f, 116.0f, -20.0f},
        { 62.0f, -52.0f,  22.0f}, {-60.0f, 162.0f, -14.0f},
        { 82.0f,  74.0f,   6.0f}, { 46.0f, -125.0f, 18.0f}
    };
    for (int li = 0; li < 6; ++li) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + logOff[li];
        tf.rotation = glm::quat(glm::radians(logRot[li]));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{(li % 2 == 0) ? logMeshA : logMeshB, logCharId, true, true});
        m_fixtureEntities.push_back(e);
    }
    for (int ci = 0; ci < 9; ++ci) {
        const f32 ang = static_cast<f32>(ci) * 0.72f;
        const f32 r = (ci == 0) ? 0.0f : 0.14f + 0.05f * (ci % 3);
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glm::vec3(std::cos(ang) * r, 0.06f, std::sin(ang) * r);
        tf.rotation = glm::quat(glm::radians(glm::vec3(ci * 37.0f, ci * 71.0f, ci * 23.0f)));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{coalMesh, logCharId, true, false});
        m_fixtureEntities.push_back(e);
    }
    const glm::vec3 glowOff[5] = {
        {0.0f, 0.055f, 0.0f}, {0.09f, 0.05f, 0.05f}, {-0.08f, 0.05f, 0.06f}, {0.03f, 0.05f, -0.09f}, {-0.07f, 0.05f, -0.06f}
    };
    for (int gi = 0; gi < 5; ++gi) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glowOff[gi];
        tf.scale = glm::vec3(0.88f, 0.36f, 0.85f);
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{glowMesh, coalCoreId, true, false});
        m_fixtureEntities.push_back(e);
    }

    // 3. Natural wide crackling 3D Navier-Stokes wood campfire plume + warm campfire point light!
    const glm::vec3 fireCol(1.0f, 0.36f, 0.055f);
    const u32 baseEmIdx = static_cast<u32>(m_baseParticleEmitters.size());
    addParticleEmitter(floorPos + glm::vec3(0.0f, 0.14f, 0.0f), 0.34f, fireCol,
                       std::max(1800.0f, emissiveNits * 0.55f), 0.0f, 0.88f, 0.52f, 1.0f, 0.92f);
    addPointLight(floorPos + glm::vec3(0.0f, 0.42f, 0.0f), glm::vec3(1.0f, 0.48f, 0.14f), emissiveNits * 0.72f, 0.20f, 20.0f);
    FireBrazierSource bz{};
    bz.floorPos = floorPos - glm::vec3(0.0f, 1.02f, 0.0f); // aligns +1.16m flame/ember height cleanly with ground campfire!
    bz.color = fireCol;
    bz.basePower = m_brazierBaseLightPower;
    bz.seed = 1.3f + static_cast<f32>(m_fireBraziers.size()) * 2.1f;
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

void Scene::moveLanternFixture(const LightFixture& fx, glm::vec3 newPos) {
    if (fx.body != INVALID_ENTITY && m_registry.has<Transform>(fx.body)) {
        m_registry.get<Transform>(fx.body).position = newPos + glm::vec3(0.0f, 0.09f, 0.0f);
    }
    if (fx.lens != INVALID_ENTITY && m_registry.has<Transform>(fx.lens)) {
        m_registry.get<Transform>(fx.lens).position = newPos;
    }
}

} // namespace aether
