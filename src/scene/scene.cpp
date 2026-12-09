#include "scene/scene.hpp"
#include "scene/gltf_loader.hpp"
#include "core/log.hpp"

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
    m_dynamicLights.clear();
    m_skeletons.clear();
    m_projectiles.clear();
    m_projectileAssetsReady = false;
    m_totalEmissivePower = 0.0f;
    m_env.envMapPath.clear();
    m_env.cameraPresets.clear();

    // Always reserve texture 0 as 1x1 white so bindless indexing is always valid
    TextureData white{};
    white.name = "DefaultWhite";
    white.width = 1;
    white.height = 1;
    white.srgb = false;
    white.pixels = {255, 255, 255, 255};
    m_textures.push_back(std::move(white));

    m_materialsDirty = true;
    ++m_topologyVersion;
    ++m_textureVersion;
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
    if (!m_skeletons.empty()) {
        glm::mat4 rootM = glm::translate(glm::mat4(1.0f), startPos)
                        * glm::rotate(glm::mat4(1.0f), yawRad, glm::vec3(0.0f, 1.0f, 0.0f));
        setCharacterRootTransform(0u, rootM, false);
        stepAnimations(0.0f);
        return 0u;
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

void Scene::rebuildEmissiveLights() {
    m_emissiveTris.clear();
    m_totalEmissivePower = 0.0f;

    m_registry.each<MeshRenderer>([&](Entity e, const MeshRenderer& mr) {
        if (!mr.visible || mr.meshId >= m_meshes.size() || mr.materialId >= m_materials.size()) return;
        const auto& mat = m_materials[mr.materialId].gpu;
        f32 powerScalar = mat.emissive.w * (mat.emissive.x + mat.emissive.y + mat.emissive.z);
        if (powerScalar <= 1e-4f) return;

        const auto& mesh = m_meshes[mr.meshId];
        glm::mat4 world = m_registry.has<Transform>(e) ? m_registry.get<Transform>(e).matrix() : glm::mat4(1.0f);
        glm::vec3 rad = glm::vec3(mat.emissive) * mat.emissive.w;

        for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
            glm::vec3 p0 = glm::vec3(world * glm::vec4(mesh.vertices[mesh.indices[i]].position, 1.0f));
            glm::vec3 p1 = glm::vec3(world * glm::vec4(mesh.vertices[mesh.indices[i + 1]].position, 1.0f));
            glm::vec3 p2 = glm::vec3(world * glm::vec4(mesh.vertices[mesh.indices[i + 2]].position, 1.0f));
            f32 area = 0.5f * glm::length(glm::cross(p1 - p0, p2 - p0));
            if (area <= 1e-7f) continue;

            f32 triPower = area * (rad.x + rad.y + rad.z);
            m_totalEmissivePower += triPower;

            EmissiveTriGPU tri{};
            tri.v0 = glm::vec4(p0, area);
            tri.v1 = glm::vec4(p1, m_totalEmissivePower);
            tri.v2 = glm::vec4(p2, 0.0f);
            tri.emission = glm::vec4(rad, triPower);
            m_emissiveTris.push_back(tri);
        }
    });

    if (m_totalEmissivePower > 1e-6f) {
        for (auto& tri : m_emissiveTris) {
            tri.v1.w /= m_totalEmissivePower;
        }
        m_emissiveTris.back().v1.w = 1.0f;
    }
}

void Scene::ensureProjectileAssets() {
    if (m_projectileAssetsReady) return;
    m_sphereMeshId = addMesh(procedural::createUVSphere(0.35f, 40, 28));
    m_boxMeshId = addMesh(procedural::createBeveledBox({0.35f, 0.35f, 0.35f}, 0.03f, 3));

    m_glassBallMat     = addMaterial(materials::makeGlass("CrystalProjectile",  {0.96f, 0.99f, 0.98f}, 0.01f, 1.54f, {0.06f, 0.02f, 0.04f}, 0.035f));
    m_emeraldGlassMat  = addMaterial(materials::makeGlass("EmeraldGlassBall",   {0.82f, 0.99f, 0.88f}, 0.015f, 1.56f, {0.55f, 0.06f, 0.38f}, 0.035f));
    m_sapphireGlassMat = addMaterial(materials::makeGlass("SapphireGlassBall",  {0.82f, 0.91f, 0.99f}, 0.015f, 1.58f, {0.52f, 0.20f, 0.04f}, 0.040f));
    m_amberGlassMat    = addMaterial(materials::makeGlass("AmberGlassBall",     {0.99f, 0.91f, 0.78f}, 0.02f, 1.52f, {0.05f, 0.28f, 0.65f}, 0.030f));
    m_goldBallMat      = addMaterial(materials::makeMetal("BrushedGoldOrb",     {0.95f, 0.77f, 0.36f}, 0.14f, ProceduralMaterialType::BrushedMetal, 4.0f, 0.35f));
    m_emissiveBallMat  = addMaterial(materials::makeEmissive("WarmTungstenOrb", {1.0f, 0.65f, 0.28f}, 4500.0f));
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
    bumpTopologyVersion();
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

Entity Scene::createClothBanner(glm::vec3 origin, f32 width, f32 height, u32 segsX, u32 segsY, u32 matId) {
    MeshData clothMesh = procedural::createSubdividedPlane(width, height, segsX, segsY, true);
    clothMesh.name = "VelvetTapestry";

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
            // Slight gathering at top rod + sinusoidal curtain pleats for deep 3D folds
            f32 gatherX = glm::mix(0.88f, 1.0f, v);
            f32 pleatZ = 0.07f * std::sin(u * 5.0f * glm::pi<f32>()) * (1.0f - 0.35f * v);
            glm::vec3 p = origin + glm::vec3((u - 0.5f) * width * gatherX, -v * height, pleatZ);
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
    else buildSponza(true, true, false);

    rebuildEmissiveLights();
    AETHER_INFO("Scene", "Loaded showcase %u (%zu entities, %zu meshes, %zu materials, %zu emissive tris)",
        static_cast<u32>(id), m_registry.entityCount(), m_meshes.size(), m_materials.size(), m_emissiveTris.size());
}

void Scene::buildCourtyard() {
    // Golden-hour sun diagonally cutting across pergola slats & columns (SI lux scale)
    m_env.sunDir = glm::normalize(glm::vec3(-0.60f, 0.56f, 0.57f));
    m_env.sunIntensity = 95000.0f;
    m_env.sunColor = glm::vec3(1.0f, 0.87f, 0.68f);
    m_env.skyTurbidity = 2.6f;
    m_env.skyExposure = 1.25f;
    m_env.fogDensity = 0.007f;
    m_env.fogHeightFalloff = 0.065f;
    m_env.godRayStrength = 0.85f;
    m_env.hgG = 0.76f;
    m_env.exposureEV100 = 13.75f;

    m_env.defaultCamPos = glm::vec3(0.0f, 2.45f, 9.0f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 1.35f, -0.3f);
    m_env.defaultYawDeg = -90.0f;
    m_env.defaultPitchDeg = -7.5f;
    m_env.defaultFocalMm = 36.0f;
    m_env.defaultFStop = 10.5f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = 9.3f;

    // Materials
    u32 travertineMat = addMaterial(materials::makeMatte("TravertineMarble", {0.72f, 0.65f, 0.54f}, 0.30f, ProceduralMaterialType::TravertineMarble, 0.55f));
    u32 warmStoneMat  = addMaterial(materials::makeMatte("LimestoneWall", {0.64f, 0.57f, 0.47f}, 0.52f, ProceduralMaterialType::TravertineMarble, 0.42f));
    u32 darkSlateMat  = addMaterial(materials::makeMatte("DarkBasaltPool", {0.07f, 0.08f, 0.095f}, 0.25f, ProceduralMaterialType::ArchitecturalConcrete, 1.2f));
    u32 concreteMat   = addMaterial(materials::makeMatte("ArchitecturalConcrete", {0.46f, 0.44f, 0.41f}, 0.76f, ProceduralMaterialType::ArchitecturalConcrete, 0.8f));
    u32 walnutMat     = addMaterial(materials::makeClearcoat("WalnutPergolaWood", {0.28f, 0.15f, 0.07f}, 0.36f, 0.5f, 0.10f));
    m_materials[walnutMat].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WalnutWood);
    m_materials[walnutMat].gpu.proceduralScale = 1.6f;

    u32 waterMat        = addMaterial(materials::makeWater("ReflectingPoolWater"));
    u32 emeraldGlassMat = addMaterial(materials::makeGlass("EmeraldCrystal", {0.86f, 0.99f, 0.93f}, 0.012f, 1.54f, {0.95f, 0.08f, 0.38f}, 0.025f));
    u32 clearGlassMat   = addMaterial(materials::makeGlass("BorosilicateGoblet", {0.98f, 0.99f, 1.0f}, 0.01f, 1.50f, {0.04f, 0.02f, 0.01f}, 0.02f));
    u32 obsidianCoatMat = addMaterial(materials::makeClearcoat("ObsidianLacquer", {0.03f, 0.032f, 0.04f}, 0.14f, 1.0f, 0.018f));
    u32 alabasterSssMat = addMaterial(materials::makeSubsurface("WarmAlabasterSSS", {0.88f, 0.80f, 0.72f}, {0.98f, 0.44f, 0.18f}, 0.88f, 0.24f));
    u32 velvetMat       = addMaterial(materials::makeVelvet("CrimsonVelvetTapestry", {0.28f, 0.016f, 0.032f}, 0.85f, 0.80f));
    u32 lanternGlowMat  = addMaterial(materials::makeEmissive("WarmLanternCore", {1.0f, 0.56f, 0.18f}, 14000.0f));
    u32 bronzeMat       = addMaterial(materials::makeMetal("AgedBronze", {0.66f, 0.46f, 0.26f}, 0.22f, ProceduralMaterialType::BrushedMetal, 3.0f, 0.25f));

    // Meshes
    u32 floorMesh      = addMesh(procedural::createSubdividedPlane(32.0f, 32.0f, 4, 4, false));
    u32 poolWaterMesh  = addMesh(procedural::createSubdividedPlane(6.8f, 7.6f, 24, 24, false));
    u32 columnMesh     = addMesh(procedural::createFlutedColumn(0.38f, 5.2f, 20, 84, 10));
    u32 beamMesh       = addMesh(procedural::createBeveledBox({6.4f, 0.18f, 0.22f}, 0.025f, 3));
    u32 slatMesh       = addMesh(procedural::createBeveledBox({0.09f, 0.16f, 5.6f}, 0.015f, 2));
    u32 plinthMesh     = addMesh(procedural::createBeveledBox({0.68f, 0.48f, 0.68f}, 0.035f, 4));
    u32 widePlinthMesh = addMesh(procedural::createBeveledBox({1.35f, 0.22f, 1.35f}, 0.03f, 4));
    u32 standMesh      = addMesh(procedural::createSculptureStand(0.38f, 0.26f));
    u32 knotMesh       = addMesh(procedural::createTorusKnot(2, 3, 0.56f, 0.20f, 0.11f, 192, 32));
    u32 chaliceMesh    = addMesh(procedural::createLatheChalice(64));
    u32 archMesh       = addMesh(procedural::createArchway(5.6f, 5.4f, 0.65f, 0.72f, 32));
    u32 heroSphereMesh = addMesh(procedural::createUVSphere(0.48f, 64, 40));
    u32 lanternBulbMesh= addMesh(procedural::createUVSphere(0.15f, 12, 8)); // compact 192-tri emissive bulb for crisp NEE
    u32 lanternPedMesh = addMesh(procedural::createBeveledBox({0.22f, 0.32f, 0.22f}, 0.02f, 2));
    u32 poolRimXMesh   = addMesh(procedural::createBeveledBox({3.75f, 0.16f, 0.24f}, 0.025f, 3));
    u32 poolRimZMesh   = addMesh(procedural::createBeveledBox({0.24f, 0.16f, 4.05f}, 0.025f, 3));
    u32 curtainRodMesh = addMesh(procedural::createCurtainRod(2.65f, 0.032f));

    // Perimeter enclosure walls framing the rear archway (keeps sky framed cleanly with zero infinite-floor void)
    u32 rearWingWallMesh = addMesh(procedural::createBeveledBox({3.6f, 2.5f, 0.28f}, 0.03f, 2));
    u32 sideWallMesh     = addMesh(procedural::createBeveledBox({0.32f, 2.3f, 7.6f}, 0.03f, 2));
    u32 copingMesh       = addMesh(procedural::createBeveledBox({3.65f, 0.08f, 0.34f}, 0.02f, 2));

    auto placeStatic = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 scl = {1,1,1}) -> Entity {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = scl;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, true});
        return e;
    };

    // Main travertine courtyard floor + physics plane collider
    {
        Entity floorE = placeStatic(floorMesh, travertineMat, {0.0f, 0.0f, 0.0f});
        Collider col{};
        col.shape = ColliderShape::Plane;
        col.planeNormal = {0.0f, 1.0f, 0.0f};
        col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(floorE, col);
        RigidBody rb{};
        rb.isStatic = true;
        rb.invMass = 0.0f;
        rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(floorE, rb);
    }

    // Enclosed Mediterranean perimeter walls + distant garden terrace coping behind archway
    placeStatic(rearWingWallMesh, warmStoneMat, {-6.4f, 2.5f, -6.2f});
    placeStatic(rearWingWallMesh, warmStoneMat, { 6.4f, 2.5f, -6.2f});
    placeStatic(copingMesh, travertineMat, {-6.4f, 5.05f, -6.2f});
    placeStatic(copingMesh, travertineMat, { 6.4f, 5.05f, -6.2f});
    placeStatic(sideWallMesh, warmStoneMat, {-7.2f, 2.3f, 1.2f});
    placeStatic(sideWallMesh, warmStoneMat, { 7.2f, 2.3f, 1.2f});
    // Low distant garden parapet wall visible through archway so floor doesn't cut abruptly into sky
    placeStatic(addMesh(procedural::createBeveledBox({10.0f, 0.65f, 0.35f}, 0.03f, 2)), warmStoneMat, {0.0f, 0.65f, -13.5f});

    // Dark slate reflecting pool basin & water sheet
    placeStatic(addMesh(procedural::createBeveledBox({3.45f, 0.05f, 3.85f}, 0.01f, 2)), darkSlateMat, {0.0f, 0.02f, -0.3f});
    placeStatic(poolWaterMesh, waterMat, {0.0f, 0.14f, -0.3f});
    placeStatic(poolRimXMesh, travertineMat, {0.0f, 0.14f,  3.65f});
    placeStatic(poolRimXMesh, travertineMat, {0.0f, 0.14f, -4.25f});
    placeStatic(poolRimZMesh, travertineMat, {-3.55f, 0.14f, -0.3f});
    placeStatic(poolRimZMesh, travertineMat, { 3.55f, 0.14f, -0.3f});

    // Architectural colonnade flanking the pool
    for (int i = 0; i < 4; ++i) {
        f32 z = 3.8f - static_cast<f32>(i) * 2.8f;
        placeStatic(columnMesh, travertineMat, {-4.8f, 0.0f, z});
        placeStatic(columnMesh, travertineMat, { 4.8f, 0.0f, z});
    }

    // Rear monumental archway framing the sunlit cloudy sky
    placeStatic(archMesh, travertineMat, {0.0f, 0.0f, -6.2f});

    // Pergola beams & walnut timber slats casting dappled sunlight & god-rays
    placeStatic(beamMesh, concreteMat, {0.0f, 5.38f,  3.8f});
    placeStatic(beamMesh, concreteMat, {0.0f, 5.38f, -1.8f});
    placeStatic(beamMesh, concreteMat, {0.0f, 5.38f, -4.6f});
    for (int i = -6; i <= 6; ++i) {
        f32 x = static_cast<f32>(i) * 0.78f;
        placeStatic(slatMesh, walnutMat, {x, 5.66f, -0.4f});
    }

    // Center hero island: travertine base + obsidian plinth + brushed-bronze stand + emerald crystal torus knot
    placeStatic(widePlinthMesh, travertineMat, {0.0f, 0.22f, -0.3f});
    placeStatic(plinthMesh, obsidianCoatMat, {0.0f, 0.90f, -0.3f});
    placeStatic(standMesh, bronzeMat, {0.0f, 1.38f, -0.3f});
    placeStatic(knotMesh, emeraldGlassMat, {0.0f, 1.98f, -0.3f}, {22.0f, 35.0f, 0.0f});

    // Flanking showcase pedestals on left & right
    placeStatic(plinthMesh, travertineMat, {-2.35f, 0.48f, 1.95f});
    placeStatic(heroSphereMesh, m_goldBallMat, {-2.35f, 1.44f, 1.95f});

    placeStatic(plinthMesh, travertineMat, {2.35f, 0.48f, 1.95f});
    placeStatic(heroSphereMesh, alabasterSssMat, {2.35f, 1.44f, 1.95f});

    // Front bevel plinth with crystal chalice
    placeStatic(plinthMesh, travertineMat, {-1.55f, 0.38f, 4.10f}, {0, 18, 0}, {0.72f, 0.8f, 0.72f});
    placeStatic(chaliceMesh, clearGlassMat, {-1.55f, 0.76f, 4.10f});

    // Warm glowing bronze lanterns nicely framed inside the colonnade
    for (int side : {-1, 1}) {
        f32 x = static_cast<f32>(side) * 3.65f;
        for (f32 z : {2.1f, -3.2f}) {
            placeStatic(lanternPedMesh, bronzeMat, {x, 0.32f, z});
            placeStatic(lanternBulbMesh, lanternGlowMat, {x, 0.81f, z});
        }
    }

    // Forged-bronze curtain rod + high-res 28x32 XPBD Crimson Velvet Tapestry
    placeStatic(curtainRodMesh, bronzeMat, {-2.65f, 4.30f, -4.6f});
    createClothBanner({-2.65f, 4.26f, -4.6f}, 2.4f, 2.75f, 28, 32, velvetMat);

    // Interactive foreground physics spheres cleanly inside the frame
    spawnPhysicsSphere({1.15f, 0.35f, 4.05f}, {0.0f, 0.0f, 0.0f}, 0.34f, m_glassBallMat, 2.8f);
    spawnPhysicsSphere({1.95f, 0.35f, 4.15f}, {0.0f, 0.0f, 0.0f}, 0.34f, bronzeMat, 3.2f);
}

void Scene::buildCornell() {
    m_env.sunDir = glm::normalize(glm::vec3(0.2f, 0.8f, 0.3f));
    m_env.sunIntensity = 0.0f;
    m_env.sunColor = glm::vec3(0.9f, 0.94f, 1.0f);
    m_env.skyTurbidity = 2.0f;
    m_env.skyExposure = 0.02f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 8.88f;

    m_env.defaultCamPos = glm::vec3(0.0f, 2.25f, 7.05f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 1.85f, -0.2f);
    m_env.defaultYawDeg = -90.0f;
    m_env.defaultPitchDeg = -1.5f;
    m_env.defaultFocalMm = 38.0f;
    m_env.defaultFStop = 4.0f;
    m_env.defaultShutterInv = 60.0f;
    m_env.defaultISO = 200.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = 7.1f;

    u32 whiteWall = addMaterial(materials::makeMatte("CornellWhite", {0.74f, 0.72f, 0.68f}, 0.88f, ProceduralMaterialType::ArchitecturalConcrete, 1.4f));
    u32 redWall   = addMaterial(materials::makeMatte("CornellCrimson", {0.64f, 0.06f, 0.05f}, 0.88f));
    u32 greenWall = addMaterial(materials::makeMatte("CornellEmerald", {0.08f, 0.48f, 0.12f}, 0.88f));
    u32 areaLight = addMaterial(materials::makeEmissive("CeilingPanelLight", {1.0f, 0.92f, 0.80f}, 6800.0f));
    u32 chromeMat = addMaterial(materials::makeMetal("PureChrome", {0.96f, 0.97f, 0.99f}, 0.025f));
    u32 glassMat  = addMaterial(materials::makeGlass("FlintCrystal", {0.96f, 0.99f, 1.0f}, 0.01f, 1.54f, {0.06f, 0.02f, 0.02f}, 0.025f));
    u32 waxSssMat = addMaterial(materials::makeSubsurface("SubsurfaceWax", {0.92f, 0.82f, 0.68f}, {0.98f, 0.36f, 0.14f}, 0.90f, 0.28f));

    u32 wallQuad   = addMesh(procedural::createSubdividedPlane(4.5f, 4.5f, 2, 2, false));
    u32 lightQuad  = addMesh(procedural::createSubdividedPlane(1.75f, 1.75f, 2, 2, false));
    u32 tallBlock  = addMesh(procedural::createBeveledBox({0.62f, 1.35f, 0.62f}, 0.025f, 3));
    u32 prismBlock = addMesh(procedural::createBeveledBox({0.55f, 0.75f, 0.55f}, 0.03f, 4));
    u32 sphereMesh = addMesh(procedural::createUVSphere(0.56f, 64, 40));
    u32 chaliceMesh= addMesh(procedural::createLatheChalice(64));

    auto placeWall = [&](u32 mesh, u32 mat, glm::vec3 pos, glm::vec3 rotDeg) -> Entity {
        Entity e = m_registry.create();
        Transform tf{pos, glm::quat(glm::radians(rotDeg)), {1,1,1}};
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{mesh, mat, true, true});
        return e;
    };

    Entity floorE = placeWall(wallQuad, whiteWall, {0, 0, 0}, {0, 0, 0});
    m_registry.emplace<Collider>(floorE, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(floorE, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});

    placeWall(wallQuad, whiteWall, {0, 4.5f, 0}, {180, 0, 0});
    placeWall(wallQuad, whiteWall, {0, 2.25f, -2.25f}, {90, 0, 0});
    placeWall(wallQuad, redWall,   {-2.25f, 2.25f, 0}, {0, 0, -90});
    placeWall(wallQuad, greenWall, { 2.25f, 2.25f, 0}, {0, 0,  90});
    placeWall(lightQuad, areaLight, {0, 4.48f, 0}, {180, 0, 0});

    // Tall matte box + mirror chrome orb + crystal prism & chalice + glowing subsurface wax sphere
    placeWall(tallBlock, whiteWall, {-0.88f, 1.35f, -0.75f}, {0, 22, 0});
    placeWall(sphereMesh, chromeMat, {-0.88f, 3.26f, -0.75f}, {0, 0, 0});

    placeWall(prismBlock, glassMat, {0.95f, 0.75f, 0.25f}, {0, -24, 0});
    placeWall(chaliceMesh, glassMat, {0.95f, 1.50f, 0.25f}, {0, 0, 0});

    placeWall(sphereMesh, waxSssMat, {-0.02f, 0.56f, 0.55f}, {0, 0, 0});

    // Cleanly separated physics cubes on front-left floor
    spawnPhysicsBox({-1.52f, 0.26f, 1.32f}, {0.26f, 0.26f, 0.26f}, m_goldBallMat, 2.0f);
    spawnPhysicsBox({-1.52f, 0.78f, 1.32f}, {0.24f, 0.24f, 0.24f}, m_glassBallMat, 2.0f);
}

void Scene::buildCalibration() {
    m_env.sunDir = glm::normalize(glm::vec3(0.45f, 0.62f, 0.64f));
    m_env.sunIntensity = 0.0f;
    m_env.sunColor = glm::vec3(1.0f, 0.96f, 0.92f);
    m_env.skyTurbidity = 2.0f;
    m_env.skyExposure = 0.08f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 7.88f;

    m_env.defaultCamPos = glm::vec3(0.0f, 2.55f, 8.15f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 0.72f, 0.0f);
    m_env.defaultYawDeg = -90.0f;
    m_env.defaultPitchDeg = -13.0f;
    m_env.defaultFocalMm = 45.0f;
    m_env.defaultFStop = 2.8f;
    m_env.defaultShutterInv = 60.0f;
    m_env.defaultISO = 200.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = 8.2f;

    // Dark studio cyclorama + 3-point photographic softbox lighting (SI nit scale)
    u32 studioFloorMat = addMaterial(materials::makeMatte("StudioCyclorama", {0.06f, 0.065f, 0.075f}, 0.58f, ProceduralMaterialType::StudioFloor, 1.0f));
    u32 keySoftboxMat  = addMaterial(materials::makeEmissive("KeySoftboxWarm", {1.0f, 0.95f, 0.88f}, 5600.0f));
    u32 rimSoftboxMat  = addMaterial(materials::makeEmissive("RimSoftboxCool", {0.72f, 0.86f, 1.0f}, 4200.0f));
    u32 fillSoftboxMat = addMaterial(materials::makeEmissive("TopFillSoftbox", {0.96f, 0.97f, 1.0f}, 1600.0f));

    u32 backdropMesh   = addMesh(procedural::createCurvedBackdrop(24.0f, 20.0f, 9.0f, 4.0f));
    u32 softboxMesh    = addMesh(procedural::createSubdividedPlane(4.5f, 2.8f, 2, 2, false));
    u32 shaderBallMesh = addMesh(procedural::createShaderBall(0.55f));
    u32 plinthMesh     = addMesh(procedural::createBeveledBox({0.46f, 0.12f, 0.46f}, 0.025f, 3));

    Entity bg = m_registry.create();
    Transform bgTf{};
    m_registry.emplace<Transform>(bg, bgTf);
    m_registry.emplace<PrevTransform>(bg, PrevTransform{glm::mat4(1.0f)});
    m_registry.emplace<MeshRenderer>(bg, MeshRenderer{backdropMesh, studioFloorMat, true, true});
    m_registry.emplace<Collider>(bg, Collider{ColliderShape::Plane, 0.0f, {}, {0,1,0}, 0.0f});
    m_registry.emplace<RigidBody>(bg, RigidBody{{}, {}, 0.0f, glm::vec3(0.0f), 0.4f, 0.6f, 0.0f, 0.0f, true, false});

    auto placeAimedLight = [&](glm::vec3 pos, glm::vec3 target, u32 mat) {
        glm::vec3 dir = glm::normalize(target - pos);
        Entity l = m_registry.create();
        Transform lTf{pos, glm::rotation(glm::vec3(0.0f, 1.0f, 0.0f), dir), {1,1,1}};
        m_registry.emplace<Transform>(l, lTf);
        m_registry.emplace<PrevTransform>(l, PrevTransform{lTf.matrix()});
        m_registry.emplace<MeshRenderer>(l, MeshRenderer{softboxMesh, mat, true, false});
    };

    // 3-point softbox setup aimed cleanly at the Lookdev Orbs (out of camera frustum)
    placeAimedLight({-5.2f, 5.2f,  4.4f}, {0.0f, 0.7f, 0.0f}, keySoftboxMat);
    placeAimedLight({ 6.0f, 5.6f, -2.0f}, {0.0f, 0.7f, 0.0f}, rimSoftboxMat);
    placeAimedLight({ 0.0f, 7.6f,  0.8f}, {0.0f, 0.7f, 0.0f}, fillSoftboxMat);

    // 2x4 Grid of Smooth Parametric Lookdev Orbs
    std::vector<MaterialEntry> swatches = {
        materials::makeMetal("01_MirrorChrome", {0.96f, 0.96f, 0.98f}, 0.028f),
        materials::makeMetal("02_BrushedGold", {0.95f, 0.76f, 0.35f}, 0.16f, ProceduralMaterialType::BrushedMetal, 4.0f, 0.45f),
        materials::makeGlass("03_SapphireGlass", {0.88f, 0.95f, 1.0f}, 0.012f, 1.62f, {0.55f, 0.18f, 0.04f}, 0.025f),
        materials::makeClearcoat("04_CarPaintCrimson", {0.58f, 0.025f, 0.045f}, 0.25f, 1.0f, 0.018f),
        materials::makeSubsurface("05_JadeSSS", {0.18f, 0.65f, 0.44f}, {0.14f, 0.85f, 0.42f}, 0.88f, 0.24f),
        materials::makeVelvet("06_RoyalVelvet", {0.10f, 0.14f, 0.54f}, 0.90f, 0.80f),
        materials::makeMatte("07_Travertine", {0.82f, 0.76f, 0.66f}, 0.30f, ProceduralMaterialType::TravertineMarble, 0.9f),
        materials::makeClearcoat("08_WalnutWood", {0.42f, 0.22f, 0.10f}, 0.34f, 0.80f, 0.035f)
    };
    swatches[7].gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WalnutWood);
    swatches[7].gpu.proceduralScale = 2.0f;

    for (u32 i = 0; i < swatches.size(); ++i) {
        u32 row = i / 4;
        u32 col = i % 4;
        f32 x = (static_cast<f32>(col) - 1.5f) * 1.82f;
        f32 z = (static_cast<f32>(row) - 0.5f) * 2.15f;

        u32 matId = addMaterial(std::move(swatches[i]));

        Entity p = m_registry.create();
        Transform pTf{{x, 0.12f, z}, glm::quat(1,0,0,0), {1,1,1}};
        m_registry.emplace<Transform>(p, pTf);
        m_registry.emplace<PrevTransform>(p, PrevTransform{pTf.matrix()});
        m_registry.emplace<MeshRenderer>(p, MeshRenderer{plinthMesh, studioFloorMat, true, true});

        Entity ball = m_registry.create();
        Transform bTf{{x, 0.724f, z}, glm::quat(glm::radians(glm::vec3(0.0f, -15.0f, 0.0f))), {1,1,1}};
        m_registry.emplace<Transform>(ball, bTf);
        m_registry.emplace<PrevTransform>(ball, PrevTransform{bTf.matrix()});
        m_registry.emplace<MeshRenderer>(ball, MeshRenderer{shaderBallMesh, matId, true, true});
    }
}

void Scene::buildSponza(bool withCurtains, bool withIvy, bool ivyCamera) {
    // Authentic Intel Sponza glTF SUN angle & sky settings calibrated to official renders
    m_env.defaultRenderScale = 0.84f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 1.0f;
    m_env.envMapRotationDeg = 0.0f;
    m_env.sunDir = ivyCamera
        ? glm::normalize(glm::vec3(0.16f, 0.96f, -0.22f))
        : glm::normalize(glm::vec3(-0.551f, 0.828f, -0.105f));
    m_env.sunIntensity = ivyCamera ? 58000.0f : 34000.0f;
    m_env.sunColor = ivyCamera ? glm::vec3(1.0f, 0.92f, 0.80f) : glm::vec3(1.0f, 0.97f, 0.94f);
    m_env.skyTurbidity = ivyCamera ? 3.55f : 3.95f;
    m_env.skyExposure = ivyCamera ? 2.05f : 5.45f;
    m_env.fogDensity = 0.002f;
    m_env.fogHeightFalloff = 0.06f;
    m_env.godRayStrength = 0.45f;
    m_env.hgG = 0.74f;
    m_env.exposureEV100 = ivyCamera ? 10.82f : (withCurtains ? 8.00f : 8.15f);

    if (ivyCamera) {
        m_env.defaultCamPos = glm::vec3(-1.65f, 18.73f, -3.30f);
        m_env.defaultYawDeg = 140.47f;
        m_env.defaultPitchDeg = -39.15f;
        f32 ry = glm::radians(m_env.defaultYawDeg);
        f32 rp = glm::radians(m_env.defaultPitchDeg);
        glm::vec3 fwd(std::cos(ry) * std::cos(rp), std::sin(rp), std::sin(ry) * std::cos(rp));
        m_env.defaultOrbitTarget = m_env.defaultCamPos + fwd * 9.5f;
        m_env.defaultFocalMm = 40.3f;
        m_env.defaultFStop = 4.35f;
        m_env.defaultFocusDist = 9.5f;
    } else {
        // Exact Intel glTF PhysCamera001 alignment
        m_env.defaultCamPos = glm::vec3(-8.80743f, 1.59222f, -0.85826f);
        m_env.defaultYawDeg = 10.6914f;
        m_env.defaultPitchDeg = 11.2046f;
        f32 ry = glm::radians(m_env.defaultYawDeg);
        f32 rp = glm::radians(m_env.defaultPitchDeg);
        glm::vec3 fwd(std::cos(ry) * std::cos(rp), std::sin(rp), std::sin(ry) * std::cos(rp));
        m_env.defaultOrbitTarget = m_env.defaultCamPos + fwd * 11.8f;
        m_env.defaultFocalMm = 21.4223f;
        m_env.defaultFStop = withCurtains ? 2.22f : 2.38f;
        m_env.defaultFocusDist = 11.8f;
    }
    m_env.defaultShutterInv = ivyCamera ? 96.0f : (withCurtains ? 52.0f : 50.0f);
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;

    namespace fs = std::filesystem;
    std::vector<fs::path> mainCandidates = {
        "assets/intel_sponza/NewSponza_Main_glTF_003.gltf",
        "../assets/intel_sponza/NewSponza_Main_glTF_003.gltf",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/intel_sponza/NewSponza_Main_glTF_003.gltf",
        "assets/sponza/Sponza.gltf",
        "../assets/sponza/Sponza.gltf",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/sponza/Sponza.gltf"
    };

    fs::path foundMain;
    for (const auto& p : mainCandidates) {
        if (fs::exists(p)) {
            foundMain = p;
            break;
        }
    }

    if (foundMain.empty() || !loadGltfScene(foundMain.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f)) {
        AETHER_ERROR("Scene", "Intel 2022 Sponza glTF asset not found in assets/intel_sponza/ or assets/sponza/.");
    } else {
        if (withCurtains) {
            fs::path curtainsPath = foundMain.parent_path() / "NewSponza_Curtains_glTF.gltf";
            if (fs::exists(curtainsPath)) {
                loadGltfScene(curtainsPath.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f);
            }
        }
        if (withIvy) {
            fs::path ivyPath = foundMain.parent_path() / "NewSponza_IvyGrowth_glTF.gltf";
            if (!fs::exists(ivyPath)) {
                for (const auto& entry : fs::directory_iterator(foundMain.parent_path())) {
                    if (entry.path().extension() == ".gltf") {
                        std::string fn = entry.path().filename().string();
                        if (fn.find("Ivy") != std::string::npos || fn.find("ivy") != std::string::npos) {
                            ivyPath = entry.path();
                            break;
                        }
                    }
                }
            }
            if (fs::exists(ivyPath)) {
                loadGltfScene(ivyPath.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f);
            }
        }
    }

    // Dark matte exterior backstop behind the far-east wooden doorway (seals 1-px sky gap cleanly for both camera & sun shadow rays)
    {
        u32 blockerMesh = addMesh(procedural::createBox({0.20f, 2.80f, 2.80f}));
        u32 blockerMat = addMaterial(materials::makeMatte("SponzaDoorBlocker", {0.10f, 0.09f, 0.085f}, 0.96f));
        Entity blocker = m_registry.create();
        Transform btf{};
        btf.position = glm::vec3(19.85f, 1.80f, 0.03f);
        m_registry.emplace<Transform>(blocker, btf);
        m_registry.emplace<PrevTransform>(blocker, PrevTransform{btf.matrix()});
        m_registry.emplace<MeshRenderer>(blocker, MeshRenderer{blockerMesh, blockerMat, true, true});
    }

    // Camera location presets for quick navigation
    m_env.cameraPresets = {
        {"Courtyard Hero",    m_env.defaultCamPos, m_env.defaultOrbitTarget, m_env.defaultFocalMm, m_env.defaultFStop},
        {"2nd-Floor Balcony", { 4.2f, 6.85f, -5.05f}, {-3.5f, 6.50f, -5.05f}, 24.0f, 4.0f},
        {"Balcony Overlook",  { 5.0f, 6.90f, -3.55f}, {-2.0f, 2.20f,  2.20f}, 24.0f, 4.0f},
        {"Ivy & Lion Relief", {-1.65f, 18.73f, -3.30f}, {-6.8f, 12.2f, 1.5f}, 38.0f, 4.5f},
        {"Curtains Close-Up", {-3.2f, 2.15f, -0.40f}, { 2.8f, 2.40f,  3.20f}, 32.0f, 2.8f},
    };

    // Physics floor plane collider at y = 0 so Play projectiles bounce across Sponza's marble courtyard
    {
        Entity physFloor = m_registry.create();
        Transform tf{};
        m_registry.emplace<Transform>(physFloor, tf);
        Collider col{};
        col.shape = ColliderShape::Plane;
        col.planeNormal = {0.0f, 1.0f, 0.0f};
        col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{};
        rb.isStatic = true;
        rb.invMass = 0.0f;
        rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildJungleRuins() {
    // Official Intel kloppenheim_06_puresky HDRI dome (elevated morning sun clearing right canopy onto pyramid tiers)
    m_env.defaultRenderScale = 0.86f;
    m_env.envMapPath = "assets/intel_jungle_ruins/USD/kloppenheim_06_puresky_8k.hdr";
    m_env.envMapIntensity = 12000.0f;
    m_env.envMapRotationDeg = -55.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.86f, 0.25f, 0.26f));
    m_env.sunIntensity = 520000.0f;
    m_env.sunColor = glm::vec3(1.0f, 0.85f, 0.62f);
    m_env.skyTurbidity = 1.6f;
    m_env.skyExposure = 1.0f;
    m_env.fogDensity = 0.0055f;
    m_env.fogHeightFalloff = 0.08f;
    m_env.godRayStrength = 0.85f;
    m_env.hgG = 0.76f;
    m_env.exposureEV100 = 15.0f;

    // Official USD defaultCam origin (0, 1.385, 0), tight lock vs Cycles
    m_env.defaultCamPos = glm::vec3(0.0f, 1.385f, 0.0f);
    glm::vec3 dir = glm::normalize(glm::vec3(-0.624f, -0.098f, -0.781f));
    m_env.defaultOrbitTarget = m_env.defaultCamPos + dir * 48.0f;
    m_env.defaultYawDeg = glm::degrees(std::atan2(dir.z, dir.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(dir.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 36.27f;
    m_env.defaultFStop = 16.0f;
    m_env.defaultFocusDist = 48.0f;
    m_env.defaultShutterInv = 128.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;

    namespace fs = std::filesystem;
    std::vector<fs::path> candidates = {
        "assets/intel_jungle_ruins/JungleRuins.gltf",
        "../assets/intel_jungle_ruins/JungleRuins.gltf",
        fs::path(AETHER_SHADER_DIR).parent_path() / "assets/intel_jungle_ruins/JungleRuins.gltf"
    };

    fs::path found;
    for (const auto& p : candidates) {
        if (fs::exists(p)) {
            found = p;
            break;
        }
    }

    if (found.empty() || !loadGltfScene(found.string(), *this, {0.0f, 0.0f, 0.0f}, 1.0f)) {
        AETHER_ERROR("Scene", "Intel Jungle Ruins glTF asset not found in assets/intel_jungle_ruins/JungleRuins.gltf.");
    }

    m_env.cameraPresets = {
        {"Pyramid Approach", m_env.defaultCamPos, m_env.defaultOrbitTarget, m_env.defaultFocalMm, 16.0f},
        {"Temple Steps",     {-11.5f, -1.4f, -12.0f}, {-22.0f, 4.5f, -24.0f}, 30.0f, 8.0f},
        {"Canopy Overlook",  {  4.0f,  7.5f,   3.5f}, {-18.0f, 2.0f, -20.0f}, 28.0f, 11.0f},
    };

    // Physics floor plane collider at y = 0 for Play mode projectiles
    {
        Entity physFloor = m_registry.create();
        Transform tf{};
        m_registry.emplace<Transform>(physFloor, tf);
        Collider col{};
        col.shape = ColliderShape::Plane;
        col.planeNormal = {0.0f, 1.0f, 0.0f};
        col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{};
        rb.isStatic = true;
        rb.invMass = 0.0f;
        rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildSpectrocityGems() {
    // Spectrocity Spectral Gemstones Studio: dark velvet/obsidian jewelry stage + pinpoint softboxes for intense dispersion fire & caustics
    m_env.defaultRenderScale = 0.67f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.30f, 0.90f, 0.30f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 10.6f;

    m_env.defaultCamPos = glm::vec3(0.0f, 0.78f, 2.38f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 0.24f, 0.04f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 42.0f;
    m_env.defaultFStop = 5.6f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);

    // Studio cyclorama & luxury jewelry pedestal materials
    u32 studioFloorMat = addMaterial(materials::makeClearcoat("ObsidianVelvetStage", {0.018f, 0.019f, 0.024f}, 0.26f, 0.65f, 0.14f));
    u32 plinthMat      = addMaterial(materials::makeClearcoat("BrushedObsidianPlinth", {0.024f, 0.026f, 0.032f}, 0.20f, 0.85f, 0.06f));
    u32 goldRingMat    = addMaterial(materials::makeMetal("JewelryGoldTrim", {0.96f, 0.78f, 0.42f}, 0.14f));
    u32 softboxWarmMat = addMaterial(materials::makeEmissive("GemKeySoftbox",   {1.00f, 0.98f, 0.94f}, 18000.0f));
    u32 softboxCoolMat = addMaterial(materials::makeEmissive("GemRimSoftbox",   {0.84f, 0.92f, 1.00f}, 14000.0f));
    u32 sparkStripMat  = addMaterial(materials::makeEmissive("GemSparkleStrip", {1.00f, 1.00f, 1.00f}, 42000.0f));

    // Spectrocity physical mineralogical presets (exact IOR, Cauchy dispersion & Beer-Lambert absorption)
    u32 diamondMat    = addMaterial(materials::makeGlass("SpectroDiamond",    {1.00f, 1.00f, 1.00f}, 0.006f, 2.417f, {0.02f, 0.02f, 0.02f}, 0.044f));
    u32 moissaniteMat = addMaterial(materials::makeGlass("SpectroMoissanite", {0.99f, 1.00f, 1.00f}, 0.006f, 2.650f, {0.03f, 0.02f, 0.02f}, 0.104f));
    u32 emeraldMat    = addMaterial(materials::makeGlass("SpectroEmerald",    {0.88f, 1.00f, 0.92f}, 0.010f, 1.570f, {6.50f, 0.45f, 4.20f}, 0.014f));
    u32 rubyMat       = addMaterial(materials::makeGlass("SpectroRuby",       {1.00f, 0.86f, 0.88f}, 0.008f, 1.770f, {0.35f, 7.20f, 5.40f}, 0.018f));
    u32 sapphireMat   = addMaterial(materials::makeGlass("SpectroSapphire",   {0.86f, 0.92f, 1.00f}, 0.008f, 1.770f, {6.80f, 3.40f, 0.30f}, 0.018f));
    u32 amethystMat   = addMaterial(materials::makeGlass("SpectroAmethyst",   {0.96f, 0.88f, 1.00f}, 0.010f, 1.544f, {2.10f, 5.40f, 1.25f}, 0.013f));
    u32 topazMat      = addMaterial(materials::makeGlass("SpectroTopaz",      {1.00f, 0.95f, 0.84f}, 0.008f, 1.620f, {0.40f, 1.45f, 5.20f}, 0.014f));

    auto placeMesh = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}, bool castShadow = true) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = sc;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
    };

    // Seamless dark studio cyclorama backdrop
    u32 backdropMesh = addMesh(procedural::createCurvedBackdrop(10.0f, 9.0f, 4.5f, 2.2f));
    placeMesh(backdropMesh, studioFloorMat, {0.0f, 0.0f, -0.8f});

    // Overhead & flanking photographic softboxes + pinpoint sparkle strips (drive crisp facet flashes & fire)
    u32 lightPanelMesh = addMesh(procedural::createSubdividedPlane(1.0f, 1.0f, 1, 1));
    placeMesh(lightPanelMesh, softboxWarmMat, { 0.0f, 2.35f,  0.25f}, { 180.0f,   0.0f,  0.0f}, {2.6f, 1.0f, 1.4f}, false);
    placeMesh(lightPanelMesh, softboxCoolMat, {-2.1f, 1.35f,  0.40f}, { 125.0f,  60.0f,  0.0f}, {1.6f, 1.0f, 0.8f}, false);
    placeMesh(lightPanelMesh, softboxWarmMat, { 2.1f, 1.35f,  0.40f}, { 125.0f, -60.0f,  0.0f}, {1.6f, 1.0f, 0.8f}, false);
    // High-contrast pinpoint sparkle strips overhead for intense diamond & moissanite fire
    placeMesh(lightPanelMesh, sparkStripMat,  {-0.85f, 1.95f,  0.95f}, { 150.0f,  25.0f, 0.0f}, {0.22f, 1.0f, 0.22f}, false);
    placeMesh(lightPanelMesh, sparkStripMat,  { 0.85f, 1.95f,  0.95f}, { 150.0f, -25.0f, 0.0f}, {0.22f, 1.0f, 0.22f}, false);
    placeMesh(lightPanelMesh, sparkStripMat,  { 0.00f, 1.65f, -1.15f}, { 130.0f, 180.0f, 0.0f}, {1.80f, 1.0f, 0.14f}, false);

    // Crisp studio accent spotlights for dramatic dispersive sparkle & floor caustics
    addSpotLight({-1.1f, 2.1f,  1.2f}, glm::normalize(glm::vec3(0.0f, 0.22f, 0.0f) - glm::vec3(-1.1f, 2.1f, 1.2f)), {1.0f, 0.97f, 0.92f}, 18000.0f, 18.0f, 36.0f, 0.03f, 12.0f);
    addSpotLight({ 1.2f, 2.0f,  1.0f}, glm::normalize(glm::vec3(0.0f, 0.22f, 0.0f) - glm::vec3( 1.2f, 2.0f, 1.0f)), {0.88f, 0.94f, 1.0f}, 14000.0f, 18.0f, 36.0f, 0.03f, 12.0f);

    // Procedural faceted gem meshes
    u32 brilliantMesh = addMesh(procedural::createBrilliantCutGem(0.16f));
    u32 emeraldMesh   = addMesh(procedural::createEmeraldCutGem(0.14f));
    u32 cushionMesh   = addMesh(procedural::createCushionCutGem(0.14f));
    u32 pearMesh      = addMesh(procedural::createPearCutGem(0.14f));
    u32 princessMesh  = addMesh(procedural::createPrincessCutGem(0.135f));

    u32 plinthTallMesh = addMesh(procedural::createBeveledBox({0.20f, 0.10f, 0.20f}, 0.012f, 3));
    u32 plinthMedMesh  = addMesh(procedural::createBeveledBox({0.17f, 0.065f, 0.17f}, 0.010f, 3));
    u32 plinthLowMesh  = addMesh(procedural::createBeveledBox({0.16f, 0.045f, 0.16f}, 0.008f, 3));
    u32 trimRingMesh   = addMesh(procedural::createBeveledBox({0.18f, 0.006f, 0.18f}, 0.002f, 2));

    struct GemSlot {
        const char* name;
        u32 mesh;
        u32 mat;
        glm::vec3 pos;
        f32 plinthH;
        u32 plinthMesh;
        glm::vec3 rotDeg;
        f32 scale;
    };
    std::vector<GemSlot> gems = {
        {"Diamond (Round Brilliant)",  brilliantMesh, diamondMat,    { 0.00f, 0.0f,  0.00f}, 0.20f, plinthTallMesh, {18.0f,  12.0f,  0.0f}, 1.12f},
        {"Moissanite (High Fire)",     brilliantMesh, moissaniteMat, {-0.46f, 0.0f,  0.14f}, 0.13f, plinthMedMesh,  {22.0f, -24.0f,  8.0f}, 0.96f},
        {"Colombian Emerald (Step)",   emeraldMesh,   emeraldMat,    { 0.46f, 0.0f,  0.14f}, 0.13f, plinthMedMesh,  {20.0f,  26.0f, -6.0f}, 1.00f},
        {"Pigeon-Blood Ruby (Cushion)",cushionMesh,   rubyMat,       {-0.86f, 0.0f,  0.34f}, 0.09f, plinthLowMesh,  {24.0f, -35.0f,  6.0f}, 0.94f},
        {"Royal Sapphire (Pear)",      pearMesh,      sapphireMat,   { 0.86f, 0.0f,  0.34f}, 0.09f, plinthLowMesh,  {22.0f,  42.0f, -8.0f}, 0.96f},
        {"Amethyst (Princess Cut)",    princessMesh,  amethystMat,   {-0.42f, 0.0f, -0.38f}, 0.13f, plinthMedMesh,  {16.0f,  18.0f,  0.0f}, 0.92f},
        {"Imperial Topaz (Step Cut)",  emeraldMesh,   topazMat,      { 0.42f, 0.0f, -0.38f}, 0.13f, plinthMedMesh,  {16.0f, -22.0f,  0.0f}, 0.92f},
    };

    m_env.cameraPresets.push_back({"Full Collection", m_env.defaultCamPos, m_env.defaultOrbitTarget, 42.0f, 5.6f});
    for (const auto& g : gems) {
        // Pedestal + gold trim accent
        placeMesh(g.plinthMesh, plinthMat, {g.pos.x, g.plinthH * 0.5f, g.pos.z});
        placeMesh(trimRingMesh, goldRingMat, {g.pos.x, g.plinthH + 0.004f, g.pos.z}, {0.0f, 0.0f, 0.0f},
                  {g.plinthH > 0.15f ? 1.08f : 0.92f, 1.0f, g.plinthH > 0.15f ? 1.08f : 0.92f});
        // Rest gem culet kissing the pedestal with a subtle tilt so crown facets flash straight into camera
        glm::vec3 gemPos(g.pos.x, g.plinthH + 0.012f, g.pos.z);
        placeMesh(g.mesh, g.mat, gemPos, g.rotDeg, glm::vec3(g.scale));

        glm::vec3 center = gemPos + glm::vec3(0.0f, 0.11f * g.scale, 0.0f);
        m_env.cameraPresets.push_back({
            g.name,
            center + glm::vec3(0.18f, 0.24f, 0.56f),
            center,
            68.0f,
            4.0f
        });
    }

    // Physics floor plane collider
    {
        Entity physFloor = m_registry.create();
        m_registry.emplace<Transform>(physFloor, Transform{});
        Collider col{}; col.shape = ColliderShape::Plane; col.planeNormal = {0,1,0}; col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{}; rb.isStatic = true; rb.invMass = 0.0f; rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildFirearmsStudio() {
    // CYBR-Geo Dark Armory Photographic Studio: all modeled firearms & optics at 1:1 physical meters with strip softboxes
    m_env.defaultRenderScale = 0.67f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.25f, 0.92f, 0.28f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 10.8f;

    m_env.defaultCamPos = glm::vec3(0.22f, 1.48f, 3.10f);
    m_env.defaultOrbitTarget = glm::vec3(0.22f, 0.94f, 0.02f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 36.0f;
    m_env.defaultFStop = 5.6f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);

    // Dark-graphite armory studio materials
    u32 studioCyMat    = addMaterial(materials::makeMatte("DarkGraphiteCyclorama", {0.018f, 0.020f, 0.024f}, 0.68f));
    u32 benchTopMat    = addMaterial(materials::makeClearcoat("MachinedSlateBench", {0.032f, 0.034f, 0.040f}, 0.32f, 0.50f, 0.12f));
    u32 standMetalMat  = addMaterial(materials::makeMetal("AnodizedRiserSteel", {0.14f, 0.15f, 0.17f}, 0.28f));
    u32 keySoftboxMat  = addMaterial(materials::makeEmissive("ArmoryOverheadKey", {1.00f, 0.97f, 0.93f}, 14500.0f));
    u32 flankSoftMat   = addMaterial(materials::makeEmissive("ArmoryFlankStrip",  {0.90f, 0.94f, 1.00f}, 9500.0f));
    u32 rimAmberMat    = addMaterial(materials::makeEmissive("ArmoryRimAccent",   {1.00f, 0.86f, 0.72f}, 11000.0f));

    auto placeMesh = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}, bool castShadow = true) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = sc;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
    };

    // Seamless dark cyclorama + armory exhibition workbench (top surface y = 0.80 m)
    u32 cyMesh = addMesh(procedural::createCurvedBackdrop(12.0f, 10.0f, 5.2f, 2.4f));
    placeMesh(cyMesh, studioCyMat, {0.0f, 0.0f, -1.2f});

    const f32 tableTopY = 0.80f;
    u32 tableMesh = addMesh(procedural::createBeveledBox({2.20f, tableTopY * 0.5f, 0.64f}, 0.015f, 3));
    placeMesh(tableMesh, benchTopMat, {0.22f, tableTopY * 0.5f, 0.0f});

    // Machined display riser pads
    u32 padWideMesh = addMesh(procedural::createBeveledBox({0.46f, 0.014f, 0.13f}, 0.004f, 2));
    u32 padShotMesh = addMesh(procedural::createBeveledBox({0.58f, 0.014f, 0.13f}, 0.004f, 2));
    u32 padSmallMesh= addMesh(procedural::createBeveledBox({0.16f, 0.014f, 0.11f}, 0.004f, 2));
    const f32 padTopY = tableTopY + 0.028f;

    // Overhead & flank photographic softboxes (illuminate flat anodized receivers, slides & rails crisply)
    u32 panelMesh = addMesh(procedural::createSubdividedPlane(1.0f, 1.0f, 1, 1));
    placeMesh(panelMesh, keySoftboxMat, { 0.2f, 2.95f,  0.35f}, { 180.0f,   0.0f,  0.0f}, {4.8f, 1.0f, 1.4f}, false);
    placeMesh(panelMesh, flankSoftMat,  { 0.2f, 1.65f,  4.60f}, {  96.0f, 180.0f,  0.0f}, {4.4f, 1.0f, 0.8f}, false);
    placeMesh(panelMesh, rimAmberMat,   {-2.8f, 1.70f, -0.40f}, { 115.0f,  75.0f,  0.0f}, {2.0f, 1.0f, 0.8f}, false);
    placeMesh(panelMesh, flankSoftMat,  { 2.8f, 1.70f, -0.40f}, { 115.0f, -75.0f,  0.0f}, {2.0f, 1.0f, 0.8f}, false);
    placeMesh(panelMesh, rimAmberMat,   { 0.0f, 2.05f, -1.85f}, { 125.0f,   0.0f,  0.0f}, {4.2f, 1.0f, 0.45f}, false);

    // Optional studio HDRI if available locally (gracefully skipped if absent)
    namespace fs = std::filesystem;
    const std::vector<fs::path> hdrCands = {
        "assets/studios/cybr_firearm_studio_dark_v3.hdr",
        "../cybr-geo/demo_outputs/cybr_2011_pistol/zorah_dark/_tmp_aether/cybr_firearm_studio_dark_v3.hdr",
        fs::path(AETHER_SHADER_DIR).parent_path().parent_path() / "cybr-geo/demo_outputs/cybr_2011_pistol/zorah_dark/_tmp_aether/cybr_firearm_studio_dark_v3.hdr"
    };
    for (const auto& hp : hdrCands) {
        if (fs::exists(hp)) {
            m_env.envMapPath = hp.string();
            m_env.envMapIntensity = 900.0f;
            m_env.envMapRotationDeg = 28.0f;
            break;
        }
    }

    auto resolveAsset = [](const std::string& relAsset, const std::string& relCybrGeo) -> fs::path {
        std::vector<fs::path> cands = {
            fs::path("assets/firearms") / relAsset,
            fs::path(AETHER_SHADER_DIR).parent_path() / "assets/firearms" / relAsset,
            fs::path(AETHER_SHADER_DIR).parent_path().parent_path() / "cybr-geo/demo_outputs" / relCybrGeo,
            fs::path("C:/Users/alexf/.gemini/antigravity/scratch/cybr-geo/demo_outputs") / relCybrGeo
        };
        for (const auto& c : cands) {
            if (fs::exists(c)) return c;
        }
        return {};
    };

    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;

    // 1. Center Hero: CYBR-MK18 Carbine (0.78 m long, minY = -0.204)
    glm::vec3 mk18Pos(-0.18f, padTopY + 0.204f, -0.04f);
    placeMesh(padWideMesh, standMetalMat, {-0.08f, tableTopY + 0.014f, -0.04f});
    if (auto p = resolveAsset("cybr_mk18_game_lod0.glb", "cybr_mk18_carbine/cybr_mk18_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(6.0f);
        loadGltfScene(p.string(), *this, mk18Pos, 1.0f, opt);
    }

    // 2. Right Bay: CYBR-M4 Tactical Shotgun (1.08 m long, minY = -0.129)
    glm::vec3 m4Pos(0.95f, padTopY + 0.129f, -0.08f);
    placeMesh(padShotMesh, standMetalMat, {1.14f, tableTopY + 0.014f, -0.08f}, {0.0f, -8.0f, 0.0f});
    if (auto p = resolveAsset("cybr_m4_game_lod0.glb", "cybr_m4_shotgun/cybr_m4_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(-8.0f);
        loadGltfScene(p.string(), *this, m4Pos, 1.0f, opt);
    }

    // 3. Left Foreground Bay: CYBR-2011 Competition Pistol (0.216 m long, minY = -0.133)
    glm::vec3 p2011Pos(-1.12f, padTopY + 0.133f, 0.12f);
    placeMesh(padSmallMesh, standMetalMat, {-1.04f, tableTopY + 0.014f, 0.12f}, {0.0f, 16.0f, 0.0f});
    if (auto p = resolveAsset("cybr_2011_game_lod0.glb", "cybr_2011_pistol/cybr_2011_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(16.0f);
        loadGltfScene(p.string(), *this, p2011Pos, 1.0f, opt);
    }

    // 4. Front-Left Optics Pad: CYBR-Holo Optic & CYBR-Optic Mk4
    glm::vec3 holoPos(-0.46f, padTopY + 0.002f, 0.34f);
    glm::vec3 mk4Pos ( 0.16f, padTopY - 0.012f, 0.34f);
    placeMesh(padSmallMesh, standMetalMat, {-0.38f, tableTopY + 0.014f, 0.34f}, {0.0f,  12.0f, 0.0f});
    placeMesh(padSmallMesh, standMetalMat, { 0.20f, tableTopY + 0.014f, 0.34f}, {0.0f, -12.0f, 0.0f});
    if (auto p = resolveAsset("cybr_holo_game_lod0.glb", "cybr_holo_optic/cybr_holo_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(12.0f);
        loadGltfScene(p.string(), *this, holoPos, 1.0f, opt);
    }
    if (auto p = resolveAsset("cybr_optic_game_lod0.glb", "cybr_optic_mk4/cybr_optic_game_lod0.glb"); !p.empty()) {
        opt.yawRad = glm::radians(-12.0f);
        loadGltfScene(p.string(), *this, mk4Pos, 1.0f, opt);
    }

    // Per-weapon macro & hero camera presets
    m_env.cameraPresets = {
        {"Armory Overview",     { 0.22f, 1.48f, 3.10f}, { 0.22f, 0.94f,  0.02f}, 36.0f, 5.6f},
        {"MK18 Carbine Hero",   {-0.22f, 1.12f, 0.92f}, {-0.06f, 0.98f, -0.04f}, 55.0f, 5.6f},
        {"MK18 Receiver Macro", {-0.34f, 1.08f, 0.42f}, {-0.14f, 1.01f, -0.04f}, 75.0f, 4.0f},
        {"M4 Shotgun Hero",     { 1.25f, 1.14f, 1.12f}, { 1.14f, 0.94f, -0.08f}, 55.0f, 5.6f},
        {"2011 Pistol Hero",    {-1.08f, 1.04f, 0.56f}, {-1.04f, 0.94f,  0.12f}, 65.0f, 4.5f},
        {"2011 Slide Detail",   {-0.82f, 1.06f, 0.36f}, {-1.04f, 0.97f,  0.12f}, 85.0f, 4.0f},
        {"Optics Showcase",     {-0.10f, 1.04f, 0.94f}, {-0.10f, 0.87f,  0.34f}, 60.0f, 4.5f},
    };

    // Physics floor collider
    {
        Entity physFloor = m_registry.create();
        m_registry.emplace<Transform>(physFloor, Transform{});
        Collider col{}; col.shape = ColliderShape::Plane; col.planeNormal = {0,1,0}; col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{}; rb.isStatic = true; rb.invMass = 0.0f; rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
}

void Scene::buildAutomotiveShowroom() {
    // Grand 5-Car Luxury Automotive Studio Showroom with dedicated overhead softboxes & per-car camera presets
    m_env.defaultRenderScale = 0.60f;
    m_env.envMapPath.clear();
    m_env.envMapIntensity = 0.0f;
    m_env.sunDir = glm::normalize(glm::vec3(0.35f, 0.85f, 0.38f));
    m_env.sunIntensity = 0.0f;
    m_env.skyExposure = 0.0f;
    m_env.fogDensity = 0.0f;
    m_env.godRayStrength = 0.0f;
    m_env.exposureEV100 = 10.6f;

    m_env.defaultCamPos = glm::vec3(0.0f, 4.65f, 20.8f);
    m_env.defaultOrbitTarget = glm::vec3(0.0f, 0.95f, -0.4f);
    glm::vec3 defFwd = glm::normalize(m_env.defaultOrbitTarget - m_env.defaultCamPos);
    m_env.defaultYawDeg = glm::degrees(std::atan2(defFwd.z, defFwd.x));
    m_env.defaultPitchDeg = glm::degrees(std::asin(std::clamp(defFwd.y, -0.99f, 0.99f)));
    m_env.defaultFocalMm = 28.0f;
    m_env.defaultFStop = 5.6f;
    m_env.defaultShutterInv = 125.0f;
    m_env.defaultISO = 100.0f;
    m_env.defaultExpComp = 0.0f;
    m_env.defaultFocusDist = glm::length(m_env.defaultOrbitTarget - m_env.defaultCamPos);

    // Showroom architecture materials (satin dark concrete floor reflects car silhouettes & lightbanks crisply)
    u32 studioFloorMat = addMaterial(materials::makeClearcoat("ShowroomSatinConcrete", {0.068f, 0.072f, 0.078f}, 0.34f, 0.55f, 0.16f));
    u32 wallMat        = addMaterial(materials::makeMatte("ShowroomMatteWall", {0.085f, 0.088f, 0.095f}, 0.82f));
    u32 lightBankMat   = addMaterial(materials::makeEmissive("OverheadLightBank", {0.99f, 0.98f, 0.96f}, 18500.0f));
    u32 fillWallMat    = addMaterial(materials::makeEmissive("SideStudioFill",    {0.92f, 0.95f, 1.00f}, 6200.0f));
    u32 rimStripMat    = addMaterial(materials::makeEmissive("BackAccentRibbon",  {1.00f, 0.94f, 0.86f}, 7500.0f));
    u32 bayPadMat      = addMaterial(materials::makeClearcoat("ShowroomBayTrim",  {0.032f, 0.035f, 0.042f}, 0.24f, 0.80f, 0.08f));

    auto placeMesh = [&](u32 meshId, u32 matId, glm::vec3 pos, glm::vec3 rotDeg = {0,0,0}, glm::vec3 sc = {1,1,1}, bool castShadow = true) {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = pos;
        tf.rotation = glm::quat(glm::radians(rotDeg));
        tf.scale = sc;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{meshId, matId, true, castShadow});
    };

    // Grand curved cyclorama (46m wide x 34m deep, 12m tall)
    u32 backdropMesh = addMesh(procedural::createCurvedBackdrop(46.0f, 34.0f, 12.0f, 6.0f));
    placeMesh(backdropMesh, studioFloorMat, {0.0f, 0.0f, -2.5f});

    // Side & ceiling matte enclosure walls so reflections stay clean dark-studio photographic
    u32 sideWallMesh = addMesh(procedural::createBox({0.25f, 6.5f, 20.0f}));
    placeMesh(sideWallMesh, wallMat, {-23.0f, 6.5f, -1.0f});
    placeMesh(sideWallMesh, wallMat, { 23.0f, 6.5f, -1.0f});
    u32 ceilMesh = addMesh(procedural::createSubdividedPlane(46.0f, 38.0f, 1, 1));
    placeMesh(ceilMesh, wallMat, {0.0f, 11.5f, -1.0f}, {180.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, false);

    // Subtle side fill lightwalls & elevated rear ceiling cove (clean dark cyclorama behind all 5 cars)
    u32 lightPlaneMesh = addMesh(procedural::createSubdividedPlane(1.0f, 1.0f, 1, 1));
    placeMesh(lightPlaneMesh, fillWallMat, {-22.4f, 3.6f,  0.5f}, { 90.0f,  90.0f, 0.0f}, {18.0f, 1.0f, 3.2f}, false);
    placeMesh(lightPlaneMesh, fillWallMat, { 22.4f, 3.6f,  0.5f}, { 90.0f, -90.0f, 0.0f}, {18.0f, 1.0f, 3.2f}, false);
    placeMesh(lightPlaneMesh, rimStripMat, {  0.0f, 9.4f, -12.5f},{135.0f,   0.0f, 0.0f}, {32.0f, 1.0f, 1.6f}, false);

    // Optional studio HDRI for subtle upper-dome reflections if available locally
    namespace fs = std::filesystem;
    const std::vector<fs::path> hdrCands = {
        "assets/vehicles/studio.hdr",
        "C:/Users/alexf/Documents/ChatGPT/cybr/cybr-drive/assets/studio.hdr"
    };
    for (const auto& hp : hdrCands) {
        if (fs::exists(hp)) {
            m_env.envMapPath = hp.string();
            m_env.envMapIntensity = 650.0f;
            m_env.envMapRotationDeg = 0.0f;
            break;
        }
    }

    auto resolveCar = [](const std::string& localAsset, const std::string& workshopRel, const std::string& fallbackAbs = "") -> fs::path {
        std::vector<fs::path> cands = {
            fs::path("assets/vehicles") / localAsset,
            fs::path(AETHER_SHADER_DIR).parent_path() / "assets/vehicles" / localAsset,
            fs::path("C:/Users/alexf/Documents/ChatGPT/cybr/vehicle-workshop") / workshopRel
        };
        if (!fallbackAbs.empty()) cands.push_back(fs::path(fallbackAbs));
        for (const auto& c : cands) {
            if (fs::exists(c)) return c;
        }
        return {};
    };

    // Semicircular 5-car museum layout — all 5 vehicles face -X in native GLB space, so yaw = +90 deg points nose straight to +Z
    struct CarBay {
        const char* label;
        glm::vec3 pos;
        f32 yawDeg;          // yaw applied to GLB (+90 = nose facing +Z)
        f32 targetY;         // center height for camera orbit
        f32 heroDist;        // 3/4 orbit radius
        glm::vec3 cockpitCamLocal; // camera pos inside cockpit in car local frame (-X=front, +Y=up, +Z=right)
        glm::vec3 cockpitTgtLocal;
        bool hasCockpit;
    };

    // Generous ~5.8m bay spacing so user can freely orbit 360 deg around EVERY car cleanly
    const CarBay bays[5] = {
        {"Lancia Stratos",     {  0.0f, 0.0f, -3.4f},  78.0f, 0.62f, 4.7f, { 0.15f, 0.88f, -0.32f}, {-1.15f, 0.72f, -0.30f}, true },
        {"1969 Dodge Charger", { -5.8f, 0.0f, -1.6f}, 112.0f, 0.72f, 5.8f, { 0.35f, 1.06f, -0.38f}, {-1.10f, 0.88f, -0.34f}, true },
        {"Lotus Seven S2",     {  5.6f, 0.0f, -1.6f},  68.0f, 0.56f, 4.2f, { 0.48f, 0.92f,  0.26f}, {-0.85f, 0.68f,  0.22f}, true },
        {"2008 Toyota RAV4",   {-11.2f, 0.0f,  1.8f}, 130.0f, 0.86f, 5.5f, { 0.25f, 1.28f,  0.38f}, {-1.15f, 1.08f,  0.34f}, true },
        {"Citroen Type H Van", { 11.2f, 0.0f,  1.8f},  50.0f, 1.12f, 5.8f, {-0.55f, 1.62f, -0.40f}, {-1.85f, 1.38f, -0.36f}, false},
    };

    GltfImportOptions opt{};
    opt.authoredMaterialsOnly = true;

    // 1. Lancia Stratos (center hero — use clean whole-body/Stratos.glb or Fitted+Glazing)
    {
        opt.yawRad = glm::radians(bays[0].yawDeg);
        auto pFitted = resolveCar("stratos_fitted.glb", "stratos/construction/Fitted.glb");
        auto pGlaze  = resolveCar("stratos_glazing.glb", "stratos/construction/Glazing.glb");
        auto pWhole  = resolveCar("stratos.glb", "stratos/fitted.glb", "C:/Users/alexf/Documents/ChatGPT/cybr/stratos-master/whole-body/Stratos.glb");
        if (!pWhole.empty()) {
            loadGltfScene(pWhole.string(), *this, bays[0].pos + glm::vec3(0.0f, 0.004f, 0.0f), 1.0f, opt);
        } else if (!pFitted.empty()) {
            loadGltfScene(pFitted.string(), *this, bays[0].pos + glm::vec3(0.0f, 0.004f, 0.0f), 1.0f, opt);
            if (!pGlaze.empty()) loadGltfScene(pGlaze.string(), *this, bays[0].pos + glm::vec3(0.0f, 0.004f, 0.0f), 1.0f, opt);
        }
    }
    // 2. 1969 Dodge Charger R/T
    if (auto p = resolveCar("charger.glb", "charger/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[1].yawDeg);
        loadGltfScene(p.string(), *this, bays[1].pos, 1.0f, opt);
    }
    // 3. Lotus Seven Series 2
    if (auto p = resolveCar("seven.glb", "seven/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[2].yawDeg);
        loadGltfScene(p.string(), *this, bays[2].pos, 1.0f, opt);
    }
    // 4. 2008 Toyota RAV4 CV
    if (auto p = resolveCar("rav4.glb", "rav4/fitted.glb", "C:/Users/alexf/Documents/ChatGPT/cybr/cybr-drive/assets/rav4.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[3].yawDeg);
        loadGltfScene(p.string(), *this, bays[3].pos, 1.0f, opt);
    }
    // 5. Citroen Type H Van
    if (auto p = resolveCar("hvan.glb", "hvan/fitted.glb"); !p.empty()) {
        opt.yawRad = glm::radians(bays[4].yawDeg);
        loadGltfScene(p.string(), *this, bays[4].pos, 1.0f, opt);
    }

    // Dedicated overhead studio lightbank & circular turntable platform for EVERY car + exact car-relative camera presets!
    m_env.cameraPresets.push_back({"Showroom Overview", m_env.defaultCamPos, m_env.defaultOrbitTarget, 28.0f, 5.6f});

    for (const auto& bay : bays) {
        f32 rad = glm::radians(bay.yawDeg);
        glm::mat3 rotY(
            glm::vec3( std::cos(rad), 0.0f, -std::sin(rad)),
            glm::vec3( 0.0f,          1.0f,  0.0f),
            glm::vec3( std::sin(rad), 0.0f,  std::cos(rad))
        );
        // Dedicated overhead photographic softbox directly over this car bay (aligned with car roof!)
        placeMesh(lightPlaneMesh, lightBankMat, {bay.pos.x, 5.8f, bay.pos.z}, {180.0f, 90.0f - bay.yawDeg, 0.0f}, {2.8f, 1.0f, 5.8f}, false);

        glm::vec3 carFront = rotY * glm::vec3(-1.0f, 0.0f, 0.0f);
        glm::vec3 carRight = rotY * glm::vec3( 0.0f, 0.0f, 1.0f);
        glm::vec3 center   = bay.pos + glm::vec3(0.0f, bay.targetY, 0.0f);

        // Front 3/4 Hero preset
        glm::vec3 f34Dir = glm::normalize(carFront * 0.78f + carRight * 0.62f + glm::vec3(0.0f, 0.24f, 0.0f));
        m_env.cameraPresets.push_back({
            std::string(bay.label) + " — Front 3/4",
            center + f34Dir * bay.heroDist,
            center,
            45.0f,
            5.6f
        });
        // Rear 3/4 preset
        glm::vec3 r34Dir = glm::normalize(-carFront * 0.78f - carRight * 0.62f + glm::vec3(0.0f, 0.26f, 0.0f));
        m_env.cameraPresets.push_back({
            std::string(bay.label) + " — Rear 3/4",
            center + r34Dir * bay.heroDist,
            center,
            45.0f,
            5.6f
        });
        // Cockpit / Interior preset (for cars with modeled interiors)
        if (bay.hasCockpit) {
            m_env.cameraPresets.push_back({
                std::string(bay.label) + " — Cockpit",
                bay.pos + rotY * bay.cockpitCamLocal,
                bay.pos + rotY * bay.cockpitTgtLocal,
                28.0f,
                4.0f
            });
        }
    }

    // Physics floor plane collider
    {
        Entity physFloor = m_registry.create();
        m_registry.emplace<Transform>(physFloor, Transform{});
        Collider col{}; col.shape = ColliderShape::Plane; col.planeNormal = {0,1,0}; col.planeOffset = 0.0f;
        m_registry.emplace<Collider>(physFloor, col);
        RigidBody rb{}; rb.isStatic = true; rb.invMass = 0.0f; rb.invInertia = glm::vec3(0.0f);
        m_registry.emplace<RigidBody>(physFloor, rb);
    }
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

void Scene::spawnFireBrazierFixture(glm::vec3 floorPos, glm::vec3 color, f32 emissiveNits) {
    MaterialEntry ironMat{};
    ironMat.name = "WroughtIronBrazier";
    ironMat.gpu.baseColor = glm::vec4(0.08f, 0.075f, 0.072f, 1.0f);
    ironMat.gpu.roughness = 0.48f;
    ironMat.gpu.metallic = 0.88f;
    u32 ironId = addMaterial(ironMat);

    MaterialEntry coalMat{};
    coalMat.name = "GlowingEmbers";
    coalMat.gpu.baseColor = glm::vec4(color, 1.0f);
    coalMat.gpu.emissive = glm::vec4(color, emissiveNits);
    coalMat.gpu.roughness = 0.65f;
    u32 coalId = addMaterial(coalMat);

    // 1. Heavy grounded wrought-iron pedestal base (y = 0.0 .. 0.18 m)
    u32 baseMesh = addMesh(procedural::createSculptureStand(0.32f, 0.18f));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos;
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{baseMesh, ironId, true, true});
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
    }
    // 3. Wide wrought-iron fire bowl (y = 0.92 .. 1.18 m)
    u32 bowlMesh = addMesh(procedural::createSculptureStand(0.34f, 0.24f));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glm::vec3(0.0f, 1.16f, 0.0f);
        tf.rotation = glm::angleAxis(glm::pi<f32>(), glm::vec3(1.0f, 0.0f, 0.0f));
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{bowlMesh, ironId, true, true});
    }
    // 4. Glowing bed of molten coals & flame core sitting cleanly inside the iron bowl (castShadows=false)
    u32 emberMesh = addMesh(procedural::createUVSphere(0.24f, 24, 14));
    {
        Entity e = m_registry.create();
        Transform tf{};
        tf.position = floorPos + glm::vec3(0.0f, 1.14f, 0.0f);
        tf.scale = glm::vec3(1.0f, 0.42f, 1.0f);
        m_registry.emplace<Transform>(e, tf);
        m_registry.emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{emberMesh, coalId, true, false});
    }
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
    }
    fx.lens = m_registry.create();
    {
        Transform tf{};
        tf.position = pos;
        m_registry.emplace<Transform>(fx.lens, tf);
        m_registry.emplace<PrevTransform>(fx.lens, PrevTransform{tf.matrix()});
        m_registry.emplace<MeshRenderer>(fx.lens, MeshRenderer{coreMesh, glassId, true, false});
    }
    return fx;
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
