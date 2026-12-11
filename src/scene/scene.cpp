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
    ++m_clearVersion;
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

void Scene::rebuildEmissiveLights() {
    m_emissiveTris.clear();
    m_totalEmissivePower = 0.0f;

    m_registry.each<MeshRenderer>([&](Entity e, const MeshRenderer& mr) {
        if (!mr.visible || mr.meshId >= m_meshes.size() || mr.materialId >= m_materials.size()) return;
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

    m_glassBallMat     = addMaterial(materials::makeGlass("CrystalProjectile",  {0.99f, 0.995f, 0.995f}, 0.008f, 1.50f, {0.015f, 0.006f, 0.010f}, 0.028f));
    m_emeraldGlassMat  = addMaterial(materials::makeGlass("EmeraldGlassBall",   {0.88f, 0.995f, 0.92f},  0.010f, 1.52f, {0.28f,  0.03f,  0.20f},  0.030f));
    m_sapphireGlassMat = addMaterial(materials::makeGlass("SapphireGlassBall",  {0.88f, 0.94f,  0.995f}, 0.010f, 1.54f, {0.26f,  0.10f,  0.02f},  0.032f));
    m_amberGlassMat    = addMaterial(materials::makeGlass("AmberGlassBall",     {0.995f, 0.94f, 0.84f},  0.012f, 1.50f, {0.02f,  0.14f,  0.34f},  0.028f));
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
    else if (id == ShowcaseSceneId::MotionSandbox) buildMotionSandbox();
    else buildSponza(true, true, false);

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

    MaterialEntry coalMat{};
    coalMat.name = "BrazierCharredCoals";
    coalMat.gpu.baseColor = glm::vec4(0.008f, 0.007f, 0.007f, 1.0f);
    coalMat.gpu.emissive = glm::vec4(color, emissiveNits * 0.72f);
    coalMat.gpu.roughness = 0.97f;
    coalMat.gpu.metallic = 0.0f;
    coalMat.gpu.ior = 1.08f; // low F0 matte soot kills plastic grazing glare on charred firewood!
    coalMat.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::CharredCoals);
    coalMat.gpu.proceduralScale = 3.2f;
    coalMat.gpu.normalStrength = 1.6f;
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
    // 4. Organically sculpted gnarled charred firewood branches + heaped irregular glowing charcoal bed!
    u32 logMeshA = addMesh(createCharredFirewoodLog(0.042f, 0.38f, 11u));
    u32 logMeshB = addMesh(createCharredFirewoodLog(0.036f, 0.34f, 29u));
    u32 logMeshC = addMesh(createCharredFirewoodLog(0.032f, 0.30f, 47u));
    u32 coalMeshA = addMesh(createCharcoalChunk(0.068f, 7u));
    u32 coalMeshB = addMesh(createCharcoalChunk(0.052f, 19u));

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
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{logMeshes[li], coalId, true, false});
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
        m_registry.emplace<MeshRenderer>(e, MeshRenderer{(ci % 2 == 0) ? coalMeshA : coalMeshB, coalId, true, false});
        m_fixtureEntities.push_back(e);
    }
    // Pair every iron brazier with a true 3D volumetric fluid fire + billowing smoke plume + GPU ballistic spark emitter!
    addParticleEmitter(floorPos + glm::vec3(0.0f, 1.16f, 0.0f), 0.21f, color, std::max(1400.0f, emissiveNits * 0.45f), 0.0f, 1.05f, 0.65f, 1.0f, 1.25f);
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
    m_particleEmitters.clear();
    if (m_fixtureEntities.empty()) return;
    for (Entity e : m_fixtureEntities) {
        m_registry.destroy(e);
    }
    m_fixtureEntities.clear();
    rebuildEmissiveLights();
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
