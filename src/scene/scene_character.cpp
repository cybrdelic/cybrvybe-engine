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
    const bool record=propFrame==0 || group.lastHistoryFrame!=propFrame;
    group.lastHistoryFrame=propFrame;
    group.rootMatrix = rootMatrix;
    group.visible = visible;
    auto* tfPool = m_registry.components<Transform>();
    if (!tfPool) return;
    auto* prevPool = m_registry.components<PrevTransform>();
    auto* mrPool = m_registry.components<MeshRenderer>();
    auto* dynPool = m_registry.components<DynamicTransform>();
    for (const auto& entry : group.entries) {
        Entity e = entry.entity;
        if (!tfPool->has(e)) continue;
        if (!dynPool || !dynPool->has(e)) {
            m_registry.emplace<DynamicTransform>(e, DynamicTransform{});
            dynPool = m_registry.components<DynamicTransform>();
        }
        auto& tf = tfPool->get(e);
        glm::mat4 world = rootMatrix * entry.localMatrix;
        if(visible && group.animationWeight>0)
            world[3]+=rootMatrix*glm::vec4(entry.animationOffset*group.animationWeight,0);
        if ((record || !updatePrevTransform) && prevPool && prevPool->has(e)) {
            if (updatePrevTransform) {
                prevPool->get(e).matrix = tf.matrix();
            } else {
                prevPool->get(e).matrix = world;
            }
        }
        decomposeMatrixToTransform(world, tf);
        if (mrPool && mrPool->has(e)) {
            mrPool->get(e).visible = visible;
        }
    }
}

namespace {
glm::mat4 evalInteractiveDoorRoot(const Scene::InteractiveDoor& d) {
    if (d.kind == Scene::DoorKind::Sliding) {
        return glm::translate(glm::mat4(1.0f), d.pivotWorld + d.slideDeltaWorld * d.open01);
    }
    const f32 ang = d.maxOpenAngleRad * d.open01;
    return glm::translate(glm::mat4(1.0f), d.pivotWorld)
         * glm::rotate(glm::mat4(1.0f), ang, d.hingeAxis);
}

glm::mat4 leafCollider(const Scene::InteractiveDoor& d,const glm::mat4& root){
    const auto centered=glm::translate(root,d.colliderLocalCenter);
    return d.colliderYaw==0.f ? centered : glm::rotate(centered,d.colliderYaw,glm::vec3(0,1,0));
}

void refreshInteractiveDoorCollider(Scene::InteractiveDoor& d) {
    d.currentRoot = evalInteractiveDoorRoot(d);
    d.currentColliderWorld = leafCollider(d,d.currentRoot);
    d.currentColliderInvWorld = glm::inverse(d.currentColliderWorld);
    if (glm::dot(d.interactAnchorLocal, d.interactAnchorLocal) > 1e-6f) {
        d.interactAnchorWorld = glm::vec3(d.currentRoot * glm::vec4(d.interactAnchorLocal, 1.0f));
    }
    glm::vec3 mn(std::numeric_limits<f32>::max());
    glm::vec3 mx(-std::numeric_limits<f32>::max());
    for (int c = 0; c < 8; ++c) {
        glm::vec3 corner(
            (c & 1) ? d.colliderHalfExtents.x : -d.colliderHalfExtents.x,
            (c & 2) ? d.colliderHalfExtents.y : -d.colliderHalfExtents.y,
            (c & 4) ? d.colliderHalfExtents.z : -d.colliderHalfExtents.z);
        glm::vec3 wc = glm::vec3(d.currentColliderWorld * glm::vec4(corner, 1.0f));
        mn = glm::min(mn, wc);
        mx = glm::max(mx, wc);
    }
    d.currentWorldMin = mn;
    d.currentWorldMax = mx;
}
} // namespace

u32 Scene::addInteractiveDoor(InteractiveDoor door) {
    const u32 idx = static_cast<u32>(m_interactiveDoors.size());
    refreshInteractiveDoorCollider(door);
    setDynamicPropTransform(door.prop, door.currentRoot, true, false);
    for (const auto& entry : door.prop.entries) {
        if (entry.entity != INVALID_ENTITY) m_interactiveDoorEntities.push_back(entry.entity);
    }
    m_interactiveDoors.push_back(std::move(door));
    return idx;
}

bool Scene::isInteractiveDoorEntity(Entity e) const {
    for (Entity de : m_interactiveDoorEntities) {
        if (de == e) return true;
    }
    return false;
}

static void swingAway(Scene::InteractiveDoor& d, glm::vec3 direction) {
    if (d.kind!=Scene::DoorKind::Hinged || d.open01>.001f) return;
    const auto tangent=glm::cross(d.hingeAxis,d.colliderLocalCenter);
    if (glm::dot(tangent,direction)*d.maxOpenAngleRad<0) d.maxOpenAngleRad=-d.maxOpenAngleRad;
}
void Scene::updateInteractiveDoors(f32 dt, bool forceSnap) {
    auto applyLeaf=[&](InteractiveDoor& d,bool history) {
        setDynamicPropTransform(d.prop,d.currentRoot,true,history);
        if(d.glassBroken && d.glassSubEntryIdx<d.prop.entries.size()){
            const Entity e=d.prop.entries[d.glassSubEntryIdx].entity;
            if(m_registry.has<MeshRenderer>(e)){
                auto& r=m_registry.get<MeshRenderer>(e);
                r.visible=r.primaryVisible=r.secondaryVisible=r.castShadows=false;
            }
        }
    };
    if (m_interactiveDoors.empty()) return;
    const f32 safeDt = std::clamp(dt, 0.0f, 0.05f);
    bool anyMoved = false;
    for (auto& d : m_interactiveDoors) {
        if (forceSnap) {
            d.open01 = std::clamp(d.target01, 0.0f, 1.0f);
            d.vel01 = 0.0f;
            d.moving = false;
            refreshInteractiveDoorCollider(d);
            applyLeaf(d,false);
            anyMoved = true;
            continue;
        }
        const f32 err = d.target01 - d.open01;
        if (std::abs(err) < 1e-4f && std::abs(d.vel01) < 1e-4f) {
            if (d.moving) {
                d.open01 = d.target01;
                d.vel01 = 0.0f;
                d.moving = false;
                refreshInteractiveDoorCollider(d);
                applyLeaf(d,true);
                anyMoved = true;
            }
            continue;
        }
        // Critically damped architectural door spring (smooth aluminum roller slide vs weighty wooden swing!)
        const f32 kSpring = (d.kind == DoorKind::Sliding) ? 34.0f : 28.0f;
        const f32 kDamp   = (d.kind == DoorKind::Sliding) ? 11.4f : 9.6f;
        const f32 acc = err * kSpring - d.vel01 * kDamp;
        d.vel01 += acc * safeDt;
        const float before=d.open01;
        d.open01 += d.vel01 * safeDt;
        if (d.open01 <= 0.0f) {
            d.open01 = 0.0f;
            if (d.vel01 < 0.0f) d.vel01 = -d.vel01 * 0.12f; // subtle cushioned latch stop
        } else if (d.open01 >= 1.f) {
            d.open01 = 1.f;
            if (d.vel01 > 0.0f) d.vel01 = -d.vel01 * 0.18f; // soft doorstop rebound
        }
        if (m_occupantRadius>0) {
            auto clearance=[&](){
                const auto local=glm::vec3(glm::inverse(leafCollider(d,evalInteractiveDoorRoot(d)))*glm::vec4(m_occupantChest,1));
                return leafDistance(local,d.colliderHalfExtents,d.paneOpening,d.glassBroken);
            };
            const float goal=d.open01;
            d.open01=before;
            float prev=clearance();
            const float travel=glm::length(d.slideDeltaWorld)+std::abs(d.maxOpenAngleRad)*
                (glm::length(d.colliderLocalCenter)+glm::length(d.colliderHalfExtents));
            const int steps=std::max(1,int(std::ceil(std::abs(goal-before)*travel/.025f)));
            for(int i=1;i<=steps;++i){
                float last=d.open01;
                d.open01=glm::mix(before,goal,float(i)/steps);
                float dist=clearance();
                if(dist<m_occupantRadius+.015f && dist<prev) {d.open01=last;d.vel01=0;break;}
                prev=dist;
            }
        }
        d.moving = true;
        refreshInteractiveDoorCollider(d);
        applyLeaf(d,true);
        anyMoved = true;
    }
    if (anyMoved) {
        // Visual-only bump: updates TLAS instance transforms in-place without triggering static physics BVH rebuild!
        bumpVisualVersion();
    }
}

i32 Scene::findNearestInteractiveDoor(glm::vec3 pos, glm::vec3 fwd, f32 maxDist) const {
    if (m_interactiveDoors.empty()) return -1;
    glm::vec3 eye = pos + glm::vec3(0.0f, 1.15f, 0.0f);
    glm::vec3 f = glm::length(fwd) > 1e-4f ? glm::normalize(fwd) : glm::vec3(0.0f, 0.0f, -1.0f);
    i32 bestIdx = -1;
    f32 bestScore = 1e9f;
    for (std::size_t i = 0; i < m_interactiveDoors.size(); ++i) {
        const auto& d = m_interactiveDoors[i];
        const glm::vec3 toD = d.interactAnchorWorld - eye;
        const f32 dy = std::abs(d.interactAnchorWorld.y - eye.y);
        if (dy > 1.65f) continue; // never grab upstairs balcony slider from ground floor!
        const f32 dist = glm::length(toD);
        if (dist > maxDist) continue;
        const f32 align = (dist > 0.25f) ? glm::dot(toD / dist, f) : 1.0f;
        if (dist > 1.05f && align < -0.15f) continue;
        const f32 score = dist - align * 0.65f;
        if (score < bestScore) {
            bestScore = score;
            bestIdx = static_cast<i32>(i);
        }
    }
    return bestIdx;
}

bool Scene::toggleInteractiveDoor(u32 doorIdx, bool& outIsSliding, bool& outOpening) {
    if (doorIdx >= m_interactiveDoors.size()) return false;
    auto& d = m_interactiveDoors[doorIdx];
    const bool opening = (d.target01 < 0.5f);
    if(opening && m_occupantRadius>0) swingAway(d,d.interactAnchorWorld-m_occupantChest);
    d.target01 = opening ? 1.0f : 0.0f;
    d.vel01 += opening ? 0.65f : -0.55f;
    d.moving = true;
    outIsSliding = (d.kind == DoorKind::Sliding);
    outOpening = opening;
    return true;
}

bool Scene::breachInteractiveDoor(u32 doorIdx, glm::vec3 impulseDir) {
    if (doorIdx >= m_interactiveDoors.size()) return false;
    auto& d = m_interactiveDoors[doorIdx];
    const bool wasClosed = (d.open01 < 0.65f);
    // Align door velocity with impact push direction (close if pushed from open side, breach open if pushed toward swing!)
    const f32 impLen = std::hypot(impulseDir.x, impulseDir.z);
    if (impLen > 1e-4f && d.kind == DoorKind::Hinged) {
        const glm::vec3 impDirXZ(impulseDir.x / impLen, 0.0f, impulseDir.z / impLen);
        swingAway(d,impDirXZ);
        // Breach open decisively; if already open past half, swing back or slam further open based on alignment
        d.target01 = wasClosed ? 1.0f : (glm::dot(impDirXZ, d.interactAnchorWorld - d.pivotWorld) >= 0.0f ? 1.0f : 0.0f);
    } else {
        d.target01 = 1.0f;
    }
    d.vel01 = (d.target01 > 0.5f) ? std::max(d.vel01, 4.6f) : std::min(d.vel01, -4.6f);
    d.moving = true;
    return wasClosed;
}

void Scene::pushInteractiveDoorsWithCapsule(glm::vec3 pos, glm::vec3 vel, f32 radius, glm::vec3 intentDir) {
    if (m_interactiveDoors.empty()) return;
    const f32 hSpeed = std::hypot(vel.x, vel.z);
    const f32 intentMag = std::hypot(intentDir.x, intentDir.z);
    // Use intended movement vector when player is pressing directly against a closed door (vel is 0 while blocked!)
    if (hSpeed < 0.25f && intentMag < 0.20f) return;
    const glm::vec3 pushVec = (intentMag >= 0.20f) ? glm::vec3(intentDir.x, 0.0f, intentDir.z) : glm::vec3(vel.x, 0.0f, vel.z);
    const glm::vec3 vDir = glm::normalize(pushVec);
    const f32 effSpd = std::max(hSpeed, intentMag * 2.2f);
    const glm::vec3 chest = pos + glm::vec3(0.0f, 0.95f, 0.0f);
    for (auto& d : m_interactiveDoors) {
        if (!d.pushable || d.target01 > 0.5f) continue;
        if (std::abs(d.interactAnchorWorld.y - chest.y) > 1.35f) continue;
        const glm::vec3 localP = glm::vec3(d.currentColliderInvWorld * glm::vec4(chest, 1.0f));
        const glm::vec3 pad = d.colliderHalfExtents + glm::vec3(radius + 0.18f, 0.18f, radius + 0.18f);
        if (std::abs(localP.x) <= pad.x && std::abs(localP.y) <= pad.y && std::abs(localP.z) <= pad.z) {
            if (d.glassBroken && leafDistance(localP,d.colliderHalfExtents,d.paneOpening,true)>radius+.015f) continue;
            const glm::vec3 toD = d.interactAnchorWorld - chest;
            if (glm::dot(glm::vec3(toD.x, 0.0f, toD.z), vDir) > -0.10f) {
                swingAway(d,vDir);
                d.target01 = 1.0f;
                d.vel01 = std::max(d.vel01, std::clamp(effSpd * 0.90f, 1.2f, 3.8f));
                d.moving = true;
            }
        }
    }
}

void Scene::setAllInteractiveDoorsOpen(bool open, bool instant) {
    for (auto& d : m_interactiveDoors) {
        d.target01 = open ? 1.0f : 0.0f;
        if (instant) d.open01 = d.target01;
        else d.moving = true;
    }
    updateInteractiveDoors(0.0f, instant);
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

void Scene::setCharacterFirstPerson(u32 skeletonId, bool fpHeadHidden) {
    auto isHeadOnlyMat = [&](u32 matId) -> bool {
        if (matId >= m_materials.size()) return false;
        const std::string& nm = m_materials[matId].name;
        return nm == "VitFace" || nm == "VitHair" || nm == "VitMouth" ||
               nm == "VitSclera" || nm == "VitIris" || nm == "VitEyeBack" ||
               nm == "VitCaruncle";
    };
    for (Entity e : m_registry.view<SkinnedMesh>()) {
        if (m_registry.get<SkinnedMesh>(e).skeletonId != skeletonId) continue;
        if (m_registry.has<MeshRenderer>(e)) {
            auto& mr = m_registry.get<MeshRenderer>(e);
            mr.visible = fpHeadHidden ? !isHeadOnlyMat(mr.materialId) : true;
        }
    }
    for (Entity e : m_registry.view<AnimatedNode>()) {
        if (m_registry.get<AnimatedNode>(e).skeletonId != skeletonId) continue;
        if (m_registry.has<MeshRenderer>(e)) {
            auto& mr = m_registry.get<MeshRenderer>(e);
            mr.visible = fpHeadHidden ? !isHeadOnlyMat(mr.materialId) : true;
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
    if (const char* envChar = aether::envCStr("AETHER_CHARACTER_GLTF"); envChar && envChar[0] != '\0') {
        charCands.emplace_back(envChar);
    }
    charCands.emplace_back("assets/characters/vitruvian_complete_pbr.gltf");
    charCands.push_back(fs::path(AETHER_SHADER_DIR).parent_path() / "assets/characters/vitruvian_complete_pbr.gltf");
    if (const char* userProf = aether::envCStr("USERPROFILE"); userProf && userProf[0] != '\0') {
        charCands.push_back(fs::path(userProf) / ".gemini/antigravity/brain/a85ae531-3b0d-45ab-8927-9425a309846a/scratch/vitruvian/vitruvian_complete_pbr.gltf");
    }
    for (const auto& cp : charCands) {
        if (fs::exists(cp)) {
            GltfImportOptions opt{};
            opt.yawRad = yawRad;
            opt.initialClipName = "Idle";
            const auto firstCharacterMesh = m_meshes.size();
            const auto firstCharacterMaterial = m_materials.size();
            if (loadGltfScene(cp.string(), *this, startPos, 1.0f, opt) && !m_skeletons.empty()) {
                // Existing static meshes (including "chair") already have immutable GPU buffers.
                // Only the newly imported character can acquire a dynamic hair stream.
                for (auto i = firstCharacterMesh; i < m_meshes.size(); ++i) {
                    auto& mesh = m_meshes[i];
                    std::string low = mesh.name;
                    for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                    if (low.find("hs_transfer") != std::string::npos || low.find("hair") != std::string::npos) {
                        mesh.dynamic = true;
                        mesh.gpuDirty = true;
                    }
                }
                // Bake exact bind-pose sole-height (r) and heel-to-toe (g) into VitShoes vertices so procedural midsole/tread/knit deforms 1:1 with every stride!
                for (Entity e : m_registry.view<MeshRenderer>()) {
                    const auto& mr = m_registry.get<MeshRenderer>(e);
                    if (mr.materialId < firstCharacterMaterial || mr.materialId >= m_materials.size()) continue;
                    if (m_materials[mr.materialId].name != "VitShoes" || mr.meshId >= m_meshes.size()) continue;
                    auto& sm = m_meshes[mr.meshId];
                    if (sm.vertices.empty()) continue;
                    f32 yMin = 1e9f, yMax = -1e9f, zMin = 1e9f, zMax = -1e9f;
                    for (const auto& v : sm.vertices) {
                        yMin = std::min(yMin, v.position.y); yMax = std::max(yMax, v.position.y);
                        zMin = std::min(zMin, v.position.z); zMax = std::max(zMax, v.position.z);
                    }
                    const f32 yInv = 1.0f / std::max(0.01f, yMax - yMin);
                    const f32 zInv = 1.0f / std::max(0.02f, zMax - zMin);
                    for (auto& v : sm.vertices) {
                        const f32 h01 = std::clamp((v.position.y - yMin) * yInv, 0.0f, 1.0f);
                        const f32 z01 = std::clamp((v.position.z - zMin) * zInv, 0.0f, 1.0f);
                        v.color = glm::vec4(h01, z01, 1.0f, 1.0f);
                    }
                    sm.gpuDirty = true;
                }
                // Recess permanently covered VitBody skin bind-pose vertices inward so extreme flips/tucks & ADS shoulder bends never poke skin through VitPants or VitShirt sleeves!
                for (Entity e : m_registry.view<SkinnedMesh>()) {
                    if (!m_registry.has<MeshRenderer>(e)) continue;
                    const auto& mr = m_registry.get<MeshRenderer>(e);
                    if (mr.materialId < firstCharacterMaterial || mr.materialId >= m_materials.size()) continue;
                    if (m_materials[mr.materialId].name != "VitBody" || mr.meshId >= m_meshes.size()) continue;
                    auto& sk = m_registry.get<SkinnedMesh>(e);
                    auto& bm = m_meshes[mr.meshId];
                    const std::size_t nV = std::min(sk.bindPositions.size(), sk.bindNormals.size());
                    for (std::size_t vi = 0; vi < nV; ++vi) {
                        const f32 by = sk.bindPositions[vi].y;
                        const f32 bx = std::abs(sk.bindPositions[vi].x);
                        // 1) Permanently pants-covered pelvis/glutes/thighs/calves (y in [0.17..0.99], |x| < 0.205):
                        // Pull radially INWARD toward the leg/pelvis axis (never along sideways cleft normals!) so 180-deg inverted tucks have ZERO skin poke-through!
                        const f32 mBot = std::clamp((by - 0.17f) / 0.05f, 0.0f, 1.0f);
                        const f32 mTop = std::clamp((0.99f - by) / 0.04f, 0.0f, 1.0f);
                        const f32 mX   = std::clamp((0.205f - bx) / 0.03f, 0.0f, 1.0f);
                        const f32 pantsMask = mBot * mTop * mX;
                        if (pantsMask > 1e-4f) {
                            const f32 legAxisX = (by < 0.78f) ? ((sk.bindPositions[vi].x >= 0.0f) ? 0.095f : -0.095f) : 0.0f;
                            const glm::vec3 axisPt(legAxisX, by, -0.035f);
                            const glm::vec3 toOut = sk.bindPositions[vi] - axisPt;
                            const f32 rLen = glm::length(toOut);
                            if (rLen > 1e-4f) {
                                const f32 pull = std::min(rLen * 0.45f, 0.022f * pantsMask);
                                sk.bindPositions[vi] -= (toOut / rLen) * pull;
                                if (vi < bm.vertices.size()) bm.vertices[vi].position = sk.bindPositions[vi];
                            }
                        } else {
                            // 2) Permanently sleeve-covered deltoid/upper-bicep (y in [1.24..1.47], |x| in [0.16..0.295]) -> 5.5 mm inward
                            const f32 sY = std::clamp((by - 1.24f) / 0.04f, 0.0f, 1.0f) * std::clamp((1.47f - by) / 0.03f, 0.0f, 1.0f);
                            const f32 sX = std::clamp((bx - 0.15f) / 0.03f, 0.0f, 1.0f) * std::clamp((0.295f - bx) / 0.03f, 0.0f, 1.0f);
                            const f32 sleeveInset = 0.0055f * (sY * sX);
                            if (sleeveInset > 1e-4f) {
                                const f32 nLen = glm::length(sk.bindNormals[vi]);
                                const glm::vec3 n = (nLen > 1e-4f) ? (sk.bindNormals[vi] / nLen) : glm::vec3(0.0f, 0.0f, -1.0f);
                                sk.bindPositions[vi] -= n * sleeveInset;
                                if (vi < bm.vertices.size()) bm.vertices[vi].position = sk.bindPositions[vi];
                            }
                        }
                    }
                    bm.deform.fixed.clear();
                    bm.gpuDirty = true;
                }
                for (auto i = firstCharacterMaterial; i < m_materials.size(); ++i) {
                    auto& mat = m_materials[i];
                    if (mat.name == "VitShirt") {
                        mat.gpu.roughness = std::min(mat.gpu.roughness, 0.74f);
                        mat.gpu.sheen = std::max(mat.gpu.sheen, 0.56f);
                        mat.gpu.normalStrength = std::max(mat.gpu.normalStrength, 2.00f);
                        mat.gpu.baseColor.r *= 0.88f;
                        mat.gpu.baseColor.g *= 0.88f;
                        mat.gpu.baseColor.b *= 0.88f;
                        mat.gpu.gltfAuthored = (mat.gpu.gltfAuthored & 0xFFFF00FFu) | (5u << 8u);
                    } else if (mat.name == "VitPants") {
                        // Athletic stretch-jersey leggings: fine vertical micro-rib + soft contour sheen (Tag 14)
                        mat.gpu.roughness = std::clamp(mat.gpu.roughness * 0.88f, 0.52f, 0.72f);
                        mat.gpu.sheen = std::max(mat.gpu.sheen, 0.44f);
                        mat.gpu.normalStrength = std::max(mat.gpu.normalStrength, 1.85f);
                        mat.gpu.baseColor.r *= 0.78f;
                        mat.gpu.baseColor.g *= 0.80f;
                        mat.gpu.baseColor.b *= 0.84f;
                        mat.gpu.gltfAuthored = (mat.gpu.gltfAuthored & 0xFFFF00FFu) | (14u << 8u);
                    } else if (mat.name == "VitBody" || mat.name == "VitFace") {
                        // Natural human skin: realistic sebum specular roughness + warm dermal wrap-SSS (<=0.25 keeps fastDryScene active).
                        mat.gpu.roughness = std::min(mat.gpu.roughness, 0.42f);
                        mat.gpu.subsurfaceColor = glm::vec4(0.95f, 0.34f, 0.20f, 0.24f);
                        mat.gpu.normalStrength = std::max(mat.gpu.normalStrength, 1.25f);
                        mat.gpu.gltfAuthored = (mat.gpu.gltfAuthored & 0xFFFF00FFu) | (6u << 8u);
                    } else if (mat.name == "VitHair") {
                        // Rich natural chestnut-espresso hair with Kajiya-Kay dual-lobe sheen & sunlit grazing rim (Tag 8)
                        mat.gpu.roughness = std::min(mat.gpu.roughness, 0.32f);
                        mat.gpu.anisotropy = std::max(mat.gpu.anisotropy, 0.82f);
                        mat.gpu.normalStrength = std::max(mat.gpu.normalStrength, 1.60f);
                        mat.gpu.baseColor.r = std::min(1.35f, mat.gpu.baseColor.r * 1.26f);
                        mat.gpu.baseColor.g = std::min(1.25f, mat.gpu.baseColor.g * 1.14f);
                        mat.gpu.baseColor.b = std::min(1.15f, mat.gpu.baseColor.b * 1.04f);
                        mat.gpu.gltfAuthored = (mat.gpu.gltfAuthored & 0xFFFF00FFu) | (8u << 8u);
                    } else if (mat.name == "VitShoes") {
                        // Procedural vulcanized rubber midsole + dark tread + slate knit/suede upper sneaker (Tag 13)
                        mat.gpu.roughness = 0.68f;
                        mat.gpu.normalStrength = std::max(mat.gpu.normalStrength, 1.45f);
                        mat.gpu.baseColor = glm::vec4(0.52f, 0.54f, 0.56f, 1.0f);
                        mat.gpu.gltfAuthored = (mat.gpu.gltfAuthored & 0xFFFF00FFu) | (13u << 8u);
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
    const auto& skinnedEntities = m_registry.view<SkinnedMesh>();
    const auto& animNodeEntities = m_registry.view<AnimatedNode>();
    if (skinnedEntities.empty() && animNodeEntities.empty()) return false;

    bool anyUpdated = false;
    // Scratch belongs to this animation thread, never to the next scene.
    struct EvalPoseKey {
        bool valid = false;
        bool external = false;
        u32 activeClip = 0;
        f32 animTime = 0.0f;
        bool loop = true;
        f32 blendAlpha = 1.0f;
        u32 prevClip = 0;
        f32 prevAnimTime = 0.0f;
        glm::mat4 invMeshWorldBind{1.0f};
        bool skinMatricesValid = false;
    };
    struct CachedPalette {
        u32 skeletonId = ~0u;
        const u32* jointMapPtr = nullptr;
        std::size_t jointMapSize = 0;
        glm::mat4 invMeshWorldBind{1.0f};
        std::vector<glm::mat4> palette;
    };
    thread_local std::vector<EvalPoseKey> evalKeys;
    evalKeys.assign(m_skeletons.size(), EvalPoseKey{});
    thread_local CachedPalette lastPal;
    lastPal.skeletonId = ~0u;
    auto samePoseKey = [](const EvalPoseKey& k, const auto& src) {
        return k.valid && !k.external &&
               k.activeClip == src.activeClip && k.animTime == src.animTime && k.loop == src.loop &&
               k.blendAlpha == src.blendAlpha && k.prevClip == src.prevClip && k.prevAnimTime == src.prevAnimTime;
    };

    auto* skinPool = m_registry.components<SkinnedMesh>();
    auto* animPool = m_registry.components<AnimatedNode>();
    auto* tfPool = m_registry.components<Transform>();
    auto* prevTfPool = m_registry.components<PrevTransform>();

    if (skinPool) for (Entity e : skinnedEntities) {
        auto& sk = skinPool->get(e);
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
        auto& key = evalKeys[sk.skeletonId];
        const bool usesJointPalette = (!sk.jointNodeMap.empty() && sk.jointNodeMap.size() == sk.inverseBindMats.size());
        const bool worldReused = key.valid && (skeleton.externalPoseMode ? key.external : samePoseKey(key, sk));
        const bool skinReused = worldReused && (usesJointPalette || (key.skinMatricesValid && key.invMeshWorldBind == sk.invMeshWorldBind));
        if (skinReused) {
            // World (and needed skin) matrices are already current.
        } else if (worldReused) {
            // Only skinMatrix depends on invMeshWorldBind; worldMatrix is already valid!
            for (auto& j : skeleton.joints) {
                j.skinMatrix = sk.invMeshWorldBind * j.worldMatrix * j.inverseBindMatrix;
            }
            key.invMeshWorldBind = sk.invMeshWorldBind;
            key.skinMatricesValid = true;
        } else {
            if (skeleton.externalPoseMode) {
                skeleton.updateWorldFromLocalPose(sk.invMeshWorldBind, !usesJointPalette);
            } else if (sk.blendAlpha < 0.999f && sk.prevClip != sk.activeClip) {
                skeleton.evaluateBlended(sk.prevClip, sk.prevAnimTime, true,
                                         sk.activeClip, sk.animTime, sk.loop,
                                         sk.blendAlpha, sk.invMeshWorldBind);
            } else {
                skeleton.evaluate(sk.activeClip, sk.animTime, sk.loop, sk.invMeshWorldBind);
            }
            if (!skeleton.externalPoseMode && skeleton.startleRadians != glm::vec2(0.f)) {
                for (auto& j : skeleton.joints) {
                    const float weight = j.name == "mixamorig:Spine" ? .32f : j.name == "mixamorig:Spine1" ? .38f :
                        j.name == "mixamorig:Spine2" ? .30f : j.name == "mixamorig:Neck" ? -.25f : 0.f;
                    if (weight != 0.f) {
                        const auto offset = skeleton.startleRadians * weight;
                        j.localRotation = glm::normalize(j.localRotation * glm::quat(glm::vec3(offset.x, 0, offset.y)));
                    }
                }
                skeleton.updateWorldFromLocalPose(sk.invMeshWorldBind, !usesJointPalette);
            }
            key.valid = true;
            key.external = skeleton.externalPoseMode;
            key.activeClip = sk.activeClip;
            key.animTime = sk.animTime;
            key.loop = sk.loop;
            key.blendAlpha = sk.blendAlpha;
            key.prevClip = sk.prevClip;
            key.prevAnimTime = sk.prevAnimTime;
            key.invMeshWorldBind = sk.invMeshWorldBind;
            key.skinMatricesValid = !usesJointPalette || (!skeleton.externalPoseMode && skeleton.startleRadians == glm::vec2(0.f));
            if (lastPal.skeletonId == sk.skeletonId) lastPal.skeletonId = ~0u;
        }

        const std::vector<glm::mat4>* palettePtr = nullptr;
        if (usesJointPalette) {
            const bool palHit = (lastPal.skeletonId == sk.skeletonId &&
                                 lastPal.jointMapPtr == sk.jointNodeMap.data() &&
                                 lastPal.jointMapSize == sk.jointNodeMap.size() &&
                                 lastPal.invMeshWorldBind == sk.invMeshWorldBind);
            if (!palHit) {
                lastPal.palette.resize(sk.jointNodeMap.size());
                const std::size_t nNodes = skeleton.joints.size();
                for (std::size_t ji = 0; ji < sk.jointNodeMap.size(); ++ji) {
                    u32 nodeIdx = std::min(sk.jointNodeMap[ji], static_cast<u32>(nNodes - 1));
                    lastPal.palette[ji] = sk.invMeshWorldBind * skeleton.joints[nodeIdx].worldMatrix * sk.inverseBindMats[ji];
                }
                lastPal.skeletonId = sk.skeletonId;
                lastPal.jointMapPtr = sk.jointNodeMap.data();
                lastPal.jointMapSize = sk.jointNodeMap.size();
                lastPal.invMeshWorldBind = sk.invMeshWorldBind;
            }
            palettePtr = &lastPal.palette;
        }

        auto& animated = m_meshes[sk.meshId];
        glm::vec4 clothMotion{};
        const glm::vec4* shirt = nullptr;
        const glm::vec4* shirtRing = nullptr;
        if (m_secondaryCloth.active) {
            if (sk.secondaryClothTarget < 0) {
                std::string low = animated.name;
                for (char& ch : low) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                sk.secondaryClothTarget = (low.find("plane.001") != std::string::npos || low.find("shirt") != std::string::npos) ? 1 : 0;
            }
            if (sk.secondaryClothTarget == 1) {
                clothMotion = glm::vec4(m_secondaryCloth.hemSwayLocal, m_secondaryCloth.breathExpand);
                shirt = &clothMotion;
                shirtRing = m_secondaryCloth.hemRing.data();
            }
        }
        applyLinearBlendSkinning(
            skeleton,
            sk.bindPositions,
            sk.bindNormals,
            sk.bindTangents,
            sk.joints,
            sk.weights,
            m_meshes[sk.meshId],
            palettePtr, m_meshes[sk.meshId].deform.ready, shirt, shirtRing);
        if (shirt && (!animated.deform.pending || animated.deform.validate)) {
            auto& clothMesh=animated;
            const std::size_t nV = std::min(clothMesh.vertices.size(), sk.bindPositions.size());
            glm::vec3 bMin(1e9f), bMax(-1e9f);
            const f32 breath = m_secondaryCloth.breathExpand;
            for (std::size_t v = 0; v < nV; ++v) {
                const glm::vec3& bp = sk.bindPositions[v];
                const f32 by = bp.y;
                glm::vec3& pos = clothMesh.vertices[v].position;
                // 12-sector radial shirt hem ring (matches character_deform.glsl bit-for-bit!)
                const f32 hemT = std::clamp((1.17f - by) / 0.215f, 0.0f, 1.0f);
                if (hemT > 1e-3f) {
                    f32 th = std::atan2(bp.x, -bp.z);
                    if (th < 0.0f) th += 6.28318530718f;
                    const f32 fSec = th * (12.0f / 6.28318530718f);
                    const u32 s0 = static_cast<u32>(std::floor(fSec)) % 12u;
                    const u32 s1 = (s0 + 1u) % 12u;
                    const f32 wSec = fSec - std::floor(fSec);
                    const glm::vec3 ringOff = glm::mix(glm::vec3(shirtRing[s0]), glm::vec3(shirtRing[s1]), wSec);
                    pos += ringOff * (hemT * hemT);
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
        anyUpdated = true;
    }

    if (animPool && tfPool) for (Entity e : animNodeEntities) {
        auto& an = animPool->get(e);
        if (an.skeletonId >= m_skeletons.size() || !tfPool->has(e)) continue;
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
        auto& key = evalKeys[an.skeletonId];
        const bool reused = key.valid && (skeleton.externalPoseMode ? key.external : samePoseKey(key, an));
        if (!reused) {
            if (skeleton.externalPoseMode) {
                skeleton.updateWorldFromLocalPose(glm::mat4(1.0f), false);
            } else if (an.blendAlpha < 0.999f && an.prevClip != an.activeClip) {
                skeleton.evaluateBlended(an.prevClip, an.prevAnimTime, true,
                                         an.activeClip, an.animTime, an.loop,
                                         an.blendAlpha);
            } else {
                skeleton.evaluate(an.activeClip, an.animTime, an.loop);
            }
            key.valid = true;
            key.external = skeleton.externalPoseMode;
            key.activeClip = an.activeClip;
            key.animTime = an.animTime;
            key.loop = an.loop;
            key.blendAlpha = an.blendAlpha;
            key.prevClip = an.prevClip;
            key.prevAnimTime = an.prevAnimTime;
            key.skinMatricesValid = !skeleton.externalPoseMode;
        }
        if (an.nodeIndex < skeleton.joints.size()) {
            auto& tf = tfPool->get(e);
            const bool hasPrev = prevTfPool && prevTfPool->has(e);
            if (hasPrev) {
                prevTfPool->get(e).matrix = tf.matrix();
            }
            glm::mat4 world = an.rootTransform * skeleton.joints[an.nodeIndex].worldMatrix;
            decomposeMatrixToTransform(world, tf);
            if (dt <= 0.0f && hasPrev) {
                prevTfPool->get(e).matrix = tf.matrix();
            }
            anyUpdated = true;
        }
    }
    return anyUpdated;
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

    SkinnedBuilder undersuit{};
    undersuit.mesh.name = "Sentinel_CarbonUndersuit";
    undersuit.mesh.dynamic = true;

    // Armored gunmetal chestplate, helmet, pauldrons, forearms, thighs, knee guards & boots
    armor.appendLoftCapsule({0.0f, 1.18f, 0.0f}, {0.0f, 1.56f, 0.0f}, 0.162f, 0.132f, 0.236f, 0.166f, Spine, Chest, 0.15f, 0.70f, 14, 24);
    armor.appendEllipsoid({0.0f, 1.52f, 0.0f}, {0.208f, 0.068f, 0.148f}, Chest, Neck, 0.12f, 10, 22); // Sculpted clavicle/collar cowl
    armor.appendEllipsoid({0.0f, 1.72f, 0.01f}, {0.106f, 0.132f, 0.122f}, Head, Neck, 0.08f, 14, 24); // Helmet
    armor.appendEllipsoid({0.0f, 1.81f, -0.01f}, {0.024f, 0.048f, 0.120f}, Head);                     // Helmet crest
    // Sculpted armored pauldrons (shoulders)
    armor.appendEllipsoid({-0.23f, 1.50f, 0.0f}, {0.106f, 0.094f, 0.106f}, Chest, L_UpperArm, 0.55f, 10, 18);
    armor.appendEllipsoid({ 0.23f, 1.50f, 0.0f}, {0.106f, 0.094f, 0.106f}, Chest, R_UpperArm, 0.55f, 10, 18);
    // Forearm gauntlets & armored leg greaves / knee plates / boots
    armor.appendLoftCapsule({-0.25f, 1.21f, 0.0f}, {-0.26f, 0.90f, 0.0f}, 0.062f, 0.062f, 0.050f, 0.052f, L_Forearm, L_Hand, 0.78f, 1.0f, 10, 18);
    armor.appendEllipsoid({-0.26f, 0.88f, 0.01f}, {0.046f, 0.070f, 0.054f}, L_Hand, L_Forearm, 0.15f, 8, 14);
    armor.appendLoftCapsule({ 0.25f, 1.21f, 0.0f}, { 0.26f, 0.90f, 0.0f}, 0.062f, 0.062f, 0.050f, 0.052f, R_Forearm, R_Hand, 0.78f, 1.0f, 10, 18);
    armor.appendEllipsoid({ 0.26f, 0.88f, 0.01f}, {0.046f, 0.070f, 0.054f}, R_Hand, R_Forearm, 0.15f, 8, 14);
    armor.appendLoftCapsule({-0.105f, 0.92f, 0.0f}, {-0.105f, 0.48f, 0.0f}, 0.098f, 0.102f, 0.076f, 0.080f, L_Thigh, L_Shin, 0.74f, 1.0f, 12, 20);
    armor.appendEllipsoid({-0.105f, 0.47f, 0.054f}, {0.066f, 0.074f, 0.058f}, L_Thigh, L_Shin, 0.50f, 8, 14);
    armor.appendLoftCapsule({-0.105f, 0.46f, 0.0f}, {-0.105f, 0.04f, 0.0f}, 0.078f, 0.082f, 0.060f, 0.066f, L_Shin, L_Shin, 0.0f, 1.0f, 12, 20);
    armor.appendEllipsoid({-0.105f, 0.052f, 0.048f}, {0.066f, 0.052f, 0.130f}, L_Shin);
    armor.appendLoftCapsule({ 0.105f, 0.92f, 0.0f}, { 0.105f, 0.48f, 0.0f}, 0.098f, 0.102f, 0.076f, 0.080f, R_Thigh, R_Shin, 0.74f, 1.0f, 12, 20);
    armor.appendEllipsoid({ 0.105f, 0.47f, 0.054f}, {0.066f, 0.074f, 0.058f}, R_Thigh, R_Shin, 0.50f, 8, 14);
    armor.appendLoftCapsule({ 0.105f, 0.46f, 0.0f}, { 0.105f, 0.04f, 0.0f}, 0.078f, 0.082f, 0.060f, 0.066f, R_Shin, R_Shin, 0.0f, 1.0f, 12, 20);
    armor.appendEllipsoid({ 0.105f, 0.052f, 0.048f}, {0.066f, 0.052f, 0.130f}, R_Shin);

    // Matte dark carbon-weave ballistic undersuit (pelvis/abdomen waist, neck flex sleeve, upper arms, elbow & hip joints)
    undersuit.appendLoftCapsule({0.0f, 0.86f, 0.0f}, {0.0f, 1.24f, 0.0f}, 0.170f, 0.128f, 0.148f, 0.118f, Hips, Spine, 0.25f, 0.85f, 12, 24);
    undersuit.appendLoftCapsule({0.0f, 1.51f, 0.0f}, {0.0f, 1.67f, 0.01f}, 0.070f, 0.070f, 0.060f, 0.062f, Chest, Neck, 0.20f, 0.80f, 8, 16);
    undersuit.appendEllipsoid({-0.105f, 0.91f, 0.0f}, {0.092f, 0.088f, 0.094f}, Hips, L_Thigh, 0.50f, 8, 16);
    undersuit.appendEllipsoid({ 0.105f, 0.91f, 0.0f}, {0.092f, 0.088f, 0.094f}, Hips, R_Thigh, 0.50f, 8, 16);
    undersuit.appendLoftCapsule({-0.22f, 1.50f, 0.0f}, {-0.25f, 1.17f, 0.0f}, 0.070f, 0.070f, 0.056f, 0.056f, L_UpperArm, L_Forearm, 0.72f, 1.0f, 10, 18);
    undersuit.appendEllipsoid({-0.25f, 1.19f, 0.0f}, {0.058f, 0.058f, 0.060f}, L_UpperArm, L_Forearm, 0.50f, 8, 14);
    undersuit.appendLoftCapsule({ 0.22f, 1.50f, 0.0f}, { 0.25f, 1.17f, 0.0f}, 0.070f, 0.070f, 0.056f, 0.056f, R_UpperArm, R_Forearm, 0.72f, 1.0f, 10, 18);
    undersuit.appendEllipsoid({ 0.25f, 1.19f, 0.0f}, {0.058f, 0.058f, 0.060f}, R_UpperArm, R_Forearm, 0.50f, 8, 14);

    recomputeNormalsAndTangents(armor.mesh);
    recomputeNormalsAndTangents(undersuit.mesh);

    // Emissive visor + chest arc-reactor core + subtle shoulder/forearm energy strips sharing the same 15-bone skeleton
    SkinnedBuilder visor{};
    visor.mesh.name = "Sentinel_EmissiveCore";
    visor.mesh.dynamic = true;
    visor.appendEllipsoid({0.0f, 1.725f, 0.105f}, {0.084f, 0.022f, 0.036f}, Head);
    visor.appendEllipsoid({0.0f, 1.38f,  0.156f}, {0.054f, 0.054f, 0.024f}, Chest);
    visor.appendEllipsoid({-0.258f, 1.04f, 0.050f}, {0.016f, 0.055f, 0.016f}, L_Forearm);
    visor.appendEllipsoid({ 0.258f, 1.04f, 0.050f}, {0.016f, 0.055f, 0.016f}, R_Forearm);
    recomputeNormalsAndTangents(visor.mesh);

    // Anodized Gunmetal Brushed Titanium Armor (rich dark contrast in bright daylight & crisp studio highlights!)
    MaterialEntry armorMat{};
    armorMat.name = "Sentinel_Titanium";
    armorMat.gpu.baseColor = glm::vec4(0.14f, 0.165f, 0.21f, 1.0f);
    armorMat.gpu.metallic = 0.88f;
    armorMat.gpu.roughness = 0.25f;
    armorMat.gpu.anisotropy = 0.35f;
    armorMat.gpu.clearcoat = 0.45f;
    armorMat.gpu.clearcoatRoughness = 0.06f;
    armorMat.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::BrushedMetal);
    armorMat.gpu.proceduralScale = 6.0f;
    u32 armorMatId = addMaterial(armorMat);

    // Matte Dark Carbon-Fiber Ballistic Undersuit
    MaterialEntry undersuitMat{};
    undersuitMat.name = "Sentinel_CarbonUndersuit";
    undersuitMat.gpu.baseColor = glm::vec4(0.032f, 0.036f, 0.044f, 1.0f);
    undersuitMat.gpu.metallic = 0.10f;
    undersuitMat.gpu.roughness = 0.62f;
    undersuitMat.gpu.sheen = 0.25f;
    u32 undersuitMatId = addMaterial(undersuitMat);

    MaterialEntry visorMat{};
    visorMat.name = "Sentinel_CyanCore";
    visorMat.gpu.baseColor = glm::vec4(0.10f, 0.92f, 1.0f, 1.0f);
    visorMat.gpu.emissive = glm::vec4(0.08f, 0.88f, 1.0f, 26000.0f);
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
    handle.undersuitEntity = attachSkinned(undersuit, undersuitMatId, true);
    handle.visorEntity = attachSkinned(visor, visorMatId, false);
    AETHER_INFO("Scene", "Spawned 15-bone Skinned Cyber-Knight Sentinel (%zu armor tris, 1 clip: Sentinel_PatrolWalk)",
        m_meshes[m_registry.get<SkinnedMesh>(handle.armorEntity).meshId].indices.size() / 3u);
    return handle;
}

} // namespace aether
