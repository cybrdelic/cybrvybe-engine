#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#include <stdexcept>
#include "physics/physics.hpp"
#include "physics/bvh_cache.hpp"
#include "scene/skeleton.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace aether {

struct Contact {
    Entity a = INVALID_ENTITY;
    Entity b = INVALID_ENTITY;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f}; // points from a -> b
    f32 penetration = 0.0f;
};

namespace {
thread_local double bvhMissMs=0;
struct MeshMiss {
    street_perf::Clock::time_point start=street_perf::Clock::now();
    ~MeshMiss(){ bvhMissMs+=street_perf::elapsed(start,street_perf::Clock::now()); }
};
}

void PhysicsWorld::snapshotPrevTransforms(Scene& scene) {
    if (street_perf::enabled) {
        street_perf::append("previousBvh",bvhMissMs);
        bvhMissMs=0;
    }
    auto& reg = scene.registry();
    if (!street_perf::baseline) return m_transformSnapshot.update(reg);
    reg.each<Transform>([&](Entity e, const Transform& tf) {
        if (reg.has<PrevTransform>(e)) {
            reg.get<PrevTransform>(e).matrix = tf.matrix();
        }
    });
}

bool PhysicsWorld::step(Scene& scene, f32 dt, f32 totalTime) {
    if (paused) return false;

    // Step firebending projectile ray-swept collisions against static BVHs, rigid bodies & floors -> detonation shockwaves
    f32 hitDt = std::min(dt, 0.05f);
    for (auto& fp : scene.fireProjectiles()) {
        if (!fp.alive || hitDt <= 1e-5f) continue;
        glm::vec3 stepVec = fp.vel * hitDt;
        f32 stepDist = glm::length(stepVec);
        glm::vec3 dir = (stepDist > 1e-5f) ? (stepVec / stepDist) : glm::vec3(0.0f, -1.0f, 0.0f);
        PhysicsRayHit hit = raycast(scene, fp.pos - dir * 0.05f, dir, stepDist + fp.radius + 0.08f, true);
        if (hit.hit) {
            fp.pos = hit.point;
            fp.alive = false;
            scene.triggerFireExplosion(hit.point, hit.normal, 28.0f);
        } else if (fp.pos.y <= 0.16f && scene.activeShowcase() != ShowcaseSceneId::JungleRuins) {
            fp.pos.y = 0.16f;
            fp.alive = false;
            scene.triggerFireExplosion(fp.pos, glm::vec3(0.0f, 1.0f, 0.0f), 28.0f);
        }
    }

    m_accumulator += std::min(dt, 0.05f);
    int substeps = 0;
    while (m_accumulator >= FIXED_DT && substeps < 4) {
        stepRigidBodies(scene, FIXED_DT);
        stepCloth(scene, FIXED_DT, totalTime);
        m_accumulator -= FIXED_DT;
        ++substeps;
    }

    // Recompute normals on dynamic cloth meshes once per frame
    bool anyDynamic = false;
    auto& reg = scene.registry();
    reg.each<ClothBody>([&](Entity, ClothBody& cloth) {
        anyDynamic = true;
        if (cloth.meshId < scene.meshes().size()) {
            MeshData& mesh = scene.meshes()[cloth.meshId];
            for (std::size_t i = 0; i < cloth.positions.size() && i < mesh.vertices.size(); ++i) {
                mesh.vertices[i].position = cloth.positions[i];
            }
            recomputeNormalsAndTangents(mesh);
            mesh.gpuDirty = true;
        }
    });

    reg.each<RigidBody>([&](Entity, const RigidBody& rb) {
        if (!rb.isStatic && rb.invMass > 0.0f) {
            if (glm::length(rb.velocity) > 0.015f || glm::length(rb.angularVelocity) > 0.015f) {
                anyDynamic = true;
            }
        }
    });
    return anyDynamic;
}

void PhysicsWorld::applyGrabSpring(Scene& scene, glm::vec3 targetPoint, f32 dt) {
    if (grabbedEntity == INVALID_ENTITY) return;
    auto& reg = scene.registry();
    if (!reg.has<RigidBody>(grabbedEntity) || !reg.has<Transform>(grabbedEntity)) {
        grabbedEntity = INVALID_ENTITY;
        return;
    }
    auto& rb = reg.get<RigidBody>(grabbedEntity);
    if (rb.isStatic || rb.invMass <= 0.0f) return;
    const auto& tf = reg.get<Transform>(grabbedEntity);

    glm::vec3 disp = targetPoint - tf.position;
    glm::vec3 force = disp * 85.0f - rb.velocity * 12.0f;
    rb.velocity += force * rb.invMass * std::min(dt, 0.033f);
}

static glm::vec3 closestPointOnTriangle(const glm::vec3& p, const glm::vec3& a, const glm::vec3& b, const glm::vec3& c) {
    glm::vec3 ab = b - a;
    glm::vec3 ac = c - a;
    glm::vec3 ap = p - a;
    f32 d1 = glm::dot(ab, ap);
    f32 d2 = glm::dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f) return a;

    glm::vec3 bp = p - b;
    f32 d3 = glm::dot(ab, bp);
    f32 d4 = glm::dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3) return b;

    f32 vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        f32 v = d1 / (d1 - d3);
        return a + ab * v;
    }

    glm::vec3 cp = p - c;
    f32 d5 = glm::dot(ab, cp);
    f32 d6 = glm::dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6) return c;

    f32 vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
        f32 w = d2 / (d2 - d6);
        return a + ac * w;
    }

    f32 va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
        f32 w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return b + (c - b) * w;
    }

    f32 denom = 1.0f / std::max(1e-12f, va + vb + vc);
    f32 v = vb * denom;
    f32 w = vc * denom;
    return a + ab * v + ac * w;
}

// The closest pair either includes an end cap, intersects the triangle,
// or touches an edge at the closest projected XZ point. A parallel face
// shares its minimum with an edge or an endpoint. Preserve the nearest
// world-space contact for a swept vertical capsule, without iterative probes.
static glm::vec3 spineContact(glm::vec3& p,float height,
                              glm::vec3 a,glm::vec3 b,glm::vec3 c){
    const float low=p.y, high=low+height;
    const float ymin=std::min({a.y,b.y,c.y}),ymax=std::max({a.y,b.y,c.y});
    if(height<=0 || ymax<=low || ymin>=high){
        if(ymin>=high)p.y=high;
        return closestPointOnTriangle(p,a,b,c);
    }
    if(ymin==ymax){p.y=ymin;return closestPointOnTriangle(p,a,b,c);}
    const auto ab=b-a,ac=c-a,ap=p-a;
    const double det=double(ab.x)*ac.z-double(ab.z)*ac.x;
    if(det!=0){
        const double u=(double(ap.x)*ac.z-double(ap.z)*ac.x)/det;
        const double v=(double(ab.x)*ap.z-double(ab.z)*ap.x)/det;
        if(u>=0 && v>=0 && u+v<=1){
            const double at=a.y+u*ab.y+v*ac.y;
            if(at>=low && at<=high){p.y=float(at);return p;}
        }
    }
    float best=std::numeric_limits<float>::infinity(), py=low;
    glm::vec3 closest{};
    auto offer=[&](glm::vec3 q,float y){
        const glm::vec3 gap(q.x-p.x,q.y-y,q.z-p.z);
        const float dist2=glm::dot(gap,gap);
        if(dist2<best){best=dist2;closest=q;py=y;}
    };
    if(ymin<=low)offer(closestPointOnTriangle(p,a,b,c),low);
    if(ymax>=high)offer(closestPointOnTriangle({p.x,high,p.z},a,b,c),high);
    auto edge=[&](glm::vec3 r,glm::vec3 s){
        const auto d=s-r;
        const float len2=d.x*d.x+d.z*d.z;
        const float t=len2>0?std::clamp(((p.x-r.x)*d.x+(p.z-r.z)*d.z)/len2,0.f,1.f):0.f;
        const auto q=r+t*d;
        if(q.y>=low && q.y<=high)offer(q,q.y);
    };
    edge(a,b);edge(b,c);edge(c,a);
    p.y=py;
    return closest;
}

static bool sphereOverlapAABB(const glm::vec3& c, f32 r, const glm::vec3& bmin, const glm::vec3& bmax) {
    glm::vec3 q = glm::clamp(c, bmin, bmax);
    glm::vec3 d = c - q;
    return glm::dot(d, d) <= r * r;
}

static bool rayAABB(const glm::vec3& ro, const glm::vec3& invD, f32 tMax, const glm::vec3& bmin, const glm::vec3& bmax) {
    f32 t0 = 0.0f, t1 = tMax;
    for (int a = 0; a < 3; ++a) {
        f32 s0 = (bmin[a] - ro[a]) * invD[a];
        f32 s1 = (bmax[a] - ro[a]) * invD[a];
        if (invD[a] < 0.0f) std::swap(s0, s1);
        t0 = std::max(t0, s0);
        t1 = std::min(t1, s1);
        if (t0 > t1) return false;
    }
    return true;
}

static bool rayAABBEnter(const glm::vec3& ro, const glm::vec3& invD, f32 tMax,
                         const glm::vec3& bmin, const glm::vec3& bmax, f32& outTNear) {
    f32 t0 = 0.0f, t1 = tMax;
    for (int a = 0; a < 3; ++a) {
        f32 s0 = (bmin[a] - ro[a]) * invD[a];
        f32 s1 = (bmax[a] - ro[a]) * invD[a];
        if (invD[a] < 0.0f) std::swap(s0, s1);
        t0 = std::max(t0, s0);
        t1 = std::min(t1, s1);
        if (t0 > t1) return false;
    }
    outTNear = t0;
    return true;
}

void PhysicsWorld::publishPrebuiltMeshBVH(u32 meshId, std::shared_ptr<const StaticMeshBVH> bvh) const {
    if (!bvh) return;
    if (meshId >= m_meshBvhs.size()) m_meshBvhs.resize(static_cast<std::size_t>(meshId) + 1u);
    m_meshBvhs[meshId] = std::move(bvh);
}

void PhysicsWorld::syncStaticColliders(const Scene& scene) const {
    const auto& meshes = scene.meshes();
    const auto& reg = scene.registry();
    const std::size_t mrCount = reg.view<MeshRenderer>().size();
    // The stable prefix belongs to the district. Rebuild only the suffix for
    // waking, sleeping and recycled fragments, retaining their triangle BVHs.
    auto syncFragments=[&](){
        m_staticInstances.resize(m_staticEnd);
        m_viewportInstances.resize(m_viewEnd);
        for(auto& area:m_areas)area.lo=area.hi+1.f;
        for(Entity e:scene.fragmentPool){
            if(!reg.has<MeshRenderer>(e) || !reg.has<Transform>(e)) continue;
            auto& mr=reg.get<MeshRenderer>(e);
            if(!mr.visible || !mr.primaryVisible || mr.meshId>=meshes.size())continue;
            auto& mesh=meshes[mr.meshId];
            if(!mesh.cutTriangles || !mesh.cutRevision)continue;
            auto& tf=reg.get<Transform>(e);
            auto size=glm::abs(tf.scale);
            float minS=std::min({size.x,size.y,size.z});
            if(minS<1e-4f)continue;
            StaticColliderInstance inst{};
            inst.entity=e;inst.meshId=mr.meshId;
            inst.world=tf.matrix();inst.invWorld=glm::inverse(inst.world);
            auto half=.5f*(mesh.aabbMax-mesh.aabbMin);
            glm::vec3 center=inst.world*glm::vec4(.5f*(mesh.aabbMax+mesh.aabbMin),1);
            glm::vec3 extent{};
            for(int i=0;i<3;++i) extent+=glm::abs(glm::vec3(inst.world[i]))*half[i];
            inst.worldMin=center-extent;inst.worldMax=center+extent;
            inst.maxInvScale=1.f/minS;
            inst.detSign=(glm::determinant(glm::mat3(inst.world))<0.0f)?-1.0f:1.0f;
            m_viewportInstances.push_back(inst);
            if(mr.castShadows) m_staticInstances.push_back(inst);
        }
        m_fragmentRevision=scene.fragmentRevision;
    };
    auto syncDirtyStatic=[&](){
        const auto& dirtyList = scene.dirtyStaticColliders;
        if (dirtyList.size() < m_dirtyColliderCursor) m_dirtyColliderCursor = 0;
        bool anyChanged = false;
        const auto* mrPool = reg.components<MeshRenderer>();
        const auto* tfPool = reg.components<Transform>();
        for (std::size_t di = m_dirtyColliderCursor; di < dirtyList.size(); ++di) {
            const Entity e = dirtyList[di];
            auto it = m_entityStaticSlots.find(e);
            if (it == m_entityStaticSlots.end()) {
                // Dynamically revealed destruction/internal structural entity: append to incremental tail without full 42k rebuild!
                if (!mrPool || !mrPool->has(e)) continue;
                const auto& mr = mrPool->get(e);
                if (!mr.visible || !mr.primaryVisible || mr.meshId >= meshes.size()) continue;
                const MeshData& mesh = meshes[mr.meshId];
                const bool skipVfx = reg.has<VisualEffect>(e) && !mesh.name.starts_with("FB_Int_")
                    && (mesh.name == "Destr_SourceCut" || !(mesh.cutRevision && mesh.cutTriangles));
                if (skipVfx || mesh.indices.size() < 3) continue;
                glm::mat4 world = (tfPool && tfPool->has(e)) ? tfPool->get(e).matrix() : glm::mat4(1.0f);
                f32 sx = glm::length(glm::vec3(world[0]));
                f32 sy = glm::length(glm::vec3(world[1]));
                f32 sz = glm::length(glm::vec3(world[2]));
                f32 minS = std::min({sx, sy, sz});
                if (minS < 1e-4f) continue;
                glm::vec3 half = 0.5f * (mesh.aabbMax - mesh.aabbMin);
                glm::vec3 center = glm::vec3(world * glm::vec4(0.5f * (mesh.aabbMax + mesh.aabbMin), 1.0f));
                glm::vec3 extent(0.0f);
                for (int ax = 0; ax < 3; ++ax) extent += glm::abs(glm::vec3(world[ax])) * half[ax];
                StaticColliderInstance added{};
                added.entity = e;
                added.meshId = mr.meshId;
                added.world = world;
                added.invWorld = glm::inverse(world);
                added.worldMin = center - extent;
                added.worldMax = center + extent;
                added.maxInvScale = 1.0f / minS;
                added.detSign = (glm::determinant(glm::mat3(world)) < 0.0f) ? -1.0f : 1.0f;
                u32 newS = ~0u, newV = ~0u;
                // Insert right before fragment suffix so syncFragments() preserves dynamically added structural members!
                if (mr.castShadows) {
                    newS = static_cast<u32>(m_staticEnd);
                    m_staticInstances.insert(m_staticInstances.begin() + static_cast<std::ptrdiff_t>(m_staticEnd), added);
                    ++m_staticEnd;
                    m_movedStaticSlots.push_back(newS);
                }
                newV = static_cast<u32>(m_viewEnd);
                m_viewportInstances.insert(m_viewportInstances.begin() + static_cast<std::ptrdiff_t>(m_viewEnd), added);
                ++m_viewEnd;
                m_entityStaticSlots[e] = {newS, newV};
                anyChanged = true;
                continue;
            }
            const u32 sIdx = it->second.first;
            const u32 vIdx = it->second.second;
            if (!mrPool || !mrPool->has(e)) continue;
            const auto& mr = mrPool->get(e);
            if (mr.meshId >= meshes.size()) continue;
            const MeshData& mesh = meshes[mr.meshId];
            glm::mat4 world = (tfPool && tfPool->has(e)) ? tfPool->get(e).matrix() : glm::mat4(1.0f);
            f32 sx = glm::length(glm::vec3(world[0]));
            f32 sy = glm::length(glm::vec3(world[1]));
            f32 sz = glm::length(glm::vec3(world[2]));
            f32 minS = std::max(1e-4f, std::min({sx, sy, sz}));
            glm::vec3 half = 0.5f * (mesh.aabbMax - mesh.aabbMin);
            glm::vec3 center = glm::vec3(world * glm::vec4(0.5f * (mesh.aabbMax + mesh.aabbMin), 1.0f));
            glm::vec3 extent(0.0f);
            for (int ax = 0; ax < 3; ++ax) extent += glm::abs(glm::vec3(world[ax])) * half[ax];
            StaticColliderInstance updated{};
            updated.entity = e;
            updated.meshId = mr.meshId;
            updated.world = world;
            updated.invWorld = glm::inverse(world);
            const bool skipVfxUpd = reg.has<VisualEffect>(e) && !mesh.name.starts_with("FB_Int_")
                && (mesh.name == "Destr_SourceCut" || !(mesh.cutRevision && mesh.cutTriangles));
            const bool activeCollider = mr.visible && mr.primaryVisible && !skipVfxUpd;
            updated.worldMin = !activeCollider ? glm::vec3(1e9f) : (center - extent);
            updated.worldMax = !activeCollider ? glm::vec3(-1e9f) : (center + extent);
            updated.maxInvScale = 1.0f / minS;
            updated.detSign = (glm::determinant(glm::mat3(world)) < 0.0f) ? -1.0f : 1.0f;
            if (sIdx < m_staticEnd) {
                const bool moved = (m_staticInstances[sIdx].worldMin != updated.worldMin || m_staticInstances[sIdx].worldMax != updated.worldMax);
                m_staticInstances[sIdx] = updated;
                if (moved && std::find(m_movedStaticSlots.begin(), m_movedStaticSlots.end(), sIdx) == m_movedStaticSlots.end()) {
                    m_movedStaticSlots.push_back(sIdx);
                }
                anyChanged = true;
            }
            if (vIdx < m_viewEnd) {
                m_viewportInstances[vIdx] = updated;
                anyChanged = true;
            }
        }
        m_dirtyColliderCursor = dirtyList.size();
        m_dirtyColliderRevision = scene.dirtyStaticColliderRevision;
        if (anyChanged) {
            for (auto& area : m_areas) area.lo = area.hi + 1.f;
        }
    };
    if (m_cachedClearVersion == scene.clearVersion() &&
        m_cachedTopoVersion == scene.topologyVersion() &&
        m_cachedTransformVersion == scene.colliderVersion() &&
        m_cachedMeshCount == meshes.size() && m_allDoors.size()==scene.interactiveDoors().size()) {
        if (m_dirtyColliderRevision != scene.dirtyStaticColliderRevision) syncDirtyStatic();
        if(m_fragmentRevision!=scene.fragmentRevision) syncFragments();
        return;
    }
    if (m_cachedClearVersion != scene.clearVersion() || meshes.size() < m_meshBvhs.size()) {
        m_meshBvhs.clear();
    }
    ++m_fullStaticRebuildCount;
    m_meshBvhs.resize(meshes.size());
    m_allDoors.clear();m_doorReach.clear();
    for(const auto& d:scene.interactiveDoors()){
        // A sphere about the hinge covering the full swing and slide.
        const float reach=glm::length(d.colliderLocalCenter)+glm::length(d.colliderHalfExtents)
                          +glm::length(d.slideDeltaWorld)+.01f;
        m_allDoors.push_back(m_allDoors.size());
        m_doorReach.emplace_back(d.pivotWorld,reach);
    }
    m_staticInstances.clear();
    m_viewportInstances.clear();

    const auto& mats = scene.materials();
    auto toLowerCopy = [](const std::string& raw) -> std::string {
        std::string s = raw;
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    auto isPassThroughName = [&](const std::string& raw) -> bool {
        if (raw.empty()) return false;
        const std::string s = toLowerCopy(raw);
        // Solid palm trunks/cortex/collars/sheaths must ALWAYS collide (only fronds/leaves/canopies are pass-through)!
        if (s.find("cortex") != std::string::npos || s.find("trunk") != std::string::npos ||
            s.find("palm collar") != std::string::npos || s.find("palm fibre") != std::string::npos) {
            return false;
        }
        static const char* kTokens[] = {
            "leaf", "leaves", "foliage", "bush", "shrub", "fern", "plant", "grass",
            "ivy", "vine", "frond", "palmcanopy", "palmspring", "palmbacklit", "filament",
            "sheath margin", "spear", "branch", "twig", "canopy", "weed", "flower",
            "seedling", "twosided", "translucent", "mosscluster", "mi_moss", "berries",
            "curtain", "drape", "fabric", "cloth", "eyelash",
            "duff", "needle", "litter", "pinecone", "mushroom", "conk", "sedge", "rush",
            "lichen", "mycel", "sapling", "wildflower", "creekfoam", "undergroundroot", "forestmoss",
            "surfaceroot", "rivercobble", "campgravel", "bough", "wildlife", "subsurfacebedrock",
            "subsurfacewatertable", "cascadeflow", "micro/", "micromid/"
        };
        // Keep chair, deck chair and armchair solid even in multiword material
        // names. Imported hair cards can carry a prefix (for example VitHair).
        for(auto i=s.find("hair");i!=std::string::npos;i=s.find("hair",i+4))
            if(!i || s[i-1]!='c')return true;
        for (const char* tok : kTokens) {
            if (s.find(tok) != std::string::npos) return true;
        }
        return false;
    };
    auto isSolidGroundName = [&](const std::string& raw) -> bool {
        if (raw.empty()) return false;
        const std::string s = toLowerCopy(raw);
        // Only authored terrain surfaces override vegetation filtering.
        for (const char* name : {"g | formation", "g | corner grade", "courtyard sod"}) {
            if (s == name || s.starts_with(std::string(name) + ".") || s.ends_with("/ courtyard sod")) return true;
        }
        return false;
    };

    // Precompute pass-through flags once per unique mesh & material (470 checks vs 178,072 in 89k-entity scenes!)
    // Note: MeshData::alphaTested is also set on solid refractive glTF glass (for non-opaque ray-query shadow transmittance),
    // so only reject alphaTested meshes when their material is NOT solid opaque/transmissive glass!
    std::vector<u8> meshSkip(meshes.size(), 0u);
    std::vector<u8> meshGround(meshes.size(), 0u);
    for (std::size_t mi = 0; mi < meshes.size(); ++mi) {
        const MeshData& m = meshes[mi];
        const bool solidGroundMesh = isSolidGroundName(m.name);
        if (solidGroundMesh) meshGround[mi] = 1u;
        // The underlying continuous deck carries the capsule across the nosings.
        if (m.name.starts_with("IVC/tread/") || m.name.starts_with("IVC/crib/") || m.name.starts_with("IVC/cast/") ||
            m.name.starts_with("IVC/water/") || m.indices.size() < 3 || (m.dynamic && !m.cutRevision) || (!solidGroundMesh && isPassThroughName(m.name))) {
            meshSkip[mi] = 1u;
        }
    }
    std::vector<u8> matSkip(mats.size(), 0u);
    std::vector<u8> matSolidGlass(mats.size(), 0u);
    for (std::size_t mati = 0; mati < mats.size(); ++mati) {
        const auto& g = mats[mati].gpu;
        const bool isWater = (g.proceduralType == static_cast<u32>(ProceduralMaterialType::WaterRipples));
        const bool isSolidGlass = (!isWater && g.transmission > 0.35f && g.gltfAlphaMode <= 1u && g.baseColor.a >= -0.001f);
        if (isSolidGlass && !isPassThroughName(mats[mati].name)) {
            matSolidGlass[mati] = 1u;
        }
        const bool passName = isPassThroughName(mats[mati].name);
        const bool windFlagSkip = g.flags > 0.10f;
        if (isWater || windFlagSkip || g.gltfAlphaMode >= 2u ||
            g.baseColor.a < -0.001f || (g.baseColor.a > 0.01f && g.baseColor.a < 0.99f && g.transmission < 0.10f) ||
            passName) {
            matSkip[mati] = 1u;
        }
    }

    const bool skipPassThroughFoliage = scene.worldProfile().skipFoliagePhysicsBvh;
    const std::size_t reserveCap = skipPassThroughFoliage ? std::min<std::size_t>(mrCount, 2048u) : mrCount;
    m_staticInstances.reserve(reserveCap);
    m_entityStaticSlots.clear();
    m_entityStaticSlots.reserve(reserveCap);
    m_movedStaticSlots.clear();
    std::unordered_set<Entity> doorEntities;
    for (const auto& d : scene.interactiveDoors()) {
        for (const auto& entry : d.prop.entries) doorEntities.insert(entry.entity);
    }
    for (Entity e : reg.view<MeshRenderer>()) {
        if (reg.has<RigidBody>(e) || reg.has<ClothBody>(e) || reg.has<SkinnedMesh>(e)) continue;
        if (!doorEntities.empty() && doorEntities.count(e)) continue;
        if (reg.has<AnimatedNode>(e)) {
            const auto& an = reg.get<AnimatedNode>(e);
            if (an.playing || (an.skeletonId < scene.skeletons().size() && scene.skeletons()[an.skeletonId].externalPoseMode)) continue;
        }
        const auto& mr = reg.get<MeshRenderer>(e);
        if (mr.meshId >= meshes.size()) continue;
        // Invisible shadow-only cinema gobos (!mr.primaryVisible, e.g. Venetian blind) must NEVER act as invisible solid walls!
        // Solid glTF transmissive glass (matSolidGlass) & terrain/lawn ground meshes ARE solid physical colliders.
        const bool allowGlassCollider = (mr.materialId < mats.size() && matSolidGlass[mr.materialId]);
        const bool allowGroundCollider = meshGround[mr.meshId] && (mr.materialId >= mats.size() ||
            mats[mr.materialId].gpu.gltfAlphaMode <= 1u);
        if (!mr.visible || !mr.primaryVisible) continue;
        const MeshData& mesh = meshes[mr.meshId];
        if(reg.has<VisualEffect>(e) && !mesh.name.starts_with("FB_Int_") && (mesh.name=="Destr_SourceCut" || !(mesh.cutRevision && mesh.cutTriangles))) continue;
        if (mesh.indices.size()<3 || (mesh.dynamic && !mesh.cutRevision)) continue;
        const bool solid = (mr.castShadows || allowGlassCollider || allowGroundCollider)
            && (!meshSkip[mr.meshId] || allowGroundCollider)
            && (!mesh.alphaTested || allowGlassCollider || (allowGroundCollider && (mr.materialId >= mats.size() || mats[mr.materialId].gpu.gltfAlphaMode <= 1u)))
            && (mr.materialId >= mats.size() || !matSkip[mr.materialId] || allowGroundCollider);
        // Performance fast-path for dense forested biomes: skip pass-through canopy boughs & flora BEFORE matrix inversion & BVH insertion!
        if (skipPassThroughFoliage && !solid) continue;

        glm::mat4 world = reg.has<Transform>(e) ? reg.get<Transform>(e).matrix() : glm::mat4(1.0f);
        f32 sx = glm::length(glm::vec3(world[0]));
        f32 sy = glm::length(glm::vec3(world[1]));
        f32 sz = glm::length(glm::vec3(world[2]));
        f32 minS = std::max(1e-4f, std::min({sx, sy, sz}));
        if (sx < 1e-4f || sy < 1e-4f || sz < 1e-4f) continue;

        glm::vec3 wMin(std::numeric_limits<f32>::max());
        glm::vec3 wMax(-std::numeric_limits<f32>::max());
        for (int c = 0; c < 8; ++c) {
            glm::vec3 corner(
                (c & 1) ? mesh.aabbMax.x : mesh.aabbMin.x,
                (c & 2) ? mesh.aabbMax.y : mesh.aabbMin.y,
                (c & 4) ? mesh.aabbMax.z : mesh.aabbMin.z
            );
            glm::vec3 wc = glm::vec3(world * glm::vec4(corner, 1.0f));
            wMin = glm::min(wMin, wc);
            wMax = glm::max(wMax, wc);
        }

        StaticColliderInstance inst{};
        inst.entity = e;
        inst.meshId = mr.meshId;
        inst.world = world;
        inst.invWorld = glm::inverse(world);
        inst.worldMin = wMin;
        inst.worldMax = wMax;
        inst.maxInvScale = 1.0f / minS;
        inst.detSign = (glm::determinant(glm::mat3(world)) < 0.0f) ? -1.0f : 1.0f;
        const u32 vSlot = static_cast<u32>(m_viewportInstances.size());
        m_viewportInstances.push_back(inst);
        u32 sSlot = ~0u;
        if (solid) {
            sSlot = static_cast<u32>(m_staticInstances.size());
            m_staticInstances.push_back(inst);
        }
        m_entityStaticSlots.emplace(e, std::pair<u32, u32>{sSlot, vSlot});
    }

    m_staticEnd=m_staticInstances.size();m_viewEnd=m_viewportInstances.size();
    rebuildAreaTree();
    syncFragments();
    m_dirtyColliderRevision = scene.dirtyStaticColliderRevision;
    m_dirtyColliderCursor = scene.dirtyStaticColliders.size();
    m_cachedClearVersion = scene.clearVersion();
    m_cachedTopoVersion = scene.topologyVersion();
    m_cachedTransformVersion = scene.colliderVersion();
    m_cachedTexVersion = scene.textureVersion();
    m_cachedMeshCount = meshes.size();
}

namespace {

u64 hashMeshBvhKey(const MeshData& mesh, u32 nTris) {
    auto fnv = [](u64 h, const void* p, std::size_t n) -> u64 {
        const auto* b = static_cast<const u8*>(p);
        for (std::size_t i = 0; i < n; ++i) {
            h ^= static_cast<u64>(b[i]);
            h *= 1099511628211ull;
        }
        return h;
    };
    u64 h = 14695981039346656037ull;
    const u32 counts[2] = { nTris, static_cast<u32>(mesh.positionCount()) };
    h = fnv(h, counts, sizeof(counts));
    h = fnv(h, &mesh.aabbMin, sizeof(mesh.aabbMin));
    h = fnv(h, &mesh.aabbMax, sizeof(mesh.aabbMax));
    if (!mesh.indices.empty()) {
        const std::size_t nIdx = mesh.indices.size();
        const std::size_t step = std::max<std::size_t>(1u, nIdx / 4096u);
        for (std::size_t i = 0; i < nIdx; i += step) {
            h = fnv(h, &mesh.indices[i], sizeof(u32));
        }
        h = fnv(h, &mesh.indices[nIdx - 1u], sizeof(u32));
    }
    if (mesh.positionCount() > 0) {
        const std::size_t nVert = mesh.positionCount();
        const std::size_t step = std::max<std::size_t>(1u, nVert / 4096u);
        for (std::size_t i = 0; i < nVert; i += step) {
            h = fnv(h, &mesh.positionAt(i), sizeof(glm::vec3));
        }
        h = fnv(h, &mesh.positionAt(nVert - 1u), sizeof(glm::vec3));
    }
    return h;
}

std::filesystem::path bvhCachePathFor(u64 keyHash, bool street) {
    std::error_code ec;
    std::ostringstream ss;
    ss << std::hex << std::setfill('0') << std::setw(16) << keyHash << ".bvh";
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "aether_bvh";
    if (ec) dir = std::filesystem::current_path() / ".bvh_cache";
#ifdef AETHER_SHADER_DIR
    // A private run may have a fresh TEMP on every launch. Share immutable
    // trees across the installed game and private copies of this checkout.
    // Keep existing desktop caches usable and fall back on read-only installs.
    if (street) {
        const auto shared = std::filesystem::path(AETHER_SHADER_DIR).parent_path() / "out" / "street-bvh";
        if (std::filesystem::is_regular_file(shared / ss.str(), ec)) return shared / ss.str();
        if (std::filesystem::is_regular_file(dir / ss.str(), ec)) return dir / ss.str();
        std::filesystem::create_directories(shared, ec);
        if (!ec) return shared / ss.str();
    }
#endif
    std::filesystem::create_directories(dir, ec);
    return dir / ss.str();
}

void buildBvhSubtree(const MeshData& mesh, const glm::vec3* centroids, u32* triIndices,
                     u32 rootFirst, u32 rootCount, u32 rootDepth, std::vector<TriBVHNode>& nodesOut) {
    nodesOut.clear();
    nodesOut.reserve(static_cast<std::size_t>(rootCount) * 2u);
    nodesOut.push_back(TriBVHNode{});

    auto computeBounds = [&](u32 first, u32 count, glm::vec3& outMin, glm::vec3& outMax) {
        glm::vec3 mn(std::numeric_limits<f32>::max());
        glm::vec3 mx(-std::numeric_limits<f32>::max());
        for (u32 k = 0; k < count; ++k) {
            const u32 ti = triIndices[first + k];
            const glm::vec3& p0 = mesh.positionAt(mesh.indices[ti * 3u + 0u]);
            const glm::vec3& p1 = mesh.positionAt(mesh.indices[ti * 3u + 1u]);
            const glm::vec3& p2 = mesh.positionAt(mesh.indices[ti * 3u + 2u]);
            mn = glm::min(mn, glm::min(p0, glm::min(p1, p2)));
            mx = glm::max(mx, glm::max(p0, glm::max(p1, p2)));
        }
        outMin = mn - glm::vec3(1e-4f);
        outMax = mx + glm::vec3(1e-4f);
    };

    struct BuildTask { u32 nodeIdx, first, count, depth; };
    std::vector<BuildTask> stack;
    stack.reserve(64);
    stack.push_back({0u, rootFirst, rootCount, rootDepth});
    while (!stack.empty()) {
        BuildTask t = stack.back();
        stack.pop_back();
        computeBounds(t.first, t.count, nodesOut[t.nodeIdx].bmin, nodesOut[t.nodeIdx].bmax);
        if (t.count <= 8u || t.depth >= 26u) {
            nodesOut[t.nodeIdx].leftFirst = t.first;
            nodesOut[t.nodeIdx].triCount = t.count;
            continue;
        }
        const glm::vec3 ext = nodesOut[t.nodeIdx].bmax - nodesOut[t.nodeIdx].bmin;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z >= ext.y) axis = 2;

        const u32 mid = t.first + t.count / 2u;
        std::nth_element(triIndices + t.first, triIndices + mid, triIndices + t.first + t.count,
            [centroids, axis](u32 a, u32 b) { return centroids[a][axis] < centroids[b][axis]; });

        const u32 leftIdx = static_cast<u32>(nodesOut.size());
        nodesOut.push_back(TriBVHNode{});
        const u32 rightIdx = static_cast<u32>(nodesOut.size());
        nodesOut.push_back(TriBVHNode{});
        nodesOut[t.nodeIdx].leftFirst = leftIdx;
        nodesOut[t.nodeIdx].triCount = 0u;

        stack.push_back({rightIdx, mid, t.first + t.count - mid, t.depth + 1u});
        stack.push_back({leftIdx, t.first, mid - t.first, t.depth + 1u});
    }
}

} // namespace

// Run only on the loader's physics world while the renderer uploads the scene.
void PhysicsWorld::prepareStreetCollisions(const Scene& scene, const CameraPreset& camera, const std::atomic<bool>& uploaded) {
    const auto t0=street_perf::Clock::now();
    syncStaticColliders(scene);
    glm::vec3 forward=camera.target-camera.position;
    forward.y=0;
    if(glm::length(forward)<.001f)return;
    const glm::vec3 start=camera.position, end=start+glm::normalize(forward)*14.f;
    size_t count=0, triangles=0, materialized=0;
    // Limit CPU allocations for cold trees. Read-only cache views can cover
    // the rest of the route even when the road exhausts the old budget.
    constexpr size_t maxTriangles=17000000;
    std::vector<const StaticColliderInstance*> mapped;
    for(float pad : {1.1f,3.5f}) {
        const glm::vec3 lo=glm::min(start,end)-glm::vec3(pad,4.f,pad);
        const glm::vec3 hi=glm::max(start,end)+glm::vec3(pad,2.5f,pad);
        for(const auto& inst:m_staticInstances){
            if(uploaded.load(std::memory_order_relaxed) || count>=512) break;
            if(m_meshBvhs[inst.meshId] || glm::any(glm::lessThan(inst.worldMax,lo)) ||
               glm::any(glm::greaterThan(inst.worldMin,hi))) continue;
            const auto n=scene.meshes()[inst.meshId].indices.size()/3;
            ensureMeshBVH(scene,inst.meshId,n>maxTriangles-materialized);
            const auto& tree=m_meshBvhs[inst.meshId];
            if(!tree) continue;
            if(tree->mapping) mapped.push_back(&inst);
            else materialized=std::min(maxTriangles,materialized+n);
            triangles+=n;
            ++count;
        }
    }
    // Pre-touch only the route's BVH branches and leaf pages. The regular
    // traversal can fault in any other pages, including after teleports.
    for (const auto* inst:mapped) {
        if (uploaded.load(std::memory_order_relaxed)) break;
        const auto a=glm::vec3(inst->invWorld*glm::vec4(start,1.f));
        const auto b=glm::vec3(inst->invWorld*glm::vec4(end,1.f));
        const auto d=b-a;
        const auto inv=glm::vec3(std::abs(d.x)>1e-8f?1.f/d.x:1e8f,
                                 std::abs(d.y)>1e-8f?1.f/d.y:1e8f,
                                 std::abs(d.z)>1e-8f?1.f/d.z:1e8f);
        const auto bounds=glm::vec3(2.25f*inst->maxInvScale);
        const auto tree=m_meshBvhs[inst->meshId]->view();
        u32 stack[64]={}, top=1;
        while(top && !uploaded.load(std::memory_order_relaxed)){
            const u32 idx=stack[--top];
            if(idx>=tree.nodes.size())break;
            const auto& node=tree.nodes[idx];
            if(!rayAABB(a,inv,1.f,node.bmin-bounds,node.bmax+bounds))continue;
            if(node.triCount) {
                if(node.leftFirst>=tree.triIndices.size())break;
                const volatile u32* index=tree.triIndices.data()+node.leftFirst;
                (void)*index;
            } else if(top+2u<=64 && node.leftFirst>idx) {
                stack[top++]=node.leftFirst;
                stack[top++]=node.leftFirst+1;
            }
        }
    }
    AETHER_INFO("Startup","Street collision preparation: %zu meshes, %zu triangles, %.1f ms (%zu mapped)",
        count,triangles,street_perf::elapsed(t0,street_perf::Clock::now()),mapped.size());
}

void PhysicsWorld::ensureMeshBVH(const Scene& scene, u32 meshId, bool mappedOnly) const {
    if (meshId >= m_meshBvhs.size()) return;
    if (m_meshBvhs[meshId] && m_meshBvhs[meshId]->cutRevision==scene.meshes()[meshId].cutRevision) return;

    MeshMiss measureMiss;
    static const auto s_emptyBvh = std::make_shared<StaticMeshBVH>();
    const MeshData& mesh = scene.meshes()[meshId];
    const u32 nTris = mesh.cutRevision ? mesh.cutTriangles : static_cast<u32>(mesh.indices.size() / 3u);
    if (nTris == 0u) {
        m_meshBvhs[meshId] = s_emptyBvh;
        return;
    }

    static std::mutex s_cacheMtx;
    static std::unordered_map<u64, std::shared_ptr<const StaticMeshBVH>> s_memCache;

    const bool useCache = (nTris >= 512u) && !mesh.dynamic;
    const u64 bvhKey = useCache ? hashMeshBvhKey(mesh, nTris) : 0ull;
    if (useCache) {
        std::lock_guard<std::mutex> lk(s_cacheMtx);
        auto it = s_memCache.find(bvhKey);
        if (it != s_memCache.end()) {
            m_meshBvhs[meshId] = it->second;
            return;
        }
    }

    const bool useDiskCache = (nTris >= 2048u) && !mesh.dynamic;
    std::filesystem::path diskPath;
    if (useDiskCache) {
        diskPath = bvhCachePathFor(bvhKey, scene.worldProfile().useDiskBvhCache);
        if (!street_perf::baseline) {
            if (auto tree=mapCollisionTree(diskPath,bvhKey,nTris)) {
                // Keep file mappings scoped to this scene instead of pinning
                // every version in the process-wide heap cache.
                m_meshBvhs[meshId]=std::move(tree);
                return;
            }
        }
        if (mappedOnly) return;
        std::ifstream ifs(diskPath, std::ios::binary);
        BvhCacheHeader hdr{};
        if (ifs && ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) && hdr.valid(bvhKey,nTris)) {
            auto loaded = std::make_shared<StaticMeshBVH>();
            loaded->built = true;
            loaded->nodes.resize(hdr.nodeCount);
            loaded->triIndices.resize(nTris);
            const std::streamsize nodeBytes = static_cast<std::streamsize>(hdr.nodeCount) * static_cast<std::streamsize>(sizeof(TriBVHNode));
            const std::streamsize idxBytes = static_cast<std::streamsize>(nTris) * static_cast<std::streamsize>(sizeof(u32));
            if (ifs.read(reinterpret_cast<char*>(loaded->nodes.data()), nodeBytes) &&
                ifs.read(reinterpret_cast<char*>(loaded->triIndices.data()), idxBytes)) {
                {
                    std::lock_guard<std::mutex> lk(s_cacheMtx);
                    s_memCache[bvhKey] = loaded;
                }
                m_meshBvhs[meshId] = std::move(loaded);
                return;
            }
        }
    }

    if (mappedOnly) return;
    auto built = std::make_shared<StaticMeshBVH>();
    built->built = true;
    built->cutRevision=mesh.cutRevision;
    built->triIndices.resize(nTris);
    std::vector<glm::vec3> centroids(nTris);
    for (u32 i = 0; i < nTris; ++i) {
        built->triIndices[i] = i;
        const glm::vec3& p0 = mesh.positionAt(mesh.indices[i * 3u + 0u]);
        const glm::vec3& p1 = mesh.positionAt(mesh.indices[i * 3u + 1u]);
        const glm::vec3& p2 = mesh.positionAt(mesh.indices[i * 3u + 2u]);
        centroids[i] = (p0 + p1 + p2) * (1.0f / 3.0f);
    }

    if (nTris < 32768u) {
        buildBvhSubtree(mesh, centroids.data(), built->triIndices.data(), 0u, nTris, 0u, built->nodes);
    } else {
        // 4-way parallel depth-2 subtree split for multi-million-triangle architectural meshes (Sponza / Jungle)
        built->nodes.reserve(static_cast<std::size_t>(nTris) * 2u);
        built->nodes.push_back(TriBVHNode{});

        auto splitOneNode = [&](u32 nodeIdx, u32 first, u32 count, u32& outL, u32& outR, u32& outMid) -> bool {
            glm::vec3 mn(std::numeric_limits<f32>::max());
            glm::vec3 mx(-std::numeric_limits<f32>::max());
            for (u32 k = 0; k < count; ++k) {
                const u32 ti = built->triIndices[first + k];
                const glm::vec3& p0 = mesh.positionAt(mesh.indices[ti * 3u + 0u]);
                const glm::vec3& p1 = mesh.positionAt(mesh.indices[ti * 3u + 1u]);
                const glm::vec3& p2 = mesh.positionAt(mesh.indices[ti * 3u + 2u]);
                mn = glm::min(mn, glm::min(p0, glm::min(p1, p2)));
                mx = glm::max(mx, glm::max(p0, glm::max(p1, p2)));
            }
            built->nodes[nodeIdx].bmin = mn - glm::vec3(1e-4f);
            built->nodes[nodeIdx].bmax = mx + glm::vec3(1e-4f);
            if (count <= 8u) {
                built->nodes[nodeIdx].leftFirst = first;
                built->nodes[nodeIdx].triCount = count;
                return false;
            }
            const glm::vec3 ext = built->nodes[nodeIdx].bmax - built->nodes[nodeIdx].bmin;
            int axis = 0;
            if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
            else if (ext.z > ext.x && ext.z >= ext.y) axis = 2;

            outMid = first + count / 2u;
            std::nth_element(built->triIndices.data() + first, built->triIndices.data() + outMid,
                built->triIndices.data() + first + count,
                [&](u32 a, u32 b) { return centroids[a][axis] < centroids[b][axis]; });

            outL = static_cast<u32>(built->nodes.size());
            built->nodes.push_back(TriBVHNode{});
            outR = static_cast<u32>(built->nodes.size());
            built->nodes.push_back(TriBVHNode{});
            built->nodes[nodeIdx].leftFirst = outL;
            built->nodes[nodeIdx].triCount = 0u;
            return true;
        };

        struct SubJob { u32 dstNodeIdx, first, count, depth; };
        std::vector<SubJob> jobs;
        u32 l0 = 0, r0 = 0, m0 = 0;
        if (splitOneNode(0u, 0u, nTris, l0, r0, m0)) {
            u32 ll = 0, lr = 0, ml = 0;
            if (splitOneNode(l0, 0u, m0, ll, lr, ml)) {
                jobs.push_back({ll, 0u, ml, 2u});
                jobs.push_back({lr, ml, m0 - ml, 2u});
            }
            u32 rl = 0, rr = 0, mr = 0;
            if (splitOneNode(r0, m0, nTris - m0, rl, rr, mr)) {
                jobs.push_back({rl, m0, mr - m0, 2u});
                jobs.push_back({rr, mr, nTris - mr, 2u});
            }
        }

        std::vector<std::vector<TriBVHNode>> subTrees(jobs.size());
        std::vector<std::thread> workers;
        workers.reserve(jobs.size());
        for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
            workers.emplace_back([&, ji]() {
                buildBvhSubtree(mesh, centroids.data(), built->triIndices.data(),
                                jobs[ji].first, jobs[ji].count, jobs[ji].depth, subTrees[ji]);
            });
        }
        for (auto& w : workers) w.join();

        for (std::size_t ji = 0; ji < jobs.size(); ++ji) {
            auto& sub = subTrees[ji];
            if (sub.empty()) continue;
            const u32 appendBase = static_cast<u32>(built->nodes.size());
            const u32 delta = appendBase - 1u;
            for (auto& nd : sub) {
                if (nd.triCount == 0u) nd.leftFirst += delta;
            }
            built->nodes[jobs[ji].dstNodeIdx] = sub[0];
            if (sub.size() > 1u) {
                built->nodes.insert(built->nodes.end(), sub.begin() + 1, sub.end());
            }
        }
    }

    if (useDiskCache) {
        BvhCacheHeader hdr{};
        std::memcpy(hdr.magic, "AETHBVH1", 8);
        hdr.keyHash = bvhKey;
        hdr.nTris = nTris;
        hdr.nodeCount = static_cast<u32>(built->nodes.size());
        std::error_code ec;
        std::filesystem::path tmpP = diskPath;
        tmpP += "." + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp";
        std::ofstream ofs(tmpP, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
            ofs.write(reinterpret_cast<const char*>(built->nodes.data()),
                      static_cast<std::streamsize>(built->nodes.size() * sizeof(TriBVHNode)));
            ofs.write(reinterpret_cast<const char*>(built->triIndices.data()),
                      static_cast<std::streamsize>(built->triIndices.size() * sizeof(u32)));
            ofs.close();
            if (ofs) {
                std::filesystem::rename(tmpP, diskPath, ec);
                if (ec) std::filesystem::remove(tmpP, ec);
            }
        }
    }

    if (useCache) {
        std::lock_guard<std::mutex> lk(s_cacheMtx);
        s_memCache[bvhKey] = built;
    }
    m_meshBvhs[meshId] = std::move(built);
}

struct StaticSphereContact {
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    f32 penetration = 0.0f;
};

static void resolveStaticSphereImpulse(RigidBody& rb, Transform& tf, const StaticSphereContact& c) {
    glm::vec3 r = c.point - tf.position;
    glm::vec3 velAtContact = rb.velocity + glm::cross(rb.angularVelocity, r);
    f32 vn = glm::dot(velAtContact, c.normal);
    if (vn > 0.0f) return;

    f32 e = (std::abs(vn) < 0.45f) ? 0.0f : rb.restitution;
    glm::vec3 rCrossN = glm::cross(r, c.normal);
    f32 denom = rb.invMass + glm::dot(rCrossN * rb.invInertia, rCrossN);
    f32 j = -(1.0f + e) * vn / std::max(1e-6f, denom);
    glm::vec3 impulse = c.normal * j;
    rb.velocity += impulse * rb.invMass;
    rb.angularVelocity += rb.invInertia * glm::cross(r, impulse);

    velAtContact = rb.velocity + glm::cross(rb.angularVelocity, r);
    glm::vec3 tangent = velAtContact - c.normal * glm::dot(velAtContact, c.normal);
    f32 tLen = glm::length(tangent);
    if (tLen > 1e-5f) {
        tangent /= tLen;
        glm::vec3 rCrossT = glm::cross(r, tangent);
        f32 tDenom = rb.invMass + glm::dot(rCrossT * rb.invInertia, rCrossT);
        f32 jt = -glm::dot(velAtContact, tangent) / std::max(1e-6f, tDenom);
        jt = std::clamp(jt, -j * rb.friction, j * rb.friction);
        glm::vec3 fImp = tangent * jt;
        rb.velocity += fImp * rb.invMass;
        rb.angularVelocity += rb.invInertia * glm::cross(r, fImp);
    }
}

static void applyPositionalCorrection(Registry& reg, const Contact& c) {
    auto& rbA = reg.get<RigidBody>(c.a);
    auto& rbB = reg.get<RigidBody>(c.b);
    auto& tfA = reg.get<Transform>(c.a);
    auto& tfB = reg.get<Transform>(c.b);

    f32 totalInvMass = rbA.invMass + rbB.invMass;
    if (totalInvMass <= 0.0f) return;

    constexpr f32 slop = 0.002f;
    constexpr f32 percent = 0.45f;
    f32 corrMag = std::max(c.penetration - slop, 0.0f) / totalInvMass * percent;
    glm::vec3 correction = c.normal * corrMag;
    tfA.position -= correction * rbA.invMass;
    tfB.position += correction * rbB.invMass;
}

static void resolveContactVelocity(Registry& reg, const Contact& c) {
    auto& rbA = reg.get<RigidBody>(c.a);
    auto& rbB = reg.get<RigidBody>(c.b);
    auto& tfA = reg.get<Transform>(c.a);
    auto& tfB = reg.get<Transform>(c.b);

    f32 totalInvMass = rbA.invMass + rbB.invMass;
    if (totalInvMass <= 0.0f) return;

    glm::vec3 rA = c.point - tfA.position;
    glm::vec3 rB = c.point - tfB.position;

    glm::vec3 velA = rbA.velocity + glm::cross(rbA.angularVelocity, rA);
    glm::vec3 velB = rbB.velocity + glm::cross(rbB.angularVelocity, rB);
    glm::vec3 relVel = velB - velA;

    f32 velAlongNormal = glm::dot(relVel, c.normal);
    if (velAlongNormal > 0.0f) return;

    f32 e = std::min(rbA.restitution, rbB.restitution);
    if (std::abs(velAlongNormal) < 0.35f) e = 0.0f;

    glm::vec3 raCrossN = glm::cross(rA, c.normal);
    glm::vec3 rbCrossN = glm::cross(rB, c.normal);
    f32 angFactorA = glm::dot(raCrossN * rbA.invInertia, raCrossN);
    f32 angFactorB = glm::dot(rbCrossN * rbB.invInertia, rbCrossN);

    f32 j = -(1.0f + e) * velAlongNormal / std::max(1e-6f, totalInvMass + angFactorA + angFactorB);
    glm::vec3 impulse = c.normal * j;

    rbA.velocity -= impulse * rbA.invMass;
    rbB.velocity += impulse * rbB.invMass;
    rbA.angularVelocity -= rbA.invInertia * glm::cross(rA, impulse);
    rbB.angularVelocity += rbB.invInertia * glm::cross(rB, impulse);

    // Coulomb friction impulse
    velA = rbA.velocity + glm::cross(rbA.angularVelocity, rA);
    velB = rbB.velocity + glm::cross(rbB.angularVelocity, rB);
    relVel = velB - velA;
    glm::vec3 tangent = relVel - c.normal * glm::dot(relVel, c.normal);
    f32 tanLen = glm::length(tangent);
    if (tanLen > 1e-5f) {
        tangent /= tanLen;
        glm::vec3 raCrossT = glm::cross(rA, tangent);
        glm::vec3 rbCrossT = glm::cross(rB, tangent);
        f32 tanDenom = totalInvMass + glm::dot(raCrossT * rbA.invInertia, raCrossT) + glm::dot(rbCrossT * rbB.invInertia, rbCrossT);
        f32 jt = -glm::dot(relVel, tangent) / std::max(1e-6f, tanDenom);
        f32 mu = std::sqrt(rbA.friction * rbB.friction);
        jt = std::clamp(jt, -j * mu, j * mu);
        glm::vec3 fricImpulse = tangent * jt;
        rbA.velocity -= fricImpulse * rbA.invMass;
        rbB.velocity += fricImpulse * rbB.invMass;
        rbA.angularVelocity -= rbA.invInertia * glm::cross(rA, fricImpulse);
        rbB.angularVelocity += rbB.invInertia * glm::cross(rB, fricImpulse);
    }
}

static glm::vec3 evalFireForcesAccelAt(const Scene& scene, glm::vec3 p) {
    const auto& forces = scene.fireForces();
    if (forces.empty()) return glm::vec3(0.0f);
    glm::vec3 totalAccel(0.0f);
    for (const auto& ff : forces) {
        f32 lifeFrac = std::clamp(ff.age / std::max(0.05f, ff.maxLife), 0.0f, 1.0f);
        glm::vec3 d = p - ff.origin;
        f32 dist = glm::length(d);
        if (ff.type == Scene::FireForceType::Explosion) {
            if (dist < ff.radius && dist > 1e-4f) {
                f32 falloff = 1.0f - dist / ff.radius;
                f32 pulse = std::pow(1.0f - lifeFrac, 1.2f);
                glm::vec3 radial = d / dist;
                totalAccel += (radial + glm::vec3(0.0f, 0.55f, 0.0f)) * (ff.strength * falloff * pulse * 2.2f);
            }
        } else if (ff.type == Scene::FireForceType::Jet) {
            f32 along = glm::dot(d, ff.dir);
            if (along > -0.2f && along < ff.radius) {
                glm::vec3 perp = d - ff.dir * along;
                f32 coneR = 0.35f + along * 0.28f;
                f32 perpDist = glm::length(perp);
                if (perpDist < coneR) {
                    f32 w = (1.0f - perpDist / coneR) * (1.0f - along / ff.radius);
                    totalAccel += (ff.dir + glm::vec3(0.0f, 0.25f, 0.0f)) * (ff.strength * w * 1.8f);
                }
            }
        } else if (ff.type == Scene::FireForceType::Nova) {
            f32 ringR = glm::mix(0.35f, ff.radius, std::pow(lifeFrac, 0.72f));
            f32 band = std::abs(dist - ringR);
            if (band < 1.15f && dist > 1e-4f) {
                f32 w = (1.0f - band / 1.15f) * (1.0f - lifeFrac * 0.6f);
                glm::vec3 outDir = glm::vec3(d.x, 0.0f, d.z);
                f32 odL = glm::length(outDir);
                outDir = (odL > 1e-4f) ? (outDir / odL) : glm::vec3(0.0f, 0.0f, 1.0f);
                totalAccel += (outDir + glm::vec3(0.0f, 0.75f, 0.0f)) * (ff.strength * w * 1.9f);
            }
        } else if (ff.type == Scene::FireForceType::Vortex) {
            f32 horizDist = glm::length(glm::vec2(d.x, d.z));
            if (horizDist < ff.radius * 1.8f && d.y > -0.4f && d.y < 3.4f) {
                f32 w = 1.0f - horizDist / (ff.radius * 1.8f);
                glm::vec2 radialXZ = (horizDist > 1e-4f) ? (glm::vec2(d.x, d.z) / horizDist) : glm::vec2(1.0f, 0.0f);
                glm::vec2 tangXZ(-radialXZ.y, radialXZ.x);
                glm::vec3 pull(-radialXZ.x * 0.45f, 0.65f, -radialXZ.y * 0.45f);
                glm::vec3 swirl(tangXZ.x, 0.0f, tangXZ.y);
                totalAccel += (pull + swirl * 1.45f) * (ff.strength * w * 1.35f);
            }
        }
    }
    return totalAccel;
}

void PhysicsWorld::stepRigidBodies(Scene& scene, f32 subDt) {
    auto& reg = scene.registry();
    const auto& bodies = reg.view<RigidBody>();

    bool anyDynamicBody = false;
    for (Entity e : bodies) {
        auto& rb = reg.get<RigidBody>(e);
        if (rb.isStatic || rb.isKinematic || rb.invMass <= 0.0f) continue;
        anyDynamicBody = true;
        auto& tf = reg.get<Transform>(e);

        rb.velocity += (gravity + evalFireForcesAccelAt(scene, tf.position)) * subDt;
        rb.velocity *= std::max(0.0f, 1.0f - rb.linearDamping * subDt);
        rb.angularVelocity *= std::max(0.0f, 1.0f - rb.angularDamping * subDt);

        // Guard against NaNs and runaway explosion velocities that could tunnel through thin walls/floors
        if (!std::isfinite(rb.velocity.x) || !std::isfinite(rb.velocity.y) || !std::isfinite(rb.velocity.z)) {
            rb.velocity = glm::vec3(0.0f);
        }
        if (!std::isfinite(rb.angularVelocity.x) || !std::isfinite(rb.angularVelocity.y) || !std::isfinite(rb.angularVelocity.z)) {
            rb.angularVelocity = glm::vec3(0.0f);
        }
        const f32 linSpeed = glm::length(rb.velocity);
        if (linSpeed > 18.0f) {
            rb.velocity *= (18.0f / linSpeed);
        }
        const f32 angMag = glm::length(rb.angularVelocity);
        if (angMag > 30.0f) {
            rb.angularVelocity *= (30.0f / angMag);
        }

        tf.position += rb.velocity * subDt;
        f32 angSpeed = glm::length(rb.angularVelocity);
        if (angSpeed > 1e-5f) {
            glm::vec3 axis = rb.angularVelocity / angSpeed;
            glm::quat dq = glm::angleAxis(angSpeed * subDt, axis);
            tf.rotation = glm::normalize(dq * tf.rotation);
        }
    }
    if (!anyDynamicBody) return;

    // Contact generation (O(N) 3D spatial hash broadphase when > 64 bodies -> 1000+ rigid balls in <0.5 ms!)
    std::vector<Contact> contacts;
    const auto checkPlane = [&](Entity ePlane, const Collider& cPlane, Entity eBody, const Collider& cBody, const Transform& tfBody) {
        glm::vec3 n = glm::normalize(cPlane.planeNormal);
        if (cBody.shape == ColliderShape::Sphere) {
            const f32 sMax = std::max({std::abs(tfBody.scale.x), std::abs(tfBody.scale.y), std::abs(tfBody.scale.z)});
            const f32 r = cBody.radius * sMax;
            f32 dist = glm::dot(tfBody.position, n) - cPlane.planeOffset;
            if (dist < r) {
                contacts.push_back({ePlane, eBody, tfBody.position - n * dist, n, r - dist});
            }
        } else if (cBody.shape == ColliderShape::Box) {
            glm::mat3 R = glm::mat3_cast(tfBody.rotation);
            glm::vec3 he = cBody.halfExtents * glm::abs(tfBody.scale);
            f32 effR = std::abs(glm::dot(n, R[0])) * he.x
                     + std::abs(glm::dot(n, R[1])) * he.y
                     + std::abs(glm::dot(n, R[2])) * he.z;
            f32 dist = glm::dot(tfBody.position, n) - cPlane.planeOffset;
            if (dist < effR) {
                contacts.push_back({ePlane, eBody, tfBody.position - n * dist, n, effR - dist});
            }
        }
    };

    const auto checkOBBvsOBB = [&](Entity eA, const Transform& tA, glm::vec3 heA,
                                   Entity eB, const Transform& tB, glm::vec3 heB) {
        const glm::mat3 RA = glm::mat3_cast(tA.rotation);
        const glm::mat3 RB = glm::mat3_cast(tB.rotation);
        const glm::vec3 d = tB.position - tA.position;
        f32 minPen = 1e9f;
        glm::vec3 bestAxis(0.0f, 1.0f, 0.0f);

        auto testAxis = [&](glm::vec3 axis) -> bool {
            f32 len2 = glm::dot(axis, axis);
            if (len2 < 1e-8f) return true;
            axis *= (1.0f / std::sqrt(len2));
            f32 rA = std::abs(glm::dot(axis, RA[0])) * heA.x
                   + std::abs(glm::dot(axis, RA[1])) * heA.y
                   + std::abs(glm::dot(axis, RA[2])) * heA.z;
            f32 rB = std::abs(glm::dot(axis, RB[0])) * heB.x
                   + std::abs(glm::dot(axis, RB[1])) * heB.y
                   + std::abs(glm::dot(axis, RB[2])) * heB.z;
            f32 dist = std::abs(glm::dot(d, axis));
            f32 pen = (rA + rB) - dist;
            if (pen <= 0.0f) return false;
            if (pen < minPen) {
                minPen = pen;
                bestAxis = (glm::dot(d, axis) >= 0.0f) ? axis : -axis;
            }
            return true;
        };

        for (int i = 0; i < 3; ++i) { if (!testAxis(RA[i])) return; }
        for (int i = 0; i < 3; ++i) { if (!testAxis(RB[i])) return; }
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                if (!testAxis(glm::cross(RA[i], RB[j]))) return;
            }
        }
        contacts.push_back({eA, eB, tA.position + d * 0.5f, bestAxis, minPen});
    };

    if (bodies.size() > 64u) {
        struct SphereProxy { Entity e; glm::vec3 pos; f32 rad; bool isStatic; };
        std::vector<SphereProxy> spheres;
        std::vector<Entity> nonSpheres;
        spheres.reserve(bodies.size());
        f32 maxR = 0.20f;
        for (Entity e : bodies) {
            if (!reg.has<Collider>(e) || !reg.has<Transform>(e)) continue;
            const auto& col = reg.get<Collider>(e);
            const auto& rb  = reg.get<RigidBody>(e);
            const auto& tf  = reg.get<Transform>(e);
            if (col.shape == ColliderShape::Sphere) {
                spheres.push_back({e, tf.position, col.radius, rb.isStatic});
                maxR = std::max(maxR, col.radius);
            } else {
                nonSpheres.push_back(e);
            }
        }

        // Flat lock-free spatial hash grid (4096 buckets, zero per-bucket allocations)
        constexpr u32 kBuckets = 4096u;
        constexpr u32 kMask = kBuckets - 1u;
        int head[kBuckets];
        std::fill(std::begin(head), std::end(head), -1);
        std::vector<int> next(spheres.size(), -1);
        const f32 invCell = 1.0f / std::max(0.15f, maxR * 2.1f);
        auto hashCell = [&](int cx, int cy, int cz) -> u32 {
            u32 h = static_cast<u32>(cx) * 73856093u ^ static_cast<u32>(cy) * 19349663u ^ static_cast<u32>(cz) * 83492791u;
            return h & kMask;
        };
        for (std::size_t i = 0; i < spheres.size(); ++i) {
            int cx = static_cast<int>(std::floor(spheres[i].pos.x * invCell));
            int cy = static_cast<int>(std::floor(spheres[i].pos.y * invCell));
            int cz = static_cast<int>(std::floor(spheres[i].pos.z * invCell));
            u32 b = hashCell(cx, cy, cz);
            next[i] = head[b];
            head[b] = static_cast<int>(i);
        }
        contacts.reserve(spheres.size() * 4u);
        for (std::size_t i = 0; i < spheres.size(); ++i) {
            const auto& a = spheres[i];
            int cx = static_cast<int>(std::floor(a.pos.x * invCell));
            int cy = static_cast<int>(std::floor(a.pos.y * invCell));
            int cz = static_cast<int>(std::floor(a.pos.z * invCell));
            u32 seenBuckets[27];
            u32 seenCount = 0;
            for (int dz = -1; dz <= 1; ++dz) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        u32 b = hashCell(cx + dx, cy + dy, cz + dz);
                        bool dup = false;
                        for (u32 sk = 0; sk < seenCount; ++sk) {
                            if (seenBuckets[sk] == b) { dup = true; break; }
                        }
                        if (dup) continue;
                        seenBuckets[seenCount++] = b;
                        for (int j = head[b]; j >= 0; j = next[static_cast<std::size_t>(j)]) {
                            if (static_cast<std::size_t>(j) <= i) continue;
                            const auto& sB = spheres[static_cast<std::size_t>(j)];
                            if (a.isStatic && sB.isStatic) continue;
                            glm::vec3 d = sB.pos - a.pos;
                            f32 rSum = a.rad + sB.rad;
                            f32 dist2 = glm::dot(d, d);
                            if (dist2 < rSum * rSum) {
                                f32 dist = std::sqrt(std::max(1e-8f, dist2));
                                glm::vec3 n = dist > 1e-4f ? d / dist : glm::vec3(0, 1, 0);
                                contacts.push_back({a.e, sB.e, a.pos + n * a.rad, n, rSum - dist});
                            }
                        }
                    }
                }
            }
        }
        // Check non-sphere colliders (planes/boxes) against all spheres AND against each other
        for (std::size_t ni = 0; ni < nonSpheres.size(); ++ni) {
            Entity eNS = nonSpheres[ni];
            const auto& colNS = reg.get<Collider>(eNS);
            const auto& rbNS  = reg.get<RigidBody>(eNS);
            const auto& tfNS  = reg.get<Transform>(eNS);
            for (const auto& s : spheres) {
                if (rbNS.isStatic && s.isStatic) continue;
                if (colNS.shape == ColliderShape::Plane) {
                    checkPlane(eNS, colNS, s.e, reg.get<Collider>(s.e), reg.get<Transform>(s.e));
                } else if (colNS.shape == ColliderShape::Box) {
                    glm::mat3 R = glm::mat3_cast(tfNS.rotation);
                    glm::vec3 localP = glm::transpose(R) * (s.pos - tfNS.position);
                    glm::vec3 clamped = glm::clamp(localP, -colNS.halfExtents, colNS.halfExtents);
                    glm::vec3 worldClosest = tfNS.position + R * clamped;
                    glm::vec3 d = s.pos - worldClosest;
                    f32 dist2 = glm::dot(d, d);
                    if (dist2 < s.rad * s.rad) {
                        f32 dist = std::sqrt(std::max(1e-8f, dist2));
                        glm::vec3 n = dist > 1e-4f ? d / dist : glm::vec3(0, 1, 0);
                        contacts.push_back({eNS, s.e, worldClosest, n, s.rad - dist});
                    }
                }
            }
            for (std::size_t nj = ni + 1; nj < nonSpheres.size(); ++nj) {
                Entity eNS2 = nonSpheres[nj];
                const auto& rbNS2  = reg.get<RigidBody>(eNS2);
                if (rbNS.isStatic && rbNS2.isStatic) continue;
                const auto& colNS2 = reg.get<Collider>(eNS2);
                const auto& tfNS2  = reg.get<Transform>(eNS2);
                if (colNS.shape == ColliderShape::Plane && colNS2.shape != ColliderShape::Plane) {
                    checkPlane(eNS, colNS, eNS2, colNS2, tfNS2);
                } else if (colNS2.shape == ColliderShape::Plane && colNS.shape != ColliderShape::Plane) {
                    checkPlane(eNS2, colNS2, eNS, colNS, tfNS);
                } else if (colNS.shape == ColliderShape::Box && colNS2.shape == ColliderShape::Box) {
                    checkOBBvsOBB(eNS, tfNS, colNS.halfExtents * glm::abs(tfNS.scale),
                                  eNS2, tfNS2, colNS2.halfExtents * glm::abs(tfNS2.scale));
                }
            }
        }
    } else for (std::size_t i = 0; i < bodies.size(); ++i) {
        Entity ea = bodies[i];
        if (!reg.has<Collider>(ea) || !reg.has<Transform>(ea)) continue;
        const auto& rbA = reg.get<RigidBody>(ea);
        const auto& colA = reg.get<Collider>(ea);
        const auto& tfA = reg.get<Transform>(ea);

        for (std::size_t j = i + 1; j < bodies.size(); ++j) {
            Entity eb = bodies[j];
            if (!reg.has<Collider>(eb) || !reg.has<Transform>(eb)) continue;
            const auto& rbB = reg.get<RigidBody>(eb);
            if (rbA.isStatic && rbB.isStatic) continue;

            const auto& colB = reg.get<Collider>(eb);
            const auto& tfB = reg.get<Transform>(eb);

            if (colA.shape == ColliderShape::Plane && colB.shape != ColliderShape::Plane) {
                checkPlane(ea, colA, eb, colB, tfB);
                continue;
            }
            if (colB.shape == ColliderShape::Plane && colA.shape != ColliderShape::Plane) {
                checkPlane(eb, colB, ea, colA, tfA);
                continue;
            }

            if (colA.shape == ColliderShape::Sphere && colB.shape == ColliderShape::Sphere) {
                glm::vec3 d = tfB.position - tfA.position;
                f32 dist2 = glm::dot(d, d);
                f32 rSum = colA.radius + colB.radius;
                if (dist2 < rSum * rSum) {
                    f32 dist = std::sqrt(std::max(1e-8f, dist2));
                    glm::vec3 n = dist > 1e-4f ? d / dist : glm::vec3(0, 1, 0);
                    contacts.push_back({ea, eb, tfA.position + n * colA.radius, n, rSum - dist});
                }
            } else if ((colA.shape == ColliderShape::Sphere && colB.shape == ColliderShape::Box) ||
                       (colA.shape == ColliderShape::Box && colB.shape == ColliderShape::Sphere)) {
                bool aIsSphere = (colA.shape == ColliderShape::Sphere);
                Entity eS = aIsSphere ? ea : eb;
                Entity eBox = aIsSphere ? eb : ea;
                const auto& tfS = aIsSphere ? tfA : tfB;
                const auto& tfBox = aIsSphere ? tfB : tfA;
                const auto& cS = aIsSphere ? colA : colB;
                const auto& cBox = aIsSphere ? colB : colA;

                glm::mat3 R = glm::mat3_cast(tfBox.rotation);
                glm::vec3 localP = glm::transpose(R) * (tfS.position - tfBox.position);
                glm::vec3 clamped = glm::clamp(localP, -cBox.halfExtents, cBox.halfExtents);
                glm::vec3 worldClosest = tfBox.position + R * clamped;
                glm::vec3 d = tfS.position - worldClosest;
                f32 dist2 = glm::dot(d, d);
                if (dist2 < cS.radius * cS.radius) {
                    f32 dist = std::sqrt(std::max(1e-8f, dist2));
                    glm::vec3 n = dist > 1e-4f ? d / dist : glm::vec3(0, 1, 0);
                    contacts.push_back({eBox, eS, worldClosest, n, cS.radius - dist});
                }
            } else if (colA.shape == ColliderShape::Box && colB.shape == ColliderShape::Box) {
                checkOBBvsOBB(ea, tfA, colA.halfExtents * glm::abs(tfA.scale),
                              eb, tfB, colB.halfExtents * glm::abs(tfB.scale));
            }
        }
    }

    for (const auto& c : contacts) {
        applyPositionalCorrection(reg, c);
    }
    for (int iter = 0; iter < 6; ++iter) {
        for (const auto& c : contacts) {
            resolveContactVelocity(reg, c);
        }
    }

    // Dynamic Spheres vs Static Triangle Mesh BVHs (Sponza columns, walls, arches, stairs, Jungle pyramid)
    syncStaticColliders(scene);
    if (!m_staticInstances.empty()) {
        const auto& meshes = scene.meshes();
        for (Entity e : bodies) {
            auto& rb = reg.get<RigidBody>(e);
            if (rb.isStatic || rb.isKinematic || rb.invMass <= 0.0f) continue;
            if (!reg.has<Collider>(e) || !reg.has<Transform>(e)) continue;
            const auto& col = reg.get<Collider>(e);
            if (col.shape != ColliderShape::Sphere) continue;
            auto& tf = reg.get<Transform>(e);

            std::vector<StaticSphereContact> staticContacts;
            glm::vec3 sp = tf.position;
            const f32 rad = col.radius;
            const auto& sphereCandidates = nearby(sp - glm::vec3(rad), sp + glm::vec3(rad));
            for (const auto& inst : sphereCandidates) {
                if (!sphereOverlapAABB(sp, rad, inst.worldMin, inst.worldMax)) continue;
                if(reg.has<MeshRenderer>(inst.entity) && !reg.get<MeshRenderer>(inst.entity).visible) continue;
                ensureMeshBVH(scene, inst.meshId);
                if (!m_meshBvhs[inst.meshId]) continue;
                const auto bvh = m_meshBvhs[inst.meshId]->view();
                if (bvh.nodes.empty()) continue;

                const MeshData& mesh = meshes[inst.meshId];
                glm::vec3 localP = glm::vec3(inst.invWorld * glm::vec4(sp, 1.0f));
                f32 localR = rad * inst.maxInvScale;

                u32 stack[64];
                u32 spIdx = 0;
                stack[spIdx++] = 0u;
                while (spIdx > 0u) {
                    const TriBVHNode& node = bvh.nodes[stack[--spIdx]];
                    if (!sphereOverlapAABB(localP, localR, node.bmin, node.bmax)) continue;
                    if (node.triCount > 0u) {
                        for (u32 k = 0; k < node.triCount; ++k) {
                            u32 ti = bvh.triIndices[node.leftFirst + k];
                            const glm::vec3& a = mesh.positionAt(mesh.indices[ti * 3 + 0]);
                            const glm::vec3& b = mesh.positionAt(mesh.indices[ti * 3 + 1]);
                            const glm::vec3& c = mesh.positionAt(mesh.indices[ti * 3 + 2]);
                            glm::vec3 qLocal = closestPointOnTriangle(localP, a, b, c);
                            glm::vec3 qWorld = glm::vec3(inst.world * glm::vec4(qLocal, 1.0f));
                            glm::vec3 diff = sp - qWorld;
                            f32 d2 = glm::dot(diff, diff);
                            if (d2 < rad * rad) {
                                f32 dist = std::sqrt(std::max(1e-10f, d2));
                                glm::vec3 wn = (dist > 1e-4f) ? (diff / dist) : glm::vec3(0.0f, 1.0f, 0.0f);
                                staticContacts.push_back({qWorld, wn, rad - dist});
                            }
                        }
                    } else {
                        if (spIdx + 2u < 64u) {
                            stack[spIdx++] = node.leftFirst;
                            stack[spIdx++] = node.leftFirst + 1u;
                        }
                    }
                }
            }

            if (!staticContacts.empty()) {
                std::sort(staticContacts.begin(), staticContacts.end(), [](const StaticSphereContact& x, const StaticSphereContact& y) {
                    return x.penetration > y.penetration;
                });
                const std::size_t keepN = std::min<std::size_t>(staticContacts.size(), 6u);
                staticContacts.resize(keepN);
                // Resolve deepest positional push once + deduplicated normal directions
                tf.position += staticContacts[0].normal * std::max(0.0f, staticContacts[0].penetration - 0.001f);
                for (std::size_t k = 1; k < staticContacts.size(); ++k) {
                    const auto& c = staticContacts[k];
                    f32 d = glm::dot(tf.position - c.point, c.normal);
                    if (d < rad - 0.001f) {
                        tf.position += c.normal * ((rad - 0.001f) - d) * 0.5f;
                    }
                }
                for (int iter = 0; iter < 4; ++iter) {
                    for (const auto& c : staticContacts) {
                        resolveStaticSphereImpulse(rb, tf, c);
                    }
                }
            }
        }
    }
}

void PhysicsWorld::stepCloth(Scene& scene, f32 subDt, f32 totalTime) {
    auto& reg = scene.registry();
    reg.each<ClothBody>([&](Entity, ClothBody& cloth) {
        const std::size_t n = cloth.positions.size();
        if (n == 0) return;

        // Predict positions under gravity + storm-coupled curl wind + interactive firebending force fields
        const f32 stormMul = windStrength * (1.0f + scene.runtimeRainIntensity() * 1.15f);
        for (std::size_t i = 0; i < n; ++i) {
            if (cloth.invMasses[i] <= 0.0f) continue;
            glm::vec3 p = cloth.positions[i];
            glm::vec3 vel = (p - cloth.prevPositions[i]) * cloth.damping / subDt;

            f32 gust = std::sin(totalTime * 2.1f + p.x * 2.3f + p.y * 1.1f) * 0.75f
                     + std::cos(totalTime * 3.4f - p.x * 3.1f + p.y * 0.7f) * 0.45f;
            glm::vec3 windForce(
                1.35f * stormMul * std::sin(totalTime * 1.3f + p.y * 1.2f + p.x * 0.8f),
                0.35f * stormMul * std::cos(totalTime * 2.3f + p.x * 1.7f),
                (2.8f + 2.4f * gust) * stormMul
            );
            glm::vec3 fireAccel = evalFireForcesAccelAt(scene, p) * 0.65f;

            vel += (gravity + windForce * cloth.windScale + fireAccel) * subDt;
            cloth.prevPositions[i] = p;
            cloth.positions[i] = p + vel * subDt;
        }

        // XPBD distance + bending constraint iterations
        const f32 invDt2 = 1.0f / (subDt * subDt);
        for (int iter = 0; iter < 5; ++iter) {
            for (const auto& c : cloth.constraints) {
                f32 wA = cloth.invMasses[c.a];
                f32 wB = cloth.invMasses[c.b];
                f32 wSum = wA + wB;
                if (wSum <= 0.0f) continue;

                glm::vec3 delta = cloth.positions[c.a] - cloth.positions[c.b];
                f32 len = glm::length(delta);
                if (len < 1e-6f) continue;

                f32 err = len - c.restLength;
                f32 alpha = c.compliance * invDt2;
                f32 corr = err / (wSum + alpha);
                glm::vec3 dir = delta / len;

                cloth.positions[c.a] -= dir * (corr * wA);
                cloth.positions[c.b] += dir * (corr * wB);
            }

            // Floor plane clamp
            for (std::size_t i = 0; i < n; ++i) {
                if (cloth.invMasses[i] > 0.0f && cloth.positions[i].y < 0.03f) {
                    cloth.positions[i].y = 0.03f;
                }
            }
        }
    });
}

// Keep every overlapping instance in original order and preserve full height
// so stacked floors never alias. Long rays use the original traversal.
// Keep a working set for the player, pedestrians and each axle. Exact leaf
// transforms are still read on every query. Topology and debris invalidate all areas.
void PhysicsWorld::rebuildAreaTree() const {
    m_areaTree.clear();
    m_areaOrder.resize(m_staticEnd);
    for(size_t i=0;i<m_staticEnd;++i)m_areaOrder[i]=i;
    auto build=[&](auto&& self,size_t first,size_t end)->size_t{
        const size_t index=m_areaTree.size();
        AreaNode node{glm::vec2(1e30f),glm::vec2(-1e30f),first,end-first,0};
        for(size_t i=first;i<end;++i){
            const auto& inst=m_staticInstances[m_areaOrder[i]];
            node.lo=glm::min(node.lo,glm::vec2(inst.worldMin.x,inst.worldMin.z));
            node.hi=glm::max(node.hi,glm::vec2(inst.worldMax.x,inst.worldMax.z));
        }
        m_areaTree.push_back(node);
        if(end-first>12){
            const int axis=node.hi.x-node.lo.x>node.hi.y-node.lo.y?0:2;
            auto center=[&](size_t i){
                auto& inst=m_staticInstances[i];
                return inst.worldMin[axis]+inst.worldMax[axis];
            };
            auto mid=(first+end)/2;
            auto begin=m_areaOrder.begin();
            std::nth_element(begin+first,begin+mid,begin+end,[&](size_t i,size_t j){return center(i)<center(j);});
            self(self,first,mid);
            auto right=self(self,mid,end);
            m_areaTree[index].right=right;
        }
        return index;
    };
    if(m_staticEnd)build(build,0,m_staticEnd);
}

const PhysicsWorld::QueryArea& PhysicsWorld::queryArea(glm::vec3 lo,glm::vec3 hi) const {
    // Stream the local working set. A long drive must not evict the
    // player's current cell merely because a distant route just missed.
    auto* victim=&m_areas[0];
    const auto stamp=++m_nextArea;
    for(auto& area:m_areas) {
        if(lo.x>=area.lo.x && lo.z>=area.lo.y && hi.x<=area.hi.x && hi.z<=area.hi.y){
            area.lastUse=stamp;
            return area;
        }
        if(area.lastUse<victim->lastUse) victim=&area;
    }
    auto& a=*victim;
    a.lastUse=stamp;
    if(a.solids.capacity()>4096) decltype(a.solids){}.swap(a.solids);
    a.lo=glm::vec2(lo.x,lo.z)-2.f;a.hi=glm::vec2(hi.x,hi.z)+2.f;
    a.solids.clear();a.doors.clear();
    auto& ids=m_areaMatches;
    ids.clear();
    auto select=[&](size_t id){
        const auto& inst=m_staticInstances[id];
        if(inst.worldMax.x>=a.lo.x && inst.worldMax.z>=a.lo.y &&
           inst.worldMin.x<=a.hi.x && inst.worldMin.z<=a.hi.y)ids.push_back(id);
    };
    auto visit=[&](auto&& self,size_t i)->void{
        auto& node=m_areaTree[i];
        if(node.hi.x<a.lo.x || node.hi.y<a.lo.y || node.lo.x>a.hi.x || node.lo.y>a.hi.y)return;
        if(node.right){self(self,i+1);self(self,node.right);}
        else for(size_t k=node.start;k<node.start+node.count;++k)select(m_areaOrder[k]);
    };
    if(!m_areaTree.empty())visit(visit,0);
    for (u32 movedIdx : m_movedStaticSlots) select(movedIdx);
    std::sort(ids.begin(),ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    for(size_t i=m_staticEnd;i<m_staticInstances.size();++i)select(i);
    if(street_perf::enabled && aether::envCStr("IV_CHECK_AREA_TREE")){
        size_t k=0;
        for(size_t i=0;i<m_staticInstances.size();++i){
            auto& v=m_staticInstances[i];
            if(v.worldMin.x>a.hi.x || v.worldMin.z>a.hi.y || v.worldMax.x<a.lo.x || v.worldMax.z<a.lo.y)continue;
            if(k>=ids.size() || ids[k++]!=i)throw std::logic_error("area tree query mismatch");
        }
        if(k!=ids.size())throw std::logic_error("area tree duplicate");
    }
    for(size_t i:ids)a.solids.push_back(m_staticInstances[i]);
    for(size_t i:m_allDoors){
        auto p=m_doorReach[i];
        if(p.x+p.w>=a.lo.x && p.z+p.w>=a.lo.y && p.x-p.w<=a.hi.x && p.z-p.w<=a.hi.y)
            a.doors.push_back(i);
    }
    return a;
}
const std::vector<StaticColliderInstance>& PhysicsWorld::nearby(glm::vec3 lo, glm::vec3 hi) const {
    return hi.x-lo.x>22.f || hi.z-lo.z>22.f ? m_staticInstances : queryArea(lo,hi).solids;
}
const std::vector<size_t>& PhysicsWorld::nearbyDoors(glm::vec3 lo,glm::vec3 hi) const {
    return hi.x-lo.x>22.f || hi.z-lo.z>22.f ? m_allDoors : queryArea(lo,hi).doors;
}

// Slab interval in world-distance units. Inside rays see the exit face.
static bool boxContact(glm::vec3 o, glm::vec3 d, glm::vec3 half, float limit,
                       bool sweep, float& t, glm::vec3& n) {
    float enter=-1e30f, leave=1e30f, gap=1e30f;
    glm::vec3 a(0), b(0), nearest(0);
    for(int i=0;i<3;++i) {
        const float g=half[i]-std::abs(o[i]);
        if(g<gap) {gap=g; nearest=glm::vec3(0); nearest[i]=o[i]<0?-1.f:1.f;}
        if(std::abs(d[i])<1e-8f) {if(g<0) return false; continue;}
        const float sign=d[i]>0?1.f:-1.f;
        const float lo=(-sign*half[i]-o[i])/d[i], hi=(sign*half[i]-o[i])/d[i];
        if(lo>enter) {enter=lo; a=glm::vec3(0); a[i]=-sign;}
        if(hi<leave) {leave=hi; b=glm::vec3(0); b[i]=sign;}
        if(leave<enter) return false;
    }
    if(sweep && gap>=0) {t=0; n=nearest;}
    else if(enter>=0) {t=enter; n=a;}
    else {t=leave; n=b;}
    return t>=0 && t<=limit;
}

// A pane and its rails have different lifetimes. Query each in leaf space.
static bool leafContact(const Scene::InteractiveDoor& door,glm::vec3 o,glm::vec3 d,glm::vec3 half,
                        float limit,bool sweep,float& t,glm::vec3& normal,bool& pane,float* depth=nullptr){
    pane=false;
    auto opening=door.paneOpening;
    if(opening.x<=0 || opening.y<=0) {
        if(!boxContact(o,d,half,limit,sweep,t,normal)) return false;
        if(depth) *depth=std::max(0.f,glm::dot(half-glm::abs(o),glm::abs(normal)));
        return true;
    }
    bool found=false;
    const auto h=door.colliderHalfExtents;
    const auto pad=half-h;
    auto test=[&](glm::vec3 center,glm::vec3 ext,bool isPane){
        float candidate; glm::vec3 n;
        if(boxContact(o-center,d,ext+pad,limit,sweep,candidate,n)){
            if(sweep && pad.y>pad.x && glm::dot(d,d)>0 && glm::dot(n,d)>=-1e-6f) return;
            t=limit=candidate;normal=n;pane=isPane;found=true;
            if(depth) *depth=std::max(0.f,glm::dot(ext+pad-glm::abs(o-center),glm::abs(n)));
        }
    };
    if(!door.glassBroken) test({},glm::vec3(opening,.006f),true);
    for(float side:{-1.f,1.f}){
        test({side*(h.x+opening.x)*.5f,0,0},{(h.x-opening.x)*.5f,h.y,h.z},false);
        test({0,side*(h.y+opening.y)*.5f,0},{opening.x,(h.y-opening.y)*.5f,h.z},false);
    }
    return found;
}

PhysicsRayHit PhysicsWorld::sweepCamera(const Scene& scene, glm::vec3 from, glm::vec3 to, f32 radius, f32 axisHeight, i32 ignoreVehicle) const {
    PhysicsRayHit hit{};
    const glm::vec3 delta=to-from;
    hit.distance=glm::length(delta);
    const glm::vec3 dir=hit.distance>0 ? delta/hit.distance : glm::vec3(0);
    thread_local std::vector<u32> stack;
    stack.reserve(96);
    syncStaticColliders(scene);
    const glm::vec3 axis(0,axisHeight,0);
    const glm::vec3 lo=glm::min(from,to)-radius, hi=glm::max(from,to)+radius+axis;
    auto away=[](glm::vec3 a,glm::vec3 b,glm::vec3 l,glm::vec3 h){
        return glm::any(glm::lessThan(b,l)) || glm::any(glm::greaterThan(a,h));
    };
    static const bool trace=street_perf::enabled && aether::envCStr("IV_CHECK_SWEEP");
    static const bool baseline=aether::envCStr("IV_BOX_SWEEP")!=nullptr;
    auto scan=[&](bool roundBounds){
        for (const auto& inst : nearby(lo,hi)) {
            if (away(inst.worldMin,inst.worldMax,lo,hi)) continue;
            if (inst.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(inst.entity) &&
                !scene.registry().get<MeshRenderer>(inst.entity).visible) continue;
            ensureMeshBVH(scene,inst.meshId);
            const auto& tree=m_meshBvhs[inst.meshId];
            if (!tree) continue;
            const auto bvh=tree->view();
            if (bvh.nodes.empty()) continue;
            auto local=[&](glm::vec3 p){return glm::vec3(inst.invWorld*glm::vec4(p,1.f));};
            const auto a=local(from),b=local(from+dir*hit.distance);
            const auto offset=glm::mat3(inst.invWorld)*axis;
            auto lower=glm::min(a,b)+glm::min(offset,glm::vec3(0));
            auto upper=glm::max(a,b)+glm::max(offset,glm::vec3(0));
            float limit=hit.distance;
            const auto l=lower-radius*inst.maxInvScale;
            const float conservative=(radius+.0002f)*inst.maxInvScale+.0001f;
            unsigned leaves=0;
            const auto h=glm::max(a,b)+glm::max(offset,glm::vec3(0))+radius*inst.maxInvScale;
            const MeshData& mesh=scene.meshes()[inst.meshId];
            auto vertex=[&](u32 i){return glm::vec3(inst.world*glm::vec4(mesh.positionAt(mesh.indices[i]),1.f));};
            stack.assign(1,0u);
            while(!stack.empty()) {
                const auto& node=bvh.nodes[stack.back()];
                stack.pop_back();
                if (away(node.bmin,node.bmax,l,h)) continue;
                // Minkowski sum with a ball, not a cube. The distance between
                // bounding boxes underestimates the true spine/triangle gap.
                if(roundBounds){
                    if(limit>hit.distance){
                        limit=hit.distance;
                        const auto end=local(from+dir*limit);
                        lower=glm::min(a,end)+glm::min(offset,glm::vec3(0));
                        upper=glm::max(a,end)+glm::max(offset,glm::vec3(0));
                    }
                    const auto gap=glm::max(glm::max(lower-node.bmax,node.bmin-upper),glm::vec3(0));
                    if(glm::dot(gap,gap)>conservative*conservative)continue;
                }
                if (!node.triCount) {
                    stack.push_back(node.leftFirst);
                    stack.push_back(node.leftFirst+1);
                    continue;
                }
                for (u32 j=0;j<node.triCount;++j) {
                    const u32 ti=3*bvh.triIndices[node.leftFirst+j];
                    const auto x=vertex(ti),y=vertex(ti+1),z=vertex(ti+2);
                    if (away(glm::min(x,glm::min(y,z)),glm::max(x,glm::max(y,z)),lo,hi)) continue;
                    // Conservative advancement against the supporting plane of the
                    // nearest feature. Works on both sides, including edges and tips.
                    ++leaves;
                    float t=0;
                    for (int iter=0;iter<32 && t<=hit.distance;++iter) {
                        auto p=from+dir*t;
                        const auto q=spineContact(p,axisHeight,x,y,z);
                        const float dist=glm::length(p-q);
                        if (!(dist>1e-7f)) {
                            hit={true,inst.entity,-1,t,q,from!=to?-dir:glm::vec3(0,1,0)};
                            break;
                        }
                        const auto n=(p-q)/dist;
                        if(axisHeight>0 && from!=to){
                            const auto face=glm::cross(y-x,z-x);
                            const bool ramp=std::abs(face.y)>=.55f*glm::length(face);
                            if((ramp && n.y>=.55f && q.y<=from.y-radius+.0001f) ||
                               (ramp && n.y>.55f && std::abs(glm::dot(n,glm::normalize(face)))>.9999f) ||
                               glm::dot(dir,n)>=-1e-6f) break;
                        }
                        if (dist < radius + 0.00005f) {
                            hit={true,inst.entity,-1,t,q,n,std::max(0.f,radius-dist)};
                            break;
                        }
                        const float closing=-glm::dot(n,dir);
                        if (closing<=1e-6f) break;
                        t+=(dist-radius)/closing;
                    }
                }
            }
            if(trace && leaves>500){
                static thread_local unsigned reports=0;
                if(reports++<12)AETHER_INFO("SweepCost","%s %u faces r=%.3f h=%.3f",mesh.name.c_str(),leaves,radius,axisHeight);
            }
        }
    };
    const auto empty=hit;
    scan(!baseline);
    if(trace){
        const auto result=hit;
        hit=empty;
        scan(false);
        if(hit.hit!=result.hit || hit.entity!=result.entity || hit.distance!=result.distance ||
           hit.normal!=result.normal || hit.point!=result.point || hit.penetration!=result.penetration)
            throw std::logic_error("Rounded capsule query changed contact");
        hit=result;
    }
    const auto& doors = scene.interactiveDoors();
    for (auto di : nearbyDoors(lo,hi)) {
        const auto& door = doors[di];
        if (away(door.currentWorldMin, door.currentWorldMax, lo, hi)) continue;
        const glm::vec3 ro = glm::vec3(door.currentColliderInvWorld * glm::vec4(from+axis*.5f, 1.0f));
        const glm::vec3 rd = glm::vec3(door.currentColliderInvWorld * glm::vec4(dir, 0.0f));
        const glm::vec3 he = door.colliderHalfExtents + glm::vec3(radius)+glm::abs(glm::mat3(door.currentColliderInvWorld)*axis)*.5f;
        float tmin; glm::vec3 hitN;
        bool pane=false; float depth=0;
        if (leafContact(door,ro,rd,he,hit.distance,true,tmin,hitN,pane,&depth) && (axisHeight<=0 || from==to || glm::dot(hitN,rd)<-1e-6f)) {
            const glm::vec3 nW = glm::normalize(glm::mat3(door.currentColliderWorld) * hitN);
            const Entity de = door.prop.entries.empty() ? INVALID_ENTITY : door.prop.entries[0].entity;
            hit = {true, de, static_cast<i32>(di), tmin, from + dir * tmin, nW,
                depth};
        }
    }
    // Live O(N) camera sweep against drivable vehicles (prevents 3P camera clipping through cars!)
    for (const auto& veh : m_vehicleObbs) {
        if (veh.vehicleIndex == m_ignoreVehicleIdx || veh.vehicleIndex == ignoreVehicle) continue;
        if (away(veh.worldMin, veh.worldMax, lo, hi)) continue;
        const glm::vec3 ro = glm::vec3(veh.invWorld * glm::vec4(from+axis*.5f, 1.0f));
        const glm::vec3 rd = glm::vec3(veh.invWorld * glm::vec4(dir, 0.0f));
        const glm::vec3 he = veh.halfExtents + glm::vec3(radius)+glm::abs(glm::mat3(veh.invWorld)*axis)*.5f;
        float tmin; glm::vec3 hitN;
        if (boxContact(ro,rd,he,hit.distance,true,tmin,hitN) && (axisHeight<=0 || from==to || glm::dot(hitN,rd)<-1e-6f)) {
            const glm::vec3 nW = glm::normalize(glm::mat3(veh.world) * hitN);
            hit = {true, INVALID_ENTITY, -1, tmin, from + dir * tmin, nW,
                std::max(0.f,glm::dot(he-glm::abs(ro),glm::abs(hitN)))};
        }
    }
    return hit;
}

// Continuous SAT for a translating chassis at the current substep yaw.
// Intersect time intervals on the three hull axes, face and nine edge axes.
// Vehicle pairs have their own impulse solver and never enter this query.
PhysicsRayHit PhysicsWorld::sweepVehicle(const Scene& scene,glm::vec3 from,glm::vec3 to,
                                         glm::vec3 lateral,glm::vec3 half) const {
    syncStaticColliders(scene);
    PhysicsRayHit best{};
    const glm::vec3 travel=to-from,up(0,1,0),forward=glm::cross(lateral,up);
    const glm::vec3 axes[]={lateral,up,forward};
    const auto extent=glm::abs(lateral)*half.x+up*half.y+glm::abs(forward)*half.z;
    const auto lo=glm::min(from,to)-extent,hi=glm::max(from,to)+extent;
    auto away=[](auto a,auto b,auto l,auto h){
        return glm::any(glm::lessThan(b,l)) || glm::any(glm::greaterThan(a,h));
    };
    float earliest=1.f;
    auto face=[&](Entity e,int door,glm::vec3 a,glm::vec3 b,glm::vec3 c){
        if(away(glm::min(a,glm::min(b,c)),glm::max(a,glm::max(b,c)),lo,hi))return;
        auto normal=glm::cross(b-a,c-a);
        if(glm::dot(normal,normal)<1e-15f)return;
        float entry=-1e20f,exit=1.f,depth=1e20f;
        glm::vec3 direction{},mtv{};
        auto test=[&](glm::vec3 n){
            float len=glm::length(n);
            if(len<1e-8f)return true;
            n/=len;
            float r=half.x*std::abs(glm::dot(n,lateral))+half.y*std::abs(n.y)+half.z*std::abs(glm::dot(n,forward));
            float x=glm::dot(a-from,n),y=glm::dot(b-from,n),z=glm::dot(c-from,n);
            float l=std::min({x,y,z})-r,h=std::max({x,y,z})+r;
            if(-l<depth){depth=-l;mtv=-n;}
            if(h<depth){depth=h;mtv=n;}
            float v=glm::dot(travel,n);
            if(std::abs(v)<1e-8f)return l<=0 && h>=0;
            float start=(v>0?l:h)/v;
            if(start>entry){entry=start;direction=v>0?-n:n;}
            exit=std::min(exit,(v>0?h:l)/v);
            return entry<=exit && exit>=0 && entry<=earliest;
        };
        if(!test(normal))return;
        for(auto axis:axes){
            if(!test(axis))return;
            for(auto edge:{b-a,c-b,a-c})if(!test(glm::cross(edge,axis)))return;
        }
        auto n=entry<0?mtv:direction;
        if(std::abs(n.y)>.65f)return;
        float horizontal=std::hypot(n.x,n.z);
        float t=std::max(0.f,entry);
        float push=((entry<0?depth:0.f)-(1.f-t)*glm::dot(travel,n))/horizontal;
        if(push<=.00001f || (t==earliest && push<=best.penetration))return;
        n=glm::vec3(n.x,0,n.z)/horizontal;
        auto center=from+travel*t;
        auto contact=closestPointOnTriangle(center,a,b,c);
        earliest=t;
        best={true,e,door,glm::length(travel)*t,contact,n,push};
    };
    thread_local std::vector<u32> stack;
    for(const auto& inst:nearby(lo,hi)){
        if(away(inst.worldMin,inst.worldMax,lo,hi))continue;
        if(scene.registry().has<MeshRenderer>(inst.entity) && !scene.registry().get<MeshRenderer>(inst.entity).visible)continue;
        ensureMeshBVH(scene,inst.meshId);
        const auto& tree=m_meshBvhs[inst.meshId];
        if(!tree)continue;
        auto bvh=tree->view();
        if(bvh.nodes.empty())continue;
        const auto& mesh=scene.meshes()[inst.meshId];
        glm::vec3 center=inst.invWorld*glm::vec4((lo+hi)*.5f,1);
        glm::vec3 span{};
        for(int i=0;i<3;++i)span+=glm::abs(glm::vec3(inst.invWorld[i]))*((hi[i]-lo[i])*.5f);
        auto vertex=[&](u32 i){return glm::vec3(inst.world*glm::vec4(mesh.positionAt(mesh.indices[i]),1));};
        stack.assign(1,0);
        while(!stack.empty()){
            const auto& node=bvh.nodes[stack.back()];stack.pop_back();
            if(away(node.bmin,node.bmax,center-span,center+span))continue;
            if(!node.triCount){stack.push_back(node.leftFirst);stack.push_back(node.leftFirst+1);continue;}
            for(u32 j=0;j<node.triCount;++j){
                auto i=3*bvh.triIndices[node.leftFirst+j];
                face(inst.entity,-1,vertex(i),vertex(i+1),vertex(i+2));
            }
        }
    }
    for(auto i:nearbyDoors(lo,hi)){
        const auto& d=scene.interactiveDoors()[i];
        if(away(d.currentWorldMin,d.currentWorldMax,lo,hi))continue;
        const auto e=d.prop.entries.empty()?INVALID_ENTITY:d.prop.entries.front().entity;
        // Use the remaining jambs after a break, never an invisible pane.
        const auto& h=d.colliderHalfExtents;
        auto strip=[&](float x0,float x1){
            if(x1<=x0)return;
            auto point=[&](float x,float y,float z){return glm::vec3(d.currentColliderWorld*glm::vec4(x,y,z,1));};
            for(float z:{-h.z,h.z}){
                auto a=point(x0,-h.y,z),b=point(x1,-h.y,z),c=point(x1,h.y,z),f=point(x0,h.y,z);
                face(e,int(i),a,b,c);face(e,int(i),a,c,f);
            }
        };
        if(d.glassBroken && d.paneOpening.x>0){
            strip(-h.x,-d.paneOpening.x);strip(d.paneOpening.x,h.x);
        }else strip(-h.x,h.x);
    }
    return best;
}

PhysicsRayHit PhysicsWorld::raycast(const Scene& scene, glm::vec3 origin, glm::vec3 dir, f32 maxDist,
                                    bool includeStaticMeshes, const Entity* ignoreEntities, std::size_t ignoreCount,
                                    bool includeSkinnedMeshes, bool viewportPick, bool includeVehicles, bool supportOnly) const {
    PhysicsRayHit best{};
    best.distance = maxDist;
    const auto& reg = scene.registry();
    if (!(maxDist>0) || !(glm::dot(dir,dir)>1e-16f)) return best;
    glm::vec3 d = glm::normalize(dir);

    auto isIgnored = [&](Entity e) -> bool {
        if (!ignoreEntities || ignoreCount == 0) return false;
        for (std::size_t ii = 0; ii < ignoreCount; ++ii) {
            if (ignoreEntities[ii] == e) return true;
        }
        return false;
    };

    for (Entity e : reg.view<Collider>()) {
        if (isIgnored(e)) continue;
        if (!reg.has<RigidBody>(e) || !reg.has<Transform>(e)) continue;
        const auto& rb = reg.get<RigidBody>(e);
        if (rb.isStatic) continue;

        const auto& col = reg.get<Collider>(e);
        const auto& tf = reg.get<Transform>(e);

        if (col.shape == ColliderShape::Sphere) {
            const f32 sMax = std::max({std::abs(tf.scale.x), std::abs(tf.scale.y), std::abs(tf.scale.z)});
            const f32 rad = col.radius * sMax;
            glm::vec3 oc = origin - tf.position;
            f32 b = glm::dot(oc, d);
            f32 c = glm::dot(oc, oc) - rad * rad;
            f32 disc = b * b - c;
            if (disc >= 0.0f) {
                f32 t = -b - std::sqrt(disc);
                if (t > 0.01f && t < best.distance) {
                    best.hit = true;
                    best.entity = e;
                    best.distance = t;
                    best.point = origin + d * t;
                    best.normal = glm::normalize(best.point - tf.position);
                }
            }
        } else if (col.shape == ColliderShape::Box) {
            const glm::vec3 he = col.halfExtents * glm::abs(tf.scale);
            // Conservative sphere around the OBB. Common short wheel,
            // pedestrian and rubble rays miss most moving props.
            const auto delta=tf.position-origin;
            const float along=std::clamp(glm::dot(delta,d),0.f,best.distance);
            const auto miss=delta-along*d;
            if(glm::dot(miss,miss)>glm::dot(he,he)*1.0001f+1e-5f) continue;
            const auto inverseRotation=glm::transpose(glm::mat3_cast(tf.rotation));
            glm::vec3 ro = inverseRotation * -delta;
            glm::vec3 rd = inverseRotation * d;
            const auto R=glm::transpose(inverseRotation);
            f32 tmin = 0.01f, tmax = best.distance;
            glm::vec3 hitN(0.0f, 1.0f, 0.0f);
            bool ok = true;
            for (int a = 0; a < 3; ++a) {
                if (std::abs(rd[a]) < 1e-6f) {
                    if (ro[a] < -he[a] || ro[a] > he[a]) { ok = false; break; }
                } else {
                    f32 invD = 1.0f / rd[a];
                    f32 t1 = (-he[a] - ro[a]) * invD;
                    f32 t2 = ( he[a] - ro[a]) * invD;
                    f32 s = -1.0f;
                    if (t1 > t2) { std::swap(t1, t2); s = 1.0f; }
                    if (t1 > tmin) {
                        tmin = t1;
                        hitN = glm::vec3(0.0f);
                        hitN[a] = s;
                    }
                    tmax = std::min(tmax, t2);
                    if (tmin > tmax) { ok = false; break; }
                }
            }
            if (ok && tmin < best.distance) {
                best.hit = true;
                best.entity = e;
                best.distance = tmin;
                best.point = origin + d * tmin;
                best.normal = glm::normalize(R * hitN);
            }
        }
    }

    if (includeStaticMeshes) {
        syncStaticColliders(scene);
        const auto& meshes = scene.meshes();
        glm::vec3 invW(std::abs(d.x) > 1e-8f ? 1.0f / d.x : 1e8f,
                       std::abs(d.y) > 1e-8f ? 1.0f / d.y : 1e8f,
                       std::abs(d.z) > 1e-8f ? 1.0f / d.z : 1e8f);
        const auto end=origin+d*best.distance;
        const auto& candidates=viewportPick ? m_viewportInstances :
                 nearby(glm::min(origin,end)-.002f,glm::max(origin,end)+.002f);
        // Long rays (particularly acoustic reflections) exceed the area cache.
        // Preserve source order for equal distances. Test dynamic suffix separately.
        static const bool linear=aether::envCStr("IV_LINEAR_LONG_RAYS")!=nullptr;
        static const bool verify=street_perf::enabled && aether::envCStr("IV_CHECK_AREA_TREE");
        const bool indexed=!linear && &candidates==&m_staticInstances && !m_areaTree.empty();
        thread_local std::vector<size_t> matches;
        if(indexed){
            matches.clear();
            auto overlaps=[&](size_t i){
                const auto& v=candidates[i];
                return rayAABB(origin,invW,best.distance,v.worldMin,v.worldMax);
            };
            auto visit=[&](auto&& self,size_t i)->void{
                const auto& n=m_areaTree[i];
                // Same slab convention as rayAABB with an unbounded Y interval.
                float t0=0,t1=best.distance;
                for(int a:{0,2}){
                    float l=(n.lo[a/2]-origin[a])*invW[a],h=(n.hi[a/2]-origin[a])*invW[a];
                    if(invW[a]<0)std::swap(l,h);
                    t0=std::max(t0,l);t1=std::min(t1,h);
                    if(t0>t1)return;
                }
                if(n.right){self(self,i+1);self(self,n.right);return;}
                for(size_t k=n.start;k<n.start+n.count;++k)
                    if(overlaps(m_areaOrder[k]))matches.push_back(m_areaOrder[k]);
            };
            visit(visit,0);
            for (u32 movedIdx : m_movedStaticSlots) if (overlaps(movedIdx)) matches.push_back(movedIdx);
            std::sort(matches.begin(),matches.end());
            matches.erase(std::unique(matches.begin(), matches.end()), matches.end());
            for(size_t i=m_staticEnd;i<candidates.size();++i)if(overlaps(i))matches.push_back(i);
            if(verify){
                size_t k=0;
                for(size_t i=0;i<candidates.size();++i)if(overlaps(i))
                    if(k>=matches.size() || matches[k++]!=i)throw std::logic_error("long ray mismatch");
                if(k!=matches.size())throw std::logic_error("duplicate long ray hit");
            }
        }
        const auto* mrPool = scene.registry().components<MeshRenderer>();
        for(size_t ci=0,cn=indexed?matches.size():candidates.size();ci<cn;++ci){
            const auto& inst=candidates[indexed?matches[ci]:ci];
            if (isIgnored(inst.entity)) continue;
            if (!rayAABB(origin, invW, best.distance, inst.worldMin, inst.worldMax)) continue;
            if (!viewportPick && inst.entity != INVALID_ENTITY && mrPool && mrPool->has(inst.entity) &&
                !mrPool->get(inst.entity).visible) continue;
            ensureMeshBVH(scene, inst.meshId);
            if (!m_meshBvhs[inst.meshId]) continue;
            const auto bvh = m_meshBvhs[inst.meshId]->view();
            if (bvh.nodes.empty()) continue;

            const MeshData& mesh = meshes[inst.meshId];
            glm::vec3 ro = glm::vec3(inst.invWorld * glm::vec4(origin, 1.0f));
            glm::vec3 rd = glm::vec3(inst.invWorld * glm::vec4(d, 0.0f));
            glm::vec3 invRd(std::abs(rd.x) > 1e-8f ? 1.0f / rd.x : 1e8f,
                            std::abs(rd.y) > 1e-8f ? 1.0f / rd.y : 1e8f,
                            std::abs(rd.z) > 1e-8f ? 1.0f / rd.z : 1e8f);

            const f32 detSign = inst.detSign;
            struct BvhStackEntry { u32 node; f32 tNear; };
            thread_local std::vector<BvhStackEntry> rayStack;
            rayStack.clear();
            f32 rootNear = 0.0f;
            if (rayAABBEnter(ro, invRd, best.distance + 1e-3f, bvh.nodes[0].bmin, bvh.nodes[0].bmax, rootNear)) {
                rayStack.push_back({0u, rootNear});
            }
            while (!rayStack.empty()) {
                const auto cur = rayStack.back();
                rayStack.pop_back();
                if (cur.tNear > best.distance + 1e-3f) continue;
                const auto& node = bvh.nodes[cur.node];
                if (node.triCount > 0u) {
                    for (u32 k = 0; k < node.triCount; ++k) {
                        u32 ti = bvh.triIndices[node.leftFirst + k];
                        const glm::vec3& a = mesh.positionAt(mesh.indices[ti * 3 + 0]);
                        const glm::vec3& b = mesh.positionAt(mesh.indices[ti * 3 + 1]);
                        const glm::vec3& c = mesh.positionAt(mesh.indices[ti * 3 + 2]);
                        // Pre-scale edges by 256.0 so sub-millimeter sculpted triangles never underflow det!
                        glm::vec3 e1 = (b - a) * 256.0f, e2 = (c - a) * 256.0f;
                        glm::vec3 pvec = glm::cross(rd, e2);
                        f32 det = glm::dot(e1, pvec);
                        if (std::abs(det) < 1e-8f) continue;
                        f32 invDet = 1.0f / det;
                        glm::vec3 tvec = (ro - a) * 256.0f;
                        f32 u = glm::dot(tvec, pvec) * invDet;
                        if (u < 0.0f || u > 1.0f) continue;
                        glm::vec3 qvec = glm::cross(tvec, e1);
                        f32 v = glm::dot(rd, qvec) * invDet;
                        if (v < 0.0f || u + v > 1.0f) continue;
                        f32 tLocal = glm::dot(e2, qvec) * invDet * (1.0f / 256.0f);
                        if (tLocal > 1e-3f && tLocal < best.distance) {
                            glm::vec3 pW = origin + d * tLocal;
                            glm::vec3 nL = glm::normalize(glm::cross(e1, e2)) * detSign;
                            glm::vec3 nW = glm::normalize(glm::transpose(glm::mat3(inst.invWorld)) * nL);
                            if (supportOnly && !(nW.y>=.55f)) continue;
                            best={true,inst.entity,-1,tLocal,pW,nW};
                            if (glm::dot(nW, d) > 0.0f) nW = -nW;
                            best.normal = nW;
                        }
                    }
                } else {
                    const u32 c0 = node.leftFirst;
                    const u32 c1 = c0 + 1u;
                    f32 t0 = 0.0f, t1 = 0.0f;
                    const f32 limit = best.distance + 1e-3f;
                    const bool h0 = rayAABBEnter(ro, invRd, limit, bvh.nodes[c0].bmin, bvh.nodes[c0].bmax, t0);
                    const bool h1 = rayAABBEnter(ro, invRd, limit, bvh.nodes[c1].bmin, bvh.nodes[c1].bmax, t1);
                    if (h0 && h1) {
                        // Push farther child first so nearer child pops first and shrinks best.distance early!
                        if (t0 < t1) { rayStack.push_back({c1, t1}); rayStack.push_back({c0, t0}); }
                        else         { rayStack.push_back({c0, t0}); rayStack.push_back({c1, t1}); }
                    } else if (h0) {
                        rayStack.push_back({c0, t0});
                    } else if (h1) {
                        rayStack.push_back({c1, t1});
                    }
                }
            }
        }

        // Live O(N) raycast against dynamic interactive door OBBs (supports bullets, camera & wall probes!)
        const auto& doors = scene.interactiveDoors();
        for (auto di : nearbyDoors(glm::min(origin,end)-.002f,glm::max(origin,end)+.002f)) {
            const auto& door = doors[di];
            if (!rayAABB(origin, invW, best.distance, door.currentWorldMin, door.currentWorldMax)) continue;
            const glm::vec3 ro = glm::vec3(door.currentColliderInvWorld * glm::vec4(origin, 1.0f));
            const glm::vec3 rd = glm::vec3(door.currentColliderInvWorld * glm::vec4(d, 0.0f));
            const glm::vec3 he = door.colliderHalfExtents;
            if (std::any_of(door.prop.entries.begin(),door.prop.entries.end(),
                    [&](const auto& part){return isIgnored(part.entity);})) continue;
            float tmin; glm::vec3 hitN;
            bool pane=false;
            if (leafContact(door,ro,rd,he,best.distance,false,tmin,hitN,pane)) {
                if(supportOnly && (glm::mat3(door.currentColliderWorld)*hitN).y<.55f) continue;
                best.hit=true;
                best.entity=INVALID_ENTITY;
                for(size_t i=0;i<door.prop.entries.size();++i)
                    if((i==door.glassSubEntryIdx)==pane){best.entity=door.prop.entries[i].entity;break;}
                best.doorIndex = static_cast<i32>(di);
                best.distance = tmin;
                best.point = origin + d * tmin;
                glm::vec3 nW = glm::normalize(glm::mat3(door.currentColliderWorld) * hitN);
                if (glm::dot(nW, d) > 0.0f) nW = -nW;
                best.normal = nW;
            }
        }

        // Coarse OBB raycast against visible SkinnedMesh entities when requested (camera Autofocus & Editor picking!)
        if (includeSkinnedMeshes)
        for (Entity e : reg.view<SkinnedMesh>()) {
            if (isIgnored(e) || !reg.has<MeshRenderer>(e) || !reg.has<Transform>(e)) continue;
            const auto& mr = reg.get<MeshRenderer>(e);
            if (!mr.visible || !mr.primaryVisible || mr.meshId >= meshes.size()) continue;
            const MeshData& mesh = meshes[mr.meshId];
            if (mesh.deform.kind == 3 && mesh.deform.ready) refreshCharacterBounds(mesh);
            const glm::mat4 wMat = reg.get<Transform>(e).matrix();
            const glm::mat4 invWMat = glm::inverse(wMat);
            const glm::vec3 ro = glm::vec3(invWMat * glm::vec4(origin, 1.0f));
            const glm::vec3 rd = glm::vec3(invWMat * glm::vec4(d, 0.0f));
            f32 tmin = 0.01f, tmax = best.distance;
            glm::vec3 hitN(0.0f, 1.0f, 0.0f);
            bool ok = true;
            for (int a = 0; a < 3; ++a) {
                if (std::abs(rd[a]) < 1e-7f) {
                    if (ro[a] < mesh.aabbMin[a] || ro[a] > mesh.aabbMax[a]) { ok = false; break; }
                } else {
                    f32 invD = 1.0f / rd[a];
                    f32 t1 = (mesh.aabbMin[a] - ro[a]) * invD;
                    f32 t2 = (mesh.aabbMax[a] - ro[a]) * invD;
                    f32 s = -1.0f;
                    if (t1 > t2) { std::swap(t1, t2); s = 1.0f; }
                    if (t1 > tmin) {
                        tmin = t1;
                        hitN = glm::vec3(0.0f);
                        hitN[a] = s;
                    }
                    tmax = std::min(tmax, t2);
                    if (tmin > tmax) { ok = false; break; }
                }
            }
            if (ok && tmin < best.distance) {
                best.doorIndex = -1;
                best.hit = true;
                best.entity = e;
                best.distance = tmin;
                best.point = origin + d * tmin;
                glm::vec3 nW = glm::normalize(glm::transpose(glm::mat3(invWMat)) * hitN);
                if (glm::dot(nW, d) > 0.0f) nW = -nW;
                best.normal = nW;
            }
        }
        // Live O(N) raycast against dynamic vehicle OBBs (so V7 probes & AI/environment rays see parked & driven cars!)
        if (!viewportPick && includeVehicles) {
            for (const auto& veh : m_vehicleObbs) {
                if (veh.vehicleIndex == m_ignoreVehicleIdx) continue;
                if (!rayAABB(origin, invW, best.distance, veh.worldMin, veh.worldMax)) continue;
                const glm::vec3 ro = glm::vec3(veh.invWorld * glm::vec4(origin, 1.0f));
                const glm::vec3 rd = glm::vec3(veh.invWorld * glm::vec4(d, 0.0f));
                const glm::vec3 he = veh.halfExtents;
                float tmin; glm::vec3 hitN;
                if (boxContact(ro,rd,he,best.distance,false,tmin,hitN)) {
                    if(supportOnly && (glm::mat3(veh.world)*hitN).y<.55f) continue;
                    best.hit = true;
                    best.entity = INVALID_ENTITY;
                    best.doorIndex = -1;
                    best.distance = tmin;
                    best.point = origin + d * tmin;
                    glm::vec3 nW = glm::normalize(glm::mat3(veh.world) * hitN);
                    if (glm::dot(nW, d) > 0.0f) nW = -nW;
                    best.normal = nW;
                }
            }
        }
    }
    return best;
}

void PhysicsWorld::moveCharacterCapsule(const Scene& scene, glm::vec3& pos, glm::vec3& vel,
                                        f32 radius, f32 height, f32 dt, bool& outGrounded) const {
    if (dt <= 0.0f) return;
    const f32 stepDt = std::min(dt, 0.05f);
    syncStaticColliders(scene);

    // 1. Apply gravity and integrate candidate position
    vel.y -= 18.5f * stepDt;
    pos += vel * stepDt;

    // 2. Resolve horizontal capsule collisions (dual spheres at shin & chest height) against static triangle BVH + live interactive doors
    const auto& meshes = scene.meshes();
    const auto& doors = scene.interactiveDoors();
    const f32 probeHeights[2] = { std::max(radius + 0.14f, 0.48f), std::min(height - radius, 1.24f) };
    if (!m_staticInstances.empty() || !doors.empty()) {
        for (int iter = 0; iter < 3; ++iter) {
            for (int pi = 0; pi < 2; ++pi) {
                glm::vec3 sp = pos + glm::vec3(0.0f, probeHeights[pi], 0.0f);
                // Check live dynamic door OBBs first (blocks closed doors, clears when slid/swung open!)
                for (const auto& door : doors) {
                    if (!sphereOverlapAABB(sp, radius, door.currentWorldMin, door.currentWorldMax)) continue;
                    const glm::vec3 localP = glm::vec3(door.currentColliderInvWorld * glm::vec4(sp, 1.0f));
                    glm::vec3 qLocal = glm::clamp(localP, -door.colliderHalfExtents, door.colliderHalfExtents);
                    if(door.glassBroken){
                        const auto gap=door.paneOpening-glm::abs(glm::vec2(localP));
                        if(gap.x>0 && gap.y>0){
                            int axis=gap.x<gap.y?0:1;
                            qLocal[axis]=std::copysign(door.paneOpening[axis],localP[axis]);
                        }
                    }
                    const glm::vec3 qWorld = glm::vec3(door.currentColliderWorld * glm::vec4(qLocal, 1.0f));
                    const glm::vec3 diff = sp - qWorld;
                    const f32 d2 = glm::dot(diff, diff);
                    if (d2 < radius * radius) {
                        const f32 dist = std::sqrt(std::max(1e-10f, d2));
                        glm::vec3 horizN = (dist > 1e-4f) ? glm::vec3(diff.x, 0.0f, diff.z) : glm::vec3(door.currentColliderWorld[2].x, 0.0f, door.currentColliderWorld[2].z);
                        const f32 hLen = glm::length(horizN);
                        if (hLen > 1e-4f) {
                            horizN /= hLen;
                            pos += horizN * ((radius - dist) * 0.90f);
                            sp = pos + glm::vec3(0.0f, probeHeights[pi], 0.0f);
                            const f32 vn = glm::dot(vel, horizN);
                            if (vn < 0.0f) vel -= horizN * vn;
                        }
                    }
                }
                const auto& capCandidates = nearby(sp - glm::vec3(radius), sp + glm::vec3(radius));
                for (const auto& inst : capCandidates) {
                    if (!sphereOverlapAABB(sp, radius, inst.worldMin, inst.worldMax)) continue;
                    if (inst.entity != INVALID_ENTITY && scene.registry().has<MeshRenderer>(inst.entity) &&
                        !scene.registry().get<MeshRenderer>(inst.entity).visible) continue;
                    ensureMeshBVH(scene, inst.meshId);
                    if (!m_meshBvhs[inst.meshId]) continue;
                    const auto bvh = m_meshBvhs[inst.meshId]->view();
                    if (bvh.nodes.empty()) continue;

                    const MeshData& mesh = meshes[inst.meshId];
                    glm::vec3 localP = glm::vec3(inst.invWorld * glm::vec4(sp, 1.0f));
                    f32 localR = radius * inst.maxInvScale;

                    u32 stack[64];
                    u32 spIdx = 0;
                    stack[spIdx++] = 0u;
                    while (spIdx > 0u) {
                        const TriBVHNode& node = bvh.nodes[stack[--spIdx]];
                        if (!sphereOverlapAABB(localP, localR, node.bmin, node.bmax)) continue;
                        if (node.triCount > 0u) {
                            for (u32 k = 0; k < node.triCount; ++k) {
                                u32 ti = bvh.triIndices[node.leftFirst + k];
                                const glm::vec3& a = mesh.positionAt(mesh.indices[ti * 3 + 0]);
                                const glm::vec3& b = mesh.positionAt(mesh.indices[ti * 3 + 1]);
                                const glm::vec3& c = mesh.positionAt(mesh.indices[ti * 3 + 2]);
                                glm::vec3 qLocal = closestPointOnTriangle(localP, a, b, c);
                                glm::vec3 qWorld = glm::vec3(inst.world * glm::vec4(qLocal, 1.0f));
                                glm::vec3 diff = sp - qWorld;
                                f32 d2 = glm::dot(diff, diff);
                                if (d2 < radius * radius) {
                                    f32 dist = std::sqrt(std::max(1e-10f, d2));
                                    glm::vec3 wn = (dist > 1e-4f) ? (diff / dist) : glm::vec3(0.0f, 1.0f, 0.0f);
                                    // Skip near-flat floor triangles here (handled by dedicated ground probe below)
                                    if (wn.y > 0.68f) continue;
                                    glm::vec3 horizN = glm::vec3(wn.x, 0.0f, wn.z);
                                    f32 hLen = glm::length(horizN);
                                    if (hLen < 1e-4f) continue;
                                    horizN /= hLen;
                                    f32 push = (radius - dist) * 0.85f;
                                    pos += horizN * push;
                                    sp = pos + glm::vec3(0.0f, probeHeights[pi], 0.0f);
                                    localP = glm::vec3(inst.invWorld * glm::vec4(sp, 1.0f));
                                    f32 vn = glm::dot(vel, horizN);
                                    if (vn < 0.0f) vel -= horizN * vn;
                                }
                            }
                        } else if (spIdx + 2u < 64u) {
                            stack[spIdx++] = node.leftFirst;
                            stack[spIdx++] = node.leftFirst + 1u;
                        }
                    }
                }
            }
        }
    }

    // 3. Grounding & step-up raycast (checks both static triangle BVHs and scene floor plane collider)
    f32 probeOriginY = pos.y + 0.78f;
    f32 maxProbeDist = (vel.y <= 0.1f && outGrounded) ? 1.35f : 0.88f;
    PhysicsRayHit gHit = raycast(scene, {pos.x, probeOriginY, pos.z}, {0.0f, -1.0f, 0.0f}, maxProbeDist, true);

    bool landed = false;
    f32 groundY = -1e9f;
    if (gHit.hit && gHit.normal.y > 0.42f) {
        groundY = gHit.point.y;
        landed = true;
    }
    // Also check analytical Plane colliders (e.g., Sponza y=0 courtyard floor)
    const auto& reg = scene.registry();
    for (Entity e : reg.view<Collider>()) {
        const auto& col = reg.get<Collider>(e);
        if (col.shape == ColliderShape::Plane && col.planeNormal.y > 0.9f) {
            f32 py = col.planeOffset;
            if (py <= probeOriginY && (probeOriginY - py) <= maxProbeDist && (!landed || py > groundY)) {
                // In Jungle Ruins terrain dips to y = -3.4m, so only clamp analytical y=0 floor if no static terrain hit below
                if (!landed && scene.activeShowcase() != ShowcaseSceneId::JungleRuins) {
                    groundY = py;
                    landed = true;
                }
            }
        }
    }

    if (landed && vel.y <= 0.05f && (pos.y <= groundY + 0.18f || (outGrounded && pos.y <= groundY + 0.38f))) {
        pos.y = groundY;
        vel.y = 0.0f;
        outGrounded = true;
    } else {
        outGrounded = false;
    }

    // The surveyed beach and the recessed plaza both lie below the street rescue plane.
    // Keep a lower void guard here, including during jumps between supported surfaces.
    const bool coast = pos.x >= -85.f && pos.x <= 450.f && pos.z >= 70.f && pos.z <= 225.f;
    const bool plaza = pos.x >= 714.f && pos.x <= 766.f && pos.z >= -19.f && pos.z <= 29.f;
    const float rescueLevel = coast ? -12.f : plaza ? -4.f : -.78f;
    if (scene.worldProfile().enableFallRescue && pos.y < rescueLevel) {
        const PhysicsRayHit rescueHit = raycast(scene, {pos.x, pos.y + 4.5f, pos.z}, {0.0f, -1.0f, 0.0f}, 6.0f, true);
        if (rescueHit.hit && rescueHit.normal.y > 0.48f && rescueHit.point.y >= -0.65f) {
            pos.y = rescueHit.point.y + 0.01f;
            vel.y = std::max(0.0f, vel.y);
            outGrounded = true;
        } else if (pos.y < -1.25f) {
            pos.y = -0.32f;
            vel.y = 0.0f;
            outGrounded = true;
        }
    }
}

} // namespace aether
