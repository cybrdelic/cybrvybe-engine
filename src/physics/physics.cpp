#include "physics/physics.hpp"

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

namespace aether {

struct Contact {
    Entity a = INVALID_ENTITY;
    Entity b = INVALID_ENTITY;
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 1.0f, 0.0f}; // points from a -> b
    f32 penetration = 0.0f;
};

void PhysicsWorld::snapshotPrevTransforms(Scene& scene) {
    auto& reg = scene.registry();
    reg.each<Transform>([&](Entity e, const Transform& tf) {
        if (reg.has<PrevTransform>(e)) {
            reg.get<PrevTransform>(e).matrix = tf.matrix();
        }
    });
}

bool PhysicsWorld::step(Scene& scene, f32 dt, f32 totalTime) {
    snapshotPrevTransforms(scene);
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

void PhysicsWorld::syncStaticColliders(const Scene& scene) const {
    const auto& meshes = scene.meshes();
    const auto& reg = scene.registry();
    const std::size_t mrCount = reg.view<MeshRenderer>().size();
    if (m_cachedClearVersion == scene.clearVersion() &&
        m_cachedTopoVersion == scene.topologyVersion() &&
        m_cachedTransformVersion == scene.transformVersion() &&
        m_cachedTexVersion == scene.textureVersion() &&
        m_cachedMeshCount == meshes.size()) {
        return;
    }
    if (m_cachedClearVersion != scene.clearVersion() || meshes.size() < m_meshBvhs.size()) {
        m_meshBvhs.clear();
    }
    m_meshBvhs.resize(meshes.size());
    m_staticInstances.clear();

    const auto& mats = scene.materials();
    auto isPassThroughName = [](const std::string& raw) -> bool {
        if (raw.empty()) return false;
        std::string s = raw;
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        static const char* kTokens[] = {
            "leaf", "leaves", "foliage", "bush", "shrub", "fern", "plant", "grass",
            "ivy", "vine", "palm", "frond", "branch", "twig", "canopy", "weed", "flower",
            "seedling", "twosided", "translucent", "mosscluster", "mi_moss", "berries",
            "curtain", "drape", "fabric", "cloth", "hair", "eyelash"
        };
        for (const char* tok : kTokens) {
            if (s.find(tok) != std::string::npos) return true;
        }
        return false;
    };

    // Precompute pass-through flags once per unique mesh & material (470 checks vs 178,072 in 89k-entity scenes!)
    // Note: MeshData::alphaTested is also set on solid refractive glTF glass (for non-opaque ray-query shadow transmittance),
    // so only reject alphaTested meshes when their material is NOT solid opaque/transmissive glass!
    std::vector<u8> meshSkip(meshes.size(), 0u);
    for (std::size_t mi = 0; mi < meshes.size(); ++mi) {
        const MeshData& m = meshes[mi];
        if (m.indices.size() < 3 || m.dynamic || isPassThroughName(m.name)) {
            meshSkip[mi] = 1u;
        }
    }
    std::vector<u8> matSkip(mats.size(), 0u);
    std::vector<u8> matSolidGlass(mats.size(), 0u);
    for (std::size_t mati = 0; mati < mats.size(); ++mati) {
        const auto& g = mats[mati].gpu;
        const bool isSolidGlass = (g.transmission > 0.35f && g.gltfAlphaMode <= 1u && g.baseColor.a >= -0.001f);
        if (isSolidGlass && !isPassThroughName(mats[mati].name)) {
            matSolidGlass[mati] = 1u;
        }
        if (g.flags > 0.10f || g.gltfAlphaMode >= 2u ||
            g.baseColor.a < -0.001f || (g.baseColor.a > 0.01f && g.baseColor.a < 0.99f && g.transmission < 0.10f) ||
            isPassThroughName(mats[mati].name)) {
            matSkip[mati] = 1u;
        }
    }

    m_staticInstances.reserve(mrCount);
    for (Entity e : reg.view<MeshRenderer>()) {
        if (reg.has<RigidBody>(e) || reg.has<ClothBody>(e) || reg.has<SkinnedMesh>(e)) continue;
        if (reg.has<AnimatedNode>(e)) {
            const auto& an = reg.get<AnimatedNode>(e);
            if (an.playing || (an.skeletonId < scene.skeletons().size() && scene.skeletons()[an.skeletonId].externalPoseMode)) continue;
        }
        const auto& mr = reg.get<MeshRenderer>(e);
        // Invisible shadow-only cinema gobos (!mr.primaryVisible, e.g. Venetian blind) must NEVER act as invisible solid walls!
        // Solid glTF transmissive glass (matSolidGlass) & subsurface materials ARE solid physical colliders.
        const bool allowGlassCollider = (mr.materialId < mats.size() && matSolidGlass[mr.materialId]);
        if (!mr.visible || !mr.primaryVisible || (!mr.castShadows && !allowGlassCollider) || mr.meshId >= meshes.size()) continue;
        if (meshSkip[mr.meshId]) continue;
        if (meshes[mr.meshId].alphaTested && !allowGlassCollider) continue;
        if (mr.materialId < mats.size() && matSkip[mr.materialId]) continue;
        const MeshData& mesh = meshes[mr.meshId];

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
        m_staticInstances.push_back(inst);
    }

    m_cachedClearVersion = scene.clearVersion();
    m_cachedTopoVersion = scene.topologyVersion();
    m_cachedTransformVersion = scene.transformVersion();
    m_cachedTexVersion = scene.textureVersion();
    m_cachedMeshCount = meshes.size();
}

namespace {

static_assert(sizeof(TriBVHNode) == 32, "TriBVHNode must remain 32 bytes for AETHBVH1 disk cache serialization");

struct BvhCacheHeader {
    char magic[8]; // "AETHBVH1"
    u64 keyHash;
    u32 nTris;
    u32 nodeCount;
};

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
    const u32 counts[2] = { nTris, static_cast<u32>(mesh.vertices.size()) };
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
    if (!mesh.vertices.empty()) {
        const std::size_t nVert = mesh.vertices.size();
        const std::size_t step = std::max<std::size_t>(1u, nVert / 4096u);
        for (std::size_t i = 0; i < nVert; i += step) {
            h = fnv(h, &mesh.vertices[i].position, sizeof(glm::vec3));
        }
        h = fnv(h, &mesh.vertices[nVert - 1u].position, sizeof(glm::vec3));
    }
    return h;
}

std::filesystem::path bvhCachePathFor(u64 keyHash) {
    std::error_code ec;
    std::filesystem::path dir = std::filesystem::temp_directory_path(ec) / "aether_bvh";
    if (ec) dir = std::filesystem::current_path() / ".bvh_cache";
    std::filesystem::create_directories(dir, ec);
    std::ostringstream ss;
    ss << std::hex << std::setfill('0') << std::setw(16) << keyHash << ".bvh";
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
            const glm::vec3& p0 = mesh.vertices[mesh.indices[ti * 3u + 0u]].position;
            const glm::vec3& p1 = mesh.vertices[mesh.indices[ti * 3u + 1u]].position;
            const glm::vec3& p2 = mesh.vertices[mesh.indices[ti * 3u + 2u]].position;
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

void PhysicsWorld::ensureMeshBVH(const Scene& scene, u32 meshId) const {
    if (meshId >= m_meshBvhs.size()) return;
    if (m_meshBvhs[meshId]) return;

    static const auto s_emptyBvh = std::make_shared<StaticMeshBVH>();
    const MeshData& mesh = scene.meshes()[meshId];
    const u32 nTris = static_cast<u32>(mesh.indices.size() / 3u);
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
        diskPath = bvhCachePathFor(bvhKey);
        std::ifstream ifs(diskPath, std::ios::binary);
        BvhCacheHeader hdr{};
        if (ifs && ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr)) &&
            std::memcmp(hdr.magic, "AETHBVH1", 8) == 0 &&
            hdr.keyHash == bvhKey && hdr.nTris == nTris &&
            hdr.nodeCount > 0u && hdr.nodeCount <= nTris * 2u + 4u) {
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

    auto built = std::make_shared<StaticMeshBVH>();
    built->built = true;
    built->triIndices.resize(nTris);
    std::vector<glm::vec3> centroids(nTris);
    for (u32 i = 0; i < nTris; ++i) {
        built->triIndices[i] = i;
        const glm::vec3& p0 = mesh.vertices[mesh.indices[i * 3u + 0u]].position;
        const glm::vec3& p1 = mesh.vertices[mesh.indices[i * 3u + 1u]].position;
        const glm::vec3& p2 = mesh.vertices[mesh.indices[i * 3u + 2u]].position;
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
                const glm::vec3& p0 = mesh.vertices[mesh.indices[ti * 3u + 0u]].position;
                const glm::vec3& p1 = mesh.vertices[mesh.indices[ti * 3u + 1u]].position;
                const glm::vec3& p2 = mesh.vertices[mesh.indices[ti * 3u + 2u]].position;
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

    for (Entity e : bodies) {
        auto& rb = reg.get<RigidBody>(e);
        if (rb.isStatic || rb.isKinematic || rb.invMass <= 0.0f) continue;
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
            for (const auto& inst : m_staticInstances) {
                if (!sphereOverlapAABB(sp, rad, inst.worldMin, inst.worldMax)) continue;
                ensureMeshBVH(scene, inst.meshId);
                if (!m_meshBvhs[inst.meshId]) continue;
                const StaticMeshBVH& bvh = *m_meshBvhs[inst.meshId];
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
                            const glm::vec3& a = mesh.vertices[mesh.indices[ti * 3 + 0]].position;
                            const glm::vec3& b = mesh.vertices[mesh.indices[ti * 3 + 1]].position;
                            const glm::vec3& c = mesh.vertices[mesh.indices[ti * 3 + 2]].position;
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

PhysicsRayHit PhysicsWorld::raycast(const Scene& scene, glm::vec3 origin, glm::vec3 dir, f32 maxDist,
                                    bool includeStaticMeshes, const Entity* ignoreEntities, std::size_t ignoreCount,
                                    bool includeSkinnedMeshes) const {
    PhysicsRayHit best{};
    best.distance = maxDist;
    const auto& reg = scene.registry();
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
            glm::mat3 R = glm::mat3_cast(tf.rotation);
            glm::vec3 he = col.halfExtents * glm::abs(tf.scale);
            glm::vec3 ro = glm::transpose(R) * (origin - tf.position);
            glm::vec3 rd = glm::transpose(R) * d;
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
        for (const auto& inst : m_staticInstances) {
            if (isIgnored(inst.entity)) continue;
            if (!rayAABB(origin, invW, best.distance, inst.worldMin, inst.worldMax)) continue;
            ensureMeshBVH(scene, inst.meshId);
            if (!m_meshBvhs[inst.meshId]) continue;
            const StaticMeshBVH& bvh = *m_meshBvhs[inst.meshId];
            if (bvh.nodes.empty()) continue;

            const MeshData& mesh = meshes[inst.meshId];
            glm::vec3 ro = glm::vec3(inst.invWorld * glm::vec4(origin, 1.0f));
            glm::vec3 rd = glm::vec3(inst.invWorld * glm::vec4(d, 0.0f));
            glm::vec3 invRd(std::abs(rd.x) > 1e-8f ? 1.0f / rd.x : 1e8f,
                            std::abs(rd.y) > 1e-8f ? 1.0f / rd.y : 1e8f,
                            std::abs(rd.z) > 1e-8f ? 1.0f / rd.z : 1e8f);

            const f32 detSign = (glm::determinant(glm::mat3(inst.world)) < 0.0f) ? -1.0f : 1.0f;
            u32 stack[64];
            u32 spIdx = 0;
            stack[spIdx++] = 0u;
            while (spIdx > 0u) {
                const TriBVHNode& node = bvh.nodes[stack[--spIdx]];
                // Since rd = invWorld * d (unnormalized) and |d| == 1, tLocal is already exact world-space meters!
                if (!rayAABB(ro, invRd, best.distance + 1e-3f, node.bmin, node.bmax)) continue;
                if (node.triCount > 0u) {
                    for (u32 k = 0; k < node.triCount; ++k) {
                        u32 ti = bvh.triIndices[node.leftFirst + k];
                        const glm::vec3& a = mesh.vertices[mesh.indices[ti * 3 + 0]].position;
                        const glm::vec3& b = mesh.vertices[mesh.indices[ti * 3 + 1]].position;
                        const glm::vec3& c = mesh.vertices[mesh.indices[ti * 3 + 2]].position;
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
                            best.hit = true;
                            best.entity = inst.entity;
                            best.distance = tLocal;
                            best.point = pW;
                            glm::vec3 nL = glm::normalize(glm::cross(e1, e2)) * detSign;
                            glm::vec3 nW = glm::normalize(glm::transpose(glm::mat3(inst.invWorld)) * nL);
                            if (glm::dot(nW, d) > 0.0f) nW = -nW;
                            best.normal = nW;
                        }
                    }
                } else if (spIdx + 2u < 64u) {
                    stack[spIdx++] = node.leftFirst;
                    stack[spIdx++] = node.leftFirst + 1u;
                }
            }
        }

        // Coarse OBB raycast against visible SkinnedMesh entities when requested (camera Autofocus & Editor picking!)
        if (includeSkinnedMeshes)
        for (Entity e : reg.view<SkinnedMesh>()) {
            if (isIgnored(e) || !reg.has<MeshRenderer>(e) || !reg.has<Transform>(e)) continue;
            const auto& mr = reg.get<MeshRenderer>(e);
            if (!mr.visible || !mr.primaryVisible || mr.meshId >= meshes.size()) continue;
            const MeshData& mesh = meshes[mr.meshId];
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
                best.hit = true;
                best.entity = e;
                best.distance = tmin;
                best.point = origin + d * tmin;
                glm::vec3 nW = glm::normalize(glm::transpose(glm::mat3(invWMat)) * hitN);
                if (glm::dot(nW, d) > 0.0f) nW = -nW;
                best.normal = nW;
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

    // 2. Resolve horizontal capsule collisions (dual spheres at shin & chest height) against static triangle BVH
    const auto& meshes = scene.meshes();
    const f32 probeHeights[2] = { std::max(radius + 0.14f, 0.48f), std::min(height - radius, 1.24f) };
    if (!m_staticInstances.empty()) {
        for (int iter = 0; iter < 2; ++iter) {
            for (int pi = 0; pi < 2; ++pi) {
                glm::vec3 sp = pos + glm::vec3(0.0f, probeHeights[pi], 0.0f);
                for (const auto& inst : m_staticInstances) {
                    if (!sphereOverlapAABB(sp, radius, inst.worldMin, inst.worldMax)) continue;
                    ensureMeshBVH(scene, inst.meshId);
                    if (!m_meshBvhs[inst.meshId]) continue;
                    const StaticMeshBVH& bvh = *m_meshBvhs[inst.meshId];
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
                                const glm::vec3& a = mesh.vertices[mesh.indices[ti * 3 + 0]].position;
                                const glm::vec3& b = mesh.vertices[mesh.indices[ti * 3 + 1]].position;
                                const glm::vec3& c = mesh.vertices[mesh.indices[ti * 3 + 2]].position;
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
}

} // namespace aether
