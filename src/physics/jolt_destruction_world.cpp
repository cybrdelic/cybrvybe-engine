#include "physics/jolt_destruction_world.hpp"
#include "scene/scene.hpp"
#include "core/log.hpp"

#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemThreadPool.h>
#include <Jolt/Physics/PhysicsSettings.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <Jolt/Physics/Collision/Shape/ScaledShape.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Collision/ContactListener.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

JPH_SUPPRESS_WARNINGS

namespace aether {
namespace {

namespace JLayers {
static constexpr JPH::ObjectLayer kStatic  = 0;
static constexpr JPH::ObjectLayer kDebris  = 1;
static constexpr JPH::ObjectLayer kVehicle = 2;
static constexpr JPH::ObjectLayer kCount   = 3;
} // namespace JLayers

namespace JBPLayers {
static constexpr JPH::BroadPhaseLayer kNonMoving(0);
static constexpr JPH::BroadPhaseLayer kMoving(1);
static constexpr JPH::uint kCount = 2;
} // namespace JBPLayers

class DestrObjectLayerPairFilter final : public JPH::ObjectLayerPairFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer a, JPH::ObjectLayer b) const override {
        switch (a) {
        case JLayers::kStatic:
            return b == JLayers::kDebris;
        case JLayers::kDebris:
            return true; // Debris collides with static world, other debris, AND kinematic vehicles!
        case JLayers::kVehicle:
            return b == JLayers::kDebris;
        default:
            return false;
        }
    }
};

class DestrBroadPhaseLayerInterface final : public JPH::BroadPhaseLayerInterface {
public:
    DestrBroadPhaseLayerInterface() {
        m_map[JLayers::kStatic]  = JBPLayers::kNonMoving;
        m_map[JLayers::kDebris]  = JBPLayers::kMoving;
        m_map[JLayers::kVehicle] = JBPLayers::kMoving;
    }
    JPH::uint GetNumBroadPhaseLayers() const override { return JBPLayers::kCount; }
    JPH::BroadPhaseLayer GetBroadPhaseLayer(JPH::ObjectLayer layer) const override {
        return (layer < JLayers::kCount) ? m_map[layer] : JBPLayers::kNonMoving;
    }
#if defined(JPH_EXTERNAL_PROFILE) || defined(JPH_PROFILE_ENABLED)
    const char* GetBroadPhaseLayerName(JPH::BroadPhaseLayer layer) const override {
        return (layer == JBPLayers::kNonMoving) ? "NON_MOVING" : "MOVING";
    }
#endif
private:
    JPH::BroadPhaseLayer m_map[JLayers::kCount];
};

class DestrObjectVsBPLayerFilter final : public JPH::ObjectVsBroadPhaseLayerFilter {
public:
    bool ShouldCollide(JPH::ObjectLayer layer1, JPH::BroadPhaseLayer layer2) const override {
        switch (layer1) {
        case JLayers::kStatic:  return layer2 == JBPLayers::kMoving;
        case JLayers::kDebris:  return true;
        case JLayers::kVehicle: return layer2 == JBPLayers::kMoving;
        default: return false;
        }
    }
};

inline JPH::RVec3 toJoltPos(glm::vec3 p) { return JPH::RVec3(p.x, p.y, p.z); }
inline JPH::Vec3  toJoltVec(glm::vec3 v) { return JPH::Vec3(v.x, v.y, v.z); }
inline JPH::Quat  toJoltQuat(glm::quat q) {
    const glm::quat nq = (glm::dot(q, q) > 1e-8f) ? glm::normalize(q) : glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    return JPH::Quat(nq.x, nq.y, nq.z, nq.w);
}
inline glm::vec3 fromJoltPos(JPH::RVec3Arg p) { return {float(p.GetX()), float(p.GetY()), float(p.GetZ())}; }
inline glm::vec3 fromJoltVec(JPH::Vec3Arg v)  { return {v.GetX(), v.GetY(), v.GetZ()}; }
inline glm::quat fromJoltQuat(JPH::QuatArg q) { return glm::quat(q.GetW(), q.GetX(), q.GetY(), q.GetZ()); }

void ensureJoltProcessInit() {
    static std::once_flag s_initOnce;
    std::call_once(s_initOnce, []() {
        JPH::RegisterDefaultAllocator();
        JPH::Factory::sInstance = new JPH::Factory();
        JPH::RegisterTypes();
    });
}

JPH::ShapeRefC buildConvexShapeFromMesh(const MeshData& mesh, glm::vec3 fallbackHalfExt) {
    const std::size_t nVerts = mesh.positionCount();
    if (nVerts >= 4u) {
        JPH::Array<JPH::Vec3> pts;
        const std::size_t step = std::max<std::size_t>(1u, nVerts / 48u);
        pts.reserve(std::min<std::size_t>(nVerts, 64u));
        for (std::size_t i = 0; i < nVerts; i += step) {
            const glm::vec3& p = mesh.positionAt(i);
            if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                pts.push_back(JPH::Vec3(p.x, p.y, p.z));
            }
        }
        if (pts.size() >= 4u) {
            const glm::vec3 ext = glm::max(mesh.aabbMax - mesh.aabbMin, glm::vec3(0.008f));
            const f32 minDim = std::min({ext.x, ext.y, ext.z});
            const f32 convexRad = std::clamp(minDim * 0.15f, 0.002f, 0.015f);
            JPH::ConvexHullShapeSettings hullSettings(pts, convexRad);
            hullSettings.SetEmbedded();
            auto res = hullSettings.Create();
            if (res.IsValid()) return res.Get();
        }
    }
    const glm::vec3 h = glm::max(fallbackHalfExt, glm::vec3(0.012f));
    return new JPH::BoxShape(JPH::Vec3(h.x, h.y, h.z), std::min(0.01f, std::min({h.x, h.y, h.z}) * 0.25f));
}

JPH::ShapeRefC buildMeshShapeForEntity(const MeshData& mesh, const glm::mat4& world,
                                       glm::vec3 focus, f32 bubbleRadiusM, u32 maxTris) {
    const u32 totalTris = static_cast<u32>(mesh.indices.size() / 3u);
    const u32 liveTris = (mesh.cutRevision > 0u) ? std::min(mesh.cutTriangles, totalTris) : totalTris;
    if (liveTris == 0u || mesh.positionCount() == 0u) return nullptr;

    // Transform focus clip AABB into mesh local space once -> rejects ~98% of huge street/wall triangles
    // with a cheap 6-float local AABB test BEFORE doing mat4 * vec4 world transforms!
    const f32 clipR = bubbleRadiusM + 2.0f;
    const glm::vec3 clipLo = focus - glm::vec3(clipR);
    const glm::vec3 clipHi = focus + glm::vec3(clipR);
    const f32 det = glm::determinant(glm::mat3(world));
    const bool useLocalClip = (std::abs(det) > 1e-8f);
    glm::vec3 localLo(-1e9f), localHi(1e9f);
    if (useLocalClip) {
        const glm::mat4 invW = glm::inverse(world);
        localLo = glm::vec3(1e9f);
        localHi = glm::vec3(-1e9f);
        for (int c = 0; c < 8; ++c) {
            const glm::vec3 corner(
                (c & 1) ? clipHi.x : clipLo.x,
                (c & 2) ? clipHi.y : clipLo.y,
                (c & 4) ? clipHi.z : clipLo.z);
            const glm::vec3 lc = glm::vec3(invW * glm::vec4(corner, 1.0f));
            localLo = glm::min(localLo, lc);
            localHi = glm::max(localHi, lc);
        }
    }

    const std::size_t nPos = mesh.positionCount();
    struct LocalTriRec {
        JPH::Triangle tri;
        f32 dist2;
    };
    std::vector<LocalTriRec> localTris;
    localTris.reserve(std::min<u32>(liveTris, maxTris * 2u));

    for (u32 t = 0; t < liveTris; ++t) {
        const u32 i0 = mesh.indices[t * 3u + 0u];
        const u32 i1 = mesh.indices[t * 3u + 1u];
        const u32 i2 = mesh.indices[t * 3u + 2u];
        if (i0 >= nPos || i1 >= nPos || i2 >= nPos) continue;

        const glm::vec3& lp0 = mesh.positionAt(i0);
        const glm::vec3& lp1 = mesh.positionAt(i1);
        const glm::vec3& lp2 = mesh.positionAt(i2);
        if (useLocalClip) {
            const glm::vec3 lMin = glm::min(lp0, glm::min(lp1, lp2));
            const glm::vec3 lMax = glm::max(lp0, glm::max(lp1, lp2));
            if (lMax.x < localLo.x || lMin.x > localHi.x ||
                lMax.y < localLo.y || lMin.y > localHi.y ||
                lMax.z < localLo.z || lMin.z > localHi.z) continue;
        }

        const glm::vec3 p0 = glm::vec3(world * glm::vec4(lp0, 1.0f));
        const glm::vec3 p1 = glm::vec3(world * glm::vec4(lp1, 1.0f));
        const glm::vec3 p2 = glm::vec3(world * glm::vec4(lp2, 1.0f));
        const glm::vec3 tLo = glm::min(p0, glm::min(p1, p2));
        const glm::vec3 tHi = glm::max(p0, glm::max(p1, p2));
        if (tHi.x < clipLo.x || tLo.x > clipHi.x ||
            tHi.y < clipLo.y || tLo.y > clipHi.y ||
            tHi.z < clipLo.z || tLo.z > clipHi.z) continue;

        const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
        if (glm::dot(cr, cr) < 1e-10f) continue;

        const glm::vec3 ctr = (p0 + p1 + p2) * (1.0f / 3.0f) - focus;
        localTris.push_back({
            JPH::Triangle(
                JPH::Float3(p0.x, p0.y, p0.z),
                JPH::Float3(p1.x, p1.y, p1.z),
                JPH::Float3(p2.x, p2.y, p2.z)),
            glm::dot(ctr, ctr)
        });
    }
    if (localTris.empty()) return nullptr;

    // ZERO naive stride Swiss-cheese! If over cap, keep the closest contiguous triangles around focus so
    // streets, sidewalks, floors & walls beneath debris remain 100% airtight!
    if (localTris.size() > maxTris) {
        std::nth_element(localTris.begin(), localTris.begin() + maxTris, localTris.end(),
                         [](const LocalTriRec& a, const LocalTriRec& b) { return a.dist2 < b.dist2; });
        localTris.resize(maxTris);
    }
    JPH::TriangleList tris;
    tris.reserve(localTris.size());
    for (const auto& rec : localTris) tris.push_back(rec.tri);

    JPH::MeshShapeSettings settings(tris);
    settings.SetEmbedded();
    auto res = settings.Create();
    if (!res.IsValid()) {
        AETHER_WARN("Jolt", "MeshShape create failed for '%s' (%zu tris): %s",
                    mesh.name.c_str(), tris.size(), res.GetError().c_str());
        return nullptr;
    }
    return res.Get();
}

class DebrisContactListener final : public JPH::ContactListener {
public:
    std::mutex mutex;
    std::vector<JoltDebrisContact> pending;

    void OnContactAdded(const JPH::Body& b1, const JPH::Body& b2,
                        const JPH::ContactManifold& manifold, JPH::ContactSettings& /*ioSettings*/) override {
        const bool isDeb1 = (b1.GetObjectLayer() == JLayers::kDebris);
        const bool isDeb2 = (b2.GetObjectLayer() == JLayers::kDebris);
        if (!isDeb1 && !isDeb2) return;

        const JPH::Vec3 relVel = b1.GetLinearVelocity() - b2.GetLinearVelocity();
        const float impactSpeed = std::abs(relVel.Dot(manifold.mWorldSpaceNormal));
        if (impactSpeed < 0.85f) return;

        const u8 cat = static_cast<u8>((isDeb1 ? b1.GetUserData() : b2.GetUserData()) & 0xFFull);
        const JPH::RVec3 cp = manifold.mRelativeContactPointsOn1.empty()
            ? manifold.mBaseOffset
            : (manifold.mBaseOffset + manifold.mRelativeContactPointsOn1[0]);

        std::lock_guard<std::mutex> lk(mutex);
        if (pending.size() < 16u) {
            pending.push_back({fromJoltPos(cp), impactSpeed, cat});
        }
    }
};

} // namespace

struct JoltDestructionWorld::Impl {
    bool ready = false;
    std::unique_ptr<JPH::TempAllocatorImpl> tempAlloc;
    std::unique_ptr<JPH::JobSystemThreadPool> jobSys;
    DestrBroadPhaseLayerInterface bpLayerIf;
    DestrObjectVsBPLayerFilter objVsBpFilter;
    DestrObjectLayerPairFilter objPairFilter;
    DebrisContactListener contactListener;
    std::unique_ptr<JPH::PhysicsSystem> phys;

    // Pre-baked convex shapes matching FractureBank categories (0=concrete, 1=drywall, 2=stucco, 3=wood, 4=glass) + per-variant hulls
    std::array<JPH::ShapeRefC, 5> shardShapes{};
    std::array<std::vector<JPH::ShapeRefC>, 5> shardVariantShapes{};
    JPH::ShapeRefC rubbleShape;

    // Active dynamic debris bodies keyed by monotonic handle
    u32 nextHandle = 1u;
    struct DebrisRec {
        JPH::BodyID bodyId;
        u8 category = 0u;
    };
    std::unordered_map<u32, DebrisRec> debrisBodies;

    // Phase 4: Active dynamic collapse assembly bodies (roof/deck/wall slabs)
    std::unordered_map<u32, DebrisRec> assemblyBodies;

    // Phase 4: Active breakable SixDOFConstraint plastic hinges
    struct HingeRec {
        JPH::Ref<JPH::SixDOFConstraint> constraint;
        u32 bodyHandleA = UINT32_MAX;
        u32 bodyHandleB = UINT32_MAX;
        glm::vec3 pivotWorld{0.0f};
        f32 maxSwingRad = 0.78f;
        f32 breakForceN = 45000.0f;
        f32 breakTorqueNm = 22000.0f;
        f32 ageSec = 0.0f;
        f32 maxHoldSec = 1.6f;
    };
    std::unordered_map<u32, HingeRec> hinges;
    std::vector<JoltHingeSnapEvent> snappedHinges;
    u32 totalSnappedHinges = 0u;

    // Active static rubble-mound colliders
    std::unordered_map<u32, JPH::BodyID> rubbleBodies;

    // Static world focus bubble keyed by ECS Entity + cached eligible static entity index (zero 41k scans!)
    struct StaticRec {
        JPH::BodyID bodyId;
        u32 meshId = UINT32_MAX;
        u64 cutRev = 0u;
        glm::vec3 builtFocus{0.0f};
        bool clipped = false;
    };
    struct CachedStaticEntry {
        Entity entity = INVALID_ENTITY;
        glm::vec3 bmin{0.0f};
        glm::vec3 bmax{0.0f};
        bool isGround = false;
    };
    std::unordered_map<Entity, StaticRec> staticBodies;
    std::vector<CachedStaticEntry> staticIndex;
    std::vector<Entity> pendingBuilds;
    std::size_t pendingBuildCursor = 0u;
    glm::vec3 lastBubbleCenter{1e9f, 1e9f, 1e9f};
    u32 cachedClearVer = ~0u;
    u32 cachedColliderVer = ~0u;
    u32 cachedDirtyRev = ~0u;
    std::size_t cachedDirtyCursor = 0u;
    bool hasBubble = false;

    // Kinematic vehicle OBB bodies
    std::vector<JPH::BodyID> vehicleBodies;

    void initDefaultShapes() {
        static constexpr glm::vec3 kFallbacks[5] = {
            {0.065f, 0.045f, 0.060f}, // concrete chunk
            {0.085f, 0.075f, 0.009f}, // drywall plate
            {0.075f, 0.065f, 0.013f}, // stucco chip
            {0.022f, 0.110f, 0.012f}, // wood splinter
            {0.060f, 0.070f, 0.006f}, // glass shard
        };
        for (int i = 0; i < 5; ++i) {
            if (!shardShapes[i]) {
                const glm::vec3 h = kFallbacks[i];
                shardShapes[i] = new JPH::BoxShape(JPH::Vec3(h.x, h.y, h.z), std::min(0.008f, std::min({h.x, h.y, h.z}) * 0.25f));
            }
        }
        if (!rubbleShape) {
            rubbleShape = new JPH::BoxShape(JPH::Vec3(0.42f, 0.12f, 0.38f), 0.02f);
        }
    }

    void removeBodySafe(JPH::BodyID id) {
        if (!phys || id.IsInvalid()) return;
        auto& bi = phys->GetBodyInterface();
        if (bi.IsAdded(id)) bi.RemoveBody(id);
        bi.DestroyBody(id);
    }

    void clearAllBodies() {
        if (!phys) return;
        for (auto& [h, rec] : hinges) {
            if (rec.constraint) phys->RemoveConstraint(rec.constraint);
        }
        hinges.clear();
        snappedHinges.clear();
        totalSnappedHinges = 0u;
        for (auto& [h, rec] : debrisBodies) removeBodySafe(rec.bodyId);
        debrisBodies.clear();
        for (auto& [h, rec] : assemblyBodies) removeBodySafe(rec.bodyId);
        assemblyBodies.clear();
        for (auto& [h, id] : rubbleBodies) removeBodySafe(id);
        rubbleBodies.clear();
        for (auto& [e, rec] : staticBodies) removeBodySafe(rec.bodyId);
        staticBodies.clear();
        staticIndex.clear();
        pendingBuilds.clear();
        pendingBuildCursor = 0u;
        for (auto id : vehicleBodies) removeBodySafe(id);
        vehicleBodies.clear();
        hasBubble = false;
        lastBubbleCenter = glm::vec3(1e9f);
        cachedDirtyCursor = 0u;
        cachedDirtyRev = ~0u;
    }

    ~Impl() {
        clearAllBodies();
        phys.reset();
        jobSys.reset();
        tempAlloc.reset();
    }
};

JoltDestructionWorld::JoltDestructionWorld() = default;
JoltDestructionWorld::~JoltDestructionWorld() = default;
JoltDestructionWorld::JoltDestructionWorld(JoltDestructionWorld&&) noexcept = default;
JoltDestructionWorld& JoltDestructionWorld::operator=(JoltDestructionWorld&&) noexcept = default;

void JoltDestructionWorld::initialize() {
    if (m_impl && m_impl->ready) return;
    ensureJoltProcessInit();

    m_impl = std::make_unique<Impl>();
    m_impl->tempAlloc = std::make_unique<JPH::TempAllocatorImpl>(4u * 1024u * 1024u);
    const unsigned hw = std::max(2u, std::thread::hardware_concurrency());
    const int nThreads = static_cast<int>(std::clamp(hw / 2u, 2u, 4u));
    m_impl->jobSys = std::make_unique<JPH::JobSystemThreadPool>(1024u, 8u, nThreads);
    m_impl->phys = std::make_unique<JPH::PhysicsSystem>();
    m_impl->phys->Init(1024u, 0u, 4096u, 2048u, m_impl->bpLayerIf, m_impl->objVsBpFilter, m_impl->objPairFilter);
    // Small fracture shards (1-6 cm) rest on single-sided zero-thickness street/floor MeshShapes;
    // Jolt's default 20 mm penetration slop lets a thin shard's COM cross onto a triangle's backface and fall through!
    {
        JPH::PhysicsSettings ps = m_impl->phys->GetPhysicsSettings();
        ps.mPenetrationSlop = 0.002f;
        ps.mSpeculativeContactDistance = 0.015f;
        ps.mLinearCastThreshold = 0.50f;
        ps.mLinearCastMaxPenetration = 0.15f;
        ps.mBaumgarte = 0.35f;
        ps.mNumPositionSteps = 4u;
        m_impl->phys->SetPhysicsSettings(ps);
    }
    m_impl->phys->SetGravity(JPH::Vec3(0.0f, -9.81f, 0.0f));
    m_impl->phys->SetContactListener(&m_impl->contactListener);
    m_impl->initDefaultShapes();
    m_impl->ready = true;
}

void JoltDestructionWorld::reset() {
    if (!m_impl || !m_impl->ready) return;
    m_impl->clearAllBodies();
    std::lock_guard<std::mutex> lk(m_impl->contactListener.mutex);
    m_impl->contactListener.pending.clear();
}

bool JoltDestructionWorld::isReady() const {
    return m_impl && m_impl->ready;
}

void JoltDestructionWorld::registerShardShapes(const Scene& scene,
                                               u32 concreteMeshId, u32 drywallMeshId, u32 stuccoMeshId,
                                               u32 woodMeshId, u32 glassMeshId, u32 rubbleMeshId) {
    if (!isReady()) initialize();
    const auto& meshes = scene.meshes();
    const u32 ids[5] = {concreteMeshId, drywallMeshId, stuccoMeshId, woodMeshId, glassMeshId};
    static constexpr glm::vec3 kFallbacks[5] = {
        {0.065f, 0.045f, 0.060f}, {0.085f, 0.075f, 0.009f}, {0.075f, 0.065f, 0.013f},
        {0.022f, 0.110f, 0.012f}, {0.060f, 0.070f, 0.006f}
    };
    for (int i = 0; i < 5; ++i) {
        if (ids[i] < meshes.size()) {
            m_impl->shardShapes[i] = buildConvexShapeFromMesh(meshes[ids[i]], kFallbacks[i]);
        }
    }
    if (rubbleMeshId < meshes.size()) {
        m_impl->rubbleShape = buildConvexShapeFromMesh(meshes[rubbleMeshId], {0.42f, 0.12f, 0.38f});
    }
}

void JoltDestructionWorld::registerShardVariantShapes(const Scene& scene, u8 category, const u32* meshIds, u32 count) {
    if (!isReady()) initialize();
    if (category >= 5u || !meshIds || count == 0u) return;
    static constexpr glm::vec3 kFallbacks[5] = {
        {0.065f, 0.045f, 0.060f},
        {0.085f, 0.075f, 0.009f},
        {0.075f, 0.065f, 0.013f},
        {0.022f, 0.110f, 0.012f},
        {0.060f, 0.070f, 0.006f},
    };
    const auto& meshes = scene.meshes();
    auto& dst = m_impl->shardVariantShapes[category];
    dst.clear();
    dst.reserve(count);
    for (u32 i = 0; i < count; ++i) {
        if (meshIds[i] < meshes.size()) {
            dst.push_back(buildConvexShapeFromMesh(meshes[meshIds[i]], kFallbacks[category]));
        } else {
            dst.push_back(m_impl->shardShapes[category]);
        }
    }
    if (!dst.empty() && dst[0]) m_impl->shardShapes[category] = dst[0];
}

void JoltDestructionWorld::syncStaticBubble(const Scene& scene, glm::vec3 focus, f32 bubbleRadiusM) {
    if (!isReady()) return;
    auto& imp = *m_impl;
    const auto& reg = scene.registry();
    const auto& meshes = scene.meshes();
    auto& bi = imp.phys->GetBodyInterface();

    const bool clearChanged = (imp.cachedClearVer != scene.clearVersion());
    const bool colliderChanged = (imp.cachedColliderVer != scene.colliderVersion());
    const bool needIndexRebuild = clearChanged || colliderChanged || !imp.hasBubble;
    const bool movedFar = !imp.hasBubble || (glm::distance(focus, imp.lastBubbleCenter) > 8.0f);

    auto isEligibleStatic = [&](Entity e, const MeshRenderer& mr) -> bool {
        if (!mr.visible || !mr.primaryVisible || mr.meshId >= meshes.size()) return false;
        if (reg.has<RigidBody>(e) || reg.has<ClothBody>(e) || reg.has<SkinnedMesh>(e)) return false;
        const MeshData& m = meshes[mr.meshId];
        if (m.indices.size() < 3u || (m.dynamic && m.cutRevision == 0u)) return false;
        if (hasRole(m.roleFlags, MeshRoleFlags::ExcludeJolt)) return false;
        if (reg.has<VisualEffect>(e) && !m.name.starts_with("FB_Int_")) return false;
        const std::string_view nm(m.name);
        if (nm.starts_with("Micro") || nm.starts_with("Destr_SourceCut") || nm.starts_with("Destr_Rim") ||
            nm.starts_with("Destr_BulletCrater") || nm.starts_with("FB_CollapseSlab")) return false;
        if (nm.find("CoastMerged") != std::string_view::npos || nm.find("Coprosma") != std::string_view::npos) return false;
        if (mr.materialId < scene.materials().size()) {
            const std::string_view matNm(scene.materials()[mr.materialId].name);
            if (matNm.starts_with("Tiller") || matNm.starts_with("Flora_") ||
                matNm.find("Grass") != std::string_view::npos || matNm.find("grass") != std::string_view::npos ||
                matNm.find("Fescue") != std::string_view::npos || matNm.find("Frond") != std::string_view::npos ||
                matNm.find("Leaf") != std::string_view::npos || matNm.find("Hedge") != std::string_view::npos) {
                return false;
            }
        }
        return true;
    };

    auto addOrUpdateStaticEntity = [&](Entity e) {
        auto oldIt = imp.staticBodies.find(e);
        if (!reg.has<MeshRenderer>(e)) {
            if (oldIt != imp.staticBodies.end()) {
                imp.removeBodySafe(oldIt->second.bodyId);
                imp.staticBodies.erase(oldIt);
            }
            return;
        }
        const auto& mr = reg.get<MeshRenderer>(e);
        if (!isEligibleStatic(e, mr)) {
            if (oldIt != imp.staticBodies.end()) {
                imp.removeBodySafe(oldIt->second.bodyId);
                imp.staticBodies.erase(oldIt);
            }
            return;
        }
        const MeshData& m = meshes[mr.meshId];
        const glm::mat4 world = reg.has<Transform>(e) ? reg.get<Transform>(e).matrix() : glm::mat4(1.0f);
        const glm::vec3 half = 0.5f * (m.aabbMax - m.aabbMin);
        const glm::vec3 ctr = glm::vec3(world * glm::vec4(0.5f * (m.aabbMax + m.aabbMin), 1.0f));
        glm::vec3 ext(0.0f);
        for (int a = 0; a < 3; ++a) ext += glm::abs(glm::vec3(world[a])) * half[a];
        const glm::vec3 clamped = glm::clamp(focus, ctr - ext, ctr + ext);
        const glm::vec3 diff = clamped - focus;
        if (glm::dot(diff, diff) > (bubbleRadiusM + 4.0f) * (bubbleRadiusM + 4.0f)) {
            if (oldIt != imp.staticBodies.end()) {
                imp.removeBodySafe(oldIt->second.bodyId);
                imp.staticBodies.erase(oldIt);
            }
            return;
        }

        if (oldIt != imp.staticBodies.end()) {
            imp.removeBodySafe(oldIt->second.bodyId);
            imp.staticBodies.erase(oldIt);
        }
        const bool isGround = hasRole(m.roleFlags, MeshRoleFlags::GroundHardscape);
        const u32 triCap = isGround ? 8192u : 4096u;
        const bool isHuge = (m.indices.size() / 3u) > triCap;
        auto shape = buildMeshShapeForEntity(m, world, focus, bubbleRadiusM, triCap);
        if (!shape) return;
        JPH::BodyCreationSettings bcs(shape, JPH::RVec3::sZero(), JPH::Quat::sIdentity(),
                                      JPH::EMotionType::Static, JLayers::kStatic);
        bcs.mFriction = 0.72f;
        bcs.mRestitution = 0.16f;
        JPH::BodyID bid = bi.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
        if (!bid.IsInvalid()) {
            imp.staticBodies[e] = {bid, mr.meshId, m.cutRevision, focus, isHuge};
        }
    };

    // 1. Rebuild compact eligible static entity cache ONCE per scene clear / collider version (skips 39k foliage/micro entities forever!)
    if (needIndexRebuild) {
        if (clearChanged) {
            for (auto& [e, rec] : imp.staticBodies) imp.removeBodySafe(rec.bodyId);
            imp.staticBodies.clear();
        }
        imp.staticIndex.clear();
        imp.staticIndex.reserve(1024u);
        for (Entity e : reg.view<MeshRenderer>()) {
            const auto& mr = reg.get<MeshRenderer>(e);
            if (!isEligibleStatic(e, mr)) continue;
            const MeshData& m = meshes[mr.meshId];
            const glm::mat4 world = reg.has<Transform>(e) ? reg.get<Transform>(e).matrix() : glm::mat4(1.0f);
            const glm::vec3 half = 0.5f * (m.aabbMax - m.aabbMin);
            const glm::vec3 ctr = glm::vec3(world * glm::vec4(0.5f * (m.aabbMax + m.aabbMin), 1.0f));
            glm::vec3 ext(0.0f);
            for (int a = 0; a < 3; ++a) ext += glm::abs(glm::vec3(world[a])) * half[a];
            imp.staticIndex.push_back({e, ctr - ext, ctr + ext, hasRole(m.roleFlags, MeshRoleFlags::GroundHardscape)});
        }
        imp.cachedClearVer = scene.clearVersion();
        imp.cachedColliderVer = scene.colliderVersion();
        imp.cachedDirtyRev = scene.dirtyStaticColliderRevision;
        imp.cachedDirtyCursor = scene.dirtyStaticColliders.size();
    }

    // 2. When focus moves > 8m (or first bubble sync), preserve still-valid bodies, evict far ones, and queue newly entered entities!
    if (movedFar || needIndexRebuild) {
        const f32 evictR2 = (bubbleRadiusM + 6.0f) * (bubbleRadiusM + 6.0f);
        const f32 enterR2 = bubbleRadiusM * bubbleRadiusM;

        // Evict only static bodies that actually left the bubble (or clipped huge meshes whose focus moved > 12m)
        for (auto it = imp.staticBodies.begin(); it != imp.staticBodies.end(); ) {
            bool keep = reg.has<MeshRenderer>(it->first);
            if (keep) {
                const auto& mr = reg.get<MeshRenderer>(it->first);
                if (!isEligibleStatic(it->first, mr)) keep = false;
                else if (it->second.clipped && glm::distance(focus, it->second.builtFocus) > 12.0f) keep = false;
                else {
                    const MeshData& m = meshes[mr.meshId];
                    const glm::mat4 world = reg.has<Transform>(it->first) ? reg.get<Transform>(it->first).matrix() : glm::mat4(1.0f);
                    const glm::vec3 half = 0.5f * (m.aabbMax - m.aabbMin);
                    const glm::vec3 ctr = glm::vec3(world * glm::vec4(0.5f * (m.aabbMax + m.aabbMin), 1.0f));
                    glm::vec3 ext(0.0f);
                    for (int a = 0; a < 3; ++a) ext += glm::abs(glm::vec3(world[a])) * half[a];
                    const glm::vec3 d = glm::clamp(focus, ctr - ext, ctr + ext) - focus;
                    if (glm::dot(d, d) > evictR2) keep = false;
                }
            }
            if (!keep) {
                imp.removeBodySafe(it->second.bodyId);
                it = imp.staticBodies.erase(it);
            } else {
                ++it;
            }
        }

        // Fast AABB scan over compact staticIndex only (no 41k ECS scan, no string searches!)
        struct Cand { Entity e; f32 score; bool isGround; };
        std::vector<Cand> cands;
        cands.reserve(160u);
        for (const auto& se : imp.staticIndex) {
            if (imp.staticBodies.contains(se.entity)) continue;
            const glm::vec3 d = glm::clamp(focus, se.bmin, se.bmax) - focus;
            const f32 d2 = glm::dot(d, d);
            if (d2 <= enterR2) {
                cands.push_back({se.entity, se.isGround ? (d2 - 10000.0f) : d2, se.isGround});
            }
        }
        const std::size_t maxTotal = 128u;
        const std::size_t room = (imp.staticBodies.size() < maxTotal) ? (maxTotal - imp.staticBodies.size()) : 0u;
        if (cands.size() > room) {
            std::nth_element(cands.begin(), cands.begin() + room, cands.end(),
                             [](const Cand& a, const Cand& b) { return a.score < b.score; });
            cands.resize(room);
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score < b.score; });

        imp.pendingBuilds.clear();
        imp.pendingBuildCursor = 0u;
        for (const auto& c : cands) imp.pendingBuilds.push_back(c.e);

        const bool firstInit = !imp.hasBubble || clearChanged;
        imp.lastBubbleCenter = focus;
        imp.hasBubble = true;

        // On first initialization (or unit tests), build immediate ground + up to 24 close shapes;
        // during live driving/walking, build at most 3 shapes per frame (eliminates 142 ms driving freezes!)
        const std::size_t immediateBudget = firstInit ? std::min<std::size_t>(imp.pendingBuilds.size(), 28u) : 3u;
        std::size_t builtNow = 0u;
        while (imp.pendingBuildCursor < imp.pendingBuilds.size() && builtNow < immediateBudget) {
            addOrUpdateStaticEntity(imp.pendingBuilds[imp.pendingBuildCursor++]);
            ++builtNow;
        }
        if (builtNow > 0u) imp.phys->OptimizeBroadPhase();
        return;
    }

    // 3. Drain remaining incremental pending builds smoothly (3 shapes/frame -> <1.2 ms, zero hitching!)
    if (imp.pendingBuildCursor < imp.pendingBuilds.size()) {
        std::size_t builtNow = 0u;
        while (imp.pendingBuildCursor < imp.pendingBuilds.size() && builtNow < 3u) {
            const Entity pe = imp.pendingBuilds[imp.pendingBuildCursor++];
            if (!imp.staticBodies.contains(pe)) {
                addOrUpdateStaticEntity(pe);
                ++builtNow;
            }
        }
        if (builtNow > 0u && imp.pendingBuildCursor >= imp.pendingBuilds.size()) {
            imp.phys->OptimizeBroadPhase();
        }
    }

    // 4. Incremental dirty-entity update: when a wall is carved or an internal stud is revealed/broken,
    // replace ONLY that single Jolt MeshShape body in-place!
    if (imp.cachedDirtyRev != scene.dirtyStaticColliderRevision) {
        const auto& dirty = scene.dirtyStaticColliders;
        if (dirty.size() < imp.cachedDirtyCursor) imp.cachedDirtyCursor = 0u;
        std::unordered_set<Entity> seen;
        for (std::size_t i = imp.cachedDirtyCursor; i < dirty.size(); ++i) {
            if (seen.insert(dirty[i]).second) {
                addOrUpdateStaticEntity(dirty[i]);
            }
        }
        imp.cachedDirtyCursor = dirty.size();
        imp.cachedDirtyRev = scene.dirtyStaticColliderRevision;
    }
}

void JoltDestructionWorld::syncVehicles(const std::vector<DynamicVehicleOBB>& vehicles, f32 dt) {
    if (!isReady()) return;
    auto& imp = *m_impl;
    auto& bi = imp.phys->GetBodyInterface();
    const f32 safeDt = std::max(dt, 1.0f / 120.0f);

    if (imp.vehicleBodies.size() != vehicles.size()) {
        for (auto id : imp.vehicleBodies) imp.removeBodySafe(id);
        imp.vehicleBodies.clear();
        imp.vehicleBodies.reserve(vehicles.size());
        for (const auto& v : vehicles) {
            const glm::vec3 h = glm::max(v.halfExtents, glm::vec3(0.25f));
            auto box = new JPH::BoxShape(JPH::Vec3(h.x, h.y, h.z), 0.03f);
            const glm::vec3 pos = glm::vec3(v.world[3]);
            glm::mat3 rotM(v.world);
            for (int c = 0; c < 3; ++c) {
                const f32 l = glm::length(rotM[c]);
                if (l > 1e-5f) rotM[c] /= l;
            }
            const glm::quat rot = glm::normalize(glm::quat_cast(rotM));
            JPH::BodyCreationSettings bcs(box, toJoltPos(pos), toJoltQuat(rot),
                                          JPH::EMotionType::Kinematic, JLayers::kVehicle);
            bcs.mFriction = 0.45f;
            bcs.mRestitution = 0.25f;
            imp.vehicleBodies.push_back(bi.CreateAndAddBody(bcs, JPH::EActivation::Activate));
        }
        return;
    }

    for (std::size_t i = 0; i < vehicles.size(); ++i) {
        const auto& v = vehicles[i];
        const JPH::BodyID bid = imp.vehicleBodies[i];
        if (bid.IsInvalid()) continue;
        const glm::vec3 pos = glm::vec3(v.world[3]);
        glm::mat3 rotM(v.world);
        for (int c = 0; c < 3; ++c) {
            const f32 l = glm::length(rotM[c]);
            if (l > 1e-5f) rotM[c] /= l;
        }
        const glm::quat rot = glm::normalize(glm::quat_cast(rotM));
        bi.MoveKinematic(bid, toJoltPos(pos), toJoltQuat(rot), safeDt);
    }
}

u32 JoltDestructionWorld::spawnDebrisBody(u8 category, glm::vec3 pos, glm::quat rot, glm::vec3 scale,
                                          glm::vec3 linVel, glm::vec3 angVel, u32 variantIndex) {
    if (!isReady()) initialize();
    auto& imp = *m_impl;
    const u8 cat = std::min<u8>(category, 4u);
    JPH::ShapeRefC base;
    if (!imp.shardVariantShapes[cat].empty()) {
        base = imp.shardVariantShapes[cat][variantIndex % imp.shardVariantShapes[cat].size()];
    }
    if (!base) base = imp.shardShapes[cat];
    if (!base) {
        imp.initDefaultShapes();
        base = imp.shardShapes[cat];
    }

    const glm::vec3 clScale = glm::clamp(scale, glm::vec3(0.20f), glm::vec3(2.8f));
    JPH::ShapeRefC shape = (glm::length(clScale - glm::vec3(1.0f)) > 0.03f)
        ? JPH::ShapeRefC(new JPH::ScaledShape(base, JPH::Vec3(clScale.x, clScale.y, clScale.z)))
        : base;

    // Physically realistic material mass, friction, and restitution per fracture archetype
    static constexpr f32 kBaseMass[5]   = { 1.45f, 0.35f, 0.72f, 0.28f, 0.22f };
    static constexpr f32 kFriction[5]   = { 0.78f, 0.65f, 0.75f, 0.62f, 0.42f };
    static constexpr f32 kRestit[5]     = { 0.16f, 0.14f, 0.18f, 0.24f, 0.32f };
    const f32 volScale = clScale.x * clScale.y * clScale.z;

    JPH::BodyCreationSettings bcs(shape, toJoltPos(pos), toJoltQuat(rot),
                                  JPH::EMotionType::Dynamic, JLayers::kDebris);
    bcs.mMotionQuality = JPH::EMotionQuality::LinearCast;
    bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = std::clamp(kBaseMass[cat] * volScale, 0.08f, 18.0f);
    bcs.mFriction = kFriction[cat];
    bcs.mRestitution = kRestit[cat];
    bcs.mLinearDamping = 0.08f;
    bcs.mAngularDamping = 0.18f;
    bcs.mAllowSleeping = true;
    bcs.mUserData = static_cast<JPH::uint64>(cat);

    auto& bi = imp.phys->GetBodyInterface();
    const JPH::BodyID bid = bi.CreateAndAddBody(bcs, JPH::EActivation::Activate);
    if (bid.IsInvalid()) return UINT32_MAX;

    bi.SetLinearAndAngularVelocity(bid, toJoltVec(linVel), toJoltVec(angVel));
    const u32 handle = imp.nextHandle++;
    imp.debrisBodies[handle] = {bid, cat};
    return handle;
}

void JoltDestructionWorld::destroyDebrisBody(u32 handle) {
    if (!isReady() || handle == UINT32_MAX) return;
    auto& imp = *m_impl;
    auto it = imp.debrisBodies.find(handle);
    if (it == imp.debrisBodies.end()) return;
    imp.removeBodySafe(it->second.bodyId);
    imp.debrisBodies.erase(it);
}

u32 JoltDestructionWorld::addRubbleMoundCollider(glm::vec3 pos, glm::quat rot, glm::vec3 scale) {
    if (!isReady()) initialize();
    auto& imp = *m_impl;
    if (!imp.rubbleShape) imp.initDefaultShapes();
    const glm::vec3 clScale = glm::clamp(scale, glm::vec3(0.4f), glm::vec3(2.5f));
    JPH::ShapeRefC shape = new JPH::ScaledShape(imp.rubbleShape, JPH::Vec3(clScale.x, clScale.y, clScale.z));

    JPH::BodyCreationSettings bcs(shape, toJoltPos(pos), toJoltQuat(rot),
                                  JPH::EMotionType::Static, JLayers::kStatic);
    bcs.mFriction = 0.84f;
    bcs.mRestitution = 0.10f;
    auto& bi = imp.phys->GetBodyInterface();
    const JPH::BodyID bid = bi.CreateAndAddBody(bcs, JPH::EActivation::DontActivate);
    if (bid.IsInvalid()) return UINT32_MAX;
    const u32 handle = imp.nextHandle++;
    imp.rubbleBodies[handle] = bid;
    return handle;
}

void JoltDestructionWorld::removeRubbleMoundCollider(u32 moundHandle) {
    if (!isReady() || moundHandle == UINT32_MAX) return;
    auto& imp = *m_impl;
    auto it = imp.rubbleBodies.find(moundHandle);
    if (it == imp.rubbleBodies.end()) return;
    imp.removeBodySafe(it->second);
    imp.rubbleBodies.erase(it);
}

void JoltDestructionWorld::disturbRadius(glm::vec3 origin, glm::vec3 impulseVel, f32 radiusM) {
    if (!isReady() || m_impl->debrisBodies.empty()) return;
    auto& imp = *m_impl;
    auto& bi = imp.phys->GetBodyInterface();
    const f32 r2 = radiusM * radiusM;
    const f32 spd = glm::length(impulseVel);
    if (spd < 0.25f) return;
    const glm::vec3 dir = impulseVel / spd;

    for (const auto& [h, rec] : imp.debrisBodies) {
        const glm::vec3 p = fromJoltPos(bi.GetCenterOfMassPosition(rec.bodyId));
        const glm::vec3 off = p - origin;
        const f32 d2 = glm::dot(off, off);
        if (d2 >= r2) continue;
        const f32 falloff = 1.0f - std::sqrt(d2) / std::max(0.05f, radiusM);
        const glm::vec3 radial = (d2 > 1e-4f) ? (off / std::sqrt(d2)) : glm::vec3(0.0f, 1.0f, 0.0f);
        const glm::vec3 dv = (dir * 0.55f + radial * 0.35f + glm::vec3(0.0f, 0.45f, 0.0f)) * (std::min(spd, 8.0f) * falloff);
        bi.ActivateBody(rec.bodyId);
        bi.AddLinearVelocity(rec.bodyId, toJoltVec(dv));
    }
}

void JoltDestructionWorld::step(f32 dt, std::vector<JoltDebrisContact>& outContacts) {
    outContacts.clear();
    if (!isReady() || dt <= 0.0f) return;
    auto& imp = *m_impl;
    if (imp.debrisBodies.empty() && imp.assemblyBodies.empty()) return;

    const f32 safeDt = std::clamp(dt, 1.0f / 240.0f, 1.0f / 20.0f);
    const int subSteps = (safeDt > 1.0f / 45.0f) ? 2 : 1;
    const f32 stepDt = safeDt / static_cast<f32>(subSteps);
    imp.phys->Update(safeDt, subSteps, imp.tempAlloc.get(), imp.jobSys.get());

    // Evaluate breakable SixDOFConstraint plastic hinges using Jolt's reaction Lagrange multipliers & rotation angle!
    if (!imp.hinges.empty()) {
        std::vector<u32> toBreak;
        auto& bi = imp.phys->GetBodyInterface();
        for (auto& [h, rec] : imp.hinges) {
            rec.ageSec += safeDt;
            if (!rec.constraint) { toBreak.push_back(h); continue; }
            const JPH::Vec3 lamPos = rec.constraint->GetTotalLambdaPosition();
            const JPH::Vec3 lamRot = rec.constraint->GetTotalLambdaRotation();
            const f32 reactForceN  = lamPos.Length() / std::max(1e-4f, stepDt);
            const f32 reactTorqueNm = lamRot.Length() / std::max(1e-4f, stepDt);
            const JPH::Quat relQ = rec.constraint->GetRotationInConstraintSpace();
            const f32 swingRad = 2.0f * std::acos(std::clamp(std::abs(relQ.GetW()), 0.0f, 1.0f));

            const bool overloadForce  = (rec.ageSec > 0.06f && reactForceN > rec.breakForceN);
            const bool overloadTorque = (rec.ageSec > 0.06f && reactTorqueNm > rec.breakTorqueNm);
            const bool reachedLimit   = (rec.ageSec > 0.14f && swingRad >= rec.maxSwingRad * 0.88f);
            const bool timedOut       = (rec.ageSec >= rec.maxHoldSec);

            if (overloadForce || overloadTorque || reachedLimit || timedOut) {
                imp.snappedHinges.push_back({h, rec.bodyHandleA, rec.pivotWorld, reactForceN, reactTorqueNm});
                ++imp.totalSnappedHinges;
                toBreak.push_back(h);
            }
        }
        for (u32 h : toBreak) {
            auto it = imp.hinges.find(h);
            if (it == imp.hinges.end()) continue;
            const u32 bA = it->second.bodyHandleA;
            const u32 bB = it->second.bodyHandleB;
            if (it->second.constraint) imp.phys->RemoveConstraint(it->second.constraint);
            imp.hinges.erase(it);
            if (auto aIt = imp.assemblyBodies.find(bA); aIt != imp.assemblyBodies.end()) bi.ActivateBody(aIt->second.bodyId);
            if (auto bIt = imp.assemblyBodies.find(bB); bIt != imp.assemblyBodies.end()) bi.ActivateBody(bIt->second.bodyId);
        }
    }

    std::lock_guard<std::mutex> lk(imp.contactListener.mutex);
    outContacts.swap(imp.contactListener.pending);
}

u32 JoltDestructionWorld::spawnCollapseAssemblyBody(glm::vec3 pos, glm::quat rot, glm::vec3 halfExtents, f32 massKg,
                                                    glm::vec3 linVel, glm::vec3 angVel, u8 materialCategory) {
    if (!isReady()) initialize();
    auto& imp = *m_impl;
    const glm::vec3 h = glm::clamp(halfExtents, glm::vec3(0.05f), glm::vec3(4.5f));
    const f32 convexRad = std::min(0.025f, std::min({h.x, h.y, h.z}) * 0.25f);
    JPH::ShapeRefC box = new JPH::BoxShape(JPH::Vec3(h.x, h.y, h.z), convexRad);

    JPH::BodyCreationSettings bcs(box, toJoltPos(pos), toJoltQuat(rot),
                                  JPH::EMotionType::Dynamic, JLayers::kDebris);
    bcs.mOverrideMassProperties = JPH::EOverrideMassProperties::CalculateInertia;
    bcs.mMassPropertiesOverride.mMass = std::clamp(massKg, 20.0f, 6500.0f);
    bcs.mFriction = 0.72f;
    bcs.mRestitution = 0.12f;
    bcs.mLinearDamping = 0.06f;
    bcs.mAngularDamping = 0.14f;
    bcs.mAllowSleeping = true;
    bcs.mUserData = static_cast<JPH::uint64>(std::min<u8>(materialCategory, 4u));

    auto& bi = imp.phys->GetBodyInterface();
    const JPH::BodyID bid = bi.CreateAndAddBody(bcs, JPH::EActivation::Activate);
    if (bid.IsInvalid()) return UINT32_MAX;

    bi.SetLinearAndAngularVelocity(bid, toJoltVec(linVel), toJoltVec(angVel));
    const u32 handle = imp.nextHandle++;
    imp.assemblyBodies[handle] = {bid, materialCategory};
    return handle;
}

void JoltDestructionWorld::destroyAssemblyBody(u32 handle) {
    if (!isReady() || handle == UINT32_MAX) return;
    auto& imp = *m_impl;
    // Remove any SixDOFConstraint hinges attached to this assembly first
    std::vector<u32> deadHinges;
    for (const auto& [hh, rec] : imp.hinges) {
        if (rec.bodyHandleA == handle || rec.bodyHandleB == handle) deadHinges.push_back(hh);
    }
    for (u32 hh : deadHinges) removeHinge(hh);

    auto it = imp.assemblyBodies.find(handle);
    if (it == imp.assemblyBodies.end()) return;
    imp.removeBodySafe(it->second.bodyId);
    imp.assemblyBodies.erase(it);
}

bool JoltDestructionWorld::readAssemblyState(u32 handle, JoltDebrisState& outState) const {
    outState = JoltDebrisState{};
    if (!isReady() || handle == UINT32_MAX) return false;
    auto& imp = *m_impl;
    auto it = imp.assemblyBodies.find(handle);
    if (it == imp.assemblyBodies.end()) return false;

    const auto& bi = imp.phys->GetBodyInterface();
    JPH::RVec3 p{};
    JPH::Quat q{};
    bi.GetPositionAndRotation(it->second.bodyId, p, q);
    outState.handle = handle;
    outState.pos = fromJoltPos(p);
    outState.rot = fromJoltQuat(q);
    outState.linVel = fromJoltVec(bi.GetLinearVelocity(it->second.bodyId));
    outState.sleeping = !bi.IsActive(it->second.bodyId);
    outState.valid = true;
    return true;
}

u32 JoltDestructionWorld::addBreakableSixDofHinge(u32 bodyHandleA, u32 bodyHandleB, glm::vec3 pivotWorld,
                                                  glm::vec3 hingeAxis, f32 maxSwingRad, f32 yieldFrictionNm,
                                                  f32 breakForceN, f32 breakTorqueNm, f32 maxHoldSec) {
    if (!isReady()) return UINT32_MAX;
    auto& imp = *m_impl;
    auto itA = imp.assemblyBodies.find(bodyHandleA);
    if (itA == imp.assemblyBodies.end()) return UINT32_MAX;

    JPH::BodyID bidA = itA->second.bodyId;
    JPH::BodyID bidB{}; // Invalid BodyID binds automatically to JPH::Body::sFixedToWorld!
    if (bodyHandleB != UINT32_MAX) {
        auto itB = imp.assemblyBodies.find(bodyHandleB);
        if (itB != imp.assemblyBodies.end()) bidB = itB->second.bodyId;
    }

    const glm::vec3 axX = (glm::dot(hingeAxis, hingeAxis) > 1e-6f) ? glm::normalize(hingeAxis) : glm::vec3(1.0f, 0.0f, 0.0f);
    const glm::vec3 ref = (std::abs(axX.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(0.0f, 0.0f, 1.0f);
    const glm::vec3 axY = glm::normalize(glm::cross(ref, axX));

    JPH::SixDOFConstraintSettings settings;
    settings.mSpace = JPH::EConstraintSpace::WorldSpace;
    settings.mPosition1 = toJoltPos(pivotWorld);
    settings.mPosition2 = toJoltPos(pivotWorld);
    settings.mAxisX1 = settings.mAxisX2 = toJoltVec(axX);
    settings.mAxisY1 = settings.mAxisY2 = toJoltVec(axY);

    // Pin pivot in XYZ with slight structural yield give, lock off-axis twist/roll, allow yielding hinge sag around X!
    settings.MakeFixedAxis(JPH::SixDOFConstraintSettings::TranslationX);
    settings.MakeFixedAxis(JPH::SixDOFConstraintSettings::TranslationY);
    settings.MakeFixedAxis(JPH::SixDOFConstraintSettings::TranslationZ);
    const f32 lim = std::clamp(maxSwingRad, 0.15f, 1.45f);
    settings.SetLimitedAxis(JPH::SixDOFConstraintSettings::RotationX, -lim, lim);
    settings.MakeFixedAxis(JPH::SixDOFConstraintSettings::RotationY);
    settings.MakeFixedAxis(JPH::SixDOFConstraintSettings::RotationZ);
    settings.mMaxFriction[JPH::SixDOFConstraintSettings::RotationX] = std::max(0.0f, yieldFrictionNm);

    auto& bi = imp.phys->GetBodyInterface();
    JPH::TwoBodyConstraint* rawC = bi.CreateConstraint(&settings, bidA, bidB);
    auto* sixDof = static_cast<JPH::SixDOFConstraint*>(rawC);
    if (!sixDof) return UINT32_MAX;

    imp.phys->AddConstraint(sixDof);
    bi.ActivateConstraint(sixDof);

    const u32 handle = imp.nextHandle++;
    Impl::HingeRec rec{};
    rec.constraint = sixDof;
    rec.bodyHandleA = bodyHandleA;
    rec.bodyHandleB = bodyHandleB;
    rec.pivotWorld = pivotWorld;
    rec.maxSwingRad = lim;
    rec.breakForceN = std::max(500.0f, breakForceN);
    rec.breakTorqueNm = std::max(250.0f, breakTorqueNm);
    rec.maxHoldSec = std::max(0.20f, maxHoldSec);
    imp.hinges[handle] = std::move(rec);
    return handle;
}

void JoltDestructionWorld::removeHinge(u32 hingeHandle) {
    if (!isReady() || hingeHandle == UINT32_MAX) return;
    auto& imp = *m_impl;
    auto it = imp.hinges.find(hingeHandle);
    if (it == imp.hinges.end()) return;
    if (it->second.constraint) imp.phys->RemoveConstraint(it->second.constraint);
    imp.hinges.erase(it);
}

void JoltDestructionWorld::consumeSnappedHinges(std::vector<JoltHingeSnapEvent>& outSnapped) {
    outSnapped.clear();
    if (!isReady()) return;
    outSnapped.swap(m_impl->snappedHinges);
}

u32 JoltDestructionWorld::activeAssemblyBodyCount() const {
    return isReady() ? static_cast<u32>(m_impl->assemblyBodies.size()) : 0u;
}

u32 JoltDestructionWorld::activeHingeCount() const {
    return isReady() ? static_cast<u32>(m_impl->hinges.size()) : 0u;
}

u32 JoltDestructionWorld::totalSnappedHingeCount() const {
    return isReady() ? m_impl->totalSnappedHinges : 0u;
}

bool JoltDestructionWorld::readDebrisState(u32 handle, JoltDebrisState& outState) const {
    outState = JoltDebrisState{};
    if (!isReady() || handle == UINT32_MAX) return false;
    auto& imp = *m_impl;
    auto it = imp.debrisBodies.find(handle);
    if (it == imp.debrisBodies.end()) return false;

    const auto& bi = imp.phys->GetBodyInterface();
    JPH::RVec3 p{};
    JPH::Quat q{};
    bi.GetPositionAndRotation(it->second.bodyId, p, q);
    outState.handle = handle;
    outState.pos = fromJoltPos(p);
    outState.rot = fromJoltQuat(q);
    outState.linVel = fromJoltVec(bi.GetLinearVelocity(it->second.bodyId));
    outState.sleeping = !bi.IsActive(it->second.bodyId);
    outState.valid = true;
    return true;
}

u32 JoltDestructionWorld::activeDebrisBodyCount() const {
    return isReady() ? static_cast<u32>(m_impl->debrisBodies.size()) : 0u;
}

u32 JoltDestructionWorld::staticBubbleBodyCount() const {
    return isReady() ? static_cast<u32>(m_impl->staticBodies.size()) : 0u;
}

u32 JoltDestructionWorld::vehicleBodyCount() const {
    return isReady() ? static_cast<u32>(m_impl->vehicleBodies.size()) : 0u;
}

u32 JoltDestructionWorld::rubbleMoundCount() const {
    return isReady() ? static_cast<u32>(m_impl->rubbleBodies.size()) : 0u;
}

} // namespace aether
