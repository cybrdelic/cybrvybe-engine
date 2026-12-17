#include "gameplay/destruction_internal.hpp"

namespace aether {
namespace destr_detail {


// Crisp 16-segment 3-ring concave PBR bullet spall crater with polar UVs (paired with SurfaceDetailTag::BulletCrater tag 50!)
// Neutral bright vertex colors prevent double-darkening against material baseColor.
MeshData makeCraterDiscMesh() {
    MeshData m{};
    m.name = "Destr_BulletCrater";
    m.dynamic = false;
    constexpr int kSegs = 16;
    VertexGPU ctr{};
    ctr.position = {0.0f, 0.0002f, 0.0f};
    ctr.normal = {0.0f, 1.0f, 0.0f};
    ctr.u = 0.5f;
    ctr.v = 0.5f;
    ctr.color = {0.22f, 0.21f, 0.20f, 1.0f};
    m.vertices.push_back(ctr);
    // Ring 1: recessed entry pit bevel (radius ~0.38)
    for (int i = 0; i < kSegs; ++i) {
        const f32 ang = (6.2831853f * i) / kSegs;
        const f32 rad = 0.36f + 0.055f * std::sin(ang * 3.0f + 0.5f) + 0.035f * std::cos(ang * 5.0f);
        const f32 ca = std::cos(ang), sa = std::sin(ang);
        VertexGPU v{};
        v.position = {ca * rad, 0.0020f, sa * rad};
        v.normal = glm::normalize(glm::vec3(-ca * 0.52f, 0.85f, -sa * 0.52f));
        v.u = 0.5f + 0.5f * ca * rad;
        v.v = 0.5f + 0.5f * sa * rad;
        v.color = {0.62f, 0.60f, 0.58f, 1.0f};
        m.vertices.push_back(v);
    }
    // Ring 2: chipped spall rim crest (radius ~0.70)
    for (int i = 0; i < kSegs; ++i) {
        const f32 ang = (6.2831853f * i) / kSegs;
        const f32 rad = 0.68f + 0.09f * std::sin(ang * 3.0f + 1.1f) + 0.055f * std::cos(ang * 6.0f - 0.3f);
        const f32 ca = std::cos(ang), sa = std::sin(ang);
        VertexGPU v{};
        v.position = {ca * rad, 0.0016f, sa * rad};
        v.normal = glm::normalize(glm::vec3(-ca * 0.22f, 0.97f, -sa * 0.22f));
        v.u = 0.5f + 0.5f * ca * rad;
        v.v = 0.5f + 0.5f * sa * rad;
        v.color = {0.94f, 0.92f, 0.89f, 1.0f};
        m.vertices.push_back(v);
    }
    // Ring 3: feathered irregular outer spall edge flush with wall (radius ~0.94..1.05)
    for (int i = 0; i < kSegs; ++i) {
        const f32 ang = (6.2831853f * i) / kSegs;
        const f32 rad = 0.92f + 0.10f * std::sin(ang * 4.0f + 0.7f) + 0.06f * std::cos(ang * 7.0f - 0.5f);
        const f32 ca = std::cos(ang), sa = std::sin(ang);
        VertexGPU v{};
        v.position = {ca * rad, 0.0002f, sa * rad};
        v.normal = glm::normalize(glm::vec3(ca * 0.14f, 0.99f, sa * 0.14f));
        v.u = 0.5f + 0.5f * ca * rad;
        v.v = 0.5f + 0.5f * sa * rad;
        v.color = {0.98f, 0.96f, 0.93f, 1.0f};
        m.vertices.push_back(v);
    }
    for (int i = 0; i < kSegs; ++i) {
        const u32 r1_0 = 1u + static_cast<u32>(i);
        const u32 r1_1 = 1u + static_cast<u32>((i + 1) % kSegs);
        const u32 r2_0 = 1u + static_cast<u32>(kSegs + i);
        const u32 r2_1 = 1u + static_cast<u32>(kSegs + ((i + 1) % kSegs));
        const u32 r3_0 = 1u + static_cast<u32>(2 * kSegs + i);
        const u32 r3_1 = 1u + static_cast<u32>(2 * kSegs + ((i + 1) % kSegs));
        m.indices.push_back(0u);   m.indices.push_back(r1_1); m.indices.push_back(r1_0);
        m.indices.push_back(r1_0); m.indices.push_back(r1_1); m.indices.push_back(r2_1);
        m.indices.push_back(r1_0); m.indices.push_back(r2_1); m.indices.push_back(r2_0);
        m.indices.push_back(r2_0); m.indices.push_back(r2_1); m.indices.push_back(r3_1);
        m.indices.push_back(r2_0); m.indices.push_back(r3_1); m.indices.push_back(r3_0);
    }
    computeTangents(m);
    computeBounds(m);
    return m;
}

// Smooth 16-ring tessellated ribbed #5 deformed steel rod along Y in [-0.5, +0.5] for GPU deform.comp kind=6 plastic bending!
MeshData makeDuctileRodMesh(u32 slotIdx) {
    MeshData m{};
    m.name = "Destr_DuctileCage_" + std::to_string(slotIdx);
    m.dynamic = true;
    constexpr int kRings = 16;
    constexpr int kSides = 8;
    constexpr f32 kBaseRad = 0.0085f;

    m.vertices.reserve((kRings + 1) * kSides + 2);
    for (int r = 0; r <= kRings; ++r) {
        const f32 t = static_cast<f32>(r) / static_cast<f32>(kRings);
        const f32 y = -0.5f + t;
        const bool isRib = (r > 0 && r < kRings && (r & 1) == 1);
        const f32 rad = kBaseRad * (isRib ? 1.18f : 1.0f);
        for (int s = 0; s < kSides; ++s) {
            const f32 a = (static_cast<f32>(s) / static_cast<f32>(kSides)) * 2.0f * kPi;
            const f32 ca = std::cos(a), sa = std::sin(a);
            VertexGPU v{};
            v.position = {ca * rad, y, sa * rad};
            v.normal = {ca, 0.0f, sa};
            v.u = static_cast<f32>(s) / static_cast<f32>(kSides);
            v.v = t * 6.0f;
            v.tangent = {-sa, 0.0f, ca, 1.0f};
            v.color = glm::vec4(1.0f);
            m.vertices.push_back(v);
        }
    }
    const u32 botCtr = static_cast<u32>(m.vertices.size());
    VertexGPU vb{}; vb.position = {0.0f, -0.5f, 0.0f}; vb.normal = {0.0f, -1.0f, 0.0f}; vb.tangent = {1,0,0,1}; vb.color = {1.2f,1.2f,1.25f,1.0f};
    m.vertices.push_back(vb);
    const u32 topCtr = static_cast<u32>(m.vertices.size());
    VertexGPU vt{}; vt.position = {0.0f,  0.5f, 0.0f}; vt.normal = {0.0f,  1.0f, 0.0f}; vt.tangent = {1,0,0,1}; vt.color = {1.2f,1.2f,1.25f,1.0f};
    m.vertices.push_back(vt);

    for (int r = 0; r < kRings; ++r) {
        for (int s = 0; s < kSides; ++s) {
            const int ns = (s + 1) % kSides;
            const u32 a0 = static_cast<u32>(r * kSides + s);
            const u32 a1 = static_cast<u32>(r * kSides + ns);
            const u32 b0 = static_cast<u32>((r + 1) * kSides + s);
            const u32 b1 = static_cast<u32>((r + 1) * kSides + ns);
            m.indices.push_back(a0); m.indices.push_back(a1); m.indices.push_back(b1);
            m.indices.push_back(a0); m.indices.push_back(b1); m.indices.push_back(b0);
        }
    }
    for (int s = 0; s < kSides; ++s) {
        const int ns = (s + 1) % kSides;
        m.indices.push_back(botCtr); m.indices.push_back(static_cast<u32>(ns)); m.indices.push_back(static_cast<u32>(s));
        const u32 topBase = static_cast<u32>(kRings * kSides);
        m.indices.push_back(topCtr); m.indices.push_back(topBase + static_cast<u32>(s)); m.indices.push_back(topBase + static_cast<u32>(ns));
    }
    computeBounds(m);

    // Pre-author DeformData (kind=6u) so vk_accel.cpp pre-stages deformFixed + double-buffered deformFrame once (0 runtime vkDeviceWaitIdle!)
    m.deform.kind = 6u;
    m.deform.revision = 1u;
    m.deform.fixed.resize(m.vertices.size() * sizeof(VertexGPU));
    std::memcpy(m.deform.fixed.data(), m.vertices.data(), m.deform.fixed.size());
    RodCageFrameGPU zeroFrame{};
    m.deform.frame.resize(sizeof(RodCageFrameGPU));
    std::memcpy(m.deform.frame.data(), &zeroFrame, sizeof(RodCageFrameGPU));
    m.deform.ready = true;
    m.deform.pending = false;
    return m;
}

// Exact bit-parity CPU mirror of shaders/deform.comp::deformRodCage (updates CPU bounds & supports CPU fallback/self-test!)
void deformRodCageCpu(const std::vector<VertexGPU>& restVerts, const RodCageFrameGPU& frame, std::vector<VertexGPU>& outVerts) {
    outVerts.resize(restVerts.size());
    const u32 n = std::min(frame.activeCount, 8u);
    for (std::size_t i = 0; i < restVerts.size(); ++i) {
        VertexGPU v = restVerts[i];
        const glm::vec3 p = v.position;
        glm::vec3 totalDisp(0.0f);
        glm::mat3 jac(1.0f);
        f32 maxYield = 0.0f;

        const f32 endPin = std::clamp(1.0f - 4.0f * p.y * p.y, 0.0f, 1.0f);
        const f32 dEndPinDy = (std::abs(p.y) < 0.5f) ? (-8.0f * p.y) : 0.0f;

        for (u32 k = 0u; k < n; ++k) {
            const glm::vec3 anchor = glm::vec3(frame.nodes[k].anchorRadius);
            const f32 rad = std::max(0.04f, frame.nodes[k].anchorRadius.w);
            const glm::vec3 disp = glm::vec3(frame.nodes[k].dispPlastic);
            const f32 yieldAmt = std::clamp(frame.nodes[k].dispPlastic.w, 0.0f, 1.0f);
            const glm::vec3 d = p - anchor;
            const f32 invR2 = 1.0f / (rad * rad);
            const f32 u = glm::dot(d, d) * invR2;
            if (u < 4.5f && endPin > 0.0f) {
                const f32 g = std::exp(-u);
                const f32 w = g * endPin;
                totalDisp += disp * w;
                const glm::vec3 dg = d * (-2.0f * invR2 * g);
                const glm::vec3 dw = dg * endPin + glm::vec3(0.0f, g * dEndPinDy, 0.0f);
                jac += glm::mat3(disp * dw.x, disp * dw.y, disp * dw.z);
                maxYield = std::max(maxYield, w * yieldAmt);
            }
        }

        v.position = p + totalDisp;
        for (int iter = 0; iter < 6 && glm::determinant(jac) < 0.08f; ++iter) {
            jac = 0.5f * (jac + glm::mat3(1.0f));
        }
        const glm::vec3 bentN = glm::transpose(glm::inverse(jac)) * v.normal;
        if (glm::dot(bentN, bentN) > 1e-12f) v.normal = glm::normalize(bentN);
        glm::vec3 bentT = jac * glm::vec3(v.tangent);
        bentT -= v.normal * glm::dot(v.normal, bentT);
        if (glm::dot(bentT, bentT) > 1e-12f) v.tangent = glm::vec4(glm::normalize(bentT), v.tangent.w);
        if (maxYield > 0.05f) {
            const glm::vec3 steelSheen(0.74f, 0.76f, 0.80f);
            const f32 mixW = std::clamp(maxYield * 0.55f, 0.0f, 0.65f);
            v.color = glm::vec4(glm::mix(glm::vec3(v.color), steelSheen, mixW), v.color.w);
        }
        outVerts[i] = v;
    }
}

u8 classifySurfaceMaterial(const Scene& scene, Entity e, u32& outMatId) {
    // 0 = stone/concrete/stucco, 1 = glass, 2 = metal/car, 3 = wood, 4 = tire, 5 = terracotta/ceramic
    outMatId = 0u;
    if (e == INVALID_ENTITY || !scene.registry().has<MeshRenderer>(e)) return 0u;
    const auto& mr = scene.registry().get<MeshRenderer>(e);
    outMatId = mr.materialId;
    if (mr.materialId >= scene.materials().size()) return 0u;
    const auto& mat = scene.materials()[mr.materialId];
    const std::string_view n(mat.name);
    const u32 tag = (mat.gpu.gltfAuthored >> 8u) & 0xFFu;
    if (tag == 11u || tag == 23u || mat.gpu.transmission > 0.35f ||
        n.find("Glass") != std::string_view::npos || n.find("glass") != std::string_view::npos ||
        n.find("pane") != std::string_view::npos || n.find("glazing") != std::string_view::npos ||
        n.find("DarkScreen") != std::string_view::npos || n.find("LampShade") != std::string_view::npos ||
        n.find("Lights_") != std::string_view::npos) {
        return 1u;
    }
    if (n.find("tire") != std::string_view::npos || n.find("tyre") != std::string_view::npos ||
        n.find("tread") != std::string_view::npos || n.find("rubber") != std::string_view::npos) {
        return 4u;
    }
    if (n.find("Terracotta") != std::string_view::npos || n.find("Pot") != std::string_view::npos ||
        n.find("Ceramic") != std::string_view::npos || n.find("Porcelain") != std::string_view::npos ||
        n.find("ceramic") != std::string_view::npos || n.find("terracotta") != std::string_view::npos) {
        return 5u;
    }
    if (mat.gpu.metallic > 0.35f || tag == 15u ||
        n.find("Iron") != std::string_view::npos || n.find("Steel") != std::string_view::npos ||
        n.find("Galv") != std::string_view::npos || n.find("Alum") != std::string_view::npos ||
        n.find("Bronze") != std::string_view::npos || n.find("Brass") != std::string_view::npos ||
        n.find("Chassis") != std::string_view::npos || n.find("Door_F") != std::string_view::npos) {
        return 2u;
    }
    if (tag == 9u || tag == 10u || tag == 16u || tag == 17u ||
        n.find("Oak") != std::string_view::npos || n.find("Cedar") != std::string_view::npos ||
        n.find("Wood") != std::string_view::npos || n.find("DoorWood") != std::string_view::npos ||
        n.find("Shaker") != std::string_view::npos || n.find("cane") != std::string_view::npos ||
        n.find("SurfBoard") != std::string_view::npos || n.find("Shingle") != std::string_view::npos) {
        return 3u;
    }
    return 0u;
}

f32 distPointToSegmentSq(glm::vec3 p, glm::vec3 a, glm::vec3 b, f32* outT) {
    const glm::vec3 ab = b - a;
    const f32 len2 = glm::dot(ab, ab);
    const f32 t = (len2 > 1e-8f) ? std::clamp(glm::dot(p - a, ab) / len2, 0.0f, 1.0f) : 0.0f;
    if (outT) *outT = t;
    const glm::vec3 d = p - (a + ab * t);
    return glm::dot(d, d);
}

f32 distSegToSegSq(glm::vec3 p1, glm::vec3 q1, glm::vec3 p2, glm::vec3 q2, glm::vec3* outClosestOn2) {
    const glm::vec3 d1 = q1 - p1;
    const glm::vec3 d2 = q2 - p2;
    const glm::vec3 r  = p1 - p2;
    const f32 a = glm::dot(d1, d1);
    const f32 e = glm::dot(d2, d2);
    const f32 f = glm::dot(d2, r);
    f32 s = 0.0f, t = 0.0f;
    if (a <= 1e-8f && e <= 1e-8f) {
        if (outClosestOn2) *outClosestOn2 = p2;
        return glm::dot(r, r);
    }
    if (a <= 1e-8f) {
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const f32 c = glm::dot(d1, r);
        if (e <= 1e-8f) {
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const f32 b = glm::dot(d1, d2);
            const f32 denom = a * e - b * b;
            s = (denom > 1e-8f) ? std::clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) { t = 0.0f; s = std::clamp(-c / a, 0.0f, 1.0f); }
            else if (t > 1.0f) { t = 1.0f; s = std::clamp((b - c) / a, 0.0f, 1.0f); }
        }
    }
    const glm::vec3 c1 = p1 + d1 * s;
    const glm::vec3 c2 = p2 + d2 * t;
    if (outClosestOn2) *outClosestOn2 = c2;
    const glm::vec3 diff = c1 - c2;
    return glm::dot(diff, diff);
}

u8 shardCategoryFromSubstance(structure::Substance sub, u8 matKind) {
    if (matKind == 1u || sub == structure::Substance::glass) return 4u;
    switch (sub) {
    case structure::Substance::concrete:
    case structure::Substance::pavement: return 0u;
    case structure::Substance::plaster:  return 1u;
    case structure::Substance::stucco:
    case structure::Substance::masonry:
    case structure::Substance::pottery:  return 2u;
    case structure::Substance::timber:   return 3u;
    default: return (matKind == 3u) ? 3u : 0u;
    }
}

WallArchetype inferWallArchetype(structure::Substance sub, glm::vec3 normal, const std::string& meshName) {
    if (std::abs(normal.y) > 0.72f) {
        if (sub == structure::Substance::timber || meshName.find("Floor") != std::string::npos || meshName.find("Deck") != std::string::npos) {
            return WallArchetype::FloorJoistDeck;
        }
        return WallArchetype::ConcreteFootingSlab;
    }
    // Only explicit concrete/retaining/rebar vertical structures use ReinforcedConcreteWall (never stucco wood-frame houses!)
    if (sub == structure::Substance::concrete) {
        return WallArchetype::ReinforcedConcreteWall;
    }
    if (meshName.find("Drywall") != std::string::npos || meshName.find("Interior") != std::string::npos) {
        return WallArchetype::WoodFrameInterior2x4;
    }
    return WallArchetype::WoodFrameExterior2x6;
}

std::string layoutKey(std::string name, glm::vec3 at) {
    for (int i = 0; i < 3; ++i) name += "/" + std::to_string(std::llround(at[i] * 1000.));
    return name;
}

std::string paneKey(Scene& scene, Entity e) {
    if (!scene.registry().has<MeshRenderer>(e) || !scene.registry().has<Transform>(e)) return {};
    const auto& mr = scene.registry().get<MeshRenderer>(e);
    if (mr.meshId >= scene.meshes().size() || mr.materialId >= scene.materials().size()) return {};
    const auto& mesh = scene.meshes()[mr.meshId];
    const auto m = scene.registry().get<Transform>(e).matrix();
    const glm::vec3 center = m * glm::vec4((mesh.aabbMin + mesh.aabbMax) * .5f, 1);
    return layoutKey("pane/" + mesh.name + "/" + scene.materials()[mr.materialId].name, center);
}

} // namespace destr_detail

using namespace destr_detail;

f32 DestructionSystem::nextRand() {
    m_rng = m_rng * 1664525u + 1013904223u;
    return static_cast<f32>((m_rng >> 8) & 0xFFFFu) * (1.0f / 65535.0f);
}

u32 DestructionSystem::activeStaticDebrisCount() const {
    u32 n = 0u;
    for (const auto& d : m_staticDebris) if (d.active) ++n;
    return n;
}

u32 DestructionSystem::activeInternalMemberCount() const {
    u32 n = 0u;
    for (const auto& s : m_internals) if (s.inUse) ++n;
    return n;
}

u32 DestructionSystem::activeRubbleMoundCount() const {
    u32 n = 0u;
    for (const auto& r : m_rubbleMounds) if (r.active) ++n;
    return n;
}

u32 DestructionSystem::activeDuctileCageCount() const {
    u32 n = 0u;
    for (const auto& c : m_ductileCages) if (c.inUse) ++n;
    return n;
}

void DestructionSystem::ensurePools(Scene& scene) {
    if (m_ready) return;

    // 1. Build startup compacted static-BLAS FractureBank (13 opaque PBR materials + framing/rebar/MEP + Voronoi shards!)
    m_bank.build(scene);

    // 2. Initialize multi-threaded Jolt Physics v5.2.0 rigid-body debris world + pre-bake ConvexHull shard shapes!
    m_jolt = std::make_shared<JoltDestructionWorld>();
    m_jolt->initialize();
    m_jolt->registerShardShapes(scene,
                                m_bank.concreteShards[0], m_bank.drywallShards[0], m_bank.stuccoShards[0],
                                m_bank.woodSplinters[0], m_bank.glassShards[0], m_bank.rubbleMounds[0]);
    m_jolt->registerShardVariantShapes(scene, 0u, m_bank.concreteShards.data(), FractureBank::kConcreteVariants);
    m_jolt->registerShardVariantShapes(scene, 1u, m_bank.drywallShards.data(),  FractureBank::kDrywallVariants);
    m_jolt->registerShardVariantShapes(scene, 2u, m_bank.stuccoShards.data(),   FractureBank::kStuccoVariants);
    m_jolt->registerShardVariantShapes(scene, 3u, m_bank.woodSplinters.data(),  FractureBank::kWoodVariants);
    m_jolt->registerShardVariantShapes(scene, 4u, m_bank.glassShards.data(),    FractureBank::kGlassVariants);

    auto makeOpaqueMat = [&](const char* name, glm::vec3 col, f32 rough, f32 metal, SurfaceDetailTag tag = SurfaceDetailTag::None, f32 trans = 0.0f) -> u32 {
        MaterialEntry m{};
        m.name = name;
        m.gpu.baseColor = glm::vec4(col, 1.0f);
        m.gpu.roughness = rough;
        m.gpu.metallic = metal;
        m.gpu.ior = 1.52f;
        m.gpu.transmission = trans;
        m.gpu.gltfAlphaMode = 1u;
        m.gpu.gltfAlphaFactor = 1.0f;
        m.gpu.gltfAuthored = 1u | (static_cast<u32>(tag) << 8u);
        return scene.addMaterial(std::move(m));
    };

    // High-albedo PBR crater materials paired with SurfaceDetailTag::BulletCrater (tag 50u) — zero double-darkening!
    m_matHoleDark  = makeOpaqueMat("Destr_HoleStone", {0.86f, 0.83f, 0.78f}, 0.90f, 0.0f,  SurfaceDetailTag::BulletCrater);
    m_matHoleMetal = makeOpaqueMat("Destr_HoleMetal", {0.78f, 0.80f, 0.84f}, 0.34f, 0.88f, SurfaceDetailTag::BulletCrater);
    m_matHoleWood  = makeOpaqueMat("Destr_HoleWood",  {0.74f, 0.52f, 0.32f}, 0.84f, 0.0f,  SurfaceDetailTag::BulletCrater);
    const u32 craterMeshId = scene.addMesh(makeCraterDiscMesh());

    auto createPooled = [&](u32 meshId, u32 matId, bool castShadow, bool secondaryVis = true) -> Entity {
        Entity e = scene.registry().create();
        Transform tf{};
        tf.position = kParkPos;
        tf.scale = glm::vec3(0.001f);
        scene.registry().emplace<Transform>(e, tf);
        scene.registry().emplace<PrevTransform>(e, PrevTransform{tf.matrix()});
        MeshRenderer mr{meshId, matId, false, castShadow, true, secondaryVis};
        scene.registry().emplace<MeshRenderer>(e, mr);
        scene.registry().emplace<VisualEffect>(e, VisualEffect{});
        return e;
    };

    // 3. Impact decal pool (64 static BLAS crater discs)
    for (u32 i = 0; i < kDecalPool; ++i) {
        m_decals[i] = createPooled(craterMeshId, m_matHoleDark, false, false);
    }

    // 4. Legacy exact dynamic cut-debris pool (24 slots for vehicle cuts & save/restore rubble)
    for (auto& part : m_debris) {
        MeshData m;
        m.name = "Destr_SourceCut";
        m.livePrefix = 0;
        m.dynamic = true;
        m.vertices.resize(3 * mesh_break::triangleBudget);
        m.indices.resize(m.vertices.size());
        for (unsigned i = 0; i < m.indices.size(); ++i) m.indices[i] = i;
        computeBounds(m);
        part.entity = createPooled(scene.addMesh(std::move(m)), m_matHoleDark, true, false);
        scene.fragmentPool.push_back(part.entity);
    }

    // 5. Bay-scoped dynamic wall-skin cut pages (32 compact pages matched to <=3.6k-tri spatial chunks -> fast partial uploads, 0 house starvation!)
    m_structure = std::make_shared<StructuralWorld>();
    for (unsigned i = 0; i < 32u; ++i) {
        MeshData page;
        page.name = "Destr_Structure";
        page.dynamic = true;
        page.livePrefix = 0u;
        const u32 capTris = (i < 10u) ? 1024u : ((i < 24u) ? 4096u : ((i < 30u) ? 8192u : 16384u));
        page.vertices.resize(3u * capTris);
        page.indices.resize(page.vertices.size());
        std::iota(page.indices.begin(), page.indices.end(), 0u);
        m_structure->pages.push_back({scene.addMesh(std::move(page)), INVALID_ENTITY});
    }

    // 6. Dedicated Material-Bucketed Fracture Rim pool (24 x 768 tris)
    for (u32 i = 0; i < kRimPool; ++i) {
        MeshData rim{};
        rim.name = "Destr_Rim";
        rim.dynamic = true;
        rim.livePrefix = 0u;
        rim.vertices.resize(3u * kRimMaxTris);
        rim.indices.resize(rim.vertices.size());
        std::iota(rim.indices.begin(), rim.indices.end(), 0u);
        computeBounds(rim);
        const u32 rimMeshId = scene.addMesh(std::move(rim));
        m_rims[i].meshId = rimMeshId;
        m_rims[i].entity = createPooled(rimMeshId, m_bank.mats.gypsumCore, true, true);
        m_rims[i].owner = INVALID_ENTITY;
    }

    // 7. Static-BLAS Jolt Rigid Debris pool (256 pre-bound slots -> 0 B dynamic VB, 0 BLAS refits, 0 TLAS rebuilds!)
    {
        u32 idx = 0u;
        auto fillDebrisBucket = [&](u8 cat, u32 count, const u32* meshes, u32 nVariants, u32 matId) {
            for (u32 k = 0; k < count && idx < kStaticDebrisPool; ++k, ++idx) {
                m_staticDebris[idx] = StaticDebrisPiece{};
                m_staticDebris[idx].category = cat;
                m_staticDebris[idx].entity = createPooled(meshes[k % nVariants], matId, true, true);
            }
        };
        fillDebrisBucket(0u, 64u, m_bank.concreteShards.data(), FractureBank::kConcreteVariants, m_bank.mats.concreteAggregate);
        fillDebrisBucket(1u, 64u, m_bank.drywallShards.data(),  FractureBank::kDrywallVariants,  m_bank.mats.gypsumCore);
        fillDebrisBucket(2u, 48u, m_bank.stuccoShards.data(),   FractureBank::kStuccoVariants,   m_bank.mats.stuccoOuter);
        fillDebrisBucket(3u, 40u, m_bank.woodSplinters.data(),  FractureBank::kWoodVariants,     m_bank.mats.douglasFir);
        fillDebrisBucket(4u, 40u, m_bank.glassShards.data(),    FractureBank::kGlassVariants,    m_bank.mats.shatteredGlass);
    }

    // 8. Static-BLAS Structural Internals & MEP pool (256 pre-bound slots)
    {
        u32 idx = 0u;
        auto fillIntBucket = [&](InternalPoolArch arch, u32 count, u32 meshId, u32 matId) {
            for (u32 k = 0; k < count && idx < kInternalPool; ++k, ++idx) {
                m_internals[idx] = InternalPoolSlot{};
                m_internals[idx].poolArch = arch;
                m_internals[idx].entity = createPooled(meshId, matId, true, true);
            }
        };
        fillIntBucket(InternalPoolArch::Stud2x6,        36u, m_bank.stud2x6Intact,  m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::Stud2x4,        36u, m_bank.stud2x4Intact,  m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::Snap2x6,        12u, m_bank.stud2x6SnapBot, m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::Snap2x4Bot,      6u, m_bank.stud2x4SnapBot, m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::Snap2x4Top,      6u, m_bank.stud2x4SnapTop, m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::PlateHeader,    16u, m_bank.plateOrHeader,  m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::FloorJoist,      8u, m_bank.floorJoist2x10, m_bank.mats.douglasFir);
        fillIntBucket(InternalPoolArch::FiberglassBatt, 32u, m_bank.battInsulation, m_bank.mats.fiberglassBatt);
        fillIntBucket(InternalPoolArch::WireLath,       24u, m_bank.wireLathStrip,  m_bank.mats.wireLath);
        fillIntBucket(InternalPoolArch::Rebar5,         56u, m_bank.rebarRodUnit,   m_bank.mats.steelRebar);
        fillIntBucket(InternalPoolArch::RebarStirrup,    8u, m_bank.rebarStirrup,   m_bank.mats.steelRebar);
        fillIntBucket(InternalPoolArch::CopperPipe,      6u, m_bank.copperPipeSeg,  m_bank.mats.copperPipe);
        fillIntBucket(InternalPoolArch::PVCPipe,         5u, m_bank.pvcPipeSeg,     m_bank.mats.pvcPipe);
        fillIntBucket(InternalPoolArch::EMTConduit,      5u, m_bank.emtConduitSeg,  m_bank.mats.emtConduit);
    }

    // 9. Static-BLAS Consolidated Rubble Mound pool (16 slots)
    for (u32 i = 0; i < kRubbleMoundPool; ++i) {
        m_rubbleMounds[i] = RubbleMoundSlot{};
        m_rubbleMounds[i].entity = createPooled(m_bank.rubbleMounds[i % FractureBank::kRubbleVariants],
                                                m_bank.mats.concreteAggregate, true, true);
    }

    // 10. GPU Ductile Rebar/Pipe Cage pool (16 dynamic slots running deform.comp kind=6 -> ~0.42 MB VRAM total!)
    for (u32 i = 0; i < kDuctilePool; ++i) {
        MeshData rod = makeDuctileRodMesh(i);
        m_ductileCages[i] = DuctileCageSlot{};
        m_ductileCages[i].restVertices = rod.vertices;
        const u32 meshId = scene.addMesh(std::move(rod));
        m_ductileCages[i].meshId = meshId;
        m_ductileCages[i].entity = createPooled(meshId, m_bank.mats.steelRebar, true, true);
    }

    // 11. Phase 4: Pre-allocated static-BLAS progressive collapse proxy pool (24 slots -> 0 BLAS refits!)
    m_collapse.ensurePools(scene, m_bank);

    // 12. Pure-CPU building blueprints (0 B VRAM until breached!)
    m_blueprints.buildForScene(scene);

    m_ready = true;
    scene.bumpTopologyVersion();
}

void DestructionSystem::spawnStaticShardBurst(Scene& scene, glm::vec3 center, glm::vec3 spreadExt,
                                              u8 shardCategory, u32 count, glm::vec3 impactPt,
                                              glm::vec3 impulse, glm::vec3 inherited) {
    if (!m_ready || count == 0u) return;
    const u8 cat = std::min<u8>(shardCategory, 4u);

    static constexpr u32 kCatStart[5] = { 0u, 64u, 128u, 176u, 216u };
    static constexpr u32 kCatCount[5] = { 64u, 64u,  48u,  40u,  40u };
    const u32 start = kCatStart[cat];
    const u32 poolN = kCatCount[cat];

    const f32 impLen = glm::length(impulse);
    const glm::vec3 impDir = (impLen > 1e-4f) ? (impulse / impLen) : glm::vec3(0.0f, 1.0f, 0.0f);

    bool anySpawned = false;
    for (u32 s = 0; s < count; ++s) {
        u32 chosen = UINT32_MAX;
        for (u32 k = 0; k < poolN; ++k) {
            const u32 idx = start + ((m_staticDebrisCursor[cat] + k) % poolN);
            const auto& d = m_staticDebris[idx];
            if (!d.active) { chosen = idx; break; }
            if (d.resting && d.age >= 1.5f && (chosen == UINT32_MAX || d.age > m_staticDebris[chosen].age)) {
                chosen = idx;
            }
        }
        if (chosen == UINT32_MAX) {
            chosen = start + (m_staticDebrisCursor[cat] % poolN);
        }
        m_staticDebrisCursor[cat] = (chosen - start + 1u) % poolN;

        auto& p = m_staticDebris[chosen];
        if (m_jolt && p.joltHandle != UINT32_MAX) {
            m_jolt->destroyDebrisBody(p.joltHandle);
            p.joltHandle = UINT32_MAX;
        }

        const glm::vec3 jitter(
            (nextRand() * 2.0f - 1.0f) * std::max(0.04f, spreadExt.x),
            (nextRand() * 2.0f - 1.0f) * std::max(0.04f, spreadExt.y),
            (nextRand() * 2.0f - 1.0f) * std::max(0.04f, spreadExt.z)
        );
        p.pos = center + jitter;
        const glm::vec3 radial = p.pos - impactPt;
        const f32 rLen = glm::length(radial);
        glm::vec3 outDir = (rLen > 1e-4f) ? (radial / rLen) : impDir;
        if (glm::dot(outDir, impDir) < -0.15f) {
            outDir = glm::normalize(outDir - impDir * glm::dot(outDir, impDir) + impDir * 0.45f);
        }
        const f32 spd = std::clamp(impLen * (0.50f + 0.65f * nextRand()), 1.4f, 8.5f);
        p.vel = inherited + impDir * (spd * 0.68f) + outDir * (spd * 0.48f) + glm::vec3(0.0f, 0.75f + 1.35f * nextRand(), 0.0f);
        p.spin = glm::vec3((nextRand() - 0.5f) * 18.0f, (nextRand() - 0.5f) * 18.0f, (nextRand() - 0.5f) * 18.0f);
        p.orientation = glm::normalize(glm::quat(
            glm::vec3(nextRand() * 6.28f, nextRand() * 6.28f, nextRand() * 6.28f)));
        const f32 sc = (cat == 4u) ? (0.45f + 0.50f * nextRand()) : (0.28f + 0.42f * nextRand());
        p.scale = glm::vec3(sc);
        p.radius = 0.055f * sc;
        p.restitution = (cat == 4u) ? 0.35f : (cat == 3u ? 0.30f : 0.22f);
        p.friction = (cat == 0u || cat == 2u) ? 0.78f : 0.65f;
        p.age = 0.0f;
        p.sleepAge = 0.0f;
        p.maxLife = 16.0f + 6.0f * nextRand();
        p.bounces = 0u;
        p.active = true;
        p.resting = false;

        if (m_jolt && m_jolt->isReady()) {
            p.joltHandle = m_jolt->spawnDebrisBody(cat, p.pos, p.orientation, p.scale, p.vel, p.spin, chosen - start);
        }

        if (scene.registry().has<Transform>(p.entity)) {
            auto& tf = scene.registry().get<Transform>(p.entity);
            tf.position = p.pos;
            tf.rotation = p.orientation;
            tf.scale = p.scale;
            if (scene.registry().has<PrevTransform>(p.entity)) {
                scene.registry().get<PrevTransform>(p.entity).matrix = tf.matrix();
            }
        }
        if (scene.registry().has<MeshRenderer>(p.entity)) {
            auto& mr = scene.registry().get<MeshRenderer>(p.entity);
            mr.visible = true;
            mr.primaryVisible = true;
            mr.secondaryVisible = true;
            mr.castShadows = true;
        }
        anySpawned = true;
    }
    if (anySpawned) {
        scene.bumpVisualVersion();
    }
}

u32 DestructionSystem::consolidateSettledRubble(Scene& scene, bool forceEvenBelowHighWater) {
    if (!m_ready) return 0u;
    const u32 activeCnt = activeStaticDebrisCount();
    if (!forceEvenBelowHighWater && activeCnt < 64u) {
        // Check if any chunks have been sleeping > 4.0s
        bool anyOldSleeper = false;
        for (const auto& d : m_staticDebris) {
            if (d.active && d.resting && d.category <= 2u && d.sleepAge >= 4.0f) { anyOldSleeper = true; break; }
        }
        if (!anyOldSleeper) return 0u;
    }

    u32 mergedClusters = 0u;
    std::array<bool, kStaticDebrisPool> visited{};
    std::vector<u32> cluster;
    cluster.reserve(16u);

    for (u32 i = 0; i < kStaticDebrisPool; ++i) {
        if (visited[i]) continue;
        const auto& seed = m_staticDebris[i];
        if (!seed.active || !seed.resting || seed.category > 2u) continue;
        if (!forceEvenBelowHighWater && activeCnt < 64u && seed.sleepAge < 3.5f) continue;

        cluster.clear();
        cluster.push_back(i);
        for (u32 j = i + 1u; j < kStaticDebrisPool; ++j) {
            if (visited[j]) continue;
            const auto& cand = m_staticDebris[j];
            if (!cand.active || !cand.resting || cand.category > 2u) continue;
            const glm::vec2 dXZ(cand.pos.x - seed.pos.x, cand.pos.z - seed.pos.z);
            if (glm::dot(dXZ, dXZ) <= 0.80f * 0.80f && std::abs(cand.pos.y - seed.pos.y) <= 0.45f) {
                cluster.push_back(j);
            }
        }
        if (cluster.size() < 6u) continue;

        glm::vec3 centroid(0.0f);
        f32 minY = 1e9f;
        for (u32 idx : cluster) {
            visited[idx] = true;
            centroid += m_staticDebris[idx].pos;
            minY = std::min(minY, m_staticDebris[idx].pos.y - m_staticDebris[idx].radius);
        }
        centroid /= static_cast<f32>(cluster.size());
        centroid.y = minY + 0.08f;

        // Grow an existing nearby rubble mound OR allocate a new static-BLAS FB_RubbleMound slot!
        u32 moundIdx = UINT32_MAX;
        for (u32 m = 0; m < kRubbleMoundPool; ++m) {
            if (!m_rubbleMounds[m].active) continue;
            const glm::vec2 dXZ(m_rubbleMounds[m].pos.x - centroid.x, m_rubbleMounds[m].pos.z - centroid.z);
            if (glm::dot(dXZ, dXZ) <= 0.75f * 0.75f && std::abs(m_rubbleMounds[m].pos.y - centroid.y) <= 0.45f) {
                moundIdx = m;
                break;
            }
        }
        if (moundIdx == UINT32_MAX) {
            for (u32 m = 0; m < kRubbleMoundPool; ++m) {
                const u32 idx = (m_rubbleCursor + m) % kRubbleMoundPool;
                if (!m_rubbleMounds[idx].active) { moundIdx = idx; break; }
            }
            if (moundIdx == UINT32_MAX) moundIdx = m_rubbleCursor % kRubbleMoundPool;
            m_rubbleCursor = (moundIdx + 1u) % kRubbleMoundPool;
        }

        auto& mound = m_rubbleMounds[moundIdx];
        if (m_jolt && mound.joltMoundHandle != UINT32_MAX) {
            m_jolt->removeRubbleMoundCollider(mound.joltMoundHandle);
            mound.joltMoundHandle = UINT32_MAX;
        }
        if (!mound.active) {
            mound.pos = centroid;
            mound.absorbedChunks = static_cast<u32>(cluster.size());
        } else {
            mound.absorbedChunks += static_cast<u32>(cluster.size());
        }
        const f32 growth = std::clamp(0.75f + 0.06f * static_cast<f32>(mound.absorbedChunks), 0.85f, 1.85f);
        mound.scale = glm::vec3(growth, std::clamp(0.70f + 0.05f * static_cast<f32>(mound.absorbedChunks), 0.75f, 1.55f), growth);
        mound.active = true;

        const glm::quat rot = glm::angleAxis(nextRand() * 6.2831853f, glm::vec3(0.0f, 1.0f, 0.0f));
        auto& mTf = scene.registry().get<Transform>(mound.entity);
        mTf.position = mound.pos;
        mTf.rotation = rot;
        mTf.scale = mound.scale;
        if (scene.registry().has<PrevTransform>(mound.entity)) {
            scene.registry().get<PrevTransform>(mound.entity).matrix = mTf.matrix();
        }
        auto& mMr = scene.registry().get<MeshRenderer>(mound.entity);
        mMr.visible = true;
        mMr.primaryVisible = true;
        mMr.secondaryVisible = true;
        mMr.castShadows = true;
        if (m_jolt && m_jolt->isReady()) {
            mound.joltMoundHandle = m_jolt->addRubbleMoundCollider(mound.pos, rot, mound.scale);
        }

        // Recycle merged individual shards cleanly
        for (u32 idx : cluster) {
            auto& d = m_staticDebris[idx];
            if (m_jolt && d.joltHandle != UINT32_MAX) {
                m_jolt->destroyDebrisBody(d.joltHandle);
                d.joltHandle = UINT32_MAX;
            }
            d.active = false;
            d.resting = false;
            auto& dTf = scene.registry().get<Transform>(d.entity);
            dTf.position = kParkPos;
            dTf.scale = glm::vec3(0.001f);
            scene.registry().get<MeshRenderer>(d.entity).visible = false;
        }
        ++mergedClusters;
    }

    if (mergedClusters > 0u) {
        scene.bumpVisualVersion();
    }
    return mergedClusters;
}

bool DestructionSystem::furniture(Scene& scene, const PhysicsWorld& physics, glm::vec3 feet, glm::vec3 look, bool push, float /*dt*/) {
    if (!m_structure) return false;
    auto& reg = scene.registry();
    StructuralWorld::Seat* target = nullptr;
    float best = 1.72f;
    auto eye = feet + glm::vec3(0, 1.12f, 0);
    for (auto& seat : m_structure->seats) {
        auto& mr = reg.get<MeshRenderer>(seat.entity);
        if (!mr.visible || m_structure->sites.contains(seat.entity)) continue;
        auto& mesh = scene.meshes()[mr.meshId];
        auto& tf = reg.get<Transform>(seat.entity);
        auto d = (mesh.aabbMin + mesh.aabbMax) * .5f + tf.position - eye;
        float len = glm::length(d);
        if (len < .01f || len > best || glm::dot(d, look) < .46f * len) continue;
        auto hit = physics.raycast(scene, eye, d / len, len, true, &seat.entity, 1);
        if (hit.hit) continue;
        best = len; target = &seat;
    }
    if (target && push) {
        look.y = 0;
        target->velocity = look * (1.8f / std::max(.2f, glm::length(look)));
    }
    return target != nullptr;
}

bool DestructionSystem::saveLayout(Scene& scene) const {
    street_save::Layout entries;
    for (const auto& d : scene.interactiveDoors()) {
        const auto key = layoutKey("door/" + d.label, d.pivotWorld);
        if (!entries.emplace(key, street_save::State{d.target01 > .5f, d.maxOpenAngleRad < 0, d.glassBroken}).second)
            return false;
    }
    for (const auto& pane : m_broken) if (pane.door < 0) {
        const auto key = paneKey(scene, pane.entity);
        if (key.empty() || !entries.emplace(key, street_save::State{false, false, true}).second) return false;
    }
    if (m_structure) for (auto& seat : m_structure->seats) {
        auto p = scene.registry().get<Transform>(seat.entity).position - seat.home;
        std::ostringstream row;
        row.imbue(std::locale::classic());
        row << "move/" << std::setprecision(9) << p.x << " " << p.z << " " << std::quoted(seat.key);
        entries.emplace(row.str(), street_save::State{});
    }
    if (m_structure) for (auto& [e, s] : m_structure->sites) {
        unsigned i = 0;
        for (auto& c : s.history) {
            std::ostringstream os;
            os.imbue(std::locale::classic());
            os << "cut/" << std::setw(6) << std::setfill('0') << i++ << " " << std::setprecision(9)
               << c.point.x << " " << c.point.y << " " << c.point.z << " " << c.normal.x << " " << c.normal.y << " " << c.normal.z
               << " " << c.radius << " " << c.depth << " " << int(c.material) << " " << std::quoted(s.key);
            if (os.str().size() > 1024 || !entries.emplace(os.str(), street_save::State{}).second) return false;
        }
    }
    std::vector<const FlyingPiece*> rubble;
    for (auto& p : m_debris) if (p.active && p.resting) rubble.push_back(&p);
    std::stable_sort(rubble.begin(), rubble.end(), [](auto a, auto b) { return a->mass > b->mass; });
    int group = 0;
    for (auto p : rubble) {
        auto mr = scene.registry().get<MeshRenderer>(p->entity);
        if (entries.size() + 1 + (p->count + 5) / 6 > 4096 || mr.materialId >= scene.materials().size()) continue;
        auto& m = scene.meshes()[mr.meshId];
        std::string prefix = "rubble/" + std::to_string(group++) + "/";
        std::ostringstream desc;
        desc.imbue(std::locale::classic());
        desc << prefix << "pose " << std::setprecision(9) << p->count << " " << p->pos.x << " " << p->pos.y << " " << p->pos.z << " "
             << p->orientation.w << " " << p->orientation.x << " " << p->orientation.y << " " << p->orientation.z << " "
             << p->restHeight << " " << p->mass << " " << p->restitution << " " << p->tangentRetention << " " << std::quoted(scene.materials()[mr.materialId].name);
        if (desc.str().size() > 1024) continue;
        entries.emplace(desc.str(), street_save::State{});
        for (unsigned i = 0; i < p->count; i += 6) {
            std::string row = prefix + std::to_string(i) + " ";
            auto bytes = reinterpret_cast<const unsigned char*>(m.vertices.data() + i);
            for (size_t j = 0; j < sizeof(VertexGPU) * std::min(6u, p->count - i); ++j) {
                constexpr char digits[] = "0123456789abcdef";
                row += digits[bytes[j] >> 4]; row += digits[bytes[j] & 15];
            }
            entries.emplace(row, street_save::State{});
        }
    }
    std::vector<CollapseSaveRecord> collapseRecs;
    m_collapse.exportSaveRecords(collapseRecs);
    for (const auto& rec : collapseRecs) {
        std::ostringstream os;
        os.imbue(std::locale::classic());
        os << "collapse/" << rec.buildingIdx << "/" << rec.bayIdx << " "
           << std::setprecision(5) << rec.damage01 << " " << (rec.collapsed ? 1 : 0);
        if (entries.size() < 4096) entries.emplace(os.str(), street_save::State{});
    }
    return street_save::write(street_save::path(), entries);
}

void DestructionSystem::beginLayout(Scene& scene) {
    m_blueprints.buildForScene(scene);

    if (m_structure) {
        auto& seats = m_structure->seats;
        seats.clear();
        m_structure->graph(scene);
        m_structure->vehicleCuts.clear();
        m_structure->faceOrder.clear();
        m_structure->cutBytes = 0;
        auto& reg = scene.registry();
        std::vector<u32> parts;
        for (auto e : reg.view<MeshRenderer>()) {
            auto id = reg.get<MeshRenderer>(e).meshId;
            if (id < scene.meshes().size() && reg.has<RigidBody>(e)) parts.push_back(id);
            if (id < scene.meshes().size() && scene.meshes()[id].name.starts_with("IV2_Move_Chair"))
                seats.push_back({e, reg.get<Transform>(e).position, {}, paneKey(scene, e)});
        }
        std::sort(parts.begin(), parts.end());
        parts.erase(std::unique(parts.begin(), parts.end()), parts.end());
        for (int pass = 0; pass < 3; ++pass)
            for (auto id : parts) m_structure->prepareGlazing(id, scene.meshes()[id], pass);
        size_t covered = 0;
        for (auto& pair : m_structure->vehicleCuts) covered += !pair.second.empty();
        AETHER_INFO("Destruction", "Prepared %zu/%zu rigid glass/light meshes (%zu bytes), %zu structural bays (%zu buildings), Jolt v5.2.0 ready=%d",
            covered, m_structure->vehicleCuts.size(), m_structure->cutBytes,
            m_blueprints.totalBayCount(), m_blueprints.buildings().size(), (m_jolt && m_jolt->isReady()) ? 1 : 0);
    }
    m_editorDoors.clear();
    for (const auto& d : scene.interactiveDoors())
        m_editorDoors.push_back({d.open01, d.target01, d.maxOpenAngleRad});
    const auto file = street_save::path();
    if (file.empty()) return;
    std::error_code error;
    if (std::filesystem::file_size(file, error) > 8 * 1024 * 1024 || error) return;
    std::ifstream input(file);
    street_save::Layout entries;
    if (!input || !street_save::read(input, entries)) return;
    auto hide = [&](Entity e, int door) {
        if (!scene.registry().has<MeshRenderer>(e)) return;
        auto& mr = scene.registry().get<MeshRenderer>(e);
        if (!mr.visible) return;
        m_broken.push_back({e, door, bool(mr.visible), bool(mr.primaryVisible),
                            bool(mr.secondaryVisible), bool(mr.castShadows)});
        mr.visible = mr.primaryVisible = mr.secondaryVisible = mr.castShadows = false;
        if (door >= 0) scene.interactiveDoors()[door].glassBroken = true;
    };
    for (size_t i = 0; i < scene.interactiveDoors().size(); ++i) {
        auto& door = scene.interactiveDoors()[i];
        auto it = entries.find(layoutKey("door/" + door.label, door.pivotWorld));
        if (it == entries.end()) continue;
        const auto& value = it->second;
        if (door.open01 < .001f) door.maxOpenAngleRad = std::abs(door.maxOpenAngleRad) * (value.reverse ? -1.f : 1.f);
        door.target01 = value.open ? 1.f : 0.f;
        if (value.broken && door.glassSubEntryIdx < door.prop.entries.size())
            hide(door.prop.entries[door.glassSubEntryIdx].entity, int(i));
    }
    if (m_structure) for (auto& seat : m_structure->seats) {
        for (auto it = entries.lower_bound("move/"); it != entries.end() && it->first.starts_with("move/"); ++it) {
            std::istringstream row(it->first.substr(5));
            row.imbue(std::locale::classic());
            std::string key;
            float x, z;
            if (row >> x >> z >> std::quoted(key) && key == seat.key && std::hypot(x, z) < 12) {
                auto& tf = scene.registry().get<Transform>(seat.entity);
                tf.position = seat.home + glm::vec3(x, 0, z);
                scene.registry().get<PrevTransform>(seat.entity).matrix = tf.matrix();
            }
        }
    }
    auto cuts = entries.lower_bound("cut/");
    if (m_structure && cuts != entries.end() && cuts->first.starts_with("cut/")) {
        std::map<std::string, Entity> keys;
        for (auto e : scene.registry().view<MeshRenderer>()) {
            auto key = paneKey(scene, e);
            if (!keys.emplace(key, e).second) keys[key] = INVALID_ENTITY;
        }
        for (; cuts != entries.end() && cuts->first.starts_with("cut/"); ++cuts) {
            std::istringstream is(cuts->first.substr(4));
            is.imbue(std::locale::classic());
            unsigned i, type;
            structure::Cut c;
            std::string key;
            if (!(is >> i >> c.point.x >> c.point.y >> c.point.z >> c.normal.x >> c.normal.y >> c.normal.z >> c.radius >> c.depth >> type >> std::quoted(key))
                || type > 9 || !(c.radius > .001f && c.radius <= 2 && c.depth > .001f && c.depth <= 2 && glm::length(c.point) < 10000 &&
                    std::abs(glm::length(c.normal) - 1.f) < .001f) || !keys.contains(key)) continue;
            auto e = keys.at(key);
            if (!damageSurface(scene, e, c.point, c.normal, {})) continue;
            c.material = structure::Substance(type);
            auto& ev = m_structure->queue.back();
            ev.cut = c;
            ev.impulse = {};
            ev.replay = true;
            if (m_structure->queue.size() == 64) finishDamage(scene);
        }
        finishDamage(scene);
    }
    auto first = entries.lower_bound("pane/");
    if (first != entries.end() && first->first.starts_with("pane/")) {
        std::map<std::string, Entity> matched;
        for (Entity e : scene.registry().view<MeshRenderer>()) {
            if (scene.isInteractiveDoorEntity(e) || scene.registry().has<VisualEffect>(e)) continue;
            const auto key = paneKey(scene, e);
            auto saved = entries.find(key);
            if (saved == entries.end() || !saved->second.broken) continue;
            if (!matched.emplace(key, e).second) matched[key] = INVALID_ENTITY;
        }
        for (const auto& [key, e] : matched) if (e != INVALID_ENTITY) hide(e, -1);
    }
    for (unsigned group = 0; group < kDebrisPool; ++group) {
        auto prefix = "rubble/" + std::to_string(group) + "/";
        auto label = prefix + "pose ";
        auto saved = entries.lower_bound(label);
        if (saved == entries.end() || !saved->first.starts_with(label)) continue;
        std::istringstream desc(saved->first.substr(label.size()));
        desc.imbue(std::locale::classic());
        FlyingPiece p{};
        std::string material;
        if (!(desc >> p.count >> p.pos.x >> p.pos.y >> p.pos.z >> p.orientation.w >> p.orientation.x >> p.orientation.y >> p.orientation.z
              >> p.restHeight >> p.mass >> p.restitution >> p.tangentRetention >> std::quoted(material)) ||
            !(p.count && p.count % 3 == 0 && p.count <= mesh_break::triangleBudget * 3 && glm::length(p.pos) < 10000 &&
              std::abs(glm::length(p.orientation) - 1) < .001f && p.restHeight >= 0 && p.restHeight < 100 &&
              p.mass >= .008f && p.mass <= 200 && p.restitution >= 0 && p.restitution < 1 && p.tangentRetention >= 0 && p.tangentRetention <= 1)) continue;
        auto mat = std::find_if(scene.materials().begin(), scene.materials().end(), [&](auto& m) { return m.name == material; });
        if (mat == scene.materials().end()) continue;
        mesh_break::Soup f(p.count);
        bool valid = true;
        for (unsigned i = 0; i < p.count && valid; i += 6) {
            auto id = prefix + std::to_string(i) + " ";
            auto it = entries.lower_bound(id);
            auto size = sizeof(VertexGPU) * std::min(6u, p.count - i);
            if (it == entries.end() || !it->first.starts_with(id) || it->first.size() != id.size() + size * 2) { valid = false; break; }
            auto bytes = reinterpret_cast<unsigned char*>(f.data() + i);
            for (size_t j = 0; j < size * 2; ++j) {
                char c = it->first[id.size() + j];
                int digit = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
                if (digit < 0) { valid = false; break; }
                if (j % 2) bytes[j / 2] |= digit; else bytes[j / 2] = digit << 4;
            }
        }
        for (auto& x : f) valid &= glm::length(x.position) < 100 && glm::length(x.normal) < 10 && glm::length(x.color) < 100 &&
            glm::length(x.tangent) < 100 && std::abs(x.u) < 1e6f && std::abs(x.v) < 1e6f;
        if (!valid) continue;
        p.support.reserve(f.size());
        for (const auto& vertex : f) p.support.push_back(vertex.position);
        p.indexSupport();
        p.entity = m_debris[group].entity;
        auto& mr = scene.registry().get<MeshRenderer>(p.entity);
        mr.materialId = u32(mat - scene.materials().begin());
        mr.visible = true;
        mr.secondaryVisible = true;
        auto& mesh = scene.meshes()[mr.meshId];
        mesh.livePrefix = p.count;
        std::copy(f.begin(), f.end(), mesh.vertices.begin());
        std::fill(mesh.vertices.begin() + f.size(), mesh.vertices.end(), VertexGPU{});
        computeBounds(mesh); mesh.gpuDirty = mesh.resetPrevVb = true;
        auto extent = glm::max(mesh.aabbMax - mesh.aabbMin, glm::vec3(.004f));
        auto sq = extent * extent;
        p.invInertia = 12.f / glm::vec3(sq.y + sq.z, sq.x + sq.z, sq.x + sq.y);
        p.radius = .5f * glm::length(extent); p.half = .5f * extent;
        p.active = p.resting = true; p.supportCheck = .25f; p.maxLife = 12;
        mesh.cutTriangles = p.radius > .13f && p.mass > .4f ? p.count / 3 : 0;
        ++mesh.cutRevision;
        auto& tf = scene.registry().get<Transform>(p.entity);
        tf = Transform{}; tf.position = p.pos; tf.rotation = p.orientation;
        scene.registry().get<PrevTransform>(p.entity).matrix = tf.matrix();
        m_debris[group] = std::move(p);
        const u32 restoredMatId = scene.registry().get<MeshRenderer>(m_debris[group].entity).materialId;
        if (restoredMatId < scene.materials().size() && scene.materials()[restoredMatId].features != MaterialFeatureFlags::None) {
            ++scene.activeMaterialRevision;
        }
    }
    for (auto it = entries.lower_bound("collapse/"); it != entries.end() && it->first.starts_with("collapse/"); ++it) {
        std::string tail = it->first.substr(9);
        const std::size_t slash = tail.find('/');
        if (slash == std::string::npos) continue;
        tail[slash] = ' ';
        std::istringstream is(tail);
        is.imbue(std::locale::classic());
        CollapseSaveRecord rec{};
        int colInt = 0;
        if ((is >> rec.buildingIdx >> rec.bayIdx >> rec.damage01 >> colInt) && rec.damage01 >= 0.0f && rec.damage01 <= 1.0f) {
            rec.collapsed = (colInt != 0);
            m_collapse.applySavedRecord(scene, m_blueprints, rec);
        }
    }
    scene.bumpTransformVersion();
    scene.bumpVisualVersion();
}

void DestructionSystem::reset(Scene& scene) {
    if (!m_ready) return;
    m_collapse.reset(scene, m_jolt.get());
    if (m_jolt) m_jolt->reset();
    if (m_structure) {
        auto& w = *m_structure;
        w.job = {};
        w.queue.clear();
        w.lost.clear();
        w.links.clear();
        for (auto& seat : w.seats) if (scene.registry().has<Transform>(seat.entity)) {
            auto& tf = scene.registry().get<Transform>(seat.entity);
            tf.position = seat.home;
            scene.registry().get<PrevTransform>(seat.entity).matrix = tf.matrix();
            scene.markStaticColliderDirty(seat.entity);
        }
        w.seats.clear();
        for (auto& [e, s] : w.sites) if (scene.registry().has<MeshRenderer>(e)) {
            auto& mr = scene.registry().get<MeshRenderer>(e);
            mr.meshId = s.original;
            if (s.gone) mr.visible = true;
            scene.markStaticColliderDirty(e);
        }
        for (auto& page : w.pages) page.owner = INVALID_ENTITY;
        w.sites.clear();
    }
    auto parkHidden = [&](Entity e) {
        if (e == INVALID_ENTITY) return;
        if (scene.registry().has<Transform>(e)) {
            auto& tf = scene.registry().get<Transform>(e);
            tf.position = kParkPos;
            tf.rotation = glm::quat(1, 0, 0, 0);
            tf.scale = glm::vec3(0.001f);
            if (scene.registry().has<PrevTransform>(e)) {
                scene.registry().get<PrevTransform>(e).matrix = tf.matrix();
            }
        }
        if (scene.registry().has<MeshRenderer>(e)) {
            scene.registry().get<MeshRenderer>(e).visible = false;
        }
    };

    for (const auto& pane : m_broken) {
        if (!scene.registry().has<MeshRenderer>(pane.entity)) continue;
        auto& mr = scene.registry().get<MeshRenderer>(pane.entity);
        mr.visible = pane.visible;
        mr.primaryVisible = pane.primary;
        mr.secondaryVisible = pane.secondary;
        mr.castShadows = pane.shadows;
        scene.markStaticColliderDirty(pane.entity);
        if (pane.door >= 0 && size_t(pane.door) < scene.interactiveDoors().size()) {
            auto& leaf = scene.interactiveDoors()[pane.door];
            if (leaf.glassSubEntryIdx < leaf.prop.entries.size() &&
                leaf.prop.entries[leaf.glassSubEntryIdx].entity == pane.entity)
                leaf.glassBroken = false;
        }
    }
    m_broken.clear();

    auto& doors = scene.interactiveDoors();
    if (!m_editorDoors.empty() && doors.size() == m_editorDoors.size()) {
        for (size_t i = 0; i < doors.size(); ++i) {
            doors[i].maxOpenAngleRad = m_editorDoors[i].angle;
            doors[i].target01 = m_editorDoors[i].open;
        }
        scene.updateInteractiveDoors(0, true);
        for (size_t i = 0; i < doors.size(); ++i) doors[i].target01 = m_editorDoors[i].target;
    }
    m_editorDoors.clear();

    m_decalCursor = m_debrisCursor = m_rubbleCursor = 0u;
    m_rubbleMergeTimer = 0.0f;
    m_staticDebrisCursor.fill(0u);
    if (m_structure) m_structure->propDamage.clear();
    for (Entity e : m_decals) parkHidden(e);
    m_parents.fill(Attachment{});

    for (auto& d : m_debris) {
        if (scene.registry().has<MeshRenderer>(d.entity)) {
            auto& render = scene.registry().get<MeshRenderer>(d.entity);
            scene.meshes()[render.meshId].cutTriangles = 0;
            render.materialId = m_matHoleDark;
            render.secondaryVisible = false;
        }
        d.active = false;
        parkHidden(d.entity);
    }

    for (auto& rim : m_rims) {
        rim.owner = INVALID_ENTITY;
        if (rim.meshId < scene.meshes().size()) scene.meshes()[rim.meshId].livePrefix = 0u;
        parkHidden(rim.entity);
    }

    for (auto& sd : m_staticDebris) {
        sd.active = false;
        sd.resting = false;
        sd.joltHandle = UINT32_MAX;
        parkHidden(sd.entity);
    }

    for (auto& rm : m_rubbleMounds) {
        rm.active = false;
        rm.absorbedChunks = 0u;
        rm.joltMoundHandle = UINT32_MAX;
        parkHidden(rm.entity);
    }

    for (auto& dc : m_ductileCages) {
        const bool wasUsed = dc.inUse;
        dc.inUse = false;
        dc.dirtyPending = false;
        dc.linkedInternalSlot = UINT32_MAX;
        dc.frame = RodCageFrameGPU{};
        if (wasUsed && dc.meshId < scene.meshes().size()) {
            auto& m = scene.meshes()[dc.meshId];
            m.vertices = dc.restVertices;
            computeBounds(m);
            m.deform.frame.resize(sizeof(RodCageFrameGPU));
            std::memcpy(m.deform.frame.data(), &dc.frame, sizeof(RodCageFrameGPU));
            m.deform.pending = true;
            m.resetPrevVb = true;
            m.gpuDirty = true;
        }
        parkHidden(dc.entity);
    }

    for (auto& slot : m_internals) {
        const bool wasUsed = slot.inUse;
        slot.inUse = false;
        slot.broken = false;
        slot.leakTimer = 0.0f;
        slot.ownerBuildingIdx = UINT32_MAX;
        slot.ownerBayIdx = UINT32_MAX;
        slot.ownerMemberIdx = UINT32_MAX;
        slot.ductileCageSlot = UINT32_MAX;
        parkHidden(slot.entity);
        if (wasUsed) scene.markStaticColliderDirty(slot.entity);
    }

    for (auto& bld : m_blueprints.buildings()) {
        for (auto& bay : bld.bays) {
            bay.promoted = false;
            for (auto& mem : bay.members) {
                mem.revealed = false;
                mem.broken = false;
                mem.hp = mem.maxHp;
                mem.poolEntity = INVALID_ENTITY;
            }
        }
    }

    ++scene.fragmentRevision;
    scene.bumpVisualVersion();
}

bool DestructionSystem::isPoolEntity(Entity e) const {
    if (!m_ready || e == INVALID_ENTITY) return false;
    for (Entity d : m_decals) if (d == e) return true;
    for (const auto& d : m_debris) if (d.entity == e) return true;
    for (const auto& r : m_rims) if (r.entity == e) return true;
    for (const auto& sd : m_staticDebris) if (sd.entity == e) return true;
    for (const auto& st : m_internals) if (st.entity == e) return true;
    for (const auto& rm : m_rubbleMounds) if (rm.entity == e) return true;
    for (const auto& dc : m_ductileCages) if (dc.entity == e) return true;
    if (m_collapse.isProxyEntity(e)) return true;
    return false;
}

void DestructionSystem::step(Scene& scene, const PhysicsWorld& physics, f32 dt, WeaponAudioEngine* audio, bool syncWaitDsm) {
    if (!m_ready || dt <= 0) return;
    const f32 safeDt = std::min(dt, .1f);

    if (m_structure) {
        m_structure->streamCountdown -= safeDt;
        advanceDamage(scene, &physics, false);
        auto& reg = scene.registry();
        for (auto& seat : m_structure->seats) {
            auto e = seat.entity;
            auto& mr = reg.get<MeshRenderer>(e);
            if (!mr.visible || m_structure->sites.contains(e)) continue;
            auto& tf = reg.get<Transform>(e);
            reg.get<PrevTransform>(e).matrix = tf.matrix();
            float speed = glm::length(seat.velocity);
            if (speed < .015f) continue;
            auto dir = seat.velocity / speed;
            float travel = speed * (1 - std::exp(-3.2f * safeDt)) / 3.2f;
            auto& m = scene.meshes()[mr.meshId];
            auto a = m.aabbMin + tf.position, b = m.aabbMax + tf.position;
            for (float x : {a.x, (a.x + b.x) * .5f, b.x}) for (float z : {a.z, (a.z + b.z) * .5f, b.z}) {
                if (travel <= 0.f) break;
                for (float y : {a.y + .06f, a.y + .46f, b.y - .02f}) {
                    auto h = physics.raycast(scene, {x, y, z}, dir, travel + .014f, true, &e, 1);
                    if (h.hit) travel = std::min(travel, std::max(0.f, h.distance - .014f));
                }
                if (travel <= 0.f) break;
                auto floor = physics.raycast(scene, glm::vec3(x, a.y + .045f, z) + dir * travel, {0, -1, 0}, .11f, true, &e, 1);
                if (!floor.hit || floor.normal.y < .75f) travel = 0;
            }
            if (travel <= 0 || glm::length(tf.position + dir * travel - seat.home) > 11.8f) { seat.velocity = {}; continue; }
            tf.position += dir * travel;
            seat.velocity *= std::exp(-3.2f * safeDt);
            scene.markStaticColliderDirty(e);
        }
    }

    if (m_structure) {
        auto& w = *m_structure;
        auto& registry = scene.registry();
        std::set<Entity> checked;
        for (int budget = 24; budget && !w.lost.empty(); --budget) {
            auto [base, at] = w.lost.front();
            w.lost.pop_front();
            auto h = physics.raycast(scene, at - glm::vec3(0, .025f, 0), {0, 1, 0}, .08f, true, &base, 1, false, false, false);
            auto e = h.entity;
            if (!h.hit || e == INVALID_ENTITY || !registry.has<Transform>(e) || !registry.has<MeshRenderer>(e)
                || registry.has<RigidBody>(e) || registry.has<SkinnedMesh>(e) || registry.has<VisualEffect>(e)
                || scene.isInteractiveDoorEntity(e) || w.sites.contains(e) || !checked.insert(e).second) continue;
            auto& mr = registry.get<MeshRenderer>(e);
            if (!mr.visible || mr.meshId >= scene.meshes().size() || mr.materialId >= scene.materials().size()) continue;
            auto& m = scene.meshes()[mr.meshId];
            if (m.dynamic || m.indices.size() > 3 * 4096 || m.indices.empty()) continue;
            auto faces = mesh_break::worldSoup(m, registry.get<Transform>(e).matrix());
            if (faces.empty()) continue;
            mesh_break::Bounds box(faces);
            if (std::abs(box.lo.y - at.y) > .06f || glm::length(box.hi - box.lo) > 18.f) continue;
            std::map<std::pair<int, int>, glm::vec3> feet;
            for (auto& x : faces) {
                auto p = x.position;
                if (p.y < box.lo.y + .04f) feet[{int(std::floor(p.x * 8)), int(std::floor(p.z * 8))}] = p;
            }
            if (feet.empty()) continue;
            bool supported = false;
            auto probe = [&](glm::vec3 p) {
                return physics.raycast(scene, p + glm::vec3(0, .035f, 0), {0, -1, 0}, .12f, true, &e, 1, false, false, false).hit;
            };
            for (auto& [key, p] : feet) if (probe(p)) { supported = true; break; }
            if (supported || probe({box.center().x, box.lo.y, box.center().z})) continue;
            u32 mat = 0;
            auto kind = classifySurfaceMaterial(scene, e, mat);
            auto layer = structure::properties(structure::classify(m.name + " " + scene.materials()[mat].name, kind));

            m_broken.push_back({e, -1, mr.visible, mr.primaryVisible, mr.secondaryVisible, mr.castShadows});
            mr.visible = mr.primaryVisible = mr.secondaryVisible = mr.castShadows = false;
            std::vector<mesh_break::Soup> fallen;
            const auto slots = std::count_if(m_debris.begin(), m_debris.end(), [](const auto& p) {
                return !p.active || (p.resting && p.age >= 2.f);
            });
            w.sever(e);
            w.lostSupport(e, faces);
            if (faces.size() <= 3 * mesh_break::triangleBudget && slots >= 1) {
                fallen.push_back(std::move(faces));
                emitPieces(scene, fallen, mat, box.center(), {0, -.16f, 0}, {}, layer.density, layer.rebound, layer.friction);
            } else {
                // Phase 4: ZERO floating severed walls! Unsupported members > 640 tris fall as Jolt static-BLAS shards + dust!
                const u8 shardCat = shardCategoryFromSubstance(structure::classify(m.name + " " + scene.materials()[mat].name, kind), kind);
                const glm::vec3 ext = glm::clamp(0.45f * (box.hi - box.lo), glm::vec3(0.12f), glm::vec3(1.2f));
                spawnStaticShardBurst(scene, box.center(), ext, shardCat, 8u, box.center(), glm::vec3(0.0f, -1.8f, 0.0f));
                scene.tireTraces.emitPlasterDustBurst(box.center(), glm::vec3(0.0f, 1.0f, 0.0f), 0.75f);
                if (audio) audio->playTimberGroan(0.80f, glm::distance(box.center(), m_focus));
            }
            scene.markStaticColliderDirty(e);
        }
    }

    // Flush capped GPU ductile rebar/pipe BLAS refits (<= 4 per frame!)
    flushDuctileRefits(scene, kMaxDuctileRefitsPerFrame);

    bool anyMoved = false;

    // Sustained pressurized water mist jets from severed wet-wall pipes
    for (auto& slot : m_internals) {
        if (!slot.inUse || slot.leakTimer <= 0.0f) continue;
        slot.leakTimer = std::max(0.0f, slot.leakTimer - safeDt);
        slot.leakCooldown -= safeDt;
        if (slot.leakCooldown <= 0.0f) {
            slot.leakCooldown = 0.24f;
            scene.tireTraces.emitWaterMistJet(slot.leakPos, slot.leakNormal, 0.52f);
            scene.addWaterImpulse({slot.leakPos.x, slot.leakPos.z}, 0.50f, 0.22f);
            if (audio) audio->playPipeHiss(0.45f, glm::distance(slot.leakPos, m_focus));
        }
    }

    for (size_t i = 0; i < m_parents.size(); ++i) {
        const auto& a = m_parents[i];
        if (a.door < 0 || size_t(a.door) >= scene.interactiveDoors().size()) continue;
        const auto& root = scene.interactiveDoors()[a.door].currentRoot;
        auto& tf = scene.registry().get<Transform>(m_decals[i]);
        const auto old = tf.matrix();
        scene.registry().get<PrevTransform>(m_decals[i]).matrix = old;
        tf.position = glm::vec3(root * glm::vec4(a.point, 1));
        tf.rotation = glm::normalize(glm::quat_cast(root) * a.orientation);
        anyMoved |= old != tf.matrix();
    }

    // Step Jolt Physics v5.2.0 Rigid Debris & Structural Collapse Assembly World (25m static bubble + 6-DOF hinges!)
    if (m_jolt && m_jolt->isReady()) {
        if (m_jolt->activeDebrisBodyCount() > 0u || m_jolt->activeAssemblyBodyCount() > 0u) {
            m_jolt->syncStaticBubble(scene, m_focus, 25.0f);
            m_jolt->syncVehicles(physics.dynamicVehicleOBBs(), safeDt);
            m_jolt->step(safeDt, m_joltContactsScratch);
            if (audio && !m_joltContactsScratch.empty()) {
                for (const auto& c : m_joltContactsScratch) {
                    audio->playDebrisBounce(c.category, c.impactSpeed, glm::distance(c.pos, m_focus));
                }
            }
        }
        // Phase 4: Step async CSR Sparse DSM macro structural solver, staggered groan/snap/collapse queue & 6-DOF proxies!
        {
            CollapseCallbacks cb{};
            cb.spawnShards = [this](Scene& sc, glm::vec3 ctr, glm::vec3 ext, u8 cat, u32 cnt, glm::vec3 pt, glm::vec3 imp) {
                spawnStaticShardBurst(sc, ctr, ext, cat, cnt, pt, imp);
            };
            cb.bendRebar = [this](Scene& sc, glm::vec3 wp, glm::vec3 dir, f32 en, WeaponAudioEngine* au) {
                bendExposedRebarAt(sc, wp, dir, en, au);
            };
            cb.isPoolEntity = [this](Entity e) { return isPoolEntity(e); };
            m_collapse.step(scene, m_blueprints, m_jolt.get(), m_bank, audio, cb, m_focus, safeDt, syncWaitDsm);
        }
        auto& reg = scene.registry();
        JoltDebrisState st{};
        for (auto& sd : m_staticDebris) {
            if (!sd.active) continue;
            auto& tf = reg.get<Transform>(sd.entity);
            reg.get<PrevTransform>(sd.entity).matrix = tf.matrix();
            sd.age += safeDt;
            if (sd.age > sd.maxLife) {
                if (sd.joltHandle != UINT32_MAX) {
                    m_jolt->destroyDebrisBody(sd.joltHandle);
                    sd.joltHandle = UINT32_MAX;
                }
                sd.active = false;
                sd.resting = false;
                tf.position = kParkPos;
                tf.scale = glm::vec3(0.001f);
                reg.get<MeshRenderer>(sd.entity).visible = false;
                anyMoved = true;
                continue;
            }
            if (sd.joltHandle != UINT32_MAX && m_jolt->readDebrisState(sd.joltHandle, st) && st.valid) {
                if (st.pos.y < -35.0f) {
                    m_jolt->destroyDebrisBody(sd.joltHandle);
                    sd.joltHandle = UINT32_MAX;
                    sd.active = false;
                    sd.resting = false;
                    tf.position = kParkPos;
                    reg.get<MeshRenderer>(sd.entity).visible = false;
                    anyMoved = true;
                    continue;
                }
                const bool moved = (sd.pos != st.pos || sd.orientation != st.rot);
                sd.pos = st.pos;
                sd.orientation = st.rot;
                sd.vel = st.linVel;
                sd.resting = st.sleeping;
                if (sd.resting) sd.sleepAge += safeDt;
                else sd.sleepAge = 0.0f;
                if (moved) {
                    tf.position = sd.pos;
                    tf.rotation = sd.orientation;
                    anyMoved = true;
                }
            }
        }

        // Keep settled real angular fracture shards intact on the floor (no automatic FB_RubbleMound potato-blob morphing!)
        // consolidateSettledRubble() remains explicitly callable by tests/tools if requested.
    }

    // Step Legacy Dynamic Cut Debris (vehicle cuts & save/restore rubble)
    for (auto& p : m_debris) {
        if (!p.active) continue;
        auto& reg = scene.registry();
        const auto& vertices = p.support;
        auto& tf = reg.get<Transform>(p.entity);
        reg.get<PrevTransform>(p.entity).matrix = tf.matrix();
        p.age += safeDt;
        if (p.age > p.maxLife && !(p.resting && p.radius > .13f && p.mass > .4f)) {
            p.active = false; tf.position = kParkPos; tf.scale = glm::vec3(.001f);
            auto& render = reg.get<MeshRenderer>(p.entity);
            render.visible = false;
            render.materialId = m_matHoleDark; render.secondaryVisible = false;
            anyMoved = true; continue;
        }
        if (p.resting) {
            p.supportCheck -= safeDt;
            if (p.supportCheck > 0) continue;
            p.supportCheck = .22f + nextRand() * .12f;
            auto below = physics.raycast(scene, p.pos, {0, -1, 0}, p.restHeight + .045f, true, &p.entity, 1);
            if (below.hit && below.normal.y > .6f) continue;
            p.resting = false;
        }
        const int steps = std::clamp(int(std::ceil(safeDt * 60)), 1, 2);
        const float h = safeDt / steps;
        for (int sub = 0; sub < steps && !p.resting; ++sub) {
            p.vel.y -= 9.81f * h;
            float omega = glm::length(p.spin);
            if (omega > .0001f) p.orientation = glm::normalize(glm::angleAxis(omega * h, p.spin / omega) * p.orientation);
            const auto delta = p.vel * h;
            float travel = glm::length(delta);
            auto dir = travel > 1e-7f ? delta / travel : glm::vec3(0, -1, 0);
            const float bias = .003f;
            auto hit = physics.raycast(scene, p.pos - dir * bias, dir, travel + p.radius + bias, true, &p.entity, 1);
            p.pos += delta;
            if (!hit.hit) continue;
            const glm::vec3 n = hit.normal;
            const auto localN = glm::conjugate(p.orientation) * n;
            glm::vec3 local = vertices[0];
            for (unsigned i = 1; i < vertices.size(); ++i)
                if (glm::dot(vertices[i] - local, localN) < 0) local = vertices[i];
            glm::vec3 patch{};
            unsigned samples = 0;
            for (unsigned i = 0; i < vertices.size(); ++i) {
                auto x = vertices[i];
                if (glm::dot(x - local, localN) < .002f) { patch += x; ++samples; }
            }
            if (samples) {
                auto center = patch / float(samples);
                local = center + localN * glm::dot(local - center, localN);
            }
            const auto arm = p.orientation * local;
            const float depth = glm::dot(hit.point - p.pos - arm, n);
            if (depth < 0) continue;
            p.pos += n * (depth + .002f);
            const float speed = glm::dot(p.vel + glm::cross(p.spin, arm), n);
            const auto lever = glm::cross(local, localN);
            const float j = -(1.f + p.restitution) * std::min(0.f, speed) / (1 + glm::dot(lever, lever * p.invInertia));
            p.vel += n * j;
            p.spin += p.orientation * (p.invInertia * lever * j);
            p.vel -= (p.vel - n * glm::dot(p.vel, n)) * (1 - p.tangentRetention);
            p.spin *= .65f;
            if (n.y > .65f) {
                if (p.bounces < 255) ++p.bounces;
                float down = glm::dot(p.vel, n);
                if (down < 0 && (p.bounces > 3 || speed > -.55f)) p.vel -= n * down;
                if (p.bounces > 6 && std::abs(down) < .6f) p.spin *= .45f;
            }
            if (n.y > .65f && glm::length(p.vel) + p.radius * glm::length(p.spin) < .24f) {
                p.vel = p.spin = glm::vec3(0);
                p.restHeight = std::max(.001f, p.pos.y - hit.point.y);
                p.resting = true;
                p.supportCheck = .18f + nextRand() * .12f;
            }
        }
        tf.position = p.pos;
        tf.rotation = p.orientation;
        anyMoved = true;
    }

    auto& reg = scene.registry();
    auto contact = [&](FlyingPiece& a, FlyingPiece& b) {
        const auto diff = b.pos - a.pos;
        if (glm::dot(diff, diff) > (a.radius + b.radius) * (a.radius + b.radius)) return;
        static const bool indexed = !aether::envCStr("IV_LINEAR_DEBRIS");
        static const bool verify = street_perf::enabled && aether::envCStr("IV_CHECK_DEBRIS");
        glm::vec3 normal{}, ra{}, rb{};
        float depth = 1e6f;
        auto test = [&](glm::vec3 n) {
            float len = glm::length(n);
            if (len < 1e-5f) return true;
            n /= len;
            if (glm::dot(n, diff) < 0) n = -n;
            auto la = glm::conjugate(a.orientation) * n, lb = glm::conjugate(b.orientation) * n;
            const float separation = glm::dot(diff, n);
            if (indexed && !verify && !a.support.empty() && !b.support.empty() && glm::dot(glm::abs(la), a.supportReach) + glm::dot(glm::abs(lb), b.supportReach) + .00201f < separation)
                return false;
            const auto x = a.extreme(la, indexed), y = b.extreme(-lb, indexed);
            if (verify && (x != a.extreme(la, false) || y != b.extreme(-lb, false)))
                throw std::logic_error("debris support changed");
            float d = glm::dot(x, la) - glm::dot(y, lb) - glm::dot(diff, n) + .002f;
            if (d <= 0) return false;
            if (d < depth) { depth = d; normal = n; ra = a.orientation * x; rb = b.orientation * y; }
            return true;
        };
        const auto A = glm::mat3_cast(a.orientation), B = glm::mat3_cast(b.orientation);
        if (!test(diff)) return;
        for (int i = 0; i < 3; ++i) {
            if (!test(A[i]) || !test(B[i])) return;
            for (int j = 0; j < 3; ++j) if (!test(glm::cross(A[i], B[j]))) return;
        }
        const auto n = normal;
        float speed = glm::dot(b.vel + glm::cross(b.spin, rb) - a.vel - glm::cross(a.spin, ra), n);
        if (speed < -1.f) a.resting = b.resting = false;
        float ia = a.resting ? 0.f : 1.f / a.mass, ib = b.resting ? 0.f : 1.f / b.mass;
        if (ia + ib <= 0) return;
        auto shift = n * (std::min(depth, .035f) * .82f / (ia + ib));
        a.pos -= ia * shift;
        b.pos += ib * shift;
        auto lever = [](auto& p, auto r, auto axis) {
            return glm::conjugate(p.orientation) * glm::cross(r, axis);
        };
        auto u = lever(a, ra, n), v = lever(b, rb, n);
        float j = -std::min(speed, 0.f) * (1 + std::min(a.restitution, b.restitution)) /
            (ia * (1 + glm::dot(u, u * a.invInertia)) + ib * (1 + glm::dot(v, v * b.invInertia)));
        a.vel -= n * (ia * j);
        b.vel += n * (ib * j);
        a.spin -= a.orientation * (u * a.invInertia) * (ia * j);
        b.spin += b.orientation * (v * b.invInertia) * (ib * j);
        auto settle = [&](FlyingPiece& top, const FlyingPiece& base, float up) {
            if (!base.resting || up < .58f) return;
            top.vel *= .76f;
            top.spin *= .58f;
            if (glm::length(top.vel) + top.radius * glm::length(top.spin) < .28f) {
                top.vel = top.spin = glm::vec3(0);
                top.resting = true;
                top.supportCheck = .25f;
                top.restHeight = top.radius;
            }
        };
        settle(a, b, -n.y); settle(b, a, n.y);
        reg.get<Transform>(a.entity).position = a.pos;
        reg.get<Transform>(b.entity).position = b.pos;
    };
    if (anyMoved) {
        struct Interval { float lo, hi; unsigned id; };
        std::array<Interval, kDebrisPool> order{};
        unsigned count = 0;
        for (unsigned i = 0; i < kDebrisPool; ++i) {
            auto& p = m_debris[i];
            if (p.active) order[count++] = {p.pos.x - p.radius, p.pos.x + p.radius, i};
        }
        std::sort(order.begin(), order.begin() + count, [](auto a, auto b) {
            return a.lo == b.lo ? a.id < b.id : a.lo < b.lo;
        });
        for (unsigned i = 0; i < count; ++i) for (unsigned j = i + 1; j < count && order[j].lo <= order[i].hi; ++j) {
            auto& a = m_debris[order[i].id]; auto& b = m_debris[order[j].id];
            if (!a.resting || !b.resting) contact(a, b);
        }
    }
    bool changed = false;
    for (auto& p : m_debris) {
        auto& m = scene.meshes()[reg.get<MeshRenderer>(p.entity).meshId];
        u32 live = p.active && p.resting && p.radius > .13f && p.mass > .4f ? p.count / 3 : 0;
        if (m.cutTriangles == live) continue;
        m.cutTriangles = live;
        ++m.cutRevision;
        changed = true;
    }
    if (changed) ++scene.fragmentRevision;
    if (anyMoved) {
        scene.bumpVisualVersion();
    }
}

} // namespace aether
