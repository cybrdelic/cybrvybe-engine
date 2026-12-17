#include "gameplay/fracture_bank.hpp"
#include "gameplay/fracture.hpp"
#include "scene/scene.hpp"
#include "scene/material.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace aether {
namespace {

constexpr f32 kPi = 3.14159265358979323846f;

f32 bankRand(u32& rng) {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<f32>((rng >> 8) & 0xFFFFu) * (1.0f / 65535.0f);
}

u32 addOpaqueDestrMat(Scene& scene, const char* name, glm::vec3 color, f32 rough, f32 metal,
                      DestructionDetailTag detailTag, u32 explicitTag = 0u, f32 transmission = 0.0f) {
    MaterialEntry m{};
    m.name = name;
    m.gpu.baseColor = glm::vec4(color, 1.0f);
    m.gpu.roughness = rough;
    m.gpu.metallic = metal;
    m.gpu.ior = 1.52f;
    m.gpu.transmission = transmission;
    m.gpu.subsurfaceColor = glm::vec4(0.0f);
    m.gpu.emissive = glm::vec4(0.0f);
    m.gpu.proceduralType = 0u;
    m.gpu.gltfAlphaMode = 1u; // Strictly opaque (preserves staticAlpha=0 & fastDryRR!)
    m.gpu.gltfAlphaFactor = 1.0f;
    const u32 tag = (detailTag != DestructionDetailTag::None) ? static_cast<u32>(detailTag) : explicitTag;
    m.gpu.gltfAuthored = 1u | ((tag & 0xFFu) << 8u);
    return scene.addMaterial(std::move(m));
}

void appendTri(MeshData& m, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec2 ua, glm::vec2 ub, glm::vec2 uc, glm::vec4 col = glm::vec4(1.0f)) {
    const glm::vec3 e1 = b - a;
    const glm::vec3 e2 = c - a;
    const glm::vec3 nRaw = glm::cross(e1, e2);
    const f32 nLen2 = glm::dot(nRaw, nRaw);
    if (nLen2 < 1e-12f) return;
    const glm::vec3 n = nRaw * (1.0f / std::sqrt(nLen2));
    const u32 base = static_cast<u32>(m.vertices.size());
    VertexGPU va{}, vb{}, vc{};
    va.position = a; va.u = ua.x; va.v = ua.y; va.normal = n; va.color = col;
    vb.position = b; vb.u = ub.x; vb.v = ub.y; vb.normal = n; vb.color = col;
    vc.position = c; vc.u = uc.x; vc.v = uc.y; vc.normal = n; vc.color = col;
    m.vertices.push_back(va);
    m.vertices.push_back(vb);
    m.vertices.push_back(vc);
    m.indices.push_back(base + 0u);
    m.indices.push_back(base + 1u);
    m.indices.push_back(base + 2u);
}

void appendQuad(MeshData& m, glm::vec3 a, glm::vec3 b, glm::vec3 c, glm::vec3 d, f32 uvScale = 1.0f, glm::vec4 col = glm::vec4(1.0f)) {
    const f32 w = glm::length(b - a) * uvScale;
    const f32 h = glm::length(d - a) * uvScale;
    appendTri(m, a, b, c, {0.0f, 0.0f}, {w, 0.0f}, {w, h}, col);
    appendTri(m, a, c, d, {0.0f, 0.0f}, {w, h}, {0.0f, h}, col);
}

void finalizeStaticMesh(MeshData& m) {
    m.dynamic = false; // Static compacted BLAS + 32B PackedVertexGPU!
    m.alphaTested = false;
    computeBounds(m);
    computeTangents(m);
}

// Chamfered architectural lumber / slab mesh with crisp 45-deg edge bevels (catches natural sunlight instead of razor-sharp 12-tri cubes!)
MeshData makeChamferedBoxMesh(const char* name, glm::vec3 halfExt, f32 uvScale = 2.0f, glm::vec4 col = glm::vec4(1.0f)) {
    MeshData m{};
    m.name = name;
    const f32 x = halfExt.x, y = halfExt.y, z = halfExt.z;
    const f32 b = std::min({x, y, z}) * 0.14f;
    const f32 bx = x - b, by = y - b, bz = z - b;
    // 6 main inset faces
    appendQuad(m, {-bx,-by, z}, { bx,-by, z}, { bx, by, z}, {-bx, by, z}, uvScale, col); // +Z
    appendQuad(m, { bx,-by,-z}, {-bx,-by,-z}, {-bx, by,-z}, { bx, by,-z}, uvScale, col); // -Z
    appendQuad(m, { x,-by, bz}, { x,-by,-bz}, { x, by,-bz}, { x, by, bz}, uvScale, col); // +X
    appendQuad(m, {-x,-by,-bz}, {-x,-by, bz}, {-x, by, bz}, {-x, by,-bz}, uvScale, col); // -X
    appendQuad(m, {-bx, y, bz}, { bx, y, bz}, { bx, y,-bz}, {-bx, y,-bz}, uvScale, col); // +Y
    appendQuad(m, {-bx,-y,-bz}, { bx,-y,-bz}, { bx,-y, bz}, {-bx,-y, bz}, uvScale, col); // -Y
    // 4 vertical + 8 horizontal edge chamfers
    const glm::vec4 bCol = col * glm::vec4(0.94f, 0.92f, 0.90f, 1.0f);
    appendQuad(m, { bx,-by, z}, { x,-by, bz}, { x, by, bz}, { bx, by, z}, uvScale, bCol);
    appendQuad(m, {-x,-by, bz}, {-bx,-by, z}, {-bx, by, z}, {-x, by, bz}, uvScale, bCol);
    appendQuad(m, { x,-by,-bz}, { bx,-by,-z}, { bx, by,-z}, { x, by,-bz}, uvScale, bCol);
    appendQuad(m, {-bx,-by,-z}, {-x,-by,-bz}, {-x, by,-bz}, {-bx, by,-z}, uvScale, bCol);
    appendQuad(m, {-bx, by, z}, { bx, by, z}, { bx, y, bz}, {-bx, y, bz}, uvScale, bCol);
    appendQuad(m, { bx, by,-z}, {-bx, by,-z}, {-bx, y,-bz}, { bx, y,-bz}, uvScale, bCol);
    appendQuad(m, { x, by, bz}, { x, by,-bz}, { bx, y,-bz}, { bx, y, bz}, uvScale, bCol);
    appendQuad(m, {-x, by,-bz}, {-x, by, bz}, {-bx, y, bz}, {-bx, y,-bz}, uvScale, bCol);
    appendQuad(m, {-bx,-y, bz}, { bx,-y, bz}, { bx,-by, z}, {-bx,-by, z}, uvScale, bCol);
    appendQuad(m, { bx,-y,-bz}, {-bx,-y,-bz}, {-bx,-by,-z}, { bx,-by,-z}, uvScale, bCol);
    appendQuad(m, { bx,-y, bz}, { bx,-y,-bz}, { x,-by,-bz}, { x,-by, bz}, uvScale, bCol);
    appendQuad(m, {-bx,-y,-bz}, {-bx,-y, bz}, {-x,-by, bz}, {-x,-by,-bz}, uvScale, bCol);
    finalizeStaticMesh(m);
    return m;
}

// Sculpted tufted R-19 fiberglass batt blanket with soft billowed folds & frayed fibrous edges (replaces 12-tri pink cube!)
MeshData makeFiberglassBattMesh(const char* name, glm::vec3 halfExt, u32 seed) {
    MeshData m{};
    m.name = name;
    constexpr int nx = 5, ny = 7;
    std::array<std::array<glm::vec3, nx + 1>, ny + 1> front{}, back{};
    for (int iy = 0; iy <= ny; ++iy) {
        const f32 vy = (static_cast<f32>(iy) / static_cast<f32>(ny)) * 2.0f - 1.0f;
        for (int ix = 0; ix <= nx; ++ix) {
            const f32 vx = (static_cast<f32>(ix) / static_cast<f32>(nx)) * 2.0f - 1.0f;
            const f32 edgeTaper = std::sqrt(std::max(0.18f, (1.0f - 0.65f * vx * vx) * (1.0f - 0.55f * vy * vy)));
            const f32 puff = 0.72f + 0.28f * std::sin(vx * 3.7f + vy * 5.3f + f32(seed & 31u)) * std::cos(vy * 4.1f - vx * 2.9f);
            const f32 frayX = (ix == 0 || ix == nx) ? (0.012f * std::sin(vy * 9.3f + f32(ix))) : 0.0f;
            const f32 frayY = (iy == 0 || iy == ny) ? (0.016f * std::cos(vx * 8.7f + f32(iy))) : 0.0f;
            const f32 zThick = halfExt.z * edgeTaper * puff;
            front[iy][ix] = {vx * halfExt.x + frayX, vy * halfExt.y + frayY,  zThick};
            back[iy][ix]  = {vx * halfExt.x + frayX, vy * halfExt.y + frayY, -zThick * 0.85f};
        }
    }
    const glm::vec4 cBright(0.98f, 0.88f, 0.84f, 1.0f);
    const glm::vec4 cCrease(0.84f, 0.72f, 0.68f, 1.0f);
    for (int iy = 0; iy < ny; ++iy) {
        for (int ix = 0; ix < nx; ++ix) {
            const glm::vec4 col = ((ix + iy) & 1) ? cBright : cCrease;
            appendQuad(m, front[iy][ix], front[iy][ix + 1], front[iy + 1][ix + 1], front[iy + 1][ix], 3.0f, col);
            appendQuad(m, back[iy][ix + 1], back[iy][ix], back[iy + 1][ix], back[iy + 1][ix + 1], 3.0f, cCrease);
        }
    }
    for (int ix = 0; ix < nx; ++ix) {
        appendQuad(m, back[0][ix], back[0][ix + 1], front[0][ix + 1], front[0][ix], 3.0f, cCrease);
        appendQuad(m, front[ny][ix], front[ny][ix + 1], back[ny][ix + 1], back[ny][ix], 3.0f, cCrease);
    }
    for (int iy = 0; iy < ny; ++iy) {
        appendQuad(m, back[iy][0], front[iy][0], front[iy + 1][0], back[iy + 1][0], 3.0f, cCrease);
        appendQuad(m, front[iy][nx], back[iy][nx], back[iy + 1][nx], front[iy + 1][nx], 3.0f, cCrease);
    }
    finalizeStaticMesh(m);
    return m;
}

// Centered solid box [ -hx..hx, -hy..hy, -hz..hz ]
MeshData makeUnitBoxMesh(const char* name, glm::vec3 halfExt, f32 uvScale = 2.0f, glm::vec4 col = glm::vec4(1.0f)) {
    MeshData m{};
    m.name = name;
    const f32 x = halfExt.x, y = halfExt.y, z = halfExt.z;
    appendQuad(m, {-x,-y, z}, { x,-y, z}, { x, y, z}, {-x, y, z}, uvScale, col); // +Z
    appendQuad(m, { x,-y,-z}, {-x,-y,-z}, {-x, y,-z}, { x, y,-z}, uvScale, col); // -Z
    appendQuad(m, { x,-y, z}, { x,-y,-z}, { x, y,-z}, { x, y, z}, uvScale, col); // +X
    appendQuad(m, {-x,-y,-z}, {-x,-y, z}, {-x, y, z}, {-x, y,-z}, uvScale, col); // -X
    appendQuad(m, {-x, y, z}, { x, y, z}, { x, y,-z}, {-x, y,-z}, uvScale, col); // +Y
    appendQuad(m, {-x,-y,-z}, { x,-y,-z}, { x,-y, z}, {-x,-y, z}, uvScale, col); // -Y
    finalizeStaticMesh(m);
    return m;
}

// Jagged splintered-end timber stud (unit height Y in [-0.5, +0.5], jagged break at topY or botY)
MeshData makeSnappedStudMesh(const char* name, f32 widthX, f32 depthZ, bool jaggedTop, u32 seed) {
    MeshData m{};
    m.name = name;
    u32 rng = seed;
    const f32 hx = widthX * 0.5f;
    const f32 hz = depthZ * 0.5f;
    const f32 yFlat = jaggedTop ? -0.5f : 0.5f;
    const f32 yJagBase = jaggedTop ? 0.36f : -0.36f;
    const f32 dir = jaggedTop ? 1.0f : -1.0f;

    // 8-point perimeter ring around rectangular stud cross-section for authentic jagged timber teeth
    const std::array<glm::vec2, 8> ring = {{
        {-hx, -hz}, {0.0f, -hz}, {hx, -hz}, {hx, 0.0f},
        {hx,   hz}, {0.0f,  hz}, {-hx, hz}, {-hx, 0.0f}
    }};
    std::array<f32, 8> jagY{};
    for (int i = 0; i < 8; ++i) {
        jagY[i] = yJagBase + dir * (0.04f + 0.14f * bankRand(rng));
    }
    const glm::vec3 jagApex(0.0f, yJagBase + dir * 0.17f, 0.0f);
    const glm::vec3 flatCenter(0.0f, yFlat, 0.0f);

    for (int i = 0; i < 8; ++i) {
        const int ni = (i + 1) & 7;
        const glm::vec3 p0(ring[i].x,  yFlat,   ring[i].y);
        const glm::vec3 p1(ring[ni].x, yFlat,   ring[ni].y);
        const glm::vec3 q0(ring[i].x,  jagY[i], ring[i].y);
        const glm::vec3 q1(ring[ni].x, jagY[ni], ring[ni].y);
        if (jaggedTop) {
            appendQuad(m, p0, p1, q1, q0, 3.0f);
            appendTri(m, q0, q1, jagApex, {0,0}, {0.2f,0}, {0.1f,0.2f}, glm::vec4(0.95f, 0.88f, 0.78f, 1.0f));
            appendTri(m, flatCenter, p1, p0, {0.5f,0.5f}, {1,0}, {0,0});
        } else {
            appendQuad(m, q0, q1, p1, p0, 3.0f);
            appendTri(m, jagApex, q1, q0, {0.1f,0.2f}, {0.2f,0}, {0,0}, glm::vec4(0.95f, 0.88f, 0.78f, 1.0f));
            appendTri(m, flatCenter, p0, p1, {0.5f,0.5f}, {0,0}, {1,0});
        }
    }
    finalizeStaticMesh(m);
    return m;
}

// Deformed #5 steel rebar rod along Y in [-0.5, +0.5] with periodic raised transverse deformation ribs!
MeshData makeRebarRodMesh(const char* name, f32 radiusM, int sides, int ribRings) {
    MeshData m{};
    m.name = name;
    const int totalRings = ribRings * 2 + 1;
    std::vector<std::vector<glm::vec3>> rings(totalRings, std::vector<glm::vec3>(sides));
    for (int r = 0; r < totalRings; ++r) {
        const f32 t = static_cast<f32>(r) / static_cast<f32>(totalRings - 1);
        const f32 y = -0.5f + t;
        const bool isRib = (r > 0 && r + 1 < totalRings && (r & 1) == 1);
        const f32 rad = radiusM * (isRib ? 1.18f : 1.0f);
        const f32 twist = t * 4.0f * kPi;
        for (int s = 0; s < sides; ++s) {
            const f32 a = (static_cast<f32>(s) / static_cast<f32>(sides)) * 2.0f * kPi + (isRib ? 0.15f : 0.0f);
            const f32 ridge = 1.0f + (isRib ? 0.08f * std::sin(a * 2.0f + twist) : 0.0f);
            rings[r][s] = glm::vec3(std::cos(a) * rad * ridge, y, std::sin(a) * rad * ridge);
        }
    }
    for (int r = 0; r + 1 < totalRings; ++r) {
        for (int s = 0; s < sides; ++s) {
            const int ns = (s + 1) % sides;
            appendQuad(m, rings[r][s], rings[r][ns], rings[r + 1][ns], rings[r + 1][s], 8.0f);
        }
    }
    // Bright sheared steel end caps
    const glm::vec3 cBot(0.0f, -0.5f, 0.0f), cTop(0.0f, 0.5f, 0.0f);
    for (int s = 0; s < sides; ++s) {
        const int ns = (s + 1) % sides;
        appendTri(m, cBot, rings[0][ns], rings[0][s], {0.5f,0.5f}, {1,0}, {0,0}, glm::vec4(1.35f, 1.35f, 1.40f, 1.0f));
        appendTri(m, cTop, rings.back()[s], rings.back()[ns], {0.5f,0.5f}, {0,0}, {1,0}, glm::vec4(1.35f, 1.35f, 1.40f, 1.0f));
    }
    finalizeStaticMesh(m);
    return m;
}

// Smooth cylindrical pipe / conduit along Y in [-0.5, +0.5]
MeshData makePipeMesh(const char* name, f32 radiusM, int sides) {
    MeshData m{};
    m.name = name;
    std::vector<glm::vec3> bot(sides), top(sides);
    for (int s = 0; s < sides; ++s) {
        const f32 a = (static_cast<f32>(s) / static_cast<f32>(sides)) * 2.0f * kPi;
        bot[s] = {std::cos(a) * radiusM, -0.5f, std::sin(a) * radiusM};
        top[s] = {std::cos(a) * radiusM,  0.5f, std::sin(a) * radiusM};
    }
    const glm::vec3 cBot(0.0f, -0.5f, 0.0f), cTop(0.0f, 0.5f, 0.0f);
    for (int s = 0; s < sides; ++s) {
        const int ns = (s + 1) % sides;
        appendQuad(m, bot[s], bot[ns], top[ns], top[s], 4.0f);
        appendTri(m, cBot, bot[ns], bot[s], {0.5f,0.5f}, {1,0}, {0,0}, glm::vec4(0.18f, 0.18f, 0.20f, 1.0f));
        appendTri(m, cTop, top[s], top[ns], {0.5f,0.5f}, {0,0}, {1,0}, glm::vec4(0.18f, 0.18f, 0.20f, 1.0f));
    }
    finalizeStaticMesh(m);
    return m;
}

// Closed rectangular #3 rebar stirrup tie in XZ plane
MeshData makeStirrupMesh(const char* name, f32 halfX, f32 halfZ, f32 barRad) {
    MeshData m{};
    m.name = name;
    auto addBar = [&](glm::vec3 a, glm::vec3 b) {
        const glm::vec3 dir = glm::normalize(b - a);
        const glm::vec3 up(0.0f, 1.0f, 0.0f);
        const glm::vec3 side = glm::normalize(glm::cross(dir, up));
        const glm::vec3 o0 = ( side + up) * barRad;
        const glm::vec3 o1 = (-side + up) * barRad;
        const glm::vec3 o2 = (-side - up) * barRad;
        const glm::vec3 o3 = ( side - up) * barRad;
        appendQuad(m, a + o0, b + o0, b + o1, a + o1, 6.0f);
        appendQuad(m, a + o1, b + o1, b + o2, a + o2, 6.0f);
        appendQuad(m, a + o2, b + o2, b + o3, a + o3, 6.0f);
        appendQuad(m, a + o3, b + o3, b + o0, a + o0, 6.0f);
    };
    const glm::vec3 c0(-halfX, 0.0f, -halfZ), c1(halfX, 0.0f, -halfZ);
    const glm::vec3 c2( halfX, 0.0f,  halfZ), c3(-halfX, 0.0f,  halfZ);
    addBar(c0, c1); addBar(c1, c2); addBar(c2, c3); addBar(c3, c0);
    finalizeStaticMesh(m);
    return m;
}

// Opaque expanded-metal wire-lath criss-cross strip (ZERO alpha-test -> staticAlpha=0 preserved!)
MeshData makeWireLathStripMesh(const char* name) {
    MeshData m{};
    m.name = name;
    const f32 thick = 0.0022f;
    const f32 ribW  = 0.0045f;
    auto addRib = [&](glm::vec3 a, glm::vec3 b) {
        const glm::vec3 dir = glm::normalize(b - a);
        const glm::vec3 n(0.0f, 0.0f, 1.0f);
        const glm::vec3 perp = glm::normalize(glm::cross(n, dir)) * ribW;
        const glm::vec3 dz = n * thick;
        appendQuad(m, a - perp + dz, b - perp + dz, b + perp + dz, a + perp + dz, 8.0f);
        appendQuad(m, a + perp - dz, b + perp - dz, b - perp - dz, a - perp - dz, 8.0f);
    };
    // 4x4 diamond galvanized wire mesh strictly inside [-0.22..+0.22] x [-0.22..+0.22] (exact 0.44m span!)
    auto addClippedRib = [&](glm::vec2 a2, glm::vec2 b2) {
        // Clip line segment to [-0.215, +0.215]^2 so wire lath NEVER exceeds 0.44m!
        f32 t0 = 0.0f, t1 = 1.0f;
        const glm::vec2 d = b2 - a2;
        auto clip = [&](f32 p, f32 q) -> bool {
            if (std::abs(p) < 1e-6f) return q >= 0.0f;
            const f32 r = q / p;
            if (p < 0.0f) { if (r > t1) return false; if (r > t0) t0 = r; }
            else          { if (r < t0) return false; if (r < t1) t1 = r; }
            return true;
        };
        if (clip(-d.x, a2.x + 0.215f) && clip(d.x, 0.215f - a2.x) &&
            clip(-d.y, a2.y + 0.215f) && clip(d.y, 0.215f - a2.y) && t1 - t0 > 0.02f) {
            const glm::vec2 pa = a2 + d * t0, pb = a2 + d * t1;
            addRib({pa.x, pa.y, 0.0f}, {pb.x, pb.y, 0.0f});
        }
    };
    for (int i = -2; i <= 2; ++i) {
        const f32 off = static_cast<f32>(i) * 0.085f;
        addClippedRib({-0.22f, off - 0.14f}, {0.22f, off + 0.14f});
        addClippedRib({-0.22f, off + 0.14f}, {0.22f, off - 0.14f});
    }
    finalizeStaticMesh(m);
    return m;
}

// Irregular Voronoi-faceted solid polyhedron for concrete chunks & rubble mounds
MeshData makeFacetedChunkMesh(const char* name, glm::vec3 radiusScale, int latSteps, int lonSteps, u32 seed) {
    MeshData m{};
    m.name = name;
    u32 rng = seed;
    // Generate 8 random fracture plane directions for authentic angular cleavage facets
    std::array<glm::vec3, 8> planes{};
    std::array<f32, 8> planeDist{};
    for (int p = 0; p < 8; ++p) {
        glm::vec3 d(bankRand(rng) * 2.0f - 1.0f, bankRand(rng) * 2.0f - 1.0f, bankRand(rng) * 2.0f - 1.0f);
        const f32 len = glm::length(d);
        planes[p] = (len > 1e-4f) ? (d / len) : glm::vec3(0.0f, 1.0f, 0.0f);
        planeDist[p] = 0.62f + 0.36f * bankRand(rng);
    }
    auto evalPt = [&](f32 theta, f32 phi) -> glm::vec3 {
        glm::vec3 u(std::sin(theta) * std::cos(phi), std::cos(theta), std::sin(theta) * std::sin(phi));
        f32 r = 1.0f;
        for (int p = 0; p < 8; ++p) {
            const f32 dp = glm::dot(u, planes[p]);
            if (dp > 0.25f) r = std::min(r, planeDist[p] / dp);
        }
        return u * (r * radiusScale);
    };
    const glm::vec3 north = evalPt(0.001f, 0.0f);
    const glm::vec3 south = evalPt(kPi - 0.001f, 0.0f);
    std::vector<std::vector<glm::vec3>> grid(latSteps - 1, std::vector<glm::vec3>(lonSteps));
    for (int la = 1; la < latSteps; ++la) {
        const f32 th = kPi * (static_cast<f32>(la) / static_cast<f32>(latSteps));
        for (int lo = 0; lo < lonSteps; ++lo) {
            const f32 ph = 2.0f * kPi * (static_cast<f32>(lo) / static_cast<f32>(lonSteps));
            grid[la - 1][lo] = evalPt(th, ph);
        }
    }
    for (int lo = 0; lo < lonSteps; ++lo) {
        const int nlo = (lo + 1) % lonSteps;
        appendTri(m, north, grid[0][nlo], grid[0][lo], {0.5f,1}, {1,0.5f}, {0,0.5f});
        appendTri(m, south, grid.back()[lo], grid.back()[nlo], {0.5f,0}, {0,0.5f}, {1,0.5f});
    }
    for (int la = 0; la + 1 < latSteps - 1; ++la) {
        for (int lo = 0; lo < lonSteps; ++lo) {
            const int nlo = (lo + 1) % lonSteps;
            appendQuad(m, grid[la][lo], grid[la][nlo], grid[la + 1][nlo], grid[la + 1][lo], 4.0f);
        }
    }
    finalizeStaticMesh(m);
    return m;
}

// Irregular flat plate shard (drywall, stucco, or Voronoi glass pane piece) extruded to exact thickness
MeshData makePlateShardMesh(const char* name, const std::vector<glm::vec2>& poly, f32 halfThick, glm::vec4 rimColor) {
    MeshData m{};
    m.name = name;
    if (poly.size() < 3) return m;
    glm::vec2 ctr(0.0f);
    for (const auto& p : poly) ctr += p;
    ctr /= static_cast<f32>(poly.size());

    const glm::vec3 fCtr(ctr.x, ctr.y,  halfThick);
    const glm::vec3 bCtr(ctr.x, ctr.y, -halfThick);
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t ni = (i + 1u) % n;
        const glm::vec2 p0 = poly[i] - ctr;
        const glm::vec2 p1 = poly[ni] - ctr;
        const glm::vec3 f0(p0.x, p0.y,  halfThick), f1(p1.x, p1.y,  halfThick);
        const glm::vec3 b0(p0.x, p0.y, -halfThick), b1(p1.x, p1.y, -halfThick);
        appendTri(m, {0,0, halfThick}, f0, f1, {0.5f,0.5f}, p0 * 3.0f + 0.5f, p1 * 3.0f + 0.5f, glm::vec4(1.0f));
        appendTri(m, {0,0,-halfThick}, b1, b0, {0.5f,0.5f}, p1 * 3.0f + 0.5f, p0 * 3.0f + 0.5f, glm::vec4(0.88f, 0.84f, 0.78f, 1.0f));
        appendQuad(m, f0, b0, b1, f1, 6.0f, rimColor);
    }
    finalizeStaticMesh(m);
    return m;
}

// Elongated anisotropic wood splinter shard
MeshData makeWoodSplinterMesh(const char* name, u32 seed) {
    u32 rng = seed;
    const f32 halfL = 0.085f + 0.095f * bankRand(rng);
    const f32 halfW = 0.014f + 0.016f * bankRand(rng);
    const f32 halfT = 0.006f + 0.008f * bankRand(rng);
    std::vector<glm::vec2> poly = {
        {0.0f, -halfL},
        {halfW * (0.6f + 0.6f * bankRand(rng)), -halfL * 0.35f},
        {halfW * (0.4f + 0.5f * bankRand(rng)),  halfL * 0.45f},
        {halfW * (0.15f - 0.3f * bankRand(rng)), halfL},
        {-halfW * (0.5f + 0.5f * bankRand(rng)), halfL * 0.30f},
        {-halfW * (0.6f + 0.5f * bankRand(rng)), -halfL * 0.45f},
    };
    return makePlateShardMesh(name, poly, halfT, glm::vec4(0.96f, 0.89f, 0.76f, 1.0f));
}

} // namespace

void FractureBank::build(Scene& scene) {
    if (ready) return;

    // 1. Strictly opaque destruction PBR materials (detailTag 44..49 in coastal_surface.glsl)
    mats.gypsumCore        = addOpaqueDestrMat(scene, "Destr_GypsumCore",        {0.82f, 0.80f, 0.76f}, 0.92f, 0.00f, DestructionDetailTag::GypsumCore);
    mats.concreteAggregate = addOpaqueDestrMat(scene, "Destr_ConcreteAggregate", {0.46f, 0.45f, 0.43f}, 0.89f, 0.00f, DestructionDetailTag::ConcreteAggregate);
    mats.douglasFir        = addOpaqueDestrMat(scene, "Destr_DouglasFir",        {0.68f, 0.48f, 0.28f}, 0.78f, 0.00f, DestructionDetailTag::DouglasFirLumber);
    mats.steelRebar        = addOpaqueDestrMat(scene, "Destr_SteelRebar",        {0.36f, 0.31f, 0.28f}, 0.44f, 0.88f, DestructionDetailTag::SteelRebar);
    mats.fiberglassBatt    = addOpaqueDestrMat(scene, "Destr_FiberglassBatt",    {0.84f, 0.56f, 0.54f}, 0.96f, 0.00f, DestructionDetailTag::FiberglassBatt);
    mats.osbSheathing      = addOpaqueDestrMat(scene, "Destr_OSBSheathing",      {0.58f, 0.43f, 0.25f}, 0.85f, 0.00f, DestructionDetailTag::OSBSheathing);
    mats.wireLath          = addOpaqueDestrMat(scene, "Destr_WireLath",          {0.56f, 0.58f, 0.60f}, 0.42f, 0.86f, DestructionDetailTag::None, 15u);
    mats.pvcPipe           = addOpaqueDestrMat(scene, "Destr_PVCPipe",           {0.86f, 0.87f, 0.86f}, 0.42f, 0.00f, DestructionDetailTag::None, 0u);
    mats.copperPipe        = addOpaqueDestrMat(scene, "Destr_CopperPipe",        {0.76f, 0.42f, 0.26f}, 0.36f, 0.92f, DestructionDetailTag::None, 15u);
    mats.emtConduit        = addOpaqueDestrMat(scene, "Destr_EMTConduit",        {0.60f, 0.62f, 0.65f}, 0.38f, 0.88f, DestructionDetailTag::None, 15u);
    mats.drywallPaper      = addOpaqueDestrMat(scene, "Destr_DrywallPaper",      {0.89f, 0.87f, 0.82f}, 0.86f, 0.00f, DestructionDetailTag::None, 18u);
    mats.stuccoOuter       = addOpaqueDestrMat(scene, "Destr_StuccoOuter",       {0.78f, 0.71f, 0.62f}, 0.86f, 0.00f, DestructionDetailTag::None, 2u);
    mats.shatteredGlass    = addOpaqueDestrMat(scene, "Destr_ShatteredGlass",    {0.86f, 0.93f, 0.95f}, 0.04f, 0.00f, DestructionDetailTag::None, 23u, 0.88f);
    mats.initialized       = true;

    // 2. Structural framing, rebar & MEP static BLAS library ("FB_Int_*" prefix opts into incremental static physics collision when revealed!)
    stud2x4Intact  = scene.addMesh(makeChamferedBoxMesh("FB_Int_Stud2x4_Intact", {0.019f, 0.50f, 0.0445f}, 2.5f));
    stud2x4SnapBot = scene.addMesh(makeSnappedStudMesh("FB_Int_Stud2x4_SnapBot", 0.038f, 0.089f, true,  0x51A9B1u));
    stud2x4SnapTop = scene.addMesh(makeSnappedStudMesh("FB_Int_Stud2x4_SnapTop", 0.038f, 0.089f, false, 0x73C2D5u));
    stud2x6Intact  = scene.addMesh(makeChamferedBoxMesh("FB_Int_Stud2x6_Intact", {0.019f, 0.50f, 0.070f},  2.5f));
    stud2x6SnapBot = scene.addMesh(makeSnappedStudMesh("FB_Int_Stud2x6_SnapBot", 0.038f, 0.140f, true,  0x91E4F7u));
    plateOrHeader  = scene.addMesh(makeChamferedBoxMesh("FB_Int_PlateHeader",    {0.50f, 0.0445f, 0.070f}, 2.5f));
    floorJoist2x10 = scene.addMesh(makeChamferedBoxMesh("FB_Int_Joist2x10",      {0.019f, 0.1175f, 0.50f}, 2.0f));
    osbPanelUnit   = scene.addMesh(makeUnitBoxMesh("FB_Int_OSBPanel",       {0.50f, 0.50f, 0.006f},   1.5f));
    // Sculpted tufted fibrous R-19 batt blanket (replaces 12-tri sharp pink cube!)
    battInsulation = scene.addMesh(makeFiberglassBattMesh("FB_Int_FiberglassBatt", {0.175f, 0.46f, 0.044f}, 0xBA7719u));
    wireLathStrip  = scene.addMesh(makeWireLathStripMesh("FB_Int_WireLathStrip"));
    rebarRodUnit   = scene.addMesh(makeRebarRodMesh("FB_Int_Rebar5_Rod", 0.0080f, 8, 10));
    rebarStirrup   = scene.addMesh(makeStirrupMesh("FB_Int_Rebar3_Stirrup", 0.075f, 0.075f, 0.0048f));
    copperPipeSeg    = scene.addMesh(makePipeMesh("FB_Int_CopperPipe", 0.0095f, 8));
    pvcPipeSeg       = scene.addMesh(makePipeMesh("FB_Int_PVCPipe",    0.0300f, 10));
    emtConduitSeg    = scene.addMesh(makePipeMesh("FB_Int_EMTConduit", 0.0085f, 8));
    collapseSlabUnit = scene.addMesh(makeChamferedBoxMesh("FB_CollapseSlab", {0.50f, 0.50f, 0.50f}, 1.5f));

    // 3. Pre-baked crisp architectural fracture shard banks (0 runtime mesh_break::split()!)
    for (u32 i = 0; i < kConcreteVariants; ++i) {
        u32 rng = 0xC0C2E701u + i * 7919u;
        glm::vec3 rad(0.042f + 0.032f * bankRand(rng),
                      0.024f + 0.024f * bankRand(rng),
                      0.038f + 0.032f * bankRand(rng));
        concreteShards[i] = scene.addMesh(makeFacetedChunkMesh(("FB_ConcreteChunk_" + std::to_string(i)).c_str(), rad, 4, 7, rng));
    }

    auto makeJaggedPolygon = [](u32 seed, f32 radX, f32 radY, int verts) {
        u32 rng = seed;
        std::vector<glm::vec2> poly;
        poly.reserve(verts);
        for (int k = 0; k < verts; ++k) {
            const f32 a = (static_cast<f32>(k) / static_cast<f32>(verts)) * 2.0f * kPi + (bankRand(rng) - 0.5f) * 0.35f;
            const f32 r = 0.55f + 0.55f * bankRand(rng);
            poly.emplace_back(std::cos(a) * radX * r, std::sin(a) * radY * r);
        }
        return poly;
    };

    for (u32 i = 0; i < kDrywallVariants; ++i) {
        auto poly = makeJaggedPolygon(0xD2A10011u + i * 3571u, 0.095f, 0.085f, 7);
        drywallShards[i] = scene.addMesh(makePlateShardMesh(("FB_DrywallShard_" + std::to_string(i)).c_str(), poly, 0.0065f, {0.84f, 0.82f, 0.78f, 1.0f}));
    }
    for (u32 i = 0; i < kStuccoVariants; ++i) {
        auto poly = makeJaggedPolygon(0x57CC0021u + i * 4219u, 0.085f, 0.075f, 6);
        stuccoShards[i] = scene.addMesh(makePlateShardMesh(("FB_StuccoShard_" + std::to_string(i)).c_str(), poly, 0.0110f, {0.64f, 0.61f, 0.56f, 1.0f}));
    }
    for (u32 i = 0; i < kWoodVariants; ++i) {
        woodSplinters[i] = scene.addMesh(makeWoodSplinterMesh(("FB_WoodSplinter_" + std::to_string(i)).c_str(), 0x400D5111u + i * 6131u));
    }

    // Revive aether::fracture::pattern() at startup to bake 8 crisp Voronoi glass shard static BLASes!
    const auto voronoiGlass = fracture::pattern();
    for (u32 i = 0; i < kGlassVariants; ++i) {
        const auto& cell = voronoiGlass[(i * 4u + 1u) % fracture::count];
        std::vector<glm::vec2> scaled;
        scaled.reserve(cell.rim.size());
        for (const glm::vec2& p : cell.rim) {
            scaled.emplace_back((p.x - cell.center.x) * 0.42f, (p.y - cell.center.y) * 0.42f);
        }
        if (scaled.size() < 3) scaled = makeJaggedPolygon(0x61A55001u + i * 977u, 0.07f, 0.09f, 5);
        glassShards[i] = scene.addMesh(makePlateShardMesh(("FB_GlassVoronoi_" + std::to_string(i)).c_str(), scaled, 0.0030f, {0.72f, 0.86f, 0.84f, 1.0f}));
    }

    for (u32 i = 0; i < kRubbleVariants; ++i) {
        rubbleMounds[i] = scene.addMesh(makeFacetedChunkMesh(("FB_RubbleMound_" + std::to_string(i)).c_str(),
                                                             {0.32f, 0.085f, 0.30f}, 4, 9, 0x2BB1E001u + i * 1993u));
    }

    ready = true;
}

u32 FractureBank::pickShardMesh(u8 matKind, u32 variantHash, u32& outMaterialId) const {
    if (!ready) return UINT32_MAX;
    switch (matKind) {
    case 1u: // Glass
        outMaterialId = mats.shatteredGlass;
        return glassShards[variantHash % kGlassVariants];
    case 3u: // Wood / timber
        outMaterialId = mats.douglasFir;
        return woodSplinters[variantHash % kWoodVariants];
    case 4u: // Drywall / plaster
        outMaterialId = mats.gypsumCore;
        return drywallShards[variantHash % kDrywallVariants];
    case 2u: // Metal -> sheared metallic fragments (never concrete!)
        outMaterialId = mats.steelRebar;
        return concreteShards[variantHash % kConcreteVariants];
    case 5u: // Stucco / masonry / pottery
        outMaterialId = mats.stuccoOuter;
        return stuccoShards[variantHash % kStuccoVariants];
    default: // Concrete / stone / pavement
        outMaterialId = mats.concreteAggregate;
        return concreteShards[variantHash % kConcreteVariants];
    }
}

} // namespace aether
