#include "gameplay/structural_solver.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <unordered_set>

namespace aether {
namespace {

constexpr f32 kPi = 3.14159265358979323846f;

// Build orthonormal 3x3 rotation matrix R whose rows are local element axes (eX along A->B, eY, eZ).
// Thus v_local = R * v_global, and K_global = T^T * K_local * T where T = diag(R, R, R, R).
void buildElementAxes(glm::vec3 a, glm::vec3 b, glm::vec3& eX, glm::vec3& eY, glm::vec3& eZ, f32& outLen) {
    const glm::vec3 d = b - a;
    outLen = glm::length(d);
    if (outLen < 1e-4f) {
        eX = {1, 0, 0}; eY = {0, 1, 0}; eZ = {0, 0, 1}; outLen = 1e-4f;
        return;
    }
    eX = d / outLen;
    // Choose stable reference up vector so vertical columns align local Y/Z cleanly with world X/Z
    const glm::vec3 ref = (std::abs(eX.y) < 0.92f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    eZ = glm::normalize(glm::cross(eX, ref));
    eY = glm::normalize(glm::cross(eZ, eX));
}

// Assemble exact 12x12 local 3D Timoshenko beam-column stiffness matrix (double precision for conditioning!).
void computeLocalTimoshenko12x12(const StructuralElement& el, f64 L, f64 stiffScale, double Kloc[12][12]) {
    for (int r = 0; r < 12; ++r)
        for (int c = 0; c < 12; ++c) Kloc[r][c] = 0.0;

    const f64 E = static_cast<f64>(el.youngsPa) * stiffScale;
    const f64 G = static_cast<f64>(el.shearModPa) * stiffScale;
    const f64 A = static_cast<f64>(el.areaM2);
    const f64 ka = (E * A) / L;

    // Axial (DOFs 0, 6)
    Kloc[0][0] = Kloc[6][6] = ka;
    Kloc[0][6] = Kloc[6][0] = -ka;

    if (el.role == StructuralElemRole::ShearBrace) {
        // Pin-ended equivalent diagonal shear strut (no artificial bending clamp)
        return;
    }

    const f64 J  = static_cast<f64>(el.jM4);
    const f64 Iy = static_cast<f64>(el.iyM4);
    const f64 Iz = static_cast<f64>(el.izM4);
    const f64 Asy = std::max(1e-6, static_cast<f64>(el.shearAreaY));
    const f64 Asz = std::max(1e-6, static_cast<f64>(el.shearAreaZ));

    // Torsion (DOFs 3, 9)
    const f64 kt = (G * J) / L;
    Kloc[3][3] = Kloc[9][9] = kt;
    Kloc[3][9] = Kloc[9][3] = -kt;

    const f64 L2 = L * L;
    const f64 L3 = L2 * L;

    // Local xy-plane bending (u_y = 1, 7; theta_z = 5, 11)
    const f64 phiY = (12.0 * E * Iz) / std::max(1.0, G * Asy * L2);
    const f64 cy   = (E * Iz) / ((1.0 + phiY) * L3);
    const f64 ky_vv = 12.0 * cy;
    const f64 ky_vt = 6.0 * L * cy;
    const f64 ky_t1 = (4.0 + phiY) * L2 * cy;
    const f64 ky_t2 = (2.0 - phiY) * L2 * cy;

    Kloc[1][1]  = Kloc[7][7]   =  ky_vv;
    Kloc[1][7]  = Kloc[7][1]   = -ky_vv;
    Kloc[1][5]  = Kloc[5][1]   =  ky_vt;
    Kloc[1][11] = Kloc[11][1]  =  ky_vt;
    Kloc[7][5]  = Kloc[5][7]   = -ky_vt;
    Kloc[7][11] = Kloc[11][7]  = -ky_vt;
    Kloc[5][5]  = Kloc[11][11] =  ky_t1;
    Kloc[5][11] = Kloc[11][5]  =  ky_t2;

    // Local xz-plane bending (u_z = 2, 8; theta_y = 4, 10)
    const f64 phiZ = (12.0 * E * Iy) / std::max(1.0, G * Asz * L2);
    const f64 cz   = (E * Iy) / ((1.0 + phiZ) * L3);
    const f64 kz_vv = 12.0 * cz;
    const f64 kz_vt = 6.0 * L * cz;
    const f64 kz_t1 = (4.0 + phiZ) * L2 * cz;
    const f64 kz_t2 = (2.0 - phiZ) * L2 * cz;

    Kloc[2][2]  = Kloc[8][8]   =  kz_vv;
    Kloc[2][8]  = Kloc[8][2]   = -kz_vv;
    Kloc[2][4]  = Kloc[4][2]   = -kz_vt;
    Kloc[2][10] = Kloc[10][2]  = -kz_vt;
    Kloc[8][4]  = Kloc[4][8]   =  kz_vt;
    Kloc[8][10] = Kloc[10][8]  =  kz_vt;
    Kloc[4][4]  = Kloc[10][10] =  kz_t1;
    Kloc[4][10] = Kloc[10][4]  =  kz_t2;
}

// Rotate 12x12 local stiffness into global coordinates via 3x3 block rotations (T^T * Kloc * T).
void rotateStiffnessToGlobal(const double Kloc[12][12], glm::vec3 eX, glm::vec3 eY, glm::vec3 eZ, double Kglob[12][12]) {
    // R rows are eX, eY, eZ
    const double R[3][3] = {
        {eX.x, eX.y, eX.z},
        {eY.x, eY.y, eY.z},
        {eZ.x, eZ.y, eZ.z}
    };
    double tmp[12][12]{};
    // tmp = Kloc * T  (each 3-column block multiplied on right by R)
    for (int r = 0; r < 12; ++r) {
        for (int blk = 0; blk < 4; ++blk) {
            const int c0 = blk * 3;
            for (int j = 0; j < 3; ++j) {
                tmp[r][c0 + j] = Kloc[r][c0 + 0] * R[0][j]
                               + Kloc[r][c0 + 1] * R[1][j]
                               + Kloc[r][c0 + 2] * R[2][j];
            }
        }
    }
    // Kglob = T^T * tmp (each 3-row block multiplied on left by R^T)
    for (int blk = 0; blk < 4; ++blk) {
        const int r0 = blk * 3;
        for (int i = 0; i < 3; ++i) {
            for (int c = 0; c < 12; ++c) {
                Kglob[r0 + i][c] = R[0][i] * tmp[r0 + 0][c]
                                 + R[1][i] * tmp[r0 + 1][c]
                                 + R[2][i] * tmp[r0 + 2][c];
            }
        }
    }
}

// Invert a 6x6 symmetric positive-definite nodal diagonal stiffness block for block-Jacobi PCG preconditioning.
bool invert6x6(const double in[6][6], double out[6][6]) {
    double aug[6][12]{};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) aug[i][j] = in[i][j];
        aug[i][6 + i] = 1.0;
    }
    for (int col = 0; col < 6; ++col) {
        int piv = col;
        double maxV = std::abs(aug[col][col]);
        for (int r = col + 1; r < 6; ++r) {
            const double v = std::abs(aug[r][col]);
            if (v > maxV) { maxV = v; piv = r; }
        }
        if (maxV < 1e-18) return false;
        if (piv != col) {
            for (int j = 0; j < 12; ++j) std::swap(aug[col][j], aug[piv][j]);
        }
        const double invP = 1.0 / aug[col][col];
        for (int j = 0; j < 12; ++j) aug[col][j] *= invP;
        for (int r = 0; r < 6; ++r) {
            if (r == col) continue;
            const double factor = aug[r][col];
            if (factor == 0.0) continue;
            for (int j = 0; j < 12; ++j) aug[r][j] -= factor * aug[col][j];
        }
    }
    for (int i = 0; i < 6; ++i)
        for (int j = 0; j < 6; ++j) out[i][j] = aug[i][6 + j];
    return true;
}

struct UnionFind {
    std::vector<u32> parent;
    explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    u32 find(u32 x) {
        while (parent[x] != x) { parent[x] = parent[parent[x]]; x = parent[x]; }
        return x;
    }
    void unite(u32 a, u32 b) {
        a = find(a); b = find(b);
        if (a != b) parent[a] = b;
    }
};

} // namespace

void BuildingStructuralSolver::clear() {
    m_nodes.clear();
    m_elements.clear();
    m_bayToElements.clear();
    m_totalBayCount = 0u;
}

u32 BuildingStructuralSolver::findOrAddNode(glm::vec3 pos, u8 story, bool fixed) {
    // Weld spatially coincident wall corners & floor-plenum joints (0.22m horiz, 0.18m vert)
    for (u32 i = 0; i < static_cast<u32>(m_nodes.size()); ++i) {
        const glm::vec3 d = m_nodes[i].pos - pos;
        if ((d.x * d.x + d.z * d.z) <= 0.24f * 0.24f && std::abs(d.y) <= 0.20f) {
            if (fixed) m_nodes[i].fixed = true;
            m_nodes[i].story = std::max(m_nodes[i].story, story);
            return i;
        }
    }
    StructuralNode nd{};
    nd.pos = pos;
    nd.story = story;
    nd.fixed = fixed;
    const u32 idx = static_cast<u32>(m_nodes.size());
    m_nodes.push_back(nd);
    return idx;
}

u32 BuildingStructuralSolver::addElement(u32 nodeA, u32 nodeB, u32 bayIdx, u32 bayId, StructuralElemRole role,
                                         StructuralMaterialModel matModel, f32 areaM2, f32 widthM, f32 depthM,
                                         f32 youngsPa, f32 shearModPa, f32 rebarRatio) {
    if (nodeA == nodeB) return UINT32_MAX;
    const f32 len = glm::length(m_nodes[nodeB].pos - m_nodes[nodeA].pos);
    if (len < 0.08f) return UINT32_MAX;

    // Avoid duplicate identical elements between the same node pair & role
    for (u32 i = 0; i < static_cast<u32>(m_elements.size()); ++i) {
        const auto& ex = m_elements[i];
        if (ex.role == role && ((ex.nodeA == nodeA && ex.nodeB == nodeB) || (ex.nodeA == nodeB && ex.nodeB == nodeA))) {
            if (bayIdx < m_bayToElements.size()) m_bayToElements[bayIdx].push_back(i);
            return i;
        }
    }

    StructuralElement el{};
    el.nodeA = nodeA;
    el.nodeB = nodeB;
    el.bayIdx = bayIdx;
    el.bayId = bayId;
    el.role = role;
    el.matModel = matModel;
    el.areaM2 = std::max(1e-4f, areaM2);
    el.sectionWidthM = std::max(0.02f, widthM);
    el.sectionDepthM = std::max(0.02f, depthM);
    // Rectangular cross-section second moments & Saint-Venant torsion constant
    el.izM4 = (el.sectionWidthM * el.sectionDepthM * el.sectionDepthM * el.sectionDepthM) / 12.0f;
    el.iyM4 = (el.sectionDepthM * el.sectionWidthM * el.sectionWidthM * el.sectionWidthM) / 12.0f;
    const f32 a = std::max(el.sectionWidthM, el.sectionDepthM);
    const f32 b = std::min(el.sectionWidthM, el.sectionDepthM);
    el.jM4 = std::max(1e-7f, a * b * b * b * (1.0f / 3.0f - 0.21f * (b / a) * (1.0f - std::pow(b / a, 4.0f) / 12.0f)));
    el.shearAreaY = el.areaM2 * (5.0f / 6.0f);
    el.shearAreaZ = el.areaM2 * (5.0f / 6.0f);
    el.youngsPa = youngsPa;
    el.shearModPa = shearModPa;
    el.rebarRatio = rebarRatio;

    const u32 idx = static_cast<u32>(m_elements.size());
    m_elements.push_back(el);
    if (bayIdx < m_bayToElements.size()) {
        m_bayToElements[bayIdx].push_back(idx);
    }
    return idx;
}

void BuildingStructuralSolver::buildFromBlueprint(u32 buildingIdx, const BuildingStructuralBlueprint& blueprint) {
    clear();
    m_buildingIdx = buildingIdx;
    m_totalBayCount = static_cast<u32>(blueprint.bays.size());
    m_bayToElements.resize(m_totalBayCount);
    if (blueprint.bays.empty()) return;

    // 1. Determine ground/foundation elevation from lowest vertical wall bay
    f32 minWallY = 1e9f;
    f32 maxWallY = -1e9f;
    for (const auto& bay : blueprint.bays) {
        if (bay.archetype == WallArchetype::ConcreteFootingSlab) continue;
        if (std::abs(bay.outNormal.y) < 0.5f) {
            minWallY = std::min(minWallY, bay.boundsMin.y);
            maxWallY = std::max(maxWallY, bay.boundsMax.y);
        }
    }
    if (minWallY > 1e8f) {
        minWallY = blueprint.boundsMin.y;
        maxWallY = blueprint.boundsMax.y;
    }
    m_baseY = minWallY;

    // 2. Assemble vertical bearing walls (columns + double top plates/headers + diagonal OSB/RC shear diaphragms)
    for (u32 bi = 0; bi < m_totalBayCount; ++bi) {
        const auto& bay = blueprint.bays[bi];
        if (bay.archetype == WallArchetype::ConcreteFootingSlab) continue;

        if (std::abs(bay.outNormal.y) < 0.5f) {
            const f32 wMid = -0.5f * bay.totalThicknessM();
            const glm::vec3 pBL = bay.toWorld(0.0f,       0.0f,        wMid);
            const glm::vec3 pBR = bay.toWorld(bay.widthM, 0.0f,        wMid);
            const glm::vec3 pTL = bay.toWorld(0.0f,       bay.heightM, wMid);
            const glm::vec3 pTR = bay.toWorld(bay.widthM, bay.heightM, wMid);

            const bool isGrounded = (pBL.y <= m_baseY + 0.35f);
            const u8 storyBot = isGrounded ? 0u : static_cast<u8>(std::clamp(int(std::round((pBL.y - m_baseY) / 2.85f)), 1, 4));
            const u8 storyTop = static_cast<u8>(storyBot + 1u);

            const u32 nBL = findOrAddNode(pBL, storyBot, isGrounded);
            const u32 nBR = findOrAddNode(pBR, storyBot, isGrounded);
            const u32 nTL = findOrAddNode(pTL, storyTop, false);
            const u32 nTR = findOrAddNode(pTR, storyTop, false);

            const bool isRC = (bay.archetype == WallArchetype::ReinforcedConcreteWall);
            const StructuralMaterialModel mat = isRC ? StructuralMaterialModel::ReinforcedConcrete
                                                     : StructuralMaterialModel::DouglasFirTimber;
            const f32 E = isRC ? 28.0e9f : 11.0e9f;
            const f32 G = isRC ? 11.6e9f : 0.69e9f;
            const f32 rho = isRC ? 0.014f : 0.0f;

            // Opening area fraction reduces effective shear diaphragm & header stiffness realistically
            f32 openArea = 0.0f;
            for (const auto& op : bay.openings) {
                openArea += std::max(0.0f, op.uMax - op.uMin) * std::max(0.0f, op.vMax - op.vMin);
            }
            const f32 wallArea = std::max(0.5f, bay.widthM * bay.heightM);
            const f32 solidFrac = std::clamp(1.0f - openArea / wallArea, 0.25f, 1.0f);

            // Left & right tributary 16" OC stud-pack / RC vertical bearing columns (half bay width per edge column)
            const f32 halfBayStuds = std::max(2.5f, (bay.widthM * 0.5f) / 0.4064f);
            const f32 colW = isRC ? 0.26f : (halfBayStuds * 0.038f);
            const f32 colD = isRC ? 0.22f : (bay.archetype == WallArchetype::WoodFrameInterior2x4 ? 0.089f : 0.140f);
            addElement(nBL, nTL, bi, bay.bayId, StructuralElemRole::WallColumn, mat, colW * colD, colW, colD, E, G, rho);
            addElement(nBR, nTR, bi, bay.bayId, StructuralElemRole::WallColumn, mat, colW * colD, colW, colD, E, G, rho);

            // Top double-plate + 4x10 solid window/door header beam spanning across the bay
            const f32 hdrW = isRC ? 0.24f : 0.114f;
            const f32 hdrD = isRC ? 0.28f : 0.260f;
            addElement(nTL, nTR, bi, bay.bayId, StructuralElemRole::WallHeaderBeam, mat, hdrW * hdrD, hdrW, hdrD, E, G, rho);

            // Sill plate along non-grounded upper stories
            if (!isGrounded) {
                addElement(nBL, nBR, bi, bay.bayId, StructuralElemRole::WallHeaderBeam, mat,
                           hdrW * 0.18f, hdrW, 0.18f, E, G, rho);
            }

            // Diagonal in-plane OSB / stucco / RC shear diaphragm struts (X-braced equivalent panel)
            if (solidFrac > 0.35f) {
                const f32 braceArea = (isRC ? 0.028f : 0.0085f) * solidFrac;
                const StructuralMaterialModel sMat = isRC ? StructuralMaterialModel::ReinforcedConcrete
                                                          : StructuralMaterialModel::ShearDiaphragmOSB;
                const f32 sE = isRC ? 22.0e9f : 4.8e9f;
                addElement(nBL, nTR, bi, bay.bayId, StructuralElemRole::ShearBrace, sMat, braceArea, 0.06f, 0.14f, sE, sE * 0.35f, rho);
                addElement(nBR, nTL, bi, bay.bayId, StructuralElemRole::ShearBrace, sMat, braceArea, 0.06f, 0.14f, sE, sE * 0.35f, rho);
            }

            // Tributary gravity wall dead load (1.4 kN/m^2 wood-frame, 4.8 kN/m^2 RC) lumped equally to top nodes
            const f32 wallLoadN = wallArea * solidFrac * (isRC ? 4800.0f : 1400.0f);
            m_nodes[nTL].gravityForceN.y -= 0.5f * wallLoadN;
            m_nodes[nTR].gravityForceN.y -= 0.5f * wallLoadN;
        }
    }

    // 3. Assemble 2x10 Floor Joist Decks & connect their perimeter directly into surrounding wall top plates!
    for (u32 bi = 0; bi < m_totalBayCount; ++bi) {
        const auto& bay = blueprint.bays[bi];
        if (bay.archetype != WallArchetype::FloorJoistDeck) continue;

        const f32 yMid = 0.5f * (bay.boundsMin.y + bay.boundsMax.y);
        const u8 st = static_cast<u8>(std::clamp(int(std::round((yMid - m_baseY) / 2.85f)), 1, 4));
        const glm::vec3 c00(bay.boundsMin.x, yMid, bay.boundsMin.z);
        const glm::vec3 c10(bay.boundsMax.x, yMid, bay.boundsMin.z);
        const glm::vec3 c01(bay.boundsMin.x, yMid, bay.boundsMax.z);
        const glm::vec3 c11(bay.boundsMax.x, yMid, bay.boundsMax.z);

        const u32 n00 = findOrAddNode(c00, st, false);
        const u32 n10 = findOrAddNode(c10, st, false);
        const u32 n01 = findOrAddNode(c01, st, false);
        const u32 n11 = findOrAddNode(c11, st, false);

        // Tributary 16" OC 2x10 floor joist packs + composite 3/4" subfloor + interior girder band
        const f32 tileSpanX = std::max(1.0f, bay.boundsMax.x - bay.boundsMin.x);
        const f32 tileSpanZ = std::max(1.0f, bay.boundsMax.z - bay.boundsMin.z);
        const f32 jW = std::clamp(0.095f * std::max(tileSpanX, tileSpanZ), 0.22f, 0.44f);
        const f32 jD = 0.295f;
        const f32 E = 11.0e9f, G = 0.69e9f;
        addElement(n00, n10, bi, bay.bayId, StructuralElemRole::FloorJoist, StructuralMaterialModel::DouglasFirTimber, jW * jD, jW, jD, E, G);
        addElement(n01, n11, bi, bay.bayId, StructuralElemRole::FloorJoist, StructuralMaterialModel::DouglasFirTimber, jW * jD, jW, jD, E, G);
        addElement(n00, n01, bi, bay.bayId, StructuralElemRole::FloorJoist, StructuralMaterialModel::DouglasFirTimber, jW * jD, jW, jD, E, G);
        addElement(n10, n11, bi, bay.bayId, StructuralElemRole::FloorJoist, StructuralMaterialModel::DouglasFirTimber, jW * jD, jW, jD, E, G);
        // Subfloor diaphragm cross-bracing
        addElement(n00, n11, bi, bay.bayId, StructuralElemRole::ShearBrace, StructuralMaterialModel::ShearDiaphragmOSB, 0.014f, 0.10f, 0.14f, 5.5e9f, 1.8e9f);
        addElement(n10, n01, bi, bay.bayId, StructuralElemRole::ShearBrace, StructuralMaterialModel::ShearDiaphragmOSB, 0.014f, 0.10f, 0.14f, 5.5e9f, 1.8e9f);

        // Tie each floor deck corner into nearby perimeter wall top-plate nodes at the same floor elevation,
        // and add authentic interior mid-span bearing partition posts under deep interior floor nodes (> 2.5m from perimeter)!
        const std::array<u32, 4> corners = {n00, n10, n01, n11};
        for (u32 cn : corners) {
            const glm::vec3 cp = m_nodes[cn].pos;
            bool tiedToPerimeter = false;
            for (u32 other = 0; other < static_cast<u32>(m_nodes.size()); ++other) {
                if (other == cn) continue;
                const glm::vec3 dp = m_nodes[other].pos - cp;
                const f32 dXZ2 = dp.x * dp.x + dp.z * dp.z;
                if (std::abs(dp.y) <= 0.35f && dXZ2 > 0.04f && dXZ2 <= 2.35f * 2.35f) {
                    addElement(cn, other, bi, bay.bayId, StructuralElemRole::FloorJoist,
                               StructuralMaterialModel::DouglasFirTimber, jW * jD, jW, jD, E, G);
                    tiedToPerimeter = true;
                }
            }
            if (!tiedToPerimeter && cp.y > m_baseY + 1.5f) {
                // Interior hallway/partition 2x4 load-bearing post down to foundation slab (stops unrealistic whole-house collapse!)
                const u32 nPostBase = findOrAddNode({cp.x, m_baseY, cp.z}, 0u, true);
                addElement(nPostBase, cn, UINT32_MAX, 0u, StructuralElemRole::WallColumn,
                           StructuralMaterialModel::DouglasFirTimber, 0.14f * 0.14f, 0.14f, 0.14f, E, G);
            }
        }

        // Authentic California residential floor dead + sustained live load (2.6 kN/m^2)
        const f32 deckArea = std::max(0.5f, tileSpanX * tileSpanZ);
        const f32 deckLoadN = deckArea * 2600.0f;
        for (u32 cn : corners) m_nodes[cn].gravityForceN.y -= 0.25f * deckLoadN;
    }

    // 4. Synthesize Hip/Gable Roof Rafter Truss + Horizontal Attic Collar Ties + Coastal Roof Dead Load!
    std::vector<u32> eaveNodes;
    glm::vec3 eaveMin(1e9f), eaveMax(-1e9f);
    for (u32 i = 0; i < static_cast<u32>(m_nodes.size()); ++i) {
        if (!m_nodes[i].fixed && m_nodes[i].pos.y >= maxWallY - 0.35f) {
            eaveNodes.push_back(i);
            eaveMin = glm::min(eaveMin, m_nodes[i].pos);
            eaveMax = glm::max(eaveMax, m_nodes[i].pos);
        }
    }
    if (eaveNodes.size() >= 4u) {
        const f32 spanX = eaveMax.x - eaveMin.x;
        const f32 spanZ = eaveMax.z - eaveMin.z;
        const f32 ridgeH = std::clamp(0.24f * std::min(spanX, spanZ), 0.75f, 2.20f);
        const f32 cx = 0.5f * (eaveMin.x + eaveMax.x);
        const f32 cz = 0.5f * (eaveMin.z + eaveMax.z);
        const f32 roofLoadPerNodeN = (std::max(4.0f, spanX * spanZ) * 1650.0f) / static_cast<f32>(eaveNodes.size());

        // Two hip-roof ridge endpoints running along the longer plan axis
        glm::vec3 rA(cx, maxWallY + ridgeH, cz);
        glm::vec3 rB = rA;
        if (spanZ >= spanX && spanZ > 3.0f) {
            const f32 inset = std::min(spanX * 0.42f, spanZ * 0.28f);
            rA.z = eaveMin.z + inset;
            rB.z = eaveMax.z - inset;
        } else if (spanX > 3.0f) {
            const f32 inset = std::min(spanZ * 0.42f, spanX * 0.28f);
            rA.x = eaveMin.x + inset;
            rB.x = eaveMax.x - inset;
        }
        const u8 roofStory = static_cast<u8>(std::clamp(int(std::round((maxWallY - m_baseY) / 2.85f)) + 1, 1, 5));
        const u32 nRidgeA = findOrAddNode(rA, roofStory, false);
        const u32 nRidgeB = (glm::distance(rA, rB) > 0.45f) ? findOrAddNode(rB, roofStory, false) : nRidgeA;
        if (nRidgeA != nRidgeB) {
            addElement(nRidgeA, nRidgeB, UINT32_MAX, 0u, StructuralElemRole::RoofRafter,
                       StructuralMaterialModel::DouglasFirTimber, 0.16f * 0.28f, 0.16f, 0.28f, 11.0e9f, 0.69e9f);
        }
        // Horizontal attic ceiling-joist / collar-tie ring center node preventing outward rafter spread on 2F walls!
        const u32 nAtticA = findOrAddNode({rA.x, maxWallY, rA.z}, static_cast<u8>(std::max<int>(1, int(roofStory) - 1)), false);
        const u32 nAtticB = (nRidgeA != nRidgeB)
            ? findOrAddNode({rB.x, maxWallY, rB.z}, static_cast<u8>(std::max<int>(1, int(roofStory) - 1)), false)
            : nAtticA;
        addElement(nAtticA, nRidgeA, UINT32_MAX, 0u, StructuralElemRole::RoofRafter,
                   StructuralMaterialModel::DouglasFirTimber, 0.14f * 0.14f, 0.14f, 0.14f, 11.0e9f, 0.69e9f);
        if (nAtticB != nAtticA) {
            addElement(nAtticB, nRidgeB, UINT32_MAX, 0u, StructuralElemRole::RoofRafter,
                       StructuralMaterialModel::DouglasFirTimber, 0.14f * 0.14f, 0.14f, 0.14f, 11.0e9f, 0.69e9f);
            addElement(nAtticA, nAtticB, UINT32_MAX, 0u, StructuralElemRole::RoofRafter,
                       StructuralMaterialModel::DouglasFirTimber, 0.18f * 0.24f, 0.18f, 0.24f, 11.0e9f, 0.69e9f);
        }
        for (u32 en : eaveNodes) {
            const bool closerA = (glm::distance(m_nodes[en].pos, m_nodes[nRidgeA].pos) <=
                                  glm::distance(m_nodes[en].pos, m_nodes[nRidgeB].pos));
            const u32 targetRidge = closerA ? nRidgeA : nRidgeB;
            const u32 targetAttic = closerA ? nAtticA : nAtticB;
            // Tributary 2x8 hip/common rafter pack + horizontal attic collar tie resisting outward thrust!
            addElement(en, targetRidge, UINT32_MAX, 0u, StructuralElemRole::RoofRafter,
                       StructuralMaterialModel::DouglasFirTimber, 0.18f * 0.235f, 0.18f, 0.235f, 11.0e9f, 0.69e9f);
            addElement(en, targetAttic, UINT32_MAX, 0u, StructuralElemRole::RoofRafter,
                       StructuralMaterialModel::DouglasFirTimber, 0.18f * 0.235f, 0.18f, 0.235f, 11.0e9f, 0.69e9f);
            m_nodes[en].gravityForceN.y -= roofLoadPerNodeN * 0.65f;
            m_nodes[targetRidge].gravityForceN.y -= roofLoadPerNodeN * 0.35f;
        }
    }
}

bool BuildingStructuralSolver::applyBayDamage(u32 bayIdx, f32 addDamage01, bool severVerticalSupport) {
    if (bayIdx >= m_bayToElements.size() || addDamage01 <= 0.0f) return false;
    bool changed = false;
    for (u32 ei : m_bayToElements[bayIdx]) {
        auto& el = m_elements[ei];
        if (el.failed) continue;
        const f32 prevD = el.damage01;
        el.damage01 = std::clamp(el.damage01 + addDamage01, 0.0f, 1.0f);
        if (el.damage01 >= 0.85f || (severVerticalSupport && (el.role == StructuralElemRole::WallColumn || el.role == StructuralElemRole::ShearBrace))) {
            el.damage01 = 1.0f;
            el.failed = true;
            el.utilization = std::max(el.utilization, 1.25f);
        }
        changed |= (el.damage01 > prevD + 1e-4f) || el.failed;
    }
    return changed;
}

u32 BuildingStructuralSolver::applyWorldImpactDamage(glm::vec3 worldPos, f32 radiusM, f32 damageAmount01, bool severCore) {
    u32 affected = 0u;
    const f32 r2 = std::max(0.25f, radiusM) * std::max(0.25f, radiusM);
    for (auto& el : m_elements) {
        if (el.failed) continue;
        const glm::vec3 a = m_nodes[el.nodeA].pos;
        const glm::vec3 b = m_nodes[el.nodeB].pos;
        const glm::vec3 ab = b - a;
        const f32 len2 = std::max(1e-6f, glm::dot(ab, ab));
        const f32 t = std::clamp(glm::dot(worldPos - a, ab) / len2, 0.0f, 1.0f);
        const glm::vec3 cp = a + ab * t;
        const glm::vec3 d = worldPos - cp;
        const f32 d2 = glm::dot(d, d);
        if (d2 > r2) continue;

        const f32 falloff = 1.0f - std::sqrt(d2) / std::max(0.25f, radiusM);
        const f32 add = damageAmount01 * (0.45f + 0.55f * falloff);
        el.damage01 = std::clamp(el.damage01 + add, 0.0f, 1.0f);
        if (el.damage01 >= 0.85f || (severCore && falloff > 0.25f)) {
            el.damage01 = 1.0f;
            el.failed = true;
            el.utilization = std::max(el.utilization, 1.35f);
        }
        ++affected;
    }
    return affected;
}

void BuildingStructuralSolver::markElementFailed(u32 elemIdx) {
    if (elemIdx >= m_elements.size()) return;
    m_elements[elemIdx].damage01 = 1.0f;
    m_elements[elemIdx].failed = true;
    m_elements[elemIdx].utilization = std::max(m_elements[elemIdx].utilization, 1.25f);
}

// =============================================================================
// ANISOTROPIC MATERIAL FAILURE ENVELOPES
// =============================================================================

MaterialEvalResult BuildingStructuralSolver::evaluateDouglasFirTimber(
    f32 axialN, f32 shearY, f32 shearZ, f32 momentY, f32 momentZ,
    f32 areaM2, f32 widthM, f32 depthM, f32 lengthM, f32 iyM4, f32 izM4, f32 capacityScale,
    bool nailedPlatformColumn) {
    MaterialEvalResult r{};
    const f32 cap = std::max(0.08f, capacityScale);
    const f32 A = std::max(1e-5f, areaM2);
    const f32 sy = std::max(1e-6f, (depthM * widthM * widthM) / 6.0f);
    const f32 sz = std::max(1e-6f, (widthM * depthM * depthM) / 6.0f);

    // Douglas Fir-Larch No. 2 anisotropic strengths (Pa)
    constexpr f32 fcPar  = 26.0e6f; // Parallel-to-grain compression
    // Platform-framed vertical stud walls are end-nailed to top/sill plates (~0.65 MPa pullout),
    // so an unsupported 2F wall cannot hang suspended upside-down from roof rafters in tension!
    const f32 ftPar      = nailedPlatformColumn ? 0.65e6f : 18.0e6f;
    constexpr f32 ftPerp = 2.2e6f;  // Weak perpendicular-to-grain tension (splitting)
    constexpr f32 fvLon  = 3.2e6f;  // Longitudinal horizontal shear
    constexpr f32 fbBend = 22.0e6f; // Extreme fiber bending

    // Euler slenderness buckling knockdown (NDS C_p) for compression columns
    const f32 iMin = std::min(iyM4, izM4);
    const f32 E = 11.0e9f;
    const f32 pEuler = (kPi * kPi * E * iMin) / std::max(0.04f, lengthM * lengthM);
    const f32 fEuler = pEuler / A;
    const f32 fcEff = (fcPar * fEuler) / std::max(1.0f, fcPar + fEuler); // Smooth Rankine-Gordon buckling curve

    const f32 sigmaAxial = axialN / A; // +tension, -compression
    const f32 axialRatio = (sigmaAxial >= 0.0f)
        ? (sigmaAxial / (ftPar * cap))
        : (std::abs(sigmaAxial) / (fcEff * cap));

    const f32 sigmaBend = std::abs(momentZ) / sz + std::abs(momentY) / sy;
    const f32 bendRatio = sigmaBend / (fbBend * cap);

    // Rectangular section peak parabolic shear tau = 1.5 * V / A
    const f32 vMag = std::hypot(shearY, shearZ);
    const f32 tauMax = 1.5f * vMag / A;
    const f32 shearRatio = tauMax / (fvLon * cap);

    // Hankinson oblique bearing / cross-grain tension splitting check (induced by end shear + bending)
    const f32 sigmaPerp = 0.65f * tauMax;
    const f32 perpRatio = sigmaPerp / (ftPerp * cap);
    r.grainSplit = (perpRatio >= 1.0f || shearRatio >= 1.0f);

    // Norris anisotropic quadratic interaction envelope
    const f32 norris = std::sqrt(axialRatio * axialRatio + bendRatio * bendRatio + shearRatio * shearRatio);
    r.utilization = std::max(norris, perpRatio);
    return r;
}

MaterialEvalResult BuildingStructuralSolver::evaluateReinforcedConcrete(
    f32 axialN, f32 shearY, f32 shearZ, f32 momentY, f32 momentZ,
    f32 areaM2, f32 widthM, f32 depthM, f32 rebarRatio, f32 prevHingeRad, f32 capacityScale) {
    MaterialEvalResult r{};
    const f32 cap = std::max(0.08f, capacityScale);
    const f32 A = std::max(1e-4f, areaM2);
    const f32 sy = std::max(1e-6f, (depthM * widthM * widthM) / 6.0f);
    const f32 sz = std::max(1e-6f, (widthM * depthM * depthM) / 6.0f);

    // Type I/II RC concrete + Grade 60 (#5) deformed steel rebar
    constexpr f32 fcPrime = 30.0e6f;  // 30 MPa concrete compression
    constexpr f32 ftPrime = 3.0e6f;   // 3.0 MPa Mohr-Coulomb brittle tension cutoff
    constexpr f32 fySteel = 420.0e6f; // 420 MPa Von Mises steel yield
    constexpr f32 fuSteel = 620.0e6f; // 620 MPa ultimate tensile rupture
    constexpr f32 kMaxHingeRad = 0.785398f; // 45 deg plastic hinge ultimate rotation

    const f32 sigmaAxial = axialN / A; // +tension, -compression
    const f32 sigmaBend = std::abs(momentZ) / sz + std::abs(momentY) / sy;
    const f32 sigmaTensileExtreme = sigmaAxial + sigmaBend;
    const f32 sigmaCompExtreme    = std::max(0.0f, -sigmaAxial + sigmaBend);

    const f32 compUtil = sigmaCompExtreme / (fcPrime * cap);

    // 1. Concrete Mohr-Coulomb tension cutoff -> cover spalls and transfers 100% of tension to embedded #5 steel rebar!
    f32 steelUtil = 0.0f;
    r.plasticHingeRad = prevHingeRad;
    if (sigmaTensileExtreme > ftPrime * cap) {
        r.concreteSpalled = true;
        const f32 rho = std::max(0.004f, rebarRatio);
        const f32 aSteel = std::max(1e-5f, rho * A);
        const f32 leverArm = std::max(0.04f, 0.85f * std::max(widthM, depthM));
        const f32 momentMag = std::hypot(momentY, momentZ);
        const f32 tensionSteelN = std::max(0.0f, axialN) + momentMag / leverArm;
        const f32 shearSteelN   = std::hypot(shearY, shearZ);

        const f32 sigmaS = tensionSteelN / aSteel;
        const f32 tauS   = shearSteelN / aSteel;
        // Von Mises equivalent stress in #5 deformed rebar
        const f32 sigmaVM = std::sqrt(sigmaS * sigmaS + 3.0f * tauS * tauS);

        if (sigmaVM >= fySteel * cap) {
            r.rebarYielding = true;
            // Elasto-plastic bilinear hardening progression from f_y (420 MPa) to f_u (620 MPa)
            const f32 hardenFrac = std::clamp((sigmaVM - fySteel * cap) / std::max(1.0f, (fuSteel - fySteel) * cap), 0.0f, 1.5f);
            r.plasticHingeRad = std::max(prevHingeRad, hardenFrac * kMaxHingeRad);
            // While rebar is plastically yielding (between f_y and f_u / < 45 deg), utilization ramps 0.86..1.00+
            steelUtil = 0.86f + 0.14f * std::max(hardenFrac, r.plasticHingeRad / kMaxHingeRad);
        } else {
            // Cracked concrete held safely by elastic rebar (0.50..0.85 utilization)
            steelUtil = 0.50f + 0.35f * (sigmaVM / std::max(1.0f, fySteel * cap));
        }
    } else {
        steelUtil = std::max(0.0f, sigmaTensileExtreme) / std::max(1.0f, ftPrime * cap) * 0.50f;
    }

    r.utilization = std::max(compUtil, steelUtil);
    return r;
}

// =============================================================================
// CSR SPARSE 3D TIMOSHENKO DIRECT STIFFNESS METHOD (DSM) SOLVER
// =============================================================================

StructuralSolveResult BuildingStructuralSolver::solve() const {
    const auto t0 = std::chrono::steady_clock::now();
    StructuralSolveResult res{};
    res.buildingIdx = m_buildingIdx;

    const u32 nNodes = static_cast<u32>(m_nodes.size());
    const u32 nElems = static_cast<u32>(m_elements.size());
    res.elementUtilization.assign(nElems, 0.0f);
    res.nodeDisplacements.assign(nNodes, glm::vec3(0.0f));
    res.nodeDetached.assign(nNodes, false);
    if (nNodes == 0u || nElems == 0u) return res;

    // 1. Union-Find Kinematic Mechanism / Floating-Island Detector (ZERO floating severed walls!)
    UnionFind uf(nNodes);
    for (const auto& el : m_elements) {
        if (!el.failed && el.damage01 < 0.98f) {
            uf.unite(el.nodeA, el.nodeB);
        }
    }
    std::vector<bool> compGrounded(nNodes, false);
    for (u32 i = 0; i < nNodes; ++i) {
        if (m_nodes[i].fixed) compGrounded[uf.find(i)] = true;
    }
    for (u32 i = 0; i < nNodes; ++i) {
        res.nodeDetached[i] = !compGrounded[uf.find(i)];
    }

    // 2. Map free, grounded nodes to compact 6-DOF solver indices
    std::vector<i32> nodeToFree(nNodes, -1);
    u32 nFreeNodes = 0u;
    for (u32 i = 0; i < nNodes; ++i) {
        if (!m_nodes[i].fixed && !res.nodeDetached[i]) {
            nodeToFree[i] = static_cast<i32>(nFreeNodes++);
        }
    }
    const u32 nDof = nFreeNodes * 6u;
    res.dofCount = nDof;

    // 3. Build block-sparse adjacency over free nodes & assemble exact CSR matrix K + RHS force vector F
    std::vector<double> uFree(nDof, 0.0);
    if (nDof > 0u) {
        std::vector<std::vector<u32>> nodeAdj(nFreeNodes);
        for (u32 fn = 0; fn < nFreeNodes; ++fn) nodeAdj[fn].push_back(fn);
        for (const auto& el : m_elements) {
            if (el.failed || el.damage01 >= 0.98f) continue;
            const i32 fa = nodeToFree[el.nodeA];
            const i32 fb = nodeToFree[el.nodeB];
            if (fa >= 0 && fb >= 0) {
                nodeAdj[fa].push_back(static_cast<u32>(fb));
                nodeAdj[fb].push_back(static_cast<u32>(fa));
            }
        }
        for (auto& adj : nodeAdj) {
            std::sort(adj.begin(), adj.end());
            adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
        }

        // Build CSR structure (each free node adjacency entry is a dense 6x6 block -> super cache-friendly!)
        std::vector<u32> rowPtr(nDof + 1u, 0u);
        for (u32 fn = 0; fn < nFreeNodes; ++fn) {
            const u32 rowNnz = static_cast<u32>(nodeAdj[fn].size()) * 6u;
            for (u32 d = 0; d < 6u; ++d) {
                rowPtr[fn * 6u + d + 1u] = rowPtr[fn * 6u + d] + rowNnz;
            }
        }
        const u32 totalNnz = rowPtr[nDof];
        std::vector<u32> colIdx(totalNnz, 0u);
        std::vector<double> vals(totalNnz, 0.0);
        for (u32 fn = 0; fn < nFreeNodes; ++fn) {
            for (u32 d = 0; d < 6u; ++d) {
                u32 cursor = rowPtr[fn * 6u + d];
                for (u32 nb : nodeAdj[fn]) {
                    for (u32 nd = 0; nd < 6u; ++nd) {
                        colIdx[cursor++] = nb * 6u + nd;
                    }
                }
            }
        }

        auto addBlock6x6 = [&](u32 rowFn, u32 colFn, const double Kglob[12][12], int blkR, int blkC) {
            const auto& adj = nodeAdj[rowFn];
            const auto it = std::lower_bound(adj.begin(), adj.end(), colFn);
            if (it == adj.end() || *it != colFn) return;
            const u32 blkOffset = static_cast<u32>(it - adj.begin()) * 6u;
            for (int i = 0; i < 6; ++i) {
                const u32 base = rowPtr[rowFn * 6u + static_cast<u32>(i)] + blkOffset;
                for (int j = 0; j < 6; ++j) {
                    vals[base + static_cast<u32>(j)] += Kglob[blkR * 6 + i][blkC * 6 + j];
                }
            }
        };

        // Scatter all active Timoshenko beam & shear diaphragm stiffness matrices into CSR
        for (const auto& el : m_elements) {
            if (el.failed || el.damage01 >= 0.98f) continue;
            const i32 fa = nodeToFree[el.nodeA];
            const i32 fb = nodeToFree[el.nodeB];
            if (fa < 0 && fb < 0) continue;

            glm::vec3 eX, eY, eZ;
            f32 len = 0.0f;
            buildElementAxes(m_nodes[el.nodeA].pos, m_nodes[el.nodeB].pos, eX, eY, eZ, len);

            // Damaged or plastically yielding elements soften realistically before rupture
            f64 stiffScale = std::max(0.05, 1.0 - 0.85 * static_cast<f64>(el.damage01));
            if (el.concreteSpalled) stiffScale *= 0.45;
            if (el.rebarYielding)   stiffScale *= 0.20;

            double Kloc[12][12], Kglob[12][12];
            computeLocalTimoshenko12x12(el, static_cast<f64>(len), stiffScale, Kloc);
            rotateStiffnessToGlobal(Kloc, eX, eY, eZ, Kglob);

            if (fa >= 0) addBlock6x6(static_cast<u32>(fa), static_cast<u32>(fa), Kglob, 0, 0);
            if (fb >= 0) addBlock6x6(static_cast<u32>(fb), static_cast<u32>(fb), Kglob, 1, 1);
            if (fa >= 0 && fb >= 0) {
                addBlock6x6(static_cast<u32>(fa), static_cast<u32>(fb), Kglob, 0, 1);
                addBlock6x6(static_cast<u32>(fb), static_cast<u32>(fa), Kglob, 1, 0);
            }
        }

        // Weak Tikhonov regularization k_reg = 1e-4 * k_diag (prevents singular hinges from producing NaN/Inf!)
        // + exact 6x6 Block-Jacobi diagonal inverse preconditioner!
        struct Block6 { double m[6][6]; };
        std::vector<Block6> invDiag(nFreeNodes);
        for (u32 fn = 0; fn < nFreeNodes; ++fn) {
            const auto& adj = nodeAdj[fn];
            const u32 diagBlkOff = static_cast<u32>(std::lower_bound(adj.begin(), adj.end(), fn) - adj.begin()) * 6u;
            double D[6][6]{};
            for (int i = 0; i < 6; ++i) {
                const u32 base = rowPtr[fn * 6u + static_cast<u32>(i)] + diagBlkOff;
                const double kDiag = std::max(10.0, std::abs(vals[base + static_cast<u32>(i)]));
                vals[base + static_cast<u32>(i)] += 1.0e-4 * kDiag;
                for (int j = 0; j < 6; ++j) D[i][j] = vals[base + static_cast<u32>(j)];
            }
            if (!invert6x6(D, invDiag[fn].m)) {
                for (int i = 0; i < 6; ++i)
                    for (int j = 0; j < 6; ++j)
                        invDiag[fn].m[i][j] = (i == j) ? (1.0 / std::max(1.0, std::abs(D[i][i]))) : 0.0;
            }
        }

        // Assemble global gravity load vector F
        std::vector<double> F(nDof, 0.0);
        for (u32 i = 0; i < nNodes; ++i) {
            const i32 fn = nodeToFree[i];
            if (fn < 0) continue;
            F[fn * 6 + 0] = static_cast<double>(m_nodes[i].gravityForceN.x);
            F[fn * 6 + 1] = static_cast<double>(m_nodes[i].gravityForceN.y);
            F[fn * 6 + 2] = static_cast<double>(m_nodes[i].gravityForceN.z);
        }

        // CSR Block-Jacobi Preconditioned Conjugate Gradient (PCG)
        auto applyM = [&](const std::vector<double>& r, std::vector<double>& z) {
            for (u32 fn = 0; fn < nFreeNodes; ++fn) {
                const u32 o = fn * 6u;
                const auto& inv = invDiag[fn].m;
                for (int i = 0; i < 6; ++i) {
                    z[o + i] = inv[i][0] * r[o + 0] + inv[i][1] * r[o + 1] + inv[i][2] * r[o + 2]
                             + inv[i][3] * r[o + 3] + inv[i][4] * r[o + 4] + inv[i][5] * r[o + 5];
                }
            }
        };
        auto csrMatVec = [&](const std::vector<double>& x, std::vector<double>& y) {
            for (u32 r = 0; r < nDof; ++r) {
                double sum = 0.0;
                for (u32 k = rowPtr[r]; k < rowPtr[r + 1u]; ++k) sum += vals[k] * x[colIdx[k]];
                y[r] = sum;
            }
        };
        auto dotVec = [](const std::vector<double>& a, const std::vector<double>& b) -> double {
            double s = 0.0;
            for (std::size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
            return s;
        };

        std::vector<double> r = F;
        std::vector<double> z(nDof, 0.0), p(nDof, 0.0), Ap(nDof, 0.0);
        applyM(r, z);
        p = z;
        double rzOld = dotVec(r, z);
        const double bNorm = std::sqrt(std::max(1e-20, dotVec(F, F)));
        const double tol = 1e-5 * bNorm;
        const u32 maxIter = std::min<u32>(320u, std::max<u32>(80u, nDof));

        for (u32 it = 0; it < maxIter; ++it) {
            res.pcgIterations = it + 1u;
            csrMatVec(p, Ap);
            const double pAp = dotVec(p, Ap);
            if (pAp <= 1e-24 || !std::isfinite(pAp)) break;
            const double alpha = rzOld / pAp;
            for (u32 i = 0; i < nDof; ++i) {
                uFree[i] += alpha * p[i];
                r[i]     -= alpha * Ap[i];
            }
            const double rNorm = std::sqrt(std::max(0.0, dotVec(r, r)));
            if (rNorm <= tol) { res.converged = true; break; }
            applyM(r, z);
            const double rzNew = dotVec(r, z);
            if (std::abs(rzOld) < 1e-30 || !std::isfinite(rzNew)) break;
            const double beta = rzNew / rzOld;
            for (u32 i = 0; i < nDof; ++i) p[i] = z[i] + beta * p[i];
            rzOld = rzNew;
        }

        // Write nodal displacements (clamped to physically bounded finite values)
        for (u32 i = 0; i < nNodes; ++i) {
            const i32 fn = nodeToFree[i];
            if (fn < 0) continue;
            glm::vec3 d(static_cast<f32>(uFree[fn * 6 + 0]),
                        static_cast<f32>(uFree[fn * 6 + 1]),
                        static_cast<f32>(uFree[fn * 6 + 2]));
            if (!std::isfinite(d.x) || !std::isfinite(d.y) || !std::isfinite(d.z)) d = glm::vec3(0.0f);
            d = glm::clamp(d, glm::vec3(-1.5f), glm::vec3(1.5f));
            res.nodeDisplacements[i] = d;
            res.maxSagM = std::max(res.maxSagM, std::max(0.0f, -d.y));
        }
    }

    // 4. Recover exact local element internal forces (N, Vy, Vz, T, My, Mz) & evaluate Anisotropic Failure Envelopes!
    auto getNodalU6 = [&](u32 nodeIdx, double out6[6]) {
        const i32 fn = nodeToFree[nodeIdx];
        if (fn < 0) {
            for (int k = 0; k < 6; ++k) out6[k] = 0.0;
        } else {
            for (int k = 0; k < 6; ++k) out6[k] = uFree[fn * 6 + k];
        }
    };

    for (u32 ei = 0; ei < nElems; ++ei) {
        const auto& el = m_elements[ei];
        if (el.failed) {
            res.elementUtilization[ei] = 1.25f;
            continue;
        }
        // Any element attached to a kinematic mechanism (detached from foundation) fails immediately!
        if (res.nodeDetached[el.nodeA] || res.nodeDetached[el.nodeB]) {
            res.elementUtilization[ei] = 2.0f;
            res.newlyFailedElements.push_back(ei);
            res.maxUtilization = std::max(res.maxUtilization, 2.0f);
            continue;
        }

        glm::vec3 eX, eY, eZ;
        f32 len = 0.0f;
        buildElementAxes(m_nodes[el.nodeA].pos, m_nodes[el.nodeB].pos, eX, eY, eZ, len);

        double uA[6], uB[6], uLoc[12]{};
        getNodalU6(el.nodeA, uA);
        getNodalU6(el.nodeB, uB);
        auto rotVec = [&](const double g[3], double l[3]) {
            l[0] = eX.x * g[0] + eX.y * g[1] + eX.z * g[2];
            l[1] = eY.x * g[0] + eY.y * g[1] + eY.z * g[2];
            l[2] = eZ.x * g[0] + eZ.y * g[1] + eZ.z * g[2];
        };
        rotVec(uA + 0, uLoc + 0); rotVec(uA + 3, uLoc + 3);
        rotVec(uB + 0, uLoc + 6); rotVec(uB + 3, uLoc + 9);

        f64 stiffScale = std::max(0.05, 1.0 - 0.85 * static_cast<f64>(el.damage01));
        if (el.concreteSpalled) stiffScale *= 0.45;
        if (el.rebarYielding)   stiffScale *= 0.20;

        double Kloc[12][12];
        computeLocalTimoshenko12x12(el, static_cast<f64>(len), stiffScale, Kloc);
        double fLoc[12]{};
        for (int r = 0; r < 12; ++r) {
            double s = 0.0;
            for (int c = 0; c < 12; ++c) s += Kloc[r][c] * uLoc[c];
            fLoc[r] = s;
        }

        // Standard beam internal forces: axial (+tension = fLoc[6]), shears, end peak bending moments
        const f32 axialN = static_cast<f32>(fLoc[6]);
        const f32 shearY = static_cast<f32>(std::max(std::abs(fLoc[1]), std::abs(fLoc[7])));
        const f32 shearZ = static_cast<f32>(std::max(std::abs(fLoc[2]), std::abs(fLoc[8])));
        const f32 momY   = static_cast<f32>(std::max(std::abs(fLoc[4]), std::abs(fLoc[10])));
        const f32 momZ   = static_cast<f32>(std::max(std::abs(fLoc[5]), std::abs(fLoc[11])));
        const f32 capScale = std::max(0.10f, 1.0f - 0.90f * el.damage01);

        MaterialEvalResult ev{};
        if (el.matModel == StructuralMaterialModel::ReinforcedConcrete) {
            ev = evaluateReinforcedConcrete(axialN, shearY, shearZ, momY, momZ,
                                            el.areaM2, el.sectionWidthM, el.sectionDepthM,
                                            el.rebarRatio, el.plasticHingeRad, capScale);
        } else if (el.matModel == StructuralMaterialModel::ShearDiaphragmOSB) {
            // Real IBC Table 2306.3 nailed 15/32" OSB shear wall ultimate capacity (~7.6 kN/m -> ~12 kN per bay diagonal strut)
            const f32 vCap = std::max(6000.0f, el.areaM2 * 1.45e6f) * capScale;
            ev.utilization = std::abs(axialN) / vCap;
        } else {
            ev = evaluateDouglasFirTimber(axialN, shearY, shearZ, momY, momZ,
                                          el.areaM2, el.sectionWidthM, el.sectionDepthM, len,
                                          el.iyM4, el.izM4, capScale,
                                          el.role == StructuralElemRole::WallColumn);
        }

        res.elementUtilization[ei] = ev.utilization;
        res.maxUtilization = std::max(res.maxUtilization, ev.utilization);

        if (ev.concreteSpalled && !el.concreteSpalled) {
            res.newlySpalledRcElements.push_back(ei);
        }
        if (ev.utilization >= 1.0f) {
            res.newlyFailedElements.push_back(ei);
        } else if (ev.utilization >= 0.80f && !el.warnedGroan) {
            res.newlyGroaningElements.push_back(ei);
        }
    }

    // 5. Identify completely detached bays (all active elements failed OR nodes detached -> zero floating walls!)
    for (u32 bi = 0; bi < m_totalBayCount; ++bi) {
        const auto& elems = m_bayToElements[bi];
        if (elems.empty()) continue;
        bool hasAnyGroundedActive = false;
        for (u32 ei : elems) {
            const auto& el = m_elements[ei];
            const bool failsNow = (res.elementUtilization[ei] >= 1.0f);
            if (!el.failed && !failsNow && !res.nodeDetached[el.nodeA] && !res.nodeDetached[el.nodeB]) {
                hasAnyGroundedActive = true;
                break;
            }
        }
        if (!hasAnyGroundedActive) {
            res.detachedBayIndices.push_back(bi);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    res.solveMs = std::chrono::duration<f32, std::milli>(t1 - t0).count();
    return res;
}

void BuildingStructuralSolver::commitResult(const StructuralSolveResult& res) {
    const std::size_t nNodes = std::min(m_nodes.size(), res.nodeDisplacements.size());
    for (std::size_t i = 0; i < nNodes; ++i) {
        m_nodes[i].dispM = res.nodeDisplacements[i];
        if (i < res.nodeDetached.size()) m_nodes[i].detached = res.nodeDetached[i];
    }
    const std::size_t nElems = std::min(m_elements.size(), res.elementUtilization.size());
    for (std::size_t i = 0; i < nElems; ++i) {
        m_elements[i].utilization = res.elementUtilization[i];
    }
    for (u32 ei : res.newlyGroaningElements) {
        if (ei < m_elements.size()) m_elements[ei].warnedGroan = true;
    }
    for (u32 ei : res.newlySpalledRcElements) {
        if (ei < m_elements.size()) {
            m_elements[ei].concreteSpalled = true;
            m_elements[ei].rebarYielding = true;
        }
    }
    for (u32 ei : res.newlyFailedElements) {
        if (ei < m_elements.size()) {
            m_elements[ei].failed = true;
            m_elements[ei].damage01 = 1.0f;
        }
    }
}

} // namespace aether
