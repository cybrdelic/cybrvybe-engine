#include "gameplay/bay_carver.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <unordered_map>

namespace aether::bay_carver {
namespace {

constexpr f32 kPi = 3.14159265358979323846f;

f32 carveRand(u32& rng) {
    rng = rng * 1664525u + 1013904223u;
    return static_cast<f32>((rng >> 8) & 0xFFFFu) * (1.0f / 65535.0f);
}

void buildLocalBasis(glm::vec3 n, glm::vec3& u, glm::vec3& v) {
    const glm::vec3 ref = (std::abs(n.y) < 0.92f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    u = glm::normalize(glm::cross(ref, n));
    v = glm::normalize(glm::cross(n, u));
}

struct CutPrism {
    struct Plane { glm::vec3 n; f32 d; };
    std::array<Plane, 18> planes{};
    glm::vec3 n{0.0f, 0.0f, 1.0f};
    glm::vec3 uAxis{1.0f, 0.0f, 0.0f};
    glm::vec3 vAxis{0.0f, 1.0f, 0.0f};
    int sides = 14;
    int nPlanes = 16;
    f32 skinThick = 0.024f;
    f32 backSlab = 0.06f;
    f32 cullR2 = 1.0f;

    f32 dist(const VertexGPU& v, int k) const {
        return glm::dot(planes[k].n, v.position) - planes[k].d;
    }
};

// Exact Möller-Trumbore ray-triangle hit for back-face wall thickness probing (works on 13m low-poly interior drywall quads!)
bool rayHitTriDistance(const glm::vec3& ro, const glm::vec3& rd,
                       const glm::vec3& p0, const glm::vec3& p1, const glm::vec3& p2, f32& outT) {
    const glm::vec3 e1 = p1 - p0;
    const glm::vec3 e2 = p2 - p0;
    const glm::vec3 h = glm::cross(rd, e2);
    const f32 det = glm::dot(e1, h);
    if (std::abs(det) < 1e-8f) return false;
    const f32 invDet = 1.0f / det;
    const glm::vec3 s = ro - p0;
    const f32 u = invDet * glm::dot(s, h);
    if (u < -1e-4f || u > 1.0001f) return false;
    const glm::vec3 q = glm::cross(s, e1);
    const f32 v = invDet * glm::dot(rd, q);
    if (v < -1e-4f || u + v > 1.0001f) return false;
    const f32 t = invDet * glm::dot(e2, q);
    if (t <= 0.0f) return false;
    outT = t;
    return true;
}

f32 hashPosNoise(const glm::vec3& p) {
    const f32 s = std::sin(p.x * 127.1f + p.y * 311.7f + p.z * 74.7f) * 43758.5453f;
    return s - std::floor(s);
}

CutPrism buildCutPrism(const CarveParams& params, f32 measuredPanelThickM = 0.0f) {
    CutPrism cp{};
    cp.n = glm::normalize(params.normal);
    buildLocalBasis(cp.n, cp.uAxis, cp.vAxis);

    const bool isMasonry = (params.substance == structure::Substance::masonry ||
                            params.substance == structure::Substance::concrete ||
                            params.substance == structure::Substance::pavement);
    const bool isTimber  = (params.substance == structure::Substance::timber);
    cp.sides = isMasonry ? 12 : 14;
    const f32 aspectU = isTimber ? 0.56f : 1.0f;
    const f32 aspectV = isTimber ? 1.46f : 1.0f;

    u32 rng = params.seed ^ static_cast<u32>(std::llround(params.point.x * 131.0f)) ^
              (static_cast<u32>(std::llround(params.point.y * 257.0f)) << 7u) ^
              (static_cast<u32>(std::llround(params.point.z * 521.0f)) << 13u);

    const f32 angleOffset = carveRand(rng) * 2.0f * kPi;
    const f32 lobePhase2  = carveRand(rng) * 2.0f * kPi;
    const f32 lobePhase3  = carveRand(rng) * 2.0f * kPi;
    for (int i = 0; i < cp.sides; ++i) {
        const f32 baseA = angleOffset + (static_cast<f32>(i) / static_cast<f32>(cp.sides)) * 2.0f * kPi;
        const f32 a = baseA + (carveRand(rng) - 0.5f) * 0.14f;
        // Multi-harmonic organic fracture contour: elliptical lobe + triangular chip + crisp random jaggedness!
        const f32 harmonic = 1.0f + 0.11f * std::sin(a * 2.0f + lobePhase2) + 0.09f * std::cos(a * 3.0f + lobePhase3);
        const f32 jag = std::clamp(harmonic * (0.80f + 0.36f * carveRand(rng)), 0.72f, 1.28f);
        const glm::vec2 dir2(std::cos(a) / aspectU, std::sin(a) / aspectV);
        const glm::vec3 pn = glm::normalize(cp.uAxis * dir2.x + cp.vAxis * dir2.y);
        const f32 r = params.radiusM * jag * ((std::abs(dir2.x) * aspectU + std::abs(dir2.y) * aspectV) /
                      std::max(0.01f, std::abs(dir2.x) + std::abs(dir2.y)));
        cp.planes[i] = {pn, glm::dot(pn, params.point) + r};
    }

    cp.skinThick = std::clamp(params.skinThicknessM, 0.012f, 0.048f);
    const f32 frontPad = 0.035f;
    cp.backSlab = params.punchThrough
        ? std::max(cp.skinThick + 0.025f, std::min(params.maxPenDepthM, cp.skinThick * 1.65f + 0.03f))
        : std::min(params.maxPenDepthM, cp.skinThick);
    // If punching through a closed 2-sided drywall/partition box (e.g. 8-14cm interior wall), open BOTH skins cleanly!
    if (params.punchThrough && measuredPanelThickM >= 0.022f && measuredPanelThickM <= 0.20f) {
        cp.backSlab = std::max(cp.backSlab, measuredPanelThickM + 0.030f);
    }

    cp.nPlanes = cp.sides + 2;
    cp.planes[cp.sides + 0] = { cp.n, glm::dot(cp.n, params.point) + frontPad};
    cp.planes[cp.sides + 1] = {-cp.n, glm::dot(-cp.n, params.point) + cp.backSlab};
    const f32 cullR = params.radiusM * 1.95f + cp.backSlab + 0.09f;
    cp.cullR2 = cullR * cullR;
    return cp;
}

} // namespace

mesh_break::Soup clipSoupOutsidePrism(const mesh_break::Soup& srcWorldSoup, const CarveParams& params) {
    if (srcWorldSoup.size() < 3 || glm::dot(params.normal, params.normal) < 1e-6f || params.radiusM < 0.012f) {
        return srcWorldSoup;
    }
    // Slightly widen backSlab to cleanly trim old rim loops inside overlapping holes
    CarveParams cpP = params;
    cpP.maxPenDepthM = std::max(cpP.maxPenDepthM, 0.22f);
    const CutPrism prism = buildCutPrism(cpP, 0.16f);
    mesh_break::Soup out;
    out.reserve(srcWorldSoup.size());
    for (std::size_t ti = 0; ti + 2 < srcWorldSoup.size(); ti += 3) {
        const VertexGPU& v0 = srcWorldSoup[ti + 0];
        const VertexGPU& v1 = srcWorldSoup[ti + 1];
        const VertexGPU& v2 = srcWorldSoup[ti + 2];
        const glm::vec3 tMin = glm::min(v0.position, glm::min(v1.position, v2.position));
        const glm::vec3 tMax = glm::max(v0.position, glm::max(v1.position, v2.position));
        const glm::vec3 diff = glm::clamp(params.point, tMin, tMax) - params.point;
        if (glm::dot(diff, diff) > prism.cullR2) {
            out.push_back(v0); out.push_back(v1); out.push_back(v2);
            continue;
        }
        std::array<VertexGPU, 24> poly{};
        poly[0] = v0; poly[1] = v1; poly[2] = v2;
        int count = 3;
        for (int k = 0; k < prism.nPlanes && count >= 3; ++k) {
            std::array<VertexGPU, 24> inside{}, outside{};
            int ni = 0, no = 0;
            VertexGPU prev = poly[count - 1];
            f32 dPrev = prism.dist(prev, k);
            for (int j = 0; j < count; ++j) {
                const VertexGPU& curr = poly[j];
                const f32 dCurr = prism.dist(curr, k);
                if ((dPrev <= 0.0f) != (dCurr <= 0.0f)) {
                    const f32 denom = dPrev - dCurr;
                    const f32 t = (std::abs(denom) > 1e-8f) ? std::clamp(dPrev / denom, 0.0f, 1.0f) : 0.5f;
                    const VertexGPU mid = mesh_break::blend(prev, curr, t);
                    if (ni < 24) inside[ni++] = mid;
                    if (no < 24) outside[no++] = mid;
                }
                if (dCurr <= 0.0f) { if (ni < 24) inside[ni++] = curr; }
                else               { if (no < 24) outside[no++] = curr; }
                prev = curr; dPrev = dCurr;
            }
            for (int j = 2; j < no; ++j) {
                mesh_break::triangle(out, outside[0], outside[j - 1], outside[j]);
            }
            count = ni;
            poly = inside;
        }
    }
    return out;
}

CarveResult carveWallLayer(const mesh_break::Soup& srcWorldSoup, const CarveParams& params) {
    CarveResult res{};
    if (srcWorldSoup.size() < 3 || glm::dot(params.normal, params.normal) < 1e-6f || params.radiusM < 0.012f) {
        return res;
    }

    const glm::vec3 hitN = glm::normalize(params.normal);
    // Exact Möller-Trumbore ray-triangle measurement of opposing back-face skin thickness
    // (fixes centroid-distance miss on 8-13m low-poly interior drywall boxes!)
    f32 measuredPanelThick = 0.0f;
    if (params.punchThrough) {
        glm::vec3 probeU, probeV;
        buildLocalBasis(hitN, probeU, probeV);
        const f32 pr = params.radiusM * 0.55f;
        const std::array<glm::vec3, 5> probeOrigins = {{
            params.point + hitN * 0.004f,
            params.point + hitN * 0.004f + probeU * pr,
            params.point + hitN * 0.004f - probeU * pr,
            params.point + hitN * 0.004f + probeV * pr,
            params.point + hitN * 0.004f - probeV * pr
        }};
        const glm::vec3 probeDir = -hitN;
        for (std::size_t ti = 0; ti + 2 < srcWorldSoup.size(); ti += 3) {
            const glm::vec3& p0 = srcWorldSoup[ti + 0].position;
            const glm::vec3& p1 = srcWorldSoup[ti + 1].position;
            const glm::vec3& p2 = srcWorldSoup[ti + 2].position;
            const glm::vec3 fn = glm::cross(p1 - p0, p2 - p0);
            const f32 fnLen = glm::length(fn);
            if (fnLen <= 1e-8f || glm::dot(fn, probeDir) <= 0.60f * fnLen) continue;
            for (const glm::vec3& ro : probeOrigins) {
                f32 tHit = 0.0f;
                if (rayHitTriDistance(ro, probeDir, p0, p1, p2, tHit)) {
                    const f32 depth = tHit - 0.004f;
                    if (depth >= 0.022f && depth <= 0.20f) {
                        measuredPanelThick = (measuredPanelThick == 0.0f) ? depth : std::min(measuredPanelThick, depth);
                    }
                }
            }
        }
    }

    const CutPrism prism = buildCutPrism(params, measuredPanelThick);
    const glm::vec3 n = prism.n;
    const glm::vec3 uAxis = prism.uAxis;
    const int sides = prism.sides;
    const int nPlanes = prism.nPlanes;
    const f32 skinThick = (measuredPanelThick > 0.008f && measuredPanelThick < prism.skinThick) ? measuredPanelThick : prism.skinThick;
    const f32 cullR2 = prism.cullR2;
    const auto distToPlane = [&](const VertexGPU& v, int k) -> f32 { return prism.dist(v, k); };
    const auto& planes = prism.planes;

    res.remainderSkin.reserve(srcWorldSoup.size() + 256u);
    res.fractureRim.reserve(256u);
    res.removedChips.reserve(256u);
    res.holeMin = glm::vec3(1e9f);
    res.holeMax = glm::vec3(-1e9f);

    const auto props = structure::properties(params.substance);

    for (std::size_t ti = 0; ti + 2 < srcWorldSoup.size(); ti += 3) {
        const VertexGPU& v0 = srcWorldSoup[ti + 0];
        const VertexGPU& v1 = srcWorldSoup[ti + 1];
        const VertexGPU& v2 = srcWorldSoup[ti + 2];

        // Fast bounding-sphere rejection for triangles outside this bay hit
        const glm::vec3 tMin = glm::min(v0.position, glm::min(v1.position, v2.position));
        const glm::vec3 tMax = glm::max(v0.position, glm::max(v1.position, v2.position));
        const glm::vec3 nearest = glm::clamp(params.point, tMin, tMax);
        const glm::vec3 diff = nearest - params.point;
        if (glm::dot(diff, diff) > cullR2) {
            res.remainderSkin.push_back(v0);
            res.remainderSkin.push_back(v1);
            res.remainderSkin.push_back(v2);
            continue;
        }

        // Clip triangle against convex fracture prism (Sutherland-Hodgman split into outside remainder + inside removed)
        std::array<VertexGPU, 24> poly{};
        poly[0] = v0; poly[1] = v1; poly[2] = v2;
        int count = 3;

        for (int k = 0; k < nPlanes && count >= 3; ++k) {
            std::array<VertexGPU, 24> inside{};
            std::array<VertexGPU, 24> outside{};
            int ni = 0, no = 0;
            VertexGPU prev = poly[count - 1];
            f32 dPrev = distToPlane(prev, k);
            for (int j = 0; j < count; ++j) {
                const VertexGPU& curr = poly[j];
                const f32 dCurr = distToPlane(curr, k);
                const bool prevIn = (dPrev <= 0.0f);
                const bool currIn = (dCurr <= 0.0f);
                if (prevIn != currIn) {
                    const f32 denom = dPrev - dCurr;
                    const f32 t = (std::abs(denom) > 1e-8f) ? std::clamp(dPrev / denom, 0.0f, 1.0f) : 0.5f;
                    const VertexGPU mid = mesh_break::blend(prev, curr, t);
                    if (ni < 24) inside[ni++] = mid;
                    if (no < 24) outside[no++] = mid;
                }
                if (currIn) {
                    if (ni < 24) inside[ni++] = curr;
                } else {
                    if (no < 24) outside[no++] = curr;
                }
                prev = curr;
                dPrev = dCurr;
            }
            for (int j = 2; j < no; ++j) {
                mesh_break::triangle(res.remainderSkin, outside[0], outside[j - 1], outside[j]);
            }
            count = ni;
            poly = inside;
        }

        if (count < 3) continue;

        for (int j = 2; j < count; ++j) {
            mesh_break::triangle(res.removedChips, poly[0], poly[j - 1], poly[j]);
        }
        for (int j = 0; j < count; ++j) {
            res.holeMin = glm::min(res.holeMin, poly[j].position);
            res.holeMax = glm::max(res.holeMax, poly[j].position);
        }

        // Only extrude cross-section rim from front-facing skin triangles cleanly aligned with +n (no corner/bevel flaps!)
        const glm::vec3 faceCross = glm::cross(poly[1].position - poly[0].position, poly[2].position - poly[0].position);
        const f32 faceLen = glm::length(faceCross);
        const f32 faceDot = glm::dot(faceCross, n);
        if (faceLen <= 1e-8f || std::abs(faceDot) < 0.55f * faceLen || glm::dot(poly[0].position - params.point, n) < -skinThick * 0.75f) {
            continue;
        }
        if (faceDot < 0.0f) {
            std::reverse(poly.begin(), poly.begin() + count);
        }

        // Build organic stepped material-bucketed fracture rim with real wall-matched paint-peel collar & world-scale UVs!
        const glm::vec3 skinLipTint = glm::clamp(params.wallColor * 0.96f + props.skin * 0.04f, glm::vec3(0.08f), glm::vec3(1.0f));
        auto makeRimVert = [&](const VertexGPU& srcV, f32 depthOff, glm::vec3 wallN, f32 radialOff, f32 uCoord, f32 vCoord, glm::vec3 tint) {
            VertexGPU out = srcV;
            out.position = srcV.position - n * depthOff + wallN * radialOff;
            out.normal = wallN;
            out.u = uCoord;
            out.v = vCoord;
            out.color = glm::vec4(tint, 1.0f);
            const glm::vec3 tVec = glm::cross(wallN, n);
            const f32 tLen = glm::length(tVec);
            out.tangent = glm::vec4((tLen > 1e-5f) ? (tVec / tLen) : uAxis, 1.0f);
            return out;
        };

        const f32 rimDepth = (measuredPanelThick >= 0.022f && measuredPanelThick <= 0.20f)
                           ? std::min(measuredPanelThick, 0.14f)
                           : skinThick;

        for (int j = 0; j < count; ++j) {
            const VertexGPU& a = poly[j];
            const VertexGPU& b = poly[(j + 1) % count];
            for (int k = 0; k < sides; ++k) {
                if (std::abs(distToPlane(a, k)) > 0.0005f || std::abs(distToPlane(b, k)) > 0.0005f) continue;
                const glm::vec3 rimN = -planes[k].n; // Points inward into the hole opening!
                const f32 edgeLen = glm::length(b.position - a.position);
                const f32 uBase = glm::dot(a.position, glm::cross(rimN, n)) * 3.5f;
                const f32 u0 = uBase;
                const f32 u1 = uBase + edgeLen * 3.5f;
                const f32 outerLip = std::clamp(0.28f * rimDepth, 0.005f, 0.014f);
                // Deterministic per-vertex jagged recess so fracture edges look chipped & cracked, not laser-cut!
                const f32 jA = (hashPosNoise(a.position * 17.0f) - 0.5f) * std::min(0.008f, params.radiusM * 0.06f);
                const f32 jB = (hashPosNoise(b.position * 17.0f) - 0.5f) * std::min(0.008f, params.radiusM * 0.06f);
                const glm::vec3 bevelN = glm::normalize(rimN * 0.72f + n * 0.69f);

                // 1) Torn outer paint/stucco bevel collar (inherits actual wall albedo, catches sunlight!)
                // 2) Recessed rough fractured core strip (slightly darker in depth for natural cavity AO)
                const VertexGPU a0 = makeRimVert(a, 0.0f,       bevelN, -0.0018f,   u0, 0.0f,             skinLipTint);
                const VertexGPU b0 = makeRimVert(b, 0.0f,       bevelN, -0.0018f,   u1, 0.0f,             skinLipTint);
                const VertexGPU a1 = makeRimVert(a, outerLip,   rimN,    jA,        u0, outerLip * 4.5f,  props.core * 0.96f);
                const VertexGPU b1 = makeRimVert(b, outerLip,   rimN,    jB,        u1, outerLip * 4.5f,  props.core * 0.96f);
                const VertexGPU a2 = makeRimVert(a, rimDepth,   rimN,    jA * 1.4f, u0, rimDepth * 4.5f,  props.core * 0.72f);
                const VertexGPU b2 = makeRimVert(b, rimDepth,   rimN,    jB * 1.4f, u1, rimDepth * 4.5f,  props.core * 0.72f);

                mesh_break::triangle(res.fractureRim, a0, b0, b1);
                mesh_break::triangle(res.fractureRim, a0, b1, a1);
                mesh_break::triangle(res.fractureRim, a1, b1, b2);
                mesh_break::triangle(res.fractureRim, a1, b2, a2);
                break;
            }
        }

        // Shallow non-portal spall crater (e.g. sidewalk/road/curb): emit concave recessed crater dish with world-scale UVs!
        if (!params.punchThrough) {
            VertexGPU dishCenter = poly[0];
            glm::vec3 ctrP(0.0f);
            for (int j = 0; j < count; ++j) ctrP += poly[j].position;
            dishCenter.position = ctrP / static_cast<f32>(count);
            const VertexGPU cc = makeRimVert(dishCenter, rimDepth * 1.18f, n, 0.0f,
                                             glm::dot(dishCenter.position, uAxis) * 3.0f,
                                             glm::dot(dishCenter.position, prism.vAxis) * 3.0f,
                                             props.core * 0.62f);
            for (int j = 0; j < count; ++j) {
                const VertexGPU& va = poly[j];
                const VertexGPU& vb = poly[(j + 1) % count];
                const VertexGPU c1 = makeRimVert(va, rimDepth * 0.88f, n, 0.0f,
                                                 glm::dot(va.position, uAxis) * 3.0f,
                                                 glm::dot(va.position, prism.vAxis) * 3.0f,
                                                 props.core * 0.78f);
                const VertexGPU c2 = makeRimVert(vb, rimDepth * 0.88f, n, 0.0f,
                                                 glm::dot(vb.position, uAxis) * 3.0f,
                                                 glm::dot(vb.position, prism.vAxis) * 3.0f,
                                                 props.core * 0.78f);
                mesh_break::triangle(res.remainderSkin, cc, c1, c2);
            }
        } else if (params.addCavityBacking) {
            // Hollow single-sided exterior house shell (no interior room behind it): deep shadowed sheathing behind studs (zero sky void!)
            const f32 backDepth = rimDepth + 0.145f;
            VertexGPU backCenter = poly[0];
            glm::vec3 ctrP(0.0f);
            for (int j = 0; j < count; ++j) ctrP += poly[j].position;
            backCenter.position = ctrP / static_cast<f32>(count);
            const VertexGPU bc = makeRimVert(backCenter, backDepth, n, 0.0f, 0.5f, 0.5f, glm::vec3(0.045f, 0.040f, 0.036f));
            for (int j = 0; j < count; ++j) {
                const VertexGPU& va = poly[j];
                const VertexGPU& vb = poly[(j + 1) % count];
                const VertexGPU b1 = makeRimVert(va, backDepth, n, 0.0f, 0.0f, 0.0f, glm::vec3(0.085f, 0.075f, 0.065f));
                const VertexGPU b2 = makeRimVert(vb, backDepth, n, 0.0f, 1.0f, 0.0f, glm::vec3(0.085f, 0.075f, 0.065f));
                mesh_break::triangle(res.fractureRim, bc, b1, b2);
            }
        }
    }

    if (res.removedChips.empty()) {
        res.remainderSkin.clear();
        res.fractureRim.clear();
        return res;
    }

    res.changed = true;
    res.punchedPortal = params.punchThrough;
    return res;
}

std::shared_ptr<StaticMeshBVH> buildMeshBVHOffThread(const MeshData& mesh) {
    auto bvh = std::make_shared<StaticMeshBVH>();
    bvh->cutRevision = mesh.cutRevision;

    const u32 totalTris = static_cast<u32>(mesh.indices.size() / 3u);
    const u32 liveTris = (mesh.cutTriangles > 0u) ? std::min(mesh.cutTriangles, totalTris) : totalTris;
    if (liveTris == 0u || mesh.vertices.empty()) {
        bvh->built = true;
        return bvh;
    }

    struct TriInfo {
        glm::vec3 bmin;
        glm::vec3 bmax;
        glm::vec3 centroid;
        u32 idx;
    };
    std::vector<TriInfo> tris;
    tris.reserve(liveTris);
    for (u32 t = 0; t < liveTris; ++t) {
        const u32 i0 = mesh.indices[t * 3u + 0u];
        const u32 i1 = mesh.indices[t * 3u + 1u];
        const u32 i2 = mesh.indices[t * 3u + 2u];
        if (i0 >= mesh.vertices.size() || i1 >= mesh.vertices.size() || i2 >= mesh.vertices.size()) continue;
        const glm::vec3& p0 = mesh.vertices[i0].position;
        const glm::vec3& p1 = mesh.vertices[i1].position;
        const glm::vec3& p2 = mesh.vertices[i2].position;
        const glm::vec3 cr = glm::cross(p1 - p0, p2 - p0);
        if (glm::dot(cr, cr) < 1e-14f) continue; // Skip zero-area degenerated tail tris!
        TriInfo ti{};
        ti.bmin = glm::min(p0, glm::min(p1, p2));
        ti.bmax = glm::max(p0, glm::max(p1, p2));
        ti.centroid = (p0 + p1 + p2) * (1.0f / 3.0f);
        ti.idx = t;
        tris.push_back(ti);
    }

    if (tris.empty()) {
        bvh->built = true;
        return bvh;
    }

    bvh->triIndices.resize(tris.size());
    bvh->nodes.reserve(tris.size() * 2u);
    bvh->nodes.emplace_back(); // Root node at index 0

    // Contiguous sibling-pair layout (left = leftFirst, right = leftFirst + 1) matching PhysicsWorld traversal!
    auto buildNode = [&](auto&& self, u32 nodeIdx, u32 start, u32 count) -> void {
        glm::vec3 bmin(1e9f), bmax(-1e9f);
        glm::vec3 cmin(1e9f), cmax(-1e9f);
        for (u32 i = start; i < start + count; ++i) {
            bmin = glm::min(bmin, tris[i].bmin);
            bmax = glm::max(bmax, tris[i].bmax);
            cmin = glm::min(cmin, tris[i].centroid);
            cmax = glm::max(cmax, tris[i].centroid);
        }
        bvh->nodes[nodeIdx].bmin = bmin;
        bvh->nodes[nodeIdx].bmax = bmax;

        if (count <= 4u) {
            bvh->nodes[nodeIdx].leftFirst = start;
            bvh->nodes[nodeIdx].triCount = count;
            for (u32 i = start; i < start + count; ++i) bvh->triIndices[i] = tris[i].idx;
            return;
        }

        const glm::vec3 ext = cmax - cmin;
        int axis = 0;
        if (ext.y > ext.x && ext.y >= ext.z) axis = 1;
        else if (ext.z > ext.x && ext.z > ext.y) axis = 2;

        if (ext[axis] < 1e-6f) {
            bvh->nodes[nodeIdx].leftFirst = start;
            bvh->nodes[nodeIdx].triCount = count;
            for (u32 i = start; i < start + count; ++i) bvh->triIndices[i] = tris[i].idx;
            return;
        }

        const f32 mid = 0.5f * (cmin[axis] + cmax[axis]);
        auto it = std::partition(tris.begin() + start, tris.begin() + start + count,
                                 [&](const TriInfo& t) { return t.centroid[axis] < mid; });
        u32 leftCount = static_cast<u32>(it - (tris.begin() + start));
        if (leftCount == 0u || leftCount == count) leftCount = count / 2u;

        // Allocate left & right children contiguously before recursing!
        const u32 leftIdx = static_cast<u32>(bvh->nodes.size());
        bvh->nodes.emplace_back();
        bvh->nodes.emplace_back();
        bvh->nodes[nodeIdx].leftFirst = leftIdx;
        bvh->nodes[nodeIdx].triCount = 0u;

        self(self, leftIdx, start, leftCount);
        self(self, leftIdx + 1u, start + leftCount, count - leftCount);
    };

    buildNode(buildNode, 0u, 0u, static_cast<u32>(tris.size()));
    bvh->built = true;
    return bvh;
}

} // namespace aether::bay_carver
