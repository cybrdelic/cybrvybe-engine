#include "scene/mesh.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>

namespace aether {

static glm::vec3 safeNormalize(glm::vec3 v, glm::vec3 fallback) {
    f32 len2 = glm::dot(v, v);
    if (len2 > 1e-12f && std::isfinite(len2)) {
        return v * (1.0f / std::sqrt(len2));
    }
    return fallback;
}

static glm::vec4 orthoTangent(glm::vec3 n, glm::vec3 rawT, f32 sign = 1.0f) {
    glm::vec3 t = rawT - n * glm::dot(n, rawT);
    if (glm::dot(t, t) < 1e-8f) {
        glm::vec3 up = std::abs(n.y) < 0.99f ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
        t = glm::cross(up, n);
    }
    t = safeNormalize(t, glm::vec3(1.0f, 0.0f, 0.0f));
    return glm::vec4(t, sign);
}

void computeBounds(MeshData& mesh) {
    const std::size_t n = mesh.positionCount();
    if (n == 0) {
        mesh.aabbMin = glm::vec3(0.0f);
        mesh.aabbMax = glm::vec3(0.0f);
        return;
    }
    glm::vec3 bmin(1e30f);
    glm::vec3 bmax(-1e30f);
    for (std::size_t i = 0; i < n; ++i) {
        const glm::vec3& p = mesh.positionAt(i);
        bmin = glm::min(bmin, p);
        bmax = glm::max(bmax, p);
    }
    mesh.aabbMin = bmin;
    mesh.aabbMax = bmax;
}

void recomputeNormalsAndTangents(MeshData& mesh) {
    for (auto& v : mesh.vertices) {
        v.normal = glm::vec3(0.0f);
        v.tangent = glm::vec4(0.0f);
    }

    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        u32 i0 = mesh.indices[i];
        u32 i1 = mesh.indices[i + 1];
        u32 i2 = mesh.indices[i + 2];
        const auto& v0 = mesh.vertices[i0];
        const auto& v1 = mesh.vertices[i1];
        const auto& v2 = mesh.vertices[i2];

        glm::vec3 e1 = v1.position - v0.position;
        glm::vec3 e2 = v2.position - v0.position;
        glm::vec3 fn = glm::cross(e1, e2); // area-weighted

        mesh.vertices[i0].normal += fn;
        mesh.vertices[i1].normal += fn;
        mesh.vertices[i2].normal += fn;

        f32 du1 = v1.u - v0.u;
        f32 dv1 = v1.v - v0.v;
        f32 du2 = v2.u - v0.u;
        f32 dv2 = v2.v - v0.v;
        f32 det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) > 1e-8f) {
            f32 invDet = 1.0f / det;
            glm::vec3 t = (e1 * dv2 - e2 * dv1) * invDet;
            mesh.vertices[i0].tangent += glm::vec4(t, 0.0f);
            mesh.vertices[i1].tangent += glm::vec4(t, 0.0f);
            mesh.vertices[i2].tangent += glm::vec4(t, 0.0f);
        }
    }

    for (auto& v : mesh.vertices) {
        v.normal = safeNormalize(v.normal, glm::vec3(0.0f, 1.0f, 0.0f));
        v.tangent = orthoTangent(v.normal, glm::vec3(v.tangent), 1.0f);
    }
    computeBounds(mesh);
}

void computeTangents(MeshData& mesh) {
    std::vector<glm::vec3> tanAccum(mesh.vertices.size(), glm::vec3(0.0f));
    std::vector<glm::vec3> bitanAccum(mesh.vertices.size(), glm::vec3(0.0f));
    std::vector<glm::vec3> firstTan(mesh.vertices.size(), glm::vec3(0.0f));
    std::vector<f32> firstSign(mesh.vertices.size(), 1.0f);

    auto cornerAngle = [](const glm::vec3& eA, const glm::vec3& eB) -> f32 {
        f32 lA = glm::length(eA), lB = glm::length(eB);
        if (lA < 1e-8f || lB < 1e-8f) return 0.0f;
        return std::acos(std::clamp(glm::dot(eA, eB) / (lA * lB), -1.0f, 1.0f));
    };

    for (std::size_t i = 0; i + 2 < mesh.indices.size(); i += 3) {
        u32 i0 = mesh.indices[i];
        u32 i1 = mesh.indices[i + 1];
        u32 i2 = mesh.indices[i + 2];
        const auto& v0 = mesh.vertices[i0];
        const auto& v1 = mesh.vertices[i1];
        const auto& v2 = mesh.vertices[i2];

        glm::vec3 e1 = v1.position - v0.position;
        glm::vec3 e2 = v2.position - v0.position;
        glm::vec3 e12 = v2.position - v1.position;
        f32 du1 = v1.u - v0.u;
        f32 dv1 = v1.v - v0.v;
        f32 du2 = v2.u - v0.u;
        f32 dv2 = v2.v - v0.v;
        f32 det = du1 * dv2 - du2 * dv1;
        if (std::abs(det) > 1e-10f) {
            f32 inv = 1.0f / det;
            glm::vec3 t = safeNormalize((e1 * dv2 - e2 * dv1) * inv, glm::vec3(0.0f));
            glm::vec3 b = safeNormalize((e2 * du1 - e1 * du2) * inv, glm::vec3(0.0f));
            f32 triSign = (det < 0.0f) ? -1.0f : 1.0f;
            f32 w0 = std::max(1e-4f, cornerAngle(e1, e2));
            f32 w1 = std::max(1e-4f, cornerAngle(-e1, e12));
            f32 w2 = std::max(1e-4f, cornerAngle(-e2, -e12));

            const u32 idx[3] = {i0, i1, i2};
            const f32 wts[3] = {w0, w1, w2};
            for (int k = 0; k < 3; ++k) {
                u32 vi = idx[k];
                if (glm::dot(firstTan[vi], firstTan[vi]) < 1e-8f) {
                    firstTan[vi] = t;
                    firstSign[vi] = triSign;
                } else {
                    // Prevent mirrored UV-seam triangles with opposite handedness from cancelling tangents to zero!
                    f32 curSign = (glm::dot(glm::cross(mesh.vertices[vi].normal, tanAccum[vi]), bitanAccum[vi]) < 0.0f) ? -1.0f : 1.0f;
                    if (curSign * triSign < 0.0f) continue;
                }
                tanAccum[vi]   += t * wts[k];
                bitanAccum[vi] += b * wts[k];
            }
        }
    }

    for (std::size_t i = 0; i < mesh.vertices.size(); ++i) {
        glm::vec3 n = safeNormalize(mesh.vertices[i].normal, glm::vec3(0.0f, 1.0f, 0.0f));
        mesh.vertices[i].normal = n;
        glm::vec3 t = tanAccum[i];
        glm::vec3 b = bitanAccum[i];
        f32 sign = 1.0f;
        if (glm::dot(t, t) < 1e-10f) {
            t = firstTan[i];
            sign = firstSign[i];
        } else {
            sign = (glm::dot(glm::cross(n, t), b) < 0.0f) ? -1.0f : 1.0f;
        }
        mesh.vertices[i].tangent = orthoTangent(n, t, sign);
    }
    computeBounds(mesh);
}

namespace procedural {

MeshData createUVSphere(f32 radius, u32 segsU, u32 segsV) {
    MeshData mesh;
    mesh.name = "UVSphere";
    constexpr f32 pi = glm::pi<f32>();

    for (u32 iy = 0; iy <= segsV; ++iy) {
        f32 v = static_cast<f32>(iy) / static_cast<f32>(segsV);
        f32 theta = v * pi;
        f32 sinT = (iy == 0 || iy == segsV) ? 0.0f : std::sin(theta);
        f32 cosT = (iy == 0) ? 1.0f : ((iy == segsV) ? -1.0f : std::cos(theta));

        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * 2.0f * pi;
            f32 sinP = std::sin(phi);
            f32 cosP = std::cos(phi);

            glm::vec3 n(sinT * cosP, cosT, sinT * sinP);
            glm::vec3 t(-sinP, 0.0f, cosP);

            VertexGPU vert{};
            vert.position = n * radius;
            vert.u = u;
            vert.v = v;
            vert.normal = n;
            vert.tangent = orthoTangent(n, t, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy < segsV; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * (segsU + 1) + ix;
            u32 b = a + segsU + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);

            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b + 1);
            mesh.indices.push_back(b);
        }
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createWaterDroplet(f32 radius, u32 segsU, u32 segsV) {
    MeshData mesh;
    mesh.name = "WaterDroplet";
    constexpr f32 pi = glm::pi<f32>();

    auto evalDropPos = [radius](f32 v, f32 phi) -> glm::vec3 {
        f32 theta = v * pi;
        f32 sinT = std::sin(theta);
        f32 cosT = std::cos(theta);
        // Aerodynamic Pruppacher-Pitter raindrop: flattened oblate base, gently tapered teardrop dome
        f32 yScaled = (cosT < 0.0f)
            ? (cosT * 0.78f + 0.06f * (1.0f - sinT * sinT))
            : (cosT * (1.04f + 0.12f * cosT));
        f32 rHoriz = sinT * ((cosT > 0.0f) ? (1.0f - 0.22f * cosT * cosT) : (1.0f + 0.08f * (1.0f + cosT)));
        return glm::vec3(rHoriz * std::cos(phi), yScaled, rHoriz * std::sin(phi)) * radius;
    };

    for (u32 iy = 0; iy <= segsV; ++iy) {
        f32 v = static_cast<f32>(iy) / static_cast<f32>(segsV);
        f32 dv = 0.002f;
        f32 vLo = std::max(0.0f, v - dv);
        f32 vHi = std::min(1.0f, v + dv);

        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * 2.0f * pi;
            glm::vec3 p = evalDropPos(v, phi);
            glm::vec3 n;
            if (iy == 0) {
                n = glm::vec3(0.0f, 1.0f, 0.0f);
            } else if (iy == segsV) {
                n = glm::vec3(0.0f, -1.0f, 0.0f);
            } else {
                glm::vec3 dPhi = evalDropPos(v, phi + 0.004f) - evalDropPos(v, phi - 0.004f);
                glm::vec3 dV   = evalDropPos(vHi, phi) - evalDropPos(vLo, phi);
                n = glm::normalize(glm::cross(dV, dPhi));
                if (glm::dot(n, p) < 0.0f) n = -n;
            }
            glm::vec3 t(-std::sin(phi), 0.0f, std::cos(phi));

            VertexGPU vert{};
            vert.position = p;
            vert.u = u;
            vert.v = v;
            vert.normal = n;
            vert.tangent = orthoTangent(n, t, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy < segsV; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * (segsU + 1) + ix;
            u32 b = a + segsU + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b + 1);
            mesh.indices.push_back(b);
        }
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createStormRaindrop(f32 radius, u32 segsU, u32 segsV) {
    MeshData mesh;
    mesh.name = "StormRaindrop";
    constexpr f32 pi = glm::pi<f32>();

    // Authentic Pruppacher-Pitter equilibrium 3D raindrop: curved upper dome (refracts bright sky) +
    // plump oblate lower belly (produces crisp Total Internal Reflection of overhead sky & firelight!)
    auto evalSpindle = [radius](f32 v, f32 phi) -> glm::vec3 {
        f32 theta = v * pi; // v=0: trailing upper dome (+Y), v=1: leading lower belly (-Y)
        f32 sinT = std::sin(theta);
        f32 cosT = std::cos(theta);
        f32 bellyBulge = (cosT < 0.0f) ? (1.06f + 0.08f * sinT) : (1.0f - 0.22f * cosT * cosT);
        f32 yVal = (cosT > 0.0f) ? (cosT * 1.24f) : (cosT * 0.82f);
        f32 rHoriz = sinT * bellyBulge;
        return glm::vec3(rHoriz * std::cos(phi), yVal, rHoriz * std::sin(phi)) * radius;
    };

    for (u32 iy = 0; iy <= segsV; ++iy) {
        f32 v = static_cast<f32>(iy) / static_cast<f32>(segsV);
        f32 vLo = std::max(0.0f, v - 0.004f);
        f32 vHi = std::min(1.0f, v + 0.004f);
        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * 2.0f * pi;
            glm::vec3 p = evalSpindle(v, phi);
            glm::vec3 n;
            if (iy == 0) {
                n = glm::vec3(0.0f, 1.0f, 0.0f);
            } else if (iy == segsV) {
                n = glm::vec3(0.0f, -1.0f, 0.0f);
            } else {
                glm::vec3 dPhi = evalSpindle(v, phi + 0.008f) - evalSpindle(v, phi - 0.008f);
                glm::vec3 dV   = evalSpindle(vHi, phi) - evalSpindle(vLo, phi);
                n = glm::normalize(glm::cross(dV, dPhi));
                if (glm::dot(n, p) < 0.0f) n = -n;
            }
            glm::vec3 t(-std::sin(phi), 0.0f, std::cos(phi));
            VertexGPU vert{};
            vert.position = p;
            vert.u = u;
            vert.v = v;
            vert.normal = n;
            vert.tangent = orthoTangent(n, t, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy < segsV; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * (segsU + 1) + ix;
            u32 b = a + segsU + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b + 1);
            mesh.indices.push_back(b);
        }
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createSplashCrownMorph(f32 radius, f32 height, u32 lobes, f32 phase, u32 segsU, u32 segsV) {
    MeshData mesh;
    const f32 ph = std::clamp(phase, 0.0f, 1.0f);
    mesh.name = "SplashCrownMorph_" + std::to_string(static_cast<int>(std::round(ph * 100.0f)));
    constexpr f32 pi = glm::pi<f32>();
    constexpr f32 twoPi = 2.0f * pi;

    auto smStep = [](f32 e0, f32 e1, f32 x) -> f32 {
        f32 t = std::clamp((x - e0) / std::max(1e-5f, e1 - e0), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };

    const u32 rimSegs = 8u;
    const u32 wallSegs = std::max(6u, segsV);
    const u32 totalRows = wallSegs * 2u + rimSegs;

    // Continuous C1-smooth hydrodynamic sheet thinning -> Rayleigh-Plateau rounded capillary bead growth -> neck pinch-off -> Taylor-Culick rim retraction!
    const f32 uExpand = smStep(0.00f, 0.46f, ph);
    const f32 uPinch  = smStep(0.24f, 0.56f, ph);
    const f32 uRecoil = smStep(0.48f, 0.96f, ph);

    const f32 baseThick = glm::mix(glm::mix(0.102f, 0.046f, uExpand), 0.080f, uRecoil);
    const f32 wallThin  = glm::mix(glm::mix(0.078f, 0.022f, uExpand), 0.054f, uRecoil);
    const f32 rimBead   = glm::mix(glm::mix(0.080f, 0.056f, uExpand), 0.064f, uRecoil);
    const f32 flBase    = glm::mix(glm::mix(0.70f,  0.59f,  uExpand), 0.85f,  uRecoil);
    const f32 flSpan    = glm::mix(glm::mix(0.32f,  0.64f,  uExpand), 0.24f,  uRecoil);
    const f32 cuspSharp = glm::mix(1.05f, 1.32f, uPinch * (1.0f - 0.72f * uRecoil));
    // Smooth organic rounded U-scallop valleys & bulbous spherical capillary rim beads (never sharp angular teeth!)
    const f32 cuspAmp   = glm::mix(0.12f, 0.54f, smStep(0.03f, 0.44f, ph)) * (1.0f - 0.86f * smStep(0.46f, 0.94f, ph));
    const f32 baseRimH  = glm::mix(0.84f, 0.50f, uExpand) * glm::mix(1.0f, 0.80f, uRecoil);
    const f32 neckAmp   = 0.58f * std::sin(smStep(0.20f, 0.72f, ph) * pi);

    auto evalCrownProfile = [&](f32 phi, f32 rowF) -> glm::vec3 {
        f32 lWave = std::sin(0.5f * static_cast<f32>(lobes) * phi + 0.14f * std::sin(3.0f * phi));
        f32 rawCusp = lWave * lWave;
        // Soft C2-rounded crest plateau + gentle U-valley so every cusp tip forms a round liquid drop bead!
        f32 cusp = std::pow(rawCusp, cuspSharp) * (1.16f - 0.16f * rawCusp);
        f32 asym = 1.0f + 0.11f * std::cos(phi * 3.0f + 0.7f) + 0.09f * std::sin(phi * 5.0f - 1.1f);

        f32 rimMod = (baseRimH + cuspAmp * cusp) * asym;
        f32 rimH = height * rimMod;
        f32 halfThickBase = radius * baseThick;
        f32 halfThickWall = radius * wallThin;
        f32 halfThickTop  = radius * (rimBead + 0.048f * cusp * (1.0f - 0.82f * uRecoil));

        auto centerline = [&](f32 s) -> glm::vec2 {
            f32 sc = std::clamp(s, 0.0f, 1.0f);
            f32 rMid = radius * (flBase + flSpan * std::pow(sc, 1.22f));
            f32 yMid = rimH * sc + radius * 0.008f;
            return glm::vec2(rMid, yMid);
        };

        auto wallHalfThick = [&](f32 s) -> f32 {
            f32 sc = std::clamp(s, 0.0f, 1.0f);
            f32 ht = glm::mix(halfThickBase, halfThickWall, std::sqrt(sc));
            if (sc > 0.76f) {
                f32 uNeck = (sc - 0.76f) / 0.24f;
                f32 pinch = 1.0f - neckAmp * std::sin(uNeck * pi) * cusp;
                ht = glm::mix(ht * pinch, halfThickTop, uNeck * uNeck);
            }
            return std::max(radius * 0.013f, ht);
        };

        f32 rOut = 0.0f;
        f32 yOut = 0.0f;
        f32 wEnd = static_cast<f32>(wallSegs);
        f32 rEnd = static_cast<f32>(wallSegs + rimSegs);
        f32 tEnd = static_cast<f32>(totalRows);

        if (rowF <= wEnd) {
            f32 s = std::clamp(rowF / wEnd, 0.0f, 1.0f);
            glm::vec2 c = centerline(s);
            f32 ht = wallHalfThick(s);
            rOut = c.x + ht;
            yOut = c.y;
        } else if (rowF <= rEnd) {
            f32 alpha = std::clamp((rowF - wEnd) / static_cast<f32>(rimSegs), 0.0f, 1.0f) * pi;
            glm::vec2 c = centerline(1.0f);
            f32 beadStretch = 1.0f + 0.56f * cusp * (1.0f - 0.78f * uRecoil);
            rOut = c.x + std::cos(alpha) * halfThickTop;
            yOut = c.y + std::sin(alpha) * halfThickTop * beadStretch;
        } else {
            f32 s = 1.0f - std::clamp((rowF - rEnd) / std::max(1.0f, tEnd - rEnd), 0.0f, 1.0f);
            glm::vec2 c = centerline(s);
            f32 ht = wallHalfThick(s);
            rOut = std::max(radius * 0.12f, c.x - ht);
            yOut = c.y;
        }
        return glm::vec3(rOut * std::cos(phi), yOut, rOut * std::sin(phi));
    };

    const u32 ringVerts = segsU + 1;
    for (u32 iy = 0; iy <= totalRows; ++iy) {
        f32 rowF = static_cast<f32>(iy);
        f32 rLo = std::max(0.0f, rowF - 0.08f);
        f32 rHi = std::min(static_cast<f32>(totalRows), rowF + 0.08f);
        f32 vTex = rowF / static_cast<f32>(totalRows);

        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * twoPi;
            glm::vec3 p = evalCrownProfile(phi, rowF);
            glm::vec3 dPhi = evalCrownProfile(phi + 0.01f, rowF) - evalCrownProfile(phi - 0.01f, rowF);
            glm::vec3 dRow = evalCrownProfile(phi, rHi) - evalCrownProfile(phi, rLo);
            glm::vec3 n = glm::cross(dRow, dPhi);
            n = (glm::dot(n, n) > 1e-12f) ? glm::normalize(n) : glm::vec3(0.0f, 1.0f, 0.0f);

            glm::vec3 t(-std::sin(phi), 0.0f, std::cos(phi));
            VertexGPU vert{};
            vert.position = p;
            vert.u = u;
            vert.v = vTex;
            vert.normal = n;
            vert.tangent = orthoTangent(n, t, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy < totalRows; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * ringVerts + ix;
            u32 b = a + ringVerts;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }
    computeBounds(mesh);
    return mesh;
}

MeshData createSplashCrownStage(f32 radius, f32 height, u32 lobes, u32 stageIdx, u32 segsU, u32 segsV) {
    f32 ph = std::clamp(static_cast<f32>(stageIdx) / 3.0f, 0.0f, 1.0f);
    return createSplashCrownMorph(radius, height, lobes, ph, segsU, segsV);
}

MeshData createWorthingtonJetColumn(f32 radius, f32 height, u32 segsU, u32 segsV) {
    // Smooth axisymmetric central Worthington rebound liquid column: flared meniscus root -> slender Rayleigh-Plateau neck -> rounded capillary tip!
    MeshData mesh;
    mesh.name = "WorthingtonJetColumn";
    constexpr f32 pi = glm::pi<f32>();
    constexpr f32 twoPi = 2.0f * pi;

    auto evalR = [&](f32 s) -> glm::vec2 {
        f32 sc = std::clamp(s, 0.0f, 1.0f);
        if (sc > 0.86f) {
            // Rounded hemispherical capillary tip dome
            f32 a = ((sc - 0.86f) / 0.14f) * (0.5f * pi);
            f32 tipR = radius * 0.56f;
            return glm::vec2(std::max(1e-5f, tipR * std::cos(a)), height * 0.86f + tipR * std::sin(a));
        }
        f32 uBody = sc / 0.86f;
        // Flared crater root collar decaying exponentially into cylindrical ligament + subtle Rayleigh-Plateau pinch neck at uBody~0.76
        f32 collar = 1.35f * std::exp(-uBody * 4.8f);
        f32 neck   = 1.0f - 0.28f * std::exp(-std::pow((uBody - 0.76f) / 0.12f, 2.0f));
        f32 r = radius * (0.54f * neck + collar);
        return glm::vec2(r, height * 0.86f * uBody);
    };

    const u32 ringVerts = segsU + 1;
    for (u32 iy = 0; iy <= segsV; ++iy) {
        f32 s = static_cast<f32>(iy) / static_cast<f32>(segsV);
        glm::vec2 ry = evalR(s);
        glm::vec2 ryLo = evalR(std::max(0.0f, s - 0.01f));
        glm::vec2 ryHi = evalR(std::min(1.0f, s + 0.01f));
        glm::vec2 tang2D = ryHi - ryLo;

        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * twoPi;
            f32 cp = std::cos(phi), sp = std::sin(phi);
            glm::vec3 p(ry.x * cp, ry.y, ry.x * sp);
            glm::vec3 n = (iy == segsV)
                ? glm::vec3(0.0f, 1.0f, 0.0f)
                : glm::normalize(glm::vec3(tang2D.y * cp, -tang2D.x, tang2D.y * sp));
            glm::vec3 t(-sp, 0.0f, cp);

            VertexGPU vert{};
            vert.position = p;
            vert.u = u;
            vert.v = s;
            vert.normal = n;
            vert.tangent = orthoTangent(n, t, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }
    for (u32 iy = 0; iy < segsV; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * ringVerts + ix;
            u32 b = a + ringVerts;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }
    computeBounds(mesh);
    return mesh;
}

MeshData createEmberShard(f32 radius) {
    // Craggy 8-triangle 3D charcoal/spark octahedron shard (elongated along Y so velocity-aligned shards streak naturally in 3D!)
    MeshData m;
    m.name = "EmberShard3D";
    const glm::vec3 pts[6] = {
        { 0.00f,  1.28f * radius,  0.00f}, // +Y leading tip
        { 0.00f, -1.12f * radius,  0.00f}, // -Y trailing tail
        { 0.68f * radius,  0.08f * radius,  0.14f * radius},
        {-0.62f * radius, -0.06f * radius,  0.18f * radius},
        {-0.12f * radius,  0.05f * radius,  0.64f * radius},
        { 0.15f * radius, -0.04f * radius, -0.60f * radius}
    };
    const u32 tris[8][3] = {
        {0, 4, 2}, {0, 2, 5}, {0, 5, 3}, {0, 3, 4},
        {1, 2, 4}, {1, 5, 2}, {1, 3, 5}, {1, 4, 3}
    };
    for (u32 ti = 0; ti < 8; ++ti) {
        glm::vec3 p0 = pts[tris[ti][0]];
        glm::vec3 p1 = pts[tris[ti][1]];
        glm::vec3 p2 = pts[tris[ti][2]];
        glm::vec3 fn = glm::normalize(glm::cross(p1 - p0, p2 - p0));
        glm::vec3 ft = glm::normalize(p1 - p0);
        u32 base = static_cast<u32>(m.vertices.size());
        const glm::vec2 uvs[3] = {{0.5f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}};
        const glm::vec3 triP[3] = {p0, p1, p2};
        for (int k = 0; k < 3; ++k) {
            VertexGPU v{};
            v.position = triP[k];
            v.normal = fn;
            v.u = uvs[k].x;
            v.v = uvs[k].y;
            v.tangent = orthoTangent(fn, ft, 1.0f);
            m.vertices.push_back(v);
        }
        m.indices.push_back(base + 0);
        m.indices.push_back(base + 1);
        m.indices.push_back(base + 2);
    }
    computeBounds(m);
    return m;
}

MeshData createSplashCrown(f32 radius, f32 height, u32 lobes, u32 segsU, u32 segsV) {
    MeshData mesh;
    mesh.name = "SplashCrown";
    constexpr f32 pi = glm::pi<f32>();
    constexpr f32 twoPi = 2.0f * pi;

    // Continuous double-walled 3D water crown sheet with plump 180-deg capillary rim bead & cusp droplets
    const u32 rimSegs = 6u;
    const u32 wallSegs = std::max(6u, segsV);
    const u32 totalRows = wallSegs * 2u + rimSegs;

    auto evalCrownProfile = [radius, height, lobes, wallSegs, rimSegs, totalRows](f32 phi, f32 rowF) -> glm::vec3 {
        f32 lWave = std::sin(0.5f * static_cast<f32>(lobes) * phi + 0.14f * std::sin(3.0f * phi));
        f32 cusp = std::pow(lWave * lWave, 1.30f);
        // Multi-harmonic Rayleigh-Plateau rim modulation so crown tips never look like a regular machined gear
        f32 asym = 1.0f + 0.10f * std::cos(phi * 3.0f + 0.7f) + 0.07f * std::sin(phi * 5.0f - 1.1f);
        f32 rimMod = (0.62f + 0.40f * cusp) * asym;
        f32 rimH = height * rimMod;
        f32 halfThickTop = radius * (0.072f + 0.042f * cusp);
        f32 halfThickBase = radius * 0.098f;

        auto centerline = [&](f32 s) -> glm::vec2 {
            f32 sc = std::clamp(s, 0.0f, 1.0f);
            f32 rMid = radius * (0.64f + 0.56f * std::pow(sc, 1.22f));
            f32 yMid = rimH * sc + radius * 0.012f;
            return glm::vec2(rMid, yMid);
        };

        f32 rOut = 0.0f;
        f32 yOut = 0.0f;
        f32 wEnd = static_cast<f32>(wallSegs);
        f32 rEnd = static_cast<f32>(wallSegs + rimSegs);
        f32 tEnd = static_cast<f32>(totalRows);

        if (rowF <= wEnd) {
            f32 s = std::clamp(rowF / wEnd, 0.0f, 1.0f);
            glm::vec2 c = centerline(s);
            f32 ht = glm::mix(halfThickBase, halfThickTop, s);
            rOut = c.x + ht;
            yOut = c.y;
        } else if (rowF <= rEnd) {
            // Smooth 180-degree semicircular capillary rim bead from outer wall (alpha=0) over top (pi/2) to inner wall (pi)
            f32 alpha = std::clamp((rowF - wEnd) / static_cast<f32>(rimSegs), 0.0f, 1.0f) * pi;
            glm::vec2 c = centerline(1.0f);
            rOut = c.x + std::cos(alpha) * halfThickTop;
            yOut = c.y + std::sin(alpha) * halfThickTop * (1.0f + 0.35f * cusp);
        } else {
            f32 s = 1.0f - std::clamp((rowF - rEnd) / std::max(1.0f, tEnd - rEnd), 0.0f, 1.0f);
            glm::vec2 c = centerline(s);
            f32 ht = glm::mix(halfThickBase, halfThickTop, s);
            rOut = std::max(radius * 0.12f, c.x - ht);
            yOut = c.y;
        }
        return glm::vec3(rOut * std::cos(phi), yOut, rOut * std::sin(phi));
    };

    const u32 ringVerts = segsU + 1;
    for (u32 iy = 0; iy <= totalRows; ++iy) {
        f32 rowF = static_cast<f32>(iy);
        f32 rLo = std::max(0.0f, rowF - 0.08f);
        f32 rHi = std::min(static_cast<f32>(totalRows), rowF + 0.08f);
        f32 vTex = rowF / static_cast<f32>(totalRows);

        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * twoPi;
            glm::vec3 p = evalCrownProfile(phi, rowF);
            glm::vec3 dPhi = evalCrownProfile(phi + 0.01f, rowF) - evalCrownProfile(phi - 0.01f, rowF);
            glm::vec3 dRow = evalCrownProfile(phi, rHi) - evalCrownProfile(phi, rLo);
            // Cross(dRow, dPhi) points outward (+radial) on outer wall, upward (+Y) over rim bead, and inward (-radial) on inner wall!
            glm::vec3 n = glm::cross(dRow, dPhi);
            if (glm::dot(n, n) > 1e-12f) {
                n = glm::normalize(n);
            } else {
                n = glm::vec3(0.0f, 1.0f, 0.0f);
            }

            glm::vec3 t(-std::sin(phi), 0.0f, std::cos(phi));
            VertexGPU vert{};
            vert.position = p;
            vert.u = u;
            vert.v = vTex;
            vert.normal = n;
            vert.tangent = orthoTangent(n, t, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy < totalRows; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * ringVerts + ix;
            u32 b = a + ringVerts;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createBeveledBox(glm::vec3 halfExtents, f32 bevelRadius, u32 bevelSegs) {
    MeshData mesh;
    mesh.name = "BeveledBox";

    f32 r = std::min({bevelRadius, halfExtents.x * 0.45f, halfExtents.y * 0.45f, halfExtents.z * 0.45f});
    if (r <= 1e-4f || bevelSegs == 0) {
        return createBox(halfExtents);
    }

    // Build a high-res cube-sphere mapped onto rounded box via exact signed-distance surface clamping
    glm::vec3 inner = halfExtents - glm::vec3(r);
    u32 grid = std::max(4u, bevelSegs * 3u);

    auto emitFace = [&](glm::vec3 normal, glm::vec3 axisU, glm::vec3 axisV) {
        u32 baseIdx = static_cast<u32>(mesh.vertices.size());
        for (u32 iy = 0; iy <= grid; ++iy) {
            f32 fy = static_cast<f32>(iy) / static_cast<f32>(grid);
            // Concentrate samples near edges to make bevels super smooth
            f32 sy = fy * 2.0f - 1.0f;
            sy = std::copysign(std::pow(std::abs(sy), 0.72f), sy);
            for (u32 ix = 0; ix <= grid; ++ix) {
                f32 fx = static_cast<f32>(ix) / static_cast<f32>(grid);
                f32 sx = fx * 2.0f - 1.0f;
                sx = std::copysign(std::pow(std::abs(sx), 0.72f), sx);

                glm::vec3 pBox = normal * halfExtents + axisU * (sx * halfExtents) + axisV * (sy * halfExtents);
                glm::vec3 clamped = glm::clamp(pBox, -inner, inner);
                glm::vec3 diff = pBox - clamped;
                glm::vec3 n = safeNormalize(diff, normal);
                glm::vec3 p = clamped + n * r;

                VertexGPU v{};
                v.position = p;
                v.normal = n;
                v.u = fx;
                v.v = fy;
                v.tangent = orthoTangent(n, axisU, 1.0f);
                mesh.vertices.push_back(v);
            }
        }
        for (u32 iy = 0; iy < grid; ++iy) {
            for (u32 ix = 0; ix < grid; ++ix) {
                u32 a = baseIdx + iy * (grid + 1) + ix;
                u32 b = a + grid + 1;
                mesh.indices.push_back(a);
                mesh.indices.push_back(a + 1);
                mesh.indices.push_back(b);

                mesh.indices.push_back(a + 1);
                mesh.indices.push_back(b + 1);
                mesh.indices.push_back(b);
            }
        }
    };

    emitFace({ 0, 0, 1}, { 1, 0, 0}, { 0, 1, 0});
    emitFace({ 0, 0,-1}, {-1, 0, 0}, { 0, 1, 0});
    emitFace({ 1, 0, 0}, { 0, 0,-1}, { 0, 1, 0});
    emitFace({-1, 0, 0}, { 0, 0, 1}, { 0, 1, 0});
    emitFace({ 0, 1, 0}, { 1, 0, 0}, { 0, 0,-1});
    emitFace({ 0,-1, 0}, { 1, 0, 0}, { 0, 0, 1});

    computeBounds(mesh);
    return mesh;
}

MeshData createBox(glm::vec3 halfExtents) {
    MeshData mesh;
    mesh.name = "Box";
    auto emit = [&](glm::vec3 n, glm::vec3 u, glm::vec3 v) {
        u32 base = static_cast<u32>(mesh.vertices.size());
        glm::vec2 uvs[4] = {{0,0}, {1,0}, {1,1}, {0,1}};
        glm::vec3 c[4] = {
            n * halfExtents - u * halfExtents - v * halfExtents,
            n * halfExtents + u * halfExtents - v * halfExtents,
            n * halfExtents + u * halfExtents + v * halfExtents,
            n * halfExtents - u * halfExtents + v * halfExtents
        };
        for (int i = 0; i < 4; ++i) {
            VertexGPU vert{};
            vert.position = c[i];
            vert.normal = n;
            vert.u = uvs[i].x;
            vert.v = uvs[i].y;
            vert.tangent = glm::vec4(u, 1.0f);
            mesh.vertices.push_back(vert);
        }
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 1);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 0);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 3);
    };
    emit({ 0, 0, 1}, { 1, 0, 0}, { 0, 1, 0});
    emit({ 0, 0,-1}, {-1, 0, 0}, { 0, 1, 0});
    emit({ 1, 0, 0}, { 0, 0,-1}, { 0, 1, 0});
    emit({-1, 0, 0}, { 0, 0, 1}, { 0, 1, 0});
    emit({ 0, 1, 0}, { 1, 0, 0}, { 0, 0,-1});
    emit({ 0,-1, 0}, { 1, 0, 0}, { 0, 0, 1});
    computeBounds(mesh);
    return mesh;
}

MeshData createFlutedColumn(f32 radius, f32 height, u32 flutes, u32 radialSegs, u32 heightSegs) {
    MeshData mesh;
    mesh.name = "FlutedColumn";
    constexpr f32 twoPi = glm::two_pi<f32>();

    // Classical entasis + flute profile + torus base & capital
    for (u32 iy = 0; iy <= heightSegs; ++iy) {
        f32 v = static_cast<f32>(iy) / static_cast<f32>(heightSegs);
        f32 y = v * height;

        // Taper & subtle capital/base flare
        f32 taper = 1.0f - 0.12f * v;
        f32 flare = 0.0f;
        if (v < 0.07f) {
            f32 t = 1.0f - v / 0.07f;
            flare = 0.24f * t * t;
        } else if (v > 0.92f) {
            f32 t = (v - 0.92f) / 0.08f;
            flare = 0.28f * t * t;
        }
        f32 fluteMask = (v > 0.09f && v < 0.90f) ? 1.0f : 0.0f;

        for (u32 ix = 0; ix <= radialSegs; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(radialSegs);
            f32 phi = u * twoPi;
            f32 fluteVal = std::max(0.0f, std::sin(phi * static_cast<f32>(flutes)));
            f32 r = radius * (taper + flare - 0.045f * fluteMask * fluteVal);

            VertexGPU vert{};
            vert.position = glm::vec3(r * std::cos(phi), y, r * std::sin(phi));
            vert.u = u * 2.0f;
            vert.v = v * (height / (2.0f * radius));
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy < heightSegs; ++iy) {
        for (u32 ix = 0; ix < radialSegs; ++ix) {
            u32 a = iy * (radialSegs + 1) + ix;
            u32 b = a + radialSegs + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);

            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b + 1);
            mesh.indices.push_back(b);
        }
    }

    recomputeNormalsAndTangents(mesh);

    // Classical square plinth base & abacus capital blocks
    auto appendPart = [&](const MeshData& part, glm::vec3 offset) {
        u32 baseIdx = static_cast<u32>(mesh.vertices.size());
        for (auto v : part.vertices) {
            v.position += offset;
            mesh.vertices.push_back(v);
        }
        for (u32 idx : part.indices) mesh.indices.push_back(baseIdx + idx);
    };
    MeshData plinthBase = createBeveledBox({radius * 1.48f, 0.11f, radius * 1.48f}, 0.02f, 3);
    MeshData abacusCap = createBeveledBox({radius * 1.44f, 0.10f, radius * 1.44f}, 0.02f, 3);
    appendPart(plinthBase, {0.0f, 0.11f, 0.0f});
    appendPart(abacusCap, {0.0f, height - 0.10f, 0.0f});

    computeBounds(mesh);
    return mesh;
}

MeshData createTorusKnot(u32 p, u32 q, f32 majorR, f32 minorR, f32 tubeR, u32 segsU, u32 segsV) {
    MeshData mesh;
    mesh.name = "TorusKnot";
    constexpr f32 twoPi = glm::two_pi<f32>();

    auto knotPoint = [&](f32 t) -> glm::vec3 {
        f32 pt = static_cast<f32>(p) * t;
        f32 qt = static_cast<f32>(q) * t;
        f32 r = majorR + minorR * std::cos(qt);
        return glm::vec3(r * std::cos(pt), minorR * std::sin(qt), r * std::sin(pt));
    };

    for (u32 iu = 0; iu <= segsU; ++iu) {
        f32 u = static_cast<f32>(iu) / static_cast<f32>(segsU);
        f32 t = u * twoPi;
        glm::vec3 pos = knotPoint(t);
        glm::vec3 posNext = knotPoint(t + 0.002f);
        glm::vec3 posPrev = knotPoint(t - 0.002f);
        glm::vec3 T = safeNormalize(posNext - posPrev, glm::vec3(1, 0, 0));
        glm::vec3 up = safeNormalize(pos, glm::vec3(0, 1, 0));
        glm::vec3 B = safeNormalize(glm::cross(T, up), glm::vec3(0, 0, 1));
        glm::vec3 N = glm::cross(B, T);

        for (u32 iv = 0; iv <= segsV; ++iv) {
            f32 v = static_cast<f32>(iv) / static_cast<f32>(segsV);
            f32 angle = v * twoPi;
            glm::vec3 radial = N * std::cos(angle) + B * std::sin(angle);

            VertexGPU vert{};
            vert.position = pos + radial * tubeR;
            vert.normal = safeNormalize(radial, glm::vec3(0, 1, 0));
            vert.u = u * 6.0f;
            vert.v = v;
            vert.tangent = orthoTangent(vert.normal, T, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iu = 0; iu < segsU; ++iu) {
        for (u32 iv = 0; iv < segsV; ++iv) {
            u32 a = iu * (segsV + 1) + iv;
            u32 b = a + segsV + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);

            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createLatheChalice(u32 segsU) {
    MeshData mesh;
    mesh.name = "GlassChalice";
    constexpr f32 twoPi = glm::two_pi<f32>();

    // Closed double-walled wine glass / goblet silhouette (r, y)
    const glm::vec2 profile[] = {
        {0.000f, 0.000f},
        {0.180f, 0.000f},
        {0.185f, 0.012f},
        {0.170f, 0.024f},
        {0.032f, 0.045f},
        {0.022f, 0.140f},
        {0.024f, 0.250f},
        {0.060f, 0.285f},
        {0.195f, 0.360f},
        {0.225f, 0.480f},
        {0.195f, 0.620f},
        {0.175f, 0.630f},
        {0.165f, 0.620f},
        {0.185f, 0.480f},
        {0.160f, 0.375f},
        {0.045f, 0.305f},
        {0.000f, 0.295f}
    };
    const u32 profCount = static_cast<u32>(sizeof(profile) / sizeof(profile[0]));

    for (u32 iy = 0; iy < profCount; ++iy) {
        f32 v = static_cast<f32>(iy) / static_cast<f32>(profCount - 1);
        f32 r = profile[iy].x;
        f32 y = profile[iy].y;
        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * twoPi;
            VertexGPU vert{};
            vert.position = glm::vec3(r * std::cos(phi), y, r * std::sin(phi));
            vert.u = u;
            vert.v = v;
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iy = 0; iy + 1 < profCount; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * (segsU + 1) + ix;
            u32 b = a + segsU + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);

            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }

    recomputeNormalsAndTangents(mesh);
    return mesh;
}

MeshData createSubdividedPlane(f32 width, f32 depth, u32 segsX, u32 segsZ, bool dynamic) {
    MeshData mesh;
    mesh.name = dynamic ? "DynamicClothPlane" : "Plane";
    mesh.dynamic = dynamic;

    for (u32 iz = 0; iz <= segsZ; ++iz) {
        f32 v = static_cast<f32>(iz) / static_cast<f32>(segsZ);
        f32 z = (v - 0.5f) * depth;
        for (u32 ix = 0; ix <= segsX; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsX);
            f32 x = (u - 0.5f) * width;

            VertexGPU vert{};
            vert.position = glm::vec3(x, 0.0f, z);
            vert.normal = glm::vec3(0.0f, 1.0f, 0.0f);
            vert.u = u;
            vert.v = v;
            vert.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            mesh.vertices.push_back(vert);
        }
    }

    for (u32 iz = 0; iz < segsZ; ++iz) {
        for (u32 ix = 0; ix < segsX; ++ix) {
            u32 a = iz * (segsX + 1) + ix;
            u32 b = a + segsX + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);

            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createArchway(f32 spanWidth, f32 totalHeight, f32 depth, f32 pillarWidth, u32 archSegs) {
    MeshData mesh;
    mesh.name = "Archway";

    f32 innerR = std::max(0.2f, spanWidth * 0.5f - pillarWidth);
    f32 outerR = spanWidth * 0.5f;
    f32 archCenterY = totalHeight - outerR;
    f32 hz = depth * 0.5f;
    constexpr f32 pi = glm::pi<f32>();

    auto appendMesh = [&](const MeshData& part, glm::vec3 offset) {
        u32 base = static_cast<u32>(mesh.vertices.size());
        for (auto v : part.vertices) {
            v.position += offset;
            mesh.vertices.push_back(v);
        }
        for (u32 idx : part.indices) {
            mesh.indices.push_back(base + idx);
        }
    };

    // Left and right beveled pillars up to arch springline + impost capitals
    f32 pillarH = std::max(0.4f, archCenterY);
    MeshData pillar = createBeveledBox({pillarWidth * 0.5f, pillarH * 0.5f, hz}, 0.025f, 3);
    MeshData impost = createBeveledBox({pillarWidth * 0.57f, 0.11f, hz + 0.05f}, 0.02f, 3);
    appendMesh(pillar, {-innerR - pillarWidth * 0.5f, pillarH * 0.5f, 0.0f});
    appendMesh(pillar, { innerR + pillarWidth * 0.5f, pillarH * 0.5f, 0.0f});
    appendMesh(impost, {-innerR - pillarWidth * 0.5f, pillarH - 0.08f, 0.0f});
    appendMesh(impost, { innerR + pillarWidth * 0.5f, pillarH - 0.08f, 0.0f});

    // Extruded arch ring segments
    for (u32 i = 0; i < archSegs; ++i) {
        f32 a0 = pi * static_cast<f32>(i) / static_cast<f32>(archSegs);
        f32 a1 = pi * static_cast<f32>(i + 1) / static_cast<f32>(archSegs);
        glm::vec2 p0In(innerR * std::cos(a0), archCenterY + innerR * std::sin(a0));
        glm::vec2 p0Out(outerR * std::cos(a0), archCenterY + outerR * std::sin(a0));
        glm::vec2 p1In(innerR * std::cos(a1), archCenterY + innerR * std::sin(a1));
        glm::vec2 p1Out(outerR * std::cos(a1), archCenterY + outerR * std::sin(a1));

        auto addQuad = [&](glm::vec3 q0, glm::vec3 q1, glm::vec3 q2, glm::vec3 q3, glm::vec3 n) {
            u32 base = static_cast<u32>(mesh.vertices.size());
            glm::vec3 pts[4] = {q0, q1, q2, q3};
            glm::vec2 uvs[4] = {{0,0}, {1,0}, {1,1}, {0,1}};
            glm::vec4 tan = orthoTangent(n, q1 - q0, 1.0f);
            for (int k = 0; k < 4; ++k) {
                VertexGPU v{};
                v.position = pts[k];
                v.normal = n;
                v.u = uvs[k].x;
                v.v = uvs[k].y;
                v.tangent = tan;
                mesh.vertices.push_back(v);
            }
            mesh.indices.push_back(base + 0);
            mesh.indices.push_back(base + 1);
            mesh.indices.push_back(base + 2);
            mesh.indices.push_back(base + 0);
            mesh.indices.push_back(base + 2);
            mesh.indices.push_back(base + 3);
        };

        // Front (+Z), Back (-Z), Inner intrados, Outer extrados
        addQuad({p0In.x, p0In.y, hz}, {p0Out.x, p0Out.y, hz}, {p1Out.x, p1Out.y, hz}, {p1In.x, p1In.y, hz}, {0,0,1});
        addQuad({p1In.x, p1In.y,-hz}, {p1Out.x, p1Out.y,-hz}, {p0Out.x, p0Out.y,-hz}, {p0In.x, p0In.y,-hz}, {0,0,-1});
        glm::vec3 nIn = safeNormalize({-std::cos((a0 + a1) * 0.5f), -std::sin((a0 + a1) * 0.5f), 0.0f}, {0,-1,0});
        glm::vec3 nOut = -nIn;
        addQuad({p0In.x, p0In.y,-hz}, {p0In.x, p0In.y, hz}, {p1In.x, p1In.y, hz}, {p1In.x, p1In.y,-hz}, nIn);
        addQuad({p1Out.x, p1Out.y,-hz}, {p1Out.x, p1Out.y, hz}, {p0Out.x, p0Out.y, hz}, {p0Out.x, p0Out.y,-hz}, nOut);
    }

    computeBounds(mesh);
    return mesh;
}

static MeshData createLatheProfile(const std::vector<glm::vec2>& profile, u32 segsU, const std::string& name) {
    MeshData mesh;
    mesh.name = name;
    constexpr f32 twoPi = glm::two_pi<f32>();
    u32 profCount = static_cast<u32>(profile.size());
    for (u32 iy = 0; iy < profCount; ++iy) {
        f32 v = static_cast<f32>(iy) / static_cast<f32>(profCount - 1);
        f32 r = profile[iy].x;
        f32 y = profile[iy].y;
        for (u32 ix = 0; ix <= segsU; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsU);
            f32 phi = u * twoPi;
            VertexGPU vert{};
            vert.position = glm::vec3(r * std::cos(phi), y, r * std::sin(phi));
            vert.u = u * 2.0f;
            vert.v = v * 2.0f;
            mesh.vertices.push_back(vert);
        }
    }
    for (u32 iy = 0; iy + 1 < profCount; ++iy) {
        for (u32 ix = 0; ix < segsU; ++ix) {
            u32 a = iy * (segsU + 1) + ix;
            u32 b = a + segsU + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(b);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);
            mesh.indices.push_back(b + 1);
        }
    }
    recomputeNormalsAndTangents(mesh);
    return mesh;
}

MeshData createShaderBall(f32 radius) {
    constexpr f32 pi = glm::pi<f32>();
    std::vector<glm::vec2> prof;

    // Flat bottom base collar
    prof.push_back({0.0f, -radius * 0.88f});
    prof.push_back({radius * 0.48f, -radius * 0.88f});
    prof.push_back({radius * 0.54f, -radius * 0.85f});

    // Continuous sculpted sphere with smooth equatorial & upper bevel grooves
    const int segsV = 64;
    for (int i = 0; i <= segsV; ++i) {
        f32 t = static_cast<f32>(i) / static_cast<f32>(segsV);
        f32 theta = glm::mix(0.84f * pi, 0.0f, t);

        f32 rScale = 1.0f;
        // Smooth recessed equatorial bevel groove (theta ~ 0.43..0.57 pi)
        if (theta > 0.43f * pi && theta < 0.57f * pi) {
            f32 g = (theta - 0.50f * pi) / (0.07f * pi); // -1..1
            f32 smoothDip = 0.5f * (1.0f + std::cos(g * pi));
            rScale -= 0.16f * smoothDip;
        }
        // Subtle secondary accent bevel ring (theta ~ 0.25..0.29 pi)
        if (theta > 0.24f * pi && theta < 0.30f * pi) {
            f32 g = (theta - 0.27f * pi) / (0.03f * pi);
            f32 smoothDip = 0.5f * (1.0f + std::cos(g * pi));
            rScale -= 0.06f * smoothDip;
        }

        f32 r = radius * rScale * std::sin(theta);
        f32 y = radius * rScale * std::cos(theta);
        if (i == segsV) { r = 0.0f; y = radius; }
        prof.push_back({r, y});
    }

    return createLatheProfile(prof, 84, "ShaderBall");
}

MeshData createSculptureStand(f32 baseRadius, f32 height) {
    std::vector<glm::vec2> prof = {
        {0.0f, 0.0f},
        {baseRadius, 0.0f},
        {baseRadius, height * 0.18f},
        {baseRadius * 0.82f, height * 0.28f},
        {baseRadius * 0.28f, height * 0.42f},
        {baseRadius * 0.24f, height * 0.84f},
        {baseRadius * 0.54f, height * 0.94f},
        {baseRadius * 0.56f, height},
        {baseRadius * 0.44f, height},
        {0.0f, height * 0.90f}
    };
    return createLatheProfile(prof, 64, "SculptureStand");
}

MeshData createCurtainRod(f32 width, f32 radius) {
    MeshData mesh;
    mesh.name = "CurtainRod";
    auto appendPart = [&](const MeshData& part, glm::vec3 offset, glm::vec3 rotDeg = {0,0,0}) {
        glm::mat4 rot = glm::mat4_cast(glm::quat(glm::radians(rotDeg)));
        u32 base = static_cast<u32>(mesh.vertices.size());
        for (auto v : part.vertices) {
            v.position = glm::vec3(rot * glm::vec4(v.position, 1.0f)) + offset;
            v.normal = glm::normalize(glm::vec3(rot * glm::vec4(v.normal, 0.0f)));
            mesh.vertices.push_back(v);
        }
        for (u32 idx : part.indices) mesh.indices.push_back(base + idx);
    };

    // Main horizontal rod + end finials + 5 hanging rings
    appendPart(createBeveledBox({width * 0.5f, radius, radius}, radius * 0.45f, 3), {0.0f, 0.0f, 0.0f});
    appendPart(createUVSphere(radius * 2.0f, 24, 16), {-width * 0.5f, 0.0f, 0.0f});
    appendPart(createUVSphere(radius * 2.0f, 24, 16), { width * 0.5f, 0.0f, 0.0f});
    for (int i = 0; i < 5; ++i) {
        f32 frac = static_cast<f32>(i) / 4.0f - 0.5f;
        appendPart(createUVSphere(radius * 1.45f, 20, 14), {frac * (width * 0.88f), -radius * 0.7f, 0.0f});
    }
    computeBounds(mesh);
    return mesh;
}

MeshData createCurvedBackdrop(f32 width, f32 depth, f32 backHeight, f32 curveRadius) {
    MeshData mesh;
    mesh.name = "CurvedBackdrop";

    u32 segsX = 8;
    u32 segsProfile = 28;
    f32 flatFloor = std::max(1.0f, depth - curveRadius);
    f32 arcLen = glm::half_pi<f32>() * curveRadius;
    f32 wallLen = std::max(0.5f, backHeight - curveRadius);
    f32 totalLen = flatFloor + arcLen + wallLen;

    for (u32 ip = 0; ip <= segsProfile; ++ip) {
        f32 t = static_cast<f32>(ip) / static_cast<f32>(segsProfile);
        f32 s = t * totalLen;
        glm::vec3 p(0.0f);
        glm::vec3 n(0.0f, 1.0f, 0.0f);
        if (s <= flatFloor) {
            p = glm::vec3(0.0f, 0.0f, depth * 0.5f - s);
            n = glm::vec3(0.0f, 1.0f, 0.0f);
        } else if (s <= flatFloor + arcLen) {
            f32 a = (s - flatFloor) / curveRadius; // 0 .. pi/2
            f32 zCenter = depth * 0.5f - flatFloor;
            p = glm::vec3(0.0f, curveRadius * (1.0f - std::cos(a)), zCenter - curveRadius * std::sin(a));
            n = glm::vec3(0.0f, std::cos(a), std::sin(a));
        } else {
            f32 h = s - flatFloor - arcLen;
            f32 zWall = depth * 0.5f - flatFloor - curveRadius;
            p = glm::vec3(0.0f, curveRadius + h, zWall);
            n = glm::vec3(0.0f, 0.0f, 1.0f);
        }

        for (u32 ix = 0; ix <= segsX; ++ix) {
            f32 u = static_cast<f32>(ix) / static_cast<f32>(segsX);
            f32 x = (u - 0.5f) * width;
            VertexGPU v{};
            v.position = glm::vec3(x, p.y, p.z);
            v.normal = safeNormalize(n, glm::vec3(0, 1, 0));
            v.u = u * 4.0f;
            v.v = t * 4.0f;
            v.tangent = glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            mesh.vertices.push_back(v);
        }
    }

    for (u32 ip = 0; ip < segsProfile; ++ip) {
        for (u32 ix = 0; ix < segsX; ++ix) {
            u32 a = ip * (segsX + 1) + ix;
            u32 b = a + segsX + 1;
            mesh.indices.push_back(a);
            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b);

            mesh.indices.push_back(a + 1);
            mesh.indices.push_back(b + 1);
            mesh.indices.push_back(b);
        }
    }

    computeBounds(mesh);
    return mesh;
}

namespace {
// Append a crisp flat-shaded convex polygon with exact outward winding & per-facet normal
void appendGemFacet(MeshData& mesh, const std::vector<glm::vec3>& poly, glm::vec3 interiorCenter) {
    if (poly.size() < 3) return;
    glm::vec3 centroid(0.0f);
    for (const auto& p : poly) centroid += p;
    centroid /= static_cast<f32>(poly.size());

    glm::vec3 n = glm::cross(poly[1] - poly[0], poly[2] - poly[0]);
    if (glm::dot(n, n) < 1e-12f) return;
    n = glm::normalize(n);

    bool flip = (glm::dot(n, centroid - interiorCenter) < 0.0f);
    if (flip) n = -n;

    glm::vec3 ref = (std::abs(n.y) < 0.9f) ? glm::vec3(0.0f, 1.0f, 0.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
    glm::vec3 t = glm::normalize(glm::cross(ref, n));
    glm::vec3 b = glm::cross(n, t);

    u32 base = static_cast<u32>(mesh.vertices.size());
    for (const auto& p : poly) {
        VertexGPU v{};
        v.position = p;
        v.normal = n;
        v.u = glm::dot(p - centroid, t) * 2.0f + 0.5f;
        v.v = glm::dot(p - centroid, b) * 2.0f + 0.5f;
        v.tangent = glm::vec4(t, 1.0f);
        v.color = glm::vec4(1.0f);
        mesh.vertices.push_back(v);
    }
    for (std::size_t i = 1; i + 1 < poly.size(); ++i) {
        if (!flip) {
            mesh.indices.push_back(base);
            mesh.indices.push_back(base + static_cast<u32>(i));
            mesh.indices.push_back(base + static_cast<u32>(i + 1));
        } else {
            mesh.indices.push_back(base);
            mesh.indices.push_back(base + static_cast<u32>(i + 1));
            mesh.indices.push_back(base + static_cast<u32>(i));
        }
    }
}

MeshData buildFacetedRingGem(const std::string& name, const std::vector<std::vector<glm::vec3>>& rings,
                             glm::vec3 culet, bool capTop) {
    MeshData mesh;
    mesh.name = name;
    glm::vec3 center(0.0f);
    u32 count = 0;
    for (const auto& r : rings) {
        for (const auto& p : r) { center += p; ++count; }
    }
    center += culet;
    center /= static_cast<f32>(count + 1);

    if (capTop && !rings.empty()) {
        appendGemFacet(mesh, rings.front(), center);
    }
    for (std::size_t ri = 0; ri + 1 < rings.size(); ++ri) {
        const auto& a = rings[ri];
        const auto& b = rings[ri + 1];
        std::size_t n = a.size();
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t j = (i + 1) % n;
            appendGemFacet(mesh, {a[i], a[j], b[j], b[i]}, center);
        }
    }
    if (!rings.empty()) {
        const auto& last = rings.back();
        std::size_t n = last.size();
        for (std::size_t i = 0; i < n; ++i) {
            std::size_t j = (i + 1) % n;
            appendGemFacet(mesh, {last[i], last[j], culet}, center);
        }
    }
    computeBounds(mesh);
    return mesh;
}
} // namespace

MeshData createBrilliantCutGem(f32 radius) {
    // Authentic 57-facet Tolkowsky Round Brilliant cut (table + 8 star + 8 kite/bezel + 16 upper girdle + girdle + 16 lower girdle + 8 pavilion mains)
    MeshData mesh;
    mesh.name = "BrilliantCutGem";

    const f32 yCulet   = 0.0f;
    const f32 yPavMid  = radius * 0.56f;
    const f32 yGirdBot = radius * 0.86f;
    const f32 yGirdTop = radius * 0.90f;
    const f32 yStar    = radius * 1.07f;
    const f32 yTable   = radius * 1.22f;

    const f32 rTable   = radius * 0.57f;
    const f32 rStar    = radius * 0.78f;
    const f32 rGird    = radius;
    const f32 rPavMid  = radius * 0.44f;

    auto pt = [](f32 r, f32 y, f32 ang) {
        return glm::vec3(r * std::cos(ang), y, r * std::sin(ang));
    };

    glm::vec3 culet(0.0f, yCulet, 0.0f);
    glm::vec3 center(0.0f, radius * 0.72f, 0.0f);

    std::vector<glm::vec3> tablePts(8), starPts(8), pavMidPts(8);
    std::vector<glm::vec3> gTop(16), gBot(16);
    for (int i = 0; i < 8; ++i) {
        f32 a0 = (static_cast<f32>(i) / 8.0f) * glm::two_pi<f32>();
        f32 aHalf = ((static_cast<f32>(i) + 0.5f) / 8.0f) * glm::two_pi<f32>();
        tablePts[i]  = pt(rTable, yTable, a0);
        starPts[i]   = pt(rStar,  yStar,  aHalf);
        pavMidPts[i] = pt(rPavMid, yPavMid, aHalf);
    }
    for (int i = 0; i < 16; ++i) {
        f32 a = (static_cast<f32>(i) / 16.0f) * glm::two_pi<f32>();
        gTop[i] = pt(rGird, yGirdTop, a);
        gBot[i] = pt(rGird, yGirdBot, a);
    }

    // 1. Octagonal Table
    appendGemFacet(mesh, tablePts, center);

    // 2. 8 Star facets + 8 Bezel (kite) facets + 16 Upper Girdle facets
    for (int i = 0; i < 8; ++i) {
        int iNext = (i + 1) % 8;
        int iPrev = (i + 7) % 8;
        int g0 = (i * 2) % 16;
        int g1 = (i * 2 + 1) % 16;
        int g2 = (i * 2 + 2) % 16;
        // Star triangle between table edge and star vertex
        appendGemFacet(mesh, {tablePts[i], tablePts[iNext], starPts[i]}, center);
        // Bezel kite facet (table[i] -> star[i] -> gTop[g0] -> star[iPrev])
        appendGemFacet(mesh, {tablePts[i], starPts[i], gTop[g0], starPts[iPrev]}, center);
        // Two upper girdle triangles flanking star[i]
        appendGemFacet(mesh, {starPts[i], gTop[g1], gTop[g0]}, center);
        appendGemFacet(mesh, {starPts[i], gTop[g2], gTop[g1]}, center);
    }

    // 3. 16 Girdle strip facets
    for (int i = 0; i < 16; ++i) {
        int j = (i + 1) % 16;
        appendGemFacet(mesh, {gTop[i], gTop[j], gBot[j], gBot[i]}, center);
    }

    // 4. 16 Lower Girdle facets + 8 Pavilion Main kites
    for (int i = 0; i < 8; ++i) {
        int iPrev = (i + 7) % 8;
        int g0 = (i * 2) % 16;
        int g1 = (i * 2 + 1) % 16;
        int g2 = (i * 2 + 2) % 16;
        // Two lower girdle triangles
        appendGemFacet(mesh, {gBot[g0], gBot[g1], pavMidPts[i]}, center);
        appendGemFacet(mesh, {gBot[g1], gBot[g2], pavMidPts[i]}, center);
        // Pavilion main kite (gBot[g0] -> pavMid[i] -> culet -> pavMid[iPrev])
        appendGemFacet(mesh, {gBot[g0], pavMidPts[i], culet, pavMidPts[iPrev]}, center);
    }

    computeBounds(mesh);
    return mesh;
}

MeshData createEmeraldCutGem(f32 radius) {
    // Classic elongated octagonal 3-step Emerald cut
    auto makeOctRing = [&](f32 sx, f32 sz, f32 chamfer, f32 y) {
        f32 cx = sx * (1.0f - chamfer);
        f32 cz = sz * (1.0f - chamfer);
        return std::vector<glm::vec3>{
            { cx, y,  sz}, { sx, y,  cz}, { sx, y, -cz}, { cx, y, -sz},
            {-cx, y, -sz}, {-sx, y, -cz}, {-sx, y,  cz}, {-cx, y,  sz}
        };
    };
    f32 rx = radius * 1.18f;
    f32 rz = radius * 0.86f;
    std::vector<std::vector<glm::vec3>> rings = {
        makeOctRing(rx * 0.62f, rz * 0.60f, 0.24f, radius * 1.18f), // Table
        makeOctRing(rx * 0.78f, rz * 0.77f, 0.24f, radius * 1.07f), // Crown step 1
        makeOctRing(rx * 0.92f, rz * 0.91f, 0.24f, radius * 0.94f), // Crown step 2
        makeOctRing(rx * 1.00f, rz * 1.00f, 0.24f, radius * 0.84f), // Girdle top
        makeOctRing(rx * 1.00f, rz * 1.00f, 0.24f, radius * 0.78f), // Girdle bottom
        makeOctRing(rx * 0.74f, rz * 0.72f, 0.24f, radius * 0.48f), // Pavilion step 1
        makeOctRing(rx * 0.42f, rz * 0.38f, 0.24f, radius * 0.20f)  // Pavilion step 2
    };
    return buildFacetedRingGem("EmeraldCutGem", rings, {0.0f, 0.0f, 0.0f}, true);
}

MeshData createCushionCutGem(f32 radius) {
    // Rounded pillow-shaped Cushion brilliant cut (16-sided superellipse rings)
    auto makeCushionRing = [&](f32 r, f32 y, f32 phase) {
        std::vector<glm::vec3> pts(16);
        for (int i = 0; i < 16; ++i) {
            f32 a = (static_cast<f32>(i) / 16.0f) * glm::two_pi<f32>() + phase;
            f32 ca = std::cos(a), sa = std::sin(a);
            f32 sx = (ca >= 0.0f ? 1.0f : -1.0f) * std::pow(std::abs(ca), 0.72f);
            f32 sz = (sa >= 0.0f ? 1.0f : -1.0f) * std::pow(std::abs(sa), 0.72f);
            pts[i] = glm::vec3(sx * r * 1.06f, y, sz * r * 0.96f);
        }
        return pts;
    };
    std::vector<std::vector<glm::vec3>> rings = {
        makeCushionRing(radius * 0.58f, radius * 1.24f, 0.0f),
        makeCushionRing(radius * 0.82f, radius * 1.08f, glm::pi<f32>() / 16.0f),
        makeCushionRing(radius * 1.00f, radius * 0.88f, 0.0f),
        makeCushionRing(radius * 1.00f, radius * 0.83f, 0.0f),
        makeCushionRing(radius * 0.62f, radius * 0.44f, glm::pi<f32>() / 16.0f)
    };
    return buildFacetedRingGem("CushionCutGem", rings, {0.0f, 0.0f, 0.0f}, true);
}

MeshData createPearCutGem(f32 radius) {
    // Teardrop Pear brilliant cut (16-sided pear profile rings)
    auto makePearRing = [&](f32 r, f32 y, f32 phase) {
        std::vector<glm::vec3> pts(16);
        for (int i = 0; i < 16; ++i) {
            f32 a = (static_cast<f32>(i) / 16.0f) * glm::two_pi<f32>() + phase;
            f32 ca = std::cos(a), sa = std::sin(a);
            // Taper sharply toward +X point, full rounded lobe toward -X
            f32 pinch = 1.0f - 0.34f * std::max(0.0f, ca) - 0.14f * std::pow(std::max(0.0f, ca), 2.0f);
            f32 x = (ca > 0.0f ? ca * 1.38f : ca * 0.92f) * r;
            f32 z = sa * pinch * 0.88f * r;
            pts[i] = glm::vec3(x, y, z);
        }
        return pts;
    };
    std::vector<std::vector<glm::vec3>> rings = {
        makePearRing(radius * 0.56f, radius * 1.20f, 0.0f),
        makePearRing(radius * 0.80f, radius * 1.04f, glm::pi<f32>() / 16.0f),
        makePearRing(radius * 1.00f, radius * 0.84f, 0.0f),
        makePearRing(radius * 1.00f, radius * 0.80f, 0.0f),
        makePearRing(radius * 0.56f, radius * 0.42f, glm::pi<f32>() / 16.0f)
    };
    return buildFacetedRingGem("PearCutGem", rings, {0.0f, 0.0f, 0.0f}, true);
}

MeshData createPrincessCutGem(f32 radius) {
    // Sharp square Princess cut with chevron crown & deep inverted-pyramid pavilion
    auto makeSqRing = [&](f32 s, f32 y, f32 midBulge) {
        f32 m = s * midBulge;
        return std::vector<glm::vec3>{
            { s, y,  s}, { m, y,  0}, { s, y, -s}, { 0, y, -m},
            {-s, y, -s}, {-m, y,  0}, {-s, y,  s}, { 0, y,  m}
        };
    };
    std::vector<std::vector<glm::vec3>> rings = {
        makeSqRing(radius * 0.64f, radius * 1.28f, 1.00f),
        makeSqRing(radius * 0.86f, radius * 1.10f, 1.04f),
        makeSqRing(radius * 0.96f, radius * 0.96f, 1.00f),
        makeSqRing(radius * 0.96f, radius * 0.91f, 1.00f),
        makeSqRing(radius * 0.62f, radius * 0.50f, 1.06f),
        makeSqRing(radius * 0.30f, radius * 0.22f, 1.04f)
    };
    return buildFacetedRingGem("PrincessCutGem", rings, {0.0f, 0.0f, 0.0f}, true);
}

} // namespace procedural
} // namespace aether
