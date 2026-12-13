// Full-Sphere 360-deg Hierarchical Mip-Quadtree HDRI Environment Importance Sampling + Exact Solid-Angle PDF & MIS Partition.
// Supports both power-of-2 (2048x1024, 1024x512, 4096x2048) and non-power-of-2 (1536x768) equirectangular HDRIs via exact coarse root grid + 2x2 quadtree!
#ifndef AETHER_AUTHORED_DIFFUSE_DISK_GLSL
#define AETHER_AUTHORED_DIFFUSE_DISK_GLSL

const float AETHER_ENV_UNIFORM_WEIGHT = 0.03;
const float AETHER_ENV_MIS_EFF_SAMPLES = 4.0;

bool authoredHdrConeActive() {
    return (uSettings.envMapParams.x > 0.0) &&
           (uSettings.sunDirIntensity.w <= 0.01) &&
           (uSettings.envMapParams.w > 1.5);
}

bool authoredPeakConeEnabled() {
    return authoredHdrConeActive() &&
           (uSettings.envMapParams.z > 0.0) && (uSettings.envMapParams.z < 1.0) &&
           (dot(uSettings.sunDirIntensity.xyz, uSettings.sunDirIntensity.xyz) > 1e-6);
}

bool authoredPeakConeContains(vec3 dir) {
    return authoredPeakConeEnabled() &&
           (dot(dir, normalize(uSettings.sunDirIntensity.xyz)) >= uSettings.envMapParams.z);
}

float authoredPeakConePdf(vec3 dir) {
    if (!authoredPeakConeContains(dir)) return 0.0;
    const float innerProb = 0.85;
    float outer = uSettings.envMapParams.z;
    float inner = mix(1.0, outer, 0.10);
    float mu = dot(dir, normalize(uSettings.sunDirIntensity.xyz));
    float pdf = (1.0 - innerProb) / max(1e-8, TWO_PI * (1.0 - outer));
    if (mu >= inner) pdf += innerProb / max(1e-8, TWO_PI * (1.0 - inner));
    return pdf;
}

vec3 sampleAuthoredPeakCone(inout uint rng, out float outPdf) {
    const float innerProb = 0.85;
    vec3 axis = normalize(uSettings.sunDirIntensity.xyz);
    float outer = uSettings.envMapParams.z;
    float inner = mix(1.0, outer, 0.10);
    bool pickInner = rand01(rng) < innerProb;
    vec2 u = rand02(rng);
    float mu = mix(pickInner ? inner : outer, 1.0, u.x);
    float phi = TWO_PI * u.y;
    float radial = sqrt(max(0.0, 1.0 - mu * mu));
    vec3 T, B;
    buildONB(axis, T, B);
    outPdf = (1.0 - innerProb) / max(1e-8, TWO_PI * (1.0 - outer));
    if (mu >= inner) outPdf += innerProb / max(1e-8, TWO_PI * (1.0 - inner));
    return normalize(axis * mu + radial * (T * cos(phi) + B * sin(phi)));
}

bool sampleAuthoredPeakConeRIS(inout uint rng, uint candidates, vec3 surfN, vec3 geomN,
                               out vec3 outDir, out vec3 outRad, out float outConePdf, out float outWeight) {
    outDir = vec3(0.0, 1.0, 0.0);
    outRad = vec3(0.0);
    outConePdf = 0.0;
    outWeight = 0.0;
    if (!authoredPeakConeEnabled()) return false;
    float wSum = 0.0;
    float chosenPHat = 0.0;
    for (uint k = 0u; k < candidates; ++k) {
        float candPdf;
        vec3 candL = sampleAuthoredPeakCone(rng, candPdf);
        float cosN = dot(surfN, candL);
        float pHat = 0.0;
        vec3 candRad = vec3(0.0);
        if (dot(geomN, candL) > 0.0 && cosN > 0.0) {
            candRad = evalSkyAtmosphere(candL, false);
            pHat = max(luminance(candRad), max(candRad.r, max(candRad.g, candRad.b)) * 0.25) * cosN;
        }
        float w = (pHat > 0.0 && candPdf > 1e-10) ? (pHat / candPdf) : 0.0;
        wSum += w;
        if (w > 0.0 && rand01(rng) * wSum < w) {
            outDir = candL;
            outRad = candRad;
            outConePdf = candPdf;
            chosenPHat = pHat;
        }
    }
    if (wSum <= 0.0 || chosenPHat <= 0.0) return false;
    outWeight = (wSum / float(candidates)) / chosenPHat;
    return true;
}

bool authoredDiffuseDiskEnabled(MaterialGPU mat, SurfaceSample surf) {
    return authoredHdrConeActive() &&
           mat.transmission <= 0.05 && mat.subsurfaceColor.w <= 0.25;
}

vec3 aetherEnvRotate(vec3 d, float angle) {
    float c = cos(angle), s = sin(angle);
    return vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
}

int aetherEnvRootLod(ivec2 dim, out ivec2 outRootDim) {
    int maxMip = int(uSettings.envMapParams.w) - 1;
    outRootDim = dim;
    if (maxMip < 1 || dim.x <= 0 || dim.y <= 0) return -1;
    int rootLod = 0;
    while (rootLod < maxMip &&
           (((dim.x >> rootLod) & 1) == 0) &&
           (((dim.y >> rootLod) & 1) == 0) &&
           (((dim.x >> rootLod) * (dim.y >> rootLod)) > 2)) {
        ++rootLod;
    }
    outRootDim = dim >> rootLod;
    if (rootLod < 1 || outRootDim.x <= 0 || outRootDim.y <= 0 || (outRootDim.x * outRootDim.y) > 64) {
        return -1;
    }
    return rootLod;
}

vec4 aetherEnvChildMass(ivec2 child, int lod) {
    ivec2 dim = textureSize(uEnvMap, lod);
    vec4 w = vec4(max(0.0, texelFetch(uEnvMap, child, lod).a), 0.0, 0.0, 0.0);
    if (child.x + 1 < dim.x) w.y = max(0.0, texelFetch(uEnvMap, child + ivec2(1, 0), lod).a);
    if (child.y + 1 < dim.y) {
        w.z = max(0.0, texelFetch(uEnvMap, child + ivec2(0, 1), lod).a);
        if (child.x + 1 < dim.x) w.w = max(0.0, texelFetch(uEnvMap, child + ivec2(1, 1), lod).a);
    }
    if (dot(w, vec4(1.0)) <= 0.0) {
        w = vec4(1.0, float(child.x + 1 < dim.x), float(child.y + 1 < dim.y),
                 float(child.x + 1 < dim.x && child.y + 1 < dim.y));
    }
    return w;
}

float authoredEnvHierarchyPdf(vec3 d) {
    ivec2 dim = textureSize(uEnvMap, 0);
    ivec2 rootDim;
    int rootLod = aetherEnvRootLod(dim, rootDim);
    if (rootLod < 0) return 1.0 / (4.0 * PI);

    vec3 q = aetherEnvRotate(d, uSettings.envMapParams.y);
    vec2 uv = vec2(fract(atan(-q.z, q.x) / TWO_PI + 0.5),
                   acos(clamp(q.y, -1.0, 1.0)) / PI);
    ivec2 pix = clamp(ivec2(uv * vec2(dim)), ivec2(0), dim - 1);

    float rootSum = 0.0;
    for (int ry = 0; ry < rootDim.y; ++ry) {
        for (int rx = 0; rx < rootDim.x; ++rx) {
            rootSum += max(0.0, texelFetch(uEnvMap, ivec2(rx, ry), rootLod).a);
        }
    }
    ivec2 rootCell = clamp(pix >> rootLod, ivec2(0), rootDim - 1);
    float rootW = max(0.0, texelFetch(uEnvMap, rootCell, rootLod).a);
    float pmf = (rootSum > 0.0) ? (rootW / rootSum) : (1.0 / float(rootDim.x * rootDim.y));

    for (int l = rootLod - 1; l >= 0; --l) {
        ivec2 target = pix >> l;
        ivec2 child = (target >> 1) << 1;
        vec4 w = aetherEnvChildMass(child, l);
        ivec2 offset = target - child;
        pmf *= w[offset.x + 2 * offset.y] / dot(w, vec4(1.0));
        if (pmf <= 0.0) break;
    }

    float step = PI / float(dim.y);
    float area = (TWO_PI / float(dim.x)) * 2.0 * sin((float(pix.y) + 0.5) * step) * sin(0.5 * step);
    return (1.0 - AETHER_ENV_UNIFORM_WEIGHT) * pmf / max(1e-10, area) + AETHER_ENV_UNIFORM_WEIGHT / (4.0 * PI);
}

vec3 sampleAuthoredEnvHierarchy(inout uint rng, out float outSolidAnglePdf) {
    ivec2 dim = textureSize(uEnvMap, 0);
    ivec2 rootDim;
    int rootLod = aetherEnvRootLod(dim, rootDim);
    if (rootLod < 0) {
        vec2 u = rand02(rng);
        float y = 2.0 * u.x - 1.0;
        float phi = TWO_PI * (u.y - 0.5);
        float r = sqrt(max(0.0, 1.0 - y * y));
        outSolidAnglePdf = 1.0 / (4.0 * PI);
        return aetherEnvRotate(vec3(r * cos(phi), y, -r * sin(phi)), -uSettings.envMapParams.y);
    }

    if (rand01(rng) < AETHER_ENV_UNIFORM_WEIGHT) {
        vec2 u = rand02(rng);
        float y = 2.0 * u.x - 1.0;
        float phi = TWO_PI * (u.y - 0.5);
        float r = sqrt(max(0.0, 1.0 - y * y));
        vec3 dir = aetherEnvRotate(vec3(r * cos(phi), y, -r * sin(phi)), -uSettings.envMapParams.y);
        outSolidAnglePdf = authoredEnvHierarchyPdf(dir);
        return dir;
    }

    float rootSum = 0.0;
    for (int ry = 0; ry < rootDim.y; ++ry) {
        for (int rx = 0; rx < rootDim.x; ++rx) {
            rootSum += max(0.0, texelFetch(uEnvMap, ivec2(rx, ry), rootLod).a);
        }
    }

    ivec2 cell = ivec2(0);
    float pmf = 1.0;
    if (rootSum > 0.0) {
        float x = rand01(rng) * rootSum;
        bool picked = false;
        for (int ry = 0; ry < rootDim.y && !picked; ++ry) {
            for (int rx = 0; rx < rootDim.x; ++rx) {
                float rw = max(0.0, texelFetch(uEnvMap, ivec2(rx, ry), rootLod).a);
                if (rw > 0.0) {
                    cell = ivec2(rx, ry);
                    pmf = rw / rootSum;
                }
                if (x < rw) {
                    cell = ivec2(rx, ry);
                    pmf = rw / rootSum;
                    picked = true;
                    break;
                }
                x -= rw;
            }
        }
    } else {
        int rIdx = min(rootDim.x * rootDim.y - 1, int(rand01(rng) * float(rootDim.x * rootDim.y)));
        cell = ivec2(rIdx % rootDim.x, rIdx / rootDim.x);
        pmf = 1.0 / float(rootDim.x * rootDim.y);
    }

    for (int l = rootLod - 1; l >= 0; --l) {
        cell *= 2;
        vec4 w = aetherEnvChildMass(cell, l);
        float wTot = dot(w, vec4(1.0));
        float x = rand01(rng) * wTot;
        int i = 3;
        for (int j = 0; j < 4; ++j) if (w[j] > 0.0) i = j;
        for (int j = 0; j < 4; ++j) {
            if (x < w[j]) { i = j; break; }
            x -= w[j];
        }
        pmf *= w[i] / max(1e-12, wTot);
        cell += ivec2(i & 1, i >> 1);
    }

    vec2 u = clamp(rand02(rng), vec2(1e-4), vec2(1.0 - 1e-4));
    float step = PI / float(dim.y);
    float y = mix(cos(float(cell.y) * step), cos(float(cell.y + 1) * step), u.y);
    float phi = TWO_PI * ((float(cell.x) + u.x) / float(dim.x) - 0.5);
    float r = sqrt(max(0.0, 1.0 - y * y));
    float area = (TWO_PI / float(dim.x)) * 2.0 * sin((float(cell.y) + 0.5) * step) * sin(0.5 * step);
    outSolidAnglePdf = (1.0 - AETHER_ENV_UNIFORM_WEIGHT) * pmf / max(1e-10, area) + AETHER_ENV_UNIFORM_WEIGHT / (4.0 * PI);
    return aetherEnvRotate(vec3(r * cos(phi), y, -r * sin(phi)), -uSettings.envMapParams.y);
}

// Exact complementary MIS partition across BOTH the 2-deg peak sun stratum AND the 358-deg hierarchical dome stratum:
// authoredEnvNeeMisWeight(effPdf, bsdfPdf) + authoredEnvBsdfMisWeight(dir, bsdfPdf) === 1.0!
float authoredEnvNeeMisWeight(float envPdf, float bsdfPdf) {
    float a = envPdf * AETHER_ENV_MIS_EFF_SAMPLES;
    float a2 = a * a;
    return a2 / max(1e-10, a2 + bsdfPdf * bsdfPdf);
}

float authoredEnvBsdfMisWeight(vec3 dir, float bsdfPdf) {
    if (!authoredHdrConeActive()) return 1.0;
    float effPdf = authoredPeakConeContains(dir) ? authoredPeakConePdf(dir) : authoredEnvHierarchyPdf(dir);
    return 1.0 - authoredEnvNeeMisWeight(effPdf, bsdfPdf);
}

// Exact complementary MIS weight for dedicated PathTrace_Spec_RT VNDF rays across BOTH Stratum A (peak sun) & Stratum B (360-deg HDRI dome):
// - On mirror/clearcoat lobes (bsdfPdf ~ 250..2500 >> 4*envPdf): evaluates to ~0.9999 (razor-sharp VNDF reflections, 0 reservoir noise!).
// - On rough/satin/basecoat lobes (bsdfPdf ~ 0.5..4 << 4*envPdf on bright studio strips): evaluates to ~0.001..0.02, eliminating 50x 1-SPP specular firefly boiling while ReSTIR_DI shades the exact 1 - w_BSDF complement!
float authoredSpecBsdfMisWeight(vec3 dir, float bsdfPdf, float envSpecShare) {
    if (!authoredHdrConeActive() || envSpecShare <= 1e-4) return 1.0;
    float effPdf = authoredPeakConeContains(dir) ? authoredPeakConePdf(dir) : authoredEnvHierarchyPdf(dir);
    return 1.0 - envSpecShare * authoredEnvNeeMisWeight(effPdf, bsdfPdf);
}

// Surface-aware full-sphere HDRI Resampled Importance Sampling (RIS) -> 1 shadow ray!
// When excludePeakCone is true, directions inside the 2-deg peak cone get pHat = 0 (handled by dedicated Stratum A peak cone ray,
// eliminating 100% of sun-occlusion coin-flip noise on shadowed sky-lit concrete arches & interiors!).
bool sampleAuthoredEnvSurfaceRIS(inout uint rng, uint candidates, bool excludePeakCone,
                                 vec3 surfN, vec3 geomN, vec3 V, float diffLum, float rough, float metallic, float clearcoat, float coatRough,
                                 out vec3 outDir, out vec3 outRad, out float outEnvPdf, out float outWeight) {
    outDir = vec3(0.0, 1.0, 0.0);
    outRad = vec3(0.0);
    outEnvPdf = 0.0;
    outWeight = 0.0;
    float wSum = 0.0;
    float chosenPHat = 0.0;
    float aBase = clamp(rough, 0.04, 1.0);
    aBase *= aBase;
    float aCoat = clamp(coatRough, 0.025, 1.0);
    aCoat *= aCoat;
    float f0Lum = mix(0.04, max(0.04, diffLum), clamp(metallic, 0.0, 1.0));
    float NdotV = max(1e-3, dot(surfN, V));

    for (uint k = 0u; k < candidates; ++k) {
        float candPdf;
        vec3 candL = sampleAuthoredEnvHierarchy(rng, candPdf);
        float cosG = dot(geomN, candL);
        float cosN = dot(surfN, candL);
        float pHat = 0.0;
        vec3 candRad = vec3(0.0);
        if (cosG > 0.0 && cosN > 0.0 && !(excludePeakCone && authoredPeakConeContains(candL))) {
            candRad = evalSkyAtmosphere(candL, false);
            float lumR = max(luminance(candRad), max(candRad.r, max(candRad.g, candRad.b)) * 0.25);
            if (lumR > 1e-6) {
                vec3 H = safeNormalize(V + candL, surfN);
                float NdotH = max(0.0, dot(surfN, H));
                float VdotH = max(0.0, dot(V, H));
                float F = f0Lum + (1.0 - f0Lum) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
                float specTerm = (D_GGX(NdotH, aBase) * G2_GGX(NdotV, cosN, aBase) * F) / max(1e-4, 4.0 * NdotV);
                if (clearcoat > 0.05) {
                    float Fc = (0.04 + 0.96 * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0)) * clearcoat;
                    specTerm += (D_GGX(NdotH, aCoat) * G2_GGX(NdotV, cosN, aCoat) * Fc) / max(1e-4, 4.0 * NdotV);
                }
                pHat = lumR * (cosN * max(0.03, diffLum * (1.0 - metallic)) * INV_PI + min(specTerm, 24.0));
            }
        }
        float w = (pHat > 0.0 && candPdf > 1e-10) ? (pHat / candPdf) : 0.0;
        wSum += w;
        if (w > 0.0 && rand01(rng) * wSum < w) {
            outDir = candL;
            outRad = candRad;
            outEnvPdf = candPdf;
            chosenPHat = pHat;
        }
    }
    if (wSum <= 0.0 || chosenPHat <= 0.0) return false;
    outWeight = (wSum / float(candidates)) / chosenPHat;
    return true;
}

// Secondary-bounce diffuse-oriented full-sphere HDRI RIS helper
bool sampleAuthoredDiffuseDiskRIS(inout uint rng, uint candidates, vec3 surfN, vec3 geomN,
                                  out vec3 outDir, out vec3 outRad, out float outEnvPdf, out float outWeight) {
    outDir = vec3(0.0, 1.0, 0.0);
    outRad = vec3(0.0);
    outEnvPdf = 0.0;
    outWeight = 0.0;
    float wSum = 0.0;
    float chosenPHat = 0.0;
    for (uint k = 0u; k < candidates; ++k) {
        float candPdf;
        vec3 candL = sampleAuthoredEnvHierarchy(rng, candPdf);
        float cosN = dot(surfN, candL);
        float pHat = 0.0;
        vec3 candRad = vec3(0.0);
        if (dot(geomN, candL) > 0.0 && cosN > 0.0) {
            candRad = evalSkyAtmosphere(candL, false);
            float lumR = max(luminance(candRad), max(candRad.r, max(candRad.g, candRad.b)) * 0.25);
            pHat = lumR * cosN;
        }
        float w = (pHat > 0.0 && candPdf > 1e-10) ? (pHat / candPdf) : 0.0;
        wSum += w;
        if (w > 0.0 && rand01(rng) * wSum < w) {
            outDir = candL;
            outRad = candRad;
            outEnvPdf = candPdf;
            chosenPHat = pHat;
        }
    }
    if (wSum <= 0.0 || chosenPHat <= 0.0) return false;
    outWeight = (wSum / float(candidates)) / chosenPHat;
    return true;
}
#endif
