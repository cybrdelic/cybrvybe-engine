// Shared Ultra-Lean Real-Time Diffuse GI + Radiance Cache Body
// Included by both pathtrace.comp (Compute fallback) and pathtrace_gi.rgen (VK_KHR_ray_tracing_pipeline)
// Single traceDiffuseSubpath call site + zero live 192B MaterialGPU across traceDiffuseSubpath for peak Ada SM occupancy!

layout(constant_id = 0) const uint SPEC_FAST_PATH   = 0u; // 1 = dry/sunny/RR/no-emissive/no-pyro/no-procedural/accum=1
layout(constant_id = 1) const uint SPEC_COASTAL_SKY = 0u; // 1 = precomputed marine sky & cloud beam LUTs + external MarineSky pass
layout(constant_id = 2) const uint SPEC_GI_ROLE     = 0u; // 0 = general (query+record), 1 = pure screen query, 2 = 1/8-res cache updater

#define AETHER_MAY_PROCEDURAL (SPEC_FAST_PATH == 0u)
#define AETHER_NOT_FAST_PATH (SPEC_FAST_PATH != 1u)
#define AETHER_BIND_MARINE_LUT

#include "common.glsl"
#include "procedural_materials.glsl"
#include "sky.glsl"
#include "bsdf.glsl"
#include "rt_shared.glsl"
#include "authored_diffuse_disk.glsl"
#include "fire_volumes.glsl"
layout(set = 1, binding = 14, rgba32f) uniform readonly image2D uDirectRadiance;

#ifndef AETHER_SER_REORDER
#define AETHER_SER_REORDER(hint, bits)
#endif

#include "subpath_diffuse.glsl"

layout(set = 1, binding = 0,  rgba32f) uniform writeonly image2D uRawRadiance;
layout(set = 1, binding = 1,  rgba16f) uniform readonly image2D uAlbedo;
layout(set = 1, binding = 2,  rgba32f) uniform readonly image2D uNormalDepth;
layout(set = 1, binding = 3,  rgba32f) uniform readonly image2D uMotionId;
layout(set = 1, binding = 11, rgba32f) uniform readonly image2D uGPosDepth;
layout(set = 1, binding = 12, rgba16f) uniform readonly image2D uGGeomNormal;

layout(set = 1, binding = 17, rgba32f) uniform image2D uSpecRaw;
layout(set = 1, binding = 22, rgba32f) uniform readonly image2D uDirectSpec;

void main() {
    ivec2 tid;
    if (SPEC_GI_ROLE == 2u) {
        ivec2 tile = AETHER_THREAD_ID;
        uint th = xxhash32Seed(uvec4(uint(tile.x), uint(tile.y), uSettings.frameIndex, 53u));
        uint idx64 = th & 63u;
        tid = ivec2(tile.x * 8 + int(idx64 & 7u), tile.y * 8 + int(idx64 >> 3u));
        if (tid.x >= int(uSettings.width) || tid.y >= int(uSettings.height)) return;

        vec4 gpos = imageLoad(uGPosDepth, tid);
        if (gpos.w <= 0.0) return;
        vec4 gmot = imageLoad(uMotionId, tid);
        vec4 ggnd = imageLoad(uGGeomNormal, tid);
        vec4 gAlb = imageLoad(uAlbedo, tid);
        uint matId; bool ff;
        unpackPrimaryHitMeta(gmot.w, matId, ff);
        float matFlags;
        bool hasDiffuse;
        {
            MaterialGPU mat = materials[matId];
            matFlags = mat.flags;
            bool needsSpec = needsDedicatedSpecularRay(mat, gAlb.a, ggnd.w);
            hasDiffuse = (mat.transmission < 0.25 && mat.subsurfaceColor.w < 0.25)
                      && (gAlb.a < 0.90 || (!needsSpec && ggnd.w >= 0.28));
        }
        if (!hasDiffuse) return;

        uint seed = seedPixel(tid, uSettings.frameIndex, 17u);
        vec3 surfN = imageLoad(uNormalDepth, tid).xyz;
        vec3 geomN = ggnd.xyz;
        float transThinP = thinSideProbability(matFlags);
        bool sampleTrans = (transThinP > 0.0) && (rand01(seed) < transThinP);
        vec3 sampleBaseN = sampleTrans ? -geomN : surfN;
        vec3 gT, gB;
        buildONB(sampleBaseN, gT, gB);
        vec2 xi = rand02(seed);
        float phi = TWO_PI * xi.x;
        float cosG = sqrt(max(thinBacklitLeaf(matFlags) ? 0.0 : 0.01, xi.y));
        float sinG = sqrt(max(0.0, 1.0 - cosG * cosG));
        vec3 giDir = normalize(gT * (sinG * cos(phi)) + gB * (sinG * sin(phi)) + sampleBaseN * cosG);
        float selProb = sampleTrans ? transThinP : max(0.2, 1.0 - transThinP);
        float srcPdf = max(1e-5, cosG * INV_PI) * selProb;
        if (sampleTrans || (dot(giDir, geomN) > 0.0 && dot(giDir, surfN) > 0.0)) {
            uint octD = ((giDir.x >= 0.0) ? 4u : 0u) | ((giDir.y >= 0.0) ? 2u : 0u) | ((giDir.z >= 0.0) ? 1u : 0u);
            uint updSerHint = (octD << 2u) | (sampleTrans ? 2u : 0u) | ((gpos.w >= 8.0) ? 1u : 0u);
            AETHER_SER_REORDER(updSerHint, 5u);
            vec3 giStartPos = sampleTrans ? (gpos.xyz - geomN * 0.0025) : (gpos.xyz + geomN * 0.002);
            vec3 dummyLo, dummyPos, dummyNorm; float dummyT; bool dummySky;
            traceDiffuseSubpath(giStartPos, giDir, srcPdf,
                                true, false, false, false, true, seed,
                                dummyLo, dummyT, dummyPos, dummyNorm, dummySky);
        }
        return;
    }

    tid = AETHER_THREAD_ID;
    bool isDlssRR    = (SPEC_FAST_PATH != 0u) ? true  : ((uSettings.flags & RF_DLSS_RR) != 0u);
    bool useRestirGI = (SPEC_FAST_PATH != 0u) ? false : ((uSettings.flags & RF_RESTIR_GI) != 0u);
    bool useRadCache = (SPEC_GI_ROLE == 1u)   ? true  : ((uSettings.flags & RF_RADIANCE_CACHE) != 0u);
    // Every launch shades exactly one full-resolution pixel. No paired
    // checkerboard pixel or placeholder reservoir is ever requested.
    if (tid.x >= int(uSettings.width) || tid.y >= int(uSettings.height)) return;

    bool cacheCold    = (SPEC_FAST_PATH != 0u) ? false : ((uSettings.flags & RF_CACHE_COLD) != 0u);
    bool cacheWarming = (SPEC_FAST_PATH != 0u) ? false : ((uSettings.flags & RF_CACHE_WARMING) != 0u);
    bool dynLighting  = (SPEC_FAST_PATH != 0u) ? false : ((uSettings.flags & RF_DYNAMIC_LIGHTING) != 0u);
    bool lightingCut  = (SPEC_FAST_PATH != 0u) ? false : ((uSettings.flags & RF_LIGHTING_CUT) != 0u);
    // Detect same-frame RadCache_CutPrewarm pass (radCache was just zeroed by vkCmdFillBuffer and CacheResolve hasn't set sentinel 1.0 yet)
    bool isPrewarmPass = (SPEC_FAST_PATH != 0u) ? false : (lightingCut && useRadCache && (radCache[0].resolvedShDir.w < 0.5));
    // Always interleave recorder pixels at 1x1 pixel granularity (eliminates 2x1 -> 4x2 upscaled blotches in motion!)
    bool baseCacheQuery;
    if (SPEC_GI_ROLE == 1u) {
        baseCacheQuery = true;
    } else {
        bool earlyWarm = (uSettings.frameIndex < 32u);
        uvec2 cCoord = uvec2(uint(tid.x), uint(tid.y));
        uint tileHash = xxhash32Seed(uvec4(cCoord.x, cCoord.y, uSettings.frameIndex, 53u));
        uint qMask = (cacheWarming || dynLighting || earlyWarm) ? 3u : 7u;
        baseCacheQuery = useRadCache && !cacheCold && !isPrewarmPass && ((tileHash & qMask) != 0u);
    }
    float lMax = preExposureLMax();

    {
        ivec2 px = tid;
        uint idx = uint(px.y) * uSettings.width + uint(px.x);
        vec4 gpos = imageLoad(uGPosDepth, px);
        if (gpos.w <= 0.0) {
            if (isPrewarmPass || (SPEC_COASTAL_SKY != 0u && !useRestirGI)) return;
            vec3 skyRd = normalize(gpos.xyz);
            vec3 skyCol = evalCameraSky(skyRd);
            if (!isFiniteVec3(skyCol)) skyCol = vec3(0.0);

            if (useRestirGI) {
                GIReservoirGPU r;
                r.samplePosLen = vec4(uCam.position.xyz + skyRd * 500.0, 0.0);
                r.sampleNormalW = vec4(-skyRd, 0.0);
                r.radiancePHat = vec4(skyCol, 0.0);
                r.meta = vec4(0.0, 1000.0, 1000.0, 2.0);
                giResCurr[idx] = r;
            } else {
                imageStore(uRawRadiance, px, vec4(skyCol, 1000.0));
            }
            return;
        }

        vec4 gmot = imageLoad(uMotionId, px);
        vec4 ggnd = imageLoad(uGGeomNormal, px);
        vec4 gAlbInit = imageLoad(uAlbedo, px);
        float gMet = gAlbInit.a;
        vec3 gAlbRgbLive = (SPEC_GI_ROLE == 1u) ? vec3(0.0) : gAlbInit.rgb;
        uint matId; bool ff;
        unpackPrimaryHitMeta(gmot.w, matId, ff);

        bool hasDiffuse;
        bool isCloth;
        bool needsSpecularRay;
        bool authoredDiskOn;
        float matFlags;
        float matSheen;
        float standingFilm = 0.0;
        vec3 hitPos = gpos.xyz;
        float hitT  = gpos.w;
        {
            MaterialGPU mat = materials[matId];
            matFlags = mat.flags;
            matSheen = mat.sheen;
            isCloth = isClothMaterial(mat);
            needsSpecularRay = needsDedicatedSpecularRay(mat, gMet, ggnd.w);
            hasDiffuse = (mat.transmission < 0.25 && mat.subsurfaceColor.w < 0.25)
                      && (gMet < 0.90 || (!needsSpecularRay && ggnd.w >= 0.28));
            if (SPEC_FAST_PATH != 1u && hasDiffuse && uSettings.weatherFx.x > 1e-4 && ggnd.y > 0.72) {
                if (SPEC_FAST_PATH == 2u) {
                    // Wet DI already ran shelter rays and the wave lookup.
                    standingFilm = float(floatBitsToUint(imageLoad(uDirectSpec,px).w)&2047u)/2047.;
                } else {
                    float wDepth, pWet, cRough, rMask;
                    vec3 wN;
                    float skyExp = (uSettings.weatherFx.z > 0.05) ? evalSoftRainExposure(hitPos, ggnd.xyz) : 1.0;
                    evalStandingWaterField(hitPos, ggnd.xyz, skyExp, 0.38, wDepth, standingFilm, pWet, cRough, wN, rMask);
                }
                if (standingFilm >= 0.85) {
                    hasDiffuse = false;
                }
            }
            if (SPEC_FAST_PATH == 1u) {
                authoredDiskOn = false;
            } else {
                SurfaceSample sTmp;
                sTmp.roughness = ggnd.w;
                sTmp.metallic = gMet;
                authoredDiskOn = authoredDiffuseDiskEnabled(mat, sTmp);
            }
        }

        if (!hasDiffuse) {
            if (isPrewarmPass) return;
            if (useRestirGI) {
                GIReservoirGPU r;
                r.samplePosLen = vec4(0.0);
                r.sampleNormalW = vec4(0.0, 1.0, 0.0, 0.0);
                r.radiancePHat = vec4(0.0);
                r.meta = vec4(0.0, hitT, 100.0, 0.0);
                giResCurr[idx] = r;
            } else {
                vec3 viewRd = normalize(hitPos - uCam.position.xyz);
                float fogTrans = computeFogTransmittance(uCam.position.xyz, viewRd, hitT);
                vec3 diffDirect = (imageLoad(uDirectRadiance, px).rgb * fogTrans) / max(vec3(0.002), gAlbInit.rgb);
                imageStore(uRawRadiance, px, vec4(isFiniteVec3(diffDirect) ? diffDirect : vec3(0.0), 100.0));
            }
            return;
        }

        uint seed = seedPixel(px, uSettings.frameIndex, isPrewarmPass ? 89u : 17u);

        bool isCacheQuery = baseCacheQuery;
        vec3 surfN = imageLoad(uNormalDepth, px).xyz;
        vec3 geomN = ggnd.xyz;

        bool isDynPix = (gmot.z < 0.0);
        bool directClothFoliage = isDlssRR && !isDynPix && (isCloth || matFlags > 0.20);
        bool pixelUseRestirGI = (SPEC_GI_ROLE == 1u) ? false : (useRestirGI && !directClothFoliage);
        // Defer loading uDirectRadiance.rgb & uAlbedo.rgb in SPEC_GI_ROLE==1u until after traceDiffuseSubpath (saves 6 VGPRs across SER & RT trace!).
        vec3 diffDirectPx = (SPEC_GI_ROLE == 1u) ? vec3(0.0) : imageLoad(uDirectRadiance, px).rgb;
        // Keep steady-state Sponza & outdoor scenes at 1 fast cache-assisted GI ray (95-106+ FPS @ 1080p 0.50x DLSS-RR!);
        // RadCache_CutPrewarm shoots 1 independent 2-bounce cache-population ray across 100% of pixels, then Pass B shoots 6 QMC-stratified
        // cache-assisted hemisphere rays on the single hard-cut frame (and 2 stratified rays during brief post-cut warmup) for 0-blotch cuts!
        int nGiRays = (SPEC_GI_ROLE == 1u)
            ? 1
            : (isPrewarmPass
                ? 1
                : (isDlssRR
                    ? (lightingCut ? 6 : ((cacheWarming || isDynPix || (SPEC_FAST_PATH != 1u && isCloth && uSettings.emissiveCount > 0u)) ? 2 : 1))
                    : 1));
        // Give shaded, diffuse receivers a second independent light path.
        // Keep the same normalized estimator and avoid adding light by hand.
        bool coastalShade = (SPEC_GI_ROLE != 1u) && ((SPEC_COASTAL_SKY != 0u) || (uSettings.envMapParams.z < -1.5)) && !isPrewarmPass &&
                            !isDynPix && matFlags < .01 && gMet < .3 &&
                            luminance(diffDirectPx) < .004*uSettings.sunDirIntensity.w;
        // Spend the extra path on nearby shaded walls and overhangs in non-split path;
        // steady-state DLSS-RR query path stays 100% unbiased at 1 ray (eliminates warp-tail serialization).
        if (SPEC_GI_ROLE != 1u && SPEC_FAST_PATH == 0u && coastalShade && surfN.y < .62) nGiRays = max(nGiRays, 2);
        vec3 giSum = vec3(0.0);
        vec3 roughSpecSum = vec3(0.0);
        float minHitT = 500.0;
        // Stratify the existing selection variate across both sides on non-split path;
        // steady-state DLSS-RR query path stays 100% unbiased at 1 ray via temporal Transformer accumulation.
        bool leaf = !isPrewarmPass && thinBacklitLeaf(matFlags);
        if (SPEC_GI_ROLE != 1u && SPEC_FAST_PATH == 0u && leaf) nGiRays = max(nGiRays, 2);
        float transThinP = isPrewarmPass ? 0. : thinSideProbability(matFlags);
        float giCap = min(uSettings.fireflyClamp, ((SPEC_FAST_PATH == 1u || uSettings.accumFrameCount <= 1u) ? 48.0 : 96.0) * lMax);
        float skyCap = max(uSettings.fireflyClamp, 180.0 * lMax);
        float perRaySpecMaxRatio = mix(0.55, 0.14, smoothstep(0.22, 0.82, ggnd.w));

        GIReservoirGPU wrsR;
        wrsR.samplePosLen = vec4(0.0);
        wrsR.sampleNormalW = vec4(0.0, 1.0, 0.0, 0.0);
        wrsR.radiancePHat = vec4(0.0);
        wrsR.meta = vec4(0.0, hitT, 500.0, 0.0);
        float wrsWSum = 0.0;

        // Keep zero extra VGPRs live across traceDiffuseSubpath for peak Ada SM warp occupancy!
        // Include smooth/satin dielectrics (human skin, leather, satin paint: metallic == 0, roughness < 0.62) via VNDF MIS at 0 extra rays
        // Per NVIDIA DLSS-RR Guide Section 3.5: use independent xxhash32 white-noise sampling under DLSS-RR (zero screen-space IGN dither correlation!)
        bool useGgxMix = (!needsSpecularRay && ggnd.w < 0.62);
        // Rotate the cosine basis toward world up. The azimuth strata now
        // split a vertical wall exactly into sky-facing and ground-facing
        // halves. Every ray stays inside the same cosine PDF, also for RIS.
        bool splitShade = coastalShade && !useGgxMix && nGiRays>1 && surfN.y<.62;
        // Ada Hardware Shader Execution Reordering:
        // In non-split mode (possible nGiRays==2), reorder before the loop by surface normal/ray-count;
        // in SPEC_GI_ROLE==1u (strictly 1 ray), reorder AFTER sampling giDir using TRUE ray direction coherence!
        if (SPEC_GI_ROLE != 1u) {
            uint octN = ((surfN.x >= 0.0) ? 4u : 0u) | ((surfN.y >= 0.0) ? 2u : 0u) | ((surfN.z >= 0.0) ? 1u : 0u);
            uint giSerHint = ((nGiRays > 1) ? 32u : 0u)
                           | (leaf ? 16u : 0u)
                           | (octN << 1u)
                           | ((hitT >= 8.0) ? 1u : 0u);
            AETHER_SER_REORDER(giSerHint, 6u);
        }
        vec2 baseGiXi = isDlssRR ? rand02(seed) : blueNoise2D(px, uSettings.frameIndex, isPrewarmPass ? 89u : 31u);
        for (int gi = 0; gi < nGiRays; ++gi) {
            float transU = (nGiRays > 1) ? ((float(gi) + rand01(seed)) / float(nGiRays)) : rand01(seed);
            bool sampleTrans = (transThinP > 0.0) && (transU < transThinP);

            vec3 sampleBaseN = sampleTrans ? -geomN : surfN;
            vec3 gT, gB;
            if (splitShade && abs(surfN.y)<.9999) {
                gT = normalize(cross(vec3(0.,1.,0.),surfN));
                gB = cross(surfN,gT);
            } else {
                buildONB(sampleBaseN, gT, gB);
            }
            vec2 xi = (nGiRays > 1)
                ? fract(baseGiXi + vec2(float(gi) / float(nGiRays), float(gi) * 0.61803398875))
                : baseGiXi;

            vec3 giDir;
            float srcPdf;
            float selProb = sampleTrans ? transThinP : max(0.2, 1.0 - transThinP);
            if (!sampleTrans && useGgxMix) {
                vec3 Vm = normalize(uCam.position.xyz - hitPos);
                float ndv = max(1e-4, dot(surfN, Vm));
                float pSpec = (ndv > 0.08) ? clamp(mix(0.15, 0.30, gMet) * (1.0 - smoothstep(0.22, 0.62, ggnd.w)), 0.0, 0.30) : 0.0;
                float rCl = clamp(ggnd.w, 0.18, 1.0);
                float aGgx = rCl * rCl;
                if (pSpec > 0.0 && rand01(seed) < pSpec) {
                    vec3 Ve = vec3(dot(Vm, gT), dot(Vm, gB), ndv);
                    vec3 Hloc = sampleGGX_VNDF(Ve, aGgx, aGgx, xi);
                    vec3 Hm = normalize(gT * Hloc.x + gB * Hloc.y + sampleBaseN * Hloc.z);
                    giDir = reflect(-Vm, Hm);
                } else {
                    float phi = TWO_PI * xi.x;
                    float cosG = sqrt(max(0.01, xi.y));
                    float sinG = sqrt(max(0.0, 1.0 - cosG * cosG));
                    giDir = normalize(gT * (sinG * cos(phi)) + gB * (sinG * sin(phi)) + sampleBaseN * cosG);
                }
                float pdfCos = max(0.0, dot(surfN, giDir)) * INV_PI;
                vec3 Hmix = safeNormalize(Vm + giDir, surfN);
                float pdfGgx = (pSpec > 0.0) ? ((D_GGX(max(0.0, dot(surfN, Hmix)), aGgx) * G1_GGX(ndv, aGgx)) / max(1e-5, 4.0 * ndv)) : 0.0;
                srcPdf = max(1e-5, ((1.0 - pSpec) * pdfCos + pSpec * pdfGgx) * selProb);
            } else {
                float phi = TWO_PI * xi.x;
                float cosG = sqrt(max((splitShade || leaf) ? 0.0 : 0.01, xi.y));
                float sinG = sqrt(max(0.0, 1.0 - cosG * cosG));
                giDir = normalize(gT * (sinG * cos(phi)) + gB * (sinG * sin(phi)) + sampleBaseN * cosG);
                srcPdf = max((splitShade || leaf) ? 1e-6 : 0.005, cosG * INV_PI) * selProb;
            }

            vec3 Lo = vec3(0.0), xsPos = hitPos + giDir * 500.0, xsNorm = -giDir;
            float xsHitT = 500.0;
            bool xsSky = true;
            if (SPEC_GI_ROLE == 1u) {
                bool validRay = sampleTrans || (dot(giDir, geomN) > 0.0 && dot(giDir, surfN) > 0.0);
                uint yBand = (giDir.y > 0.28) ? 2u : ((giDir.y >= 0.0) ? 1u : 0u);
                uint xzQuad = ((giDir.x >= 0.0) ? 2u : 0u) | ((giDir.z >= 0.0) ? 1u : 0u);
                uint dirSerHint = (validRay ? 64u : 0u)
                                | (yBand << 4u)
                                | (xzQuad << 2u)
                                | (leaf ? 2u : 0u)
                                | ((hitT >= 8.0) ? 1u : 0u);
                AETHER_SER_REORDER(dirSerHint, 7u);
            }
            if (sampleTrans || (dot(giDir, geomN) > 0.0 && dot(giDir, surfN) > 0.0)) {
                vec3 giStartPos = sampleTrans ? (hitPos - geomN * 0.0025) : (hitPos + geomN * 0.002);
                bool rayCacheQuery = (useRadCache && !cacheCold && !isPrewarmPass) && (isCacheQuery || gi > 0 || isDynPix);
                bool fastSecondRay = (gi > 0 && !coastalShade);
                // The two wall samples still cover opposite hemispheres. Let
                // either reuse lighting, but keep the second path's original
                // depth budget when a cell is missing or the hit is too close.
                bool fullMiss = (SPEC_GI_ROLE != 1u) && splitShade && gi == 1;
                if (SPEC_GI_ROLE != 1u && coastalShade && gi == 1 && !splitShade) rayCacheQuery = false;
                traceDiffuseSubpath(giStartPos, giDir, srcPdf,
                                    useRadCache, rayCacheQuery, fastSecondRay, fullMiss,
                                    gi + 1 == nGiRays && !pixelUseRestirGI, seed,
                                    Lo, xsHitT, xsPos, xsNorm, xsSky);
                if (isPrewarmPass) continue;
                if (SPEC_FAST_PATH != 1u && xsSky && authoredDiskOn)
                    Lo *= authoredEnvBsdfMisWeight(giDir, srcPdf);
                if (!isFiniteVec3(Lo)) Lo = vec3(0.0);
                float activeCap = xsSky ? skyCap : giCap;
                float loLum = fireflyMetric(Lo);
                if (loLum > activeCap) Lo *= (activeCap / loLum);
            } else if (!pixelUseRestirGI) {
                // Rejected directions still count in invN. Zero radiance
                // and the 500 m sentinel cannot change either sum or minHitT.
                continue;
            }

            if (pixelUseRestirGI) {
                vec3 Vpx = normalize(uCam.position.xyz - hitPos);
                float pxAlbLum = max(0.04, luminance(gAlbRgbLive));
                float pxDiffLum = max(0.08, pxAlbLum * (1.0 - gMet));
                float pxF0Lum = mix(0.04, pxAlbLum, gMet);
                float pxR = clamp(ggnd.w, 0.18, 1.0);
                float pxSheenW = matSheen * clamp(1.0 - gMet * 2.8, 0.0, 1.0);
                bool hasRoughSpec = !needsSpecularRay && (ggnd.w < 0.68 || gMet > 0.15 || pxSheenW > 0.02);
                float pHat = evalReSTIRPTTargetPHat(surfN, geomN, Vpx, giDir, Lo,
                                                    matFlags, pxDiffLum, pxF0Lum, pxR * pxR, pxSheenW, hasRoughSpec);
                float wi = pHat / max(1e-6, srcPdf);
                wrsWSum += wi;
                wrsR.samplePosLen.w += 1.0;
                if (wi > 0.0 && (wrsR.radiancePHat.w <= 0.0 || rand01(seed) * wrsWSum < wi)) {
                    wrsR.samplePosLen.xyz = xsPos;
                    wrsR.sampleNormalW.xyz = xsNorm;
                    wrsR.radiancePHat = vec4(Lo, pHat);
                    wrsR.meta.z = xsHitT;
                    wrsR.meta.w = xsSky ? 1.0 : 0.0;
                }
            } else {
                vec3 gAlbRgb = (SPEC_GI_ROLE == 1u) ? imageLoad(uAlbedo, px).rgb : gAlbRgbLive;
                MaterialGPU mat = materials[matId];
                SurfaceSample surf;
                surf.roughness = ggnd.w;
                surf.metallic  = gMet;
                surf.normal    = surfN;
                surf.emissive  = mat.emissive.rgb * mat.emissive.w;
                bool isSpecLike = isSpecularLikeMaterial(mat, surf.metallic, surf.roughness, mat.baseColor.rgb, surf.emissive);
                // Spec-like classification explicitly excludes procedural
                // materials. All other receivers already have shaded albedo.
                surf.albedo = isSpecLike ? mat.baseColor.rgb : gAlbRgb;
                if (sampleTrans) {
                    giSum += thinTransmission(surf.albedo,matFlags) * (INV_PI * abs(dot(geomN,giDir))) * Lo / srcPdf;
                } else {
                    vec3 V = normalize(uCam.position.xyz - hitPos);
                    if (SPEC_FAST_PATH == 1u && needsSpecularRay) {
                        vec3 dGI = evalOpaqueBSDFDiffuseOnly(mat, surf, V, giDir, surfN);
                        giSum += dGI * Lo / srcPdf;
                    } else {
                        // Only the anisotropic lobe reads the tangent frame.
                        vec3 T = vec3(0.0), B = vec3(0.0);
                        if (mat.anisotropy > 1e-3) buildONB(surfN, T, B);
                        vec3 dGI, sGI; float pDummy;
                        evalOpaqueBSDFSplit(mat, surf, V, giDir, surfN, T, B, dGI, sGI, pDummy);
                        vec3 rayDiff = dGI * Lo / srcPdf;
                        giSum += rayDiff;
                        if (!needsSpecularRay) {
                            vec3 raySpec = sGI * Lo / srcPdf;
                            if (isDlssRR) {
                                float rCap = max(0.0015 * lMax, luminance(rayDiff) * perRaySpecMaxRatio);
                                float rLum = fireflyMetric(raySpec);
                                if (rLum > rCap) raySpec *= (rCap / rLum);
                            }
                            roughSpecSum += raySpec;
                        }
                    }
                }
                minHitT = min(minHitT, xsHitT);
            }
        }

        if (isPrewarmPass) return;

        if (SPEC_FAST_PATH != 1u && standingFilm > 0.001) {
            float dryW = max(0.0, 1.0 - standingFilm);
            giSum *= dryW;
            roughSpecSum *= dryW;
            wrsR.radiancePHat *= dryW;
            wrsWSum *= dryW;
        }

        if (pixelUseRestirGI) {
            wrsR.meta.x = wrsWSum;
            wrsR.sampleNormalW.w = (wrsR.radiancePHat.w > 1e-6 && wrsR.samplePosLen.w > 0.0)
                                 ? (wrsWSum / (wrsR.samplePosLen.w * wrsR.radiancePHat.w)) : 0.0;
            giResCurr[idx] = wrsR;
        } else {
            vec3 viewRd = normalize(hitPos - uCam.position.xyz);
            float fogTrans = (SPEC_FAST_PATH != 0u) ? 1.0 : computeFogTransmittance(uCam.position.xyz, viewRd, hitT);
            vec3 diffDirect = (SPEC_GI_ROLE == 1u) ? imageLoad(uDirectRadiance, px).rgb : diffDirectPx;
            vec3 gAlbOut = (SPEC_GI_ROLE == 1u) ? imageLoad(uAlbedo, px).rgb : gAlbRgbLive;
            float invN = 1.0 / float(nGiRays);
            vec3 giContrib = giSum * invN;
            vec3 roughSpecGI = roughSpecSum * invN;
            vec3 storedRoughSpec = vec3(0.0);
            if (dot(roughSpecGI, roughSpecGI) > 1e-10 && isFiniteVec3(roughSpecGI)) {
                float localDiffE = max(0.0, luminance(diffDirect + giContrib));
                float maxSpecRatio = mix(0.42, 0.10, smoothstep(0.22, 0.82, ggnd.w));
                float dlssCap = min(0.35 * lMax, localDiffE * maxSpecRatio + 0.0012 * lMax);
                float rsCap = min(uSettings.fireflyClamp, isDlssRR ? dlssCap : (12.0 * lMax));
                float rsLum = fireflyMetric(roughSpecGI);
                if (rsLum > rsCap) roughSpecGI *= (rsCap / rsLum);
                storedRoughSpec = roughSpecGI * fogTrans;
                vec4 curSpec = imageLoad(uSpecRaw, px);
                vec3 newSpec = curSpec.rgb + storedRoughSpec;
                float outSpecT = isDlssRR ? curSpec.w : ((ggnd.w < 0.35) ? minHitT : curSpec.w);
                imageStore(uSpecRaw, px, vec4(isFiniteVec3(newSpec) ? newSpec : curSpec.rgb, outSpecT));
            }
            if (useRestirGI) {
                GIReservoirGPU passR;
                passR.samplePosLen = vec4(0.0);
                passR.sampleNormalW = vec4(0.0, 1.0, 0.0, 0.0);
                passR.radiancePHat = vec4(storedRoughSpec, 0.0);
                passR.meta = vec4(0.0, hitT, minHitT, 4.0);
                giResCurr[idx] = passR;
            }
            vec3 totalDiff = (diffDirect + giContrib) * fogTrans;
            vec3 demod = totalDiff / max(vec3(0.002), gAlbOut);
            imageStore(uRawRadiance, px, vec4(isFiniteVec3(demod) ? demod : vec3(0.0), minHitT));
        }
    }
}
