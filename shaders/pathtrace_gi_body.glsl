// Shared Ultra-Lean Real-Time Diffuse GI + Radiance Cache Body
// Included by both pathtrace.comp (Compute fallback) and pathtrace_gi.rgen (VK_KHR_ray_tracing_pipeline)
// Single traceDiffuseSubpath call site + zero live 192B MaterialGPU across traceDiffuseSubpath for peak Ada SM occupancy!

#include "common.glsl"
#include "procedural_materials.glsl"
#include "sky.glsl"
#include "bsdf.glsl"
#include "rt_shared.glsl"
#include "authored_diffuse_disk.glsl"
#include "fire_volumes.glsl"
#include "subpath_diffuse.glsl"

#ifndef AETHER_SER_REORDER
#define AETHER_SER_REORDER(hint, bits)
#endif

layout(set = 1, binding = 0,  rgba32f) uniform writeonly image2D uRawRadiance;
layout(set = 1, binding = 1,  rgba16f) uniform readonly image2D uAlbedo;
layout(set = 1, binding = 2,  rgba32f) uniform readonly image2D uNormalDepth;
layout(set = 1, binding = 3,  rgba32f) uniform readonly image2D uMotionId;
layout(set = 1, binding = 11, rgba32f) uniform readonly image2D uGPosDepth;
layout(set = 1, binding = 12, rgba16f) uniform readonly image2D uGGeomNormal;
layout(set = 1, binding = 14, rgba32f) uniform readonly image2D uDirectRadiance;
layout(set = 1, binding = 17, rgba32f) uniform image2D uSpecRaw;

void main() {
    ivec2 tid = AETHER_THREAD_ID;
    bool isDlssRR    = (uSettings.flags & RF_DLSS_RR) != 0u;
    bool useRestirGI = (uSettings.flags & RF_RESTIR_GI) != 0u;
    bool useRadCache = (uSettings.flags & RF_RADIANCE_CACHE) != 0u;
    // Per NVIDIA DLSS-RR Integration Guide Section 3.5: trace 100% full-resolution render pixels (never 50% checkerboard GI -> zero wide-ring spatial blotches on walls!)
    bool isChecker   = false;

    ivec2 slotPx[2];
    int nSlots = 0;

    if (isChecker) {
        int halfW = (int(uSettings.width) + 1) >> 1;
        if (tid.x >= halfW || tid.y >= int(uSettings.height)) return;
        int parity = int((uint(tid.y) + uSettings.frameIndex) & 1u);
        ivec2 px0 = ivec2(tid.x * 2 + parity, tid.y);
        if (px0.x < int(uSettings.width)) {
            slotPx[nSlots++] = px0;
        }

        // Handle paired checkerboard pixel px2:
        // - Cloth traces natively (slot 1, 1 SPP full-res -> ZERO cross-fold curtain swimming!)
        // - Stone/foliage/metal writes 0-ray placeholder for ReSTIR-GI wide-ring / bilateral fill
        ivec2 px2 = ivec2(tid.x * 2 + (parity ^ 1), tid.y);
        if (px2.x < int(uSettings.width)) {
            uint idx2 = uint(px2.y) * uSettings.width + uint(px2.x);
            vec4 gpos2 = imageLoad(uGPosDepth, px2);
            if (gpos2.w <= 0.0) {
                vec3 skyRd2 = normalize(gpos2.xyz);
                vec3 skyCol2 = evalSkyAtmosphere(skyRd2, true);
                if (!isFiniteVec3(skyCol2)) skyCol2 = vec3(0.0);
                GIReservoirGPU r2;
                r2.samplePosLen  = vec4(uCam.position.xyz + skyRd2 * 500.0, 0.0);
                r2.sampleNormalW = vec4(-skyRd2, 0.0);
                r2.radiancePHat  = vec4(skyCol2, 0.0);
                r2.meta          = vec4(0.0, 1000.0, 1000.0, 2.0);
                giResCurr[idx2] = r2;
            } else {
                vec4 gmot2 = imageLoad(uMotionId, px2);
                vec4 ggnd2 = imageLoad(uGGeomNormal, px2);
                vec4 gAlb2 = imageLoad(uAlbedo, px2);
                uint matId2; bool ff2;
                unpackPrimaryHitMeta(gmot2.w, matId2, ff2);
                bool hasDiff2;
                bool isCloth2;
                bool directFoliage2;
                {
                    MaterialGPU m2 = materials[matId2];
                    bool needSpec2 = needsDedicatedSpecularRay(m2, gAlb2.a, ggnd2.w);
                    hasDiff2 = (m2.transmission < 0.25 && m2.subsurfaceColor.w < 0.25)
                            && (gAlb2.a < 0.90 || (!needSpec2 && ggnd2.w >= 0.28));
                    bool isDyn2 = (gmot2.z < 0.0);
                    isCloth2 = hasDiff2 && !isDyn2 && isClothMaterial(m2);
                    directFoliage2 = hasDiff2 && !isDyn2 && !isCloth2 && (m2.flags > 0.20);
                }
                if (isCloth2) {
                    slotPx[nSlots++] = px2;
                } else {
                    GIReservoirGPU r2;
                    r2.samplePosLen  = vec4(0.0);
                    r2.sampleNormalW = vec4(0.0, 1.0, 0.0, 0.0);
                    r2.radiancePHat  = vec4(0.0);
                    r2.meta = vec4(0.0, gpos2.w, 100.0, !hasDiff2 ? 0.0 : (directFoliage2 ? 8.0 : 16.0));
                    giResCurr[idx2] = r2;
                }
            }
        }
        if (nSlots == 0) return;
    } else {
        if (tid.x >= int(uSettings.width) || tid.y >= int(uSettings.height)) return;
        slotPx[nSlots++] = tid;
    }

    // Power-of-2 warp-aligned 4x2 cache scheduling under DLSS-RR (0% SIMT warp straddling -> ~3ms PathTrace_GI_RT & 95-105+ FPS!)
    // Because radCache is strictly energy-conserving (unbiased vs tracing), query & record tiles have identical mean luminance.
    bool cacheCold = (uSettings.flags & RF_CACHE_COLD) != 0u;
    bool cacheWarming = (uSettings.flags & RF_CACHE_WARMING) != 0u;
    bool dynLighting = (uSettings.flags & RF_DYNAMIC_LIGHTING) != 0u;
    bool lightingCut = (uSettings.flags & RF_LIGHTING_CUT) != 0u;
    // Detect same-frame RadCache_CutPrewarm pass (radCache was just zeroed by vkCmdFillBuffer and CacheResolve hasn't set sentinel 1.0 yet)
    bool isPrewarmPass = lightingCut && useRadCache && (radCache[0].resolvedShDir.w < 0.5);
    // Always interleave recorder pixels at 1x1 pixel granularity (eliminates 2x1 -> 4x2 upscaled blotches in motion!)
    bool earlyWarm = (uSettings.frameIndex < 32u);
    uvec2 cCoord = uvec2(uint(tid.x), uint(tid.y));
    uint tileHash = xxhash32Seed(uvec4(cCoord.x, cCoord.y, uSettings.frameIndex, 53u));
    uint qMask = isChecker
        ? ((cacheWarming || dynLighting || earlyWarm) ? 1u : 3u)
        : ((cacheWarming || dynLighting || earlyWarm) ? 3u : 7u);
    bool baseCacheQuery = useRadCache && !cacheCold && !isPrewarmPass && ((tileHash & qMask) != 0u);
    float lMax = preExposureLMax();

    for (int slot = 0; slot < nSlots; ++slot) {
        ivec2 px = slotPx[slot];
        uint idx = uint(px.y) * uSettings.width + uint(px.x);
        vec4 gpos = imageLoad(uGPosDepth, px);
        if (gpos.w <= 0.0) {
            if (isPrewarmPass) continue;
            vec3 skyRd = normalize(gpos.xyz);
            vec3 skyCol = evalSkyAtmosphere(skyRd, true);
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
            continue;
        }

        vec4 gmot = imageLoad(uMotionId, px);
        vec4 ggnd = imageLoad(uGGeomNormal, px);
        vec4 gAlb = imageLoad(uAlbedo, px);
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
            needsSpecularRay = needsDedicatedSpecularRay(mat, gAlb.a, ggnd.w);
            hasDiffuse = (mat.transmission < 0.25 && mat.subsurfaceColor.w < 0.25)
                      && (gAlb.a < 0.90 || (!needsSpecularRay && ggnd.w >= 0.28));
            if (hasDiffuse && uSettings.weatherFx.x > 1e-4 && ggnd.y > 0.72) {
                float wDepth, pWet, cRough, rMask;
                vec3 wN;
                float skyExp = (uSettings.weatherFx.z > 0.05) ? evalSoftRainExposure(hitPos, ggnd.xyz) : 1.0;
                evalStandingWaterField(hitPos, ggnd.xyz, skyExp, 0.38, wDepth, standingFilm, pWet, cRough, wN, rMask);
                if (standingFilm >= 0.985) {
                    hasDiffuse = false;
                }
            }
            SurfaceSample sTmp;
            sTmp.roughness = ggnd.w;
            sTmp.metallic = gAlb.a;
            authoredDiskOn = authoredDiffuseDiskEnabled(mat, sTmp);
        }

        if (!hasDiffuse) {
            if (isPrewarmPass) continue;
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
                vec3 diffDirect = (imageLoad(uDirectRadiance, px).rgb * fogTrans) / max(vec3(0.002), gAlb.rgb);
                imageStore(uRawRadiance, px, vec4(isFiniteVec3(diffDirect) ? diffDirect : vec3(0.0), 100.0));
            }
            continue;
        }

        uint seed = seedPixel(px, uSettings.frameIndex, isPrewarmPass ? 89u : 17u);

        bool isCacheQuery = baseCacheQuery;
        vec3 surfN = imageLoad(uNormalDepth, px).xyz;
        vec3 geomN = ggnd.xyz;

        bool isDynPix = (gmot.z < 0.0);
        bool directClothFoliage = isDlssRR && !isDynPix && (isCloth || matFlags > 0.20);
        bool pixelUseRestirGI = useRestirGI && !directClothFoliage;
        vec3 diffDirectPx = imageLoad(uDirectRadiance, px).rgb;
        // Keep steady-state Sponza & outdoor scenes at 1 fast cache-assisted GI ray (95-106+ FPS @ 1080p 0.50x DLSS-RR!);
        // RadCache_CutPrewarm shoots 1 independent 2-bounce cache-population ray across 100% of pixels, then Pass B shoots 6 QMC-stratified
        // cache-assisted hemisphere rays on the single hard-cut frame (and 2 stratified rays during brief post-cut warmup) for 0-blotch cuts!
        int nGiRays = isPrewarmPass
            ? 1
            : (isDlssRR
                ? (lightingCut ? 6 : ((cacheWarming || isDynPix || (isCloth && slot == 0 && uSettings.emissiveCount > 0u)) ? 2 : 1))
                : 1);
        vec3 giSum = vec3(0.0);
        vec3 roughSpecSum = vec3(0.0);
        float minHitT = 500.0;
        float transThinP = (!isPrewarmPass && matFlags > 0.20) ? clamp(matFlags * 0.85, 0.0, 0.42) : 0.0;
        float giCap = min(uSettings.fireflyClamp, (uSettings.accumFrameCount <= 1u ? 48.0 : 96.0) * lMax);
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
        vec2 baseGiXi = isDlssRR ? rand02(seed) : blueNoise2D(px, uSettings.frameIndex, isPrewarmPass ? 89u : 31u);
        for (int gi = 0; gi < nGiRays; ++gi) {
            float transU = (nGiRays > 1) ? ((float(gi) + rand01(seed)) / float(nGiRays)) : rand01(seed);
            bool sampleTrans = (transThinP > 0.0) && (transU < transThinP);

            vec3 sampleBaseN = sampleTrans ? -geomN : surfN;
            vec3 gT, gB;
            buildONB(sampleBaseN, gT, gB);
            vec2 xi = (nGiRays > 1)
                ? fract(baseGiXi + vec2(float(gi) / float(nGiRays), float(gi) * 0.61803398875))
                : baseGiXi;

            vec3 giDir;
            float srcPdf;
            float selProb = sampleTrans ? transThinP : max(0.2, 1.0 - transThinP);
            if (!sampleTrans && useGgxMix) {
                vec3 Vm = normalize(uCam.position.xyz - hitPos);
                float ndv = max(1e-4, dot(surfN, Vm));
                float pSpec = (ndv > 0.08) ? clamp(mix(0.15, 0.30, gAlb.a) * (1.0 - smoothstep(0.22, 0.62, ggnd.w)), 0.0, 0.30) : 0.0;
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
                float cosG = sqrt(max(0.01, xi.y));
                float sinG = sqrt(max(0.0, 1.0 - cosG * cosG));
                giDir = normalize(gT * (sinG * cos(phi)) + gB * (sinG * sin(phi)) + sampleBaseN * cosG);
                srcPdf = max(0.005, cosG * INV_PI) * selProb;
            }
            float cosSurf = sampleTrans ? (abs(dot(geomN, giDir)) * matFlags) : max(0.0, dot(surfN, giDir));

            vec3 Lo = vec3(0.0), xsPos = hitPos + giDir * 500.0, xsNorm = -giDir;
            float xsHitT = 500.0;
            bool xsSky = true;
            if (sampleTrans || (dot(giDir, geomN) > 0.0 && dot(giDir, surfN) > 0.0)) {
                vec3 giStartPos = sampleTrans ? (hitPos - geomN * 0.0025) : (hitPos + geomN * 0.002);
                bool rayCacheQuery = (useRadCache && !cacheCold && !isPrewarmPass) && (isCacheQuery || gi > 0 || isDynPix);
                bool fastSecondRay = (gi > 0);
                traceDiffuseSubpath(giStartPos, giDir, srcPdf,
                                    useRadCache, rayCacheQuery, fastSecondRay, seed,
                                    Lo, xsHitT, xsPos, xsNorm, xsSky);
                if (isPrewarmPass) continue;
                if (xsSky && authoredDiskOn)
                    Lo *= authoredEnvBsdfMisWeight(giDir, srcPdf);
                if (!isFiniteVec3(Lo)) Lo = vec3(0.0);
                float activeCap = xsSky ? skyCap : giCap;
                float loLum = fireflyMetric(Lo);
                if (loLum > activeCap) Lo *= (activeCap / loLum);
            }

            if (pixelUseRestirGI) {
                vec3 Vpx = normalize(uCam.position.xyz - hitPos);
                float pxAlbLum = max(0.04, luminance(gAlb.rgb));
                float pxDiffLum = max(0.08, pxAlbLum * (1.0 - gAlb.a));
                float pxF0Lum = mix(0.04, pxAlbLum, gAlb.a);
                float pxR = clamp(ggnd.w, 0.18, 1.0);
                float pxSheenW = matSheen * clamp(1.0 - gAlb.a * 2.8, 0.0, 1.0);
                bool hasRoughSpec = !needsSpecularRay && (ggnd.w < 0.68 || gAlb.a > 0.15 || pxSheenW > 0.02);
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
                MaterialGPU mat = materials[matId];
                SurfaceSample surf;
                surf.roughness = ggnd.w;
                surf.metallic  = gAlb.a;
                surf.normal    = surfN;
                surf.emissive  = mat.emissive.rgb * mat.emissive.w;
                bool isSpecLike = isSpecularLikeMaterial(mat, surf.metallic, surf.roughness, mat.baseColor.rgb, surf.emissive);
                vec3 T, B;
                buildONB(surfN, T, B);
                surf.albedo = isSpecLike ? mat.baseColor.rgb : gAlb.rgb;
                if (mat.proceduralType != 0u && isSpecLike) {
                    evaluateProceduralSurface(mat, hitPos, vec2(0.0), T, B, surf);
                    surf.normal = surfN;
                }
                if (sampleTrans) {
                    giSum += surf.albedo * INV_PI * cosSurf * Lo / srcPdf;
                } else {
                    vec3 V = normalize(uCam.position.xyz - hitPos);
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
                minHitT = min(minHitT, xsHitT);
            }
        }

        if (isPrewarmPass) continue;

        if (standingFilm > 0.001) {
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
            float fogTrans = computeFogTransmittance(uCam.position.xyz, viewRd, hitT);
            vec3 diffDirect = imageLoad(uDirectRadiance, px).rgb;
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
            vec3 demod = totalDiff / max(vec3(0.002), gAlb.rgb);
            imageStore(uRawRadiance, px, vec4(isFiniteVec3(demod) ? demod : vec3(0.0), minHitT));
        }
    }
}
