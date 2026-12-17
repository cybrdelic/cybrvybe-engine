// Shared Dedicated Specular / Refraction / Dispersion / SSS Secondary Ray Pass Body
// Included by both pathtrace_spec.comp (Compute fallback) and pathtrace_spec.rgen (VK_KHR_ray_tracing_pipeline)

layout(constant_id = 0) const uint SPEC_FAST_PATH   = 0u;
layout(constant_id = 1) const uint SPEC_COASTAL_SKY = 0u;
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
#include "subpath.glsl"

#ifndef AETHER_SER_REORDER
#define AETHER_SER_REORDER(hint, bits)
#endif

layout(set = 1, binding = 1,  rgba16f) uniform readonly image2D uAlbedo;
layout(set = 1, binding = 2,  rgba32f) uniform readonly image2D uNormalDepth;
layout(set = 1, binding = 3,  rgba32f) uniform readonly image2D uMotionId;
layout(set = 1, binding = 11, rgba32f) uniform readonly image2D uGPosDepth;
layout(set = 1, binding = 12, rgba16f) uniform readonly image2D uGGeomNormal;
layout(set = 1, binding = 17, rgba32f) uniform image2D uSpecRaw;
layout(set = 1, binding = 22, rgba32f) uniform readonly image2D uDirectSpec;

// Pull the mirror direction just above the geometric horizon. Leave
// physically occluded random microfacets to the usual hemisphere test.
vec3 horizonNormal(vec3 n, vec3 g, vec3 v) {
    float gv = max(0., dot(g,v));
    float margin = min(.025, .5*gv);
    float reflected = dot(reflect(-v,n),g);
    if (reflected >= margin) return n;
    float w = clamp((margin-reflected)/max(1e-6,gv-reflected),0.,1.);
    return normalize(mix(n,g,w));
}

void main() {
    ivec2 px = AETHER_THREAD_ID;
    if (px.x >= int(uSettings.width) || px.y >= int(uSettings.height)) return;

    vec4 gpos = imageLoad(uGPosDepth, px);
    if (gpos.w <= 0.0) {
        // Preserve path-traced firearm optic reticle/AR-glass glow stored in uSpecRaw on sky background pixels!
        vec4 prevSpec = imageLoad(uSpecRaw, px);
        if (dot(prevSpec.rgb, prevSpec.rgb) <= 1e-8) {
            imageStore(uSpecRaw, px, vec4(0.0, 0.0, 0.0, 1000.0));
        }
        return;
    }

    vec4 ggnd = imageLoad(uGGeomNormal, px);
    vec4 gmot = imageLoad(uMotionId, px);
    vec4 gAlb = imageLoad(uAlbedo, px);
    uint matId; bool ff;
    unpackPrimaryHitMeta(gmot.w, matId, ff);

    float roughness = ggnd.w;
    float metallic  = gAlb.a;

    // Fast scalar early-out for ~75% dry matte/rough pixels in SPEC_FAST_PATH==1u BEFORE loading uNormalDepth (16B)
    // or copying the 144B MaterialGPU struct! Bit-exact identical to the general !needsSpecularRay exit below.
    if (SPEC_FAST_PATH == 1u) {
        float mTrans = materials[matId].transmission;
        float mSss   = materials[matId].subsurfaceColor.w;
        float mCoat  = materials[matId].clearcoat;
        float mSheen = materials[matId].sheen;
        float mFlags = materials[matId].flags;
        bool mCloth  = (mSheen > 0.05) || (mFlags > 0.015 && mFlags <= 0.15);
        bool mNeedsSpec = (mTrans > 0.05) || (mSss > 0.25) || (mCoat > 0.15)
                       || (mCloth && metallic > 0.35 && roughness < 0.68)
                       || (mFlags <= 0.15 && ((metallic > 0.25 && roughness < 0.72) || roughness < 0.26));
        if (!mNeedsSpec) {
            vec4 primaryFast = imageLoad(uSpecRaw, px);
            bool cFl = (primaryFast.w == -3.0) || (primaryFast.w < 0.0 && primaryFast.w > -0.5);
            bool cWl = (primaryFast.w <= -4.0);
            vec3 emitFast = (cFl || cWl) ? vec3(0.0) : primaryFast.rgb;
            vec4 dirSpec4 = imageLoad(uDirectSpec, px);
            vec3 emitContrib = (length(emitFast) > 1e-4 && ff) ? emitFast : vec3(0.0);
            vec3 specTotal = dirSpec4.rgb + emitContrib;
            float lMax = preExposureLMax();
            float specCap = mCloth ? min(uSettings.fireflyClamp, 4.0 * lMax)
                          : (metallic < 0.5 ? min(uSettings.fireflyClamp, 12.0 * lMax)
                                            : min(uSettings.fireflyClamp, 14.0 * lMax));
            float sLum = fireflyMetric(specTotal);
            if (sLum > specCap) specTotal *= (specCap / sLum);
            float roughHitT = (length(emitContrib) > 1e-3 && ff) ? 0.0 : clamp(dirSpec4.w, 0.25, 500.0);
            imageStore(uSpecRaw, px, vec4(isFiniteVec3(specTotal) ? specTotal : vec3(0.0), roughHitT));
            return;
        }
    }

    vec4 gnd  = imageLoad(uNormalDepth, px);
    vec3 hitPos = gpos.xyz;
    float hitT = gpos.w;
    vec3 ro = uCam.position.xyz;
    vec3 viewRd = normalize(hitPos - ro);
    float fogTrans = (SPEC_FAST_PATH != 0u) ? 1.0 : computeFogTransmittance(ro, viewRd, hitT);

    // Extract compact primary scalars before heavy traceIndirectSubpath to avoid live 192B MaterialGPU spill
    vec3 emissive;
    bool needsSpecularRay;
    bool isCloth;
    bool isTransmissive;
    bool isSubsurface;
    float matIor;
    float matClearcoat;
    float matClearcoatRoughness;
    float matSheen;
    vec4 matAbsorptionSigma;
    vec3 surfAlbedo;
    bool isWaterCoat = false;
    bool paint=false, lacquer=false;
    float flakes=1.;
    vec3 waterCoatN = gnd.xyz;
    float standingWaterDepthM = 0.0;
    float standingWaterFilm   = 0.0;
    float standingCoatRough   = 0.008;
    vec3  standingWaterN      = ggnd.xyz;
    vec4 primarySample = imageLoad(uSpecRaw, px);
    bool cachedFloor=primarySample.w==-3. || (primarySample.w<0. && primarySample.w>-.5);
    bool cachedWall=primarySample.w<=-4.;
    vec3 gbufEmissive=(cachedFloor || cachedWall)?vec3(0.):primarySample.rgb;
    {
        MaterialGPU mat = materials[matId];
        paint=vehicleFinish(mat);
        lacquer=paint && mat.clearcoat>.1 && primarySample.w>=1. && primarySample.w<2.;
        if(lacquer) {
            uint code=floatBitsToUint(primarySample.w)&0x7fffffu;
            vec2 slope=(vec2(code&63u,(code>>6u)&63u)-31.)/2400.;
            vec3 t,b;buildONB(gnd.xyz,t,b);
            waterCoatN=normalize(gnd.xyz+t*slope.x+b*slope.y);
            float flakeRaw=(float((code>>12u)&31u)-15.)/15.;
            float flakeDist=1.-smoothstep(1.5,7.0,hitT);
            flakes=1.+flakeRaw*(0.14*flakeDist);
            uint exposure=code>>17u;
            primarySample.w=exposure==0u?0.:-1.-float(exposure-1u)/62.;
        }
        emissive = gbufEmissive;
        if (SPEC_FAST_PATH == 0u && mat.proceduralType == 8u) {
            SurfaceSample sTmp;
            sTmp.albedo = gAlb.rgb;
            sTmp.roughness = roughness;
            sTmp.metallic = metallic;
            sTmp.normal = gnd.xyz;
            sTmp.emissive = mat.emissive.rgb * mat.emissive.w;
            evaluateProceduralSurface(mat, hitPos, vec2(0.0), vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), sTmp);
            emissive = sTmp.emissive;
        }
        needsSpecularRay = needsDedicatedSpecularRay(mat, metallic, roughness);
        isCloth = isClothMaterial(mat);
        isTransmissive = (mat.transmission > 0.05);
        isSubsurface   = (SPEC_FAST_PATH == 0u) && (!isTransmissive && mat.subsurfaceColor.w > 0.25);
        matIor = mat.ior;
        matClearcoat = mat.clearcoat;
        matClearcoatRoughness = mat.clearcoatRoughness;
        matSheen = mat.sheen;
        matAbsorptionSigma = mat.absorptionSigma;

        if (SPEC_FAST_PATH != 1u && !isTransmissive && !isSubsurface && uSettings.weatherFx.x > 1e-4 && ggnd.y > -0.15) {
            float skyExp = (cachedFloor || cachedWall) ? 0. : primarySample.w <= -1.0 ? -primarySample.w-1.0 :
                ((SPEC_FAST_PATH != 2u && uSettings.weatherFx.z > 0.05) ? evalSoftRainExposure(hitPos, ggnd.xyz) : 1.0);
            if (ggnd.y > 0.72) {
                float porousWet, rivMask;
                if(cachedFloor){
                    standingWaterDepthM=primarySample.w==-3. ? 0. : -primarySample.w;
                    standingWaterFilm=smoothstep(.0008,.0038,standingWaterDepthM);
                    standingWaterN=primarySample.xyz;
                    standingCoatRough=mix(.21,.085,smoothstep(.0008,.0038,standingWaterDepthM));
                }else evalStandingWaterField(hitPos, ggnd.xyz, skyExp, 0.38,
                                       standingWaterDepthM, standingWaterFilm, porousWet,
                                       standingCoatRough, standingWaterN, rivMask);
                if (standingWaterFilm > 0.28) {
                    needsSpecularRay = true;
                    // Thin damp films (<2.2 mm) use the fast wet clearcoat Fresnel lobe instead of
                    // tracing a full dual-layer refraction + bed shadow + caustics bundle per pixel.
                    if (standingWaterDepthM <= 0.0022 || standingWaterFilm <= 0.45) {
                        isWaterCoat = true;
                        matClearcoat = max(matClearcoat, standingWaterFilm * 0.88);
                        matClearcoatRoughness = min(matClearcoatRoughness, standingCoatRough);
                        waterCoatN = standingWaterN;
                    }
                }
            } else if (roughness < 0.78) {
                float dynPuddle, dynWetCoat, dynCoatRough, capHalo, rivMask;
                vec3 dynWaterN; vec2 menGrad;
                if(cachedWall){
                    rivMask=-4.-primarySample.w;
                    dynWaterN=primarySample.xyz;
                    dynWetCoat=clamp(rivMask*.48,0.,1.);
                    dynCoatRough=mix(.22,.035,clamp(rivMask*1.25,0.,1.));
                }else evalDynamicWaterSurface(hitPos, ggnd.xyz, skyExp, 0.38,
                                        dynPuddle, dynWetCoat, dynCoatRough, dynWaterN, capHalo, rivMask, menGrad);
                if (dynWetCoat > 0.02) {
                    isWaterCoat = true;
                    matClearcoat = max(matClearcoat, dynWetCoat);
                    matClearcoatRoughness = min(matClearcoatRoughness, dynCoatRough);
                    waterCoatN = normalize(mix(gnd.xyz, dynWaterN, clamp(0.85 * rivMask, 0.0, 1.0)));
                    if (dynWetCoat > 0.24) needsSpecularRay = true;
                }
            }
        }

        if (!needsSpecularRay) {
            vec4 dirSpec4 = imageLoad(uDirectSpec, px);
            vec3 emitContrib = (length(emissive) > 1e-4 && ff) ? emissive : vec3(0.0);
            vec3 specTotal = (dirSpec4.rgb + emitContrib) * fogTrans;
            float lMax = preExposureLMax();
            float specCap = isCloth ? min(uSettings.fireflyClamp, 4.0 * lMax)
                          : (((uSettings.flags & RF_DLSS_RR) != 0u && metallic < 0.5)
                              ? min(uSettings.fireflyClamp, 12.0 * lMax)
                              : min(uSettings.fireflyClamp, 14.0 * lMax));
            float sLum = fireflyMetric(specTotal);
            if (sLum > specCap) specTotal *= (specCap / sLum);
            // NEVER output 0.0 in uSpecRaw.w on rough surfaces (0.0 pins DLSS-RR specular cone blur to 0px and surface-locks highlights, causing shimmer in motion!)
            float roughHitT = (length(emitContrib) > 1e-3 && ff) ? 0.0 : clamp(dirSpec4.w, 0.25, 500.0);
            imageStore(uSpecRaw, px, vec4(isFiniteVec3(specTotal) ? specTotal : vec3(0.0), roughHitT));
            return;
        }
        bool isSpecLike = isSpecularLikeMaterial(mat, metallic, roughness, mat.baseColor.rgb, emissive);
        surfAlbedo = isSpecLike ? mat.baseColor.rgb : gAlb.rgb;
        if (SPEC_FAST_PATH == 0u && mat.proceduralType != 0u && isSpecLike) {
            SurfaceSample sTmp;
            sTmp.albedo = surfAlbedo;
            sTmp.roughness = roughness;
            sTmp.metallic = metallic;
            sTmp.normal = gnd.xyz;
            sTmp.emissive = emissive;
            vec3 pT, pB;
            buildONB(gnd.xyz, pT, pB);
            evaluateProceduralSurface(mat, hitPos, vec2(0.0), pT, pB, sTmp);
            surfAlbedo = sTmp.albedo;
            roughness = sTmp.roughness;
            metallic = sTmp.metallic;
            emissive = sTmp.emissive;
        }
    }

    vec4 dirSpec4 = imageLoad(uDirectSpec, px);
    vec3 emitContrib = (length(emissive) > 1e-4 && ff) ? emissive : vec3(0.0);
    vec3 specTotal = (dirSpec4.rgb + emitContrib) * fogTrans;

    uint seed = seedPixel(px, uSettings.frameIndex, 73u);

    bool isDlssRR    = (uSettings.flags & RF_DLSS_RR) != 0u;
    bool useRadCache = (uSettings.flags & RF_RADIANCE_CACHE) != 0u;
    uvec2 cCoord = isDlssRR ? uvec2(px) : (uvec2(px) >> 3u);
    uint tileHash = xxhash32Seed(uvec4(cCoord.x, cCoord.y, uSettings.frameIndex, 79u));
    uint qMask = (uSettings.frameIndex >= 16u) ? 7u : 3u;
    bool isCacheQuery = (SPEC_FAST_PATH != 0u) ? useRadCache : (useRadCache && (uSettings.frameIndex >= 6u) && ((tileHash & qMask) != 0u));

    vec3 surfN = gnd.xyz;
    vec3 geomN = ggnd.xyz;
    vec3 V = -viewRd;

    float lMax = preExposureLMax();
    bool hasDualLayerWater = (SPEC_FAST_PATH != 1u) && (standingWaterDepthM > 0.0022) && (standingWaterFilm > 0.45);
    bool isTransOrDelta = isTransmissive || isSubsurface || hasDualLayerWater;
    float specHitT      = 0.0;

    // Ada Hardware Shader Execution Reordering: sort scattered glass, dual-layer puddles, SSS & GGX threads into coherent warps!
    {
        uint lobeClass = isTransmissive ? 3u : (hasDualLayerWater ? 2u : (isSubsurface ? 1u : 0u));
        vec3 approxDir = isTransmissive ? viewRd : reflect(viewRd, hasDualLayerWater ? standingWaterN : surfN);
        uint octBits = ((approxDir.x >= 0.0) ? 4u : 0u) | ((approxDir.y >= 0.0) ? 2u : 0u) | ((approxDir.z >= 0.0) ? 1u : 0u);
        uint specSerHint = (lobeClass << 5u)
                         | (((roughness < 0.06 || matClearcoat > 0.15) ? 1u : 0u) << 4u)
                         | (octBits << 1u)
                         | ((hitT >= 6.0) ? 1u : 0u);
        AETHER_SER_REORDER(specSerHint, 7u);
    }

    if (isTransmissive) {
        float rough = clamp(roughness, 0.01, 1.0);
        float alpha = rough * rough;
        bool transDelta = (rough < 0.06);
        vec3 H = surfN;
        if (rough >= 0.03) {
            vec3 T, B;
            buildONB(surfN, T, B);
            vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, surfN)));
            vec3 Hlocal = sampleGGX_VNDF(Ve, alpha, alpha, isDlssRR ? rand02(seed) : blueNoise2D(px, uSettings.frameIndex, 61u));
            H = normalize(T * Hlocal.x + B * Hlocal.y + surfN * Hlocal.z);
        }
        if (dot(H, V) < 0.0) H = -H;

        float cosI = clamp(dot(V, H), 0.0, 1.0);
        float etaBase = ff ? (1.0 / matIor) : matIor;
        float F = fresnelDielectric(cosI, etaBase);

        vec3 reflDir = reflect(-V, H);
        if (dot(reflDir, geomN) <= 0.0) reflDir = reflect(-V, geomN);

        vec3 reflTint = vec3(F);
        // Under real-time DLSS-RR, skip redundant 3x RGB dispersion split at flat center-facing angles (|V.H|>=0.78 where Snell
        // deflection is ~0) and distant sub-pixel spheres (hitT>=7.5m) -> ~2x faster 1,000-ball crystal piles with identical prism rims!
        bool doDisp = ((uSettings.flags & RF_DISPERSION) != 0u) && (matAbsorptionSigma.w > 0.001)
                   && (!isDlssRR || (abs(dot(V, H)) < 0.78 && hitT < 7.5));
        float transWeightSum = 0.0;
        float weightedHitT = 0.0;
        float minTransHitT = 500.0;

        const float shifts[3] = float[3](-0.35, 0.0, 0.38);
        const vec3 chMasks[3] = vec3[3](vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0));
        int nRefrCh = ((1.0 - F) > 0.002) ? (doDisp ? 3 : 1) : 0;
        uint dispBaseSeed = seed;
        uint dispOutSeed = seed;
        vec3 dispRgb = vec3(0.0);
        float chCap = min(uSettings.fireflyClamp, 7.5 * lMax);

        // Thin-lens physical entrance-pupil bypass weight for sub-aperture 3D falling water droplets (active only during live rainstorms):
        // A 3mm droplet out-of-focus in front of a 20-28mm entrance pupil occludes <15% of the lens aperture -- prevents dark fisheye droplet holes in volumetric fog!
        float bypassW = 0.0;
        if (SPEC_FAST_PATH != 1u && uSettings.weatherFx.z > 0.01 && matIor < 1.38 && matAbsorptionSigma.w < 0.012 && hitT < 20.0) {
            float pupilMm = max(2.0, uCam.position.w / clamp(uCam.forward.w, 1.0, 22.0));
            float focusDistM = max(0.35, uCam.right.w);
            float blurAtDropMm = pupilMm * abs(focusDistM - hitT) / focusDistM;
            float effApertureMm = max(pupilMm * 0.65, blurAtDropMm);
            bypassW = clamp((effApertureMm - 2.0) / (effApertureMm + 3.2), 0.0, 0.88);
            if (bypassW <= 0.05) bypassW = 0.0;
        }
        int totalTrSlots = nRefrCh + 1 + ((bypassW > 0.0) ? 1 : 0);

        // Single unified transmissive loop (1 traceIndirectSubpath call site -> cuts SPIR-V & nvoglv64 compile time drastically!)
        for (int tr = 0; tr < totalTrSlots; ++tr) {
            bool isBypassSlot = (tr > nRefrCh);
            bool isReflSlot = (tr == nRefrCh);
            vec3 tRo, tRd, tSigma;
            float tShift = 0.0;
            bool tInMed = false;
            bool slotDelta = transDelta;
            bool slotCacheQuery = isCacheQuery;
            uint callSeed = seed;
            float rw = 0.0;

            if (isBypassSlot) {
                tRo = hitPos + viewRd * 0.045;
                tRd = viewRd;
                tInMed = false;
                tSigma = vec3(0.0);
                slotDelta = true;
                slotCacheQuery = true;
                callSeed = seed ^ 0x51F3A9u;
            } else if (!isReflSlot) {
                tShift = doDisp ? shifts[tr] : 0.0;
                float iorC = doDisp ? max(1.02, matIor + tShift * matAbsorptionSigma.w) : matIor;
                float etaC = ff ? (1.0 / iorC) : iorC;
                vec3 refrC = refract(-V, H, etaC);
                if (!(dot(refrC, refrC) >= 0.001)) {
                    reflTint += (1.0 - F) * (doDisp ? chMasks[tr] : vec3(1.0));
                    continue;
                }
                float dielEps = clamp(hitT * 0.00004, 0.000006, 0.00008);
                tRo = hitPos - geomN * dielEps;
                tRd = safeNormalize(refrC, -geomN);
                tInMed = ff;
                tSigma = matAbsorptionSigma.rgb;
                callSeed = doDisp ? dispBaseSeed : seed;
            } else {
                if (nRefrCh > 0 && doDisp) {
                    if (uSettings.accumFrameCount <= 1u && isDlssRR) {
                        float chMin = min(dispRgb.r, min(dispRgb.g, dispRgb.b));
                        float chMax = max(dispRgb.r, max(dispRgb.g, dispRgb.b));
                        float chMed = dispRgb.r + dispRgb.g + dispRgb.b - chMin - chMax;
                        float chLimit = chMed * 3.0 + 0.85 * lMax;
                        dispRgb = min(dispRgb, vec3(chLimit));
                    }
                    specTotal += dispRgb * fogTrans;
                    seed = dispOutSeed;
                }
                rw = max(reflTint.r, max(reflTint.g, reflTint.b));
                if (!(rw > 0.002)) continue;
                float reflEps = clamp(hitT * 0.00004, 0.000006, 0.00008);
                tRo = hitPos + geomN * reflEps;
                tRd = normalize(reflDir);
                tInMed = false;
                tSigma = vec3(0.0);
                callSeed = seed;
            }

            vec3 trLo, fPos, fGeomN; float fHitT; bool fSky;
            traceIndirectSubpath(tRo, tRd, slotDelta, 0.0, 0.0, 1.0, tShift, vec3(1.0),
                                 tInMed, tSigma, false, vec3(0.8), 9.0,
                                 useRadCache, slotCacheQuery, callSeed,
                                 trLo, fHitT, fPos, fGeomN, fSky);

            if (isBypassSlot) {
                vec3 bgDirect = trLo * fogTrans;
                vec3 glintExcess = max(vec3(0.0), specTotal - bgDirect);
                specTotal = mix(specTotal, bgDirect, bypassW) + glintExcess * (0.45 * bypassW);
                // Record true straight-through background hit distance so volumetric fog & DLSS-RR MVs see full depth behind 3mm falling raindrops!
                specHitT = max(0.05, fHitT);
                weightedHitT = specHitT;
                transWeightSum = 1.0;
                minTransHitT = specHitT;
            } else if (!isReflSlot) {
                minTransHitT = min(minTransHitT, fHitT);
                if (!doDisp) {
                    specTotal += ((1.0 - F) * surfAlbedo) * trLo * fogTrans;
                    weightedHitT += (1.0 - F) * fHitT;
                    transWeightSum += (1.0 - F);
                    seed = callSeed;
                } else {
                    vec3 chContrib = ((1.0 - F) * surfAlbedo * chMasks[tr]) * trLo;
                    if (uSettings.accumFrameCount <= 1u) {
                        chContrib = min(chContrib, vec3(chCap));
                    }
                    dispRgb += chContrib;
                    weightedHitT += ((1.0 - F) * 0.333333) * fHitT;
                    transWeightSum += (1.0 - F) * 0.333333;
                    if (tr == 1) dispOutSeed = callSeed;
                }
            } else {
                specTotal += reflTint * trLo * fogTrans;
                // Do not let a 2.5% Fresnel sky-miss (fHitT=500m) inflate a 0.3-30mm thin refractive cover's hit distance to 12.5m!
                float effReflT = (minTransHitT < 0.04 && (1.0 - F) > 0.5) ? minTransHitT : fHitT;
                weightedHitT += rw * effReflT;
                transWeightSum += rw;
                seed = callSeed;
            }
        }
        if (transWeightSum > 1e-4) {
            specHitT = (minTransHitT < 0.04 && (1.0 - F) > 0.5) ? minTransHitT : (weightedHitT / transWeightSum);
        }
    } else {
        vec3 waterReflRo  = hitPos + geomN * 0.002;
        vec3 waterReflDir = vec3(0.0, 1.0, 0.0);
        float waterReflW  = 0.0;
        bool waterIsDelta = true;

        if (hasDualLayerWater) {
            float effWaterH = max(0.0012, standingWaterDepthM);
            float viewCosW = max(0.10, dot(V, geomN));
            vec3 waterSurfPos = hitPos + V * min(effWaterH * 6.5, effWaterH / viewCosW);
            float wRough = clamp(standingCoatRough, 0.0045, 0.055);
            float wAlpha = wRough * wRough;

            vec3 Hw = standingWaterN;
            if (wRough >= 0.012) {
                vec3 wT, wB;
                buildONB(standingWaterN, wT, wB);
                vec3 VeW = vec3(dot(V, wT), dot(V, wB), max(1e-4, dot(V, standingWaterN)));
                vec3 HlocW = sampleGGX_VNDF(VeW, wAlpha, wAlpha, rand02(seed));
                Hw = normalize(wT * HlocW.x + wB * HlocW.y + standingWaterN * HlocW.z);
            }
            if (dot(Hw, V) < 0.0) Hw = -Hw;

            float cosIw = clamp(dot(V, Hw), 0.02, 1.0);
            float Fw = fresnelDielectric(cosIw, 1.0 / 1.333);

            waterReflDir = reflect(-V, Hw);
            if (dot(waterReflDir, geomN) <= 0.01) {
                waterReflDir = normalize(waterReflDir - geomN * (dot(waterReflDir, geomN) - 0.02));
            }
            waterReflRo  = waterSurfPos + geomN * 0.0006;
            waterReflW   = standingWaterFilm * Fw;
            waterIsDelta = (wRough < 0.025);

            if (SPEC_FAST_PATH == 2u) {
                // Fast real-time wet coastal puddle bed: preserves the full Wave-PDE mirror/ripple
                // reflection ray below + Beer-Lambert submerged absorption + 1 shared shadowed Sun ray
                // (glints + submerged bed diffuse) + parent-cascade radCache fallback + shadowed dynamic glints!
                float sIn = effWaterH / max(0.25, viewCosW);
                vec3 beerTrans = exp(-vec3(7.2, 3.2, 1.8) * (sIn + standingWaterDepthM * 1.18));
                float bedPorosity = (1.0 - metallic) * smoothstep(0.08, 0.44, roughness);
                vec3 bedAlb = mix(surfAlbedo, pow(max(surfAlbedo, vec3(1e-4)), vec3(1.36)) * 0.56, bedPorosity);
                vec3 bedRad = emissive;
                vec3 fastGlints = vec3(0.0);
                float gA = max(0.020, wRough);
                gA *= gA;
                float gNV = max(0.02, dot(standingWaterN, V));
                float glintCap = min(uSettings.fireflyClamp, 14.0 * lMax);
                vec3 waterShadowRo = waterSurfPos + geomN * 0.0015;

                // 1. Shared shadowed Sun evaluation for both standing-water specular glints AND sunlit submerged bed!
                vec3 sunDirW = normalize(uSettings.sunDirIntensity.xyz);
                if (uSettings.sunDirIntensity.w > 0.01 && sunDirW.y > -0.02) {
                    vec3 jSunW = sampleSunDiskDir(sunDirW, rand02(seed));
                    float wNL = dot(standingWaterN, jSunW);
                    float bNL = dot(geomN, jSunW);
                    float cBeamW = (SPEC_COASTAL_SKY != 0u) ? sampleCloudBeamMap(waterShadowRo, jSunW) : beamFraction(waterShadowRo);
                    if ((wNL > 0.0 || bNL > 0.0) && cBeamW > 0.008 &&
                        traceShadowOpaque(waterShadowRo, jSunW, (SPEC_COASTAL_SKY != 0u) ? 200.0 : 400.0)) {
                        vec3 sIrrW = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * cBeamW);
                        if (wNL > 0.0) {
                            vec3 Hgl = normalize(V + jSunW);
                            float Fg = fresnelDielectric(clamp(dot(V, Hgl), 0.0, 1.0), 1.0 / 1.333);
                            float Dg = D_GGX(max(0.0, dot(standingWaterN, Hgl)), gA);
                            float Gg = G2_GGX(gNV, wNL, gA);
                            vec3 gS = sIrrW * ((Dg * Gg * Fg) / max(1e-4, 4.0 * gNV));
                            float gL = fireflyMetric(gS);
                            if (gL > glintCap) gS *= (glintCap / gL);
                            fastGlints += gS;
                        }
                        if (bNL > 0.0) {
                            bedRad += bedAlb * (1.0 - metallic) * (INV_PI * bNL) * sIrrW;
                        }
                    }
                }

                // 2. Submerged bed indirect GI via radCache (with parent-cascade fallback so sunlit puddles never patch!)
                bool bedCacheHit = false;
                if (useRadCache) {
                    float bCellSize;
                    uint bLod = selectRadianceCacheCascade(hitPos, uCam.position.xyz, bCellSize);
                    uint bTag;
                    uint bIdx = lookupRadianceCell2Way(hitPos, geomN, bLod, bCellSize, true, bTag);
                    if (radCache[bIdx].keyTag == bTag && radCache[bIdx].resolvedRad.w > 0.04) {
                        bedRad += bedAlb * (1.0 - metallic) * (radCache[bIdx].resolvedRad.rgb * lMax * 0.42);
                        bedCacheHit = true;
                    } else if (bLod < 5u) {
                        uint pTag;
                        uint pIdx = lookupRadianceCell2Way(hitPos, geomN, bLod + 1u, bCellSize * 2.0, true, pTag);
                        if (radCache[pIdx].keyTag == pTag && radCache[pIdx].resolvedRad.w > 0.04) {
                            bedRad += bedAlb * (1.0 - metallic) * (radCache[pIdx].resolvedRad.rgb * lMax * 0.42);
                            bedCacheHit = true;
                        }
                    }
                }
                if (!bedCacheHit) {
                    vec3 bedSky = (SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(vec3(0.0, 0.85, 0.0), false) : evalSkyAtmosphere(vec3(0.0, 0.85, 0.0), false);
                    bedRad += bedAlb * (1.0 - metallic) * min(bedSky * 0.38, vec3(lMax * 2.2));
                }

                float twoWayTrans = (1.0 - Fw) * mix(1.0 - Fw, 1.0, 0.48);
                // 3. Shadow-tested streetlamp & headlight specular glints across animated raindrop ripples (zero wall leak!)
                if (uSettings.dynamicLightCount > 0u) {
                    uint nDL = min(uSettings.dynamicLightCount, 6u);
                    for (uint li = 0u; li < nDL; ++li) {
                        DynamicLightGPU dl = dynamicLights[li];
                        float inten = dl.colorIntensity.w;
                        if (inten <= 0.01) continue;
                        vec3 toL = dl.posRadius.xyz - waterSurfPos;
                        float d2 = dot(toL, toL);
                        float rng = dl.spotParams.y;
                        if (rng > 0.01 && d2 > rng * rng) continue;
                        float invD = inversesqrt(max(d2, 0.04));
                        vec3 L = toL * invD;
                        float wNL = dot(standingWaterN, L);
                        if (wNL <= 0.01) continue;
                        float att = inten * (invD * invD);
                        if (dl.dirSpot.w > -1.5) {
                            float cd = dot(-L, normalize(dl.dirSpot.xyz));
                            att *= smoothstep(dl.dirSpot.w, dl.spotParams.x, cd);
                        }
                        if (att <= 0.05) continue;
                        float lDist = sqrt(max(d2, 0.04));
                        if (!traceShadowOpaque(waterShadowRo, L, max(0.02, lDist - 0.03))) continue;
                        vec3 Hgl = normalize(V + L);
                        float Fg = fresnelDielectric(clamp(dot(V, Hgl), 0.0, 1.0), 1.0 / 1.333);
                        float Dg = D_GGX(max(0.0, dot(standingWaterN, Hgl)), gA);
                        float Gg = G2_GGX(gNV, wNL, gA);
                        fastGlints += dl.colorIntensity.rgb * min(att * (Dg * Gg * Fg) / max(1e-4, 4.0 * gNV), 8.0 * lMax);
                    }
                }
                specTotal += (standingWaterFilm * fogTrans) * (twoWayTrans * beerTrans * bedRad + fastGlints);
            } else {
            // GENUINE DUAL-LAYER STANDING WATER REFRACTION & DIELECTRIC REFLECTION (offline/reference path):
            // 1. Direct Analytic Sun / DynamicLight Specular Glints on the Live Wave-PDE Water Surface
            vec3 waterGlints = vec3(0.0);
            float glintAlpha = max(0.018, wRough);
            glintAlpha *= glintAlpha;
            float wNdotV = max(1e-3, dot(standingWaterN, V));
            float glintCap = min(uSettings.fireflyClamp, 14.0 * lMax);
            vec3 waterShadowRo = waterSurfPos + geomN * 0.0015;
            bool pyroAct = (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u;
            vec3 sunDirW = normalize(uSettings.sunDirIntensity.xyz);

            bool sharedSunVisKnown = false;
            bool sharedSunVis = false;
            float sharedSunBeam = 1.0;
            vec3 sharedSunDir = sunDirW;
            if (uSettings.sunDirIntensity.w > 0.01 && sunDirW.y > -0.02) {
                vec3 jSunW = sampleSunDiskDir(sunDirW, rand02(seed));
                sharedSunDir = jSunW;
                float wNdotL = dot(standingWaterN, jSunW);
                float cBeamW = (SPEC_COASTAL_SKY != 0u) ? sampleCloudBeamMap(waterShadowRo, jSunW) : beamFraction(waterShadowRo);
                sharedSunBeam = cBeamW;
                if (wNdotL > 0.0 && cBeamW > 0.008) {
                    bool sunLitW = (SPEC_FAST_PATH != 0u)
                        ? traceShadowOpaque(waterShadowRo, jSunW, (SPEC_COASTAL_SKY != 0u) ? 200.0 : 400.0)
                        : traceShadow(waterShadowRo, jSunW, 400.0);
                    sharedSunVisKnown = true;
                    sharedSunVis = sunLitW;
                    if (sunLitW) {
                        vec3 sIrrW = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * cBeamW);
                        if (pyroAct) sIrrW *= evalPyroRatioTransmittance(waterShadowRo, jSunW, 24.0, seed);
                        vec3 Hgl = normalize(V + jSunW);
                        float Fg = fresnelDielectric(clamp(dot(V, Hgl), 0.0, 1.0), 1.0 / 1.333);
                        float Dg = D_GGX(max(0.0, dot(standingWaterN, Hgl)), glintAlpha);
                        float Gg = G2_GGX(wNdotV, wNdotL, glintAlpha);
                        vec3 gS = sIrrW * ((Dg * Gg * Fg) / max(1e-4, 4.0 * wNdotV));
                        float gL = fireflyMetric(gS);
                        if (gL > glintCap) gS *= (glintCap / gL);
                        waterGlints += gS;
                    }
                } else if (cBeamW <= 0.008) {
                    sharedSunVisKnown = true;
                    sharedSunVis = false;
                }
            }
            if (uSettings.dynamicLightCount > 0u) {
                uint nDynW = min(uSettings.dynamicLightCount, 10u);
                for (uint li = 0u; li < nDynW; ++li) {
                    vec3 Lw; float dLw; vec3 irrW;
                    if (!evalDynamicLightSample(dynamicLights[li], waterSurfPos, rand02(seed), Lw, dLw, irrW)) continue;
                    float wNdotL = dot(standingWaterN, Lw);
                    if (wNdotL > 0.0 && traceShadow(waterShadowRo, Lw, max(0.02, dLw - 0.02))) {
                        if (pyroAct && dLw > 0.65) irrW *= mix(1.0, evalPyroRatioTransmittance(waterShadowRo, Lw, min(dLw - 0.2, 12.0), seed), 0.78);
                        vec3 Hgl = normalize(V + Lw);
                        float Fg = fresnelDielectric(clamp(dot(V, Hgl), 0.0, 1.0), 1.0 / 1.333);
                        float Dg = D_GGX(max(0.0, dot(standingWaterN, Hgl)), glintAlpha);
                        float Gg = G2_GGX(wNdotV, wNdotL, glintAlpha);
                        vec3 gS = irrW * ((Dg * Gg * Fg) / max(1e-4, 4.0 * wNdotV));
                        float gL = fireflyMetric(gS);
                        if (gL > glintCap) gS *= (glintCap / gL);
                        waterGlints += gS;
                    }
                }
            }
            // Live 3D Navier-Stokes volumetric fire specular glints on Wave-PDE ripples (replaces fake orbiting point-light glints!)
            if (pyroAct) {
                vec3 fPosW, fIntW;
                if (fvSampleEmissivePyroVoxel(waterSurfPos, seed, fPosW, fIntW)) {
                    vec3 toFW = fPosW - waterShadowRo;
                    float d2FW = dot(toFW, toFW);
                    float dFW  = sqrt(max(1e-4, d2FW));
                    vec3 lFW   = toFW / dFW;
                    float wNdotF = dot(standingWaterN, lFW);
                    if (wNdotF > 0.0 && traceShadow(waterShadowRo, lFW, max(0.02, dFW - 0.04))) {
                        vec3 fIrrW = (fIntW / max(0.16, d2FW + 0.10)) * evalPyroRatioTransmittance(waterShadowRo, lFW, min(dFW, 10.0), seed);
                        vec3 Hfw = normalize(V + lFW);
                        float Ffw = fresnelDielectric(clamp(dot(V, Hfw), 0.0, 1.0), 1.0 / 1.333);
                        float fireGlintAlpha = max(0.0036, glintAlpha);
                        float Dfw = D_GGX(max(0.0, dot(standingWaterN, Hfw)), fireGlintAlpha);
                        float Gfw = G2_GGX(wNdotV, wNdotF, fireGlintAlpha);
                        vec3 gFw = fIrrW * ((Dfw * Gfw * Ffw) / max(1e-4, 4.0 * wNdotV));
                        float gFL = fireflyMetric(gFw);
                        if (gFL > glintCap) gFw *= (glintCap / gFL);
                        waterGlints += gFw;
                    }
                }
            }

            // 2. Hardware Ray-Traced Snell Refraction (n = 1.0 -> 1.333) through water depth to actual 3D stone bed underneath!
            // On shallow millimeter-deep coastal street puddles (effWaterH < 3cm), reuse the exact G-Buffer bed with Snell lateral offset
            // (eliminates 1 non-opaque 5mm BVH ray + 1 redundant bed shadow ray per puddle pixel with identical visual fidelity!).
            vec3 refrDirW = refract(-V, Hw, 1.0 / 1.333);
            refrDirW = (dot(refrDirW, refrDirW) < 1e-4) ? (-geomN) : normalize(refrDirW);

            HitSurface bedHit;
            bedHit.hit = false;
            if (!(SPEC_FAST_PATH == 2u && SPEC_COASTAL_SKY != 0u && effWaterH < 0.030)) {
                float maxBedSearch = max(0.05, effWaterH * 8.0 + 0.10);
                bedHit = traceRayQueryIndirect(waterSurfPos, refrDirW, 0.00005, maxBedSearch, 0x01u, SPEC_FAST_PATH != 0u);
            }

            vec3 bedPos = hitPos;
            vec3 bedGeomN = geomN;
            SurfaceSample bedSurf;
            float sIn = effWaterH / max(0.25, abs(dot(refrDirW, geomN)));
            float bFlags = 0.0, bTrans = 0.0, bSss = 0.0;

            if (bedHit.hit) {
                bedSurf = resolveSurfaceIndirectById(bedHit.materialId, bedHit, -refrDirW, 0u, bFlags, bTrans, bSss);
            }
            if (bedHit.hit && bTrans <= 0.25) {
                bedPos = bedHit.pos;
                bedGeomN = bedHit.geomN;
                sIn = max(standingWaterDepthM, bedHit.t);
                // Apply consistent Lekner-Dorfman submerged pore saturation to ray-hit stone bed so ray-hit & fallback match seamlessly!
                float bedPorosity = (1.0 - bedSurf.metallic) * smoothstep(0.08, 0.44, bedSurf.roughness);
                bedSurf.albedo = mix(bedSurf.albedo, pow(max(bedSurf.albedo, vec3(1e-4)), vec3(1.36)) * 0.56, bedPorosity);
                bedSurf.roughness = max(0.34, bedSurf.roughness * 0.70);
            } else {
                vec3 lateralShift = refrDirW * sIn;
                lateralShift -= geomN * dot(lateralShift, geomN);
                bedPos = waterSurfPos + refrDirW * sIn;
                bedPos -= geomN * dot(bedPos - hitPos, geomN);
                bedSurf.albedo = surfAlbedo;
                bedSurf.roughness = max(0.36, roughness);
                bedSurf.metallic = metallic;
                bedSurf.normal = surfN;
                bedSurf.emissive = emissive;
            }

            // Physical Two-Way Beer-Lambert Water Column Absorption (incoming light path sOut + refracted view path sIn)
            vec3 beerTrans = exp(-vec3(7.2, 3.2, 1.8) * (sIn + standingWaterDepthM * 1.18));

            // Shade Refracted 3D Submerged Stone Bed (Sun + DynamicLights + Live 3D Fire-Voxel NEE + Wave-PDE Caustics + radCache GI)
            vec3 bedRad = bedSurf.emissive;
            vec3 bedOff = bedPos + bedGeomN * 0.0018;
            vec3 bedDiffAlb = bedSurf.albedo * ((1.0 - bedSurf.metallic) * INV_PI);
            float caustStr = clamp(uSettings.weatherFx.w, 0.0, 1.0);
            vec3 caustSunDir = sunDirW;

            if (uSettings.sunDirIntensity.w > 0.01 && sunDirW.y > -0.02) {
                vec3 jSunB = (SPEC_FAST_PATH == 2u && SPEC_COASTAL_SKY != 0u) ? sharedSunDir : sampleSunDiskDir(sunDirW, rand02(seed));
                caustSunDir = jSunB;
                float nsB = dot(bedSurf.normal, jSunB);
                bool frontSunB = (nsB > 0.0 && dot(bedGeomN, jSunB) > 0.0);
                vec3 sunTrB = vec3(0.0);
                if (frontSunB) {
                    if (SPEC_FAST_PATH == 2u && SPEC_COASTAL_SKY != 0u) {
                        if (sharedSunVisKnown) {
                            sunTrB = sharedSunVis ? vec3(1.0) : vec3(0.0);
                        } else if (sharedSunBeam > 0.008) {
                            sunTrB = traceShadowOpaque(bedOff, jSunB, 200.0) ? vec3(1.0) : vec3(0.0);
                        }
                    } else {
                        sunTrB = traceShadowTransmittance(bedOff, jSunB, 400.0);
                    }
                }
                if (frontSunB && dot(sunTrB, vec3(1.0)) > 0.001) {
                    float bFrac = (SPEC_COASTAL_SKY != 0u) ? sharedSunBeam : beamFraction(bedOff);
                    vec3 sIrrB = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * bFrac) * sunTrB;
                    if (pyroAct) sIrrB *= evalPyroRatioTransmittance(bedOff, jSunB, 24.0, seed);
                    float FsunEntry = fresnelDielectric(clamp(jSunB.y, 0.05, 1.0), 1.0 / 1.333);
                    vec3 caustRGB = (caustStr > 0.005 && standingWaterDepthM > 0.0002)
                        ? mix(vec3(1.0), evalWavePdeCausticsRGB(bedPos.xz, caustSunDir, standingWaterDepthM), caustStr)
                        : vec3(1.0);
                    bedRad += bedDiffAlb * nsB * sIrrB * ((1.0 - FsunEntry) * caustRGB);
                }
            }
            if (uSettings.dynamicLightCount > 0u) {
                uint nDynB = min(uSettings.dynamicLightCount, 10u);
                float dynBedCap = min(uSettings.fireflyClamp, 12.0 * lMax);
                for (uint li = 0u; li < nDynB; ++li) {
                    vec3 Lb; float dLb; vec3 irrB;
                    if (!evalDynamicLightSample(dynamicLights[li], bedPos, rand02(seed), Lb, dLb, irrB)) continue;
                    float nsL = dot(bedSurf.normal, Lb);
                    if (dot(bedGeomN, Lb) > 0.0 && nsL > 0.0 && traceShadow(bedOff, Lb, max(0.02, dLb - 0.02))) {
                        if (pyroAct && dLb > 0.65) irrB *= mix(1.0, evalPyroRatioTransmittance(bedOff, Lb, min(dLb - 0.2, 12.0), seed), 0.78);
                        vec3 lightCaust = (caustStr > 0.005 && standingWaterDepthM > 0.0002 && Lb.y > 0.18)
                            ? mix(vec3(1.0), evalWavePdeCausticsRGB(bedPos.xz, Lb, standingWaterDepthM), caustStr * clamp(Lb.y, 0.0, 1.0))
                            : vec3(1.0);
                        vec3 cBed = bedDiffAlb * nsL * irrB * lightCaust;
                        float cbL = fireflyMetric(cBed);
                        if (cbL > dynBedCap) cBed *= (dynBedCap / cbL);
                        bedRad += cBed;
                    }
                }
            }
            if (pyroAct) {
                vec3 fPosB, fIntB;
                if (fvSampleEmissivePyroVoxel(bedPos, seed, fPosB, fIntB)) {
                    vec3 toFB = fPosB - bedOff;
                    float d2FB = dot(toFB, toFB);
                    float dFB = sqrt(max(1e-4, d2FB));
                    vec3 lFB = toFB / dFB;
                    float nsF = dot(bedSurf.normal, lFB);
                    if (dot(bedGeomN, lFB) > 0.0 && nsF > 0.0 && traceShadow(bedOff, lFB, max(0.02, dFB - 0.04))) {
                        vec3 fIrrB = (fIntB / max(0.14, d2FB + 0.08)) * evalPyroRatioTransmittance(bedOff, lFB, min(dFB, 10.0), seed);
                        bedRad += min(bedDiffAlb * nsF * fIrrB, vec3(lMax * 10.0));
                    }
                }
            }
            if (useRadCache) {
                uint bTag;
                uint bIdx = hashRadianceCellWithTag(bedPos, bedGeomN, uCam.position.xyz, bTag);
                if (radCache[bIdx].keyTag == bTag && radCache[bIdx].resolvedRad.w > 0.04) {
                    // radCache stores (Direct + Indirect)/pi; scale to 0.34 indirect multi-bounce fill so Direct Sun/Fire isn't double-counted!
                    bedRad += bedSurf.albedo * (1.0 - bedSurf.metallic) * (radCache[bIdx].resolvedRad.rgb * lMax * 0.34);
                } else {
                    vec3 skyBed = (SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(vec3(0.0, 0.85, 0.0), false) : evalSkyAtmosphere(vec3(0.0, 0.85, 0.0), false);
                    bedRad += bedSurf.albedo * (1.0 - bedSurf.metallic) * min(skyBed * 0.28, vec3(lMax * 2.0));
                }
            }

            float cosExitW = clamp(abs(dot(refrDirW, Hw)), 0.05, 1.0);
            float FwExit = fresnelDielectric(cosExitW, 1.333);
            float twoWayTrans = (1.0 - Fw) * mix(1.0 - FwExit, 1.0, 0.48); // accounts for internal water-bed multi-reflection recycling
            specTotal += (standingWaterFilm * fogTrans) * (waterGlints + twoWayTrans * beerTrans * bedRad);
            }
        }

        // Keep 2 stratified rays for clearcoat surfaces (1 coat + 1 base = glass-smooth showroom reflections
        // across DLSS-RR, DLSS-SR, AND Native TSR!) and close/mid glossy & satin dielectrics / anodized metals.
        // Keep paired lobe sampling for close lacquer. For distant wet
        // materials use the same probability-weighted mixture as dry RR.
        bool wantTwoCoat  = (SPEC_FAST_PATH == 0u || (SPEC_FAST_PATH == 2u && lacquer && hitT < 4.)) && !hasDualLayerWater && (matClearcoat > 0.15) && !isSubsurface && !isCloth;
        bool wantTwoSss   = (SPEC_FAST_PATH == 0u) && isDlssRR && isSubsurface && !hasDualLayerWater;
        bool wantTwoGloss = !hasDualLayerWater && !isSubsurface && !isCloth && (
            (!isDlssRR && metallic > 0.35 && roughness >= 0.08 && roughness < 0.42 && hitT <= 8.0)
        );
        int nSpecRays = (wantTwoCoat || wantTwoGloss || wantTwoSss) ? 2 : 1;
        vec3 specAcc = vec3(0.0);
        float dirSpecLum = luminance(dirSpec4.rgb * fogTrans);
        float hitTAcc = dirSpecLum * clamp(dirSpec4.w, 0.15, 500.0);
        float hitWAcc = dirSpecLum;

        float lacquerDistance=-1.;
        for (int si = 0; si < nSpecRays; ++si) {
            vec3 specDir = vec3(0.0);
            vec3 specWeight = vec3(0.0);
            float specPdf = 1.0;
            float rayAlphaForDist = 0.002;
            bool nextIsDelta = true;
            bool didRefract = false;
            bool enteredSSS = false;

            vec3 primSssAlbedo = vec3(0.8);
            float primSssSigmaT = 9.0;
            if (hasDualLayerWater) {
                specDir = waterReflDir;
                specWeight = vec3(waterReflW);
                specPdf = 1.0;
                nextIsDelta = waterIsDelta;
            } else if (isSubsurface) {
                MaterialGPU mat = materials[matId];
                float origSssW = mat.subsurfaceColor.w;
                primSssAlbedo = clamp(mat.subsurfaceColor.rgb * 0.92 + surfAlbedo * 0.08, vec3(0.05), vec3(0.95));
                primSssSigmaT = mix(14.0, 3.6, origSssW);
                SurfaceSample surf;
                surf.albedo = surfAlbedo; surf.roughness = roughness; surf.metallic = metallic;
                surf.normal = surfN; surf.emissive = emissive;
                vec3 T, B;
                buildONB(surfN, T, B);
                if (nSpecRays == 2 && ff && origSssW > 0.05) {
                    // Exact 2-ray Bernoulli stratification across volume SSS entry vs front-surface BSDF:
                    // Eliminates 53%/47% binary coin-flip stipple on backlit translucent monoliths & wax while keeping E[Lo] 100% identical!
                    float cosV = max(0.0, dot(surfN, V));
                    float fEntry = fresnelSchlickFloat(cosV, 0.03);
                    float sssEnterProb = clamp(origSssW * (1.0 - fEntry) * 0.55, 0.01, 0.99);
                    if (si == 0) {
                        vec3 t0, b0;
                        buildONB(-geomN, t0, b0);
                        vec2 xiSss = rand02(seed);
                        float phi = TWO_PI * xiSss.x;
                        float cosT = sqrt(max(0.05, xiSss.y));
                        float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
                        specDir = normalize(t0 * (sinT * cos(phi)) + b0 * (sinT * sin(phi)) - geomN * cosT);
                        specWeight = vec3(sssEnterProb * 2.0);
                        specPdf = cosT * INV_PI;
                        nextIsDelta = true;
                        didRefract = false;
                        enteredSSS = true;
                    } else {
                        mat.subsurfaceColor.w = 0.0;
                        sampleBSDF(mat, surf, V, geomN, surfN, T, B, ff, 0.0, seed,
                                   specDir, specWeight, specPdf, nextIsDelta, didRefract, enteredSSS);
                        specWeight *= (1.0 - sssEnterProb) * 2.0;
                    }
                } else {
                    sampleBSDF(mat, surf, V, geomN, surfN, T, B, ff, 0.0, seed,
                               specDir, specWeight, specPdf, nextIsDelta, didRefract, enteredSSS);
                }
            } else if (matClearcoat <= 0.01 && roughness < 0.03) {
                surfN = horizonNormal(surfN,geomN,V);
                specDir = reflect(-V, surfN);
                if (dot(specDir, geomN) > 0.0) {
                    float cosV = max(0.0, dot(surfN, V));
                    float f0r = (matIor - 1.0) / (matIor + 1.0);
                    float f0d = f0r * f0r;
                    vec3 F0 = mix(vec3(f0d), surfAlbedo, clamp(metallic, 0.0, 1.0));
                    specWeight = fresnelSchlickVec3(cosV, F0);
                    specPdf = 1.0;
                    nextIsDelta = true;
                }
            } else {
                float rough = clamp(roughness, 0.035, 1.0);
                float alpha = rough * rough;
                float coatRough = clamp(matClearcoatRoughness, 0.02, 1.0);
                float coatAlpha = coatRough * coatRough;
                // Per NVIDIA DLSS-RR Guide Section 3.5: use independent xxhash32 white-noise sampling under DLSS-RR (zero screen-pinned IGN dither waves in motion!)
                vec2 baseSpecXi = isDlssRR ? rand02(seed) : blueNoise2D(px, uSettings.frameIndex, 73u + uint(si) * 29u);
                if(paint && isDlssRR) {
                    // Independent per-pixel shifts of a progressive R2 sequence.
                    // Fixed-point phase avoids a short loop and float phase loss.
                    uint key=seedPixel(px,uint(si),0x9e3779b9u);
                    uvec2 phase=uvec2(key,seedPixel(px,uint(si),0xa511e9b3u))+
                        uSettings.frameIndex*uvec2(3242174889u,2447445414u);
                    baseSpecXi=(vec2(phase>>9u)+.5)/8388608.;
                }
                // Fixed coat/base pairing stratifies lobe selection already.
                // Both conditional GGX samples need the full azimuth range.
                bool pairedCoat = nSpecRays == 2 && matClearcoat > 0.15;
                vec2 xi = (nSpecRays > 1 && !pairedCoat)
                    ? vec2(baseSpecXi.x, (float(si) + baseSpecXi.y) / float(nSpecRays))
                    : baseSpecXi;
                float coatSelectProb = (matClearcoat > 0.001) ? clamp(matClearcoat * 0.45, 0.05, 0.45) : 0.0;
                bool pickCoat = false;
                if (pairedCoat) {
                    coatSelectProb = 0.5;
                    pickCoat = (si == 0);
                } else if (coatSelectProb > 0.0) {
                    float uLobe = isDlssRR ? rand01(seed) : blueNoise2D(px, uSettings.frameIndex, 109u).x;
                    pickCoat = (uLobe < coatSelectProb);
                }
                float useAlpha = pickCoat ? coatAlpha : alpha;
                rayAlphaForDist = useAlpha;
                surfN = horizonNormal(surfN,geomN,V);
                if (isWaterCoat || lacquer) waterCoatN = horizonNormal(waterCoatN,geomN,V);
                vec3 lobeN = ((isWaterCoat || lacquer) && pickCoat) ? waterCoatN : surfN;
                vec3 T, B;
                buildONB(lobeN, T, B);
                vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, lobeN)));
                vec3 Hlocal = sampleGGX_VNDF(Ve, useAlpha, useAlpha, xi);
                vec3 H = normalize(T * Hlocal.x + B * Hlocal.y + lobeN * Hlocal.z);
                specDir = reflect(-V, H);
                if (dot(specDir, geomN) > 0.0 && dot(specDir, lobeN) > 0.0) {
                    float NdotL = max(1e-4, dot(surfN, specDir));
                    float NdotV = max(1e-4, dot(surfN, V));
                    float NdotH = max(0.0, dot(surfN, H));
                    float VdotH = max(0.0, dot(V, H));
                    float met = clamp(metallic, 0.0, 1.0);
                    float f0rD = (matIor - 1.0) / (matIor + 1.0);
                    float F0_diel = f0rD * f0rD;
                    vec3 F0 = mix(vec3(F0_diel), surfAlbedo, met);
                    vec3 F = fresnelSchlickVec3(VdotH, F0);
                    float D = D_GGX(NdotH, alpha);
                    float G = G2_GGX(NdotV, NdotL, alpha);
                    vec3 spec = (D * G * F) / max(1e-5, 4.0 * NdotV * NdotL);
                    vec3 fAvg = F0 + (1.0 - F0) / 21.0;
                    float msScale = (rough * 0.62) * (1.0 - 0.35 * NdotL);
                    spec *= (1.0 + F0 * msScale * fAvg * 1.85);
                    if(paint) spec=binderSpec(binderF0(met,surfAlbedo,matClearcoat<.1),met,surfAlbedo,
                        NdotV,NdotL,NdotH,VdotH,D,G,flakes);
                    if (matSheen > 0.001) {
                        float sheenMask = clamp(1.0 - met * 2.8, 0.0, 1.0);
                        if (sheenMask > 0.001) {
                            float Dsheen = D_Charlie(NdotH, max(0.32, rough));
                            float rim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.0);
                            vec3 sheenTint = mix(vec3(1.0), surfAlbedo, 0.30);
                            spec += sheenMask * matSheen * sheenTint * min(Dsheen * rim * 0.18, 0.30);
                        }
                    }
                    vec3 coatSpec = vec3(0.0);
                    float Dc = 0.0;
                    float cNdotV = NdotV;
                    if (matClearcoat > 0.001) {
                        float cNdotL = (isWaterCoat || lacquer) ? max(1e-4, dot(waterCoatN, specDir)) : NdotL;
                        cNdotV = (isWaterCoat || lacquer) ? max(1e-4, dot(waterCoatN, V)) : NdotV;
                        float cNdotH = (isWaterCoat || lacquer) ? max(0.0, dot(waterCoatN, H)) : NdotH;
                        Dc = paint ? vehicleD(min(1.,cNdotH),coatAlpha) : D_GGX(cNdotH, coatAlpha);
                        float Gc = G2_GGX(cNdotV, cNdotL, coatAlpha);
                        float Fc = fresnelSchlickFloat(VdotH, isWaterCoat ? 0.02 : 0.04) * matClearcoat;
                        coatSpec = vec3((Dc * Gc * Fc * (cNdotL / NdotL)) / max(1e-5, 4.0 * cNdotV * cNdotL));
                        spec *= (1.0 - Fc);
                    }
                    vec3 sVal = (spec + coatSpec) * NdotL;
                    float pdfBase = (D * G1_GGX(NdotV, alpha)) / max(1e-5, 4.0 * NdotV);
                    float pdfCoat = (coatSelectProb > 0.0) ? ((Dc * G1_GGX(cNdotV, coatAlpha)) / max(1e-5, 4.0 * cNdotV)) : 0.0;
                    float specMixPdf = (1.0 - coatSelectProb) * pdfBase + coatSelectProb * pdfCoat;
                    specWeight = sVal / max(1e-5, specMixPdf);
                    specPdf = specMixPdf;
                    // Keep nextIsDelta=false for all finite-alpha GGX/clearcoat lobes (true delta mirrors took line 596) so subpath.glsl applies exact MIS!
                    nextIsDelta = false;
                }
            }

            if (dot(specWeight, specWeight) > 1e-8) {
                float stepIn = didRefract ? 0.00008 : 0.002;
                vec3 sRo = hasDualLayerWater ? waterReflRo
                         : ((didRefract || enteredSSS) ? (hitPos - geomN * stepIn) : (hitPos + geomN * 0.002));
                float effPrimSpecR = (matClearcoat > 0.15) ? min(roughness, max(0.02, matClearcoatRoughness)) : roughness;
                float primNeeSpecShare = (hasDualLayerWater || isSubsurface || nextIsDelta) ? 0.0 : smoothstep(0.24, 0.38, effPrimSpecR);
                float primEnvSpecShare = (hasDualLayerWater || isSubsurface || nextIsDelta || (metallic > 0.9 && roughness < 0.05))
                    ? 0.0 : clamp(1.0 - standingWaterFilm, 0.0, 1.0);
                vec3 subLo, fPos, fGeomN; float fHitT; bool fSky;
                traceIndirectSubpath(sRo, specDir, nextIsDelta, primNeeSpecShare, primEnvSpecShare, specPdf, 0.0, vec3(1.0),
                                     didRefract && ff, matAbsorptionSigma.rgb,
                                     enteredSSS, primSssAlbedo, primSssSigmaT,
                                     useRadCache, isCacheQuery, seed,
                                     subLo, fHitT, fPos, fGeomN, fSky);
                vec3 raySpecC = specWeight * subLo * fogTrans;
                specAcc += raySpecC;
                // The broad binder ray sometimes hits sky while the sharp
                // reflection hits a nearby car. Never average those depths.
                if(lacquer && wantTwoCoat && si==0 && fHitT>0.)
                    lacquerDistance=min(fHitT,500.);
                // Weight virtual hit distance by lobe sharpness so scattered rough base-flake rays NEVER thrash clearcoat uDlssSpecHitDist in motion!
                float sharpPrior = (wantTwoCoat && si == 0) ? 0.25 : clamp(0.002 / max(0.002, rayAlphaForDist), 0.003, 0.08);
                float wT = sharpPrior + luminance(raySpecC) * ((wantTwoCoat && si == 1) ? 0.25 : 1.0);
                hitTAcc += wT * fHitT;
                hitWAcc += wT;
            }
        }
        specTotal += specAcc / float(nSpecRays);
        specHitT = lacquerDistance>0. ? lacquerDistance : (hitWAcc > 1e-5) ? (hitTAcc / hitWAcc) : clamp(dirSpec4.w, 0.25, 500.0);
    }

    float metalCap = mix(14.0, 6.0, smoothstep(0.08, 0.28, roughness));
    bool hasWetOrClearcoatSpec = isWaterCoat || (matClearcoat > 0.18 && matClearcoatRoughness < 0.14);
    float specCap = (isTransOrDelta || hasWetOrClearcoatSpec || (metallic > 0.5 && roughness < 0.08))
                  ? min(uSettings.fireflyClamp, ((uSettings.flags & RF_DLSS_RR) != 0u && isTransmissive ? 12.0 : 18.0) * lMax)
                  : (isCloth ? min(uSettings.fireflyClamp, 4.0 * lMax)
                  : (((uSettings.flags & RF_DLSS_RR) != 0u)
                      ? min(uSettings.fireflyClamp, ((metallic < 0.5) ? 12.0 : metalCap) * lMax)
                      : min(uSettings.fireflyClamp, ((metallic < 0.5) ? 12.0 : metalCap) * lMax)));
    float sLum = fireflyMetric(specTotal);
    if (sLum > specCap) specTotal *= (specCap / sLum);
    imageStore(uSpecRaw, px, vec4(isFiniteVec3(specTotal) ? specTotal : vec3(0.0), specHitT));
}
