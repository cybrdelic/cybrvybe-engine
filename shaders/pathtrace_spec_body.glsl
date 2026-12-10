// Shared Dedicated Specular / Refraction / Dispersion / SSS Secondary Ray Pass Body
// Included by both pathtrace_spec.comp (Compute fallback) and pathtrace_spec.rgen (VK_KHR_ray_tracing_pipeline)

#include "common.glsl"
#include "procedural_materials.glsl"
#include "sky.glsl"
#include "bsdf.glsl"
#include "rt_shared.glsl"
#include "authored_diffuse_disk.glsl"
#include "subpath.glsl"

layout(set = 1, binding = 1,  rgba16f) uniform readonly image2D uAlbedo;
layout(set = 1, binding = 2,  rgba32f) uniform readonly image2D uNormalDepth;
layout(set = 1, binding = 3,  rgba32f) uniform readonly image2D uMotionId;
layout(set = 1, binding = 11, rgba32f) uniform readonly image2D uGPosDepth;
layout(set = 1, binding = 12, rgba16f) uniform readonly image2D uGGeomNormal;
layout(set = 1, binding = 17, rgba32f) uniform writeonly image2D uSpecRaw;
layout(set = 1, binding = 22, rgba32f) uniform readonly image2D uDirectSpec;

void main() {
    ivec2 px = AETHER_THREAD_ID;
    if (px.x >= int(uSettings.width) || px.y >= int(uSettings.height)) return;

    vec4 gpos = imageLoad(uGPosDepth, px);
    if (gpos.w <= 0.0) {
        imageStore(uSpecRaw, px, vec4(0.0, 0.0, 0.0, 1000.0));
        return;
    }

    vec4 gnd  = imageLoad(uNormalDepth, px);
    vec4 ggnd = imageLoad(uGGeomNormal, px);
    vec4 gmot = imageLoad(uMotionId, px);
    vec4 gAlb = imageLoad(uAlbedo, px);
    uint matId; bool ff;
    unpackPrimaryHitMeta(gmot.w, matId, ff);

    vec3 hitPos = gpos.xyz;
    float hitT = gpos.w;
    vec3 ro = uCam.position.xyz;
    vec3 viewRd = normalize(hitPos - ro);
    float fogTrans = computeFogTransmittance(ro, viewRd, hitT);

    float roughness = ggnd.w;
    float metallic  = gAlb.a;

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
    {
        MaterialGPU mat = materials[matId];
        emissive = mat.emissive.rgb * mat.emissive.w;
        if (mat.proceduralType == 8u) {
            SurfaceSample sTmp;
            sTmp.albedo = gAlb.rgb;
            sTmp.roughness = roughness;
            sTmp.metallic = metallic;
            sTmp.normal = gnd.xyz;
            sTmp.emissive = emissive;
            evaluateProceduralSurface(mat, hitPos, vec2(0.0), vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, 1.0), sTmp);
            emissive = sTmp.emissive;
        }
        needsSpecularRay = needsDedicatedSpecularRay(mat, metallic, roughness);
        isCloth = isClothMaterial(mat);
        if (!needsSpecularRay) {
            vec3 emitContrib = (length(emissive) > 1e-4 && ff) ? emissive : vec3(0.0);
            vec3 specTotal = (imageLoad(uDirectSpec, px).rgb + emitContrib) * fogTrans;
            float lMax = preExposureLMax();
            float specCap = isCloth ? min(uSettings.fireflyClamp, 4.0 * lMax)
                          : (((uSettings.flags & RF_DLSS_RR) != 0u && metallic < 0.5)
                              ? min(uSettings.fireflyClamp, 2.8 * lMax)
                              : min(uSettings.fireflyClamp, 10.0 * lMax));
            float sLum = fireflyMetric(specTotal);
            if (sLum > specCap) specTotal *= (specCap / sLum);
            imageStore(uSpecRaw, px, vec4(isFiniteVec3(specTotal) ? specTotal : vec3(0.0), 0.0));
            return;
        }
        isTransmissive = (mat.transmission > 0.05);
        isSubsurface   = (!isTransmissive && mat.subsurfaceColor.w > 0.15);
        matIor = mat.ior;
        matClearcoat = mat.clearcoat;
        matClearcoatRoughness = mat.clearcoatRoughness;
        matSheen = mat.sheen;
        matAbsorptionSigma = mat.absorptionSigma;
        bool isSpecLike = isSpecularLikeMaterial(mat, metallic, roughness, mat.baseColor.rgb, emissive);
        surfAlbedo = isSpecLike ? mat.baseColor.rgb : gAlb.rgb;
        if (mat.proceduralType != 0u && isSpecLike) {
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

    vec3 emitContrib = (length(emissive) > 1e-4 && ff) ? emissive : vec3(0.0);
    vec3 specTotal = (imageLoad(uDirectSpec, px).rgb + emitContrib) * fogTrans;

    uint seed = seedPixel(px, uSettings.frameIndex, 73u);

    bool isDlssRR    = (uSettings.flags & RF_DLSS_RR) != 0u;
    bool useRadCache = (uSettings.flags & RF_RADIANCE_CACHE) != 0u;
    uvec2 cCoord = isDlssRR ? uvec2(px) : (uvec2(px) >> 3u);
    uint tileHash = (cCoord.x * 73856093u) ^ (cCoord.y * 19349663u) ^ (uSettings.frameIndex * 83492791u);
    uint qMask = (uSettings.frameIndex >= 16u) ? 7u : 3u;
    bool isCacheQuery = useRadCache && (uSettings.frameIndex >= 6u) && ((tileHash & qMask) != 0u);

    vec3 surfN = gnd.xyz;
    vec3 geomN = ggnd.xyz;
    vec3 V = -viewRd;

    float lMax = preExposureLMax();
    bool isTransOrDelta = isTransmissive || isSubsurface;
    float specHitT      = 0.0;

    if (isTransmissive) {
        float rough = clamp(roughness, 0.01, 1.0);
        float alpha = rough * rough;
        bool transDelta = (rough < 0.06);
        vec3 H = surfN;
        if (rough >= 0.03) {
            vec3 T, B;
            buildONB(surfN, T, B);
            vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, surfN)));
            vec3 Hlocal = sampleGGX_VNDF(Ve, alpha, alpha, rand02(seed));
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

        if ((1.0 - F) > 0.002) {
            if (!doDisp) {
                vec3 refr = refract(-V, H, etaBase);
                if (!(dot(refr, refr) >= 0.001)) {
                    reflTint += vec3(1.0 - F);
                } else {
                    vec3 refrLo, fPos, fGeomN; float fHitT; bool fSky;
                    traceIndirectSubpath(hitPos - geomN * 0.002, safeNormalize(refr, -geomN), transDelta, 1.0, 0.0, vec3(1.0),
                                         ff, matAbsorptionSigma.rgb, useRadCache, isCacheQuery, seed,
                                         refrLo, fHitT, fPos, fGeomN, fSky);
                    specTotal += ((1.0 - F) * surfAlbedo) * refrLo * fogTrans;
                    weightedHitT += (1.0 - F) * fHitT;
                    transWeightSum += (1.0 - F);
                }
            } else {
                const float shifts[3] = float[3](-0.35, 0.0, 0.38);
                const vec3 chMasks[3] = vec3[3](vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), vec3(0.0, 0.0, 1.0));
                uint dispBaseSeed = seed;
                uint dispOutSeed = seed;
                vec3 dispRgb = vec3(0.0);
                float chCap = min(uSettings.fireflyClamp, 7.5 * lMax);
                for (int c = 0; c < 3; ++c) {
                    uint chSeed = dispBaseSeed;
                    float iorC = max(1.02, matIor + shifts[c] * matAbsorptionSigma.w);
                    float etaC = ff ? (1.0 / iorC) : iorC;
                    vec3 refrC = refract(-V, H, etaC);
                    if (!(dot(refrC, refrC) >= 0.001)) {
                        reflTint += (1.0 - F) * chMasks[c];
                    } else {
                        vec3 chLo, fPos, fGeomN; float fHitT; bool fSky;
                        traceIndirectSubpath(hitPos - geomN * 0.002, safeNormalize(refrC, -geomN), transDelta, 1.0, shifts[c], vec3(1.0),
                                             ff, matAbsorptionSigma.rgb, useRadCache, isCacheQuery, chSeed,
                                             chLo, fHitT, fPos, fGeomN, fSky);
                        vec3 chContrib = ((1.0 - F) * surfAlbedo * chMasks[c]) * chLo;
                        if (uSettings.accumFrameCount <= 1u) {
                            chContrib = min(chContrib, vec3(chCap));
                        }
                        dispRgb += chContrib;
                        weightedHitT += ((1.0 - F) * 0.333333) * fHitT;
                        transWeightSum += (1.0 - F) * 0.333333;
                    }
                    if (c == 1) dispOutSeed = chSeed;
                }
                if (uSettings.accumFrameCount <= 1u && isDlssRR) {
                    // Chromatic firefly despike: preserves rich rainbow dispersion fringes while mathematically
                    // clamping isolated 1-channel nuclear R/G/B spikes before DLSS-RR
                    float chMin = min(dispRgb.r, min(dispRgb.g, dispRgb.b));
                    float chMax = max(dispRgb.r, max(dispRgb.g, dispRgb.b));
                    float chMed = dispRgb.r + dispRgb.g + dispRgb.b - chMin - chMax;
                    float chLimit = chMed * 3.0 + 0.85 * lMax;
                    dispRgb = min(dispRgb, vec3(chLimit));
                }
                specTotal += dispRgb * fogTrans;
                seed = dispOutSeed;
            }
        }

        float rw = max(reflTint.r, max(reflTint.g, reflTint.b));
        if (rw > 0.002) {
            vec3 reflLo, rPos, rGeomN; float rHitT; bool rSky;
            traceIndirectSubpath(hitPos + geomN * 0.002, normalize(reflDir), transDelta, 1.0, 0.0, vec3(1.0),
                                 false, vec3(0.0), useRadCache, isCacheQuery, seed,
                                 reflLo, rHitT, rPos, rGeomN, rSky);
            specTotal += reflTint * reflLo * fogTrans;
            weightedHitT += rw * rHitT;
            transWeightSum += rw;
        }
        if (transWeightSum > 1e-4) {
            specHitT = weightedHitT / transWeightSum;
        }
    } else {
        // Keep 2 stratified rays for clearcoat surfaces (1 coat + 1 base = glass-smooth showroom reflections
        // across DLSS-RR, DLSS-SR, AND Native TSR!) and close/mid glossy dielectrics & satin anodized metals.
        bool wantTwoCoat = (matClearcoat > 0.15) && !isSubsurface && !isCloth;
        bool wantTwoGloss = !isSubsurface && !isCloth && (
            (isDlssRR && roughness >= 0.06 && roughness < 0.26 && hitT <= 12.0) ||
            (metallic > 0.35 && roughness >= 0.08 && roughness < 0.42 && hitT <= 8.0)
        );
        int nSpecRays = (wantTwoCoat || wantTwoGloss) ? 2 : 1;
        vec3 specAcc = vec3(0.0);
        float hitTAcc = 0.0;
        float hitWAcc = 0.0;

        for (int si = 0; si < nSpecRays; ++si) {
            vec3 specDir = vec3(0.0);
            vec3 specWeight = vec3(0.0);
            float specPdf = 1.0;
            bool nextIsDelta = true;
            bool didRefract = false;
            bool enteredSSS = false;

            if (isSubsurface) {
                MaterialGPU mat = materials[matId];
                SurfaceSample surf;
                surf.albedo = surfAlbedo; surf.roughness = roughness; surf.metallic = metallic;
                surf.normal = surfN; surf.emissive = emissive;
                vec3 T, B;
                buildONB(surfN, T, B);
                sampleBSDF(mat, surf, V, geomN, surfN, T, B, ff, 0.0, seed,
                           specDir, specWeight, specPdf, nextIsDelta, didRefract, enteredSSS);
            } else if (matClearcoat <= 0.01 && roughness < 0.03) {
                specDir = reflect(-V, surfN);
                if (dot(specDir, geomN) > 0.0) {
                    float cosV = max(0.0, dot(surfN, V));
                    float f0d = pow((matIor - 1.0) / (matIor + 1.0), 2.0);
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
                vec2 xi = (nSpecRays > 1)
                    ? vec2(rand01(seed), (float(si) + rand01(seed)) / float(nSpecRays))
                    : rand02(seed);
                float coatSelectProb = (matClearcoat > 0.001) ? clamp(matClearcoat * 0.45, 0.05, 0.45) : 0.0;
                bool pickCoat = false;
                if (nSpecRays == 2 && matClearcoat > 0.15) {
                    // Deterministic stratification across the 2 specular rays (1 clearcoat + 1 base):
                    // eliminates binary hit/miss clearcoat coin-flip clouds on glossy showroom floors & car paint!
                    coatSelectProb = 0.5;
                    pickCoat = (si == 0);
                } else {
                    pickCoat = (coatSelectProb > 0.0) && (rand01(seed) < coatSelectProb);
                }
                float useAlpha = pickCoat ? coatAlpha : alpha;
                vec3 T, B;
                buildONB(surfN, T, B);
                vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, surfN)));
                vec3 Hlocal = sampleGGX_VNDF(Ve, useAlpha, useAlpha, xi);
                vec3 H = normalize(T * Hlocal.x + B * Hlocal.y + surfN * Hlocal.z);
                specDir = reflect(-V, H);
                if (dot(specDir, geomN) > 0.0 && dot(specDir, surfN) > 0.0) {
                    // Exact inline OpenPBR specular BRDF + VNDF mixture PDF (zero 192B MaterialGPU reload or diffuse waste)
                    float NdotL = max(1e-4, dot(surfN, specDir));
                    float NdotV = max(1e-4, dot(surfN, V));
                    float NdotH = max(0.0, dot(surfN, H));
                    float VdotH = max(0.0, dot(V, H));
                    float met = clamp(metallic, 0.0, 1.0);
                    float F0_diel = pow((matIor - 1.0) / (matIor + 1.0), 2.0);
                    vec3 F0 = mix(vec3(F0_diel), surfAlbedo, met);
                    vec3 F = fresnelSchlickVec3(VdotH, F0);
                    float D = D_GGX(NdotH, alpha);
                    float G = G2_GGX(NdotV, NdotL, alpha);
                    vec3 spec = (D * G * F) / max(1e-5, 4.0 * NdotV * NdotL);
                    vec3 fAvg = F0 + (1.0 - F0) / 21.0;
                    float msScale = (rough * 0.62) * (1.0 - 0.35 * NdotL);
                    spec *= (1.0 + F0 * msScale * fAvg * 1.85);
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
                    if (matClearcoat > 0.001) {
                        Dc = D_GGX(NdotH, coatAlpha);
                        float Gc = G2_GGX(NdotV, NdotL, coatAlpha);
                        float Fc = fresnelSchlickFloat(VdotH, 0.04) * matClearcoat;
                        coatSpec = vec3((Dc * Gc * Fc) / max(1e-5, 4.0 * NdotV * NdotL));
                        spec *= (1.0 - Fc);
                    }
                    vec3 sVal = (spec + coatSpec) * NdotL;
                    float pdfBase = (D * G1_GGX(NdotV, alpha)) / max(1e-5, 4.0 * NdotV);
                    float pdfCoat = (coatSelectProb > 0.0) ? ((Dc * G1_GGX(NdotV, coatAlpha)) / max(1e-5, 4.0 * NdotV)) : 0.0;
                    float specMixPdf = (1.0 - coatSelectProb) * pdfBase + coatSelectProb * pdfCoat;
                    specWeight = sVal / max(1e-5, specMixPdf);
                    specPdf = specMixPdf;
                    nextIsDelta = (useAlpha < 0.0015);
                }
            }

            if (dot(specWeight, specWeight) > 1e-8) {
                vec3 sRo = (didRefract || enteredSSS) ? (hitPos - geomN * 0.002) : (hitPos + geomN * 0.002);
                vec3 subLo, fPos, fGeomN; float fHitT; bool fSky;
                traceIndirectSubpath(sRo, specDir, nextIsDelta, specPdf, 0.0, vec3(1.0),
                                     didRefract && ff, matAbsorptionSigma.rgb,
                                     useRadCache, isCacheQuery, seed,
                                     subLo, fHitT, fPos, fGeomN, fSky);
                vec3 raySpecC = specWeight * subLo * fogTrans;
                specAcc += raySpecC;
                float wT = 0.01 + luminance(raySpecC);
                hitTAcc += wT * fHitT;
                hitWAcc += wT;
            }
        }
        specTotal += specAcc / float(nSpecRays);
        specHitT = (hitWAcc > 1e-5) ? (hitTAcc / hitWAcc) : 0.0;
    }

    float metalCap = mix(10.0, 3.6, smoothstep(0.08, 0.28, roughness));
    float specCap = (isTransOrDelta || (metallic > 0.5 && roughness < 0.08))
                  ? min(uSettings.fireflyClamp, ((uSettings.flags & RF_DLSS_RR) != 0u && isTransmissive ? 8.0 : 18.0) * lMax)
                  : (isCloth ? min(uSettings.fireflyClamp, 4.0 * lMax)
                  : (((uSettings.flags & RF_DLSS_RR) != 0u)
                      ? min(uSettings.fireflyClamp, ((metallic < 0.5) ? 2.8 : metalCap) * lMax)
                      : min(uSettings.fireflyClamp, ((metallic < 0.5) ? 6.0 : metalCap) * lMax)));
    float sLum = fireflyMetric(specTotal);
    if (sLum > specCap) specTotal *= (specCap / sLum);
    imageStore(uSpecRaw, px, vec4(isFiniteVec3(specTotal) ? specTotal : vec3(0.0), specHitT));
}
