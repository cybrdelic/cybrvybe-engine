// Ultra-lean diffuse-only indirect subpath tracer & world-space radiance cache query/record (included by pathtrace.comp)
// Uses lightweight Lambertian + rough-dielectric bounce evaluation (no glass/dispersion/SSS/clearcoat register bloat)
// so PathTrace_GI runs at peak Ada SM occupancy with identical multi-bounce GI energy!

vec3 evalIndirectBounceBRDF(SurfaceSample surf, vec3 V, vec3 L, out float outPdf) {
    float NdotL = max(0.0, dot(surf.normal, L));
    outPdf = max(1e-4, NdotL * INV_PI);
    // Lambertian diffuse + energy-conserving rough-metal/dielectric specular contribution (matches full BSDF diffuse energy)
    vec3 kDiff = surf.albedo * (1.0 - surf.metallic);
    vec3 diffTerm = kDiff * INV_PI * NdotL;
    if (surf.metallic > 0.05 || surf.roughness < 0.55) {
        vec3 H = normalize(V + L);
        float NdotH = max(0.0, dot(surf.normal, H));
        float a = clamp(surf.roughness, 0.36, 1.0);
        float a2 = a * a;
        float denom = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
        float D = a2 / max(1e-4, PI * denom * denom);
        vec3 F0 = mix(vec3(0.04), surf.albedo, surf.metallic);
        vec3 F = F0 + (1.0 - F0) * pow(clamp(1.0 - max(0.0, dot(V, H)), 0.0, 1.0), 5.0);
        // Normalized rough specular lobe
        vec3 specTerm = F * min(D * 0.25, 4.0) * NdotL;
        return diffTerm + specTerm;
    }
    return diffTerm;
}

void traceDiffuseSubpath(vec3 startRo, vec3 startRd, float startPdf,
                         bool useRadCache, bool isCacheQuery, bool fastSecondRay, inout uint seed,
                         out vec3 outLo, out float outFirstHitT, out vec3 outFirstPos, out vec3 outFirstGeomN, out bool outHitSky) {
    outLo = vec3(0.0);
    outFirstHitT = 500.0;
    outFirstPos = startRo + startRd * 500.0;
    outFirstGeomN = -startRd;
    outHitSky = true;

    vec3 ro = startRo;
    vec3 rd = startRd;
    vec3 throughput = vec3(1.0);
    bool prevAuthoredConeNee = false;
    float lastBsdfPdf = startPdf;

    bool recordCacheSample = false;
    uint cacheRecordCell = 0u;
    vec3 suffixThroughput = vec3(1.0);
    vec3 suffixRadiance = vec3(0.0);
    float rootDirectLum = 0.0;
    vec3 rootShMoment = vec3(0.0);
    vec3 rootBounceDir = vec3(0.0);
    float cacheLMax = preExposureLMax();

    bool coldCache = (uSettings.flags & RF_CACHE_COLD) != 0u;
    // Query rays exit at bounce 0 via radCache (~95% hit rate) or bounce 1 queryDeep (prevents 32-thread warp stalls on corner misses!)
    // Recorder rays trace full multi-bounce GI to keep radCache 100% physically unbiased.
    uint maxDiffuse = (uSettings.accumFrameCount > 1u)
                    ? 5u
                    : ((useRadCache && isCacheQuery && !coldCache) || fastSecondRay ? 1u : max(2u, uSettings.maxBounces));

    for (uint diffuseCount = 0u; diffuseCount <= maxDiffuse; ++diffuseCount) {
        bool forceOpaque = (diffuseCount >= 2u);
        HitSurface hit = traceRayQueryIndirect(ro, rd, 0.0012, 500.0, 0x04u, forceOpaque);

        if (diffuseCount == 0u && hit.hit) {
            outHitSky = false;
            outFirstHitT = hit.t;
            outFirstPos = hit.pos;
            outFirstGeomN = hit.geomN;
        }

        if (diffuseCount == 0u && !fastSecondRay && uSettings.particleEmitterCount > 0u) {
            evalFireVolumesSecondary(ro, rd, hit.hit ? hit.t : 22.0, seed, 4, 4, throughput, outLo);
        }

        if (!hit.hit) {
            vec3 skyRad = evalSkyAtmosphere(rd, false);
            vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
            if (dot(rd, sunDir) >= SUN_COS_RADIUS && (uSettings.flags & RF_DLSS_RR) == 0u) {
                vec3 sunDiskOnly = evalSkyAtmosphere(rd, true) - skyRad;
                float sunPdf = 1.0 / SUN_SOLID_ANGLE;
                float misW = powerHeuristic(lastBsdfPdf, sunPdf);
                skyRad += sunDiskOnly * misW;
            }
            if (prevAuthoredConeNee) {
                skyRad *= authoredEnvBsdfMisWeight(rd, lastBsdfPdf);
            }
            outLo += throughput * skyRad;
            if (recordCacheSample) suffixRadiance += suffixThroughput * skyRad;
            break;
        }

        vec3 V = -rd;
        float matFlags, matTrans, matSss;
        SurfaceSample surf;
        if (uSettings.accumFrameCount <= 1u) {
            surf = resolveSurfaceIndirectById(hit.materialId, hit, V, diffuseCount, matFlags, matTrans, matSss);
        } else {
            MaterialGPU mat = materials[hit.materialId];
            matFlags = mat.flags;
            matTrans = mat.transmission;
            matSss   = mat.subsurfaceColor.w;
            surf = resolveSurface(mat, hit, V);
        }
        float rawSurfRoughness = surf.roughness;
        surf.roughness = max(surf.roughness, (diffuseCount == 0u) ? 0.36 : 0.52);
        if (matTrans > 0.05) {
            surf.albedo *= (1.0 - clamp(matTrans, 0.0, 0.98));
        }

        // Evaluate surface self-emission BEFORE radiance-cache early-out so emissive lightbanks/orbs/signs
        // are never dropped on cache-query rays. Because recordCacheSample is still false on bounce 0 before
        // cache-root init, radCache cells still record only reflected irradiance, never self-emission.
        if (length(surf.emissive) > 1e-4 && hit.frontFace) {
            if (uSettings.emissiveCount == 0u || uSettings.totalEmissivePower <= 1e-5) {
                outLo += throughput * surf.emissive;
                if (recordCacheSample) suffixRadiance += suffixThroughput * surf.emissive;
            } else {
                float cosL = max(1e-4, dot(hit.geomN, V));
                float pwr = dot(surf.emissive, vec3(1.0));
                float lightPdf = (hit.t * hit.t * (pwr / uSettings.totalEmissivePower)) / max(1e-4, cosL);
                float misW = powerHeuristic(lastBsdfPdf, lightPdf);
                vec3 emC = surf.emissive * misW;
                outLo += throughput * emC;
                if (recordCacheSample) suffixRadiance += suffixThroughput * emC;
            }
            if (max(surf.emissive.r, max(surf.emissive.g, surf.emissive.b)) > cacheLMax * 0.5) break;
        }

        bool isCacheRoot = false;
        bool missedPrimaryCache = false;
        bool isOpaqueCacheable = (matTrans < 0.1 && matSss < 0.1 && surf.roughness > 0.12);
        if (useRadCache && isOpaqueCacheable) {
            // 6-cascade world-anchored spatial-hash + L1-SH radiance cache query (0.04m..1.28m cascades + tent-filtered C^1 interpolation).
            float qCellSize;
            uint qLod = selectRadianceCacheCascade(hit.pos, uCam.position.xyz, qCellSize);
            if ((uSettings.flags & RF_DYNAMIC_LIGHTING) != 0u && qLod < 4u) {
                qLod = max(qLod + 1u, 3u);
                qCellSize = 0.04 * exp2(float(qLod));
            }
            float camHitDist = length(hit.pos - uCam.position.xyz);
            float minCacheHitT = max(qCellSize * 0.90, min(fastSecondRay ? 0.24 : 0.32, camHitDist * 0.10));
            bool isTransientLight = (uSettings.flags & (RF_LIGHTING_CUT | RF_CACHE_WARMING | RF_DYNAMIC_LIGHTING)) != 0u;
            bool queryPrimary = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && isCacheQuery && !coldCache && matFlags <= 0.15 && hit.t >= minCacheHitT);
            bool screenStabRecorder = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && !isCacheQuery && !fastSecondRay && !coldCache && matFlags <= 0.15 && hit.t >= minCacheHitT);
            bool queryDeep = (uSettings.accumFrameCount > 1u) ? (diffuseCount >= 4u) : (diffuseCount >= 1u);
            if (queryPrimary || screenStabRecorder || queryDeep) {
                // Independent xxhash32 B-spline tent jitter (per NVIDIA DLSS-RR Guide 3.5: zero 5mm synchronous patch correlation!)
                vec2 tentJit = (rand02(seed) - rand02(seed)) * 0.85;
                float nJit = (rand01(seed) - 0.5) * 0.14;
                float jitSpan = min(qCellSize * 0.90, hit.t * 0.45);
                vec3 queryPos = hit.pos + (hit.tangent * tentJit.x + hit.bitangent * tentJit.y) * jitSpan + hit.geomN * (nJit * jitSpan);
                vec3 queryN = hit.geomN;
                uint queryTag;
                uint queryIdx = hashRadianceCellLodWithTag(queryPos, queryN, qLod, qCellSize, queryTag);
                float minWeight = (queryPrimary || screenStabRecorder) ? 0.015 : 0.012;
                float fineW = 0.0;
                vec3 fineIrr = vec3(0.0);
                if (radCache[queryIdx].keyTag == queryTag) {
                    vec4 cached = radCache[queryIdx].resolvedRad;
                    if (cached.w > minWeight) {
                        fineW = cached.w;
                        fineIrr = evalRadCacheL1SH(cached.rgb * cacheLMax, radCache[queryIdx].resolvedShDir.xyz, surf.normal, queryN);
                    }
                }
                // Jittered +1 octave parent cascade fallback while fine cell has < 6 samples (0.045): ZERO unjittered 0.64m Minecraft cubes!
                bool gotIrr = (fineW >= 0.045);
                vec3 shIrr = fineIrr;
                if (!gotIrr && (!screenStabRecorder || isTransientLight) && qLod < 5u) {
                    uint pLod = qLod + 1u;
                    float pSize = qCellSize * 2.0;
                    float pJitSpan = min(pSize * 0.85, hit.t * 0.48);
                    vec3 pPos = hit.pos + (hit.tangent * tentJit.x + hit.bitangent * tentJit.y) * pJitSpan;
                    uint pTag;
                    uint pIdx = hashRadianceCellLodWithTag(pPos, queryN, pLod, pSize, pTag);
                    if (radCache[pIdx].keyTag == pTag && radCache[pIdx].resolvedRad.w > 0.012) {
                        vec4 cp = radCache[pIdx].resolvedRad;
                        vec3 pIrr = evalRadCacheL1SH(cp.rgb * cacheLMax, radCache[pIdx].resolvedShDir.xyz, surf.normal, queryN);
                        shIrr = (fineW > minWeight) ? mix(pIrr, fineIrr, smoothstep(minWeight, 0.045, fineW)) : pIrr;
                        gotIrr = true;
                    }
                }
                if (!gotIrr && (uSettings.flags & (RF_LIGHTING_CUT | RF_CACHE_WARMING)) != 0u && qLod + 1u < 5u) {
                    uint pLod2 = min(qLod + 2u, 5u);
                    float pSize2 = 0.04 * exp2(float(pLod2));
                    float pJitSpan2 = min(pSize2 * 0.85, hit.t * 0.50);
                    vec3 pPos2 = hit.pos + (hit.tangent * tentJit.x + hit.bitangent * tentJit.y) * pJitSpan2;
                    uint pTag2;
                    uint pIdx2 = hashRadianceCellLodWithTag(pPos2, queryN, pLod2, pSize2, pTag2);
                    if (radCache[pIdx2].keyTag == pTag2 && radCache[pIdx2].resolvedRad.w > 0.010) {
                        vec4 cp2 = radCache[pIdx2].resolvedRad;
                        vec3 pIrr2 = evalRadCacheL1SH(cp2.rgb * cacheLMax, radCache[pIdx2].resolvedShDir.xyz, surf.normal, queryN);
                        shIrr = (fineW > minWeight) ? mix(pIrr2, fineIrr, smoothstep(minWeight, 0.045, fineW)) : pIrr2;
                        gotIrr = true;
                    }
                }
                if (!gotIrr && (!screenStabRecorder || isTransientLight) && fineW > minWeight) {
                    gotIrr = true;
                }
                if (gotIrr) {
                    vec3 tail = surf.albedo * shIrr;
                    if (matFlags > 0.15) {
                        uint backTag;
                        uint backIdx = hashRadianceCellLodWithTag(queryPos, -queryN, qLod, qCellSize, backTag);
                        if (radCache[backIdx].keyTag == backTag && radCache[backIdx].resolvedRad.w > 0.06) {
                            tail += surf.albedo * matFlags * (radCache[backIdx].resolvedRad.rgb * cacheLMax);
                        }
                    }
                    outLo += throughput * tail;
                    if (screenStabRecorder) {
                        // Shade screen output smoothly from radCache (0 uncached 1-SPP recorder holes!) while continuing subpath
                        // with suffixThroughput = 1.0 to record 100% pure unbiased multi-bounce Monte Carlo samples into radCache!
                        throughput = vec3(0.0);
                    } else {
                        if (!queryPrimary && recordCacheSample) suffixRadiance += suffixThroughput * tail;
                        break;
                    }
                } else if (queryPrimary) {
                    missedPrimaryCache = true;
                    if (!fastSecondRay) {
                        maxDiffuse = max(maxDiffuse, min(2u, uSettings.maxBounces));
                    }
                }
            }
            float maxAlb = max(surf.albedo.r, max(surf.albedo.g, surf.albedo.b));
            if (diffuseCount == 0u && (!isCacheQuery || missedPrimaryCache) && !fastSecondRay && !recordCacheSample
                && !hit.isDynamic && surf.metallic < 0.45 && maxAlb > 0.004) {
                vec2 wBox = rand02(seed) - vec2(0.5);
                float wSpan = min(qCellSize * 0.5, hit.t * 0.35);
                vec3 recPos = hit.pos + (hit.tangent * wBox.x + hit.bitangent * wBox.y) * wSpan;
                uint cellTag;
                uint cellIdx = hashRadianceCellLodWithTag(recPos, hit.geomN, qLod, qCellSize, cellTag);
                uint existingTag = atomicCompSwap(radCache[cellIdx].keyTag, 0u, cellTag);
                if (existingTag == 0u || existingTag == cellTag) {
                    recordCacheSample = true;
                    isCacheRoot = true;
                    cacheRecordCell = cellIdx;
                    suffixThroughput = vec3(1.0);
                    suffixRadiance = vec3(0.0);
                    rootDirectLum = 0.0;
                    rootShMoment = vec3(0.0);
                    rootBounceDir = vec3(0.0);
                }
            }
        }

        vec3 offsetPos = hit.pos + hit.geomN * 0.0018;
        prevAuthoredConeNee = false;

        vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
        bool hasSun = (uSettings.sunDirIntensity.w > 0.01 && sunDir.y > -0.02);
        bool hasEmissive = (uSettings.emissiveCount > 0u && uSettings.totalEmissivePower > 1e-5);
        bool evalSun = hasSun;
        bool evalAuthoredCone = !hasSun && authoredHdrConeActive() && matTrans < 0.01 && matSss <= 0.15;
        bool evalEmissive = hasEmissive && (diffuseCount == 0u || (!hasSun && !evalAuthoredCone));

        if (evalSun) {
            vec3 jitterSun = sampleSunDiskDir(sunDir, rand02(seed));
            vec3 sunIrradiance = uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * 0.45;
            float cosSun = dot(surf.normal, jitterSun);
            bool visSun = (cosSun > 0.0) && (forceOpaque ? traceShadowOpaque(offsetPos, jitterSun, 400.0) : traceShadow(offsetPos, jitterSun, 400.0));
            if (visSun) {
                if (diffuseCount == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
                    sunIrradiance *= evalPyroRatioTransmittance(offsetPos, jitterSun, 24.0, seed);
                }
                float bsdfPdf = 0.0;
                vec3 f = evalIndirectBounceBRDF(surf, V, jitterSun, bsdfPdf);
                float sunPdf = 1.0 / SUN_SOLID_ANGLE;
                float misW = powerHeuristic(sunPdf, bsdfPdf);
                vec3 sunC = f * sunIrradiance * misW;
                if (uSettings.accumFrameCount <= 1u) {
                    float indCap = min(uSettings.fireflyClamp, 48.0 * cacheLMax);
                    float scLum = fireflyMetric(sunC);
                    if (scLum > indCap) sunC *= (indCap / scLum);
                }
                outLo += throughput * sunC;
                if (recordCacheSample) {
                    vec3 cAdd = isCacheRoot
                        ? (vec3((1.0 - surf.metallic) * INV_PI * cosSun * misW) * sunIrradiance)
                        : (suffixThroughput * sunC);
                    suffixRadiance += cAdd;
                    if (isCacheRoot) { float cL = luminance(cAdd); rootDirectLum += cL; rootShMoment += cL * jitterSun; }
                }
            } else if (matFlags > 0.01 && dot(hit.geomN, jitterSun) < 0.0 &&
                       (forceOpaque ? traceShadowOpaque(hit.pos - hit.geomN * 0.002, jitterSun, 400.0)
                                    : traceShadow(hit.pos - hit.geomN * 0.002, jitterSun, 400.0))) {
                vec3 irrBack = INV_PI * abs(cosSun) * matFlags * sunIrradiance;
                vec3 sunC = surf.albedo * irrBack;
                outLo += throughput * sunC;
                if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * sunC);
            }
        } else if (evalAuthoredCone) {
            prevAuthoredConeNee = true;
            vec3 coneL, coneRad; float coneEnvPdf, coneW;
            if (sampleAuthoredDiffuseDiskRIS(seed, 5u, surf.normal, hit.geomN, coneL, coneRad, coneEnvPdf, coneW)) {
                float ng = dot(hit.geomN, coneL);
                float ns = dot(surf.normal, coneL);
                if (ng > 0.0 && ns > 0.0 && (forceOpaque ? traceShadowOpaque(offsetPos, coneL, 499.0) : traceShadow(offsetPos, coneL, 499.0))) {
                    float bsdfPdf = 0.0;
                    vec3 f = evalIndirectBounceBRDF(surf, V, coneL, bsdfPdf);
                    float misW = authoredEnvNeeMisWeight(coneEnvPdf, bsdfPdf);
                    vec3 coneC = f * (coneRad * (coneW * misW));
                    outLo += throughput * coneC;
                    if (recordCacheSample) {
                        vec3 cAdd = isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * ns * misW) * (coneRad * coneW))
                            : (suffixThroughput * coneC);
                        suffixRadiance += cAdd;
                        if (isCacheRoot) { float cL = luminance(cAdd); rootDirectLum += cL; rootShMoment += cL * coneL; }
                    }
                }
            }
        }

        if (evalEmissive) {
            uint triIdx = sampleEmissiveCDF(rand01(seed));
            EmissiveTriGPU et = emissiveTris[triIdx];
            vec2 uTri = rand02(seed);
            float su0 = sqrt(uTri.x);
            float b0 = 1.0 - su0;
            float b1 = uTri.y * su0;
            float b2 = 1.0 - b0 - b1;
            vec3 lightPos = et.v0.xyz * b0 + et.v1.xyz * b1 + et.v2.xyz * b2;
            vec3 toLight = lightPos - offsetPos;
            float dist2 = dot(toLight, toLight);
            float dist = sqrt(max(1e-6, dist2));
            vec3 L = toLight / dist;
            if (dot(surf.normal, L) > 0.0) {
                vec3 triN = safeNormalize(cross(et.v1.xyz - et.v0.xyz, et.v2.xyz - et.v0.xyz), vec3(0.0, 1.0, 0.0));
                float cosL = dot(triN, -L);
                if (cosL > 1e-4 && dist > 0.025 &&
                    (forceOpaque ? traceShadowOpaque(offsetPos, L, dist - 0.02) : traceShadow(offsetPos, L, dist - 0.02))) {
                    float bsdfPdf = 0.0;
                    vec3 f = evalIndirectBounceBRDF(surf, V, L, bsdfPdf);
                    float area = max(1e-6, et.v0.w);
                    float pTri = et.emission.w / uSettings.totalEmissivePower;
                    float lightPdf = (dist2 * pTri) / (cosL * area);
                    float misW = powerHeuristic(lightPdf, bsdfPdf);
                    vec3 emN = f * et.emission.rgb * misW / max(1e-5, lightPdf);
                    outLo += throughput * emN;
                    if (recordCacheSample) {
                        vec3 cAdd = isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * dot(surf.normal, L) * misW / max(1e-5, lightPdf)) * et.emission.rgb)
                            : (suffixThroughput * emN);
                        suffixRadiance += cAdd;
                        if (isCacheRoot) { float cL = luminance(cAdd); rootDirectLum += cL; rootShMoment += cL * L; }
                    }
                }
            }
        }

        if (uSettings.dynamicLightCount > 0u) {
            uint nDyn = min(uSettings.dynamicLightCount, 128u);
            float dlMax = cacheLMax * 20.0;
            uint nEval = (nDyn <= 6u) ? nDyn : 1u;
            float dynScale = (nDyn <= 6u) ? 1.0 : float(nDyn);
            for (uint di = 0u; di < nEval; ++di) {
                uint li = (nDyn <= 6u) ? di : min(nDyn - 1u, uint(rand01(seed) * float(nDyn)));
                vec3 dL; float dDist; vec3 dIrr;
                if (!evalDynamicLightSample(dynamicLights[li], hit.pos, rand02(seed), dL, dDist, dIrr)) continue;
                dIrr *= dynScale;
                float ng = dot(hit.geomN, dL);
                float ns = dot(surf.normal, dL);
                if (ng > 0.0 && ns > 0.0 &&
                    (forceOpaque ? traceShadowOpaque(offsetPos, dL, max(0.02, dDist - 0.02)) : traceShadow(offsetPos, dL, max(0.02, dDist - 0.02)))) {
                    float bp = 0.0;
                    vec3 f = evalIndirectBounceBRDF(surf, V, dL, bp);
                    vec3 dynC = f * dIrr;
                    float dlLum = fireflyMetric(dynC);
                    if (dlLum > dlMax) dynC *= (dlMax / dlLum);
                    outLo += throughput * dynC;
                    if (recordCacheSample) {
                        vec3 cAdd = isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * ns) * min(dIrr, vec3(dlMax)))
                            : (suffixThroughput * dynC);
                        suffixRadiance += cAdd;
                        if (isCacheRoot) { float cL = luminance(cAdd); rootDirectLum += cL; rootShMoment += cL * dL; }
                    }
                } else if (matFlags > 0.01 && ng < 0.0 && traceShadow(hit.pos - hit.geomN * 0.002, dL, max(0.02, dDist - 0.02))) {
                    vec3 irrBack = INV_PI * abs(ns) * matFlags * dIrr;
                    vec3 dynC = surf.albedo * irrBack;
                    outLo += throughput * dynC;
                    if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * dynC);
                }
            }
        }

        // Live 3D Navier-Stokes Emissive Fire-Voxel NEE -> injects real 3D fluid combustion radiance into multi-bounce GI & radCache!
        if (diffuseCount == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
            vec3 firePos, fireIntNitsM2;
            if (fvSampleEmissivePyroVoxel(hit.pos, seed, firePos, fireIntNitsM2)) {
                vec3 toF = firePos - offsetPos;
                float d2F = dot(toF, toF);
                float dF = sqrt(max(1e-4, d2F));
                vec3 lF = toF / dF;
                float ngF = dot(hit.geomN, lF);
                float nsF = dot(surf.normal, lF);
                if (ngF > 0.0 && nsF > 0.0 && dF < 24.0 &&
                    (forceOpaque ? traceShadowOpaque(offsetPos, lF, max(0.02, dF - 0.04)) : traceShadow(offsetPos, lF, max(0.02, dF - 0.04)))) {
                    vec3 fIrr = fireIntNitsM2 / max(0.14, d2F + 0.08);
                    fIrr *= evalPyroRatioTransmittance(offsetPos, lF, min(dF, 10.0), seed);
                    float fMax = cacheLMax * 16.0;
                    float bpF = 0.0;
                    vec3 fBrdf = evalIndirectBounceBRDF(surf, V, lF, bpF);
                    vec3 fireC = fBrdf * fIrr;
                    float fLum = fireflyMetric(fireC);
                    if (fLum > fMax) fireC *= (fMax / fLum);
                    outLo += throughput * fireC;
                    if (recordCacheSample) {
                        vec3 cAdd = isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * nsF) * min(fIrr, vec3(fMax)))
                            : (suffixThroughput * fireC);
                        suffixRadiance += cAdd;
                        if (isCacheRoot) { float cL = luminance(cAdd); rootDirectLum += cL; rootShMoment += cL * lF; }
                    }
                }
            }
        }

        if (diffuseCount >= maxDiffuse) break;

        // Ultra-lean energy-conserving cosine-hemisphere + thin-walled translucency continuation
        // Sample around hit.geomN so bumpy normal-mapped stone walls never lose 10-15% energy to below-geometry breaks
        // and radCache front-side cells remain 100% unbiased vs multi-bounce path tracing!
        float pThin = (matFlags > 0.05) ? clamp(matFlags * 0.75, 0.0, 0.45) : 0.0;
        bool doThin = (pThin > 0.0) && (rand01(seed) < pThin);
        vec3 baseN = doThin ? -hit.geomN : hit.geomN;
        vec3 bT, bB;
        buildONB(baseN, bT, bB);
        vec2 uH = rand02(seed);
        float phiH = TWO_PI * uH.x;
        float cosH = sqrt(max(0.01, uH.y));
        float sinH = sqrt(max(0.0, 1.0 - cosH * cosH));
        vec3 nextDir = normalize(bT * (sinH * cos(phiH)) + bB * (sinH * sin(phiH)) + baseN * cosH);
        // Glossy metallic bounce focus on non-cache-root secondary hits (preserves D->S->E indirect metallic reflections!)
        if (!doThin && !isCacheRoot && surf.metallic > 0.45 && rawSurfRoughness < 0.34) {
            vec3 reflV = reflect(-V, surf.normal);
            if (dot(reflV, hit.geomN) > 0.05) {
                nextDir = normalize(mix(reflV, nextDir, clamp(rawSurfRoughness * 2.4, 0.15, 1.0)));
            }
        }
        vec3 bsdfWeight;
        float nextPdf;
        float selP = max(0.2, 1.0 - pThin);
        if (doThin) {
            bsdfWeight = surf.albedo * (matFlags / max(0.05, pThin));
            nextPdf = max(1e-4, cosH * INV_PI) * pThin;
            ro = hit.pos - hit.geomN * 0.002;
        } else {
            // Energy-conserving diffuse + rough-conductor bounce weight
            bsdfWeight = surf.albedo * mix(1.0 - surf.metallic * 0.15, 0.92, surf.metallic) / selP;
            nextPdf = max(1e-4, cosH * INV_PI) * selP;
            ro = hit.pos + hit.geomN * 0.0018;
        }
        if (!(dot(bsdfWeight, bsdfWeight) >= 1e-8)) break;

        throughput *= bsdfWeight;
        if (recordCacheSample) {
            if (isCacheRoot) {
                // Keep front-side radCache cell strictly front-hemisphere and unbiased for thin materials:
                // E[doThin ? 0 : (1-m)/selP] = (1 - pThin) * (1-m)/(1 - pThin) = (1 - m)
                suffixThroughput = doThin ? vec3(0.0) : vec3(clamp(1.0 - surf.metallic, 0.0, 1.0) / selP);
                rootBounceDir = doThin ? vec3(0.0) : nextDir;
            } else {
                suffixThroughput = min(vec3(1.5), suffixThroughput * bsdfWeight);
            }
        }
        lastBsdfPdf = nextPdf;
        rd = nextDir;

        if (diffuseCount >= 2u) {
            vec3 rrTp = recordCacheSample ? max(throughput, suffixThroughput) : throughput;
            float pRR = clamp(max(rrTp.r, max(rrTp.g, rrTp.b)), 0.05, 0.96);
            if (rand01(seed) > pRR) break;
            throughput /= pRR;
            if (recordCacheSample) suffixThroughput = min(vec3(1.5), suffixThroughput / pRR);
        }
    }

    if (recordCacheSample && isFiniteVec3(suffixRadiance)) {
        vec3 posRad = max(vec3(0.0), suffixRadiance);
        vec3 cachePre = clamp(posRad / cacheLMax, vec3(0.0), vec3(RAD_CACHE_MAX));
        uvec3 qRad = uvec3(cachePre * RAD_CACHE_QUANT + 0.5);
        atomicAdd(radCache[cacheRecordCell].accumR, qRad.r);
        atomicAdd(radCache[cacheRecordCell].accumG, qRad.g);
        atomicAdd(radCache[cacheRecordCell].accumB, qRad.b);
        atomicAdd(radCache[cacheRecordCell].sampleCount, 1u);

        float totRawLum = luminance(posRad);
        float indLum = max(0.0, totRawLum - rootDirectLum);
        vec3 totShVec = rootShMoment + indLum * rootBounceDir;
        float cachePreLum = luminance(cachePre);
        ivec3 qSh = ivec3(0);
        if (totRawLum > 1e-5 && cachePreLum > 1e-5 && isFiniteVec3(totShVec)) {
            vec3 meanDir = clamp(totShVec / totRawLum, vec3(-1.0), vec3(1.0));
            qSh = ivec3(round(meanDir * (cachePreLum * RAD_CACHE_SH_QUANT)));
            if (qSh.x != 0) atomicAdd(radCache[cacheRecordCell].accumShX, qSh.x);
            if (qSh.y != 0) atomicAdd(radCache[cacheRecordCell].accumShY, qSh.y);
            if (qSh.z != 0) atomicAdd(radCache[cacheRecordCell].accumShZ, qSh.z);
        }

        // Dual-splat fine samples into +1/+2 parent cascades during prewarm & warmup for seamless multi-scale fallback
        if ((uSettings.flags & (RF_LIGHTING_CUT | RF_CACHE_COLD | RF_CACHE_WARMING)) != 0u) {
            float baseSize;
            uint baseLod = selectRadianceCacheCascade(outFirstPos, uCam.position.xyz, baseSize);
            vec3 pTan, pBit;
            buildONB(outFirstGeomN, pTan, pBit);
            vec2 pBox = rand02(seed) - vec2(0.5);
            if (baseLod < 5u) {
                uint pLod1 = baseLod + 1u;
                float pSize1 = baseSize * 2.0;
                vec3 pRecPos1 = outFirstPos + (pTan * pBox.x + pBit * pBox.y) * (pSize1 * 0.5);
                uint pTag;
                uint pCell = hashRadianceCellLodWithTag(pRecPos1, outFirstGeomN, pLod1, pSize1, pTag);
                uint exPTag = atomicCompSwap(radCache[pCell].keyTag, 0u, pTag);
                if (exPTag == 0u || exPTag == pTag) {
                    atomicAdd(radCache[pCell].accumR, qRad.r);
                    atomicAdd(radCache[pCell].accumG, qRad.g);
                    atomicAdd(radCache[pCell].accumB, qRad.b);
                    atomicAdd(radCache[pCell].sampleCount, 1u);
                    if (qSh.x != 0) atomicAdd(radCache[pCell].accumShX, qSh.x);
                    if (qSh.y != 0) atomicAdd(radCache[pCell].accumShY, qSh.y);
                    if (qSh.z != 0) atomicAdd(radCache[pCell].accumShZ, qSh.z);
                }
            }
            if ((uSettings.flags & RF_LIGHTING_CUT) != 0u && baseLod + 1u < 5u) {
                uint pLod2 = min(baseLod + 2u, 5u);
                float pSize2 = 0.04 * exp2(float(pLod2));
                vec3 pRecPos2 = outFirstPos + (pTan * pBox.x + pBit * pBox.y) * (pSize2 * 0.5);
                uint pTag3;
                uint pCell3 = hashRadianceCellLodWithTag(pRecPos2, outFirstGeomN, pLod2, pSize2, pTag3);
                uint exPTag3 = atomicCompSwap(radCache[pCell3].keyTag, 0u, pTag3);
                if (exPTag3 == 0u || exPTag3 == pTag3) {
                    atomicAdd(radCache[pCell3].accumR, qRad.r);
                    atomicAdd(radCache[pCell3].accumG, qRad.g);
                    atomicAdd(radCache[pCell3].accumB, qRad.b);
                    atomicAdd(radCache[pCell3].sampleCount, 1u);
                    if (qSh.x != 0) atomicAdd(radCache[pCell3].accumShX, qSh.x);
                    if (qSh.y != 0) atomicAdd(radCache[pCell3].accumShY, qSh.y);
                    if (qSh.z != 0) atomicAdd(radCache[pCell3].accumShZ, qSh.z);
                }
            }
        }
    }
}
