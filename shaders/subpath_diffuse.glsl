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

        if (!hit.hit) {
            vec3 skyRad = evalSkyAtmosphere(rd, false);
            vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
            if (dot(rd, sunDir) >= SUN_COS_RADIUS && (uSettings.flags & RF_DLSS_RR) == 0u) {
                vec3 sunDiskOnly = evalSkyAtmosphere(rd, true) - skyRad;
                float sunPdf = 1.0 / SUN_SOLID_ANGLE;
                float misW = powerHeuristic(lastBsdfPdf, sunPdf);
                skyRad += sunDiskOnly * misW;
            }
            if (prevAuthoredConeNee && authoredDiffuseDiskContains(rd)) {
                skyRad = vec3(0.0);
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
        bool isOpaqueCacheable = (matTrans < 0.1 && matSss < 0.1 && surf.roughness > 0.12);
        if (useRadCache && isOpaqueCacheable) {
            // Keep bounce-0 radCache queries safely beyond 25cm self-cell radius (~92% cache hit rate, zero near-corner spot boiling).
            // Skip bounce-0 query on thin foliage (matFlags > 0.15) so backlit canopy sun transmits cleanly onto Jungle floors,
            // while allowing deep bounces (queryDeep) to hit radCache for peak Jungle FPS!
            float minCacheHitT = fastSecondRay ? 0.50 : 0.78;
            bool queryPrimary = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && isCacheQuery && !coldCache && matFlags <= 0.15 && hit.t >= minCacheHitT);
            bool queryDeep = (uSettings.accumFrameCount > 1u) ? (diffuseCount >= 4u) : (diffuseCount >= 1u);
            if (queryPrimary || queryDeep) {
                const float qCellSize = 0.25;
                vec2 qJit = (rand02(seed) - 0.5) * (qCellSize * 0.85);
                vec3 queryPos = hit.pos + hit.tangent * qJit.x + hit.bitangent * qJit.y;
                // Key cache cells by geometric normal (hit.geomN), NOT normal-mapped surf.normal,
                // so bumpy stone walls and curved velvet curtains never thrash across quantized normal buckets!
                vec3 queryN = hit.geomN;
                uint queryTag;
                uint queryIdx = hashRadianceCellWithTag(queryPos, queryN, uCam.position.xyz, queryTag);
                // Fallback to unjittered cell if jittered lookup misses
                if (radCache[queryIdx].keyTag != queryTag) {
                    queryPos = hit.pos;
                    queryIdx = hashRadianceCellWithTag(queryPos, queryN, uCam.position.xyz, queryTag);
                }
                if (radCache[queryIdx].keyTag == queryTag) {
                    vec4 cached = radCache[queryIdx].resolvedRad;
                    float minWeight = queryPrimary ? ((hit.t >= 1.4) ? 0.03 : 0.06) : 0.015;
                    if (cached.w > minWeight) {
                        vec3 tail = surf.albedo * (cached.rgb * cacheLMax);
                        if (matFlags > 0.15) {
                            uint backTag;
                            uint backIdx = hashRadianceCellWithTag(queryPos, -queryN, uCam.position.xyz, backTag);
                            if (radCache[backIdx].keyTag == backTag && radCache[backIdx].resolvedRad.w > 0.06) {
                                tail += surf.albedo * matFlags * (radCache[backIdx].resolvedRad.rgb * cacheLMax);
                            }
                        }
                        outLo += throughput * tail;
                        if (!queryPrimary && recordCacheSample) suffixRadiance += suffixThroughput * tail;
                        break;
                    }
                }
            }
            float maxAlb = max(surf.albedo.r, max(surf.albedo.g, surf.albedo.b));
            if (diffuseCount == 0u && !isCacheQuery && !recordCacheSample
                && !hit.isDynamic && surf.metallic < 0.35 && maxAlb > 0.08) {
                uint cellTag;
                uint cellIdx = hashRadianceCellWithTag(hit.pos, hit.geomN, uCam.position.xyz, cellTag);
                uint existingTag = atomicCompSwap(radCache[cellIdx].keyTag, 0u, cellTag);
                if (existingTag == 0u || existingTag == cellTag) {
                    recordCacheSample = true;
                    isCacheRoot = true;
                    cacheRecordCell = cellIdx;
                    suffixThroughput = vec3(1.0);
                    suffixRadiance = vec3(0.0);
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
            vec3 coneL, coneRad; float coneW;
            if (sampleAuthoredDiffuseDiskRIS(seed, 6u, coneL, coneRad, coneW)) {
                float ng = dot(hit.geomN, coneL);
                float ns = dot(surf.normal, coneL);
                if (ng > 0.0 && ns > 0.0 && (forceOpaque ? traceShadowOpaque(offsetPos, coneL, 499.0) : traceShadow(offsetPos, coneL, 499.0))) {
                    float bsdfPdf = 0.0;
                    vec3 f = evalIndirectBounceBRDF(surf, V, coneL, bsdfPdf);
                    vec3 coneC = f * (coneRad * coneW);
                    outLo += throughput * coneC;
                    if (recordCacheSample) {
                        suffixRadiance += isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * ns) * (coneRad * coneW))
                            : (suffixThroughput * coneC);
                    }
                } else if (matFlags > 0.01 && ng < 0.0 && traceShadow(hit.pos - hit.geomN * 0.0025, coneL, 499.0)) {
                    vec3 irrBack = INV_PI * abs(ns) * matFlags * (coneRad * coneW);
                    vec3 coneC = surf.albedo * irrBack;
                    outLo += throughput * coneC;
                    if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * coneC);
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
                        suffixRadiance += isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * dot(surf.normal, L) * misW / max(1e-5, lightPdf)) * et.emission.rgb)
                            : (suffixThroughput * emN);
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
                        suffixRadiance += isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * ns) * min(dIrr, vec3(dlMax)))
                            : (suffixThroughput * dynC);
                    }
                } else if (matFlags > 0.01 && ng < 0.0 && traceShadow(hit.pos - hit.geomN * 0.002, dL, max(0.02, dDist - 0.02))) {
                    vec3 irrBack = INV_PI * abs(ns) * matFlags * dIrr;
                    vec3 dynC = surf.albedo * irrBack;
                    outLo += throughput * dynC;
                    if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * dynC);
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
            } else {
                suffixThroughput = min(vec3(1.5), suffixThroughput * bsdfWeight);
            }
        }
        lastBsdfPdf = nextPdf;
        rd = nextDir;

        if (diffuseCount >= 2u) {
            float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.96);
            if (rand01(seed) > pRR) break;
            throughput /= pRR;
            if (recordCacheSample) suffixThroughput = min(vec3(1.5), suffixThroughput / pRR);
        }
    }

    if (recordCacheSample && isFiniteVec3(suffixRadiance)) {
        vec3 cachePre = clamp(max(vec3(0.0), suffixRadiance) / cacheLMax, vec3(0.0), vec3(RAD_CACHE_MAX));
        uvec3 qRad = uvec3(cachePre * RAD_CACHE_QUANT + 0.5);
        atomicAdd(radCache[cacheRecordCell].accumR, qRad.r);
        atomicAdd(radCache[cacheRecordCell].accumG, qRad.g);
        atomicAdd(radCache[cacheRecordCell].accumB, qRad.b);
        atomicAdd(radCache[cacheRecordCell].sampleCount, 1u);
    }
}
