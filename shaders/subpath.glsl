// Indirect multi-bounce subpath tracer & world-space radiance cache query/record (included by pathtrace.comp)

vec3 sampleHGDir(vec3 rd, float g, vec2 xi) {
    float cosT;
    if (abs(g) < 1e-3) {
        cosT = 1.0 - 2.0 * xi.x;
    } else {
        float sqr = (1.0 - g * g) / (1.0 - g + 2.0 * g * xi.x);
        cosT = (1.0 + g * g - sqr * sqr) / (2.0 * g);
    }
    float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    float phi = TWO_PI * xi.y;
    vec3 t, b;
    buildONB(rd, t, b);
    return normalize(t * (sinT * cos(phi)) + b * (sinT * sin(phi)) + rd * cosT);
}

// Trace secondary indirect bounce segment starting from origin+dir (used for both Realtime GI & Specular split)
void traceIndirectSubpath(vec3 startRo, vec3 startRd, bool startWasDelta, float startPdf, float dispShift, vec3 dispMask,
                          bool startInMedium, vec3 startSigma,
                          bool useRadCache, bool isCacheQuery, inout uint seed,
                          out vec3 outLo, out float outFirstHitT, out vec3 outFirstPos, out vec3 outFirstGeomN, out bool outHitSky) {
    outLo = vec3(0.0);
    outFirstHitT = 500.0;
    outFirstPos = startRo + startRd * 500.0;
    outFirstGeomN = -startRd;
    outHitSky = true;

    vec3 ro = startRo;
    vec3 rd = startRd;
    vec3 throughput = vec3(1.0);
    vec3 mediumSigma = startSigma;
    bool inMedium = startInMedium;
    bool inSSS = false;
    vec3 sssAlbedo = vec3(0.8);
    float sssSigmaT = 9.0;
    bool dispApplied = false;
    bool lastWasDelta = startWasDelta;
    bool pureSpecularChain = startWasDelta;
    bool prevAuthoredConeNee = false;
    float lastBsdfPdf = startPdf;

    bool recordCacheSample = false;
    uint cacheRecordCell = 0u;
    vec3 suffixThroughput = vec3(1.0);
    vec3 suffixRadiance = vec3(0.0);
    float cacheLMax = preExposureLMax();

    // Opaque diffuse paths keep exact maxBounces depth (0 ms cost on Sponza/Jungle),
    // while refractive glass/water/SSS/mirror chains extend up to +4 delta steps so rays cleanly exit geometry.
    uint diffuseCount = 0u;
    bool coldCache = (uSettings.frameIndex < 6u);
    uint maxDiffuse = (uSettings.accumFrameCount > 1u)
                    ? 5u
                    : ((useRadCache && isCacheQuery && !startWasDelta && !coldCache) ? 2u : max(2u, uSettings.maxBounces));
    uint hardMaxSteps = maxDiffuse + (startWasDelta ? 8u : 4u);
    for (uint step = 0u; step <= hardMaxSteps; ++step) {
        HitSurface hit = traceRayQueryIndirect(ro, rd, 0.0012, 500.0, 0x01u, diffuseCount >= 1u);

        if (step == 0u && hit.hit) {
            outHitSky = false;
            outFirstHitT = hit.t;
            outFirstPos = hit.pos;
            outFirstGeomN = hit.geomN;
        }

        if (inSSS && hit.hit) {
            float tScatter = -log(max(1e-5, 1.0 - rand01(seed))) / sssSigmaT;
            if (tScatter < hit.t) {
                ro = ro + rd * tScatter;
                rd = sampleHGDir(rd, 0.25, rand02(seed));
                throughput *= sssAlbedo;
                if (step >= 2u) {
                    float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.96);
                    if (rand01(seed) > pRR) break;
                    throughput /= pRR;
                    if (recordCacheSample) suffixThroughput = min(vec3(0.95), suffixThroughput / pRR);
                }
                continue;
            }
            inSSS = false;
            vec3 outN = hit.frontFace ? hit.geomN : -hit.geomN;
            ro = hit.pos + outN * 0.002;
            vec3 t0, b0;
            buildONB(outN, t0, b0);
            vec2 xi = rand02(seed);
            float phi = TWO_PI * xi.x;
            float cosT = sqrt(xi.y);
            float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            rd = normalize(t0 * (sinT * cos(phi)) + b0 * (sinT * sin(phi)) + outN * cosT);
            lastWasDelta = true;
            continue;
        }

        if (inMedium && hit.hit) {
            throughput *= exp(-mediumSigma * hit.t);
        }

        if (!hit.hit) {
            vec3 skyRad = evalSkyAtmosphere(rd, false);
            vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
            if (dot(rd, sunDir) >= SUN_COS_RADIUS) {
                vec3 sunDiskOnly = evalSkyAtmosphere(rd, true) - skyRad;
                if (lastWasDelta && pureSpecularChain) {
                    // In real-time DLSS-RR, soft-cap 0.53-deg solar disk hits through curved glass so a single
                    // dispersion channel grazing the sun creates a crisp sparkling highlight instead of an RGB firefly.
                    if (uSettings.accumFrameCount <= 1u && (uSettings.flags & RF_DLSS_RR) != 0u) {
                        float sunCap = min(uSettings.fireflyClamp, 5.5 * cacheLMax);
                        float sl = fireflyMetric(sunDiskOnly);
                        if (sl > sunCap) sunDiskOnly *= (sunCap / sl);
                    }
                    skyRad += sunDiskOnly;
                } else if ((uSettings.flags & RF_DLSS_RR) == 0u) {
                    float sunPdf = 1.0 / SUN_SOLID_ANGLE;
                    float misW = powerHeuristic(lastBsdfPdf, sunPdf);
                    skyRad += sunDiskOnly * misW;
                }
            }
            if (prevAuthoredConeNee && !lastWasDelta && authoredDiffuseDiskContains(rd)) {
                skyRad = vec3(0.0);
            }
            outLo += throughput * skyRad;
            if (recordCacheSample) suffixRadiance += suffixThroughput * skyRad;
            break;
        }

        MaterialGPU mat = materials[hit.materialId];
        vec3 V = -rd;
        SurfaceSample surf = (uSettings.accumFrameCount <= 1u && !startWasDelta)
            ? resolveSurfaceIndirect(mat, hit, V, diffuseCount)
            : resolveSurface(mat, hit, V);
        if (!startWasDelta || diffuseCount > 0u) {
            surf.roughness = max(surf.roughness, (diffuseCount == 0u) ? 0.36 : 0.52);
        }

        // Evaluate surface self-emission BEFORE radiance-cache early-out so emissive lightbanks/orbs/signs
        // are NEVER dropped on cache-query rays (87.5% of pixels!). Since recordCacheSample is still false
        // on bounce 0 before cache-root init, radCache cells still record only reflected irradiance, never self-emission.
        if (length(surf.emissive) > 1e-4 && hit.frontFace) {
            if ((lastWasDelta && pureSpecularChain) || uSettings.emissiveCount == 0u || uSettings.totalEmissivePower <= 1e-5) {
                outLo += throughput * surf.emissive;
                if (recordCacheSample) suffixRadiance += suffixThroughput * surf.emissive;
            } else if (lastWasDelta) {
                float cLumMax = cacheLMax * 3.5;
                vec3 emCaust = surf.emissive;
                float emL = fireflyMetric(emCaust);
                if (emL > cLumMax) emCaust *= (cLumMax / emL);
                outLo += throughput * emCaust;
                if (recordCacheSample) suffixRadiance += suffixThroughput * emCaust;
            } else {
                float cosL = max(1e-4, dot(hit.geomN, V));
                float pwr = dot(surf.emissive, vec3(1.0));
                float lightPdf = (hit.t * hit.t * (pwr / uSettings.totalEmissivePower)) / max(1e-4, cosL);
                float misW = powerHeuristic(lastBsdfPdf, lightPdf);
                vec3 emC = surf.emissive * misW;
                outLo += throughput * emC;
                if (recordCacheSample) suffixRadiance += suffixThroughput * emC;
            }
            // Bright emissive lightpanels (softboxes/bulbs/neon): reflected bounce off the emitter face is negligible;
            // early-out avoids wasting radCache + NEE shadow + secondary bounce rays on emissive surfaces.
            if (max(surf.emissive.r, max(surf.emissive.g, surf.emissive.b)) > cacheLMax * 0.5) break;
        }

        bool isCacheRoot = false;
        bool isOpaqueCacheable = (mat.transmission < 0.1 && mat.subsurfaceColor.w < 0.1 && surf.roughness > 0.12);
        if (useRadCache && isOpaqueCacheable) {
            bool queryPrimary = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && !startWasDelta && isCacheQuery && !coldCache && hit.t >= 1.5);
            bool queryDeltaFirst = false; // Never return coarse unjittered radCache voxels directly behind glass/mirror primary rays
            bool queryDeep = (uSettings.accumFrameCount > 1u) ? (diffuseCount >= 4u) : (diffuseCount >= 1u);
            if (queryPrimary || queryDeltaFirst || queryDeep) {
                const float qCellSize = 0.25;
                // Deterministic (unjittered) lookup for smooth glass/mirror paths eliminates RGB dispersion confetti
                vec3 queryPos = hit.pos;
                vec3 queryN = surf.normal;
                if (!queryDeltaFirst) {
                    vec2 qJit = (rand02(seed) - 0.5) * (qCellSize * 0.92);
                    queryPos += hit.tangent * qJit.x + hit.bitangent * qJit.y;
                    vec2 nJit = (rand02(seed) - 0.5) * 0.35;
                    queryN = normalize(surf.normal + hit.tangent * nJit.x + hit.bitangent * nJit.y);
                }
                uint queryTag;
                uint queryIdx = hashRadianceCellWithTag(queryPos, queryN, uCam.position.xyz, queryTag);
                if (radCache[queryIdx].keyTag == queryTag) {
                    vec4 cached = radCache[queryIdx].resolvedRad;
                    float minWeight = queryDeltaFirst ? 0.16 : (queryPrimary ? 0.26 : 0.20);
                    if (cached.w > minWeight) {
                        vec3 tail = surf.albedo * (cached.rgb * cacheLMax);
                        if (mat.flags > 0.15) {
                            uint backTag;
                            uint backIdx = hashRadianceCellWithTag(queryPos, -queryN, uCam.position.xyz, backTag);
                            if (radCache[backIdx].keyTag == backTag && radCache[backIdx].resolvedRad.w > 0.30) {
                                tail += surf.albedo * mat.flags * (radCache[backIdx].resolvedRad.rgb * cacheLMax);
                            }
                        }
                        outLo += throughput * tail;
                        if (!queryPrimary && !queryDeltaFirst && recordCacheSample) suffixRadiance += suffixThroughput * (tail * 0.96);
                        break;
                    }
                }
            }
            // Only static, non-metallic, non-pitch-black surfaces train the world-space diffuse irradiance cache
            float maxAlb = max(surf.albedo.r, max(surf.albedo.g, surf.albedo.b));
            if (diffuseCount == 0u && !startWasDelta && !isCacheQuery && !recordCacheSample
                && !hit.isDynamic && surf.metallic < 0.35 && maxAlb > 0.08) {
                uint cellTag;
                uint cellIdx = hashRadianceCellWithTag(hit.pos, surf.normal, uCam.position.xyz, cellTag);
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
        bool isPureDelta = (mat.transmission > 0.5 && surf.roughness < 0.06) || (surf.metallic > 0.9 && surf.roughness < 0.05);
        prevAuthoredConeNee = false;
        if (!isPureDelta) {
            vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
            bool hasSun = (uSettings.sunDirIntensity.w > 0.01 && sunDir.y > -0.02);
            bool hasEmissive = (uSettings.emissiveCount > 0u && uSettings.totalEmissivePower > 1e-5);
            // Always evaluate Sun NEE directly (eliminates 50% black/2x-bright coin-flip GI bounce noise)
            bool evalSun = hasSun;
            bool evalAuthoredCone = !hasSun && authoredHdrConeActive() && mat.transmission < 0.01 && mat.subsurfaceColor.w <= 0.15;
            bool evalEmissive = hasEmissive && (diffuseCount == 0u || (!hasSun && !evalAuthoredCone));
            float lightScale = 1.0;

            if (evalSun) {
                vec3 jitterSun = sampleSunDiskDir(sunDir, rand02(seed));
                vec3 sunIrradiance = uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * 0.45;
                float cosSun = dot(surf.normal, jitterSun);
                if (cosSun > 0.0 && dot(hit.geomN, jitterSun) > 0.0 && traceShadow(offsetPos, jitterSun, 400.0)) {
                    float bsdfPdf = 0.0;
                    vec3 f = evalOpaqueBSDF(mat, surf, V, jitterSun, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                    float sunPdf = 1.0 / SUN_SOLID_ANGLE;
                    float misW = powerHeuristic(sunPdf, bsdfPdf);
                    vec3 sunC = f * sunIrradiance * (misW * lightScale);
                    if (uSettings.accumFrameCount <= 1u && !pureSpecularChain) {
                        float indCap = min(uSettings.fireflyClamp, 8.0 * cacheLMax);
                        float scLum = fireflyMetric(sunC);
                        if (scLum > indCap) sunC *= (indCap / scLum);
                    }
                    outLo += throughput * sunC;
                    if (recordCacheSample) {
                        vec3 cAdd = isCacheRoot
                            ? (vec3((1.0 - surf.metallic) * INV_PI * cosSun * misW * lightScale) * sunIrradiance)
                            : (suffixThroughput * sunC);
                        suffixRadiance += cAdd;
                    }
                } else if (mat.flags > 0.01 && dot(hit.geomN, jitterSun) < 0.0 && traceShadow(hit.pos - hit.geomN * 0.002, jitterSun, 400.0)) {
                    vec3 irrBack = INV_PI * abs(cosSun) * mat.flags * sunIrradiance * lightScale;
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
                    if (ng > 0.0 && ns > 0.0 && traceShadow(offsetPos, coneL, 499.0)) {
                        float bsdfPdf = 0.0;
                        vec3 f = evalOpaqueBSDF(mat, surf, V, coneL, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                        vec3 coneC = f * (coneRad * coneW);
                        outLo += throughput * coneC;
                        if (recordCacheSample) {
                            suffixRadiance += isCacheRoot
                                ? (vec3((1.0 - surf.metallic) * INV_PI * ns) * (coneRad * coneW))
                                : (suffixThroughput * coneC);
                        }
                    } else if (mat.flags > 0.01 && ng < 0.0 && traceShadow(hit.pos - hit.geomN * 0.0025, coneL, 499.0)) {
                        vec3 irrBack = INV_PI * abs(ns) * mat.flags * (coneRad * coneW);
                        vec3 coneC = surf.albedo * irrBack;
                        outLo += throughput * coneC;
                        if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * coneC);
                    }
                }
            }

            if (evalEmissive) {
                uint nEm = (startWasDelta && diffuseCount == 0u) ? (hasSun ? 2u : 4u) : 1u;
                float emWeight = lightScale / float(nEm);
                for (uint ei = 0u; ei < nEm; ++ei) {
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
                        if (cosL > 1e-4 && dist > 0.025 && traceShadow(offsetPos, L, dist - 0.02)) {
                            float bsdfPdf = 0.0;
                            vec3 f = evalOpaqueBSDF(mat, surf, V, L, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                            float area = max(1e-6, et.v0.w);
                            float pTri = et.emission.w / uSettings.totalEmissivePower;
                            float lightPdf = (dist2 * pTri) / (cosL * area);
                            float misW = powerHeuristic(lightPdf, bsdfPdf);
                            vec3 emN = f * et.emission.rgb * (misW * emWeight) / max(1e-5, lightPdf);
                            outLo += throughput * emN;
                            if (recordCacheSample) {
                                suffixRadiance += isCacheRoot
                                    ? (vec3((1.0 - surf.metallic) * INV_PI * dot(surf.normal, L) * misW * emWeight / max(1e-5, lightPdf)) * et.emission.rgb)
                                    : (suffixThroughput * emN);
                            }
                        }
                    }
                }
            }
            // Dynamic Analytic Point & Spot Lights NEE at secondary hits (evaluate all when <=6 lights: zero 1/N roulette boiling!)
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
                    if (ng > 0.0 && ns > 0.0 && traceShadow(offsetPos, dL, max(0.02, dDist - 0.02))) {
                        float bsdfPdf = 0.0;
                        vec3 f = evalOpaqueBSDF(mat, surf, V, dL, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                        vec3 dynC = f * dIrr;
                        float dlLum = fireflyMetric(dynC);
                        if (dlLum > dlMax) dynC *= (dlMax / dlLum);
                        outLo += throughput * dynC;
                        if (recordCacheSample) {
                            suffixRadiance += isCacheRoot
                                ? (vec3((1.0 - surf.metallic) * INV_PI * ns) * min(dIrr, vec3(dlMax)))
                                : (suffixThroughput * dynC);
                        }
                    } else if (mat.flags > 0.01 && ng < 0.0 && traceShadow(hit.pos - hit.geomN * 0.002, dL, max(0.02, dDist - 0.02))) {
                        vec3 irrBack = INV_PI * abs(ns) * mat.flags * dIrr;
                        vec3 dynC = surf.albedo * irrBack;
                        outLo += throughput * dynC;
                        if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * dynC);
                    }
                }
            }
        }

        if (!isPureDelta && diffuseCount >= maxDiffuse) break;

        // Variance reduction for mirror/water/glass reflections & refractions when a surface isn't in RadCache:
        // average 2 stratified 1-bounce indirect rays via RadCache/NEE instead of a single noisy un-denoised cosine ray.
        if (startWasDelta && !isPureDelta && diffuseCount == 0u && uSettings.accumFrameCount <= 1u) {
            vec3 dT, dB;
            buildONB(hit.geomN, dT, dB);
            vec3 indirectSum = vec3(0.0);
            const uint N_GI = 2u;
            vec3 sunDir2 = normalize(uSettings.sunDirIntensity.xyz);
            bool hasSun2 = (uSettings.sunDirIntensity.w > 0.01 && sunDir2.y > -0.02);
            bool hasEm2 = (uSettings.emissiveCount > 0u && uSettings.totalEmissivePower > 1e-5);
            vec3 gRo = hit.pos + hit.geomN * 0.0018;
            for (uint gi = 0u; gi < N_GI; ++gi) {
                vec2 u2 = vec2((float(gi) + rand01(seed)) * 0.5, rand01(seed));
                float gPhi = TWO_PI * u2.x;
                float gCos = sqrt(max(0.01, u2.y));
                float gSin = sqrt(max(0.0, 1.0 - gCos * gCos));
                vec3 gDir = normalize(dT * (gSin * cos(gPhi)) + dB * (gSin * sin(gPhi)) + hit.geomN * gCos);
                float gPdf = max(0.04, gCos * INV_PI);
                vec3 dVal, sVal; float pDum;
                evalOpaqueBSDFSplit(mat, surf, V, gDir, surf.normal, hit.tangent, hit.bitangent, dVal, sVal, pDum);
                vec3 fWeight = (dVal + sVal) / gPdf;
                if (!(dot(fWeight, fWeight) >= 1e-8)) continue;

                HitSurface h2 = traceRayQueryNoBlend(gRo, gDir, 0.0012, 500.0, 0x01u);
                vec3 atten = inMedium ? exp(-mediumSigma * (h2.hit ? h2.t : 0.2)) : vec3(1.0);
                vec3 rayD2 = gDir;
                if (h2.hit) {
                    MaterialGPU mW = materials[h2.materialId];
                    if (mW.transmission > 0.5 && mW.roughness < 0.06) {
                        float etaW = h2.frontFace ? (1.0 / mW.ior) : mW.ior;
                        vec3 rNext = refract(rayD2, h2.normal, etaW);
                        bool didRefr2 = (dot(rNext, rNext) >= 0.001);
                        rayD2 = didRefr2 ? normalize(rNext) : reflect(rayD2, h2.normal);
                        vec3 offW = h2.pos + ((didRefr2 ? -h2.geomN : h2.geomN) * 0.002);
                        h2 = traceRayQueryNoBlend(offW, rayD2, 0.0012, 500.0, 0x01u);
                    }
                }
                if (!h2.hit) {
                    vec3 sRad = evalSkyAtmosphere(rayD2, false);
                    if (prevAuthoredConeNee && authoredDiffuseDiskContains(rayD2)) sRad = vec3(0.0);
                    indirectSum += fWeight * atten * sRad;
                } else {
                    MaterialGPU m2 = materials[h2.materialId];
                    SurfaceSample sf2 = resolveSurface(m2, h2, -rayD2);
                    vec3 bLo = vec3(0.0);
                    if (length(sf2.emissive) > 1e-4 && h2.frontFace) {
                        bLo += min(sf2.emissive, vec3(max(1.0, 1.2 * exp2(uSettings.exposureEV100)) * 3.0));
                    }
                    bool cachedHit = false;
                    if (useRadCache && m2.transmission < 0.1 && m2.subsurfaceColor.w < 0.1 && sf2.roughness > 0.12) {
                        uint ct2;
                        uint ci2 = hashRadianceCellWithTag(h2.pos, sf2.normal, uCam.position.xyz, ct2);
                        if (radCache[ci2].keyTag == ct2 && radCache[ci2].resolvedRad.w > 0.25) {
                            bLo += sf2.albedo * (radCache[ci2].resolvedRad.rgb * cacheLMax) * 0.92;
                            cachedHit = true;
                        }
                    }
                    if (!cachedHit && (m2.transmission < 0.5 || sf2.roughness >= 0.06)) {
                        vec3 off2 = h2.pos + h2.geomN * 0.0018;
                        if (hasSun2) {
                            vec3 jSun = sampleSunDiskDir(sunDir2, rand02(seed));
                            if (dot(sf2.normal, jSun) > 0.0 && traceShadow(off2, jSun, 400.0)) {
                                float bp2 = 0.0;
                                vec3 f2 = evalOpaqueBSDF(m2, sf2, -rayD2, jSun, sf2.normal, h2.tangent, h2.bitangent, bp2);
                                bLo += f2 * (uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * 0.45) * powerHeuristic(1.0 / SUN_SOLID_ANGLE, bp2);
                            }
                        } else if (authoredHdrConeActive() && m2.transmission < 0.01 && m2.subsurfaceColor.w <= 0.15) {
                            vec3 cL2, cRad2; float cW2;
                            if (sampleAuthoredDiffuseDiskRIS(seed, 4u, cL2, cRad2, cW2) &&
                                dot(sf2.normal, cL2) > 0.0 && dot(h2.geomN, cL2) > 0.0 && traceShadow(off2, cL2, 499.0)) {
                                float bp2 = 0.0;
                                vec3 f2 = evalOpaqueBSDF(m2, sf2, -rayD2, cL2, sf2.normal, h2.tangent, h2.bitangent, bp2);
                                bLo += f2 * (cRad2 * cW2);
                            }
                        } else if (hasEm2) {
                            uint ti2 = sampleEmissiveCDF(rand01(seed));
                            EmissiveTriGPU et2 = emissiveTris[ti2];
                            vec2 ut2 = rand02(seed);
                            float su2 = sqrt(ut2.x);
                            vec3 lp2 = et2.v0.xyz * (1.0 - su2) + et2.v1.xyz * (ut2.y * su2) + et2.v2.xyz * (su2 * (1.0 - ut2.y));
                            vec3 tl2 = lp2 - off2;
                            float d22 = dot(tl2, tl2);
                            float dd2 = sqrt(max(1e-6, d22));
                            vec3 L2 = tl2 / dd2;
                            if (dot(sf2.normal, L2) > 0.0) {
                                float cosL2 = dot(safeNormalize(cross(et2.v1.xyz - et2.v0.xyz, et2.v2.xyz - et2.v0.xyz), vec3(0.0, 1.0, 0.0)), -L2);
                                if (cosL2 > 1e-4 && dd2 > 0.025 && traceShadow(off2, L2, dd2 - 0.02)) {
                                    float bp2 = 0.0;
                                    vec3 f2 = evalOpaqueBSDF(m2, sf2, -rayD2, L2, sf2.normal, h2.tangent, h2.bitangent, bp2);
                                    float lPdf2 = (d22 * (et2.emission.w / uSettings.totalEmissivePower)) / (cosL2 * max(1e-6, et2.v0.w));
                                    bLo += f2 * et2.emission.rgb * powerHeuristic(lPdf2, bp2) / max(1e-5, lPdf2);
                                }
                            }
                        }
                    }
                    indirectSum += fWeight * atten * bLo;
                }
            }
            outLo += throughput * (indirectSum / float(N_GI));
            break;
        }

        vec3 nextDir, bsdfWeight;
        float nextPdf;
        bool nextIsDelta, didRefract, enteredSSS;
        if (uSettings.accumFrameCount <= 1u && mat.transmission > 0.5 && surf.roughness < 0.08) {
            // Deterministic internal/secondary glass refraction (eliminates stochastic Fresnel coin-flip boiling
            // inside glass spheres and dense multi-ball crystal piles while preserving TIR + grazing Fresnel sheen!)
            float iorC = max(1.02, mat.ior + dispShift * mat.absorptionSigma.w);
            float eta = hit.frontFace ? (1.0 / iorC) : iorC;
            vec3 H = surf.normal;
            if (dot(H, V) < 0.0) H = -H;
            float cosI = clamp(dot(V, H), 0.0, 1.0);
            float F = fresnelDielectric(cosI, eta);
            vec3 refl = reflect(-V, H);
            if (dot(refl, hit.geomN) <= 0.0) refl = reflect(-V, hit.geomN);
            vec3 refr = refract(-V, H, eta);
            nextIsDelta = true;
            nextPdf = 1.0;
            enteredSSS = false;
            // Inside glass (!hit.frontFace): ONLY reflect on true Total Internal Reflection (never trap exiting rays!).
            // On external entry into a secondary glass ball (hit.frontFace): reflect only at steep grazing angles (F >= 0.78).
            bool doReflect = !(dot(refr, refr) >= 0.001) || (hit.frontFace && F >= 0.78);
            if (doReflect) {
                nextDir = safeNormalize(refl, hit.geomN);
                bsdfWeight = vec3(1.0);
                didRefract = false;
            } else {
                nextDir = safeNormalize(refr, -hit.geomN);
                bsdfWeight = surf.albedo;
                didRefract = true;
            }
        } else {
            sampleBSDF(mat, surf, V, hit.geomN, surf.normal, hit.tangent, hit.bitangent,
                       hit.frontFace, dispShift, seed,
                       nextDir, bsdfWeight, nextPdf, nextIsDelta, didRefract, enteredSSS);
        }
        if (!(dot(bsdfWeight, bsdfWeight) >= 1e-8)) break;

        if (!nextIsDelta && !enteredSSS) {
            diffuseCount += 1u;
            pureSpecularChain = false;
        }

        if (didRefract && !dispApplied && mat.absorptionSigma.w > 0.001 && (uSettings.flags & RF_DISPERSION) != 0u) {
            throughput *= dispMask;
            dispApplied = true;
        }
        if (enteredSSS) {
            inSSS = true;
            sssAlbedo = clamp(mat.subsurfaceColor.rgb * 0.92 + surf.albedo * 0.08, vec3(0.05), vec3(0.95));
            sssSigmaT = mix(18.0, 5.5, mat.subsurfaceColor.w);
            ro = hit.pos - hit.geomN * 0.002;
            rd = nextDir;
            lastWasDelta = true;
            continue;
        }

        throughput *= bsdfWeight;
        if (recordCacheSample) {
            if (isCacheRoot) {
                // Only diffuse bounces contribute to diffuse irradiance E/pi; strictly contractive (<=0.96) prevents runaway white feedback
                suffixThroughput = (!nextIsDelta && !enteredSSS) ? vec3(clamp(1.0 - surf.metallic, 0.0, 0.96)) : vec3(0.0);
            } else {
                suffixThroughput = min(vec3(0.96), suffixThroughput * bsdfWeight);
            }
        }
        lastWasDelta = nextIsDelta;
        lastBsdfPdf = nextPdf;

        if (mat.transmission > 0.01 && dot(nextDir, hit.geomN) < 0.0) {
            inMedium = hit.frontFace;
            mediumSigma = mat.absorptionSigma.rgb;
        }
        ro = (dot(nextDir, hit.geomN) < 0.0) ? (hit.pos - hit.geomN * 0.0018) : (hit.pos + hit.geomN * 0.0018);
        rd = nextDir;

        if (step == hardMaxSteps && pureSpecularChain && mat.transmission > 0.5) {
            // Soft ambient exit fallback when deep inside a multi-layer glass marble pile (avoids black-mercury cutoff)
            outLo += throughput * evalSkyAtmosphere(rd, false) * 0.16;
            break;
        }
        if (!pureSpecularChain && step >= 2u) {
            float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.96);
            if (rand01(seed) > pRR) break;
            throughput /= pRR;
            if (recordCacheSample) suffixThroughput = min(vec3(0.95), suffixThroughput / pRR);
        }
    }

    if (recordCacheSample && isFiniteVec3(suffixRadiance)) {
        // Store pre-exposed diffuse irradiance E/(pi*Lmax) using canonical RAD_CACHE_QUANT / RAD_CACHE_MAX from common.glsl
        vec3 cachePre = clamp(max(vec3(0.0), suffixRadiance) / cacheLMax, vec3(0.0), vec3(RAD_CACHE_MAX));
        uvec3 qRad = uvec3(cachePre * RAD_CACHE_QUANT + 0.5);
        atomicAdd(radCache[cacheRecordCell].accumR, qRad.r);
        atomicAdd(radCache[cacheRecordCell].accumG, qRad.g);
        atomicAdd(radCache[cacheRecordCell].accumB, qRad.b);
        atomicAdd(radCache[cacheRecordCell].sampleCount, 1u);
    }
}

