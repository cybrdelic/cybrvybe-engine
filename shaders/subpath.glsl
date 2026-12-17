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

// Trace secondary indirect bounce segment starting from origin+dir (used for Dedicated Specular / Refraction / SSS pass)
void traceIndirectSubpath(vec3 startRo, vec3 startRd, bool startWasDelta, float startNeeSpecShare, float startEnvSpecShare, float startPdf, float dispShift, vec3 dispMask,
                          bool startInMedium, vec3 startSigma,
                          bool startInSSS, vec3 startSssAlbedo, float startSssSigmaT,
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
    bool inSSS = startInSSS;
    vec3 sssAlbedo = startSssAlbedo;
    float sssSigmaT = startSssSigmaT;
    float accSpecDist = 0.0;
    bool lockedFirstHit = false;
    bool dispApplied = false;
    bool lastWasDelta = startWasDelta;
    bool pureSpecularChain = startWasDelta;
    bool prevAuthoredConeNee = false;
    float lastBsdfPdf = startPdf;

    bool recordCacheSample = false;
    uint cacheRecordCell = 0u;
    vec3 suffixThroughput = vec3(1.0);
    vec3 suffixRadiance = vec3(0.0);
    vec3 rootBounceDir = vec3(0.0);
    float cacheLMax = preExposureLMax();

    // Opaque diffuse paths keep exact maxBounces depth (0 ms cost on Sponza/Jungle),
    // while refractive glass/water/SSS/mirror chains extend up to +4 delta steps so rays cleanly exit geometry.
    uint diffuseCount = 0u;
    bool coldCache = (uSettings.frameIndex < 6u);
    uint maxDiffuse = (uSettings.accumFrameCount > 1u)
                    ? 5u
                    : ((SPEC_FAST_PATH == 2u && SPEC_COASTAL_SKY != 0u && useRadCache && isCacheQuery && !coldCache) ? 0u
                       : ((SPEC_FAST_PATH != 0u && useRadCache && isCacheQuery && !coldCache) ? 1u
                          : ((useRadCache && isCacheQuery && !startWasDelta && !coldCache) ? 2u : max(2u, uSettings.maxBounces))));
    uint hardMaxSteps = (SPEC_FAST_PATH != 0u && useRadCache && isCacheQuery && !coldCache)
                      ? (startWasDelta ? 3u
                                       : ((SPEC_FAST_PATH == 2u && SPEC_COASTAL_SKY != 0u) ? 0u : 1u))
                      : (maxDiffuse + (startWasDelta ? 8u : 4u));
    for (uint step = 0u; step <= hardMaxSteps; ++step) {
        float rayTMin = inMedium ? 0.000008 : 0.0012;
        bool forceOpaqueSpec = (SPEC_FAST_PATH != 0u) || (diffuseCount >= 1u);
        float maxSpecT = (SPEC_COASTAL_SKY != 0u && (!startWasDelta || SPEC_FAST_PATH == 2u)) ? 200.0 : 500.0;
        HitSurface hit = traceRayQueryIndirect(ro, rd, rayTMin, maxSpecT, 0x01u, forceOpaqueSpec);

        if (!lockedFirstHit) {
            if (hit.hit) {
                outHitSky = false;
                outFirstHitT = accSpecDist + hit.t;
                outFirstPos = hit.pos;
                outFirstGeomN = hit.geomN;
                if (!inSSS && materials[hit.materialId].transmission <= 0.25) {
                    lockedFirstHit = true;
                }
            } else {
                outHitSky = true;
                outFirstHitT = accSpecDist + 500.0;
                outFirstPos = ro + rd * 500.0;
                outFirstGeomN = -rd;
                lockedFirstHit = true;
            }
        }
        if (pureSpecularChain && hit.hit) {
            accSpecDist += hit.t;
        }

        if (SPEC_FAST_PATH == 0u && !inMedium && !inSSS && (uSettings.particleEmitterCount > 0u || (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) && (step == 0u || (startWasDelta && step <= 3u))) {
            evalFireVolumesSecondary(ro, rd, hit.hit ? hit.t : 40.0, seed, 10, 8, throughput, outLo);
        }

        if (SPEC_FAST_PATH == 0u && inSSS && hit.hit) {
            float tScatter = -log(max(1e-5, 1.0 - rand01(seed))) / max(0.5, sssSigmaT);
            if (tScatter < hit.t) {
                ro = ro + rd * tScatter;
                rd = sampleHGDir(rd, 0.35, rand02(seed));
                throughput *= sssAlbedo;
                if (step >= 3u) {
                    float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.08, 0.96);
                    if (rand01(seed) > pRR) break;
                    throughput /= pRR;
                    if (recordCacheSample) suffixThroughput = min(vec3(0.95), suffixThroughput / pRR);
                }
                continue;
            }
            // Exit translucent subsurface boundary into air: apply residual slab Beer-Lambert tint + direct backlit NEE!
            inSSS = false;
            throughput *= sssAlbedo * exp(-max(vec3(0.02), vec3(1.0) - sssAlbedo) * (sssSigmaT * hit.t * 0.28));
            vec3 outN = hit.frontFace ? hit.geomN : -hit.geomN;
            ro = hit.pos + outN * 0.002;

            // Single-ray stochastic Sun + DynamicLight Back-Face Exit NEE (zero loop unroll, hardware opaque shadow ray):
            vec3 sssNeeDir = vec3(0.0, 1.0, 0.0);
            float sssNeeMaxT = 0.0;
            vec3 sssNeeContrib = vec3(0.0);
            vec3 sssSunDir = normalize(uSettings.sunDirIntensity.xyz);
            bool hasSssSun = (uSettings.sunDirIntensity.w > 0.01 && sssSunDir.y > -0.02 && dot(outN, sssSunDir) > 0.0);
            bool hasSssDyn = (uSettings.dynamicLightCount > 0u);
            if (hasSssSun || hasSssDyn) {
                // Single-shadow-ray Unshadowed-Irradiance RIS across Sun + DynamicLights (eliminates 1/8 blind spotlight lottery on backlit SSS slabs!):
                float risWSum = 0.0;
                float selW = 0.0;
                vec3 selVal = vec3(0.0);
                if (hasSssSun) {
                    vec3 jSunS = sampleSunDiskDir(sssSunDir, rand02(seed));
                    float nDotS = dot(outN, jSunS);
                    if (nDotS > 0.0) {
                        vec3 cVal = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * beamFraction(ro) * nDotS * INV_PI);
                        float cW = max(1e-5, luminance(cVal));
                        risWSum += cW;
                        sssNeeDir = jSunS;
                        sssNeeMaxT = 400.0;
                        selVal = cVal;
                        selW = cW;
                    }
                }
                if (hasSssDyn) {
                    uint nDynS = uSettings.dynamicLightCount;
                    uint nEvalDyn = min(nDynS, 8u);
                    float dynScale = float(nDynS) / float(nEvalDyn);
                    uint baseLi = (nDynS > nEvalDyn) ? uint(rand01(seed) * float(nDynS)) : 0u;
                    for (uint k = 0u; k < nEvalDyn; ++k) {
                        uint sli = (baseLi + k) % nDynS;
                        vec3 sL; float sDist; vec3 sIrr;
                        if (evalDynamicLightSample(dynamicLights[sli], ro, rand02(seed), sL, sDist, sIrr)) {
                            float nDotL = dot(outN, sL);
                            if (nDotL > 0.0) {
                                vec3 cVal = sIrr * (nDotL * INV_PI * dynScale);
                                float cW = max(1e-5, luminance(cVal));
                                risWSum += cW;
                                if (rand01(seed) * risWSum < cW) {
                                    sssNeeDir = sL;
                                    sssNeeMaxT = max(0.02, sDist - 0.02);
                                    selVal = cVal;
                                    selW = cW;
                                }
                            }
                        }
                    }
                }
                if (sssNeeMaxT > 0.0 && selW > 0.0 && traceShadowOpaque(ro, sssNeeDir, sssNeeMaxT)) {
                    sssNeeContrib = min(selVal * (risWSum / selW), vec3(cacheLMax * 5.0));
                    outLo += throughput * sssNeeContrib;
                }
            }

            vec3 t0, b0;
            buildONB(outN, t0, b0);
            vec2 xi = rand02(seed);
            float phi = TWO_PI * xi.x;
            float cosT = sqrt(xi.y);
            float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            rd = normalize(t0 * (sinT * cos(phi)) + b0 * (sinT * sin(phi)) + outN * cosT);
            lastWasDelta = false;
            pureSpecularChain = false;
            diffuseCount += 1u;
            continue;
        }

        if (inMedium && hit.hit) {
            throughput *= exp(-mediumSigma * hit.t);
        }

        if (!hit.hit) {
            bool leakedUnderTerrain = inMedium && (rd.y < -0.04) && (uSettings.weatherFx.z <= 0.01);
            if (inMedium) {
                // Grazing sub-millimeter water-droplet chord missed back face: exit cleanly into air + tight shadowed specular pinpoint only!
                inMedium = false;
                if (leakedUnderTerrain) {
                    // Downward underwater ray clipped a thin rock/bank seam below the terrain mesh -> never leak lower-hemisphere sky dots!
                    outLo += throughput * vec3(0.024, 0.028, 0.022);
                    break;
                }
                if (pureSpecularChain && uSettings.dynamicLightCount > 0u) {
                    uint nDLM = min(uSettings.dynamicLightCount, 16u);
                    for (uint mli = 0u; mli < nDLM; ++mli) {
                        vec3 mL; float mDist; vec3 mIrr;
                        if (!evalDynamicLightSample(dynamicLights[mli], ro, vec2(0.5), mL, mDist, mIrr)) continue;
                        float cML = dot(rd, mL);
                        if (cML > 0.94 && traceShadowOpaque(ro, mL, max(0.02, mDist - 0.03))) {
                            float lobeM = (0.85 * D_GGX(cML, 0.0055) + 0.15 * D_GGX(cML, 0.024)) * cML;
                            outLo += throughput * min(mIrr * lobeM, vec3(cacheLMax * 6.0));
                        }
                    }
                }
            }
            vec3 skyRad = (SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(rd, false) : evalSkyFrom(ro, rd, false);
            vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
            if (dot(rd, sunDir) >= SUN_COS_RADIUS) {
                vec3 sunDiskOnly = ((SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(rd, true) : evalSkyFrom(ro, rd, true)) - skyRad;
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
            if (!lastWasDelta) {
                if (step == 0u && !startInMedium && !startInSSS) {
                    skyRad *= authoredSpecBsdfMisWeight(rd, lastBsdfPdf, startEnvSpecShare);
                } else if (prevAuthoredConeNee) {
                    skyRad *= authoredEnvBsdfMisWeight(rd, lastBsdfPdf);
                }
            }
            outLo += throughput * skyRad;
            if (recordCacheSample) suffixRadiance += suffixThroughput * skyRad;
            break;
        }

        MaterialGPU mat = materials[hit.materialId];
        if (mat.transmission < 0.25) {
            inMedium = false;
            mediumSigma = vec3(0.0);
        }
        vec3 V = -rd;
        SurfaceSample surf = (SPEC_FAST_PATH != 0u || (uSettings.accumFrameCount <= 1u && !startWasDelta))
            ? resolveSurfaceIndirect(mat, hit, V, diffuseCount)
            : resolveSurface(mat, hit, V);
        if (!startWasDelta || diffuseCount > 0u) {
            surf.roughness = max(surf.roughness, (diffuseCount == 0u) ? 0.36 : 0.52);
        }

        vec3 hitLoBefore = outLo;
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
                float misWBsdf = powerHeuristic(lastBsdfPdf, lightPdf);
                // Exact complement to ReSTIR_DI's `misWSpec = neeSpecShare * powerHeuristic(lightPdf, specPdf)`:
                // 1.0 - neeSpecShare * (1.0 - misWBsdf) == (1.0 - neeSpecShare) + neeSpecShare * misWBsdf!
                float misW = (step == 0u && !startInMedium && !startInSSS)
                           ? mix(1.0, misWBsdf, startNeeSpecShare)
                           : misWBsdf;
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
            float qCellSize;
            uint qLod = selectRadianceCacheCascade(hit.pos, uCam.position.xyz, qCellSize);
            float minPrimT = max(1.35, qCellSize * 1.45);
            bool queryPrimary = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && !startWasDelta && isCacheQuery && !coldCache && hit.t >= minPrimT);
            bool screenStabSpec = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && !startWasDelta && !isCacheQuery && !coldCache && mat.flags <= 0.15 && hit.t >= minPrimT);
            // Keep fast radCache early-out on primary step==0 mirror/puddle reflections hitting distant walls,
            // while rays refracting/reflecting through 3D water drops & splash crowns (step >= 1 or close hits)
            // evaluate exact per-pixel Direct Sun + Emissive + DynamicLights + 3D Fire-Voxel NEE!
            bool queryDeltaFirst = (uSettings.accumFrameCount <= 1u) && (diffuseCount == 0u && startWasDelta && !coldCache && step == 0u
                && (SPEC_FAST_PATH == 2u ? (hit.t >= 0.45) : (hit.t >= max(1.2, qCellSize * 1.35) && !(uSettings.weatherFx.x > 1e-4 && hit.geomN.y > 0.72))));
            bool queryDeep = (uSettings.accumFrameCount > 1u) ? (diffuseCount >= 4u) : (diffuseCount >= 1u);
            if (queryPrimary || screenStabSpec || queryDeltaFirst || queryDeep) {
                // Key cache cells by geometric normal (hit.geomN) matching subpath_diffuse.glsl writer!
                vec3 queryPos = hit.pos;
                vec3 queryN = hit.geomN;
                vec2 tentJit = (rand02(seed) - rand02(seed)) * 0.85;
                float nJit = (rand01(seed) - 0.5) * 0.14;
                float jitSpan = min(qCellSize * (queryDeltaFirst ? 0.75 : 0.90), hit.t * 0.45);
                queryPos += (hit.tangent * tentJit.x + hit.bitangent * tentJit.y) * jitSpan + hit.geomN * (nJit * jitSpan);
                bool allowAltSpec = (SPEC_COASTAL_SKY != 0u) || (uSettings.envMapParams.z < -1.5);
                uint queryTag;
                uint queryIdx = lookupRadianceCell2Way(queryPos, queryN, qLod, qCellSize, allowAltSpec, queryTag);
                if (!screenStabSpec && radCache[queryIdx].keyTag != queryTag && qLod < 5u) {
                    uint pLod = qLod + 1u;
                    float pSize = qCellSize * 2.0;
                    vec3 pPos = hit.pos + (hit.tangent * tentJit.x + hit.bitangent * tentJit.y) * min(pSize * 0.85, hit.t * 0.48);
                    queryIdx = lookupRadianceCell2Way(pPos, queryN, pLod, pSize, allowAltSpec, queryTag);
                }
                if (radCache[queryIdx].keyTag == queryTag) {
                    vec4 cached = radCache[queryIdx].resolvedRad;
                    float minWeight = (SPEC_FAST_PATH != 0u) ? 0.045 : (queryDeltaFirst ? 0.08 : ((queryPrimary || screenStabSpec) ? 0.22 : 0.18));
                    if (cached.w > minWeight) {
                        vec3 shIrr = evalRadCacheL1SH(cached.rgb * cacheLMax, radCache[queryIdx].resolvedShDir.xyz, surf.normal, queryN);
                        vec3 tail = surf.albedo * shIrr;
                        if (mat.flags > 0.15) {
                            uint backTag;
                            uint backIdx = lookupRadianceCell2Way(queryPos, -queryN, qLod, qCellSize, allowAltSpec, backTag);
                            if (radCache[backIdx].keyTag == backTag && radCache[backIdx].resolvedRad.w > minWeight) {
                                tail += thinTransmission(surf.albedo,mat.flags) * (radCache[backIdx].resolvedRad.rgb * cacheLMax);
                            }
                        }
                        outLo += throughput * tail;
                        if (screenStabSpec) {
                            // Shade glossy reflection pixel smoothly from warm radCache (0 1/8 recorder holes!) while continuing to record fresh samples!
                            throughput = vec3(0.0);
                        } else {
                            if (!queryPrimary && !queryDeltaFirst && recordCacheSample) suffixRadiance += suffixThroughput * (tail * 0.96);
                            break;
                        }
                    }
                }
            }
            // Only static, non-metallic, non-pitch-black surfaces train the world-space diffuse irradiance cache
            float maxAlb = max(surf.albedo.r, max(surf.albedo.g, surf.albedo.b));
            if (SPEC_FAST_PATH != 1u && diffuseCount == 0u && !startWasDelta && !isCacheQuery && !recordCacheSample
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
                    rootBounceDir = vec3(0.0);
                }
            }
        }

        // Scale NEE shadow bias down inside sub-centimeter anterior eye chambers / thin glass covers so 1-2mm upper eyelids & lashes cast real occlusion!
        float neeBias = (startWasDelta && accSpecDist < 0.025) ? clamp(accSpecDist * 0.08, 0.00015, 0.0018) : 0.0018;
        vec3 offsetPos = hit.pos + hit.geomN * neeBias;
        bool isPureDelta = (mat.transmission > 0.5 && surf.roughness < 0.06) || (surf.metallic > 0.9 && surf.roughness < 0.05);
        prevAuthoredConeNee = false;
        if (!isPureDelta) {
            vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
            bool hasSun = (uSettings.sunDirIntensity.w > 0.01 && sunDir.y > -0.02);
            bool hasEmissive = (SPEC_FAST_PATH == 0u) && (uSettings.emissiveCount > 0u && uSettings.totalEmissivePower > 1e-5);
            // Always evaluate Sun NEE directly (eliminates 50% black/2x-bright coin-flip GI bounce noise)
            bool evalSun = hasSun;
            bool evalAuthoredCone = (SPEC_FAST_PATH == 0u) && !hasSun && authoredHdrConeActive() && mat.transmission < 0.01 && mat.subsurfaceColor.w <= 0.15;
            bool evalEmissive = hasEmissive && (diffuseCount == 0u || (!hasSun && !evalAuthoredCone));
            float lightScale = 1.0;

            if (evalSun) {
                vec3 jitterSun = sampleSunDiskDir(sunDir, rand02(seed));
                float sunBeam = (SPEC_COASTAL_SKY != 0u)
                    ? sampleCloudBeamMap(offsetPos, jitterSun)
                    : ((uSettings.envMapParams.z < -1.5 && pureSpecularChain) ? cloudSunRay(offsetPos, jitterSun) : beamFraction(offsetPos));
                vec3 sunIrradiance = uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * sunBeam;
                float cosSun = dot(surf.normal, jitterSun);
                float spSunMaxT = (SPEC_COASTAL_SKY != 0u) ? 220.0 : 400.0;
                if (sunBeam > 0.008 && cosSun > 0.0 && dot(hit.geomN, jitterSun) > 0.0 && ((SPEC_FAST_PATH != 0u) ? traceShadowOpaque(offsetPos, jitterSun, spSunMaxT) : traceShadow(offsetPos, jitterSun, spSunMaxT))) {
                    if (SPEC_FAST_PATH == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
                        sunIrradiance *= evalPyroRatioTransmittance(offsetPos, jitterSun, 24.0, seed);
                    }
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
                } else if (sunBeam > 0.008 && mat.flags > 0.01 && dot(hit.geomN, jitterSun) < 0.0 && ((SPEC_FAST_PATH != 0u) ? traceShadowOpaque(hit.pos - hit.geomN * 0.002, jitterSun, spSunMaxT) : traceShadow(hit.pos - hit.geomN * 0.002, jitterSun, spSunMaxT))) {
                    // A front irradiance cell must never contain back illumination.
                    vec3 lightBack = INV_PI * sunIrradiance * lightScale;
                    vec3 irrBack = thinBacklitLeaf(mat.flags) ? vec3(0.) : lightBack * abs(cosSun) * mat.flags;
                    vec3 sunC = thinProjected(surf.albedo,mat.flags,cosSun,dot(hit.geomN,jitterSun)) * lightBack;
                    outLo += throughput * sunC;
                    if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * sunC);
                }
            } else if (evalAuthoredCone) {
                prevAuthoredConeNee = true;
                vec3 coneL, coneRad; float coneEnvPdf, coneW;
                if (sampleAuthoredDiffuseDiskRIS(seed, 5u, surf.normal, hit.geomN, coneL, coneRad, coneEnvPdf, coneW)) {
                    float ng = dot(hit.geomN, coneL);
                    float ns = dot(surf.normal, coneL);
                    if (ng > 0.0 && ns > 0.0 && traceShadow(offsetPos, coneL, 499.0)) {
                        float bsdfPdf = 0.0;
                        vec3 f = evalOpaqueBSDF(mat, surf, V, coneL, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                        float misW = authoredEnvNeeMisWeight(coneEnvPdf, bsdfPdf);
                        vec3 coneC = f * (coneRad * (coneW * misW));
                        outLo += throughput * coneC;
                        if (recordCacheSample) {
                            suffixRadiance += isCacheRoot
                                ? (vec3((1.0 - surf.metallic) * INV_PI * ns * misW) * (coneRad * coneW))
                                : (suffixThroughput * coneC);
                        }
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
                    if (ng > 0.0 && ns > 0.0 && ((SPEC_FAST_PATH == 1u) ? traceShadowOpaque(offsetPos, dL, max(0.02, dDist - 0.02)) : traceShadow(offsetPos, dL, max(0.02, dDist - 0.02)))) {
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
                    } else if (mat.flags > 0.01 && ng < 0.0 && ((SPEC_FAST_PATH == 1u) ? traceShadowOpaque(hit.pos - hit.geomN * 0.002, dL, max(0.02, dDist - 0.02)) : traceShadow(hit.pos - hit.geomN * 0.002, dL, max(0.02, dDist - 0.02)))) {
                        vec3 irrBack = thinBacklitLeaf(mat.flags) ? vec3(0.) : INV_PI * abs(ns) * mat.flags * dIrr;
                        vec3 dynC = thinProjected(surf.albedo,mat.flags,ns,ng) * INV_PI * dIrr;
                        outLo += throughput * dynC;
                        if (recordCacheSample) suffixRadiance += isCacheRoot ? irrBack : (suffixThroughput * dynC);
                    }
                }
            }
            // Live 3D Navier-Stokes Emissive Fire-Voxel NEE on refracted/reflected hits
            if (SPEC_FAST_PATH == 0u && diffuseCount == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
                vec3 fPos, fInt;
                if (fvSampleEmissivePyroVoxel(hit.pos, seed, fPos, fInt)) {
                    vec3 toF = fPos - offsetPos;
                    float d2F = dot(toF, toF);
                    float dF = sqrt(max(1e-4, d2F));
                    vec3 lF = toF / dF;
                    float ngF = dot(hit.geomN, lF);
                    float nsF = dot(surf.normal, lF);
                    if (ngF > 0.0 && nsF > 0.0 && dF < 24.0 && traceShadowOpaque(offsetPos, lF, max(0.02, dF - 0.04))) {
                        vec3 fIrr = (fInt / max(0.14, d2F + 0.08)) * evalPyroRatioTransmittance(offsetPos, lF, min(dF, 10.0), seed);
                        float bpF = 0.0;
                        vec3 fBrdf = evalOpaqueBSDF(mat, surf, V, lF, surf.normal, hit.tangent, hit.bitangent, bpF);
                        vec3 fireC = min(fBrdf * fIrr, vec3(cacheLMax * 14.0));
                        outLo += throughput * fireC;
                        if (recordCacheSample) {
                            suffixRadiance += isCacheRoot
                                ? (vec3((1.0 - surf.metallic) * INV_PI * nsF) * min(fIrr, vec3(cacheLMax * 14.0)))
                                : (suffixThroughput * fireC);
                        }
                    }
                }
            }
        }

        if (!isPureDelta && diffuseCount >= maxDiffuse) break;

        // Variance reduction for mirror/water/glass reflections & refractions:
        // Use RadCache indirect GI when available, else 2 stratified 1-bounce indirect rays, plus full dual-layer standing water on wet floors!
        if (startWasDelta && !isPureDelta && diffuseCount == 0u && uSettings.accumFrameCount <= 1u) {
            bool gotIndirectCache = false;
            if (useRadCache && isOpaqueCacheable && !coldCache) {
                uint cTagD;
                uint cIdxD = hashRadianceCellWithTag(hit.pos, hit.geomN, uCam.position.xyz, cTagD);
                if (radCache[cIdxD].keyTag == cTagD && radCache[cIdxD].resolvedRad.w > 0.06) {
                    // Note: radCache stores total diffuse radiance (direct+indirect)/pi, so scale conservatively (0.32) only for multi-bounce ambient fill
                    outLo += throughput * (surf.albedo * (1.0 - surf.metallic) * (radCache[cIdxD].resolvedRad.rgb * cacheLMax) * 0.32);
                    gotIndirectCache = true;
                }
            }
            if (!gotIndirectCache) {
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

                    HitSurface h2 = (SPEC_FAST_PATH == 1u)
                        ? traceRayQueryIndirect(gRo, gDir, 0.0012, 500.0, 0x01u, true)
                        : traceRayQueryNoBlend(gRo, gDir, 0.0012, 500.0, 0x01u);
                    vec3 atten = inMedium ? exp(-mediumSigma * (h2.hit ? h2.t : 0.2)) : vec3(1.0);
                    vec3 rayD2 = gDir;
                    if (h2.hit) {
                        if (materials[h2.materialId].transmission > 0.5 && materials[h2.materialId].roughness < 0.06) {
                            float etaW = h2.frontFace ? (1.0 / materials[h2.materialId].ior) : materials[h2.materialId].ior;
                            vec3 rNext = refract(rayD2, h2.normal, etaW);
                            bool didRefr2 = (dot(rNext, rNext) >= 0.001);
                            rayD2 = didRefr2 ? normalize(rNext) : reflect(rayD2, h2.normal);
                            vec3 offW = h2.pos + ((didRefr2 ? -h2.geomN : h2.geomN) * 0.00008);
                            h2 = (SPEC_FAST_PATH == 1u)
                                ? traceRayQueryIndirect(offW, rayD2, 0.00006, 500.0, 0x01u, true)
                                : traceRayQueryNoBlend(offW, rayD2, 0.00006, 500.0, 0x01u);
                        }
                    }
                    if (!h2.hit) {
                        vec3 sRad = (SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(rayD2, false) : evalSkyAtmosphere(rayD2, false);
                        if (SPEC_FAST_PATH != 1u && prevAuthoredConeNee) sRad *= authoredEnvBsdfMisWeight(rayD2, gPdf);
                        indirectSum += fWeight * atten * sRad;
                    } else {
                        float m2Flags, m2Trans, m2Sss;
                        SurfaceSample sf2 = resolveSurfaceIndirectById(h2.materialId, h2, -rayD2, 1u, m2Flags, m2Trans, m2Sss);
                        vec3 bLo = vec3(0.0);
                        if (length(sf2.emissive) > 1e-4 && h2.frontFace) {
                            bLo += min(sf2.emissive, vec3(max(1.0, 1.2 * exp2(uSettings.exposureEV100)) * 3.0));
                        }
                        bool cachedHit = false;
                        if (useRadCache && m2Trans < 0.1 && m2Sss < 0.1 && sf2.roughness > 0.12) {
                            uint ct2;
                            uint ci2 = hashRadianceCellWithTag(h2.pos, h2.geomN, uCam.position.xyz, ct2);
                            if (radCache[ci2].keyTag == ct2 && radCache[ci2].resolvedRad.w > 0.06) {
                                bLo += sf2.albedo * (radCache[ci2].resolvedRad.rgb * cacheLMax) * 0.96;
                                cachedHit = true;
                            }
                        }
                        if (!cachedHit && (m2Trans < 0.5 || sf2.roughness >= 0.06)) {
                            vec3 off2 = h2.pos + h2.geomN * 0.0018;
                            vec3 dAlb2 = sf2.albedo * (1.0 - sf2.metallic) * INV_PI;
                            if (hasSun2) {
                                vec3 jSun = sampleSunDiskDir(sunDir2, rand02(seed));
                                float ns2 = dot(sf2.normal, jSun);
                                if (ns2 > 0.0 && traceShadowOpaque(off2, jSun, 400.0)) {
                                    float b2 = (SPEC_COASTAL_SKY != 0u) ? sampleCloudBeamMap(off2, jSun) : beamFraction(off2);
                                    vec3 sIrr2 = uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * b2;
                                    if (SPEC_FAST_PATH == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) sIrr2 *= evalPyroRatioTransmittance(off2, jSun, 20.0, seed);
                                    bLo += dAlb2 * ns2 * sIrr2;
                                }
                            } else if (SPEC_FAST_PATH == 0u && authoredHdrConeActive() && m2Trans < 0.01 && m2Sss <= 0.25) {
                                vec3 cL2, cRad2; float cPdf2, cW2;
                                if (sampleAuthoredDiffuseDiskRIS(seed, 4u, sf2.normal, h2.geomN, cL2, cRad2, cPdf2, cW2) &&
                                    dot(sf2.normal, cL2) > 0.0 && dot(h2.geomN, cL2) > 0.0 && traceShadowOpaque(off2, cL2, 499.0)) {
                                    bLo += dAlb2 * max(0.0, dot(sf2.normal, cL2)) * (cRad2 * cW2);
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
                                float ns2 = dot(sf2.normal, L2);
                                if (ns2 > 0.0) {
                                    float cosL2 = dot(safeNormalize(cross(et2.v1.xyz - et2.v0.xyz, et2.v2.xyz - et2.v0.xyz), vec3(0.0, 1.0, 0.0)), -L2);
                                    if (cosL2 > 1e-4 && dd2 > 0.025 && traceShadowOpaque(off2, L2, dd2 - 0.02)) {
                                        float lPdf2 = (d22 * (et2.emission.w / uSettings.totalEmissivePower)) / (cosL2 * max(1e-6, et2.v0.w));
                                        bLo += dAlb2 * ns2 * et2.emission.rgb / max(1e-5, lPdf2);
                                    }
                                }
                            }
                            if (uSettings.dynamicLightCount > 0u) {
                                uint nDyn2 = min(uSettings.dynamicLightCount, 24u);
                                uint li2 = min(nDyn2 - 1u, uint(rand01(seed) * float(nDyn2)));
                                vec3 dL2; float dDist2; vec3 dIrr2;
                                if (evalDynamicLightSample(dynamicLights[li2], h2.pos, rand02(seed), dL2, dDist2, dIrr2)) {
                                    dIrr2 *= float(nDyn2);
                                    float ns2 = dot(sf2.normal, dL2);
                                    if (dot(h2.geomN, dL2) > 0.0 && ns2 > 0.0 && traceShadowOpaque(off2, dL2, max(0.02, dDist2 - 0.02))) {
                                        bLo += min(dAlb2 * ns2 * dIrr2, vec3(cacheLMax * 14.0));
                                    }
                                }
                            }
                        }
                        indirectSum += fWeight * atten * bLo;
                    }
                }
                outLo += throughput * (indirectSum / float(N_GI));
            }

            // Shelter-consistent dual-layer standing-water puddle optics on floor surfaces seen in reflections & through 3D raindrops/splash crowns (R-W5)
            if (SPEC_FAST_PATH != 1u && uSettings.weatherFx.x > 1e-4 && uSettings.weatherFx.y > 0.05 && hit.geomN.y > 0.94 && hit.t < 10.0) {
                float wDepth = 0.0, wFilm = 0.0, pWet2 = 0.0, cRough2 = 0.01, rMask2 = 0.0;
                vec3 wNorm = hit.geomN;
                evalStandingWaterField(hit.pos, hit.geomN, 1.0, 0.0, wDepth, wFilm, pWet2, cRough2, wNorm, rMask2);
                if (wFilm > 0.02) {
                    vec3 bedLo = (outLo - hitLoBefore) / max(vec3(1e-5), throughput);
                    bedLo *= exp(-vec3(5.2, 2.2, 1.3) * (wDepth * (1.0 / max(0.25, abs(V.y)) + 1.15)));
                    float Fw = fresnelDielectric(clamp(dot(V, wNorm), 0.02, 1.0), 1.0 / 1.333) * wFilm;
                    vec3 wRefl = reflect(-V, wNorm);
                    if (wRefl.y < 0.02) wRefl = normalize(vec3(wRefl.x, 0.04, wRefl.z));
                    vec3 wReflOrig = hit.pos + hit.geomN * 0.003;

                    // Hardware-traced secondary puddle reflection (replaces fake `bedLo * 0.35` wall-reflection guess!)
                    HitSurface wrHit = traceRayQueryIndirect(wReflOrig, wRefl, 0.002, 64.0, 0x01u, true);
                    vec3 reflRad = vec3(0.0);
                    if (!wrHit.hit) {
                        vec3 wrSky = (SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(wRefl, false) : evalSkyAtmosphere(wRefl, false);
                        reflRad = wrSky * smoothstep(-0.04, 0.45, wRefl.y);
                    } else {
                        float wrF, wrT, wrS;
                        SurfaceSample wrSurf = resolveSurfaceIndirectById(wrHit.materialId, wrHit, -wRefl, 1u, wrF, wrT, wrS);
                        if (length(wrSurf.emissive) > 1e-4 && wrHit.frontFace) {
                            reflRad += min(wrSurf.emissive, vec3(cacheLMax * 4.0));
                        }
                        bool gotWrCache = false;
                        if (useRadCache && wrT < 0.1 && wrSurf.roughness > 0.12) {
                            float wrSize;
                            uint wrLod = selectRadianceCacheCascade(wrHit.pos, uCam.position.xyz, wrSize);
                            uint wrTag;
                            uint wrIdx = lookupRadianceCell2Way(wrHit.pos, wrHit.geomN, wrLod, wrSize, (SPEC_COASTAL_SKY != 0u) || (uSettings.envMapParams.z < -1.5), wrTag);
                            if (radCache[wrIdx].keyTag == wrTag && radCache[wrIdx].resolvedRad.w > 0.045) {
                                reflRad += wrSurf.albedo * (radCache[wrIdx].resolvedRad.rgb * cacheLMax) * 0.95;
                                gotWrCache = true;
                            }
                        }
                        if (!gotWrCache && uSettings.sunDirIntensity.w > 0.01) {
                            vec3 sDirW2 = normalize(uSettings.sunDirIntensity.xyz);
                            float nsW2 = dot(wrSurf.normal, sDirW2);
                            if (nsW2 > 0.0 && traceShadowOpaque(wrHit.pos + wrHit.geomN * 0.003, sDirW2, 200.0)) {
                                float wrBeam = (SPEC_COASTAL_SKY != 0u) ? sampleCloudBeamMap(wrHit.pos, sDirW2) : beamFraction(wrHit.pos);
                                reflRad += wrSurf.albedo * (1.0 - wrSurf.metallic) * INV_PI * nsW2
                                         * (uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * wrBeam);
                            }
                        }
                    }

                    vec3 wGlints = vec3(0.0);
                    const float gAlpha = 0.0018;
                    float wNV = max(1e-3, dot(wNorm, V));
                    if (uSettings.dynamicLightCount > 0u) {
                        uint nDLW = min(uSettings.dynamicLightCount, 6u);
                        for (uint dli = 0u; dli < nDLW; ++dli) {
                            vec3 dLW; float dDW; vec3 dIW;
                            if (!evalDynamicLightSample(dynamicLights[dli], hit.pos, vec2(0.5), dLW, dDW, dIW)) continue;
                            float wNL = dot(wNorm, dLW);
                            if (wNL > 0.0 && traceShadowOpaque(wReflOrig, dLW, max(0.02, dDW - 0.03))) {
                                vec3 wH = normalize(V + dLW);
                                float wF = fresnelDielectric(max(0.0, dot(V, wH)), 1.0 / 1.333);
                                float wSpec = (D_GGX(max(0.0, dot(wNorm, wH)), gAlpha) * G2_GGX(wNV, wNL, gAlpha) * wF) / max(1e-4, 4.0 * wNV);
                                wGlints += min(dIW * wSpec, vec3(cacheLMax * 6.0));
                            }
                        }
                    }
                    if ((uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
                        vec3 fPW, fIW;
                        if (fvSampleEmissivePyroVoxel(hit.pos, seed, fPW, fIW)) {
                            vec3 toFW = fPW - hit.pos;
                            float d2FW = dot(toFW, toFW);
                            vec3 lFW = toFW * inversesqrt(max(1e-4, d2FW));
                            float wNLF = dot(wNorm, lFW);
                            if (wNLF > 0.0) {
                                vec3 wHF = normalize(V + lFW);
                                float wFF = fresnelDielectric(max(0.0, dot(V, wHF)), 1.0 / 1.333);
                                float wSpF = (D_GGX(max(0.0, dot(wNorm, wHF)), 0.008) * G2_GGX(wNV, wNLF, 0.008) * wFF) / max(1e-4, 4.0 * wNV);
                                wGlints += min((fIW / max(0.16, d2FW + 0.08)) * wSpF, vec3(cacheLMax * 6.0));
                            }
                        }
                    }
                    outLo = hitLoBefore + throughput * (wGlints * wFilm + mix(bedLo, reflRad, clamp(Fw, 0.0, 0.96)));
                }
            }
            break;
        }

        vec3 nextDir, bsdfWeight;
        float nextPdf;
        bool nextIsDelta, didRefract, enteredSSS;
        if (uSettings.accumFrameCount <= 1u && mat.transmission > 0.5 && surf.roughness < 0.08) {
            // Deterministic internal/secondary dielectric Fresnel splitting + TIR (zero coin-flip boiling!)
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
            bool doReflect = !(dot(refr, refr) >= 0.001) || (hit.frontFace && F >= 0.78);
            if (doReflect) {
                nextDir = safeNormalize(refl, hit.geomN);
                bsdfWeight = vec3(1.0);
                didRefract = false;
            } else {
                nextDir = safeNormalize(refr, -hit.geomN);
                didRefract = true;
                // Deterministic energy-conserving Fresnel reflection split for 3D raindrops & double-walled splash crowns:
                // strictly occlusion-tested against scene TLAS + razor-sharp specular lobes (ZERO wide-angle milky/frosted wash!)
                if (F > 0.015 && step <= 3u && ((SPEC_FAST_PATH != 1u && uSettings.weatherFx.z > 0.01) || uSettings.dynamicLightCount > 0u)) {
                    vec3 rDir = safeNormalize(refl, hit.geomN);
                    vec3 rOrig = hit.pos + rDir * (hit.isDynamic ? 0.014 : 0.003);
                    vec3 rGlint = (rDir.y > -0.02 && traceShadowOpaque(rOrig, rDir, 160.0))
                        ? (((SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(rDir, false) : evalSkyAtmosphere(rDir, false)) * smoothstep(-0.02, 0.42, rDir.y))
                        : vec3(0.0);
                    vec3 sDirG = normalize(uSettings.sunDirIntensity.xyz);
                    if (uSettings.sunDirIntensity.w > 20.0 && sDirG.y > 0.0) {
                        float cSG = dot(rDir, sDirG);
                        if (cSG > 0.96 && traceShadowOpaque(rOrig, sDirG, 250.0)) {
                            float bG = (SPEC_COASTAL_SKY != 0u) ? sampleCloudBeamMap(rOrig, sDirG) : beamFraction(rOrig);
                            vec3 sIrrG = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * bG);
                            rGlint += min(sIrrG * D_GGX(cSG, 0.0045) * cSG, vec3(cacheLMax * 8.0));
                        }
                    }
                    if (SPEC_FAST_PATH == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
                        vec3 fPosG, fIntG;
                        if (fvSampleEmissivePyroVoxel(rOrig, seed, fPosG, fIntG)) {
                            vec3 toFG = fPosG - rOrig;
                            float d2FG = dot(toFG, toFG);
                            float cFG = dot(rDir, toFG * inversesqrt(max(1e-4, d2FG)));
                            if (cFG > 0.86) {
                                float lobeFG = (0.82 * D_GGX(cFG, 0.012) + 0.18 * D_GGX(cFG, 0.045)) * cFG;
                                rGlint += min((fIntG / max(0.16, d2FG + 0.08)) * lobeFG, vec3(cacheLMax * 6.0));
                            }
                        }
                    }
                    if (uSettings.dynamicLightCount > 0u) {
                        uint nDLG = min(uSettings.dynamicLightCount, 16u);
                        for (uint gli = 0u; gli < nDLG; ++gli) {
                            vec3 gL; float gDist; vec3 gIrr;
                            if (!evalDynamicLightSample(dynamicLights[gli], rOrig, vec2(0.5), gL, gDist, gIrr)) continue;
                            float cRG = dot(rDir, gL);
                            if (cRG > 0.94 && traceShadowOpaque(rOrig, gL, max(0.02, gDist - 0.03))) {
                                float lobeR = (0.86 * D_GGX(cRG, 0.005) + 0.14 * D_GGX(cRG, 0.022)) * cRG;
                                rGlint += min(gIrr * lobeR, vec3(cacheLMax * 6.0));
                            }
                        }
                    }
                    outLo += throughput * (F * rGlint);
                    bsdfWeight = surf.albedo * (1.0 - F);
                } else {
                    bsdfWeight = surf.albedo;
                }
            }
            // Razor-sharp curved-meniscus analytic light caustic pinpoint on air exit (strictly shadowed & tight specular cone -> pure crystal-clear water!)
            if (!hit.frontFace && didRefract && pureSpecularChain && step <= 3u) {
                vec3 airOrig = hit.pos + nextDir * (hit.isDynamic ? 0.010 : 0.0025);
                vec3 lensAcc = vec3(0.0);
                vec3 sDirA = normalize(uSettings.sunDirIntensity.xyz);
                if (uSettings.sunDirIntensity.w > 20.0 && sDirA.y > 0.0) {
                    float cSA = dot(nextDir, sDirA);
                    if (cSA > 0.965 && traceShadowOpaque(airOrig, sDirA, 250.0)) {
                        float bA = (SPEC_COASTAL_SKY != 0u) ? sampleCloudBeamMap(airOrig, sDirA) : beamFraction(airOrig);
                        vec3 sIrrA = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * bA);
                        lensAcc += min(sIrrA * D_GGX(cSA, 0.005) * cSA * 0.75, vec3(cacheLMax * 8.0));
                    }
                }
                if (uSettings.dynamicLightCount > 0u) {
                    uint nDLA = min(uSettings.dynamicLightCount, 16u);
                    for (uint ali = 0u; ali < nDLA; ++ali) {
                        vec3 aL; float aDist; vec3 aIrr;
                        if (!evalDynamicLightSample(dynamicLights[ali], airOrig, vec2(0.5), aL, aDist, aIrr)) continue;
                        float cAL = dot(nextDir, aL);
                        if (cAL > 0.94 && traceShadowOpaque(airOrig, aL, max(0.02, aDist - 0.03))) {
                            float lobeA = (0.86 * D_GGX(cAL, 0.0055) + 0.14 * D_GGX(cAL, 0.024)) * cAL;
                            lensAcc += min(aIrr * lobeA * 0.72, vec3(cacheLMax * 6.0));
                        }
                    }
                }
                if (SPEC_FAST_PATH == 0u && (uSettings.flags & RF_PYRO_VOL_ACTIVE) != 0u) {
                    vec3 fPA, fIA;
                    if (fvSampleEmissivePyroVoxel(airOrig, seed, fPA, fIA)) {
                        vec3 toFA = fPA - airOrig;
                        float d2FA = dot(toFA, toFA);
                        float cFA = dot(nextDir, toFA * inversesqrt(max(1e-4, d2FA)));
                        if (cFA > 0.86) {
                            float lobeFA = (0.80 * D_GGX(cFA, 0.014) + 0.20 * D_GGX(cFA, 0.05)) * cFA;
                            lensAcc += min((fIA / max(0.16, d2FA + 0.08)) * lobeFA, vec3(cacheLMax * 6.0));
                        }
                    }
                }
                outLo += throughput * bsdfWeight * lensAcc;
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
        if (SPEC_FAST_PATH == 0u && enteredSSS) {
            inSSS = true;
            sssAlbedo = clamp(mat.subsurfaceColor.rgb * 0.92 + surf.albedo * 0.08, vec3(0.05), vec3(0.95));
            sssSigmaT = mix(14.0, 3.6, mat.subsurfaceColor.w);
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
                rootBounceDir = (!nextIsDelta && !enteredSSS) ? nextDir : vec3(0.0);
            } else {
                suffixThroughput = min(vec3(0.96), suffixThroughput * bsdfWeight);
            }
        }
        lastWasDelta = nextIsDelta;
        lastBsdfPdf = nextPdf;

        bool isDiel = (mat.transmission > 0.25) || inMedium;
        if (mat.transmission > 0.01 && dot(nextDir, hit.geomN) < 0.0) {
            inMedium = hit.frontFace;
            mediumSigma = mat.absorptionSigma.rgb;
        }
        float stepEps = isDiel ? clamp(hit.t * 0.20, 0.000006, 0.00008) : 0.0018;
        ro = (dot(nextDir, hit.geomN) < 0.0) ? (hit.pos - hit.geomN * stepEps) : (hit.pos + hit.geomN * stepEps);
        rd = nextDir;

        if (step == hardMaxSteps && pureSpecularChain && mat.transmission > 0.5) {
            // Soft ambient exit fallback when deep inside a multi-layer glass marble pile / water splash rim (avoids dark grey cutoff)
            outLo += throughput * ((SPEC_COASTAL_SKY != 0u) ? sampleMarineSkyInd(rd, false) : evalSkyAtmosphere(rd, false)) * 0.55;
            break;
        }
        if (!pureSpecularChain && step >= 2u) {
            float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.96);
            if (rand01(seed) > pRR) break;
            throughput /= pRR;
            if (recordCacheSample) suffixThroughput = min(vec3(0.95), suffixThroughput / pRR);
        }
    }

    if (SPEC_FAST_PATH != 1u && recordCacheSample && isFiniteVec3(suffixRadiance)) {
        // Store pre-exposed diffuse irradiance E/(pi*Lmax) + L1 SH moment using canonical RAD_CACHE_QUANT / RAD_CACHE_SH_QUANT
        vec3 cachePre = clamp(max(vec3(0.0), suffixRadiance) / cacheLMax, vec3(0.0), vec3(RAD_CACHE_MAX));
        uvec3 qRad = uvec3(cachePre * RAD_CACHE_QUANT + 0.5);
        atomicAdd(radCache[cacheRecordCell].accumR, qRad.r);
        atomicAdd(radCache[cacheRecordCell].accumG, qRad.g);
        atomicAdd(radCache[cacheRecordCell].accumB, qRad.b);
        atomicAdd(radCache[cacheRecordCell].sampleCount, 1u);
        float cPreLum = luminance(cachePre);
        if (cPreLum > 1e-5 && dot(rootBounceDir, rootBounceDir) > 0.25) {
            ivec3 qSh = ivec3(round(rootBounceDir * (cPreLum * RAD_CACHE_SH_QUANT * 0.65)));
            if (qSh.x != 0) atomicAdd(radCache[cacheRecordCell].accumShX, qSh.x);
            if (qSh.y != 0) atomicAdd(radCache[cacheRecordCell].accumShY, qSh.y);
            if (qSh.z != 0) atomicAdd(radCache[cacheRecordCell].accumShZ, qSh.z);
        }
    }
}

