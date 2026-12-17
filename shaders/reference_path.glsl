#include "common.glsl"
#include "procedural_materials.glsl"
#include "sky.glsl"
#include "bsdf.glsl"
#include "rt_shared.glsl"
#include "volumetrics.glsl"

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#ifdef AGENT_VIEW
#include "display_curves.glsl"
#include "coastal_surface.glsl"
layout(set = 1, binding = 0, rgba32f) uniform image2D viewAverage;
layout(set = 1, binding = 9, rgba16f) uniform writeonly image2D viewDisplay;
#else
layout(set = 1, binding = 0,  rgba32f) uniform writeonly image2D uRawRadiance;
layout(set = 1, binding = 1,  rgba16f) uniform writeonly image2D uAlbedo;
layout(set = 1, binding = 2,  rgba32f) uniform writeonly image2D uNormalDepth;
layout(set = 1, binding = 3,  rgba32f) uniform writeonly image2D uMotionId;
layout(set = 1, binding = 17, rgba32f) uniform writeonly image2D uSpecRaw;
#endif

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

// Proposal samples the real HDRI; the concentrated cone does not add another light.
float originalEnvironmentPdf(vec3 direction) {
    const float coneProb = 0.82;
    float c = uSettings.envMapParams.z;
    bool inCone = dot(direction, normalize(uSettings.sunDirIntensity.xyz)) >= c;
    return (1.0 - coneProb) / (4.0 * PI) + (inCone ? coneProb / (TWO_PI * (1.0 - c)) : 0.0);
}
vec3 sampleOriginalEnvironment(inout uint seed) {
    bool cone = rand01(seed) < 0.82;
    vec2 u = rand02(seed);
    float c = cone ? mix(uSettings.envMapParams.z, 1.0, u.x) : (2.0 * u.x - 1.0);
    float w = sqrt(max(0.0, 1.0 - c * c));
    float phi = TWO_PI * u.y;
    vec3 axis = normalize(uSettings.sunDirIntensity.xyz);
    vec3 b, t;
    buildONB(axis, t, b);
    return normalize(axis * c + t * (w * cos(phi)) + b * (w * sin(phi)));
}
const float ENV_UNIFORM_WEIGHT = 0.03;
int envImportanceRootLod(ivec2 dim, out ivec2 outRootDim) {
    int maxMip = int(uSettings.envMapParams.w) - 1;
    outRootDim = dim;
    if (maxMip < 1 || any(lessThanEqual(dim, ivec2(0)))) return -1;
    int rootLod = 0;
    while (rootLod < maxMip &&
           (((dim.x >> rootLod) & 1) == 0) &&
           (((dim.y >> rootLod) & 1) == 0) &&
           (((dim.x >> rootLod) * (dim.y >> rootLod)) > 2)) {
        ++rootLod;
    }
    outRootDim = dim >> rootLod;
    if (rootLod < 1 || outRootDim.x <= 0 || outRootDim.y <= 0 || (outRootDim.x * outRootDim.y) > 64) return -1;
    return rootLod;
}
vec4 envCellMass(ivec2 child, int lod) {
    ivec2 dim = textureSize(uEnvMap, lod);
    vec4 w = vec4(max(0.0, texelFetch(uEnvMap, child, lod).a), 0.0, 0.0, 0.0);
    if (child.x + 1 < dim.x) w.y = max(0.0, texelFetch(uEnvMap, child + ivec2(1, 0), lod).a);
    if (child.y + 1 < dim.y) {
        w.z = max(0.0, texelFetch(uEnvMap, child + ivec2(0, 1), lod).a);
        if (child.x + 1 < dim.x) w.w = max(0.0, texelFetch(uEnvMap, child + ivec2(1, 1), lod).a);
    }
    if (dot(w, vec4(1.0)) <= 0.0)
        w = vec4(1.0, float(child.x + 1 < dim.x), float(child.y + 1 < dim.y),
                 float(child.x + 1 < dim.x && child.y + 1 < dim.y));
    return w;
}
vec3 envRotate(vec3 d, float angle) {
    float c = cos(angle), s = sin(angle);
    return vec3(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
}
float authoredEnvironmentPdf(vec3 d) {
    ivec2 dim = textureSize(uEnvMap, 0);
    ivec2 rootDim;
    int rootLod = envImportanceRootLod(dim, rootDim);
    if (rootLod < 0) return originalEnvironmentPdf(d);
    vec3 q = envRotate(d, uSettings.envMapParams.y);
    vec2 uv = vec2(fract(atan(-q.z, q.x) / TWO_PI + 0.5),
                   acos(clamp(q.y, -1.0, 1.0)) / PI);
    ivec2 pix = clamp(ivec2(uv * vec2(dim)), ivec2(0), dim - 1);
    float rootSum = 0.0;
    for (int ry = 0; ry < rootDim.y; ++ry)
        for (int rx = 0; rx < rootDim.x; ++rx)
            rootSum += max(0.0, texelFetch(uEnvMap, ivec2(rx, ry), rootLod).a);
    if (rootSum <= 0.0) return originalEnvironmentPdf(d);
    ivec2 rootCell = clamp(pix >> rootLod, ivec2(0), rootDim - 1);
    float pmf = max(0.0, texelFetch(uEnvMap, rootCell, rootLod).a) / rootSum;
    for (int l = rootLod - 1; l >= 0; --l) {
        ivec2 target = pix >> l;
        ivec2 child = (target >> 1) << 1;
        vec4 w = envCellMass(child, l);
        ivec2 offset = target - child;
        pmf *= w[offset.x + 2 * offset.y] / dot(w, vec4(1.0));
        if (pmf == 0.0) break;
    }
    float step = PI / float(dim.y);
    float area = (TWO_PI / float(dim.x)) * 2.0 * sin((float(pix.y) + 0.5) * step) * sin(0.5 * step);
    return (1.0 - ENV_UNIFORM_WEIGHT) * pmf / area + ENV_UNIFORM_WEIGHT / (4.0 * PI);
}
vec3 sampleAuthoredEnvironment(inout uint seed) {
    ivec2 dim = textureSize(uEnvMap, 0);
    ivec2 rootDim;
    int rootLod = envImportanceRootLod(dim, rootDim);
    if (rootLod < 0) return sampleOriginalEnvironment(seed);
    float y, phi;
    if (rand01(seed) < ENV_UNIFORM_WEIGHT) {
        vec2 u = rand02(seed);
        y = 2.0 * u.x - 1.0; phi = TWO_PI * (u.y - 0.5);
    } else {
        float rootSum = 0.0;
        for (int ry = 0; ry < rootDim.y; ++ry)
            for (int rx = 0; rx < rootDim.x; ++rx)
                rootSum += max(0.0, texelFetch(uEnvMap, ivec2(rx, ry), rootLod).a);
        if (rootSum <= 0.0) return sampleOriginalEnvironment(seed);
        ivec2 cell = ivec2(0);
        float rxVal = rand01(seed) * rootSum;
        bool picked = false;
        for (int ry = 0; ry < rootDim.y && !picked; ++ry) {
            for (int rx = 0; rx < rootDim.x; ++rx) {
                float rw = max(0.0, texelFetch(uEnvMap, ivec2(rx, ry), rootLod).a);
                if (rw > 0.0) cell = ivec2(rx, ry);
                if (rxVal < rw) { cell = ivec2(rx, ry); picked = true; break; }
                rxVal -= rw;
            }
        }
        for (int l = rootLod - 1; l >= 0; --l) {
            cell *= 2;
            vec4 w = envCellMass(cell, l);
            float x = rand01(seed) * dot(w, vec4(1.0));
            int i = 3;
            for (int j = 0; j < 4; ++j) if (w[j] > 0.0) i = j;
            for (int j = 0; j < 4; ++j) {
                if (x < w[j]) { i = j; break; }
                x -= w[j];
            }
            cell += ivec2(i & 1, i >> 1);
        }
        vec2 u = clamp(rand02(seed), vec2(1e-4), vec2(1.0 - 1e-4));
        float step = PI / float(dim.y);
        y = mix(cos(float(cell.y) * step), cos(float(cell.y + 1) * step), u.y);
        phi = TWO_PI * ((float(cell.x) + u.x) / float(dim.x) - 0.5);
    }
    float r = sqrt(max(0.0, 1.0 - y * y));
    return envRotate(vec3(r * cos(phi), y, -r * sin(phi)), -uSettings.envMapParams.y);
}

// REFERENCE UNBIASED MULTI-SAMPLE MODE (!useRestirDI)
void main() {
    ivec2 px = ivec2(gl_GlobalInvocationID.xy);
    if (px.x >= int(uSettings.width) || px.y >= int(uSettings.height)) return;

    uint seed = uint(px.x) * 1973u + uint(px.y) * 9277u + uSettings.frameIndex * 26699u + 17u;
    pcgHash(seed);

    vec3 sumRadiance = vec3(0.0);
    vec3 outAlbedo = vec3(1.0);
    vec4 outNormalDepth = vec4(0.0, 1.0, 0.0, 1000.0);
    vec4 outMotionId = vec4(0.0);

    uint spp = max(1u, uSettings.spp);
    for (uint s = 0u; s < spp; ++s) {
        uint sampleIdx = (uSettings.accumFrameCount - 1u) * spp + s;
        vec3 ro, rd; vec2 uv;
        generatePrimaryCameraRay(px, sampleIdx, seed, ro, rd, uv);

        float dispShift = 0.0;
        vec3 dispMask = vec3(1.0);
        bool dispApplied = false;
        if ((uSettings.flags & RF_DISPERSION) != 0u) {
            uint ch = (sampleIdx + (pcgHash(seed) % 3u)) % 3u;
            if (ch == 0u)      { dispShift = -0.35; dispMask = vec3(2.4, 0.6, 0.0); }
            else if (ch == 1u) { dispShift =  0.00; dispMask = vec3(0.6, 1.8, 0.6); }
            else               { dispShift =  0.38; dispMask = vec3(0.0, 0.6, 2.4); }
        }

        vec3 pathRadiance = vec3(0.0);
        vec3 throughput = vec3(1.0);
        vec3 mediumSigma = vec3(0.0);
        bool inMedium = false;
        bool inSSS = false;
        vec3 sssAlbedo = vec3(0.8);
        float sssSigmaT = 9.0;
        bool lastWasDelta = true;
        float lastBsdfPdf = 1.0;

        bool authoredDome = uSettings.envMapParams.x > 0.0 && uSettings.envMapParams.z > 0.0;
        bool previousEnvNee = false;
        uint maxSteps = uSettings.maxBounces + 6u;
        for (uint bounce = 0u; bounce <= maxSteps; ++bounce) {
            HitSurface hit = traceRayQueryStochastic(ro, rd, 0.0012, 14000.0, (bounce == 0u) ? 0x08u : 0x01u, seed);

            if (inSSS && hit.hit) {
                float tScatter = -log(max(1e-5, 1.0 - rand01(seed))) / sssSigmaT;
                if (tScatter < hit.t) {
                    ro = ro + rd * tScatter;
                    rd = sampleHGDir(rd, 0.25, rand02(seed));
                    throughput *= sssAlbedo;
                    if (bounce >= 4u) {
                        float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.96);
                        if (rand01(seed) > pRR) break;
                        throughput /= pRR;
                    }
                    continue;
                }
                inSSS = false;
                vec3 outN = hit.frontFace ? hit.geomN : -hit.geomN;
                ro = hit.pos + outN * 0.002;
                vec3 t0, b0; buildONB(outN, t0, b0);
                vec2 xi = rand02(seed);
                float phi = TWO_PI * xi.x;
                float cosT = sqrt(xi.y);
                float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
                rd = normalize(t0 * (sinT * cos(phi)) + b0 * (sinT * sin(phi)) + outN * cosT);
                lastWasDelta = true;
                continue;
            }

            if (inMedium && hit.hit) throughput *= exp(-mediumSigma * hit.t);

            if (bounce == 0u) {
                float dist = hit.hit ? hit.t : 32.0;
                pathRadiance += throughput * integrateVolumetrics(px, ro, rd, dist, seed);
                if (hit.hit) {
                    throughput *= computeFogTransmittance(ro, rd, hit.t);
                }
            }

            if (!hit.hit) {
                vec3 skyRad = evalSkyAtmosphere(rd, false);
                vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
                if(bounce==0u && uSettings.envMapParams.z< -1.5 && dot(rd,sunDir)<SUN_COS_RADIUS)
                    skyRad=visibleMarineSky(rd,coastalSky(rd,sunDir));
                if (dot(rd, sunDir) >= SUN_COS_RADIUS) {
                    vec3 sunDiskOnly = evalSkyAtmosphere(rd, true) - skyRad;
                    if (lastWasDelta) skyRad += sunDiskOnly;
                    else skyRad += sunDiskOnly * powerHeuristic(lastBsdfPdf, 1.0 / SUN_SOLID_ANGLE);
                }
                float wEnv = (authoredDome && previousEnvNee && !lastWasDelta)
                    ? powerHeuristic(lastBsdfPdf, authoredEnvironmentPdf(rd)) : 1.0;
                pathRadiance += throughput * skyRad * wEnv;
                if (bounce == 0u && s == 0u) {
                    outAlbedo = vec3(1.0);
                    outNormalDepth = vec4(-rd, 20000.0);
                    vec4 prevClip = uCam.prevViewProj * vec4(uCam.prevPosition.xyz + rd * 20000.0, 1.0);
                    vec2 skyMv = (prevClip.w > 1e-4) ? (uv - ((prevClip.xy / prevClip.w) * 0.5 + 0.5)) : vec2(2.0);
                    outMotionId = vec4(skyMv, 0.0, 0.0);
                }
                break;
            }

            MaterialGPU mat = materials[hit.materialId];
            vec3 V = -rd;
            SurfaceSample surf = resolveSurface(mat, hit, V);
#ifdef AGENT_VIEW
            if(bounce==0u) applyCoastalSurfaceRealism(mat,hit,V,surf);
#endif

            if (bounce == 0u && s == 0u) {
                outAlbedo = vec3(1.0);
                outNormalDepth = vec4(surf.normal, hit.t);
                vec4 prevClip = uCam.prevViewProj * vec4(hit.prevWorldPos, 1.0);
                vec2 mv = (prevClip.w > 1e-4) ? (uv - ((prevClip.xy / prevClip.w) * 0.5 + 0.5)) : vec2(2.0);
                outMotionId = vec4(mv, float(hit.entityId), packPrimaryHitMeta(hit.materialId, hit.frontFace));
            }

            if ((mat.gltfAuthored & 2u) != 0u) {
                pathRadiance += throughput * (surf.albedo + surf.emissive);
                break;
            }

            if (length(surf.emissive) > 1e-4 && hit.frontFace) {
                if (lastWasDelta || uSettings.emissiveCount == 0u || uSettings.totalEmissivePower <= 1e-5) {
                    pathRadiance += throughput * surf.emissive;
                } else {
                    float cosL = max(1e-4, dot(hit.geomN, V));
                    float pwr = dot(surf.emissive, vec3(1.0));
                    float lightPdf = (hit.t * hit.t * (pwr / uSettings.totalEmissivePower)) / max(1e-4, cosL);
                    pathRadiance += throughput * surf.emissive * powerHeuristic(lastBsdfPdf, lightPdf);
                }
            }

            vec3 offsetPos = hit.pos + hit.geomN * 0.0018;
            bool isPureDelta = (mat.transmission > 0.5 && surf.roughness < 0.06) || (surf.metallic > 0.9 && surf.roughness < 0.05);
            previousEnvNee = authoredDome && !isPureDelta && mat.transmission < 0.01;
            if (previousEnvNee) {
                vec3 L = sampleAuthoredEnvironment(seed);
                if (dot(surf.normal, L) > 0.0 && dot(hit.geomN, L) > 0.0 && traceShadow(offsetPos, L, 14000.0)) {
                    float bsdfPdf = 0.0;
                    vec3 f = evalOpaqueBSDF(mat, surf, V, L, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                    float envPdf = authoredEnvironmentPdf(L);
                    pathRadiance += throughput * f * evalSkyAtmosphere(L, false) * powerHeuristic(envPdf, bsdfPdf) / envPdf;
                }
            }
            if (!isPureDelta) {
                vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
                if (uSettings.sunDirIntensity.w > 0.01 && sunDir.y > -0.02) {
                    vec3 jitterSun = sampleSunDiskDir(sunDir, rand02(seed));
                    vec3 sunIrradiance = uSettings.sunColorTurbidity.rgb * uSettings.sunDirIntensity.w * cloudSunRay(offsetPos,jitterSun);
                    if (dot(surf.normal, jitterSun) > 0.0 && dot(hit.geomN, jitterSun) > 0.0 && traceShadow(offsetPos, jitterSun, 400.0)) {
                        float bsdfPdf = 0.0;
                        vec3 f = evalOpaqueBSDF(mat, surf, V, jitterSun, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                        pathRadiance += throughput * f * sunIrradiance * powerHeuristic(1.0 / SUN_SOLID_ANGLE, bsdfPdf);
                    } else if (mat.flags > 0.01 && dot(hit.geomN, jitterSun) < 0.0 && traceShadow(hit.pos - hit.geomN * 0.002, jitterSun, 400.0)) {
                        pathRadiance += throughput * thinProjected(surf.albedo,mat.flags,dot(surf.normal,jitterSun),dot(hit.geomN,jitterSun)) * INV_PI * sunIrradiance;
                    }
                }
                if (uSettings.dynamicLightCount > 0u) {
                    uint nDyn = min(uSettings.dynamicLightCount, 128u);
#ifdef AGENT_VIEW
                    // Reference images integrate each in-range light once. A bright
                    // lamp behind a wall cannot starve visible neighbouring lamps.
                    for (uint li=0u;li<nDyn;++li) {
                        vec3 delta=dynamicLights[li].posRadius.xyz-hit.pos;
                        float limit=max(1.0,dynamicLights[li].spotParams.y);
                        if(dot(delta,delta)>=limit*limit || dynamicLights[li].colorIntensity.w<=1e-4)continue;
                        const float inversePdf=1.0;
#else
                    {
                        uint li=(nDyn==1u)?0u:min(nDyn-1u,uint(rand01(seed)*float(nDyn)));
                        float inversePdf=float(nDyn);
#endif
                        vec3 dL; float dDist; vec3 dIrr;
                        if (inversePdf > 0.0 && evalDynamicLightSample(dynamicLights[li], hit.pos, rand02(seed), dL, dDist, dIrr)) {
                            dIrr *= inversePdf;
                            float ng = dot(hit.geomN, dL);
                            float ns = dot(surf.normal, dL);
                            if (ng > 0.0 && ns > 0.0 && traceShadow(offsetPos, dL, max(0.02, dDist - 0.02))) {
                                float bsdfPdf = 0.0;
                                vec3 f = evalOpaqueBSDF(mat, surf, V, dL, surf.normal, hit.tangent, hit.bitangent, bsdfPdf);
                                pathRadiance += throughput * f * dIrr;
                            } else if (mat.flags > 0.01 && ng < 0.0 && traceShadow(hit.pos - hit.geomN * 0.002, dL, max(0.02, dDist - 0.02))) {
                                pathRadiance += throughput * thinProjected(surf.albedo,mat.flags,ns,ng) * INV_PI * dIrr;
                            }
                        }
                    }
                }
                if (uSettings.emissiveCount > 0u && uSettings.totalEmissivePower > 1e-5) {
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
                            pathRadiance += throughput * f * et.emission.rgb * powerHeuristic(lightPdf, bsdfPdf) / max(1e-5, lightPdf);
                        }
                    }
                }
            }

            vec3 nextDir, bsdfWeight; float nextPdf; bool nextIsDelta, didRefract, enteredSSS;
            sampleBSDF(mat, surf, V, hit.geomN, surf.normal, hit.tangent, hit.bitangent,
                       hit.frontFace, dispShift, seed,
                       nextDir, bsdfWeight, nextPdf, nextIsDelta, didRefract, enteredSSS);
            if (!(dot(bsdfWeight, bsdfWeight) >= 1e-8)) break;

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
            lastWasDelta = nextIsDelta;
            lastBsdfPdf = nextPdf;
            if (dot(nextDir, hit.geomN) < 0.0) {
                if (mat.transmission > 0.01) {
                    inMedium = hit.frontFace;
                    mediumSigma = mat.absorptionSigma.rgb;
                }
                ro = hit.pos - hit.geomN * 0.0018;
            } else {
                ro = hit.pos + hit.geomN * 0.0018;
            }
            rd = nextDir;
            if (bounce >= uSettings.maxBounces) break;
            if (bounce >= 3u) {
                float pRR = clamp(max(throughput.r, max(throughput.g, throughput.b)), 0.05, 0.96);
                if (rand01(seed) > pRR) break;
                throughput /= pRR;
            }
        }

        if ((uSettings.flags & RF_OFFLINE_REFERENCE) == 0u) {
            float clampLim = (uSettings.accumFrameCount > 2u)
                ? max(uSettings.fireflyClamp, 800000.0) : uSettings.fireflyClamp;
            float lum = luminance(pathRadiance);
            if (lum > clampLim) pathRadiance *= (clampLim / lum);
        }
        if (isFiniteVec3(pathRadiance)) {
            sumRadiance += pathRadiance;
        }
    }

    vec3 avgRad = sumRadiance / float(spp);
#ifdef AGENT_VIEW
    // First sample completely overwrites the previous request. Only the
    // private linear image feeds the next sample, never the display curve.
    if (uSettings.accumFrameCount > 1u) {
        vec3 prev = imageLoad(viewAverage, px).rgb;
        avgRad = prev + (avgRad - prev) / float(uSettings.accumFrameCount);
    }
    imageStore(viewAverage, px, vec4(avgRad, 1.0));
    vec3 hdr = avgRad * exp2(uSettings.exposureCompensation - uSettings.exposureEV100) / 1.2;
    vec3 display = uSettings.toneMapper == 0u ? toneMapAgX(hdr)
                 : uSettings.toneMapper == 1u ? linearToSRGB(toneMapACES(hdr))
                                              : linearToSRGB(toneMapReinhardPhoto(hdr));
    imageStore(viewDisplay, px, vec4(display, 1.0));
#else
    imageStore(uRawRadiance, px, vec4(avgRad, 100.0));
    imageStore(uSpecRaw,     px, vec4(0.0, 0.0, 0.0, 100.0));
    imageStore(uAlbedo,      px, vec4(outAlbedo, 0.0));
    imageStore(uNormalDepth, px, outNormalDepth);
    imageStore(uMotionId,    px, outMotionId);
#endif
}
