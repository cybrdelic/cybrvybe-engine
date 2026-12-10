// Volumetric fog density, dual-lobe Mie phase & ray-marched scattering (included by pathtrace.comp)

// Fast 3D hash-interpolated value noise + 3-octave drifting wispy fBM for cinematic volumetric fog (0 texture fetches)
float fogHash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float fogNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float n000 = fogHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = fogHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = fogHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = fogHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = fogHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = fogHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = fogHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = fogHash31(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, f.x);
    float nx10 = mix(n010, n110, f.x);
    float nx01 = mix(n001, n101, f.x);
    float nx11 = mix(n011, n111, f.x);
    return mix(mix(nx00, nx10, f.y), mix(nx01, nx11, f.y), f.z);
}

float fogSampleDensity(vec3 p, float baseDensity, float heightFalloff) {
    // Low rolling smoke bank + wispy courtyard air (domain-warped 3D curl-like tendrils with real clear air pockets)
    float lowBank = exp(-max(0.0, p.y - 0.35) * (heightFalloff * 1.45));
    float upperAir = 0.38 * exp(-max(0.0, p.y - 1.2) * 0.11);
    float h = lowBank + upperAir;

    vec3 wind = vec3(uSettings.time * 0.24, -uSettings.time * 0.04, uSettings.time * 0.14);
    vec3 p0 = p * 0.55 + wind * 0.7;
    // Lightweight 3D domain warp creates genuine swirling smoke eddies instead of flat smooth noise
    vec3 warp = vec3(
        fogNoise3D(p0 + vec3(1.7, 9.2, 3.4)),
        fogNoise3D(p0 + vec3(8.3, 2.8, 6.1)),
        fogNoise3D(p0 + vec3(4.1, 5.6, 9.7))
    ) - 0.5;
    vec3 q = p * vec3(0.58, 0.72, 0.58) + warp * 0.95 + wind;
    float fbm = 0.52 * fogNoise3D(q)
              + 0.31 * fogNoise3D(q * 2.15 - wind * 1.4 + vec3(7.3, 2.1, 4.7))
              + 0.17 * fogNoise3D(q * 4.30 + wind * 2.1 + vec3(13.1, 9.4, 1.8));
    float wisp = smoothstep(0.30, 0.80, fbm);
    float modD = mix(0.025, 2.95, wisp * wisp * sqrt(wisp));
    return baseDensity * h * modD;
}

// Dual-lobe physical aerosol Mie phase function (cosTheta = dot(rd, toLight), +1 = looking toward light, -1 = looking along flashlight)
float phaseFogDualLobe(float cosTheta, float gFwd) {
    float fwd = phaseHG(cosTheta, gFwd);
    float iso = phaseHG(cosTheta, -0.10);
    return mix(iso, fwd, 0.82);
}

vec3 integrateVolumetrics(ivec2 px, vec3 ro, vec3 rd, float maxDist, inout uint rng) {
    if ((uSettings.flags & RF_VOLUMETRIC) == 0u || uSettings.fogParams.x <= 1e-5 || uSettings.fogParams.z <= 1e-5) {
        return vec3(0.0);
    }
    float marchDist = min(maxDist, 32.0);
    if (marchDist < 0.05) return vec3(0.0);

    bool isRealtime = (uSettings.flags & RF_RESTIR_DI) != 0u;
    bool isDlssRR = (uSettings.flags & RF_DLSS_RR) != 0u;
    float density = uSettings.fogParams.x;
    if (isRealtime && density <= 0.0055) {
        return vec3(0.0);
    }
    float heightFalloff = uSettings.fogParams.y;
    float godRayStrength = uSettings.fogParams.z;
    float hgG = uSettings.fogParams.w;

    bool denseFog = (density > 0.012);
    int steps = isRealtime ? (denseFog ? 12 : 2) : 4;

    vec3 sunDir = safeNormalize(uSettings.sunDirIntensity.xyz, vec3(0.0, 1.0, 0.0));
    // Smooth, exposure-safe scattering gain (zero 10x jump at density=0.018, never blows out daylight Sponza to pitch white!)
    float fogLMax = preExposureLMax();
    float sunGain = mix(0.018, 0.052, smoothstep(0.006, 0.055, density));
    vec3 rawSunRad = uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * sunGain);
    float maxSunFogRad = fogLMax * 2.4;
    float sRadL = max(rawSunRad.r, max(rawSunRad.g, rawSunRad.b));
    vec3 sunRadiance = (sRadL > maxSunFogRad) ? (rawSunRad * (maxSunFogRad / sRadL)) : rawSunRad;
    float phase = denseFog ? phaseFogDualLobe(dot(rd, sunDir), max(0.72, hgG)) : phaseHG(dot(rd, sunDir), hgG);
    // Unlit air must stay dark — only a whisper of ambient sky scatter so shadow floors never turn milky grey
    vec3 mistAmbient = denseFog
        ? min(vec3(fogLMax * 0.04),
              uSettings.sunColorTurbidity.rgb * (uSettings.sunDirIntensity.w * 0.00014)
              + evalSkyAtmosphere(vec3(0.0, 0.35, 0.0), false) * 0.008)
        : vec3(0.0);

    vec3 scatter = vec3(0.0);
    if (!isRealtime || density > 0.006) {
        float transmittance = 1.0;
        // Golden-ratio temporally-rotated IGN jitter: silky-smooth volumetric shafts under temporal blending (zero boiling!)
        float ign = fract(52.9829189 * fract(dot(vec2(px), vec2(0.06711056, 0.00583715))));
        float jitter = fract(ign + float(uSettings.frameIndex & 63u) * 0.61803399);

        for (int i = 0; i < steps; ++i) {
            float u0 = float(i) / float(steps);
            float u1 = float(i + 1) / float(steps);
            float t0 = denseFog ? (0.8 + (marchDist - 0.8) * u0 * u0) : (marchDist * u0);
            float t1 = denseFog ? (0.8 + (marchDist - 0.8) * u1 * u1) : (marchDist * u1);
            if (t1 <= t0) continue;
            float dt = t1 - t0;
            float t = mix(t0, t1, jitter);
            vec3 p = ro + rd * t;
            float localSigma = denseFog ? fogSampleDensity(p, density, heightFalloff)
                                        : (density * exp(-max(0.0, p.y) * heightFalloff));
            if (localSigma > 1e-5) {
                float nearFade = denseFog ? smoothstep(1.6, 4.4, t) : 1.0;
                if (traceShadow(p, sunDir, 60.0)) {
                    scatter += transmittance * localSigma * sunRadiance * phase * (godRayStrength * dt * nearFade);
                }
                if (denseFog && p.y < 2.8) {
                    float groundMask = exp(-max(0.0, p.y) * 0.70) * smoothstep(4.5, 11.0, t);
                    scatter += transmittance * localSigma * mistAmbient * (0.28 * godRayStrength * dt * groundMask);
                }
                transmittance *= exp(-localSigma * dt * (denseFog ? 0.75 : 1.0));
            }
        }
    }
    if (maxDist > 32.0 && maxDist < 400.0) {
        float aerialDist = clamp(maxDist - 32.0, 0.0, 140.0);
        float endY = (ro + rd * min(maxDist, 120.0)).y;
        float upperMask = smoothstep(1.0, 14.0, endY);
        float aerialTau = (1.0 - exp(-aerialDist * density * 0.65)) * upperMask;
        vec3 mistSky = evalSkyAtmosphere(normalize(vec3(rd.x, max(0.20, rd.y + 0.14), rd.z)), false);
        scatter += mistSky * vec3(0.68, 0.94, 1.24) * (aerialTau * godRayStrength * 0.18);
    }

    // Multi-Light Volumetrics:
    // Evaluates all contributing dynamic lights when <= 6 (zero 1/N roulette boiling), and stochastically
    // bounds ray work when > 6 lights or offline multi-spp to prevent 200+ shadow-ray/px GPU TDRs.
    if (uSettings.dynamicLightCount > 0u && density > 0.004) {
        uint nDyn = min(uSettings.dynamicLightCount, 24u);
        float vEnd = min(maxDist, denseFog ? 24.0 : 18.0);
        if (vEnd > 0.45) {
            int vSteps = isRealtime ? (denseFog ? 8 : 5) : 4;
            bool onlyHandheld = (nDyn == 1u && dynamicLights[0].dirSpot.w > -1.5 && length(dynamicLights[0].posRadius.xyz - ro) < 1.25);
            float vStart = min(vEnd, onlyHandheld ? 2.0 : 0.40);
            float vSpan = vEnd - vStart;
            if (vSpan > 0.20) {
                // Golden-ratio temporally-rotated IGN jitter for dynamic-light fog (silky-smooth flashlight cones, zero white-noise boiling!)
                float vIgn = fract(52.9829189 * fract(dot(vec2(px) + vec2(17.3, 31.7), vec2(0.06711056, 0.00583715))));
                float vJit = fract(vIgn + float(uSettings.frameIndex & 63u) * 0.61803399);
                float camTrans = 1.0;
                uint nEval = (nDyn <= 6u) ? nDyn : 4u;
                float lightScale = (nDyn <= 6u) ? 1.0 : (float(nDyn) / float(nEval));
                for (int si = 0; si < vSteps; ++si) {
                    float u0 = float(si) / float(vSteps);
                    float u1 = float(si + 1) / float(vSteps);
                    float t0 = vStart + vSpan * u0;
                    float t1 = vStart + vSpan * u1;
                    float vDt = max(0.02, t1 - t0);
                    float t = mix(t0, t1, vJit);
                    vec3 p = ro + rd * t;
                    float localSigma = denseFog ? fogSampleDensity(p, density, heightFalloff) : (density * 0.85);
                    if (localSigma <= 1e-5) continue;

                    for (uint ei = 0u; ei < nEval; ++ei) {
                        uint li = (nDyn <= 6u) ? ei : min(nDyn - 1u, uint(rand01(rng) * float(nDyn)));
                        DynamicLightGPU dl = dynamicLights[li];
                        if (dl.colorIntensity.w <= 1e-4) continue;
                        bool isPoint = (dl.dirSpot.w <= -1.5);
                        if (isPoint && !denseFog) continue;
                        bool isHandheld = (!isPoint && length(dl.posRadius.xyz - ro) < 1.25);
                        float nearRamp = isHandheld ? smoothstep(2.0, 4.6, t) : smoothstep(0.35, 1.25, t);
                        if (nearRamp <= 1e-4) continue;

                        vec3 toL = dl.posRadius.xyz - p;
                        float d2 = dot(toL, toL);
                        float maxR = max(1.0, dl.spotParams.y);
                        if (d2 >= maxR * maxR || d2 < 0.20) continue;
                        float d = sqrt(d2);
                        vec3 L = toL / d;
                        vec3 spotP = isPoint ? vec3(1.0) : evalDynamicSpotProfile(dl, -L);
                        if (dot(spotP, spotP) <= 1e-5) continue;

                        float rr = clamp(d / maxR, 0.0, 1.0);
                        float win = max(0.0, 1.0 - rr * rr * rr * rr);
                        float gAniso = isPoint ? 0.56 : (isHandheld ? 0.42 : 0.72);
                        float ph = denseFog ? phaseFogDualLobe(dot(rd, L), gAniso) : phaseHG(dot(rd, L), 0.35);
                        float lightExt = denseFog ? exp(-d * density * 0.45) : 1.0;
                        float att = (win * win) / (isPoint ? max(0.95, d2 + 0.45) : (isHandheld ? max(4.8, d2 + 2.4) : max(1.8, d2 + 0.8)));
                        float sc = denseFog ? (isPoint ? 0.52 : (isHandheld ? 0.78 : 0.95)) : 0.085;
                        vec3 c = dl.colorIntensity.rgb * spotP * (dl.colorIntensity.w * att * localSigma * ph * camTrans * lightExt * nearRamp * vDt * sc * lightScale);
                        if (luminance(c) > 1e-5 && traceShadowOpaque(p, L, max(0.05, d - 0.05))) {
                            scatter += c;
                        }
                    }
                    camTrans *= exp(-localSigma * vDt * (denseFog ? 0.65 : 0.25));
                }
            }
        }
    }
    return scatter;
}

