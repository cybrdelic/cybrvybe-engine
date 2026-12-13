// Physically-based 8-step Rayleigh + Mie + Ozone atmospheric sky scattering (SI cd/m^2)
#ifndef AETHER_SKY_GLSL
#define AETHER_SKY_GLSL

const float SUN_COS_RADIUS = 0.9999891; // ~0.267 deg solar half-angle
const float SUN_SOLID_ANGLE = 6.794e-5; // 2*PI*(1 - cos(0.267 deg))

vec3 sampleSunDiskDir(vec3 sunDir, vec2 u) {
    vec2 disk = concentricDiskSample(u) * sqrt(max(0.0, 1.0 - SUN_COS_RADIUS * SUN_COS_RADIUS));
    vec3 t, b;
    buildONB(sunDir, t, b);
    return normalize(sunDir + t * disk.x + b * disk.y);
}

float phaseRayleigh(float cosT) {
    return (3.0 / (16.0 * PI)) * (1.0 + cosT * cosT);
}

float phaseHG(float cosT, float g) {
    float g2 = g * g;
    float denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosT);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

float skyHash21(vec2 p) {
    vec2 q = mod(p, 289.0);
    return fract(sin(dot(q, vec2(127.1, 311.7))) * 43758.5453123);
}

float skyNoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    // Quintic C2 smoothstep eliminates derivative kinks / bilinear lattice seams completely
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float a = skyHash21(i);
    float b = skyHash21(i + vec2(1.0, 0.0));
    float c = skyHash21(i + vec2(0.0, 1.0));
    float d = skyHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float fbmClouds(vec2 p) {
    float s = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 5; ++i) {
        s += a * skyNoise2(p);
        p = rot * p * 2.03 + vec2(17.3, 29.1);
        a *= 0.5;
    }
    return s;
}

float raySphereIntersectTop(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - r * r;
    float h = b * b - c;
    if (h < 0.0) return -1.0;
    return -b + sqrt(h);
}

vec3 evalSkyAtmosphere(vec3 rd, bool includeSunDisk) {
    vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
    float sunLux = uSettings.sunDirIntensity.w;

    if (uSettings.envMapParams.x > 0.0) {
        float rot = uSettings.envMapParams.y;
        float c = cos(rot);
        float s = sin(rot);
        vec3 r = vec3(c * rd.x - s * rd.z, rd.y, s * rd.x + c * rd.z);
        float u = fract(atan(-r.z, r.x) / TWO_PI + 0.5);
        float v = clamp(acos(clamp(r.y, -1.0, 1.0)) / PI, 0.001, 0.999);
        float lod = (includeSunDisk || uSettings.envMapParams.z > 0.0) ? 0.0 : 2.0;
        vec3 env = textureLod(uEnvMap, vec2(u, v), lod).rgb * uSettings.envMapParams.x;
        float cosTheta = dot(rd, sunDir);
        if (includeSunDisk && cosTheta >= SUN_COS_RADIUS && sunLux > 0.01 && rd.y > -0.02) {
            float limb = clamp((cosTheta - SUN_COS_RADIUS) / (1.0 - SUN_COS_RADIUS), 0.0, 1.0);
            float limbDark = pow(limb, 0.35);
            vec3 solarDiskRad = uSettings.sunColorTurbidity.rgb * (sunLux * 0.45 / SUN_SOLID_ANGLE) * (0.65 + 0.55 * limbDark);
            env += solarDiskRad;
        }
        return max(vec3(0.0), env);
    }

    // Explicit zero disables the procedural atmosphere. HDRI remains independently controlled.
    if (uSettings.skyExposure <= 0.0 && sunLux <= 0.0) return vec3(0.0);
    float turbidity = clamp(uSettings.sunColorTurbidity.w, 1.0, 8.0);
    // Scale to true physical sky cd/m^2 (~3,500-8,000 nits zenith on a 95k lux clear day)
    float skyScale = max(0.0, uSettings.skyExposure) * (max(15000.0, sunLux) * 0.19);

    // Planetary spherical-shell constants (meters)
    const float R_EARTH = 6360000.0;
    const float R_ATMO  = 6420000.0;
    const float H_RAY   = 8000.0;
    const float H_MIE   = 1200.0;

    const vec3 betaR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
    const vec3 betaO = vec3(0.65e-6, 1.88e-6, 0.085e-6); // Ozone Chappuis zenith depth
    float mieFactor = 21.0e-6 * (0.45 + 0.55 * turbidity);
    const vec3 betaM = vec3(mieFactor);

    vec3 viewDir = rd;
    // Reflect below-horizon rays gently onto distant aerial ground bounce so arch openings stay seamless
    float horizonFade = smoothstep(-0.08, 0.05, viewDir.y);
    if (viewDir.y < 0.01) {
        viewDir = normalize(vec3(viewDir.x, max(0.01, abs(viewDir.y) * 0.25), viewDir.z));
    }

    vec3 ro = vec3(0.0, R_EARTH + 80.0, 0.0);
    float tMax = raySphereIntersectTop(ro, viewDir, R_ATMO);
    tMax = max(1000.0, min(tMax, 140000.0));

    const int STEPS = 8;
    float dt = tMax / float(STEPS);
    float odR = 0.0;
    float odM = 0.0;
    float odO = 0.0;
    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);

    float cosTheta = dot(viewDir, sunDir);
    float pr = phaseRayleigh(cosTheta);
    float pm = phaseHG(cosTheta, 0.76);

    for (int i = 0; i < STEPS; ++i) {
        vec3 p = ro + viewDir * ((float(i) + 0.5) * dt);
        float alt = max(0.0, length(p) - R_EARTH);
        float dR = exp(-alt / H_RAY) * dt;
        float dM = exp(-alt / H_MIE) * dt;
        float dO = max(0.0, 1.0 - abs(alt - 25000.0) / 15000.0) * dt * 0.4;
        odR += dR;
        odM += dM;
        odO += dO;

        // Analytic sun optical depth approximation (2-step Chapman-like)
        float sunElev = max(0.03, sunDir.y + 0.04);
        float odSunR = exp(-alt / H_RAY) * (H_RAY / sunElev);
        float odSunM = exp(-alt / H_MIE) * (H_MIE / sunElev);
        float odSunO = exp(-max(0.0, abs(alt - 25000.0)) / 15000.0) * (15000.0 / sunElev) * 0.25;

        vec3 tau = betaR * (odR + odSunR) + betaM * 1.1 * (odM + odSunM) + betaO * (odO + odSunO);
        vec3 atten = exp(-tau);
        sumR += atten * dR;
        sumM += atten * dM;
    }

    float warmHaze = clamp((turbidity - 2.0) * 0.55, 0.0, 1.0);
    vec3 rayCol = sumR * betaR * pr;
    // Neutralize excessive deep-blue skylight saturation in hazy daylight atmospheres
    rayCol = mix(rayCol, vec3(luminance(rayCol)) * vec3(1.02, 0.99, 0.94), warmHaze * 0.82);
    // Keep clear-sky Rayleigh scatter genuinely cyan-blue even when direct sunlight is warm golden
    vec3 sunTint = mix(vec3(1.0), uSettings.sunColorTurbidity.rgb, mix(0.12, 0.65, warmHaze));
    vec3 sky = sunTint * (rayCol + sumM * betaM * pm) * 20.0 * skyScale;

    // Physically-based atmospheric multiple scattering (cyan-blue on clear days, neutral daylight on hazy limestone)
    float sunElevFactor = clamp(sunDir.y * 1.8 + 0.15, 0.05, 1.0);
    float zenithLift = 1.0 + warmHaze * 0.42 * smoothstep(0.18, 0.92, viewDir.y);
    vec3 msSky = mix(vec3(0.20, 0.68, 1.18), vec3(1.01, 0.98, 0.92), warmHaze)
               * sunElevFactor * skyScale * mix(0.24, 0.29, warmHaze) * zenithLift;
    sky += msSky;

    // Subtle aerial ground bounce near & below horizon
    vec3 horizonHaze = mix(vec3(0.36, 0.78, 1.12), vec3(0.94, 0.90, 0.84), warmHaze) * sunElevFactor * skyScale * 0.34;
    vec3 earthBounce = vec3(0.18, 0.16, 0.14) * sunElevFactor * skyScale * 0.75;
    sky = mix(earthBounce, sky, horizonFade);
    sky = mix(sky, horizonHaze * 0.8 + sky * 0.35, exp(-max(0.0, viewDir.y) * 14.0) * 0.35);

    // Seamless domain-warped sunlit coastal cumulus & high-altitude cirrus
    if (rd.y > 0.015) {
        vec2 cloudUV = rd.xz / (rd.y + 0.22) * 0.68 + vec2(37.2 + uSettings.time * 0.0020, 91.7);
        vec2 warp = vec2(fbmClouds(cloudUV * 0.85 + vec2(5.2, 1.3)), fbmClouds(cloudUV * 0.85 + vec2(-3.7, 8.4))) - 0.5;
        vec2 wUV = cloudUV + warp * 0.55;
        float cShape = fbmClouds(wUV * 1.35);
        float density = smoothstep(0.49, 0.77, cShape);
        vec2 sunStep = normalize(sunDir.xz + vec2(1e-4)) * 0.075;
        float cSun = fbmClouds((wUV + sunStep) * 1.35);
        float selfShadow = clamp(1.0 - smoothstep(0.46, 0.78, cSun) * 0.62, 0.38, 1.0);
        float cloudFade = smoothstep(0.015, 0.20, rd.y) * (1.0 - 0.15 * smoothstep(0.75, 0.98, rd.y));
        float forwardScatter = 0.82 + 0.72 * pow(max(0.0, cosTheta), 4.0);
        vec3 cloudShadowCol = mix(vec3(0.36, 0.44, 0.56), vec3(0.58, 0.58, 0.60), warmHaze);
        vec3 cloudLitCol = uSettings.sunColorTurbidity.rgb * 1.22;
        vec3 cloudCol = mix(cloudShadowCol, cloudLitCol, clamp(selfShadow * 0.80 + 0.20, 0.0, 1.0))
                      * forwardScatter * sunElevFactor * skyScale * 1.12;
        sky = mix(sky, cloudCol, density * cloudFade * mix(0.62, 0.42, warmHaze));
    }

    // Distant Northern Santa Ynez Mountain Range silhouette (coastal daylight turbidity < 3.0; strictly -Z inland horizon)
    if (turbidity < 3.0 && rd.y > -0.02 && rd.y < 0.095 && rd.z < -0.10) {
        float az = atan(rd.x, -rd.z); // 0 = due North (-Z), +-PI/2 = East/West
        float northMask = smoothstep(1.38, 0.72, abs(az));
        if (northMask > 0.001) {
            float ridge = 0.014
                        + 0.022 * (0.5 + 0.5 * sin(az * 4.2 + 0.6))
                        + 0.012 * skyNoise2(vec2(az * 6.5 + 11.3, 2.7))
                        + 0.006 * skyNoise2(vec2(az * 16.0 + 4.1, 7.9))
                        + 0.003 * skyNoise2(vec2(az * 34.0 + 9.2, 13.4));
            float ridgeH = ridge * northMask;
            if (rd.y < ridgeH) {
                float slopeT = clamp(rd.y / max(0.004, ridgeH), 0.0, 1.0);
                float sunSlope = 0.5 + 0.5 * sin(az * 14.0 + sunDir.x * 2.2);
                vec3 mtnBase = mix(vec3(0.11, 0.14, 0.16), vec3(0.24, 0.22, 0.19), slopeT * 0.65 + sunSlope * 0.35);
                vec3 mtnRad = mtnBase * sunElevFactor * skyScale * 0.72;
                // Coastal aerial perspective blends distant mountains softly into atmospheric haze
                vec3 hazeCol = horizonHaze * 0.92;
                float aerial = mix(0.64, 0.48, slopeT);
                vec3 mtnFinal = mix(mtnRad, hazeCol, aerial);
                float edgeAA = smoothstep(ridgeH, ridgeH - 0.0018, rd.y);
                sky = mix(sky, mtnFinal, edgeAA);
            }
        }
    }

    // Limb-darkened physical solar disk
    if (includeSunDisk && cosTheta >= SUN_COS_RADIUS && sunLux > 0.01 && rd.y > -0.02) {
        float limb = clamp((cosTheta - SUN_COS_RADIUS) / (1.0 - SUN_COS_RADIUS), 0.0, 1.0);
        float limbDark = pow(limb, 0.35);
        vec3 solarDiskRad = uSettings.sunColorTurbidity.rgb * (sunLux * 0.45 / SUN_SOLID_ANGLE) * (0.65 + 0.55 * limbDark);
        sky += solarDiskRad;
    }

    return max(vec3(0.0), sky);
}

#endif
