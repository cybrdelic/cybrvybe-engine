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
    p = fract(p * vec2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return fract(p.x * p.y);
}

float skyNoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = skyHash21(i);
    float b = skyHash21(i + vec2(1.0, 0.0));
    float c = skyHash21(i + vec2(0.0, 1.0));
    float d = skyHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

float fbmClouds(vec2 p) {
    float s = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        s += a * skyNoise2(p);
        p = rot * p * 2.07 + vec2(13.1, 7.7);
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
    float skyScale = max(0.05, uSettings.skyExposure) * (max(15000.0, sunLux) * 0.19);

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

    // High-altitude sunlit cirrus & cumulus wisps
    if (rd.y > 0.02) {
        vec2 cloudUV = rd.xz / (rd.y + 0.16) * 0.48 + vec2(uSettings.time * 0.0025, 0.0);
        float density = smoothstep(0.46, 0.78, fbmClouds(cloudUV * 2.1));
        float cloudFade = smoothstep(0.02, 0.24, rd.y);
        float forwardScatter = 0.65 + 0.95 * pow(max(0.0, cosTheta), 5.0);
        vec3 cloudCol = mix(vec3(0.42, 0.49, 0.60), uSettings.sunColorTurbidity.rgb * 1.18, 0.68)
                      * forwardScatter * sunElevFactor * skyScale * 1.15;
        sky = mix(sky, cloudCol, density * cloudFade * mix(0.22, 0.45, warmHaze));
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
