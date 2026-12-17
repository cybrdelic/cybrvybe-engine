// 3D Procedural Micro-Surface PBR Materials & Physical 2D Wave-PDE Dual-Layer Water
#ifndef AETHER_PROCEDURAL_GLSL
#define AETHER_PROCEDURAL_GLSL

#ifndef AETHER_HAS_WATER_WAVE_SAMPLER
#define AETHER_HAS_WATER_WAVE_SAMPLER
layout(set = 1, binding = 43) uniform sampler2DArray uWaterWaveSampler;
#endif

struct SurfaceSample {
    vec3 albedo;
    float roughness;
    float metallic;
    vec3 normal;
    vec3 emissive;
};

float hash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float hash21(vec2 p) {
    vec3 p3 = fract(vec3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float valueNoise2D(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

float valueNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);

    float n000 = hash31(i + vec3(0,0,0));
    float n100 = hash31(i + vec3(1,0,0));
    float n010 = hash31(i + vec3(0,1,0));
    float n110 = hash31(i + vec3(1,1,0));
    float n001 = hash31(i + vec3(0,0,1));
    float n101 = hash31(i + vec3(1,0,1));
    float n011 = hash31(i + vec3(0,1,1));
    float n111 = hash31(i + vec3(1,1,1));

    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

// Analytical value + gradient (vec3(val, dv/dx, dv/dy)) from the exact same 4 lattice hashes as valueNoise2D.
vec3 valueNoise2DGrad(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    vec2 du = 6.0 * f * (1.0 - f);
    float a = hash21(i);
    float b = hash21(i + vec2(1.0, 0.0));
    float c = hash21(i + vec2(0.0, 1.0));
    float d = hash21(i + vec2(1.0, 1.0));
    float k1 = b - a;
    float k2 = c - a;
    float k3 = a - b - c + d;
    return vec3(
        a + k1 * u.x + k2 * u.y + k3 * u.x * u.y,
        du.x * (k1 + k3 * u.y),
        du.y * (k2 + k3 * u.x)
    );
}

// Analytical value + gradient (vec4(val, dv/dx, dv/dy, dv/dz)) from the exact same 8 lattice hashes as valueNoise3D.
vec4 valueNoise3DGrad(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    vec3 du = 6.0 * f * (1.0 - f);
    float a = hash31(i + vec3(0,0,0));
    float b = hash31(i + vec3(1,0,0));
    float c = hash31(i + vec3(0,1,0));
    float d = hash31(i + vec3(1,1,0));
    float e = hash31(i + vec3(0,0,1));
    float g = hash31(i + vec3(1,0,1));
    float h = hash31(i + vec3(0,1,1));
    float k = hash31(i + vec3(1,1,1));
    float k1 = b - a;
    float k2 = c - a;
    float k3 = e - a;
    float k4 = a - b - c + d;
    float k5 = a - c - e + h;
    float k6 = a - b - e + g;
    float k7 = -a + b + c - d + e - g - h + k;
    return vec4(
        a + k1*u.x + k2*u.y + k3*u.z + k4*u.x*u.y + k5*u.y*u.z + k6*u.z*u.x + k7*u.x*u.y*u.z,
        du.x * (k1 + k4*u.y + k6*u.z + k7*u.y*u.z),
        du.y * (k2 + k5*u.z + k4*u.x + k7*u.z*u.x),
        du.z * (k3 + k6*u.x + k5*u.y + k7*u.x*u.y)
    );
}

float fbm3D(vec3 p) {
    float v = 0.0;
    float amp = 0.5;
    for (int i = 0; i < 4; ++i) {
        v += amp * valueNoise3D(p);
        p = p * 2.07 + vec3(13.1, 7.7, 5.3);
        amp *= 0.5;
    }
    return v;
}

float waterHeightField(vec3 p, float t) {
    float h = 0.0;
    h += sin(p.x * 1.9 + p.z * 1.3 + t * 1.35) * 0.008;
    h += sin(p.x * -2.9 + p.z * 2.4 - t * 1.75) * 0.005;
    h += cos(p.x * 4.7 + p.z * -3.8 + t * 2.3) * 0.0025;
    h += sin(p.x * 8.3 - p.z * 7.1 + t * 3.4) * 0.0012;
    h += (fbm3D(vec3(p.x * 1.6 + t * 0.18, 0.0, p.z * 1.6 - t * 0.14)) - 0.5) * 0.009;
    return h;
}

// Sample live World-Anchored 2D GPU Shallow-Water Gravity-Capillary Wave PDE
// Layer 0: 25.6m courtyard window @ 2.5cm texels (uFxSim.waterWorldOrigin.xy)
// Layer 1:  4.4m close-up window @ 4.3mm texels  (uFxSim.waterWorldOrigin.zw)
// ZERO periodic toroidal tiling, ZERO fineRot wrap seams!
void sampleWaterWavePDE(vec2 xz, float camDist, out float outEtaM, out vec2 outSlopeXZ) {
    float coarseSpan = max(2.0, uFxSim.waterSimParams.x);
    float fineSpan   = max(0.5, uFxSim.waterSimParams.y);

    vec2 uv0 = (xz - uFxSim.waterWorldOrigin.xy) / coarseSpan;
    vec2 uv1 = (xz - uFxSim.waterWorldOrigin.zw) / fineSpan;

    float win0 = smoothstep(0.0, 0.04, uv0.x) * smoothstep(1.0, 0.96, uv0.x)
               * smoothstep(0.0, 0.04, uv0.y) * smoothstep(1.0, 0.96, uv0.y)
               * smoothstep(42.0, 4.0, camDist);
    float win1 = smoothstep(0.0, 0.05, uv1.x) * smoothstep(1.0, 0.95, uv1.x)
               * smoothstep(0.0, 0.05, uv1.y) * smoothstep(1.0, 0.95, uv1.y)
               * smoothstep(14.0, 1.6, camDist);

    vec4 w0 = (win0 > 0.005) ? textureLod(uWaterWaveSampler, vec3(uv0, 0.0), 0.0) : vec4(0.0);
    vec4 w1 = (win1 > 0.005) ? textureLod(uWaterWaveSampler, vec3(uv1, 1.0), 0.0) : vec4(0.0);
    if (any(isnan(w0)) || any(isinf(w0))) w0 = vec4(0.0);
    if (any(isnan(w1)) || any(isinf(w1))) w1 = vec4(0.0);

    outEtaM = (w0.x * win0 + w1.x * win1 * 0.82) * 0.001;
    outSlopeXZ = w0.zw * (win0 * 1.30) + w1.zw * (win1 * 1.44);
    float sMag = length(outSlopeXZ);
    if (sMag > 0.28) outSlopeXZ *= (0.28 / sMag);
}

// Physical Wave-PDE focal curvature caustics: -div(grad(eta)) evaluated at Snell back-projected water entry point
vec3 evalWavePdeCausticsRGB(vec2 bedXZ, vec3 lightDir, float waterDepthM) {
    if (waterDepthM <= 0.00015) return vec3(1.0);
    float fineSpan   = max(0.5, uFxSim.waterSimParams.y);
    float coarseSpan = max(2.0, uFxSim.waterSimParams.x);

    vec3 inc = -normalize(lightDir);
    vec3 refrG = refract(inc, vec3(0.0, 1.0, 0.0), 1.0 / 1.333);
    vec2 baseSurfXZ = bedXZ - refrG.xz * (waterDepthM / max(0.25, abs(refrG.y)));
    vec2 dispDir = (dot(inc.xz, inc.xz) > 1e-5) ? normalize(inc.xz) : vec2(0.707, 0.707);
    float dispM = clamp(waterDepthM * 0.16, 0.0004, 0.0045);

    vec2 uv0Base = (baseSurfXZ - uFxSim.waterWorldOrigin.xy) / coarseSpan;
    float win0 = smoothstep(0.0, 0.04, uv0Base.x) * smoothstep(1.0, 0.96, uv0Base.x)
               * smoothstep(0.0, 0.04, uv0Base.y) * smoothstep(1.0, 0.96, uv0Base.y);
    if (win0 <= 0.005) return vec3(1.0);

    vec2 uv1Base = (baseSurfXZ - uFxSim.waterWorldOrigin.zw) / fineSpan;
    float win1 = smoothstep(0.0, 0.05, uv1Base.x) * smoothstep(1.0, 0.95, uv1Base.x)
               * smoothstep(0.0, 0.05, uv1Base.y) * smoothstep(1.0, 0.95, uv1Base.y);

    const float chShift[3] = float[3](-1.0, 0.0, 1.0);
    vec3 focusRGB = vec3(1.0);
    float epsF = fineSpan   / 512.0;
    float epsC = coarseSpan / 512.0;
    float focalDist = clamp(waterDepthM * 18.0, 0.03, 0.65);
    float shoalDamp = smoothstep(0.00025, 0.0024, waterDepthM);

    for (int c = 0; c < 3; ++c) {
        vec2 sxz = baseSurfXZ + dispDir * (chShift[c] * dispM);
        vec2 uvC = (sxz - uFxSim.waterWorldOrigin.xy) / coarseSpan;
        vec2 duC = vec2(epsC / coarseSpan);
        float dCdx = (textureLod(uWaterWaveSampler, vec3(uvC + vec2(duC.x, 0.0), 0.0), 0.0).z
                    - textureLod(uWaterWaveSampler, vec3(uvC - vec2(duC.x, 0.0), 0.0), 0.0).z) / (2.0 * epsC);
        float dCdz = (textureLod(uWaterWaveSampler, vec3(uvC + vec2(0.0, duC.y), 0.0), 0.0).w
                    - textureLod(uWaterWaveSampler, vec3(uvC - vec2(0.0, duC.y), 0.0), 0.0).w) / (2.0 * epsC);

        float dFdx = 0.0, dFdz = 0.0;
        if (win1 > 0.01) {
            vec2 uvF = (sxz - uFxSim.waterWorldOrigin.zw) / fineSpan;
            vec2 duF = vec2(epsF / fineSpan);
            dFdx = (textureLod(uWaterWaveSampler, vec3(uvF + vec2(duF.x, 0.0), 1.0), 0.0).z
                  - textureLod(uWaterWaveSampler, vec3(uvF - vec2(duF.x, 0.0), 1.0), 0.0).z) / (2.0 * epsF);
            dFdz = (textureLod(uWaterWaveSampler, vec3(uvF + vec2(0.0, duF.y), 1.0), 0.0).w
                  - textureLod(uWaterWaveSampler, vec3(uvF - vec2(0.0, duF.y), 1.0), 0.0).w) / (2.0 * epsF);
        }

        float curvature = (-(dFdx + dFdz) * (0.64 * win1) - (dCdx + dCdz) * (0.86 * win0)) * shoalDamp;
        float jac = 1.0 - clamp(focalDist * curvature, -0.75, 0.68);
        focusRGB[c] = clamp(1.0 / max(0.32, jac), 0.42, 2.95);
    }
    return focusRGB;
}

// Sample Layer 2 (25.6m world-anchored GPU Shallow-Water Runoff + Hardware-TLAS Bed/Roof State + Fire Evaporation)
// Evaluates per-corner overhead-shelter & obstacle indicators across the 2x2 texel quad BEFORE bilinear blending
// -> zero phantom z_bed height averaging AND zero 2.5cm square sawtooth staircases under cars & balcony eaves!
bool sampleLayer2WaterState(vec3 worldPos, out float outHmm, out float outUnderSlabFrac, out float outObsFrac, out float outRoofExp, out float outWinW) {
    float coarseSpan = max(2.0, uFxSim.waterSimParams.x);
    vec2 uv2 = (worldPos.xz - uFxSim.waterWorldOrigin.xy) / coarseSpan;
    outWinW = smoothstep(0.0, 0.035, uv2.x) * smoothstep(1.0, 0.965, uv2.x)
            * smoothstep(0.0, 0.035, uv2.y) * smoothstep(1.0, 0.965, uv2.y);
    if (outWinW <= 0.001) {
        outHmm = 0.0; outUnderSlabFrac = 0.0; outObsFrac = 0.0; outRoofExp = 1.0;
        return false;
    }
    ivec2 res2 = textureSize(uWaterWaveSampler, 0).xy;
    vec2 fpos = uv2 * vec2(res2) - 0.5;
    ivec2 i0 = clamp(ivec2(floor(fpos)), ivec2(0), res2 - 1);
    ivec2 i1 = clamp(i0 + ivec2(1, 1),   ivec2(0), res2 - 1);
    vec2 f = clamp(fpos - floor(fpos), vec2(0.0), vec2(1.0));

    vec4 s00 = texelFetch(uWaterWaveSampler, ivec3(i0.x, i0.y, 2), 0);
    vec4 s10 = texelFetch(uWaterWaveSampler, ivec3(i1.x, i0.y, 2), 0);
    vec4 s01 = texelFetch(uWaterWaveSampler, ivec3(i0.x, i1.y, 2), 0);
    vec4 s11 = texelFetch(uWaterWaveSampler, ivec3(i1.x, i1.y, 2), 0);

    // 3-state vertical separation:
    //   dz <= 0.22: same ground/surface measured by Layer 2
    //   0.22 < dz < 1.80: low prop / vehicle chassis occluding Layer 2's top-down ray (hand off smoothly to continuous street runoff!)
    //   dz >= 1.80: genuine elevated architectural roof / colonnade ceiling (dry indoor shelter!)
    float dz00 = s00.g - worldPos.y;
    float dz10 = s10.g - worldPos.y;
    float dz01 = s01.g - worldPos.y;
    float dz11 = s11.g - worldPos.y;

    float u00 = (dz00 >= 1.80) ? 1.0 : 0.0;
    float u10 = (dz10 >= 1.80) ? 1.0 : 0.0;
    float u01 = (dz01 >= 1.80) ? 1.0 : 0.0;
    float u11 = (dz11 >= 1.80) ? 1.0 : 0.0;
    outUnderSlabFrac = mix(mix(u00, u10, f.x), mix(u01, u11, f.x), f.y);

    float lp00 = (dz00 > 0.22 && dz00 < 1.80) ? 1.0 : 0.0;
    float lp10 = (dz10 > 0.22 && dz10 < 1.80) ? 1.0 : 0.0;
    float lp01 = (dz01 > 0.22 && dz01 < 1.80) ? 1.0 : 0.0;
    float lp11 = (dz11 > 0.22 && dz11 < 1.80) ? 1.0 : 0.0;
    float lowPropFrac = mix(mix(lp00, lp10, f.x), mix(lp01, lp11, f.x), f.y);

    float o00 = (s00.b < -0.25 && lp00 < 0.5) ? 1.0 : 0.0;
    float o10 = (s10.b < -0.25 && lp10 < 0.5) ? 1.0 : 0.0;
    float o01 = (s01.b < -0.25 && lp01 < 0.5) ? 1.0 : 0.0;
    float o11 = (s11.b < -0.25 && lp11 < 0.5) ? 1.0 : 0.0;
    outObsFrac = mix(mix(o00, o10, f.x), mix(o01, o11, f.x), f.y);

    // Bilinearly blend standing water depth ONLY across texels that actually sampled this ground plane
    float w00 = (1.0 - u00) * (1.0 - lp00) * (1.0 - o00) * (1.0 - f.x) * (1.0 - f.y);
    float w10 = (1.0 - u10) * (1.0 - lp10) * (1.0 - o10) * f.x         * (1.0 - f.y);
    float w01 = (1.0 - u01) * (1.0 - lp01) * (1.0 - o01) * (1.0 - f.x) * f.y;
    float w11 = (1.0 - u11) * (1.0 - lp11) * (1.0 - o11) * f.x         * f.y;
    float wSum = w00 + w10 + w01 + w11;
    outHmm     = (wSum > 1e-4) ? max(0.0, (s00.r * w00 + s10.r * w10 + s01.r * w01 + s11.r * w11) / wSum) : 0.0;
    outRoofExp = (wSum > 1e-4) ? clamp((s00.a * w00 + s10.a * w10 + s01.a * w01 + s11.a * w11) / wSum, 0.0, 1.0) : 1.0;
    // Smoothly fade Layer-2 override to 0 under low vehicle bodies so continuous street runoff governs with zero rectangular car cutout!
    outWinW *= (1.0 - smoothstep(0.02, 0.85, lowPropFrac));
    return true;
}

// True 3D Steepest-Descent Gravity-Tangent Rivulet Field + Convex Meniscus Normal Gradient (R-W4)!
void evalGravityTangentRivulets3D(vec3 worldPos, vec3 geomN, float rainEff, float wetness, float camDist,
                                  out float outRivuletMask, out vec3 outMeniscusGrad3D) {
    outRivuletMask = 0.0;
    outMeniscusGrad3D = vec3(0.0);
    if (rainEff <= 0.015 || wetness <= 1e-3 || camDist > 26.0) return;

    // Active on vertical walls/columns AND sloped car windshields, hoods & fenders (-0.12 < Ny < 0.965)!
    float slopeActive = smoothstep(-0.14, 0.12, geomN.y) * (1.0 - smoothstep(0.86, 0.975, geomN.y));
    if (slopeActive <= 0.005) return;

    const vec3 gVec = vec3(0.0, -1.0, 0.0);
    vec3 gTang = gVec - geomN * dot(gVec, geomN);
    float gLen = length(gTang);
    if (gLen <= 1e-4) return;
    vec3 tDown   = gTang / gLen; // exact 3D steepest-descent downhill flow vector on ANY surface orientation!
    vec3 bAcross = normalize(cross(geomN, tDown));

    float uAcross = dot(worldPos, bAcross);
    float vDown   = dot(worldPos, tDown);
    // Flow speed scales physically with tangential gravity component sin(theta) = gLen!
    float flowSpeed = (0.85 + 1.05 * gLen) * uSettings.time;

    float meander0 = (valueNoise2D(vec2(uAcross * 5.2, vDown * 1.4 - flowSpeed * 0.25)) - 0.5) * 0.032;
    float u0 = uAcross + meander0;
    // Single analytical gradient pass replaces 6 valueNoise2D calls (3x fewer hashes + exact meniscus derivative)!
    vec3 sA = valueNoise2DGrad(vec2(u0 * 16.5, vDown * 1.30 - flowSpeed));
    vec3 sB = valueNoise2DGrad(vec2(u0 * 34.0 + 11.3, vDown * 2.35 - flowSpeed * 1.32));
    float sMix = sA.x * 0.62 + sB.x * 0.38;
    float bead0 = smoothstep(0.58, 0.86, sMix);
    if (bead0 <= 1e-4) return;

    float amp = slopeActive * rainEff * wetness * (1.0 - smoothstep(18.0, 26.0, camDist));
    outRivuletMask = clamp(bead0 * amp, 0.0, 1.0);

    // Chain-rule derivative of smoothstep(0.58, 0.86, sMix)
    float tS = clamp((sMix - 0.58) * (1.0 / 0.28), 0.0, 1.0);
    float dSmooth = (6.0 * tS * (1.0 - tS)) * (1.0 / 0.28);
    float dMixDu = sA.y * (16.5 * 0.62) + sB.y * (34.0 * 0.38);
    float dMixDv = sA.z * (1.30 * 0.62) + sB.z * (2.35 * 0.38);
    float hScale = 0.00048 * amp * dSmooth;
    outMeniscusGrad3D = clamp(bAcross * (dMixDu * hScale) + tDown * (dMixDv * hScale * 0.45), vec3(-0.32), vec3(0.32));
}

// Live GPU Layer-2 Shallow-Water Runoff + 2D Wave PDE Heightfield (ZERO albedo heightProxy puddles, ZERO puddles on tilted car hoods!)
void evalStandingWaterFieldEx(vec3 worldPos, vec3 geomN, float skyExposed,
                              out float outWaterDepthM, out float outStandingFilm, out float outPorousWet,
                              out float outCoatRough, out vec3 outWaterN, out float outRivulets, out vec3 outMeniscusGrad3D) {
    outWaterDepthM    = 0.0;
    outStandingFilm   = 0.0;
    outPorousWet      = 0.0;
    outCoatRough      = 0.08;
    outWaterN         = geomN;
    outRivulets       = 0.0;
    outMeniscusGrad3D = vec3(0.0);

    float wetness = uSettings.weatherFx.x;
    if (wetness <= 1e-4) return;

    float puddleCov = clamp(uSettings.weatherFx.y, 0.0, 1.0);
    float rainAmt   = clamp(uSettings.weatherFx.z, 0.0, 1.0);
    vec2  pXZ       = worldPos.xz;
    float flatPoolMask = smoothstep(0.88, 0.965, geomN.y);
    float upWetMask    = smoothstep(0.65, 0.94, geomN.y);

    float hMm2, underSlabFrac, obsFrac, roofExp2, win2;
    bool hasL2 = sampleLayer2WaterState(worldPos, hMm2, underSlabFrac, obsFrac, roofExp2, win2);
    float openSlabMask = 1.0;
    if (hasL2 && underSlabFrac > 0.001 && underSlabFrac < 0.999) {
        float dripNoise = (valueNoise2D(pXZ * 5.8 + vec2(1.7, -3.1)) - 0.5) * 0.28;
        openSlabMask = 1.0 - smoothstep(0.22, 0.78, underSlabFrac + dripNoise * underSlabFrac * (1.0 - underSlabFrac) * 4.0);
    } else if (hasL2 && underSlabFrac >= 0.999) {
        openSlabMask = 0.0;
    }

    // Combine local uTLAS skyExposed with Layer 2 storm-cone roofExposure (strictly 0 standing water under balconies/roofs/cars!)
    float effSkyExp = skyExposed;
    if (hasL2) {
        float l2Exp = roofExp2 * openSlabMask;
        effSkyExp = mix(skyExposed, min(skyExposed, max(l2Exp, skyExposed * mix(0.20, 1.0, openSlabMask))), win2);
    }

    float edgeBand = effSkyExp * (1.0 - effSkyExp) * 4.0;
    // Skip 3-octave horizontal basin relief noise on vertical walls / steep surfaces unless inside eave transition band
    float b1 = 0.5, b2 = 0.5, microReliefM = 0.0022;
    if (flatPoolMask > 0.005 || edgeBand > 0.01) {
        b1 = valueNoise2D(pXZ * 0.075 + vec2(0.23, 0.47));
        b2 = valueNoise2D(pXZ * 0.21  + vec2(3.7, -2.1));
        float b3 = (flatPoolMask > 0.005) ? valueNoise2D(pXZ * 0.58 + vec2(-1.4, 4.3)) : 0.5;
        microReliefM = (1.0 - (b1 * 0.62 + b2 * 0.26 + b3 * 0.12)) * 0.0044;
    }

    float organicExp = clamp(effSkyExp + ((b1 - 0.5) * 0.18 + (b2 - 0.5) * 0.12) * edgeBand, 0.0, 1.0);
    float dampGrad   = smoothstep(0.02, 0.72, organicExp);
    float rainEff    = rainAmt * dampGrad;

    // Elevated concrete sidewalks drain cleanly (-3.0mm optical depth),
    // while road asphalt retains natural basin puddles + continuous curb-gutter reflection streams!
    float baseDepthM = 0.0;
    if (flatPoolMask > 0.005) {
        bool isSidewalkSlab = (uSettings.envMapParams.z < -1.5) && (worldPos.y > -0.435) && (worldPos.y < -0.16) && (geomN.y > 0.90);
        float shelterOpen = smoothstep(0.36, 0.80, organicExp);
        float roadAcross  = abs(pXZ.y - (0.18 * pXZ.x + 13.34));
        float gutterSheet = (!isSidewalkSlab && worldPos.y < -0.435)
            ? (smoothstep(2.6, 3.6, roadAcross) * (1.0 - smoothstep(4.5, 5.2, roadAcross)) * 0.0028 * wetness * shelterOpen)
            : 0.0;
        float fallbackDepthM = max(0.0, (mix(-0.0004, 0.0114, puddleCov) * wetness * shelterOpen + gutterSheet) * flatPoolMask - microReliefM);
        baseDepthM = fallbackDepthM;
        if (hasL2) {
            float l2DepthM = hMm2 * 0.001 * openSlabMask * (1.0 - smoothstep(0.45, 0.95, obsFrac)) * flatPoolMask;
            baseDepthM = mix(fallbackDepthM, l2DepthM, win2);
        }
        if (isSidewalkSlab) {
            baseDepthM = max(0.0, baseDepthM - 0.0030);
        }
    }

    float camDist = length(worldPos - uCam.position.xyz);
    float etaM = 0.0;
    vec2 waveSlope = vec2(0.0);
    if (flatPoolMask > 0.01 && baseDepthM > 0.00004) {
        sampleWaterWavePDE(pXZ, camDist, etaM, waveSlope);
    }

    float shoalWave = smoothstep(0.00005, 0.0026, baseDepthM);
    outWaterDepthM  = max(0.0, baseDepthM + etaM * shoalWave) * flatPoolMask;
    outStandingFilm = smoothstep(0.0008, 0.0038, outWaterDepthM);

    // Porous stone/asphalt capillary wetting (wicks gently ~1m inside dry arch borders while keeping deep interiors dry)
    float shelterCapillary = smoothstep(0.02, 0.44, organicExp);
    float shoreDistM = baseDepthM - 0.0001;
    float capillaryShore = smoothstep(-0.0085, 0.0, shoreDistM) * upWetMask * wetness * shelterCapillary;
    outPorousWet = clamp(max(outStandingFilm, max(capillaryShore, wetness * mix(0.04, 0.96, shelterCapillary) * upWetMask)), 0.0, 1.0);
    if (hasL2 && underSlabFrac > 0.65 && skyExposed < 0.05) {
        outPorousWet *= 0.12;
    }

    // True 3D steepest-descent gravity-tangent rivulets + 3D convex meniscus gradient on vertical & sloped surfaces!
    evalGravityTangentRivulets3D(worldPos, geomN, rainEff, wetness, camDist, outRivulets, outMeniscusGrad3D);

    // Astra LOOKDEV_SPEC Directive #3: Physically scaled 65 mm raindrop rings, 0.38s life, 0.028 slope cap!
    // Exact bounding-annulus d2 reject skips sqrt/exp/cos on ~90% of cells with bit-identical output (exp(-(0.013/0.005)^2) < 0.002).
    vec2 rainRippleSlope = vec2(0.0);
    if (outStandingFilm > 0.005 && rainEff > 0.02 && camDist < 22.0) {
        float distAtt = (1.0 - smoothstep(5.0, 22.0, camDist)) * rainEff * smoothstep(0.0004, 0.0025, outWaterDepthM) * smoothstep(0.08, 0.45, organicExp);
        if (distAtt > 0.005) {
            float rt = uSettings.time;
            for (int rl = 0; rl < 2; ++rl) {
                float cellScale = (rl == 0) ? 3.2 : 5.1;
                float invCellScale = (rl == 0) ? (1.0 / 3.2) : (1.0 / 5.1);
                float bandHalfCell = 0.013 * cellScale;
                vec2 g = pXZ * cellScale + vec2(float(rl) * 13.7, float(rl) * 29.3);
                vec2 cid = floor(g);
                vec2 f = fract(g);
                for (int oy = -1; oy <= 1; ++oy) {
                    for (int ox = -1; ox <= 1; ++ox) {
                        vec2 nb = cid + vec2(float(ox), float(oy));
                        float h = hash21(nb + float(rl) * 71.3);
                        float age = fract(rt * (2.35 + 0.55 * h) + h * 11.7);
                        vec2 ctr = vec2(ox, oy) + vec2(0.22 + 0.56 * fract(h * 17.3), 0.22 + 0.56 * fract(h * 31.1));
                        vec2 d = f - ctr;
                        float d2 = dot(d, d);
                        float waveR = age * 0.065 * cellScale;
                        float rMax = waveR + bandHalfCell;
                        float rMin = max(0.0, waveR - bandHalfCell);
                        if (d2 >= rMax * rMax || d2 <= rMin * rMin || d2 < 1e-8) continue;
                        float r = sqrt(d2);
                        float band = (r - waveR) * invCellScale; // meters
                        float env = exp(-(band * band) * (1.0 / (0.005 * 0.005))) * (1.0 - age) * (1.0 - age) * smoothstep(0.0, 0.08, age);
                        if (env > 0.002) {
                            float slopeMag = cos(band * (6.283185 / 0.012)) * env * 0.028 * distAtt;
                            rainRippleSlope += (d / r) * slopeMag;
                        }
                    }
                }
            }
            rainRippleSlope = clamp(rainRippleSlope, vec2(-0.028), vec2(0.028));
        }
    }

    outCoatRough = (outStandingFilm > 0.01)
        ? mix(0.21, 0.085, smoothstep(0.0008, 0.0038, outWaterDepthM))
        : mix(0.32, 0.14, clamp(outRivulets * 1.25, 0.0, 1.0));

    if (outStandingFilm > 0.005) {
        float shoreBand = outStandingFilm * (1.0 - outStandingFilm) * 4.0;
        vec2 menGrad = vec2(0.0);
        if (shoreBand > 0.04) {
            vec2 g1 = valueNoise2DGrad(pXZ * 0.075 + vec2(0.23, 0.47)).yz * (0.075 * 0.62);
            vec2 g2 = valueNoise2DGrad(pXZ * 0.21  + vec2(3.7, -2.1)).yz * (0.21  * 0.26);
            vec2 g3 = valueNoise2DGrad(pXZ * 0.58  + vec2(-1.4, 4.3)).yz * (0.58  * 0.12);
            menGrad = clamp(-(g1 + g2 + g3) * 0.0044, vec2(-0.10), vec2(0.10)) * (0.22 * shoreBand);
            outMeniscusGrad3D = vec3(menGrad.x, 0.0, menGrad.y);
        }
        float depthCalm = smoothstep(0.00020, 0.0024, outWaterDepthM);
        vec2 slope = clamp(waveSlope * depthCalm + rainRippleSlope + menGrad, vec2(-0.32), vec2(0.32));
        outWaterN = normalize(vec3(-slope.x, 1.0, -slope.y));
        if (dot(outWaterN, geomN) < 0.5) outWaterN = normalize(mix(geomN, outWaterN, 0.5));
    } else if (outRivulets > 0.01) {
        vec3 menTang = outMeniscusGrad3D - geomN * dot(outMeniscusGrad3D, geomN);
        outWaterN = normalize(geomN - menTang * 1.35);
    }
}

void evalStandingWaterField(vec3 worldPos, vec3 geomN, float skyExposed, float unusedHeightProxy,
                            out float outWaterDepthM, out float outStandingFilm, out float outPorousWet,
                            out float outCoatRough, out vec3 outWaterN, out float outRivulets) {
    vec3 unusedMen3D;
    evalStandingWaterFieldEx(worldPos, geomN, skyExposed,
                             outWaterDepthM, outStandingFilm, outPorousWet, outCoatRough, outWaterN, outRivulets, unusedMen3D);
}

// Compatibility wrapper used by PathTrace_Spec_RT and DLSS-RR Guides (now outputs true non-zero outMeniscusGrad!)
void evalDynamicWaterSurface(vec3 worldPos, vec3 geomN, float skyExposed, float unusedHeightProxy,
                             out float outPuddle, out float outWetCoat, out float outCoatRough,
                             out vec3 outWaterN, out float outCapHalo, out float outRivulets, out vec2 outMeniscusGrad) {
    float waterDepthM, porousWet;
    vec3 men3D;
    evalStandingWaterFieldEx(worldPos, geomN, skyExposed,
                             waterDepthM, outPuddle, porousWet, outCoatRough, outWaterN, outRivulets, men3D);
    outCapHalo = porousWet;
    outMeniscusGrad = men3D.xz;
    // Standing liquid water, active 3D gravity rivulets, and rain-drenched exposed street props (bins, poles, walls) gain crisp wet sheen!
    float stormFilm = clamp(uSettings.weatherFx.x * uSettings.weatherFx.z, 0.0, 1.0) * smoothstep(0.25, 0.78, skyExposed) * 0.24;
    outWetCoat = clamp(max(outPuddle, max(outRivulets * 0.68, stormFilm)), 0.0, 1.0);
}

// Project 3D height-field gradient onto tangent plane so surface normals never tilt into geometry
void applySurfaceGradientNormal(inout vec3 N, vec3 grad3D, float strength) {
    vec3 surfGrad = grad3D - N * dot(grad3D, N);
    float gLen = length(surfGrad);
    if (gLen > 1.5) {
        surfGrad *= (1.5 / gLen);
    }
    N = normalize(N - surfGrad * strength);
}

// Index-matched porous stone wetting (Lekner-Dorfman internal reflection reduction) + 3D gravity-rivulet meniscus normals
// Diffuse internal return at a water/air boundary (n=1.333). Successive
// returns form a geometric series. The independent specular layer handles
// external Fresnel reflection and the air/film normal.
vec3 coastalPoreColor(vec3 dry,float saturation) {
    vec3 a=clamp(dry,vec3(0),vec3(1));
    const float internal=.473;
    vec3 soaked=a*(1.-internal)/(1.-internal*a);
    return mix(dry,soaked,clamp(saturation,0.,1.));
}

void applyDynamicWetnessAndPuddles(vec3 worldPos, vec3 geomN, float transmission, float skyExposed, inout SurfaceSample surf, out vec4 primaryWater) {
    primaryWater = vec4(0.0);
    float wetness = uSettings.weatherFx.x;
    if (wetness <= 1e-4 || transmission > 0.25) return;

    float upMask = smoothstep(0.72, 0.95, geomN.y);
    float waterDepthM, standingFilm, porousWet, coatRough, rivuletMask;
    vec3 waterN, menGrad3D;
    evalStandingWaterFieldEx(worldPos, geomN, skyExposed,
                             waterDepthM, standingFilm, porousWet, coatRough, waterN, rivuletMask, menGrad3D);

    // Primary surface payload. The G-buffer only publishes it when the
    // emission channels are unused. Encode depth losslessly in metres.
    if (geomN.y > .73 && waterDepthM < .5 && waterDepthM >= 0.)
        primaryWater = vec4(waterN, waterDepthM>0. ? -waterDepthM : -3.);
    else if (geomN.y < .71 && geomN.y > -.14)
        primaryWater = vec4(waterN,-4.-rivuletMask);
    float wallSplash = (1.0 - upMask) * smoothstep(-0.15, 0.35, geomN.y) * smoothstep(1.15, 0.0, worldPos.y)
                     * wetness * smoothstep(0.08, 0.65, skyExposed) * 0.44;
    float totalWet = clamp(max(porousWet, max(wallSplash, rivuletMask * 0.88)), 0.0, 1.0);

    // 1. Tag-aware porous concrete/asphalt darkening (eliminates orange sidewalk tint!)
    bool isSidewalkSlab2 = (uSettings.envMapParams.z < -1.5) && (worldPos.y > -0.435) && (worldPos.y < -0.16) && (geomN.y > 0.90);
    float porosity = (1.0 - surf.metallic) * smoothstep(0.12, 0.46, surf.roughness);
    float poreSat = totalWet * porosity;
    if (poreSat > 0.002) {
        if (isSidewalkSlab2) {
            // Astra Directive #3: Porous wet concrete keeps neutral granular grey (albedo * mix(1, 0.76, poreSat))
            surf.albedo *= mix(1.0, 0.76, poreSat);
        } else {
            vec3 richWet = pow(max(surf.albedo, vec3(1e-4)), vec3(1.36)) * 0.56;
            surf.albedo = uSettings.envMapParams.z < -1.5 ? (surf.albedo * mix(1.0, 0.68, poreSat))
                                                         : mix(surf.albedo, richWet, poreSat);
        }
    }

    // 2. Tag-aware wet substrate roughness (sidewalk stays tactile 0.58-0.74; asphalt 0.44-0.54)
    float dampRough = isSidewalkSlab2
        ? mix(surf.roughness, clamp(0.66, 0.58, 0.74), poreSat)
        : mix(surf.roughness, clamp(surf.roughness * 0.68, 0.44, 0.56), poreSat * (0.60 + 0.40 * upMask));
    dampRough = mix(dampRough, isSidewalkSlab2 ? 0.58 : 0.14, rivuletMask);
    surf.roughness = mix(dampRough, max(isSidewalkSlab2 ? 0.58 : 0.24, dampRough), standingFilm);

    if (rivuletMask > 0.01 && standingFilm < 0.05) {
        applySurfaceGradientNormal(surf.normal, menGrad3D, 1.25);
    }
    if (standingFilm > 0.01) {
        surf.normal = normalize(mix(surf.normal, geomN, standingFilm * 0.25));
    }
}

// Shelter-consistent secondary-bounce porous stone wetting (reads Layer 2 z_bed & roofExposure -> ZERO wet indoor floors in reflections! R-W5)
void applyDynamicWetnessIndirect(vec3 worldPos, vec3 geomN, float transmission, inout SurfaceSample surf) {
    float wetness = uSettings.weatherFx.x;
    if (wetness <= 1e-4 || transmission > 0.25) return;

    float hMm2, underSlabFrac, obsFrac, roofExp2, win2;
    float shelter = 1.0;
    if (sampleLayer2WaterState(worldPos, hMm2, underSlabFrac, obsFrac, roofExp2, win2)) {
        float l2Shelter = (1.0 - smoothstep(0.25, 0.80, underSlabFrac)) * smoothstep(0.05, 0.55, roofExp2);
        shelter = mix(1.0, l2Shelter, win2);
    }
    if (shelter <= 0.005) return;

    float upMask = smoothstep(0.68, 0.94, geomN.y);
    float lowerWall = (1.0 - upMask) * smoothstep(1.4, 0.0, worldPos.y) * 0.24;
    float poreSat = clamp((upMask * 0.78 + lowerWall) * wetness * shelter, 0.0, 1.0)
                  * (1.0 - surf.metallic) * smoothstep(0.12, 0.46, surf.roughness);
    if(uSettings.envMapParams.z < -1.5){
        surf.albedo=coastalPoreColor(surf.albedo,poreSat);
        surf.roughness=mix(surf.roughness,clamp(.70*surf.roughness,.30,.72),poreSat);
        return;
    }
    surf.albedo = pow(max(surf.albedo, vec3(1e-4)), vec3(1.0 + 0.28 * poreSat)) * (1.0 - 0.38 * poreSat);
    surf.roughness = mix(surf.roughness, max(0.28, surf.roughness * 0.68), poreSat);
}

void evaluateProceduralSurface(MaterialGPU mat, vec3 worldPos, vec2 uv, vec3 T, vec3 B, inout SurfaceSample surf) {
    uint ptype = mat.proceduralType;
    if (ptype == 0u) return;

    float scale = max(0.05, mat.proceduralScale);
    vec3 p = worldPos * scale;

    if (ptype == 1u) {
        // 1: Italian Travertine Ashlar Masonry — cut stone blocks + mortar joints + sedimentary veining
        // Triplanar ashlar tile coordinates
        vec3 absN = abs(surf.normal);
        vec2 tileUV;
        if (absN.y > 0.7) {
            tileUV = worldPos.xz * vec2(0.85, 1.35);
        } else if (absN.x > absN.z) {
            tileUV = worldPos.zy * vec2(0.75, 1.45);
        } else {
            tileUV = worldPos.xy * vec2(0.75, 1.45);
        }
        float row = floor(tileUV.y);
        tileUV.x += mod(row, 2.0) * 0.5;
        vec2 blockId = floor(tileUV);
        vec2 fBlock = fract(tileUV);
        float blockRand = hash21(blockId);

        // Subtle recessed mortar bevel at stone seams
        float edgeX = min(fBlock.x, 1.0 - fBlock.x);
        float edgeY = min(fBlock.y, 1.0 - fBlock.y);
        float edgeDist = min(edgeX, edgeY);
        float mortar = 1.0 - smoothstep(0.008, 0.024, edgeDist);

        // Offset strata per stone block so each tile feels individually quarried
        vec3 tp = p + vec3(blockRand * 17.3, blockRand * 5.1, blockRand * 11.7);
        float warp = fbm3D(tp * 0.8);
        float strata = sin(tp.y * 5.2 + tp.x * 1.4 + warp * 5.2) * 0.5 + 0.5;
        float vein = pow(abs(sin(tp.x * 2.2 + tp.z * 1.8 + warp * 4.1)), 10.0);
        float pores = smoothstep(0.78, 0.93, valueNoise3D(tp * 10.5));

        vec3 warmCream = surf.albedo * mix(0.95, 1.08, blockRand) * vec3(1.04, 1.01, 0.97);
        vec3 warmOchre = surf.albedo * mix(0.92, 1.04, blockRand) * vec3(0.84, 0.77, 0.67);
        vec3 darkMineral = surf.albedo * vec3(0.55, 0.50, 0.45);

        surf.albedo = mix(warmOchre, warmCream, strata);
        surf.albedo = mix(surf.albedo, darkMineral, vein * 0.34);
        surf.albedo *= (1.0 - pores * 0.14);
        surf.albedo = mix(surf.albedo, surf.albedo * 0.62, mortar * 0.75);
        surf.roughness = clamp(surf.roughness + (1.0 - strata) * 0.12 + pores * 0.25 + mortar * 0.35, 0.10, 0.92);

        float eps = 0.015;
        float h0 = valueNoise3D(tp * 10.5) * 0.4 + fbm3D(tp * 2.1) * 0.6;
        float hx = valueNoise3D((tp + vec3(eps,0,0)) * 10.5) * 0.4 + fbm3D((tp + vec3(eps,0,0)) * 2.1) * 0.6;
        float hy = valueNoise3D((tp + vec3(0,eps,0)) * 10.5) * 0.4 + fbm3D((tp + vec3(0,eps,0)) * 2.1) * 0.6;
        float hz = valueNoise3D((tp + vec3(0,0,eps)) * 10.5) * 0.4 + fbm3D((tp + vec3(0,0,eps)) * 2.1) * 0.6;
        vec3 grad3D = vec3(hx - h0, hy - h0, hz - h0) / eps;
        applySurfaceGradientNormal(surf.normal, grad3D, 0.022 * mat.normalStrength);
    } else if (ptype == 2u) {
        // 2: Brushed Metal — fine directional brushed grain
        float brush = fbm3D(vec3(uv.x * 85.0 * scale, uv.y * 5.5 * scale, 1.7));
        float fine = valueNoise3D(vec3(uv.x * 110.0 * scale, uv.y * 8.0 * scale, 3.1));
        surf.albedo *= mix(0.93, 1.05, brush);
        surf.roughness = clamp(surf.roughness + (brush - 0.5) * 0.10 + (fine - 0.5) * 0.05, 0.05, 0.75);
        surf.normal = normalize(surf.normal + B * ((fine - 0.5) * 0.012 * mat.normalStrength));
    } else if (ptype == 3u) {
        // 3: Walnut Wood — 3D organic growth rings & wood fibers
        vec3 wp = p * vec3(1.0, 0.35, 1.0);
        float dist = length(wp.xz * vec2(1.0, 1.4)) + fbm3D(wp * 1.4) * 1.35;
        float ring = sin(dist * 14.0) * 0.5 + 0.5;
        float fiber = valueNoise3D(vec3(wp.x * 45.0, wp.y * 5.0, wp.z * 45.0));
        vec3 lightWood = surf.albedo * vec3(1.18, 1.08, 0.94);
        vec3 darkWood = surf.albedo * vec3(0.46, 0.36, 0.28);
        surf.albedo = mix(darkWood, lightWood, pow(ring, 0.75)) * mix(0.90, 1.06, fiber);
        surf.roughness = clamp(surf.roughness + (1.0 - ring) * 0.14, 0.10, 0.85);
    } else if (ptype == 4u) {
        // 4: Architectural Concrete — smooth formwork + fine aggregate
        float macro = fbm3D(p * 0.65);
        float micro = fbm3D(p * 8.5);
        float grain = valueNoise3D(p * 26.0);
        surf.albedo *= mix(0.88, 1.10, macro * 0.65 + micro * 0.35);
        surf.roughness = clamp(surf.roughness + (micro - 0.5) * 0.18 + (grain - 0.5) * 0.08, 0.22, 0.95);

        float eps = 0.02;
        float h0 = micro * 0.6 + grain * 0.4;
        float hx = fbm3D((p + vec3(eps,0,0)) * 8.5) * 0.6 + valueNoise3D((p + vec3(eps,0,0)) * 26.0) * 0.4;
        float hy = fbm3D((p + vec3(0,eps,0)) * 8.5) * 0.6 + valueNoise3D((p + vec3(0,eps,0)) * 26.0) * 0.4;
        float hz = fbm3D((p + vec3(0,0,eps)) * 8.5) * 0.6 + valueNoise3D((p + vec3(0,0,eps)) * 26.0) * 0.4;
        vec3 grad3D = vec3(hx - h0, hy - h0, hz - h0) / eps;
        applySurfaceGradientNormal(surf.normal, grad3D, 0.015 * mat.normalStrength);
    } else if (ptype == 5u) {
        // 5: Smooth Wind-Rippled Water (crystal-clear flowing alpine stream when normalStrength < 0.30; reflecting pool + 2D Wave PDE otherwise)
        float tW = uSettings.time;
        if (mat.normalStrength < 0.30) {
            float camDist = length(worldPos - uCam.position.xyz);
            float nearFade = smoothstep(42.0, 2.5, camDist);
            // Lively crystal-clear Yosemite snowmelt ripples flowing downstream (+X) with crisp sky/sun facets & zero DLSS-RR aliasing
            vec2 flowA = vec2(worldPos.x * 1.45 - tW * 0.85, worldPos.z * 2.10);
            vec2 flowB = vec2(worldPos.x * 3.10 - tW * 1.38 + 3.7, worldPos.z * 3.90 + 1.9);
            vec2 flowC = vec2(worldPos.x * 6.20 - tW * 1.95 - 2.1, worldPos.z * 7.40 - 4.3);
            vec3 gA = valueNoise2DGrad(flowA);
            vec3 gB = valueNoise2DGrad(flowB);
            vec3 gC = (nearFade > 0.05) ? valueNoise2DGrad(flowC) : vec3(0.5, 0.0, 0.0);
            vec2 slopeXZ = gA.yz * 0.48 + gB.yz * (0.34 * (0.35 + 0.65 * nearFade)) + gC.yz * (0.18 * nearFade);
            vec3 grad3D = vec3(slopeXZ.x, 0.0, slopeXZ.y) * max(0.50, mat.proceduralScale);
            applySurfaceGradientNormal(surf.normal, grad3D, clamp(mat.normalStrength, 0.06, 0.28));
        } else {
            float eps = 0.022;
            float h0 = waterHeightField(p, tW) + 0.0032 * sin(worldPos.x * 4.6 + worldPos.z * 3.1 - tW * 1.45) * cos(worldPos.z * 5.3 - worldPos.x * 2.4 + tW * 1.15);
            float hx = waterHeightField(p + vec3(eps, 0.0, 0.0), tW) + 0.0032 * sin((worldPos.x + eps) * 4.6 + worldPos.z * 3.1 - tW * 1.45) * cos(worldPos.z * 5.3 - (worldPos.x + eps) * 2.4 + tW * 1.15);
            float hz = waterHeightField(p + vec3(0.0, 0.0, eps), tW) + 0.0032 * sin(worldPos.x * 4.6 + (worldPos.z + eps) * 3.1 - tW * 1.45) * cos((worldPos.z + eps) * 5.3 - worldPos.x * 2.4 + tW * 1.15);
            vec3 grad3D = vec3(hx - h0, 0.0, hz - h0) * (3.2 / eps);
            if (uFxSim.waterSimParams.x > 1.0) {
                float etaM;
                vec2 pdeSlope;
                sampleWaterWavePDE(worldPos.xz, length(worldPos - uCam.position.xyz), etaM, pdeSlope);
                grad3D.xz += pdeSlope * 1.45;
            }
            applySurfaceGradientNormal(surf.normal, grad3D, max(0.38, mat.normalStrength));
        }
    } else if (ptype == 6u) {
        // 6: Velvet Cloth weave (preserves deep saturated dye)
        float weaveX = sin(uv.x * 180.0 * scale);
        float weaveY = sin(uv.y * 180.0 * scale);
        float weave = 0.5 + 0.5 * (weaveX * weaveY);
        surf.albedo *= mix(0.90, 1.06, weave);
        surf.normal = normalize(surf.normal + (T * weaveX + B * weaveY) * 0.02 * mat.normalStrength);
    } else if (ptype == 7u) {
        // 7: Seamless Studio Cyclorama micro-grain
        float g = valueNoise3D(p * 14.0);
        surf.albedo *= mix(0.96, 1.03, g);
        surf.roughness = clamp(surf.roughness + (g - 0.5) * 0.05, 0.25, 0.90);
    } else if (ptype == 8u) {
        // 8: Charred Alligator-Skin Firewood & Deep Glowing Ember Bed — heavy fractured bark relief + hot core glow!
        float barkRidge = fbm3D(p * vec3(5.5, 2.2, 5.5));
        float charCell  = valueNoise3D(p * 14.5 + vec3(barkRidge * 2.0));
        float microAsh  = valueNoise3D(p * 34.0);
        // Strong 3D fractured charred bark normal perturbation (kills smooth plastic cylinder look!)
        float eps = 0.012;
        float h0 = barkRidge * 0.65 + charCell * 0.35;
        float hx = fbm3D((p + vec3(eps, 0.0, 0.0)) * vec3(5.5, 2.2, 5.5)) * 0.65 + valueNoise3D((p + vec3(eps, 0.0, 0.0)) * 14.5) * 0.35;
        float hy = fbm3D((p + vec3(0.0, eps, 0.0)) * vec3(5.5, 2.2, 5.5)) * 0.65 + valueNoise3D((p + vec3(0.0, eps, 0.0)) * 14.5) * 0.35;
        float hz = fbm3D((p + vec3(0.0, 0.0, eps)) * vec3(5.5, 2.2, 5.5)) * 0.65 + valueNoise3D((p + vec3(0.0, 0.0, eps)) * 14.5) * 0.35;
        applySurfaceGradientNormal(surf.normal, vec3(hx - h0, hy - h0, hz - h0) / eps, 0.095 * mat.normalStrength);

        // Deep porous matte carbon crust with pale-grey ash flecks on high ridges
        vec3 sootBlack = vec3(0.0022, 0.0020, 0.0020);
        vec3 ashCrust  = vec3(0.014, 0.012, 0.011);
        surf.albedo = mix(sootBlack, ashCrust, smoothstep(0.68, 0.94, microAsh) * smoothstep(0.45, 0.85, barkRidge) * 0.65);
        surf.roughness = mix(0.99, 0.92, charCell);
        surf.metallic = 0.0;

        // Realistic glowing red-orange coal incandescence: 80% dark carbon/ash crust interlaced with glowing char fissures (never white marshmallows!)
        float deepFissure = smoothstep(0.46, 0.14, barkRidge) * smoothstep(0.36, 0.84, charCell);
        float heatBedMask = smoothstep(1.27, 1.13, worldPos.y);
        float pulse = 0.78 + 0.22 * sin(uSettings.time * 3.8 + worldPos.x * 9.0 + worldPos.z * 7.5 + barkRidge * 4.0);
        float emberHeat = clamp(deepFissure * (0.35 + 1.05 * heatBedMask) + heatBedMask * smoothstep(0.68, 0.96, charCell) * 0.36, 0.0, 1.0);
        vec3 deepRed  = vec3(0.72, 0.032, 0.001);
        vec3 hotOrg   = vec3(1.00, 0.22, 0.008);
        vec3 coalGlow = mix(deepRed, hotOrg, emberHeat * emberHeat);
        surf.emissive = coalGlow * min(950.0, mat.emissive.w * emberHeat * emberHeat * pulse * 0.065);
    } else if (ptype == 9u) {
        // 9: World-Space Macro Weathering (breaks multi-meter architectural & ground tiling without added micro normal grit)
        float mWide = fbm3D(p * 0.055);
        float mMed  = fbm3D(p * 0.22 + vec3(7.3, 2.1, 4.9));
        float mFine = valueNoise3D(p * 0.85);
        float w = mWide * 0.55 + mMed * 0.35 + mFine * 0.10;
        vec3 drift = mix(vec3(0.90, 0.90, 0.88), vec3(1.08, 1.07, 1.04), w);
        surf.albedo = clamp(surf.albedo * drift, vec3(0.0), vec3(0.95));
        surf.roughness = clamp(surf.roughness + (mMed - 0.5) * 0.18 + (mWide - 0.5) * 0.08, 0.18, 0.96);
    }
}

#endif
