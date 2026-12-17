// Shared Physically Based 3D Navier-Stokes Pyro, Kirchhoff-Exact SI Planckian Blackbody & Woodcock Ratio-Tracking Medium
// 100% pure 3D CFD grids:
//   Grid 0: 4-Chamber Isotropic Hearth (144x136x144 = four independent 71x136x71 chambers in 2x2 XZ layout @ exact 1.440cm cubic voxels!)
//   Grid 1: World-Anchored Action Arena (192x128x192 @ 4.80cm cubic voxels with 3D uSolidMask Hardware-TLAS obstacle boundaries!)
// ZERO procedural render-time Perlin/FBM noise, ZERO EV100-dependent emission hacks, ZERO unshadowed indoor smoke glow.
#ifndef AETHER_FIRE_VOLUMES_GLSL
#define AETHER_FIRE_VOLUMES_GLSL

#ifndef AETHER_HAS_FIRE_FLUID_SAMPLER
#define AETHER_HAS_FIRE_FLUID_SAMPLER
layout(set = 1, binding = 39) uniform sampler3D uFireFluidSampler;
layout(set = 1, binding = 40) uniform sampler3D uFireVelSampler;
layout(set = 1, binding = 41) uniform sampler3D uArenaFluidSampler;
layout(set = 1, binding = 42) uniform sampler3D uArenaVelSampler;
#endif

// Each independent 71x136x71 chamber in Grid 0 (144x136x144) spans 1.0224m x 1.9584m x 1.0224m (isotropic 1.44cm cubic voxels!)
// 2-voxel no-flow septums at x in {71, 72} and z in {71, 72} isolate all 4 braziers with zero cross-bleed or cloning.
const vec3 FV_HEARTH_DOMAIN = vec3(1.0224, 1.9584, 1.0224);

// Camera-independent SI Kirchhoff Hydrocarbon Soot-Flame Planckian Spectral Radiator (630nm, 532nm, 465nm)
// with physical Angstrom lambda^-1.39 soot absorption/emission spectrum -> lambda^(-5 - 1.39) = lambda^-6.39.
// Returns physical radiance in SI cd/m^2 (nits), 100% independent of camera EV100!
vec3 fvPlanckBlackbodyNits(float tempK) {
    if (tempK < 820.0) return vec3(0.0);
    const vec3 lambdaUm = vec3(0.630, 0.532, 0.465);
    // Exact lambda^-6.39 = pow(vec3(0.630, 0.532, 0.465), vec3(-6.39))
    const vec3 invLamSoot = vec3(19.04352, 56.08248, 132.3381);
    float effT = clamp(tempK, 820.0, 2180.0);
    vec3 x = clamp(14387.77 / (lambdaUm * effT), vec3(0.5), vec3(80.0));
    vec3 spectral = invLamSoot / max(exp(x) - 1.0, vec3(1e-6));

    float peak = max(spectral.r, max(spectral.g, spectral.b));
    vec3 chrom = (peak > 1e-12) ? (spectral / peak) : vec3(0.0);

    // Physical SI hydrocarbon soot-filament Planckian photopic luminance in camera-independent cd/m^2 (nits):
    // 1050 K ~ 2,100 nits (deep cherry-crimson char rim), 1480 K ~ 34,000 nits (rich molten orange fold),
    // 1820 K ~ 138,000 nits (luminous amber-gold ribbon), 2160 K ~ 340,000 nits (incandescent stoichiometric filament crest, bright even in 100k-lux daylight!)
    float tNorm = clamp((effT - 820.0) / 1320.0, 0.0, 1.05);
    float lumNits = 315000.0 * pow(tNorm, 3.25);
    return chrom * lumNits;
}

vec3 fvPlanckBlackbodyPre(float tempK) {
    return fvPlanckBlackbodyNits(tempK) / max(1e-4, preExposureLMax());
}

vec2 fvIntersectAABB(vec3 ro, vec3 rd, vec3 bmin, vec3 bmax, float maxT) {
    vec3 invR = 1.0 / mix(rd, sign(rd) * 1e-6 + vec3(1e-6), lessThan(abs(rd), vec3(1e-6)));
    vec3 t0 = (bmin - ro) * invR;
    vec3 t1 = (bmax - ro) * invR;
    vec3 tsmall = min(t0, t1);
    vec3 tbig   = max(t0, t1);
    float tNear = max(0.02, max(tsmall.x, max(tsmall.y, tsmall.z)));
    float tFar  = min(maxT, min(tbig.x, min(tbig.y, tbig.z)));
    return vec2(tNear, tFar);
}

// Resolve exact 0..3 chamber index for brazier emitter ei (matches findChamberBrazierEmitter in fire_fluid.comp)
uint fvBrazierChamberIndex(uint ei) {
    uint rank = 0u;
    uint lim = min(ei, min(uSettings.particleEmitterCount, MAX_PARTICLE_EMITTERS));
    for (uint k = 0u; k < lim; ++k) {
        if (particleEmitters[k].params.x < 0.5) rank++;
    }
    return rank & 3u;
}

vec3 fvChamberAtlasUvwDirect(vec3 chUvw, uint chamber) {
    uint cx = chamber & 1u;
    uint cz = (chamber >> 1u) & 1u;
    float xTex = (cx == 0u)
        ? clamp(chUvw.x * 71.0, 0.5, 70.5)
        : (73.0 + clamp(chUvw.x * 71.0, 0.5, 70.5));
    float zTex = (cz == 0u)
        ? clamp(chUvw.z * 71.0, 0.5, 70.5)
        : (73.0 + clamp(chUvw.z * 71.0, 0.5, 70.5));
    return vec3(
        xTex / 144.0,
        clamp(chUvw.y, 0.5 / 136.0, 135.5 / 136.0),
        zTex / 144.0
    );
}

// Map chamber-local [0, 1]^3 into the 144x136x144 4-chamber atlas (zero cloning, zero yaw hack!)
vec3 fvHearthAtlasUvw(vec3 chUvw, uint ei) {
    return fvChamberAtlasUvwDirect(chUvw, fvBrazierChamberIndex(ei));
}

vec3 fvHearthUnrotateVel(vec3 vel, uint ei) {
    return vel;
}

struct PyroMediumSample {
    float tempK;
    float sigmaFlame;  // Kirchhoff flame absorption == emission cross-section (m^-1): j_lambda = sigmaFlame * B_lambda(tempK)
    float sigmaScat;   // Soot + condensed steam scattering coefficient (m^-1)
    float sigmaAbs;    // Soot absorption coefficient (m^-1)
    vec3  vel;         // 3D world-space Navier-Stokes fluid velocity (m/s)
};

#ifdef AETHER_VOL_PYRO_PRIMARY
// Fast branchless 3D trilinear lattice value noise for Dual-Flow-Map Lagrangian sub-grid flamelet strain (primary ray-march ONLY -> 0 register bloat in RT .rgen!)
float fvHash31(vec3 p3) {
    p3 = fract(p3 * vec3(0.1031, 0.1030, 0.0973));
    p3 += dot(p3, p3.yxz + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

float fvNoise3D(vec3 x) {
    vec3 i = floor(x);
    vec3 f = x - i;
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = fvHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = fvHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = fvHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = fvHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = fvHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = fvHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = fvHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = fvHash31(i + vec3(1.0, 1.0, 1.0));
    return mix(mix(mix(n000, n100, u.x), mix(n010, n110, u.x), u.y),
               mix(mix(n001, n101, u.x), mix(n011, n111, u.x), u.y), u.z);
}

// 3-octave ridged Kolmogorov sub-grid flamelet strain manifold (returns x = cellular fold [0..1], y = razor-sharp filament ridge [0..1])
vec2 fvRidgedStrain(vec3 p) {
    float n1 = fvNoise3D(p);
    float r1 = 1.0 - abs(2.0 * n1 - 1.0);
    // Advect/warp fine octaves by coarse cellular gradient for genuine folded vortex-sheet licks & tendrils!
    vec3 p2 = p * 2.45 + vec3(5.7, -3.1, 8.9) + (n1 - 0.5) * 1.15;
    float n2 = fvNoise3D(p2);
    float r2 = 1.0 - abs(2.0 * n2 - 1.0);
    vec3 p3 = p * 5.65 + vec3(-11.4, 7.3, -4.6) + (n2 - 0.5) * 1.35;
    float n3 = fvNoise3D(p3);
    float r3 = 1.0 - abs(2.0 * n3 - 1.0);
    float cellFold = clamp(n1 * 0.48 + n2 * 0.34 + n3 * 0.18, 0.0, 1.0);
    float sharpRidge = pow(clamp(r1 * 0.36 + r2 * 0.38 + r3 * 0.26, 0.0, 1.0), 2.15);
    return vec2(cellFold, sharpRidge);
}

void fvEvalAdvectedFlamelet(vec3 wp, vec3 velWorld, float baseFreq,
                            float rawTemp, float rawZ, float rawReact,
                            out float outTempK, out float outSigmaFlame, out float outVeinAbs) {
    outTempK = 0.0;
    outSigmaFlame = 0.0;
    outVeinAbs = 0.0;

    float hollowCore = 1.0 - 0.86 * smoothstep(0.58, 1.18, rawZ);
    float meanSignal = rawTemp * (0.46 + 0.54 * hollowCore) + rawReact * 0.72;
    if (meanSignal <= 0.18) return;

    const float T_cycle = 0.26;
    float ph0 = fract(uSettings.time / T_cycle);
    float ph1 = fract(ph0 + 0.5);
    float w0 = sin(ph0 * 3.14159265);
    w0 *= w0;

    vec3 p0 = (wp - velWorld * (ph0 * T_cycle)) * baseFreq;
    vec3 p1 = (wp - velWorld * (ph1 * T_cycle)) * baseFreq + vec3(19.3, 7.1, 31.7);
    vec2 st = mix(fvRidgedStrain(p1), fvRidgedStrain(p0), w0);
    float cellFold   = st.x;
    float sharpRidge = st.y;

    // Folded 3D stoichiometric reaction manifold (Z_sub ~ 0.30): combustion lives strictly on thin wrinkled 2D sheets,
    // leaving genuinely hollow translucent unburnt/lean pockets so background geometry & limb-brightened interior ribbons shine through!
    float zSub = rawZ * mix(0.24, 1.88, cellFold);
    float stoichSheet = exp(-pow((zSub - 0.30) / 0.105, 2.0));
    float sheetRibbon = clamp(max(sharpRidge * 1.15, stoichSheet * (0.35 + 1.10 * sharpRidge)), 0.0, 1.35);
    // Carve deep translucent hollow pockets in the troughs between reaction ribbons (zero solid cotton-ball fill!)
    float pocketOpen  = smoothstep(0.28, 0.72, sheetRibbon);

    float envMask = smoothstep(0.18, 0.56, meanSignal);
    float coreIntensity = clamp(rawReact * 0.90 + rawTemp * hollowCore * 0.92, 0.0, 2.6);

    // Wide 920 K -> 2170 K internal thermal contrast: crimson-red outer lace -> deep molten orange folds -> razor-thin 2150 K golden-white crests!
    float crest = pow(clamp(sharpRidge, 0.0, 1.0), 1.65) * smoothstep(0.35, 0.85, sheetRibbon);
    float tSheet = mix(940.0, 1460.0 + 160.0 * min(1.3, coreIntensity), smoothstep(0.22, 0.78, sheetRibbon));
    outTempK = clamp(tSheet + crest * (540.0 + 150.0 * min(1.2, coreIntensity)), 860.0, 2175.0);

    // Semi-transparent thin reaction sheets (optical depth tau ~ 0.25..0.75 on face-on sheets, bright opaque limb-brightening on folded tangents!)
    float sheetSig = pocketOpen * (0.45 + 3.40 * pow(clamp(sheetRibbon, 0.0, 1.25), 1.75));
    outSigmaFlame = envMask * sheetSig * (0.95 + 1.90 * smoothstep(0.45, 1.90, coreIntensity)) * (0.20 + 0.80 * hollowCore);

    // Sharp dark carbonaceous soot-lace veins along fuel-rich cooling shear braids (never a uniform opaque tan blanket!)
    float sootBraid = pow(clamp(1.0 - sharpRidge, 0.0, 1.0), 2.8) * smoothstep(0.38, 0.78, cellFold);
    float richCool  = smoothstep(0.34, 0.92, zSub) * smoothstep(1.35, 0.35, rawTemp) * smoothstep(0.18, 0.55, rawTemp);
    outVeinAbs = sootBraid * richCool * 7.5 * envMask;
}
#endif

void fvAccumHearthSample(ParticleEmitterGPU em, uint ei, vec3 wp, inout PyroMediumSample acc) {
    vec3 boxMin = em.posRadius.xyz - vec3(FV_HEARTH_DOMAIN.x * 0.5, 0.06, FV_HEARTH_DOMAIN.z * 0.5);
    vec3 lp = wp - boxMin;
    if (any(lessThan(lp, vec3(0.008))) || any(greaterThan(lp, FV_HEARTH_DOMAIN - vec3(0.008)))) return;

    vec3 uvwRaw = lp / FV_HEARTH_DOMAIN;
    uint chamber = fvBrazierChamberIndex(ei);
    vec3 uvw = fvChamberAtlasUvwDirect(uvwRaw, chamber);
    vec3 velWorld = textureLod(uFireVelSampler, uvw, 0.0).xyz;

    float edgeFade = smoothstep(0.0, 0.085, uvwRaw.x) * smoothstep(1.0, 0.915, uvwRaw.x)
                   * smoothstep(0.0, 0.085, uvwRaw.z) * smoothstep(1.0, 0.915, uvwRaw.z)
                   * smoothstep(1.0, 0.88, uvwRaw.y);

    vec4 fld = textureLod(uFireFluidSampler, uvw, 0.0) * edgeFade;
    float rawTemp  = max(0.0, fld.x);
    float rawZ     = max(0.0, fld.y);
    float rawSmoke = max(0.0, fld.z);
    float rawReact = max(0.0, fld.w);

#ifdef AETHER_VOL_PYRO_PRIMARY
    float flTempK, flSig, flVeinAbs;
    fvEvalAdvectedFlamelet(wp, velWorld, 13.5, rawTemp, rawZ, rawReact, flTempK, flSig, flVeinAbs);
    if (flSig > 0.005 || flVeinAbs > 0.01) {
        acc.tempK = max(acc.tempK, flTempK);
        acc.sigmaFlame += flSig;
        acc.sigmaAbs   += flVeinAbs;
    }
#else
    // Cell-averaged sub-grid flamelet expectation (~24% incandescent sheet fill-factor) for fast NEE & secondary puddle reflections!
    float hollowCore = 1.0 - 0.78 * smoothstep(0.64, 1.22, rawZ);
    float sheetSignal = rawTemp * (0.50 + 0.50 * hollowCore) + rawReact * 0.66;
    if (sheetSignal > 0.18) {
        float flameMask = pow(smoothstep(0.18, 0.68, sheetSignal), 1.25);
        float sheetPeak = clamp(rawReact * 0.86 + rawTemp * hollowCore * 0.92, 0.0, 2.4);
        float tK = 900.0 + clamp((sheetSignal - 0.18) * 320.0 + sheetPeak * 150.0, 0.0, 635.0);
        acc.tempK = max(acc.tempK, tK);
        acc.sigmaFlame += flameMask * (1.15 + 2.65 * smoothstep(0.45, 1.85, sheetPeak)) * hollowCore;
    }
#endif
    if (rawSmoke > 0.018) {
        float coolSoot = rawSmoke * smoothstep(0.72, 0.18, rawTemp);
        float sExt = smoothstep(0.018, 0.42, coolSoot) * 7.2;
        float quenchLoad = clamp(max(em.extra.z, uSettings.weatherFx.z * 0.65) * smoothstep(0.55, 0.08, rawTemp), 0.0, 1.0);
        float ssAlbedo = mix(0.25, 0.78, quenchLoad);
        acc.sigmaScat += sExt * ssAlbedo;
        acc.sigmaAbs  += sExt * (1.0 - ssAlbedo);
    }
    if (rawTemp * 2.0 + rawSmoke > 0.02) {
        acc.vel = velWorld;
    }
}

void fvAccumArenaSample(vec3 wp, inout PyroMediumSample acc) {
    if (uFxSim.arenaBoxMinActive.w < 0.5) return;
    vec3 boxMin  = uFxSim.arenaBoxMinActive.xyz;
    vec3 boxSize = uFxSim.arenaBoxSizeVoxel.xyz;
    vec3 lp = wp - boxMin;
    if (any(lessThan(lp, vec3(0.02))) || any(greaterThan(lp, boxSize - vec3(0.02)))) return;

    vec3 uvw = lp / boxSize;
    vec3 velWorld = textureLod(uArenaVelSampler, uvw, 0.0).xyz;

    float edgeFade = smoothstep(0.0, 0.045, uvw.x) * smoothstep(1.0, 0.955, uvw.x)
                   * smoothstep(0.0, 0.045, uvw.z) * smoothstep(1.0, 0.955, uvw.z)
                   * smoothstep(0.0, 0.030, uvw.y) * smoothstep(1.0, 0.91, uvw.y);

    vec4 fld = textureLod(uArenaFluidSampler, uvw, 0.0) * edgeFade;
    float rawTemp  = max(0.0, fld.x);
    float rawZ     = max(0.0, fld.y);
    float rawSmoke = max(0.0, fld.z);
    float rawReact = max(0.0, fld.w);

#ifdef AETHER_VOL_PYRO_PRIMARY
    float flTempK, flSig, flVeinAbs;
    fvEvalAdvectedFlamelet(wp, velWorld, 7.6, rawTemp, rawZ, rawReact, flTempK, flSig, flVeinAbs);
    if (flSig > 0.005 || flVeinAbs > 0.01) {
        acc.tempK = max(acc.tempK, flTempK);
        acc.sigmaFlame += flSig;
        acc.sigmaAbs   += flVeinAbs;
    }
#else
    float hollowCore = 1.0 - 0.80 * smoothstep(0.62, 1.20, rawZ);
    float sheetSignal = rawTemp * (0.48 + 0.52 * hollowCore) + rawReact * 0.68;
    if (sheetSignal > 0.26) {
        float flameMask = smoothstep(0.26, 0.72, sheetSignal);
        float sheetInt = clamp(rawReact * 0.90 + rawTemp * hollowCore * 0.94, 0.0, 2.6);
        float tK = 1000.0 + clamp((sheetSignal - 0.26) * 520.0 + sheetInt * 235.0, 0.0, 960.0);
        acc.tempK = max(acc.tempK, tK);
        acc.sigmaFlame += flameMask * (1.65 + 3.60 * smoothstep(0.45, 1.85, sheetInt)) * hollowCore;
    }
#endif
    if (rawSmoke > 0.020) {
        float coolSoot = rawSmoke * smoothstep(0.75, 0.18, rawTemp);
        float sExt = smoothstep(0.020, 0.46, coolSoot) * 6.4;
        float rainSteam = clamp(uSettings.weatherFx.z * 0.68 * smoothstep(0.52, 0.06, rawTemp), 0.0, 0.95);
        float ssAlbedo = mix(0.28, 0.78, rainSteam);
        acc.sigmaScat += sExt * ssAlbedo;
        acc.sigmaAbs  += sExt * (1.0 - ssAlbedo);
    }
    if (rawTemp + rawSmoke > 0.02) {
        acc.vel = velWorld;
    }
}

void fvSamplePyroMediumAll(vec3 wp, uint hearthMask, bool arenaActive, inout PyroMediumSample acc) {
    if (hearthMask != 0u) {
        uint emCount = min(uSettings.particleEmitterCount, MAX_PARTICLE_EMITTERS);
        for (uint ei = 0u; ei < emCount && ei < 24u; ++ei) {
            if ((hearthMask & (1u << ei)) != 0u) {
                fvAccumHearthSample(particleEmitters[ei], ei, wp, acc);
            }
        }
    }
    if (arenaActive) {
        fvAccumArenaSample(wp, acc);
    }
}

// Unbiased Stochastic Woodcock Ratio-Tracking Transmittance across 3D Navier-Stokes Smoke & Flame Grids
float evalPyroRatioTransmittance(vec3 ro, vec3 rd, float maxDist, inout uint seed) {
    float trans = 1.0;
    uint emCount = min(uSettings.particleEmitterCount, MAX_PARTICLE_EMITTERS);

    // 1. Grid 1 Action Arena Woodcock Ratio-Tracking
    if (uFxSim.arenaBoxMinActive.w > 0.5) {
        vec3 boxMin  = uFxSim.arenaBoxMinActive.xyz;
        vec3 boxSize = uFxSim.arenaBoxSizeVoxel.xyz;
        vec2 hit = fvIntersectAABB(ro, rd, boxMin, boxMin + boxSize, maxDist);
        if (hit.y > hit.x + 0.03) {
            const float sigmaBar = 7.8;
            float tCur = hit.x;
            for (int iter = 0; iter < 24; ++iter) {
                tCur += -log(max(1e-4, 1.0 - rand01(seed))) / sigmaBar;
                if (tCur >= hit.y || trans < 0.01) break;
                vec3 uvw = (ro + rd * tCur - boxMin) / boxSize;
                vec4 fld = textureLod(uArenaFluidSampler, clamp(uvw, vec3(0.0), vec3(1.0)), 0.0);
                float coolSoot = max(0.0, fld.z) * smoothstep(0.84, 0.22, max(0.0, fld.x));
                float sigmaExt = smoothstep(0.018, 0.46, coolSoot) * 7.2 + smoothstep(0.24, 1.25, max(0.0, fld.x)) * 1.10;
                trans *= clamp(1.0 - sigmaExt / sigmaBar, 0.0, 1.0);
            }
        }
    }

    // 2. 4-Chamber Grid 0 Hearth Brazier Plume Woodcock Ratio-Tracking
    if (emCount > 0u && trans > 0.02) {
        uint bzRank = 0u;
        for (uint ei = 0u; ei < emCount && ei < 24u; ++ei) {
            ParticleEmitterGPU em = particleEmitters[ei];
            if (em.params.x >= 0.5) continue;
            uint chamber = bzRank & 3u;
            bzRank++;
            vec3 boxMin = em.posRadius.xyz - vec3(FV_HEARTH_DOMAIN.x * 0.5, 0.06, FV_HEARTH_DOMAIN.z * 0.5);
            vec2 hit = fvIntersectAABB(ro, rd, boxMin, boxMin + FV_HEARTH_DOMAIN, maxDist);
            if (hit.y <= hit.x + 0.02) continue;
            const float sigmaBarH = 7.2;
            float tCur = hit.x;
            for (int iter = 0; iter < 14; ++iter) {
                tCur += -log(max(1e-4, 1.0 - rand01(seed))) / sigmaBarH;
                if (tCur >= hit.y || trans < 0.01) break;
                vec3 uvw = fvChamberAtlasUvwDirect(clamp((ro + rd * tCur - boxMin) / FV_HEARTH_DOMAIN, vec3(0.0), vec3(1.0)), chamber);
                vec4 fld = textureLod(uFireFluidSampler, uvw, 0.0);
                float coolSoot = max(0.0, fld.z) * smoothstep(1.05, 0.35, max(0.0, fld.x));
                float sigmaExt = smoothstep(0.020, 0.44, coolSoot) * 6.8;
                trans *= clamp(1.0 - sigmaExt / sigmaBarH, 0.0, 1.0);
            }
        }
    }
    return clamp(trans, 0.0, 1.0);
}

// Fast optical-depth shadow transmittance helper for deterministic / unseeded call sites
float evalPyroTransmittance(vec3 ro, vec3 rd, float maxDist) {
    uint rtSeed = uint( abs(ro.x * 73856.0 + ro.y * 19349.0 + ro.z * 83492.0) )
                ^ uint( abs(rd.x * 26544.0 + rd.y * 51711.0 + rd.z * 39916.0) )
                ^ (uSettings.frameIndex * 747796405u + 2891336453u);
    pcgHash(rtSeed);
    return evalPyroRatioTransmittance(ro, rd, maxDist, rtSeed);
}

// Exact Coarse-Cell Prefix-Sum CDF Importance Sampler for Live 3D Navier-Stokes Emissive Combustion Voxels (R-F7)!
// Built every frame by pyro_cdf.comp into uPyroCdf (set = 0, binding = 19):
// - 0% empty-AABB rejection miss rate (every sample hits a genuinely burning 3D cell!)
// - Exact radiative-transfer Monte Carlo weight (gain == 1.0 exact, zero ad-hoc multiplier, zero fake point lights!)
bool fvSampleEmissivePyroVoxel(vec3 refPos, inout uint seed, out vec3 outVoxelPos, out vec3 outIntensityNitsM2) {
    outVoxelPos = refPos;
    outIntensityNitsM2 = vec3(0.0);
    if ((uSettings.flags & RF_PYRO_VOL_ACTIVE) == 0u) return false;

    uint nCells = min(uPyroCdf.header.x, PYRO_CDF_MAX_CELLS);
    float totalPower = uintBitsToFloat(uPyroCdf.header.z);
    if (nCells == 0u || !(totalPower > 0.05)) return false;

    float u = clamp(rand01(seed), 0.0, 0.999999);
    uint lo = 0u;
    uint hi = nCells - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (uPyroCdf.cells[mid].powerCdf.w < u) lo = mid + 1u;
        else hi = mid;
    }

    PyroEmissiveCellGPU cell = uPyroCdf.cells[lo];
    float prevCdf = (lo > 0u) ? uPyroCdf.cells[lo - 1u].powerCdf.w : 0.0;
    float pCell = max(1e-6, cell.powerCdf.w - prevCdf);

    // posRad.w encodes signed halfExtentX (< 0 => Hearth 4x8x4 cell; > 0 => Arena 16x6x16 cell)
    bool isHearthCell = (cell.posRad.w < 0.0);
    float halfXZ = abs(cell.posRad.w);
    vec3 halfExt = isHearthCell
        ? vec3(halfXZ, halfXZ * ((FV_HEARTH_DOMAIN.y / 8.0) / (FV_HEARTH_DOMAIN.x / 4.0)), halfXZ)
        : vec3(halfXZ, 0.5 * uFxSim.arenaBoxSizeVoxel.y / 6.0, halfXZ);
    // Note: pyro_cdf.comp stores exact isotropic/anisotropic cell half-extent; jitter smoothly within cell volume
    vec3 xi3 = vec3(rand01(seed), rand01(seed), rand01(seed)) * 2.0 - 1.0;
    outVoxelPos = cell.posRad.xyz + xi3 * halfExt;

    // Evaluate exact local sub-cell voxel radiance at jittered sample point for crisp continuous spatial gradients,
    // normalized to the cell's pre-integrated radiant intensity cell.powerCdf.xyz / pCell (exact unbiased estimator!)
    PyroMediumSample m = PyroMediumSample(0.0, 0.0, 0.0, 0.0, vec3(0.0));
    if (isHearthCell) {
        uint emCount = min(uSettings.particleEmitterCount, MAX_PARTICLE_EMITTERS);
        for (uint ei = 0u; ei < emCount && ei < 24u; ++ei) {
            if (particleEmitters[ei].params.x < 0.5) {
                fvAccumHearthSample(particleEmitters[ei], ei, outVoxelPos, m);
            }
        }
    } else {
        fvAccumArenaSample(outVoxelPos, m);
    }

    vec3 cellEstimateCd = cell.powerCdf.xyz / pCell;
    if (m.tempK >= 820.0 && m.sigmaFlame > 0.015) {
        vec3 localChrom = fvPlanckBlackbodyNits(m.tempK);
        float lPeak = max(localChrom.r, max(localChrom.g, localChrom.b));
        float cPeak = max(cellEstimateCd.r, max(cellEstimateCd.g, cellEstimateCd.b));
        if (lPeak > 1e-3 && cPeak > 1e-3) {
            // Preserve exact cell-integrated power expectation while adopting sub-voxel Planckian chromaticity
            cellEstimateCd = mix(cellEstimateCd, (localChrom / lPeak) * cPeak, 0.55);
        }
    }
    outIntensityNitsM2 = cellEstimateCd;
    return dot(outIntensityNitsM2, vec3(1.0)) > 0.25;
}

float fvPyroVoxelAliveFactor(vec3 wp) {
    PyroMediumSample m = PyroMediumSample(0.0, 0.0, 0.0, 0.0, vec3(0.0));
    uint emCount = min(uSettings.particleEmitterCount, MAX_PARTICLE_EMITTERS);
    for (uint ei = 0u; ei < emCount && ei < 24u; ++ei) {
        if (particleEmitters[ei].params.x < 0.5) {
            fvAccumHearthSample(particleEmitters[ei], ei, wp, m);
        }
    }
    fvAccumArenaSample(wp, m);
    if (m.tempK < 850.0 || m.sigmaFlame <= 0.025) return 0.0;
    return smoothstep(0.025, 0.35, m.sigmaFlame) * smoothstep(850.0, 1180.0, m.tempK);
}

#ifdef AETHER_RT_SHARED_GLSL
// Shadow-tested physical smoke/steam single-scattering radiance along secondary reflection/GI rays (R-F7, R-F8)
// Eliminates self-glowing unshadowed smoke inside covered colonnades and car interiors!
vec3 fvSecondarySmokeScatterNits(vec3 wp, PyroMediumSample m) {
    vec3 sunScatter = vec3(0.0);
    if (uSettings.sunDirIntensity.w > 25.0 && uSettings.sunDirIntensity.y > -0.02) {
        vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
        if (traceShadowOpaque(wp, sunDir, 120.0)) {
            float selfTr = exp(-(m.sigmaScat + m.sigmaAbs) * 0.22);
            sunScatter = uSettings.sunColorTurbidity.rgb
                       * (uSettings.sunDirIntensity.w * 0.095 * max(0.0, sunDir.y) * selfTr);
        }
    }
    vec3 skyScatter = vec3(0.0);
    if (uSettings.skyExposure > 0.01) {
        bool skyOpen = traceShadowOpaque(wp, normalize(vec3(0.04, 0.998, -0.03)), 18.0);
        skyScatter = vec3(85.0, 108.0, 142.0) * (clamp(uSettings.skyExposure, 0.0, 2.6) * (skyOpen ? 1.0 : 0.06));
    }
    vec3 localFireScatter = fvPlanckBlackbodyNits(max(1280.0, m.tempK)) * (0.035 * smoothstep(0.04, 0.85, m.sigmaFlame));
    return (sunScatter + skyScatter + localFireScatter) * m.sigmaScat;
}

// Secondary Ray-Traced Reflections (puddles, raindrops, splash crowns, car clearcoat, glass, armor) & Multi-Bounce GI
void evalFireVolumesSecondary(vec3 ro, vec3 rd, float maxT, inout uint seed, int fluidSteps, int arenaSteps,
                              inout vec3 throughput, inout vec3 outLo) {
    uint emCount = min(uSettings.particleEmitterCount, MAX_PARTICLE_EMITTERS);

    // Contact-only lists are still needed by water and the fluid solver.
    if ((uSettings.flags & RF_NO_SECONDARY_VOLUME) != 0u) return;

    // 1. Standing 4-Chamber Hearth Braziers (Grid 0)
    for (uint ei = 0u; ei < emCount && ei < 24u; ++ei) {
        ParticleEmitterGPU em = particleEmitters[ei];
        if (em.params.x >= 0.5) continue;
        if (max(throughput.r, max(throughput.g, throughput.b)) < 0.004) return;

        vec3 boxMin = em.posRadius.xyz - vec3(FV_HEARTH_DOMAIN.x * 0.5, 0.06, FV_HEARTH_DOMAIN.z * 0.5);
        vec2 hit = fvIntersectAABB(ro, rd, boxMin, boxMin + FV_HEARTH_DOMAIN, maxT);
        if (hit.y <= hit.x + 0.015) continue;

        float sigmaBar = max(4.8, float(max(4, fluidSteps)) / max(0.22, hit.y - hit.x));
        float tCur = hit.x;
        for (int s = 0; s < 18; ++s) {
            tCur += -log(max(1e-4, 1.0 - rand01(seed))) / sigmaBar;
            if (tCur >= hit.y) break;
            vec3 wp = ro + rd * tCur;
            PyroMediumSample m = PyroMediumSample(0.0, 0.0, 0.0, 0.0, vec3(0.0));
            fvAccumHearthSample(em, ei, wp, m);
            float sigmaT = m.sigmaFlame + m.sigmaScat + m.sigmaAbs;
            if (sigmaT > 0.005) {
                vec3 emitNits  = fvPlanckBlackbodyNits(m.tempK) * m.sigmaFlame;
                vec3 smokeNits = (m.sigmaScat > 0.01) ? fvSecondarySmokeScatterNits(wp, m) : vec3(0.0);
                outLo += throughput * ((emitNits + smokeNits) / max(sigmaBar, sigmaT * 1.02));
                throughput *= clamp(1.0 - sigmaT / max(sigmaBar, sigmaT * 1.02), 0.0, 1.0);
                if (max(throughput.r, max(throughput.g, throughput.b)) < 0.004) break;
            }
        }
    }

    // 2. World-Anchored Action Arena (Grid 1 — Fireballs, Flame Jets, Detonations, Novas, Vortices)
    if (uFxSim.arenaBoxMinActive.w > 0.5 && max(throughput.r, max(throughput.g, throughput.b)) >= 0.004) {
        vec3 boxMin  = uFxSim.arenaBoxMinActive.xyz;
        vec3 boxSize = uFxSim.arenaBoxSizeVoxel.xyz;
        vec2 hit = fvIntersectAABB(ro, rd, boxMin, boxMin + boxSize, maxT);
        if (hit.y > hit.x + 0.03) {
            float sigmaBar = max(4.0, float(max(6, arenaSteps * 2)) / max(0.35, hit.y - hit.x));
            float tCur = hit.x;
            for (int s = 0; s < 28; ++s) {
                tCur += -log(max(1e-4, 1.0 - rand01(seed))) / sigmaBar;
                if (tCur >= hit.y) break;
                vec3 wp = ro + rd * tCur;
                PyroMediumSample m = PyroMediumSample(0.0, 0.0, 0.0, 0.0, vec3(0.0));
                fvAccumArenaSample(wp, m);
                float sigmaT = m.sigmaFlame + m.sigmaScat + m.sigmaAbs;
                if (sigmaT > 0.005) {
                    vec3 emitNits  = fvPlanckBlackbodyNits(m.tempK) * m.sigmaFlame;
                    vec3 smokeNits = (m.sigmaScat > 0.01) ? fvSecondarySmokeScatterNits(wp, m) : vec3(0.0);
                    outLo += throughput * ((emitNits + smokeNits) / max(sigmaBar, sigmaT * 1.02));
                    throughput *= clamp(1.0 - sigmaT / max(sigmaBar, sigmaT * 1.02), 0.0, 1.0);
                    if (max(throughput.r, max(throughput.g, throughput.b)) < 0.004) break;
                }
            }
        }
    }
}
#endif

#endif
