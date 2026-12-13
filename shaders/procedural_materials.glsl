// 3D Procedural Micro-Surface PBR Materials & Surface-Projected Analytical Micro-Normals
#ifndef AETHER_PROCEDURAL_GLSL
#define AETHER_PROCEDURAL_GLSL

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

// Multi-scale physical expanding concentric raindrop impact ripples (vivid 15-40 cm wave rings + fresh impact dimples)
vec2 evalRainRippleGrad(vec2 xz, float t, float rainAmt) {
    vec2 grad = vec2(0.0);
    if (rainAmt <= 0.01) return grad;
    const float scales[3] = float[3](1.20, 2.15, 3.65);
    const float speeds[3] = float[3](0.95, 1.35, 1.85);
    const float weights[3] = float[3](1.10, 0.88, 0.65);
    for (int layer = 0; layer < 3; ++layer) {
        vec2 p = xz * scales[layer] + vec2(float(layer) * 19.3, float(layer) * 11.7);
        vec2 id = floor(p);
        vec2 f = fract(p);
        float h1 = hash21(id + vec2(float(layer) * 31.1, 17.3));
        float h2 = hash21(id + vec2(53.7, float(layer) * 19.9));
        float h3 = hash21(id * 1.37 + vec2(7.1, 29.4));
        float activeDrop = hash21(id + vec2(91.7, float(layer) * 41.3));
        if (activeDrop > mix(0.38, 0.98, rainAmt)) continue;
        vec2 center = vec2(0.24 + 0.52 * h1, 0.24 + 0.52 * h2);
        float age = fract(t * speeds[layer] + h3);
        vec2 delta = f - center;
        float dist = length(delta);
        float rWave = age * 0.45;
        float ringDist = dist - rWave;
        // Expanding double-crest concentric wave packet + brief fresh central splash dimple
        float env = exp(-abs(ringDist) * 10.5) * pow(1.0 - age, 1.15)
                  * smoothstep(0.0, 0.04, age) * smoothstep(0.47, 0.24, dist);
        float centerPop = exp(-dist * dist * 160.0) * smoothstep(0.14, 0.0, age) * 1.4;
        float dh = sin(ringDist * 44.0) * env - centerPop;
        grad += (delta / max(1e-4, dist)) * dh * weights[layer];
    }
    return grad * rainAmt;
}

// True animated Cellular Worley / Voronoi ridge-distance caustic network (razor-sharp refracted web filaments!)
float voronoiCausticLayer(vec2 p, float t) {
    vec2 ip = floor(p);
    vec2 fp = fract(p);
    float d1 = 8.0;
    float d2 = 8.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 g = vec2(float(x), float(y));
            vec2 cell = ip + g;
            float rx = hash21(cell + vec2(17.1, 31.7));
            float ry = hash21(cell + vec2(47.3, 11.9));
            vec2 o = 0.5 + 0.42 * sin(vec2(rx, ry) * 6.2831853 + vec2(t * 1.15, -t * 0.95));
            vec2 r = g + o - fp;
            float d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    float edge = sqrt(d2) - sqrt(d1);
    return exp(-edge * 13.5);
}

float evalWaterCaustics(vec2 xz, float t) {
    float c1 = voronoiCausticLayer(xz * 1.75 + vec2(t * 0.14, -t * 0.11), t);
    float c2 = voronoiCausticLayer(xz * 2.55 + vec2(-t * 0.12, t * 0.16), t * 1.15 + 2.3);
    return clamp(max(c1, c2 * 0.82) * 1.15 + (c1 * c2) * 0.85, 0.0, 1.8);
}

vec3 evalWaterCausticsRGB(vec2 xz, float t) {
    // Subtle optical chromatic dispersion at sharp caustic web cusps (realistic RGB refractive split)
    vec2 disp = vec2(0.018, -0.012);
    float r = evalWaterCaustics(xz + disp, t);
    float g = evalWaterCaustics(xz, t);
    float b = evalWaterCaustics(xz - disp, t);
    return vec3(r, g, b);
}

// Dynamic Grout- & Height-Aware Wet Rain Puddles + Fine Concentric Ripples + Cellular Caustics
// (Zero cost when weatherFx.x == 0 & weatherFx.w == 0!)
void applyDynamicWetnessAndPuddles(vec3 worldPos, vec3 geomN, float transmission, inout SurfaceSample surf) {
    float wetness = uSettings.weatherFx.x;
    float causticsAmt = uSettings.weatherFx.w;
    if (wetness <= 1e-4 && causticsAmt <= 1e-4) return;
    if (transmission > 0.25) return;

    float upMask = smoothstep(0.72, 0.95, geomN.y);
    float puddle = 0.0;
    if (wetness > 1e-4) {
        float puddleCov = clamp(uSettings.weatherFx.y, 0.0, 1.0);
        float rainAmt = clamp(uSettings.weatherFx.z, 0.0, 1.0);

        // Micro-topography awareness: darker stone mortar seams & tilted micro-crevices pool water FIRST!
        float albLum = dot(surf.albedo, vec3(0.2126, 0.7152, 0.0722));
        float normCrevice = clamp((1.0 - max(0.0, dot(surf.normal, geomN))) * 2.8, 0.0, 0.42);
        float heightProxy = clamp(albLum * 0.90 - normCrevice * 0.65, 0.0, 1.0);

        // Multi-scale organic rainwater basins (broad natural courtyard pools + mortar-seam inlets!)
        vec2 pXZ = worldPos.xz;
        float b1 = valueNoise2D(pXZ * 0.19 + vec2(0.17, 0.41));
        float b2 = valueNoise2D(pXZ * 0.58 + vec2(4.3, -2.7));
        float b3 = valueNoise2D(pXZ * 1.65 + vec2(-1.9, 6.1));
        float basin = b1 * 0.56 + b2 * 0.28 + b3 * 0.16 - (heightProxy - 0.30) * 0.30;
        float thresh = mix(0.72, 0.24, puddleCov);

        // Crisp liquid shoreline + porous capillary wet soak halo around every puddle!
        puddle = smoothstep(thresh - 0.014, thresh + 0.022, basin) * upMask * wetness;
        float capillaryHalo = smoothstep(thresh - 0.16, thresh - 0.004, basin) * upMask * wetness;
        float wallUpSlope = smoothstep(-0.15, 0.32, geomN.y);
        float lowerWall = (1.0 - upMask) * wallUpSlope * smoothstep(2.2, 0.0, worldPos.y) * wetness * 0.42;
        float baseSplash = (1.0 - upMask) * smoothstep(0.85, 0.0, worldPos.y) * wetness * 0.65;

        // Vertical trickling rainwater rivulets running down columns, arches & temple walls (zero cost when rainAmt ~ 0)
        float rivuletMask = 0.0;
        if (rainAmt > 0.02 && upMask < 0.85) {
            float hCoord = worldPos.x * 4.8 + worldPos.z * 4.8;
            float rTime = uSettings.time * 1.35;
            float streak1 = valueNoise2D(vec2(hCoord, worldPos.y * 1.35 + rTime));
            float streak2 = valueNoise2D(vec2(hCoord * 2.15 + 11.3, worldPos.y * 2.40 + rTime * 1.35));
            float rivRaw = smoothstep(0.50, 0.78, streak1 * 0.62 + streak2 * 0.38);
            rivuletMask = (1.0 - upMask) * smoothstep(-0.15, 0.30, geomN.y) * rivRaw * rainAmt * wetness;
        }

        // Physically based wet porous darkening:
        // - Raised damp stone stays matte & textured (NO uniform waxed plastic look!)
        // - Capillary wet ring & vertical rain runoff streaks soak deeply into porous stone
        // - Base splash zone at wall bottom shows heavy spray darkening from pounding floor rain
        float porosity = (1.0 - surf.metallic) * smoothstep(0.06, 0.38, surf.roughness);
        float wetDark = clamp(wetness * upMask * 0.22 + capillaryHalo * 0.28 + puddle * 0.24
                            + lowerWall * 0.32 + baseSplash * 0.44 + rivuletMask * 0.42, 0.0, 0.72) * porosity;
        surf.albedo *= mix(vec3(1.0 - wetDark), vec3(0.42, 0.45, 0.48), puddle * 0.42 * porosity);

        // HIGH-CONTRAST roughness: rough damp matte stone OUTSIDE puddles/rivulets vs razor-glass liquid mirror (0.004) INSIDE puddles & wet streaks!
        float dampRough = mix(surf.roughness, clamp(surf.roughness * (0.64 + 0.20 * heightProxy), 0.38, 0.72),
                              clamp(wetness * upMask * 0.75 + capillaryHalo * 0.55 + lowerWall * 0.45, 0.0, 1.0));
        dampRough = mix(dampRough, clamp(surf.roughness * 0.28, 0.14, 0.28), baseSplash);
        dampRough = mix(dampRough, mix(0.07, 0.16, heightProxy), rivuletMask);
        surf.roughness = mix(dampRough, 0.004, puddle);

        // Standing water levels underlying stone completely + physical shoreline meniscus edge + vivid concentric raindrop ripples!
        if (puddle > 0.01) {
            vec3 flatN = normalize(mix(surf.normal, geomN, puddle * 0.992));

            // Analytical surface-tension meniscus bevel along puddle shoreline
            float meniscusBand = puddle * (1.0 - puddle) * 4.0;
            vec2 meniscusGrad = vec2(0.0);
            if (meniscusBand > 0.05) {
                float epsM = 0.025;
                float bx = valueNoise2D((pXZ + vec2(epsM, 0.0)) * 0.19 + vec2(0.17, 0.41)) * 0.56
                         + valueNoise2D((pXZ + vec2(epsM, 0.0)) * 0.58 + vec2(4.3, -2.7)) * 0.28
                         + valueNoise2D((pXZ + vec2(epsM, 0.0)) * 1.65 + vec2(-1.9, 6.1)) * 0.16;
                float bz = valueNoise2D((pXZ + vec2(0.0, epsM)) * 0.19 + vec2(0.17, 0.41)) * 0.56
                         + valueNoise2D((pXZ + vec2(0.0, epsM)) * 0.58 + vec2(4.3, -2.7)) * 0.28
                         + valueNoise2D((pXZ + vec2(0.0, epsM)) * 1.65 + vec2(-1.9, 6.1)) * 0.16;
                float b0 = b1 * 0.56 + b2 * 0.28 + b3 * 0.16;
                meniscusGrad = clamp(vec2(bx - b0, bz - b0) / epsM, vec2(-1.5), vec2(1.5)) * (0.14 * meniscusBand);
            }

            // Smooth camera-distance anti-aliased concentric raindrop splash ripples + gentle wind micro-shimmer!
            float camDist = length(worldPos - uCam.position.xyz);
            float rippleAA = smoothstep(32.0, 3.5, camDist);
            vec2 rGrad = evalRainRippleGrad(pXZ, uSettings.time, rainAmt) * (0.98 * rippleAA);
            // Very subtle wind capillary micro-wave so standing water feels alive even between drops
            float windT = uSettings.time * 1.6;
            vec2 wGrad = vec2(
                cos(pXZ.x * 7.5 + pXZ.y * 3.2 + windT),
                sin(pXZ.y * 6.8 - pXZ.x * 2.9 + windT * 0.85)
            ) * (0.012 * rippleAA * (0.4 + 0.6 * rainAmt));

            surf.normal = normalize(flatN + vec3(rGrad.x + wGrad.x - meniscusGrad.x, 0.0, rGrad.y + wGrad.y - meniscusGrad.y) * puddle);
        }
    }

    // Sharp refractive Cellular Voronoi caustics with subtle RGB dispersion on shallow water / wet stone
    if (causticsAmt > 1e-4) {
        float submergedMask = upMask * smoothstep(0.005, 0.035, worldPos.y) * smoothstep(0.16, 0.10, worldPos.y);
        float caustMask = clamp(max(submergedMask, puddle * 0.85), 0.0, 1.0);
        if (caustMask > 0.02) {
            vec3 caustRGB = evalWaterCausticsRGB(worldPos.xz, uSettings.time) * (causticsAmt * caustMask);
            vec3 sunCol = uSettings.sunColorTurbidity.rgb;
            float sunBoost = clamp(uSettings.sunDirIntensity.w * 0.000018, 0.25, 1.65);
            surf.albedo = clamp(surf.albedo * (1.0 + sunCol * caustRGB * (0.90 * sunBoost)) + sunCol * caustRGB * (0.18 * sunBoost), vec3(0.0), vec3(0.96));
        }
    }
}

// Ultra-lean secondary-bounce wetness & pool-floor caustics (keeps RT RayGen register count & compile time fast!)
void applyDynamicWetnessIndirect(vec3 worldPos, vec3 geomN, float transmission, inout SurfaceSample surf) {
    float wetness = uSettings.weatherFx.x;
    float causticsAmt = uSettings.weatherFx.w;
    if (wetness <= 1e-4 && causticsAmt <= 1e-4) return;
    if (transmission > 0.25) return;
    float upMask = smoothstep(0.68, 0.94, geomN.y);
    if (wetness > 1e-4) {
        float lowerWall = (1.0 - upMask) * smoothstep(3.0, 0.0, worldPos.y) * 0.30;
        float w = (upMask * 0.44 + lowerWall) * wetness * (1.0 - surf.metallic);
        surf.albedo *= (1.0 - w * smoothstep(0.08, 0.42, surf.roughness));
        surf.roughness = mix(surf.roughness, max(0.06, surf.roughness * 0.35), clamp(upMask * wetness, 0.0, 1.0));
    }
    if (causticsAmt > 1e-4 && upMask > 0.4 && worldPos.y > 0.005 && worldPos.y < 0.16) {
        // Ultra-lean analytic shimmer for indirect bounces (full 2-layer Cellular Voronoi RGB runs in primary GBuffer)
        vec2 cp = worldPos.xz * 2.9;
        float t = uSettings.time * 1.15;
        float w1 = abs(sin(cp.x * 1.7 + t + sin(cp.y * 1.9 - t * 0.8) * 1.1));
        float w2 = abs(sin(cp.y * 2.1 - t * 0.9 + sin(cp.x * 1.6 + t * 0.7) * 1.1));
        float caust = (pow(1.0 - min(w1, w2), 4.0) * 1.25) * causticsAmt;
        vec3 sunCol = uSettings.sunColorTurbidity.rgb;
        float sunBoost = clamp(uSettings.sunDirIntensity.w * 0.000018, 0.25, 1.65);
        surf.albedo = clamp(surf.albedo * (1.0 + sunCol * (caust * 0.85 * sunBoost)) + sunCol * (caust * 0.28 * sunBoost), vec3(0.0), vec3(0.96));
    }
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
        // 5: Smooth Wind-Rippled Water (+ live raindrop ripples when raining!)
        float eps = 0.03;
        float h0 = waterHeightField(p, uSettings.time);
        float hx = waterHeightField(p + vec3(eps, 0.0, 0.0), uSettings.time);
        float hz = waterHeightField(p + vec3(0.0, 0.0, eps), uSettings.time);
        vec3 grad3D = vec3(hx - h0, 0.0, hz - h0) / eps;
        if (uSettings.weatherFx.z > 0.01) {
            vec2 rg = evalRainRippleGrad(worldPos.xz, uSettings.time, uSettings.weatherFx.z);
            grad3D.xz += rg * 0.18;
        }
        applySurfaceGradientNormal(surf.normal, grad3D, mat.normalStrength);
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

        // Realistic glowing red-orange coal incandescence: hottest deep in recessed char fissures & lower heat-bed!
        float deepFissure = smoothstep(0.42, 0.16, barkRidge) * smoothstep(0.30, 0.78, charCell);
        float heatBedMask = smoothstep(1.30, 1.13, worldPos.y); // glowing coal heap & lower burning underside of logs!
        float pulse = 0.72 + 0.28 * sin(uSettings.time * 3.8 + worldPos.x * 9.0 + worldPos.z * 7.5 + barkRidge * 4.0);
        float emberHeat = clamp(deepFissure * (0.28 + 1.15 * heatBedMask) + heatBedMask * smoothstep(0.50, 0.92, charCell) * 0.55, 0.0, 1.0);
        vec3 deepRed  = vec3(0.75, 0.045, 0.002);
        vec3 hotOrg   = vec3(1.00, 0.28, 0.012);
        vec3 coalGlow = mix(deepRed, hotOrg, emberHeat * emberHeat);
        surf.emissive = coalGlow * (mat.emissive.w * emberHeat * emberHeat * pulse * 0.12);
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
