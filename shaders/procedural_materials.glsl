// 3D Procedural Micro-Surface PBR Materials & Surface-Projected Analytical Micro-Normals
#ifndef AETHER_PROCEDURAL_GLSL
#define AETHER_PROCEDURAL_GLSL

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
    h += (fbm3D(vec3(p.x * 1.6 + t * 0.18, 0.0, p.z * 1.6 - t * 0.14)) - 0.5) * 0.009;
    return h;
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

struct SurfaceSample {
    vec3 albedo;
    float roughness;
    float metallic;
    vec3 normal;
    vec3 emissive;
};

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
        // 5: Smooth Wind-Rippled Water
        float eps = 0.03;
        float h0 = waterHeightField(p, uSettings.time);
        float hx = waterHeightField(p + vec3(eps, 0.0, 0.0), uSettings.time);
        float hz = waterHeightField(p + vec3(0.0, 0.0, eps), uSettings.time);
        vec3 grad3D = vec3(hx - h0, 0.0, hz - h0) / eps;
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
    }
}

#endif
