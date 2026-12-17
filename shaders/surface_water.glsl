// Domain shader: Architectural glazing, clear glass, Santa Barbara Channel Pacific Ocean & UCSB Lagoon
// Tags: 11, 23, 27
#ifndef AETHER_SURFACE_WATER_GLSL
#define AETHER_SURFACE_WATER_GLSL

// Rotated octaves keep capillary detail off the world grid.
float channelChop(vec2 p) {
    mat2 turn = mat2(.8, .6, -.6, .8);
    return .57 * valueNoise2D(p) + .29 * valueNoise2D(turn * p * 2.11)
         + .14 * valueNoise2D(turn * turn * p * 4.37);
}

void applyWaterAndGlassDetail(uint tag, HitSurface hit, vec3 V, float distFade, inout SurfaceSample surf) {
    switch (tag) {
    case 11u: {
        // 11: Architectural plate glass (crisp coastal wind/roller waviness + lived-in interior venetian blind / room bounce hint!)
        vec3 wp = hit.pos;
        if (distFade > 0.04) {
            vec2 wg = valueNoise3DGrad(wp * 1.45).yz * 0.50;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * wg.x + hit.bitangent * wg.y) * (0.0085 * distFade), surf.normal);
        }
        float dust = valueNoise3D(wp * 4.2 + vec3(7.3, 2.9, 5.1));
        surf.roughness = clamp(surf.roughness + (dust - 0.45) * 0.022, 0.018, 0.068);
        float ndotv = clamp(abs(dot(surf.normal, V)), 0.0, 1.0);
        float fres = 0.048 + 0.952 * pow(1.0 - ndotv, 5.0);
        float slat = 0.55 + 0.45 * sin(wp.y * 125.0 + valueNoise3D(wp * 1.2) * 1.5);
        float roomVar = valueNoise3D(floor(wp * 0.32) * 3.7 + vec3(1.3, 2.9, 5.1));
        float blindMask = smoothstep(0.18, 0.85, valueNoise3D(vec3(wp.x * 0.65, wp.y * 0.30, wp.z * 0.65) + vec3(4.2, 1.1, 7.8)));
        float stormGlow = clamp(uSettings.weatherFx.z * 1.35 + smoothstep(55000.0, 18000.0, uSettings.sunDirIntensity.w) * 0.85, 0.0, 1.0);
        if (stormGlow > 0.05) {
            float roomOccupied = smoothstep(0.24, 0.68, roomVar);
            vec3 warmLamp = mix(vec3(1.00, 0.68, 0.30), vec3(1.00, 0.80, 0.48), blindMask);
            surf.emissive += warmLamp * ((1.0 - fres * 0.75) * (0.35 + 0.65 * slat) * roomOccupied * stormGlow * 280.0);
        }
        break;
    }
    case 23u: {
        // 23: Clear walk-in architectural glass (subtle coastal roller waviness + authentic Fresnel sky gleam)
        if (distFade > 0.04) {
            vec2 wg = valueNoise3DGrad(hit.pos * 1.45).yz * 0.50;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * wg.x + hit.bitangent * wg.y) * (0.006 * distFade), surf.normal);
        }
        surf.roughness = clamp(surf.roughness, 0.015, 0.040);
        break;
    }
    case 27u: {
        // 27: Physically filtered Santa Barbara Channel Pacific Ocean & UCSB Campus Lagoon.
        vec2 p = hit.pos.xz;
        float t = uSettings.time;
        bool lagoon = (hit.pos.y > -5.0);
        surf.normal = safeNormalize(hit.normal, vec3(0.0, 1.0, 0.0));
        float incidence = clamp(abs(dot(surf.normal, V)), 0.055, 1.0);
        float footprint = 2.0 * abs(uCam.invProj[1][1]) * hit.t / max(1.0, float(uSettings.height));
        float sigma = footprint / incidence;
        surf.metallic = 0.0;
        vec2 slope = vec2(0.0);
        float unresVar = 0.0;
        if (lagoon) {
            const vec2 dirs[6] = vec2[6](
                vec2(0.84, 0.54), vec2(-0.48, 0.88), vec2(0.31, -0.95),
                vec2(-0.91, -0.41), vec2(0.62, -0.78), vec2(-0.74, 0.67)
            );
            const float ks[6] = float[6](0.78, 1.35, 2.25, 3.65, 5.80, 9.20);
            const float amps[6] = float[6](0.0135, 0.0095, 0.0062, 0.0038, 0.0022, 0.0012);
            const float spds[6] = float[6](0.55, 0.78, 1.08, 1.42, 1.85, 2.35);
            vec2 warp = vec2(sin(p.x * 0.07 + t * 0.05), cos(p.y * 0.08 - t * 0.04));
            vec2 q = p + warp * 1.4;
            float breeze = 0.14 + 0.86 * smoothstep(0.28, 0.76, valueNoise2D(p * 0.032 + vec2(t * 0.02, -t * 0.015))
                                                              * 0.65 + valueNoise2D(p * 0.095 + 3.1) * 0.35);
            for (int i = 0; i < 6; ++i) {
                float k = ks[i];
                float a = amps[i] * breeze;
                float atten = exp(-0.5 * (sigma * k * 1.30) * (sigma * k * 1.30));
                float ph = dot(dirs[i], q) * k + t * spds[i] + float(i) * 1.9;
                slope += dirs[i] * (a * k * cos(ph) * atten);
                unresVar += (a * k) * (a * k) * max(0.0, 1.0 - atten * atten);
            }
            float bank = length((p - vec2(722.0, 164.0)) / vec2(154.0, 38.0));
            float edgeDark = smoothstep(0.70, 1.02, bank);
            float patchV = valueNoise2D(p * 0.038) * 0.65 + valueNoise2D(p * 0.11 + 4.1) * 0.35;
            vec3 deepLagoon = mix(vec3(0.008, 0.036, 0.024), vec3(0.018, 0.060, 0.036), patchV);
            surf.albedo = mix(deepLagoon, vec3(0.014, 0.024, 0.013), edgeDark * 0.55);
            surf.roughness = clamp(sqrt(0.020 * 0.020 + clamp(unresVar * 0.45, 0.0, 0.035)) + 0.022 * breeze, 0.020, 0.095);
        } else {
            const vec2 dirs[12] = vec2[12](
                vec2( 0.52,  0.854), vec2(-0.68,  0.733), vec2( 0.88,  0.475), vec2(-0.84,  0.543),
                vec2( 0.24,  0.971), vec2(-0.35, -0.937), vec2( 0.93, -0.368), vec2(-0.90, -0.436),
                vec2( 0.66, -0.751), vec2(-0.48,  0.877), vec2( 0.97,  0.243), vec2(-0.76, -0.650)
            );
            const float ks[12] = float[12](
                0.155, 0.235, 0.345, 0.515, 0.785, 1.210, 1.880, 2.920, 4.550, 7.100, 11.00, 16.80
            );
            const float amps[12] = float[12](
                0.095, 0.088, 0.082, 0.074, 0.064, 0.054, 0.044, 0.034, 0.024, 0.016, 0.010, 0.0062
            );
            const float spds[12] = float[12](
                1.10, 1.38, 1.72, 2.14, 2.65, 3.25, 3.95, 4.80, 5.80, 6.95, 8.35, 9.95
            );
            vec2 wNoise = vec2(valueNoise2D(p * 0.012 + vec2(1.7, 4.3)) - 0.5,
                               valueNoise2D(p * 0.012 + vec2(9.4, -2.8)) - 0.5);
            vec2 q = p + wNoise * 22.0;
            float coastZ = min(224.0, 86.5 + 0.13 * max(0.0, p.x) + 69.0 * smoothstep(260.0, 520.0, p.x));
            float shoreDist = p.y - coastZ + wNoise.x * 7.5;
            float kelpBand = smoothstep(32.0, 52.0, shoreDist) * (1.0 - smoothstep(135.0, 195.0, shoreDist));
            float kelpMask = 0.0;
            if (kelpBand > 0.005 && hit.t < 950.0) {
                float kelpPatch = smoothstep(0.58, 0.80, 0.62 * valueNoise2D(p * 0.024 + vec2(3.1, 7.4))
                                                       + 0.38 * valueNoise2D(p * 0.078 + vec2(11.2, 2.8)));
                kelpMask = kelpBand * kelpPatch * coastalFadeOut(280.0, 950.0, hit.t);
            }
            float gust = (0.58 + 0.42 * valueNoise2D(p * 0.0075 + vec2(2.4, -5.1))) * (1.0 - 0.55 * kelpMask);
            float farCalm = 1.0 - 0.25 * smoothstep(650.0, 4200.0, hit.t);
            float swellCrest = 0.0;
            for (int i = 0; i < 12; ++i) {
                float k = ks[i];
                float a = amps[i] * (i < 4 ? farCalm : 1.0) * (0.68 + 0.32 * gust);
                float sk = sigma * k * 1.15;
                float atten = exp(-0.5 * sk * sk);
                float ak = a * k;
                if (atten > 0.003) {
                    vec2 d = dirs[i];
                    vec2 perp = vec2(-d.y, d.x);
                    float groupEnv = 0.42 + 0.58 * valueNoise2D(vec2(dot(perp, q) * k * 0.18 + float(i) * 3.7, dot(d, q) * k * 0.09));
                    float ph = dot(d, q) * k + t * spds[i] + float(i) * 1.71828;
                    slope += d * (ak * groupEnv * cos(ph) * atten);
                    if (i < 3) swellCrest += sin(ph) * groupEnv * 0.34;
                }
                unresVar += (ak * ak) * max(0.0, 1.0 - atten * atten);
            }
            float geomCalm = smoothstep(115.0, 185.0, hit.pos.z);
            surf.normal = safeNormalize(mix(surf.normal, vec3(0.0, 1.0, 0.0), geomCalm), vec3(0.0, 1.0, 0.0));

            float shallow = 1.0 - smoothstep(2.0, 88.0, shoreDist);
            float sandbar = 1.0 - smoothstep(0.0, 26.0, shoreDist);
            float surfBand  = smoothstep(-2.0, 3.0, shoreDist) * (1.0 - smoothstep(18.0, 48.0, shoreDist));
            float swashBand = smoothstep(-2.0, 1.5, shoreDist) * (1.0 - smoothstep(3.0, 12.5, shoreDist));
            float foamMask = 0.0;
            if ((surfBand + swashBand) > 0.005 && hit.t < 680.0) {
                float foamTex = 0.52 * channelChop(p * 0.44 + vec2(0.10, 0.24) * t)
                              + 0.48 * valueNoise2D(p * 1.25 - vec2(0.08, 0.35) * t + 5.1);
                float breakWave1 = smoothstep(0.32, 0.88, sin(shoreDist * 0.30 - t * 1.38 + wNoise.y * 5.2) * 0.5 + 0.5 + 0.30 * swellCrest);
                float breakWave2 = smoothstep(0.42, 0.92, sin(shoreDist * 0.52 - t * 1.92 - wNoise.x * 4.1) * 0.5 + 0.5);
                foamMask = clamp(
                    smoothstep(0.42, 0.80, foamTex + 0.38 * max(breakWave1, breakWave2 * 0.8)) * surfBand * 0.90
                    + smoothstep(0.30, 0.70, foamTex + 0.28) * swashBand * 0.95,
                    0.0, 1.0) * coastalFadeOut(200.0, 680.0, hit.t);
            }
            vec3 pelagic      = vec3(0.004, 0.022, 0.064);
            vec3 coastalTeal  = vec3(0.012, 0.088, 0.112);
            vec3 emeraldShoal = vec3(0.028, 0.158, 0.152);
            vec3 kelpCol      = vec3(0.048, 0.044, 0.014);
            vec3 waterCol = mix(mix(pelagic, coastalTeal, shallow), emeraldShoal, sandbar * 0.68);
            waterCol = mix(waterCol, kelpCol, kelpMask * 0.76);
            surf.albedo = mix(waterCol, vec3(0.86, 0.89, 0.91), foamMask * 0.86);
            float toksvigRough = sqrt(0.034 * 0.034 + clamp(unresVar * 0.42, 0.0, 0.24)) * (0.84 + 0.28 * (1.0 - gust));
            surf.roughness = mix(mix(clamp(toksvigRough, 0.032, 0.34), 0.18, kelpMask * 0.5), 0.64, foamMask);
        }
        surf.normal = safeNormalize(surf.normal + vec3(slope.x, 0.0, slope.y), surf.normal);
        break;
    }
    default: break;
    }
}

#endif // AETHER_SURFACE_WATER_GLSL
