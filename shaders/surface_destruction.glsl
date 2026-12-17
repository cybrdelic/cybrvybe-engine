// Domain shader: Destruction fracture cores, structural cavity internals & PBR bullet craters
// Tags: 44 (GypsumCore), 45 (ConcreteAggregate), 46 (DouglasFirLumber), 47 (SteelRebar),
//       48 (FiberglassBatt), 49 (OSBSheathing), 50 (BulletCrater)
#ifndef AETHER_SURFACE_DESTRUCTION_GLSL
#define AETHER_SURFACE_DESTRUCTION_GLSL

void applyDestructionSurfaceDetail(uint tag, HitSurface hit, vec3 V, float distFade,
                                   float nyquistFine, float nyquistMed, inout SurfaceSample surf) {
    switch (tag) {
    case 44u: {
        // 44: Exposed chalky fractured gypsum drywall core (object-local hit.partPos -> zero swimming on flying shards!)
        vec3 wp = hit.partPos;
        float broad = valueNoise3D(wp * 8.5 + vec3(1.3, 4.7, 2.9));
        vec4 poreG = (distFade * nyquistFine > 0.05) ? valueNoise3DGrad(wp * 54.0 + vec3(6.1, 2.3, 8.4))
                                                     : vec4(0.5, 0.0, 0.0, 0.0);
        float chalk = mix(0.5, poreG.x, nyquistFine);
        float pit = smoothstep(0.68, 0.92, chalk);
        surf.albedo *= mix(vec3(0.92, 0.90, 0.86), vec3(1.04, 1.03, 1.00), broad) * (1.0 - 0.16 * pit);
        surf.roughness = clamp(0.88 + 0.09 * pit + (0.5 - broad) * 0.06, 0.82, 0.98);
        if (distFade * nyquistFine > 0.05) {
            vec3 g = poreG.yzw * 0.48;
            g -= surf.normal * dot(g, surf.normal);
            surf.normal = safeNormalize(surf.normal + g * (0.26 * distFade * nyquistFine), surf.normal);
        }
        break;
    }
    case 45u: {
        // 45: Exposed fractured fine Portland concrete core (object-local hit.partPos, subtle sandy mortar, zero Voronoi blobs!)
        vec3 wp = hit.partPos;
        float mortar = valueNoise3D(wp * 9.0 + vec3(3.1, 7.4, 2.2));
        vec4 aggG = (distFade * nyquistFine > 0.04) ? valueNoise3DGrad(wp * 48.0 + vec3(9.2, 1.7, 5.8))
                                                    : vec4(0.5, 0.0, 0.0, 0.0);
        float fineGrit = mix(0.5, valueNoise3D(wp * 95.0 + vec3(2.4, 8.1, 4.6)), nyquistFine);
        float pebble = smoothstep(0.68, 0.88, mix(0.5, aggG.x, nyquistFine));
        vec3 stoneCol = mix(vec3(0.88, 0.87, 0.85), vec3(1.06, 1.04, 1.00), fineGrit);
        surf.albedo *= mix(vec3(0.92, 0.91, 0.89) * (0.92 + 0.16 * mortar), stoneCol, pebble * 0.35);
        surf.roughness = clamp(0.89 - 0.08 * pebble + (0.5 - fineGrit) * 0.08, 0.74, 0.97);
        if (distFade * nyquistFine > 0.04) {
            vec3 g = aggG.yzw * 0.32;
            g -= surf.normal * dot(g, surf.normal);
            surf.normal = safeNormalize(surf.normal + g * (0.18 * distFade * nyquistFine), surf.normal);
        }
        break;
    }
    case 46u: {
        // 46: Freshly exposed kiln-dried Douglas fir framing lumber (world-scale hit.pos -> zero stretching on scaled studs/joists!)
        vec3 wp = hit.pos;
        vec3 gp = vec3(wp.x * 36.0, wp.y * 5.2, wp.z * 36.0);
        vec4 fibG = (distFade * nyquistFine > 0.05) ? valueNoise3DGrad(gp + vec3(2.7, 5.1, 8.3))
                                                    : vec4(0.5, 0.0, 0.0, 0.0);
        float rings = mix(0.5, sin((wp.x + wp.z) * 58.0 + fibG.x * 4.2) * 0.5 + 0.5, nyquistMed);
        vec3 warmFir = mix(vec3(0.84, 0.72, 0.56), vec3(1.14, 1.04, 0.86), rings * 0.6 + fibG.x * 0.4);
        surf.albedo *= warmFir;
        surf.roughness = clamp(0.76 + (0.5 - rings) * 0.14 + (0.5 - fibG.x) * 0.10, 0.58, 0.94);
        if (distFade * nyquistFine > 0.05) {
            vec3 g = vec3(fibG.y * 0.65, fibG.z * 0.12, fibG.w * 0.65);
            g -= surf.normal * dot(g, surf.normal);
            surf.normal = safeNormalize(surf.normal + g * (0.24 * distFade * nyquistFine), surf.normal);
        }
        break;
    }
    case 47u: {
        // 47: Deformed #4/#5 structural steel rebar (object-local hit.partPos + Nyquist/Toksvig AA!)
        vec3 wp = hit.partPos;
        float ribCoord = (wp.x + wp.y + wp.z) * 145.0;
        float rib = mix(0.5, smoothstep(0.15, 0.85, sin(ribCoord) * 0.5 + 0.5), nyquistFine);
        float oxide = smoothstep(0.38, 0.78, valueNoise3D(wp * 22.0 + vec3(4.2, 8.7, 1.9)));
        vec3 millScale = vec3(0.82, 0.84, 0.88);
        vec3 rustPatina = vec3(1.18, 0.64, 0.36);
        surf.albedo *= mix(millScale, rustPatina, oxide * 0.52) * (0.88 + 0.24 * rib);
        surf.metallic = mix(0.88, 0.42, oxide * 0.55);
        float rebarVar = (1.0 - nyquistFine) * 0.06;
        surf.roughness = sqrt(clamp((0.36 + 0.28 * oxide + (1.0 - rib) * 0.08) * (0.36 + 0.28 * oxide + (1.0 - rib) * 0.08) + rebarVar, 0.09, 0.64));
        if (distFade * nyquistFine > 0.05) {
            float dRib = cos(ribCoord) * 0.20 * distFade * nyquistFine;
            surf.normal = safeNormalize(surf.normal + hit.bitangent * dRib, surf.normal);
        }
        break;
    }
    case 48u: {
        // 48: Torn R-13/R-19 fiberglass batt insulation (world-scale hit.pos -> zero stretching across scaled cavities!)
        vec3 wp = hit.pos;
        vec4 fluffG = (distFade * nyquistFine > 0.05) ? valueNoise3DGrad(wp * 42.0 + vec3(7.1, 3.4, 5.9))
                                                      : vec4(0.5, 0.0, 0.0, 0.0);
        float clumping = valueNoise3D(wp * 13.0 + vec3(1.8, 6.2, 9.4));
        float ndotv = clamp(abs(dot(surf.normal, V)), 0.0, 1.0);
        float fuzzRim = pow(1.0 - ndotv, 2.2) * 0.16;
        surf.albedo = surf.albedo * (0.80 + 0.34 * mix(clumping, fluffG.x, 0.55 * nyquistFine)) + vec3(fuzzRim) * (surf.albedo + vec3(0.06));
        surf.roughness = clamp(0.92 + (0.5 - fluffG.x) * 0.08, 0.86, 0.99);
        if (distFade * nyquistFine > 0.05) {
            vec3 g = fluffG.yzw * 0.55;
            g -= surf.normal * dot(g, surf.normal);
            surf.normal = safeNormalize(surf.normal + g * (0.32 * distFade * nyquistFine), surf.normal);
        }
        break;
    }
    case 49u: {
        // 49: Oriented Strand Board (OSB) structural sheathing (world-scale hit.pos -> authentic wood flakes!)
        vec3 wp = hit.pos;
        float waferA = valueNoise3D(vec3(wp.x * 26.0, wp.y * 8.0, wp.z * 26.0) + vec3(2.1, 6.4, 3.8));
        float waferB = valueNoise3D(vec3(wp.x * 8.0, wp.y * 26.0, wp.z * 8.0) + vec3(8.5, 1.2, 7.1));
        float strand = (waferA > 0.52) ? waferA : waferB;
        surf.albedo *= mix(vec3(0.76, 0.64, 0.46), vec3(1.18, 1.04, 0.82), strand);
        surf.roughness = clamp(0.80 + (0.5 - strand) * 0.18, 0.66, 0.95);
        break;
    }
    case 50u: {
        // 50: Physical PBR Bullet Impact Spall Crater (recessed dark pit + chipped inner cone + radial hairline cracks!)
        vec2 dUv = (hit.uv - vec2(0.5)) * 2.0;
        float r = length(dUv);
        float ang = atan(dUv.y, dUv.x);
        float grit = valueNoise3D(hit.pos * 185.0 + vec3(3.1, 7.4, 5.2));
        float chip = valueNoise2D(vec2(ang * 3.5 + hit.pos.x * 9.0, r * 6.0 + hit.pos.z * 9.0));
        float rWarp = r + (chip - 0.5) * 0.14;
        float pitMask = 1.0 - smoothstep(0.18, 0.44, rWarp);
        float coneMask = smoothstep(0.28, 0.48, rWarp) * (1.0 - smoothstep(0.68, 0.92, rWarp));
        float crackAng = abs(fract((ang * (6.0 / 6.2831853)) + valueNoise2D(dUv * 4.5 + hit.pos.xz * 7.0) * 0.35) - 0.5) * 2.0;
        float crack = (1.0 - smoothstep(0.0, 0.09 + 0.05 * r, crackAng)) * smoothstep(0.32, 0.50, r) * (1.0 - smoothstep(0.72, 0.98, r));
        if (surf.metallic > 0.35) {
            float lipSheen = coneMask * (0.75 + 0.35 * grit);
            surf.albedo = mix(surf.albedo * (0.65 + 0.35 * grit), vec3(0.04, 0.04, 0.045), pitMask * 0.92);
            surf.albedo = mix(surf.albedo, vec3(0.86, 0.88, 0.92), lipSheen * 0.45);
            surf.roughness = clamp(mix(0.42, 0.20, lipSheen) + pitMask * 0.45, 0.16, 0.92);
        } else {
            vec3 coreShade = mix(surf.albedo * (0.78 + 0.36 * grit), surf.albedo * 1.12, coneMask * 0.55);
            coreShade = mix(coreShade, vec3(0.055, 0.052, 0.048), pitMask * 0.88);
            coreShade *= (1.0 - 0.52 * crack);
            surf.albedo = max(vec3(0.02), coreShade);
            surf.roughness = clamp(0.84 + 0.12 * grit + 0.06 * pitMask, 0.76, 0.98);
        }
        if (distFade > 0.05) {
            vec2 radialDir = (r > 1e-4) ? (dUv / r) : vec2(0.0);
            float slopeAmt = (pitMask * 0.45 + coneMask * 0.32 - crack * 0.25) * distFade;
            vec3 tilt = (hit.tangent * radialDir.x + hit.bitangent * radialDir.y) * (-slopeAmt);
            surf.normal = safeNormalize(surf.normal + tilt + (grit - 0.5) * 0.14 * hit.tangent * distFade, surf.normal);
        }
        break;
    }
    default: break;
    }
}

#endif // AETHER_SURFACE_DESTRUCTION_GLSL
