// Domain shader: Avatar skin, woven fabric, hair sheen, athletic sneakers & jersey leggings
// Tags: 5, 6, 8, 13, 14
#ifndef AETHER_SURFACE_CHARACTER_GLSL
#define AETHER_SURFACE_CHARACTER_GLSL

void applyCharacterSurfaceDetail(uint tag, HitSurface hit, vec3 V, float normDev,
                                 float nyquistFine, inout SurfaceSample surf) {
    switch (tag) {
    case 5u: {
        // 5: Avatar woven cotton / ribbed heather knit in UV space (readable fiber depth, fold AO & grazing velvet sheen)
        vec2 u = hit.uv;
        float heather = valueNoise2D(u * 15.0 + vec2(2.1, 5.7)) * 0.55
                      + valueNoise2D(u * 48.0 + vec2(9.3, 1.4)) * 0.45;
        float fineW   = coastalFadeOut(0.9, 6.5, hit.t);
        vec3 ribG     = (fineW > 0.05) ? valueNoise2DGrad(vec2(u.x * 185.0, u.y * 92.0) + vec2(3.4, 7.1))
                                       : vec3(valueNoise2D(vec2(u.x * 185.0, u.y * 92.0) + vec2(3.4, 7.1)), 0.0, 0.0);
        float rib     = ribG.x;
        float fineX   = sin(u.x * 520.0) * 0.5 + 0.5;
        float fineY   = sin(u.y * 520.0) * 0.5 + 0.5;
        float weave   = mix(rib, 0.5 * (fineX + fineY), 0.45);
        float closeW  = coastalFadeOut(1.0, 14.0, hit.t);
        float cav     = 1.0 - clamp(normDev * 0.74, 0.0, 0.34);
        float ndotv   = clamp(dot(surf.normal, V), 0.0, 1.0);
        float peach   = pow(1.0 - ndotv, 3.0) * 0.11;
        vec3 fiberTint = mix(vec3(0.94, 0.95, 1.02), vec3(1.04, 1.01, 0.96), heather);
        surf.albedo = surf.albedo * fiberTint * (0.83 + 0.24 * heather) * mix(1.0, 0.90 + 0.20 * weave, closeW) * cav
                    + vec3(peach) * (surf.albedo + vec3(0.04));
        surf.roughness = clamp(surf.roughness + (0.5 - heather) * 0.16 + (0.5 - weave) * 0.10 * closeW - peach * 0.35, 0.56, 0.95);
        if (fineW > 0.05) {
            vec2 dw = ribG.yz * (0.70 * 0.14 * fineW);
            surf.normal = safeNormalize(surf.normal + (hit.tangent * dw.x + hit.bitangent * dw.y), surf.normal);
        }
        break;
    }
    case 6u: {
        // 6: Avatar human skin micro-pore roughness + pre-integrated warm reddish-amber dermal wrap-SSS terminator!
        float tone = valueNoise2D(hit.uv * 28.0 + vec2(1.7, 6.2));
        float pore = valueNoise2D(hit.uv * 165.0 + vec2(4.3, 8.9));
        float closeW = coastalFadeOut(0.8, 8.0, hit.t);
        vec3 sunD = safeNormalize(uSettings.sunDirIntensity.xyz, vec3(0.25, 0.78, 0.56));
        float ndotl = dot(surf.normal, sunD);
        float termBand = smoothstep(-0.38, 0.20, ndotl) * (1.0 - smoothstep(0.08, 0.56, ndotl));
        surf.albedo *= mix(vec3(0.97, 0.96, 0.97), vec3(1.04, 1.00, 0.97), tone);
        surf.albedo = mix(surf.albedo, surf.albedo * vec3(1.08, 0.98, 0.93), termBand * 0.28);
        surf.roughness = clamp(surf.roughness + (pore - 0.5) * 0.12 * closeW, 0.39, 0.56);
        break;
    }
    case 8u: {
        // 8: Avatar Marschner/Kajiya-Kay dual-lobe warm chestnut hair sheen + sunlit translucent grazing rim strands!
        vec2 u = hit.uv;
        float closeW = coastalFadeOut(1.0, 14.0, hit.t);
        float lock   = valueNoise2D(vec2(u.x * 54.0, u.y * 7.5) + vec2(2.7, 4.1));
        vec3 strandG = (closeW > 0.08) ? valueNoise2DGrad(vec2(u.x * 168.0, u.y * 14.0) + vec2(8.3, 1.9))
                                       : vec3(valueNoise2D(vec2(u.x * 168.0, u.y * 14.0) + vec2(8.3, 1.9)), 0.0, 0.0);
        float strand = strandG.x * 0.65
                     + valueNoise2D(vec2(u.x * 340.0, u.y * 26.0) + vec2(3.1, 6.5)) * 0.35;
        float cav    = 1.0 - clamp(normDev * 0.38, 0.0, 0.18);
        vec3 hairTint = mix(vec3(0.92, 0.86, 0.84), vec3(1.28, 1.12, 0.92), strand);
        surf.albedo = max(surf.albedo, vec3(0.036, 0.024, 0.018)) * hairTint * (0.88 + 0.34 * mix(lock, strand, 0.65)) * cav;
        surf.roughness = clamp(surf.roughness + (0.5 - strand) * 0.18 * closeW * nyquistFine, 0.32, 0.56);
        if (closeW * nyquistFine > 0.08) {
            float hs = strandG.y * (0.80 * 0.12 * closeW * nyquistFine);
            surf.normal = safeNormalize(surf.normal + hit.tangent * hs, surf.normal);
        }
        break;
    }
    case 13u: {
        // 13: Avatar athletic sneakers (bind-pose sole height hit.color.r & heel-to-toe hit.color.g)
        float h01 = clamp(hit.color.r, 0.0, 1.0);
        float z01 = clamp(hit.color.g, 0.0, 1.0);
        vec2 u = hit.uv;
        float closeW = coastalFadeOut(0.7, 9.0, hit.t);
        vec3 knitG = (closeW > 0.08) ? valueNoise2DGrad(u * 145.0 + vec2(3.1, 5.7)) : vec3(valueNoise2D(u * 145.0 + vec2(3.1, 5.7)), 0.0, 0.0);
        float knit = knitG.x * 0.55
                   + (sin(u.x * 460.0) * sin(u.y * 460.0) * 0.5 + 0.5) * 0.45;
        float suede = valueNoise2D(u * 95.0 + vec2(7.3, 2.4));
        float treadMask   = 1.0 - smoothstep(0.09, 0.14, h01);
        float midsoleMask = smoothstep(0.11, 0.16, h01) * (1.0 - smoothstep(0.33, 0.37, h01));
        float weltMask    = smoothstep(0.34, 0.36, h01) * (1.0 - smoothstep(0.39, 0.42, h01));
        float upperMask   = smoothstep(0.38, 0.43, h01);
        float counterMask = clamp((1.0 - smoothstep(0.20, 0.30, z01)) + smoothstep(0.72, 0.84, z01), 0.0, 1.0);
        vec3 treadCol   = vec3(0.048, 0.050, 0.055) * (0.85 + 0.30 * suede);
        vec3 midsoleCol = vec3(0.76, 0.75, 0.71) * (0.90 + 0.14 * smoothstep(0.12, 0.34, h01)) * (0.94 + 0.10 * suede);
        vec3 weltCol    = vec3(0.09, 0.10, 0.12);
        vec3 knitCol    = vec3(0.14, 0.16, 0.21) * (0.84 + 0.32 * knit);
        vec3 suedeCol   = vec3(0.085, 0.092, 0.112) * (0.86 + 0.26 * suede);
        vec3 upperCol   = mix(knitCol, suedeCol, counterMask * 0.85);
        float cav       = 1.0 - clamp(normDev * 0.55, 0.0, 0.25);
        surf.albedo = (treadCol * treadMask + midsoleCol * midsoleMask + weltCol * weltMask + upperCol * upperMask) * cav;
        surf.roughness = treadMask * 0.78 + midsoleMask * 0.52 + weltMask * 0.62 + upperMask * mix(0.72, 0.86, counterMask);
        surf.metallic = 0.0;
        if (closeW > 0.08) {
            float rib = (midsoleMask > 0.4)
                ? (sin(z01 * 180.0) * 0.05)
                : (knitG.y * (0.70 * 0.16));
            surf.normal = safeNormalize(surf.normal + hit.tangent * (rib * closeW), surf.normal);
        }
        break;
    }
    case 14u: {
        // 14: Avatar stretch-jersey athletic leggings (fine vertical micro-rib, soft contour grazing sheen & side-seam crease)
        vec2 u = hit.uv;
        float closeW = coastalFadeOut(0.8, 8.0, hit.t);
        vec3 fineG = (closeW > 0.12) ? valueNoise2DGrad(vec2(u.x * 165.0, u.y * 58.0) + vec2(5.1, 2.3))
                                     : vec3(valueNoise2D(vec2(u.x * 165.0, u.y * 58.0) + vec2(5.1, 2.3)), 0.0, 0.0);
        float fine = fineG.x;
        float weave = valueNoise2D(vec2(u.x * 380.0, u.y * 190.0) + vec2(1.7, 8.4));
        float ndotv = clamp(dot(surf.normal, V), 0.0, 1.0);
        float jerseySheen = pow(1.0 - ndotv, 2.6) * 0.14;
        float cav = 1.0 - clamp(normDev * 0.68, 0.0, 0.30);
        surf.albedo = surf.albedo * mix(1.0, 0.94 + 0.12 * mix(fine, weave, 0.45), closeW) * cav
                    + vec3(jerseySheen * 0.90, jerseySheen * 0.94, jerseySheen * 1.05) * (surf.albedo + vec3(0.03));
        surf.roughness = clamp(surf.roughness + (0.5 - weave) * 0.07 * closeW - jerseySheen * 0.40, 0.48, 0.80);
        if (closeW > 0.12) {
            float dR = fineG.y * (0.60 * 0.09 * closeW);
            surf.normal = safeNormalize(surf.normal + hit.tangent * dR, surf.normal);
        }
        break;
    }
    default: break;
    }
}

#endif // AETHER_SURFACE_CHARACTER_GLSL
