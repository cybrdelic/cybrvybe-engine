// Domain shader: Coastal foliage, palm trunks, fescue lawns, beach sand, chaparral & Santa Ynez mountains
// Tags: 7, 10, 12, 40, 41, 42, 43
#ifndef AETHER_SURFACE_FLORA_GLSL
#define AETHER_SURFACE_FLORA_GLSL

void applyFloraSurfaceDetail(uint tag, HitSurface hit, vec3 V, float normDev, float distFade,
                             float nyquistFine, float nyquistMed, inout SurfaceSample surf) {
    switch (tag) {
    case 7u: {
        // 7: Natural coastal hedges & palm fronds with shadowed-underside lift
        float bio = valueNoise3D(hit.pos * 1.15 + vec3(5.3, 2.1, 7.8)) * 0.65
                  + valueNoise3D(hit.pos * 3.80 + vec3(1.9, 6.4, 3.2)) * 0.35;
        float underLift = coastalFadeOut(-0.55, 0.25, surf.normal.y) * 0.08;
        vec3 leafShift = mix(vec3(0.88, 0.94, 0.85), vec3(1.06, 1.04, 0.84), bio);
        surf.albedo *= leafShift * (0.90 + 0.22 * bio + underLift);
        surf.roughness = clamp(surf.roughness + (0.5 - bio) * 0.14, 0.51, 0.74);
        break;
    }
    case 10u: {
        // 10: Ringed California Queen Palm trunks, coastal bark & weathered timber (annular leaf-scar rings + vertical wood fibers)
        vec3 wp = hit.pos;
        float warp = valueNoise3D(wp * 2.2 + vec3(4.1, 1.3, 6.7));
        float ring = sin(wp.y * 23.0 + warp * 2.8) * 0.5 + 0.5;
        vec4 fibG  = (distFade > 0.06) ? valueNoise3DGrad(vec3(wp.x * 18.0, wp.y * 3.2, wp.z * 18.0) + vec3(2.5, 7.1, 4.3))
                                       : vec4(valueNoise3D(vec3(wp.x * 18.0, wp.y * 3.2, wp.z * 18.0) + vec3(2.5, 7.1, 4.3)), 0.0, 0.0, 0.0);
        float fib  = fibG.x * 0.62
                   + valueNoise3D(vec3(wp.x * 46.0, wp.y * 8.0, wp.z * 46.0) + vec3(8.2, 1.9, 3.6)) * 0.38;
        float cav  = 1.0 - clamp(normDev * 0.64 * distFade, 0.0, 0.32);
        vec3 barkTint = mix(vec3(0.90, 0.84, 0.78), vec3(1.06, 1.06, 1.09), ring * 0.65 + fib * 0.35);
        surf.albedo *= barkTint * (0.78 + 0.28 * ring + 0.16 * fib) * cav;
        surf.roughness = clamp(surf.roughness + (0.5 - fib) * 0.20, 0.54, 0.97);
        if (distFade > 0.06) {
            float bX = fibG.y * 0.44;
            float bY = cos(wp.y * 23.0 + warp * 2.8) * 0.35;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * bX + hit.bitangent * bY) * (0.18 * distFade), surf.normal);
        }
        break;
    }
    case 12u: {
        // 12: Sunlit California coastal lawn & fescue turf (Nyquist-filtered flat turf + clean low-shimmer 3D grass blades!)
        vec2 p = hit.pos.xz;
        float meadow = valueNoise2D(p * 0.65 + vec2(5.3, 7.8)) * 0.58
                     + valueNoise2D(p * 2.40 + vec2(1.9, 3.2)) * 0.42;
        float flatTurfMask = smoothstep(0.75, 0.94, abs(hit.geomN.y));
        float bladeAA = distFade * nyquistFine * flatTurfMask;
        vec3 bladeG  = (bladeAA > 0.04) ? valueNoise2DGrad(p * 24.0 + vec2(4.1, 8.6)) : vec3(0.5, 0.0, 0.0);
        float blades = mix(0.5, bladeG.x * 0.62 + valueNoise2D(p * 52.0 + vec2(9.2, 1.7)) * 0.38, bladeAA);
        float tipH = smoothstep(0.28, 0.88, blades);
        vec3 thatchTint = vec3(0.84, 0.96, 0.74);
        vec3 tipTint    = vec3(1.16, 1.18, 0.74);
        vec3 turfTint   = mix(thatchTint, tipTint, mix(meadow, tipH, 0.45 * flatTurfMask));
        surf.albedo *= turfTint * (0.90 + 0.28 * mix(meadow, tipH, 0.40 * flatTurfMask));
        float grassUnresVar = (1.0 - bladeAA) * 0.04 * flatTurfMask;
        surf.roughness = sqrt(clamp(surf.roughness * surf.roughness + grassUnresVar, 0.25, 0.94));
        surf.roughness = clamp(surf.roughness + (0.5 - blades) * 0.16 * bladeAA, 0.52, 0.88);
        if (bladeAA > 0.04) {
            vec2 tg = bladeG.yz * 0.48;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * tg.x + hit.bitangent * tg.y) * (0.14 * bladeAA), surf.normal);
        }
        break;
    }
    case 40u:
    case 41u: {
        vec2 p = hit.pos.xz;
        float broad = valueNoise2D(p * 0.18 + vec2(3.4, 8.1)) * 0.60 + valueNoise2D(p * 0.72 + vec2(9.1, 2.3)) * 0.40;
        float fineFade = coastalFadeOut(6.0, 34.0, hit.t);
        float grain = valueNoise2D(p * 48.0) * 0.55 + mix(0.5, valueNoise2D(p * 135.0 + vec2(4.2, 7.8)), fineFade) * 0.45 - 0.5;
        if (tag == 41u && hit.pos.y < -4.0) {
            // Photorealistic Santa Barbara beach sand: wind-sculpted ripples, quartz sparkle & glossy wet swash zone!
            float coastZ = min(224.0, 86.5 + 0.13 * max(0.0, p.x) + 69.0 * smoothstep(260.0, 520.0, p.x));
            float toWater = coastZ - p.y;
            float ripplePhase = p.y * 5.8 + 1.4 * valueNoise2D(p * 0.45) + 0.6 * sin(p.x * 0.35);
            float dryMask = smoothstep(0.5, 4.5, toWater);
            float wetZone = 1.0 - smoothstep(-1.5, 4.8, toWater + 1.2 * valueNoise2D(p * 0.18));
            float showerWet = coastalFadeOut(0.9, 2.5, length(p - vec2(26.15, 86.85)));
            float wet = clamp(max(wetZone, showerWet * 0.85), 0.0, 1.0);
            float sparkle = smoothstep(0.32, 0.49, grain) * dryMask * distFade;
            vec3 drySand = surf.albedo * (0.86 + 0.28 * broad + 0.24 * grain) + vec3(0.025, 0.022, 0.016) * sparkle;
            vec3 wetSand = drySand * vec3(0.46, 0.44, 0.40);
            surf.albedo = mix(drySand, wetSand, wet);
            surf.roughness = mix(0.86 + 0.08 * grain, 0.14 + 0.08 * (1.0 - broad), wet);
            if (distFade > 0.04) {
                float rZ = cos(ripplePhase) * 0.16 * dryMask;
                vec2 g = valueNoise2DGrad(p * 92.0).yz * 0.50;
                surf.normal = safeNormalize(surf.normal + vec3(g.x * 0.22, 0.0, (g.y * 0.22 + rZ)) * distFade, surf.normal);
            }
        } else {
            vec3 gritG = (distFade > 0.05) ? valueNoise2DGrad(p * 74.0 + vec2(1.7, 5.3)) : vec3(valueNoise2D(p * 74.0 + vec2(1.7, 5.3)), 0.0, 0.0);
            float grit = gritG.x - 0.5;
            surf.albedo *= (0.84 + 0.34 * broad) * (1.0 + 0.22 * grain + 0.12 * grit);
            if (tag == 40u) {
                float bush = smoothstep(0.35, 0.78, valueNoise2D(p * 0.06 + vec2(2.3, 6.7)));
                surf.albedo = mix(surf.albedo * vec3(0.72, 0.78, 0.54), surf.albedo * vec3(0.42, 0.52, 0.32), bush * 0.55);
            } else {
                if (p.x > 680.0 && p.y > -30.0 && p.y < 60.0) {
                    vec2 brickId = floor(p * vec2(4.5, 9.0));
                    float bv = fract(sin(dot(brickId, vec2(127.1, 311.7))) * 43758.5453);
                    vec2 bf = fract(p * vec2(4.5, 9.0));
                    float mortar = max(1.0 - smoothstep(0.0, 0.055, min(bf.x, 1.0 - bf.x)),
                                       1.0 - smoothstep(0.0, 0.085, min(bf.y, 1.0 - bf.y)));
                    vec3 kilnTint = mix(vec3(0.84, 0.76, 0.72), vec3(1.18, 1.04, 0.92), bv);
                    surf.albedo = mix(surf.albedo * kilnTint, vec3(0.28, 0.25, 0.22), mortar * 0.42 * coastalFadeOut(4.0, 36.0, hit.t));
                }
            }
            surf.roughness = clamp(0.84 + 0.10 * grain, 0.66, 0.96);
            if (distFade > 0.05) {
                vec2 g = gritG.yz * 0.50;
                surf.normal = safeNormalize(surf.normal + vec3(g.x, 0.0, g.y) * (0.26 * distFade), surf.normal);
            }
        }
        break;
    }
    case 42u: {
        // 42: Natural Santa Barbara coastal bluff meadow & campus turf (ZERO anisotropic grid stripes, ZERO neon lime!)
        vec2 p = hit.pos.xz;
        float mega  = 0.55 * valueNoise2D(p * 0.019 + vec2(5.1, 2.3)) + 0.45 * valueNoise2D(p * 0.058 + vec2(14.7, 8.9));
        float broad = 0.56 * valueNoise2D(p * 0.16 + vec2(3.7, 8.1)) + 0.44 * valueNoise2D(p * 0.48 + vec2(11.3, 2.9));
        float dry = smoothstep(0.22, 0.78, 0.48 * valueNoise2D(0.19 * p) + 0.32 * valueNoise2D(0.74 * p + 7.0)
                                        + 0.20 * valueNoise2D(2.9 * p));
        vec3 deepOlive = vec3(0.072, 0.125, 0.036);
        vec3 sageTurf  = vec3(0.118, 0.152, 0.054);
        vec3 goldenDry = vec3(0.205, 0.175, 0.088);
        vec3 baseGrass = mix(mix(deepOlive, sageTurf, mega * 0.60 + broad * 0.40), goldenDry, dry * 0.58);
        float soilPeek = smoothstep(0.66, 0.90, dry * broad * 1.48) * 0.36;
        surf.albedo = mix(baseGrass, vec3(0.21, 0.165, 0.110), soilPeek);
        surf.roughness = clamp(0.86 + 0.08 * (dry - 0.5) - 0.04 * (broad - 0.5), 0.76, 0.97);
        float bladeFade = coastalFadeOut(4.0, 44.0, hit.t) * nyquistMed;
        if (bladeFade > 0.01) {
            float cl1 = valueNoise2D(p * 4.8 + vec2(2.1, 6.4)) - 0.5;
            vec3 cl2G = valueNoise2DGrad(p * 22.0 + vec2(8.3, 1.9));
            vec3 cl3G = (nyquistFine > 0.05) ? valueNoise2DGrad(p * 52.0 + vec2(4.7, 11.2)) : vec3(0.5, 0.0, 0.0);
            float cl2 = cl2G.x - 0.5;
            float cl3 = (cl3G.x - 0.5) * nyquistFine;
            float fine = cl1 * 0.48 + cl2 * 0.34 + cl3 * 0.18;
            surf.albedo *= 1.0 + 0.42 * fine * bladeFade;
            vec2 gg = (cl2G.yz + 0.38 * nyquistFine * cl3G.yz) * 0.48;
            surf.normal = safeNormalize(surf.normal + vec3(gg.x, 0.0, gg.y) * (0.28 * bladeFade), surf.normal);
            surf.roughness = clamp(surf.roughness + 0.05 * cl2 * bladeFade + (1.0 - nyquistFine) * 0.05, 0.76, 0.97);
        }
        break;
    }
    case 43u: {
        // 43: Authentic Santa Ynez Front Range — dense California chaparral & coastal sage scrub
        vec2 p = hit.pos.xz;
        float h = hit.pos.y;
        vec3 baseN = safeNormalize(hit.normal, vec3(0.0, 1.0, 0.0));
        surf.normal = baseN;
        float steep = clamp(1.0 - baseN.y, 0.0, 1.0);
        vec2 warp = vec2(valueNoise2D(p * 0.0014 + vec2(2.1, 5.4)), valueNoise2D(p * 0.0014 + vec2(11.8, -3.2))) - 0.5;
        vec2 q = p + warp * 320.0;
        vec3 nA = valueNoise2DGrad(q * 0.0065 + vec2(1.4, 3.2));
        float rA = 1.0 - abs(nA.x * 2.0 - 1.0);
        vec3 nB = valueNoise2DGrad(q * 0.0195 + vec2(7.3, -4.1));
        float rB = 1.0 - abs(nB.x * 2.0 - 1.0);
        float rC = 1.0 - abs(valueNoise2D(p * 0.0520 + vec2(19.1, 8.7)) * 2.0 - 1.0);
        float ridgeDetail = rA * 0.44 + rB * 0.34 + rC * 0.22;
        vec3 nS2 = valueNoise2DGrad(p * 0.135 + vec2(-6.3, 2.9));
        float shrub = 0.42 * valueNoise2D(p * 0.042 + vec2(4.2, 11.7))
                    + 0.34 * nS2.x
                    + 0.24 * valueNoise2D(p * 0.380 + vec2(13.1, -8.4));
        float macro = 0.54 * valueNoise2D(q * 0.0019 + vec2(5.2, -1.7)) + 0.46 * valueNoise2D(q * 0.0068 + vec2(-4.1, 9.3));
        float rockNoise = 0.52 * valueNoise2D(q * 0.0055 + vec2(9.2, -4.7)) + 0.48 * rB;
        float canyonDraw = 1.0 - smoothstep(0.14, 0.52, abs(valueNoise2D(q * 0.0034 + vec2(3.1, -5.4)) - 0.5) * 2.0);
        float rockMask = clamp(smoothstep(0.36, 0.64, steep * 1.08 + 0.26 * (rockNoise - 0.50) + 0.10 * smoothstep(420.0, 760.0, h) - 0.28 * canyonDraw), 0.0, 1.0);
        vec3 oakCanyon   = vec3(0.015, 0.033, 0.013) * (0.66 + 0.68 * shrub);
        vec3 deepChap    = vec3(0.028, 0.048, 0.020);
        vec3 sageBuck    = vec3(0.095, 0.092, 0.048);
        vec3 goldenGrass = vec3(0.165, 0.138, 0.072);
        vec3 chaparral   = mix(mix(deepChap, sageBuck, macro), goldenGrass, smoothstep(0.58, 0.88, macro) * (1.0 - steep)) * (0.60 + 0.78 * shrub);
        vec3 sandstone   = mix(vec3(0.185, 0.150, 0.108), vec3(0.285, 0.238, 0.178), rB) * (0.72 + 0.54 * ridgeDetail);
        float gullyAO = mix(0.74, 1.08, smoothstep(0.15, 0.88, ridgeDetail));
        vec3 land = mix(mix(chaparral, oakCanyon, canyonDraw * 0.80), sandstone, rockMask) * gullyAO;
        float haze = clamp(1.0 - exp(-max(0.0, hit.t - 1000.0) * 0.000105), 0.0, 0.34);
        vec3 marineTint = mix(vec3(0.086, 0.116, 0.154), vec3(0.132, 0.160, 0.196), smoothstep(80.0, 700.0, h));
        surf.albedo = mix(land, marineTint, haze);
        surf.roughness = mix(0.96, 0.86, rockMask);
        float ndotvBase = max(0.0, dot(baseN, V));
        float grazeAtten = smoothstep(0.08, 0.38, ndotvBase);
        float sgnA = (nA.x >= 0.5) ? -1.0 : 1.0;
        vec2 g1 = nA.yz * (sgnA * 0.52);
        vec2 g2 = nB.yz * 0.312;
        vec2 g3 = nS2.yz * 0.418;
        vec2 mg = g1 * 0.45 + g2 * 0.36 + g3 * 0.24;
        vec3 candN = safeNormalize(baseN + vec3(mg.x, 0.0, mg.y) * ((0.46 + 0.26 * rockMask) * grazeAtten), baseN);
        if (dot(candN, V) < max(0.08, ndotvBase * 0.65)) {
            candN = safeNormalize(mix(baseN, candN, 0.35), baseN);
        }
        surf.normal = candN;
        break;
    }
    default: break;
    }
}

#endif // AETHER_SURFACE_FLORA_GLSL
