// Domain shader: Architectural finishes, sidewalks, roads, stucco, shakes, metal & interior materials
// Tags: 1, 2, 3, 4, 9, 15, 16, 17, 18, 19, 20, 21, 22
#ifndef AETHER_SURFACE_ARCH_GLSL
#define AETHER_SURFACE_ARCH_GLSL

void applyArchSurfaceDetail(uint tag, HitSurface hit, vec3 V, float normDev, float distFade,
                            float nyquistFine, float nyquistMed, inout SurfaceSample surf) {
    switch (tag) {
    case 1u: {
        // 1: Weathered California sidewalk & curb concrete (organic mineral/oil blotches, broom-finish striations, grit & gutter grime)
        vec2 p = hit.pos.xz;
        float broad = valueNoise2D(p * 0.34 + vec2(3.1, 7.4)) * 0.58
                    + valueNoise2D(p * 1.45 + vec2(11.7, 2.3)) * 0.42;
        float stain = valueNoise2D(p * 0.16 + vec2(19.2, 5.8)) * 0.62
                    + valueNoise2D(p * 0.72 + vec2(4.9, 13.1)) * 0.38;
        float grit  = valueNoise2D(p * 22.0 + vec2(4.5, 9.1)) * 0.52
                    + valueNoise2D(p * 64.0 + vec2(1.3, 6.7)) * 0.48;
        float isFlat = smoothstep(0.65, 0.90, abs(hit.geomN.y));
        float broomFade = isFlat * distFade;
        vec3 broomG = (broomFade > 0.02) ? valueNoise2DGrad(vec2(p.x * 8.0, p.y * 92.0) + vec2(2.4, 5.1)) : vec3(0.5, 0.0, 0.0);
        float broom = broomG.x;
        float stainDark = smoothstep(0.40, 0.82, stain) * 0.30;
        float valMod = (0.76 + 0.42 * broad - stainDark) * (0.88 + 0.24 * grit) * mix(1.0, 0.96 + 0.08 * broom, broomFade);
        vec3 tempTint = mix(vec3(0.92, 0.95, 1.04), vec3(1.06, 1.00, 0.91), broad);
        float isCurbSide = 1.0 - isFlat;
        float curbBevel = smoothstep(0.35, 0.82, abs(hit.geomN.y)) * coastalFadeOut(0.30, 0.70, abs(hit.geomN.y)) * 0.14;
        float runoff = isCurbSide * smoothstep(0.45, 0.85, valueNoise2D(vec2(p.x * 2.4 + p.y * 2.4, hit.pos.y * 0.9))) * 0.14;
        float gutterGrime = clamp(coastalFadeOut(-0.02, 0.20, hit.pos.y) * 0.26 + isCurbSide * coastalFadeOut(-0.02, 0.32, hit.pos.y) * 0.22 + runoff, 0.0, 0.44);
        float cav = 1.0 - clamp(normDev * 0.76 * distFade, 0.0, 0.38);
        surf.albedo *= valMod * tempTint * (1.0 - gutterGrime + curbBevel) * cav;
        // Authentic chipped, sun-faded Isla Vista red fire-zone curb paint synced to actual hydrants (X = 76.5, 113.5, 158.0)
        float roadZ = 13.34 + 0.18 * p.x;
        float dCurbZ = abs(abs(p.y - roadZ) - 4.46);
        float nearHydrant = max(max(coastalFadeOut(3.6, 4.4, abs(p.x - 76.5)), coastalFadeOut(3.8, 4.6, abs(p.x - 113.5))),
                                coastalFadeOut(3.6, 4.4, abs(p.x - 158.0)));
        float curbHeightBand = smoothstep(-0.49, -0.44, hit.pos.y) * (1.0 - smoothstep(-0.34, -0.31, hit.pos.y));
        float paintZone = nearHydrant * curbHeightBand * (1.0 - smoothstep(0.08, 0.24, dCurbZ)) * smoothstep(20.0, 26.0, p.x);
        if (paintZone > 0.02) {
            float chipNoise = valueNoise2D(p * 19.0 + vec2(3.7, 9.2)) * 0.55 + valueNoise2D(p * 54.0) * 0.45;
            float scuff = smoothstep(0.32, 0.72, chipNoise - curbBevel * 1.6);
            float redMask = paintZone * scuff;
            vec3 fadedFireRed = mix(vec3(0.38, 0.032, 0.022), vec3(0.52, 0.048, 0.030), grit);
            surf.albedo = mix(surf.albedo, fadedFireRed, redMask * 0.88);
            surf.roughness = mix(surf.roughness, 0.58 + 0.14 * (1.0 - grit), redMask);
        }
        surf.roughness = clamp(surf.roughness + (grit - 0.5) * 0.28 + (0.5 - broad) * 0.18, 0.42, 0.97);
        if (distFade > 0.05) {
            vec2 g = valueNoise2DGrad(p * 34.0).yz * 0.50;
            float bZ = broomG.z * 0.70 * isFlat;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * g.x + hit.bitangent * (g.y + bZ * 0.55)) * (0.22 * distFade), surf.normal);
        }
        break;
    }
    case 2u: {
        // 2a: World-space 3D triplanar Monterey-shale & sandstone coastal bluffs (ZERO UV stretching at any cliff angle!)
        if (hit.pos.y < -0.55 && hit.pos.z > 62.0) {
            vec3 wp = hit.pos;
            surf.normal = safeNormalize(hit.normal, vec3(0.0, 0.0, 1.0));
            float strataWave = 0.24 * valueNoise2D(wp.xz * 0.085) + 0.10 * valueNoise2D(wp.xz * 0.29 + 4.7)
                             + 0.035 * valueNoise2D(wp.xz * 0.95 + 11.2);
            float yBand = wp.y + strataWave;
            float bedA = 0.5 + 0.5 * sin(yBand * 4.4 + 0.75 * sin(yBand * 1.4));
            float bedCrevice = pow(max(0.0, 1.0 - abs(sin(yBand * 2.9 + 0.55 * valueNoise2D(wp.xz * 0.20)))), 5.0);
            float bedB = valueNoise3D(vec3(wp.x * 0.22, yBand * 3.1, wp.z * 0.22));
            float grain = valueNoise3D(wp * 5.2) * 0.52 + valueNoise3D(wp * 19.0 + vec3(3.1, 7.2, 1.9)) * 0.48;
            float tafoni = smoothstep(0.66, 0.90, valueNoise3D(vec3(wp.x * 3.2, wp.y * 2.0, wp.z * 3.2) + vec3(8.1, 2.3, 4.7)));
            float fracture = valueNoise3D(vec3(wp.x * 2.1, wp.y * 0.45, wp.z * 2.1) + vec3(5.4, 1.8, 9.2));
            vec3 buffSand  = vec3(0.46, 0.37, 0.25);
            vec3 siltShale = vec3(0.20, 0.15, 0.105);
            vec3 ironOxide = vec3(0.35, 0.22, 0.13);
            vec3 rockCol = mix(siltShale, buffSand, smoothstep(0.16, 0.85, bedA * 0.58 + bedB * 0.42));
            rockCol = mix(rockCol, ironOxide, smoothstep(0.55, 0.86, fracture) * 0.36);
            rockCol *= (1.0 - 0.34 * bedCrevice) * (1.0 - 0.22 * tafoni);
            float toeDamp = coastalFadeOut(-9.6, -7.2, wp.y);
            rockCol *= (0.76 + 0.42 * grain) * (1.0 - 0.28 * toeDamp);
            surf.albedo = rockCol;
            surf.roughness = clamp(0.88 + (0.5 - grain) * 0.14 + 0.08 * tafoni - toeDamp * 0.14, 0.64, 0.97);
            if (distFade > 0.03) {
                vec3 grad = valueNoise3DGrad(wp * 7.5).yzw * 1.20;
                grad.y += 0.55 * cos(yBand * 4.4);
                grad -= surf.normal * dot(grad, surf.normal);
                surf.normal = safeNormalize(surf.normal + grad * (0.46 * distFade), surf.normal);
            }
            return;
        }
        // 2b: Sun-baked troweled California stucco (broad plaster mottling, vertical rain/salt streaks beneath sills/eaves, bottom-35cm coastal dampness & sand grain)
        vec3 wp = hit.pos;
        float mottle = valueNoise3D(wp * 0.52 + vec3(2.3, 1.7, 5.1)) * 0.62
                     + valueNoise3D(wp * 1.95 + vec3(8.1, 4.2, 1.9)) * 0.38;
        float streakFine = valueNoise3D(vec3(wp.x * 4.2, wp.y * 0.28, wp.z * 4.2) + vec3(6.2, 0.9, 3.4));
        float streakWide = valueNoise3D(vec3(wp.x * 1.6, wp.y * 0.18, wp.z * 1.6) + vec3(13.4, 2.7, 8.1));
        float isWall = coastalFadeOut(0.20, 0.55, abs(hit.geomN.y));
        float dampBase = isWall * coastalFadeOut(-0.30, 0.14, wp.y);
        float baseSplash = min(0.12, isWall * coastalFadeOut(-0.18, 0.58, wp.y) * 0.10 + dampBase * 0.06);
        float dripZone = max(max(coastalFadeOut(0.0, 0.42, abs(wp.y - 0.62)), coastalFadeOut(0.0, 0.45, abs(wp.y - 3.72))),
                             max(coastalFadeOut(0.0, 0.50, abs(wp.y - 2.48)), coastalFadeOut(0.0, 0.55, abs(wp.y - 5.38))));
        float streakDark = min(0.065, isWall * smoothstep(0.50, 0.88, streakFine * 0.65 + streakWide * 0.35) * (0.04 + 0.04 * dripZone));
        float saltEfflor = min(0.035, isWall * smoothstep(0.76, 0.94, streakFine) * dampBase * 0.045);
        float cav = 1.0 - clamp(normDev * 0.48 * distFade, 0.0, 0.24);
        float stLum = luminance(surf.albedo);
        vec3 restrainedStucco = mix(surf.albedo, vec3(stLum), 0.18) * vec3(0.97, 1.00, 1.025);
        float mottleMod = 0.96 + 0.08 * mottle;
        surf.albedo = restrainedStucco * (mottleMod - baseSplash - streakDark) * cav
                    + vec3(0.09, 0.09, 0.085) * saltEfflor;
        surf.roughness = clamp(0.81 + (0.5 - mottle) * 0.08 - dampBase * 0.06, 0.72, 0.90);
        if (distFade > 0.10) {
            vec2 sg = valueNoise3DGrad(wp * 22.0).yz * 0.36;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * sg.x + hit.bitangent * sg.y) * (0.11 * distFade), surf.normal);
        }
        break;
    }
    case 3u: {
        // 3: Exterior painted wood / enamel railings, posts & metallic trim (coastal chalking, patina & joint AO)
        float wear = valueNoise3D(hit.pos * 1.6 + vec3(4.1, 2.7, 8.3)) * 0.65
                   + valueNoise3D(hit.pos * 6.5 + vec3(1.2, 5.4, 3.8)) * 0.35;
        float cav = 1.0 - clamp(normDev * 0.42 * distFade, 0.0, 0.19);
        surf.albedo *= (0.91 + 0.15 * wear) * cav;
        surf.roughness = clamp(surf.roughness + (wear - 0.5) * 0.16, (surf.metallic > 0.25) ? 0.28 : 0.39, 0.68);
        break;
    }
    case 4u: {
        // 4: Photorealistic Del Playa asphalt (crushed-basalt & sparkling quartz aggregate, meandering glossy tar cracks, tire sheen & gutter grit)
        vec2 p = hit.pos.xz;
        float isFlat = smoothstep(0.60, 0.90, abs(hit.geomN.y));
        float baseLum = luminance(surf.albedo);
        float across=abs(p.y-(60.73+.178*(p.x-263.)));
        if(p.x>217.)across=min(across,min(abs(p.y-12.),abs(p.y+61.7)));
        if(p.y<13.)across=min(across,abs(p.x-447.8));
        float gutterProx = smoothstep(2.96,3.75,across);
        float smearHi = smoothstep(0.12, 0.26, baseLum);
        float seamFix = clamp(smearHi * (0.64 + 0.28 * gutterProx), 0.0, 0.90);
        surf.albedo = mix(surf.albedo, surf.albedo * (0.135 / max(baseLum, 1e-4)), seamFix);
        float macroWear = valueNoise2D(p * 0.22 + vec2(9.4, 2.1)) * 0.62
                        + valueNoise2D(p * 0.85 + vec2(3.1, 6.7)) * 0.38;
        float track=across+.12*(macroWear-.5);
        float lane=1.-smoothstep(.07,.45,min(abs(track-.94),abs(track-2.58)));
        float tireTrack = smoothstep(0.55, 0.92, lane) * (0.55 + 0.45 * macroWear) * isFlat;
        float aggCoarse = valueNoise2D(p * 24.0 + vec2(3.7, 8.2));
        vec3 aggMedG    = (distFade > 0.04) ? valueNoise2DGrad(p * 68.0 + vec2(7.1, 1.5)) : vec3(valueNoise2D(p * 68.0 + vec2(7.1, 1.5)), 0.0, 0.0);
        float fineFade  = coastalFadeOut(6.0, 28.0, hit.t);
        vec3 aggFineG   = (fineFade > 0.01) ? valueNoise2DGrad(p * 156.0 + vec2(2.9, 11.4)) : vec3(0.5, 0.0, 0.0);
        float aggMed    = aggMedG.x;
        float aggFine   = mix(0.5, aggFineG.x, fineFade);
        float agg = aggCoarse * 0.34 + aggMed * 0.38 + aggFine * 0.28;
        float quartzSparkle = smoothstep(0.75, 0.94, aggFine) * smoothstep(0.45, 0.85, aggMed) * distFade;
        float crackFade = isFlat * (1.0 - smoothstep(2.5, 38.0, hit.t));
        float tarMask = 0.0;
        if (crackFade > 0.01) {
            float crackZone = smoothstep(0.44, 0.72, valueNoise2D(p * 0.17 + vec2(5.1, 11.3)));
            if (crackZone > 0.01) {
                vec2 warp = vec2(valueNoise2D(p * 0.46 + vec2(4.2, 9.1)), valueNoise2D(p * 0.46 + vec2(17.3, 2.8))) * 1.15;
                float cField = abs(valueNoise2D(p * 0.56 + warp) - 0.50);
                tarMask = (1.0 - smoothstep(0.006, 0.022, cField)) * crackZone * crackFade;
            }
        }
        float ribbon = p.y - (60.73 + .178*(p.x-263.));
        float block = floor((p.x-268.)/32.);
        float offset = valueNoise2D(vec2(block, 32.7));
        float chainage = mod(p.x-268.,32.) - 6. - offset*12.;
        float margin = max(abs(chainage+.17*ribbon)-.23-.45*offset,
                           abs(ribbon-1.92*sign(offset-.48))-2.18);
        float edge = margin + .035*(aggMed-.5) + .08*(macroWear-.5);
        float filterWidth = clamp(hit.t*.0015,.009,.25);
        float repair = (1.-smoothstep(-filterWidth,filterWidth,edge))*isFlat
                       *smoothstep(257.,262.,p.x)*(1.-smoothstep(445.,448.,p.x));
        float pitchSeal = repair*(1.-smoothstep(.014,.041+filterWidth,abs(edge)));
        surf.albedo *= 1.-repair*(.34-.16*aggCoarse)-.28*pitchSeal;
        float gutterDamp = gutterProx * isFlat;
        float sandDust = gutterDamp * smoothstep(0.46, 0.82, aggCoarse) * 0.12;
        float gutterDark = gutterDamp * (0.20 + 0.14 * (1.0 - macroWear));
        float cav = 1.0 - clamp(normDev * 0.62 * distFade, 0.0, 0.28);
        vec3 stoneTint = mix(vec3(0.94, 0.95, 1.00), vec3(1.03, 1.01, 0.97), aggCoarse);
        float val = (0.84 + 0.32 * agg) * (0.90 + 0.18 * macroWear) * (1.0 - 0.07 * tireTrack) * (1.0 - gutterDark) * cav;
        surf.albedo = surf.albedo * stoneTint * val + vec3(0.012, 0.013, 0.014) * quartzSparkle;
        surf.albedo = mix(surf.albedo, surf.albedo * vec3(1.06, 1.02, 0.95) + vec3(0.008, 0.007, 0.006), sandDust);
        surf.albedo = mix(surf.albedo, surf.albedo * 0.45 + vec3(0.008, 0.008, 0.010), tarMask);
        float rough = clamp(0.72 + (agg - 0.5) * 0.14 + (0.5 - macroWear) * 0.08 - tireTrack * 0.06, 0.60, 0.84);
        surf.roughness = mix(rough, 0.52, tarMask);
        if (distFade > 0.04) {
            vec2 mG = aggMedG.yz * (0.56 * 0.65) + aggFineG.yz * (0.64 * 0.35 * fineFade);
            float pebbleAmp = (0.30 * distFade) * (1.0 - 0.72 * tarMask);
            surf.normal = safeNormalize(surf.normal + (hit.tangent * mG.x + hit.bitangent * mG.y) * pebbleAmp, surf.normal);
        }
        break;
    }
    case 9u: {
        // 9: Weathered coastal cedar shakes & roof shingles (shake-to-shake warm/umber variation, vertical wood grain & lap shadows)
        vec3 wp = hit.pos;
        float course = wp.y * 4.8 / max(.06, length(hit.geomN.xz));
        float courseId = floor(course);
        float runCoord = (abs(hit.geomN.x) > abs(hit.geomN.z)) ? wp.z : wp.x;
        float shakeId  = floor(runCoord * 5.2 + fract(courseId * 0.37) * 3.1);
        float shakeRnd = valueNoise2D(vec2(shakeId * 1.73 + 2.1, courseId * 2.41 + 5.7));
        float shakeAA  = distFade * nyquistMed;
        float grainFade = distFade * nyquistFine;
        vec4 grainG    = (grainFade > 0.05) ? valueNoise3DGrad(vec3(wp.x * 28.0, wp.y * 4.5, wp.z * 28.0) + vec3(3.1, 1.4, 7.2))
                                            : vec4(0.5, 0.0, 0.0, 0.0);
        float grain    = mix(0.5, grainG.x, grainFade);
        float lapFrac  = fract(course);
        float lapShade = mix(1.0, smoothstep(0.0, 0.16, lapFrac), shakeAA);
        float cav      = 1.0 - clamp(normDev * 0.62 * distFade, 0.0, 0.30);
        vec3 shakeTint = mix(vec3(0.84, 0.82, 0.86), vec3(1.14, 1.01, 0.86), shakeRnd);
        surf.albedo *= mix(vec3(1.0), shakeTint * (0.76 + 0.40 * shakeRnd), 0.55 + 0.45 * shakeAA) * (0.88 + 0.24 * grain) * mix(0.74, 1.0, lapShade) * cav;
        float bumpVar9 = (1.0 - grainFade) * 0.035;
        surf.roughness = sqrt(clamp(surf.roughness * surf.roughness + bumpVar9, 0.24, 0.94));
        surf.roughness = clamp(surf.roughness + (0.5 - grain) * 0.18 + (shakeRnd - 0.5) * 0.12, 0.50, 0.96);
        if (grainFade > 0.05) {
            float gX = grainG.y * 0.45;
            surf.normal = safeNormalize(surf.normal + hit.tangent * (gX * 0.18 * grainFade), surf.normal);
        }
        break;
    }
    case 15u: {
        // 15: Oxidized cast-iron manholes, coastal galvanized flashing, window tracks & weathered street metal
        vec3 wp = hit.pos;
        float pat  = valueNoise3D(wp * 3.2 + vec3(2.1, 6.7, 4.3)) * 0.60
                   + valueNoise3D(wp * 14.0 + vec3(8.5, 1.4, 3.2)) * 0.40;
        vec4 pitG  = (distFade > 0.06) ? valueNoise3DGrad(wp * 42.0 + vec3(4.7, 9.2, 1.8))
                                       : vec4(valueNoise3D(wp * 42.0 + vec3(4.7, 9.2, 1.8)), 0.0, 0.0, 0.0);
        float pit  = pitG.x;
        float rust = smoothstep(0.56, 0.86, valueNoise3D(wp * 2.4 + vec3(11.3, 3.1, 7.6))) * smoothstep(0.38, 0.78, pat);
        float salt = smoothstep(0.64, 0.90, valueNoise3D(wp * 5.8 + vec3(3.9, 8.4, 2.2))) * 0.16;
        float cav  = 1.0 - clamp(normDev * 0.60 * distFade, 0.0, 0.30);
        surf.albedo = surf.albedo * (0.82 + 0.34 * pat) * cav;
        surf.albedo = mix(surf.albedo, vec3(0.24, 0.11, 0.055), rust * 0.42);
        surf.albedo = mix(surf.albedo, surf.albedo + vec3(0.12, 0.12, 0.13), salt);
        surf.roughness = clamp(surf.roughness + (pit - 0.5) * 0.22 + rust * 0.26, 0.39, 0.88);
        if (distFade > 0.06) {
            vec2 pg = pitG.yw * 0.50;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * pg.x + hit.bitangent * pg.y) * (0.18 * distFade), surf.normal);
        }
        break;
    }
    case 16u: {
        // 16: Woven coastal rattan / wicker patio chairs (alternating over-under reed weave relief, reed variation & crevice AO)
        vec3 wp = hit.pos;
        float uW = (abs(hit.geomN.x) > abs(hit.geomN.z)) ? wp.z : wp.x;
        float vW = wp.y + uW * 0.08;
        float cellU = floor(uW * 34.0);
        float cellV = floor(vW * 22.0);
        float fU = fract(uW * 34.0);
        float fV = fract(vW * 22.0);
        float checker = mod(cellU + cellV, 2.0);
        float overWave = (checker < 0.5) ? sin(fU * 3.14159) : sin(fV * 3.14159);
        float reedVar = valueNoise2D(vec2(cellU * 1.7 + 3.1, cellV * 2.3 + 5.7));
        float weaveAO = 0.62 + 0.38 * overWave;
        vec3 reedTint = mix(vec3(0.84, 0.78, 0.72), vec3(1.16, 1.06, 0.90), reedVar);
        surf.albedo *= reedTint * weaveAO * (0.86 + 0.24 * reedVar);
        surf.roughness = clamp(surf.roughness + (0.5 - overWave) * 0.22, 0.44, 0.84);
        if (distFade > 0.08) {
            float gU = (checker < 0.5) ? cos(fU * 3.14159) : 0.0;
            float gV = (checker >= 0.5) ? cos(fV * 3.14159) : 0.0;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * gU + hit.bitangent * gV) * (0.24 * distFade), surf.normal);
        }
        break;
    }
    case 17u: {
        // 17: Interior wide-plank California white oak hardwood (staggered planks, V-bevel seams, cathedral grain & satin polyurethane sheen)
        vec3 wp = hit.pos;
        vec2 p = (abs(hit.geomN.y) > 0.65) ? wp.xz : vec2(wp.x + wp.z, wp.y);
        float plankRow = floor(p.x * 5.6);
        float stagger = fract(plankRow * 0.381966) * 1.4;
        float plankCol = floor((p.y + stagger) * 0.65);
        float pRnd = valueNoise2D(vec2(plankRow * 2.13 + 4.1, plankCol * 3.47 + 1.9));
        float rowF = fract(p.x * 5.6);
        float colF = fract((p.y + stagger) * 0.65);
        float seam = smoothstep(0.0, 0.045, min(rowF, 1.0 - rowF)) * smoothstep(0.0, 0.015, min(colF, 1.0 - colF));
        float grain = valueNoise2D(vec2(p.x * 38.0 + valueNoise2D(p * 3.2) * 1.6, p.y * 4.5));
        vec3 oakTint = mix(vec3(0.91, 0.87, 0.82), vec3(1.09, 1.04, 0.96), pRnd);
        surf.albedo *= oakTint * (0.86 + 0.24 * pRnd) * (0.91 + 0.16 * grain) * mix(0.64, 1.0, seam);
        surf.roughness = clamp(surf.roughness + (0.5 - grain) * 0.10 + (1.0 - seam) * 0.24, 0.39, 0.84);
        break;
    }
    case 18u: {
        // 18: Interior matte eggshell California drywall & satin architectural millwork/cabinets (subtle roller micro-peel & crevice grounding)
        vec3 wp = hit.pos;
        float peel = valueNoise3D(wp * 34.0 + vec3(1.7, 4.3, 2.9));
        float broad = valueNoise3D(wp * 1.1 + vec3(5.2, 2.1, 8.4));
        float cav = 1.0 - clamp(normDev * 0.45 * distFade, 0.0, 0.20);
        surf.albedo *= (0.95 + 0.08 * broad + (peel - 0.5) * 0.04) * cav;
        surf.roughness = clamp(surf.roughness + (peel - 0.5) * 0.08, 0.39, 0.94);
        break;
    }
    case 19u: {
        // 19: Honed coastal Calacatta quartz countertops & large-format limestone porcelain tile (delicate mineral veining & satin stone sheen)
        vec3 wp = hit.pos;
        float mineral = valueNoise3D(wp * 6.5 + vec3(3.1, 7.2, 1.8)) * 0.60
                      + valueNoise3D(wp * 24.0 + vec3(8.4, 2.5, 6.1)) * 0.40;
        float cav = 1.0 - clamp(normDev * 0.48 * distFade, 0.0, 0.22);
        surf.albedo *= (0.92 + 0.14 * mineral) * cav;
        surf.roughness = clamp(surf.roughness + (0.5 - mineral) * 0.10, 0.39, 0.78);
        break;
    }
    case 20u: {
        // 20: Woven coastal linen / boucle upholstery & hand-woven jute rug (tactile cross-weave + soft grazing fabric sheen)
        vec3 wp = hit.pos;
        float weave = valueNoise3D(wp * 42.0 + vec3(2.4, 6.1, 3.8)) * 0.55
                    + valueNoise3D(wp * 115.0 + vec3(7.3, 1.9, 5.2)) * 0.45;
        float ndotv = clamp(dot(surf.normal, V), 0.0, 1.0);
        float sheen = pow(1.0 - ndotv, 2.8) * 0.12;
        float cav = 1.0 - clamp(normDev * 0.60 * distFade, 0.0, 0.26);
        surf.albedo = surf.albedo * (0.86 + 0.26 * weave) * cav + vec3(sheen) * (surf.albedo + vec3(0.05));
        surf.roughness = clamp(surf.roughness + (0.5 - weave) * 0.14 - sheen * 0.30, 0.62, 0.96);
        break;
    }
    case 21u: {
        // 21: Built-up coastal tar-and-gravel flat roof deck (crushed pea-gravel aggregate, ponding mineral rings & weathered bitumen seams)
        vec2 p = hit.pos.xz;
        float broad = valueNoise2D(p * 0.28 + vec2(4.2, 8.1)) * 0.60 + valueNoise2D(p * 1.15 + vec2(9.3, 2.7)) * 0.40;
        vec3 pebG   = (distFade > 0.06) ? valueNoise2DGrad(p * 74.0 + vec2(7.8, 1.2)) : vec3(valueNoise2D(p * 74.0 + vec2(7.8, 1.2)), 0.0, 0.0);
        float peb   = valueNoise2D(p * 26.0 + vec2(3.1, 6.4)) * 0.55 + pebG.x * 0.45;
        float stain = smoothstep(0.45, 0.85, valueNoise2D(p * 0.19 + vec2(12.4, 5.9))) * 0.24;
        float cav   = 1.0 - clamp(normDev * 0.65 * distFade, 0.0, 0.30);
        vec3 gravTint = mix(vec3(0.92, 0.94, 0.98), vec3(1.06, 1.01, 0.93), peb);
        surf.albedo *= gravTint * (0.76 + 0.44 * peb) * (0.88 + 0.22 * broad - stain) * cav;
        surf.roughness = clamp(surf.roughness + (peb - 0.5) * 0.22, 0.56, 0.96);
        if (distFade > 0.06) {
            vec2 g = pebG.yz * 0.56;
            surf.normal = safeNormalize(surf.normal + (hit.tangent * g.x + hit.bitangent * g.y) * (0.24 * distFade), surf.normal);
        }
        break;
    }
    case 22u: {
        // 22: Dusk & storm-reactive coastal streetlamp refractor lens & sconce diffuser
        float duskStorm = clamp(1.32 - uSettings.sunDirIntensity.w * 0.0000095 + uSettings.weatherFx.z * 0.85, 0.12, 1.95);
        surf.emissive += vec3(1.00, 0.80, 0.50) * (1550.0 * duskStorm);
        surf.roughness = 0.35;
        break;
    }
    default: break;
    }
}

#endif // AETHER_SURFACE_ARCH_GLSL
