// Fast deterministic world/UV-space photographic micro-weathering, surface breakup & avatar/vehicle/destruction realism.
// Modular dispatcher delegating domain detail to:
//   - surface_arch.glsl        (architecture, sidewalks, roads, stucco, shakes, metal, interiors)
//   - surface_character.glsl   (avatar skin, fabric, hair, sneakers, leggings)
//   - surface_flora.glsl       (hedges, palms, lawns, beach sand, bluffs, mountains)
//   - surface_water.glsl       (glazing, clear glass, Santa Barbara Channel Pacific Ocean & Lagoon)
//   - surface_destruction.glsl (fracture cores, framing internals & PBR bullet craters)
// Runs ONLY on primary G-Buffer hits (~0.03 ms); zero temporal flicker and zero GI/Spec/DI cost!

float coastalFadeOut(float lo, float hi, float x) {
    return 1.0 - smoothstep(lo, hi, x);
}

#include "surface_arch.glsl"
#include "surface_character.glsl"
#include "surface_flora.glsl"
#include "surface_water.glsl"
#include "surface_destruction.glsl"

void applyCoastalSurfaceRealism(MaterialGPU mat, HitSurface hit, vec3 V, inout SurfaceSample surf) {
    uint tag = (mat.gltfAuthored >> 8u) & 0xFFu;
    if (tag >= 31u && tag <= 38u) {
        // Vehicle optical lamps & lenses: visible aperture radiance without registering moving triangle lights.
        vec2 st = 2.0 * hit.uv - 1.0;
        uint family = (mat.gltfAuthored >> 16u) & 7u;
        bool head = tag == 31u, reverseLamp = tag == 34u, red = tag == 32u || tag == 33u;
        bool strip = family == 4u || (red && abs(hit.partPos.x) < .16);
        bool sealed = family == 2u;
        float face = clamp(abs(dot(hit.normal, V)), 0., 1.);
        float pitch = 2. * abs(uCam.invProj[1][1]) * hit.t / max(1., float(uSettings.height));
        float resolved = 1. - smoothstep(.001, .007, pitch / max(face, .2));
        vec2 tilt = vec2(dot(hit.tangent, V), dot(hit.bitangent, V));
        vec2 travel = tilt * inversesqrt(1.585 * 1.585 - 1. + face * face);
        bool roundDie = !strip && (family == 0u || sealed || head);
        vec2 q = st;
        if (roundDie) q.y *= sqrt(max(0., 1. - st.x * st.x));
        float edge = roundDie ? length(q) : pow(pow(abs(q.x), 6.) + pow(abs(q.y), 6.), 1. / 6.);
        vec2 well = q - travel * (head ? .43 : strip ? .08 : .24);
        float r = length(well);
        float lip = smoothstep(.81, .87, edge) * (1. - smoothstep(.89, .98, edge));
        float seat = 1. - smoothstep(.76, .91, edge);
        float core = exp(-dot(well, well) * (sealed ? 9. : 16.));
        float ring = exp(-130. * (r - .61) * (r - .61));
        float flux;
        if (strip && !head) {
            float feed = .5 + .5 * cos(60. * well.x);
            flux = (.28 + .72 * exp(-3.5 * well.y * well.y)) * (.82 + .18 * mix(.5, feed, resolved));
        } else if (head) {
            float grooves = .5 + .5 * cos(44. * well.x + 1.8 * sin(9. * well.y));
            float reflector = .5 + .5 * cos(19. * well.y);
            flux = sealed ? (.11 + .42 * core + .18 * ring + .26 * mix(.5, grooves, resolved))
                          : (.045 + .78 * core + .26 * ring + .11 * mix(.5, reflector, resolved));
            flux *= .23 + .77 * pow(face, sealed ? 4. : 7.);
        } else {
            vec2 grid = well * (family == 1u ? vec2(40., 19.) : vec2(28., 23.));
            float prism = .64 + .21 * cos(grid.x + 1.2 * sin(grid.y)) + .15 * cos(grid.y);
            float flutes = .5 + .5 * cos(42. * r);
            flux = (.15 + .43 * exp(-2.6 * r * r) + .36 * ring + .15 * mix(.5, flutes, resolved))
                 * mix(.64, prism, resolved) * (.59 + .41 * face);
        }
        vec3 glass = head || reverseLamp ? vec3(.56, .53, .47) :
                     red ? vec3(.32, .0014, .0005) : vec3(.52, .069, .001);
        vec3 outputRGB = head ? (sealed ? vec3(26500., 19700., 12200.) : vec3(34500., 30500., 24500.)) :
                         reverseLamp ? vec3(3850., 3270., 2430.) :
                         red ? vec3(1., .0018, .00045) * (tag == 32u ? 2350. : 13200.) :
                               vec3(12700., 1820., 4.);
        surf.albedo = glass * (.045 + .29 * flux + .48 * lip);
        surf.roughness = mix(.22, .09, lip);
        surf.emissive += outputRGB * (flux * seat + .026 * lip + .004);
        return;
    }
    if ((tag >= 28u && tag <= 30u) || tag == 39u) {
        // Vehicle bodywork lacquer, enamel, laminated glass & tires
        vec3 p = hit.partPos;
        float incidence = clamp(abs(dot(surf.normal, V)), .16, 1.);
        float footprint = 2. * abs(uCam.invProj[1][1]) * hit.t / (max(1., float(uSettings.height)) * incidence);
        float nearDetail = 1. - smoothstep(.002, .011, footprint);
        float broad = 1. - smoothstep(.012, .065, footprint);
        if (broad <= 0.) return;
        float deposit = valueNoise3D(p * 8.5);
        float grain = valueNoise3D(p * 47. + vec3(.31, .89, 2.7)) - .5;
        float grit = (deposit - .5) * broad + grain * .42 * nearDetail;
        if (tag == 29u) {
            surf.roughness = clamp(surf.roughness + .012 * grit, .021, .052);
            return;
        }
        if (tag == 30u) {
            float wear = clamp(.48 + .35 * grit, 0., 1.);
            surf.albedo = mix(surf.albedo, vec3(.082, .073, .062), wear * .24 * broad);
            surf.roughness = clamp(surf.roughness + .12 * grit, .58, .91);
            return;
        }
        float cavity = 1. - clamp(hit.color.r, 0., 1.);
        float skirt = 1. - smoothstep(.18, .66, p.y);
        float dust = broad * clamp((.055 + .13 * deposit) * skirt + .16 * cavity, 0., .24);
        float wet = clamp(uSettings.weatherFx.x, 0., 1.);
        dust *= 1. - .8 * wet;
        surf.albedo = mix(surf.albedo, vec3(.115, .092, .067) * hit.color.rgb, dust);
        surf.roughness = clamp(surf.roughness + .31 * dust + .052 * grit, .045, .93);
        if (tag == 28u && nearDetail > 0.) {
            float other = valueNoise3D(p * 52. + vec3(8.1, 4.2, 3.6)) - .5;
            vec3 slope = hit.tangent * grain + hit.bitangent * other;
            surf.normal = safeNormalize(surf.normal + slope * nearDetail * .028, surf.normal);
        }
        return;
    }
    if (tag == 0u) return;
    bool sceneAgnosticTag = (tag == 5u || tag == 6u || tag == 8u || tag == 13u || tag == 14u || (tag >= 44u && tag <= 50u));
    if (!sceneAgnosticTag && uSettings.envMapParams.z >= -1.5) return;

    float normDev = max(0.0, 1.0 - max(0.0, dot(surf.normal, hit.normal)));
    float distFade = (1.0 - smoothstep(3.5, 48.0, hit.t));
    float pxFoot = 2.0 * abs(uCam.invProj[1][1]) * hit.t / max(1.0, float(uSettings.height));
    float nyquistFine = 1.0 - smoothstep(0.004, 0.022, pxFoot);
    float nyquistMed  = 1.0 - smoothstep(0.012, 0.060, pxFoot);

    if (tag >= 44u && tag <= 50u) {
        applyDestructionSurfaceDetail(tag, hit, V, distFade, nyquistFine, nyquistMed, surf);
    } else if (tag == 5u || tag == 6u || tag == 8u || tag == 13u || tag == 14u) {
        applyCharacterSurfaceDetail(tag, hit, V, normDev, nyquistFine, surf);
    } else if (tag == 11u || tag == 23u || tag == 27u) {
        applyWaterAndGlassDetail(tag, hit, V, distFade, surf);
    } else if (tag == 7u || tag == 10u || tag == 12u || (tag >= 40u && tag <= 43u)) {
        applyFloraSurfaceDetail(tag, hit, V, normDev, distFade, nyquistFine, nyquistMed, surf);
    } else {
        applyArchSurfaceDetail(tag, hit, V, normDev, distFade, nyquistFine, nyquistMed, surf);
    }
}

// Keep all weather data and both layer normals in the existing gbuffer.
// Encode two lacquer slopes, flake variation and rain exposure in the
// mantissa of a finite positive float. Only valid for painted primaries.
float vehicleLayerMeta(HitSurface hit, vec3 N, vec3 V, float metal, float rain) {
    float pixel = 2. * abs(uCam.invProj[1][1]) * hit.t /
                  (max(1., float(uSettings.height)) * max(.1, abs(dot(N, V))));
    vec3 p = hit.partPos;
    vec3 tilt = vec3(0.);
    float gain = 0.;
    if (pixel < .018) {
        vec3 ripple = vec3(valueNoise3D(p * 73.), valueNoise3D(p * 81. + 2.7), valueNoise3D(p * 77. + 9.3)) - .5;
        tilt = ripple * .0022 * (1. - smoothstep(.003, .018, pixel));
        if (pixel < .004) {
            vec3 fine = vec3(valueNoise3D(p * 419.), valueNoise3D(p * 468. + 4.3), valueNoise3D(p * 439. + 8.1)) - .5;
            tilt += fine * .0012 * (1. - smoothstep(.0007, .004, pixel));
            if (metal > .01) {
                float cluster = valueNoise3D(p * 639. + 11.) - .5;
                float micro = valueNoise3D(p * 3125. + 5.) - .5;
                gain = (.80 * cluster * (1. - smoothstep(.00048, .0024, pixel)) +
                        1.12 * micro * (1. - smoothstep(.00008, .00045, pixel))) * (metal < .2 ? .45 : 1.);
            }
        }
    }
    vec3 t, b;
    buildONB(N, t, b);
    vec3 slope = tilt - N * dot(tilt, N);
    uvec2 q = uvec2(round(clamp(vec2(dot(slope, t), dot(slope, b)) * 2400., -31., 31.)) + 31.);
    uint exposure = rain <= -1. ? 1u + uint(round(clamp(-rain - 1., 0., 1.) * 62.)) : 0u;
    uint flake = uint(round(15. * gain) + 15.);
    return uintBitsToFloat(0x3f800000u | q.x | (q.y << 6u) | (flake << 12u) | (exposure << 17u));
}
