// Shared Primary Ray G-Buffer Body
// Included by both gbuffer.comp (Compute fallback) and gbuffer.rgen (VK_KHR_ray_tracing_pipeline)

layout(constant_id = 0) const uint SPEC_FAST_PATH = 0u;
layout(constant_id = 1) const uint SPEC_NO_BLEND  = 0u;
#define AETHER_MAY_PROCEDURAL (SPEC_FAST_PATH == 0u)
#define AETHER_NOT_FAST_PATH (SPEC_FAST_PATH != 1u)

#include "common.glsl"
#include "procedural_materials.glsl"
#include "sky.glsl"
#define PRIMARY_CAR_COORDS
#include "rt_shared.glsl"

layout(set = 1, binding = 1, rgba16f)  uniform writeonly image2D uAlbedo;
layout(set = 1, binding = 2, rgba32f)  uniform writeonly image2D uNormalDepth;
layout(set = 1, binding = 3, rgba32f)  uniform writeonly image2D uMotionId;
layout(set = 1, binding = 11, rgba32f) uniform writeonly image2D uGPosDepth;
layout(set = 1, binding = 12, rgba16f) uniform writeonly image2D uGGeomNormal;
layout(set = 1, binding = 17, rgba32f) uniform writeonly image2D uSpecRaw;

#include "coastal_surface.glsl"

// The first 24 records belong exclusively to fire. See TireTraces (batches=16, capacity=256, start=17, words=369).
float rubberCoverage(vec3 p) {
    if(particleEmitters.length()<393) return 0.;
    vec4 info=particleEmitters[MAX_PARTICLE_EMITTERS].params;
    int count=int(info.y);
    float coverage=0.0;
    for(int i=0;i<count;i+=16) {
        ParticleEmitterGPU box=particleEmitters[MAX_PARTICLE_EMITTERS+1u+uint(i/16)];
        if(any(lessThan(p,box.posRadius.xyz)) || any(greaterThan(p,box.colorPower.xyz))) continue;
        for(int j=i;j<min(i+16,count);++j) {
            ParticleEmitterGPU line=particleEmitters[MAX_PARTICLE_EMITTERS+17u+uint(j)];
            vec3 a=p-line.posRadius.xyz, v=line.colorPower.xyz-line.posRadius.xyz;
            vec3 q=a-v*clamp(dot(a.xz,v.xz)/max(dot(v.xz,v.xz),.0001),0.,1.);
            if(abs(q.y)>.050) continue;
            float u=length(q.xz)/line.posRadius.w;
            float tread=.80+.20*cos(22.*u);
            float fade=1.-smoothstep(34.,48.,info.x-line.params.x);
            coverage=max(coverage,(1.-smoothstep(.64,1.,u))*tread*fade*line.colorPower.w);
        }
    }
    return coverage;
}

void main() {
    ivec2 px = AETHER_THREAD_ID;
    if (px.x >= int(uSettings.width) || px.y >= int(uSettings.height)) return;

    uint seed = uint(px.x) * 1973u + uint(px.y) * 9277u + uSettings.frameIndex * 26699u + 17u;
    pcgHash(seed);

    vec3 ro, rd;
    vec2 uv;
    uint sampleIdx = (uSettings.accumFrameCount - 1u) * max(1u, uSettings.spp);
    generatePrimaryCameraRay(px, sampleIdx, seed, ro, rd, uv);

    HitSurface hit;
    vec2 hitDUVdx, hitDUVdy;
    bool hitHasGrad;
    tracePrimaryRayQueryWithGrad(ro, rd, uv, 0.0012, 14000.0, 0x08u, false, hit, hitDUVdx, hitDUVdy, hitHasGrad);

    // =========================================================================
    // TRUE PATH-TRACED FIREARM OPTICS (AR Multi-Coated Glass + Parallax-Free
    // Infinity-Collimated Holographic/Reflex Reticle + Real 3x Optical Lens!)
    // Zero 2D HUD overlays; evaluates physically inside primary ray traversal.
    // =========================================================================
    vec3 opticTrans = vec3(1.0);
    vec3 opticAddEmis = vec3(0.0);
    bool opticHasReticle=false;
    bool passedThroughOptic = false;
    bool didOpticMagnify = false;
    bool didOpticReticle = false;
    vec3 rayOrigin = ro;
    vec3 rayDir = rd;
    if (hit.hit && uCam.opticOriginType.w > 0.5) {
    for (int optBounce = 0; optBounce < 10 && hit.hit; ++optBounce) {
        uint optTag = (materials[hit.materialId].gltfAuthored >> 8u) & 0xFFu;
        if (optTag != 24u && optTag != 25u && optTag != 26u) break;

        passedThroughOptic = true;
        bool isEntryFace = (dot(hit.geomN, rayDir) < 0.0);
        if (isEntryFace) {
            vec3 optN = safeNormalize(hit.normal, -rayDir);
            if (dot(optN, rayDir) > 0.0) optN = -optN;
            float ndotv = clamp(dot(optN, -rayDir), 0.0, 1.0);
            // Physical magnesium-fluoride / broadband AR multi-coating Fresnel reflection (emerald-violet sheen at grazing angles!)
            float fres = 0.014 + 0.30 * pow(1.0 - ndotv, 4.5);
            vec3 reflDir = reflect(rayDir, optN);
            // Lightweight sky reflection avoids inlining the 72-step volumetric cloud marcher into gbuffer.rgen!
            vec3 skyRefl = (uSettings.envMapParams.z < 0.0)
                ? coastalSky(reflDir, normalize(uSettings.sunDirIntensity.xyz))
                : evalSkyAtmosphere(reflDir, false);
            if (!isFiniteVec3(skyRefl)) skyRefl = vec3(0.0);
            vec3 arCoatTint = mix(vec3(0.28, 0.88, 0.56), vec3(0.68, 0.42, 0.92), pow(1.0 - ndotv, 2.2));
            opticAddEmis += opticTrans * skyRefl * arCoatTint * fres * 0.58;
            // Authentic optical crown glass light transmission (~95% broadband AR, faint cool optical tint)
            opticTrans *= mix(vec3(0.94, 0.98, 0.96), vec3(0.80, 0.88, 0.86), fres);
        }

        vec3 optCenter = uCam.opticOriginType.xyz;
        float optType  = uCam.opticOriginType.w;
        vec3 optFwd    = safeNormalize(uCam.opticFwdMag.xyz, rayDir);
        float optMag   = max(1.0, uCam.opticFwdMag.w);
        vec3 optRight  = safeNormalize(uCam.opticRightRad.xyz, vec3(1.0, 0.0, 0.0));
        float optRad   = max(0.008, uCam.opticRightRad.w);
        vec3 optUp     = safeNormalize(uCam.opticUpGlow.xyz, vec3(0.0, 1.0, 0.0));
        float optGlow  = max(0.0, uCam.opticUpGlow.w);

        // 1. Real Path-Traced 3x Optical Magnifier Refraction (Tag 25 = G33 Magnifier Lens!)
        //    Bends ONLY rays entering the physical 3D G33 glass tube while outer world stays true 1x!
        if (optTag == 25u && !didOpticMagnify && optMag > 1.05) {
            didOpticMagnify = true;
            vec3 dLocal = hit.pos - optCenter;
            float rTube = length(vec2(dot(dLocal, optRight), dot(dLocal, optUp))) / max(0.010, optRad * 0.94);
            float angEye = length(rayDir - optFwd * dot(rayDir, optFwd)) / 0.145;
            // Physical optical eyebox shadow vignette (spatial tube + angular head alignment!)
            float tubeVig = 1.0 - smoothstep(0.76, 1.04, max(rTube, angEye));
            opticTrans *= mix(0.04, 1.0, tubeVig);
            vec3 lat = rayDir - optFwd * dot(rayDir, optFwd);
            // Thin-lens angular magnification + slight physical edge barrel distortion
            float pinch = 1.0 + 0.045 * clamp(rTube * rTube, 0.0, 1.2);
            rayDir = safeNormalize(optFwd + (lat / optMag) * pinch, optFwd);
        }

        // 2. True Parallax-Free Infinity-Collimated Holographic / Reflex Reticle (Tag 24 = EOTech / SRO / M4 Collimator Glass!)
        if (optTag == 24u && !didOpticReticle && optType > 0.5 && optGlow > 0.01) {
            didOpticReticle = true;
            // Angular offset in radians between incoming/refracted ray direction and true optical bore axis!
            float ax = dot(rayDir, optRight);
            float ay = dot(rayDir, optUp);
            float rAng = length(vec2(ax, ay));
            // Pixel angular footprint so reticle lines stay razor-crisp regardless of resolution/magnification
            float focalPx = (uCam.position.w / max(1.0, uCam.up.w)) * float(uSettings.height);
            float pxRad = 1.05 / max(200.0, focalPx * ((optMag > 1.05) ? optMag : 1.0));

            float retCore = 0.0;
            float retHalo = 0.0;
            vec3 retColor = vec3(1.0, 0.055, 0.025);

            if (optType < 1.5) {
                // EOTech EXPS3: True 65-MOA segmented ring (0.00945 rad radius) + 4 cardinal ticks + 1-MOA center dot!
                const float r65 = 0.00945;
                float ringDist = abs(rAng - r65);
                // Subtle authentic coherent laser-diode micro-speckle
                float speck = 0.86 + 0.24 * valueNoise2D(vec2(ax, ay) * 2600.0 + vec2(3.1, 7.4));
                float ringLine = 1.0 - smoothstep(pxRad * 0.55, pxRad * 1.45, ringDist);
                float ringGlow = exp(-ringDist / max(pxRad * 3.8, 0.00045)) * 0.36;
                // 4 cardinal stadia ticks crossing the 65-MOA ring at 12, 3, 6, 9 o'clock
                float tickH = (1.0 - smoothstep(pxRad * 0.55, pxRad * 1.40, abs(ay)))
                            * step(r65 - 0.0020, abs(ax)) * (1.0 - step(r65 + 0.0020, abs(ax)));
                float tickV = (1.0 - smoothstep(pxRad * 0.55, pxRad * 1.40, abs(ax)))
                            * step(r65 - 0.0020, abs(ay)) * (1.0 - step(r65 + 0.0020, abs(ay)));
                float dotCore = 1.0 - smoothstep(max(0.00034, pxRad * 0.90), max(0.00062, pxRad * 1.75), rAng);
                float dotGlow = exp(-rAng / max(pxRad * 3.6, 0.00055)) * 0.52;
                retCore = clamp((max(max(ringLine, max(tickH, tickV)), dotCore)) * speck, 0.0, 1.0);
                retHalo = clamp((ringGlow + dotGlow) * speck, 0.0, 1.0);
            } else if (optType < 2.5) {
                // Benelli M4 Tactical Reflex: 28-MOA buckshot pattern circle + bright 4-MOA crimson-amber dot
                const float rPat = 0.0058;
                float ringLine = (1.0 - smoothstep(pxRad * 0.55, pxRad * 1.45, abs(rAng - rPat))) * 0.55;
                float dotCore = 1.0 - smoothstep(max(0.00068, pxRad * 1.1), max(0.00105, pxRad * 2.0), rAng);
                float dotGlow = exp(-rAng / max(pxRad * 4.2, 0.00085)) * 0.50;
                retColor = vec3(1.0, 0.14, 0.03);
                retCore = clamp(max(ringLine, dotCore), 0.0, 1.0);
                retHalo = dotGlow;
            } else {
                // CYBR-2011 Trijicon SRO: Ultra-crisp 2.5-MOA competition crimson LED reflex dot!
                float dotCore = 1.0 - smoothstep(max(0.00058, pxRad * 1.05), max(0.00095, pxRad * 1.90), rAng);
                float dotGlow = exp(-rAng / max(pxRad * 4.2, 0.00078)) * 0.52;
                retColor = vec3(1.0, 0.045, 0.020);
                retCore = dotCore;
                retHalo = dotGlow;
            }

            // Physical HDR emission calibrated to read vividly against Sunny-16 California daylight!
            float sunBoost = max(18000.0, uSettings.sunDirIntensity.w * 0.42);
            opticHasReticle = opticHasReticle || ((retCore + retHalo) * optGlow > 0.001);
            opticAddEmis += opticTrans * retColor * ((retCore * 1.35 + retHalo * 0.28) * sunBoost * optGlow);
        }

        // Advance primary ray straight through the optical glass element!
        rayOrigin = hit.pos + rayDir * 0.0005;
        tracePrimaryRayQueryWithGrad(rayOrigin, rayDir, uv, 0.00025, 14000.0, 0x08u, false, hit, hitDUVdx, hitDUVdy, hitHasGrad);
    }
    }

    if (!hit.hit) {
        vec4 prevClip = uCam.prevViewProj * vec4(uCam.prevPosition.xyz + rayDir * 20000.0, 1.0);
        vec2 skyMv = (prevClip.w > 1e-4)
            ? (uv - ((prevClip.xy / prevClip.w) * 0.5 + 0.5))
            : vec2(2.0);

        imageStore(uGPosDepth, px, vec4(rayDir, -1.0));
        imageStore(uNormalDepth, px, vec4(-rayDir, 20000.0));
        imageStore(uGGeomNormal, px, vec4(-rayDir, 1.0));
        imageStore(uAlbedo, px, vec4(opticTrans, 1.0));
        if (opticHasReticle || (passedThroughOptic && dot(rayDir,rd)<0.99995)) skyMv=vec2(2.0);
        imageStore(uMotionId, px, vec4(skyMv, 0.0, 0.0));
        imageStore(uSpecRaw, px, vec4(passedThroughOptic ? opticAddEmis : vec3(0.0), 20000.0));
        return;
    }

    MaterialGPU mat = materials[hit.materialId];
    vec3 V = -rayDir;
    vec4 primaryWater=vec4(0.);
    float rainMeta=0.0;
    SurfaceSample surf;
    if (SPEC_NO_BLEND == 0u && (mat.gltfAlphaMode == 3u || (mat.gltfAlphaMode == 0u && mat.baseColor.a < -0.001))) {
        vec3 accumPremulAlb  = vec3(0.0);
        vec3 accumPremulEmis = vec3(0.0);
        float accumTrans     = 1.0;
        HitSurface firstBlendHit = hit;
        SurfaceSample firstBlendSurf;
        bool hadFirst = false;

        for (int layer = 0; layer < 3; ++layer) {
            bool isBlendLayer = (mat.gltfAlphaMode == 3u) || (mat.gltfAlphaMode == 0u && mat.baseColor.a < -0.001);
            if (!isBlendLayer) break;
            SurfaceSample dSurf = resolveSurfaceWithGrad(mat, hit, V, hitDUVdx, hitDUVdy, hitHasGrad);
            if ((mat.gltfAuthored & 2u) != 0u) {
                dSurf.emissive += dSurf.albedo;
                dSurf.albedo = vec3(0.0);
                dSurf.roughness = 1.0;
                dSurf.metallic = 0.0;
            }
            vec4 dTex = (mat.albedoTex >= 0)
                ? (hitHasGrad ? textureGrad(uTextures[nonuniformEXT(mat.albedoTex)], hit.uv, hitDUVdx, hitDUVdy)
                              : textureLod(uTextures[nonuniformEXT(mat.albedoTex)], hit.uv, 0.0))
                : vec4(1.0);
            float dAlpha = (mat.gltfAlphaMode == 3u)
                ? clamp(dTex.a * mat.gltfAlphaFactor * hit.color.a, 0.0, 1.0)
                : clamp(dTex.a * min(1.0, (-mat.baseColor.a) * 1.85), 0.0, 0.92);
            if (!hadFirst) {
                firstBlendHit = hit;
                firstBlendSurf = dSurf;
                hadFirst = true;
            }
            float w = accumTrans * dAlpha;
            accumPremulAlb  += w * dSurf.albedo;
            accumPremulEmis += w * dSurf.emissive;
            accumTrans      *= (1.0 - dAlpha);
            if (accumTrans < 0.02 || hit.t >= 13999.0) {
                hit.hit = false;
                break;
            }
            HitSurface nextHit;
            vec2 nDUVdx = vec2(0.0), nDUVdy = vec2(0.0);
            bool nHasGrad = false;
            tracePrimaryRayQueryWithGrad(rayOrigin, rayDir, uv, hit.t + 0.0005, 14000.0, 0x08u, (layer == 2), nextHit, nDUVdx, nDUVdy, nHasGrad);
            hit = nextHit;
            hitDUVdx = nDUVdx;
            hitDUVdy = nDUVdy;
            hitHasGrad = nHasGrad;
            if (!hit.hit) break;
            mat = materials[hit.materialId];
        }

        float blendCov = clamp(1.0 - accumTrans, 0.0, 1.0);
        if (hit.hit) {
            surf = resolveSurfaceWithGrad(mat, hit, V, hitDUVdx, hitDUVdy, hitHasGrad);
            if ((mat.gltfAuthored & 2u) != 0u) {
                surf.emissive += surf.albedo;
                surf.albedo = vec3(0.0);
                surf.roughness = 1.0;
                surf.metallic = 0.0;
            }
            surf.albedo    = surf.albedo * accumTrans + accumPremulAlb;
            surf.emissive  = surf.emissive * accumTrans + accumPremulEmis;
            surf.roughness = mix(surf.roughness, firstBlendSurf.roughness, blendCov);
            surf.metallic  = mix(surf.metallic,  firstBlendSurf.metallic,  blendCov);
            surf.normal    = safeNormalize(mix(surf.normal, firstBlendSurf.normal, blendCov), surf.normal);
        } else {
            hit = firstBlendHit;
            mat = materials[hit.materialId];
            surf = firstBlendSurf;
            vec3 skyBehind = evalCameraSky(rayDir);
            if (!isFiniteVec3(skyBehind)) skyBehind = vec3(0.0);
            surf.albedo    = accumPremulAlb;
            surf.emissive  = accumPremulEmis + skyBehind * accumTrans;
            surf.roughness = mix(1.0, firstBlendSurf.roughness, blendCov);
            surf.metallic  = firstBlendSurf.metallic * blendCov;
        }
    } else {
        surf = resolveSurfaceWithGrad(mat, hit, V, hitDUVdx, hitDUVdy, hitHasGrad, rainMeta, primaryWater);
        if ((mat.gltfAuthored & 2u) != 0u) {
            surf.emissive += surf.albedo;
            surf.albedo = vec3(0.0);
            surf.roughness = 1.0;
            surf.metallic = 0.0;
        } else {
            applyCoastalSurfaceRealism(mat, hit, V, surf);
            if(((mat.gltfAuthored>>8u)&255u)==39u)
                rainMeta=vehicleLayerMeta(hit,surf.normal,V,surf.metallic,rainMeta);
        }
    }

    if (passedThroughOptic) {
        surf.albedo *= opticTrans;
        surf.emissive = surf.emissive * opticTrans + opticAddEmis;
    }

    if(abs(hit.geomN.y)>.75 && !hit.isDynamic) {
        float rubber=rubberCoverage(hit.pos);
        surf.albedo*=1.-.79*rubber;
        surf.roughness=mix(surf.roughness,.69,rubber);
    }
    bool isSpecularLike = isSpecularLikeMaterial(mat, surf.metallic, surf.roughness, surf.albedo, surf.emissive);
    vec3 primaryAlbedo = isSpecularLike ? vec3(1.0) : max(vec3(0.002), surf.albedo);

    vec4 prevClip = uCam.prevViewProj * vec4(hit.prevWorldPos, 1.0);
    vec2 mv = (prevClip.w > 1e-4)
        ? (uv - ((prevClip.xy / prevClip.w) * 0.5 + 0.5))
        : vec2(2.0);
    float prevCamDist = max(1e-4, length(hit.prevWorldPos - uCam.prevPosition.xyz));
    bool opticRefracted = passedThroughOptic && (dot(rayDir, rd) < 0.99995);

    if (opticRefracted || opticHasReticle) {
        mv = vec2(2.0); // Invalidate unmagnified / superimposed reticle reprojection so DLSS-RR stays razor crisp!
    }
    bool objMoved = hit.isDynamic || opticRefracted || opticHasReticle || (!hit.isWind && dot(hit.pos - hit.prevWorldPos, hit.pos - hit.prevWorldPos) > 1e-8);
    float primaryDepthT = passedThroughOptic ? max(1e-4, length(hit.pos - uCam.position.xyz)) : hit.t;
    float packedPrevDist = objMoved ? -prevCamDist : prevCamDist;

    imageStore(uGPosDepth, px, vec4(hit.pos, primaryDepthT));
    imageStore(uNormalDepth, px, vec4(surf.normal, primaryDepthT));
    imageStore(uGGeomNormal, px, vec4(hit.geomN, surf.roughness));
    imageStore(uAlbedo, px, vec4(primaryAlbedo, surf.metallic));
    imageStore(uMotionId, px, vec4(mv, packedPrevDist, packPrimaryHitMeta(hit.materialId, hit.frontFace)));
    bool reusable = primaryWater.w<0. && uSettings.envMapParams.z < -1.5 &&
        !passedThroughOptic && all(equal(surf.emissive,vec3(0.))) && rainMeta<=0. &&
        ((mat.gltfAuthored>>8u)&255u)!=39u && isFiniteVec3(primaryWater.xyz);
    imageStore(uSpecRaw, px, reusable ? primaryWater :
        vec4(isFiniteVec3(surf.emissive) ? surf.emissive : vec3(0.0), rainMeta));
}
