// Shared Primary Ray G-Buffer Body
// Included by both gbuffer.comp (Compute fallback) and gbuffer.rgen (VK_KHR_ray_tracing_pipeline)

#include "common.glsl"
#include "procedural_materials.glsl"
#include "sky.glsl"
#include "rt_shared.glsl"

layout(set = 1, binding = 1, rgba16f)  uniform writeonly image2D uAlbedo;
layout(set = 1, binding = 2, rgba32f)  uniform writeonly image2D uNormalDepth;
layout(set = 1, binding = 3, rgba32f)  uniform writeonly image2D uMotionId;
layout(set = 1, binding = 11, rgba32f) uniform writeonly image2D uGPosDepth;
layout(set = 1, binding = 12, rgba16f) uniform writeonly image2D uGGeomNormal;
layout(set = 1, binding = 17, rgba32f) uniform writeonly image2D uSpecRaw;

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
    tracePrimaryRayQueryWithGrad(ro, rd, uv, 0.0012, 500.0, 0x08u, false, hit, hitDUVdx, hitDUVdy, hitHasGrad);

    if (!hit.hit) {
        vec4 prevClip = uCam.prevViewProj * vec4(uCam.prevPosition.xyz + rd * 1000.0, 1.0);
        vec2 skyMv = (prevClip.w > 1e-4)
            ? (uv - ((prevClip.xy / prevClip.w) * 0.5 + 0.5))
            : vec2(2.0);

        imageStore(uGPosDepth, px, vec4(rd, -1.0));
        imageStore(uNormalDepth, px, vec4(-rd, 1000.0));
        imageStore(uGGeomNormal, px, vec4(-rd, 1.0));
        imageStore(uAlbedo, px, vec4(1.0));
        imageStore(uMotionId, px, vec4(skyMv, 0.0, 0.0));
        imageStore(uSpecRaw, px, vec4(0.0, 0.0, 0.0, 1000.0));
        return;
    }

    MaterialGPU mat = materials[hit.materialId];
    vec3 V = -rd;
    SurfaceSample surf;
    if (mat.gltfAlphaMode == 3u || (mat.gltfAlphaMode == 0u && mat.baseColor.a < -0.001)) {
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
            if (accumTrans < 0.02 || hit.t >= 499.99) {
                hit.hit = false;
                break;
            }
            HitSurface nextHit;
            vec2 nDUVdx = vec2(0.0), nDUVdy = vec2(0.0);
            bool nHasGrad = false;
            tracePrimaryRayQueryWithGrad(ro, rd, uv, hit.t + 0.0005, 500.0, 0x08u, (layer == 2), nextHit, nDUVdx, nDUVdy, nHasGrad);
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
            vec3 skyBehind = evalSkyAtmosphere(rd, true);
            if (!isFiniteVec3(skyBehind)) skyBehind = vec3(0.0);
            surf.albedo    = accumPremulAlb;
            surf.emissive  = accumPremulEmis + skyBehind * accumTrans;
            surf.roughness = mix(1.0, firstBlendSurf.roughness, blendCov);
            surf.metallic  = firstBlendSurf.metallic * blendCov;
        }
    } else {
        surf = resolveSurfaceWithGrad(mat, hit, V, hitDUVdx, hitDUVdy, hitHasGrad);
        if ((mat.gltfAuthored & 2u) != 0u) {
            surf.emissive += surf.albedo;
            surf.albedo = vec3(0.0);
            surf.roughness = 1.0;
            surf.metallic = 0.0;
        }
    }

    bool isSpecularLike = isSpecularLikeMaterial(mat, surf.metallic, surf.roughness, surf.albedo, surf.emissive);
    vec3 primaryAlbedo = isSpecularLike ? vec3(1.0) : max(vec3(0.002), surf.albedo);

    vec4 prevClip = uCam.prevViewProj * vec4(hit.prevWorldPos, 1.0);
    vec2 mv = (prevClip.w > 1e-4)
        ? (uv - ((prevClip.xy / prevClip.w) * 0.5 + 0.5))
        : vec2(2.0);
    float prevCamDist = max(1e-4, length(hit.prevWorldPos - uCam.prevPosition.xyz));
    bool objMoved = hit.isDynamic || (dot(hit.pos - hit.prevWorldPos, hit.pos - hit.prevWorldPos) > 1e-8);
    float packedPrevDist = objMoved ? -prevCamDist : prevCamDist;

    imageStore(uGPosDepth, px, vec4(hit.pos, hit.t));
    imageStore(uNormalDepth, px, vec4(surf.normal, hit.t));
    imageStore(uGGeomNormal, px, vec4(hit.geomN, surf.roughness));
    imageStore(uAlbedo, px, vec4(primaryAlbedo, surf.metallic));
    imageStore(uMotionId, px, vec4(mv, packedPrevDist, packPrimaryHitMeta(hit.materialId, hit.frontFace)));
    imageStore(uSpecRaw, px, vec4(isFiniteVec3(surf.emissive) ? surf.emissive : vec3(0.0), 0.0));
}
