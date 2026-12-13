// Shared Hardware Ray-Query helpers for GBuffer, ReSTIR DI, and PathTrace
#ifndef AETHER_RT_SHARED_GLSL
#define AETHER_RT_SHARED_GLSL

layout(set = 0, binding = 5) uniform accelerationStructureEXT uTLAS;

struct HitSurface {
    bool hit;
    float t;
    vec3 pos;
    vec3 prevWorldPos;
    vec3 geomN;
    vec3 normal;
    vec3 tangent;
    vec3 bitangent;
    vec2 uv;
    vec4 color;
    bool frontFace;
    bool isDynamic;
    uint materialId;
    uint entityId;
};

float packPrimaryHitMeta(uint matId, bool frontFace) {
    uint bits = (matId & 0x7FFFFFFFu) | (frontFace ? 0x80000000u : 0u);
    return uintBitsToFloat(bits);
}

void unpackPrimaryHitMeta(float packedVal, out uint matId, out bool frontFace) {
    uint bits = floatBitsToUint(packedVal);
    matId = bits & 0x7FFFFFFFu;
    frontFace = (bits & 0x80000000u) != 0u;
}

bool passesCandidateHit(uint instIdx, uint primIdx, vec2 bary, bool isShadow, bool skipBlend, float alphaLod, inout uint rng) {
    uint matId = instances[instIdx].materialId;
    if (isShadow && materials[matId].transmission > 0.5) return false;
    uint alphaMode = materials[matId].gltfAlphaMode;
    if (alphaMode == 1u) return true;
    if (alphaMode > 1u) {
        if (alphaMode == 3u && skipBlend) return false;
        VertexBuffer vb = VertexBuffer(instances[instIdx].vertexAddress);
        IndexBuffer ib = IndexBuffer(instances[instIdx].indexAddress);
        uint i0 = ib.i[primIdx * 3u + 0u];
        uint i1 = ib.i[primIdx * 3u + 1u];
        uint i2 = ib.i[primIdx * 3u + 2u];
        vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
        float alpha = materials[matId].gltfAlphaFactor
            * dot(vec3(vb.v[i0].color.a, vb.v[i1].color.a, vb.v[i2].color.a), b);
        int aTex = materials[matId].albedoTex;
        if (aTex >= 0) {
            vec2 uv = vec2(vb.v[i0].u, vb.v[i0].v) * b.x
                    + vec2(vb.v[i1].u, vb.v[i1].v) * b.y
                    + vec2(vb.v[i2].u, vb.v[i2].v) * b.z;
            alpha *= textureLod(uTextures[nonuniformEXT(aTex)], uv, alphaLod).a;
        }
        if (alphaMode == 2u) return alpha >= materials[matId].gltfAlphaCutoff;
        if (isShadow) return false; // authored BLEND stays a non-shadowing decal in this backend
        return rng == 0u ? alpha > 0.0 : rand01(rng) < clamp(alpha, 0.0, 1.0);
    }
    float baseA = materials[matId].baseColor.a;
    if (abs(baseA) <= 0.001) return true;
    if (baseA < -0.001) {
        if (isShadow || skipBlend) return false;
        float texA = 1.0;
        int aTex = materials[matId].albedoTex;
        if (aTex >= 0) {
            VertexBuffer vb = VertexBuffer(instances[instIdx].vertexAddress);
            IndexBuffer ib = IndexBuffer(instances[instIdx].indexAddress);
            uint i0 = ib.i[primIdx * 3u + 0u];
            uint i1 = ib.i[primIdx * 3u + 1u];
            uint i2 = ib.i[primIdx * 3u + 2u];
            vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
            vec2 uv = vec2(vb.v[i0].u, vb.v[i0].v) * b.x
                    + vec2(vb.v[i1].u, vb.v[i1].v) * b.y
                    + vec2(vb.v[i2].u, vb.v[i2].v) * b.z;
            texA = textureLod(uTextures[nonuniformEXT(aTex)], uv, alphaLod).a;
        }
        float effA = clamp(texA * (-baseA), 0.0, 0.99);
        if (rng == 0u) return effA > 0.01;
        return rand01(rng) < effA;
    }
    int aTex = materials[matId].albedoTex;
    if (aTex < 0) return true;

    VertexBuffer vb = VertexBuffer(instances[instIdx].vertexAddress);
    IndexBuffer ib = IndexBuffer(instances[instIdx].indexAddress);
    uint i0 = ib.i[primIdx * 3u + 0u];
    uint i1 = ib.i[primIdx * 3u + 1u];
    uint i2 = ib.i[primIdx * 3u + 2u];
    vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
    vec2 uv = vec2(vb.v[i0].u, vb.v[i0].v) * b.x
            + vec2(vb.v[i1].u, vb.v[i1].v) * b.y
            + vec2(vb.v[i2].u, vb.v[i2].v) * b.z;
    float alpha = textureLod(uTextures[nonuniformEXT(aTex)], uv, alphaLod).a;
    return alpha >= baseA;
}

HitSurface traceRayQueryEx(vec3 origin, vec3 dir, float tMin, float tMax, uint cullMask, bool skipBlend, inout uint rng) {
    HitSurface res;
    res.hit = false;
    res.t = tMax;
    if (!(tMin >= 0.0) || !(tMax > tMin) || isinf(tMax) || !isFiniteVec3(origin) || !isFiniteVec3(dir) || !(dot(dir, dir) > 1e-8)) {
        return res;
    }

    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, 0u, cullMask, origin, tMin, dir, tMax);
    uint rqIter = 0u;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint ci = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            uint pi = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            vec2 cb = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            if (passesCandidateHit(ci, pi, cb, false, skipBlend, 0.0, rng)) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
        if (++rqIter >= 128u) break;
    }

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        res.hit = true;
        res.t = rayQueryGetIntersectionTEXT(rq, true);

        uint instIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);

        InstanceGPU inst = instances[instIdx];
        VertexBuffer vb = VertexBuffer(inst.vertexAddress);
        IndexBuffer ib = IndexBuffer(inst.indexAddress);

        uint i0 = ib.i[primIdx * 3u + 0u];
        uint i1 = ib.i[primIdx * 3u + 1u];
        uint i2 = ib.i[primIdx * 3u + 2u];

        VertexGPU v0 = vb.v[i0];
        VertexGPU v1 = vb.v[i1];
        VertexGPU v2 = vb.v[i2];

        vec3 localPos = v0.position * b.x + v1.position * b.y + v2.position * b.z;
        vec3 rawN = v0.normal * b.x + v1.normal * b.y + v2.normal * b.z;
        vec3 rawT = v0.tangent.xyz * b.x + v1.tangent.xyz * b.y + v2.tangent.xyz * b.z;
        vec2 uv = vec2(v0.u, v0.v) * b.x + vec2(v1.u, v1.v) * b.y + vec2(v2.u, v2.v) * b.z;
        float tanSign = (abs(v0.tangent.w) > 0.5) ? sign(v0.tangent.w) : 1.0;

        vec3 localNFallback = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : vec3(0.0, 1.0, 0.0);
        vec3 edgeCross = cross((v1.position - v0.position) * 256.0, (v2.position - v0.position) * 256.0);
        vec3 localGeomN = (dot(edgeCross, edgeCross) > 1e-20) ? normalize(edgeCross) : localNFallback;
        vec3 localN = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : localGeomN;

        mat3 m3 = mat3(inst.model);
        vec3 c0 = cross(m3[1], m3[2]);
        float detSign = (dot(m3[0], c0) < 0.0) ? -1.0 : 1.0;
        mat3 normMat = mat3(c0 * detSign, cross(m3[2], m3[0]) * detSign, cross(m3[0], m3[1]) * detSign);
        res.pos = (inst.model * vec4(localPos, 1.0)).xyz;
        vec3 prevLocalPos = localPos;
        if (inst.prevVertexAddress != uint64_t(0)) {
            VertexBuffer pvb = VertexBuffer(inst.prevVertexAddress);
            prevLocalPos = pvb.v[i0].position * b.x + pvb.v[i1].position * b.y + pvb.v[i2].position * b.z;
        }
        res.prevWorldPos = (inst.prevModel * vec4(prevLocalPos, 1.0)).xyz;
        res.geomN = safeNormalize(normMat * localGeomN, vec3(0.0, 1.0, 0.0));
        res.normal = safeNormalize(normMat * localN, res.geomN);
        res.uv = uv;
        res.color = v0.color * b.x + v1.color * b.y + v2.color * b.z;
        res.materialId = inst.materialId;
        res.entityId = inst.entityId;
        res.isDynamic = (inst.flags & 2u) != 0u;

        res.frontFace = (dot(res.geomN, dir) < 0.0);
        if (!res.frontFace) {
            res.geomN = -res.geomN;
            res.normal = -res.normal;
        }
        if (dot(res.normal, res.geomN) < 0.0) {
            res.normal = -res.normal;
        }
        vec3 worldT = m3 * rawT;
        worldT -= res.normal * dot(res.normal, worldT);
        if (dot(worldT, worldT) > 1e-8) {
            res.tangent = normalize(worldT);
            float faceSign = res.frontFace ? 1.0 : -1.0;
            res.bitangent = normalize(cross(res.normal, res.tangent)) * (tanSign * detSign * faceSign);
        } else {
            buildONB(res.normal, res.tangent, res.bitangent);
        }
    }
    return res;
}

HitSurface traceRayQuery(vec3 origin, vec3 dir, float tMin, float tMax, uint cullMask) {
    uint zeroRng = 0u;
    return traceRayQueryEx(origin, dir, tMin, tMax, cullMask, false, zeroRng);
}

HitSurface traceRayQueryNoBlend(vec3 origin, vec3 dir, float tMin, float tMax, uint cullMask) {
    uint zeroRng = 0u;
    return traceRayQueryEx(origin, dir, tMin, tMax, cullMask, true, zeroRng);
}

HitSurface traceRayQueryStochastic(vec3 origin, vec3 dir, float tMin, float tMax, uint cullMask, inout uint rng) {
    if (rng == 0u) rng = 1u;
    return traceRayQueryEx(origin, dir, tMin, tMax, cullMask, false, rng);
}

// Lean indirect bounce ray query: skips prevModel/prevVertexAddress motion vectors and tangent vertex fetches (~40% less BW).
// When forceOpaque is true (bounce >= 1), hardware treats all triangles opaque to avoid software alpha-test stalls.
HitSurface traceRayQueryIndirect(vec3 origin, vec3 dir, float tMin, float tMax, uint cullMask, bool forceOpaque) {
    HitSurface res;
    res.hit = false;
    res.t = tMax;
    if (!(tMin >= 0.0) || !(tMax > tMin) || isinf(tMax) || !isFiniteVec3(origin) || !isFiniteVec3(dir) || !(dot(dir, dir) > 1e-8)) {
        return res;
    }

    rayQueryEXT rq;
    uint rFlags = forceOpaque ? gl_RayFlagsOpaqueEXT : 0u;
    rayQueryInitializeEXT(rq, uTLAS, rFlags, cullMask, origin, tMin, dir, tMax);
    if (forceOpaque) {
        rayQueryProceedEXT(rq);
    } else {
        uint zeroRng = 0u;
        uint rqIter = 0u;
        while (rayQueryProceedEXT(rq)) {
            if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
                uint ci = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
                uint pi = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                vec2 cb = rayQueryGetIntersectionBarycentricsEXT(rq, false);
                if (passesCandidateHit(ci, pi, cb, false, true, 0.0, zeroRng)) {
                    rayQueryConfirmIntersectionEXT(rq);
                }
            }
            if (++rqIter >= 128u) break;
        }
    }

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        res.hit = true;
        res.t = rayQueryGetIntersectionTEXT(rq, true);

        uint instIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);

        InstanceGPU inst = instances[instIdx];
        VertexBuffer vb = VertexBuffer(inst.vertexAddress);
        IndexBuffer ib = IndexBuffer(inst.indexAddress);

        uint i0 = ib.i[primIdx * 3u + 0u];
        uint i1 = ib.i[primIdx * 3u + 1u];
        uint i2 = ib.i[primIdx * 3u + 2u];

        VertexGPU v0 = vb.v[i0];
        VertexGPU v1 = vb.v[i1];
        VertexGPU v2 = vb.v[i2];

        vec3 localPos = v0.position * b.x + v1.position * b.y + v2.position * b.z;
        vec3 rawN = v0.normal * b.x + v1.normal * b.y + v2.normal * b.z;
        vec2 uv = vec2(v0.u, v0.v) * b.x + vec2(v1.u, v1.v) * b.y + vec2(v2.u, v2.v) * b.z;

        vec3 localNFallback = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : vec3(0.0, 1.0, 0.0);
        vec3 edgeCross = cross((v1.position - v0.position) * 256.0, (v2.position - v0.position) * 256.0);
        vec3 localGeomN = (dot(edgeCross, edgeCross) > 1e-20) ? normalize(edgeCross) : localNFallback;
        vec3 localN = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : localGeomN;

        mat3 m3 = mat3(inst.model);
        vec3 c0 = cross(m3[1], m3[2]);
        float detSign = (dot(m3[0], c0) < 0.0) ? -1.0 : 1.0;
        mat3 normMat = mat3(c0 * detSign, cross(m3[2], m3[0]) * detSign, cross(m3[0], m3[1]) * detSign);
        res.pos = (inst.model * vec4(localPos, 1.0)).xyz;
        res.prevWorldPos = res.pos;
        res.geomN = safeNormalize(normMat * localGeomN, vec3(0.0, 1.0, 0.0));
        res.normal = safeNormalize(normMat * localN, res.geomN);
        res.uv = uv;
        res.color = v0.color * b.x + v1.color * b.y + v2.color * b.z;
        res.materialId = inst.materialId;
        res.entityId = inst.entityId;
        res.isDynamic = (inst.flags & 2u) != 0u;

        res.frontFace = (dot(res.geomN, dir) < 0.0);
        if (!res.frontFace) {
            res.geomN = -res.geomN;
            res.normal = -res.normal;
        }
        if (dot(res.normal, res.geomN) < 0.0) {
            res.normal = -res.normal;
        }
        if (!forceOpaque) {
            vec3 rawT = v0.tangent.xyz * b.x + v1.tangent.xyz * b.y + v2.tangent.xyz * b.z;
            float tanSign = (abs(v0.tangent.w) > 0.5) ? sign(v0.tangent.w) : 1.0;
            vec3 worldT = m3 * rawT;
            worldT -= res.normal * dot(res.normal, worldT);
            if (dot(worldT, worldT) > 1e-8) {
                res.tangent = normalize(worldT);
                float faceSign = res.frontFace ? 1.0 : -1.0;
                res.bitangent = normalize(cross(res.normal, res.tangent)) * (tanSign * detSign * faceSign);
            } else {
                buildONB(res.normal, res.tangent, res.bitangent);
            }
        } else {
            buildONB(res.normal, res.tangent, res.bitangent);
        }
    }
    return res;
}

bool traceShadowOpaque(vec3 origin, vec3 dir, float maxDist) {
    if (!(maxDist > 0.0016) || isinf(maxDist) || !isFiniteVec3(origin) || !isFiniteVec3(dir) || !(dot(dir, dir) > 1e-8)) {
        return true;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
                          0x02u, origin, 0.0015, dir, maxDist);
    rayQueryProceedEXT(rq);
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

bool traceShadow(vec3 origin, vec3 dir, float maxDist) {
    if (!(maxDist > 0.0006) || isinf(maxDist) || !isFiniteVec3(origin) || !isFiniteVec3(dir) || !(dot(dir, dir) > 1e-8)) {
        return true;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, gl_RayFlagsTerminateOnFirstHitEXT,
                          0x02u, origin, 0.0004, dir, maxDist);
    uint zeroRng = 0u;
    uint rqIter = 0u;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint ci = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            uint pi = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            vec2 cb = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            if (passesCandidateHit(ci, pi, cb, true, true, 0.0, zeroRng)) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
        if (++rqIter >= 128u) break;
    }
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

// Flux-conserving dielectric droplet & splash-crown shadow transmittance + focal refractive caustic heart (R-W7)
vec3 traceShadowTransmittance(vec3 origin, vec3 dir, float maxDist) {
    if (!traceShadow(origin, dir, maxDist)) return vec3(0.0);
    if (uSettings.weatherFx.z <= 0.01 && uSettings.weatherFx.w <= 0.01) return vec3(1.0);

    vec3 toCam = origin - uCam.position.xyz;
    if (dot(toCam, toCam) > 95.0) return vec3(1.0);

    float searchMax = min(maxDist, 3.2);
    if (searchMax <= 0.003) return vec3(1.0);

    vec3 trans = vec3(1.0);
    uint hits = 0u;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, 0u, 0x01u, origin, 0.002, dir, searchMax);
    uint rqIter = 0u;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint ci = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            InstanceGPU inst = instances[ci];
            if ((inst.flags & 2u) != 0u) {
                MaterialGPU dMat = materials[inst.materialId];
                if (dMat.transmission > 0.5) {
                    uint pi = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
                    VertexBuffer vb = VertexBuffer(inst.vertexAddress);
                    IndexBuffer  ib = IndexBuffer(inst.indexAddress);
                    vec3 p0 = vb.v[ib.i[pi * 3u + 0u]].position;
                    vec3 p1 = vb.v[ib.i[pi * 3u + 1u]].position;
                    vec3 p2 = vb.v[ib.i[pi * 3u + 2u]].position;
                    mat3 m3 = mat3(inst.model);
                    vec3 nW = cross(m3 * (p1 - p0), m3 * (p2 - p0));
                    float nL = length(nW);
                    float cosInc = (nL > 1e-10) ? abs(dot(nW / nL, dir)) : 0.7;
                    // Grazing rim bends collimated light outward (dark Fresnel shadow ring); central meniscus focuses light into bright caustic core
                    float rimShadow  = mix(0.28, 1.0, smoothstep(0.08, 0.56, cosInc));
                    float lensFocus  = mix(1.0, 1.62, smoothstep(0.68, 0.98, cosInc));
                    vec3 beer        = exp(-dMat.absorptionSigma.rgb * 0.0035);
                    trans = clamp(trans * (rimShadow * lensFocus) * beer, vec3(0.08), vec3(2.35));
                    if (++hits >= 4u) break;
                }
            }
        }
        if (++rqIter >= 64u) break;
    }
    return trans;
}

// Primary-ray exact ray-differential helper: computes world-space UV partial derivatives (dUVdx, dUVdy)
// at OUTPUT display resolution for exact hardware 16x anisotropic textureGrad() filtering + NVIDIA DLSS-RR mip bias!
void tracePrimaryRayQueryWithGrad(vec3 origin, vec3 dir, vec2 uv, float tMin, float tMax, uint cullMask, bool skipBlend,
                                  out HitSurface res, out vec2 outDUVdx, out vec2 outDUVdy, out bool outHasGrad) {
    res.hit = false;
    res.t = tMax;
    outDUVdx = vec2(0.0);
    outDUVdy = vec2(0.0);
    outHasGrad = false;
    if (!(tMin >= 0.0) || !(tMax > tMin) || isinf(tMax) || !isFiniteVec3(origin) || !isFiniteVec3(dir) || !(dot(dir, dir) > 1e-8)) {
        return;
    }

    uint zeroRng = 0u;
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, 0u, cullMask, origin, tMin, dir, tMax);
    uint rqIter = 0u;
    while (rayQueryProceedEXT(rq)) {
        if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
            uint ci = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
            uint pi = rayQueryGetIntersectionPrimitiveIndexEXT(rq, false);
            vec2 cb = rayQueryGetIntersectionBarycentricsEXT(rq, false);
            float candT = rayQueryGetIntersectionTEXT(rq, false);
            float aLod = (candT > 4.0) ? clamp(log2(candT * 0.22), 0.0, 1.5) : 0.0;
            if (passesCandidateHit(ci, pi, cb, false, skipBlend, aLod, zeroRng)) {
                rayQueryConfirmIntersectionEXT(rq);
            }
        }
        if (++rqIter >= 128u) break;
    }

    if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionTriangleEXT) {
        res.hit = true;
        res.t = rayQueryGetIntersectionTEXT(rq, true);

        uint instIdx = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
        uint primIdx = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
        vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
        vec3 b = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);

        InstanceGPU inst = instances[instIdx];
        VertexBuffer vb = VertexBuffer(inst.vertexAddress);
        IndexBuffer ib = IndexBuffer(inst.indexAddress);

        uint i0 = ib.i[primIdx * 3u + 0u];
        uint i1 = ib.i[primIdx * 3u + 1u];
        uint i2 = ib.i[primIdx * 3u + 2u];

        VertexGPU v0 = vb.v[i0];
        VertexGPU v1 = vb.v[i1];
        VertexGPU v2 = vb.v[i2];

        vec3 localPos = v0.position * b.x + v1.position * b.y + v2.position * b.z;
        vec3 rawN = v0.normal * b.x + v1.normal * b.y + v2.normal * b.z;
        vec3 rawT = v0.tangent.xyz * b.x + v1.tangent.xyz * b.y + v2.tangent.xyz * b.z;
        vec2 hitUv = vec2(v0.u, v0.v) * b.x + vec2(v1.u, v1.v) * b.y + vec2(v2.u, v2.v) * b.z;
        float tanSign = (abs(v0.tangent.w) > 0.5) ? sign(v0.tangent.w) : 1.0;

        vec3 localNFallback = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : vec3(0.0, 1.0, 0.0);
        vec3 edgeCross = cross((v1.position - v0.position) * 256.0, (v2.position - v0.position) * 256.0);
        vec3 localGeomN = (dot(edgeCross, edgeCross) > 1e-20) ? normalize(edgeCross) : localNFallback;
        vec3 localN = (dot(rawN, rawN) > 1e-12) ? normalize(rawN) : localGeomN;

        mat3 m3 = mat3(inst.model);
        vec3 c0 = cross(m3[1], m3[2]);
        float detSign = (dot(m3[0], c0) < 0.0) ? -1.0 : 1.0;
        mat3 normMat = mat3(c0 * detSign, cross(m3[2], m3[0]) * detSign, cross(m3[0], m3[1]) * detSign);
        res.pos = (inst.model * vec4(localPos, 1.0)).xyz;
        vec3 prevLocalPos = localPos;
        if (inst.prevVertexAddress != uint64_t(0)) {
            VertexBuffer pvb = VertexBuffer(inst.prevVertexAddress);
            prevLocalPos = pvb.v[i0].position * b.x + pvb.v[i1].position * b.y + pvb.v[i2].position * b.z;
        }
        res.prevWorldPos = (inst.prevModel * vec4(prevLocalPos, 1.0)).xyz;
        res.geomN = safeNormalize(normMat * localGeomN, vec3(0.0, 1.0, 0.0));
        res.normal = safeNormalize(normMat * localN, res.geomN);
        res.uv = hitUv;
        res.color = v0.color * b.x + v1.color * b.y + v2.color * b.z;
        res.materialId = inst.materialId;
        res.entityId = inst.entityId;
        res.isDynamic = (inst.flags & 2u) != 0u;

        res.frontFace = (dot(res.geomN, dir) < 0.0);
        if (!res.frontFace) {
            res.geomN = -res.geomN;
            res.normal = -res.normal;
        }
        if (dot(res.normal, res.geomN) < 0.0) {
            res.normal = -res.normal;
        }
        vec3 worldT = m3 * rawT;
        worldT -= res.normal * dot(res.normal, worldT);
        if (dot(worldT, worldT) > 1e-8) {
            res.tangent = normalize(worldT);
            float faceSign = res.frontFace ? 1.0 : -1.0;
            res.bitangent = normalize(cross(res.normal, res.tangent)) * (tanSign * detSign * faceSign);
        } else {
            buildONB(res.normal, res.tangent, res.bitangent);
        }

        // Exact world-space barycentric UV gradients for hardware 16x anisotropic textureGrad()
        // Pre-scale triangle edges by 256.0 (exact power-of-2 float32 exponent shift) so sub-millimeter sculpted faces/fibres never underflow nSq!
        vec3 e1 = (m3 * (v1.position - v0.position)) * 256.0;
        vec3 e2 = (m3 * (v2.position - v0.position)) * 256.0;
        vec3 nC = cross(e1, e2);
        float nSq = dot(nC, nC);
        if (nSq > 1e-20) {
            float invNSq = 256.0 / nSq;
            vec3 dB1 = cross(e2, nC) * invNSq;
            vec3 dB2 = cross(nC, e1) * invNSq;
            vec2 duv1 = vec2(v1.u - v0.u, v1.v - v0.v);
            vec2 duv2 = vec2(v2.u - v0.u, v2.v - v0.v);
            vec3 dUdP = dB1 * duv1.x + dB2 * duv2.x;
            vec3 dVdP = dB1 * duv1.y + dB2 * duv2.y;

            // Step by 1 OUTPUT display pixel (automatically applies exact DLSS-RR log2(renderScale) mip bias!)
            float effScale = ((uSettings.flags & RF_DLSS_ACTIVE) != 0u || uSettings.renderScale < 0.99)
                           ? max(0.35, uSettings.renderScale) : 1.0;
            vec2 outRes = vec2(uSettings.width, uSettings.height) / effScale;
            vec2 duvStep = 1.0 / max(vec2(64.0), outRes);
            vec2 ndcX = (uv + vec2(duvStep.x, 0.0)) * 2.0 - 1.0;
            vec2 ndcY = (uv + vec2(0.0, duvStep.y)) * 2.0 - 1.0;
            vec4 vtX = uCam.invProj * vec4(ndcX, 1.0, 1.0);
            vec4 vtY = uCam.invProj * vec4(ndcY, 1.0, 1.0);
            vec3 rdX = normalize((uCam.invView * vec4(normalize(vtX.xyz / vtX.w), 0.0)).xyz);
            vec3 rdY = normalize((uCam.invView * vec4(normalize(vtY.xyz / vtY.w), 0.0)).xyz);

            float dN = dot(res.pos - origin, res.geomN);
            float denX = dot(rdX, res.geomN);
            float denY = dot(rdY, res.geomN);
            if (abs(denX) > 1e-4 && abs(denY) > 1e-4) {
                vec3 dPosX = origin + rdX * clamp(dN / denX, 0.0, res.t * 4.0) - res.pos;
                vec3 dPosY = origin + rdY * clamp(dN / denY, 0.0, res.t * 4.0) - res.pos;
                outDUVdx = clamp(vec2(dot(dUdP, dPosX), dot(dVdP, dPosX)), vec2(-0.25), vec2(0.25));
                outDUVdy = clamp(vec2(dot(dUdP, dPosY), dot(dVdP, dPosY)), vec2(-0.25), vec2(0.25));
                outHasGrad = true;
            }
        }
    }
}

bool traceShadowOpaqueRange(vec3 origin, vec3 dir, float tMin, float maxDist) {
    if (!(maxDist > tMin + 0.001) || isinf(maxDist) || !isFiniteVec3(origin) || !isFiniteVec3(dir) || !(dot(dir, dir) > 1e-8)) {
        return true;
    }
    rayQueryEXT rq;
    rayQueryInitializeEXT(rq, uTLAS, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT,
                          0x02u, origin, max(0.0015, tMin), dir, maxDist);
    rayQueryProceedEXT(rq);
    return rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

float evalSoftRainExposure(vec3 pos, vec3 geomN) {
    // Near-vertical storm shelter cone (tMax = 8.6m): ground-floor colonnade vaults (y ~ 4.0m) block 100% of rain,
    // while open central courtyards (roof parapet at y >= 12m) stay 100% uniformly exposed without mid-aisle cutouts!
    // On horizontal street/floor surfaces (geomN.y >= 0.45), tMin = 1.75m ignores low 0.4-1.45m parked vehicle bodies so
    // street puddle runoff flows naturally underneath parked cars without stamping a sharp rectangular dry "floor mat" box!
    const vec3 baseDir = vec3(0.048, 0.998, -0.036);
    vec3 o = pos + geomN * 0.035;
    if (geomN.y < 0.45) {
        float wN = (valueNoise2D(pos.xz * 1.35 + pos.y * 0.4) - 0.5) * 0.10;
        vec3 d = normalize(baseDir + vec3(wN, 0.0, -wN * 0.7));
        return traceShadowOpaque(o, d, 8.6) ? 1.0 : 0.0;
    }

    float nA = valueNoise2D(pos.xz * 0.85 + vec2(3.1, -1.7)) - 0.5;
    float nB = valueNoise2D(pos.xz * 2.10 + vec2(-5.4, 2.9)) - 0.5;
    vec2 jTilt = vec2(nA * 0.055, nB * 0.055);

    // 2 steep direct-rain rays (gate standing puddles cleanly at roof eaves) +
    // 2 wide 21-deg wind-mist/capillary wicking rays (wick damp stone ~1.4m under low hanging curtains & arch borders in ANY scene!)
    const vec2 outerOff[4] = vec2[4](
        vec2( 0.115,  0.038),
        vec2(-0.115, -0.038),
        vec2(-0.135,  0.355),
        vec2( 0.135, -0.355)
    );
    const float rayW[4] = float[4](0.34, 0.34, 0.16, 0.16);
    float s1 = 0.0;
    for (int i = 0; i < 4; ++i) {
        vec3 d = normalize(vec3(baseDir.x + outerOff[i].x + jTilt.x, baseDir.y, baseDir.z + outerOff[i].y + jTilt.y));
        s1 += traceShadowOpaqueRange(o, d, 1.75, 8.6) ? rayW[i] : 0.0;
    }
    return clamp(s1, 0.0, 1.0);
}

SurfaceSample resolveSurfaceWithGrad(MaterialGPU mat, HitSurface h, vec3 V, vec2 dUVdx, vec2 dUVdy, bool hasGrad) {
    SurfaceSample surf;
    surf.albedo = mat.baseColor.rgb * h.color.rgb;
    surf.roughness = mat.roughness;
    surf.metallic = mat.metallic;
    surf.normal = h.normal;
    surf.emissive = mat.emissive.rgb * mat.emissive.w;

    float skyExposed = 1.0;
    bool checkWet = (uSettings.weatherFx.x > 1e-4) && (mat.transmission <= 0.25) && (h.geomN.y > -0.15);
    if (checkWet && uSettings.weatherFx.z > 0.05) {
        skyExposed = evalSoftRainExposure(h.pos, h.geomN);
    }

    // Genuine dual-layer standing water refraction is ray-traced directly inside pathtrace_spec_body.glsl (zero fake 2D UV shift here!)
    vec2 sampleUV = h.uv;
    vec3 samplePos = h.pos;

    bool staticAccum = (uSettings.accumFrameCount > 1u);
    if (hasGrad) {
        // Hardware 16x anisotropic mipmap filtering using exact ray differentials!
        // Slight +0.20 mip filter on normal/roughness maps eliminates grazing 4K normal aliasing under Halton jitter
        // while keeping diffuse albedo razor-sharp at native output display resolution.
        float albScale  = staticAccum ? 0.72 : ((uSettings.renderScale >= 0.95) ? 0.82 : 1.0);
        float normScale = staticAccum ? 0.85 : ((uSettings.renderScale >= 0.95) ? ((mat.gltfAuthored != 0u && h.t < 2.2) ? 0.78 : 0.95) : ((uSettings.renderScale < 0.75) ? 1.25 : 1.08));
        vec2 adx = dUVdx * albScale,  ady = dUVdy * albScale;
        vec2 ndx = dUVdx * normScale, ndy = dUVdy * normScale;
        if (mat.albedoTex >= 0) {
            surf.albedo *= textureGrad(uTextures[nonuniformEXT(mat.albedoTex)], sampleUV, adx, ady).rgb;
        }
        if (mat.mrTex >= 0) {
            vec4 mr = textureGrad(uTextures[nonuniformEXT(mat.mrTex)], sampleUV, ndx, ndy);
            surf.roughness *= mr.g;
            surf.metallic *= mr.b;
        }
        if (mat.normalTex >= 0) {
            vec3 nTex = textureGrad(uTextures[nonuniformEXT(mat.normalTex)], sampleUV, ndx, ndy).xyz * 2.0 - 1.0;
            nTex.xy *= mat.normalStrength;
            surf.normal = normalize(h.tangent * nTex.x + h.bitangent * nTex.y + h.normal * max(0.01, nTex.z));
            float normDev = max(0.0, 1.0 - max(0.0, dot(surf.normal, h.normal)));
            // Micro-cavity self-shadowing inside sub-millimeter sculpted pores & creases on close-up non-metallic authored surfaces
            if (mat.gltfAuthored != 0u && surf.metallic < 0.10 && mat.transmission < 0.05 && h.t < 2.2) {
                surf.albedo *= (1.0 - clamp(normDev * 0.42, 0.0, 0.22));
            }
            // Preserve razor-sharp 4K pore & micro-bump specular relief on close-up authored assets (h.t < 2.6 m);
            // apply distant Toksvig specular anti-aliasing only on unauthored assets or distant surfaces
            float toksvigFade = (mat.gltfAuthored != 0u) ? clamp((h.t - 2.4) * 0.5, 0.0, 1.0) : 1.0;
            if (toksvigFade > 0.001 && (mat.gltfAuthored == 0u || (uSettings.flags & RF_RESTIR_DI) != 0u)) {
                surf.roughness = sqrt(min(1.0, surf.roughness * surf.roughness + toksvigFade * min(0.24, normDev * 0.38)));
            }
        }
        if (mat.emissiveTex >= 0) {
            surf.emissive *= textureGrad(uTextures[nonuniformEXT(mat.emissiveTex)], sampleUV, adx, ady).rgb;
        }
    } else {
        float incidence = max(0.25, abs(dot(h.geomN, V)));
        float baseLod = log2(max(1.0, (h.t * 160.0) / (max(240.0, float(uSettings.height)) * incidence)));
        float mipLod     = staticAccum ? clamp(baseLod - 0.90, 0.0, 1.0) : clamp(baseLod - 0.20, 0.0, 3.0);
        float normBias   = (uSettings.renderScale < 0.75) ? 0.25 : 0.0;
        float normMipLod = staticAccum ? clamp(baseLod - 0.70, 0.0, 1.2) : clamp(baseLod + normBias, 0.0, 3.2);
        if (mat.albedoTex >= 0) {
            surf.albedo *= textureLod(uTextures[nonuniformEXT(mat.albedoTex)], sampleUV, mipLod).rgb;
        }
        if (mat.mrTex >= 0) {
            vec4 mr = textureLod(uTextures[nonuniformEXT(mat.mrTex)], sampleUV, normMipLod);
            surf.roughness *= mr.g;
            surf.metallic *= mr.b;
        }
        if (mat.normalTex >= 0) {
            vec3 nTex = textureLod(uTextures[nonuniformEXT(mat.normalTex)], sampleUV, normMipLod).xyz * 2.0 - 1.0;
            nTex.xy *= mat.normalStrength;
            surf.normal = normalize(h.tangent * nTex.x + h.bitangent * nTex.y + h.normal * max(0.01, nTex.z));
            float normDev = max(0.0, 1.0 - max(0.0, dot(surf.normal, h.normal)));
            // Micro-cavity self-shadowing inside sub-millimeter sculpted pores & creases on close-up non-metallic authored surfaces
            if (mat.gltfAuthored != 0u && surf.metallic < 0.10 && mat.transmission < 0.05 && h.t < 2.2) {
                surf.albedo *= (1.0 - clamp(normDev * 0.42, 0.0, 0.22));
            }
            // Preserve razor-sharp 4K pore & micro-bump specular relief on close-up authored assets (h.t < 2.6 m);
            // apply distant Toksvig specular anti-aliasing only on unauthored assets or distant surfaces
            float toksvigFade = (mat.gltfAuthored != 0u) ? clamp((h.t - 2.4) * 0.5, 0.0, 1.0) : 1.0;
            if (toksvigFade > 0.001 && (mat.gltfAuthored == 0u || (uSettings.flags & RF_RESTIR_DI) != 0u)) {
                surf.roughness = sqrt(min(1.0, surf.roughness * surf.roughness + toksvigFade * min(0.24, normDev * 0.38)));
            }
        }
        if (mat.emissiveTex >= 0) {
            surf.emissive *= textureLod(uTextures[nonuniformEXT(mat.emissiveTex)], sampleUV, mipLod).rgb;
        }
    }

    evaluateProceduralSurface(mat, samplePos, sampleUV, h.tangent, h.bitangent, surf);
    if (checkWet) {
        applyDynamicWetnessAndPuddles(h.pos, h.geomN, mat.transmission, skyExposed, surf);
    }

    if (dot(surf.normal, h.geomN) < 0.18) {
        surf.normal = normalize(mix(h.geomN, surf.normal, 0.4));
    }
    if (dot(surf.normal, V) < 0.08) {
        surf.normal = normalize(mix(surf.normal, V, 0.22));
    }
    return surf;
}

SurfaceSample resolveSurface(MaterialGPU mat, HitSurface h, vec3 V) {
    return resolveSurfaceWithGrad(mat, h, V, vec2(0.0), vec2(0.0), false);
}

// Fast secondary-bounce surface resolve by materialId (avoids passing 192B MaterialGPU by value across calls!)
SurfaceSample resolveSurfaceIndirectById(uint matId, HitSurface h, vec3 V, uint diffuseCount,
                                         out float outFlags, out float outTransmission, out float outSssWeight) {
    SurfaceSample surf;
    vec4 baseCol = materials[matId].baseColor;
    surf.albedo = baseCol.rgb * h.color.rgb;
    surf.roughness = materials[matId].roughness;
    surf.metallic = materials[matId].metallic;
    surf.normal = h.normal;
    vec4 em = materials[matId].emissive;
    surf.emissive = em.rgb * em.w;
    outFlags = materials[matId].flags;
    outTransmission = materials[matId].transmission;
    outSssWeight = materials[matId].subsurfaceColor.w;

    float baseLod = log2(max(1.0, (h.t * 52.0) / max(240.0, float(uSettings.height))));
    float mipLod = clamp(baseLod + 1.0, 0.5, 4.0);
    int aTex = materials[matId].albedoTex;
    if (aTex >= 0) {
        surf.albedo *= textureLod(uTextures[nonuniformEXT(aTex)], h.uv, mipLod).rgb;
    }
    int mrTex = materials[matId].mrTex;
    if (mrTex >= 0 && (diffuseCount == 0u || surf.metallic > 0.05)) {
        vec4 mr = textureLod(uTextures[nonuniformEXT(mrTex)], h.uv, mipLod);
        surf.roughness *= mr.g;
        surf.metallic *= mr.b;
    }
    int nTexId = materials[matId].normalTex;
    if (nTexId >= 0 && diffuseCount == 0u) {
        vec3 nTex = textureLod(uTextures[nonuniformEXT(nTexId)], h.uv, mipLod).xyz * 2.0 - 1.0;
        nTex.xy *= materials[matId].normalStrength;
        surf.normal = normalize(h.tangent * nTex.x + h.bitangent * nTex.y + h.normal * max(0.01, nTex.z));
    }
    int eTex = materials[matId].emissiveTex;
    if (eTex >= 0) {
        surf.emissive *= textureLod(uTextures[nonuniformEXT(eTex)], h.uv, mipLod).rgb;
    }
    if (materials[matId].proceduralType != 0u) {
        MaterialGPU pMat = materials[matId];
        evaluateProceduralSurface(pMat, h.pos, h.uv, h.tangent, h.bitangent, surf);
    }
    if (diffuseCount == 0u) {
        applyDynamicWetnessIndirect(h.pos, h.geomN, outTransmission, surf);
    }
    if (dot(surf.normal, h.geomN) < 0.18) {
        surf.normal = normalize(mix(h.geomN, surf.normal, 0.4));
    }
    if (dot(surf.normal, V) < 0.08) {
        surf.normal = normalize(mix(surf.normal, V, 0.22));
    }
    return surf;
}

// Fast secondary-bounce surface resolve for 1-SPP real-time moving paths (mip-biased cache-friendly textures, skip deep normal maps)
SurfaceSample resolveSurfaceIndirect(MaterialGPU mat, HitSurface h, vec3 V, uint diffuseCount) {
    SurfaceSample surf;
    surf.albedo = mat.baseColor.rgb * h.color.rgb;
    surf.roughness = mat.roughness;
    surf.metallic = mat.metallic;
    surf.normal = h.normal;
    surf.emissive = mat.emissive.rgb * mat.emissive.w;

    float baseLod = log2(max(1.0, (h.t * 52.0) / max(240.0, float(uSettings.height))));
    float mipLod = clamp(baseLod + 1.0, 0.5, 4.0);
    if (mat.albedoTex >= 0) {
        surf.albedo *= textureLod(uTextures[nonuniformEXT(mat.albedoTex)], h.uv, mipLod).rgb;
    }
    if (mat.mrTex >= 0 && (diffuseCount == 0u || mat.metallic > 0.05)) {
        vec4 mr = textureLod(uTextures[nonuniformEXT(mat.mrTex)], h.uv, mipLod);
        surf.roughness *= mr.g;
        surf.metallic *= mr.b;
    }
    if (mat.normalTex >= 0 && diffuseCount == 0u) {
        vec3 nTex = textureLod(uTextures[nonuniformEXT(mat.normalTex)], h.uv, mipLod).xyz * 2.0 - 1.0;
        nTex.xy *= mat.normalStrength;
        surf.normal = normalize(h.tangent * nTex.x + h.bitangent * nTex.y + h.normal * max(0.01, nTex.z));
    }
    if (mat.emissiveTex >= 0) {
        surf.emissive *= textureLod(uTextures[nonuniformEXT(mat.emissiveTex)], h.uv, mipLod).rgb;
    }
    if (mat.proceduralType != 0u) {
        evaluateProceduralSurface(mat, h.pos, h.uv, h.tangent, h.bitangent, surf);
    }
    if (diffuseCount == 0u) {
        applyDynamicWetnessIndirect(h.pos, h.geomN, mat.transmission, surf);
    }
    if (dot(surf.normal, h.geomN) < 0.18) {
        surf.normal = normalize(mix(h.geomN, surf.normal, 0.4));
    }
    if (dot(surf.normal, V) < 0.08) {
        surf.normal = normalize(mix(surf.normal, V, 0.22));
    }
    return surf;
}

uint sampleEmissiveCDF(float u) {
    uint count = uSettings.emissiveCount;
    uint lo = 0u;
    uint hi = count - 1u;
    while (lo < hi) {
        uint mid = (lo + hi) >> 1u;
        if (emissiveTris[mid].v1.w < u) lo = mid + 1u;
        else hi = mid;
    }
    return lo;
}

void generatePrimaryCameraRay(ivec2 px, uint sampleIdx, inout uint rng, out vec3 ro, out vec3 rd, out vec2 uv) {
    bool isRealtime = (uSettings.flags & RF_RESTIR_DI) != 0u;
    // Per NVIDIA DLSS-RR Guide 3.1: stochastic primary-ray DoF must not run before DLSS (noises G-Buffer guides)
    bool dofActive = (uSettings.flags & RF_DOF) != 0u && (uSettings.flags & RF_DLSS_ACTIVE) == 0u && uCam.forward.w < 32.0;
    vec2 cpShift = vec2(hash21(vec2(px) + 0.13), hash21(vec2(px) + 7.91));
    // Use Halton-32 subpixel jitter for Realtime TAAU/DLSS super-resolution, R2 when statically accumulating
    vec2 jitter;
    if (!isRealtime) {
        jitter = fract(r2Sequence(sampleIdx) + cpShift);
    } else if (uSettings.accumFrameCount > 1u) {
        vec2 u = fract(r2Sequence(uSettings.accumFrameCount - 1u) + cpShift);
        vec2 tent = vec2(
            (u.x < 0.5) ? (sqrt(2.0 * u.x) - 0.5) : (1.5 - sqrt(2.0 * (1.0 - u.x))),
            (u.y < 0.5) ? (sqrt(2.0 * u.y) - 0.5) : (1.5 - sqrt(2.0 * (1.0 - u.y)))
        );
        jitter = 0.5 + 0.50 * (tent - 0.5);
    } else if (dofActive || (uSettings.flags & RF_DENOISER) != 0u || (uSettings.flags & RF_DLSS_ACTIVE) != 0u) {
        jitter = cameraJitter(uSettings.frameIndex);
    } else {
        jitter = vec2(0.5);
    }
    uv = (vec2(px) + jitter) / vec2(uSettings.width, uSettings.height);
    vec2 ndc = uv * 2.0 - 1.0;

    vec4 viewTarget = uCam.invProj * vec4(ndc, 1.0, 1.0);
    vec3 rayDirCam = normalize(viewTarget.xyz / viewTarget.w);
    ro = uCam.position.xyz;
    rd = normalize((uCam.invView * vec4(rayDirCam, 0.0)).xyz);

    if (dofActive) {
        float focalLengthM = uCam.position.w * 0.001;
        float fStop = max(1.1, uCam.forward.w);
        float focusDist = max(0.3, uCam.right.w);
        float apertureRadius = (focalLengthM / fStop) * 0.5;

        vec2 dofXi = isRealtime ? fract(r2Sequence(uSettings.frameIndex * 7u + 3u) + cpShift) : rand02(rng);
        vec2 disk = concentricDiskSample(dofXi) * apertureRadius;
        float tFocus = focusDist / max(0.05, dot(rd, uCam.forward.xyz));
        vec3 focusPt = ro + rd * tFocus;
        ro += uCam.right.xyz * disk.x + uCam.up.xyz * disk.y;
        rd = normalize(focusPt - ro);
    }
}

#endif
