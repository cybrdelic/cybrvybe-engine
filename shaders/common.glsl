// Common GPU structs, BufferReferences, RNG, and color utilities
#ifndef AETHER_COMMON_GLSL
#define AETHER_COMMON_GLSL

#extension GL_EXT_scalar_block_layout : require
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_nonuniform_qualifier : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

const float PI = 3.14159265359;
const float TWO_PI = 6.28318530718;
const float INV_PI = 0.31830988618;

const uint RF_DENOISER             = 1u << 0;
const uint RF_DOF                  = 1u << 1;
const uint RF_VOLUMETRIC           = 1u << 2;
const uint RF_BLOOM                = 1u << 3;
const uint RF_VIGNETTE             = 1u << 4;
const uint RF_DISPERSION           = 1u << 5;
const uint RF_RESTIR_DI            = 1u << 6;
const uint RF_RADIANCE_CACHE       = 1u << 7;
const uint RF_AUTO_EXPOSURE        = 1u << 8;
const uint RF_RESTIR_GI            = 1u << 9;
const uint RF_CHROMATIC_ABERRATION = 1u << 10;
const uint RF_FILM_GRAIN           = 1u << 11;
const uint RF_LENS_FLARE           = 1u << 12;
const uint RF_MOTION_BLUR          = 1u << 13;
const uint RF_COLOR_GRADING        = 1u << 14;
const uint RF_HDR_PQ               = 1u << 15;
const uint RF_HDR_SCRGB            = 1u << 16;
const uint RF_OFFLINE_REFERENCE    = 1u << 17;
const uint RF_DLSS_ACTIVE          = 1u << 18;
const uint RF_DLSS_RR              = 1u << 19;
const uint RF_LIGHTING_CUT         = 1u << 20;
const uint RF_CACHE_WARMING        = 1u << 21;
const uint RF_CACHE_COLD           = 1u << 22;
const uint RF_POST_FX_HDR          = 1u << 23;
const uint RF_POST_DOF_HDR         = 1u << 24;
const uint RF_PYRO_VOL_ACTIVE      = 1u << 25;
const uint RF_DYNAMIC_LIGHTING     = 1u << 26;
const uint RF_NO_SPARKS            = 1u << 27;
const uint RF_SPARSE_GI            = 1u << 28;
const uint RF_NO_SECONDARY_VOLUME  = 1u << 29;
const uint RF_MARINE_LUT_ACTIVE    = 1u << 30;

const uint RADIANCE_CACHE_SIZE = 262144u;
const uint GPU_PARTICLE_COUNT  = 512u;
const uint FIRE_SPARK_COUNT    = 384u;
const uint MAX_PARTICLE_EMITTERS = 24u;
const uint MAX_WATER_IMPULSES  = 128u;

struct VertexGPU {
    vec3 position;
    float u;
    vec3 normal;
    float v;
    vec4 tangent;
    vec4 color;
};

struct PackedVertexGPU {
    vec3 position;
    float u;
    float v;
    uint normOct;
    uint tanOct;
    uint colorRgba8;
};

layout(buffer_reference, scalar) readonly buffer VertexBuffer {
    VertexGPU v[];
};

layout(buffer_reference, scalar) readonly buffer PackedVertexBuffer {
    PackedVertexGPU v[];
};

vec3 octDecodeVec(vec2 e) {
    vec3 v = vec3(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        vec2 s = vec2(v.x >= 0.0 ? 1.0 : -1.0, v.y >= 0.0 ? 1.0 : -1.0);
        v.xy = (1.0 - abs(v.yx)) * s;
    }
    return normalize(v);
}

vec3 unpackOctNormalU32(uint p) {
    if (p == 0u) return vec3(0.0);
    float ex = float((p & 0xFFFFu) - 1u) * (2.0 / 65534.0) - 1.0;
    float ey = float(p >> 16u) * (2.0 / 65535.0) - 1.0;
    return octDecodeVec(vec2(ex, ey));
}

vec4 unpackOctTangentU32(uint p) {
    if (p == 0u) return vec4(0.0, 0.0, 0.0, 1.0);
    float ex = float(p & 0x7FFFu) * (2.0 / 32766.0) - 1.0;
    float ey = float((p >> 16u) & 0x7FFFu) * (2.0 / 32767.0) - 1.0;
    float s = ((p & 0x80000000u) != 0u) ? -1.0 : 1.0;
    return vec4(octDecodeVec(vec2(ex, ey)), s);
}

VertexGPU loadVertexGPU(uint64_t addr, uint idx, bool packed) {
    if (!packed) {
        return VertexBuffer(addr).v[idx];
    }
    PackedVertexGPU p = PackedVertexBuffer(addr).v[idx];
    VertexGPU outV;
    outV.position = p.position;
    outV.u = p.u;
    outV.normal = unpackOctNormalU32(p.normOct);
    outV.v = p.v;
    outV.tangent = unpackOctTangentU32(p.tanOct);
    outV.color = unpackUnorm4x8(p.colorRgba8);
    return outV;
}

layout(buffer_reference, scalar) readonly buffer IndexBuffer {
    uint i[];
};

struct MaterialGPU {
    vec4 baseColor;
    vec4 emissive;
    vec4 absorptionSigma;
    vec4 subsurfaceColor;

    float roughness;
    float metallic;
    float ior;
    float transmission;

    float clearcoat;
    float clearcoatRoughness;
    float sheen;
    float anisotropy;

    int albedoTex;
    int normalTex;
    int mrTex;
    int emissiveTex;

    uint proceduralType;
    float proceduralScale;
    float normalStrength;
    float flags;
    uint gltfAlphaMode;
    float gltfAlphaFactor;
    float gltfAlphaCutoff;
    uint gltfAuthored;
};

struct InstanceGPU {
    mat4 model;
    mat4 prevModel;
    uint64_t vertexAddress;
    uint64_t indexAddress;
    uint materialId;
    uint entityId;
    uint flags;
    uint pad;
    uint64_t prevVertexAddress;
    uint64_t pad2;
};

struct EmissiveTriGPU {
    vec4 v0;       // xyz = p0, w = area
    vec4 v1;       // xyz = p1, w = cumulative CDF
    vec4 v2;       // xyz = p2, w = pad
    vec4 emission; // xyz = radiance, w = total power
};

struct DynamicLightGPU {
    vec4 posRadius;      // xyz = worldPos, w = sphere radius
    vec4 colorIntensity; // rgb = color, w = intensity
    vec4 dirSpot;        // xyz = normalized spot dir, w = cos(outerAngle) (<-1.5 => point)
    vec4 spotParams;     // x = cos(innerAngle), y = maxRange, z = type, w = pad
};

struct DIReservoirGPU {
    vec4 lightPosType; // xyz = pos or sunDir, w = 0:none, 1:sun, 2:tri
    vec4 radianceW;    // rgb = radiance/irradiance, w = W
    float wSum;
    float pHat;
    uint M;
    uint triIdx;
};

struct GIReservoirGPU {
    vec4 samplePosLen;  // xyz = secondary hit worldPos (or virtual sky point), w = M
    vec4 sampleNormalW; // xyz = secondary hit geometric normal, w = unbiased weight W
    vec4 radiancePHat;  // rgb = outgoing radiance L_o(x_s), w = target PDF pHat
    vec4 meta;          // x = wSum, y = primary hitT, z = secondary hitT, w = flags (bit0: sky)
};

struct RadianceCacheCellGPU {
    uint accumR;
    uint accumG;
    uint accumB;
    uint sampleCount;
    int  accumShX;
    int  accumShY;
    int  accumShZ;
    uint keyTag;
    vec4 resolvedRad;
    vec4 resolvedShDir;
};

struct ExposureStateGPU {
    float avgLum;
    float adaptedEV100;
    float targetEV100;
    float pad;
};

layout(set = 0, binding = 0, std140) uniform CameraUBO {
    mat4 view;
    mat4 proj;
    mat4 invView;
    mat4 invProj;
    mat4 prevViewProj;
    vec4 position; // xyz = pos, w = focalLengthMm
    vec4 forward;  // xyz = forward, w = fStop
    vec4 right;    // xyz = right, w = focusDistance
    vec4 up;       // xyz = up, w = sensorHeightMm
    vec4 prevPosition;
    vec4 opticOriginType; // xyz = lens world center, w = opticType (0=off, 1=EOTech, 2=M4, 3=SRO)
    vec4 opticFwdMag;     // xyz = world optical bore forward, w = magnification (1.0..3.0)
    vec4 opticRightRad;   // xyz = world optical right, w = aperture radius (m)
    vec4 opticUpGlow;     // xyz = world optical up, w = reticle HDR intensity scale
} uCam;

layout(set = 0, binding = 1, std140) uniform RenderSettingsUBO {
    vec4 sunDirIntensity;
    vec4 sunColorTurbidity;
    vec4 fogParams;

    uint width;
    uint height;
    uint frameIndex;
    uint accumFrameCount;

    uint spp;
    uint maxBounces;
    uint emissiveCount;
    uint flags;

    float time;
    float exposureEV100;
    float bloomStrength;
    float fireflyClamp;

    uint toneMapper;
    uint debugView;
    float skyExposure;
    float mipBias;

    float totalEmissivePower;
    float exposureCompensation;
    float deltaTime;
    float renderScale;

    vec4 postFxA;
    vec4 postFxB;
    vec4 colorGrade;
    vec4 envMapParams;
    vec4 weatherFx; // x=rainWetness, y=puddleCoverage, z=rainIntensity, w=waterCaustics

    uint dynamicLightCount;
    uint prevWidth;
    uint prevHeight;
    uint particleEmitterCount;
    vec4 clouds; // cover, scale, opacity, horizontal offset
} uSettings;

struct ParticleGPU {
    vec4 posLife;
    vec4 velMaxLife;
    vec4 colorSize;
    vec4 meta;
};

struct ProjectedParticleGPU {
    vec4 screenRect;
    vec4 colorAlpha;
    vec4 velType;
    vec4 lifeParams;
};

struct ParticleEmitterGPU {
    vec4 posRadius;
    vec4 colorPower;
    vec4 params;
    vec4 extra;
};

layout(set = 0, binding = 2, std430) readonly buffer MaterialBuf {
    MaterialGPU materials[];
};

layout(set = 0, binding = 3, std430) readonly buffer InstanceBuf {
    InstanceGPU instances[];
};

layout(set = 0, binding = 4, std430) readonly buffer EmissiveBuf {
    EmissiveTriGPU emissiveTris[];
};

layout(set = 0, binding = 6) uniform sampler2D uTextures[];

layout(set = 0, binding = 7, std430) buffer DIReservoirCurrBuf {
    DIReservoirGPU diResCurr[];
};

layout(set = 0, binding = 8, std430) buffer DIReservoirPrevBuf {
    DIReservoirGPU diResPrev[];
};

layout(set = 0, binding = 9, std430) buffer RadianceCacheBuf {
    RadianceCacheCellGPU radCache[];
};

layout(set = 0, binding = 10, std430) buffer ExposureStateBuf {
    ExposureStateGPU uExposure;
    // One optional vec4 after the original 16-byte exposure state.
    // A live shader reload on an older host sees a zero-length tail.
    vec4 frameAir[];
};

layout(set = 0, binding = 11, std430) buffer GIReservoirCurrBuf {
    GIReservoirGPU giResCurr[];
};

layout(set = 0, binding = 12, std430) buffer GIReservoirPrevBuf {
    GIReservoirGPU giResPrev[];
};

layout(set = 0, binding = 13) uniform sampler2D uEnvMap;

layout(set = 0, binding = 14, std430) readonly buffer DynamicLightBuf {
    DynamicLightGPU dynamicLights[];
};

layout(set = 0, binding = 15, std430) buffer ParticleBuf {
    ParticleGPU gpuParticles[];
};

layout(set = 0, binding = 16, std430) buffer ProjectedParticleBuf {
    ProjectedParticleGPU projParticles[];
};

layout(set = 0, binding = 17, std430) readonly buffer ParticleEmitterBuf {
    ParticleEmitterGPU particleEmitters[];
};

struct WaterImpulseGPU {
    vec4 posRadStrength; // x = worldX, y = worldZ, z = radiusM, w = signedStrength
};

layout(set = 0, binding = 18, std430) readonly buffer FxSimStateBuf {
    vec4 arenaBoxMinActive;
    vec4 arenaBoxSizeVoxel;
    ivec4 arenaScrollCount;
    vec4 waterSimParams;
    vec4 waterWorldOrigin;
    ivec4 waterScrollDelta;
    WaterImpulseGPU waterImpulses[MAX_WATER_IMPULSES];
} uFxSim;

const uint PYRO_CDF_MAX_CELLS = 2048u;
struct PyroEmissiveCellGPU {
    vec4 posRad;   // xyz = cell world center, w = signed halfExtentM (<0 => hearth chamber encoded, >0 => arena)
    vec4 powerCdf; // xyz = cell integrated radiant intensity (cd), w = normalized prefix-sum CDF [0..1]
};

layout(set = 0, binding = 19, std430) buffer PyroEmissiveCdfBuf {
    uvec4 header; // x = activeCellCount, y = pad, z = floatBitsToUint(totalPower), w = pad
    PyroEmissiveCellGPU cells[PYRO_CDF_MAX_CELLS];
} uPyroCdf;

// Dual-lobe physical spotlight / tactical flashlight beam profile (hotspot + reflector ring + wide spill)
vec3 evalDynamicSpotProfile(DynamicLightGPU dl, vec3 lightToPointDir) {
    if (dl.dirSpot.w <= -1.5) return vec3(1.0); // omnidirectional point light
    float cosTheta = dot(lightToPointDir, normalize(dl.dirSpot.xyz));
    float outerCos = dl.dirSpot.w;
    if (cosTheta <= outerCos) return vec3(0.0);
    float innerCos = max(outerCos + 1e-4, dl.spotParams.x);

    // Vehicle low beams, positive horizontal angle toward the curb in
    // right-hand traffic. Smooth shield transition and broad foreground fill.
    if (dl.spotParams.z == 1. && dl.spotParams.w >= 1.) {
        vec3 axis=normalize(dl.dirSpot.xyz);
        vec3 side=cross(axis,vec3(0,1,0));
        side=dot(side,side)<1e-6 ? vec3(1,0,0) : normalize(side);
        vec2 q=vec2(dot(lightToPointDir,side),dot(lightToPointDir,cross(side,axis)))/cosTheta;
        bool sealed=dl.spotParams.w<1.5;
        float edge=(sealed?.012:.019)*smoothstep(-.035,.12,q.x);
        float pen=sealed?.024:.009;
        float shield=1.-smoothstep(edge-pen,edge+pen,q.y);
        vec2 h=(q-vec2(.042,-.020))/vec2(.16,sealed?.075:.045);
        vec2 f=(q-vec2(.02,-.092))/vec2(.36,.128);
        float beam=.79*exp(-dot(h,h))+.32*exp(-dot(f,f));
        return vec3((shield*beam+.007*exp(-dot(q,q)*13.))*smoothstep(outerCos,innerCos,cosTheta));
    }
    if (dl.spotParams.z > 1.5) {
        // Dual-lobe tactical LED flashlight optics: intense hotspot + subtle TIR reflector ring + soft peripheral spill
        float midCos = mix(outerCos, innerCos, 0.42);
        float core = pow(smoothstep(midCos, innerCos, cosTheta), 1.35);
        float ringW = max(0.004, (innerCos - midCos) * 0.22);
        float ring = exp(-pow((cosTheta - innerCos) / ringW, 2.0)) * 0.14;
        float spill = 0.14 * pow(smoothstep(outerCos, innerCos, cosTheta), 1.55);
        float atten = core + ring + spill;
        vec3 rimTint = mix(vec3(1.06, 0.96, 0.84), vec3(1.0), smoothstep(outerCos, innerCos, cosTheta));
        return rimTint * atten;
    }

    float s = smoothstep(outerCos, innerCos, cosTheta);
    return vec3(s * s);
}

void buildONB(vec3 n, out vec3 t, out vec3 b) {
    float s = (n.z >= 0.0) ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float bx = n.x * n.y * a;
    t = vec3(1.0 + s * n.x * n.x * a, s * bx, -s * n.x);
    b = vec3(bx, s + n.y * n.y * a, -n.y);
}

// Evaluate analytic spherical point/spot light with soft-penumbra disk jitter + smooth range fade
bool evalDynamicLightSample(DynamicLightGPU dl, vec3 P, vec2 xi,
                            out vec3 outL, out float outDist, out vec3 outIrradiance) {
    outL = vec3(0.0, 1.0, 0.0);
    outDist = 0.0;
    outIrradiance = vec3(0.0);
    if (dl.colorIntensity.w <= 1e-4) return false;

    vec3 toCenter = dl.posRadius.xyz - P;
    float centerDist2 = dot(toCenter, toCenter);
    float maxRange = max(1.0, dl.spotParams.y);
    if (centerDist2 >= maxRange * maxRange || centerDist2 < 1e-6) return false;
    float centerDist = sqrt(centerDist2);
    vec3 centerDir = toCenter / centerDist;

    vec3 spotProfile = evalDynamicSpotProfile(dl, -centerDir);
    if (dot(spotProfile, spotProfile) <= 1e-10) return false;

    // Soft-shadow area-disk jitter perpendicular to light vector
    float radius = max(0.01, dl.posRadius.w);
    vec3 lT, lB;
    buildONB(centerDir, lT, lB);
    float rDisk = radius * sqrt(clamp(xi.x, 0.0, 1.0));
    float phiDisk = TWO_PI * xi.y;
    vec3 samplePos = dl.posRadius.xyz + (lT * cos(phiDisk) + lB * sin(phiDisk)) * rDisk;

    vec3 toSample = samplePos - P;
    float dist2 = dot(toSample, toSample);
    outDist = sqrt(max(1e-6, dist2));
    outL = toSample / outDist;

    float rangeRatio = clamp(centerDist / maxRange, 0.0, 1.0);
    float r2 = rangeRatio * rangeRatio;
    float window = max(0.0, 1.0 - r2 * r2);
    float invSq = 1.0 / max(0.04, centerDist2 + radius * radius);
    outIrradiance = dl.colorIntensity.rgb * spotProfile * (dl.colorIntensity.w * invSq * window * window);
    return (dot(outIrradiance, outIrradiance) > 1e-10);
}

// High-quality xxhash32 pixel+frame seed (recommended by NVIDIA DLSS-RR Guide 3.5: zero spatial/temporal correlation!)
uint xxhash32Seed(uvec4 v) {
    uint h = v.w * 374761393u + 374761393u;
    h = ((h + v.x * 3266489917u) << 17u | (h + v.x * 3266489917u) >> 15u) * 668265263u;
    h = ((h + v.y * 3266489917u) << 17u | (h + v.y * 3266489917u) >> 15u) * 668265263u;
    h = ((h + v.z * 3266489917u) << 17u | (h + v.z * 3266489917u) >> 15u) * 668265263u;
    h ^= h >> 15u;
    h *= 2246822519u;
    h ^= h >> 13u;
    h *= 3266489917u;
    h ^= h >> 16u;
    return h;
}

uint seedPixel(ivec2 px, uint frameIdx, uint salt) {
    return xxhash32Seed(uvec4(uint(px.x), uint(px.y), frameIdx, salt));
}

// PCG32 RNG
uint pcgHash(inout uint state) {
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float rand01(inout uint state) {
    return float(pcgHash(state)) * (1.0 / 4294967296.0);
}

vec2 rand02(inout uint state) {
    return vec2(rand01(state), rand01(state));
}

vec2 r2Sequence(uint idx) {
    const float a1 = 0.7548776662466927;
    const float a2 = 0.5698402909980532;
    return fract(vec2(a1, a2) * float(idx + 1u));
}

// 8-sample Halton(2,3) camera subpixel jitter centered around [0,1)
vec2 halton23(uint i) {
    uint idx = (i & 7u) + 1u;
    float x = 0.0, f = 0.5;
    uint n = idx;
    while (n > 0u) { x += f * float(n & 1u); n >>= 1u; f *= 0.5; }
    float y = 0.0, g = 1.0 / 3.0;
    n = idx;
    while (n > 0u) { y += g * float(n % 3u); n /= 3u; g /= 3.0; }
    return vec2(x, y);
}

// 32-sample Halton(2,3) camera subpixel jitter (recommended by NVIDIA DLSS-RR spec)
vec2 halton23_32(uint i) {
    uint idx = (i & 31u) + 1u;
    float x = 0.0, f = 0.5;
    uint n = idx;
    while (n > 0u) { x += f * float(n & 1u); n >>= 1u; f *= 0.5; }
    float y = 0.0, g = 1.0 / 3.0;
    n = idx;
    while (n > 0u) { y += g * float(n % 3u); n /= 3u; g /= 3.0; }
    return vec2(x, y);
}

vec2 cameraJitter(uint frameIdx) {
    return ((uSettings.flags & RF_DLSS_ACTIVE) != 0u) ? halton23_32(frameIdx) : halton23(frameIdx);
}

// Spatiotemporal blue noise via Interleaved Gradient Noise + golden-ratio R2 temporal rotation
vec2 blueNoise2D(ivec2 px, uint frameIdx, uint salt) {
    vec2 p = vec2(px) + vec2(float(salt) * 19.37, float(salt) * 41.13);
    float b0 = fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
    float b1 = fract(52.9829189 * fract(dot(p.yx + vec2(13.7, 29.3), vec2(0.06711056, 0.00583715))));
    vec2 r2 = fract(vec2(0.7548776662466927, 0.5698402909980532) * float((frameIdx + salt * 7u) & 255u));
    return fract(vec2(b0, b1) + r2);
}

vec2 concentricDiskSample(vec2 u) {
    vec2 uOffset = 2.0 * u - 1.0;
    if (uOffset.x == 0.0 && uOffset.y == 0.0) return vec2(0.0);
    float theta, r;
    if (abs(uOffset.x) > abs(uOffset.y)) {
        r = uOffset.x;
        theta = (PI / 4.0) * (uOffset.y / uOffset.x);
    } else {
        r = uOffset.y;
        theta = (PI / 2.0) - (PI / 4.0) * (uOffset.x / uOffset.y);
    }
    return r * vec2(cos(theta), sin(theta));
}

float luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

float fireflyMetric(vec3 c) {
    return max(luminance(c), max(c.r, max(c.g, c.b)) * 0.45);
}

float powerHeuristic(float a, float b) {
    float a2 = a * a;
    return a2 / max(1e-8, a2 + b * b);
}

bool isFiniteVec3(vec3 v) {
    return !any(isnan(v)) && !any(isinf(v));
}

vec3 safeNormalize(vec3 v, vec3 fallback) {
    float l2 = dot(v, v);
    return (l2 > 1e-12 && !isinf(l2)) ? (v * inversesqrt(l2)) : fallback;
}

// --- 6-Cascade World-Anchored Spatial-Hash + L1-SH Radiance Cache ---
// Each cascade's grid is 100% world-origin anchored (0.04m / 0.08m / 0.16m / 0.32m / 0.64m / 1.28m) so camera motion never snaps voxel planes:
// close-up portraits & engine macros (<2.7m) resolve 4cm-8cm details while architectural halls (>=2.7m) keep fast 0.16m-1.28m cells!
float worldCascadeDither(vec3 worldPos) {
    vec3 p = worldPos * 3.5;
    ivec3 ip = ivec3(floor(p));
    vec3 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    uvec3 b = uvec3(ip);
    uint base0 = b.x * 374761393u + b.y * 668265263u + b.z * 2147483647u;
    const uvec4 offs = uvec4(0u, 374761393u, 668265263u, 374761393u + 668265263u);
    uvec4 h0 = (uvec4(base0) + offs) ^ 911u;
    h0 = ((h0 >> 16u) ^ h0) * 0x45d9f3bu;
    h0 = ((h0 >> 16u) ^ h0) & 1023u;
    uvec4 h1 = (uvec4(base0 + 2147483647u) + offs) ^ 911u;
    h1 = ((h1 >> 16u) ^ h1) * 0x45d9f3bu;
    h1 = ((h1 >> 16u) ^ h1) & 1023u;
    vec4 v0 = vec4(h0);
    vec4 v1 = vec4(h1);
    float z0 = mix(mix(v0.x, v0.y, f.x), mix(v0.z, v0.w, f.x), f.y);
    float z1 = mix(mix(v1.x, v1.y, f.x), mix(v1.z, v1.w, f.x), f.y);
    return (mix(z0, z1, f.z) * (1.0 / 1023.0) - 0.5) * 0.22;
}

// World-anchored spatial tent dither + gentle low-discrepancy R2 rotation:
// Dissolves 100% of cubic radCache voxel seams spatially while keeping world-space points temporally rock-solid during camera motion!
vec3 radCacheTentJitter(vec3 worldPos, uint frameIdx) {
    ivec3 q = ivec3(floor(worldPos * 197.0));
    uint h1 = xxhash32Seed(uvec4(uint(q.x), uint(q.y), uint(q.z), 41u));
    uint h2 = xxhash32Seed(uvec4(uint(q.x), uint(q.y), uint(q.z), 97u));
    vec2 s0 = vec2(float(h1 & 0xFFFFu), float(h1 >> 16u)) * (1.0 / 65535.0);
    vec2 s1 = vec2(float(h2 & 0xFFFFu), float(h2 >> 16u)) * (1.0 / 65535.0);
    vec2 r2a = r2Sequence(frameIdx & 31u);
    vec2 r2b = r2Sequence((frameIdx + 11u) & 31u);
    vec2 u0 = fract(s0 + r2a);
    vec2 u1 = fract(s1 + r2b);
    float nz = (fract(s0.x * 0.61803399 + r2a.y) - 0.5) * 0.14;
    return vec3((u0 - u1) * 0.80, nz);
}

uint selectRadianceCacheCascade(vec3 worldPos, vec3 camPos, out float outCellSize) {
    float dist = length(worldPos - camPos);
    float lf = log2(max(0.5, dist / 0.95)) + worldCascadeDither(worldPos);
    uint lod = uint(clamp(floor(lf), 0.0, 5.0));
    outCellSize = 0.04 * exp2(float(lod)); // 0.04m, 0.08m, 0.16m, 0.32m, 0.64m, 1.28m
    return lod;
}

uint hashRadianceCellLodWithTag(vec3 worldPos, vec3 N, uint lod, float cellSize, out uint outTag) {
    vec3 keyedPos = worldPos + N * (0.24 * cellSize);
    ivec3 ip = ivec3(floor(keyedPos / cellSize));
    ivec3 inorm = ivec3(round(N));
    uint h = uint(ip.x) * 73856093u ^ uint(ip.y) * 19349663u ^ uint(ip.z) * 83492791u
           ^ uint(inorm.x + 4) * 2654435761u ^ uint(inorm.y + 4) * 2246822519u ^ uint(inorm.z + 4) * 3266489917u
           ^ (lod * 0x9e3779b9u);
    uint h2 = (uint(ip.x + 131071) * 0x85ebca6bu) ^ (uint(ip.y + 131071) * 0xc2b2ae35u)
            ^ (uint(ip.z + 131071) * 0x27d4eb2fu) ^ (uint(inorm.x + 17) * 1664525u + uint(inorm.y + 19) * 1013904223u + uint(inorm.z + 23) * 214013u + lod * 65537u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    h2 ^= h2 >> 16u;
    h2 *= 0x846ca68bu;
    h2 ^= h2 >> 13u;
    outTag = h2 | 1u; // non-zero tag marks occupied cell
    return h & (RADIANCE_CACHE_SIZE - 1u);
}

// Power-of-two alternate bucket for 2-way associative radiance cache probing (tags are always odd).
uint alternateRadianceIndex(uint home, uint tag) {
    return home ^ (tag & (RADIANCE_CACHE_SIZE - 1u));
}

uint lookupRadianceCell2Way(vec3 worldPos, vec3 N, uint lod, float cellSize, bool allowAlt, out uint outTag) {
    uint home = hashRadianceCellLodWithTag(worldPos, N, lod, cellSize, outTag);
    if (allowAlt && radCache[home].keyTag != outTag) {
        return alternateRadianceIndex(home, outTag);
    }
    return home;
}

uint hashRadianceCellWithTag(vec3 worldPos, vec3 N, vec3 camPos, out uint outTag) {
    float cellSize;
    uint lod = selectRadianceCacheCascade(worldPos, camPos, cellSize);
    return hashRadianceCellLodWithTag(worldPos, N, lod, cellSize, outTag);
}

uint hashRadianceCell(vec3 worldPos, vec3 N, vec3 camPos) {
    uint dummyTag;
    return hashRadianceCellWithTag(worldPos, N, camPos, dummyTag);
}

// Hemispherical-mean-preserving L1 Spherical Harmonic normal-map directional irradiance modulation:
// E[evalRadCacheL1SH] == radE0 on every macro-plane (1.000x when surfN == geomN), while preserving normal-map relief in indirect GI!
vec3 evalRadCacheL1SH(vec3 radE0, vec3 shDir, vec3 surfN, vec3 geomN) {
    vec3 deltaN = surfN - geomN * dot(geomN, surfN);
    float dirGain = clamp(1.0 + 0.85 * dot(shDir, deltaN), 0.38, 1.72);
    return radE0 * dirGain;
}

// --- Canonical Cross-Shader Constants & Classification Helpers (Single Source of Truth) ---

// Pre-exposed diffuse irradiance cache E/(pi*Lmax) range & quantization (0..256*Lmax covers bright daylight sky/sun with zero clipping, overflow-proof >32K hits/cell/frame)
const float RAD_CACHE_QUANT    = 512.0;
const float RAD_CACHE_SH_QUANT = 256.0;
const float RAD_CACHE_MAX      = 256.0;

// Canonical Hybrid ReSTIR Path Tracing Multi-Lobe Target PDF (shared by pathtrace_gi_body.glsl & restir_gi.comp for 100% symmetric pairwise MIS)
float evalReSTIRPTTargetPHat(vec3 surfN, vec3 geomN, vec3 V, vec3 dir, vec3 Lo,
                             float thinTrans, float diffLum, float f0Lum, float alpha, float sheenW, bool hasRoughSpec) {
    float lumLo = luminance(Lo);
    if (lumLo <= 1e-7) return 0.0;
    float cosN = dot(surfN, dir);
    float cosG = dot(geomN, dir);
    if (cosN > 0.0 && cosG > 0.0) {
        float baseDiff = cosN * INV_PI;
        if (!hasRoughSpec) return lumLo * baseDiff;
        vec3 H = normalize(V + dir);
        float NdotV = max(1e-3, dot(surfN, V));
        float NdotH = max(0.0, dot(surfN, H));
        float VdotH = max(0.0, dot(V, H));
        float a2 = alpha * alpha;
        float dDen = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
        float D = a2 / max(1e-4, PI * dDen * dDen);
        float k = alpha * 0.5;
        float g1V = NdotV / max(1e-4, NdotV * (1.0 - k) + k);
        float g1L = cosN  / max(1e-4, cosN  * (1.0 - k) + k);
        float F = f0Lum + (1.0 - f0Lum) * pow(clamp(1.0 - VdotH, 0.0, 1.0), 5.0);
        float specTerm = (D * g1V * g1L * F) / max(1e-4, 4.0 * NdotV);
        if (sheenW > 1e-3) {
            float rim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.0);
            specTerm += sheenW * rim * 0.08 * cosN;
        }
        float specRatio = clamp(specTerm / max(0.08, diffLum), 0.0, baseDiff * 3.5);
        return lumLo * (baseDiff + specRatio);
    }
    if (thinTrans > 0.05 && cosG <= 0.0) {
        return lumLo * abs(cosN) * thinTrans * INV_PI;
    }
    return 0.0;
}

float preExposureLMax() {
    return max(1.0, 1.2 * exp2(uSettings.exposureEV100));
}

// Zero-copy macro helpers (avoids passing 192-byte MaterialGPU by value in unoptimized SPIR-V!)
#define isClothMaterial(mat) (((mat).sheen > 0.05) || ((mat).flags > 0.015 && (mat).flags <= 0.15))
#define isFoliageMaterial(mat) ((mat).flags > 0.15)
#define isSpecularLikeMaterial(mat, met, rgh, baseAlb, emis) ( \
    ((mat).albedoTex < 0) && ((mat).proceduralType == 0u) && ( \
        ((mat).transmission > 0.25) \
        || ((met) > 0.7 && (rgh) < 0.22) \
        || ((met) > 0.5 && (mat).clearcoat > 0.35 && (mat).clearcoatRoughness < 0.08 && luminance(baseAlb) < 0.15) \
        || ((mat).subsurfaceColor.w > 0.25) \
    ) \
)
#define needsDedicatedSpecularRay(mat, met, rgh) ( \
    ((mat).transmission > 0.05) \
    || ((mat).subsurfaceColor.w > 0.25) \
    || ((mat).clearcoat > 0.15) \
    || (isClothMaterial(mat) && (met) > 0.35 && (rgh) < 0.68) \
    || ((mat).flags <= 0.15 && (((met) > 0.25 && (rgh) < 0.72) || (rgh) < 0.26)) \
)

// --- Canonical 3D Temporal Froxel Volumetric Grid (320x180x128 exponential radial depth = 8x finer shafts & Venetian blind ribbons) ---
const uvec3 VOL_FROXEL_DIM = uvec3(320u, 180u, 128u);
const float VOL_NEAR_DIST  = 0.35;
const float VOL_FAR_DIST   = 64.0;
const float VOL_LOG_RATIO  = 5.2087093; // log(64.0 / 0.35)

float volSliceToDepth(float sliceF) {
    float u = clamp(sliceF / float(VOL_FROXEL_DIM.z), 0.0, 1.0);
    return VOL_NEAR_DIST * exp(u * VOL_LOG_RATIO);
}

float volDepthToSliceF(float depth) {
    float u = clamp(log(max(depth, VOL_NEAR_DIST) / VOL_NEAR_DIST) / VOL_LOG_RATIO, 0.0, 1.0);
    return u * float(VOL_FROXEL_DIM.z);
}

float volDepthToTexW(float depth, float sliceDither) {
    // Map radial ray distance to normalized 3D texture W coordinate where slice z covers [d(z), d(z+1)]
    // and texel center (z + 0.5) / D holds cumulative integral at d(z + 1)
    float sf = volDepthToSliceF(depth) + sliceDither;
    return clamp((sf - 0.5) / float(VOL_FROXEL_DIM.z), 0.5 / float(VOL_FROXEL_DIM.z), 1.0 - 0.5 / float(VOL_FROXEL_DIM.z));
}

float computeFogTransmittance(vec3 ro, vec3 rd, float maxDist) {
    // Real-time modes apply exact analytical Beer-Lambert transmittance via the 3D Froxel volume in tonemap/bloom
    if ((uSettings.flags & RF_RESTIR_DI) != 0u) {
        return 1.0;
    }
    if ((uSettings.flags & RF_VOLUMETRIC) == 0u || uSettings.fogParams.x <= 0.018 || uSettings.fogParams.z <= 1e-5) {
        return 1.0;
    }
    float d = max(0.0, min(maxDist, 42.0) - 6.0);
    float midY = ro.y + rd.y * (min(maxDist, 42.0) * 0.5);
    float sigma = uSettings.fogParams.x * exp(-max(0.0, midY - 0.35) * (uSettings.fogParams.y * 1.5));
    return exp(-d * sigma * 0.24);
}

#endif

