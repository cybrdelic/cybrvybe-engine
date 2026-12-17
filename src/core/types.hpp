#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstddef>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace aether {

using u8  = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using f32 = float;
using f64 = double;

enum class ProceduralMaterialType : u32 {
    None = 0,
    TravertineMarble = 1,
    BrushedMetal = 2,
    WalnutWood = 3,
    ArchitecturalConcrete = 4,
    WaterRipples = 5,
    VelvetCloth = 6,
    StudioFloor = 7,
    CharredCoals = 8,
    MacroWeathering = 9
};

enum class ToneMapperMode : u32 {
    AgX = 0,
    ACES = 1,
    Neutral = 2
};

enum class DebugViewMode : u32 {
    Beauty = 0,
    Albedo = 1,
    WorldNormal = 2,
    Depth = 3,
    MotionVectors = 4,
    Variance = 5,
    RawNoisy = 6
};

// 64 bytes, scalar/std430 aligned
struct alignas(16) VertexGPU {
    glm::vec3 position{0.0f};
    f32 u = 0.0f;
    glm::vec3 normal{0.0f, 1.0f, 0.0f};
    f32 v = 0.0f;
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f};
    glm::vec4 color{1.0f}; // glTF COLOR_0, already linear.
};
static_assert(sizeof(VertexGPU) == 64 && offsetof(VertexGPU, color) == 48, "VertexGPU layout mismatch");

// 32 bytes — compact static GPU vertex buffer (exact FP32 position & UV, 16-bit octahedral normal/tangent, RGBA8 linear color)
struct alignas(16) PackedVertexGPU {
    glm::vec3 position{0.0f};
    f32 u = 0.0f;
    f32 v = 0.0f;
    u32 normOct = 0u;
    u32 tanOct = 0u;
    u32 colorRgba8 = 0xFFFFFFFFu;
};
static_assert(sizeof(PackedVertexGPU) == 32 && offsetof(PackedVertexGPU, position) == 0, "PackedVertexGPU layout mismatch");

inline u32 packOctNormalU32(glm::vec3 n) {
    const f32 l2 = glm::dot(n, n);
    if (!(l2 > 1e-12f)) return 0u;
    n /= std::sqrt(l2);
    const f32 l1 = std::abs(n.x) + std::abs(n.y) + std::abs(n.z);
    if (!(l1 > 1e-8f)) return 0u;
    glm::vec3 o = n / l1;
    if (o.z < 0.0f) {
        const f32 ox = (1.0f - std::abs(o.y)) * (o.x >= 0.0f ? 1.0f : -1.0f);
        const f32 oy = (1.0f - std::abs(o.x)) * (o.y >= 0.0f ? 1.0f : -1.0f);
        o.x = ox;
        o.y = oy;
    }
    const u32 qx = 1u + static_cast<u32>(std::clamp(std::lround((o.x * 0.5f + 0.5f) * 65534.0f), 0l, 65534l));
    const u32 qy = static_cast<u32>(std::clamp(std::lround((o.y * 0.5f + 0.5f) * 65535.0f), 0l, 65535l));
    return qx | (qy << 16u);
}

inline u32 packOctTangentU32(glm::vec4 t) {
    glm::vec3 tv(t.x, t.y, t.z);
    const f32 l2 = glm::dot(tv, tv);
    if (!(l2 > 1e-12f)) return 0u;
    tv /= std::sqrt(l2);
    const f32 l1 = std::abs(tv.x) + std::abs(tv.y) + std::abs(tv.z);
    if (!(l1 > 1e-8f)) return 0u;
    glm::vec3 o = tv / l1;
    if (o.z < 0.0f) {
        const f32 ox = (1.0f - std::abs(o.y)) * (o.x >= 0.0f ? 1.0f : -1.0f);
        const f32 oy = (1.0f - std::abs(o.x)) * (o.y >= 0.0f ? 1.0f : -1.0f);
        o.x = ox;
        o.y = oy;
    }
    const u32 qx = static_cast<u32>(std::clamp(std::lround((o.x * 0.5f + 0.5f) * 32766.0f), 0l, 32766l));
    const u32 qy = static_cast<u32>(std::clamp(std::lround((o.y * 0.5f + 0.5f) * 32767.0f), 0l, 32767l));
    const u32 negSign = (t.w < -0.5f) ? 1u : 0u;
    return qx | 0x8000u | (qy << 16u) | (negSign << 31u);
}

inline PackedVertexGPU packVertexGPU(const VertexGPU& v) {
    PackedVertexGPU p{};
    p.position = v.position;
    p.u = v.u;
    p.v = v.v;
    p.normOct = packOctNormalU32(v.normal);
    p.tanOct = packOctTangentU32(v.tangent);
    const auto toU8 = [](f32 c) -> u32 {
        return static_cast<u32>(std::clamp(std::lround(std::clamp(c, 0.0f, 1.0f) * 255.0f), 0l, 255l));
    };
    p.colorRgba8 = toU8(v.color.r) | (toU8(v.color.g) << 8u) | (toU8(v.color.b) << 16u) | (toU8(v.color.a) << 24u);
    return p;
}

// 144 bytes
struct alignas(16) MaterialGPU {
    glm::vec4 baseColor{0.8f, 0.8f, 0.8f, 1.0f};
    glm::vec4 emissive{0.0f, 0.0f, 0.0f, 0.0f};
    glm::vec4 absorptionSigma{0.0f, 0.0f, 0.0f, 0.0f};
    glm::vec4 subsurfaceColor{0.9f, 0.4f, 0.25f, 0.0f};

    f32 roughness = 0.4f;
    f32 metallic = 0.0f;
    f32 ior = 1.5f;
    f32 transmission = 0.0f;

    f32 clearcoat = 0.0f;
    f32 clearcoatRoughness = 0.05f;
    f32 sheen = 0.0f;
    f32 anisotropy = 0.0f;

    i32 albedoTex = -1;
    i32 normalTex = -1;
    i32 mrTex = -1;
    i32 emissiveTex = -1;

    u32 proceduralType = 0;
    f32 proceduralScale = 1.0f;
    f32 normalStrength = 1.0f;
    f32 flags = 0.0f;
    u32 gltfAlphaMode = 0; // 0=native, 1=OPAQUE, 2=MASK, 3=BLEND
    f32 gltfAlphaFactor = 1.0f;
    f32 gltfAlphaCutoff = 0.5f;
    u32 gltfAuthored = 0;
};
static_assert(sizeof(MaterialGPU) == 144, "MaterialGPU layout mismatch");

// 176 bytes
struct alignas(16) InstanceGPU {
    glm::mat4 model{1.0f};
    glm::mat4 prevModel{1.0f};
    u64 vertexAddress = 0;
    u64 indexAddress = 0;
    u32 materialId = 0;
    u32 entityId = 0;
    u32 flags = 0;
    u32 pad = 0;
    u64 prevVertexAddress = 0; // non-zero for deforming dynamic meshes (skinned characters / XPBD cloth)
    u64 pad2 = 0;
};
static_assert(sizeof(InstanceGPU) == 176, "InstanceGPU must be 176 bytes");

// 64 bytes
struct alignas(16) EmissiveTriGPU {
    glm::vec4 v0{0.0f};       // xyz = p0, w = area
    glm::vec4 v1{0.0f};       // xyz = p1, w = cumulative CDF
    glm::vec4 v2{0.0f};       // xyz = p2, w = pad
    glm::vec4 emission{0.0f}; // xyz = emissive radiance (nits), w = total power
};
static_assert(sizeof(EmissiveTriGPU) == 64, "EmissiveTriGPU must be 64 bytes");

// 64 bytes — Real-Time Dynamic Analytic Point / Spot Light (flashlights, torches, muzzle flashes)
struct alignas(16) DynamicLightGPU {
    glm::vec4 posRadius{0.0f, 0.0f, 0.0f, 0.08f};       // xyz = worldPos, w = sphere radius (soft shadow penumbra)
    glm::vec4 colorIntensity{1.0f, 0.95f, 0.85f, 0.0f}; // rgb = linear color, w = luminous intensity
    glm::vec4 dirSpot{0.0f, -1.0f, 0.0f, -2.0f};        // xyz = normalized spot dir, w = cos(outerAngle) (< -1.5 => point)
    glm::vec4 spotParams{0.0f, 32.0f, 0.0f, 0.0f};      // x = cos(innerAngle), y = maxRange, z = type (0=point, 1=spot), w = pad
};
static_assert(sizeof(DynamicLightGPU) == 64, "DynamicLightGPU must be 64 bytes");
constexpr u32 MAX_DYNAMIC_LIGHTS = 128u;

// 48 bytes — Spatiotemporal ReSTIR DI Reservoir
struct alignas(16) DIReservoirGPU {
    glm::vec4 lightPosType{0.0f}; // xyz = pos or sun dir, w = type (0=none, 1=sun, 2=tri)
    glm::vec4 radianceW{0.0f};    // rgb = sample radiance, w = unbiased weight W
    f32 wSum = 0.0f;
    f32 pHat = 0.0f;
    u32 M = 0;
    u32 triIdx = 0;
};
static_assert(sizeof(DIReservoirGPU) == 48, "DIReservoirGPU must be 48 bytes");

// 64 bytes — Spatiotemporal ReSTIR GI Reservoir (Ouyang et al. 2021)
struct alignas(16) GIReservoirGPU {
    glm::vec4 samplePosLen{0.0f};   // xyz = secondary hit worldPos (or virtual sky point), w = M
    glm::vec4 sampleNormalW{0.0f};  // xyz = secondary hit geometric normal, w = unbiased weight W
    glm::vec4 radiancePHat{0.0f};   // rgb = outgoing radiance L_o(x_s), w = target PDF pHat
    glm::vec4 meta{0.0f};           // x = wSum, y = primary hitT, z = secondary hitT, w = flags (bit0: sky)
};
static_assert(sizeof(GIReservoirGPU) == 64, "GIReservoirGPU must be 64 bytes");

// 64 bytes — Multi-Cascade World-Space L1-SH Hash-Grid Radiance Cache Cell (GPU L2 sector aligned)
struct alignas(16) RadianceCacheCellGPU {
    u32 accumR = 0;
    u32 accumG = 0;
    u32 accumB = 0;
    u32 sampleCount = 0;
    i32 accumShX = 0;
    i32 accumShY = 0;
    i32 accumShZ = 0;
    u32 keyTag = 0;
    glm::vec4 resolvedRad{0.0f};   // rgb = EMA diffuse irradiance E_0/(pi*Lmax), w = confidence M/M_MAX
    glm::vec4 resolvedShDir{0.0f}; // xyz = normalized L1 SH directional flux ratio G_1/E_0, w = pad
};
static_assert(sizeof(RadianceCacheCellGPU) == 64, "RadianceCacheCellGPU must be 64 bytes");
constexpr u32 RADIANCE_CACHE_SIZE = 262144u; // 16 MB 4-cascade L1-SH spatial hash table

// 16 bytes — GPU Auto-Exposure Metering State
struct alignas(16) ExposureStateGPU {
    f32 avgLum = 100.0f;
    f32 adaptedEV100 = 12.0f;
    f32 targetEV100 = 12.0f;
    f32 pad = 0.0f;
};
static_assert(sizeof(ExposureStateGPU) == 16, "ExposureStateGPU must be 16 bytes");

// 464 bytes
struct alignas(16) CameraUBO {
    glm::mat4 view{1.0f};
    glm::mat4 proj{1.0f};
    glm::mat4 invView{1.0f};
    glm::mat4 invProj{1.0f};
    glm::mat4 prevViewProj{1.0f};

    glm::vec4 position{0.0f, 2.0f, 6.0f, 0.0f};     // xyz = pos, w = focalLengthMm
    glm::vec4 forward{0.0f, 0.0f, -1.0f, 0.0f};     // xyz = forward, w = fStop
    glm::vec4 right{1.0f, 0.0f, 0.0f, 0.0f};        // xyz = right, w = focusDistance
    glm::vec4 up{0.0f, 1.0f, 0.0f, 0.0f};           // xyz = up, w = sensorHeightMm
    glm::vec4 prevPosition{0.0f, 2.0f, 6.0f, 0.0f}; // xyz = prev frame camera world pos

    // True path-traced optical sight frame (0 = inactive, 1 = EOTech EXPS3, 2 = M4 Ghost Ring, 3 = 2011 Trijicon SRO)
    glm::vec4 opticOriginType{0.0f, 0.0f, 0.0f, 0.0f}; // xyz = optic lens world center, w = opticType
    glm::vec4 opticFwdMag{0.0f, 0.0f, -1.0f, 1.0f};    // xyz = world optical bore forward, w = magnification (1.0..3.0)
    glm::vec4 opticRightRad{1.0f, 0.0f, 0.0f, 0.02f};  // xyz = world optical right, w = physical aperture radius (m)
    glm::vec4 opticUpGlow{0.0f, 1.0f, 0.0f, 1.0f};     // xyz = world optical up, w = reticle HDR intensity multiplier
};
static_assert(sizeof(CameraUBO) == 464, "CameraUBO must be 464 bytes");

// Keep this layout in lockstep with shaders/common.glsl.
struct alignas(16) RenderSettingsUBO {
    glm::vec4 sunDirIntensity{0.55f, 0.48f, 0.68f, 85000.0f};
    glm::vec4 sunColorTurbidity{1.0f, 0.94f, 0.85f, 2.4f};
    glm::vec4 fogParams{0.008f, 0.045f, 0.55f, 0.72f};

    u32 width = 1280;          // internal render width
    u32 height = 720;          // internal render height
    u32 frameIndex = 0;
    u32 accumFrameCount = 1;

    u32 spp = 1;
    u32 maxBounces = 8;
    u32 emissiveCount = 0;
    u32 flags = 1;

    f32 time = 0.0f;
    f32 exposureEV100 = 12.0f;
    f32 bloomStrength = 0.08f;
    f32 fireflyClamp = 240000.0f;

    u32 toneMapper = 0;
    u32 debugView = 0;
    f32 skyExposure = 0.60f;
    f32 mipBias = 0.0f;

    f32 totalEmissivePower = 0.0f;
    f32 exposureCompensation = 0.0f;
    f32 deltaTime = 0.016f;
    f32 renderScale = 1.0f;

    glm::vec4 postFxA{0.0f, 0.0f, 0.28f, 0.0f};        // x=ca, y=grain, z=vignette, w=lensFlare
    glm::vec4 postFxB{0.0f, 0.28f, 800.0f, 203.0f};    // x=motionBlur, y=sharpen, z=hdrPeakNits, w=hdrPaperWhite
    glm::vec4 colorGrade{0.0f, 0.0f, 1.0f, 1.0f};      // x=temp, y=tint, z=contrast, w=saturation
    glm::vec4 envMapParams{0.0f, 0.0f, 0.0f, 0.0f};    // x=envScale (>0 active), y=rotRad, z=pad, w=mipCount
    glm::vec4 weatherFx{0.0f, 0.55f, 0.0f, 0.0f};      // x=rainWetness, y=puddleCoverage, z=rainIntensity, w=waterCaustics

    u32 dynamicLightCount = 0;
    u32 prevWidth = 1280;
    u32 prevHeight = 720;
    u32 particleEmitterCount = 0;
    glm::vec4 clouds{-1.f, 1.f, 0.f, 0.f}; // cover, scale, scatter, offset
};
static_assert(sizeof(RenderSettingsUBO) == 240, "RenderSettingsUBO must be 240 bytes");

struct alignas(16) ParticleGPU {
    glm::vec4 posLife{0.0f};     // xyz = worldPos, w = age (<=0 inactive)
    glm::vec4 velMaxLife{0.0f};  // xyz = velocity, w = maxLife
    glm::vec4 colorSize{0.0f};   // rgb = base HDR color (nits), w = radius (m)
    glm::vec4 meta{0.0f};        // x = type (0=ember, 1=flame, 2=spark), y = seed, z = emitterIdx, w = intensity
};
static_assert(sizeof(ParticleGPU) == 64, "ParticleGPU must be 64 bytes");

struct alignas(16) ProjectedParticleGPU {
    glm::vec4 screenRect{0.0f};  // x = centerPxX, y = centerPxY, z = radiusPx, w = viewDepth (<=0 culled)
    glm::vec4 colorAlpha{0.0f};  // rgb = pre-exposed HDR color, w = opacity
    glm::vec4 velType{0.0f};     // xy = screen velocity px (for spark streak), z = type, w = seed
    glm::vec4 lifeParams{0.0f};  // x = lifeFrac (0..1), y = worldSize, z = pad, w = pad
};
static_assert(sizeof(ProjectedParticleGPU) == 64, "ProjectedParticleGPU must be 64 bytes");

struct alignas(16) ParticleEmitterGPU {
    glm::vec4 posRadius{0.0f};   // xyz = world origin, w = spawn disk radius
    glm::vec4 colorPower{0.0f};  // rgb = tint, w = HDR nits scale
    glm::vec4 params{0.0f};      // x = type (0=fire+embers, 1=neonSparks, 2=embersOnly), y = riseSpeed, z = spread, w = sizeScale
    glm::vec4 extra{0.0f};       // x = flameHeight, y = pad, z = pad, w = pad
};
static_assert(sizeof(ParticleEmitterGPU) == 64, "ParticleEmitterGPU must be 64 bytes");

constexpr u32 MAX_WATER_IMPULSES = 128u;

struct alignas(16) WaterImpulseGPU {
    glm::vec4 posRadStrength{0.0f}; // x = worldX, y = worldZ, z = radiusM, w = signedStrength
};
static_assert(sizeof(WaterImpulseGPU) == 16, "WaterImpulseGPU must be 16 bytes");

struct alignas(16) FxSimStateGPU {
    glm::vec4 arenaBoxMinActive{0.0f};                       // xyz = Grid 1 world boxMin, w = >0.5 when Grid 1 active
    glm::vec4 arenaBoxSizeVoxel{12.8f, 7.68f, 12.8f, 0.08f}; // xyz = Grid 1 world size, w = voxelSizeM
    glm::ivec4 arenaScrollCount{0};                          // xyz = integer voxel scroll delta, w = waterImpulseCount
    glm::vec4 waterSimParams{25.6f, 4.4f, 0.016f, 0.0f};     // x = coarseSpanM (25.6m), y = fineSpanM (4.4m), z = dt, w = simTime
    glm::vec4 waterWorldOrigin{0.0f};                        // xy = coarse/state boxMinXZ, zw = fine boxMinXZ
    glm::ivec4 waterScrollDelta{0};                          // xy = coarse/state integer texel scroll, zw = fine integer scroll
    WaterImpulseGPU waterImpulses[MAX_WATER_IMPULSES]{};
};
static_assert(sizeof(FxSimStateGPU) == 96 + MAX_WATER_IMPULSES * 16, "FxSimStateGPU layout mismatch");

constexpr u32 PYRO_CDF_MAX_CELLS = 2048u;
struct alignas(16) PyroEmissiveCellGPU {
    glm::vec4 posRad{0.0f};   // xyz = cell world center, w = halfExtentM (sign encodes hearth vs arena)
    glm::vec4 powerCdf{0.0f}; // xyz = cell radiant intensity (cd), w = normalized prefix-sum CDF [0..1]
};
struct alignas(16) PyroEmissiveCdfBufferGPU {
    glm::uvec4 header{0u};    // x = activeCellCount, y = pad, z = floatBitsToUint(totalPower), w = pad
    PyroEmissiveCellGPU cells[PYRO_CDF_MAX_CELLS]{};
};
static_assert(sizeof(PyroEmissiveCdfBufferGPU) == 16 + PYRO_CDF_MAX_CELLS * 32, "PyroEmissiveCdfBufferGPU layout mismatch");

enum RenderFlags : u32 {
    RF_DENOISER             = 1u << 0,
    RF_DOF                  = 1u << 1,
    RF_VOLUMETRIC           = 1u << 2,
    RF_BLOOM                = 1u << 3,
    RF_VIGNETTE             = 1u << 4,
    RF_DISPERSION           = 1u << 5,
    RF_RESTIR_DI            = 1u << 6,
    RF_RADIANCE_CACHE       = 1u << 7,
    RF_AUTO_EXPOSURE        = 1u << 8,
    RF_RESTIR_GI            = 1u << 9,
    RF_CHROMATIC_ABERRATION = 1u << 10,
    RF_FILM_GRAIN           = 1u << 11,
    RF_LENS_FLARE           = 1u << 12,
    RF_MOTION_BLUR          = 1u << 13,
    RF_COLOR_GRADING        = 1u << 14,
    RF_HDR_PQ               = 1u << 15,
    RF_HDR_SCRGB            = 1u << 16,
    RF_OFFLINE_REFERENCE    = 1u << 17,
    RF_DLSS_ACTIVE          = 1u << 18,
    RF_DLSS_RR              = 1u << 19,
    RF_LIGHTING_CUT         = 1u << 20,
    RF_CACHE_WARMING        = 1u << 21,
    RF_CACHE_COLD           = 1u << 22,
    RF_POST_FX_HDR          = 1u << 23,
    RF_POST_DOF_HDR         = 1u << 24,
    RF_PYRO_VOL_ACTIVE      = 1u << 25,
    RF_DYNAMIC_LIGHTING     = 1u << 26,
    RF_NO_SPARKS            = 1u << 27,
    RF_SPARSE_GI            = 1u << 28,
    RF_NO_SECONDARY_VOLUME  = 1u << 29,
    RF_MARINE_LUT_ACTIVE    = 1u << 30
};

} // namespace aether
