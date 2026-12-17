#pragma once

#include "core/types.hpp"
#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

namespace aether {

// Explicit physical material classification (replaces ad-hoc runtime mesh/material name string scans).
enum class SurfaceClass : u8 {
    Unknown = 0,
    Stucco = 1,
    Drywall = 2,
    Concrete = 3,
    Asphalt = 4,
    Masonry = 5,
    Timber = 6,
    Metal = 7,
    Glass = 8,
    Soil = 9,
    Foliage = 10,
    Fabric = 11,
    Ceramic = 12,
    Water = 13,
    Skin = 14,
    Hair = 15
};

// Explicit mesh role bitmask cached once at asset import / mesh creation time.
enum class MeshRoleFlags : u32 {
    None             = 0u,
    GroundHardscape  = 1u << 0u, // Roads, sidewalks, curbs, slabs, floors (priority Jolt static support)
    Architectural    = 1u << 1u, // Building walls, roofs, decks, framing
    Foliage          = 1u << 2u, // Grass, shrubs, palms, trees, iceplant (excluded from Jolt static & wall framing)
    Vehicle          = 1u << 3u, // Drivable & ambient vehicle submeshes
    Character        = 1u << 4u, // Playable character & NPC skinned/hair submeshes
    DestructionPool  = 1u << 5u, // Pre-allocated Destr_* / FB_* pooled entities
    InteractiveDoor  = 1u << 6u, // Hinged / sliding interactive doors
    NonWallProp      = 1u << 7u, // Poles, fences, benches, bins, hydrants, signs, garages (never spawn house framing!)
    Backdrop         = 1u << 8u, // Distant mountains, sky/horizon cards, ocean plane
    ExcludeJolt      = 1u << 9u  // Explicitly excluded from Jolt static MeshShape bubble
};

inline constexpr MeshRoleFlags operator|(MeshRoleFlags a, MeshRoleFlags b) {
    return static_cast<MeshRoleFlags>(static_cast<u32>(a) | static_cast<u32>(b));
}
inline constexpr MeshRoleFlags operator&(MeshRoleFlags a, MeshRoleFlags b) {
    return static_cast<MeshRoleFlags>(static_cast<u32>(a) & static_cast<u32>(b));
}
inline constexpr MeshRoleFlags& operator|=(MeshRoleFlags& a, MeshRoleFlags b) {
    a = a | b;
    return a;
}
inline constexpr bool hasRole(MeshRoleFlags flags, MeshRoleFlags bit) {
    return (static_cast<u32>(flags) & static_cast<u32>(bit)) != 0u;
}

// Explicit shader feature flags for MaterialEntry (replaces repeated full-scene scans).
enum class MaterialFeatureFlags : u8 {
    None       = 0u,
    Procedural = 1u << 0u,
    Subsurface = 1u << 1u,
    AlphaBlend = 1u << 2u,
    AlphaMask  = 1u << 3u,
    Emissive   = 1u << 4u,
    Refractive = 1u << 5u
};

inline constexpr MaterialFeatureFlags operator|(MaterialFeatureFlags a, MaterialFeatureFlags b) {
    return static_cast<MaterialFeatureFlags>(static_cast<u8>(a) | static_cast<u8>(b));
}
inline constexpr bool hasMatFeature(MaterialFeatureFlags f, MaterialFeatureFlags bit) {
    return (static_cast<u8>(f) & static_cast<u8>(bit)) != 0u;
}

// Named detail-tag constants synced with shaders/coastal_surface.glsl (replaces raw magic integers in gltfAuthored >> 8).
enum class SurfaceDetailTag : u8 {
    None              = 0u,
    ConcreteWalk      = 1u,
    StuccoWall        = 2u,
    AsphaltRoad       = 3u,
    BeachSand         = 4u,
    BluffEarth        = 5u,
    HumanSkin         = 6u,
    BroadleafFoliage  = 7u,
    HumanHair         = 8u,
    WeatheredWood     = 9u,
    CeramicTile       = 10u,
    ArchitecturalGlass= 11u,
    CoastalGrass      = 12u,
    RoofShingle       = 13u,
    BrickMasonry      = 14u,
    GalvanizedMetal   = 15u,
    DrywallInterior   = 18u,
    FabricCanvas      = 20u,
    ShatteredGlass    = 23u,
    GypsumCore        = 44u,
    ConcreteAggregate = 45u,
    DouglasFirLumber  = 46u,
    SteelRebar        = 47u,
    FiberglassBatt    = 48u,
    OSBSheathing      = 49u,
    BulletCrater      = 50u
};

inline void setMaterialDetailTag(MaterialGPU& gpu, SurfaceDetailTag tag) {
    gpu.gltfAuthored = (gpu.gltfAuthored & ~0xFF00u) | (static_cast<u32>(tag) << 8u);
}

inline SurfaceDetailTag getMaterialDetailTag(const MaterialGPU& gpu) {
    return static_cast<SurfaceDetailTag>((gpu.gltfAuthored >> 8u) & 0xFFu);
}

// Compute explicit MaterialFeatureFlags from a MaterialGPU (single source of truth matching Renderer::refreshActiveMaterialFlags).
inline MaterialFeatureFlags computeMaterialFeatures(const MaterialGPU& g) {
    MaterialFeatureFlags f = MaterialFeatureFlags::None;
    if (g.proceduralType != 0u) f = f | MaterialFeatureFlags::Procedural;
    if (g.subsurfaceColor.a > 1e-4f) f = f | MaterialFeatureFlags::Subsurface;
    if (g.gltfAlphaMode == 3u) f = f | MaterialFeatureFlags::AlphaBlend;
    if (g.gltfAlphaMode == 2u) f = f | MaterialFeatureFlags::AlphaMask;
    if (g.emissive.w > 1e-4f && (g.emissive.r + g.emissive.g + g.emissive.b) > 1e-4f) f = f | MaterialFeatureFlags::Emissive;
    if (g.transmission > 0.05f) f = f | MaterialFeatureFlags::Refractive;
    return f;
}

// One-time import/creation classifier so runtime hot paths NEVER do substring scans on mesh/material names.
inline MeshRoleFlags classifyMeshRolesOnce(std::string_view name) {
    MeshRoleFlags flags = MeshRoleFlags::None;
    if (name.empty()) return flags;

    std::string low;
    low.reserve(name.size());
    for (char c : name) low.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    auto has = [&](const char* s) { return low.find(s) != std::string::npos; };

    if (low.starts_with("destr_") || low.starts_with("fb_")) {
        flags |= MeshRoleFlags::DestructionPool;
        if (low.starts_with("fb_int_")) flags |= MeshRoleFlags::Architectural;
    }
    if (low.starts_with("g |") || has("running surface") || has("sidewalk") || has("broom") ||
        has("rolled") || has("paving") || has("asphalt") || has("curb") || has("kerb") ||
        has("floor") || has("slab") || has("driveway") || has("porch threshold") || has("cast walk")) {
        flags |= MeshRoleFlags::GroundHardscape;
    }
    const bool isPalmTrunk = has("cortex") || has("trunk") || has("palm collar") || has("palm fibre");
    if (!isPalmTrunk &&
        (has("sod") || has("tiller") || has("grass") || has("flora") || has("leaf") || has("leaves") ||
         has("frond") || has("palm") || has("agave") || has("lavender") || has("poppy") || has("mustard") ||
         has("iceplant") || has("cattail") || has("reed") || has("sage") || has("kelp") || has("weed") ||
         has("hedge") || has("bush") || has("canopy") || has("needle") || has("branch") || has("shrub") ||
         has("yardpatch"))) {
        flags |= MeshRoleFlags::Foliage | MeshRoleFlags::ExcludeJolt;
    }
    if (isPalmTrunk || has("garage") || has("pole") || has("fence") || has("lattice") || has("trunk") ||
        has("bench") || has("bin") || has("sign") || has("hydrant") || has("mailbox") ||
        has("lamp") || has("bicycle") || has("surfboard") || has("isla_surf")) {
        flags |= MeshRoleFlags::NonWallProp;
    }
    if (has("ynez") || has("pacific") || has("ocean") || has("sky") || has("horizon")) {
        flags |= MeshRoleFlags::Backdrop | MeshRoleFlags::ExcludeJolt;
    }
    if (has("wall") || has("float coat") || has("stucco") || has("drywall") || has("roof") ||
        has("dp_") || has("facade") || has("exterior") || has("parapet") || has("ceiling") || has("stair")) {
        flags |= MeshRoleFlags::Architectural;
    }
    if (has("raindrop") || has("splash") || has("ember") || has("muzzle") || has("tracer") || has("shell")) {
        flags |= MeshRoleFlags::ExcludeJolt;
    }
    return flags;
}

} // namespace aether
