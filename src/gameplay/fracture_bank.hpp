#pragma once

#include "core/types.hpp"
#include "scene/mesh.hpp"
#include <array>
#include <cstdint>

namespace aether {

class Scene;

// Collision-free primary-ray coastal_surface.glsl detailTag IDs (40..43 are coastal terrain/sand/meadow/mountains).
enum class DestructionDetailTag : u32 {
    None              = 0u,
    GypsumCore        = 44u,
    ConcreteAggregate = 45u,
    DouglasFirLumber  = 46u,
    SteelRebar        = 47u,
    FiberglassBatt    = 48u,
    OSBSheathing      = 49u,
};

// Strictly opaque PBR material handles (procedural=0, sss=0, blend=0, staticAlpha=0 -> preserves fastDryRR & MarineLUTs!).
struct DestructionMaterials {
    u32 gypsumCore        = 0u;
    u32 concreteAggregate = 0u;
    u32 douglasFir        = 0u;
    u32 steelRebar        = 0u;
    u32 fiberglassBatt    = 0u;
    u32 osbSheathing      = 0u;
    u32 wireLath          = 0u;
    u32 pvcPipe           = 0u;
    u32 copperPipe        = 0u;
    u32 emtConduit        = 0u;
    u32 drywallPaper      = 0u;
    u32 stuccoOuter       = 0u;
    u32 shatteredGlass    = 0u;
    bool initialized      = false;
};

// Startup-baked compacted static BLAS bank (32B PackedVertexGPU, dynamic=false -> 0 BLAS refits/frame!).
struct FractureBank {
    static constexpr u32 kConcreteVariants = 6u;
    static constexpr u32 kDrywallVariants  = 6u;
    static constexpr u32 kStuccoVariants   = 6u;
    static constexpr u32 kWoodVariants     = 6u;
    static constexpr u32 kGlassVariants    = 8u;
    static constexpr u32 kRubbleVariants   = 2u;

    DestructionMaterials mats{};

    // Structural framing & MEP static BLAS mesh IDs (unit-length along +Y for vertical/rod members, scaled per instance)
    u32 stud2x4Intact   = UINT32_MAX;
    u32 stud2x4SnapBot  = UINT32_MAX;
    u32 stud2x4SnapTop  = UINT32_MAX;
    u32 stud2x6Intact   = UINT32_MAX;
    u32 stud2x6SnapBot  = UINT32_MAX;
    u32 plateOrHeader   = UINT32_MAX;
    u32 floorJoist2x10  = UINT32_MAX;
    u32 osbPanelUnit    = UINT32_MAX;
    u32 battInsulation  = UINT32_MAX;
    u32 wireLathStrip   = UINT32_MAX;
    u32 rebarRodUnit    = UINT32_MAX;
    u32 rebarStirrup    = UINT32_MAX;
    u32 copperPipeSeg   = UINT32_MAX;
    u32 pvcPipeSeg      = UINT32_MAX;
    u32 emtConduitSeg   = UINT32_MAX;
    u32 collapseSlabUnit = UINT32_MAX; // 1x1x1m compacted static BLAS proxy for Jolt 6-DOF collapsing walls/decks/roofs

    // Pre-baked anisotropic fracture shard banks (replaces runtime mesh_break::split()!)
    std::array<u32, kConcreteVariants> concreteShards{};
    std::array<u32, kDrywallVariants>  drywallShards{};
    std::array<u32, kStuccoVariants>   stuccoShards{};
    std::array<u32, kWoodVariants>     woodSplinters{};
    std::array<u32, kGlassVariants>    glassShards{};
    std::array<u32, kRubbleVariants>   rubbleMounds{};

    bool ready = false;

    void build(Scene& scene);
    u32 pickShardMesh(u8 matKind, u32 variantHash, u32& outMaterialId) const;
};

} // namespace aether
