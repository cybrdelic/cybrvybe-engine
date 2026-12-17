#pragma once

#include "gameplay/mesh_break.hpp"
#include "gameplay/structural.hpp"
#include "physics/physics.hpp"
#include <glm/glm.hpp>
#include <memory>
#include <vector>

namespace aether::bay_carver {

struct CarveParams {
    glm::vec3 point{0.0f};
    glm::vec3 normal{0.0f, 0.0f, 1.0f}; // Outward hit normal of the struck skin
    f32 radiusM         = 0.14f;        // Hole radius on skin plane
    f32 skinThicknessM  = 0.024f;       // True thickness of THIS skin layer (e.g. 22mm stucco, 13mm drywall, 40mm concrete cover)
    f32 maxPenDepthM    = 0.16f;        // Max inward depth along -normal to carve
    structure::Substance substance = structure::Substance::plaster;
    bool punchThrough      = true;         // True: open real physical portal into cavity/room (fixes structural.hpp backDepth blind-cap bug!)
    bool addCavityBacking  = false;        // True: add dark recessed cavity backing behind hollow single-sided exterior shells (no blue sky void!)
    glm::vec3 wallColor{0.84f, 0.81f, 0.76f}; // Real linear albedo of struck wall skin (for authentic torn paint/stucco lip collar!)
    u32 seed               = 0x7A31C9u;
};

struct CarveResult {
    mesh_break::Soup remainderSkin;     // Remaining wall skin (retains original exterior/interior material!)
    mesh_break::Soup fractureRim;       // Separate cross-section rim band (assigned true core material: GypsumCore / ConcreteAggregate / DouglasFir!)
    mesh_break::Soup removedChips;      // Removed skin triangles (for mass/count/debris burst estimation)
    std::vector<mesh_break::Soup> unsupported; // Small detached islands (bounded cleanly)
    glm::vec3 holeMin{0.0f};
    glm::vec3 holeMax{0.0f};
    bool changed = false;
    bool punchedPortal = false;
};

// Carves a jagged, material-aware 2.5D polygon opening through a localized wall/slab skin layer.
// Safe to execute on async worker threads (pure geometry math, zero Scene/Registry access).
CarveResult carveWallLayer(const mesh_break::Soup& srcWorldSoup, const CarveParams& params);

// Clips previously generated fractureRim geometry against a new overlapping cut prism (eliminates floating rim loops in widened holes!).
mesh_break::Soup clipSoupOutsidePrism(const mesh_break::Soup& srcWorldSoup, const CarveParams& params);

// Builds a CPU triangle BVH off-thread for a newly carved dynamic MeshData page (0.00 ms main-thread stall!).
std::shared_ptr<StaticMeshBVH> buildMeshBVHOffThread(const MeshData& mesh);

} // namespace aether::bay_carver
