#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace aether {

class Scene;

enum class WallArchetype : u8 {
    WoodFrameExterior2x6 = 0, // 22mm stucco + wire lath + 12mm OSB + 140mm 2x6 stud cavity (16" OC) + R-19 batt + 13mm drywall
    WoodFrameInterior2x4 = 1, // 13mm drywall + 89mm 2x4 stud cavity (16" OC) + 13mm drywall
    ReinforcedConcreteWall = 2, // 40mm concrete cover + #5 longitudinal rebar + #3 stirrups + concrete core
    ConcreteFootingSlab    = 3, // RC slab/footing with dual-direction #5 rebar grid
    FloorJoistDeck         = 4, // 2x10 floor joists 16" OC + 3/4" subfloor + drywall ceiling
};

enum class InternalKind : u8 {
    Stud2x4 = 0,
    Stud2x6,
    SillPlate,
    TopPlate,
    KingStud,
    JackStud,
    HeaderBeam,
    CrippleStud,
    FloorJoist,
    OSBSheathing,
    WireLath,
    FiberglassBatt,
    RebarLongitudinal,
    RebarStirrup,
    CopperPipe,
    PVCPipe,
    EMTConduit,
};

struct WallOpening {
    f32 uMin = 0.0f;
    f32 uMax = 0.0f;
    f32 vMin = 0.0f;
    f32 vMax = 0.0f;
    bool isDoor = false;
};

struct InternalMemberSpec {
    glm::vec3 a{0.0f};       // World-space start point
    glm::vec3 b{0.0f};       // World-space end point
    glm::vec3 normal{0.0f, 0.0f, 1.0f}; // Wall outward normal for orientation
    f32 widthM  = 0.038f;
    f32 depthM  = 0.089f;
    InternalKind kind = InternalKind::Stud2x4;
    f32 hp      = 100.0f;
    f32 maxHp   = 100.0f;
    bool broken = false;
    bool revealed = false;
    bool isPressurizedWater  = false;
    bool isEnergizedElectric = false;
    Entity poolEntity = INVALID_ENTITY;
};

struct StructuralBay {
    u32 buildingIdx = 0u;
    u32 bayId = 0u;
    WallArchetype archetype = WallArchetype::WoodFrameExterior2x6;
    // Local orthonormal frame: P(u, v, w) = origin + uAxis*u + vAxis*v + outNormal*w
    // w = 0 is the outer surface plane; w in [-totalThick, 0] moves inward into cavity & interior finish.
    glm::vec3 origin{0.0f};
    glm::vec3 uAxis{1.0f, 0.0f, 0.0f};
    glm::vec3 vAxis{0.0f, 1.0f, 0.0f};
    glm::vec3 outNormal{0.0f, 0.0f, 1.0f};
    f32 widthM  = 2.4f;
    f32 heightM = 2.8f;
    f32 outerSkinThickM = 0.022f; // Stucco or concrete cover
    f32 cavityDepthM    = 0.140f; // Stud depth or RC core thickness
    f32 innerSkinThickM = 0.013f; // Interior 1/2" gypsum drywall
    bool hasWetPlumbing = false;  // Kitchen / bath wet wall (copper + PVC risers)
    bool hasConduit     = true;   // Horizontal EMT / Romex outlet & switch runs

    glm::vec3 boundsMin{0.0f};
    glm::vec3 boundsMax{0.0f};
    std::vector<WallOpening> openings;

    // Lazily populated ONLY when breached -> 0 B VRAM & minimal CPU RAM until hit!
    bool internalsGenerated = false;
    bool promoted = false;
    std::vector<InternalMemberSpec> members;

    f32 totalThicknessM() const { return outerSkinThickM + cavityDepthM + innerSkinThickM; }
    glm::vec3 toWorld(f32 u, f32 v, f32 w) const { return origin + uAxis * u + vAxis * v + outNormal * w; }
    glm::vec3 toLocal(glm::vec3 worldPos) const {
        const glm::vec3 d = worldPos - origin;
        return {glm::dot(d, uAxis), glm::dot(d, vAxis), glm::dot(d, outNormal)};
    }
    bool containsWorld(glm::vec3 worldPos, f32 padM = 0.25f) const;
};

struct BuildingStructuralBlueprint {
    std::string name;
    glm::vec3 boundsMin{0.0f};
    glm::vec3 boundsMax{0.0f};
    std::vector<StructuralBay> bays;
};

// Pure-CPU blueprint registry (~2.5 MB RAM across all Isla Vista buildings; 0 B VRAM until breached!).
class BlueprintRegistry {
public:
    void clear() { m_buildings.clear(); m_nextBayId = 1u; }
    void buildForScene(const Scene& scene);

    u32 addBuilding(const std::string& name);
    void addWallBays(BuildingStructuralBlueprint& bld, u32 bldIdx,
                     glm::vec3 startBase, glm::vec3 endBase, f32 heightM, glm::vec3 outNormal,
                     WallArchetype arch, f32 outerSkin, f32 cavityDepth, f32 innerSkin,
                     const std::vector<WallOpening>& wallOpenings, bool wetWall = false);
    void addSlabBay(BuildingStructuralBlueprint& bld, u32 bldIdx,
                    glm::vec3 lo, glm::vec3 hi, WallArchetype arch);

    // Locate existing bay covering a world hit point & surface normal (returns nullptr if none).
    StructuralBay* findBay(glm::vec3 worldPos, glm::vec3 hitNormal, f32 searchPadM = 0.35f);

    // Lazily populate authentic 4-layer framing/rebar/insulation/MEP members inside a bay (<0.05 ms).
    static void populateBayInternals(StructuralBay& bay);

    // Fallback on-demand bay synthesizer for arbitrary non-Isla-Vista walls/slabs (e.g. Cornell/Sponza).
    StructuralBay* synthesizeFallbackBay(glm::vec3 hitPos, glm::vec3 hitNormal, glm::vec3 meshMinW, glm::vec3 meshMaxW, WallArchetype arch);

    const std::vector<BuildingStructuralBlueprint>& buildings() const { return m_buildings; }
    std::vector<BuildingStructuralBlueprint>& buildings() { return m_buildings; }
    std::size_t totalBayCount() const;

private:
    std::vector<BuildingStructuralBlueprint> m_buildings;
    u32 m_nextBayId = 1u;
};

} // namespace aether
