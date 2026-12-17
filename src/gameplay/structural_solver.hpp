#pragma once

#include "core/types.hpp"
#include "gameplay/building_blueprint.hpp"
#include <glm/glm.hpp>
#include <array>
#include <vector>

namespace aether {

enum class StructuralMaterialModel : u8 {
    DouglasFirTimber    = 0, // Hankinson / Norris anisotropic timber interaction
    ReinforcedConcrete  = 1, // Mohr-Coulomb concrete tension cutoff + Von Mises elasto-plastic #5 rebar
    ShearDiaphragmOSB   = 2, // In-plane OSB / stucco shear wall / floor diaphragm brace
};

enum class StructuralElemRole : u8 {
    WallColumn     = 0, // Vertical bearing stud-pack or RC column strip
    WallHeaderBeam = 1, // Horizontal top-plate / double-header beam
    FloorJoist     = 2, // Floor deck 2x10 joist or RC slab strip
    RoofRafter     = 3, // Synthesized hip/gable roof rafter truss member
    ShearBrace     = 4, // Diagonal in-plane shear diaphragm equivalent strut
};

struct StructuralNode {
    glm::vec3 pos{0.0f};
    bool fixed = false;       // Grounded to foundation slab/footing
    bool detached = false;    // Union-Find kinematic mechanism (no load path to foundation!)
    u8 story = 0u;
    glm::vec3 gravityForceN{0.0f}; // Tributary dead + live nodal load (N, -Y)
    glm::vec3 dispM{0.0f};    // Solved global nodal translation (m)
    glm::vec3 rotRad{0.0f};   // Solved global nodal rotation (rad)
};

struct MaterialEvalResult {
    f32 utilization = 0.0f;       // >= 1.0 means ultimate structural failure
    bool concreteSpalled = false; // RC concrete tensile cover exceeded f'_t (3.0 MPa)
    bool rebarYielding = false;   // RC #5 steel rebar exceeded Von Mises f_y (420 MPa)
    f32 plasticHingeRad = 0.0f;   // Accumulated rebar plastic hinge rotation (fails at >= 45 deg = 0.785 rad)
    bool grainSplit = false;      // Timber perpendicular-to-grain / longitudinal shear split
};

struct StructuralElement {
    u32 nodeA = 0u;
    u32 nodeB = 0u;
    u32 bayIdx = UINT32_MAX;  // Owning StructuralBay index in BuildingStructuralBlueprint (UINT32_MAX for roof rafters)
    u32 bayId = 0u;
    StructuralElemRole role = StructuralElemRole::WallColumn;
    StructuralMaterialModel matModel = StructuralMaterialModel::DouglasFirTimber;

    // Cross-section & elastic properties (SI: m, m^2, m^4, Pa)
    f32 areaM2 = 0.016f;
    f32 iyM4 = 2.6e-5f;
    f32 izM4 = 9.6e-5f;
    f32 jM4 = 3.2e-5f;
    f32 shearAreaY = 0.013f;
    f32 shearAreaZ = 0.013f;
    f32 sectionDepthM = 0.140f;
    f32 sectionWidthM = 0.089f;
    f32 youngsPa = 11.0e9f;
    f32 shearModPa = 0.69e9f;
    f32 rebarRatio = 0.0f;        // Steel reinforcement ratio rho_s for RC elements (e.g. 0.012)

    // Progressive damage & solved state
    f32 damage01 = 0.0f;          // 0 = intact, 1 = completely severed (from ballistic/vehicle bay damage)
    f32 utilization = 0.0f;       // Solved demand/capacity ratio
    f32 axialForceN = 0.0f;       // +tension, -compression
    f32 maxShearN = 0.0f;
    f32 maxMomentNm = 0.0f;
    f32 plasticHingeRad = 0.0f;
    bool concreteSpalled = false;
    bool rebarYielding = false;
    bool failed = false;
    bool warnedGroan = false;
};

struct StructuralSolveResult {
    u32 buildingIdx = 0u;
    u32 dofCount = 0u;
    u32 pcgIterations = 0u;
    f32 solveMs = 0.0f;
    f32 maxUtilization = 0.0f;
    f32 maxSagM = 0.0f;
    bool converged = false;

    std::vector<f32> elementUtilization;
    std::vector<glm::vec3> nodeDisplacements;
    std::vector<bool> nodeDetached;
    std::vector<u32> newlyGroaningElements;   // Crossed 0.80..0.999 utilization -> emit timber groan + dust
    std::vector<u32> newlyFailedElements;     // Crossed >= 1.0 utilization or mechanism -> snap/collapse
    std::vector<u32> newlySpalledRcElements;  // RC cover spalled -> shed concrete chunks & bend #5 rebar
    std::vector<u32> detachedBayIndices;      // Entire bays with zero grounded load path -> zero floating walls!
};

// Event-driven CSR Sparse 3D Timoshenko Frame + Shear Diaphragm Direct Stiffness Method (DSM) Solver.
// Untouched buildings allocate ZERO solver state; damaged buildings solve off-thread in ~0.25-0.55 ms!
class BuildingStructuralSolver {
public:
    void buildFromBlueprint(u32 buildingIdx, const BuildingStructuralBlueprint& blueprint);
    void clear();

    bool isBuilt() const { return !m_nodes.empty() && !m_elements.empty(); }
    u32 buildingIdx() const { return m_buildingIdx; }
    const std::vector<StructuralNode>& nodes() const { return m_nodes; }
    const std::vector<StructuralElement>& elements() const { return m_elements; }

    // Degrade structural stiffness & cross-section capacity for a damaged/breached bay (0..1).
    // Returns true if structural stiffness meaningfully changed (requiring an async DSM re-solve).
    bool applyBayDamage(u32 bayIdx, f32 addDamage01, bool severVerticalSupport = false);

    // Sever or damage elements near a world impact point (e.g. vehicle ramming corner load-bearing walls).
    // Returns number of affected structural elements.
    u32 applyWorldImpactDamage(glm::vec3 worldPos, f32 radiusM, f32 damageAmount01, bool severCore = false);

    // Mark a specific element failed (e.g. after staggered sequential snap).
    void markElementFailed(u32 elemIdx);

    // Pure-CPU deterministic CSR Sparse 3D Timoshenko DSM solve (safe to run on a background thread on a snapshot!).
    StructuralSolveResult solve() const;

    // Commit an async solve result back into the live solver state (mutates failure/spall/groan flags & sag).
    void commitResult(const StructuralSolveResult& res);

    // Standalone engineering material failure envelope evaluators (exposed for deterministic unit verification).
    static MaterialEvalResult evaluateDouglasFirTimber(f32 axialN, f32 shearY, f32 shearZ,
                                                       f32 momentY, f32 momentZ,
                                                       f32 areaM2, f32 widthM, f32 depthM, f32 lengthM,
                                                       f32 iyM4, f32 izM4, f32 capacityScale = 1.0f,
                                                       bool nailedPlatformColumn = false);

    static MaterialEvalResult evaluateReinforcedConcrete(f32 axialN, f32 shearY, f32 shearZ,
                                                         f32 momentY, f32 momentZ,
                                                         f32 areaM2, f32 widthM, f32 depthM,
                                                         f32 rebarRatio, f32 prevHingeRad,
                                                         f32 capacityScale = 1.0f);

private:
    u32 m_buildingIdx = 0u;
    f32 m_baseY = 0.0f;
    std::vector<StructuralNode> m_nodes;
    std::vector<StructuralElement> m_elements;
    std::vector<std::vector<u32>> m_bayToElements;
    u32 m_totalBayCount = 0u;

    u32 findOrAddNode(glm::vec3 pos, u8 story, bool fixed);
    u32 addElement(u32 nodeA, u32 nodeB, u32 bayIdx, u32 bayId, StructuralElemRole role,
                   StructuralMaterialModel matModel, f32 areaM2, f32 widthM, f32 depthM,
                   f32 youngsPa, f32 shearModPa, f32 rebarRatio = 0.0f);
};

} // namespace aether
