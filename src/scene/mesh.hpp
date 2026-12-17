#pragma once

#include "core/types.hpp"
#include "core/surface_types.hpp"
#include <string>
#include <vector>

namespace aether {

// CPU authors the compact inputs. Only a renderer with a live compute pipeline
// enables this path. Fixed inputs remain immutable for each revision.
struct DeformData {
    std::vector<u8> fixed, frame;
    u32 kind=0, revision=0;  // 1 palm, 2 hair, 3 skin
    bool ready=false, pending=false, validate=false;
    mutable bool boundsDirty=false;
};

struct MeshData {
    std::string name;
    std::vector<VertexGPU> vertices;
    std::vector<glm::vec3> positions; // Compact 12B/vert CPU positions retained after static GPU upload
    std::vector<u32> indices;
    mutable glm::vec3 aabbMin{0.0f};
    mutable glm::vec3 aabbMax{0.0f};
    bool dynamic = false;
    bool gpuDirty = true;
    bool resetPrevVb = false;
    // Fixed-capacity debris only. The remaining vertices must be VertexGPU{}.
    u32 livePrefix = ~0u;
    bool alphaTested = false;
    DeformData deform;
    // Live cut pages have fixed GPU capacity and a shorter CPU collision range.
    u32 cutTriangles=0;
    u64 cutRevision=0;
    // Cached once at import/addMesh time so hot runtime paths never string-scan mesh names.
    MeshRoleFlags roleFlags = MeshRoleFlags::None;
    SurfaceClass surfaceClass = SurfaceClass::Unknown;

    std::size_t positionCount() const { return !vertices.empty() ? vertices.size() : positions.size(); }
    const glm::vec3& positionAt(std::size_t i) const { return !vertices.empty() ? vertices[i].position : positions[i]; }
    std::size_t compactCpuVertices() {
        if (dynamic || vertices.empty()) return 0;
        const std::size_t oldBytes = vertices.size() * sizeof(VertexGPU);
        positions.resize(vertices.size());
        for (std::size_t i = 0; i < vertices.size(); ++i) {
            positions[i] = vertices[i].position;
        }
        std::vector<VertexGPU>().swap(vertices);
        const std::size_t newBytes = positions.size() * sizeof(glm::vec3);
        return (oldBytes > newBytes) ? (oldBytes - newBytes) : 0;
    }
};

void computeBounds(MeshData& mesh);
void recomputeNormalsAndTangents(MeshData& mesh);
void computeTangents(MeshData& mesh);

namespace procedural {

MeshData createUVSphere(f32 radius, u32 segsU = 48, u32 segsV = 32);
MeshData createWaterDroplet(f32 radius, u32 segsU = 36, u32 segsV = 24);
MeshData createStormRaindrop(f32 radius = 0.35f, u32 segsU = 14, u32 segsV = 10);
MeshData createSplashCrown(f32 radius, f32 height, u32 lobes = 9, u32 segsU = 54, u32 segsV = 14);
MeshData createSplashCrownStage(f32 radius, f32 height, u32 lobes, u32 stageIdx, u32 segsU = 132, u32 segsV = 14);
MeshData createSplashCrownMorph(f32 radius, f32 height, u32 lobes, f32 phase, u32 segsU = 132, u32 segsV = 14);
MeshData createWorthingtonJetColumn(f32 radius = 0.35f, f32 height = 0.35f, u32 segsU = 28, u32 segsV = 16);
MeshData createEmberShard(f32 radius = 0.35f);
MeshData createBeveledBox(glm::vec3 halfExtents, f32 bevelRadius = 0.04f, u32 bevelSegs = 4);
MeshData createBox(glm::vec3 halfExtents);
MeshData createFlutedColumn(f32 radius, f32 height, u32 flutes = 20, u32 radialSegs = 96, u32 heightSegs = 8);
MeshData createTorusKnot(u32 p = 2, u32 q = 3, f32 majorR = 0.55f, f32 minorR = 0.20f, f32 tubeR = 0.11f, u32 segsU = 192, u32 segsV = 32);
MeshData createLatheChalice(u32 segsU = 64);
MeshData createSubdividedPlane(f32 width, f32 depth, u32 segsX = 16, u32 segsZ = 16, bool dynamic = false);
MeshData createArchway(f32 spanWidth, f32 totalHeight, f32 depth, f32 pillarWidth, u32 archSegs = 32);
MeshData createShaderBall(f32 radius = 0.55f);
MeshData createSculptureStand(f32 baseRadius = 0.42f, f32 height = 0.24f);
MeshData createCurtainRod(f32 width = 2.65f, f32 radius = 0.032f);
MeshData createCurvedBackdrop(f32 width = 28.0f, f32 depth = 22.0f, f32 backHeight = 9.0f, f32 curveRadius = 4.5f);

// Spectrocity procedural flat-faceted gemstone cuts (exact outward facet normals for spectral dispersion & TIR fire)
MeshData createBrilliantCutGem(f32 radius = 0.14f);
MeshData createEmeraldCutGem(f32 radius = 0.14f);
MeshData createCushionCutGem(f32 radius = 0.14f);
MeshData createPearCutGem(f32 radius = 0.14f);
MeshData createPrincessCutGem(f32 radius = 0.14f);

} // namespace procedural
} // namespace aether
