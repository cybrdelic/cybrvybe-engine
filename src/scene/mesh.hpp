#pragma once

#include "core/types.hpp"
#include <string>
#include <vector>

namespace aether {

struct MeshData {
    std::string name;
    std::vector<VertexGPU> vertices;
    std::vector<u32> indices;
    glm::vec3 aabbMin{0.0f};
    glm::vec3 aabbMax{0.0f};
    bool dynamic = false;
    bool gpuDirty = true;
    bool resetPrevVb = false;
    bool alphaTested = false;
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
