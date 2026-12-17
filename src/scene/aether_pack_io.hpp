#pragma once

#include "scene/gltf_loader.hpp"
#include "scene/scene.hpp"

#include <glm/glm.hpp>
#include <string>
#include <vector>

namespace aether {

struct AetherPackEntity {
    Transform tf;
    glm::mat4 prevWorld;
    u32 localMeshId;
    u32 localMatId;
    u32 castShadows;
    u32 visible;
};

struct AetherPackSkeletalEntity {
    glm::mat4 localWorld{1.0f};
    u32 localMeshId = 0;
    u32 localMatId = 0;
    u8 kind = 0; // 0=static, 1=SkinnedMesh, 2=AnimatedNode
    u8 castShadows = 1;
    u8 visible = 1;
    u32 animNodeIndex = 0;
    Entity entity = INVALID_ENTITY;
};

void downsampleBox2x(std::vector<u8>& pixels, u32& w, u32& h, bool srgb);
void cookTextureToBC(TextureData& td);
u64 compactMeshVertices(MeshData& mesh);
void decomposeWorldMatrixToTransform(const glm::mat4& world, Transform& tf);

bool tryLoadCookedPack(const std::string& gltfPath, Scene& scene, glm::vec3 offset,
                       f32 uniformScale, const GltfImportOptions& importOptions);

void saveCookedPack(const std::string& gltfPath, const Scene& scene,
                    u32 texBase, u32 matBase, u32 meshBase,
                    const std::vector<AetherPackEntity>& entities,
                    glm::vec3 offset, f32 uniformScale, bool authored,
                    glm::vec3 sceneMin, glm::vec3 sceneMax);

void saveCookedSkeletalPack(const std::string& gltfPath, const Scene& scene,
                            u32 texBase, u32 matBase, u32 meshBase,
                            u32 unifiedSkelId,
                            const std::vector<AetherPackSkeletalEntity>& entities,
                            bool authored, glm::vec3 sceneMin, glm::vec3 sceneMax);

} // namespace aether
