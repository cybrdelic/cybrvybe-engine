#pragma once

#include "scene/scene.hpp"
#include <string>

namespace aether {

struct GltfImportOptions {
    // Default preserves existing showcase authoring; conformance fixtures opt out.
    bool authoredMaterialsOnly = false;
    bool autoPlayAnimations = true;
    f32 yawRad = 0.0f;
    std::string initialClipName{};
    bool bypassCooked = false;
};

bool loadGltfScene(const std::string& path, Scene& scene, glm::vec3 offset = glm::vec3(0.0f),
                   f32 uniformScale = 1.0f, GltfImportOptions options = {});

void resetLoadProgress();
void setLoadProgressStatus(const std::string& label, f32 fraction);
void getLoadProgress(std::string& outLabel, f32& outFraction, u32& outTexDone, u32& outTexTotal);

} // namespace aether
