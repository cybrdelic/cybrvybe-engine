#pragma once

#include "core/types.hpp"
#include "core/surface_types.hpp"
#include <string>

namespace aether {

struct MaterialEntry {
    std::string name;
    MaterialGPU gpu{};
    SurfaceClass surfaceClass = SurfaceClass::Unknown;
    MaterialFeatureFlags features = MaterialFeatureFlags::None;
};

namespace materials {

inline MaterialEntry makeMatte(const std::string& name, glm::vec3 color, f32 roughness = 0.85f,
                               ProceduralMaterialType proc = ProceduralMaterialType::None, f32 scale = 1.0f) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(color, 1.0f);
    m.gpu.roughness = roughness;
    m.gpu.metallic = 0.0f;
    m.gpu.ior = 1.5f;
    m.gpu.proceduralType = static_cast<u32>(proc);
    m.gpu.proceduralScale = scale;
    return m;
}

inline MaterialEntry makeMetal(const std::string& name, glm::vec3 color, f32 roughness = 0.16f,
                               ProceduralMaterialType proc = ProceduralMaterialType::None, f32 scale = 1.0f,
                               f32 aniso = 0.0f) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(color, 1.0f);
    m.gpu.roughness = roughness;
    m.gpu.metallic = 1.0f;
    m.gpu.ior = 1.5f;
    m.gpu.anisotropy = aniso;
    m.gpu.proceduralType = static_cast<u32>(proc);
    m.gpu.proceduralScale = scale;
    return m;
}

inline MaterialEntry makeGlass(const std::string& name, glm::vec3 tint, f32 roughness = 0.015f,
                               f32 ior = 1.52f, glm::vec3 absorption = glm::vec3(0.0f), f32 dispersion = 0.035f) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(tint, 1.0f);
    m.gpu.roughness = roughness;
    m.gpu.metallic = 0.0f;
    m.gpu.ior = ior;
    m.gpu.transmission = 1.0f;
    m.gpu.absorptionSigma = glm::vec4(absorption, dispersion);
    return m;
}

inline MaterialEntry makeClearcoat(const std::string& name, glm::vec3 color, f32 baseRoughness = 0.35f,
                                   f32 coat = 1.0f, f32 coatRoughness = 0.03f) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(color, 1.0f);
    m.gpu.roughness = baseRoughness;
    m.gpu.metallic = 0.0f;
    m.gpu.clearcoat = coat;
    m.gpu.clearcoatRoughness = coatRoughness;
    return m;
}

inline MaterialEntry makeSubsurface(const std::string& name, glm::vec3 baseColor, glm::vec3 sssTint,
                                    f32 sssAmount = 0.75f, f32 roughness = 0.35f) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(baseColor, 1.0f);
    m.gpu.subsurfaceColor = glm::vec4(sssTint, sssAmount);
    m.gpu.roughness = roughness;
    m.gpu.ior = 1.42f;
    return m;
}

inline MaterialEntry makeVelvet(const std::string& name, glm::vec3 color, f32 sheen = 0.85f, f32 roughness = 0.72f) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(color, 1.0f);
    m.gpu.sheen = sheen;
    m.gpu.roughness = roughness;
    m.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::VelvetCloth);
    m.gpu.proceduralScale = 14.0f;
    return m;
}

inline MaterialEntry makeEmissive(const std::string& name, glm::vec3 color, f32 strength) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(color, 1.0f);
    m.gpu.emissive = glm::vec4(color, strength);
    m.gpu.roughness = 0.5f;
    return m;
}

inline MaterialEntry makeWater(const std::string& name) {
    MaterialEntry m;
    m.name = name;
    m.gpu.baseColor = glm::vec4(0.90f, 0.97f, 0.98f, 1.0f);
    m.gpu.roughness = 0.014f;
    m.gpu.ior = 1.333f;
    m.gpu.transmission = 1.0f;
    m.gpu.absorptionSigma = glm::vec4(0.42f, 0.12f, 0.08f, 0.0f);
    m.gpu.proceduralType = static_cast<u32>(ProceduralMaterialType::WaterRipples);
    m.gpu.proceduralScale = 2.0f;
    m.gpu.normalStrength = 0.14f;
    return m;
}

} // namespace materials
} // namespace aether
