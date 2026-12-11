#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include "scene/material.hpp"
#include "scene/mesh.hpp"
#include "scene/skeleton.hpp"

#include <string>
#include <vector>

namespace aether {

enum class ShowcaseSceneId : u32 {
    Courtyard = 0,
    Cornell = 1,
    Calibration = 2,
    Sponza = 3,              // Intel 2022 Sponza + Colorful Curtains + Ivy
    SponzaBase = 4,          // Intel 2022 Sponza Base Scene
    SponzaIvy = 5,           // Intel 2022 Sponza + Ivy Growth (West Corner)
    JungleRuins = 6,         // Intel Jungle Ruins (Pyramid + Instanced Foliage)
    SpectrocityGems = 7,     // Spectrocity Procedural Faceted Gemstones Studio
    FirearmsStudio = 8,      // Modeled CYBR-Geo Firearms & Optics Dark Studio
    AutomotiveShowroom = 9,  // 5-Car Modeled Automotive Studio Showroom
    MotionSandbox = 10       // Unity/UE-Style Prototype Parkour & Motion Sandbox Arena
};

struct CameraPreset {
    std::string name;
    glm::vec3 position{0.0f};
    glm::vec3 target{0.0f};
    f32 focalMm = 36.0f;
    f32 fStop = 4.0f;
};

enum class TextureFormat : u8 {
    RGBA8 = 0,
    BC1   = 1, // 8 bytes per 4x4 block (opaque RGB, 8x VRAM reduction)
    BC3   = 2  // 16 bytes per 4x4 block (RGBA / linear maps, 4x VRAM reduction)
};

struct TextureData {
    std::string name;
    u32 width = 1;
    u32 height = 1;
    u32 mipLevels = 1;
    bool srgb = true;
    TextureFormat format = TextureFormat::RGBA8;
    std::vector<u8> pixels;
};

struct SceneEnvironment {
    glm::vec3 sunDir{0.52f, 0.42f, 0.74f};
    f32 sunIntensity = 85000.0f; // lux-scale solar intensity
    glm::vec3 sunColor{1.0f, 0.93f, 0.83f};
    f32 skyTurbidity = 2.3f;
    f32 skyExposure = 0.65f;
    f32 fogDensity = 0.008f;
    f32 fogHeightFalloff = 0.055f;
    f32 godRayStrength = 0.65f;
    f32 hgG = 0.72f;
    f32 exposureEV100 = 12.0f;
    glm::vec3 defaultCamPos{0.0f, 2.45f, 9.0f};
    glm::vec3 defaultOrbitTarget{0.0f, 1.35f, -0.3f};
    f32 defaultYawDeg = -90.0f;
    f32 defaultPitchDeg = -7.5f;
    f32 defaultFocalMm = 36.0f;
    f32 defaultFStop = 5.6f;
    f32 defaultShutterInv = 125.0f;
    f32 defaultISO = 100.0f;
    f32 defaultExpComp = 0.0f;
    f32 defaultFocusDist = 9.3f;
    f32 defaultRenderScale = 1.0f;
    std::string envMapPath{};
    f32 envMapIntensity = 1.0f;
    f32 envMapRotationDeg = 0.0f;
    bool envMapPreserveRadiance = false;
    bool envMapAutoPeakDir = false;
    std::vector<CameraPreset> cameraPresets;
};

class Scene {
public:
    void clear();
    void loadShowcase(ShowcaseSceneId id);

    u32 addMesh(MeshData mesh);
    u32 addMaterial(MaterialEntry mat);
    i32 addTexture(TextureData tex);
    u32 addSkeleton(SkeletonData skeleton);

    void rebuildEmissiveLights();
    bool stepAnimations(f32 dt);
    void setCharacterRootTransform(u32 skeletonId, const glm::mat4& rootTransform, bool updatePrevTransform = true);
    void setCharacterVisible(u32 skeletonId, bool visible);
    void markCharacterSkeletonDirty(u32 skeletonId);
    u32 findAnimationClip(u32 skeletonId, const std::string& nameSubstr) const;
    void setCharacterAnimationState(u32 skeletonId, u32 clipIdx, f32 playbackSpeed = 1.0f, f32 blendSec = 0.18f, bool loop = true);
    // Spawns playable skinned character (loads Vitruvian PBR if locally available, else procedural 15-bone Sentinel); returns skeletonId
    u32 spawnPlayableCharacter(glm::vec3 startPos, f32 yawRad = 0.0f);

    // Spawn articulated 15-bone skinned Cyber-Knight Sentinel (continuous 4-bone LBS + real-time BLAS refit)
    struct SkinnedCharacterHandle {
        Entity armorEntity = INVALID_ENTITY;
        Entity visorEntity = INVALID_ENTITY;
        u32 skeletonId = 0;
    };
    SkinnedCharacterHandle spawnSkinnedSentinel(glm::vec3 startPos, f32 yawRad = 0.0f);

    std::vector<SkeletonData>& skeletons() { return m_skeletons; }
    const std::vector<SkeletonData>& skeletons() const { return m_skeletons; }

    void ensureProjectileAssets();
    Entity spawnPhysicsSphere(glm::vec3 pos, glm::vec3 vel, f32 radius, u32 materialId, f32 mass = 2.5f);
    Entity spawnPhysicsBox(glm::vec3 pos, glm::vec3 halfExtents, u32 materialId, f32 mass = 3.0f);
    void clearDynamicProjectiles();
    std::size_t dynamicProjectileCount() const { return m_projectiles.size(); }

    // Physical 3D light fixture housings (metal shrouds, neon tubes, wrought-iron fire braziers, hanging lanterns)
    struct LightFixture {
        Entity body = INVALID_ENTITY;
        Entity lens = INVALID_ENTITY;
        glm::vec3 pivot{0.0f};
    };
    void spawnNeonTubeFixture(glm::vec3 center, glm::vec3 axisDir, f32 length, f32 radius, glm::vec3 color, f32 emissiveNits = 28000.0f);
    LightFixture spawnSpotlightFixture(glm::vec3 pos, glm::vec3 aimDir, glm::vec3 color, f32 emissiveNits = 42000.0f);
    void aimSpotlightFixture(const LightFixture& fx, glm::vec3 aimDir);
    void spawnFireBrazierFixture(glm::vec3 floorPos, glm::vec3 color, f32 emissiveNits = 32000.0f);
    LightFixture spawnLanternFixture(glm::vec3 pos, glm::vec3 color, f32 emissiveNits = 28000.0f);
    void moveLanternFixture(const LightFixture& fx, glm::vec3 newPos);
    void clearLightFixtures();

    Registry& registry() { return m_registry; }
    const Registry& registry() const { return m_registry; }

    std::vector<MeshData>& meshes() { return m_meshes; }
    const std::vector<MeshData>& meshes() const { return m_meshes; }

    std::vector<MaterialEntry>& materials() { return m_materials; }
    const std::vector<MaterialEntry>& materials() const { return m_materials; }

    const std::vector<TextureData>& textures() const { return m_textures; }
    std::vector<TextureData>& mutableTextures() { return m_textures; }
    const std::vector<EmissiveTriGPU>& emissiveTris() const { return m_emissiveTris; }
    f32 totalEmissivePower() const { return m_totalEmissivePower; }

    std::vector<DynamicLightGPU>& dynamicLights() { return m_dynamicLights; }
    const std::vector<DynamicLightGPU>& dynamicLights() const { return m_dynamicLights; }
    // Dynamic kinematic prop groups (held 3D weapons, muzzle flash, tracer bolt, live moving vehicles)
    struct DynamicPropGroup {
        struct Entry {
            Entity entity = INVALID_ENTITY;
            glm::mat4 localMatrix{1.0f};
        };
        std::vector<Entry> entries;
        glm::mat4 rootMatrix{1.0f};
        bool visible = false;
    };
    void setDynamicPropTransform(DynamicPropGroup& group, const glm::mat4& rootMatrix, bool visible, bool updatePrevTransform = true);
    DynamicPropGroup& actionRifleProp()      { return m_actionRifleProp; }
    DynamicPropGroup& actionRifleMagProp()   { return m_actionRifleMagProp; }
    DynamicPropGroup& actionPistolProp()     { return m_actionPistolProp; }
    DynamicPropGroup& muzzleFlashProp()      { return m_muzzleFlashProp; }
    DynamicPropGroup& tracerBoltProp()       { return m_tracerBoltProp; }
    DynamicPropGroup& actionCarProp()        { return m_actionCarProp; }
    DynamicPropGroup& actionCarDoorLProp()   { return m_actionCarDoorLProp; }
    DynamicPropGroup& actionCarWheelsFProp() { return m_actionCarWheelsFProp; }
    DynamicPropGroup& actionCarWheelsRProp() { return m_actionCarWheelsRProp; }
    DynamicPropGroup& actionRopeProp()       { return m_actionRopeProp; }
    DynamicPropGroup& actionZiplineProp()    { return m_actionZiplineProp; }
    void setConsoleActivated(bool activated);
    i32 muzzleLightIndex() const       { return m_muzzleLightIdx; }
    i32 carHeadlightLIndex() const     { return m_carHeadlightLIdx; }
    i32 carHeadlightRIndex() const     { return m_carHeadlightRIdx; }
    i32 carTaillightIndex() const      { return m_carTaillightIdx; }
    i32 carCabinLightIndex() const     { return m_carCabinLightIdx; }

    struct SecondaryClothParams {
        glm::vec3 hemSwayLocal{0.0f};
        f32 breathExpand = 0.0f;
        bool active = false;
    };
    SecondaryClothParams& secondaryClothParams() { return m_secondaryCloth; }
    const SecondaryClothParams& secondaryClothParams() const { return m_secondaryCloth; }

    void clearDynamicLights() { m_dynamicLights.clear(); }

    static constexpr u32 MAX_PARTICLE_EMITTERS = 16;
    std::vector<ParticleEmitterGPU>& particleEmitters() { return m_particleEmitters; }
    const std::vector<ParticleEmitterGPU>& particleEmitters() const { return m_particleEmitters; }
    void clearParticleEmitters() { m_particleEmitters.clear(); }
    void addParticleEmitter(glm::vec3 pos, f32 spawnRadius, glm::vec3 color, f32 nitsPower,
                            f32 type = 0.0f, f32 riseSpeed = 1.15f, f32 spread = 0.55f,
                            f32 sizeScale = 1.0f, f32 flameHeight = 1.0f) {
        if (m_particleEmitters.size() >= MAX_PARTICLE_EMITTERS) return;
        ParticleEmitterGPU em{};
        em.posRadius = glm::vec4(pos, spawnRadius);
        em.colorPower = glm::vec4(color, nitsPower);
        em.params = glm::vec4(type, riseSpeed, spread, sizeScale);
        em.extra = glm::vec4(flameHeight, 0.0f, 0.0f, 0.0f);
        m_particleEmitters.push_back(em);
    }
    void addPointLight(glm::vec3 pos, glm::vec3 color, f32 intensity, f32 radius = 0.12f, f32 range = 22.0f) {
        if (m_dynamicLights.size() >= MAX_DYNAMIC_LIGHTS) return;
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(-2.0f, range, 0.0f, 0.0f);
        m_dynamicLights.push_back(dl);
    }
    void addSpotLight(glm::vec3 pos, glm::vec3 dir, glm::vec3 color, f32 intensity,
                      f32 innerDeg = 14.0f, f32 outerDeg = 28.0f, f32 radius = 0.06f, f32 range = 34.0f) {
        if (m_dynamicLights.size() >= MAX_DYNAMIC_LIGHTS) return;
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(glm::normalize(dir), std::cos(glm::radians(outerDeg)));
        dl.spotParams = glm::vec4(std::cos(glm::radians(innerDeg)), range, 1.0f, 0.0f);
        m_dynamicLights.push_back(dl);
    }

    SceneEnvironment& environment() { return m_env; }
    const SceneEnvironment& environment() const { return m_env; }

    ShowcaseSceneId activeShowcase() const { return m_activeShowcase; }
    u32 clearVersion() const { return m_clearVersion; }
    u32 topologyVersion() const { return m_topologyVersion; }
    u32 textureVersion() const { return m_textureVersion; }
    void bumpTopologyVersion() { ++m_topologyVersion; }

    bool materialsDirty() const { return m_materialsDirty; }
    void markMaterialsDirty() { m_materialsDirty = true; }
    void clearMaterialsDirty() { m_materialsDirty = false; }

    u32 glassBallMaterialId() const { return m_glassBallMat; }
    u32 goldBallMaterialId() const { return m_goldBallMat; }
    u32 emissiveBallMaterialId() const { return m_emissiveBallMat; }
    u32 emeraldGlassMaterialId() const { return m_emeraldGlassMat; }
    u32 sapphireGlassMaterialId() const { return m_sapphireGlassMat; }
    u32 amberGlassMaterialId() const { return m_amberGlassMat; }

private:
    void buildCourtyard();
    void buildCornell();
    void buildCalibration();
    void buildSponza(bool withCurtains, bool withIvy, bool ivyCamera);
    void buildJungleRuins();
    void buildSpectrocityGems();
    void buildFirearmsStudio();
    void buildAutomotiveShowroom();
    void buildMotionSandbox();

    Entity createClothBanner(glm::vec3 origin, f32 width, f32 height, u32 segsX, u32 segsY, u32 matId);

    Registry m_registry;
    std::vector<MeshData> m_meshes;
    std::vector<MaterialEntry> m_materials;
    std::vector<TextureData> m_textures;
    std::vector<EmissiveTriGPU> m_emissiveTris;
    std::vector<DynamicLightGPU> m_dynamicLights;
    std::vector<SkeletonData> m_skeletons;
    f32 m_totalEmissivePower = 0.0f;
    SceneEnvironment m_env{};
    ShowcaseSceneId m_activeShowcase = ShowcaseSceneId::Courtyard;
    u32 m_clearVersion = 1;
    u32 m_topologyVersion = 1;
    u32 m_textureVersion = 1;
    bool m_materialsDirty = true;

    bool m_projectileAssetsReady = false;
    u32 m_sphereMeshId = 0;
    u32 m_boxMeshId = 0;
    u32 m_glassBallMat = 0;
    u32 m_goldBallMat = 0;
    u32 m_emissiveBallMat = 0;
    u32 m_emeraldGlassMat = 0;
    u32 m_sapphireGlassMat = 0;
    u32 m_amberGlassMat = 0;
    std::vector<Entity> m_projectiles;
    std::vector<Entity> m_fixtureEntities;
    std::vector<ParticleEmitterGPU> m_particleEmitters;

    DynamicPropGroup m_actionRifleProp{};
    DynamicPropGroup m_actionRifleMagProp{};
    DynamicPropGroup m_actionPistolProp{};
    DynamicPropGroup m_muzzleFlashProp{};
    DynamicPropGroup m_tracerBoltProp{};
    DynamicPropGroup m_actionCarProp{};
    DynamicPropGroup m_actionCarDoorLProp{};
    DynamicPropGroup m_actionCarWheelsFProp{};
    DynamicPropGroup m_actionCarWheelsRProp{};
    DynamicPropGroup m_actionRopeProp{};
    DynamicPropGroup m_actionZiplineProp{};
    Entity m_consoleScreenEntity = INVALID_ENTITY;
    u32 m_consoleAmberMat = 0;
    u32 m_consoleCyanMat  = 0;
    bool m_consoleActivated = false;
    i32 m_muzzleLightIdx   = -1;
    i32 m_carHeadlightLIdx = -1;
    i32 m_carHeadlightRIdx = -1;
    i32 m_carTaillightIdx  = -1;
    i32 m_carCabinLightIdx = -1;
    SecondaryClothParams m_secondaryCloth{};
};

} // namespace aether
