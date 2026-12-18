#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include "scene/material.hpp"
#include "scene/world_module.hpp"
#include "scene/mesh.hpp"
#include "scene/tire_traces.hpp"
#include "scene/skeleton.hpp"

#include <array>
#include <string>
#include <unordered_map>
#include <vector>

namespace aether {

class PhysicsWorld;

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
    KinoDeakinsArchive = 10, // Kino: Blade Runner 2049 Brutalist Water Archive (Deakins Chiaroscuro)
    KinoNoirRainAlley = 11,  // Kino: Midnight Neon Rain Alley (1969 Charger Headlights + Pouring Rain)
    KinoVenetianNoir = 12,   // Kino: Venetian Blind Detective Office (24 Physical Slats + Smoke + 2011/Whiskey)
    KinoFireSanctuary = 13,  // Kino: Sanctuary of Fire & Moon (4 Volumetric Fire Braziers + Cold Oculus Shaft)

    // Codex 01a26228 — Sculta Human Performance Study (Joint14/BE/Cinema, 8 Kino Portrait Sets)
    KinoHumanBreach = 14,     // 01 The Breach — Warehouse Skylight & Low Sun War Cry
    KinoHumanNightTrain = 15, // 02 Night Train — Passing Sodium & Carriage Window Gaze
    KinoHumanAfterHours = 16, // 03 After Hours — Oak Bar, Amber Bottles & Warm Laugh
    KinoHumanTheCall = 17,    // 04 The Call — North Window & Pleated Hallway Dread
    KinoHumanUnderpass = 18,  // 05 Underpass — Razor Sun-Slit Across Eyes & Station Fluorescents
    KinoHumanBelowDeck = 19,  // 06 Below Deck — Steel Hatch, Red Bounce & Bulkhead Stairs
    KinoHumanChallenge = 20,  // 07 Challenge — Warm Amber Shutters & Cold Rim Confrontation
    KinoHumanFirstLight = 21, // 08 First Light — Morning Sun, Open Shade & Pine Window

    // Codex 01a261e9 — 2007 Toyota RAV4 + 2AZ-FE Engine (8 Authored Kino Scene Suites)
    KinoRav4Feature = 22,     // RAV4: Eventide, Surge Tunnel, Carbon & Cinder Horizon Sets (12 cams)
    KinoRav4Noir = 23,        // RAV4: Nocturne, Projector Optics, Brakes & Exploded Noir (18 cams)
    KinoRav4Premiere = 24,    // RAV4: Premiere Night, Unlatched Bay & Driver Cockpit (9 cams)
    KinoRav4Loft = 25,        // RAV4: Overhead Exploded Loft Flight (1 cam)
    KinoRav4Atlas = 26,       // RAV4: Architectural Pavilions & 2AZ-FE DOHC Engine Cutaway Atlas (24 cams)
    KinoRav4Fine = 27,        // RAV4: Garnet, Tide, Sirocco & 2AZ-FE Foundry Macro (12 cams)
    KinoRav4Bench = 28,       // RAV4: After-Hours Service Bay, Over-the-Latch & Intake (8 cams)
    KinoRav4Garage = 29,      // RAV4: Midnight Service Open-Hood Garage & Under-Glass 2AZ-FE (4 cams)

    // Codex 01a261e9 — 1944 Willys MB Jeep + Go-Devil L134 Engine (7 Authored Kino Scene Suites)
    KinoWillysVigil = 30,     // Willys MB: Night Hangar Vigil (5 cams)
    KinoWillysHorizon = 31,   // Willys MB: Desert Salt Horizon (6 cams)
    KinoWillysTimber = 32,    // Willys MB: Pine Forest Timber (4 cams)
    KinoWillysChassis = 33,   // Willys MB: Rolling Chassis & Undercarriage (4 cams)
    KinoWillysMotor = 34,     // Willys MB: Go-Devil L134 Flathead Engine Cutaway (4 cams)
    KinoWillysRods = 35,      // Willys MB: Crankshaft, Connecting Rods & Valve Springs (3 cams)
    KinoWillysRails = 36,     // Willys MB: Boxed Double-Drop Ladder Frame & Rivets (2 cams)
    MotionSandbox = 37,       // Unity/UE-Style Prototype Parkour & Motion Sandbox Arena
    WorldPluginBase = 38      // Base ShowcaseSceneId for externally registered IWorldModule plugins
};

struct AssetCatalogEntry {
    std::string slug;
    std::string category;
    std::string label;
    f32 defaultScale = 1.0f;
    std::string gltfRelPath{};
    bool authoredMaterials = true;
    bool autoPlayAnimations = false;
};

struct PlacedAssetGroup {
    u32 uid = 0;
    int catalogIdx = -1;
    std::string label;
    std::string customPath;
    std::vector<Entity> entities;
    std::vector<glm::mat4> localChildMatrices; // relative to base-center ground-contact pivot {centerX, minY, centerZ}
    glm::vec3 localBoundsMin{-0.25f, 0.0f, -0.25f};
    glm::vec3 localBoundsMax{ 0.25f, 0.5f,  0.25f};
    glm::vec3 position{0.0f};
    glm::vec3 rotationDeg{0.0f}; // x = pitch, y = yaw, z = roll
    f32 userYawDeg = 0.0f;       // decoupled user yaw angle for gimbal-free surface-normal alignment
    f32 scale = 1.0f;
    u32 skeletonId = UINT32_MAX;
    glm::mat4 skeletonLocalMatrix{1.0f};
    std::vector<std::pair<u32, glm::vec3>> brazierLocalOffsets;
    std::vector<std::pair<u32, glm::vec3>> emitterLocalOffsets;
    std::vector<std::pair<u32, glm::vec3>> lightLocalOffsets;
    bool hasEmissive = false;
    bool visible = true;
};

struct CameraPreset {
    std::string name;
    glm::vec3 position{0.0f};
    glm::vec3 target{0.0f};
    f32 focalMm = 36.0f;
    f32 fStop = 4.0f;
    f32 focusDist = 0.0f;      // 0 = auto length(position - target)
    f32 rollDeg = 0.0f;        // authored cinema Dutch roll angle
    f32 sensorHeightMm = 0.0f; // 0 = keep scene default sensor height
};

enum class TextureFormat : u8 {
    RGBA8 = 0,
    BC1   = 1, // 8 bytes per 4x4 block (opaque RGB, 8x VRAM reduction)
    BC3   = 2, // 16 bytes per 4x4 block (RGBA / linear maps, 4x VRAM reduction)
    BC5   = 3  // 16 bytes per 4x4 block (RG tangent-space normal maps, Z reconstructed in shader)
};

struct TextureData {
    std::string name;
    u32 width = 1;
    u32 height = 1;
    u32 mipLevels = 1;
    bool srgb = true;
    TextureFormat format = TextureFormat::RGBA8;
    std::vector<u8> pixels;

    // Optional compact 16x16 linear RGB CPU thumbnail (<3 KB) retained for UV-accurate rebuildEmissiveLights()
    u32 thumbW = 0;
    u32 thumbH = 0;
    std::vector<glm::vec3> linearThumb;
    void ensureLinearThumb();
    glm::vec3 sampleLinearUV(f32 u, f32 v) const;
};

struct SceneVehicleSpawn {
    u8 kind = 2u;             // 0 = Supra 2JZ-GTE, 1 = RAV4 4WD, 2 = 1944 Willys MB 4x4, 4 = NOVA 80-X V12
    glm::vec3 pos{0.0f};      // World XZ + approximate ground Y hint (for under-canopy ground raycast)
    f32 yawRad = 0.0f;
};

struct SceneCampfireSpawn {
    glm::vec3 pos{0.0f};
    f32 powerNits = 7800.0f;
};

struct SceneEnvironment {
    glm::vec3 sunDir{0.52f, 0.42f, 0.74f};
    f32 sunIntensity = 85000.0f; // lux-scale solar intensity
    glm::vec3 sunColor{1.0f, 0.93f, 0.83f};
    f32 skyTurbidity = 2.3f;
    // Negative cover keeps the original sky model, including baked panoramas.
    f32 cloudCover = -1.0f;
    f32 cloudScale = 1.0f;
    f32 cloudOpacity = .78f;
    f32 cloudOffset = 0.0f;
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
    f32 defaultRollDeg = 0.0f;
    f32 defaultSensorHeightMm = 24.0f;
    f32 defaultRenderScale = 1.0f;
    f32 interactiveRenderScale = 0.0f; // >0 overrides interactive Studio renderScale (0 = keep preset 0.50x/0.58x)
    std::string envMapPath{};
    f32 envMapIntensity = 1.0f;
    f32 envMapRotationDeg = 0.0f;
    bool envMapPreserveRadiance = false;
    bool envMapAutoPeakDir = false;
    bool neutralAuthoredRadiance = false;

    // Optional authored Kino weather, cinema optics & film-grade defaults (neutral for standard tech showcases)
    f32 defaultRainWetness = 0.0f;
    f32 defaultPuddleCoverage = 0.55f;
    f32 defaultRainIntensity = 0.0f;
    f32 defaultWaterCaustics = 0.82f;
    bool defaultDofEnabled = false;
    bool defaultAnamorphicFlare = false;
    f32 defaultFlareStrength = 0.18f;
    bool defaultVignette = false;
    f32 defaultVignetteStrength = 0.24f;
    bool defaultFilmGrain = false;
    f32 defaultGrainStrength = 0.008f;
    bool defaultColorGrading = false;
    f32 defaultColorTemp = 0.0f;
    f32 defaultColorTint = 0.0f;
    f32 defaultColorContrast = 1.0f;
    f32 defaultColorSaturation = 1.0f;
    f32 defaultBloomStrength = 0.014f;

    std::vector<CameraPreset> cameraPresets;

    // Declarative scene gameplay manifest (lets ANY scene opt into on-foot spawn + drivable fleet with zero engine boilerplate!)
    bool hasPlayerSpawn = false;
    glm::vec3 playerSpawnPos{0.0f, 0.0f, 2.0f};
    f32 playerSpawnYawRad = 3.14159265f;
    std::vector<SceneVehicleSpawn> vehicleSpawns;
    std::vector<SceneCampfireSpawn> campfireSpawns;
    bool allowTimeOfDayCycle = false;
    int timeOfDayPreset = 0;
};

class Scene {
public:
    void clear();
    void loadShowcase(ShowcaseSceneId id);
    // Replacing a loaded scene must invalidate even equal-sized GPU tables.
    void adoptReload(Scene&& next) {
        next.m_clearVersion = m_clearVersion + 1;
        next.m_textureVersion = m_textureVersion + 1;
        next.m_topologyVersion = m_topologyVersion + 1;
        next.m_transformVersion = m_transformVersion + 1;
        next.m_visualVersion = m_visualVersion;
        next.m_materialsDirty = true;
        *this = std::move(next);
    }
    bool hasEditorPlacements() const { return !m_placedAssets.empty() || !m_fixtureEntities.empty(); }

    u32 addMesh(MeshData mesh);
    u32 addMaterial(MaterialEntry mat);
    i32 addTexture(TextureData tex);
    u32 addSkeleton(SkeletonData skeleton);

    void rebuildEmissiveLights();
    bool stepAnimations(f32 dt);
    void setCharacterRootTransform(u32 skeletonId, const glm::mat4& rootTransform, bool updatePrevTransform = true);
    void setCharacterVisible(u32 skeletonId, bool visible);
    void setCharacterFirstPerson(u32 skeletonId, bool fpHeadHidden);
    void markCharacterSkeletonDirty(u32 skeletonId);
    u32 findAnimationClip(u32 skeletonId, const std::string& nameSubstr) const;
    void setCharacterAnimationState(u32 skeletonId, u32 clipIdx, f32 playbackSpeed = 1.0f, f32 blendSec = 0.18f, bool loop = true);
    // Spawns playable skinned character (loads Vitruvian PBR if locally available, else procedural 15-bone Sentinel); returns skeletonId
    u32 spawnPlayableCharacter(glm::vec3 startPos, f32 yawRad = 0.0f);

    // Spawn articulated 15-bone skinned Cyber-Knight Sentinel (continuous 4-bone LBS + real-time BLAS refit)
    struct SkinnedCharacterHandle {
        Entity armorEntity = INVALID_ENTITY;
        Entity undersuitEntity = INVALID_ENTITY;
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
    void spawnCampfireRingFixture(glm::vec3 floorPos, f32 emissiveNits = 7800.0f);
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

    std::vector<DynamicLightGPU> roomLights;
    std::vector<DynamicLightGPU> persistentVehicleLights;
    std::vector<Entity> fragmentPool;
    u32 fragmentRevision=0, activeMaterialRevision=0;
    std::vector<DynamicLightGPU>& dynamicLights() { return m_dynamicLights; }
    const std::vector<DynamicLightGPU>& dynamicLights() const { return m_dynamicLights; }
    // Dynamic kinematic prop groups (held 3D weapons, muzzle flash, tracer bolt, live moving vehicles)
    struct DynamicPropGroup {
        struct Entry {
            Entity entity = INVALID_ENTITY;
            glm::mat4 localMatrix{1.0f};
            glm::vec3 animationOffset{};
        };
        std::vector<Entry> entries;
        glm::mat4 rootMatrix{1.0f};
        bool visible = false;
        u64 lastHistoryFrame=0;
        float animationWeight=0;
    };
    u64 propFrame=0;
    void beginPropFrame(){++propFrame;}
    void setDynamicPropTransform(DynamicPropGroup& group, const glm::mat4& rootMatrix, bool visible, bool updatePrevTransform = true);

    // Interactive openable architectural doors & sliding glass patio/balcony doors (resident dynamic transforms, 0 TLAS/BVH rebuilds!)
    enum class DoorKind : u8 { Hinged = 0, Sliding = 1 };
    struct InteractiveDoor {
        std::string label;                  // e.g. "Patio Slider", "Balcony Slider", "Hallway Door"
        DoorKind kind = DoorKind::Hinged;
        DynamicPropGroup prop;              // Resident door leaf + glass + frame + handle entities (mesh.dynamic == false)
        glm::vec3 pivotWorld{0.0f};         // Hinge world pos (Hinged) or closed origin (Sliding)
        glm::vec3 hingeAxis{0.0f, 1.0f, 0.0f};
        f32 maxOpenAngleRad = 1.62f;        // Signed swing angle in radians for Hinged
        glm::vec3 slideDeltaWorld{0.0f};    // Total open slide vector in meters for Sliding
        // Local-space collider OBB relative to animated rootMatrix (solid when closed, moves live with door leaf!)
        glm::vec3 colliderLocalCenter{0.0f};
        f32 colliderYaw=0; // leaf axes relative to the closed root, radians
        glm::vec3 colliderHalfExtents{0.45f, 1.05f, 0.04f};
        glm::vec3 interactAnchorLocal{0.0f}; // Handle / leaf anchor relative to currentRoot
        glm::vec3 interactAnchorWorld{0.0f}; // Handle / doorway midpoint for [E] prompt & distance check
        f32 open01 = 0.0f;                  // 0 = closed, 1 = fully open
        f32 target01 = 0.0f;
        f32 vel01 = 0.0f;
        bool pushable = true;               // Shoulder-push opens unlocked hinged doors
        bool moving = false;
        glm::vec2 paneOpening{};
        bool glassBroken = false;           // Keeps shattered sliding door glass broken across spring settle
        u32 glassSubEntryIdx = UINT32_MAX;  // Index in prop.entries for glass pane (updated dynamically when broken)
        glm::mat4 currentRoot{1.0f};
        glm::mat4 currentColliderWorld{1.0f};
        glm::mat4 currentColliderInvWorld{1.0f};
        glm::vec3 currentWorldMin{0.0f};
        glm::vec3 currentWorldMax{0.0f};
    };
    u32 addInteractiveDoor(InteractiveDoor door);
    std::vector<InteractiveDoor>& interactiveDoors() { return m_interactiveDoors; }
    const std::vector<InteractiveDoor>& interactiveDoors() const { return m_interactiveDoors; }
    bool isInteractiveDoorEntity(Entity e) const;
    void setDoorOccupant(glm::vec3 feet, f32 radius) {
        m_occupantChest=feet+glm::vec3(0,.95f,0);
        m_occupantRadius=radius;
    }
    void updateInteractiveDoors(f32 dt, bool forceSnap = false);
    i32 findNearestInteractiveDoor(glm::vec3 pos, glm::vec3 fwd, f32 maxDist = 2.45f) const;
    bool toggleInteractiveDoor(u32 doorIdx, bool& outIsSliding, bool& outOpening);
    bool breachInteractiveDoor(u32 doorIdx, glm::vec3 impulseDir);
    void pushInteractiveDoorsWithCapsule(glm::vec3 pos, glm::vec3 vel, f32 radius, glm::vec3 intentDir = glm::vec3(0.0f));
    void setAllInteractiveDoorsOpen(bool open, bool instant = false);
    struct PathTracedOpticState {
        glm::vec3 originWorld{0.0f};
        f32 opticType = 0.0f;          // 0=off, 1=EOTech EXPS3, 2=M4 Reflex, 3=2011 Trijicon SRO
        glm::vec3 fwdWorld{0.0f, 0.0f, -1.0f};
        f32 magnification = 1.0f;      // 1.0 = 1x collimator, 3.0 = G33 3x inline optical lens
        glm::vec3 rightWorld{1.0f, 0.0f, 0.0f};
        f32 apertureRadiusM = 0.018f;
        glm::vec3 upWorld{0.0f, 1.0f, 0.0f};
        f32 glowIntensity = 1.0f;
    };
    void setPathTracedOptic(const PathTracedOpticState& st) { m_pathTracedOptic = st; }
    const PathTracedOpticState& pathTracedOptic() const { return m_pathTracedOptic; }

    void ensureActionWeaponProps();
    bool selectStreetArt(int art);
    int streetArt() const { return m_streetArt; }
    DynamicPropGroup& actionRifleProp()        { return m_actionRifleProp; }
    DynamicPropGroup& actionRifleMagProp()     { return m_actionRifleMagProp; }
    DynamicPropGroup& actionRifleBoltProp()    { return m_actionRifleBoltProp; }
    DynamicPropGroup& actionRifleG33Prop()     { return m_actionRifleG33Prop; }
    DynamicPropGroup& actionShotgunProp()      { return m_actionShotgunProp; }
    DynamicPropGroup& actionPistolProp()       { return m_actionPistolProp; }
    DynamicPropGroup& actionPistolSlideProp()  { return m_actionPistolSlideProp; }
    DynamicPropGroup& actionPistolMagProp()    { return m_actionPistolMagProp; }
    DynamicPropGroup& actionPistolTriggerProp(){ return m_actionPistolTriggerProp; }
    DynamicPropGroup& actionPistolHammerProp() { return m_actionPistolHammerProp; }
    DynamicPropGroup& muzzleFlashProp()      { return m_muzzleFlashProp; }
    static constexpr size_t effectSlots=12;
    struct EffectGeometry { DynamicPropGroup line,burst,fragment; };
    std::array<EffectGeometry,effectSlots> effects{};
    DynamicPropGroup& tracerBoltProp()       { return m_tracerBoltProp; }
    DynamicPropGroup& bulletImpactProp()     { return m_bulletImpactProp; }
    DynamicPropGroup& shellCasingProp()      { return m_shellCasingProp; }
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
        std::array<glm::vec4, 12> hemRing{};
        f32 breathExpand = 0.0f;
        bool active = false;
    };
    SecondaryClothParams& secondaryClothParams() { return m_secondaryCloth; }
    const SecondaryClothParams& secondaryClothParams() const { return m_secondaryCloth; }

    void clearDynamicLights() {
        m_dynamicLights.clear();
        m_manualDynamicLights.clear();
        m_muzzleLightIdx = m_carHeadlightLIdx = m_carHeadlightRIdx = -1;
        m_carTaillightIdx = m_carCabinLightIdx = -1;
        for (auto& g : m_placedAssets) g.lightLocalOffsets.clear();
    }

    static constexpr u32 MAX_PARTICLE_EMITTERS = 24;
    struct FireBrazierSource {
        glm::vec3 floorPos{0.0f};
        glm::vec3 color{1.0f, 0.34f, 0.05f};
        f32 basePower = 15500.0f;
        f32 seed = 0.0f;
        u32 baseEmitterIdx = 0;
    };
    enum class FireForceType : u8 { Explosion = 0, Jet = 1, Nova = 2, Vortex = 3 };
    struct FireForceField {
        FireForceType type = FireForceType::Explosion;
        glm::vec3 origin{0.0f};
        glm::vec3 dir{0.0f, 1.0f, 0.0f};
        glm::vec3 color{1.0f, 0.44f, 0.06f};
        f32 radius = 3.5f;
        f32 strength = 22.0f;
        f32 age = 0.0f;
        f32 maxLife = 0.55f;
        f32 seed = 0.0f;
    };
    struct FireProjectile {
        glm::vec3 pos{0.0f};
        glm::vec3 vel{0.0f};
        glm::vec3 color{1.0f, 0.46f, 0.08f};
        f32 radius = 0.22f;
        f32 power = 26000.0f;
        f32 age = 0.0f;
        f32 maxLife = 3.2f;
        f32 seed = 0.0f;
        bool alive = true;
    };
    struct HeroRaindrop {
        Entity entity = INVALID_ENTITY;
        glm::vec3 pos{0.0f};
        glm::vec3 vel{0.0f};
        glm::vec3 baseScale{0.012f, 0.0085f, 0.012f};
        f32 minY = 0.0f;
        f32 maxY = 5.0f;
        f32 wobblePhase = 0.0f;
        f32 splashAge = -1.0f;
        f32 clingTimer = 0.0f;
        bool respawn = false;
    };

    TireTraces tireTraces;
    std::vector<ParticleEmitterGPU>& particleEmitters() { return m_particleEmitters; }
    const std::vector<ParticleEmitterGPU>& particleEmitters() const { return m_particleEmitters; }
    void clearParticleEmitters() {
        m_particleEmitters.clear();
        m_baseParticleEmitters.clear();
        for (auto& g : m_placedAssets) g.emitterLocalOffsets.clear();
    }
    void addParticleEmitter(glm::vec3 pos, f32 spawnRadius, glm::vec3 color, f32 nitsPower,
                            f32 type = 0.0f, f32 riseSpeed = 1.15f, f32 spread = 0.55f,
                            f32 sizeScale = 1.0f, f32 flameHeight = 1.0f) {
        if (m_baseParticleEmitters.size() >= MAX_PARTICLE_EMITTERS) return;
        ParticleEmitterGPU em{};
        em.posRadius = glm::vec4(pos, spawnRadius);
        em.colorPower = glm::vec4(color, nitsPower);
        em.params = glm::vec4(type, riseSpeed, spread, sizeScale);
        em.extra = glm::vec4(flameHeight, 1.0f, 0.0f, 0.0f);
        m_baseParticleEmitters.push_back(em);
        if (m_particleEmitters.size() < MAX_PARTICLE_EMITTERS) m_particleEmitters.push_back(em);
    }

    static void evaluateHaphazardFire(f32 t, f32 seed, glm::vec3& outOffset, glm::vec3& outColor, f32& outIntensityMul, f32& outRadius);
    void setAutoDriveBrazierLights(bool enabled) { m_autoDriveBrazierLights = enabled; }
    void setBrazierBaseLightPower(f32 power) { m_brazierBaseLightPower = power; }
    void setRuntimeRainIntensity(f32 rainAmt) { m_runtimeRainIntensity = rainAmt; }
    f32 runtimeRainIntensity() const { return m_runtimeRainIntensity; }

    void castFireball(glm::vec3 origin, glm::vec3 dir, f32 speed = 15.0f, f32 power = 28000.0f, f32 radius = 0.22f, f32 maxLife = 0.95f);
    void castFlameStream(glm::vec3 origin, glm::vec3 dir, f32 length = 4.6f, f32 duration = 0.45f, f32 strength = 22.0f);
    void castFireNova(glm::vec3 center, f32 maxRadius = 4.5f, f32 strength = 28.0f);
    void castFireVortex(glm::vec3 center, f32 radius = 1.85f, f32 duration = 2.4f, f32 strength = 24.0f);
    void triggerFireExplosion(glm::vec3 pos, glm::vec3 normal, f32 strength = 28.0f);
    Entity spawnHeroWaterDroplet(glm::vec3 startPos, glm::vec3 vel, glm::vec3 scale, f32 floorY, f32 clingSeconds = 0.0f, bool respawn = false);
    Entity spawnSplashCrown(glm::vec3 pos, glm::vec3 scale);
    void setCharacterFluidCollider(glm::vec3 pos, glm::vec3 vel, f32 radius) {
        m_charColliderPos = pos;
        m_charColliderVel = vel;
        m_charColliderRadius = radius;
    }
    void stepDynamicEffects(f32 simTime, f32 dt);
    void stepStormRain(const PhysicsWorld& physics, glm::vec3 camPos, glm::vec3 camFwd, glm::vec3 camRight,
                       glm::vec3 camVel, f32 tanHalfFovX, f32 rainIntensity, f32 wetness, f32 puddleCov,
                       f32 simTime, f32 dt, f32 renderWidth);
    void stepPhysicalEmbers3D(const PhysicsWorld& physics, glm::vec3 camPos, bool fireEmbersEnabled,
                              f32 wetness, f32 puddleCov, f32 simTime, f32 dt);
    void triggerPhysicalWaterSplash(glm::vec3 hitPos, glm::vec3 hitNormal, glm::vec3 impactVel,
                                    f32 dropRadiusM, f32 localWaterDepthM, u32 rngSalt, bool isHero = false);
    void prepareStormRain();
    void clearStormRain();
    u32 stormCursor=0;
    bool stormPrepared() const {return !m_stormRaindrops.empty();}
    bool eastInstalled=false;
    void clearPhysicalEmbers3D();
    // Keep pooled water geometry in stable TLAS slots during a storm.
    u32 stormMaterialId() const { return m_waterDropMatReady ? m_waterDropMat : ~0u; }
    bool hasActiveStormRain() const { return m_stormRainActiveCount > 0u || m_activeSplashVisuals; }
    bool hasActiveEmbers3D() const { return m_activeEmber3DCount > 0u; }
    void addWaterImpulse(glm::vec2 xz, f32 radiusM, f32 strength);
    void consumeWaterImpulses(std::vector<WaterImpulseGPU>& out);
    void clearDynamicEffects();
    void registerFixtureEntity(Entity e) { m_fixtureEntities.push_back(e); }

    std::vector<FireProjectile>& fireProjectiles() { return m_fireProjectiles; }
    const std::vector<FireProjectile>& fireProjectiles() const { return m_fireProjectiles; }
    std::vector<FireForceField>& fireForces() { return m_fireForces; }
    const std::vector<FireForceField>& fireForces() const { return m_fireForces; }
    std::vector<HeroRaindrop>& heroDroplets() { return m_heroDroplets; }

    void addPointLight(glm::vec3 pos, glm::vec3 color, f32 intensity, f32 radius = 0.12f, f32 range = 22.0f) {
        if (m_dynamicLights.size() >= MAX_DYNAMIC_LIGHTS) return;
        DynamicLightGPU dl{};
        dl.posRadius = glm::vec4(pos, radius);
        dl.colorIntensity = glm::vec4(color, intensity);
        dl.dirSpot = glm::vec4(0.0f, -1.0f, 0.0f, -2.0f);
        dl.spotParams = glm::vec4(-2.0f, range, 0.0f, 0.0f);
        m_dynamicLights.push_back(dl);
        m_manualDynamicLights.push_back(dl);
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
        m_manualDynamicLights.push_back(dl);
    }

    SceneEnvironment& environment() { return m_env; }
    const SceneEnvironment& environment() const { return m_env; }

    ShowcaseSceneId activeShowcase() const { return m_activeShowcase; }
    const WorldProfile& worldProfile() const { return m_worldProfile; }
    IWorldModule* activeWorldModule() const { return m_activeWorldModule; }
    const RoadCorridor* activeRoadCorridor() const { return m_activeWorldModule ? m_activeWorldModule->roadCorridor() : nullptr; }
    bool isCoastalStudy() const { return m_activeWorldModule && m_activeWorldModule->isCoastalStudy(*this); }
    bool isWorldWeatherEnabled() const { return m_activeWorldModule && m_activeWorldModule->isWeatherEnabled(); }
    u32 clearVersion() const { return m_clearVersion; }
    u32 topologyVersion() const { return m_topologyVersion; }
    u32 transformVersion() const { return m_transformVersion + m_visualVersion; }
    u32 colliderVersion() const { return m_transformVersion; }
    void bumpVisualVersion() { ++m_visualVersion; }
    u32 textureVersion() const { return m_textureVersion; }
    void bumpTopologyVersion() { ++m_topologyVersion; ++m_transformVersion; }
    void bumpTransformVersion() { ++m_transformVersion; }
    std::vector<Entity> dirtyStaticColliders;
    u32 dirtyStaticColliderRevision = 0;
    void markStaticColliderDirty(Entity e) {
        dirtyStaticColliders.push_back(e);
        ++dirtyStaticColliderRevision;
        ++m_visualVersion;
    }

    bool materialsDirty() const { return m_materialsDirty; }
    void markMaterialsDirty() { ++activeMaterialRevision; m_materialsDirty = true; }
    void clearMaterialsDirty() { m_materialsDirty = false; }
    bool hasWaterPoolMaterial() const {
        for (const auto& m : m_materials) {
            if (m.gpu.proceduralType == static_cast<u32>(ProceduralMaterialType::WaterRipples)) return true;
        }
        return false;
    }

    u32 glassBallMaterialId() const { return m_glassBallMat; }
    u32 goldBallMaterialId() const { return m_goldBallMat; }
    u32 emissiveBallMaterialId() const { return m_emissiveBallMat; }
    u32 emeraldGlassMaterialId() const { return m_emeraldGlassMat; }
    u32 sapphireGlassMaterialId() const { return m_sapphireGlassMat; }
    u32 amberGlassMaterialId() const { return m_amberGlassMat; }

    // Categorized Asset Spawner & Interactive 3D Placement System
    static const std::vector<AssetCatalogEntry>& assetCatalog();
    static int findCatalogAssetBySlug(const std::string& slug);
    int spawnCatalogAsset(int catalogIdx, glm::vec3 worldPos, f32 yawDeg = 0.0f, f32 uniformScale = 1.0f);
    int spawnCustomGltfAsset(const std::string& path, glm::vec3 worldPos, f32 yawDeg = 0.0f, f32 uniformScale = 1.0f, bool authoredMaterials = true);
    void updatePlacedAssetTransform(int groupIdx, bool rebuildEmissives = true);
    void setPlacedAssetVisible(int groupIdx, bool vis);
    int duplicatePlacedAsset(int groupIdx, glm::vec3 worldOffset = {0.95f, 0.0f, 0.45f});
    void removePlacedAsset(int groupIdx);
    void clearPlacedAssets();
    int pickPlacedAsset(glm::vec3 rayOrigin, glm::vec3 rayDir, f32 maxDist = 180.0f, f32* outDist = nullptr) const;
    std::vector<PlacedAssetGroup>& placedAssets() { return m_placedAssets; }
    const std::vector<PlacedAssetGroup>& placedAssets() const { return m_placedAssets; }

private:
    int finalizeCapturedAsset(const std::string& label, int catalogIdx, const std::string& customPath,
                              std::size_t prevEntityCount, std::size_t prevSkelCount,
                              std::size_t prevBrazierCount, std::size_t prevBaseEmitterCount, std::size_t prevLightCount,
                              glm::vec3 targetPos, f32 yawDeg, f32 uniformScale);

    void buildCourtyard();
    void buildCornell();
    void buildCalibration();
    void buildSponza(bool withCurtains, bool withIvy, bool ivyCamera);
    void buildJungleRuins();
    void buildSpectrocityGems();
    void buildFirearmsStudio();
    void buildAutomotiveShowroom();
    void buildMotionSandbox();
    void buildKinoDeakinsArchive();
    void buildKinoNoirRainAlley();
    void buildKinoVenetianNoir();
    void buildKinoFireSanctuary();
    void buildKinoHumanPortrait(u32 humanSceneIdx);
    void buildKinoCodexVehicleScene(ShowcaseSceneId id);

    Entity createClothBanner(glm::vec3 origin, f32 width, f32 height, u32 segsX, u32 segsY, u32 matId, f32 yawDeg = 0.0f);

    Registry m_registry;
    std::vector<MeshData> m_meshes;
    std::vector<MaterialEntry> m_materials;
    std::vector<TextureData> m_textures;
    std::vector<EmissiveTriGPU> m_emissiveTris;
    std::vector<EmissiveTriGPU> m_staticEmissiveTris;
    std::vector<DynamicLightGPU> m_dynamicLights;
    std::vector<SkeletonData> m_skeletons;
    f32 m_totalEmissivePower = 0.0f;
    f32 m_staticEmissivePower = 0.0f;
    SceneEnvironment m_env{};
    ShowcaseSceneId m_activeShowcase = ShowcaseSceneId::Courtyard;
    u32 m_clearVersion = 1;
    u32 m_topologyVersion = 1;
    u32 m_transformVersion = 1;
    u32 m_visualVersion = 0;
    u32 m_textureVersion = 1;
    bool m_materialsDirty = true;

    struct SpawnerTemplate {
        std::vector<u32> meshIds;
        std::vector<u32> matIds;
        std::vector<bool> castShadows;
        std::vector<bool> primVis;
        std::vector<bool> secVis;
        std::vector<glm::mat4> localChildMatrices;
        glm::vec3 localBoundsMin{-0.25f, 0.0f, -0.25f};
        glm::vec3 localBoundsMax{ 0.25f, 0.5f,  0.25f};
        bool hasEmissive = false;
    };
    std::unordered_map<std::string, SpawnerTemplate> m_spawnerTemplates;
    int instantiateSpawnerTemplate(const std::string& label, int catalogIdx, const std::string& customPath,
                                   const SpawnerTemplate& tpl, glm::vec3 worldPos, f32 yawDeg, f32 uniformScale);

    bool m_projectileAssetsReady = false;
    u32 m_sphereMeshId = 0;
    u32 m_boxMeshId = 0;
    u32 m_waterDropMeshId = 0;
    u32 m_stormDropMeshId = 0;
    u32 m_splashCrownMeshId = 0;
    static constexpr u32 SPLASH_CROWN_MORPH_STEPS = 12u;
    u32 m_splashCrownStageMeshes[SPLASH_CROWN_MORPH_STEPS]{};
    u32 m_worthingtonJetMeshId = 0;
    u32 m_emberShardMeshId = 0;
    u32 m_emberPlanckMats[8]{0, 0, 0, 0, 0, 0, 0, 0};
    u32 m_glassBallMat = 0;
    u32 m_goldBallMat = 0;
    u32 m_emissiveBallMat = 0;
    u32 m_emeraldGlassMat = 0;
    u32 m_sapphireGlassMat = 0;
    u32 m_amberGlassMat = 0;
    std::vector<Entity> m_projectiles;
    std::vector<Entity> m_fixtureEntities;
    std::vector<ParticleEmitterGPU> m_particleEmitters;
    int m_streetArt=0;
    DynamicPropGroup m_alternateArt[3][4]{};
    DynamicPropGroup m_actionRifleProp{};
    DynamicPropGroup m_actionRifleMagProp{};
    DynamicPropGroup m_actionRifleBoltProp{};
    DynamicPropGroup m_actionRifleG33Prop{};
    DynamicPropGroup m_actionShotgunProp{};
    DynamicPropGroup m_actionPistolProp{};
    DynamicPropGroup m_actionPistolSlideProp{};
    DynamicPropGroup m_actionPistolMagProp{};
    DynamicPropGroup m_actionPistolTriggerProp{};
    DynamicPropGroup m_actionPistolHammerProp{};
    PathTracedOpticState m_pathTracedOptic{};
    DynamicPropGroup m_muzzleFlashProp{};
    DynamicPropGroup m_tracerBoltProp{};
    DynamicPropGroup m_bulletImpactProp{};
    DynamicPropGroup m_shellCasingProp{};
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

    std::vector<ParticleEmitterGPU> m_baseParticleEmitters;
    std::vector<DynamicLightGPU> m_manualDynamicLights;
    std::vector<FireBrazierSource> m_fireBraziers;
    std::vector<FireForceField> m_fireForces;
    std::vector<FireProjectile> m_fireProjectiles;
    std::vector<HeroRaindrop> m_heroDroplets;
    bool m_autoDriveBrazierLights = true;
    f32 m_brazierBaseLightPower = 15000.0f;
    f32 m_runtimeRainIntensity = 0.0f;
    u32 m_waterDropMat = 0;
    bool m_waterDropMatReady = false;

    static constexpr u32 STORM_RAINDROP_POOL          = 1536u;
    static constexpr u32 STORM_SPLASH_POOL            = 36u;
    static constexpr u32 SPLASH_PDE_AZ_SEGS           = 72u;
    static constexpr u32 SPLASH_PDE_PROF_RINGS        = 22u;
    static constexpr u32 SPLASH_SHEET_MERID_NODES     = 5u;
    static constexpr u32 SPLASH_JET_SPINE_NODES       = 6u;
    static constexpr u32 SPLASH_TOPO_DROP_SLOTS       = 14u;
    static constexpr u32 SPLASH_TOPO_DROP_RINGS       = 8u;
    static constexpr u32 SPLASH_TOPO_DROP_SEGS        = 12u;
    static constexpr u32 SPLASH_FLIP_NX               = 24u;
    static constexpr u32 SPLASH_FLIP_NY               = 20u;
    static constexpr u32 SPLASH_FLIP_NZ               = 24u;
    static constexpr u32 SPLASH_FLIP_MAX_PARTICLES    = 1792u;
    static constexpr u32 STORM_SECONDARY_DROP_POOL    = 1536u;
    static constexpr u32 EMBER_SHARD_POOL             = 192u;

    struct StormRaindropState {
        Entity entity = INVALID_ENTITY;
        glm::vec3 pos{0.0f};
        glm::vec3 vel{0.0f, -12.0f, 0.0f};
        glm::vec3 impactPos{0.0f};
        glm::vec3 impactNormal{0.0f, 1.0f, 0.0f};
        f32 radiusM = 0.0018f;
        f32 impactY = 0.0f;
        f32 seed = 0.0f;
        bool active = false;
    };
    struct TopoDropletComponent {
        glm::vec3 localPos{0.0f, -0.0085f, 0.0f};
        glm::vec3 vel{0.0f};
        glm::vec3 axis{0.0f, 1.0f, 0.0f};
        f32 radiusM     = 0.0008f;
        f32 q2          = 0.0f;  // Rayleigh l=2 quadrupole prolate-oblate capillary mode
        f32 q2Vel       = 0.0f;
        f32 q3          = 0.0f;  // Rayleigh l=3 octupole pinched-tail pear capillary mode
        f32 q3Vel       = 0.0f;
        f32 age         = 0.0f;
        f32 coalesceAge = -1.0f;
        u8  bounces     = 0u;
        u8  trackAzIdx  = 0u;
        bool isJetDrop  = false;
        bool active     = false;
    };
    struct SplashPendingImpulse {
        glm::vec2 xz{0.0f};
        f32 radiusM  = 0.015f;
        f32 strength = -0.20f;
    };
    struct StormSplashState {
        bool rainField=false;
        glm::vec3 rainPulse{};
        void updateRainPulse(){
            float speed=glm::clamp(-impactVel.y,1.8f,10.5f);
            float t=age*std::sqrt(9.81f/std::max(.0011f,dropRadiusM));
            float pulse=std::exp(-1.35f*t);
            rainPulse={.18f*speed*pulse*std::cos(1.4f*t),
                       speed*(.19f*std::exp(-2.f*(t-1.35f)*(t-1.35f))-.27f*pulse),.12f*pulse};
        }
        Entity entity = INVALID_ENTITY;
        u32 dynamicMeshId = UINT32_MAX;
        glm::vec3 pos{0.0f};
        glm::vec3 impactVel{0.0f, -11.0f, 0.0f};
        f32 age = 1.0f;
        f32 maxLife = 0.26f;
        f32 dropRadiusM = 0.002f;
        f32 waterDepthM = 0.004f;
        u32 salt = 0u;

        // 1. 3D Staggered MAC FLIP Incompressible Navier-Stokes Solver (24x20x24 MAC cells + 3D FLIP particles):
        f32 macCellH = 0.0012f;
        glm::vec3 macOrigin{-0.0144f, -0.0060f, -0.0144f};
        u32 macFloorJ = 2u;
        f32 flipSubAccum = 0.0f;
        std::vector<glm::vec3> flipPos;
        std::vector<glm::vec3> flipVel;
        std::vector<f32> macU; // (NX+1) * NY * NZ
        std::vector<f32> macV; // NX * (NY+1) * NZ
        std::vector<f32> macW; // NX * NY * (NZ+1)

        // 2. Coupled Explicit 3D Topological Lagrangian Free-Surface Sheet, 3D Worthington Spine & Detached 3D Droplets:
        f32 cavRadiusM    = 0.002f;
        f32 cavDepthM     = 0.0f;
        u32 spawnedJetDrops = 0u;
        bool jetErupted   = false;
        bool isHero       = false;
        bool active       = false;
        std::array<glm::vec3, SPLASH_JET_SPINE_NODES> jetSpinePos{};
        std::array<glm::vec3, SPLASH_JET_SPINE_NODES> jetSpineVel{};
        std::array<f32,       SPLASH_JET_SPINE_NODES> jetRadius{};
        std::array<std::array<glm::vec3, SPLASH_PDE_AZ_SEGS>, SPLASH_SHEET_MERID_NODES> sheetPos{};
        std::array<std::array<glm::vec3, SPLASH_PDE_AZ_SEGS>, SPLASH_SHEET_MERID_NODES> sheetVel{};
        std::array<f32, SPLASH_PDE_AZ_SEGS> rimBeadR{};
        std::array<f32, SPLASH_PDE_AZ_SEGS> rimInitArc{};
        std::array<u8,  SPLASH_PDE_AZ_SEGS> rimPinchCount{};
        std::array<TopoDropletComponent, SPLASH_TOPO_DROP_SLOTS> topoDrops{};
        std::array<SplashPendingImpulse, 8> pendingImpulses{};
        u32 pendingImpulseCount = 0u;
    };
    struct StormSecondaryDropState {
        Entity entity = INVALID_ENTITY;
        glm::vec3 pos{0.0f};
        glm::vec3 vel{0.0f};
        f32 radiusM = 0.001f;
        f32 floorY = 0.0f;
        f32 age = 0.0f;
        f32 maxLife = 1.40f;
        f32 coalesceAge = -1.0f;
        u32 bounces = 0u;
        bool isHero = false;
        bool isJet = false;
        bool active = false;
    };
    struct EmberShardState {
        Entity entity = INVALID_ENTITY;
        glm::vec3 pos{0.0f};
        glm::vec3 vel{0.0f};
        f32 tempK = 300.0f;
        f32 radiusM = 0.002f;
        f32 age = 0.0f;
        f32 maxLife = 1.0f;
        f32 seed = 0.0f;
        bool isEmber = false;
        bool active = false;
    };

    void ensureWaterSplashPools();
    void rebuildSplashPdeMesh(StormSplashState& sp);
    void stepSplashCrownsAndSecondaryDrops(f32 safeDt);
    void refreshDynamicEmberEmissives(glm::vec3 camPos);

    std::vector<StormRaindropState> m_stormRaindrops;
    std::vector<StormSplashState> m_stormSplashes;
    std::vector<StormSecondaryDropState> m_secondaryDrops;
    std::vector<EmberShardState> m_emberShards;
    u32 m_stormSplashCursor = 0;
    u32 m_secondaryDropCursor = 0;
    u32 m_emberShardCursor = 0;
    u32 m_stormRainActiveCount = 0;
    u32 m_activeEmber3DCount = 0;
    f32 m_rainFireQuenchLoad = 0.0f;
    f32 m_lastDynamicStepDt = 1.0f / 60.0f;
    bool m_activeSplashVisuals = false;
    bool m_stormRainWarm = false;
    std::vector<WaterImpulseGPU> m_waterImpulses;

    glm::vec3 m_charColliderPos{0.0f};
    glm::vec3 m_charColliderVel{0.0f};
    f32 m_charColliderRadius = 0.0f;
    std::vector<PlacedAssetGroup> m_placedAssets;
    u32 m_nextPlacedAssetUid = 1u;
    glm::vec3 m_occupantChest{};
    f32 m_occupantRadius = 0;
    std::vector<InteractiveDoor> m_interactiveDoors;
    std::vector<Entity> m_interactiveDoorEntities;
    WorldProfile m_worldProfile;
    IWorldModule* m_activeWorldModule = nullptr;
};

} // namespace aether
