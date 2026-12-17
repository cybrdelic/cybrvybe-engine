#pragma once

#include "core/types.hpp"
#include "gameplay/camera.hpp"
#include "gameplay/controller.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/scene.hpp"

#include <vector>

namespace aether {

enum class LightStudyMode : int {
    Off = 0,
    SunSweep180 = 1,
    FastLightWhipCuts = 2,
    DeakinsChiaroscuro = 3,
    HeliSearchlightChase = 4,
    ThunderstormLightning = 5,
    PassingTrainSlats = 6,
    WongKarWaiNeon = 7,
    CathedralTorchProcession = 8,
    SuspiriaGialloGels = 9,
    SweepingNeonSpots = 10,
    FireflySwarm = 11
};

enum class AtmosphereMood : int {
    SceneDefault = 0,
    DeakinsGoldenDust = 1,
    FincherRainNoir = 2,
    BladeRunnerCyberStorm = 3,
    WongKarWaiNight = 4,
    VilleneuveArrakis = 5,
    KubrickCandlelight = 6,
    MannSodiumNight = 7,
    TarkovskyStalkerMist = 8,
    GoldenHour = 9,
    HeavyGodRays = 10,
    OvercastSoftbox = 11
};

enum class MaterialStudyMode : int {
    AuthoredPBR = 0,
    ClayWhiteGI = 1,
    ChromeMirror = 2,
    BrushedGold = 3,
    WetObsidian = 4,
    SubsurfaceJade = 5,
    SatinTitanium = 6,
    CrimsonClearcoat = 7
};

class SceneModifiers {
public:
    LightStudyMode lightStudy = LightStudyMode::Off;
    bool studyPaused = false;
    f32 studySpeed = 1.0f;

    AtmosphereMood mood = AtmosphereMood::SceneDefault;
    MaterialStudyMode materialStudy = MaterialStudyMode::AuthoredPBR;

    bool zeroGravity = false;
    bool customSunOverride = false;
    f32 sunAzimuthDeg = -125.0f;
    f32 sunElevationDeg = 53.0f;
    f32 fogDensity = 0.0f;
    int inspectedMaterial = -1;
    void drawLightingControls(Scene& scene, PhysicalCamera& camera, RendererSettings& settings, EngineActions& actions);

    // Call whenever a scene is loaded or reset to snapshot its authored baseline
    void onSceneLoaded(const Scene& scene, PhysicsWorld& physics);
    void rebaseLoadedMaterials(const Scene& previous, Scene& next);

    // Spawn batches of refractive crystal / gem / gold physics spheres
    void spawnCrystalBalls(Scene& scene, const PhysicalCamera& camera, int count, bool rainbowMix, EngineActions& actions);
    void clearBalls(Scene& scene, EngineActions& actions);
    void triggerExplosion(Scene& scene, const PhysicalCamera& camera, EngineActions& actions);

    // Apply Kino mood / material / animated light-study overrides
    void applyAtmosphereMood(Scene& scene, PhysicalCamera& camera, RendererSettings& settings, AtmosphereMood newMood, EngineActions& actions);
    void applyMaterialStudy(Scene& scene, MaterialStudyMode newMode, EngineActions& actions);
    void setLightStudy(Scene& scene, PhysicalCamera& camera, RendererSettings& settings, LightStudyMode newMode, EngineActions& actions);
    void applyManualSunAndFog(Scene& scene, RendererSettings& settings, EngineActions& actions);

    // Restore every modifier cleanly back to the authored scene baseline
    void resetAll(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics, RendererSettings& settings, EngineActions& actions);

    // Per-frame live animation update for active lighting studies & physics modifiers
    bool update(Scene& scene, const PhysicalCamera& camera, PhysicsWorld& physics,
                RendererSettings& settings, f32 dt, EngineActions& actions);

private:
    struct StageRigFrame {
        glm::vec3 center{0.0f, 1.8f, 0.0f};
        glm::vec3 camFwdFlat{0.0f, 0.0f, -1.0f};
        glm::vec3 camRightFlat{1.0f, 0.0f, 0.0f};
        f32 spanX = 6.0f;
        f32 spanZ = 2.6f;
        f32 ceilY = 6.4f;
        f32 powerScale = 1.0f;
    };

    StageRigFrame computeStageRig(const Scene& scene, const PhysicalCamera& camera) const;
    glm::vec3 computeDropOrigin(const Scene& scene, const PhysicalCamera& camera, f32 radiusSpan) const;
    void restoreBaselineMaterials(Scene& scene);
    void restoreBaselineEnvironment(Scene& scene);
    void restoreCleanLookSettings(PhysicalCamera& camera, RendererSettings& settings) const;
    void setStudioSoftboxScale(Scene& scene, f32 emissiveScale);

    bool m_hasBaseline = false;
    bool m_softboxesScaled = false;
    SceneEnvironment m_baseEnv{};
    std::vector<DynamicLightGPU> m_baseDynLights;
    std::vector<MaterialGPU> m_baseMaterials;
    f32 m_studyTime = 0.0f;
    int m_lastFastLightPhase = -1;
};

} // namespace aether
