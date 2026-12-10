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
    SweepingNeonSpots = 3,
    FireflySwarm = 4
};

enum class AtmosphereMood : int {
    SceneDefault = 0,
    GoldenHour = 1,
    CyberNight = 2,
    HeavyGodRays = 3,
    OvercastSoftbox = 4
};

enum class MaterialStudyMode : int {
    AuthoredPBR = 0,
    ClayWhiteGI = 1,
    ChromeMirror = 2,
    BrushedGold = 3,
    WetObsidian = 4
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

    // Call whenever a scene is loaded or reset to snapshot its authored baseline
    void onSceneLoaded(const Scene& scene, PhysicsWorld& physics);

    // Spawn batches of refractive crystal / gem / gold physics spheres
    void spawnCrystalBalls(Scene& scene, const PhysicalCamera& camera, int count, bool rainbowMix, EngineActions& actions);
    void clearBalls(Scene& scene, EngineActions& actions);
    void triggerExplosion(Scene& scene, const PhysicalCamera& camera, EngineActions& actions);

    // Apply mood / material look-dev overrides
    void applyAtmosphereMood(Scene& scene, RendererSettings& settings, AtmosphereMood newMood, EngineActions& actions);
    void applyMaterialStudy(Scene& scene, MaterialStudyMode newMode, EngineActions& actions);
    void setLightStudy(Scene& scene, RendererSettings& settings, LightStudyMode newMode, EngineActions& actions);
    void applyManualSunAndFog(Scene& scene, RendererSettings& settings, EngineActions& actions);

    // Restore every modifier cleanly back to the authored scene baseline
    void resetAll(Scene& scene, PhysicsWorld& physics, RendererSettings& settings, EngineActions& actions);

    // Per-frame live animation update for active lighting studies & physics modifiers
    bool update(Scene& scene, const PhysicalCamera& camera, PhysicsWorld& physics,
                RendererSettings& settings, f32 dt, EngineActions& actions);

private:
    glm::vec3 computeDropOrigin(const Scene& scene, const PhysicalCamera& camera, f32 radiusSpan) const;
    void restoreBaselineMaterials(Scene& scene);
    void restoreBaselineEnvironment(Scene& scene);

    bool m_hasBaseline = false;
    SceneEnvironment m_baseEnv{};
    std::vector<DynamicLightGPU> m_baseDynLights;
    std::vector<MaterialGPU> m_baseMaterials;
    f32 m_studyTime = 0.0f;
    int m_lastFastLightPhase = -1;
};

} // namespace aether
