#pragma once

#include <volk.h>
#include <GLFW/glfw3.h>

#include "gameplay/camera.hpp"
#include "gameplay/character_controller.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

namespace aether {

struct EngineActions {
    bool switchScene = false;
    ShowcaseSceneId targetScene = ShowcaseSceneId::Courtyard;
    bool reloadShaders = false;
    bool captureScreenshot = false;
    bool resetScene = false;
    bool sceneMutated = false;
    bool sceneGeometryAdded = false;
    bool toggleFlashlight = false;
    bool togglePlayCharacter = false;
    bool exitPlayMode = false;
    bool setCameraMode = false;
    CameraMode targetCameraMode = CameraMode::Orbit;
    int applyPresetIdx = -1;
    int setRenderMode = -1;   // -1 = unchanged, 0 = Reference, 1 = Real-Time
    int setUpscalerMode = -1; // -1 = unchanged, 0 = NativeTSR, 1 = DLSS_SR, 2 = DLSS_RR
    int setFrameGen = -1;     // -1 = unchanged, 0 = off, 1 = on
    int setDrsEnabled = -1;   // -1 = unchanged, 0 = off, 1 = on
    f32 setTargetFps = -1.0f;
    int setReflexMode = -1;   // -1 = unchanged, 0 = Off, 1 = On, 2 = On + Boost
    int setMaxFps = -1;       // -1 = unchanged, >= 0 = FPS cap (0 = uncapped)
    f32 setRenderScale = -1.0f;
    bool autofocus = false;
};

class GameplayController {
public:
    bool playMode = false;
    bool droneCursorLocked = false;
    PlayableCharacterController character;
    int projectileType = 0; // 0 = Glass, 1 = Gold, 2 = Emissive
    f32 projectileSpeed = 16.0f;
    f32 projectileRadius = 0.26f;
    bool fireRequested = false;
    bool burstRequested = false;
    bool clearProjectilesRequested = false;
    bool castFireballRequested = false;
    bool castFlameJetRequested = false;
    bool castFireNovaRequested = false;
    bool castFireVortexRequested = false;
    bool blockViewportLmbOrbit = false;
    bool blockViewportWheelZoom = false;

    void enterPlayMode(GLFWwindow* window, PhysicalCamera& cam, Scene& scene, EngineActions& actions);
    void exitPlayMode(GLFWwindow* window, PhysicalCamera& cam);
    void launchProjectile(const PhysicalCamera& cam, Scene& scene, EngineActions& actions, f32 spreadX = 0.0f, f32 spreadY = 0.0f);

    void update(GLFWwindow* window, PhysicalCamera& cam, Scene& scene, PhysicsWorld& physics,
                f32 dt, EngineActions& actions);

private:
    bool m_firstMouse = true;
    double m_lastMouseX = 0.0;
    double m_lastMouseY = 0.0;
    bool m_tabDown = false;
    bool m_escDown = false;
    bool m_f1Down = false;
    bool m_f2Down = false;
    bool m_f3Down = false;
    bool m_cDown = false;
    bool m_fDown = false;
    bool m_gDown = false;
    bool m_eDown = false;
    bool m_vDown = false;
    bool m_jDown = false;
    bool m_kDown = false;
    bool m_tDown = false;
    bool m_zDown = false;
    bool m_qDown = false;
    bool m_pDown = false;
    bool m_rDown = false;
    bool m_1Down = false;
    bool m_2Down = false;
    bool m_3Down = false;
    bool m_4Down = false;
    bool m_bDown = false;
    bool m_qDown = false;
    bool m_xDown = false;
    bool m_zDown = false;
    bool m_f5Down = false;
    bool m_f12Down = false;
    bool m_lmbDown = false;
    bool m_rmbDown = false;
    bool m_spaceDown = false;
    bool m_ctrlDown = false;
    bool m_xDown = false;
    bool m_bDown = false;
};

} // namespace aether
