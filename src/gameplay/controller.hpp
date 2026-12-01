#pragma once

#include <volk.h>
#include <GLFW/glfw3.h>

#include "gameplay/camera.hpp"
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
    bool autofocus = false;
};

class GameplayController {
public:
    bool playMode = false;
    bool droneCursorLocked = false;
    int projectileType = 0; // 0 = Glass, 1 = Gold, 2 = Emissive
    f32 projectileSpeed = 16.0f;
    f32 projectileRadius = 0.26f;
    bool fireRequested = false;
    bool burstRequested = false;
    bool clearProjectilesRequested = false;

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
    bool m_pDown = false;
    bool m_rDown = false;
    bool m_f5Down = false;
    bool m_f12Down = false;
    bool m_lmbDown = false;
    bool m_rmbDown = false;
    bool m_spaceDown = false;
};

} // namespace aether
