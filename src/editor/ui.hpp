#pragma once

#include "editor/scene_modifiers.hpp"
#include "gameplay/camera.hpp"
#include "gameplay/controller.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/scene.hpp"

namespace aether {

class StudioUI {
public:
    bool visible = true;
    bool debugMode = false;
    int activeCameraPreset = 0;
    ShowcaseSceneId lastPresetScene = ShowcaseSceneId::Courtyard;

    void draw(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
              Renderer& renderer, RendererSettings& settings,
              GameplayController& controller, SceneModifiers& modifiers,
              f32 fps, EngineActions& actions);
};

} // namespace aether
