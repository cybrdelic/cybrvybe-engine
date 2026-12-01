#pragma once

#include "gameplay/camera.hpp"
#include "gameplay/controller.hpp"
#include "physics/physics.hpp"
#include "renderer/renderer.hpp"
#include "scene/scene.hpp"

namespace aether {

class StudioUI {
public:
    bool visible = true;
    int selectedMaterialIdx = 0;

    void draw(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
              Renderer& renderer, RendererSettings& settings,
              GameplayController& controller, f32 fps, EngineActions& actions);
};

} // namespace aether
