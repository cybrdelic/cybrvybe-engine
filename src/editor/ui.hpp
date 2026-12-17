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
    int tool = 0;
    bool inspectorOpen = false;
    bool rightDock = false;
    bool fullPlayGuide = false;
    bool revealPreset = true;
    float previousViewHeight = 0;
    bool showPlayHints = true;
    char viewSearch[96]{};
    char assetSearch[96]{};
    int activeCameraPreset = 0;
    ShowcaseSceneId lastPresetScene = ShowcaseSceneId::Courtyard;

    // Asset Spawner & Interactive 3D Placement UX state
    int selectedCatalogAsset = 0;
    int selectedPlacedAsset = -1;
    bool placeOnViewportClick = false;
    bool viewportDragMoveMode = false;
    bool isDraggingPlacedAsset = false;
    bool alignToSurfaceNormal = false;
    f32 placementVerticalOffset = 0.0f;
    f32 spawnScale = 1.0f;
    char customGltfPath[512] = "";
    std::string spawnerStatusMsg{};

    void draw(Scene& scene, PhysicalCamera& camera, PhysicsWorld& physics,
              Renderer& renderer, RendererSettings& settings,
              GameplayController& controller, SceneModifiers& modifiers,
              f32 fps, EngineActions& actions);
};

} // namespace aether
