#pragma once

#include "core/types.hpp"
#include "scene/scene.hpp"

#include <glm/glm.hpp>
#include <functional>
#include <string>

struct GLFWwindow;

namespace aether {

class PhysicsWorld;
class Renderer;

ShowcaseSceneId parseSceneArg(const std::string& s);
bool parseVec3(const std::string& s, glm::vec3& out);
void showGuiError(const char* msg);
const char* showcaseTitle(ShowcaseSceneId id);
void drawLoadingOverlay(const std::string& sceneTitle, const std::string& statusLabel,
                        f32 progress, u32 texDone, u32 texTotal, f64 elapsedSec);
void loadSceneAsyncWithSplash(GLFWwindow* window, Renderer& renderer, Scene& scene,
                              const std::string& title, std::function<void()> loadFn);
void settleScenePhysicsIfDynamic(Scene& sc, PhysicsWorld& phys, int steps = 48);

} // namespace aether
