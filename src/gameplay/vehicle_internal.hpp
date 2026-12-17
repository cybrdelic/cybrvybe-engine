#pragma once

#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#include "core/log.hpp"
#include "core/job_system.hpp"
#include "gameplay/vehicle_sim.hpp"
#include "gameplay/trial_store.hpp"
#include "gameplay/vehicle_dynamics.hpp"
#include "gameplay/destruction.hpp"
#include "gameplay/camera.hpp"
#include "scene/gltf_loader.hpp"

#include <algorithm>
#include <cmath>
#include <execution>
#include <filesystem>
#include <fstream>
#include <glm/gtc/matrix_transform.hpp>
#include <string_view>

namespace aether {
namespace veh_detail {

constexpr f32 kG = 9.80665f;
constexpr f32 kRpmPerRadS = 60.0f / 6.28318530718f;
constexpr f32 kSubstepDt = 1.0f / 240.0f;

f32 lookupCurve(const std::vector<std::pair<f32, f32>>& curve, f32 x);
f32 wrapAngle(f32 a);
bool rayBoxIntersect(const glm::vec3& ro, const glm::vec3& rd, const glm::vec3& bmin, const glm::vec3& bmax,
                     f32 maxDist, f32& outT, glm::vec3& outNormal);
VehicleProfile makeVehicleProfile(u8 kind);

bool breakPanel(Scene& scene, DestructionSystem* destruction, Scene::DynamicPropGroup& group,
                bool& broken, glm::vec3 point, glm::vec3 impulse, glm::vec3 velocity);
bool breakSide(Scene& scene, DestructionSystem* destruction, DrivableVehicle& v, bool left,
               glm::vec3 point, glm::vec3 impulse, glm::vec3 velocity);
void dentPanels(Scene& scene, DrivableVehicle& v, glm::vec3 at, glm::vec3 inward, float depth, float radius);

void stressDoor(Scene& scene, DrivableVehicle& v, bool left, float severity,
                glm::vec3 point, glm::vec3 normal, glm::vec3 velocity);
void stressBumper(Scene& scene, DrivableVehicle& v, bool front, float severity,
                  glm::vec3 point, glm::vec3 normal, glm::vec3 velocity);
bool stepReleased(Scene& scene, const PhysicsWorld& physics, DrivableVehicle::Detached& d, float dt);
bool breakCabin(Scene& scene, DestructionSystem* debris, DrivableVehicle& v,
                float severity, glm::vec3 impact, glm::vec3 impulse, glm::vec3 velocity);
void damageCorner(DrivableVehicle& v, glm::vec2 localHit, float sev);
void resolvePairs(std::vector<DrivableVehicle>& cars, WeaponAudioEngine& audio,
                  void (*onDamage)(DrivableVehicle&, glm::vec2, glm::vec2, float, float, void*) = nullptr,
                  void* context = nullptr);
VehicleInput driveRoute(DrivableVehicle& v, const VehicleManager& cars, const RoadCorridor* road, glm::vec3 player, float dt);

} // namespace veh_detail
} // namespace aether
