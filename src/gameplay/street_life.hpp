#pragma once

#include "core/types.hpp"
#include "ecs/ecs.hpp"
#include <glm/glm.hpp>
#include <vector>

namespace aether {

class PhysicsWorld;
class Scene;
class VehicleManager;

struct StreetLife {
    struct Resident {
        u32 id, walk, idle, wave;
        glm::vec3 pos;
        float home, side, scale, yaw = 0, speed = 0, pause = 0, cooldown = 0, alarm = 0, stuck = 0;
        int dir = 1;
        float reaction = 0, sideBend = 0, animAccumDt = 0;
        bool settledIdle = false;
        std::vector<Entity> skinEntities;
        std::vector<Entity> animEntities;
    };

    std::vector<Resident> residents;
    int lastReport = 0;
    float hour = 12.0f;

    bool contact(glm::vec3 origin, glm::vec3 direction, float& limit);
    void alert(glm::vec3 source);
    void show(Scene& s, bool visible);
    static void place(Scene& s, Resident& a, bool prev);
    void start(Scene& s, const PhysicsWorld& physics, u32 player);
    void tick(Scene& s, const PhysicsWorld& physics, VehicleManager& cars, glm::vec3 player, float dt);
};

} // namespace aether
