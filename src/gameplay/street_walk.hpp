#pragma once
#include "gameplay/camera.hpp"
#include "gameplay/gamepad.hpp"
#include "physics/physics.hpp"

namespace aether {
// Play-session state only. The existing character owns motion and the camera rig.
class StreetWalk {
public:
    bool begin(const Scene&, const PhysicsWorld&, PhysicalCamera&);
    void end(PhysicalCamera&);
    bool active() const { return playing; }
    glm::vec3 spawn{};
    float yaw = 0;
    Feedback feedback(bool airborne, bool sliding, bool parkour, float speed, float dt);
private:
    PhysicalCamera saved;
    bool playing = false, wasAirborne = false, wasSliding = false, wasParkour = false;
    float previousSpeed = 0, cooldown = 0;
};
}
