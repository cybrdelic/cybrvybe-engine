#include "gameplay/street_walk.hpp"
#include <algorithm>
#include <cmath>

namespace aether {
bool StreetWalk::begin(const Scene& scene, const PhysicsWorld& world, PhysicalCamera& cam) {
    if (playing) return true;
    auto place = [&](glm::vec3 origin) {
        constexpr glm::vec3 up{0,1,0};
        const auto floor = world.raycast(scene, origin, -up, 12.f, true);
        if (!floor.hit || floor.normal.y < .70f) return false;
        const auto base = floor.point + up * .36f;
        if (world.sweepCamera(scene, base, floor.point + up * 1.46f, .34f).hit) return false;
        for (glm::vec3 d : {glm::vec3(1,0,0), glm::vec3(0,0,1)})
            for (float sign : {-1.f, 1.f})
                if (world.sweepCamera(scene, base, base + d * (.015f * sign), .34f).hit)
                    return false;
        spawn = floor.point;
        return true;
    };
    saved = cam;
    bool usedManifestSpawn = false;
    if (!place(cam.position)) {
        bool found = false;
        if (scene.environment().hasPlayerSpawn) {
            const glm::vec3 sp = scene.environment().playerSpawnPos;
            if (place(sp + glm::vec3(0.f, 2.5f, 0.f))) {
                usedManifestSpawn = true;
                found = true;
            }
        }
        if (!found) {
            for (const auto& preset : scene.environment().cameraPresets) {
                if (!place(preset.position)) continue;
                cam.applyCameraPreset(preset);
                found = true;
                break;
            }
        }
        if (!found && scene.environment().hasPlayerSpawn) {
            const auto floor = world.raycast(scene, scene.environment().playerSpawnPos + glm::vec3(0.f, 3.f, 0.f), glm::vec3(0.f, -1.f, 0.f), 10.f, true);
            spawn = floor.hit ? floor.point : scene.environment().playerSpawnPos;
            usedManifestSpawn = true;
            found = true;
        }
        if (!found) return false;
    }
    // Camera measures from +X. Character heading measures from +Z.
    yaw = usedManifestSpawn ? scene.environment().playerSpawnYawRad : glm::radians(90.f - cam.yawDeg);
    playing = true;
    wasAirborne = wasSliding = wasParkour = false;
    previousSpeed = cooldown = 0;
    cam.setMode(CameraMode::Play);
    cam.rollDeg = cam.lensShiftUpNdc = 0;
    cam.focalLengthMm = cam.sensorHeightMm * .94f;
    cam.markMoved();
    return true;
}

void StreetWalk::end(PhysicalCamera& cam) {
    if (!playing) return;
    cam = saved;
    cam.markMoved();
    playing = false;
}

Feedback StreetWalk::feedback(bool airborne, bool sliding, bool parkour, float speed, float dt) {
    cooldown = std::max(0.f, cooldown - dt);
    Feedback result = Feedback::None;
    if (wasAirborne && !airborne) result = Feedback::Landing;
    else if ((airborne && !wasAirborne) || (parkour && !wasParkour)) result = Feedback::Jump;
    else if ((sliding && !wasSliding) || (previousSpeed-speed > 1.5f && cooldown <= 0.f))
        result = Feedback::Impact;
    if (result != Feedback::None) cooldown = .25f;
    wasAirborne = airborne;
    wasSliding = sliding;
    wasParkour = parkour;
    previousSpeed = speed;
    return result;
}
}
