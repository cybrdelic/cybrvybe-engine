#pragma once

#include "core/engine_config.hpp"
#include "gameplay/character_controller.hpp"
#include "gameplay/destruction.hpp"
#include "gameplay/vehicle_sim.hpp"
#include "gameplay/street_life.hpp"
#include "scene/wind_breeze.hpp"
#include "core/log.hpp"

#include <algorithm>
#include <cmath>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

namespace aether {
namespace char_detail {

inline f32 wrapAnglePi(f32 a) {
    while (a >  glm::pi<f32>()) a -= glm::two_pi<f32>();
    while (a < -glm::pi<f32>()) a += glm::two_pi<f32>();
    return a;
}

inline glm::mat3 orthonormalMat3(const glm::mat4& m) {
    glm::vec3 c0(m[0]), c1(m[1]), c2(m[2]);
    f32 l0 = glm::length(c0), l1 = glm::length(c1), l2 = glm::length(c2);
    if (l0 > 1e-6f) c0 /= l0;
    if (l1 > 1e-6f) c1 /= l1;
    if (l2 > 1e-6f) c2 /= l2;
    return glm::mat3(c0, c1, c2);
}

struct SnapContinuityState {
    bool hasJointPrev2[128]{};
    glm::quat jointPrev2[128]{};
    bool hasCamVel = false;
    glm::vec3 camVel{0.0f};
    bool hasPrevHeadAnchor = false;
    glm::vec3 prevHeadAnchor{0.0f};
    f32 camDodgeYaw = 0.0f;
    f32 camDodgeHoldTimer = 0.0f;
    f32 camDodgeHoldVal = 0.0f;
    f32 camPullHoldTimer = 0.0f;
    f32 camPullHoldDist = 6.0f;
    bool hasRifleRotPrev = false;
    glm::quat rifleRotPrev{1.0f, 0.0f, 0.0f, 0.0f};
    bool hasRifleRelPrev = false, hasRifleRelVelPrev = false;
    glm::vec3 rifleRelPrev{0.0f}, rifleRelVelPrev{0.0f};
    bool hasPistolRotPrev = false;
    glm::quat pistolRotPrev{1.0f, 0.0f, 0.0f, 0.0f};
    bool hasPistolRelPrev = false, hasPistolRelVelPrev = false;
    glm::vec3 pistolRelPrev{0.0f}, pistolRelVelPrev{0.0f};
    void reset() { *this = SnapContinuityState{}; }
};

extern SnapContinuityState g_snapState;

} // namespace char_detail
} // namespace aether
