#pragma once
#include <glm/glm.hpp>
#include <algorithm>
#include <cmath>

namespace aether {
// Distance to the remaining leaf in collider space. A shattered pane
// removes the central rectangle while leaving the perimeter solid.
inline float leafDistance(glm::vec3 center,glm::vec3 half,glm::vec2 opening,bool broken) {
    const auto p=glm::abs(center);
    const auto outside=glm::max(p-half,glm::vec3(0));
    if(!broken || opening.x<=0 || opening.y<=0 ||
       p.x>=opening.x || p.y>=opening.y) return glm::length(outside);
    const float edge=std::min(opening.x-p.x,opening.y-p.y);
    return std::hypot(edge,outside.z);
}
}
