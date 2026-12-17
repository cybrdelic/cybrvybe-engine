// Live C++ gameplay rules. Saving this file triggers a background rebuild in
// Studio. Keep all state in the host and return only value data.
#include "live_rules.hpp"
#include <cmath>

#ifdef AETHER_LIVE_PLAY_MODULE
#define PLAY_EXPORT extern "C" __declspec(dllexport)
#else
#define PLAY_EXPORT static
#endif
PLAY_EXPORT bool streetPlayRules(std::uint32_t abi, aether::play::Frame* frame) {
    using namespace aether::play;
    if (!frame || abi != aether::play::abi) return false;
    auto& f = *frame;
    // A lost input sample should never poison the camera or local motion.
    if (!std::isfinite(f.right) || !std::isfinite(f.forward) ||
        !std::isfinite(f.yaw) || !std::isfinite(f.pitch)) {
        f.right = f.forward = f.yaw = f.pitch = 0.f;
        f.pressed = f.held = 0;
    }
    f.actions = (f.pressed & (Jump | Slide | View | Parkour | Light | Wave))
              | (f.held & (Sprint | Crouch));
    const float length = std::hypot(f.right, f.forward);
    if (length > 1.f) {
        f.right /= length;
        f.forward /= length;
    }
    f.lookScale = 1.18f;
    f.walk = 1.65f;
    f.sprint = 6.35f;
    f.arm = 3.55f;
    f.clearance = .115f;
    f.rumble = 1.f;
    return true;
}
#undef PLAY_EXPORT
