#pragma once
#include <cstdint>
#include <type_traits>

namespace aether::play {
// No engine objects or owning pointers cross the module boundary. Bump the
// version for semantic changes even when the packet size stays the same.
struct Frame {
    float right, forward, yaw, pitch;
    float lookScale = 1.f;
    float arm = 3.55f, clearance = .115f, walk = 1.48f, sprint = 4.05f;
    std::uint32_t pressed = 0, held = 0, actions = 0;
    float rumble = 1.f;
};
enum Action : std::uint32_t {
    Jump=1, Slide=2, View=4, Parkour=8, Light=16, Wave=32, Sprint=64, Crouch=128
};
static_assert(std::is_trivially_copyable_v<Frame>);
constexpr std::uint32_t abi = (1u << 16) | sizeof(Frame);
using Apply = bool (*)(std::uint32_t, Frame*);
}
