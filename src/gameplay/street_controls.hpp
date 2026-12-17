#pragma once
#include "gamepad.hpp"
#include <algorithm>
#include <cmath>

namespace aether {
// Resolve the generic pad layout before synthetic action probes or menu navigation.
inline PadInput streetBindings(const PadInput& raw, bool driving, bool armed) {
    PadInput p = raw;
    p.accept = raw.jump;             // Cross edge in menus
    p.enter = raw.view;              // Triangle
    p.view = raw.touch || raw.back;
    p.map = false;
    p.run = !driving && raw.stickSprint;
    p.sprint = false;
    p.interact = !driving && raw.toggleManual; // D-pad right
    p.reload = !driving && armed && raw.aim && raw.wave;
    p.jump = !driving && raw.jump;
    p.combat = !driving && raw.wave && !p.reload;
    p.wave = false;
    if (driving) {
        p.shiftUp = raw.wave;        // Square
        p.toggleManual = raw.jump;
        p.light = raw.toggleManual;
        p.interact = raw.light;      // D-pad up, AWD lock
    }
    return p;
}

struct StreetGait {
    float heldTime{}, autoTime{};
    bool running{};
    bool autoRun{};
    struct Intent { bool run, sprint; };
    Intent update(float dt, float magnitude, bool held, bool tap, bool assist, bool walk) {
        if (walk) { *this = {}; return {}; }
        dt = std::clamp(dt, 0.f, .1f);
        if (magnitude < .05f) { *this = {}; running = tap || held; return {}; }
        running = running || tap || held;
        heldTime = held ? heldTime+dt : 0.f;
        // Hysteresis keeps a noisy stick from alternating gaits.
        autoRun = assist && magnitude >= (autoRun ? .65f : .82f);
        autoTime = autoRun ? std::min(.62f, autoTime + dt) : 0.f;
        return {running || autoRun, heldTime >= .18f || autoTime >= .62f};
    }
};
}
