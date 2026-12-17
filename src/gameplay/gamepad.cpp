#include "gameplay/gamepad.hpp"

#ifdef AETHER_SDL_PAD
#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>

namespace aether {
namespace {
struct Stick { float x, y; };

Stick stick(SDL_Gamepad* pad, SDL_GamepadAxis x, SDL_GamepadAxis y, float dead, bool look) {
    const float u = SDL_GetGamepadAxis(pad, x) / 32768.f;
    const float v = SDL_GetGamepadAxis(pad, y) / 32768.f;
    const float length = std::hypot(u, v);
    if (length <= dead) return {};
    float gain = std::min(1.f, (length - dead) / (.97f - dead));
    if (look) gain *= .25f + .75f * gain;
    return {u * gain / length, v * gain / length};
}
}

Gamepad::~Gamepad() {
    stop();
    if (device) SDL_CloseGamepad(device);
    if (ready) SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
}

PadInput Gamepad::poll(bool focused, float dt) {
    if (!attempted) {
        attempted = true;
        SDL_SetHint(SDL_HINT_JOYSTICK_HIDAPI_PS5, "1");
        SDL_SetHint(SDL_HINT_JOYSTICK_ENHANCED_REPORTS, "auto");
        // No SDL window. GLFW focus gates input and feedback below.
        SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
        ready = SDL_InitSubSystem(SDL_INIT_GAMEPAD);
    }
    if (!ready) return {};
    if (device) {
        SDL_PumpEvents();
        SDL_FlushEvents(SDL_EVENT_JOYSTICK_AXIS_MOTION, SDL_EVENT_GAMEPAD_STEAM_HANDLE_UPDATED);
        if (!SDL_GamepadConnected(device)) {
            SDL_CloseGamepad(device);
            device = nullptr;
            vibrating = armed = false;
            retry = 0.f;
        }
    }
    if (!device && (retry -= dt) <= 0.f) {
        retry = .5f;
        SDL_PumpEvents();
        SDL_FlushEvents(SDL_EVENT_JOYSTICK_AXIS_MOTION, SDL_EVENT_GAMEPAD_STEAM_HANDLE_UPDATED);
        int count = 0;
        auto ids = SDL_GetGamepads(&count);
        // Prefer a native PS5 pad when several devices are present.
        for (int pass = 0; pass < 2 && !device; ++pass) {
            for (int i = 0; i < count && !device; ++i) {
                if (virtualOnly && !SDL_IsJoystickVirtual(ids[i])) continue;
                if (pass || SDL_GetGamepadTypeForID(ids[i]) == SDL_GAMEPAD_TYPE_PS5)
                    device = SDL_OpenGamepad(ids[i]);
            }
        }
        SDL_free(ids);
    }
    if (!focused || !device) {
        stop();
        armed = false;
        return {};
    }
    auto held = [&](SDL_GamepadButton b) { return SDL_GetGamepadButton(device, b); };
    unsigned current = 0;
    auto pressed = [&](SDL_GamepadButton b) {
        const unsigned bit = 1u << b;
        if (held(b)) current |= bit;
        return armed && (current & bit) && !(previous & bit);
    };
    PadInput input;
    input.shiftUp = pressed(SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
    input.shiftDown = pressed(SDL_GAMEPAD_BUTTON_LEFT_SHOULDER);
    input.toggleManual = pressed(SDL_GAMEPAD_BUTTON_DPAD_RIGHT);
    input.options = pressed(SDL_GAMEPAD_BUTTON_START);
    input.jump = pressed(SDL_GAMEPAD_BUTTON_SOUTH);
    input.slide = pressed(SDL_GAMEPAD_BUTTON_EAST);
    input.aimView = pressed(SDL_GAMEPAD_BUTTON_RIGHT_STICK);
    input.view = pressed(SDL_GAMEPAD_BUTTON_NORTH);
    input.wave = pressed(SDL_GAMEPAD_BUTTON_WEST);
    input.parkour = pressed(SDL_GAMEPAD_BUTTON_DPAD_LEFT);
    input.light = pressed(SDL_GAMEPAD_BUTTON_DPAD_UP);
    input.crouch = held(SDL_GAMEPAD_BUTTON_EAST);
    input.leftClick = pressed(SDL_GAMEPAD_BUTTON_LEFT_STICK);
    input.stickSprint = held(SDL_GAMEPAD_BUTTON_LEFT_STICK);
    auto pedal = [&](SDL_GamepadAxis axis) {
        return std::clamp((SDL_GetGamepadAxis(device, axis) / 32767.f - .04f) / .96f, 0.f, 1.f);
    };
    input.accelerator = pedal(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER);
    input.brake = pedal(SDL_GAMEPAD_AXIS_LEFT_TRIGGER);
    input.fire = SDL_GetGamepadAxis(device, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER) > 10000;
    input.aim = SDL_GetGamepadAxis(device, SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > 10000;
    input.sprint = input.stickSprint || input.fire;
    input.stunt = held(SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER);
    input.wheel = held(SDL_GAMEPAD_BUTTON_LEFT_SHOULDER);
    input.down = pressed(SDL_GAMEPAD_BUTTON_DPAD_DOWN);
    input.rear = held(SDL_GAMEPAD_BUTTON_RIGHT_STICK);
    input.touch = pressed(SDL_GAMEPAD_BUTTON_TOUCHPAD);
    input.back = pressed(SDL_GAMEPAD_BUTTON_BACK);
    input.map = input.touch || input.back;
    previous = current;
    armed = true;
    auto move = stick(device, SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, .15f, false);
    auto look = stick(device, SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY, .12f, true);
    input.right = move.x;
    input.forward = -move.y;
    const float time = std::clamp(dt, 0.f, .05f) * sensitivity;
    input.selectorX = look.x;
    input.selectorY = look.y;
    input.yaw = look.x * 175.f * time;
    input.pitch = look.y * (invertY ? -120.f : 120.f) * time;
    return input;
}

const char* Gamepad::name() const {
    return device ? SDL_GetGamepadName(device) : nullptr;
}

bool Gamepad::rumbleAvailable() const {
    return device && SDL_GetBooleanProperty(SDL_GetGamepadProperties(device),
        SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false);
}

void Gamepad::stop() {
    if (vibrating && device) SDL_RumbleGamepad(device, 0, 0, 0);
    vibrating = false;
}

void Gamepad::road(float load, float scrub, float dt) {
    roadDelay = std::max(0.f,roadDelay-dt);
    if (!armed || roadDelay>0.f || !rumbleAvailable()) return;
    roadDelay=.032f;
    const float gain=std::clamp(strength*liveGain,0.f,1.f);
    const float low=std::clamp(load*1.6f-.06f,0.f,1.f)*gain;
    const float high=std::clamp(scrub,0.f,1.f)*gain;
    if(low+high<.015f) return;
    vibrating=SDL_RumbleGamepad(device,Uint16(46000*low),Uint16(23000*high),65);
}

void Gamepad::play(Feedback event) {
    if (!armed || event == Feedback::None || !rumbleAvailable() || strength <= 0) return;
    const float gain = std::clamp(strength * liveGain, 0.f, 1.f);
    auto pulse = [&](int low, int high, int ms) {
        vibrating = SDL_RumbleGamepad(device, Uint16(low * gain), Uint16(high * gain), ms);
    };
    switch (event) {
        case Feedback::Pulse:   pulse(8000, 19000, 38); break;
        case Feedback::Jump:    pulse(4500, 14000, 45); break;
        case Feedback::Landing: pulse(39000, 17000, 105); break;
        case Feedback::Impact:  pulse(23500, 31000, 75); break;
        default: break;
    }
}
}
#else
namespace aether {
Gamepad::~Gamepad() = default;
PadInput Gamepad::poll(bool, float) { return {}; }
void Gamepad::play(Feedback) {}
void Gamepad::road(float,float,float) {}
void Gamepad::stop() {}
const char* Gamepad::name() const { return nullptr; }
bool Gamepad::rumbleAvailable() const { return false; }
}
#endif
