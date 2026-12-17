#pragma once

struct SDL_Gamepad;

namespace aether {
struct PadInput {
    bool leftClick{}, combat{}, touch{}, back{}, rear{}, reload{}, accept{}, run{}, enter{}, interact{};
    float right{}, forward{}, yaw{}, pitch{};
    float accelerator{}, brake{};
    bool shiftUp{}, shiftDown{}, toggleManual{};
    float selectorX{}, selectorY{};
    bool aimView{}, wheel{}, stunt{}, map{}, aim{}, fire{}, stickSprint{}, down{};
    bool options{}, jump{}, sprint{}, crouch{}, slide{}, view{}, wave{}, light{}, parkour{};
};

enum class Feedback { None, Jump, Landing, Impact, Pulse };

class Gamepad {
public:
    explicit Gamepad(bool virtualOnly = false) : virtualOnly(virtualOnly) {}
    ~Gamepad();
    Gamepad(const Gamepad&) = delete;
    Gamepad& operator=(const Gamepad&) = delete;

    PadInput poll(bool focused, float dt);
    void play(Feedback event);
    void road(float load, float scrub, float dt);
    void stop();
    const char* name() const;
    bool rumbleAvailable() const;
    float strength = 0.65f;
    float liveGain = 1.f;
    float sensitivity = 1.f;
    bool invertY = false;
private:
    const bool virtualOnly;
    SDL_Gamepad* device = nullptr;
    bool attempted = false, ready = false, armed = false, vibrating = false;
    unsigned previous = 0;
    float retry = 0.f, roadDelay = 0.f;
};
}
