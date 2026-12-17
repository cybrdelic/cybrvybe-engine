#pragma once

#include <cstdint>
#include <memory>

namespace aether {

// Self-contained procedural 48 kHz polyphonic firearm, collision & vehicle audio engine.
// OS audio backend (WinMM) and DSP synthesis are isolated in weapon_audio.cpp (zero <windows.h> header leak).
class WeaponAudioEngine {
public:
    enum class SoundId : uint8_t {
        Carbine0 = 0,
        Carbine1,
        Carbine2,
        Carbine3,
        Shotgun0,
        Shotgun1,
        Pistol0,
        Pistol1,
        Pistol2,
        ImpactHard,
        DryFire,
        ReloadStart,
        ReloadSeat,
        ReloadBolt,
        DoorHinge,
        DoorSlide,
        DoorBreach,
        GlassShatter,
        MetalRicochet,
        WoodSplinter,
        ConcreteSpall,
        TirePop,
        CarDoorOpen,
        CarDoorClose,
        CarCrashLight,
        CarCrashHeavy,
        CarStarter,
        SuspClunk,
        CarHorn,
        DebrisClatter,
        RebarClang,
        PipeHiss,
        TimberGroan,
        FootHard, FootGrass, FootWood, FootMetal, FootSand, FootWet, FootRug, FootGravel,
        Count = FootHard + 32
    };

    // Live Ray-Traced Vehicle Acoustics packet (updated at 50-60 Hz from 16 acoustic rays cast against Isla Vista BVH)
    struct VehicleAudioState {
        bool active = false;
        uint8_t vehicleKind = 0; // 0 = Supra 2JZ-GTE I6 Twin-Turbo, 1 = RAV4 2AZ-FE I4, 2 = Willys Go-Devil Flathead I4
        float rpm = 800.0f;
        float pitchRatio = 1.f;
        float throttle = 0.0f;
        float load = 0.15f;
        float turboBoost = 0.0f;      // 0..1.25 bar (Supra)
        float bovPulse = 0.0f;        // blow-off valve flutter pulse 0..1
        float speedMps = 0.0f;
        float gearMeshHz = 0, wetRoad = 0;
        float tireSlip = 0.0f;        // 0..1 combined slip screech
        float suspVel = 0.0f;         // sum abs suspension damper velocity (m/s)
        float suspLoadDelta = 0.0f;   // rapid road roughness / curb thump energy
        float roadRoughness = 0.1f;   // 0=smooth asphalt, 1=curb/grass/gravel
        float exhaustPop = 0.0f;      // overrun backfire crackle 0..1
        float cabinInside = 0.0f;     // 0=outside chase/walk, 1=inside closed cabin
        float doorOpen01 = 0.0f;      // 0=closed, 1=open (opens up cabin low-pass)
        float stereoPan = 0.0f;       // -1=left, +1=right (for external car source)
        float distAtten = 1.0f;       // 0..1 distance attenuation
        float tapDelaySec[4] = {0.018f, 0.036f, 0.058f, 0.095f};
        float tapGainL[4]    = {0.14f,  0.08f,  0.06f,  0.04f};
        float tapGainR[4]    = {0.08f,  0.14f,  0.06f,  0.04f};
        float tapDamp[4]     = {0.35f,  0.30f,  0.22f,  0.15f};
        float enclosureWet   = 0.25f;
    };

    WeaponAudioEngine();
    WeaponAudioEngine(const WeaponAudioEngine&) = delete;
    WeaponAudioEngine& operator=(const WeaponAudioEngine&) = delete;
    ~WeaponAudioEngine();

    void setMuted(bool muted);
    bool isMuted() const;

    void playShot(uint8_t weaponType);
    void playImpact(float distMeters, float stereoPan = 0.0f);
    void playDryFire();
    void playCarHorn(uint8_t vehicleKind);
    void playReloadCue(int stage);
    void playDoorHinge(bool opening);
    void playDoorSlide(bool opening);
    void playDoorBreach();
    void playGlassShatter(float distMeters = 2.0f, float stereoPan = 0.0f);
    void playMaterialImpact(uint8_t matKind, float distMeters, float stereoPan = 0.0f);
    void playCarDoor(bool opening);
    void playCarStarter(uint8_t kind);
    void playCarCrash(float severity01);
    void playFootstep(unsigned surface, float weight, bool left);
    void playSuspClunk(float intensity01);
    void playDebrisBounce(uint8_t category, float speedMps, float distMeters, float stereoPan = 0.0f);
    void playRebarClang(float intensity01, float distMeters, float stereoPan = 0.0f);
    void playPipeHiss(float intensity01, float distMeters, float stereoPan = 0.0f);
    void playTimberGroan(float intensity01, float distMeters, float stereoPan = 0.0f);

    void updateVehicleAudio(const VehicleAudioState& st);
    void clearVehicleAudio();
    void shutdown();

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace aether
