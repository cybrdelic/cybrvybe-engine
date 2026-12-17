#include "gameplay/weapon_audio.hpp"
#include "core/engine_config.hpp"
#include "gameplay/vehicle_dynamics.hpp"
#include "gameplay/engine_audio.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#pragma comment(lib, "winmm.lib")
#endif

namespace aether {

struct WeaponAudioEngine::Impl {
    using SoundId = WeaponAudioEngine::SoundId;
    using VehicleAudioState = WeaponAudioEngine::VehicleAudioState;

    Impl() {
        for (auto& us : m_lastTriggerUs) us.store(0ull, std::memory_order_relaxed);
        m_vehSlots[0] = VehicleAudioState{};
        m_vehSlots[1] = VehicleAudioState{};
        m_vehSlots[2] = VehicleAudioState{};
    }
        
    ~Impl() { shutdown(); }

    void setMuted(bool muted) {
        m_muted.store(muted, std::memory_order_relaxed);
    }

    bool isMuted() const {
        return m_muted.load(std::memory_order_relaxed);
    }

    void playShot(uint8_t weaponType) {
        if (isMuted() || !ensureReady()) return;
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        if (weaponType == 2u) {
            trigger(static_cast<SoundId>(static_cast<uint8_t>(SoundId::Shotgun0) + (s % 2u)), 1.00f, 0.98f + 0.02f * float(s % 3u), 0.0f, 0.0f);
        } else if (weaponType == 3u) {
            trigger(static_cast<SoundId>(static_cast<uint8_t>(SoundId::Pistol0) + (s % 3u)), 0.88f, 0.97f + 0.03f * float(s % 3u), 0.0f, 0.0f);
        } else {
            trigger(static_cast<SoundId>(static_cast<uint8_t>(SoundId::Carbine0) + (s % 4u)), 0.92f, 0.97f + 0.02f * float(s % 4u), 0.0f, 0.0f);
        }
    }

    void playImpact(float distMeters, float stereoPan = 0.0f) {
        if (isMuted() || !ensureReady()) return;
        const float delaySec = std::clamp(distMeters / 343.0f, 0.006f, 0.35f);
        const float gain = std::clamp(0.62f / (1.0f + distMeters * 0.045f), 0.14f, 0.58f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        trigger(SoundId::ImpactHard, gain, 0.90f + 0.07f * float(s % 4u), delaySec, stereoPan);
    }

    void playDryFire() {
        if (isMuted() || !ensureReady()) return;
        trigger(SoundId::DryFire, 0.72f, 1.0f, 0.0f, 0.0f);
    }

    void playCarHorn(uint8_t vehicleKind) {
        if (isMuted() || !ensureReady()) return;
        const float pitch = (vehicleKind == 2u) ? 0.84f : ((vehicleKind == 0u) ? 1.06f : 0.98f);
        trigger(SoundId::CarHorn, 0.72f, pitch, 0.0f, 0.0f);
    }

    void playReloadCue(int stage) {
        if (isMuted() || !ensureReady()) return;
        if (stage == 0) trigger(SoundId::ReloadStart, 0.72f, 1.0f, 0.0f, 0.0f);
        else if (stage == 1) trigger(SoundId::ReloadSeat, 0.80f, 1.0f, 0.0f, 0.0f);
        else trigger(SoundId::ReloadBolt, 0.85f, 1.0f, 0.0f, 0.0f);
    }

    void playDoorHinge(bool opening) {
        if (isMuted() || !ensureReady()) return;
        trigger(SoundId::DoorHinge, 0.78f, opening ? 1.04f : 0.92f, 0.0f, 0.0f);
    }

    void playDoorSlide(bool opening) {
        if (isMuted() || !ensureReady()) return;
        trigger(SoundId::DoorSlide, 0.74f, opening ? 1.05f : 0.94f, 0.0f, 0.0f);
    }

    void playDoorBreach() {
        if (isMuted() || !ensureReady()) return;
        trigger(SoundId::DoorBreach, 0.95f, 1.0f, 0.0f, 0.0f);
    }

    void playGlassShatter(float distMeters = 2.0f, float stereoPan = 0.0f) {
        if (isMuted() || !ensureReady()) return;
        const float d = std::clamp(distMeters / 343.0f, 0.0f, 0.25f);
        const float g = std::clamp(0.92f / (1.0f + distMeters * 0.05f), 0.18f, 0.92f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        trigger(SoundId::GlassShatter, g, 0.94f + 0.06f * float(s % 3u), d, stereoPan);
    }

    void playMaterialImpact(uint8_t matKind, float distMeters, float stereoPan = 0.0f) {
        if (isMuted() || !ensureReady()) return;
        const float d = std::clamp(distMeters / 343.0f, 0.004f, 0.30f);
        const float g = std::clamp(0.74f / (1.0f + distMeters * 0.045f), 0.14f, 0.72f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        const float pitch = 0.92f + 0.05f * float(s % 4u);
        if (matKind == 1u)      trigger(SoundId::GlassShatter,  g * 1.15f, pitch, d, stereoPan);
        else if (matKind == 2u) trigger(SoundId::MetalRicochet, g * 0.95f, pitch, d, stereoPan);
        else if (matKind == 3u) trigger(SoundId::WoodSplinter,  g * 0.92f, pitch, d, stereoPan);
        else if (matKind == 4u) trigger(SoundId::TirePop,       g * 1.05f, pitch, d, stereoPan);
        else                    trigger(SoundId::ConcreteSpall, g * 0.88f, pitch, d, stereoPan);
    }

    void playCarDoor(bool opening) {
        if (isMuted() || !ensureReady()) return;
        trigger(opening ? SoundId::CarDoorOpen : SoundId::CarDoorClose, 0.82f, 1.0f, 0.0f, 0.0f);
    }

    void playCarStarter(uint8_t kind) {
        if (isMuted() || !ensureReady()) return;
        trigger(SoundId::CarStarter, 0.80f, kind == 2u ? 0.82f : (kind == 0u ? 1.10f : 1.0f), 0.0f, 0.0f);
    }

    void playCarCrash(float severity01) {
        if (isMuted() || !ensureReady()) return;
        const float sev = std::clamp(severity01, 0.1f, 1.0f);
        if (sev > 0.45f) {
            trigger(SoundId::CarCrashHeavy, 0.55f + 0.45f * sev, 0.94f + 0.10f * (1.0f - sev), 0.0f, 0.0f);
        } else {
            trigger(SoundId::CarCrashLight, 0.45f + 0.40f * sev, 0.96f, 0.0f, 0.0f);
        }
    }

    void playFootstep(unsigned surface, float weight, bool left) {
        if (isMuted() || !ensureReady()) return;
        const unsigned seq=m_seq.fetch_add(1u,std::memory_order_relaxed);
        const auto id=static_cast<SoundId>(static_cast<unsigned>(SoundId::FootHard)
                                      +std::min(surface,7u)+8u*((seq^(seq>>3))&3u));
        trigger(id,std::clamp(weight,.08f,.62f),.966f+.011f*(seq%7),0.f,left?-.13f:.13f);
    }

    void playSuspClunk(float intensity01) {
        if (isMuted() || !ensureReady()) return;
        const float g = std::clamp(0.28f + 0.52f * intensity01, 0.22f, 0.78f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        trigger(SoundId::SuspClunk, g, 0.90f + 0.07f * float(s % 3u), 0.0f, 0.0f);
    }

    // Velocity-scaled Jolt rigid-debris bounce / clatter / glass tinkle audio (throttled cleanly inside trigger())
    void playDebrisBounce(uint8_t category, float speedMps, float distMeters, float stereoPan = 0.0f) {
        if (isMuted() || speedMps < 0.85f || distMeters > 34.0f || !ensureReady()) return;
        const float vel01 = std::clamp((speedMps - 0.85f) / 6.5f, 0.08f, 1.0f);
        const float atten = 1.0f / (1.0f + distMeters * 0.09f);
        const float g = std::clamp(vel01 * atten * 0.58f, 0.05f, 0.58f);
        const float d = std::clamp(distMeters / 343.0f, 0.0f, 0.18f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        const float pitch = 0.86f + 0.08f * float(s % 5u);
        if (category == 4u)      trigger(SoundId::GlassShatter,  g * 0.52f, pitch * 1.18f, d, stereoPan);
        else if (category == 3u) trigger(SoundId::WoodSplinter,  g * 0.62f, pitch * 1.05f, d, stereoPan);
        else                     trigger(SoundId::DebrisClatter, g * 0.95f, pitch, d, stereoPan);
    }

    // Resonant #5 steel rebar strike / bend twang
    void playRebarClang(float intensity01, float distMeters, float stereoPan = 0.0f) {
        if (isMuted() || distMeters > 45.0f || !ensureReady()) return;
        const float atten = 1.0f / (1.0f + distMeters * 0.06f);
        const float g = std::clamp((0.28f + 0.62f * intensity01) * atten, 0.08f, 0.82f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        trigger(SoundId::RebarClang, g, 0.92f + 0.07f * float(s % 4u), std::clamp(distMeters / 343.0f, 0.0f, 0.18f), stereoPan);
    }

    // Pressurized severed copper/PVC wet-wall water spray hiss
    void playPipeHiss(float intensity01, float distMeters, float stereoPan = 0.0f) {
        if (isMuted() || distMeters > 28.0f || !ensureReady()) return;
        const float atten = 1.0f / (1.0f + distMeters * 0.11f);
        const float g = std::clamp((0.22f + 0.50f * intensity01) * atten, 0.06f, 0.62f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        trigger(SoundId::PipeHiss, g, 0.95f + 0.05f * float(s % 3u), std::clamp(distMeters / 343.0f, 0.0f, 0.15f), stereoPan);
    }

    // Structural timber beam groan under redistributed load
    void playTimberGroan(float intensity01, float distMeters, float stereoPan = 0.0f) {
        if (isMuted() || distMeters > 40.0f || !ensureReady()) return;
        const float atten = 1.0f / (1.0f + distMeters * 0.07f);
        const float g = std::clamp((0.25f + 0.65f * intensity01) * atten, 0.08f, 0.80f);
        const uint32_t s = m_seq.fetch_add(1u, std::memory_order_relaxed);
        trigger(SoundId::TimberGroan, g, 0.88f + 0.06f * float(s % 3u), std::clamp(distMeters / 343.0f, 0.0f, 0.18f), stereoPan);
    }

    // Lock-free triple-buffered vehicle telemetry producer (never stalls game/physics loop!)
    void updateVehicleAudio(const VehicleAudioState& st) {
        if (st.active && !isMuted()) {
            if (!ensureReady()) return;
        }
        m_vehSlots[m_vehWriteIdx] = st;
        // Publish index and freshness together. A producer between the old
        // flag and index exchanges used to replay the retired reader slot.
        m_vehWriteIdx = m_vehReadyIdx.exchange(uint8_t(m_vehWriteIdx|0x80u),std::memory_order_acq_rel)&3u;
    }

    void clearVehicleAudio() {
        VehicleAudioState off{};
        updateVehicleAudio(off);
    }

    void shutdown() {
#ifdef _WIN32
        if (!m_running.exchange(false)) return;
        if (m_thread.joinable()) m_thread.join();
        if (m_waveOut) {
            waveOutReset(m_waveOut);
            for (auto& b : m_buffers) {
                if (b.hdr.dwFlags & WHDR_PREPARED) {
                    waveOutUnprepareHeader(m_waveOut, &b.hdr, sizeof(WAVEHDR));
                }
            }
            waveOutClose(m_waveOut);
            m_waveOut = nullptr;
        }
        if (m_doneEvent) {
            CloseHandle(m_doneEvent);
            m_doneEvent = nullptr;
        }
#endif
    }

private:
    static constexpr uint32_t kSampleRate = 48000u;
    static constexpr uint32_t kBlockFrames = 480u; // 10 ms low-latency block
    static constexpr size_t   kMaxVoices = 16u;
    static constexpr size_t   kNumBuffers = 3u;
    static constexpr double   kTwoPi = 6.283185307179586;

    struct Voice {
        bool active = false;
        SoundId id = SoundId::Carbine0;
        double pos = 0.0;
        double step = 1.0;
        float gain = 1.0f;
        float pan = 0.0f;
        uint32_t delaySamples = 0u;
    };

    struct PhaseOsc {
        double p = 0.0;
        float step(float freqHz) {
            p += kTwoPi * static_cast<double>(freqHz) / static_cast<double>(kSampleRate);
            if (p >= kTwoPi) p = std::fmod(p, kTwoPi);
            return static_cast<float>(std::sin(p));
        }
    };

    struct Biquad {
        float b0 = 1.0f, b1 = 0.0f, b2 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        float z1 = 0.0f, z2 = 0.0f;

        void reset() { z1 = 0.0f; z2 = 0.0f; }

        void setLowPass(float fc, float q) {
            const float w0 = static_cast<float>(kTwoPi) * std::clamp(fc, 20.0f, 18000.0f) / static_cast<float>(kSampleRate);
            const float cw = std::cos(w0);
            const float alpha = std::sin(w0) / (2.0f * std::max(0.25f, q));
            const float a0 = 1.0f + alpha;
            b0 = (1.0f - cw) * 0.5f / a0;
            b1 = (1.0f - cw) / a0;
            b2 = b0;
            a1 = (-2.0f * cw) / a0;
            a2 = (1.0f - alpha) / a0;
        }

        void setBandPass(float fc, float q) {
            const float w0 = static_cast<float>(kTwoPi) * std::clamp(fc, 20.0f, 18000.0f) / static_cast<float>(kSampleRate);
            const float cw = std::cos(w0);
            const float alpha = std::sin(w0) / (2.0f * std::max(0.25f, q));
            const float a0 = 1.0f + alpha;
            b0 = alpha / a0;
            b1 = 0.0f;
            b2 = -alpha / a0;
            a1 = (-2.0f * cw) / a0;
            a2 = (1.0f - alpha) / a0;
        }

        void setPeaking(float fc, float q, float gainDb) {
            const float A = std::pow(10.0f, gainDb / 40.0f);
            const float w0 = static_cast<float>(kTwoPi) * std::clamp(fc, 20.0f, 18000.0f) / static_cast<float>(kSampleRate);
            const float cw = std::cos(w0);
            const float alpha = std::sin(w0) / (2.0f * std::max(0.25f, q));
            const float a0 = 1.0f + alpha / A;
            b0 = (1.0f + alpha * A) / a0;
            b1 = (-2.0f * cw) / a0;
            b2 = (1.0f - alpha * A) / a0;
            a1 = b1;
            a2 = (1.0f - alpha / A) / a0;
        }

        float process(float x) {
            const float y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return y;
        }
    };

#ifdef _WIN32
    struct OutBuffer {
        WAVEHDR hdr{};
        std::array<int16_t, kBlockFrames * 2u> pcm{};
    };
#endif

    static float nextNoise(uint32_t& rng) {
        rng = rng * 1664525u + 1013904223u;
        return (static_cast<float>((rng >> 8) & 0x00FFFFFFu) / 8388608.0f) - 1.0f;
    }

    static void applyFadeOut(std::vector<float>& buf, float fadeSec = 0.008f) {
        const size_t n = buf.size();
        const size_t fn = std::min(n / 3u, static_cast<size_t>(fadeSec * static_cast<float>(kSampleRate)));
        if (fn < 4u) return;
        for (size_t k = 0; k < fn; ++k) {
            const float u = static_cast<float>(k) / static_cast<float>(fn);
            const float w = 0.5f + 0.5f * std::cos(3.14159265f * u);
            buf[n - fn + k] *= w;
        }
        buf[n - 1u] = 0.0f;
    }

    static void addSlapbackEcho(std::vector<float>& buf, float delaySec, float gain, float lpAlpha) {
        const size_t d = static_cast<size_t>(delaySec * static_cast<float>(kSampleRate));
        if (d >= buf.size()) return;
        float lp = 0.0f;
        std::vector<float> echo(buf.size(), 0.0f);
        for (size_t i = d; i < buf.size(); ++i) {
            lp += (buf[i - d] - lp) * lpAlpha;
            echo[i] = lp * gain;
        }
        for (size_t i = 0; i < buf.size(); ++i) buf[i] += echo[i];
    }

    static std::vector<float> synthCarbine(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.54f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lpBody = 0.0f, lpTail = 0.0f, prevN = 0.0f;
        const float pitchJit = 0.94f + 0.12f * (nextNoise(rng) * 0.5f + 0.5f);
        PhaseOsc oscThump, oscBcg;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lpBody += (w - lpBody) * 0.14f;
            lpTail += (w - lpTail) * 0.045f;

            const float crack = (w * 0.72f + hp * 0.62f) * std::exp(-t * 155.0f) * 1.48f;
            const float freq = (68.0f + 150.0f * std::exp(-t * 58.0f)) * pitchJit;
            const float thump = oscThump.step(freq) * std::exp(-t * 36.0f) * 0.88f
                              + lpBody * std::exp(-t * 40.0f) * 1.18f;
            float bcg = 0.0f;
            if (t > 0.012f && t < 0.068f) {
                const float tb = t - 0.012f;
                bcg = (oscBcg.step(2720.0f) * 0.34f + hp * 0.45f) * std::exp(-tb * 105.0f) * 0.28f;
            }
            const float tail = lpTail * std::exp(-t * 9.5f) * 0.24f;
            out[i] = std::tanh((crack + thump + bcg + tail) * 1.35f) * 0.88f;
        }
        addSlapbackEcho(out, 0.072f, 0.20f, 0.07f);
        addSlapbackEcho(out, 0.155f, 0.11f, 0.04f);
        applyFadeOut(out, 0.012f);
        return out;
    }

    static std::vector<float> synthShotgun(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.72f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lpSub = 0.0f, lpMid = 0.0f, prevN = 0.0f;
        PhaseOsc oscBoom, oscAct1, oscAct2;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lpSub += (w - lpSub) * 0.055f;
            lpMid += (w - lpMid) * 0.16f;

            const float blast = (w * 0.85f + hp * 0.40f) * std::exp(-t * 72.0f) * 1.65f;
            const float fSub = 48.0f + 115.0f * std::exp(-t * 34.0f);
            const float boom = oscBoom.step(fSub) * std::exp(-t * 21.0f) * 1.18f
                             + lpSub * std::exp(-t * 19.0f) * 1.40f
                             + lpMid * std::exp(-t * 13.0f) * 0.55f;
            float action = 0.0f;
            if (t > 0.18f && t < 0.34f) {
                const float ta = t - 0.18f;
                const float c1 = (oscAct1.step(1820.0f) + hp * 0.7f) * std::exp(-ta * 85.0f) * 0.22f;
                const float tb = ta - 0.058f;
                const float c2 = (tb > 0.0f) ? (oscAct2.step(2340.0f) + hp * 0.8f) * std::exp(-tb * 95.0f) * 0.26f : 0.0f;
                action = c1 + c2;
            }
            out[i] = std::tanh((blast + boom + action) * 1.30f) * 0.96f;
        }
        addSlapbackEcho(out, 0.088f, 0.24f, 0.06f);
        addSlapbackEcho(out, 0.190f, 0.14f, 0.035f);
        applyFadeOut(out, 0.014f);
        return out;
    }

    static std::vector<float> synthPistol(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.40f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lpBody = 0.0f, prevN = 0.0f;
        const float pitchJit = 0.95f + 0.10f * (nextNoise(rng) * 0.5f + 0.5f);
        PhaseOsc oscPunch, oscSlide;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lpBody += (w - lpBody) * 0.18f;

            const float snap = (w * 0.65f + hp * 0.72f) * std::exp(-t * 175.0f) * 1.40f;
            const float freq = (105.0f + 165.0f * std::exp(-t * 68.0f)) * pitchJit;
            const float punch = oscPunch.step(freq) * std::exp(-t * 48.0f) * 0.74f
                              + lpBody * std::exp(-t * 52.0f) * 0.85f;
            float slide = 0.0f;
            if (t > 0.015f && t < 0.055f) {
                const float ts = t - 0.015f;
                slide = (oscSlide.step(3420.0f) * 0.40f + hp * 0.50f) * std::exp(-ts * 130.0f) * 0.24f;
            }
            out[i] = std::tanh((snap + punch + slide) * 1.25f) * 0.84f;
        }
        addSlapbackEcho(out, 0.068f, 0.17f, 0.07f);
        applyFadeOut(out, 0.010f);
        return out;
    }

    static std::vector<float> synthImpact(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.18f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, prevN = 0.0f;
        PhaseOsc oscChip;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lp += (w - lp) * 0.12f;
            const float fChip = 1550.0f + 950.0f * std::exp(-t * 80.0f);
            const float chip = hp * std::exp(-t * 130.0f) * 0.75f
                             + lp * std::exp(-t * 45.0f) * 0.55f
                             + oscChip.step(fChip) * std::exp(-t * 95.0f) * 0.22f;
            out[i] = std::tanh(chip * 1.2f) * 0.72f;
        }
        applyFadeOut(out, 0.008f);
        return out;
    }

    static std::vector<float> synthClick(float freqA, float freqB, float durSec, float decay, uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * durSec);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float prevN = 0.0f;
        PhaseOsc oscA, oscB;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            const float s = (oscA.step(freqA) * 0.45f + oscB.step(freqB) * 0.35f + hp * 0.55f) * std::exp(-t * decay);
            out[i] = std::tanh(s * 1.4f) * 0.65f;
        }
        applyFadeOut(out, 0.006f);
        return out;
    }

    static std::vector<float> synthDoorHinge(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.34f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, prevN = 0.0f;
        PhaseOsc oscLatch, oscThump, oscCreak1, oscCreak2;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lp += (w - lp) * 0.08f;
            const float latch = (oscLatch.step(1850.0f) * 0.45f + hp * 0.55f) * std::exp(-t * 95.0f) * 0.65f;
            const float thump = (oscThump.step(145.0f) * 0.55f + lp * 0.75f) * std::exp(-t * 28.0f) * 0.42f;
            float creak = 0.0f;
            if (t > 0.035f) {
                const float tc = t - 0.035f;
                const float f = 310.0f + 80.0f * std::sin(tc * 18.0f);
                creak = (oscCreak1.step(f) * 0.30f + oscCreak2.step(f * 2.02f) * 0.12f)
                      * std::exp(-tc * 9.5f) * (1.0f - std::exp(-tc * 45.0f)) * 0.24f;
            }
            out[i] = std::tanh((latch + thump + creak) * 1.35f) * 0.72f;
        }
        applyFadeOut(out, 0.008f);
        return out;
    }

    static std::vector<float> synthDoorSlide(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.44f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float bp1 = 0.0f, bp2 = 0.0f, prevN = 0.0f;
        PhaseOsc oscGlide, oscStop;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            bp1 += (w - bp1) * 0.16f;
            bp2 += (bp1 - bp2) * 0.05f;
            const float band = bp1 - bp2;
            const float env = std::sin(std::clamp(t / 0.38f, 0.0f, 1.0f) * 3.1415926f);
            const float glide = (band * 0.95f + hp * 0.18f + oscGlide.step(420.0f + 70.0f * t) * 0.08f) * env * 0.58f;
            float stop = 0.0f;
            if (t > 0.34f) {
                const float ts = t - 0.34f;
                stop = (oscStop.step(115.0f) * 0.75f + bp2 * 0.55f) * std::exp(-ts * 42.0f) * 0.55f;
            }
            out[i] = std::tanh((glide + stop) * 1.30f) * 0.68f;
        }
        applyFadeOut(out, 0.010f);
        return out;
    }

    static std::vector<float> synthDoorBreach(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.36f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, prevN = 0.0f;
        PhaseOsc oscBoom;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lp += (w - lp) * 0.14f;
            const float boom = (oscBoom.step(68.0f + 95.0f * std::exp(-t * 48.0f)) * 0.95f + lp * 1.15f) * std::exp(-t * 22.0f);
            const float crack = hp * std::exp(-t * 95.0f) * 0.85f;
            out[i] = std::tanh((boom + crack) * 1.45f) * 0.88f;
        }
        applyFadeOut(out, 0.010f);
        return out;
    }

    static std::vector<float> synthGlassShatter(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.56f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float prevN = 0.0f;
        struct ShardTone { float t0; float freq; float amp; float dec; PhaseOsc osc; };
        std::array<ShardTone, 18> tones{};
        for (size_t k = 0; k < tones.size(); ++k) {
            tones[k].t0   = (k < 4) ? (0.002f * float(k)) : (0.015f + 0.34f * (nextNoise(rng) * 0.5f + 0.5f));
            tones[k].freq = 2500.0f + 5800.0f * (nextNoise(rng) * 0.5f + 0.5f);
            tones[k].amp  = (k < 4) ? 0.38f : (0.09f + 0.14f * (nextNoise(rng) * 0.5f + 0.5f));
            tones[k].dec  = 22.0f + 42.0f * (nextNoise(rng) * 0.5f + 0.5f);
        }
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            float s = hp * std::exp(-t * 68.0f) * 0.95f;
            for (auto& st : tones) {
                if (t >= st.t0) {
                    const float dt = t - st.t0;
                    if (dt < 0.22f) {
                        s += st.osc.step(st.freq) * std::exp(-dt * st.dec) * st.amp;
                    }
                }
            }
            out[i] = std::tanh(s * 1.25f) * 0.84f;
        }
        applyFadeOut(out, 0.012f);
        return out;
    }

    static std::vector<float> synthMetalRicochet(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.34f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float prevN = 0.0f;
        PhaseOsc osc1, osc2, oscZing;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            const float ping = (osc1.step(3240.0f) * 0.45f + osc2.step(4910.0f) * 0.30f + hp * 0.70f) * std::exp(-t * 58.0f);
            const float fZing = 1150.0f + 1650.0f * std::exp(-t * 9.5f);
            const float zing = oscZing.step(fZing) * std::exp(-t * 11.5f) * (1.0f - std::exp(-t * 140.0f)) * 0.42f;
            out[i] = std::tanh((ping + zing) * 1.35f) * 0.80f;
        }
        applyFadeOut(out, 0.010f);
        return out;
    }

    static std::vector<float> synthWoodSplinter(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.26f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, prevN = 0.0f;
        PhaseOsc oscThud;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lp += (w - lp) * 0.14f;
            const float thud = (oscThud.step(185.0f) * 0.55f + lp * 0.90f) * std::exp(-t * 42.0f);
            const float snap = hp * std::exp(-t * 115.0f) * 0.85f
                             + ((t > 0.022f) ? hp * std::exp(-(t - 0.022f) * 140.0f) * 0.55f : 0.0f);
            out[i] = std::tanh((thud + snap) * 1.35f) * 0.80f;
        }
        applyFadeOut(out, 0.008f);
        return out;
    }

    static std::vector<float> synthTirePop(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.78f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, prevN = 0.0f;
        PhaseOsc oscPop;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lp += (w - lp) * 0.09f;
            const float fPop = 85.0f + 120.0f * std::exp(-t * 50.0f);
            const float pop = (oscPop.step(fPop) * 0.95f + lp * 1.2f) * std::exp(-t * 34.0f);
            const float hiss = (hp * 0.72f + w * 0.35f) * std::exp(-t * 3.8f) * (1.0f - std::exp(-t * 85.0f)) * 0.58f;
            out[i] = std::tanh((pop + hiss) * 1.35f) * 0.86f;
        }
        applyFadeOut(out, 0.015f);
        return out;
    }

    static std::vector<float> synthCarDoor(bool opening, uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.30f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, prevN = 0.0f;
        PhaseOsc oscHandle, oscUnlatch, oscThump, oscLatch;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lp += (w - lp) * 0.065f;
            if (opening) {
                const float handle = (oscHandle.step(2150.0f) * 0.4f + hp * 0.65f) * std::exp(-t * 110.0f);
                const float unlatch = (t > 0.032f) ? (oscUnlatch.step(410.0f) * 0.55f + lp * 0.7f) * std::exp(-(t - 0.032f) * 52.0f) : 0.0f;
                out[i] = std::tanh((handle * 0.7f + unlatch * 0.8f) * 1.3f) * 0.75f;
            } else {
                const float fThump = 56.0f + 58.0f * std::exp(-t * 45.0f);
                const float thump = (oscThump.step(fThump) * 1.05f + lp * 1.25f) * std::exp(-t * 28.0f);
                const float latch = (oscLatch.step(1480.0f) * 0.35f + hp * 0.5f) * std::exp(-t * 95.0f) * 0.45f;
                out[i] = std::tanh((thump + latch) * 1.35f) * 0.88f;
            }
        }
        applyFadeOut(out, 0.008f);
        return out;
    }

    static std::vector<float> synthCarStarter(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.62f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f;
        PhaseOsc oscM1, oscM2, oscBark;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            lp += (w - lp) * 0.12f;
            const float crankEnv = (t < 0.40f) ? (0.45f + 0.55f * std::sin(6.2831853f * 7.8f * t)) : std::exp(-(t - 0.40f) * 18.0f);
            const float motor = (oscM1.step(340.0f) * 0.32f + oscM2.step(680.0f) * 0.18f + lp * 0.45f) * crankEnv * 0.55f;
            float bark = 0.0f;
            if (t > 0.35f) {
                const float tb = t - 0.35f;
                bark = (oscBark.step(95.0f + 85.0f * std::exp(-tb * 7.0f)) * 0.65f + lp * 0.85f)
                     * std::exp(-tb * 8.5f) * (1.0f - std::exp(-tb * 60.0f)) * 0.90f;
            }
            out[i] = std::tanh((motor + bark) * 1.3f) * 0.82f;
        }
        applyFadeOut(out, 0.015f);
        return out;
    }

    static std::vector<float> synthCarCrash(bool heavy, uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * (heavy ? 0.85f : 0.42f));
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lpSub = 0.0f, lpMid = 0.0f, prevN = 0.0f;
        PhaseOsc oscBoom, oscC1, oscC2, oscScrape;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            const float hp = w - prevN;
            prevN = w;
            lpSub += (w - lpSub) * 0.045f;
            lpMid += (w - lpMid) * 0.18f;
            const float fBoom = 42.0f + 65.0f * std::exp(-t * 24.0f);
            const float boom = (oscBoom.step(fBoom) * 1.15f + lpSub * 1.55f) * std::exp(-t * (heavy ? 7.5f : 16.0f));
            const float crunch = (lpMid * 1.10f + hp * 0.72f + oscC1.step(520.0f) * 0.35f + oscC2.step(1380.0f) * 0.25f)
                               * std::exp(-t * (heavy ? 11.0f : 24.0f));
            const float scrape = heavy ? ((hp * 0.55f + oscScrape.step(2890.0f) * 0.22f) * std::exp(-t * 6.5f) * 0.45f) : 0.0f;
            out[i] = std::tanh((boom + crunch + scrape) * (heavy ? 1.45f : 1.15f)) * (heavy ? 0.96f : 0.82f);
        }
        addSlapbackEcho(out, 0.075f, 0.22f, 0.07f);
        applyFadeOut(out, 0.015f);
        return out;
    }

    static std::vector<float> synthFoot(unsigned kind,unsigned variant) {
        std::vector<float> out(kSampleRate/5);
        uint32_t seed=0x81f2a4u+kind*37u+variant*0x9e3779b9u;
        float low=0.f, mid=0.f, scuff=0.f;
        PhaseOsc heel;
        // Surface classes: concrete, grass, wood, metal, gravel, sand, tile, wet
        const float pitch[]={76.f, 58.f, 96.f, 118.f, 64.f, 68.f, 84.f, 72.f};
        const float scuffAmt[]={.22f, .42f, .18f, .16f, .48f, .44f, .14f, .45f};
        const float thumpAmt[]={.52f, .24f, .46f, .36f, .20f, .24f, .40f, .28f};
        float grit=0.f;
        for(size_t i=0;i<out.size();++i) {
            const float t=float(i)/kSampleRate;
            const float white=nextNoise(seed);
            // Smooth two-pole low-pass eliminates harsh static hiss & click spikes
            low+=0.022f*(white-low);
            mid+=0.095f*(white-mid);
            scuff+=0.14f*((mid-low)-scuff);
            const float heelEnv=(1.f-std::exp(-240.f*t))*std::exp(-28.f*t);
            const float toeT=std::max(0.f,t-(0.046f+0.008f*variant));
            const float toeEnv=(1.f-std::exp(-180.f*toeT))*std::exp(-26.f*toeT);
            const float thump=heel.step(pitch[kind]*(1.f+0.28f*std::exp(-65.f*t)))*heelEnv*thumpAmt[kind];
            grit*=0.91f;
            if((kind==4 || kind==5 || kind==7) && (seed&511u)<(kind==7?3u:6u))
                grit+=mid*(kind==7?0.22f:0.16f);
            const float sole=(scuff*scuffAmt[kind]+low*0.52f+grit)*(heelEnv+0.55f*toeEnv);
            out[i]=std::tanh((thump+sole)*0.85f)*0.55f;
        }
        applyFadeOut(out,.015f);
        return out;
    }

    static std::vector<float> synthSuspClunk(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.19f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f;
        PhaseOsc oscThump, oscSpring;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            lp += (w - lp) * 0.06f;
            const float thump = (oscThump.step(64.0f + 42.0f * std::exp(-t * 36.0f)) * 0.95f + lp * 1.10f) * std::exp(-t * 28.0f);
            const float spring = oscSpring.step(215.0f) * std::exp(-t * 42.0f) * 0.28f;
            out[i] = std::tanh((thump + spring) * 1.25f) * 0.80f;
        }
        applyFadeOut(out, 0.008f);
        return out;
    }

    static std::vector<float> synthCarHorn() {
        const size_t n = static_cast<size_t>(kSampleRate * 0.28f);
        std::vector<float> out(n, 0.0f);
        PhaseOsc oscA, oscB, oscA2, oscB2;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float att = 1.0f - std::exp(-t * 95.0f);
            // Rich Fiamm/Toyota dual-tone automotive diaphragm reed wave (major-third interval)
            const float a = std::tanh(oscA.step(412.0f) * 1.55f + oscA2.step(824.0f) * 0.42f);
            const float b = std::tanh(oscB.step(518.0f) * 1.55f + oscB2.step(1036.0f) * 0.38f);
            out[i] = (a * 0.52f + b * 0.48f) * att * 0.64f;
        }
        applyFadeOut(out, 0.020f);
        return out;
    }

    static std::vector<float> synthDebrisClatter(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.24f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f, hpPrev = 0.0f;
        PhaseOsc o1, o2;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float w = nextNoise(rng);
            lp += (w - lp) * 0.16f;
            const float hp = w - hpPrev; hpPrev = w;
            // Multi-tap masonry/concrete chunk clack + secondary tumble grain
            const float env1 = std::exp(-t * 36.0f);
            const float t2 = std::max(0.0f, t - 0.055f);
            const float env2 = (t > 0.055f) ? (0.55f * std::exp(-t2 * 48.0f)) : 0.0f;
            const float body = (o1.step(295.0f) * 0.55f + o2.step(710.0f) * 0.35f + lp * 0.95f + hp * 0.45f);
            out[i] = std::tanh(body * (env1 + env2) * 1.35f) * 0.74f;
        }
        applyFadeOut(out, 0.012f);
        return out;
    }

    static std::vector<float> synthRebarClang(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.48f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        PhaseOsc f1, f2, f3, f4;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float strike = nextNoise(rng) * std::exp(-t * 140.0f) * 0.65f;
            // Inharmonic transverse bending modes of a 16mm (#5) steel rod
            const float ring = f1.step(642.0f) * std::exp(-t * 7.2f) * 0.55f
                             + f2.step(1770.0f) * std::exp(-t * 11.5f) * 0.42f
                             + f3.step(3470.0f) * std::exp(-t * 18.0f) * 0.28f
                             + f4.step(5720.0f) * std::exp(-t * 26.0f) * 0.16f;
            out[i] = std::tanh((strike + ring) * 1.30f) * 0.80f;
        }
        applyFadeOut(out, 0.018f);
        return out;
    }

    static std::vector<float> synthPipeHiss(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.42f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        Biquad bp1, bp2;
        bp1.setBandPass(2600.0f, 1.4f);
        bp2.setBandPass(5400.0f, 1.8f);
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float env = (1.0f - std::exp(-t * 45.0f)) * std::exp(-t * 3.8f);
            const float w = nextNoise(rng);
            const float spray = bp1.process(w) * 0.65f + bp2.process(w) * 0.55f;
            out[i] = std::tanh(spray * env * 2.1f) * 0.62f;
        }
        applyFadeOut(out, 0.025f);
        return out;
    }

    static std::vector<float> synthTimberGroan(uint32_t seed) {
        const size_t n = static_cast<size_t>(kSampleRate * 0.65f);
        std::vector<float> out(n, 0.0f);
        uint32_t rng = seed;
        float lp = 0.0f;
        PhaseOsc oLow, oCreak;
        for (size_t i = 0; i < n; ++i) {
            const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
            const float env = std::sin(std::min(1.0f, t / 0.65f) * 3.14159265f);
            const float w = nextNoise(rng);
            lp += (w - lp) * 0.05f;
            const float freq = 72.0f + 26.0f * std::sin(t * 14.0f) + 18.0f * lp;
            const float stickSlip = std::tanh(oCreak.step(freq * 2.4f) * 2.8f) * (0.45f + 0.55f * std::sin(t * 28.0f));
            out[i] = std::tanh((oLow.step(freq) * 0.65f + stickSlip * 0.45f + lp * 0.55f) * env * 1.15f) * 0.72f;
        }
        applyFadeOut(out, 0.020f);
        return out;
    }

    void buildBanks() {
        m_banks[static_cast<size_t>(SoundId::Carbine0)]      = synthCarbine(0x13579BDFu);
        m_banks[static_cast<size_t>(SoundId::Carbine1)]      = synthCarbine(0x2468ACE1u);
        m_banks[static_cast<size_t>(SoundId::Carbine2)]      = synthCarbine(0x9E3779B9u);
        m_banks[static_cast<size_t>(SoundId::Carbine3)]      = synthCarbine(0xCAFEBABEu);
        m_banks[static_cast<size_t>(SoundId::Shotgun0)]      = synthShotgun(0x517CC1B7u);
        m_banks[static_cast<size_t>(SoundId::Shotgun1)]      = synthShotgun(0xA5A5F0F0u);
        m_banks[static_cast<size_t>(SoundId::Pistol0)]       = synthPistol(0x3C6EF372u);
        m_banks[static_cast<size_t>(SoundId::Pistol1)]       = synthPistol(0xBB67AE85u);
        m_banks[static_cast<size_t>(SoundId::Pistol2)]       = synthPistol(0x510E527Fu);
        m_banks[static_cast<size_t>(SoundId::ImpactHard)]    = synthImpact(0x7F4A7C15u);
        m_banks[static_cast<size_t>(SoundId::DryFire)]       = synthClick(3100.0f, 1420.0f, 0.055f, 140.0f, 0x11223344u);
        m_banks[static_cast<size_t>(SoundId::ReloadStart)]   = synthClick(1650.0f,  720.0f, 0.095f,  68.0f, 0x22334455u);
        m_banks[static_cast<size_t>(SoundId::ReloadSeat)]    = synthClick( 980.0f,  290.0f, 0.115f,  52.0f, 0x33445566u);
        m_banks[static_cast<size_t>(SoundId::ReloadBolt)]    = synthClick(2480.0f, 1180.0f, 0.105f,  74.0f, 0x44556677u);
        m_banks[static_cast<size_t>(SoundId::DoorHinge)]     = synthDoorHinge(0x55667788u);
        m_banks[static_cast<size_t>(SoundId::DoorSlide)]     = synthDoorSlide(0x66778899u);
        m_banks[static_cast<size_t>(SoundId::DoorBreach)]    = synthDoorBreach(0x778899AAu);
        m_banks[static_cast<size_t>(SoundId::GlassShatter)]  = synthGlassShatter(0x8899AABBu);
        m_banks[static_cast<size_t>(SoundId::MetalRicochet)] = synthMetalRicochet(0x99AABBCCu);
        m_banks[static_cast<size_t>(SoundId::WoodSplinter)]  = synthWoodSplinter(0xAABBCCDDu);
        m_banks[static_cast<size_t>(SoundId::ConcreteSpall)] = synthImpact(0xBBCCDDEEu);
        m_banks[static_cast<size_t>(SoundId::TirePop)]       = synthTirePop(0xCCDDEEFFu);
        m_banks[static_cast<size_t>(SoundId::CarDoorOpen)]   = synthCarDoor(true,  0xDDEEFF11u);
        m_banks[static_cast<size_t>(SoundId::CarDoorClose)]  = synthCarDoor(false, 0xEEFF1122u);
        m_banks[static_cast<size_t>(SoundId::CarCrashLight)] = synthCarCrash(false, 0xFF112233u);
        m_banks[static_cast<size_t>(SoundId::CarCrashHeavy)] = synthCarCrash(true,  0x12345678u);
        m_banks[static_cast<size_t>(SoundId::CarStarter)]    = synthCarStarter(0x23456789u);
        m_banks[static_cast<size_t>(SoundId::SuspClunk)]     = synthSuspClunk(0x3456789Au);
        m_banks[static_cast<size_t>(SoundId::DebrisClatter)] = synthDebrisClatter(0x456789ABu);
        m_banks[static_cast<size_t>(SoundId::RebarClang)]    = synthRebarClang(0x56789ABCu);
        m_banks[static_cast<size_t>(SoundId::PipeHiss)]      = synthPipeHiss(0x6789ABCDu);
        m_banks[static_cast<size_t>(SoundId::TimberGroan)]   = synthTimberGroan(0x789ABCDEu);
        for(unsigned i=0;i<32;++i) m_banks[static_cast<size_t>(SoundId::FootHard)+i]=synthFoot(i%8,i/8);
        m_banks[static_cast<size_t>(SoundId::CarHorn)]       = synthCarHorn();

    }

    void trigger(SoundId id, float gain, float pitch, float delaySec, float pan) {
        // Voice slots contain IDs only. The mixer initializes banks before consumption.
        std::lock_guard<std::mutex> lock(m_mutex);
        const size_t sid = static_cast<size_t>(id);
        const uint64_t nowUs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        const auto previous=m_lastTriggerUs[sid].load(std::memory_order_relaxed);
        if(previous && (nowUs<=previous || nowUs-previous<18000ull)) return;
        m_lastTriggerUs[sid].store(nowUs,std::memory_order_relaxed);
        Voice* slot = nullptr;
        for (auto& v : m_voices) {
            if (!v.active) { slot = &v; break; }
        }
        if (!slot) {
            slot = &m_voices[0];
            for (auto& v : m_voices) {
                if (v.pos > slot->pos) slot = &v;
            }
        }
        slot->active = true;
        slot->id = id;
        slot->pos = 0.0;
        slot->step = std::clamp(static_cast<double>(pitch), 0.7, 1.35);
        slot->gain = gain;
        slot->pan = std::clamp(pan, -1.0f, 1.0f);
        slot->delaySamples = static_cast<uint32_t>(std::max(0.0f, delaySec) * static_cast<float>(kSampleRate));
    }

    bool ensureReady() {
#ifndef _WIN32
        return false;
#else
        if (m_disabled.load(std::memory_order_relaxed)) return false;
        if (m_running.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lock(m_initMutex);
        if (m_running.load(std::memory_order_relaxed)) return true;
        if (m_disabled.load(std::memory_order_relaxed)) return false;
        if (aether::envCStr("CYBRVYBE_LIVE_CHECK") || aether::envCStr("CYBRVYBE_AGENT_SESSION")) {
            m_disabled.store(true, std::memory_order_relaxed);
            return false;
        }
        m_doneEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!m_doneEvent) {
            m_disabled.store(true, std::memory_order_relaxed);
            return false;
        }
        WAVEFORMATEX wf{};
        wf.wFormatTag = WAVE_FORMAT_PCM;
        wf.nChannels = 2;
        wf.nSamplesPerSec = kSampleRate;
        wf.wBitsPerSample = 16;
        wf.nBlockAlign = (wf.nChannels * wf.wBitsPerSample) / 8;
        wf.nAvgBytesPerSec = wf.nSamplesPerSec * wf.nBlockAlign;
        if (waveOutOpen(&m_waveOut, WAVE_MAPPER, &wf, reinterpret_cast<DWORD_PTR>(m_doneEvent), 0, CALLBACK_EVENT) != MMSYSERR_NOERROR) {
            CloseHandle(m_doneEvent);
            m_doneEvent = nullptr;
            m_waveOut = nullptr;
            m_disabled.store(true, std::memory_order_relaxed);
            return false;
        }
#ifdef AETHER_SHADER_DIR
        const auto dir=std::filesystem::path(AETHER_SHADER_DIR).parent_path()/"assets"/"audio"/"engines";
        m_engines[0].load(dir/"supra.iva");
        m_engines[1].load(dir/"rav4.iva");
        m_engines[2].load(dir/"willys.iva");
#endif
        for (auto& b : m_buffers) {
            b.pcm.fill(0);
            b.hdr = {};
            b.hdr.lpData = reinterpret_cast<LPSTR>(b.pcm.data());
            b.hdr.dwBufferLength = static_cast<DWORD>(b.pcm.size() * sizeof(int16_t));
            waveOutPrepareHeader(m_waveOut, &b.hdr, sizeof(WAVEHDR));
            waveOutWrite(m_waveOut, &b.hdr, sizeof(WAVEHDR));
        }
        m_running.store(true, std::memory_order_release);
        m_thread = std::thread([this]() { mixerLoop(); });
        return true;
#endif
    }

#ifdef _WIN32
    void configureEngineFormants(uint8_t vehicleKind, Biquad& bqHeader, Biquad& bqMuffler, Biquad& bqIntake) {
        bqHeader.reset();
        bqMuffler.reset();
        bqIntake.reset();
        if (vehicleKind == 4u) {
            bqHeader.setPeaking(340.f, 1.8f, 4.f);
            bqMuffler.setLowPass(920.f, .72f);
            bqIntake.setBandPass(1260.f, 1.5f);
        } else if (vehicleKind == 0u) {
            // 2JZ-GTE Inline-6: silky tuned header + warm exhaust chamber + crisp intake airbox
            bqHeader.setPeaking(215.0f, 2.2f, 5.5f);
            bqMuffler.setLowPass(560.0f, 0.72f);
            bqIntake.setBandPass(960.0f, 1.6f);
        } else if (vehicleKind == 1u) {
            // 2AZ-FE 2.4L DOHC I4: modern midrange muffler + clean intake
            bqHeader.setPeaking(168.0f, 1.8f, 4.0f);
            bqMuffler.setLowPass(420.0f, 0.70f);
            bqIntake.setBandPass(790.0f, 1.5f);
        } else {
            // Willys L134 Go-Devil: resonant iron manifold + unbaffled exhaust bark
            bqHeader.setPeaking(140.0f, 2.5f, 6.2f);
            bqMuffler.setLowPass(720.0f, 0.78f);
            bqIntake.setBandPass(540.0f, 1.4f);
        }
    }

    void mixerLoop() {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        buildBanks();

        std::array<float, kBlockFrames> mixL{};
        std::array<float, kBlockFrames> mixR{};
        constexpr size_t kDelayLen = 24000u;
        std::vector<float> rtDelayBuf(kDelayLen, 0.0f);
        size_t rtWritePos = 0u;
        float tapLp[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float smoothDistance=0.f,filteredSpray=0.f;
        float curTapDelay[4] = {0.018f * kSampleRate, 0.036f * kSampleRate, 0.058f * kSampleRate, 0.095f * kSampleRate};
        float curTapGainL[4] = {0.10f, 0.06f, 0.04f, 0.02f};
        float curTapGainR[4] = {0.06f, 0.10f, 0.04f, 0.02f};

        double crankPhase = 0.0; // [0..4pi) four-stroke 720-deg engine cycle
        double gearPhase = 0.0, bovPhase = 0.0, wobblePhase = 0.0, popPhase = 0.0, suspThumpPhase = 0.0;
        float lpCabinL = 0.0f, lpCabinR = 0.0f, lpRoad = 0.0f, prevNoise = 0.0f;
        float dcX1L = 0.0f, dcY1L = 0.0f, dcX1R = 0.0f, dcY1R = 0.0f;
        float smoothLoad=.1f, pitchRatio=1.f;
        double meshPhase=0;
        float gearHz=0,wetRoad=0;
        std::array<float,512> pipe{};
        unsigned port=0;
        float smoothRpm = 800.0f, smoothThrottle = 0.15f, smoothBoost = 0.0f, smoothSlip = 0.0f, smoothSusp = 0.0f;
        float prevRpmForShift = 800.0f, upshiftBarkEnv = 0.0f;
        float popEnv = 0.0f, popFreq = 98.0f;
        float suspThumpEnv = 0.0f, prevSuspLoadDelta = 0.0f;
        float smoothPan=0,smoothCabin=1;
        float vehEnv = 0.0f, starterBlend = 1.0f, muteGain = 1.0f;
        bool prevVehActive = false;
        uint8_t curFormantKind = 255u;
        VehicleAudioState activeVst{};
        uint32_t synthRng = 0x51A7F91Du;

        Biquad bqHeader, bqMuffler, bqIntake, bqTurbo, bqBov, bqTire1, bqTire2, bqSusp;
        configureEngineFormants(0u, bqHeader, bqMuffler, bqIntake);
        bqTurbo.setBandPass(3400.0f, 2.4f);
        bqBov.setBandPass(2450.0f, 1.9f);
        bqTire1.setBandPass(790.0f, 4.2f);
        bqTire2.setBandPass(1540.0f, 5.0f);
        bqSusp.setBandPass(640.0f, 1.4f);

        while (m_running.load(std::memory_order_acquire)) {
            WaitForSingleObject(m_doneEvent, 5);
            if (!m_running.load(std::memory_order_acquire)) break;
            for (auto& b : m_buffers) {
                if (!(b.hdr.dwFlags & WHDR_DONE)) continue;
                mixL.fill(0.0f);
                mixR.fill(0.0f);
                const bool mutedNow = m_muted.load(std::memory_order_relaxed);
                {
                    std::lock_guard<std::mutex> lock(m_mutex);
                    for (auto& v : m_voices) {
                        if (!v.active) continue;
                        const auto& bank = m_banks[static_cast<size_t>(v.id)];
                        const size_t blen = bank.size();
                        const float vPanL = std::clamp(0.75f - 0.35f * v.pan, 0.25f, 1.0f);
                        const float vPanR = std::clamp(0.75f + 0.35f * v.pan, 0.25f, 1.0f);
                        for (uint32_t i = 0; i < kBlockFrames; ++i) {
                            if (v.delaySamples > 0u) {
                                --v.delaySamples;
                                continue;
                            }
                            const size_t i0 = static_cast<size_t>(v.pos);
                            if (i0 + 1u >= blen) {
                                v.active = false;
                                break;
                            }
                            const float frac = static_cast<float>(v.pos - static_cast<double>(i0));
                            const float s = (bank[i0] + (bank[i0 + 1u] - bank[i0]) * frac) * v.gain;
                            mixL[i] += s * vPanL;
                            mixR[i] += s * vPanR;
                            v.pos += v.step;
                        }
                    }
                }

                if (m_vehReadyIdx.load(std::memory_order_acquire)&0x80u) {
                    m_vehReadIdx = m_vehReadyIdx.exchange(m_vehReadIdx, std::memory_order_acq_rel)&3u;
                    const VehicleAudioState& incoming = m_vehSlots[m_vehReadIdx];
                    if (incoming.active) {
                        activeVst = incoming;
                        if (!prevVehActive) {
                            starterBlend = std::clamp(vehEnv,0.f,1.f); // smoothly swells up over ~360 ms behind starter motor
                        }
                        prevVehActive = true;
                    } else {
                        prevVehActive = false;
                        activeVst.active = false;
                    }
                }

                if (activeVst.vehicleKind != curFormantKind) {
                    curFormantKind = activeVst.vehicleKind;
                    configureEngineFormants(curFormantKind, bqHeader, bqMuffler, bqIntake);
                }

                const bool renderVeh = (prevVehActive || vehEnv > 0.001f) && activeVst.distAtten > 0.005f;
                if (renderVeh) {
                    const float invSr = 1.0f / static_cast<float>(kSampleRate);

                    const float openFactor = (activeVst.vehicleKind == 2u) ? 0.92f : std::max(1.0f - activeVst.cabinInside, activeVst.doorOpen01 * 0.85f);
                    const float cabinTarget = std::clamp(0.068f + 0.78f * openFactor, 0.068f, 0.92f);

                    // Upshift transient bark when RPM sharply drops under throttle
                    if (activeVst.rpm < prevRpmForShift - 650.0f && activeVst.throttle > 0.45f) {
                        upshiftBarkEnv = 1.0f;
                    }
                    prevRpmForShift = activeVst.rpm;

                    for (uint32_t i = 0; i < kBlockFrames; ++i) {
                        vehEnv += ((prevVehActive ? 1.0f : 0.0f) - vehEnv) * (prevVehActive ? 0.003f : (invSr / 0.18f));
                        vehEnv = std::clamp(vehEnv, 0.0f, 1.0f);
                        starterBlend = std::min(1.0f, starterBlend + invSr / 0.36f);

                        smoothLoad += .0018f*(std::clamp(activeVst.load,0.f,1.f)-smoothLoad);
                        pitchRatio += .0012f*(activeVst.pitchRatio-pitchRatio);
                        smoothRpm      += (std::max(550.0f, activeVst.rpm) - smoothRpm) * 0.0025f;
                        smoothThrottle += (std::clamp(activeVst.throttle, 0.0f, 1.0f) - smoothThrottle) * 0.0035f;
                        smoothBoost    += (std::clamp(activeVst.turboBoost, 0.0f, 1.4f) - smoothBoost) * 0.0022f;
                        smoothSlip     += (std::clamp(activeVst.tireSlip, 0.0f, 1.0f) - smoothSlip) * 0.0055f;
                        smoothSusp     += (std::clamp(activeVst.suspVel, 0.0f, 6.0f) - smoothSusp) * 0.0080f;
                        upshiftBarkEnv *= (1.0f - invSr / 0.095f);

                        const float nW = nextNoise(synthRng);
                        const float nHp = nW - prevNoise;
                        prevNoise = nW;

                        // 1. 4-stroke cycle phase (720 deg = 4pi rad -> RPS/2 revolutions of cycle/sec)
                        const double cycleFreq = static_cast<double>(smoothRpm) * pitchRatio / 120.0;
                        crankPhase += (2.0 * kTwoPi) * cycleFreq * static_cast<double>(invSr);
                        if (crankPhase >= 2.0 * kTwoPi) crankPhase = std::fmod(crankPhase, 2.0 * kTwoPi);

                        const float combPulse = aether::vehicle_dynamics::exhaust(crankPhase, activeVst.vehicleKind, smoothThrottle);
                        const float coast = (1.f-smoothThrottle)*std::clamp((smoothRpm-1100.f)/1800.f,0.f,1.f);
                        const float exhRes = bqHeader.process(bqMuffler.process(combPulse));
                        const float intakeRush = bqIntake.process(nW * (0.04f + 0.19f * smoothThrottle) + combPulse * 0.45f);
                        float engSig = (exhRes * (0.48f + 0.36f * smoothThrottle) + intakeRush * (0.16f + 0.34f * smoothThrottle) + exhRes * upshiftBarkEnv * 0.40f) * 0.44f;

                        engSig *= .78f+.34f*smoothLoad-.18f*coast;
                        const double order=activeVst.vehicleKind==4u?6.:activeVst.vehicleKind==0u?3.:2.;
                        engSig += float(std::sin(order*crankPhase)*(.024+.044*smoothLoad)
                            +std::sin((order+1.)*crankPhase)*(.008+.022*coast));
                        if(activeVst.vehicleKind<3) {
                            engSig=m_engines[activeVst.vehicleKind].mix(crankPhase,smoothRpm,smoothLoad,engSig);
                        } else if(activeVst.vehicleKind==4u) {
                            // Dedicated warm cross-plane small-block V8 rumble for the 1980 Nova (2nd/4th/8th + lope half-order)
                            const float v8Body = float(
                                0.34*std::sin(2.0*crankPhase) +
                                0.42*std::sin(4.0*crankPhase) +
                                0.16*std::sin(6.0*crankPhase) +
                                0.14*std::sin(1.0*crankPhase)*(1.0-0.6*smoothThrottle)
                            ) * (0.20f + 0.28f*smoothLoad);
                            engSig = 0.52f*engSig + 0.48f*bqMuffler.process(v8Body);
                        }
                        if (activeVst.vehicleKind == 0u) {
                            // Bandpass twin-turbo compressor air rush + subtle blade whistle
                            gearPhase += kTwoPi * (750.0 + 2100.0 * smoothBoost) * invSr;
                            if (gearPhase >= kTwoPi) gearPhase -= kTwoPi;
                            const float rush = bqTurbo.process(nHp * 0.85f + std::sin(static_cast<float>(gearPhase)) * 0.08f);
                            engSig += rush * smoothBoost * 0.14f;
                            // Wrapped BOV stututu flutter on lift
                            bovPhase += kTwoPi * 17.5 * static_cast<double>(invSr);
                            if (bovPhase >= kTwoPi) bovPhase = std::fmod(bovPhase, kTwoPi);
                            const float bovAir = bqBov.process(nW * 0.90f);
                            engSig += activeVst.bovPulse * (0.5f + 0.5f * std::sin(static_cast<float>(bovPhase))) * bovAir * 0.48f;
                        } else if (activeVst.vehicleKind == 2u) {
                            // Speed-linked Willys straight-cut transfer-case gear whine
                            const double fGear = 340.0 + static_cast<double>(activeVst.speedMps) * 115.0;
                            gearPhase += kTwoPi * fGear * static_cast<double>(invSr);
                            if (gearPhase >= kTwoPi) gearPhase = std::fmod(gearPhase, kTwoPi);
                            engSig += static_cast<float>(std::sin(gearPhase)) * std::clamp(activeVst.speedMps * 0.015f, 0.0f, 0.075f);
                        }

                        // Discrete 25-45 ms damped low-mid overrun exhaust pop envelopes (no single-sample pops!)
                        if (popEnv < 0.04f && activeVst.exhaustPop > 0.08f && (synthRng & 511u) == 0u) {
                            popEnv = std::clamp(activeVst.exhaustPop * 0.85f, 0.15f, 1.0f);
                            popFreq = 78.0f + 62.0f * (nextNoise(synthRng) * 0.5f + 0.5f);
                            popPhase = 0.0;
                        }
                        if (popEnv > 0.002f) {
                            popPhase += kTwoPi * static_cast<double>(popFreq) * static_cast<double>(invSr);
                            if (popPhase >= kTwoPi) popPhase = std::fmod(popPhase, kTwoPi);
                            engSig += (static_cast<float>(std::sin(popPhase)) * 0.72f + nW * 0.35f) * popEnv * 0.42f;
                            popEnv *= (1.0f - invSr / 0.034f);
                        }
                        // Model a reflected pulse in the exhaust and a separate
                        // speed-dependent gear mesh without restarting phase at shifts.
                        const unsigned span=activeVst.vehicleKind==0?311:activeVst.vehicleKind==2?421:362;
                        const auto echo=pipe[(port-span)&511u];
                        pipe[port]=engSig-.32f*echo;
                        port=(port+1)&511u;
                        gearHz+=.001f*(activeVst.gearMeshHz-gearHz);
                        meshPhase+=kTwoPi*gearHz*invSr;
                        if(meshPhase>=kTwoPi) meshPhase-=kTwoPi;
                        float whine=float(std::sin(meshPhase)+.23*std::sin(2*meshPhase));
                        engSig=(.93f*engSig-.21f*echo+whine*(.004f+.015f*smoothLoad)*
                            std::clamp(activeVst.speedMps*.13f,0.f,1.f))*starterBlend;

                        // 2. Suspension hydraulics, bump thumps & dual-bandpass stick-slip tire/gravel screech
                        lpRoad += (nW - lpRoad) * (0.025f + 0.055f * activeVst.roadRoughness);
                        const float roadRumble = lpRoad * std::clamp(activeVst.speedMps / 16.0f, 0.0f, 1.0f) * (0.075f + 0.14f * activeVst.roadRoughness);
                        const float suspHiss = bqSusp.process(nW) * std::clamp(smoothSusp * 0.09f, 0.0f, 0.16f);

                        if (activeVst.suspLoadDelta > prevSuspLoadDelta + 0.12f && suspThumpEnv < 0.12f) {
                            suspThumpEnv = std::clamp(activeVst.suspLoadDelta * 0.85f, 0.2f, 1.0f);
                            suspThumpPhase = 0.0;
                        }
                        prevSuspLoadDelta = activeVst.suspLoadDelta;
                        float suspThump = 0.0f;
                        if (suspThumpEnv > 0.002f) {
                            suspThumpPhase += kTwoPi * 64.0 * static_cast<double>(invSr);
                            if (suspThumpPhase >= kTwoPi) suspThumpPhase = std::fmod(suspThumpPhase, kTwoPi);
                            suspThump = static_cast<float>(std::sin(suspThumpPhase)) * suspThumpEnv * 0.28f;
                            suspThumpEnv *= (1.0f - invSr / 0.065f);
                        }

                        // Stick-slip rubber screech vs loose off-road gravel crunch
                        wobblePhase += kTwoPi * 14.5 * static_cast<double>(invSr);
                        if (wobblePhase >= kTwoPi) wobblePhase = std::fmod(wobblePhase, kTwoPi);
                        const float wobble = 0.65f + 0.35f * static_cast<float>(std::sin(wobblePhase));
                        const float screechAmt = std::max(0.0f, smoothSlip - 0.16f) * 1.19f;
                        const float gravelAmt = (activeVst.roadRoughness > 0.45f) ? std::clamp((activeVst.roadRoughness - 0.45f) * 1.8f, 0.0f, 1.0f) : 0.0f;
                        const float slipRubber = (bqTire1.process(nW) * 0.62f + bqTire2.process(nW) * 0.38f) * wobble * (1.0f - gravelAmt * 0.82f);
                        const float looseCrunch = (nHp * 0.22f + lpRoad * 0.72f) * gravelAmt;
                        wetRoad+=.00028f*(activeVst.wetRoad-wetRoad);
                        filteredSpray+=.16f*((nW-lpRoad)-filteredSpray);
                        float spray=filteredSpray*wetRoad*std::clamp((activeVst.speedMps-2.f)/32.f,0.f,1.f);
                        const float tireAudio=(slipRubber*(1-.56f*wetRoad)+looseCrunch)*
                            std::min(1.3f,screechAmt*screechAmt)*.42f+.074f*spray;

                        smoothDistance+=.0017f*(activeVst.distAtten-smoothDistance);
                        const float dryMono=(engSig+roadRumble+suspHiss+suspThump+tireAudio)*smoothDistance*vehEnv;

                        // 3. Click-free interpolated 4-tap RT Acoustic Delay Ring Buffer
                        rtDelayBuf[rtWritePos] = dryMono;
                        float reflL = 0.0f, reflR = 0.0f;
                        const float wetScale = 0.50f + 0.90f * activeVst.enclosureWet;
                        for (int t = 0; t < 4; ++t) {
                            const float tgtSamp = std::clamp(activeVst.tapDelaySec[t] * static_cast<float>(kSampleRate), 16.0f, static_cast<float>(kDelayLen - 3u));
                            // Crossfade two fixed delay reads over this block. A moving read
                            // pointer can traverse several samples per output sample on a reflection change.
                            const float oldDelay=curTapDelay[t];
                            curTapGainL[t] += (activeVst.tapGainL[t] - curTapGainL[t]) * 0.0040f;
                            curTapGainR[t] += (activeVst.tapGainR[t] - curTapGainR[t]) * 0.0040f;

                            auto tap=[&](float delay){
                                const auto whole=static_cast<size_t>(delay);
                                const auto a=(rtWritePos+kDelayLen-whole)%kDelayLen;
                                return std::lerp(rtDelayBuf[a],rtDelayBuf[(a+kDelayLen-1u)%kDelayLen],delay-float(whole));
                            };
                            const float u=float(i+1)/float(kBlockFrames);
                            const float rawTap=std::lerp(tap(oldDelay),tap(tgtSamp),u*u*(3.f-2.f*u));
                            if(i+1==kBlockFrames)curTapDelay[t]=tgtSamp;
                            tapLp[t] += (rawTap - tapLp[t]) * std::clamp(activeVst.tapDamp[t], 0.04f, 0.85f);
                            reflL += tapLp[t] * curTapGainL[t] * wetScale;
                            reflR += tapLp[t] * curTapGainR[t] * wetScale;
                        }
                        rtWritePos = (rtWritePos + 1u) % kDelayLen;

                        const float slew=1.f-std::exp(-invSr/.012f);
                        smoothPan+=(activeVst.stereoPan-smoothPan)*slew;
                        smoothCabin+=(cabinTarget-smoothCabin)*slew;
                        const float cabinAlpha=smoothCabin;
                        const float panL=std::clamp(.75f-.35f*smoothPan,.20f,1.f);
                        const float panR=std::clamp(.75f+.35f*smoothPan,.20f,1.f);
                        const float rawL = dryMono * panL + reflL;
                        const float rawR = dryMono * panR + reflR;
                        lpCabinL += (rawL - lpCabinL) * cabinAlpha;
                        lpCabinR += (rawR - lpCabinR) * cabinAlpha;
                        mixL[i] += lpCabinL;
                        mixR[i] += lpCabinR;
                    }
                }

                // 20 Hz stereo DC blocker + smooth mute envelope + soft saturator
                for (uint32_t i = 0; i < kBlockFrames; ++i) {
                    muteGain += ((mutedNow ? 0.0f : 1.0f) - muteGain) * 0.015f;
                    const float xL = mixL[i] * muteGain;
                    const float xR = mixR[i] * muteGain;
                    const float dcL = xL - dcX1L + 0.9974f * dcY1L;
                    dcX1L = xL;
                    dcY1L = dcL;
                    const float dcR = xR - dcX1R + 0.9974f * dcY1R;
                    dcX1R = xR;
                    dcY1R = dcR;

                    const float yL = std::tanh(dcL * 0.90f);
                    const float yR = std::tanh(dcR * 0.90f);
                    b.pcm[i * 2u + 0u] = static_cast<int16_t>(std::clamp(yL * 32000.0f, -32767.0f, 32767.0f));
                    b.pcm[i * 2u + 1u] = static_cast<int16_t>(std::clamp(yR * 32000.0f, -32767.0f, 32767.0f));
                }
                waveOutWrite(m_waveOut, &b.hdr, sizeof(WAVEHDR));
            }
        }
    }

    engine_audio::Bank m_engines[3];
    HWAVEOUT m_waveOut = nullptr;
    HANDLE   m_doneEvent = nullptr;
    std::array<OutBuffer, kNumBuffers> m_buffers{};
    std::thread m_thread;
#endif
    std::mutex m_initMutex;
    std::mutex m_mutex;
    std::array<VehicleAudioState, 3> m_vehSlots{};
    uint8_t m_vehWriteIdx = 0u;
    std::atomic<uint8_t> m_vehReadyIdx{1u};
    uint8_t m_vehReadIdx = 2u;


    std::atomic<bool> m_muted{false};
    std::atomic<bool> m_running{false};
    std::atomic<bool> m_disabled{false};
    std::atomic<uint32_t> m_seq{0u};
    std::array<std::atomic<uint64_t>, static_cast<size_t>(SoundId::Count)> m_lastTriggerUs{};
    std::array<std::vector<float>, static_cast<size_t>(SoundId::Count)> m_banks{};
    std::array<Voice, kMaxVoices> m_voices{};

};

WeaponAudioEngine::WeaponAudioEngine() : m_impl(std::make_unique<Impl>()) {}
WeaponAudioEngine::~WeaponAudioEngine() = default;

void WeaponAudioEngine::setMuted(bool muted) { m_impl->setMuted(muted); }
bool WeaponAudioEngine::isMuted() const { return m_impl->isMuted(); }
void WeaponAudioEngine::playShot(uint8_t weaponType) { m_impl->playShot(weaponType); }
void WeaponAudioEngine::playImpact(float distMeters, float stereoPan) { m_impl->playImpact(distMeters, stereoPan); }
void WeaponAudioEngine::playDryFire() { m_impl->playDryFire(); }
void WeaponAudioEngine::playCarHorn(uint8_t vehicleKind) { m_impl->playCarHorn(vehicleKind); }
void WeaponAudioEngine::playReloadCue(int stage) { m_impl->playReloadCue(stage); }
void WeaponAudioEngine::playDoorHinge(bool opening) { m_impl->playDoorHinge(opening); }
void WeaponAudioEngine::playDoorSlide(bool opening) { m_impl->playDoorSlide(opening); }
void WeaponAudioEngine::playDoorBreach() { m_impl->playDoorBreach(); }
void WeaponAudioEngine::playGlassShatter(float distMeters, float stereoPan) { m_impl->playGlassShatter(distMeters, stereoPan); }
void WeaponAudioEngine::playMaterialImpact(uint8_t matKind, float distMeters, float stereoPan) { m_impl->playMaterialImpact(matKind, distMeters, stereoPan); }
void WeaponAudioEngine::playCarDoor(bool opening) { m_impl->playCarDoor(opening); }
void WeaponAudioEngine::playCarStarter(uint8_t kind) { m_impl->playCarStarter(kind); }
void WeaponAudioEngine::playCarCrash(float severity01) { m_impl->playCarCrash(severity01); }
void WeaponAudioEngine::playFootstep(unsigned surface, float weight, bool left) { m_impl->playFootstep(surface, weight, left); }
void WeaponAudioEngine::playSuspClunk(float intensity01) { m_impl->playSuspClunk(intensity01); }
void WeaponAudioEngine::playDebrisBounce(uint8_t category, float speedMps, float distMeters, float stereoPan) { m_impl->playDebrisBounce(category, speedMps, distMeters, stereoPan); }
void WeaponAudioEngine::playRebarClang(float intensity01, float distMeters, float stereoPan) { m_impl->playRebarClang(intensity01, distMeters, stereoPan); }
void WeaponAudioEngine::playPipeHiss(float intensity01, float distMeters, float stereoPan) { m_impl->playPipeHiss(intensity01, distMeters, stereoPan); }
void WeaponAudioEngine::playTimberGroan(float intensity01, float distMeters, float stereoPan) { m_impl->playTimberGroan(intensity01, distMeters, stereoPan); }
void WeaponAudioEngine::updateVehicleAudio(const VehicleAudioState& st) { m_impl->updateVehicleAudio(st); }
void WeaponAudioEngine::clearVehicleAudio() { m_impl->clearVehicleAudio(); }
void WeaponAudioEngine::shutdown() { m_impl->shutdown(); }

} // namespace aether
