#pragma once
#include "core/types.hpp"
#include <array>
#include <algorithm>
#include <cmath>

namespace aether {
// Binding 17 after the fire emitter range (MAX_PARTICLE_EMITTERS = 24).
// Layout: [0]=header, [1..16]=spatial batch bounds, [17..272]=256 skidmark segments, [273..400]=128 volumetric/fx clouds.
// Cloud mode in cloud.extra.w:
//   0 = velocity-aligned curling tire smoke (with optional red brake-glow in cloud.params.w)
//   1 = incandescent ballistic crash/scrape sparks
//   2 = exhaust backfire flame burst (Supra 2JZ / Nova V8)
//   3 = crash plaster/road impact dust cloud
//   4 = under-hood damaged radiator steam / severed copper pipe water mist
// ZERO impact on fastDryRR / m_hasActiveParticleSources!
struct TireTraces {
    static constexpr unsigned batches = 16, batchSize = 16, capacity = batches * batchSize, clouds = 128;
    static constexpr unsigned start = 1 + batches, vapor = start + capacity, words = vapor + clouds;
    std::array<ParticleEmitterGPU, words> gpu{};
    struct Contact { glm::vec3 last{}; float delay{}; bool valid{}; glm::vec3 lastEmission{}; float lastTime = -10.f; };
    std::array<Contact, 4> wheel{};
    unsigned cursor{}, puff{};
    float time{};

    void advance(float dt) {
        time += dt;
        auto& header = gpu[0].params;
        header.x = time;
        if (time > header.z) header.y = 0.f;
        if (time > header.w) gpu[0].extra.x = 0.f;
    }

    void pushCloud(glm::vec3 pos, glm::vec3 span, glm::vec3 velDrift, float strength, float rise, float swirl, float glow, float mode, float ttl) {
        auto& h = gpu[0];
        auto& cloud = gpu[vapor + (puff++ % clouds)];
        cloud.posRadius  = glm::vec4(pos, time);
        cloud.colorPower = glm::vec4(span, ttl);
        cloud.params     = glm::vec4(strength, rise, swirl, glow);
        cloud.extra      = glm::vec4(velDrift, mode);
        h.extra.x = float(std::min(puff, clouds));
        h.params.w = std::max(h.params.w, time + ttl + 0.1f);
    }

    void emitSparkBurst(glm::vec3 pos, glm::vec3 normal, glm::vec3 vehVel, float severity) {
        const int n = std::clamp(int(6 + severity * 6.0f), 6, 12);
        for (int k = 0; k < n; ++k) {
            const float a = float((puff + k * 7) % 19) * 0.331f;
            const float b = float((puff + k * 11) % 13) * 0.242f;
            glm::vec3 dir = normal * (2.8f + 4.2f * severity)
                          + glm::vec3(std::cos(a) * 3.4f, 1.2f + 2.6f * std::abs(std::sin(b)), std::sin(a) * 3.4f)
                          + vehVel * 0.30f;
            pushCloud(pos + normal * 0.025f, dir * 0.042f, dir, 0.90f + 0.45f * severity, 1.0f, float(k), 1.0f, 1.0f, 0.24f + 0.18f * std::abs(std::cos(a)));
        }
    }

    void emitExhaustFlame(glm::vec3 pos, glm::vec3 backDir, glm::vec3 vehVel, float strength) {
        pushCloud(pos, backDir * (0.28f + 0.24f * strength), vehVel * 0.65f + backDir * 4.5f,
                  std::clamp(strength, 0.25f, 1.2f), 0.15f, 0.0f, 1.0f, 2.0f, 0.13f);
    }

    void emitDustOrSteam(glm::vec3 pos, glm::vec3 driftVel, float strength, bool steam) {
        pushCloud(pos, glm::vec3(0.0f, steam ? 0.18f : 0.10f, 0.0f), driftVel,
                  std::clamp(strength, 0.15f, 1.0f), steam ? 1.35f : 0.45f,
                  0.14f * float(int(puff % 7) - 3), 0.0f, steam ? 4.0f : 3.0f, steam ? 1.85f : 2.15f);
    }

    // Compact realistic plaster/gypsum/concrete impact dust plume (0.25-0.75m, drag-damped, 0 penalty to fastDryRR!)
    void emitPlasterDustBurst(glm::vec3 pos, glm::vec3 normal, float severity) {
        const int n = std::clamp(int(2 + severity * 2.5f), 2, 4);
        for (int k = 0; k < n; ++k) {
            const float a = float((puff + k * 5) % 17) * 0.369f;
            glm::vec3 spread(std::cos(a) * 0.32f, 0.14f + 0.12f * float(k), std::sin(a) * 0.32f);
            glm::vec3 drift = normal * (0.48f + 0.52f * severity) + spread * (0.45f + 0.40f * severity);
            pushCloud(pos + normal * (0.025f + 0.020f * float(k)),
                      glm::vec3(0.0f, 0.06f, 0.0f), drift,
                      std::clamp(0.32f + 0.42f * severity, 0.22f, 0.85f),
                      0.25f, 0.14f * float(int(puff % 7) - 3), 0.0f, 3.0f, 0.65f + 0.38f * severity);
        }
    }

    // Pressurized severed-pipe water mist jet (uses steam/mist mode=4!)
    void emitWaterMistJet(glm::vec3 pos, glm::vec3 normal, float severity) {
        const int n = std::clamp(int(2 + severity * 3.0f), 2, 4);
        for (int k = 0; k < n; ++k) {
            const float a = float((puff + k * 7) % 13) * 0.483f;
            glm::vec3 drift = normal * (1.45f + 0.90f * severity) + glm::vec3(std::cos(a) * 0.35f, 0.55f, std::sin(a) * 0.35f);
            pushCloud(pos + normal * 0.05f, glm::vec3(0.0f, 0.16f, 0.0f), drift,
                      std::clamp(0.42f + 0.38f * severity, 0.30f, 0.90f),
                      1.10f, 0.12f * float(int(puff % 5) - 2), 0.0f, 4.0f, 1.55f);
        }
    }

    void sample(unsigned i, glm::vec3 p, float watts, float width, float dt, bool grounded,
                glm::vec3 wakeVel = glm::vec3(0.0f), float brakeGlow = 0.0f) {
        auto& w = wheel[i];
        w.delay = std::max(0.f, w.delay - dt);
        const float intensity = std::clamp((watts - 950.f) / 10500.f, 0.f, 1.f);
        if (!grounded || intensity <= 0.f) { w.valid = false; w.lastTime = -10.f; return; }
        auto& h = gpu[0];
        // Realistic threshold so sustained slides and burnouts build dense curling rubber plumes!
        const float vaporStrength = std::clamp((watts - 5200.f) / 22000.f, 0.f, 1.f);
        if (vaporStrength <= 0.f) w.lastTime = -10.f;
        if (vaporStrength > 0.f && w.delay <= 0.f) {
            const float elapsed = time - w.lastTime;
            const auto span = (elapsed > 0.f && elapsed < 0.20f && glm::distance(p, w.lastEmission) < 8.f)
                ? (p - w.lastEmission) : glm::vec3(0.f);
            // Velocity-aligned wake drift + gentle onshore coastal breeze (+X/-Z)
            glm::vec3 drift = wakeVel * 0.24f + glm::vec3(0.32f, 0.58f + 0.12f * float(puff % 5), -0.18f);
            pushCloud(p - 0.5f * span + glm::vec3(0.f, 0.11f, 0.f), span, drift,
                      vaporStrength, 1.0f + 0.10f * float(puff % 5), 0.15f * float(int(puff % 7) - 3),
                      brakeGlow, 0.0f, 2.75f);
            w.lastEmission = p;
            w.lastTime = time;
            w.delay = 0.068f;
        }
        const float d = glm::distance(w.last, p);
        if (!w.valid || d > 1.5f) { w.last = p; w.valid = true; return; }
        if (d < 0.19f) return;
        const unsigned index = cursor++ % capacity;
        auto& seg = gpu[start + index];
        seg.posRadius  = glm::vec4(w.last, width);
        seg.colorPower = glm::vec4(p, intensity);
        seg.params.x   = time;
        auto& bounds = gpu[1 + index / batchSize];
        const auto lo = glm::min(w.last, p) - 0.26f, hi = glm::max(w.last, p) + 0.26f;
        if (index % batchSize == 0) {
            bounds.posRadius = glm::vec4(lo, 0.f);
            bounds.colorPower = glm::vec4(hi, 0.f);
            if (cursor > capacity) for (unsigned k = 1; k < batchSize; ++k) {
                const auto& tail = gpu[start + index + k];
                bounds.posRadius = glm::min(bounds.posRadius, glm::min(tail.posRadius, tail.colorPower) - 0.26f);
                bounds.colorPower = glm::max(bounds.colorPower, glm::max(tail.posRadius, tail.colorPower) + 0.26f);
            }
        }
        bounds.posRadius = glm::min(bounds.posRadius, glm::vec4(lo, 0.f));
        bounds.colorPower = glm::max(bounds.colorPower, glm::vec4(hi, 0.f));
        w.last = p;
        h.params.y = float(std::min(cursor, capacity));
        h.params.z = time + 48.f;
    }
};
}
