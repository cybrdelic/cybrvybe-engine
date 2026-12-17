#pragma once

#include "core/engine_config.hpp"
#include "core/log.hpp"
#include "scene/scene.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <execution>
#include <numeric>
#include <string_view>
#include <vector>

namespace aether::wind {

// Scene-agnostic local wind simulation for fronds, canopies, grass, hedges, hair & cloth.
// Hot culling & spring fields are packed into the first 64-byte cache line so distant settled
// grass rejects on a single cache line instead of touching both mat4s.
struct Breeze {
    enum Kind { Palm = 0, Grass = 1, Hedge = 2, Conifer = 0 } kind = Palm;
    glm::vec3 pivot{}, lever{};
    float frequency{}, compliance{};
    bool settled = false;       // offset 36: same 64B cache line as kind & pivot
    float deferredWind = 0.f;
    u32 version = 1u;
    glm::vec3 bend{}, velocity{};
    glm::mat4 current{1.f}, previous{1.f};
};

struct Contact {
    glm::vec3 point{}, velocity{};
    float radius = 0.f;
};

inline Contact brush;
inline float windSpeed = 3.6f;

inline bool weatherEnabled() {
    static const bool on = [] {
        const char* test = aether::envCStr("IV_WEATHER_TEST");
        return !test || std::string_view(test) != "before";
    }();
    return on;
}

// Shared advecting gust field sampled identically by foliage, canopies, avatar hair & clothing.
inline glm::vec3 sampleWindVelocity(const glm::vec3& worldPos, float t, float speed = windSpeed) {
    if (!weatherEnabled() || speed <= 1e-4f) return glm::vec3(0.f);
    const glm::vec3 dir(.8f, 0.f, -.6f), side(.6f, 0.f, .8f);
    const float x = glm::dot(worldPos, dir) - speed * t;
    const float z = glm::dot(worldPos, side);
    const float gust = 1.f + .29f * std::sin(.53f * x + .31f * z)
                           + .19f * std::sin(1.18f * x - .41f * z)
                           + .09f * std::sin(2.70f * x + 1.33f * z);
    return speed * gust * (dir + .18f * std::sin(.88f * x + .24f * z) * side);
}

inline void advance(Breeze& b, float t, float dt, float speed, float ampScale = 1.f) {
    b.previous = b.current;
    const auto center = b.pivot + .55f * b.lever;
    const auto wind = sampleWindVelocity(center, t, speed) * ampScale;
    auto target = b.compliance * glm::length(wind) * wind;
    if (brush.radius > 0 && b.kind != Breeze::Palm && std::abs(center.y - brush.point.y) < 1.65f) {
        glm::vec3 away = center - brush.point;
        away.y = 0;
        float d = glm::length(away);
        float amount = 1 - glm::smoothstep(.08f, brush.radius, d);
        target += amount * (away * (.45f / std::max(.04f, d)) + .032f * brush.velocity);
    }
    if (b.kind == Breeze::Palm) target = glm::cross(glm::normalize(b.lever), target);
    const float limit = b.kind == Breeze::Grass ? .36f : (b.kind == Breeze::Palm ? .105f : .065f);
    target *= limit / std::max(limit, glm::length(target));
    const float w = b.frequency;
    const float decay = std::exp(-w * dt);
    const auto dx = b.bend - target;
    const auto kick = b.velocity + w * dx;
    b.bend = target + (dx + dt * kick) * decay;
    b.velocity = (b.velocity - w * dt * kick) * decay;
    if (speed == 0.f && glm::length(b.bend) < 1.e-6f) { b.bend = {}; b.velocity = {}; }
    glm::mat4 m(1.f);
    if (b.kind == Breeze::Palm) {
        float a = glm::length(b.bend);
        if (a > 1.e-7f) m = glm::mat4_cast(glm::angleAxis(a, b.bend / a));
    } else {
        m[1] += glm::vec4(b.bend, 0.f);
    }
    m[3] = glm::vec4(b.pivot - glm::mat3(m) * b.pivot, 1.f);
    b.current = m;
}

// Per-leaflet torsional deformation state (GPU compute deform or CPU fallback).
struct Leaflets {
    std::vector<VertexGPU> rest;
    std::vector<glm::vec2> modes;
    glm::mat4 world{1.f};
    bool bent = false;
};

inline bool flexPinnae(MeshData& mesh, Leaflets& state, const Breeze& b,
                       const glm::vec3& eye, float t, float dt, float speed,
                       u32 frondFrame, const glm::vec3* camFwd = nullptr) {
    auto& deform = mesh.deform;
    const bool gpu = deform.ready && deform.kind == 1;
    const bool cpu = !gpu || deform.validate;
    constexpr size_t stride = 17 * 5;
    const auto blades = mesh.vertices.size() / stride;
    auto reset = [&] {
        if (cpu) mesh.vertices.swap(state.rest);
        state.rest.clear();
        state.modes.clear();
        state.bent = false;
        if (gpu) {
            deform.frame.assign(blades * sizeof(glm::vec4), 0);
            deform.pending = true;
        }
        mesh.gpuDirty = true;
    };
    const glm::vec3 toCenter = (b.pivot + .55f * b.lever) - eye;
    const float d2 = glm::dot(toCenter, toCenter);
    if (d2 >= 64.f && !state.bent) return false;
    const float distance = std::sqrt(d2);
    const bool behindCam = camFwd && (distance > 2.2f) && (glm::dot(toCenter, *camFwd) < -0.25f * distance);
    const float lod = behindCam ? 0.f : (1.f - glm::smoothstep(4.f, 8.f, distance));
    if (lod == 0.f && !state.bent) return false;
    if (lod == 0.f) {
        reset();
        return true;
    }
    const u32 frondHash = static_cast<u32>(std::llround(b.pivot.x * 37.f + b.pivot.z * 73.f));
    if (distance > 5.0f && ((frondFrame + frondHash) & 1u) != 0u) return false;
    if (!state.bent) {
        if (speed == 0.f) return false;
        if (cpu) state.rest = mesh.vertices;
        state.modes.assign(mesh.vertices.size() / stride, glm::vec2(0.f));
        state.bent = true;
    }
    if (gpu) {
        deform.frame.resize(blades * sizeof(glm::vec4));
        std::memset(deform.frame.data(), 0, deform.frame.size());
        deform.pending = true;
    }
    const glm::vec3 wind(.8f, 0.f, -.6f);
    const auto localWind = glm::normalize(glm::inverse(glm::mat3(state.world)) * wind);
    bool settled = true;
    for (size_t k = 0; k < state.modes.size(); ++k) {
        const auto* src = (cpu ? state.rest : mesh.vertices).data() + stride * k;
        auto* dst = mesh.vertices.data() + stride * k;
        const auto arm = src[82].position - src[2].position;
        float span = glm::length(arm);
        if (span < .001f) continue;
        glm::vec3 axis = glm::cross(arm / span, localWind);
        const float drag = glm::length(axis);
        if (drag < .001f) continue;
        axis /= drag;
        auto root = glm::vec3(state.world * glm::vec4(src[2].position, 1.f));
        float along = glm::dot(root, wind) - speed * t;
        float lateral = .6f * root.x + .8f * root.z;
        float gust = 1.f + .29f * std::sin(.53f * along + .31f * lateral)
                         + .19f * std::sin(1.18f * along - .41f * lateral)
                         + .16f * std::sin(3.1f * along + 2.7f * lateral + src[2].v);
        const float target = std::min(.27f, .018f * span * span * drag * speed * speed * gust * gust);
        const float w = 12.f / std::sqrt(std::max(.08f, span));
        auto& mode = state.modes[k];
        const float d = mode.x - target, j = mode.y + w * d, decay = std::exp(-w * dt);
        mode = {target + (d + dt * j) * decay, (mode.y - w * dt * j) * decay};
        settled &= std::abs(mode.x) < 1.e-6f;
        if (gpu) {
            const glm::vec4 packet(axis, mode.x * lod);
            std::memcpy(deform.frame.data() + k * sizeof(packet), &packet, sizeof(packet));
            if (!cpu) continue;
        }
        glm::vec3 center = src[2].position;
        for (int row = 1; row <= 16; ++row) {
            int i = row * 5 + 2;
            float s = (float(row) - .5f) / 16.f;
            float angle = mode.x * lod * s * (2.f - s);
            auto rot = glm::mat3_cast(glm::normalize(glm::quat(1.f, .5f * angle * axis)));
            center += rot * (src[i].position - src[i - 5].position);
            for (int v = i - 2; v <= i + 2; v++) {
                dst[v].position = center + rot * (src[v].position - src[i].position);
                dst[v].normal = rot * src[v].normal;
                dst[v].tangent = glm::vec4(rot * glm::vec3(src[v].tangent), src[v].tangent.w);
            }
        }
    }
    if (speed == 0.f && settled) {
        reset();
    }
    mesh.gpuDirty = true;
    return true;
}

inline void stepBreeze(Scene& scene, float t, float dt, const glm::vec3& eye,
                       const glm::vec3* camFwd = nullptr) {
    auto& reg = scene.registry();
    auto* gusts = reg.components<Breeze>();
    if (!gusts || gusts->entities().empty()) return;
    auto& breezeData = gusts->data();
    const size_t nPatches = breezeData.size();
    struct Work { MeshData* mesh; Leaflets* state; const Breeze* breeze; bool moved = false; };
    thread_local std::vector<Work> blades;
    blades.clear();
    auto* leaves = reg.components<Leaflets>();
    const auto* renderers = reg.components<MeshRenderer>();
    const float curWind = windSpeed;
    const float clampedDt = std::clamp(dt, 0.f, .1f);

    static u32 s_frondFrame = 0;
    static float s_lastT = -1.f;
    if (t != s_lastT) { s_lastT = t; ++s_frondFrame; }
    const u32 frondFrame = s_frondFrame;

    std::atomic<bool> moving{false};
    auto stepSlice = [&](size_t begin, size_t end) {
        bool localMoving = false;
        for (size_t i = begin; i < end; ++i) {
            auto& b = breezeData[i];
            const glm::vec3 toPivot = b.pivot - eye;
            const float d2 = glm::dot(toPivot, toPivot);
            float grassAmp = 1.f;
            if (b.kind == Breeze::Grass && camFwd) {
                if (d2 > 676.f && b.settled) continue;
                const float dist = std::sqrt(d2);
                const float behindFade = (dist > 6.5f)
                    ? glm::smoothstep(-0.45f, -0.10f, glm::dot(toPivot, *camFwd) / std::max(0.01f, dist))
                    : 1.0f;
                grassAmp = (1.f - glm::smoothstep(15.f, 24.f, dist)) * behindFade;
                if (grassAmp <= 0.001f && glm::dot(b.bend, b.bend) < 1.e-8f && glm::dot(b.velocity, b.velocity) < 1.e-8f) {
                    if (b.previous != b.current) {
                        b.previous = b.current;
                        ++b.version;
                        b.settled = false;
                    } else {
                        b.settled = true;
                    }
                    continue;
                }
                b.settled = false;
            }
            if (camFwd && b.kind != Breeze::Grass && d2 > 3600.f && dt > 0.f && curWind > 0.f) {
                const float interval = d2 > 14400.f ? .080f : .040f;
                if (b.deferredWind + dt < interval) {
                    b.deferredWind += dt;
                    if (b.previous != b.current) {
                        b.previous = b.current;
                        ++b.version;
                        b.settled = false;
                    } else {
                        b.settled = true;
                    }
                    continue;
                }
            }
            advance(b, t, std::clamp(dt + b.deferredWind, 0.f, .1f), curWind, grassAmp);
            b.deferredWind = 0.f;
            const bool patchMoved = (b.current != b.previous);
            if (patchMoved) {
                ++b.version;
                b.settled = false;
            } else if (dt > 0.f && (b.kind != Breeze::Grass || (glm::dot(b.bend, b.bend) < 1e-8f && glm::dot(b.velocity, b.velocity) < 1e-8f))) {
                b.settled = true;
            }
            localMoving |= patchMoved;
        }
        if (localMoving) moving.store(true, std::memory_order_relaxed);
    };

#ifdef _MSC_VER
    if (nPatches >= 512u) {
        constexpr size_t kSlices = 16u;
        size_t sliceIds[kSlices];
        std::iota(std::begin(sliceIds), std::end(sliceIds), size_t(0));
        const size_t chunk = (nPatches + kSlices - 1u) / kSlices;
        std::for_each(std::execution::par, std::begin(sliceIds), std::end(sliceIds), [&](size_t s) {
            const size_t lo = s * chunk;
            const size_t hi = std::min(nPatches, lo + chunk);
            if (lo < hi) stepSlice(lo, hi);
        });
    } else
#endif
    {
        stepSlice(0, nPatches);
    }

    if (leaves && renderers && !leaves->entities().empty()) {
        const auto& leafEntities = leaves->entities();
        auto& leafData = leaves->data();
        auto& meshes = scene.meshes();
        for (size_t i = 0; i < leafEntities.size(); ++i) {
            const Entity e = leafEntities[i];
            if (!gusts->has(e) || !renderers->has(e)) continue;
            const auto& b = gusts->get(e);
            auto& state = leafData[i];
            const glm::vec3 toCenter = (b.pivot + .55f * b.lever) - eye;
            const float d2 = glm::dot(toCenter, toCenter);
            if (!state.bent && (curWind <= 0.f || d2 >= 64.f)) continue;
            const float dist = std::sqrt(d2);
            const bool behindCam = camFwd && (dist > 2.2f) && (glm::dot(toCenter, *camFwd) < -0.25f * dist);
            if (state.bent || (curWind > 0.f && dist < 8.f && !behindCam)) {
                blades.push_back({&meshes[renderers->get(e).meshId], &state, &b});
            }
        }
    }

    auto tick = [&](Work& w) {
        w.moved = flexPinnae(*w.mesh, *w.state, *w.breeze, eye, t, clampedDt, curWind, frondFrame, camFwd);
    };
#ifdef _MSC_VER
    if (blades.size() > 4) std::for_each(std::execution::par, blades.begin(), blades.end(), tick);
    else
#endif
    for (auto& w : blades) tick(w);
    bool anyMoved = moving.load(std::memory_order_relaxed);
    for (const auto& w : blades) anyMoved |= w.moved;
    if (anyMoved) scene.bumpVisualVersion();
}

// Partition regular repeating frond/blade geometry into independent segments without duplicating or resampling vertices.
inline bool partition(const MeshData& mesh, size_t n, std::vector<MeshData>& pieces) {
    if (!n || mesh.vertices.empty() || mesh.vertices.size() % n || mesh.indices.size() % 3) return false;
    const size_t stride = mesh.vertices.size() / n;
    pieces.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto& dst = pieces[i];
        dst.name = mesh.name + " / " + std::to_string(i);
        dst.alphaTested = mesh.alphaTested;
        dst.vertices.assign(mesh.vertices.begin() + i * stride, mesh.vertices.begin() + (i + 1) * stride);
        computeBounds(dst);
    }
    for (size_t k = 0; k < mesh.indices.size(); k += 3) {
        const auto j = mesh.indices[k] / stride;
        if (j >= n) return false;
        for (int a = 0; a < 3; ++a) {
            auto index = mesh.indices[k + a];
            if (index / stride != j) return false;
            pieces[j].indices.push_back(static_cast<u32>(index % stride));
        }
    }
    return std::all_of(pieces.begin(), pieces.end(), [](const auto& m) { return !m.indices.empty(); });
}

} // namespace aether::wind
