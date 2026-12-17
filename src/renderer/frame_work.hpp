#pragma once
#include "core/engine_config.hpp"
#include "core/types.hpp"
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include "core/street_perf.hpp"
#include <vector>

namespace aether {

// Private visual comparisons use the same simulation clock, with no profiler.
inline const bool referenceFrameWork = street_perf::baseline ||
    (aether::envCStr("CYBRVYBE_AGENT_SESSION") && aether::envCStr("CYBRVYBE_LIVE_CHECK") &&
     aether::envCStr("CYBRVYBE_RENDER_REFERENCE"));

// The fluid solver needs type-6 contacts even when there are no sprites.
// Only advance the tail on real particle dispatches, never on sim-only steps.
struct ParticleWork {
    float remaining = 0.f;
    bool simulate = false;
    bool prepare = false;

    void plan(bool entries, bool source, bool dof, bool pyro, bool fog, bool dlss, bool baseline) {
        if (source) remaining = 3.1f; // maxLife <= 3 s in particles_sim.comp, plus rounding margin
        simulate = entries && (baseline || source || remaining > 0.f);
        // Without composition, both bloom and the tone mapper read the same
        // full-resolution RGBA16F DLSS color directly. Keep native resampling.
        prepare = dof || simulate || (pyro && !dlss) || (entries && (fog || pyro || !dlss));
    }

    void dispatched(float dt) {
        remaining = std::max(0.f, remaining - std::clamp(dt, .004f, .05f));
    }
};

// Materials may be edited in place without a scene version change. Compare
// CPU bytes, never read back the mapped upload heap. Flush one enclosing span.
struct MaterialUpload {
    struct Range { size_t first, end; };
    std::vector<MaterialGPU> source;
    i32 textureCount = -1;

    template<class Entries>
    bool hasChanges(const Entries& materials, i32 textures, bool baseline) const {
        if (baseline || textures != textureCount || materials.size() != source.size()) return true;
        for (size_t i = 0; i < materials.size(); ++i) {
            if (std::memcmp(&source[i], &materials[i].gpu, sizeof(MaterialGPU)) != 0) return true;
        }
        return false;
    }

    template<class Entries>
    Range write(const Entries& materials, i32 textures, void* mapped, bool baseline) {
        const size_t count = materials.size();
        const size_t reusable = !baseline && textures == textureCount ? source.size() : 0;
        source.resize(count);
        textureCount = textures;
        Range changed{count, 0};
        auto clamp = [textures](i32 v) { return v >= 0 && v < textures ? v : -1; };
        for (size_t i = 0; i < count; ++i) {
            const auto& src = materials[i].gpu;
            if (i < reusable && !std::memcmp(&source[i], &src, sizeof(src))) continue;
            source[i] = src;
            MaterialGPU dst = src;
            dst.albedoTex = clamp(src.albedoTex);
            dst.normalTex = clamp(src.normalTex);
            dst.mrTex = clamp(src.mrTex);
            dst.emissiveTex = clamp(src.emissiveTex);
            std::memcpy(static_cast<char*>(mapped) + i * sizeof(dst), &dst, sizeof(dst));
            changed.first = std::min(i, changed.first);
            changed.end = i + 1;
        }
        return changed;
    }
};

} // namespace aether
