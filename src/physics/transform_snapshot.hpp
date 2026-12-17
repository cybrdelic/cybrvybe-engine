#pragma once

#include "ecs/ecs.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <execution>
#include <unordered_map>

namespace aether {

// A transform may be edited directly and animation can write PrevTransform
// independently. Reuse a matrix only for bit-identical inputs, and restore it
// whenever the destination differs. No borrowed ECS pointers survive a frame.
class TransformSnapshot {
    std::vector<Transform> inputs;
    std::vector<PrevTransform> outputs;
    std::vector<u32> dstIndex; // dense index into previous->data(), or ~0u if none
    u64 cachedTfVer = 0;
    u64 cachedPrevVer = 0;
    std::size_t cachedTfCount = 0;
    std::size_t cachedPrevCount = 0;
    bool aligned = false;
public:
    void update(Registry& reg) {
        auto* current = reg.components<Transform>();
        auto* previous = reg.components<PrevTransform>();
        if (!previous || !current) return;
        const auto& src = current->data();
        auto& dst = previous->data();
        const auto& ids = current->entities();
        const auto& prevIds = previous->entities();
        const std::size_t count = src.size();
        if (count < 512) {
            for (std::size_t i = 0; i < count; ++i) {
                if (previous->has(ids[i])) previous->get(ids[i]).matrix = src[i].matrix();
            }
            return;
        }
        // O(1) pool-membership check via SparsePool::structureVersion() — avoids 340 KB memcmp every frame!
        const u64 tfVer = current->structureVersion();
        const u64 prevVer = previous->structureVersion();
        if (tfVer != cachedTfVer || prevVer != cachedPrevVer ||
            ids.size() != cachedTfCount || prevIds.size() != cachedPrevCount) {
            cachedTfVer = tfVer;
            cachedPrevVer = prevVer;
            cachedTfCount = ids.size();
            cachedPrevCount = prevIds.size();
            aligned = (ids.size() == prevIds.size()) &&
                      (std::memcmp(ids.data(), prevIds.data(), ids.size() * sizeof(Entity)) == 0);
            inputs.clear();
            outputs.clear();
            if (!aligned) {
                dstIndex.assign(count, ~0u);
                std::unordered_map<Entity, u32> prevPos;
                prevPos.reserve(prevIds.size() * 2u);
                for (std::size_t k = 0; k < prevIds.size(); ++k) prevPos[prevIds[k]] = static_cast<u32>(k);
                for (std::size_t i = 0; i < count; ++i) {
                    auto it = prevPos.find(ids[i]);
                    if (it != prevPos.end()) dstIndex[i] = it->second;
                }
            } else {
                dstIndex.clear();
            }
        }
        const auto retained = inputs.size();
        inputs.resize(count);
        outputs.resize(count);
        constexpr std::size_t chunk = 64;
        constexpr std::size_t slices = 16;
        std::array<std::size_t, slices> sliceIdx{};
        for (std::size_t s = 0; s < slices; ++s) sliceIdx[s] = s;
        auto runSlice = [&](std::size_t s) {
            const std::size_t start = ((count * s / slices) / chunk) * chunk;
            const std::size_t end   = (s + 1 == slices) ? count : (((count * (s + 1) / slices) / chunk) * chunk);
            if (aligned) {
                for (std::size_t i = start; i < end; i += chunk) {
                    const auto n = std::min(chunk, end - i);
                    if (i + n > retained || std::memcmp(src.data() + i, inputs.data() + i, n * sizeof(Transform))) {
                        for (auto j = i; j < i + n; ++j) {
                            inputs[j] = src[j];
                            outputs[j].matrix = src[j].matrix();
                            dst[j] = outputs[j];
                        }
                    } else if (std::memcmp(outputs.data() + i, dst.data() + i, n * sizeof(PrevTransform))) {
                        std::copy_n(outputs.data() + i, n, dst.data() + i);
                    }
                }
            } else {
                for (std::size_t i = start; i < end; i += chunk) {
                    const auto n = std::min(chunk, end - i);
                    if (i + n > retained || std::memcmp(src.data() + i, inputs.data() + i, n * sizeof(Transform))) {
                        for (auto j = i; j < i + n; ++j) {
                            inputs[j] = src[j];
                            const u32 di = dstIndex[j];
                            if (di != ~0u) {
                                outputs[j].matrix = src[j].matrix();
                                dst[di] = outputs[j];
                            }
                        }
                    } else {
                        for (auto j = i; j < i + n; ++j) {
                            const u32 di = dstIndex[j];
                            if (di != ~0u && std::memcmp(&outputs[j], &dst[di], sizeof(PrevTransform))) {
                                dst[di] = outputs[j];
                            }
                        }
                    }
                }
            }
        };
#ifdef _MSC_VER
        std::for_each(std::execution::par, sliceIdx.begin(), sliceIdx.end(), runSlice);
#else
        for (std::size_t s : sliceIdx) runSlice(s);
#endif
    }
};

} // namespace aether
