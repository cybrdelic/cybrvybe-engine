#pragma once

#include "scene/mesh.hpp"
#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace aether::mesh_clusters {

// Split only static, opaque, widely scattered groups into tight 32m spatial BLAS clusters.
// Ownership is by triangle centroid; bounds are the union of full triangles including seam vertices.
inline bool splitWideStaticMesh(const MeshData& src, std::vector<MeshData>& parts) {
    if (!parts.empty()) return false;
    const auto span = src.aabbMax - src.aabbMin;
    const float maxXZ = std::max(span.x, span.z);
    const float minXZ = std::min(span.x, span.z);
    const bool wide = (span.x >= 160.f && span.z >= 70.f) || (maxXZ >= 160.f && minXZ >= 40.f);
    if (src.dynamic || src.alphaTested || src.deform.kind || src.indices.size() > 3 * 6000000 || src.indices.size() < 3 * 64 ||
        src.indices.size() % 3 || !wide || src.name.starts_with("Coast ") || src.name.starts_with("IVC/")) {
        return false;
    }
    constexpr double cellWidth = 32.0;
    constexpr double invThreeCell = 1.0 / (3.0 * cellWidth);
    const int minCx = static_cast<int>(std::floor(static_cast<double>(src.aabbMin.x) / cellWidth)) - 1;
    const int maxCx = static_cast<int>(std::floor(static_cast<double>(src.aabbMax.x) / cellWidth)) + 1;
    const int minCz = static_cast<int>(std::floor(static_cast<double>(src.aabbMin.z) / cellWidth)) - 1;
    const int maxCz = static_cast<int>(std::floor(static_cast<double>(src.aabbMax.z) / cellWidth)) + 1;
    const i64 gridW = static_cast<i64>(maxCx) - static_cast<i64>(minCx) + 1;
    const i64 gridH = static_cast<i64>(maxCz) - static_cast<i64>(minCz) + 1;

    std::vector<std::vector<u32>> nonEmptyBuckets;
    if (gridW > 0 && gridH > 0 && gridW * gridH <= 4096) {
        std::vector<std::vector<u32>> grid(static_cast<std::size_t>(gridW * gridH));
        for (size_t f = 0; f < src.indices.size(); f += 3) {
            glm::dvec3 sum(0.);
            for (size_t j = 0; j < 3; j++) {
                const auto vi = src.indices[f + j];
                if (vi >= src.vertices.size()) return false;
                sum += glm::dvec3(src.vertices[vi].position);
            }
            if (!(std::abs(sum.x) < 1.e7 && std::abs(sum.z) < 1.e7)) return false;
            const int cx = std::clamp(int(std::floor(sum.x * invThreeCell)), minCx, maxCx);
            const int cz = std::clamp(int(std::floor(sum.z * invThreeCell)), minCz, maxCz);
            auto& bucket = grid[static_cast<std::size_t>(cx - minCx) * static_cast<std::size_t>(gridH) + static_cast<std::size_t>(cz - minCz)];
            bucket.insert(bucket.end(), src.indices.data() + f, src.indices.data() + f + 3);
        }
        for (auto& b : grid) {
            if (!b.empty()) nonEmptyBuckets.push_back(std::move(b));
        }
    } else {
        using Cell = std::pair<int, int>;
        std::map<Cell, std::vector<u32>> buckets;
        for (size_t f = 0; f < src.indices.size(); f += 3) {
            glm::dvec3 sum(0.);
            for (size_t j = 0; j < 3; j++) {
                const auto vi = src.indices[f + j];
                if (vi >= src.vertices.size()) return false;
                sum += glm::dvec3(src.vertices[vi].position);
            }
            if (!(std::abs(sum.x) < 1.e7 && std::abs(sum.z) < 1.e7)) return false;
            auto& bucket = buckets[{int(std::floor(sum.x * invThreeCell)), int(std::floor(sum.z * invThreeCell))}];
            bucket.insert(bucket.end(), src.indices.data() + f, src.indices.data() + f + 3);
        }
        nonEmptyBuckets.reserve(buckets.size());
        for (auto& [cell, indices] : buckets) nonEmptyBuckets.push_back(std::move(indices));
    }
    if (nonEmptyBuckets.size() < 2 || nonEmptyBuckets.size() > 128) return false;
    std::vector<u32> remap(src.vertices.size(), ~0u);
    parts.reserve(nonEmptyBuckets.size());
    for (const auto& indices : nonEmptyBuckets) {
        auto& dst = parts.emplace_back();
        dst.name = src.name;
        dst.indices.reserve(indices.size());
        for (auto id : indices) {
            auto& slot = remap[id];
            if (slot == ~0u) {
                slot = static_cast<u32>(dst.vertices.size());
                dst.vertices.push_back(src.vertices[id]);
            }
            dst.indices.push_back(slot);
        }
        for (auto id : indices) remap[id] = ~0u;
        computeBounds(dst);
    }
    return true;
}

} // namespace aether::mesh_clusters
