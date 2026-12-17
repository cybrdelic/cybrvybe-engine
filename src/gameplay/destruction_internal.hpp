#pragma once

#include "core/engine_config.hpp"
#include "core/street_perf.hpp"
#include "core/log.hpp"
#include "gameplay/destruction.hpp"
#include "gameplay/structural.hpp"
#include "gameplay/weapon_audio.hpp"
#include "gameplay/vehicle_sim.hpp"
#include "gameplay/street_save.hpp"
#include "scene/scene.hpp"
#include "scene/mesh.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <execution>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <locale>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace aether {

struct StructuralWorld {
    struct Site {
        struct HitCluster { glm::vec3 center{0.0f}; f32 accumRadius = 0.0f; };
        u32 original{}, material{};
        structure::Substance substance = structure::Substance::plaster;
        std::string key;
        mesh_break::Soup faces;
        mesh_break::Soup rimFaces;
        std::vector<structure::Cut> history;
        std::vector<HitCluster> clusters;
        glm::vec3 center{};
        int slot = -1;
        int rimSlot = -1;
        bool gone = false;
    };
    struct Page { u32 id; Entity owner = INVALID_ENTITY; };
    struct Event {
        Entity entity = INVALID_ENTITY;
        structure::Cut cut{};
        glm::vec3 impulse{};
        f32 energy = 1.0f;
        f32 skinThickM = 0.024f;
        bool punchThrough = true;
        bool addCavityBacking = false;
        bool replay = false;
    };
    struct CarveJobResult {
        bay_carver::CarveResult carve;
        std::vector<VertexGPU> localRemainder;
        std::vector<VertexGPU> localRim;
        glm::vec3 localRemMin{0.0f}, localRemMax{0.0f};
        glm::vec3 localRimMin{0.0f}, localRimMax{0.0f};
        std::shared_ptr<StaticMeshBVH> prebuiltBvh;
    };
    struct Seat { Entity entity; glm::vec3 home, velocity; std::string key; };
    std::vector<Seat> seats;
    struct ImpactVariant {
        glm::vec3 anchor;
        std::vector<VertexGPU> vertices;
        std::vector<u32> indices, ends;
        size_t pack(const std::vector<mesh_break::Soup>& pieces) {
            std::unordered_map<std::string_view, u32> dictionary;
            for (const auto& piece : pieces) {
                for (const auto& v : piece) {
                    std::string_view key(reinterpret_cast<const char*>(&v), sizeof(v));
                    auto [it, added] = dictionary.emplace(key, u32(vertices.size()));
                    if (added) vertices.push_back(v);
                    indices.push_back(it->second);
                }
                ends.push_back(u32(indices.size()));
            }
            vertices.shrink_to_fit(); indices.shrink_to_fit(); ends.shrink_to_fit();
            if (street_perf::enabled) {
                size_t i = 0, k = 0;
                for (const auto& piece : pieces) {
                    for (const auto& v : piece)
                        if (std::memcmp(&vertices.at(indices.at(i++)), &v, sizeof(v)))
                            throw std::logic_error("fragment vertex mismatch");
                    if (i != ends.at(k++)) throw std::logic_error("fragment boundary mismatch");
                }
            }
            return vertices.capacity() * sizeof(VertexGPU) + (indices.capacity() + ends.capacity()) * sizeof(u32);
        }
    };
    std::map<u32, std::vector<ImpactVariant>> vehicleCuts;
    std::map<u32, std::vector<u32>> faceOrder;
    size_t cutBytes = 0;
    void prepareGlazing(u32 id, const MeshData& m, int pass) {
        if (m.dynamic || m.indices.size() < 3 ||
            !(m.name.starts_with("Glass_") || m.name.starts_with("Lights_") ||
              m.name.find("MovingPane_") != std::string::npos)) return;
        constexpr size_t limit = 48ull * 1024 * 1024;
        const auto span = m.aabbMax - m.aabbMin;
        int axis = span.x > span.z ? 0 : 2;
        if (!pass && m.indices.size() >= 6 && m.indices.size() <= 3ull * 96 * mesh_break::triangleBudget &&
            cutBytes + m.indices.size() / 3 * sizeof(u32) <= limit && !faceOrder.contains(id)) {
            const auto soup = mesh_break::worldSoup(m, glm::mat4(1), 96 * mesh_break::triangleBudget);
            if (!soup.empty()) {
                const int longest = span.y > span[axis] ? 1 : axis;
                std::vector<std::pair<float, u32>> keys;
                keys.reserve(soup.size() / 3);
                for (u32 i = 0; i < soup.size(); i += 3)
                    keys.emplace_back(soup[i].position[longest] + soup[i + 1].position[longest] + soup[i + 2].position[longest], i);
                std::sort(keys.begin(), keys.end());
                auto& order = faceOrder[id];
                order.reserve(keys.size());
                for (auto key : keys) order.push_back(key.second);
                cutBytes += order.capacity() * sizeof(u32);
            }
        }
        auto& variants = vehicleCuts[id];
        if (variants.size() != size_t(pass) || (pass && (span[axis] < .28f || m.indices.size() > 3 * 16384))) return;
        const float fraction = pass == 0 ? .5f : pass == 1 ? .2f : .8f;
        {
            if (cutBytes >= limit) return;
            glm::vec3 anchor = .5f * (m.aabbMax + m.aabbMin);
            anchor[axis] = m.aabbMin[axis] + span[axis] * fraction;
            auto split = mesh_break::split(m, glm::mat4(1), anchor, 6);
            if (split.empty()) return;
            ImpactVariant packed{};
            packed.anchor = anchor;
            const size_t bytes = packed.pack(split);
            if (cutBytes + bytes > limit) return;
            variants.push_back(std::move(packed));
            cutBytes += bytes;
        }
    }
    std::vector<mesh_break::Soup> contactGeometry(u32 id, const MeshData& source, const glm::mat4& model, glm::vec3 at, size_t slots) const {
        auto it = vehicleCuts.find(id);
        if (it == vehicleCuts.end()) return {};
        const auto linear = glm::mat3(model);
        if (std::abs(glm::determinant(linear)) < 1.e-12f) return {};
        auto distance = [&](const auto& shape) {
            const auto d = glm::vec3(model * glm::vec4(shape.anchor, 1)) - at;
            return glm::dot(d, d);
        };
        const ImpactVariant* closest = nullptr;
        for (const auto& candidate : it->second) if (candidate.ends.size() <= slots &&
            (!closest || distance(candidate) < distance(*closest))) closest = &candidate;
        if (!closest) {
            const auto found = faceOrder.find(id);
            if (found == faceOrder.end()) return {};
            const auto& order = found->second;
            constexpr size_t budget = mesh_break::triangleBudget;
            const auto count = std::max<size_t>(2, (order.size() + budget - 1) / budget);
            if (count > slots || order.size() * 3 != source.indices.size()) return {};
            auto soup = mesh_break::worldSoup(source, model, slots * budget);
            if (soup.empty()) return {};
            std::vector<mesh_break::Soup> chunks(count);
            for (auto& part : chunks) part.reserve(3 * ((order.size() + count - 1) / count));
            for (size_t i = 0; i < order.size(); ++i) {
                auto& part = chunks[i * count / order.size()];
                auto first = soup.begin() + order[i];
                part.insert(part.end(), first, first + 3);
            }
            if (street_perf::enabled)
                AETHER_INFO("CompactCut", "%s %zu slots, %zu parts, %zu triangles", source.name.c_str(), slots, count, order.size());
            return chunks;
        }
        auto vertices = closest->vertices;
        const auto normals = glm::transpose(glm::inverse(linear));
        for (auto& v : vertices) {
            v.position = glm::vec3(model * glm::vec4(v.position, 1));
            auto n = normals * v.normal;
            auto t = linear * glm::vec3(v.tangent);
            if (glm::dot(n, n) > 1e-12f) v.normal = glm::normalize(n);
            if (glm::dot(t, t) > 1e-12f) v.tangent = glm::vec4(glm::normalize(t), v.tangent.w);
        }
        std::vector<mesh_break::Soup> result;
        result.reserve(closest->ends.size());
        u32 start = 0;
        for (const auto end : closest->ends) {
            auto& piece = result.emplace_back();
            piece.reserve(end - start);
            while (start < end) piece.push_back(vertices[closest->indices[start++]]);
        }
        return result;
    }
    std::map<Entity, Site> sites;
    std::unordered_map<Entity, f32> propDamage;
    std::vector<Page> pages;
    std::deque<Event> queue;
    std::future<CarveJobResult> job;
    float streamCountdown = 0;
    struct Bearing { Entity above; glm::vec3 sample; };
    std::map<Entity, std::vector<Bearing>> links;
    std::deque<std::pair<Entity, glm::vec3>> lost;
    void graph(Scene& scene) {
        links.clear();
        struct Member { Entity id; glm::vec3 a, b; };
        std::vector<Member> members;
        auto& r = scene.registry();
        for (auto e : r.view<MeshRenderer>()) {
            auto& mr = r.get<MeshRenderer>(e);
            if (!mr.visible || mr.meshId >= scene.meshes().size()) continue;
            auto& m = scene.meshes()[mr.meshId];
            if (m.name.find("_member") == std::string::npos || !m.name.starts_with("IV2_")) continue;
            members.push_back({e, m.aabbMin, m.aabbMax});
        }
        std::sort(members.begin(), members.end(), [](auto& a, auto& b) { return a.a.x < b.a.x; });
        for (auto& a : members) for (auto& b : members) {
            if (b.a.x > a.b.x) break;
            if (a.id == b.id || std::abs(a.b.y - b.a.y) > .05f || b.b.y <= a.b.y + .005f) continue;
            auto lo = glm::max(a.a, b.a), hi = glm::min(a.b, b.b);
            if (hi.x - lo.x < .004f || hi.z - lo.z < .004f) continue;
            links[a.id].push_back({b.id, {(lo.x + hi.x) * .5f, a.b.y, (lo.z + hi.z) * .5f}});
        }
    }
    void sever(Entity e) {
        auto it = links.find(e);
        if (it == links.end()) return;
        for (auto& link : it->second) if (lost.size() < 512) lost.emplace_back(e, link.sample);
        links.erase(it);
    }
    void lostSupport(Entity e, const mesh_break::Soup& f) {
        for (size_t i = 0; i + 2 < f.size() && lost.size() < 192; i += 3) {
            auto a = f[i].position, b = f[i + 1].position, c = f[i + 2].position;
            auto n = glm::cross(b - a, c - a);
            if (std::abs(n.y) > .6f * glm::length(n)) lost.emplace_back(e, (a + b + c) / 3.f);
        }
    }
};


namespace destr_detail {

constexpr glm::vec3 kParkPos(89.0f, -1.6f, 15.0f);
constexpr u32 kRimMaxTris = 2048u;
constexpr u32 kMaxDuctileRefitsPerFrame = 4u;
constexpr f32 kPi = 3.14159265358979323846f;

MeshData makeCraterDiscMesh();
MeshData makeDuctileRodMesh(u32 slotIdx);
void deformRodCageCpu(const std::vector<VertexGPU>& restVerts, const RodCageFrameGPU& frame, std::vector<VertexGPU>& outVerts);
u8 classifySurfaceMaterial(const Scene& scene, Entity e, u32& outMatId);
f32 distPointToSegmentSq(glm::vec3 p, glm::vec3 a, glm::vec3 b, f32* outT = nullptr);
f32 distSegToSegSq(glm::vec3 p1, glm::vec3 q1, glm::vec3 p2, glm::vec3 q2, glm::vec3* outClosestOn2 = nullptr);
u8 shardCategoryFromSubstance(structure::Substance sub, u8 matKind);
WallArchetype inferWallArchetype(structure::Substance sub, glm::vec3 normal, const std::string& meshName);
std::string layoutKey(std::string name, glm::vec3 at);
std::string paneKey(Scene& scene, Entity e);

} // namespace destr_detail
} // namespace aether
