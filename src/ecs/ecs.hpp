#pragma once

#include "core/types.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace aether {

using Entity = u32;
constexpr Entity INVALID_ENTITY = std::numeric_limits<u32>::max();

struct Transform {
    glm::vec3 position{0.0f};
    glm::quat rotation{1.0f, 0.0f, 0.0f, 0.0f};
    glm::vec3 scale{1.0f};

    glm::mat4 matrix() const {
        glm::mat4 t = glm::translate(glm::mat4(1.0f), position);
        glm::mat4 r = glm::mat4_cast(rotation);
        glm::mat4 s = glm::scale(glm::mat4(1.0f), scale);
        return t * r * s;
    }
};

struct PrevTransform {
    glm::mat4 matrix{1.0f};
};

struct VisualEffect {};
struct DynamicTransform {};

struct MeshRenderer {
    u32 meshId = 0;
    u32 materialId = 0;
    bool visible = true;
    bool castShadows = true;
    bool primaryVisible = true;   // false = shadow-only gobo card (invisible to 0x08 primary camera rays)
    bool secondaryVisible = true; // false = camera-only backdrop/practical card (invisible to 0x01/0x04 bounce rays & NEE)
};

struct RigidBody {
    glm::vec3 velocity{0.0f};
    glm::vec3 angularVelocity{0.0f};
    f32 invMass = 1.0f;
    glm::vec3 invInertia{1.0f};
    f32 restitution = 0.45f;
    f32 friction = 0.55f;
    f32 linearDamping = 0.08f;
    f32 angularDamping = 0.12f;
    bool isStatic = false;
    bool isKinematic = false;
};

enum class ColliderShape : u8 {
    Sphere = 0,
    Box = 1,
    Plane = 2
};

struct Collider {
    ColliderShape shape = ColliderShape::Sphere;
    f32 radius = 0.5f;
    glm::vec3 halfExtents{0.5f};
    glm::vec3 planeNormal{0.0f, 1.0f, 0.0f};
    f32 planeOffset = 0.0f;
};

struct ClothConstraint {
    u32 a = 0;
    u32 b = 0;
    f32 restLength = 0.0f;
    f32 compliance = 0.0f;
};

struct ClothBody {
    u32 meshId = 0;
    u32 gridW = 0;
    u32 gridH = 0;
    std::vector<glm::vec3> positions;
    std::vector<glm::vec3> prevPositions;
    std::vector<f32> invMasses;
    std::vector<ClothConstraint> constraints;
    f32 windScale = 1.0f;
    f32 damping = 0.992f;
};

struct SkinnedMesh {
    u32 meshId = 0;
    u32 skeletonId = 0;
    u32 activeClip = 0;
    f32 animTime = 0.0f;
    u32 prevClip = 0;
    f32 prevAnimTime = 0.0f;
    f32 blendAlpha = 1.0f;
    f32 blendDuration = 0.18f;
    f32 playbackSpeed = 1.0f;
    bool playing = true;
    bool loop = true;
    bool dirty = true;
    std::int8_t secondaryClothTarget = -1; // cached lazily: -1=unknown, 0=no, 1=yes
    glm::mat4 invMeshWorldBind{1.0f};
    std::vector<u32> jointNodeMap;          // optional skin-joint -> SkeletonData node index (glTF 2.0 unified node graph)
    std::vector<glm::mat4> inverseBindMats; // optional per-skin inverse bind matrices matching jointNodeMap
    std::vector<glm::vec3> bindPositions;
    std::vector<glm::vec3> bindNormals;
    std::vector<glm::vec4> bindTangents;
    std::vector<glm::uvec4> joints;
    std::vector<glm::vec4> weights;
};

struct AnimatedNode {
    u32 skeletonId = 0;
    u32 nodeIndex = 0;
    u32 activeClip = 0;
    f32 animTime = 0.0f;
    u32 prevClip = 0;
    f32 prevAnimTime = 0.0f;
    f32 blendAlpha = 1.0f;
    f32 blendDuration = 0.18f;
    f32 playbackSpeed = 1.0f;
    bool playing = true;
    bool loop = true;
    bool dirty = true;
    glm::mat4 rootTransform{1.0f};
};

struct Tag {
    std::string name;
};

class ISparsePool {
public:
    virtual ~ISparsePool() = default;
    virtual void remove(Entity e) = 0;
    virtual bool has(Entity e) const = 0;
};

template <typename T>
class SparsePool final : public ISparsePool {
public:
    void reserve(u32 maxEntityIdPlusOne, std::size_t denseCount) {
        if (maxEntityIdPlusOne > m_sparse.size()) {
            m_sparse.resize(maxEntityIdPlusOne, INVALID_ENTITY);
        }
        if (denseCount > m_dense.capacity()) {
            m_dense.reserve(denseCount);
            m_data.reserve(denseCount);
        }
    }

    template <typename Fn>
    void appendContiguous(Entity firstId, u32 count, Fn&& gen) {
        if (count == 0) return;
        const std::size_t baseDense = m_dense.size();
        const std::size_t neededSparse = static_cast<std::size_t>(firstId) + count;
        if (neededSparse > m_sparse.size()) {
            m_sparse.resize(neededSparse, INVALID_ENTITY);
        }
        m_dense.resize(baseDense + count);
        m_data.resize(baseDense + count);
        u32* sparsePtr = m_sparse.data() + firstId;
        Entity* densePtr = m_dense.data() + baseDense;
        T* dataPtr = m_data.data() + baseDense;
        for (u32 i = 0; i < count; ++i) {
            Entity e = firstId + i;
            sparsePtr[i] = static_cast<u32>(baseDense + i);
            densePtr[i] = e;
            dataPtr[i] = gen(i, e);
        }
        ++m_structureVersion;
    }

    void insert(Entity e, T value) {
        if (has(e)) {
            m_data[m_sparse[e]] = std::move(value);
            return;
        }
        if (e >= m_sparse.size()) {
            m_sparse.resize(e + 1, INVALID_ENTITY);
        }
        m_sparse[e] = static_cast<u32>(m_dense.size());
        m_dense.push_back(e);
        m_data.push_back(std::move(value));
        ++m_structureVersion;
    }

    bool has(Entity e) const override {
        return e < m_sparse.size() && m_sparse[e] != INVALID_ENTITY;
    }

    T& get(Entity e) {
        assert(has(e));
        return m_data[m_sparse[e]];
    }

    const T& get(Entity e) const {
        assert(has(e));
        return m_data[m_sparse[e]];
    }

    void remove(Entity e) override {
        if (!has(e)) return;
        u32 idx = m_sparse[e];
        u32 lastIdx = static_cast<u32>(m_dense.size() - 1);
        if (idx != lastIdx) {
            Entity lastEntity = m_dense[lastIdx];
            m_dense[idx] = lastEntity;
            m_data[idx] = std::move(m_data[lastIdx]);
            m_sparse[lastEntity] = idx;
        }
        m_dense.pop_back();
        m_data.pop_back();
        m_sparse[e] = INVALID_ENTITY;
        ++m_structureVersion;
    }

    const std::vector<Entity>& entities() const { return m_dense; }
    std::vector<T>& data() { return m_data; }
    const std::vector<T>& data() const { return m_data; }
    u64 structureVersion() const { return m_structureVersion; }

    static u64 nextInitialPoolVersion() {
        static std::atomic<u64> s_seq{1};
        return s_seq.fetch_add(1ull << 32u, std::memory_order_relaxed);
    }

private:
    std::vector<u32> m_sparse;
    std::vector<Entity> m_dense;
    std::vector<T> m_data;
    u64 m_structureVersion = nextInitialPoolVersion();
};

class Registry {
public:
    void reserveEntities(std::size_t addCount) {
        m_alive.reserve(m_alive.size() + addCount);
    }

    template <typename T>
    void reservePool(std::size_t addCount) {
        auto& p = pool<T>();
        p.reserve(static_cast<u32>(m_nextId + addCount), p.entities().size() + addCount);
    }

    Entity create() {
        Entity e = m_nextId++;
        m_alive.push_back(e);
        return e;
    }

    Entity createContiguous(u32 count) {
        if (count == 0) return m_nextId;
        const Entity first = m_nextId;
        m_nextId += count;
        const std::size_t oldSz = m_alive.size();
        m_alive.resize(oldSz + count);
        Entity* dst = m_alive.data() + oldSz;
        for (u32 i = 0; i < count; ++i) {
            dst[i] = first + i;
        }
        return first;
    }

    template <typename T, typename Fn>
    void emplaceContiguous(Entity firstId, u32 count, Fn&& gen) {
        pool<T>().appendContiguous(firstId, count, std::forward<Fn>(gen));
    }

    void clear() {
        m_pools.clear();
        m_alive.clear();
        m_nextId = 0;
    }

    template <typename T>
    T& emplace(Entity e, T value = T{}) {
        auto& p = pool<T>();
        p.insert(e, std::move(value));
        return p.get(e);
    }

    template <typename T>
    bool has(Entity e) const {
        const auto* p = findPool<T>();
        return p && p->has(e);
    }

    template <typename T>
    T& get(Entity e) {
        return pool<T>().get(e);
    }

    template <typename T>
    const T& get(Entity e) const {
        const auto* p = findPool<T>();
        assert(p);
        return p->get(e);
    }

    template <typename T>
    const std::vector<Entity>& view() const {
        static const std::vector<Entity> empty;
        const auto* p = findPool<T>();
        return p ? p->entities() : empty;
    }

    template <typename T, typename Fn>
    void each(Fn&& fn) {
        auto* p = findPool<T>();
        if (!p) return;
        const auto& entities = p->entities();
        auto& data = p->data();
        for (std::size_t i = 0; i < entities.size(); ++i) {
            fn(entities[i], data[i]);
        }
    }

    template <typename T>
    void remove(Entity e) {
        if (auto* p = findPool<T>()) p->remove(e);
    }

    void destroy(Entity e) {
        for (auto& p : m_pools) {
            if (p) p->remove(e);
        }
        auto it = std::find(m_alive.begin(), m_alive.end(), e);
        if (it != m_alive.end()) {
            *it = m_alive.back();
            m_alive.pop_back();
        }
    }

    // Resolve the component type once for a traversal. A borrowed pool is
    // valid until Registry::clear or destruction, never cache it across frames.
    template<class T> const SparsePool<T>* components() const { return findPool<T>(); }
    template<class T> SparsePool<T>* components() { return findPool<T>(); }

    const std::vector<Entity>& entities() const { return m_alive; }
    std::size_t entityCount() const { return m_alive.size(); }

private:
    static std::size_t nextTypeId() {
        static std::atomic<std::size_t> s_counter{0};
        return s_counter.fetch_add(1, std::memory_order_relaxed);
    }

    template <typename T>
    static std::size_t typeId() {
        static const std::size_t s_id = nextTypeId();
        return s_id;
    }

    template <typename T>
    SparsePool<T>& pool() {
        const std::size_t id = typeId<T>();
        if (id >= m_pools.size()) {
            m_pools.resize(id + 1);
        }
        if (!m_pools[id]) {
            m_pools[id] = std::make_unique<SparsePool<T>>();
        }
        return *static_cast<SparsePool<T>*>(m_pools[id].get());
    }

    template <typename T>
    const SparsePool<T>* findPool() const {
        const std::size_t id = typeId<T>();
        if (id >= m_pools.size() || !m_pools[id]) return nullptr;
        return static_cast<const SparsePool<T>*>(m_pools[id].get());
    }

    template <typename T>
    SparsePool<T>* findPool() {
        const std::size_t id = typeId<T>();
        if (id >= m_pools.size() || !m_pools[id]) return nullptr;
        return static_cast<SparsePool<T>*>(m_pools[id].get());
    }

    Entity m_nextId = 0;
    std::vector<Entity> m_alive;
    std::vector<std::unique_ptr<ISparsePool>> m_pools;
};

} // namespace aether
