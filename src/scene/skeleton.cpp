#include "scene/skeleton.hpp"
#include "core/job_system.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace aether {

namespace {

void findKeyframeBracket(const std::vector<f32>& times, f32 t, std::size_t& i0, std::size_t& i1, f32& alpha) {
    if (times.empty()) {
        i0 = i1 = 0;
        alpha = 0.0f;
        return;
    }
    if (times.size() == 1 || t <= times.front()) {
        i0 = i1 = 0;
        alpha = 0.0f;
        return;
    }
    if (t >= times.back()) {
        i0 = i1 = times.size() - 1;
        alpha = 0.0f;
        return;
    }
    auto it = std::upper_bound(times.begin(), times.end(), t);
    i1 = static_cast<std::size_t>(it - times.begin());
    i0 = (i1 > 0) ? (i1 - 1) : 0;
    f32 dt = times[i1] - times[i0];
    alpha = (dt > 1e-6f) ? std::clamp((t - times[i0]) / dt, 0.0f, 1.0f) : 0.0f;
}

} // namespace

void SkeletonData::updateWorldFromLocalPose(const glm::mat4& invMeshWorld) {
    const std::size_t n = joints.size();
    std::vector<u8> visited(n, 0);
    auto computeWorld = [&](auto& self, std::size_t idx) -> void {
        if (visited[idx]) return;
        Joint& j = joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.localTranslation)
                        * glm::mat4_cast(j.localRotation)
                        * glm::scale(glm::mat4(1.0f), j.localScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n && static_cast<std::size_t>(j.parentIndex) != idx) {
            self(self, static_cast<std::size_t>(j.parentIndex));
            j.worldMatrix = joints[static_cast<std::size_t>(j.parentIndex)].worldMatrix * local;
        } else {
            j.worldMatrix = local;
        }
        j.skinMatrix = invMeshWorld * j.worldMatrix * j.inverseBindMatrix;
        visited[idx] = 1;
    };
    for (std::size_t i = 0; i < n; ++i) {
        computeWorld(computeWorld, i);
    }
}

void SkeletonData::evaluate(u32 clipIdx, f32 timeSec, bool loop, const glm::mat4& invMeshWorld) {
    // 1. Reset all joints to bind pose TRS
    for (auto& j : joints) {
        j.localTranslation = j.bindTranslation;
        j.localRotation = j.bindRotation;
        j.localScale = j.bindScale;
    }

    // 2. Sample active animation clip channels
    if (clipIdx < clips.size()) {
        const auto& clip = clips[clipIdx];
        f32 t = timeSec;
        if (clip.duration > 1e-5f) {
            if (loop) {
                t = std::fmod(t, clip.duration);
                if (t < 0.0f) t += clip.duration;
            } else {
                t = std::clamp(t, 0.0f, clip.duration);
            }
        } else {
            t = 0.0f;
        }

        for (const auto& ch : clip.channels) {
            if (ch.targetJoint >= joints.size() || ch.times.empty()) continue;
            std::size_t i0 = 0, i1 = 0;
            f32 a = 0.0f;
            findKeyframeBracket(ch.times, t, i0, i1, a);
            if (ch.interp == AnimationInterp::Step) a = 0.0f;

            Joint& dst = joints[ch.targetJoint];
            if (ch.path == AnimationPath::Translation && i1 < ch.vec3Values.size()) {
                dst.localTranslation = glm::mix(ch.vec3Values[i0], ch.vec3Values[i1], a);
            } else if (ch.path == AnimationPath::Scale && i1 < ch.vec3Values.size()) {
                dst.localScale = glm::mix(ch.vec3Values[i0], ch.vec3Values[i1], a);
            } else if (ch.path == AnimationPath::Rotation && i1 < ch.quatValues.size()) {
                glm::quat q0 = ch.quatValues[i0];
                glm::quat q1 = ch.quatValues[i1];
                if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
                dst.localRotation = glm::normalize(glm::slerp(q0, q1, a));
            }
        }
    }

    // 3. Compute hierarchical world matrices (handles arbitrary parent ordering safely via visited flags)
    const std::size_t n = joints.size();
    std::vector<u8> visited(n, 0);
    auto computeWorld = [&](auto& self, std::size_t idx) -> void {
        if (visited[idx]) return;
        Joint& j = joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.localTranslation)
                        * glm::mat4_cast(j.localRotation)
                        * glm::scale(glm::mat4(1.0f), j.localScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n && static_cast<std::size_t>(j.parentIndex) != idx) {
            self(self, static_cast<std::size_t>(j.parentIndex));
            j.worldMatrix = joints[static_cast<std::size_t>(j.parentIndex)].worldMatrix * local;
        } else {
            j.worldMatrix = local;
        }
        j.skinMatrix = invMeshWorld * j.worldMatrix * j.inverseBindMatrix;
        visited[idx] = 1;
    };
    for (std::size_t i = 0; i < n; ++i) {
        computeWorld(computeWorld, i);
    }
}

void SkeletonData::evaluateBlended(u32 clipA, f32 timeA, bool loopA,
                                   u32 clipB, f32 timeB, bool loopB,
                                   f32 blendWeight, const glm::mat4& invMeshWorld) {
    f32 w = std::clamp(blendWeight, 0.0f, 1.0f);
    if (w <= 1e-4f || clipA == clipB) {
        evaluate(clipA, timeA, loopA, invMeshWorld);
        return;
    }
    if (w >= 1.0f - 1e-4f) {
        evaluate(clipB, timeB, loopB, invMeshWorld);
        return;
    }

    const std::size_t n = joints.size();
    std::vector<glm::vec3> tA(n), sA(n), tB(n), sB(n);
    std::vector<glm::quat> rA(n), rB(n);
    for (std::size_t i = 0; i < n; ++i) {
        tA[i] = tB[i] = joints[i].bindTranslation;
        rA[i] = rB[i] = joints[i].bindRotation;
        sA[i] = sB[i] = joints[i].bindScale;
    }

    auto sampleClip = [&](u32 clipIdx, f32 timeSec, bool loop,
                          std::vector<glm::vec3>& outT, std::vector<glm::quat>& outR, std::vector<glm::vec3>& outS) {
        if (clipIdx >= clips.size()) return;
        const auto& clip = clips[clipIdx];
        f32 t = timeSec;
        if (clip.duration > 1e-5f) {
            if (loop) {
                t = std::fmod(t, clip.duration);
                if (t < 0.0f) t += clip.duration;
            } else {
                t = std::clamp(t, 0.0f, clip.duration);
            }
        } else {
            t = 0.0f;
        }
        for (const auto& ch : clip.channels) {
            if (ch.targetJoint >= n || ch.times.empty()) continue;
            std::size_t i0 = 0, i1 = 0;
            f32 a = 0.0f;
            findKeyframeBracket(ch.times, t, i0, i1, a);
            if (ch.interp == AnimationInterp::Step) a = 0.0f;
            if (ch.path == AnimationPath::Translation && i1 < ch.vec3Values.size()) {
                outT[ch.targetJoint] = glm::mix(ch.vec3Values[i0], ch.vec3Values[i1], a);
            } else if (ch.path == AnimationPath::Scale && i1 < ch.vec3Values.size()) {
                outS[ch.targetJoint] = glm::mix(ch.vec3Values[i0], ch.vec3Values[i1], a);
            } else if (ch.path == AnimationPath::Rotation && i1 < ch.quatValues.size()) {
                glm::quat q0 = ch.quatValues[i0];
                glm::quat q1 = ch.quatValues[i1];
                if (glm::dot(q0, q1) < 0.0f) q1 = -q1;
                outR[ch.targetJoint] = glm::normalize(glm::slerp(q0, q1, a));
            }
        }
    };

    sampleClip(clipA, timeA, loopA, tA, rA, sA);
    sampleClip(clipB, timeB, loopB, tB, rB, sB);

    for (std::size_t i = 0; i < n; ++i) {
        joints[i].localTranslation = glm::mix(tA[i], tB[i], w);
        joints[i].localScale = glm::mix(sA[i], sB[i], w);
        glm::quat qa = rA[i], qb = rB[i];
        if (glm::dot(qa, qb) < 0.0f) qb = -qb;
        joints[i].localRotation = glm::normalize(glm::slerp(qa, qb, w));
    }

    std::vector<u8> visited(n, 0);
    auto computeWorld = [&](auto& self, std::size_t idx) -> void {
        if (visited[idx]) return;
        Joint& j = joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.localTranslation)
                        * glm::mat4_cast(j.localRotation)
                        * glm::scale(glm::mat4(1.0f), j.localScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n && static_cast<std::size_t>(j.parentIndex) != idx) {
            self(self, static_cast<std::size_t>(j.parentIndex));
            j.worldMatrix = joints[static_cast<std::size_t>(j.parentIndex)].worldMatrix * local;
        } else {
            j.worldMatrix = local;
        }
        j.skinMatrix = invMeshWorld * j.worldMatrix * j.inverseBindMatrix;
        visited[idx] = 1;
    };
    for (std::size_t i = 0; i < n; ++i) {
        computeWorld(computeWorld, i);
    }
}

void applyLinearBlendSkinning(
    const SkeletonData& skeleton,
    const std::vector<glm::vec3>& bindPositions,
    const std::vector<glm::vec3>& bindNormals,
    const std::vector<glm::vec4>& bindTangents,
    const std::vector<glm::uvec4>& joints,
    const std::vector<glm::vec4>& weights,
    MeshData& outMesh,
    const std::vector<glm::mat4>* skinPalette)
{
    const std::size_t vCount = std::min({bindPositions.size(), joints.size(), weights.size(), outMesh.vertices.size()});
    const bool usePalette = (skinPalette != nullptr && !skinPalette->empty());
    const std::size_t boneCount = usePalette ? skinPalette->size() : skeleton.joints.size();
    if (vCount == 0 || boneCount == 0) return;

    const u32 jMax = static_cast<u32>(boneCount - 1);
    const auto& skJoints = skeleton.joints;
    const bool hasNormals = (bindNormals.size() >= vCount);
    const bool hasTangents = (bindTangents.size() >= vCount);

    auto getBoneMat = [&](u32 ji) -> const glm::mat4& {
        u32 idx = std::min(ji, jMax);
        return usePalette ? (*skinPalette)[idx] : skJoints[idx].skinMatrix;
    };

    auto skinVert = [&](std::size_t i) {
        const glm::uvec4 ji = joints[i];
        const glm::vec4 w = weights[i];
        glm::mat4 m(0.0f);
        if (w.x > 0.0f) m += getBoneMat(ji.x) * w.x;
        if (w.y > 0.0f) m += getBoneMat(ji.y) * w.y;
        if (w.z > 0.0f) m += getBoneMat(ji.z) * w.z;
        if (w.w > 0.0f) m += getBoneMat(ji.w) * w.w;

        f32 wSum = w.x + w.y + w.z + w.w;
        if (wSum < 1e-5f) m = glm::mat4(1.0f);

        VertexGPU& dst = outMesh.vertices[i];
        dst.position = glm::vec3(m * glm::vec4(bindPositions[i], 1.0f));

        glm::mat3 m3(m);
        if (hasNormals) {
            glm::vec3 n = m3 * bindNormals[i];
            f32 nl = glm::length(n);
            dst.normal = (nl > 1e-6f) ? (n / nl) : glm::vec3(0.0f, 1.0f, 0.0f);
        }
        if (hasTangents) {
            glm::vec3 t = m3 * glm::vec3(bindTangents[i]);
            f32 tl = glm::length(t);
            dst.tangent = (tl > 1e-6f) ? glm::vec4(t / tl, bindTangents[i].w) : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
        }
    };

    if (vCount >= 512u) {
        static JobSystem s_skinJobs;
        s_skinJobs.parallelFor(0, vCount, skinVert, 256);
    } else {
        for (std::size_t i = 0; i < vCount; ++i) {
            skinVert(i);
        }
    }

    glm::vec3 bMin( std::numeric_limits<f32>::max());
    glm::vec3 bMax(-std::numeric_limits<f32>::max());
    for (std::size_t i = 0; i < vCount; ++i) {
        bMin = glm::min(bMin, outMesh.vertices[i].position);
        bMax = glm::max(bMax, outMesh.vertices[i].position);
    }
    outMesh.aabbMin = bMin;
    outMesh.aabbMax = bMax;
    outMesh.gpuDirty = true;
}

} // namespace aether
