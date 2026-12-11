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

    // Precompute Dual-Quaternion palette for volume-preserving DQS (falls back cleanly to LBS if non-rigid scale is present).
    struct DualQuatBone {
        glm::quat qr{1.0f, 0.0f, 0.0f, 0.0f};
        glm::quat qd{0.0f, 0.0f, 0.0f, 0.0f};
    };
    bool useDqs = true;
    std::vector<DualQuatBone> dqPalette(boneCount);
    for (std::size_t bi = 0; bi < boneCount; ++bi) {
        const glm::mat4& bm = usePalette ? (*skinPalette)[bi] : skJoints[bi].skinMatrix;
        const f32 sx = glm::length(glm::vec3(bm[0]));
        const f32 sy = glm::length(glm::vec3(bm[1]));
        const f32 sz = glm::length(glm::vec3(bm[2]));
        if (std::abs(sx - 1.0f) > 0.03f || std::abs(sy - 1.0f) > 0.03f || std::abs(sz - 1.0f) > 0.03f ||
            glm::determinant(glm::mat3(bm)) < 0.0f) {
            useDqs = false;
            break;
        }
        const glm::mat3 r3(glm::vec3(bm[0]) / sx, glm::vec3(bm[1]) / sy, glm::vec3(bm[2]) / sz);
        const glm::quat qr = glm::normalize(glm::quat_cast(r3));
        const glm::vec3 tr = glm::vec3(bm[3]);
        const glm::quat qt(0.0f, tr.x, tr.y, tr.z);
        dqPalette[bi].qr = qr;
        dqPalette[bi].qd = 0.5f * (qt * qr);
    }

    auto skinVert = [&](std::size_t i) {
        const glm::uvec4 ji = joints[i];
        const glm::vec4 w = weights[i];
        VertexGPU& dst = outMesh.vertices[i];
        f32 wSum = w.x + w.y + w.z + w.w;
        if (wSum < 1e-5f) {
            dst.position = bindPositions[i];
            if (hasNormals)  dst.normal  = bindNormals[i];
            if (hasTangents) dst.tangent = bindTangents[i];
            return;
        }

        if (useDqs) {
            const u32 i0 = std::min(ji.x, jMax);
            const u32 i1 = std::min(ji.y, jMax);
            const u32 i2 = std::min(ji.z, jMax);
            const u32 i3 = std::min(ji.w, jMax);
            const glm::quat q0 = dqPalette[i0].qr;

            glm::quat sumR = dqPalette[i0].qr * w.x;
            glm::quat sumD = dqPalette[i0].qd * w.x;
            auto accum = [&](u32 bi, f32 bw) {
                if (bw <= 0.0f) return;
                const f32 sgn = (glm::dot(q0, dqPalette[bi].qr) < 0.0f) ? -bw : bw;
                sumR += dqPalette[bi].qr * sgn;
                sumD += dqPalette[bi].qd * sgn;
            };
            accum(i1, w.y);
            accum(i2, w.z);
            accum(i3, w.w);

            const f32 lenR = std::sqrt(sumR.w * sumR.w + sumR.x * sumR.x + sumR.y * sumR.y + sumR.z * sumR.z);
            if (lenR > 1e-5f) {
                const f32 invL = 1.0f / lenR;
                sumR *= invL;
                sumD *= invL;
                const glm::quat qTrans = 2.0f * (sumD * glm::conjugate(sumR));
                const glm::vec3 trans(qTrans.x, qTrans.y, qTrans.z);
                dst.position = sumR * bindPositions[i] + trans;
                if (hasNormals) {
                    const glm::vec3 n = sumR * bindNormals[i];
                    const f32 nl = glm::length(n);
                    dst.normal = (nl > 1e-6f) ? (n / nl) : glm::vec3(0.0f, 1.0f, 0.0f);
                }
                if (hasTangents) {
                    const glm::vec3 t = sumR * glm::vec3(bindTangents[i]);
                    const f32 tl = glm::length(t);
                    dst.tangent = (tl > 1e-6f) ? glm::vec4(t / tl, bindTangents[i].w) : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
                }
                return;
            }
        }

        glm::mat4 m(0.0f);
        if (w.x > 0.0f) m += getBoneMat(ji.x) * w.x;
        if (w.y > 0.0f) m += getBoneMat(ji.y) * w.y;
        if (w.z > 0.0f) m += getBoneMat(ji.z) * w.z;
        if (w.w > 0.0f) m += getBoneMat(ji.w) * w.w;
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
