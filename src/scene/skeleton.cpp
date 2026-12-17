#include "scene/skeleton.hpp"
#include "core/job_system.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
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

void SkeletonData::ensureTopoOrder() {
    const std::size_t n = joints.size();
    if (topoOrder.size() == n) return;
    topoOrder.clear();
    topoOrder.reserve(n);
    std::vector<u8> visited(n, 0);
    auto visit = [&](auto& self, std::size_t idx) -> void {
        if (visited[idx]) return;
        visited[idx] = 1;
        const i32 p = joints[idx].parentIndex;
        if (p >= 0 && static_cast<std::size_t>(p) < n && static_cast<std::size_t>(p) != idx) {
            self(self, static_cast<std::size_t>(p));
        }
        topoOrder.push_back(static_cast<u32>(idx));
    };
    for (std::size_t i = 0; i < n; ++i) {
        visit(visit, i);
    }
}

void SkeletonData::updateWorldFromLocalPose(const glm::mat4& invMeshWorld, bool computeSkinMatrices) {
    ensureTopoOrder();
    const std::size_t n = joints.size();
    for (u32 idx : topoOrder) {
        Joint& j = joints[idx];
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.localTranslation)
                        * glm::mat4_cast(j.localRotation)
                        * glm::scale(glm::mat4(1.0f), j.localScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < n && static_cast<std::size_t>(j.parentIndex) != idx) {
            j.worldMatrix = joints[static_cast<std::size_t>(j.parentIndex)].worldMatrix * local;
        } else {
            j.worldMatrix = local;
        }
        if (computeSkinMatrices) {
            j.skinMatrix = invMeshWorld * j.worldMatrix * j.inverseBindMatrix;
        }
    }
}

void SkeletonData::updateSubtreeWorld(i32 rootJoint, const glm::mat4& invMeshWorld, bool computeSkinMatrices) {
    ensureTopoOrder();
    const std::size_t n = joints.size();
    if (rootJoint < 0 || static_cast<std::size_t>(rootJoint) >= n) return;
    thread_local std::vector<u8> inSubtree;
    inSubtree.assign(n, 0);
    inSubtree[static_cast<std::size_t>(rootJoint)] = 1;
    for (u32 idx : topoOrder) {
        Joint& j = joints[idx];
        const i32 p = j.parentIndex;
        if (!inSubtree[idx]) {
            if (p >= 0 && static_cast<std::size_t>(p) < n && inSubtree[static_cast<std::size_t>(p)]) {
                inSubtree[idx] = 1;
            } else {
                continue;
            }
        }
        glm::mat4 local = glm::translate(glm::mat4(1.0f), j.localTranslation)
                        * glm::mat4_cast(j.localRotation)
                        * glm::scale(glm::mat4(1.0f), j.localScale);
        if (p >= 0 && static_cast<std::size_t>(p) < n && static_cast<std::size_t>(p) != idx) {
            j.worldMatrix = joints[static_cast<std::size_t>(p)].worldMatrix * local;
        } else {
            j.worldMatrix = local;
        }
        if (computeSkinMatrices) {
            j.skinMatrix = invMeshWorld * j.worldMatrix * j.inverseBindMatrix;
        }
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

    // 3. Compute hierarchical world & skin matrices using cached topological order (zero heap alloc)
    updateWorldFromLocalPose(invMeshWorld, true);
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
    thread_local std::vector<glm::vec3> tA, sA, tB, sB;
    thread_local std::vector<glm::quat> rA, rB;
    tA.resize(n); sA.resize(n); tB.resize(n); sB.resize(n);
    rA.resize(n); rB.resize(n);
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

    updateWorldFromLocalPose(invMeshWorld, true);
}

namespace {
// Layout shared with character_deform.glsl. Keep the matrix in the palette for
// non-rigid poses and vertices whose weighted quaternion degenerates.
struct SkinBind {
    glm::vec4 position, normal, tangent;
    glm::uvec4 joints;
    glm::vec4 weights;
};
struct SkinBone {
    glm::mat4 matrix;
    glm::quat qr{1.f,0.f,0.f,0.f};
    glm::quat qd{0.f,0.f,0.f,0.f};
};
// GPU reconstructs the dual part from translation. Keep the full
// matrix for non-rigid bones and degenerate blend fallback.
struct DeviceBone { glm::mat4 matrix; glm::quat qr; };
static_assert(sizeof(DeviceBone)==80);
struct SkinHeader {
    glm::uvec4 flags;
    glm::vec4 cloth;
    glm::vec4 clothRing[12];
};
static_assert(sizeof(SkinBind)==80 && sizeof(SkinBone)==96 && sizeof(SkinHeader)==224);
static_assert(offsetof(glm::quat,x)==0 && offsetof(glm::quat,w)==12);

void skinOne(VertexGPU& dst, const glm::vec3& bindPos, const glm::vec3& bindNorm,
             const glm::vec4& bindTan, bool hasNormals, bool hasTangents,
             const glm::uvec4& ji, const glm::vec4& w, const SkinBone* dqPalette,
             u32 jMax, bool useDqs) {
    auto getBoneMat = [&](u32 ji) -> const glm::mat4& { return dqPalette[std::min(ji,jMax)].matrix; };
    f32 wSum = w.x + w.y + w.z + w.w;
    if (wSum < 1e-5f) {
        dst.position = bindPos;
        if (hasNormals)  dst.normal  = bindNorm;
        if (hasTangents) dst.tangent = bindTan;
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
            dst.position = sumR * bindPos + trans;
            if (hasNormals) {
                const glm::vec3 n = sumR * bindNorm;
                const f32 nl = glm::length(n);
                dst.normal = (nl > 1e-6f) ? (n / nl) : glm::vec3(0.0f, 1.0f, 0.0f);
            }
            if (hasTangents) {
                const glm::vec3 t = sumR * glm::vec3(bindTan);
                const f32 tl = glm::length(t);
                dst.tangent = (tl > 1e-6f) ? glm::vec4(t / tl, bindTan.w) : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
            }
            return;
        }
    }

    glm::mat4 m(0.0f);
    if (w.x > 0.0f) m += getBoneMat(ji.x) * w.x;
    if (w.y > 0.0f) m += getBoneMat(ji.y) * w.y;
    if (w.z > 0.0f) m += getBoneMat(ji.z) * w.z;
    if (w.w > 0.0f) m += getBoneMat(ji.w) * w.w;
    dst.position = glm::vec3(m * glm::vec4(bindPos, 1.0f));

    glm::mat3 m3(m);
    if (hasNormals) {
        glm::vec3 n = m3 * bindNorm;
        f32 nl = glm::length(n);
        dst.normal = (nl > 1e-6f) ? (n / nl) : glm::vec3(0.0f, 1.0f, 0.0f);
    }
    if (hasTangents) {
        glm::vec3 t = m3 * glm::vec3(bindTan);
        f32 tl = glm::length(t);
        dst.tangent = (tl > 1e-6f) ? glm::vec4(t / tl, bindTan.w) : glm::vec4(1.0f, 0.0f, 0.0f, 1.0f);
    }
}

void applyShirt(VertexGPU& vertex, const glm::vec3& bindPos, const glm::vec4& cloth, const glm::vec4* clothRing12) {
    const f32 hem = std::clamp((1.17f - bindPos.y) / .215f, 0.f, 1.f);
    if (hem > 1e-3f) {
        glm::vec3 off = glm::vec3(cloth);
        if (clothRing12) {
            f32 th = std::atan2(bindPos.x, -bindPos.z);
            if (th < 0.f) th += 6.28318530718f;
            const f32 fSec = th * (12.f / 6.28318530718f);
            const u32 s0 = static_cast<u32>(std::floor(fSec)) % 12u;
            const u32 s1 = (s0 + 1u) % 12u;
            const f32 wSec = fSec - std::floor(fSec);
            off = glm::mix(glm::vec3(clothRing12[s0]), glm::vec3(clothRing12[s1]), wSec);
        }
        vertex.position += off * (hem * hem);
    }
    const f32 chest = 1.f - std::clamp(std::abs(bindPos.y - 1.36f) / .11f, 0.f, 1.f);
    if (chest > 1e-3f && std::abs(cloth.w) > 1e-6f) {
        auto outward = vertex.normal;
        outward.y *= .25f;
        vertex.position += outward * (cloth.w * chest);
    }
}

void stageSkin(MeshData& mesh, const std::vector<glm::vec3>& positions,
               const std::vector<glm::vec3>& normals, const std::vector<glm::vec4>& tangents,
               const std::vector<glm::uvec4>& joints, const std::vector<glm::vec4>& weights,
               const std::vector<SkinBone>& bones, bool useDqs, const glm::vec4* cloth,
               const glm::vec4* clothRing12) {
    auto& stream=mesh.deform;
    // Imported bind data is immutable for this mesh until a topology change.
    const size_t bytes=mesh.vertices.size()*sizeof(SkinBind);
    if (stream.kind!=3 || stream.fixed.size()!=bytes) {
        stream.kind=3;
        stream.fixed.resize(bytes);
        for (size_t i=0;i<mesh.vertices.size();++i) {
            const SkinBind bind{glm::vec4(positions[i],1.f),glm::vec4(normals[i],0.f),tangents[i],joints[i],weights[i]};
            std::memcpy(stream.fixed.data()+i*sizeof(bind), &bind, sizeof(bind));
        }
        ++stream.revision;
    }
    SkinHeader header{};
    header.flags = {static_cast<u32>(bones.size()), u32(useDqs), u32(cloth!=nullptr), 0u};
    header.cloth = cloth ? *cloth : glm::vec4(0.f);
    for (int k = 0; k < 12; ++k) {
        header.clothRing[k] = clothRing12 ? clothRing12[k] : (cloth ? glm::vec4(glm::vec3(*cloth), 0.f) : glm::vec4(0.f));
    }
    const size_t boneBytes=bones.size()*sizeof(DeviceBone);
    stream.frame.resize(sizeof(header)+boneBytes);
    std::memcpy(stream.frame.data(), &header, sizeof(header));
    for(size_t i=0;i<bones.size();++i)
        std::memcpy(stream.frame.data()+sizeof(header)+i*sizeof(DeviceBone), &bones[i], sizeof(DeviceBone));
    stream.pending=true;
    stream.boundsDirty=true;
    mesh.gpuDirty=true;
}
} // namespace

// Editor picking and autofocus consume the exact animated AABB. Re-evaluate
// from the same pose only when queried, without a CPU wait on a GPU readback.
void refreshCharacterBounds(const MeshData& mesh) {
    const auto& stream=mesh.deform;
    if (!stream.boundsDirty || stream.kind!=3 || stream.frame.size()<sizeof(SkinHeader) ||
        stream.fixed.size()!=mesh.vertices.size()*sizeof(SkinBind)) return;
    SkinHeader header;
    std::memcpy(&header,stream.frame.data(),sizeof(header));
    if (!header.flags.x || stream.frame.size()!=sizeof(header)+header.flags.x*sizeof(DeviceBone)) return;
    std::vector<SkinBone> bones(header.flags.x);
    for(size_t i=0;i<bones.size();++i) {
        DeviceBone b;
        std::memcpy(&b,stream.frame.data()+sizeof(header)+i*sizeof(b),sizeof(b));
        auto& dst=bones[i];
        dst.matrix=b.matrix; dst.qr=b.qr;
        dst.qd=.5f*(glm::quat(0.f,b.matrix[3].x,b.matrix[3].y,b.matrix[3].z)*b.qr);
    }
    glm::vec3 lo(std::numeric_limits<f32>::max()), hi(-std::numeric_limits<f32>::max());
    for (size_t i=0;i<mesh.vertices.size();++i) {
        SkinBind bind;
        std::memcpy(&bind,stream.fixed.data()+i*sizeof(bind),sizeof(bind));
        VertexGPU result;
        skinOne(result,glm::vec3(bind.position),glm::vec3(bind.normal),bind.tangent,
                header.flags.z!=0,false,bind.joints,bind.weights,bones.data(),header.flags.x-1,header.flags.y!=0);
        if (header.flags.z) applyShirt(result,glm::vec3(bind.position),header.cloth,header.clothRing);
        lo=glm::min(lo,result.position);
        hi=glm::max(hi,result.position);
    }
    mesh.aabbMin=lo;
    mesh.aabbMax=hi;
    stream.boundsDirty=false;
}

void applyLinearBlendSkinning(
    const SkeletonData& skeleton,
    const std::vector<glm::vec3>& bindPositions,
    const std::vector<glm::vec3>& bindNormals,
    const std::vector<glm::vec4>& bindTangents,
    const std::vector<glm::uvec4>& joints,
    const std::vector<glm::vec4>& weights,
    MeshData& outMesh,
    const std::vector<glm::mat4>* skinPalette,
    bool queueGpu, const glm::vec4* cloth,
    const glm::vec4* clothRing12)
{
    outMesh.deform.pending=false;
    outMesh.deform.boundsDirty=false;
    const std::size_t vCount = std::min({bindPositions.size(), joints.size(), weights.size(), outMesh.vertices.size()});
    const bool usePalette = (skinPalette != nullptr && !skinPalette->empty());
    const std::size_t boneCount = usePalette ? skinPalette->size() : skeleton.joints.size();
    if (vCount == 0 || boneCount == 0) return;

    const u32 jMax = static_cast<u32>(boneCount - 1);
    const auto& skJoints = skeleton.joints;
    const bool hasNormals = (bindNormals.size() >= vCount);
    const bool hasTangents = (bindTangents.size() >= vCount);

    // Precompute Dual-Quaternion palette for volume-preserving DQS (falls back cleanly to LBS if non-rigid scale is present).
    bool useDqs = true;
    const bool devicePose=queueGpu && outMesh.deform.ready && outMesh.dynamic && hasNormals && hasTangents &&
                          vCount==outMesh.vertices.size() && boneCount<=1024;
    thread_local std::vector<SkinBone> scratchPalette;
    auto& dqPalette=scratchPalette;
    dqPalette.resize(boneCount);
    for (std::size_t bi = 0; bi < boneCount; ++bi) {
        const glm::mat4& bm = usePalette ? (*skinPalette)[bi] : skJoints[bi].skinMatrix;
        dqPalette[bi].matrix = bm;
        if (!useDqs) continue;
        const f32 sx = glm::length(glm::vec3(bm[0]));
        const f32 sy = glm::length(glm::vec3(bm[1]));
        const f32 sz = glm::length(glm::vec3(bm[2]));
        if (std::abs(sx - 1.0f) > 0.03f || std::abs(sy - 1.0f) > 0.03f || std::abs(sz - 1.0f) > 0.03f ||
            glm::determinant(glm::mat3(bm)) < 0.0f) {
            useDqs = false;
            continue;
        }
        const glm::mat3 r3(glm::vec3(bm[0]) / sx, glm::vec3(bm[1]) / sy, glm::vec3(bm[2]) / sz);
        const glm::quat qr = glm::normalize(glm::quat_cast(r3));
        dqPalette[bi].qr=qr;
        if(devicePose && !outMesh.deform.validate) continue;
        const glm::vec3 tr = glm::vec3(bm[3]);
        const glm::quat qt(0.0f, tr.x, tr.y, tr.z);
        dqPalette[bi].qd = 0.5f * (qt * qr);
    }

    if (devicePose) {
        stageSkin(outMesh,bindPositions,bindNormals,bindTangents,joints,weights,dqPalette,useDqs,cloth,clothRing12);
        if (!outMesh.deform.validate) return;
        outMesh.deform.boundsDirty=false;
    }

    auto skinVert = [&](std::size_t i) {
        skinOne(outMesh.vertices[i],bindPositions[i],
                hasNormals ? bindNormals[i] : glm::vec3(0.f),
                hasTangents ? bindTangents[i] : glm::vec4(0.f),
                hasNormals,hasTangents,joints[i],weights[i],dqPalette.data(),jMax,useDqs);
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
