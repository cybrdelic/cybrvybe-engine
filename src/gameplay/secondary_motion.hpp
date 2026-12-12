#pragma once

#include "core/types.hpp"
#include "gameplay/collision_debugger.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <vector>
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/quaternion.hpp>

namespace aether {

// Pillar #4 Secondary Motion Subsystem:
//  1) Real-time 60 Hz XPBD Hair Physics Cage on Vitruvian VitHair (162k verts deformed via active mobile index list)
//  2) Shirt-hem inertial cloth sway & ribcage breathing parameters -> Scene::secondaryClothParams()
//  3) 3D Eye-Lead Gaze Saccades onto Eye_L_eyeball & Eye_R_eyeball
//  4) 2nd-order Weapon Aim Inertia + Exertion Tracking for procedural fingers
class SecondaryMotionRig {
public:
    static constexpr u32 HAIR_STRANDS = 12;
    static constexpr u32 HAIR_SEG_NODES = 5; // 0 = scalp pin .. 4 = hair tip

    void reset() {
        m_hairInitialized = false;
        m_prevRootVel = glm::vec3(0.0f);
        m_hasPrevRootVel = false;
        m_clothOffsetLocal = glm::vec3(0.0f);
        m_clothVelLocal = glm::vec3(0.0f);
        m_breathPhase = 0.0f;
        m_exertionSmooth = 0.0f;
        m_eyeYawL = m_eyePitchL = 0.0f;
        m_eyeYawR = m_eyePitchR = 0.0f;
        m_aimLagFwd = glm::vec3(0.0f, 0.0f, 1.0f);
        m_aimLagVel = glm::vec3(0.0f);
        m_hasAimLag = false;
    }

    void fullUnbind() {
        reset();
        m_hairBound = false;
        m_hairMeshId = UINT32_MAX;
        m_hairNodeIndex = -1;
        m_hairRestPos.clear();
        m_hairActiveVerts.clear();
        m_eyeLJoint = -1;
        m_eyeRJoint = -1;
        m_headJoint = -1;
        m_eyeLRestRot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
        m_eyeRRestRot = glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
    }

    void bind(Scene& scene, u32 skeletonId) {
        fullUnbind();
        if (skeletonId >= scene.skeletons().size()) return;
        const SkeletonData& skel = scene.skeletons()[skeletonId];

        auto toLowerStr = [](const std::string& s) {
            std::string out = s;
            for (char& ch : out) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            return out;
        };

        for (std::size_t i = 0; i < skel.joints.size(); ++i) {
            std::string low = toLowerStr(skel.joints[i].name);
            if (auto p = low.rfind(':'); p != std::string::npos) low = low.substr(p + 1);
            const i32 idx = static_cast<i32>(i);
            if (low == "eye_l_eyeball") {
                m_eyeLJoint = idx;
                m_eyeLRestRot = skel.joints[i].localRotation;
            } else if (low == "eye_r_eyeball") {
                m_eyeRJoint = idx;
                m_eyeRRestRot = skel.joints[i].localRotation;
            } else if (low == "head") {
                m_headJoint = idx;
            }
        }

        for (Entity e : scene.registry().view<AnimatedNode>()) {
            const auto& an = scene.registry().get<AnimatedNode>(e);
            if (an.skeletonId != skeletonId || !scene.registry().has<MeshRenderer>(e)) continue;
            const auto& mr = scene.registry().get<MeshRenderer>(e);
            if (mr.meshId >= scene.meshes().size()) continue;
            MeshData& mesh = scene.meshes()[mr.meshId];
            const std::string mLow = toLowerStr(mesh.name);
            if (mLow.find("hs_transfer") == std::string::npos && mLow.find("hair") == std::string::npos) continue;
            if (mesh.vertices.empty()) continue;

            mesh.dynamic = true;
            m_hairMeshId = mr.meshId;
            m_hairNodeIndex = static_cast<i32>(an.nodeIndex);
            m_hairRestPos.resize(mesh.vertices.size());
            glm::vec3 bMin(1e9f), bMax(-1e9f);
            for (std::size_t v = 0; v < mesh.vertices.size(); ++v) {
                const glm::vec3& p = mesh.vertices[v].position;
                m_hairRestPos[v] = p;
                bMin = glm::min(bMin, p);
                bMax = glm::max(bMax, p);
            }
            m_hairBaseMin = bMin;
            m_hairBaseMax = bMax;

            // Compute scalp center from upper crown vertices so cage wraps true hair silhouette
            glm::vec3 scalpSum(0.0f);
            u32 scalpCnt = 0;
            const f32 crownYThresh = bMax.y - 0.16f;
            for (const auto& p : m_hairRestPos) {
                if (p.y >= crownYThresh) {
                    scalpSum += p;
                    ++scalpCnt;
                }
            }
            m_scalpCenterLocal = (scalpCnt > 0)
                ? (scalpSum / static_cast<f32>(scalpCnt))
                : glm::vec3(0.0f, bMax.y - 0.10f, -0.02f);

            const f32 yCrownPin = bMax.y - 0.12f; // top scalp crown stays 100% rigid
            const f32 yMinVert = bMin.y;
            const f32 ySpan = std::max(0.15f, yCrownPin - yMinVert);
            const f32 dTheta = glm::two_pi<f32>() / static_cast<f32>(HAIR_STRANDS);

            // Accumulate per-cage-node centroids across azimuthal sectors & vertical bands
            std::array<std::array<glm::vec3, HAIR_SEG_NODES>, HAIR_STRANDS> sumNode{};
            std::array<std::array<u32, HAIR_SEG_NODES>, HAIR_STRANDS> cntNode{};
            for (const glm::vec3& p : m_hairRestPos) {
                const glm::vec3 rel = p - m_scalpCenterLocal;
                f32 theta = std::atan2(rel.x, -rel.z);
                if (theta < 0.0f) theta += glm::two_pi<f32>();
                const u32 sIdx = std::min(HAIR_STRANDS - 1u, static_cast<u32>(theta / dTheta));
                const f32 uY = std::clamp((yCrownPin - p.y) / ySpan, 0.0f, 1.0f);
                const u32 kIdx = std::min(HAIR_SEG_NODES - 1u, static_cast<u32>(std::round(uY * (HAIR_SEG_NODES - 1u))));
                sumNode[sIdx][kIdx] += p;
                ++cntNode[sIdx][kIdx];
            }

            for (u32 s = 0; s < HAIR_STRANDS; ++s) {
                const f32 theta = (static_cast<f32>(s) + 0.5f) * dTheta;
                const glm::vec3 radial(std::sin(theta), 0.0f, -std::cos(theta));
                for (u32 k = 0; k < HAIR_SEG_NODES; ++k) {
                    const f32 uY = static_cast<f32>(k) / static_cast<f32>(HAIR_SEG_NODES - 1u);
                    if (cntNode[s][k] > 0) {
                        m_cageRestLocal[s][k] = sumNode[s][k] / static_cast<f32>(cntNode[s][k]);
                    } else {
                        m_cageRestLocal[s][k] = glm::vec3(
                            m_scalpCenterLocal.x + radial.x * (0.095f + 0.03f * uY),
                            yCrownPin - uY * ySpan,
                            m_scalpCenterLocal.z + radial.z * (0.095f + 0.03f * uY));
                    }
                    if (k > 0) {
                        // Ensure non-degenerate segment lengths downward from scalp
                        glm::vec3 d = m_cageRestLocal[s][k] - m_cageRestLocal[s][k - 1];
                        if (glm::length(d) < 0.025f) {
                            m_cageRestLocal[s][k] = m_cageRestLocal[s][k - 1] + glm::vec3(0.0f, -0.055f, 0.0f);
                            d = m_cageRestLocal[s][k] - m_cageRestLocal[s][k - 1];
                        }
                        m_cageSegLen[s][k] = glm::length(d);
                    } else {
                        m_cageSegLen[s][0] = 0.0f;
                    }
                }
            }

            // Build compact active-vertex binding table (skips rigid crown vertices for fast updates)
            m_hairActiveVerts.clear();
            m_hairActiveVerts.reserve(mesh.vertices.size() / 2);
            for (u32 v = 0; v < static_cast<u32>(mesh.vertices.size()); ++v) {
                const glm::vec3& p = m_hairRestPos[v];
                const f32 uY = std::clamp((yCrownPin - p.y) / ySpan, 0.0f, 1.0f);
                if (uY <= 0.02f) continue; // Keep scalp hairline/crown 100% locked
                const f32 mob = uY * uY * (3.0f - 2.0f * uY); // smooth cubic mobility 0 -> 1
                const glm::vec3 rel = p - m_scalpCenterLocal;
                f32 theta = std::atan2(rel.x, -rel.z);
                if (theta < 0.0f) theta += glm::two_pi<f32>();
                const f32 fSector = theta / dTheta - 0.5f;
                const i32 sFloor = static_cast<i32>(std::floor(fSector));
                const u8 s0 = static_cast<u8>((sFloor + static_cast<i32>(HAIR_STRANDS)) % static_cast<i32>(HAIR_STRANDS));
                const u8 s1 = static_cast<u8>((s0 + 1u) % HAIR_STRANDS);
                const f32 wS1 = std::clamp(fSector - static_cast<f32>(sFloor), 0.0f, 1.0f);
                const f32 fSeg = uY * static_cast<f32>(HAIR_SEG_NODES - 1u);
                const u8 seg = static_cast<u8>(std::min<u32>(HAIR_SEG_NODES - 2u, static_cast<u32>(std::floor(fSeg))));
                const f32 wSeg = std::clamp(fSeg - static_cast<f32>(seg), 0.0f, 1.0f);
                m_hairActiveVerts.push_back({v, s0, s1, seg, wS1, wSeg, mob});
            }
            m_hairBound = true;
            break;
        }
    }

    void stepHairXPBD(Scene& scene, const SkeletonData& skel, const glm::mat4& charRootM,
                      const CharacterCapsuleRig& rig, f32 dt) {
        if (!m_hairBound || dt <= 0.0f) return;
        if (m_hairMeshId >= scene.meshes().size()) return;
        if (m_hairNodeIndex < 0 || static_cast<std::size_t>(m_hairNodeIndex) >= skel.joints.size()) return;
        MeshData& mesh = scene.meshes()[m_hairMeshId];
        if (!mesh.dynamic || mesh.vertices.size() != m_hairRestPos.size()) return;

        const glm::mat4 hairWorldM = charRootM * skel.joints[static_cast<std::size_t>(m_hairNodeIndex)].worldMatrix;
        const glm::mat4 invHairWorldM = glm::inverse(hairWorldM);

        std::array<std::array<glm::vec3, HAIR_SEG_NODES>, HAIR_STRANDS> worldRest{};
        for (u32 s = 0; s < HAIR_STRANDS; ++s) {
            for (u32 k = 0; k < HAIR_SEG_NODES; ++k) {
                worldRest[s][k] = glm::vec3(hairWorldM * glm::vec4(m_cageRestLocal[s][k], 1.0f));
            }
        }

        // Snap on first frame or teleport/cut
        f32 maxAnchorJump = 0.0f;
        if (m_hairInitialized) {
            for (u32 s = 0; s < HAIR_STRANDS; ++s) {
                maxAnchorJump = std::max(maxAnchorJump, glm::length(worldRest[s][0] - m_cagePosW[s][0]));
            }
        }
        if (!m_hairInitialized || maxAnchorJump > 0.60f) {
            m_cagePosW = worldRest;
            m_cagePrevPosW = worldRest;
            m_hairInitialized = true;
            return;
        }

        const f32 dtClamped = std::min(dt, 1.0f / 30.0f);
        const f32 damp = std::exp(-6.0f * dtClamped);
        const glm::vec3 gravityW(0.0f, -9.81f, 0.0f);
        const glm::vec3 headUpW = glm::normalize(glm::vec3(hairWorldM[1]));
        const f32 upness = std::clamp(headUpW.y, 0.0f, 1.0f);
        const f32 styleScale = glm::mix(0.22f, 1.0f, upness * upness);

        // Capsule clearance helper (only pushes out if penetrating below min(restDist, capRadius + margin))
        auto pushOutsideCap = [&](const Capsule3f& cap, glm::vec3& pW, const glm::vec3& restW, f32 margin) {
            if (!cap.valid) return;
            const glm::vec3 ab = cap.b - cap.a;
            const f32 ab2 = glm::dot(ab, ab);
            auto closest = [&](const glm::vec3& q) {
                const f32 t = (ab2 > 1e-8f) ? std::clamp(glm::dot(q - cap.a, ab) / ab2, 0.0f, 1.0f) : 0.0f;
                return cap.a + ab * t;
            };
            const glm::vec3 cRest = closest(restW);
            const f32 minAllowed = std::min(cap.radius + margin, std::max(0.01f, glm::length(restW - cRest) * 0.96f));
            const glm::vec3 cCur = closest(pW);
            const glm::vec3 diff = pW - cCur;
            const f32 d = glm::length(diff);
            if (d < minAllowed) {
                const glm::vec3 n = (d > 1e-5f) ? (diff / d) : glm::vec3(0.0f, 1.0f, 0.0f);
                pW = cCur + n * minAllowed;
            }
        };

        for (u32 s = 0; s < HAIR_STRANDS; ++s) {
            m_cagePrevPosW[s][0] = m_cagePosW[s][0] = worldRest[s][0];
            for (u32 k = 1; k < HAIR_SEG_NODES; ++k) {
                const glm::vec3 vel = (m_cagePosW[s][k] - m_cagePrevPosW[s][k]) * damp;
                m_cagePrevPosW[s][k] = m_cagePosW[s][k];
                const f32 uSeg = static_cast<f32>(k) / static_cast<f32>(HAIR_SEG_NODES - 1u);
                const f32 styleK = glm::mix(46.0f, 18.0f, uSeg) * styleScale;
                const glm::vec3 accel = gravityW * (0.26f + 0.36f * uSeg) + (worldRest[s][k] - m_cagePosW[s][k]) * styleK;
                m_cagePosW[s][k] += vel + accel * (dtClamped * dtClamped);
            }
        }

        // XPBD distance + head/torso capsule collision solve (prevents back strands from ever crossing into chest!)
        const glm::vec3 hairBackAxisW = glm::normalize(glm::vec3(hairWorldM * glm::vec4(0.0f, 0.0f, -1.0f, 0.0f)));
        for (int iter = 0; iter < 3; ++iter) {
            for (u32 s = 0; s < HAIR_STRANDS; ++s) {
                m_cagePosW[s][0] = worldRest[s][0];
                for (u32 k = 1; k < HAIR_SEG_NODES; ++k) {
                    const glm::vec3 d = m_cagePosW[s][k] - m_cagePosW[s][k - 1];
                    const f32 len = glm::length(d);
                    if (len > 1e-5f) {
                        const f32 err = len - m_cageSegLen[s][k];
                        const glm::vec3 dir = d / len;
                        if (k == 1) {
                            m_cagePosW[s][1] -= dir * err;
                        } else {
                            m_cagePosW[s][k - 1] += dir * (err * 0.25f);
                            m_cagePosW[s][k]     -= dir * (err * 0.75f);
                        }
                    }
                    pushOutsideCap(rig.caps[CAP_HEAD], m_cagePosW[s][k], worldRest[s][k], 0.012f);
                    pushOutsideCap(rig.caps[CAP_CHEST], m_cagePosW[s][k], worldRest[s][k], 0.015f);
                    if (m_cageRestLocal[s][k].z < 0.01f) {
                        const f32 backBias = glm::dot(m_cagePosW[s][k] - worldRest[s][k], -hairBackAxisW);
                        if (backBias > 0.01f) {
                            m_cagePosW[s][k] += hairBackAxisW * backBias;
                        }
                    }
                }
            }
        }

        // Clamp world deviation & map back to hair-local space (strict posterior clamp eliminates chest hair blobs!)
        std::array<std::array<glm::vec3, HAIR_SEG_NODES>, HAIR_STRANDS> deltaLocal{};
        f32 maxDeltaLen = 0.0f;
        for (u32 s = 0; s < HAIR_STRANDS; ++s) {
            for (u32 k = 1; k < HAIR_SEG_NODES; ++k) {
                const f32 uSeg = static_cast<f32>(k) / static_cast<f32>(HAIR_SEG_NODES - 1u);
                const f32 maxDev = glm::mix(glm::mix(0.038f, 0.135f, uSeg), glm::mix(0.030f, 0.095f, uSeg), upness);
                const glm::vec3 dev = m_cagePosW[s][k] - worldRest[s][k];
                const f32 devL = glm::length(dev);
                if (devL > maxDev) {
                    m_cagePosW[s][k] = worldRest[s][k] + (dev / devL) * maxDev;
                }
                glm::vec3 posL = glm::vec3(invHairWorldM * glm::vec4(m_cagePosW[s][k], 1.0f));
                if (m_cageRestLocal[s][k].z < 0.01f && posL.z > m_cageRestLocal[s][k].z + 0.015f) {
                    posL.z = m_cageRestLocal[s][k].z + 0.015f;
                    m_cagePosW[s][k] = glm::vec3(hairWorldM * glm::vec4(posL, 1.0f));
                }
                deltaLocal[s][k] = posL - m_cageRestLocal[s][k];
                maxDeltaLen = std::max(maxDeltaLen, glm::length(deltaLocal[s][k]));
            }
        }

        if (maxDeltaLen < 1e-4f) return;

        glm::vec3 bMin = m_hairBaseMin;
        glm::vec3 bMax = m_hairBaseMax;
        for (const HairBindVert& hv : m_hairActiveVerts) {
            const u8 k0 = hv.seg;
            const u8 k1 = k0 + 1u;
            const glm::vec3 d0 = glm::mix(deltaLocal[hv.s0][k0], deltaLocal[hv.s1][k0], hv.wS1);
            const glm::vec3 d1 = glm::mix(deltaLocal[hv.s0][k1], deltaLocal[hv.s1][k1], hv.wS1);
            const glm::vec3 d  = glm::mix(d0, d1, hv.wSeg) * hv.mobility;
            const glm::vec3 np = m_hairRestPos[hv.vertIdx] + d;
            mesh.vertices[hv.vertIdx].position = np;
            bMin = glm::min(bMin, np);
            bMax = glm::max(bMax, np);
        }
        mesh.aabbMin = bMin;
        mesh.aabbMax = bMax;
        mesh.gpuDirty = true;
    }

    Scene::SecondaryClothParams stepShirtCloth(
        const glm::vec3& rootPosW, const glm::vec3& rootVelW,
        f32 charYawRad, f32 armSpeedMps, f32 dt)
    {
        Scene::SecondaryClothParams out{};
        if (dt <= 0.0f) return out;
        (void)rootPosW;

        const f32 speedHoriz = std::hypot(rootVelW.x, rootVelW.z);
        const f32 targetEx = std::clamp((speedHoriz + armSpeedMps * 0.45f) / 4.8f, 0.0f, 1.0f);
        m_exertionSmooth += (targetEx - m_exertionSmooth) * (1.0f - std::exp(-3.0f * dt));

        // 2nd-order cloth hem sway from horizontal acceleration & wind drag in character-local XZ
        glm::vec3 accelW(0.0f);
        if (m_hasPrevRootVel) {
            accelW = (rootVelW - m_prevRootVel) / std::max(dt, 1e-3f);
            const f32 aLen = std::hypot(accelW.x, accelW.z);
            if (aLen > 24.0f) {
                const f32 s = 24.0f / aLen;
                accelW.x *= s; accelW.z *= s;
            }
        }
        m_prevRootVel = rootVelW;
        m_hasPrevRootVel = true;

        const glm::vec3 fwdW(std::sin(charYawRad), 0.0f, std::cos(charYawRad));
        const glm::vec3 rightW(-fwdW.z, 0.0f, fwdW.x);
        const glm::vec3 driveW = -accelW * 0.0022f - rootVelW * 0.0038f;
        glm::vec3 targetLocal(glm::dot(driveW, rightW), 0.0f, glm::dot(driveW, fwdW));
        targetLocal.y = std::clamp(-rootVelW.y * 0.0025f, -0.012f, 0.012f);

        const f32 dtSub = std::min(dt, 1.0f / 30.0f);
        constexpr f32 kSpring = 110.0f;
        constexpr f32 kDamp = 15.0f;
        const glm::vec3 f = (targetLocal - m_clothOffsetLocal) * kSpring - m_clothVelLocal * kDamp;
        m_clothVelLocal += f * dtSub;
        m_clothOffsetLocal += m_clothVelLocal * dtSub;
        const f32 offLen = glm::length(m_clothOffsetLocal);
        if (offLen > 0.028f) m_clothOffsetLocal *= (0.028f / offLen);

        // Continuous ribcage breathing modulated by exertion
        const f32 breathHz = glm::mix(0.26f, 0.56f, m_exertionSmooth);
        m_breathPhase = std::fmod(m_breathPhase + glm::two_pi<f32>() * breathHz * dt, glm::two_pi<f32>());
        const f32 breathAmp = glm::mix(0.0038f, 0.0068f, m_exertionSmooth);

        out.hemSwayLocal = m_clothOffsetLocal;
        out.breathExpand = std::sin(m_breathPhase) * breathAmp;
        out.active = true;
        return out;
    }

    void stepEyeGaze(SkeletonData& skel, const glm::mat4& charRootM, const glm::vec3& gazeTargetW, f32 dt) {
        if (dt <= 0.0f) return;
        const f32 aSaccade = 1.0f - std::exp(-22.0f * std::min(dt, 0.05f));

        auto aimOneEye = [&](i32 eyeIdx, const glm::quat& restRot, f32& curYaw, f32& curPitch) {
            if (eyeIdx < 0 || static_cast<std::size_t>(eyeIdx) >= skel.joints.size()) return;
            auto& eyeJ = skel.joints[static_cast<std::size_t>(eyeIdx)];
            glm::mat4 parentWorldM = charRootM;
            if (eyeJ.parentIndex >= 0 && static_cast<std::size_t>(eyeJ.parentIndex) < skel.joints.size()) {
                parentWorldM = charRootM * skel.joints[static_cast<std::size_t>(eyeJ.parentIndex)].worldMatrix;
            }
            const glm::vec3 targetParent = glm::vec3(glm::inverse(parentWorldM) * glm::vec4(gazeTargetW, 1.0f));
            const glm::vec3 dirL = targetParent - eyeJ.localTranslation;
            const f32 dLen = glm::length(dirL);
            f32 tgtYaw = 0.0f, tgtPitch = 0.0f;
            if (dLen > 0.10f) {
                const glm::vec3 d = dirL / dLen;
                if (d.z > 0.25f) {
                    const f32 horiz = std::max(0.01f, std::hypot(d.x, d.z));
                    tgtYaw   = std::clamp(std::atan2(d.x, d.z), -glm::radians(16.0f), glm::radians(16.0f));
                    tgtPitch = std::clamp(-std::atan2(d.y, horiz), -glm::radians(10.0f), glm::radians(10.0f));
                }
            }
            curYaw   += (tgtYaw   - curYaw)   * aSaccade;
            curPitch += (tgtPitch - curPitch) * aSaccade;
            const glm::quat qYaw   = glm::angleAxis(curYaw,   glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::quat qPitch = glm::angleAxis(curPitch, glm::vec3(1.0f, 0.0f, 0.0f));
            eyeJ.localRotation = glm::normalize(restRot * qYaw * qPitch);
        };

        aimOneEye(m_eyeLJoint, m_eyeLRestRot, m_eyeYawL, m_eyePitchL);
        aimOneEye(m_eyeRJoint, m_eyeRRestRot, m_eyeYawR, m_eyePitchR);
    }

    glm::vec3 stepWeaponInertia(const glm::vec3& desiredAimFwdW, f32 dt) {
        if (!std::isfinite(desiredAimFwdW.x + desiredAimFwdW.y + desiredAimFwdW.z) ||
            glm::length(desiredAimFwdW) < 1e-5f) {
            return m_hasAimLag ? m_aimLagFwd : glm::vec3(0.0f, 0.0f, 1.0f);
        }
        const glm::vec3 dNorm = glm::normalize(desiredAimFwdW);
        if (!m_hasAimLag || dt <= 0.0f ||
            !std::isfinite(m_aimLagFwd.x + m_aimLagFwd.y + m_aimLagFwd.z) ||
            !std::isfinite(m_aimLagVel.x + m_aimLagVel.y + m_aimLagVel.z)) {
            m_aimLagFwd = dNorm;
            m_aimLagVel = glm::vec3(0.0f);
            m_hasAimLag = true;
            return dNorm;
        }
        const f32 dtSub = std::min(dt, 1.0f / 30.0f);
        constexpr f32 omega = 34.0f;
        // Unconditionally stable critically-damped analytical spring (NEVER diverges at 30 Hz!)
        const f32 e = std::exp(-omega * dtSub);
        const glm::vec3 d = m_aimLagFwd - dNorm;
        const glm::vec3 temp = (m_aimLagVel + omega * d) * dtSub;
        m_aimLagVel = (m_aimLagVel - omega * temp) * e;
        m_aimLagFwd = dNorm + (d + temp) * e;
        if (glm::length(m_aimLagFwd) < 1e-4f) {
            m_aimLagFwd = dNorm;
        } else {
            m_aimLagFwd = glm::normalize(m_aimLagFwd);
        }
        // Hard clamp angular lag <= 2.0 deg so weapon aim stays sharp & snaps quickly
        const f32 maxSin = std::sin(glm::radians(2.0f));
        const glm::vec3 diff = m_aimLagFwd - dNorm;
        const f32 diffLen = glm::length(diff);
        if (diffLen > maxSin) {
            m_aimLagFwd = glm::normalize(dNorm + (diff / diffLen) * maxSin);
            m_aimLagVel *= 0.5f;
        }
        return m_aimLagFwd;
    }

    f32 exertion01() const { return m_exertionSmooth; }
    i32 headJointIndex() const { return m_headJoint; }

private:
    struct HairBindVert {
        u32 vertIdx = 0;
        u8 s0 = 0;
        u8 s1 = 0;
        u8 seg = 0;
        f32 wS1 = 0.0f;
        f32 wSeg = 0.0f;
        f32 mobility = 0.0f;
    };

    bool m_hairBound = false;
    bool m_hairInitialized = false;
    u32  m_hairMeshId = UINT32_MAX;
    i32  m_hairNodeIndex = -1;
    glm::vec3 m_hairBaseMin{0.0f};
    glm::vec3 m_hairBaseMax{0.0f};
    glm::vec3 m_scalpCenterLocal{0.0f};
    std::vector<glm::vec3> m_hairRestPos;
    std::vector<HairBindVert> m_hairActiveVerts;
    std::array<std::array<glm::vec3, HAIR_SEG_NODES>, HAIR_STRANDS> m_cageRestLocal{};
    std::array<std::array<glm::vec3, HAIR_SEG_NODES>, HAIR_STRANDS> m_cagePosW{};
    std::array<std::array<glm::vec3, HAIR_SEG_NODES>, HAIR_STRANDS> m_cagePrevPosW{};
    std::array<std::array<f32, HAIR_SEG_NODES>, HAIR_STRANDS> m_cageSegLen{};

    i32 m_eyeLJoint = -1;
    i32 m_eyeRJoint = -1;
    i32 m_headJoint = -1;
    glm::quat m_eyeLRestRot{1.0f, 0.0f, 0.0f, 0.0f};
    glm::quat m_eyeRRestRot{1.0f, 0.0f, 0.0f, 0.0f};
    f32 m_eyeYawL = 0.0f, m_eyePitchL = 0.0f;
    f32 m_eyeYawR = 0.0f, m_eyePitchR = 0.0f;

    glm::vec3 m_prevRootVel{0.0f};
    bool m_hasPrevRootVel = false;
    glm::vec3 m_clothOffsetLocal{0.0f};
    glm::vec3 m_clothVelLocal{0.0f};
    f32 m_breathPhase = 0.0f;
    f32 m_exertionSmooth = 0.0f;

    glm::vec3 m_aimLagFwd{0.0f, 0.0f, 1.0f};
    glm::vec3 m_aimLagVel{0.0f};
    bool m_hasAimLag = false;
};

} // namespace aether
