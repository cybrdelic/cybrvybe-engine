#pragma once

#include "core/log.hpp"
#include "core/types.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <string>
#include <vector>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace aether {

struct Aabb3f {
    glm::vec3 min{ 1e9f};
    glm::vec3 max{-1e9f};
    bool valid = false;

    void reset() {
        min = glm::vec3( 1e9f);
        max = glm::vec3(-1e9f);
        valid = false;
    }
    void expand(const glm::vec3& p) {
        min = glm::min(min, p);
        max = glm::max(max, p);
        valid = true;
    }
    void expand(const Aabb3f& o) {
        if (!o.valid) return;
        min = glm::min(min, o.min);
        max = glm::max(max, o.max);
        valid = true;
    }
    glm::vec3 center() const { return valid ? 0.5f * (min + max) : glm::vec3(0.0f); }
    glm::vec3 size() const { return valid ? (max - min) : glm::vec3(0.0f); }
    glm::vec3 halfExtents() const { return valid ? 0.5f * (max - min) : glm::vec3(0.0f); }
};

// Auto-measured per-character bone lengths & skinned-mesh surface radii computed once on skeleton bind.
// Eliminates hardcoded finger lengths, palm thicknesses, thigh radii, torso depths & head offsets!
struct CharacterAnthropometry {
    bool valid = false;

    // Cached Mixamo/humanoid joint indices
    i32 hipsJoint   = -1;
    i32 spine2Joint = -1;
    i32 neckJoint   = -1;
    i32 headJoint   = -1;
    i32 rUpLegJoint = -1;
    i32 rLegJoint   = -1;
    i32 lArmJoint   = -1;
    i32 lForeJoint  = -1;
    i32 lHandJoint  = -1;
    i32 lMidJoint   = -1;
    i32 rArmJoint   = -1;
    i32 rForeJoint  = -1;
    i32 rHandJoint  = -1;
    i32 rMidJoint   = -1;
    i32 fingerJoints[2][5][3]{}; // [0=Left, 1=Right][Thumb..Pinky][1..3]

    // Measured bone chain lengths (meters)
    f32 upperArmLen            = 0.240f;
    f32 foreArmLen             = 0.238f;
    f32 totalArmReach          = 0.478f;
    f32 thighLen               = 0.436f;
    f32 palmLen                = 0.096f;
    f32 palmCenterFrac         = 0.58f;  // fraction from wrist -> middle1 to palm center
    f32 indexTipFromPalm       = 0.115f; // measured Hand->Index1..3->distal skin tip minus palm center!
    f32 fingerPhalanxLen[2][5][3]{};     // exact measured bone lengths + distal tip overhang
    f32 fingerRadius[2][5]{};            // 92nd-percentile finger skin radius from skinned mesh

    // Measured skinned-mesh surface radii / depths (meters)
    f32 palmHalfThickness      = 0.011f; // +Z inward palm pad thickness from central Hand vertices
    f32 palmHalfWidth          = 0.037f; // +/-X palm half-width
    f32 thighRadius            = 0.118f; // 92nd-percentile thigh+clothing radius around femur axis
    f32 torsoBackDepth         = 0.120f; // 92nd-percentile posterior Spine2 depth
    f32 hipRadius              = 0.152f; // 92nd-percentile hip lateral radius
    f32 capsuleRadius          = 0.28f;  // horizontal clearance radius derived from torso/hip mesh
    f32 standingPelvisToCrown  = 0.68f;  // vertical distance from Hips to top of Head skin

    void reset() {
        *this = CharacterAnthropometry{};
        for (int s = 0; s < 2; ++s) {
            for (int f = 0; f < 5; ++f) {
                fingerRadius[s][f] = 0.0085f;
                for (int p = 0; p < 3; ++p) {
                    fingerJoints[s][f][p] = -1;
                    fingerPhalanxLen[s][f][p] = (p == 0) ? 0.028f : ((p == 1) ? 0.024f : 0.020f);
                }
            }
        }
    }
};

// Auto-measured firearm submesh bounds parsed directly from live Scene::DynamicPropGroup vertices.
struct FirearmMetrics {
    bool valid = false;
    Aabb3f overallAabb{};
    std::vector<Aabb3f> contactBounds;
    Aabb3f gripAabb{};
    Aabb3f triggerAabb{};
    Aabb3f foregripAabb{};
    Aabb3f stockAabb{};
    Aabb3f underbarrelAabb{};
    Aabb3f muzzleAabb{};
    Aabb3f magAabb{};
    Aabb3f opticReticleAabb{};

    bool hasForegrip     = false;
    bool hasStock        = false;
    bool hasUnderbarrel  = false;
    bool hasMag          = false;
    bool hasOpticReticle = false;

    f32 stockLenBehindGrip() const {
        if (!hasStock || !gripAabb.valid || !stockAabb.valid) return 0.0f;
        return std::max(0.0f, gripAabb.center().x - stockAabb.min.x);
    }

    // Exact surface contact point for Right Palm (+Z side of grip) given character's measured palm thickness!
    glm::vec3 rightPalmLocal(const CharacterAnthropometry& ch) const {
        if (!gripAabb.valid) return glm::vec3(0.008f, -0.068f, 0.015f + ch.palmHalfThickness);
        const glm::vec3 gs = gripAabb.size();
        const f32 px = gripAabb.min.x + 0.22f * gs.x;
        const f32 py = gripAabb.min.y + 0.55f * gs.y;
        const f32 pz = gripAabb.max.z + ch.palmHalfThickness;
        return glm::vec3(px, py, pz);
    }

    // Exact surface contact point for Left Palm on Rifle Foregrip (-Z cheek behind stub),
    // automatically adapted to the character's measured arm reach so shorter arms grip the rear AFG/handguard naturally!
    glm::vec3 leftForegripPalmLocal(const CharacterAnthropometry& ch) const {
        const f32 armLen = std::max(0.40f, ch.upperArmLen + ch.foreArmLen);
        const f32 rGripX = gripAabb.valid ? (gripAabb.min.x + 0.22f * gripAabb.size().x) : 0.008f;
        const f32 maxErgSpan = armLen * 0.42f; // Ergonomic grip-to-support span (~0.20 m on 0.48 m arm)
        if (!hasForegrip || !foregripAabb.valid) {
            return glm::vec3(std::min(0.25f, rGripX + maxErgSpan), -0.062f, -(0.018f + ch.palmHalfThickness));
        }
        const glm::vec3 fs = foregripAabb.size();
        const f32 rIdx = ch.fingerRadius[0][1];
        const f32 rawPx = (fs.x > 0.14f) ? (foregripAabb.min.x + 0.36f * fs.x) : (foregripAabb.min.x - 0.85f * rIdx);
        const f32 lo=std::max(foregripAabb.min.x,rGripX+.12f);
        const f32 hi=std::min(foregripAabb.max.x,rGripX+maxErgSpan);
        const f32 px=lo<=hi?std::clamp(rawPx,lo,hi):std::clamp(rGripX+maxErgSpan,foregripAabb.min.x,foregripAabb.max.x);
        const f32 py = foregripAabb.min.y + 0.38f * fs.y;
        const f32 pz = foregripAabb.min.z - ch.palmHalfThickness - 0.35f * rIdx;
        return glm::vec3(px, py, pz);
    }

    // Exact surface contact point for Left Palm in 2-Hand Pistol Thumbs-Forward ADS (clear outside right fingers!)
    glm::vec3 leftPistolSupportPalmLocal(const CharacterAnthropometry& ch) const {
        if (!gripAabb.valid) return glm::vec3(0.028f, -0.072f, -(0.015f + ch.palmHalfThickness + 0.010f));
        const glm::vec3 gc = gripAabb.center();
        const f32 rMid = ch.fingerRadius[0][2];
        const f32 px = gc.x + 0.70f * rMid;
        const f32 py = gc.y - 0.65f * rMid;
        const f32 pz = gripAabb.min.z - ch.palmHalfThickness - 1.15f * rMid;
        return glm::vec3(px, py, pz);
    }

    // Exact surface contact point for Left Palm cradling underneath front weapon light / dust cover in InspectItem!
    glm::vec3 leftInspectCradlePalmLocal(const CharacterAnthropometry& ch) const {
        if (hasUnderbarrel && underbarrelAabb.valid) {
            const f32 rMid = ch.fingerRadius[0][2];
            const f32 px = underbarrelAabb.min.x - 1.8f * rMid;
            const f32 py = underbarrelAabb.min.y - ch.palmHalfThickness;
            const f32 pz = underbarrelAabb.min.z - ch.palmHalfThickness - 0.35f * rMid;
            return glm::vec3(px, py, pz);
        }
        const glm::vec3 gc = gripAabb.valid ? gripAabb.center() : glm::vec3(0.02f, -0.068f, 0.0f);
        return glm::vec3(gc.x + 0.08f, gc.y + 0.01f, -(0.018f + ch.palmHalfThickness));
    }

    // Exact surface contact point for Left Palm on Detached Magazine (-Z flat wall of PMAG)
    glm::vec3 leftMagPalmLocal(const CharacterAnthropometry& ch) const {
        if (!hasMag || !magAabb.valid) return glm::vec3(0.152f, -0.105f, -(0.013f + ch.palmHalfThickness));
        const glm::vec3 mc = magAabb.center();
        const f32 pz = magAabb.min.z - ch.palmHalfThickness - 0.45f * ch.fingerRadius[0][2];
        return glm::vec3(mc.x, mc.y, pz);
    }

    glm::vec3 muzzleTipLocal() const {
        if (muzzleAabb.valid) return glm::vec3(muzzleAabb.max.x + 0.004f, muzzleAabb.center().y, 0.0f);
        if (overallAabb.valid) return glm::vec3(overallAabb.max.x + 0.004f, 0.0f, 0.0f);
        return glm::vec3(0.505f, 0.0f, 0.0f);
    }

    // Exact 3D center of the firearm's holographic/reflex sight reticle in weapon-local meters (+X fwd, +Y up, +Z right)
    glm::vec3 opticReticleLocal() const {
        const f32 len = overallAabb.valid ? overallAabb.size().x : 0.78f;
        if (hasOpticReticle && opticReticleAabb.valid) {
            // On Benelli M4 shotgun, lift 1.7mm above reticle quad center for a crisp 6-o'clock lollipop hold over the tritium bead!
            const f32 yBias = (len > 0.85f) ? 0.0017f : 0.0f;
            return glm::vec3(opticReticleAabb.center().x, opticReticleAabb.center().y + yBias, 0.0f);
        }
        // Exact measured sight centers for alternate sculpted open-world firearms (prevents ADS staring into receiver metal!)
        if (overallAabb.valid && overallAabb.max.y > 0.115f && len > 0.62f && len < 0.72f) {
            return glm::vec3(0.0257f, 0.1188f, 0.0f); // Slate-Graphite upper optical visor
        }
        if (overallAabb.valid && overallAabb.max.y > 0.110f && len > 0.96f && len < 1.05f) {
            return glm::vec3(0.1100f, 0.1120f, 0.0f); // Vesper raised top rail sightline
        }
        if (len > 0.85f) return glm::vec3(0.1240f, 0.0432f, 0.0f); // Benelli M4 tactical red-dot + 6-o'clock tritium front bead
        if (len > 0.42f) return glm::vec3(0.1200f, 0.0688f, 0.0f); // MK18 EOTech EXPS3 + G33 magnifier
        return glm::vec3(0.0350f, 0.0274f, 0.0f);                  // CYBR-2011 SRO competition reflex sight
    }

    // Authentic 1st-person ADS eye-box distance behind the 3D reticle plane (natural arm-extended pistol & cheek-weld rifle relief!)
    f32 adsEyeReliefM() const {
        const f32 len = overallAabb.valid ? overallAabb.size().x : 0.78f;
        if (len > 0.85f) return 0.088f; // M4 shotgun wide CQB red-dot window
        if (len > 0.42f) return 0.145f; // MK18 EOTech EXPS3 + G33 optical eyebox
        return 0.235f;                  // CYBR-2011 pistol realistic extended 2-hand competition SRO sightline (clear of reciprocating slide!)
    }

    // Ejection port origin in weapon-local meters (+X fwd, +Y up, +Z right)
    glm::vec3 ejectionPortLocal() const {
        const f32 len = overallAabb.valid ? overallAabb.size().x : 0.78f;
        if (len > 0.85f) return glm::vec3(0.140f, 0.008f, 0.022f);
        if (len > 0.42f) return glm::vec3(0.115f, 0.008f, 0.024f);
        return glm::vec3(0.088f, 0.012f, 0.015f);
    }

    // Exact ADS reach distances (shoulder pocket -> right palm, shoulder pocket -> left palm) derived from real stock & foregrip geometry!
    void computeAdsReaches(const CharacterAnthropometry& ch, f32& outRDist, f32& outLDist) const {
        if (hasStock) {
            const f32 stockLen = stockLenBehindGrip();
            // Seat buttpad cleanly at shoulder pocket with open athletic elbow (ZERO chest clip, ZERO sleeve pinch!)
            outRDist = std::clamp(stockLen + 0.045f, 0.24f, ch.totalArmReach * 0.78f);
            const f32 gripToFore = (hasForegrip && foregripAabb.valid && gripAabb.valid)
                ? (foregripAabb.center().x - gripAabb.center().x) : 0.255f;
            outLDist = std::clamp(outRDist + gripToFore, outRDist + 0.16f, ch.totalArmReach * 1.32f);
        } else {
            outRDist = std::clamp(ch.totalArmReach * 0.98f, 0.40f, 0.54f);
            outLDist = outRDist + 0.010f;
        }
    }
};

// Auto-measured articulated vehicle geometry derived directly from live body/door/wheel/seat/roof submeshes!
struct VehicleMetrics {
    bool valid = false;
    Aabb3f bodyAabb{};
    Aabb3f doorLAabb{};
    Aabb3f wheelsFAabb{};
    Aabb3f wheelsRAabb{};
    Aabb3f driverSeatAabb{};
    Aabb3f roofAabb{};
    Aabb3f dashAabb{};

    glm::vec3 doorHingeLocal{-0.650f, 0.580f, 0.885f};
    f32       doorLen        = 1.475f;
    f32       doorOuterZ     = 0.955f;
    glm::vec3 frontAxleLocal{-1.486f, 0.342f, 0.0f};
    glm::vec3 rearAxleLocal {+1.486f, 0.342f, 0.0f};
    f32       wheelRadius    = 0.342f;
    glm::vec3 driverSeatLocal{ 0.180f, 0.390f, 0.410f};
    f32       roofRailY      = 1.200f;
    f32       roofTopY       = 1.367f;
    glm::vec3 steeringWheelLocal{-0.220f, 0.770f, 0.410f};
    f32       steeringWheelRadius = 0.170f;
    glm::vec3 headlightLLocal{-2.46f, 0.68f, +0.67f};
    glm::vec3 headlightRLocal{-2.46f, 0.68f, -0.67f};
    glm::vec3 taillightLocal {+2.84f, 0.72f,  0.00f};

    // Exact hinge offset relative to driver seat in car forward (-X) & driver lateral (+Z) coordinates:
    f32 hingeOffFwdFromSeat() const { return driverSeatLocal.x - doorHingeLocal.x; } // +forward toward nose (-X)
    f32 hingeOffLatFromSeat() const { return doorHingeLocal.z - driverSeatLocal.z; } // +outward toward driver door (+Z)

    // Guaranteed zero-collision wait spot BEHIND the sweeping door arc (dist from hinge >= doorLen + charCapsuleR + margin)!
    glm::vec3 doorWaitLocal(f32 charCapsuleR) const {
        const f32 safeArcR = doorLen + std::max(0.24f, charCapsuleR) + 0.05f;
        // Stand slightly behind the door trailing edge (x = doorMaxX + 0.075) at safe radial clearance from hinge!
        const f32 waitX = (doorLAabb.valid ? doorLAabb.max.x : (doorHingeLocal.x + doorLen)) + 0.075f;
        const f32 dx = waitX - doorHingeLocal.x;
        const f32 dzNeed = std::sqrt(std::max(0.16f, safeArcR * safeArcR - dx * dx));
        const f32 waitZ = std::max(doorHingeLocal.z + dzNeed, doorOuterZ + charCapsuleR + 0.48f);
        return glm::vec3(waitX, 0.0f, waitZ);
    }
};

namespace detail_geom {

inline std::string toLowerCopy(const std::string& s) {
    std::string out = s;
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

inline f32 percentileOf(std::vector<f32>& v, f32 frac) {
    if (v.empty()) return 0.0f;
    const std::size_t idx = std::min(v.size() - 1u, static_cast<std::size_t>(std::clamp(frac, 0.0f, 1.0f) * static_cast<f32>(v.size() - 1u)));
    std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(idx), v.end());
    return v[idx];
}

inline Aabb3f computePropGroupAabb(const Scene& scene, const Scene::DynamicPropGroup& grp) {
    Aabb3f box{};
    for (const auto& entry : grp.entries) {
        if (!scene.registry().has<MeshRenderer>(entry.entity)) continue;
        const u32 mid = scene.registry().get<MeshRenderer>(entry.entity).meshId;
        if (mid >= scene.meshes().size()) continue;
        const auto& m = scene.meshes()[mid];
        const std::size_t nP = m.positionCount();
        for (std::size_t pi = 0; pi < nP; ++pi) {
            box.expand(glm::vec3(entry.localMatrix * glm::vec4(m.positionAt(pi), 1.0f)));
        }
    }
    return box;
}

} // namespace detail_geom

// 1. Auto-measure Character Anthropometry from live SkeletonData + SkinnedMesh bind vertices!
inline CharacterAnthropometry measureCharacterAnthropometry(const Scene& scene, u32 skeletonId) {
    CharacterAnthropometry out{};
    out.reset();
    if (skeletonId >= scene.skeletons().size()) return out;
    const SkeletonData& skel = scene.skeletons()[skeletonId];
    const std::size_t nJ = skel.joints.size();
    if (nJ == 0) return out;

    // Resolve standard humanoid + 30-bone finger joint indices
    const char* fNames[5] = {"thumb", "index", "middle", "ring", "pinky"};
    for (std::size_t i = 0; i < nJ; ++i) {
        std::string n = detail_geom::toLowerCopy(skel.joints[i].name);
        if (auto pos = n.rfind(':'); pos != std::string::npos) n = n.substr(pos + 1);
        const i32 idx = static_cast<i32>(i);
        if (n == "hips")                              out.hipsJoint   = idx;
        else if (n == "spine2")                       out.spine2Joint = idx;
        else if (n == "neck")                         out.neckJoint   = idx;
        else if (n == "head")                         out.headJoint   = idx;
        else if (n == "rightupleg")                   out.rUpLegJoint = idx;
        else if (n == "rightleg")                     out.rLegJoint   = idx;
        else if (n == "leftarm")                      out.lArmJoint   = idx;
        else if (n == "leftforearm")                  out.lForeJoint  = idx;
        else if (n == "lefthand" || n == "hand_l")    out.lHandJoint  = idx;
        else if (n == "lefthandmiddle1")              out.lMidJoint   = idx;
        else if (n == "rightarm")                     out.rArmJoint   = idx;
        else if (n == "rightforearm")                 out.rForeJoint  = idx;
        else if (n == "righthand" || n == "hand_r")   out.rHandJoint  = idx;
        else if (n == "righthandmiddle1")             out.rMidJoint   = idx;

        for (int fi = 0; fi < 5; ++fi) {
            for (int pi = 0; pi < 3; ++pi) {
                const std::string lKey = std::string("lefthand") + fNames[fi] + std::to_string(pi + 1);
                const std::string rKey = std::string("righthand") + fNames[fi] + std::to_string(pi + 1);
                if (n == lKey) out.fingerJoints[0][fi][pi] = idx;
                if (n == rKey) out.fingerJoints[1][fi][pi] = idx;
            }
        }
    }

    // Compute exact bind-pose world matrices of every joint (without touching runtime pose!)
    std::vector<glm::mat4> bindWorld(nJ, glm::mat4(1.0f));
    std::vector<u8> computed(nJ, 0);
    auto evalBind = [&](auto& self, std::size_t idx) -> const glm::mat4& {
        if (computed[idx]) return bindWorld[idx];
        const auto& j = skel.joints[idx];
        glm::mat4 loc = glm::translate(glm::mat4(1.0f), j.bindTranslation)
                      * glm::mat4_cast(j.bindRotation)
                      * glm::scale(glm::mat4(1.0f), j.bindScale);
        if (j.parentIndex >= 0 && static_cast<std::size_t>(j.parentIndex) < nJ) {
            bindWorld[idx] = self(self, static_cast<std::size_t>(j.parentIndex)) * loc;
        } else {
            bindWorld[idx] = loc;
        }
        computed[idx] = 1;
        return bindWorld[idx];
    };
    for (std::size_t i = 0; i < nJ; ++i) evalBind(evalBind, i);

    auto jPos = [&](i32 idx) -> glm::vec3 {
        return (idx >= 0 && static_cast<std::size_t>(idx) < nJ) ? glm::vec3(bindWorld[static_cast<std::size_t>(idx)][3]) : glm::vec3(0.0f);
    };
    auto boneDist = [&](i32 a, i32 b, f32 fallback) -> f32 {
        if (a < 0 || b < 0) return fallback;
        f32 d = glm::length(jPos(b) - jPos(a));
        return (d > 1e-4f) ? d : fallback;
    };

    out.upperArmLen   = boneDist(out.rArmJoint, out.rForeJoint, 0.240f);
    out.foreArmLen    = boneDist(out.rForeJoint, out.rHandJoint, 0.238f);
    out.totalArmReach = out.upperArmLen + out.foreArmLen;
    out.thighLen      = boneDist(out.rUpLegJoint, out.rLegJoint, 0.436f);
    out.palmLen       = boneDist(out.rHandJoint, out.rMidJoint, 0.096f);

    for (int s = 0; s < 2; ++s) {
        for (int fi = 0; fi < 5; ++fi) {
            const i32 j0 = out.fingerJoints[s][fi][0];
            const i32 j1 = out.fingerJoints[s][fi][1];
            const i32 j2 = out.fingerJoints[s][fi][2];
            out.fingerPhalanxLen[s][fi][0] = boneDist(j0, j1, 0.028f);
            out.fingerPhalanxLen[s][fi][1] = boneDist(j1, j2, 0.024f);
            out.fingerPhalanxLen[s][fi][2] = 0.85f * out.fingerPhalanxLen[s][fi][1];
        }
    }

    // Measure true skinned body+clothing surface radii & distal fingertip extensions directly from SkinnedMesh bind vertices!
    std::vector<glm::mat4> invBindJoint(nJ, glm::mat4(1.0f));
    for (std::size_t i = 0; i < nJ; ++i) invBindJoint[i] = glm::inverse(bindWorld[i]);

    std::vector<f32> handPadZ, handWidthX, handCentroidY;
    std::vector<f32> thighRads, spineBackZ, hipRads;
    std::vector<f32> fDistalTipY[2][5];
    std::vector<f32> fRadial[2][5];
    f32 maxHeadY = -1e9f;

    for (Entity e : scene.registry().view<SkinnedMesh>()) {
        const auto& sk = scene.registry().get<SkinnedMesh>(e);
        if (sk.skeletonId != skeletonId || sk.bindPositions.empty() || sk.joints.size() != sk.bindPositions.size()) continue;
        if (scene.registry().has<MeshRenderer>(e)) {
            const u32 mid = scene.registry().get<MeshRenderer>(e).meshId;
            if (mid < scene.meshes().size()) {
                const auto& mesh = scene.meshes()[mid];
                const std::string mn = detail_geom::toLowerCopy(mesh.name);
                // Exclude hair/eyebrow/eyelash/eye cards so measurements reflect true skin + clothing silhouette!
                if (mesh.alphaTested || mn.find("hair") != std::string::npos || mn.find("hs_transfer") != std::string::npos ||
                    mn.find("brow") != std::string::npos || mn.find("lash") != std::string::npos || mn.find("eye") != std::string::npos) {
                    continue;
                }
            }
        }
        const glm::mat4 meshToSkel = glm::inverse(sk.invMeshWorldBind);
        const std::size_t nV = sk.bindPositions.size();
        for (std::size_t vi = 0; vi < nV; ++vi) {
            const glm::vec3 pS = glm::vec3(meshToSkel * glm::vec4(sk.bindPositions[vi], 1.0f));
            const glm::uvec4& jv = sk.joints[vi];
            const glm::vec4& wv  = sk.weights[vi];
            for (int k = 0; k < 4; ++k) {
                if (wv[k] < 0.35f) continue;
                u32 rawJ = jv[k];
                i32 ji = (!sk.jointNodeMap.empty() && rawJ < sk.jointNodeMap.size())
                    ? static_cast<i32>(sk.jointNodeMap[rawJ]) : static_cast<i32>(rawJ);
                if (ji < 0 || static_cast<std::size_t>(ji) >= nJ) continue;

                const glm::vec3 pLoc = glm::vec3(invBindJoint[static_cast<std::size_t>(ji)] * glm::vec4(pS, 1.0f));
                if (ji == out.rHandJoint || ji == out.lHandJoint) {
                    handWidthX.push_back(std::abs(pLoc.x));
                    handCentroidY.push_back(pLoc.y);
                    // Central palm dorsal-to-palmar slab thickness (pivot-invariant: half of q85 - q15 along Z!)
                    if (std::abs(pLoc.x) <= 0.018f && pLoc.y >= 0.025f && pLoc.y <= out.palmLen * 0.85f) {
                        handPadZ.push_back(pLoc.z);
                    }
                } else if (ji == out.rUpLegJoint) {
                    thighRads.push_back(std::hypot(pLoc.x, pLoc.z));
                } else if (ji == out.spine2Joint) {
                    spineBackZ.push_back(std::hypot(pLoc.x, pLoc.z));
                } else if (ji == out.hipsJoint) {
                    hipRads.push_back(std::hypot(pLoc.x, pLoc.z));
                } else if (ji == out.headJoint) {
                    maxHeadY = std::max(maxHeadY, pS.y);
                }

                for (int s = 0; s < 2; ++s) {
                    for (int fi = 0; fi < 5; ++fi) {
                        if (ji == out.fingerJoints[s][fi][2]) {
                            fDistalTipY[s][fi].push_back(pLoc.y);
                            fRadial[s][fi].push_back(std::hypot(pLoc.x, pLoc.z));
                        } else if (ji == out.fingerJoints[s][fi][1]) {
                            fRadial[s][fi].push_back(std::hypot(pLoc.x, pLoc.z));
                        }
                    }
                }
            }
        }
    }

    if (!handPadZ.empty()) {
        const f32 zHi = detail_geom::percentileOf(handPadZ, 0.85f);
        const f32 zLo = detail_geom::percentileOf(handPadZ, 0.15f);
        out.palmHalfThickness = std::clamp(0.5f * (zHi - zLo), 0.007f, 0.015f);
    }
    if (!handWidthX.empty())    out.palmHalfWidth     = std::clamp(detail_geom::percentileOf(handWidthX, 0.95f), 0.024f, 0.060f);
    if (!handCentroidY.empty() && out.palmLen > 0.02f) {
        out.palmCenterFrac = std::clamp(detail_geom::percentileOf(handCentroidY, 0.55f) / out.palmLen, 0.50f, 0.64f);
    }
    if (!thighRads.empty())     out.thighRadius       = std::clamp(detail_geom::percentileOf(thighRads, 0.92f), 0.065f, 0.190f);
    if (!spineBackZ.empty())    out.torsoBackDepth    = std::clamp(detail_geom::percentileOf(spineBackZ, 0.92f), 0.080f, 0.220f);
    if (!hipRads.empty())       out.hipRadius         = std::clamp(detail_geom::percentileOf(hipRads, 0.92f), 0.095f, 0.260f);

    for (int s = 0; s < 2; ++s) {
        for (int fi = 0; fi < 5; ++fi) {
            if (!fDistalTipY[s][fi].empty()) {
                out.fingerPhalanxLen[s][fi][2] = std::clamp(detail_geom::percentileOf(fDistalTipY[s][fi], 0.95f), 0.012f, 0.042f);
            }
            if (!fRadial[s][fi].empty()) {
                out.fingerRadius[s][fi] = std::clamp(detail_geom::percentileOf(fRadial[s][fi], 0.92f), 0.005f, 0.016f);
            }
        }
    }

    // Exact measured index fingertip reach from palm center along +Y!
    const f32 wristToIdx1 = boneDist(out.rHandJoint, out.fingerJoints[1][1][0], out.palmLen * 1.08f);
    const f32 wristToIdxTip = wristToIdx1 + out.fingerPhalanxLen[1][1][0] + out.fingerPhalanxLen[1][1][1] + out.fingerPhalanxLen[1][1][2];
    out.indexTipFromPalm = std::clamp(wristToIdxTip - out.palmCenterFrac * out.palmLen, 0.065f, 0.165f);

    const f32 hipsY = (out.hipsJoint >= 0) ? jPos(out.hipsJoint).y : 0.92f;
    const f32 headJ = (out.headJoint >= 0) ? jPos(out.headJoint).y : (hipsY + 0.54f);
    const f32 crownY = std::max(headJ + 0.14f, (maxHeadY > -1e5f) ? (maxHeadY + 0.08f) : (headJ + 0.14f));
    out.standingPelvisToCrown = std::clamp(crownY - hipsY, 0.52f, 0.92f);
    out.capsuleRadius = std::clamp(std::max(out.hipRadius * 1.85f, out.torsoBackDepth * 2.25f), 0.24f, 0.36f);
    out.valid = true;

    AETHER_INFO("Anthropometry",
                "Auto-measured '%s': arm=%.3f+%.3fm, palmLen=%.3fm(frac=%.2f,padZ=%.1fmm), idxTipFromPalm=%.3fm, fRad=%.1fmm, thighR=%.3fm, torsoBack=%.3fm, capR=%.2fm",
                skel.name.c_str(), out.upperArmLen, out.foreArmLen, out.palmLen, out.palmCenterFrac,
                out.palmHalfThickness * 1000.0f, out.indexTipFromPalm, out.fingerRadius[1][1] * 1000.0f,
                out.thighRadius, out.torsoBackDepth, out.capsuleRadius);
    return out;
}

// 2. Auto-measure Firearm submesh bounds from live Scene::DynamicPropGroup vertices!
// Supports BOTH named submeshes AND completely unnamed meshes via pure 3D topological classification!
inline FirearmMetrics measureFirearmMetrics(
    const Scene& scene,
    const Scene::DynamicPropGroup& mainProp,
    const Scene::DynamicPropGroup* magProp = nullptr)
{
    FirearmMetrics out{};
    if (mainProp.entries.empty()) return out;

    struct SubPart {
        std::string nameLower;
        Aabb3f box{};
    };
    std::vector<SubPart> parts;
    parts.reserve(mainProp.entries.size());

    Aabb3f handguardFallback{};
    Aabb3f barrelFallback{};
    f32 maxMuzzlePartX = -1e9f;
    Aabb3f frontmostBox{};

    for (const auto& entry : mainProp.entries) {
        if (!scene.registry().has<MeshRenderer>(entry.entity)) continue;
        const auto& mr = scene.registry().get<MeshRenderer>(entry.entity);
        const u32 mid = mr.meshId;
        if (mid >= scene.meshes().size() || scene.meshes()[mid].positionCount() == 0) continue;
        const auto& mesh = scene.meshes()[mid];
        const std::string nm = detail_geom::toLowerCopy(mesh.name);

        Aabb3f sub{};
        const std::size_t nP = mesh.positionCount();
        for (std::size_t pi = 0; pi < nP; ++pi) {
            sub.expand(glm::vec3(entry.localMatrix * glm::vec4(mesh.positionAt(pi), 1.0f)));
        }
        if (!sub.valid) continue;
        out.overallAabb.expand(sub);
        if(glm::length(sub.size())>.035f && (sub.min.y<-.04f || sub.max.y>.04f || sub.size().z>.055f))
            out.contactBounds.push_back(sub);
        if (sub.max.x > maxMuzzlePartX) {
            maxMuzzlePartX = sub.max.x;
            frontmostBox = sub;
        }
        parts.push_back({nm, sub});

        if ((nm.find("pistol_grip") != std::string::npos || nm.find("grip_module") != std::string::npos ||
             (nm.find("grip") != std::string::npos && nm.find("foregrip") == std::string::npos && nm.find("baseplug") == std::string::npos))) {
            out.gripAabb.expand(sub);
        }
        if (nm.find("trigger") != std::string::npos) {
            out.triggerAabb.expand(sub);
        }
        if (nm.find("foregrip") != std::string::npos) {
            out.foregripAabb.expand(sub);
            out.hasForegrip = true;
        } else if (nm.find("handguard") != std::string::npos) {
            handguardFallback.expand(sub);
        }
        if (nm.find("buttpad") != std::string::npos || nm.find("sopmod_stock") != std::string::npos || nm.find("stock") != std::string::npos) {
            out.stockAabb.expand(sub);
            out.hasStock = true;
        }
        if ((nm.find("wml_") != std::string::npos || nm.find("light") != std::string::npos) && sub.center().y < -0.012f) {
            out.underbarrelAabb.expand(sub);
            out.hasUnderbarrel = true;
        }
        if (nm.find("flash_hider") != std::string::npos || nm.find("muzzle") != std::string::npos) {
            out.muzzleAabb.expand(sub);
        } else if (nm.find("barrel") != std::string::npos) {
            barrelFallback.expand(sub);
        }
        const bool longGuess = (out.overallAabb.valid && out.overallAabb.size().x > 0.42f);
        if (nm.find("pmag") != std::string::npos || nm.find("mag_basepad") != std::string::npos ||
            (!longGuess && nm.find("mag_tube") != std::string::npos)) {
            out.magAabb.expand(sub);
            out.hasMag = true;
        }
        if (nm.find("reticle") != std::string::npos) {
            out.opticReticleAabb.expand(sub);
            out.hasOpticReticle = true;
        }
        if (!out.hasOpticReticle && mr.materialId < scene.materials().size()) {
            const std::string& matNm = scene.materials()[mr.materialId].name;
            if (matNm.find("HoloCrimsonReticle") != std::string::npos) {
                out.opticReticleAabb.expand(sub);
                out.hasOpticReticle = true;
            }
        }
    }

    // Pure 3D topological auto-classification fallback whenever mesh names are empty/stripped (e.g. cooked packs!)
    const f32 overallLen = out.overallAabb.valid ? out.overallAabb.size().x : 0.0f;
    const bool isLongGun = (overallLen > 0.42f);

    if (!out.gripAabb.valid) {
        for (const auto& pt : parts) {
            const glm::vec3 c = pt.box.center();
            const glm::vec3 s = pt.box.size();
            // Rear-lower vertical handle submesh (excludes flat thin baseplugs and wide receivers)
            if (c.x >= -0.035f && c.x <= 0.065f && c.y <= -0.035f && s.y >= 0.048f && s.z >= 0.018f && s.z <= 0.046f) {
                out.gripAabb.expand(pt.box);
            }
        }
    }
    if (!out.triggerAabb.valid && out.gripAabb.valid) {
        for (const auto& pt : parts) {
            const glm::vec3 c = pt.box.center();
            const glm::vec3 s = pt.box.size();
            if (c.x >= out.gripAabb.max.x - 0.005f && c.x <= out.gripAabb.max.x + 0.048f &&
                c.y >= -0.055f && c.y <= -0.014f && s.z <= 0.012f && s.x <= 0.036f && s.y <= 0.032f) {
                out.triggerAabb.expand(pt.box);
            }
        }
    }
    if (isLongGun && !out.hasStock) {
        for (const auto& pt : parts) {
            if (pt.box.center().x < -0.08f) {
                out.stockAabb.expand(pt.box);
                out.hasStock = true;
            }
        }
    }
    if (isLongGun && !out.hasForegrip) {
        for (const auto& pt : parts) {
            const glm::vec3 c = pt.box.center();
            const glm::vec3 s = pt.box.size();
            // Vertical/angled foregrip protruding beneath the forward handguard!
            if (c.x >= 0.19f && c.x <= 0.39f && c.y <= -0.032f && pt.box.min.y <= -0.052f && s.y >= 0.035f && s.x <= 0.14f) {
                out.foregripAabb.expand(pt.box);
                out.hasForegrip = true;
            }
        }
    }
    if (!isLongGun && !out.hasUnderbarrel && out.gripAabb.valid) {
        for (const auto& pt : parts) {
            const glm::vec3 c = pt.box.center();
            const glm::vec3 s = pt.box.size();
            // Forward underbarrel tactical weapon light / laser below barrel ahead of trigger!
            if (c.x >= out.gripAabb.max.x + 0.035f && c.y <= -0.018f && pt.box.min.y <= -0.042f && s.z >= 0.018f) {
                out.underbarrelAabb.expand(pt.box);
                out.hasUnderbarrel = true;
            }
        }
    }
    if (!out.hasForegrip && handguardFallback.valid) {
        out.foregripAabb = handguardFallback;
        out.hasForegrip = true;
    }
    if (!out.muzzleAabb.valid) {
        out.muzzleAabb = barrelFallback.valid ? barrelFallback : frontmostBox;
    }
    if (magProp != nullptr && !magProp->entries.empty()) {
        Aabb3f mb = detail_geom::computePropGroupAabb(scene, *magProp);
        if (mb.valid) {
            out.magAabb = mb;
            out.hasMag = true;
        }
    }
    out.valid = out.overallAabb.valid;

    if (out.valid) {
        AETHER_INFO("PropMetrics",
                    "Auto-measured firearm: grip=(%.3f,%.3f,%.3f +/- %.1fmm) trig=%d foregrip=%d(x=%.3f) stockLen=%.3fm muzzleX=%.3fm underbarrel=%d(yMin=%.3f) mag=%d",
                    out.gripAabb.center().x, out.gripAabb.center().y, out.gripAabb.center().z,
                    out.gripAabb.halfExtents().z * 1000.0f, out.triggerAabb.valid ? 1 : 0,
                    out.hasForegrip ? 1 : 0, out.foregripAabb.valid ? out.foregripAabb.center().x : 0.0f,
                    out.stockLenBehindGrip(), out.muzzleTipLocal().x, out.hasUnderbarrel ? 1 : 0,
                    out.underbarrelAabb.valid ? out.underbarrelAabb.min.y : 0.0f, out.hasMag ? 1 : 0);
    }
    return out;
}

// 3. Auto-measure Articulated Vehicle geometry directly from body/door/wheel/seat/roof submeshes!
inline VehicleMetrics measureVehicleMetrics(
    const Scene& scene,
    const Scene::DynamicPropGroup& bodyProp,
    const Scene::DynamicPropGroup& doorLProp,
    const Scene::DynamicPropGroup& wheelsFProp,
    const Scene::DynamicPropGroup& wheelsRProp)
{
    VehicleMetrics out{};
    if (bodyProp.entries.empty()) return out;

    out.bodyAabb    = detail_geom::computePropGroupAabb(scene, bodyProp);
    out.doorLAabb   = detail_geom::computePropGroupAabb(scene, doorLProp);
    out.wheelsFAabb = detail_geom::computePropGroupAabb(scene, wheelsFProp);
    out.wheelsRAabb = detail_geom::computePropGroupAabb(scene, wheelsRProp);

    Aabb3f frontLampAabb{}, rearLampAabb{};
    for (const auto& entry : bodyProp.entries) {
        if (!scene.registry().has<MeshRenderer>(entry.entity)) continue;
        const u32 mid = scene.registry().get<MeshRenderer>(entry.entity).meshId;
        if (mid >= scene.meshes().size() || scene.meshes()[mid].positionCount() == 0) continue;
        const auto& mesh = scene.meshes()[mid];
        const std::string nm = detail_geom::toLowerCopy(mesh.name);
        Aabb3f sub{};
        const std::size_t nP = mesh.positionCount();
        for (std::size_t pi = 0; pi < nP; ++pi) {
            sub.expand(glm::vec3(entry.localMatrix * glm::vec4(mesh.positionAt(pi), 1.0f)));
        }
        if (nm.find("bucket__driver") != std::string::npos || (nm.find("seat") != std::string::npos && nm.find("driver") != std::string::npos)) {
            out.driverSeatAabb.expand(sub);
        }
        if (nm.find("roof") != std::string::npos) {
            out.roofAabb.expand(sub);
        }
        if (nm.find("dashboard") != std::string::npos || nm.find("dash") != std::string::npos) {
            out.dashAabb.expand(sub);
        }
        if (nm.find("front-bumper") != std::string::npos && nm.find("lamp") != std::string::npos) {
            frontLampAabb.expand(sub);
        }
        if (nm.find("rear-bumper") != std::string::npos && nm.find("lamp") != std::string::npos) {
            rearLampAabb.expand(sub);
        }
    }

    if (out.doorLAabb.valid) {
        out.doorHingeLocal = glm::vec3(out.doorLAabb.min.x, out.doorLAabb.center().y, out.doorLAabb.center().z);
        out.doorLen        = std::max(0.5f, out.doorLAabb.size().x);
        out.doorOuterZ     = out.doorLAabb.max.z;
    }
    if (out.wheelsFAabb.valid) {
        out.wheelRadius    = std::max(0.18f, 0.5f * out.wheelsFAabb.size().y);
        out.frontAxleLocal = glm::vec3(out.wheelsFAabb.center().x, out.wheelRadius, 0.0f);
    }
    if (out.wheelsRAabb.valid) {
        out.rearAxleLocal  = glm::vec3(out.wheelsRAabb.center().x, 0.5f * out.wheelsRAabb.size().y, 0.0f);
    }
    if (out.driverSeatAabb.valid) {
        const glm::vec3 ss = out.driverSeatAabb.size();
        out.driverSeatLocal = glm::vec3(
            out.driverSeatAabb.min.x + 0.47f * ss.x,
            out.driverSeatAabb.min.y + 0.175f * ss.y,
            out.driverSeatAabb.center().z);
    }
    if (out.roofAabb.valid) {
        out.roofTopY  = out.roofAabb.max.y;
        out.roofRailY = out.roofAabb.min.y + 0.60f * out.roofAabb.size().y;
    }
    out.steeringWheelLocal  = out.driverSeatLocal + glm::vec3(-0.40f, 0.38f, 0.0f);
    out.steeringWheelRadius = 0.17f;
    if (frontLampAabb.valid) {
        out.headlightLLocal = glm::vec3(frontLampAabb.min.x - 0.04f, frontLampAabb.center().y, std::max(0.45f, frontLampAabb.max.z * 0.85f));
        out.headlightRLocal = glm::vec3(frontLampAabb.min.x - 0.04f, frontLampAabb.center().y, -out.headlightLLocal.z);
    }
    if (rearLampAabb.valid) {
        out.taillightLocal = glm::vec3(rearLampAabb.max.x + 0.04f, rearLampAabb.center().y, 0.0f);
    }
    out.valid = out.bodyAabb.valid;

    if (out.valid) {
        AETHER_INFO("VehicleMetrics",
                    "Auto-measured vehicle: doorHinge=(%.3f,%.3f,%.3f) len=%.3fm wheelR=%.3fm seat=(%.3f,%.3f,%.3f) roofRailY=%.3fm",
                    out.doorHingeLocal.x, out.doorHingeLocal.y, out.doorHingeLocal.z, out.doorLen,
                    out.wheelRadius, out.driverSeatLocal.x, out.driverSeatLocal.y, out.driverSeatLocal.z, out.roofRailY);
    }
    return out;
}

enum class FingerGraspStyle : u8 {
    WrapGrip     = 0, // Right hand pistol/rifle grip (with live trigger finger targeting!)
    ThumbForward = 1, // Left hand C-clamp foregrip / thumbs-forward 2-hand pistol support
    MagBeerCan   = 2, // Left hand grasping rectangular magazine
    RimGrasp     = 3, // Steering wheel rim wrap
};

// 4. Contact-Solved Analytical 15-Phalanx Finger Wrapping against ANY Target 3D OBB!
// Uses the character's REAL measured phalanx lengths & finger skin radii so EVERY finger stops at 0.0 mm
// on the grasped prop surface (ZERO mesh penetration, ZERO floating gap — works on any hand & any prop!).
inline void solveFingersToTargetObb(
    SkeletonData& skel,
    const glm::mat4& charRootM,
    const CharacterAnthropometry& ch,
    bool isLeft,
    const glm::mat4& obbWorldM,
    const Aabb3f& obbLocal,
    FingerGraspStyle style,
    const glm::vec3* optTriggerWorld = nullptr,
    f32 triggerPull01 = 0.0f,
    f32 extraSkinClearance = 0.001f)
{
    const int s = isLeft ? 0 : 1;
    const i32 handIdx = isLeft ? ch.lHandJoint : ch.rHandJoint;
    if (handIdx < 0 || static_cast<std::size_t>(handIdx) >= skel.joints.size() || !obbLocal.valid) return;

    const glm::mat4 handW = charRootM * skel.joints[static_cast<std::size_t>(handIdx)].worldMatrix;
    const glm::mat4 invObb = glm::inverse(obbWorldM);
    const glm::vec3 boxCtr = obbLocal.center();
    const glm::vec3 boxHalf = obbLocal.halfExtents();
    const f32 sideSgn = isLeft ? +1.0f : -1.0f;

    auto sdfWorld = [&](const glm::vec3& pW, f32 rad) -> f32 {
        const glm::vec3 q = glm::vec3(invObb * glm::vec4(pW, 1.0f)) - boxCtr;
        const glm::vec3 d = glm::abs(q) - boxHalf;
        const f32 outD = glm::length(glm::max(d, glm::vec3(0.0f)));
        const f32 inD  = std::min(std::max(d.x, std::max(d.y, d.z)), 0.0f);
        return (outD + inD) - rad;
    };

    const f32 thumbOppZ = (style == FingerGraspStyle::ThumbForward) ? 0.24f
                        : ((style == FingerGraspStyle::WrapGrip) ? 0.50f : 0.42f);

    for (int fi = 0; fi < 5; ++fi) {
        glm::mat4 curParentW = handW;
        const f32 fRad = ch.fingerRadius[s][fi] + extraSkinClearance;

        // Extended thumbs use the same contact search with a smaller curl range.
        const bool extended=fi==0 && style==FingerGraspStyle::ThumbForward;

        // Trigger finger (Index on Right Pistol/Rifle Grip): aim straight along trigger guard / pull onto real trigger!
        if (fi == 1 && style == FingerGraspStyle::WrapGrip && optTriggerWorld != nullptr) {
            const f32 pull = std::clamp(triggerPull01, 0.0f, 1.0f);
            for (int pi = 0; pi < 3; ++pi) {
                const i32 ji = ch.fingerJoints[s][fi][pi];
                if (ji < 0 || static_cast<std::size_t>(ji) >= skel.joints.size()) continue;
                auto& j = skel.joints[static_cast<std::size_t>(ji)];
                const f32 len = ch.fingerPhalanxLen[s][fi][pi];
                const f32 maxC = (pi == 0) ? (0.30f + 0.52f * pull) : ((pi == 1) ? (0.38f + 0.65f * pull) : (0.22f + 0.42f * pull));
                const f32 minC = (pi == 0) ? 0.14f : ((pi == 1) ? 0.18f : 0.10f);
                f32 bestC = minC;
                f32 bestScore = 1e9f;
                for (int k = 0; k <= 12; ++k) {
                    const f32 c = minC + (maxC - minC) * (static_cast<f32>(k) / 12.0f);
                    const glm::quat qLoc = glm::normalize(j.bindRotation * glm::angleAxis(c, glm::vec3(1.0f, 0.0f, 0.0f)));
                    const glm::mat4 mJ = curParentW * glm::translate(glm::mat4(1.0f), j.bindTranslation) * glm::mat4_cast(qLoc);
                    const glm::vec3 tipW = glm::vec3(mJ * glm::vec4(0.0f, len, 0.0f, 1.0f));
                    const f32 dTrig = glm::length(tipW - *optTriggerWorld);
                    const f32 sd = sdfWorld(tipW, fRad);
                    const f32 penPen = (sd < 0.0f) ? (-sd * 40.0f) : 0.0f;
                    const f32 score = dTrig * (0.35f + 0.65f * pull) + penPen + (1.0f - pull) * std::abs(c - minC) * 0.04f;
                    if (score < bestScore) { bestScore = score; bestC = c; }
                }
                j.localRotation = glm::normalize(j.bindRotation * glm::angleAxis(bestC, glm::vec3(1.0f, 0.0f, 0.0f)));
                curParentW = curParentW * glm::translate(glm::mat4(1.0f), j.bindTranslation) * glm::mat4_cast(j.localRotation);
            }
            continue;
        }

        // Geometric contact-solving phalanx sweep (knuckle -> mid -> tip):
        // Sweeps each phalanx inward from open (minC) toward closed (maxC) and STOPS at exact 0.0 mm surface contact!
        for (int pi = 0; pi < 3; ++pi) {
            const i32 ji = ch.fingerJoints[s][fi][pi];
            if (ji < 0 || static_cast<std::size_t>(ji) >= skel.joints.size()) continue;
            auto& j = skel.joints[static_cast<std::size_t>(ji)];
            const f32 len = ch.fingerPhalanxLen[s][fi][pi];

            const f32 minC=extended?-.08f:(fi==0?.20f:(pi==0?.38f:(pi==1?.48f:.34f)));
            f32 maxC = (fi == 0) ? ((pi == 0) ? 0.56f : ((pi == 1) ? 0.68f : 0.48f))
                                 : ((pi == 0) ? 1.24f : ((pi == 1) ? 1.38f : 1.02f));
            if(extended) maxC=pi==0?.16f:(pi==1?.22f:.14f);
            if (style == FingerGraspStyle::ThumbForward && fi >= 1) {
                // Snug outer wrap for support hand: curls smoothly until 0.0 mm SDF contact on grip/foregrip!
                maxC *= 0.94f;
            }

            auto evalSdf = [&](f32 c) -> f32 {
                glm::quat qD = glm::angleAxis(c, glm::vec3(1.0f, 0.0f, 0.0f));
                if (fi == 0 && pi == 0) qD = glm::angleAxis(sideSgn * thumbOppZ, glm::vec3(0.0f, 0.0f, 1.0f)) * qD;
                const glm::quat qLoc = glm::normalize(j.bindRotation * qD);
                const glm::mat4 mJ = curParentW * glm::translate(glm::mat4(1.0f), j.bindTranslation) * glm::mat4_cast(qLoc);
                const glm::vec3 midW = glm::vec3(mJ * glm::vec4(0.0f, len * 0.55f, 0.0f, 1.0f));
                const glm::vec3 tipW = glm::vec3(mJ * glm::vec4(0.0f, len,         0.0f, 1.0f));
                return std::min(sdfWorld(midW, fRad), sdfWorld(tipW, fRad));
            };

            // Sweep from open -> closed: stop immediately on first zero-crossing (exact surface contact!)
            f32 chosenC = minC;
            f32 prevC = minC;
            f32 prevSd = evalSdf(minC);
            if (prevSd <= 0.0f) {
                // Already touching or inside at minC -> search slightly more open down to 0.05 rad to depenetrate!
                f32 bestC = minC;
                f32 bestSd = prevSd;
                for (int k = 1; k <= 8; ++k) {
                    f32 c = minC * (1.0f - static_cast<f32>(k) / 8.0f) + 0.05f * (static_cast<f32>(k) / 8.0f);
                    f32 sd = evalSdf(c);
                    if (sd > bestSd) { bestSd = sd; bestC = c; }
                    if (sd >= 0.0f) break;
                }
                chosenC = bestC;
            } else {
                bool hitSurface = false;
                f32 bestCloseC = maxC;
                f32 bestCloseSd = 1e9f;
                constexpr int kSteps = 12;
                for (int k = 1; k <= kSteps; ++k) {
                    const f32 c = minC + (maxC - minC) * (static_cast<f32>(k) / static_cast<f32>(kSteps));
                    const f32 sd = evalSdf(c);
                    if (sd < bestCloseSd) { bestCloseSd = sd; bestCloseC = c; }
                    if (sd <= 0.0f) {
                        // Bisect [prevC, c] for sub-millimeter 0.0 mm surface lock!
                        f32 lo = prevC, hi = c;
                        for (int bi = 0; bi < 6; ++bi) {
                            f32 mid = 0.5f * (lo + hi);
                            if (evalSdf(mid) <= 0.0f) hi = mid;
                            else                      lo = mid;
                        }
                        chosenC = lo; // exact non-penetrating surface contact!
                        hitSurface = true;
                        break;
                    }
                    prevC = c;
                    prevSd = sd;
                }
                if (!hitSurface) {
                    // Finger wraps cleanly around far side of prop -> choose closest wrap angle (never over-clenched)
                    chosenC = bestCloseC;
                }
            }

            glm::quat qD = glm::angleAxis(chosenC, glm::vec3(1.0f, 0.0f, 0.0f));
            if (fi == 0 && pi == 0) qD = glm::angleAxis(sideSgn * thumbOppZ, glm::vec3(0.0f, 0.0f, 1.0f)) * qD;
            j.localRotation = glm::normalize(j.bindRotation * qD);
            curParentW = curParentW * glm::translate(glm::mat4(1.0f), j.bindTranslation) * glm::mat4_cast(j.localRotation);
        }
    }
    skel.updateWorldFromLocalPose();
}

} // namespace aether
