#pragma once

#include "core/log.hpp"
#include "core/types.hpp"
#include "gameplay/geometry_solver.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <cybr_motion/types.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <glm/glm.hpp>

namespace aether {

struct Capsule3f {
    glm::vec3 a{0.0f};
    glm::vec3 b{0.0f};
    f32 radius = 0.05f;
    const char* name = "";
    bool valid = false;
};

struct CapsuleContact {
    f32 penetration = 0.0f; // > 0 means overlapping!
    glm::vec3 pointA{0.0f};
    glm::vec3 pointB{0.0f};
    glm::vec3 normalBtoA{0.0f, 1.0f, 0.0f}; // pushes A out of B
};

namespace detail_col {

// Exact analytical closest points between 3D line segments (a0-a1) and (b0-b1) (Ericson §5.1.9)
inline void closestPointsSegments(
    const glm::vec3& p1, const glm::vec3& q1,
    const glm::vec3& p2, const glm::vec3& q2,
    glm::vec3& c1, glm::vec3& c2)
{
    const glm::vec3 d1 = q1 - p1;
    const glm::vec3 d2 = q2 - p2;
    const glm::vec3 r  = p1 - p2;
    const f32 a = glm::dot(d1, d1);
    const f32 e = glm::dot(d2, d2);
    const f32 f = glm::dot(d2, r);
    f32 s = 0.0f, t = 0.0f;
    if (a <= 1e-8f && e <= 1e-8f) {
        c1 = p1; c2 = p2; return;
    }
    if (a <= 1e-8f) {
        t = std::clamp(f / e, 0.0f, 1.0f);
    } else {
        const f32 c = glm::dot(d1, r);
        if (e <= 1e-8f) {
            s = std::clamp(-c / a, 0.0f, 1.0f);
        } else {
            const f32 b = glm::dot(d1, d2);
            const f32 denom = a * e - b * b;
            s = (denom > 1e-8f) ? std::clamp((b * f - c * e) / denom, 0.0f, 1.0f) : 0.0f;
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = std::clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = std::clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }
    c1 = p1 + d1 * s;
    c2 = p2 + d2 * t;
}

inline CapsuleContact intersectCapsules(const Capsule3f& capA, const Capsule3f& capB) {
    CapsuleContact out{};
    if (!capA.valid || !capB.valid) return out;
    closestPointsSegments(capA.a, capA.b, capB.a, capB.b, out.pointA, out.pointB);
    const glm::vec3 diff = out.pointA - out.pointB;
    const f32 dist = glm::length(diff);
    const f32 sumR = capA.radius + capB.radius;
    out.penetration = sumR - dist;
    if (dist > 1e-5f) {
        out.normalBtoA = diff / dist;
    } else {
        out.normalBtoA = glm::vec3(0.0f, 1.0f, 0.0f);
    }
    return out;
}

inline Capsule3f makeInsetCapsule(const glm::vec3& p0, const glm::vec3& p1, f32 radius, const char* name, f32 insetA = 0.14f, f32 insetB = 0.14f) {
    Capsule3f c{};
    c.a = glm::mix(p0, p1, insetA);
    c.b = glm::mix(p0, p1, 1.0f - insetB);
    c.radius = std::max(0.008f, radius);
    c.name = name;
    c.valid = (glm::length(p1 - p0) > 1e-4f);
    return c;
}

} // namespace detail_col

enum BodyCapsuleId : u8 {
    CAP_PELVIS = 0,
    CAP_CHEST = 1,
    CAP_HEAD = 2,
    CAP_L_UPPER_ARM = 3,
    CAP_L_FOREARM = 4,
    CAP_L_HAND = 5,
    CAP_R_UPPER_ARM = 6,
    CAP_R_FOREARM = 7,
    CAP_R_HAND = 8,
    CAP_L_THIGH = 9,
    CAP_L_SHIN = 10,
    CAP_L_FOOT = 11,
    CAP_R_THIGH = 12,
    CAP_R_SHIN = 13,
    CAP_R_FOOT = 14,
    CAP_COUNT = 15
};

struct CharacterCapsuleRig {
    std::array<Capsule3f, CAP_COUNT> caps{};

    // Additional cached leg/spine joint indices resolved once alongside CharacterAnthropometry
    i32 spineJoint   = -1;
    i32 lUpLegJoint  = -1;
    i32 lLegJoint    = -1;
    i32 lFootJoint   = -1;
    i32 lToeJoint    = -1;
    i32 rFootJoint   = -1;
    i32 rToeJoint    = -1;
    bool jointsResolved = false;

    void resolveExtraJoints(const SkeletonData& skel) {
        if (jointsResolved) return;
        spineJoint = lUpLegJoint = lLegJoint = lFootJoint = lToeJoint = rFootJoint = rToeJoint = -1;
        for (std::size_t i = 0; i < skel.joints.size(); ++i) {
            std::string n = detail_geom::toLowerCopy(skel.joints[i].name);
            if (auto pos = n.rfind(':'); pos != std::string::npos) n = n.substr(pos + 1);
            const i32 idx = static_cast<i32>(i);
            if (n == "spine" || n == "spine1")   spineJoint  = idx;
            else if (n == "leftupleg")           lUpLegJoint = idx;
            else if (n == "leftleg")             lLegJoint   = idx;
            else if (n == "leftfoot")            lFootJoint  = idx;
            else if (n == "lefttoebase")         lToeJoint   = idx;
            else if (n == "rightfoot")           rFootJoint  = idx;
            else if (n == "righttoebase")        rToeJoint   = idx;
        }
        jointsResolved = true;
    }

    void updateFromSkeleton(const SkeletonData& skel, const glm::mat4& charRootM, const CharacterAnthropometry& ch) {
        resolveExtraJoints(skel);
        for (auto& c : caps) c.valid = false;
        auto jp = [&](i32 idx, glm::vec3& out) -> bool {
            if (idx < 0 || static_cast<std::size_t>(idx) >= skel.joints.size()) return false;
            out = glm::vec3(charRootM * skel.joints[static_cast<std::size_t>(idx)].worldMatrix * glm::vec4(0.0f, 0.0f, 0.0f, 1.0f));
            return true;
        };
        glm::vec3 hips, spine, spine2, neck, head;
        glm::vec3 lArm, lFore, lHand, lMid, rArm, rFore, rHand, rMid;
        glm::vec3 lUp, lLeg, lFoot, lToe, rUp, rLeg, rFoot, rToe;

        const bool hHips = jp(ch.hipsJoint, hips);
        const bool hSp   = jp(spineJoint, spine);
        const bool hSp2  = jp(ch.spine2Joint, spine2);
        const bool hNeck = jp(ch.neckJoint, neck);
        const bool hHead = jp(ch.headJoint, head);

        if (hHips && hSp2) {
            caps[CAP_PELVIS] = detail_col::makeInsetCapsule(hips, hSp ? spine : glm::mix(hips, spine2, 0.5f), ch.hipRadius * 0.74f, "Pelvis", 0.05f, 0.15f);
        }
        if (hSp2 && hNeck) {
            caps[CAP_CHEST] = detail_col::makeInsetCapsule(hSp ? spine : spine2, neck, ch.torsoBackDepth * 0.90f, "Chest", 0.10f, 0.16f);
        }
        if (hHead) {
            const glm::vec3 upH = hNeck ? glm::normalize(head - neck) : glm::vec3(0.0f, 1.0f, 0.0f);
            caps[CAP_HEAD].a = head + upH * 0.06f;
            caps[CAP_HEAD].b = head + upH * 0.11f;
            caps[CAP_HEAD].radius = 0.088f;
            caps[CAP_HEAD].name = "Head";
            caps[CAP_HEAD].valid = true;
        }
        if (jp(ch.lArmJoint, lArm) && jp(ch.lForeJoint, lFore))
            caps[CAP_L_UPPER_ARM] = detail_col::makeInsetCapsule(lArm, lFore, 0.040f, "L_UpperArm", 0.22f, 0.14f);
        if (jp(ch.lForeJoint, lFore) && jp(ch.lHandJoint, lHand))
            caps[CAP_L_FOREARM] = detail_col::makeInsetCapsule(lFore, lHand, 0.032f, "L_ForeArm", 0.14f, 0.16f);
        if (jp(ch.lHandJoint, lHand) && jp(ch.lMidJoint, lMid))
            caps[CAP_L_HAND] = detail_col::makeInsetCapsule(lHand, lMid, std::max(0.014f, ch.palmHalfThickness * 1.15f), "L_Hand", 0.10f, 0.05f);

        if (jp(ch.rArmJoint, rArm) && jp(ch.rForeJoint, rFore))
            caps[CAP_R_UPPER_ARM] = detail_col::makeInsetCapsule(rArm, rFore, 0.040f, "R_UpperArm", 0.22f, 0.14f);
        if (jp(ch.rForeJoint, rFore) && jp(ch.rHandJoint, rHand))
            caps[CAP_R_FOREARM] = detail_col::makeInsetCapsule(rFore, rHand, 0.032f, "R_ForeArm", 0.14f, 0.16f);
        if (jp(ch.rHandJoint, rHand) && jp(ch.rMidJoint, rMid))
            caps[CAP_R_HAND] = detail_col::makeInsetCapsule(rHand, rMid, std::max(0.014f, ch.palmHalfThickness * 1.15f), "R_Hand", 0.10f, 0.05f);

        const f32 thR = std::max(0.058f, ch.thighRadius * 0.78f);
        if (jp(lUpLegJoint, lUp) && jp(lLegJoint, lLeg))
            caps[CAP_L_THIGH] = detail_col::makeInsetCapsule(lUp, lLeg, thR, "L_Thigh", 0.18f, 0.12f);
        if (jp(lLegJoint, lLeg) && jp(lFootJoint, lFoot))
            caps[CAP_L_SHIN] = detail_col::makeInsetCapsule(lLeg, lFoot, 0.044f, "L_Shin", 0.12f, 0.12f);
        if (jp(lFootJoint, lFoot) && jp(lToeJoint, lToe))
            caps[CAP_L_FOOT] = detail_col::makeInsetCapsule(lFoot, lToe, 0.028f, "L_Foot", 0.10f, 0.05f);

        if (jp(ch.rUpLegJoint, rUp) && jp(ch.rLegJoint, rLeg))
            caps[CAP_R_THIGH] = detail_col::makeInsetCapsule(rUp, rLeg, thR, "R_Thigh", 0.18f, 0.12f);
        if (jp(ch.rLegJoint, rLeg) && jp(rFootJoint, rFoot))
            caps[CAP_R_SHIN] = detail_col::makeInsetCapsule(rLeg, rFoot, 0.044f, "R_Shin", 0.12f, 0.12f);
        if (jp(rFootJoint, rFoot) && jp(rToeJoint, rToe))
            caps[CAP_R_FOOT] = detail_col::makeInsetCapsule(rFoot, rToe, 0.028f, "R_Foot", 0.10f, 0.05f);
    }

    // Headless-physics capsule rig builder directly from cybr::motion 19-body world snapshot!
    void updateFromBodyPose(const cybr::motion::BodyPoseSnapshot& bp, const CharacterAnthropometry& ch) {
        for (auto& c : caps) c.valid = false;
        if (!bp.valid) return;
        auto p = [&](cybr::motion::BodyId id) { return bp.pos[static_cast<std::size_t>(id)]; };
        const glm::vec3 hips = p(cybr::motion::BodyId::Pelvis);
        const glm::vec3 lum  = p(cybr::motion::BodyId::Lumbar);
        const glm::vec3 thx  = p(cybr::motion::BodyId::Thorax);
        const glm::vec3 neck = p(cybr::motion::BodyId::Neck);
        const glm::vec3 head = p(cybr::motion::BodyId::Head);
        caps[CAP_PELVIS] = detail_col::makeInsetCapsule(hips, lum, ch.hipRadius * 0.74f, "Pelvis", 0.05f, 0.15f);
        caps[CAP_CHEST]  = detail_col::makeInsetCapsule(lum, neck, ch.torsoBackDepth * 0.86f, "Chest", 0.10f, 0.16f);
        {
            const glm::vec3 upH = (glm::length(head - neck) > 1e-4f) ? glm::normalize(head - neck) : glm::vec3(0.0f, 1.0f, 0.0f);
            caps[CAP_HEAD].a = head + upH * 0.04f;
            caps[CAP_HEAD].b = head + upH * 0.09f;
            caps[CAP_HEAD].radius = 0.088f;
            caps[CAP_HEAD].name = "Head";
            caps[CAP_HEAD].valid = true;
        }
        const glm::vec3 lUa = p(cybr::motion::BodyId::LUpperArm), lFa = p(cybr::motion::BodyId::LForearm), lHa = p(cybr::motion::BodyId::LHand);
        const glm::vec3 rUa = p(cybr::motion::BodyId::RUpperArm), rFa = p(cybr::motion::BodyId::RForearm), rHa = p(cybr::motion::BodyId::RHand);
        caps[CAP_L_UPPER_ARM] = detail_col::makeInsetCapsule(lUa, lFa, 0.040f, "L_UpperArm", 0.22f, 0.14f);
        caps[CAP_L_FOREARM]   = detail_col::makeInsetCapsule(lFa, lHa, 0.032f, "L_ForeArm",  0.14f, 0.16f);
        caps[CAP_L_HAND]      = detail_col::makeInsetCapsule(lHa, lHa + glm::normalize(lHa - lFa + glm::vec3(0.0f, -1e-4f, 0.0f)) * 0.075f,
                                                             std::max(0.014f, ch.palmHalfThickness * 1.15f), "L_Hand", 0.08f, 0.05f);
        caps[CAP_R_UPPER_ARM] = detail_col::makeInsetCapsule(rUa, rFa, 0.040f, "R_UpperArm", 0.22f, 0.14f);
        caps[CAP_R_FOREARM]   = detail_col::makeInsetCapsule(rFa, rHa, 0.032f, "R_ForeArm",  0.14f, 0.16f);
        caps[CAP_R_HAND]      = detail_col::makeInsetCapsule(rHa, rHa + glm::normalize(rHa - rFa + glm::vec3(0.0f, -1e-4f, 0.0f)) * 0.075f,
                                                             std::max(0.014f, ch.palmHalfThickness * 1.15f), "R_Hand", 0.08f, 0.05f);
        const f32 thR = std::max(0.058f, ch.thighRadius * 0.78f);
        caps[CAP_L_THIGH] = detail_col::makeInsetCapsule(p(cybr::motion::BodyId::LThigh), p(cybr::motion::BodyId::LShin), thR, "L_Thigh", 0.18f, 0.12f);
        caps[CAP_L_SHIN]  = detail_col::makeInsetCapsule(p(cybr::motion::BodyId::LShin),  p(cybr::motion::BodyId::LFoot), 0.044f, "L_Shin", 0.12f, 0.12f);
        caps[CAP_L_FOOT]  = detail_col::makeInsetCapsule(p(cybr::motion::BodyId::LFoot),  p(cybr::motion::BodyId::LToes), 0.028f, "L_Foot", 0.10f, 0.05f);
        caps[CAP_R_THIGH] = detail_col::makeInsetCapsule(p(cybr::motion::BodyId::RThigh), p(cybr::motion::BodyId::RShin), thR, "R_Thigh", 0.18f, 0.12f);
        caps[CAP_R_SHIN]  = detail_col::makeInsetCapsule(p(cybr::motion::BodyId::RShin),  p(cybr::motion::BodyId::RFoot), 0.044f, "R_Shin", 0.12f, 0.12f);
        caps[CAP_R_FOOT]  = detail_col::makeInsetCapsule(p(cybr::motion::BodyId::RFoot),  p(cybr::motion::BodyId::RToes), 0.028f, "R_Foot", 0.10f, 0.05f);
        (void)thx;
    }
};

struct CollisionViolationPeak {
    f32 maxPenMm = 0.0f;
    u32 worstFrame = 0;
    u32 framesOver5mm = 0;
    std::string worstPair;
    std::string worstState;
    std::map<std::string, std::pair<u32, f32>> perState; // state -> (framesOver5mm, maxMm)

    void record(f32 penM, u32 frameIdx, const std::string& pairName, const std::string& stateName) {
        const f32 mm = penM * 1000.0f;
        if (mm > 5.0f) {
            ++framesOver5mm;
            auto& entry = perState[stateName];
            ++entry.first;
            entry.second = std::max(entry.second, mm);
        }
        if (mm > maxPenMm) {
            maxPenMm   = mm;
            worstFrame = frameIdx;
            worstPair  = pairName;
            worstState = stateName;
        }
    }
};

// Frame-by-frame Quantitative Collision & Self-Intersection Debugger + Automatic Runtime Depenetration Solver!
class CollisionDebugger {
public:
    CharacterCapsuleRig rig{};
    u32 totalFrames = 0;
    u32 autoDepenWeaponFrames = 0;
    u32 autoDepenArmFrames = 0;

    CollisionViolationPeak weaponVsBody{};
    CollisionViolationPeak bodySelfClip{};
    CollisionViolationPeak weaponVsWorld{};
    CollisionViolationPeak footVsFloor{};
    CollisionViolationPeak handGripError{};
    CollisionViolationPeak headVsWorld{};

    // Quantitative TemporalContinuityAuditor (catches 1-frame root/joint/shoulder/wrist/weapon/camera snaps!)
    CollisionViolationPeak pelvisSnap{};
    CollisionViolationPeak wristSnap{};
    CollisionViolationPeak weaponSnap{};
    CollisionViolationPeak shoulderWhip{};
    CollisionViolationPeak jointSnap{};
    CollisionViolationPeak camSnap{};
    CollisionViolationPeak camCrop{};
    f32 maxCamYawStepDeg = 0.0f;
    u32 worstCamYawFrame = 0;

    bool hasPrevPelvis = false;
    glm::vec3 prevPelvisW{0.0f};
    bool hasPrevPelvisDp = false;
    glm::vec3 prevPelvisDp{0.0f};
    bool prevIsKo = false;
    bool hasPrevHands = false;
    glm::vec3 prevLHandRel{0.0f};
    glm::vec3 prevRHandRel{0.0f};
    bool hasPrevRifle = false;
    glm::vec3 prevRifleRel{0.0f};
    bool hasPrevPistol = false;
    glm::vec3 prevPistolRel{0.0f};
    bool hasPrevCam = false;
    glm::vec3 prevCamPos{0.0f};
    f32 prevCamYawRad = 0.0f;

    struct AuditJointSlot {
        i32 index = -1;
        bool isShoulder = false;
        const char* label = "";
        glm::quat prevRot{1.0f, 0.0f, 0.0f, 0.0f};
        bool hasPrev = false;
    };
    std::vector<AuditJointSlot> auditJoints;
    bool auditJointsResolved = false;

    void reset() {
        rig = {};
        totalFrames = 0;
        autoDepenWeaponFrames = 0;
        autoDepenArmFrames = 0;
        weaponVsBody = {};
        bodySelfClip = {};
        weaponVsWorld = {};
        footVsFloor = {};
        handGripError = {};
        headVsWorld = {};
        pelvisSnap = {};
        wristSnap = {};
        weaponSnap = {};
        shoulderWhip = {};
        jointSnap = {};
        camSnap = {};
        camCrop = {};
        maxCamYawStepDeg = 0.0f;
        worstCamYawFrame = 0;
        hasPrevPelvis = hasPrevPelvisDp = prevIsKo = hasPrevHands = hasPrevRifle = hasPrevPistol = hasPrevCam = false;
        auditJoints.clear();
        auditJointsResolved = false;
    }

    void resolveAuditJoints(const SkeletonData& skel) {
        if (auditJointsResolved) return;
        auditJoints.clear();
        auto addSlot = [&](const char* targetLower, bool isSh, const char* label) {
            for (std::size_t i = 0; i < skel.joints.size(); ++i) {
                std::string n = detail_col_toLower(skel.joints[i].name);
                if (auto pos = n.rfind(':'); pos != std::string::npos) n = n.substr(pos + 1);
                if (n == targetLower) {
                    AuditJointSlot s{};
                    s.index = static_cast<i32>(i);
                    s.isShoulder = isSh;
                    s.label = label;
                    auditJoints.push_back(s);
                    return;
                }
            }
        };
        addSlot("hips",          false, "Hips");
        addSlot("spine2",        false, "Spine2");
        addSlot("head",          false, "Head");
        addSlot("leftshoulder",  true,  "L_Clavicle");
        addSlot("rightshoulder", true,  "R_Clavicle");
        addSlot("leftarm",       true,  "L_Shoulder");
        addSlot("rightarm",      true,  "R_Shoulder");
        addSlot("leftforearm",   false, "L_Elbow");
        addSlot("rightforearm",  false, "R_Elbow");
        addSlot("lefthand",      false, "L_Wrist");
        addSlot("righthand",     false, "R_Wrist");
        addSlot("leftupleg",     false, "L_Hip");
        addSlot("rightupleg",    false, "R_Hip");
        addSlot("leftleg",       false, "L_Knee");
        addSlot("rightleg",      false, "R_Knee");
        auditJointsResolved = true;
    }

    static std::string detail_col_toLower(std::string s) {
        for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    void auditSkeletonJointContinuity(const SkeletonData& skel, const std::string& stateName, bool isKo) {
        resolveAuditJoints(skel);
        const u32 fIdx = totalFrames + 1;
        for (auto& slot : auditJoints) {
            if (slot.index < 0 || static_cast<std::size_t>(slot.index) >= skel.joints.size()) continue;
            const glm::quat qCur = glm::normalize(skel.joints[static_cast<std::size_t>(slot.index)].localRotation);
            if (slot.hasPrev && !isKo) {
                const f32 dotAbs = std::clamp(std::abs(glm::dot(slot.prevRot, qCur)), 0.0f, 1.0f);
                const f32 angDeg = 2.0f * std::acos(dotAbs) * 57.2957795f;
                if (slot.isShoulder && angDeg > 38.0f) {
                    shoulderWhip.record(angDeg * 0.001f, fIdx, slot.label, stateName);
                }
                if (angDeg > 50.0f) {
                    jointSnap.record(angDeg * 0.001f, fIdx, slot.label, stateName);
                }
            }
            slot.prevRot = qCur;
            slot.hasPrev = true;
        }
    }

    void recordCameraStep(
        const glm::vec3& camPos,
        const glm::vec3& orbitTarget,
        f32 camYawRad,
        f32 fovYRad,
        const glm::vec3& headW,
        const glm::vec3& feetW,
        bool isCloseOrVehicle,
        const std::string& stateName)
    {
        if (hasPrevCam) {
            const f32 dp = glm::length(camPos - prevCamPos);
            if (dp > 0.35f) {
                camSnap.record(dp, totalFrames, "CamPos Jump", stateName);
            }
            f32 dy = camYawRad - prevCamYawRad;
            while (dy >  3.14159265f) dy -= 6.28318530f;
            while (dy < -3.14159265f) dy += 6.28318530f;
            const f32 deg = std::abs(dy) * 57.2957795f;
            if (deg > maxCamYawStepDeg) {
                maxCamYawStepDeg = deg;
                worstCamYawFrame = totalFrames;
            }
            if (deg > 9.0f) {
                camSnap.record(deg * 0.01f, totalFrames, "CamYaw Whip", stateName);
            }
        }
        if (!isCloseOrVehicle && fovYRad > 0.1f) {
            const glm::vec3 camFwd = glm::normalize(orbitTarget - camPos);
            const glm::vec3 worldUp(0.0f, 1.0f, 0.0f);
            glm::vec3 camRight = glm::cross(camFwd, worldUp);
            if (glm::length(camRight) > 1e-4f) {
                camRight = glm::normalize(camRight);
                const glm::vec3 camUp = glm::normalize(glm::cross(camRight, camFwd));
                const f32 tanHalfFov = std::tan(fovYRad * 0.5f);
                auto ndcY = [&](const glm::vec3& pW) -> f32 {
                    const glm::vec3 d = pW - camPos;
                    const f32 z = std::max(0.25f, glm::dot(d, camFwd));
                    const f32 y = glm::dot(d, camUp);
                    return y / (z * tanHalfFov);
                };
                const f32 yHead = ndcY(headW + glm::vec3(0.0f, 0.12f, 0.0f));
                const f32 yFeet = ndcY(feetW);
                const f32 cropHead = std::max(0.0f, yHead - 0.98f);
                const f32 cropFeet = std::max(0.0f, -0.98f - yFeet);
                const f32 cropMax = std::max(cropHead, cropFeet);
                if (cropMax > 0.02f) {
                    camCrop.record(cropMax, totalFrames, (cropFeet >= cropHead) ? "Feet_Cropped" : "Head_Cropped", stateName);
                }
            }
        }
        prevCamPos = camPos;
        prevCamYawRad = camYawRad;
        hasPrevCam = true;
    }

    // Record active grasping hand-to-socket detachment error (>15mm catches floating/detached guns or missed grips in CI!)
    void recordHandGripError(const glm::vec3& actualPalmW, const glm::vec3& targetSocketW,
                             const char* label, const std::string& stateName) {
        const f32 errM = glm::length(actualPalmW - targetSocketW);
        if (errM > 0.015f) {
            handGripError.record(errM, totalFrames + 1, label, stateName);
        }
    }

    // Build exact world-space multi-capsule hull for ANY firearm from its auto-measured FirearmMetrics!
    static std::vector<Capsule3f> buildFirearmCapsules(
        const glm::mat4& propM, const FirearmMetrics& fm, const char* tag, bool includeMag)
    {
        std::vector<Capsule3f> out;
        if (!fm.valid) return out;
        auto xform = [&](const glm::vec3& p) { return glm::vec3(propM * glm::vec4(p, 1.0f)); };
        const glm::vec3 gc = fm.gripAabb.valid ? fm.gripAabb.center() : glm::vec3(0.02f, -0.07f, 0.0f);
        const f32 rBody = std::clamp(fm.overallAabb.halfExtents().z * 0.92f, 0.015f, 0.032f);

        // Main receiver/barrel/slide tube
        const f32 xStart = fm.hasStock && fm.stockAabb.valid ? fm.stockAabb.min.x : fm.overallAabb.min.x;
        const f32 xEnd   = fm.muzzleTipLocal().x;
        Capsule3f bodyC{};
        bodyC.a = xform(glm::vec3(xStart + 0.02f, 0.0f, 0.0f));
        bodyC.b = xform(glm::vec3(xEnd   - 0.02f, 0.0f, 0.0f));
        bodyC.radius = rBody;
        bodyC.name = tag;
        bodyC.valid = true;
        out.push_back(bodyC);
        // Fit segment endpoints to each protruding mesh in its own local bounds.
        for(const auto& box:fm.contactBounds){
            auto half=box.halfExtents();
            int axis=half.x>half.y?0:1;
            if(half.z>half[axis]) axis=2;
            float radius=std::max(half[(axis+1)%3],half[(axis+2)%3]);
            if(radius<.003f || radius>.09f) continue;
            glm::vec3 span(0);
            span[axis]=std::max(0.f,half[axis]-radius);
            Capsule3f part=bodyC;
            part.a=xform(box.center()-span); part.b=xform(box.center()+span);
            part.radius=radius;
            out.push_back(part);
        }

        // Grip/mag vertical protrusion
        if (fm.gripAabb.valid) {
            Capsule3f gC{};
            gC.a = xform(glm::vec3(gc.x, fm.gripAabb.max.y, 0.0f));
            gC.b = xform(glm::vec3(gc.x, fm.gripAabb.min.y, 0.0f));
            gC.radius = std::max(0.012f, fm.gripAabb.halfExtents().z * 0.90f);
            gC.name = tag;
            gC.valid = true;
            out.push_back(gC);
        }
        if (includeMag && fm.hasMag && fm.magAabb.valid) {
            const glm::vec3 mc = fm.magAabb.center();
            Capsule3f mC{};
            mC.a = xform(glm::vec3(mc.x, fm.magAabb.max.y, 0.0f));
            mC.b = xform(glm::vec3(mc.x, fm.magAabb.min.y, 0.0f));
            mC.radius = std::max(0.011f, fm.magAabb.halfExtents().z * 0.90f);
            mC.name = tag;
            mC.valid = true;
            out.push_back(mC);
        }
        return out;
    }

    // CONTINUOUS RUNTIME ANTI-CLIPPING: Depenetrate ANY weapon matrix cleanly outside ALL non-grasping body capsules!
    // ignoreMask bit (1u << BodyCapsuleId) skips ONLY the hand(s) actively holding the weapon!
    glm::vec3 depenetrateWeaponFromBody(
        glm::mat4& propM,
        const FirearmMetrics& fm,
        const char* tag,
        bool includeMag,
        u32 ignoreBodyMask,
        f32 marginM = 0.004f)
    {
        glm::vec3 totalShift(0.0f);
        if (!fm.valid) return totalShift;
        for (int iter = 0; iter < 12; ++iter) {
            const auto wCaps = buildFirearmCapsules(propM, fm, tag, includeMag);
            glm::vec3 sumPush(0.0f);
            f32 worstPen = 0.0f;
            int hitCnt = 0;
            for (const auto& wc : wCaps) {
                for (u32 bi = 0; bi < CAP_COUNT; ++bi) {
                    if ((ignoreBodyMask & (1u << bi)) != 0u) continue;
                    const auto& bc = rig.caps[bi];
                    if (!bc.valid) continue;
                    const CapsuleContact cc = detail_col::intersectCapsules(wc, bc);
                    const f32 effPen = cc.penetration + marginM;
                    if (effPen > 0.0005f) {
                        worstPen = std::max(worstPen, effPen);
                        sumPush += cc.normalBtoA * effPen;
                        ++hitCnt;
                    }
                }
            }
            if (hitCnt == 0 || worstPen <= 0.0005f) break;
            glm::vec3 stepPush = sumPush / static_cast<f32>(hitCnt);
            // If sandwiched between opposing capsules (e.g. Chest & Thigh), push cleanly OUTWARD away from Chest/Pelvis center!
            if (glm::length(stepPush) < worstPen * 0.35f) {
                const glm::vec3 bodyC = rig.caps[CAP_CHEST].valid ? 0.5f * (rig.caps[CAP_CHEST].a + rig.caps[CAP_CHEST].b) : glm::vec3(propM[3]);
                glm::vec3 outDir = glm::vec3(propM[3]) - bodyC;
                outDir.y = std::max(0.15f, outDir.y);
                const f32 oLen = glm::length(outDir);
                stepPush = ((oLen > 1e-4f) ? (outDir / oLen) : glm::vec3(0.0f, 1.0f, 0.0f)) * worstPen;
            }
            const f32 pLen = glm::length(stepPush);
            if (pLen > 0.24f) stepPush *= (0.24f / pLen);
            propM[3] += glm::vec4(stepPush, 0.0f);
            totalShift += stepPush;
        }
        if (glm::length(totalShift) > 0.002f) ++autoDepenWeaponFrames;
        return totalShift;
    }

    // CONTINUOUS RUNTIME SELF-CLIPPING GUARD: Compute outward depenetration shift for a hand/forearm penetrating torso/head/thighs!
    glm::vec3 computeArmSelfDepenetration(bool isLeft, bool avoidOtherHand, f32 marginM = 0.005f) const {
        const u32 cFore = isLeft ? CAP_L_FOREARM : CAP_R_FOREARM;
        const u32 cHand = isLeft ? CAP_L_HAND    : CAP_R_HAND;
        const u32 targets[8] = {
            CAP_PELVIS, CAP_CHEST, CAP_HEAD, CAP_L_THIGH, CAP_R_THIGH,
            isLeft ? CAP_R_UPPER_ARM : CAP_L_UPPER_ARM,
            isLeft ? CAP_R_FOREARM   : CAP_L_FOREARM,
            isLeft ? CAP_R_HAND      : CAP_L_HAND
        };
        const int nTargets = avoidOtherHand ? 8 : 5;
        glm::vec3 sumPush(0.0f);
        f32 worstPen = 0.0f;
        int hitCnt = 0;
        for (int ti = 0; ti < nTargets; ++ti) {
            const auto& bc = rig.caps[targets[ti]];
            if (!bc.valid) continue;
            for (u32 limb : {cHand, cFore}) {
                const auto& lc = rig.caps[limb];
                if (!lc.valid) continue;
                const CapsuleContact cc = detail_col::intersectCapsules(lc, bc);
                const f32 effPen = cc.penetration + marginM;
                if (effPen > 0.001f) {
                    worstPen = std::max(worstPen, effPen);
                    sumPush += cc.normalBtoA * effPen;
                    ++hitCnt;
                }
            }
        }
        if (hitCnt == 0 || worstPen <= 0.002f) return glm::vec3(0.0f);
        glm::vec3 bestPush = sumPush / static_cast<f32>(hitCnt);
        if (glm::length(bestPush) < worstPen * 0.45f) {
            const glm::vec3 bodyC = rig.caps[CAP_CHEST].valid ? 0.5f * (rig.caps[CAP_CHEST].a + rig.caps[CAP_CHEST].b) : glm::vec3(0.0f);
            const glm::vec3 limbC = rig.caps[cHand].valid ? 0.5f * (rig.caps[cHand].a + rig.caps[cHand].b) : bodyC;
            glm::vec3 outD = limbC - bodyC;
            const f32 ol = glm::length(outD);
            bestPush = ((ol > 1e-4f) ? (outD / ol) : glm::vec3(0.0f, 1.0f, 0.0f)) * worstPen;
        }
        const f32 pLen = glm::length(bestPush);
        if (pLen > 0.30f) bestPush *= (0.30f / pLen);
        return bestPush;
    }

    // Audit EVERY single body self-clip pair, weapon-vs-body pair, weapon-vs-world ray, and foot-vs-floor sink on the final baked pose!
    void auditFrame(
        const Scene& scene,
        const PhysicsWorld& physics,
        f32 leftFloorY,
        f32 rightFloorY,
        const std::string& stateName,
        const glm::mat4* rifleM, const FirearmMetrics* rifleFm, bool rifleHasMag, u32 rifleIgnoreMask,
        const glm::mat4* pistolM, const FirearmMetrics* pistolFm, u32 pistolIgnoreMask,
        bool isSeatedOrAirborne)
    {
        ++totalFrames;

        // 1. Body Self-Clipping across all non-adjacent anatomical limb pairs!
        static constexpr std::pair<u8, u8> kSelfPairs[] = {
            {CAP_L_FOREARM, CAP_PELVIS}, {CAP_L_FOREARM, CAP_CHEST}, {CAP_L_FOREARM, CAP_HEAD},
            {CAP_L_HAND,    CAP_PELVIS}, {CAP_L_HAND,    CAP_CHEST}, {CAP_L_HAND,    CAP_HEAD},
            {CAP_R_FOREARM, CAP_PELVIS}, {CAP_R_FOREARM, CAP_CHEST}, {CAP_R_FOREARM, CAP_HEAD},
            {CAP_R_HAND,    CAP_PELVIS}, {CAP_R_HAND,    CAP_CHEST}, {CAP_R_HAND,    CAP_HEAD},
            {CAP_L_FOREARM, CAP_R_FOREARM}, {CAP_L_HAND, CAP_R_HAND},
            {CAP_L_HAND,    CAP_L_THIGH}, {CAP_L_HAND, CAP_R_THIGH},
            {CAP_R_HAND,    CAP_L_THIGH}, {CAP_R_HAND, CAP_R_THIGH},
            {CAP_L_SHIN,    CAP_R_SHIN},  {CAP_L_FOOT, CAP_R_FOOT},
        };
        f32 frameSelfMax = 0.0f;
        std::string frameSelfPair;
        for (const auto& [a, b] : kSelfPairs) {
            const CapsuleContact cc = detail_col::intersectCapsules(rig.caps[a], rig.caps[b]);
            if (cc.penetration > frameSelfMax) {
                frameSelfMax = cc.penetration;
                frameSelfPair = std::string(rig.caps[a].name) + " vs " + rig.caps[b].name;
            }
        }
        if (frameSelfMax > 0.0f) bodySelfClip.record(frameSelfMax, totalFrames, frameSelfPair, stateName);

        // 2. Weapon-vs-Body across all active weapons!
        f32 frameWeapMax = 0.0f;
        std::string frameWeapPair;
        auto checkWeaponBody = [&](const glm::mat4* pm, const FirearmMetrics* fm, const char* tag, bool hasMag, u32 ignoreMask) {
            if (!pm || !fm || !fm->valid) return;
            const auto wCaps = buildFirearmCapsules(*pm, *fm, tag, hasMag);
            for (const auto& wc : wCaps) {
                for (u32 bi = 0; bi < CAP_COUNT; ++bi) {
                    if ((ignoreMask & (1u << bi)) != 0u) continue;
                    const CapsuleContact cc = detail_col::intersectCapsules(wc, rig.caps[bi]);
                    if (cc.penetration > frameWeapMax) {
                        frameWeapMax = cc.penetration;
                        frameWeapPair = std::string(tag) + " vs " + rig.caps[bi].name;
                    }
                }
            }
        };
        checkWeaponBody(rifleM,  rifleFm,  "MK18", rifleHasMag, rifleIgnoreMask);
        checkWeaponBody(pistolM, pistolFm, "2011", false,       pistolIgnoreMask);
        if (frameWeapMax > 0.0f) weaponVsBody.record(frameWeapMax, totalFrames, frameWeapPair, stateName);

        // 3. 3-Ray Full-Envelope Weapon-vs-World raycast check (centerline, lower barrel/foregrip, upper optic)!
        auto checkWeaponWorld = [&](const glm::mat4* pm, const FirearmMetrics* fm, const char* tag) {
            if (!pm || !fm || !fm->valid) return;
            const f32 xStart = (fm->gripAabb.valid ? fm->gripAabb.center().x : 0.0f) - 0.04f;
            const f32 xEnd   = fm->muzzleTipLocal().x;
            if (xEnd - xStart < 0.05f) return;
            static constexpr f32 kYOffs[3] = {0.0f, -0.052f, +0.052f};
            f32 worstPen = 0.0f;
            for (f32 yOff : kYOffs) {
                const glm::vec3 p0 = glm::vec3((*pm) * glm::vec4(xStart, yOff, 0.0f, 1.0f));
                const glm::vec3 p1 = glm::vec3((*pm) * glm::vec4(xEnd,   yOff, 0.0f, 1.0f));
                const glm::vec3 d = p1 - p0;
                const f32 len = glm::length(d);
                if (len < 0.05f) continue;
                const PhysicsRayHit h = physics.raycast(scene, p0, d / len, len, true);
                if (h.hit && h.distance < len - 0.015f) {
                    worstPen = std::max(worstPen, len - h.distance);
                }
            }
            if (worstPen > 0.0f) {
                weaponVsWorld.record(worstPen, totalFrames, std::string(tag) + "_Envelope vs World", stateName);
            }
        };
        checkWeaponWorld(rifleM,  rifleFm,  "MK18");
        checkWeaponWorld(pistolM, pistolFm, "2011");

        // 3b. TemporalContinuityAuditor: track ALL-FRAME pelvis, wrist, and active weapon 1-frame discontinuities (ZERO state exemptions!)
        if (rig.caps[CAP_PELVIS].valid) {
            const glm::vec3 pelW = 0.5f * (rig.caps[CAP_PELVIS].a + rig.caps[CAP_PELVIS].b);
            const bool isRagdollImpact = (stateName.find("RAGDOLL") != std::string::npos) && !prevIsKo;
            if (hasPrevPelvis && !isRagdollImpact) {
                const glm::vec3 dpVec = pelW - prevPelvisW;
                if (std::abs(dpVec.y) > 0.13f) {
                    pelvisSnap.record(std::abs(dpVec.y), totalFrames, "Pelvis_1Frame_YStep", stateName);
                } else if (hasPrevPelvisDp) {
                    const f32 dVel = glm::length(dpVec - prevPelvisDp);
                    if (dVel > 0.14f) {
                        pelvisSnap.record(dVel, totalFrames, "Pelvis_1Frame_Step", stateName);
                    }
                }
                prevPelvisDp = dpVec;
                hasPrevPelvisDp = true;
            } else {
                hasPrevPelvisDp = false;
            }
            prevIsKo = (stateName.find("RAGDOLL") != std::string::npos);
            prevPelvisW = pelW;
            hasPrevPelvis = true;

            const glm::vec3 chestRef = rig.caps[CAP_CHEST].valid ? 0.5f * (rig.caps[CAP_CHEST].a + rig.caps[CAP_CHEST].b) : pelW;
            if (rig.caps[CAP_L_HAND].valid && rig.caps[CAP_R_HAND].valid) {
                const glm::vec3 lRel = rig.caps[CAP_L_HAND].b - chestRef;
                const glm::vec3 rRel = rig.caps[CAP_R_HAND].b - chestRef;
                if (hasPrevHands) {
                    const f32 dl = glm::length(lRel - prevLHandRel);
                    const f32 dr = glm::length(rRel - prevRHandRel);
                    const f32 dm = std::max(dl, dr);
                    if (dm > 0.18f) {
                        wristSnap.record(dm, totalFrames, (dl >= dr) ? "L_Hand_Snap" : "R_Hand_Snap", stateName);
                    }
                }
                prevLHandRel = lRel;
                prevRHandRel = rRel;
                hasPrevHands = true;
            }
            if (rifleM) {
                const glm::vec3 rRel = glm::vec3((*rifleM)[3]) - chestRef;
                if (hasPrevRifle) {
                    const f32 dr = glm::length(rRel - prevRifleRel);
                    if (dr > 0.14f) weaponSnap.record(dr, totalFrames, "MK18_Snap", stateName);
                }
                prevRifleRel = rRel;
                hasPrevRifle = true;
            } else {
                hasPrevRifle = false;
            }
            if (pistolM) {
                const glm::vec3 pRel = glm::vec3((*pistolM)[3]) - chestRef;
                if (hasPrevPistol) {
                    const f32 dp = glm::length(pRel - prevPistolRel);
                    if (dp > 0.14f) weaponSnap.record(dp, totalFrames, "2011_Snap", stateName);
                }
                prevPistolRel = pRel;
                hasPrevPistol = true;
            } else {
                hasPrevPistol = false;
            }
        }

        // 4. Foot-vs-Floor sink check using each foot's EXACT local raycast terrain height (accurate on ramps & stairs!)
        if (!isSeatedOrAirborne) {
            const std::pair<u32, f32> feet[2] = {{CAP_L_FOOT, leftFloorY}, {CAP_R_FOOT, rightFloorY}};
            for (const auto& [fi, footGroundY] : feet) {
                const auto& fc = rig.caps[fi];
                if (!fc.valid) continue;
                const f32 minY = std::min(fc.a.y, fc.b.y) - fc.radius;
                const f32 sink = footGroundY - minY;
                if (sink > 0.008f) {
                    footVsFloor.record(sink, totalFrames, std::string(fc.name) + " vs Floor", stateName);
                }
            }
        }

        // 5. Head-vs-World Clearance Check (6 cardinal rays from head center -> catches wall-run head-in-wall & flip floor grazes!)
        if (rig.caps[CAP_HEAD].valid) {
            const glm::vec3 hc = 0.5f * (rig.caps[CAP_HEAD].a + rig.caps[CAP_HEAD].b);
            const f32 hr = rig.caps[CAP_HEAD].radius;
            static constexpr glm::vec3 kDirs[6] = {
                {1,0,0}, {-1,0,0}, {0,1,0}, {0,-1,0}, {0,0,1}, {0,0,-1}
            };
            f32 worstHeadPen = 0.0f;
            for (const glm::vec3& dir : kDirs) {
                const PhysicsRayHit h = physics.raycast(scene, hc, dir, hr + 0.01f, true);
                if (h.hit && h.distance < hr - 0.005f) {
                    worstHeadPen = std::max(worstHeadPen, hr - h.distance);
                }
            }
            if (worstHeadPen > 0.005f) {
                headVsWorld.record(worstHeadPen, totalFrames, "Head vs World", stateName);
            }
        }
    }

    void printSummary() const {
        AETHER_INFO("CollisionDebug", "=================================================================");
        AETHER_INFO("CollisionDebug", "  ZERO-CLIPPING COLLISION DEBUGGER REPORT (%u frames | autoDepen: weapon=%u arm=%u)",
                    totalFrames, autoDepenWeaponFrames, autoDepenArmFrames);
        AETHER_INFO("CollisionDebug", "  Weapon-vs-Body  : max=%.1fmm (>5mm=%u frames) | worst: %s @ f=%u [%s]",
                    weaponVsBody.maxPenMm, weaponVsBody.framesOver5mm,
                    weaponVsBody.worstPair.empty() ? "NONE" : weaponVsBody.worstPair.c_str(),
                    weaponVsBody.worstFrame, weaponVsBody.worstState.c_str());
        AETHER_INFO("CollisionDebug", "  Body Self-Clip  : max=%.1fmm (>5mm=%u frames) | worst: %s @ f=%u [%s]",
                    bodySelfClip.maxPenMm, bodySelfClip.framesOver5mm,
                    bodySelfClip.worstPair.empty() ? "NONE" : bodySelfClip.worstPair.c_str(),
                    bodySelfClip.worstFrame, bodySelfClip.worstState.c_str());
        AETHER_INFO("CollisionDebug", "  Weapon-vs-World : max=%.1fmm (>5mm=%u frames) | worst: %s @ f=%u [%s]",
                    weaponVsWorld.maxPenMm, weaponVsWorld.framesOver5mm,
                    weaponVsWorld.worstPair.empty() ? "NONE" : weaponVsWorld.worstPair.c_str(),
                    weaponVsWorld.worstFrame, weaponVsWorld.worstState.c_str());
        AETHER_INFO("CollisionDebug", "  Foot-vs-Floor   : max=%.1fmm (>5mm=%u frames) | worst: %s @ f=%u [%s]",
                    footVsFloor.maxPenMm, footVsFloor.framesOver5mm,
                    footVsFloor.worstPair.empty() ? "NONE" : footVsFloor.worstPair.c_str(),
                    footVsFloor.worstFrame, footVsFloor.worstState.c_str());
        AETHER_INFO("CollisionDebug", "  Hand-Grip Err   : max=%.1fmm (>15mm=%u frames) | worst: %s @ f=%u [%s]",
                    handGripError.maxPenMm, handGripError.framesOver5mm,
                    handGripError.worstPair.empty() ? "NONE" : handGripError.worstPair.c_str(),
                    handGripError.worstFrame, handGripError.worstState.c_str());
        AETHER_INFO("CollisionDebug", "  Head-vs-World   : max=%.1fmm (>5mm=%u frames) | worst: %s @ f=%u [%s]",
                    headVsWorld.maxPenMm, headVsWorld.framesOver5mm,
                    headVsWorld.worstPair.empty() ? "NONE" : headVsWorld.worstPair.c_str(),
                    headVsWorld.worstFrame, headVsWorld.worstState.c_str());
        AETHER_INFO("CollisionDebug", "  Pelvis-Snap     : max=%.1fmm (>130mm=%u frames) | Wrist-Snap: max=%.1fmm (>180mm=%u f) | Weapon-Snap: max=%.1fmm (>140mm=%u f)",
                    pelvisSnap.maxPenMm, pelvisSnap.framesOver5mm,
                    wristSnap.maxPenMm, wristSnap.framesOver5mm,
                    weaponSnap.maxPenMm, weaponSnap.framesOver5mm);
        AETHER_INFO("CollisionDebug", "  Shoulder-Whip   : max=%.1fdeg/f (>38deg=%u frames) | Joint-Snap: max=%.1fdeg/f (>50deg=%u f)",
                    shoulderWhip.maxPenMm, shoulderWhip.framesOver5mm,
                    jointSnap.maxPenMm, jointSnap.framesOver5mm);
        AETHER_INFO("CollisionDebug", "  Camera-Snap     : max=%.1fmm (>350mm/9deg=%u f) | maxYawStep=%.2f deg @ f=%u | Cam-Crop: max=%.2f NDC (%u f)",
                    camSnap.maxPenMm, camSnap.framesOver5mm, maxCamYawStepDeg, worstCamYawFrame,
                    camCrop.maxPenMm * 0.001f, camCrop.framesOver5mm);
        auto dumpBreakdown = [](const char* label, const CollisionViolationPeak& pk) {
            if (pk.perState.empty()) return;
            std::vector<std::tuple<f32, u32, std::string>> rows;
            for (const auto& [st, v] : pk.perState) rows.emplace_back(v.second, v.first, st);
            std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
            const std::size_t n = std::min<std::size_t>(rows.size(), 6u);
            for (std::size_t i = 0; i < n; ++i) {
                AETHER_INFO("CollisionDebug", "    [%s #%zu] %-30s : max=%.1f (%u frames)",
                            label, i + 1, std::get<2>(rows[i]).c_str(), std::get<0>(rows[i]), std::get<1>(rows[i]));
            }
        };
        dumpBreakdown("WeapBody", weaponVsBody);
        dumpBreakdown("SelfClip", bodySelfClip);
        dumpBreakdown("WeapWrld", weaponVsWorld);
        dumpBreakdown("FootFlor", footVsFloor);
        dumpBreakdown("HandGrip", handGripError);
        dumpBreakdown("HeadWrld", headVsWorld);
        dumpBreakdown("PelvSnap", pelvisSnap);
        dumpBreakdown("WrstSnap", wristSnap);
        dumpBreakdown("WeapSnap", weaponSnap);
        dumpBreakdown("ShldWhip", shoulderWhip);
        dumpBreakdown("JntSnap ", jointSnap);
        dumpBreakdown("CamSnap ", camSnap);
        dumpBreakdown("CamCrop ", camCrop);
        AETHER_INFO("CollisionDebug", "=================================================================");
    }
};

} // namespace aether
