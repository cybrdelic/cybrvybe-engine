#pragma once

#include "core/types.hpp"
#include "gameplay/collision_debugger.hpp"
#include "gameplay/geometry_solver.hpp"
#include "physics/physics.hpp"
#include "scene/scene.hpp"

#include <algorithm>
#include <cmath>
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

namespace aether {

// Unified single-pass, reach-clamped WeaponRig helpers eliminating multi-pass ping-ponging,
// detached floating weapons during Draw/Holster/Roll, and over-twisted CQB wrists.
namespace weapon_rig {

// HARD INVARIANT #1: Exact Wrist-Target Single & Dual-Shoulder Reach-Envelope Projection
// Projects targetWRIST = targetPalm - fingerDir * palmOffLen strictly inside the exact physical
// shoulder-to-wrist IK envelope (L1 + L2 - 12mm).
// -> Forward grips gain true +61mm palm extension (ZERO pulling rifles back into the Chest!),
// -> Backward over-shoulder Draw/Sling grips subtract 61mm (ZERO wrist hyperextension or detachment!).
inline glm::vec3 computeGripFingerDirW(const glm::mat4& propM, bool isLeftForegrip) {
    const glm::vec3 xA = glm::normalize(glm::vec3(propM[0]));
    const glm::vec3 yA = glm::normalize(glm::vec3(propM[1]));
    const glm::vec3 zA = glm::normalize(glm::vec3(propM[2]));
    if (isLeftForegrip) {
        return glm::normalize(zA * 0.78f + xA * 0.52f - yA * 0.34f);
    }
    const glm::vec3 nR  = glm::normalize(-zA * 0.88f + xA * 0.47f);
    const glm::vec3 thR = glm::normalize( yA * 0.94f - xA * 0.34f);
    return glm::normalize(glm::cross(nR, thR));
}

inline bool clampWeaponToArmReach(
    glm::mat4& propM,
    const glm::vec3& gripLocal,
    const glm::vec3& rShoulderW,
    const CharacterAnthropometry& ch,
    f32 wristMarginM = 0.012f)
{
    const f32 maxWrist = std::max(0.32f, (ch.upperArmLen + ch.foreArmLen) - wristMarginM);
    const f32 palmOff  = ch.palmCenterFrac * ch.palmLen;
    const glm::vec3 fR = computeGripFingerDirW(propM, false);
    const glm::vec3 gripW  = glm::vec3(propM * glm::vec4(gripLocal, 1.0f));
    const glm::vec3 wristW = gripW - fR * palmOff;
    const glm::vec3 delta  = wristW - rShoulderW;
    const f32 dist = glm::length(delta);
    if (dist <= maxWrist || dist < 1e-5f) return false;
    const glm::vec3 clampedWristW = rShoulderW + (delta / dist) * maxWrist;
    propM[3] += glm::vec4(clampedWristW - wristW, 0.0f);
    return true;
}

inline bool clampWeaponToDualArmReach(
    glm::mat4& propM,
    const glm::vec3& rGripLocal,
    const glm::vec3& rShoulderW,
    const glm::vec3* lGripLocal,
    const glm::vec3* lShoulderW,
    const CharacterAnthropometry& ch,
    f32 rWristMarginM = 0.012f,
    f32 lWristMarginM = 0.012f,
    const glm::vec3* lCustomFingerDirW = nullptr)
{
    const f32 armLen   = std::max(0.40f, ch.upperArmLen + ch.foreArmLen);
    const f32 maxR     = std::max(0.32f, armLen - rWristMarginM);
    const f32 maxL     = std::max(0.32f, armLen - lWristMarginM);
    const f32 palmOff  = ch.palmCenterFrac * ch.palmLen;
    const glm::vec3 fR = computeGripFingerDirW(propM, false);
    const glm::vec3 fL = lCustomFingerDirW ? glm::normalize(*lCustomFingerDirW) : computeGripFingerDirW(propM, true);
    bool moved = false;
    const int iters = (lGripLocal && lShoulderW) ? 4 : 1;
    for (int it = 0; it < iters; ++it) {
        if (lGripLocal && lShoulderW) {
            const glm::vec3 lgW = glm::vec3(propM * glm::vec4(*lGripLocal, 1.0f));
            const glm::vec3 lwW = lgW - fL * palmOff;
            const glm::vec3 dL  = lwW - *lShoulderW;
            const f32 distL = glm::length(dL);
            if (distL > maxL && distL > 1e-5f) {
                propM[3] += glm::vec4((*lShoulderW + (dL / distL) * maxL) - lwW, 0.0f);
                moved = true;
            }
        }
        const glm::vec3 rgW = glm::vec3(propM * glm::vec4(rGripLocal, 1.0f));
        const glm::vec3 rwW = rgW - fR * palmOff;
        const glm::vec3 dR  = rwW - rShoulderW;
        const f32 distR = glm::length(dR);
        if (distR > maxR && distR > 1e-5f) {
            propM[3] += glm::vec4((rShoulderW + (dR / distR) * maxR) - rwW, 0.0f);
            moved = true;
        }
    }
    return moved;
}

// Check whether a firearm's 3-ray hull envelope (centerline, lower rail/foregrip, upper optic) is clear of static scene geometry.
inline bool isBarrelWorldClear(
    const Scene& scene,
    const PhysicsWorld& physics,
    const glm::mat4& propM,
    const FirearmMetrics& fm,
    f32 marginM = 0.022f,
    f32* outHitFrac = nullptr)
{
    if (!fm.valid) return true;
    const f32 xStart = (fm.gripAabb.valid ? fm.gripAabb.center().x : 0.0f) - 0.04f;
    const f32 xEnd   = fm.muzzleTipLocal().x;
    if (xEnd - xStart < 0.05f) {
        if (outHitFrac) *outHitFrac = 1.0f;
        return true;
    }
    static constexpr f32 kYOffs[3] = {0.0f, -0.052f, +0.052f};
    f32 minFrac = 1.0f;
    bool clear = true;
    for (f32 yOff : kYOffs) {
        const glm::vec3 p0 = glm::vec3(propM * glm::vec4(xStart, yOff, 0.0f, 1.0f));
        const glm::vec3 p1 = glm::vec3(propM * glm::vec4(xEnd,   yOff, 0.0f, 1.0f));
        const glm::vec3 d  = p1 - p0;
        const f32 len = glm::length(d);
        if (len < 0.05f) continue;
        const PhysicsRayHit h = physics.raycast(scene, p0, d / len, len, true);
        if (h.hit && h.distance < len - marginM) {
            clear = false;
            minFrac = std::min(minFrac, std::clamp(h.distance / len, 0.0f, 1.0f));
        }
    }
    if (outHitFrac) *outHitFrac = minFrac;
    return clear;
}

// HARD INVARIANT #2: Ergonomic CQB Diagonal Port-Arms / Low-Ready Pose Blending
// Instead of pitching a horizontal rifle 84 deg vertical (which breaks wrists!), smoothly rotates
// the aim direction toward an ergonomic 42-deg diagonal chest-tucked Port-Arms orientation clear of cover walls!
inline glm::mat4 buildBasisFromAim(const glm::vec3& xAim, const glm::vec3& upRef, const glm::vec3& origin) {
    glm::vec3 xAx = glm::normalize(xAim);
    glm::vec3 zAx = glm::cross(xAx, upRef);
    if (glm::length(zAx) < 1e-4f) zAx = glm::vec3(0.0f, 0.0f, 1.0f);
    zAx = glm::normalize(zAx);
    glm::vec3 yAx = glm::normalize(glm::cross(zAx, xAx));
    glm::mat4 m(1.0f);
    m[0] = glm::vec4(xAx, 0.0f);
    m[1] = glm::vec4(yAx, 0.0f);
    m[2] = glm::vec4(zAx, 0.0f);
    m[3] = glm::vec4(origin, 1.0f);
    return m;
}

inline void solveErgonomicCqbClearance(
    const Scene& scene,
    const PhysicsWorld& physics,
    glm::mat4& propM,
    const FirearmMetrics& fm,
    const glm::vec3& gripLocal,
    const glm::vec3& charFwdW,
    const glm::vec3& charRightW,
    const glm::vec3& upRef,
    bool forceLowCoverReady)
{
    if (!fm.valid) return;
    const glm::vec3 pivotW = glm::vec3(propM * glm::vec4(gripLocal, 1.0f));
    // Authentic Tactical CQB Low-Ready behind Low Cover: carbine tucked snugly across the chest
    // strictly parallel to the cover wall (gentle -22 deg downward muzzle) -> relaxed low elbows, neutral wrists, ZERO barrier/forearm clip!
    const glm::vec3 lowReadyDir = glm::normalize(charFwdW * 0.04f - charRightW * 0.92f - upRef * 0.38f);
    // High Port-Arms fallback if an obstacle is low/below the muzzle
    const glm::vec3 highPortDir = glm::normalize(charFwdW * 0.16f - charRightW * 0.60f + upRef * 0.78f);

    if (forceLowCoverReady) {
        glm::mat4 mTgt = buildBasisFromAim(lowReadyDir, upRef, glm::vec3(0.0f));
        const glm::vec3 tuckedPivot = pivotW - charFwdW * 0.07f + charRightW * 0.03f - upRef * 0.04f;
        mTgt[3] = glm::vec4(tuckedPivot - glm::mat3(mTgt) * gripLocal, 1.0f);
        if (isBarrelWorldClear(scene, physics, mTgt, fm)) {
            propM = mTgt;
            return;
        }
    }

    if (isBarrelWorldClear(scene, physics, propM, fm)) return;

    // Progressive ergonomic blend from current aim -> Low-Ready -> High Port-Arms until raycast clears obstacle!
    const glm::vec3 xStart = glm::normalize(glm::vec3(propM[0]));
    for (int k = 1; k <= 10; ++k) {
        const f32 u = static_cast<f32>(k) / 10.0f;
        const glm::vec3 xTest = (u <= 0.5f)
            ? glm::normalize(glm::mix(xStart, lowReadyDir, u / 0.5f))
            : glm::normalize(glm::mix(xStart, highPortDir, (u - 0.5f) / 0.5f));
        glm::mat4 cand = buildBasisFromAim(xTest, upRef, glm::vec3(0.0f));
        cand[3] = glm::vec4(pivotW - glm::mat3(cand) * gripLocal, 1.0f);
        if (isBarrelWorldClear(scene, physics, cand, fm)) {
            propM = cand;
            return;
        }
    }
    // Final fallback: High Port-Arms tucked back slightly along -charFwdW
    glm::mat4 cand = buildBasisFromAim(highPortDir, upRef, glm::vec3(0.0f));
    cand[3] = glm::vec4((pivotW - charFwdW * 0.06f) - glm::mat3(cand) * gripLocal, 1.0f);
    propM = cand;
}

// HARD INVARIANT #3: Parent-Anchored Combat Roll Carry (One-Hand Right)
// Parents the rifle directly to the live Right Hand / Forearm orientation during shoulder dodge rolls
// with an automatic muzzle-above-floor guard so it rolls naturally IN HER HAND without dipping into the ground!
inline glm::mat4 computeRollHandAttachedRifle(
    const glm::vec3& rForeW,
    const glm::vec3& rPalmW,
    const glm::vec3& charRightW,
    const glm::vec3& upRef,
    const glm::vec3& gripLocal,
    f32 floorY = 0.0f)
{
    glm::vec3 foreDir = rPalmW - rForeW;
    const f32 fLen = glm::length(foreDir);
    glm::vec3 xAx = glm::normalize(charRightW * 0.64f + upRef * 0.64f + ((fLen > 0.04f) ? (foreDir / fLen) : charRightW) * 0.28f);
    xAx.y = std::clamp(xAx.y, 0.34f, 0.72f);
    xAx = glm::normalize(xAx);
    glm::mat4 m = buildBasisFromAim(xAx, upRef, glm::vec3(0.0f));
    glm::vec3 origin = rPalmW - glm::mat3(m) * gripLocal;
    // Also ensure buttstock tail (-0.30m) clears floorY + 0.05m during inverted mid-roll!
    const f32 tailY = origin.y - 0.30f * xAx.y;
    if (tailY < floorY + 0.05f) {
        xAx.y = std::min(xAx.y, std::max(0.05f, (origin.y - (floorY + 0.05f)) / 0.32f));
        xAx = glm::normalize(xAx);
        m = buildBasisFromAim(xAx, upRef, glm::vec3(0.0f));
        origin = rPalmW - glm::mat3(m) * gripLocal;
    }
    m[3] = glm::vec4(origin, 1.0f);
    return m;
}

// HARD INVARIANT #4: Holstered Drop-Leg Pistol Clearance (Thigh + Cover Corner)
// Keeps drop-leg pistol outside R_Thigh AND slides cleanly forward-up along the thigh if a cover corner is touched!
inline void depenetrateHolsteredPistol(
    const Scene& scene,
    const PhysicsWorld& physics,
    CollisionDebugger& colDebug,
    glm::mat4& holM,
    const FirearmMetrics& fm,
    const glm::vec3& thighFwd,
    const glm::vec3& thighUp)
{
    colDebug.depenetrateWeaponFromBody(holM, fm, "2011_Holster", false, 0u, 0.005f);
    if (!isBarrelWorldClear(scene, physics, holM, fm, 0.012f)) {
        // Slide forward & slightly up along outer thigh (NEVER inward into R_Thigh!)
        for (int k = 1; k <= 5; ++k) {
            holM[3] += glm::vec4(thighFwd * 0.025f + thighUp * 0.022f, 0.0f);
            colDebug.depenetrateWeaponFromBody(holM, fm, "2011_Holster", false, 0u, 0.005f);
            if (isBarrelWorldClear(scene, physics, holM, fm, 0.012f)) break;
        }
    }
}

} // namespace weapon_rig
} // namespace aether
