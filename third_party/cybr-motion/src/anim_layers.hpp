#pragma once

#include "motion_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cybr::motion::detail {

struct AnimLayerState {
    double breathPhase   = 0.0;
    // Planted-foot Turn-in-Place state machine
    bool   tipActive     = false;
    double tipPhase      = 0.0;
    double tipDir        = 1.0; // +1 = turning left, -1 = turning right
    double tipStartYaw   = 0.0;
    // Physical shooting recoil spring
    double recoilPitch   = 0.0;
    double recoilVel     = 0.0;
    double recoilKick    = 0.0;
    // Physical landing compression spring
    double landComp      = 0.0;
    double landVel       = 0.0;
    // Partial-body shove/impact flinch spring (non-KO physical response)
    double flinchFwd     = 0.0;
    double flinchLat     = 0.0;
    double flinchVelF    = 0.0;
    double flinchVelL    = 0.0;

    void reset() { *this = {}; }
};

// Blend upper-body channels (spine 0..5, neck/head 6..10, L arm 11..17, R arm 18..24)
// onto a locomotion base pose without disturbing real mocap lower-body legs (25..38).
inline void applyUpperBodyMaskedLayer(
    const std::array<double, kNDof>& qBase,
    const std::array<double, kNDof>& qUpper,
    double spineW,
    double headW,
    double lArmW,
    double rArmW,
    std::array<double, kNDof>& qOut,
    std::array<double, kNDof>& qdOut)
{
    auto blendRange = [&](int i0, int i1, double w) {
        const double cw = clampd(w, 0.0, 1.0);
        for (int j = i0; j <= i1; ++j) {
            qOut[j]  = (1.0 - cw) * qBase[j] + cw * qUpper[j];
            qdOut[j] = (1.0 - cw) * qdOut[j];
        }
    };
    blendRange(0, 5, spineW);
    blendRange(6, 10, headW);
    blendRange(11, 17, lArmW);
    blendRange(18, 24, rArmW);
}

// 2D additive head-led aim-offset (lumbar 10%, thorax 18%, neck 28%, head 34%).
// Keeps Thorax shoulder pocket steady while smoothly tracking aim yaw/pitch.
inline void applyAimOffset2D(
    std::array<double, kNDof>& qR,
    const std::array<double, kNDof>& jmin,
    const std::array<double, kNDof>& jmax,
    double aimYawRel,
    double aimPitch,
    double weight)
{
    const double w = clampd(weight, 0.0, 1.0);
    if (w < 1e-3) return;
    const double yaw = clampd(aimYawRel, -1.15, 1.15) * w;
    const double pit = clampd(aimPitch,  -0.75, 0.75) * w;
    qR[0]  = clampd(qR[0]  - 0.10 * pit, jmin[0],  jmax[0]);
    qR[2]  = clampd(qR[2]  + 0.10 * yaw, jmin[2],  jmax[2]);
    qR[3]  = clampd(qR[3]  - 0.18 * pit, jmin[3],  jmax[3]);
    qR[5]  = clampd(qR[5]  + 0.18 * yaw, jmin[5],  jmax[5]);
    qR[6]  = clampd(qR[6]  - 0.28 * pit, jmin[6],  jmax[6]);
    qR[8]  = clampd(qR[8]  + 0.28 * yaw, jmin[8],  jmax[8]);
    qR[9]  = clampd(qR[9]  - 0.34 * pit, jmin[9],  jmax[9]);
    qR[10] = clampd(qR[10] + 0.34 * yaw, jmin[10], jmax[10]);
}

// Planted-foot 2-step Turn-in-Place pivot when standing still with large aim/turn yaw error.
inline void stepTurnInPlace(
    AnimLayerState& st,
    double speed,
    bool isStandingLoco,
    double aimYawErr,
    double dt,
    std::array<double, kNDof>& qR)
{
    if (!isStandingLoco || speed > 0.24) {
        st.tipActive = false;
        st.tipPhase  = 0.0;
        return;
    }
    if (!st.tipActive && std::abs(aimYawErr) > 0.88) {
        st.tipActive = true;
        st.tipPhase  = 0.0;
        st.tipDir    = (aimYawErr >= 0.0) ? 1.0 : -1.0;
    }
    if (!st.tipActive) return;

    constexpr double kTipDur = 0.42;
    st.tipPhase += dt / kTipDur;
    const double u = clampd(st.tipPhase, 0.0, 1.0);
    // Lead foot lifts first (0.05..0.55), trail foot follows (0.45..0.95)
    const double stepA = std::sin(kPi * clampd((u - 0.05) / 0.50, 0.0, 1.0));
    const double stepB = std::sin(kPi * clampd((u - 0.45) / 0.50, 0.0, 1.0));
    const bool leadLeft = (st.tipDir > 0.0);

    auto liftLeg = [&](int hipIdx, double w) {
        qR[hipIdx + 0] -= 0.42 * w;
        qR[hipIdx + 3] += 0.78 * w;
        qR[hipIdx + 4] -= 0.28 * w;
        qR[hipIdx + 6] += 0.25 * w;
    };
    liftLeg(leadLeft ? 25 : 32, stepA);
    liftLeg(leadLeft ? 32 : 25, stepB);

    // Twist upper torso slightly into the turn ahead of hips (steering owns root yaw!)
    const double twistLead = std::sin(kPi * u) * 0.16 * st.tipDir;
    qR[2] += twistLead;
    qR[5] += twistLead * 0.85;

    if (st.tipPhase >= 1.0) {
        st.tipActive = false;
        st.tipPhase  = 0.0;
    }
}

// Continuous breathing + physical recoil/landing/shove spring layers before inertialization.
inline void applyBreathingAndPhysicalFlinch(
    AnimLayerState& st,
    double speed,
    bool isKo,
    bool isGetup,
    bool isAirborne,
    bool armsOccupied,
    double justLandedVy,
    bool shotFiredNow,
    double shoveFwd,
    double shoveLat,
    double dt,
    std::array<double, kNDof>& qR,
    const std::array<double, kNDof>& jmin,
    const std::array<double, kNDof>& jmax)
{
    if (isKo || isGetup) {
        st.recoilPitch = st.recoilVel = st.recoilKick = 0.0;
        st.landComp = st.landVel = 0.0;
        st.flinchFwd = st.flinchLat = st.flinchVelF = st.flinchVelL = 0.0;
        return;
    }

    // 1. Ribcage breathing (0.26 Hz idle -> 0.42 Hz sprint) — keep armed shoulders undisturbed
    const double spd01 = clampd(speed / 3.8, 0.0, 1.0);
    const double brFreq = 0.26 + 0.16 * spd01;
    st.breathPhase = std::fmod(st.breathPhase + 2.0 * kPi * brFreq * dt, 2.0 * kPi);
    const double br = std::sin(st.breathPhase);
    const double brAmp = 1.0 + 0.85 * spd01;
    qR[0]  = clampd(qR[0]  + 0.008 * brAmp * br, jmin[0],  jmax[0]);
    qR[3]  = clampd(qR[3]  - 0.015 * brAmp * br, jmin[3],  jmax[3]);
    if (!armsOccupied) {
        qR[12] = clampd(qR[12] + 0.012 * brAmp * br, jmin[12], jmax[12]);
        qR[19] = clampd(qR[19] + 0.012 * brAmp * br, jmin[19], jmax[19]);
    }

    // 2. Physical gunshot recoil spring (buttstock -> right shoulder -> thorax -> head)
    if (shotFiredNow) {
        st.recoilVel  += 1.65;
        st.recoilKick  = 1.0;
    }
    {
        const double accR = -210.0 * st.recoilPitch - 22.0 * st.recoilVel;
        st.recoilVel   += accR * dt;
        st.recoilPitch  = clampd(st.recoilPitch + st.recoilVel * dt, -0.08, 0.22);
        st.recoilKick  *= std::exp(-18.0 * dt);
        qR[3]  = clampd(qR[3]  - 0.24 * st.recoilPitch, jmin[3],  jmax[3]);
        qR[5]  = clampd(qR[5]  - 0.18 * st.recoilPitch, jmin[5],  jmax[5]);
        qR[9]  = clampd(qR[9]  - 0.18 * st.recoilPitch, jmin[9],  jmax[9]);
        qR[18] = clampd(qR[18] + 0.12 * st.recoilPitch, jmin[18], jmax[18]);
    }

    // 3. Overdamped non-negative landing compression spring (zero knee-hyperextension overshoot!)
    if (!isAirborne && justLandedVy > 1.2) {
        st.landVel += clampd((justLandedVy - 1.0) * 0.90, 0.25, 2.2);
    }
    {
        const double accL = -110.0 * st.landComp - 24.0 * st.landVel;
        st.landVel  += accL * dt;
        st.landComp  = clampd(st.landComp + st.landVel * dt, 0.0, 0.22);
        if (st.landComp <= 0.0 && st.landVel < 0.0) st.landVel = 0.0;
        if (st.landComp > 0.002) {
            qR[0]  = clampd(qR[0]  + 0.36 * st.landComp, jmin[0],  jmax[0]);
            qR[3]  = clampd(qR[3]  + 0.26 * st.landComp, jmin[3],  jmax[3]);
            qR[25] = clampd(qR[25] - 0.28 * st.landComp, jmin[25], jmax[25]);
            qR[28] = clampd(qR[28] + 0.48 * st.landComp, jmin[28], jmax[28]);
            qR[29] = clampd(qR[29] - 0.20 * st.landComp, jmin[29], jmax[29]);
            qR[32] = clampd(qR[32] - 0.28 * st.landComp, jmin[32], jmax[32]);
            qR[35] = clampd(qR[35] + 0.48 * st.landComp, jmin[35], jmax[35]);
            qR[36] = clampd(qR[36] - 0.20 * st.landComp, jmin[36], jmax[36]);
        }
    }

    // 4. Partial-body external shove / hit flinch spring
    if (std::abs(shoveFwd) > 1.0 || std::abs(shoveLat) > 1.0) {
        st.flinchVelF += clampd(shoveFwd * 0.012, -4.5, 4.5);
        st.flinchVelL += clampd(shoveLat * 0.012, -4.5, 4.5);
    }
    {
        st.flinchVelF += (-110.0 * st.flinchFwd - 15.0 * st.flinchVelF) * dt;
        st.flinchVelL += (-110.0 * st.flinchLat - 15.0 * st.flinchVelL) * dt;
        st.flinchFwd   = clampd(st.flinchFwd + st.flinchVelF * dt, -0.35, 0.35);
        st.flinchLat   = clampd(st.flinchLat + st.flinchVelL * dt, -0.35, 0.35);
        if (std::abs(st.flinchFwd) > 0.002 || std::abs(st.flinchLat) > 0.002) {
            qR[0] = clampd(qR[0] + 0.50 * st.flinchFwd, jmin[0], jmax[0]);
            qR[3] = clampd(qR[3] + 0.45 * st.flinchFwd, jmin[3], jmax[3]);
            qR[1] = clampd(qR[1] + 0.45 * st.flinchLat, jmin[1], jmax[1]);
            qR[4] = clampd(qR[4] + 0.40 * st.flinchLat, jmin[4], jmax[4]);
            qR[6] = clampd(qR[6] - 0.35 * st.flinchFwd, jmin[6], jmax[6]);
        }
    }
}

// Modulate real Motion-Matched strides cleanly for crouched stealth walk & uphill/downhill slopes
// so crouch-walking and slope traversal preserve genuine mocap cadence & timing.
inline void applyMocapCrouchAndSlopeMod(
    std::array<double, kNDof>& qR,
    double& rzR,
    double& pitR,
    double crouchW,
    double slopePitchRad,
    const std::array<double, kNDof>& jmin,
    const std::array<double, kNDof>& jmax)
{
    const double cw = clampd(crouchW, 0.0, 1.0);
    if (cw > 0.01) {
        rzR  = (1.0 - cw) * rzR + cw * 0.56;
        pitR += 0.18 * cw;
        qR[0]  = clampd(qR[0]  + 0.24 * cw, jmin[0],  jmax[0]);
        qR[3]  = clampd(qR[3]  + 0.18 * cw, jmin[3],  jmax[3]);
        qR[25] = clampd(qR[25] - 1.02 * cw, jmin[25], jmax[25]);
        qR[28] = clampd(qR[28] + 1.66 * cw, jmin[28], jmax[28]);
        qR[29] = clampd(qR[29] - 0.48 * cw, jmin[29], jmax[29]);
        qR[32] = clampd(qR[32] - 1.02 * cw, jmin[32], jmax[32]);
        qR[35] = clampd(qR[35] + 1.66 * cw, jmin[35], jmax[35]);
        qR[36] = clampd(qR[36] - 0.48 * cw, jmin[36], jmax[36]);
    }
    if (std::abs(slopePitchRad) > 0.03) {
        const double sp = clampd(slopePitchRad, -0.45, 0.45);
        // Subtle torso anticipation on slopes (never double-modify legs on top of MuJoCo slopeLean!)
        pitR += 0.06 * sp;
        qR[0]  = clampd(qR[0]  + 0.06 * sp, jmin[0],  jmax[0]);
    }
}

} // namespace cybr::motion::detail
