#pragma once

#include "motion_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>

namespace cybr::motion::detail {

// Exact Shepperd 3x3 orthonormal basis -> MuJoCo quaternion (w, x, y, z)
// Columns: +X = fwd, +Y = left, +Z = up (right-handed, ZERO Euler sign guesswork or gimbal lock!)
inline void quatFromOrthoBasis(
    const double fwd[3], const double left[3], const double up[3], double qOut[4])
{
    const double r00 = fwd[0],  r01 = left[0], r02 = up[0];
    const double r10 = fwd[1],  r11 = left[1], r12 = up[1];
    const double r20 = fwd[2],  r21 = left[2], r22 = up[2];
    const double tr = r00 + r11 + r22;
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qOut[0] = 0.25 * s;
        qOut[1] = (r21 - r12) / s;
        qOut[2] = (r02 - r20) / s;
        qOut[3] = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
        const double s = std::sqrt(1.0 + r00 - r11 - r22) * 2.0;
        qOut[0] = (r21 - r12) / s;
        qOut[1] = 0.25 * s;
        qOut[2] = (r01 + r10) / s;
        qOut[3] = (r02 + r20) / s;
    } else if (r11 > r22) {
        const double s = std::sqrt(1.0 + r11 - r00 - r22) * 2.0;
        qOut[0] = (r02 - r20) / s;
        qOut[1] = (r01 + r10) / s;
        qOut[2] = 0.25 * s;
        qOut[3] = (r12 + r21) / s;
    } else {
        const double s = std::sqrt(1.0 + r22 - r00 - r11) * 2.0;
        qOut[0] = (r10 - r01) / s;
        qOut[1] = (r02 + r20) / s;
        qOut[2] = (r12 + r21) / s;
        qOut[3] = 0.25 * s;
    }
    quatNorm(qOut);
}

inline void norm3d(double v[3]) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n > 1e-8) { v[0] /= n; v[1] /= n; v[2] /= n; }
}

inline void cross3d(const double a[3], const double b[3], double o[3]) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

struct TraversalResult {
    bool   handled         = false;
    bool   usePelOverride  = false;
    bool   useQuatOverride = false;
    bool   useRotOverride  = false;
    bool   useYawOverride  = false;
    double pelOverride[3]  = {0.0, 0.0, 0.90};
    double quatOverride[4] = {1.0, 0.0, 0.0, 0.0};
    double pitOverride     = 0.0;
    double rolOverride     = 0.0;
    double yawTarget       = 0.0;
    std::string poseTag;
    std::string phaseLabel;
};

// Clean basis-driven & ballistic solvers for Acrobatics, Wall-Run, 2-Stage Ledge-Hang Mantle,
// Pendulum Rope Swing, Overhead Zipline, and Airborne Dive-Shoot.
inline TraversalResult solveTraversalAction(
    const MotionCommand& cmd,
    double actU,
    double dt,
    const double fwd[3],
    const double lat[3],
    double rootYaw,
    double rootPos[3],
    double rootVel[3],
    std::array<double, kNDof>& qR,
    std::array<double, kNDof>& qdR,
    const double* optStartPel = nullptr)
{
    TraversalResult res{};
    const TacticalAction tact = cmd.tacticalAction;
    const double crownH = (cmd.charPelvisToCrownM > 0.35f) ? static_cast<double>(cmd.charPelvisToCrownM) : 0.78;
    const double wEntry = smoothstepd(0.0, 0.14, actU);

    // 1. TRUE-QUATERNION BALLISTIC 360-DEG ACROBATIC FLIPS (Crown-Clearance Parabolic Arc + Tight Athletic Tuck!)
    if (tact == TacticalAction::AcroBackFlip || tact == TacticalAction::AcroFrontFlip || tact == TacticalAction::AcroSideCartwheel) {
        const bool isBack = (tact == TacticalAction::AcroBackFlip);
        const bool isCart = (tact == TacticalAction::AcroSideCartwheel);
        const double wDip  = std::sin(kPi * clampd(actU / 0.16, 0.0, 1.0));
        const double uAir  = clampd((actU - 0.14) / 0.72, 0.0, 1.0);
        const double para  = 4.0 * uAir * (1.0 - uAir); // Exact symmetric gravity parabola
        const double wLand = std::sin(kPi * clampd((actU - 0.82) / 0.18, 0.0, 1.0));
        // Complete 360-deg spin smoothly right into landing (eliminates floating upright chair pause!)
        const double uSpin = clampd((uAir - 0.02) / 0.90, 0.0, 1.0);
        const double sFlip = uSpin * uSpin * (3.0 - 2.0 * uSpin);
        const double wTuck = std::sin(kPi * uSpin);

        const double floorZ = rootPos[2];
        const double apexH  = isCart ? std::max(0.95, crownH + 0.20) : std::max(1.48, crownH + 0.68);
        const double pelZ   = floorZ + 0.91 - 0.20 * wDip - 0.22 * wLand + apexH * para;
        const double stepV  = isBack ? -0.45 : (isCart ? 1.55 : 1.45);
        if (uAir > 0.0 && uAir < 1.0) {
            if (isCart) {
                rootPos[0] -= lat[0] * stepV * dt;
                rootPos[1] -= lat[1] * stepV * dt;
            } else {
                rootPos[0] += fwd[0] * stepV * dt;
                rootPos[1] += fwd[1] * stepV * dt;
            }
        }
        res.pelOverride[0] = rootPos[0];
        res.pelOverride[1] = rootPos[1];
        res.pelOverride[2] = pelZ;
        res.usePelOverride = true;

        const double rotAng = (isBack ? -2.0 * kPi : +2.0 * kPi) * sFlip;
        double qYaw[4], qSpin[4];
        quatFromZyx(rootYaw, 0.0, 0.0, qYaw);
        const double spinAxis[3] = {isCart ? 1.0 : 0.0, isCart ? 0.0 : 1.0, 0.0};
        quatAxisAngle(spinAxis, rotAng, qSpin);
        quatMul(qYaw, qSpin, res.quatOverride);
        res.useQuatOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        if (isCart) {
            qR[11] = -2.45 * wTuck - 0.65 * (wDip + wLand); qR[12] = 0.65 * wTuck + 0.35; qR[14] = -0.25 * wTuck - 0.75 * wDip;
            qR[18] = -2.45 * wTuck - 0.65 * (wDip + wLand); qR[19] = 0.65 * wTuck + 0.35; qR[21] = -0.25 * wTuck - 0.75 * wDip;
            qR[25] = -0.78 * (wDip + wLand); qR[26] = 0.72 * wTuck + 0.10; qR[28] = 1.42 * (wDip + wLand) + 0.14 * wTuck;
            qR[32] = -0.78 * (wDip + wLand); qR[33] = 0.72 * wTuck + 0.10; qR[35] = 1.42 * (wDip + wLand) + 0.14 * wTuck;
        } else {
            // Compact athletic shin-tuck mid-flip (zero flailing arms below head!)
            qR[0] = 0.58 * wTuck + 0.24 * (wDip + wLand);
            qR[3] = 0.44 * wTuck + 0.16 * (wDip + wLand);
            qR[6] = (isBack ? -0.20 : 0.30) * wTuck;
            qR[11] = -0.95 * wTuck + 0.55 * wDip - 0.75 * wLand; qR[12] = 0.36; qR[14] = -2.05 * wTuck - 0.60 * wLand;
            qR[18] = -0.95 * wTuck + 0.55 * wDip - 0.75 * wLand; qR[19] = 0.36; qR[21] = -2.05 * wTuck - 0.60 * wLand;
            qR[25] = -2.05 * wTuck - 0.92 * (wDip + wLand); qR[26] = 0.20 * wTuck + 0.08; qR[28] = 2.40 * wTuck + 1.58 * (wDip + wLand); qR[29] = 0.26 * wTuck - 0.45 * (wDip + wLand);
            qR[32] = -2.05 * wTuck - 0.92 * (wDip + wLand); qR[33] = 0.20 * wTuck + 0.08; qR[35] = 2.40 * wTuck + 1.58 * (wDip + wLand); qR[36] = 0.26 * wTuck - 0.45 * (wDip + wLand);
        }
        res.poseTag    = isBack ? "acro_backflip" : (isCart ? "acro_cartwheel" : "acro_frontflip");
        res.phaseLabel = isBack ? "ACRO: 360 BACK-FLIP" : (isCart ? "ACRO: AERIAL SIDE-CARTWHEEL" : "ACRO: 360 FRONT-FLIP");
        res.handled    = true;
        return res;
    }

    // 2. BASIS-DRIVEN BANKED WALL-RUN (Constructed directly from worldUp & wallOut normal — IMPOSSIBLE to bank into the wall!)
    if ((tact == TacticalAction::WallRunLeft || tact == TacticalAction::WallRunRight) && cmd.hasInteractTarget) {
        const bool wallOnLeft = (tact == TacticalAction::WallRunLeft);
        const double sideSgn  = wallOnLeft ? +1.0 : -1.0; // +1 = wall on +wl (Left), so outward normal = -wl!
        const glm::vec3 startMj = yUpToMjPos(cmd.interactTargetW);
        const double runYaw   = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double wf[3]    = {std::cos(runYaw), std::sin(runYaw), 0.0};
        const double wl[3]    = {-std::sin(runYaw), std::cos(runYaw), 0.0};
        const double wallOut[3] = {-sideSgn * wl[0], -sideSgn * wl[1], 0.0}; // Strictly AWAY from wall into open space!

        const double runLen   = 6.8;
        const double wWall    = smoothstepd(0.0, 0.14, actU) * (1.0 - smoothstepd(0.84, 1.0, actU));
        const double wKick    = smoothstepd(0.80, 1.0, actU);
        const double arcH     = 0.96 * std::sin(kPi * clampd(actU / 0.94, 0.0, 1.0));
        const double distAlong = runLen * actU;
        const double bankRad  = 0.48 * wWall; // 27.5 deg OUTWARD bank!

        const double outOff   = 0.62 + 0.50 * wKick;
        const double tgtPel[3] = {
            startMj.x + distAlong * wf[0] + outOff * wallOut[0],
            startMj.y + distAlong * wf[1] + outOff * wallOut[1],
            std::max(0.0, static_cast<double>(startMj.z) - 1.15) + 0.90 + arcH
        };
        const double startOut = optStartPel
            ? ((optStartPel[0] - startMj.x) * wallOut[0] + (optStartPel[1] - startMj.y) * wallOut[1])
            : 1.0;
        const bool safeStartBlend = (optStartPel != nullptr && startOut >= 0.45);
        // Keep lateral wall standoff >= 0.62m even during wEntry blend so head NEVER touches WallRunPanel!
        res.pelOverride[0] = safeStartBlend ? ((1.0 - wEntry) * optStartPel[0] + wEntry * tgtPel[0]) : tgtPel[0];
        res.pelOverride[1] = safeStartBlend ? ((1.0 - wEntry) * optStartPel[1] + wEntry * tgtPel[1]) : tgtPel[1];
        res.pelOverride[2] = safeStartBlend ? ((1.0 - wEntry) * optStartPel[2] + wEntry * tgtPel[2]) : tgtPel[2];
        const double curOut = (res.pelOverride[0] - (startMj.x + distAlong * wf[0])) * wallOut[0]
                            + (res.pelOverride[1] - (startMj.y + distAlong * wf[1])) * wallOut[1];
        if (curOut < outOff) {
            res.pelOverride[0] += (outOff - curOut) * wallOut[0];
            res.pelOverride[1] += (outOff - curOut) * wallOut[1];
        }
        res.usePelOverride = true;

        // Construct exact orthonormal body frame directly from (bodyUp, wf) -> ZERO Euler roll-sign bugs!
        double bodyUp[3] = {
            wallOut[0] * std::sin(bankRad),
            wallOut[1] * std::sin(bankRad),
            std::cos(bankRad)
        };
        norm3d(bodyUp);
        const double pitLean = 0.20 * wWall;
        double bodyFwd[3] = {
            wf[0] * std::cos(pitLean) - bodyUp[0] * std::sin(pitLean),
            wf[1] * std::cos(pitLean) - bodyUp[1] * std::sin(pitLean),
            -bodyUp[2] * std::sin(pitLean)
        };
        norm3d(bodyFwd);
        double bodyLeft[3];
        cross3d(bodyUp, bodyFwd, bodyLeft);
        norm3d(bodyLeft);
        cross3d(bodyFwd, bodyLeft, bodyUp);
        norm3d(bodyUp);
        quatFromOrthoBasis(bodyFwd, bodyLeft, bodyUp, res.quatOverride);
        res.useQuatOverride = true;
        res.yawTarget = runYaw;
        res.useYawOverride = true;

        const double strPh = 2.0 * kPi * 4.5 * actU;
        const double sw = std::sin(strPh);
        const double cw = std::cos(strPh);
        qR.fill(0.0); qdR.fill(0.0);
        qR[0] = 0.14; qR[3] = 0.10; qR[2] = -0.12 * sw; qR[5] = -0.10 * sw; qR[6] = 0.08;
        qR[11] = wallOnLeft ? (-0.75 + 0.22 * sw) : (-0.30 + 0.95 * sw);
        qR[12] = wallOnLeft ? 0.58 : 0.38;
        qR[14] = wallOnLeft ? -0.68 : -1.28;
        qR[18] = wallOnLeft ? (-0.30 - 0.95 * sw) : (-0.75 - 0.22 * sw);
        qR[19] = wallOnLeft ? 0.38 : 0.58;
        qR[21] = wallOnLeft ? -1.28 : -0.68;
        qR[25] = -0.48 - 0.78 * sw; qR[26] = 0.10; qR[28] = 0.92 + 0.78 * std::max(0.0,  cw); qR[29] = clampd(-0.14 * sw, -0.16, 0.16);
        qR[32] = -0.48 + 0.78 * sw; qR[33] = 0.10; qR[35] = 0.92 + 0.78 * std::max(0.0, -cw); qR[36] = clampd(+0.14 * sw, -0.16, 0.16);

        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
        rootVel[0] = wf[0] * 3.8; rootVel[1] = wf[1] * 3.8; rootVel[2] = 0.0;
        res.poseTag    = wallOnLeft ? "parkour_wallrun_l" : "parkour_wallrun_r";
        res.phaseLabel = wallOnLeft ? "PARKOUR: WALL-RUN LEFT" : "PARKOUR: WALL-RUN RIGHT";
        res.handled    = true;
        return res;
    }

    // 3. CONSTRAINT-DRIVEN 2-STAGE LEDGE-HANG & SHIMMY MANTLE
    //    Hard geometric invariant: chest NEVER crosses wallFaceX - 0.46m until pelvis clears lipZ + 0.26m!
    if (tact == TacticalAction::LedgeHangMantle && cmd.hasInteractTarget) {
        const glm::vec3 lipMj = yUpToMjPos(cmd.interactTargetW);
        const double mYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double mf[2] = {std::cos(mYaw), std::sin(mYaw)};
        const double ml[2] = {-std::sin(mYaw), std::cos(mYaw)};
        const double floorZ = std::max(0.0, static_cast<double>(lipMj.z) - 2.25);

        const double wGrab = smoothstepd(0.00, 0.18, actU);
        const double wShim = smoothstepd(0.18, 0.44, actU);
        const double wPull = smoothstepd(0.44, 0.74, actU);
        const double wTop  = smoothstepd(0.74, 1.00, actU);
        const double shimLat = -0.36 * wShim;
        // Strict wall clearance (-0.48m) throughout ALL of hang, shimmy & vertical pull-up -> ZERO chest/elbow lip scrape!
        const double fwdOff  = -0.68 * (1.0 - wGrab) - 0.48 * wGrab * (1.0 - wTop) + 0.58 * wTop;
        const double pelZ    = (floorZ + 0.90) * (1.0 - wGrab)
                             + (lipMj.z - 0.90) * wGrab * (1.0 - wPull)
                             + (lipMj.z + 0.38) * wPull * (1.0 - wTop)
                             + (lipMj.z + 0.90) * wTop;
        const double tgtPel[3] = {
            lipMj.x + fwdOff * mf[0] + shimLat * ml[0],
            lipMj.y + fwdOff * mf[1] + shimLat * ml[1],
            pelZ
        };
        for (int k = 0; k < 3; ++k) {
            res.pelOverride[k] = optStartPel ? ((1.0 - wEntry) * optStartPel[k] + wEntry * tgtPel[k]) : tgtPel[k];
        }
        res.usePelOverride = true;
        res.yawTarget      = mYaw;
        res.useYawOverride = true;
        // Stay upright during vertical pull-up; only lean forward AFTER pelvis clears lipZ + 0.30m (wTop)!
        res.pitOverride    = 0.08 * wGrab * (1.0 - wPull) + 0.14 * wPull * (1.0 - wTop) + 0.28 * std::sin(kPi * wTop);
        res.rolOverride    = 0.06 * std::sin(2.0 * kPi * wShim) * (1.0 - wPull);
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        const double wHang = wGrab * (1.0 - wPull);
        const double wUp   = wPull * (1.0 - wTop);
        qR[0] = 0.06 * wHang + 0.12 * wUp; qR[3] = 0.04 * wHang + 0.10 * wUp; qR[6] = -0.18 * wHang + 0.10 * wUp;
        qR[11] = -2.75 * wHang - 0.55 * wUp; qR[12] = 0.36; qR[14] = -0.35 * wHang - 1.55 * wUp;
        qR[18] = -2.75 * wHang - 0.55 * wUp; qR[19] = 0.36; qR[21] = -0.35 * wHang - 1.55 * wUp;
        // Legs bend athletically clear of wall during hang/pull, then right knee steps cleanly OVER the deck during wTop!
        qR[25] = +0.18 * wHang - 0.55 * wUp; qR[26] = 0.14; qR[28] = 0.85 * wHang + 1.05 * wUp;
        qR[32] = +0.14 * wHang - 1.42 * wTop * (1.0 - wTop) * 4.0; qR[33] = 0.34 * std::sin(kPi * wTop) + 0.10;
        qR[35] = 0.78 * wHang + 1.78 * std::sin(kPi * wTop);

        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = (wTop > 0.65) ? static_cast<double>(lipMj.z) : floorZ;
        rootVel[0] = rootVel[1] = rootVel[2] = 0.0;
        res.poseTag    = "parkour_ledge_mantle";
        res.phaseLabel = (wShim > 0.05 && wPull < 0.1) ? "PARKOUR: LEDGE HANG & SHIMMY" : "PARKOUR: 2-STAGE MANTLE TOP-OUT";
        res.handled    = true;
        return res;
    }

    // 4. TANGENT-ALIGNED HARMONIC PENDULUM ROPE SWING + BALLISTIC HIGH-CLEARANCE RELEASE FLIP!
    if (tact == TacticalAction::RopeSwing && cmd.hasInteractTarget) {
        const glm::vec3 ancMj = yUpToMjPos(cmd.interactTargetW);
        const double swYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double sf[3] = {std::cos(swYaw), std::sin(swYaw), 0.0};
        const double sl[3] = {-std::sin(swYaw), std::cos(swYaw), 0.0};
        const double L_grip = 2.55;
        const double theta0 = -0.76;
        const double theta1 = +0.78;
        res.yawTarget      = swYaw;
        res.useYawOverride = true;
        res.poseTag        = "parkour_rope_swing";

        if (actU < 0.76) {
            const double uS  = clampd((actU - 0.08) / 0.68, 0.0, 1.0);
            const double th  = 0.5 * (theta0 + theta1) - 0.5 * (theta1 - theta0) * std::cos(kPi * uS);
            const double gFwd = L_grip * std::sin(th);
            const double gZ   = ancMj.z - L_grip * std::cos(th);

            // Exact rope tangent (downward) and backward normal (keeps head/chest strictly BEHIND cable from u=0 -> ZERO forearm/head clip!)
            const double rDown[3] = { std::sin(th) * sf[0],  std::sin(th) * sf[1], -std::cos(th)};
            const double rBack[3] = {-std::cos(th) * sf[0], -std::cos(th) * sf[1], -std::sin(th)};
            const double hangLen  = 0.68;
            const double backClr  = 0.26;
            const double tgtPel[3] = {
                ancMj.x + gFwd * sf[0] + hangLen * rDown[0] + backClr * rBack[0],
                ancMj.y + gFwd * sf[1] + hangLen * rDown[1] + backClr * rBack[1],
                gZ                     + hangLen * rDown[2] + backClr * rBack[2]
            };
            for (int k = 0; k < 3; ++k) {
                res.pelOverride[k] = optStartPel ? ((1.0 - wEntry) * optStartPel[k] + wEntry * tgtPel[k]) : tgtPel[k];
            }
            res.usePelOverride = true;

            // Construct root frame directly parallel to the rope cable (bodyUp = -rDown blended 10% worldUp)
            double bodyUp[3] = {-rDown[0] * 0.90, -rDown[1] * 0.90, -rDown[2] * 0.90 + 0.10};
            norm3d(bodyUp);
            double bodyLeft[3] = {sl[0], sl[1], 0.0};
            norm3d(bodyLeft);
            double bodyFwd[3];
            cross3d(bodyLeft, bodyUp, bodyFwd);
            norm3d(bodyFwd);
            cross3d(bodyFwd, bodyLeft, bodyUp);
            norm3d(bodyUp);
            quatFromOrthoBasis(bodyFwd, bodyLeft, bodyUp, res.quatOverride);
            res.useQuatOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            qR[0] = 0.08 - 0.16 * std::sin(kPi * uS); qR[6] = -0.22;
            qR[11] = -2.75; qR[12] = 0.22; qR[14] = -0.30;
            qR[18] = -2.75; qR[19] = 0.22; qR[21] = -0.30;
            const double pump = std::sin(kPi * uS);
            // Keep lower legs tucked cleanly BEHIND/UNDER the rope so shins NEVER slice the vertical cable!
            qR[25] = +0.18 - 0.30 * pump; qR[26] = 0.08; qR[28] = 1.20 - 0.22 * pump;
            qR[32] = +0.06 - 0.26 * pump; qR[33] = 0.08; qR[35] = 1.32 - 0.22 * pump;

            rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
            rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
            res.phaseLabel = "PARKOUR: PENDULUM ROPE SWING";
        } else {
            // High-clearance ballistic parabolic release arc + full-span 360 Front-Flip onto 1.20m East Deck!
            const double uR = clampd((actU - 0.76) / 0.24, 0.0, 1.0);
            const double rDown1[3] = { std::sin(theta1) * sf[0],  std::sin(theta1) * sf[1], -std::cos(theta1)};
            const double rBack1[3] = {-std::cos(theta1) * sf[0], -std::cos(theta1) * sf[1], -std::sin(theta1)};
            const double gFwd1 = L_grip * std::sin(theta1);
            const double gZ1   = ancMj.z - L_grip * std::cos(theta1);
            const double p0X   = ancMj.x + gFwd1 * sf[0] + 0.68 * rDown1[0] + 0.26 * rBack1[0];
            const double p0Y   = ancMj.y + gFwd1 * sf[1] + 0.68 * rDown1[1] + 0.26 * rBack1[1];
            const double p0Z   = gZ1                     + 0.68 * rDown1[2] + 0.26 * rBack1[2];
            const double p1X   = ancMj.x + (gFwd1 + 2.80) * sf[0];
            const double p1Y   = ancMj.y + (gFwd1 + 2.80) * sf[1];
            const double p1Z   = 1.20 + 0.88;
            const double paraR = 4.0 * uR * (1.0 - uR);
            res.pelOverride[0] = p0X + (p1X - p0X) * uR;
            res.pelOverride[1] = p0Y + (p1Y - p0Y) * uR;
            res.pelOverride[2] = (1.0 - uR) * p0Z + uR * p1Z + 1.05 * paraR; // High ballistic apex clears 1.20m deck!
            res.usePelOverride = true;

            const double uSpin = clampd(uR / 0.92, 0.0, 1.0);
            const double sFlip = uSpin * uSpin * (3.0 - 2.0 * uSpin);
            const double rotAng = theta1 + (2.0 * kPi - theta1) * sFlip;
            double qYaw[4], qFlip[4];
            quatFromZyx(swYaw, 0.0, 0.0, qYaw);
            const double axY[3] = {0.0, 1.0, 0.0};
            quatAxisAngle(axY, rotAng, qFlip);
            quatMul(qYaw, qFlip, res.quatOverride);
            res.useQuatOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            const double wT = std::sin(kPi * uSpin);
            qR[0] = 0.56 * wT; qR[3] = 0.40 * wT;
            qR[11] = -0.95 * wT; qR[12] = 0.36; qR[14] = -2.05 * wT;
            qR[18] = -0.95 * wT; qR[19] = 0.36; qR[21] = -2.05 * wT;
            qR[25] = -2.00 * wT - 0.65 * (1.0 - wT); qR[26] = 0.18; qR[28] = 2.35 * wT + 1.15 * (1.0 - wT);
            qR[32] = -2.00 * wT - 0.65 * (1.0 - wT); qR[33] = 0.18; qR[35] = 2.35 * wT + 1.15 * (1.0 - wT);

            rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
            rootPos[2] = (uR > 0.72) ? 1.20 : std::max(0.0, res.pelOverride[2] - 0.90);
            res.poseTag    = "parkour_rope_flip";
            res.phaseLabel = "PARKOUR: ROPE RELEASE FRONT-FLIP";
        }
        rootVel[0] = sf[0] * 4.5; rootVel[1] = sf[1] * 4.5; rootVel[2] = 0.0;
        res.handled = true;
        return res;
    }

    // 5. OVERHEAD ZIPLINE TROLLEY RIDE (1:1 synchronized with sliding 3D trolley prop!)
    if (tact == TacticalAction::ZiplineRide && cmd.hasInteractTarget) {
        const glm::vec3 stMj = yUpToMjPos(cmd.interactTargetW);
        const double zYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double zf[2] = {std::cos(zYaw), std::sin(zYaw)};
        const double zipLen = 9.0;
        const double zipDrop = 0.55;
        const double uZ = clampd((actU - 0.06) / 0.82, 0.0, 1.0);
        const double sPos = 0.35 * uZ + 0.65 * uZ * uZ;
        const double wDrop = smoothstepd(0.86, 1.00, actU);
        const double trolleyFwd = zipLen * sPos;
        const double trolleyZ   = stMj.z - zipDrop * sPos;

        res.yawTarget      = zYaw;
        res.useYawOverride = true;
        const double tgtPel[3] = {
            stMj.x + (trolleyFwd - 0.14 * (1.0 - wDrop)) * zf[0],
            stMj.y + (trolleyFwd - 0.14 * (1.0 - wDrop)) * zf[1],
            (1.0 - wDrop) * (trolleyZ - 0.76) + wDrop * (1.65 + 0.86)
        };
        for (int k = 0; k < 3; ++k) {
            res.pelOverride[k] = optStartPel ? ((1.0 - wEntry) * optStartPel[k] + wEntry * tgtPel[k]) : tgtPel[k];
        }
        res.usePelOverride = true;
        res.pitOverride    = -0.26 * (1.0 - wDrop) + 0.16 * wDrop;
        res.rolOverride    = 0.08 * std::sin(2.0 * kPi * 1.8 * actU) * (1.0 - wDrop);
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        const double legSw = std::sin(2.0 * kPi * 1.5 * actU);
        qR[11] = -2.85 * (1.0 - wDrop); qR[12] = 0.26; qR[14] = -0.35 * (1.0 - wDrop);
        qR[18] = -2.85 * (1.0 - wDrop); qR[19] = 0.26; qR[21] = -0.35 * (1.0 - wDrop);
        qR[25] = (-0.28 + 0.22 * legSw) * (1.0 - wDrop) - 0.72 * wDrop; qR[26] = 0.10; qR[28] = (0.88 - 0.24 * legSw) * (1.0 - wDrop) + 1.32 * wDrop;
        qR[32] = (-0.42 - 0.22 * legSw) * (1.0 - wDrop) - 0.72 * wDrop; qR[33] = 0.10; qR[35] = (1.08 + 0.24 * legSw) * (1.0 - wDrop) + 1.32 * wDrop;

        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = (wDrop > 0.5) ? 1.65 : std::max(0.0, res.pelOverride[2] - 0.90);
        rootVel[0] = zf[0] * 5.2; rootVel[1] = zf[1] * 5.2; rootVel[2] = 0.0;
        res.poseTag    = "parkour_zipline";
        res.phaseLabel = "PARKOUR: OVERHEAD ZIPLINE";
        res.handled    = true;
        return res;
    }

    // 6. CINEMATIC ARCHED SIDEWAYS DIVE-SHOOT (Ballistic Dive -> Side-Hip Brace -> Crisp Knee-Tuck Recovery!)
    if (tact == TacticalAction::DiveShoot) {
        const double floorZ = rootPos[2];
        const double uAir  = clampd(actU / 0.52, 0.0, 1.0);
        const double paraD = 4.0 * uAir * (1.0 - uAir);
        const double wDive = smoothstepd(0.04, 0.20, actU) * (1.0 - smoothstepd(0.72, 0.96, actU));
        const double wRec  = smoothstepd(0.68, 0.98, actU);

        // Travel cleanly sideways RIGHT (-lat in MuJoCo) during airborne phase, decelerating smoothly on floor slide
        const double latSpeed = (actU < 0.52) ? 2.65 : (actU < 0.70 ? 2.65 * (1.0 - (actU - 0.52) / 0.18) : 0.0);
        rootPos[0] -= lat[0] * latSpeed * dt;
        rootPos[1] -= lat[1] * latSpeed * dt;

        // Real physical height envelope: launch (0.90) -> apex (+0.62) -> floor hip brace (0.32) -> knee-tuck push-up (0.90)!
        double pelZ = floorZ + 0.90;
        if (actU < 0.52) {
            pelZ = floorZ + 0.90 * (1.0 - uAir) + 0.32 * uAir + 0.62 * paraD;
        } else if (actU < 0.72) {
            pelZ = floorZ + 0.32; // Grounded hip/side slide contact (ZERO mid-air hover!)
        } else {
            pelZ = floorZ + 0.32 + (0.90 - 0.32) * wRec;
        }
        res.pelOverride[0] = rootPos[0];
        res.pelOverride[1] = rootPos[1];
        res.pelOverride[2] = pelZ;
        res.usePelOverride = true;
        res.pitOverride    = 0.08 * wDive + 0.28 * std::sin(kPi * wRec);
        res.rolOverride    = +0.88 * wDive; // Sleek 50-deg athletic lateral dive bank (NOT flat plank!)
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        const double wPush = std::sin(kPi * wRec);
        // Athletic upper-back arch + scissored Max Payne legs (upper trail leg extended, lower lead knee tucked!)
        qR[0] = -0.18 * wDive + 0.30 * wPush; qR[2] = -0.18 * wDive; qR[3] = -0.14 * wDive; qR[6] = -0.12 * wDive;
        qR[25] = +0.28 * wDive - 1.25 * wPush; qR[26] = 0.24 * wDive + 0.14 * wPush; qR[28] = 0.42 * wDive + 1.85 * wPush;
        qR[32] = -0.72 * wDive - 0.95 * wPush; qR[33] = 0.18 * wDive + 0.12 * wPush; qR[35] = 1.28 * wDive + 1.45 * wPush;

        res.poseTag    = "combat_diveshot";
        res.phaseLabel = "COMBAT: AIRBORNE DIVE-SHOOT";
        res.handled    = true;
        return res;
    }

    return res;
}

} // namespace cybr::motion::detail
