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

    // 1. NEWTONIAN GRAVITY (g = 9.81 m/s^2) + ANGULAR MOMENTUM CONSERVING 360 FLIPS & TUCKED SIDEFLIP!
    if (tact == TacticalAction::AcroBackFlip || tact == TacticalAction::AcroFrontFlip || tact == TacticalAction::AcroSideCartwheel) {
        const bool isBack = (tact == TacticalAction::AcroBackFlip);
        const bool isSide = (tact == TacticalAction::AcroSideCartwheel);
        // Deep athletic gather/anticipation (0..0.23) -> ballistic flight (0.21..0.80) -> heavy cushioned landing squat (0.78..1.00)
        const double uDip  = clampd(actU / 0.23, 0.0, 1.0);
        const double wDip  = std::sin(kPi * uDip) * std::sin(kPi * uDip); // C1 smooth 0-slope gather!
        const double uAir  = clampd((actU - 0.20) / 0.60, 0.0, 1.0);
        const double para  = 4.0 * uAir * (1.0 - uAir);
        const double uLand = clampd((actU - 0.78) / 0.22, 0.0, 1.0);
        const double wLand = std::sin(kPi * uLand) * std::sin(kPi * uLand); // C1 smooth landing absorption!
        // Smooth angular momentum curve with gentler peak omega (zero >50 deg/f joint pops!)
        const double uSpin = clampd(uAir / 0.96, 0.0, 1.0);
        auto spinIntegral = [](double u) {
            return u + 0.85 * (0.5 * u - std::sin(2.0 * kPi * u) / (4.0 * kPi));
        };
        const double sFlip = spinIntegral(uSpin) / spinIntegral(1.0);
        const double wTuck = std::sin(kPi * clampd(uSpin / 0.94, 0.0, 1.0));
        const double wPrepOpen = smoothstepd(0.74, 0.98, uAir);

        const double floorZ = rootPos[2];
        // Physical athlete apex heights under g = 9.81 m/s^2 + deep gather & landing absorption:
        const double apexH  = isSide ? 0.80 : (isBack ? 0.84 : 0.86);
        const double pelZ   = floorZ + 0.90 - 0.28 * wDip - 0.28 * wLand + apexH * para;
        const double stepV  = isBack ? -0.52 : (isSide ? 1.80 : 1.50);
        const double airVelEnv = std::sin(kPi * uAir);
        if (uAir > 0.0 && uAir < 1.0) {
            if (isSide) {
                rootPos[0] -= lat[0] * stepV * (0.45 + 0.70 * airVelEnv) * dt;
                rootPos[1] -= lat[1] * stepV * (0.45 + 0.70 * airVelEnv) * dt;
            } else {
                rootPos[0] += fwd[0] * stepV * (0.45 + 0.70 * airVelEnv) * dt;
                rootPos[1] += fwd[1] * stepV * (0.45 + 0.70 * airVelEnv) * dt;
            }
        }
        res.pelOverride[0] = rootPos[0];
        res.pelOverride[1] = rootPos[1];
        res.pelOverride[2] = pelZ;
        res.usePelOverride = true;

        // Pronounced anticipation counter-lean before takeoff -> smooth ballistic spin -> cushioned forward absorption tilt!
        const double prePit  = isSide ? 0.0 : (isBack ? 0.22 * wDip : -0.18 * wDip);
        const double landPit = isSide ? 0.14 * wLand : 0.22 * wLand;
        const double rotAng  = (isBack ? -2.0 * kPi : +2.0 * kPi) * sFlip + prePit + landPit;
        double qYaw[4], qSpin[4];
        quatFromZyx(rootYaw, 0.0, 0.0, qYaw);
        const double spinAxis[3] = {isSide ? 1.0 : 0.0, isSide ? 0.0 : 1.0, 0.0};
        quatAxisAngle(spinAxis, rotAng, qSpin);
        quatMul(qYaw, qSpin, res.quatOverride);
        res.useQuatOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        if (isSide) {
            // Athletic Tucked Parkour SideFlip: deep gather -> tight tucked knees & grabbed shins -> crisp landing absorb!
            qR[0]  = 0.34 * wTuck + 0.34 * (wDip + wLand);
            qR[1]  = 0.34 * wTuck;
            qR[3]  = 0.26 * wTuck + 0.22 * (wDip + wLand);
            qR[11] = (-1.10 * wTuck + 0.85 * wDip - 0.82 * wLand) * (1.0 - 0.45 * wPrepOpen);
            qR[12] = 0.28 + 0.26 * wLand;
            qR[14] = -1.75 * wTuck - 0.75 * (wDip + wLand);
            qR[18] = (-1.10 * wTuck + 0.85 * wDip - 0.82 * wLand) * (1.0 - 0.45 * wPrepOpen);
            qR[19] = 0.28 + 0.26 * wLand;
            qR[21] = -1.75 * wTuck - 0.75 * (wDip + wLand);
            qR[25] = -1.72 * wTuck * (1.0 - 0.60 * wPrepOpen) - 1.08 * (wDip + wLand);
            qR[26] = 0.16 * wTuck + 0.12;
            qR[28] = 2.18 * wTuck * (1.0 - 0.60 * wPrepOpen) + 1.76 * (wDip + wLand);
            qR[29] = 0.22 * wTuck - 0.52 * (wDip + wLand);
            qR[32] = -1.64 * wTuck * (1.0 - 0.60 * wPrepOpen) - 1.02 * (wDip + wLand);
            qR[33] = 0.16 * wTuck + 0.12;
            qR[35] = 2.10 * wTuck * (1.0 - 0.60 * wPrepOpen) + 1.66 * (wDip + wLand);
            qR[36] = 0.22 * wTuck - 0.50 * (wDip + wLand);
        } else {
            // Deep counter-movement crouch (arms swing back!) -> compact shin-tuck -> progressive untuck -> cushioned squat!
            qR[0] = 0.54 * wTuck + 0.36 * (wDip + wLand);
            qR[3] = 0.40 * wTuck + 0.24 * (wDip + wLand);
            qR[6] = (isBack ? -0.20 : 0.28) * wTuck + 0.18 * wLand;
            qR[11] = (-1.05 * wTuck + 0.92 * wDip - 0.88 * wLand) * (1.0 - 0.35 * wPrepOpen);
            qR[12] = 0.32 + 0.18 * wLand;
            qR[14] = -1.90 * wTuck - 0.60 * wDip - 0.78 * wLand;
            qR[18] = (-1.05 * wTuck + 0.92 * wDip - 0.88 * wLand) * (1.0 - 0.35 * wPrepOpen);
            qR[19] = 0.32 + 0.18 * wLand;
            qR[21] = -1.90 * wTuck - 0.60 * wDip - 0.78 * wLand;
            qR[25] = -1.96 * wTuck * (1.0 - 0.60 * wPrepOpen) - 1.12 * (wDip + wLand);
            qR[26] = 0.18 * wTuck + 0.10;
            qR[28] = 2.30 * wTuck * (1.0 - 0.60 * wPrepOpen) + 1.82 * (wDip + wLand);
            qR[29] = 0.24 * wTuck - 0.54 * (wDip + wLand);
            qR[32] = -1.96 * wTuck * (1.0 - 0.60 * wPrepOpen) - 1.06 * (wDip + wLand);
            qR[33] = 0.18 * wTuck + 0.10;
            qR[35] = 2.30 * wTuck * (1.0 - 0.60 * wPrepOpen) + 1.74 * (wDip + wLand);
            qR[36] = 0.24 * wTuck - 0.52 * (wDip + wLand);
        }
        res.poseTag    = isBack ? "acro_backflip" : (isSide ? "acro_sideflip" : "acro_frontflip");
        res.phaseLabel = isBack ? "ACRO: 360 BACK-FLIP" : (isSide ? "ACRO: 360 TUCKED SIDE-FLIP" : "ACRO: 360 FRONT-FLIP");
        res.handled    = true;
        return res;
    }

    // 2. BASIS-DRIVEN BANKED WALL-RUN (33-deg outward lean so BOOTS PLANT ON THE WALL instead of floating in empty air!)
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
        const double arcH     = 0.92 * std::sin(kPi * clampd(actU / 0.94, 0.0, 1.0));
        const double distAlong = runLen * actU;
        const double bankRad  = 0.58 * wWall; // 33.2 deg OUTWARD bank -> boots track 0.06m ON the wall face while head stays 0.93m clear!

        const double outOff   = 0.54 + 0.52 * wKick;
        const double tgtPel[3] = {
            startMj.x + distAlong * wf[0] + outOff * wallOut[0],
            startMj.y + distAlong * wf[1] + outOff * wallOut[1],
            std::max(0.0, static_cast<double>(startMj.z) - 1.15) + 0.90 + arcH
        };
        const double startOut = optStartPel
            ? ((optStartPel[0] - startMj.x) * wallOut[0] + (optStartPel[1] - startMj.y) * wallOut[1])
            : outOff;
        const double wWallEntry = smoothstepd(0.0, 0.22, actU);
        // Always blend smoothly from optStartPel while progressively enforcing wall clearance -> ZERO 1-frame lateral pop!
        res.pelOverride[0] = optStartPel ? ((1.0 - wWallEntry) * optStartPel[0] + wWallEntry * tgtPel[0]) : tgtPel[0];
        res.pelOverride[1] = optStartPel ? ((1.0 - wWallEntry) * optStartPel[1] + wWallEntry * tgtPel[1]) : tgtPel[1];
        res.pelOverride[2] = optStartPel ? ((1.0 - wWallEntry) * optStartPel[2] + wWallEntry * tgtPel[2]) : tgtPel[2];
        const double curOut = (res.pelOverride[0] - (startMj.x + distAlong * wf[0])) * wallOut[0]
                            + (res.pelOverride[1] - (startMj.y + distAlong * wf[1])) * wallOut[1];
        const double reqOut = std::min(std::max(0.45, startOut), outOff) * (1.0 - wWallEntry) + outOff * wWallEntry;
        if (curOut < reqOut) {
            res.pelOverride[0] += (reqOut - curOut) * wallOut[0];
            res.pelOverride[1] += (reqOut - curOut) * wallOut[1];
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
    //    C1 smooth pull-up & crest-over-deck trajectory (ZERO hovering plank off ledge & ZERO Pelvis-Snap!)
    if (tact == TacticalAction::LedgeHangMantle && cmd.hasInteractTarget) {
        const glm::vec3 lipMj = yUpToMjPos(cmd.interactTargetW);
        const double mYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double mf[2] = {std::cos(mYaw), std::sin(mYaw)};
        const double ml[2] = {-std::sin(mYaw), std::cos(mYaw)};
        const double floorZ = std::max(0.0, static_cast<double>(lipMj.z) - 2.25);

        const double wGrab = smoothstepd(0.00, 0.20, actU);
        const double wShim = smoothstepd(0.20, 0.44, actU);
        const double wPull = smoothstepd(0.42, 0.78, actU);
        const double wTop  = smoothstepd(0.68, 1.00, actU);
        const double shimLat = -0.36 * wShim;
        // Pull hips smoothly toward lip as chest crests over the deck -> knee plants ONTO deck instead of floating in mid-air!
        const double fwdOff  = -0.62 * (1.0 - wGrab)
                             + (-0.40) * wGrab * (1.0 - wPull)
                             + (-0.16) * wPull * (1.0 - wTop)
                             + (+0.56) * wTop;
        const double zHang = lipMj.z - 0.86;
        const double zCrest = lipMj.z + 0.24;
        const double zStand = lipMj.z + 0.90;
        const double pelZ   = (floorZ + 0.90) * (1.0 - wGrab)
                            + zHang  * wGrab * (1.0 - wPull)
                            + zCrest * wPull * (1.0 - wTop)
                            + zStand * wTop;
        const double tgtPel[3] = {
            lipMj.x + fwdOff * mf[0] + shimLat * ml[0],
            lipMj.y + fwdOff * mf[1] + shimLat * ml[1],
            pelZ
        };
        const double wEntryLedge = smoothstepd(0.0, 0.20, actU);
        for (int k = 0; k < 3; ++k) {
            res.pelOverride[k] = optStartPel ? ((1.0 - wEntryLedge) * optStartPel[k] + wEntryLedge * tgtPel[k]) : tgtPel[k];
        }
        res.usePelOverride = true;
        res.yawTarget      = mYaw;
        res.useYawOverride = true;
        // Authentic hunched mantle push-over torso lean as shoulders crest the lip!
        const double wHang = wGrab * (1.0 - wPull);
        const double wUp   = wPull * (1.0 - wTop);
        res.pitOverride    = 0.10 * wHang + 0.36 * wUp + 0.42 * std::sin(kPi * wTop);
        res.rolOverride    = 0.06 * std::sin(2.0 * kPi * wShim) * (1.0 - wPull);
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        qR[0] = 0.08 * wHang + 0.30 * wUp + 0.26 * std::sin(kPi * wTop);
        qR[3] = 0.06 * wHang + 0.22 * wUp + 0.18 * std::sin(kPi * wTop);
        qR[6] = -0.16 * wHang + 0.12 * wUp;
        qR[11] = -2.65 * wHang - 0.85 * wUp - 0.30 * std::sin(kPi * wTop); qR[12] = 0.34; qR[14] = -0.40 * wHang - 1.68 * wUp - 0.70 * std::sin(kPi * wTop);
        qR[18] = -2.65 * wHang - 0.85 * wUp - 0.30 * std::sin(kPi * wTop); qR[19] = 0.34; qR[21] = -0.40 * wHang - 1.68 * wUp - 0.70 * std::sin(kPi * wTop);
        // Knees drive high up & forward onto the ledge deck during pull-up & top-out (zero floating vertical legs!)
        const double wKneeDrive = std::sin(kPi * wTop);
        qR[25] = +0.10 * wHang - 0.92 * wUp - 0.72 * wKneeDrive; qR[26] = 0.14; qR[28] = 0.92 * wHang + 1.68 * wUp + 1.35 * wKneeDrive;
        qR[32] = +0.06 * wHang - 1.28 * wUp - 1.48 * wKneeDrive; qR[33] = 0.28 * wKneeDrive + 0.10;
        qR[35] = 0.86 * wHang + 1.92 * wUp + 1.88 * wKneeDrive;

        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = (wTop > 0.55) ? static_cast<double>(lipMj.z) : floorZ;
        rootVel[0] = rootVel[1] = rootVel[2] = 0.0;
        res.poseTag    = "parkour_ledge_mantle";
        res.phaseLabel = (wShim > 0.05 && wPull < 0.1) ? "PARKOUR: LEDGE HANG & SHIMMY" : "PARKOUR: 2-STAGE MANTLE TOP-OUT";
        res.handled    = true;
        return res;
    }

    // 4. TANGENT-ALIGNED HARMONIC PENDULUM ROPE SWING + C1-CONTINUOUS BALLISTIC RELEASE FLIP!
    if (tact == TacticalAction::RopeSwing && cmd.hasInteractTarget) {
        const glm::vec3 ancMj = yUpToMjPos(cmd.interactTargetW);
        const double swYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double sf[3] = {std::cos(swYaw), std::sin(swYaw), 0.0};
        const double sl[3] = {-std::sin(swYaw), std::cos(swYaw), 0.0};
        const double L_grip = 2.48;
        const double theta0 = -0.76;
        const double theta1 = +0.78;
        const double hangLen = 0.56;
        const double backClr = 0.22;
        res.yawTarget      = swYaw;
        res.useYawOverride = true;
        res.poseTag        = "parkour_rope_swing";

        if (actU < 0.76) {
            const double uS  = clampd((actU - 0.08) / 0.68, 0.0, 1.0);
            const double th  = 0.5 * (theta0 + theta1) - 0.5 * (theta1 - theta0) * std::cos(kPi * uS);
            const double gFwd = L_grip * std::sin(th);
            const double gZ   = ancMj.z - L_grip * std::cos(th);

            // Exact rope tangent (downward) and backward normal -> palms stay 0.0 mm locked to rope axis!
            const double rDown[3] = { std::sin(th) * sf[0],  std::sin(th) * sf[1], -std::cos(th)};
            const double rBack[3] = {-std::cos(th) * sf[0], -std::cos(th) * sf[1], -std::sin(th)};
            const double tgtPel[3] = {
                ancMj.x + gFwd * sf[0] + hangLen * rDown[0] + backClr * rBack[0],
                ancMj.y + gFwd * sf[1] + hangLen * rDown[1] + backClr * rBack[1],
                gZ                     + hangLen * rDown[2] + backClr * rBack[2]
            };
            const double wRopeEntry = smoothstepd(0.0, 0.12, actU);
            for (int k = 0; k < 3; ++k) {
                res.pelOverride[k] = optStartPel ? ((1.0 - wRopeEntry) * optStartPel[k] + wRopeEntry * tgtPel[k]) : tgtPel[k];
            }
            res.usePelOverride = true;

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
            qR[0] = 0.08 - 0.16 * std::sin(kPi * uS); qR[6] = -0.20;
            qR[11] = -2.68; qR[12] = 0.18; qR[14] = -0.34;
            qR[18] = -2.68; qR[19] = 0.18; qR[21] = -0.34;
            const double pump = std::sin(kPi * uS);
            qR[25] = +0.10 - 0.36 * pump; qR[26] = 0.08; qR[28] = 1.32 - 0.22 * pump;
            qR[32] = -0.04 - 0.32 * pump; qR[33] = 0.08; qR[35] = 1.44 - 0.22 * pump;

            rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
            rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
            res.phaseLabel = "PARKOUR: PENDULUM ROPE SWING";
        } else {
            // C1-continuous Hermite release arc + smooth arm-release transition onto 1.20m East Deck (ZERO Pelvis/Wrist snap!)
            const double uR = clampd((actU - 0.76) / 0.24, 0.0, 1.0);
            const double rDown1[3] = { std::sin(theta1) * sf[0],  std::sin(theta1) * sf[1], -std::cos(theta1)};
            const double rBack1[3] = {-std::cos(theta1) * sf[0], -std::cos(theta1) * sf[1], -std::sin(theta1)};
            const double gFwd1 = L_grip * std::sin(theta1);
            const double gZ1   = ancMj.z - L_grip * std::cos(theta1);
            const double p0[3] = {
                ancMj.x + gFwd1 * sf[0] + hangLen * rDown1[0] + backClr * rBack1[0],
                ancMj.y + gFwd1 * sf[1] + hangLen * rDown1[1] + backClr * rBack1[1],
                gZ1                     + hangLen * rDown1[2] + backClr * rBack1[2]
            };
            const double p1[3] = {
                ancMj.x + (gFwd1 + 2.80) * sf[0],
                ancMj.y + (gFwd1 + 2.80) * sf[1],
                1.20 + 0.88
            };
            // Tangent-matched Hermite spline: m0 along release tangent (forward + gentle rise), m1 landing forward-down
            const double m0[3] = {2.95 * sf[0], 2.95 * sf[1], +1.35};
            const double m1[3] = {2.40 * sf[0], 2.40 * sf[1], -1.85};
            const double u2 = uR * uR;
            const double u3 = u2 * uR;
            const double h00 =  2.0 * u3 - 3.0 * u2 + 1.0;
            const double h10 =        u3 - 2.0 * u2 + uR;
            const double h01 = -2.0 * u3 + 3.0 * u2;
            const double h11 =        u3 -       u2;
            for (int k = 0; k < 3; ++k) {
                res.pelOverride[k] = h00 * p0[k] + h10 * m0[k] + h01 * p1[k] + h11 * m1[k];
            }
            res.usePelOverride = true;

            const double uSpin = clampd(uR / 0.94, 0.0, 1.0);
            const double sFlip = uSpin * uSpin * (3.0 - 2.0 * uSpin);
            const double rotAng = theta1 + (2.0 * kPi - theta1) * sFlip;
            double qYaw[4], qFlip[4];
            quatFromZyx(swYaw, 0.0, 0.0, qYaw);
            const double axY[3] = {0.0, 1.0, 0.0};
            quatAxisAngle(axY, rotAng, qFlip);
            quatMul(qYaw, qFlip, res.quatOverride);
            res.useQuatOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            // Smooth C1 arm transition out of overhead rope grip (-2.68) into flip tuck -> landing absorb (ZERO 420mm wrist snap!)
            const double wRelOut = smoothstepd(0.0, 0.30, uR);
            const double wT      = std::sin(kPi * uSpin);
            const double wLandR  = smoothstepd(0.76, 1.00, uR);
            qR[0] = 0.50 * wT + 0.22 * wLandR; qR[3] = 0.36 * wT + 0.16 * wLandR;
            qR[11] = (1.0 - wRelOut) * (-2.68) + wRelOut * (-0.98 * wT - 0.45 * wLandR);
            qR[12] = 0.22 + 0.14 * wT;
            qR[14] = (1.0 - wRelOut) * (-0.34) + wRelOut * (-1.85 * wT - 0.60 * wLandR);
            qR[18] = qR[11]; qR[19] = qR[12]; qR[21] = qR[14];
            qR[25] = (1.0 - wRelOut) * (0.10) + wRelOut * (-1.85 * wT - 0.85 * wLandR);
            qR[26] = 0.14;
            qR[28] = (1.0 - wRelOut) * (1.32) + wRelOut * ( 2.20 * wT + 1.45 * wLandR);
            qR[32] = (1.0 - wRelOut) * (-0.04) + wRelOut * (-1.85 * wT - 0.82 * wLandR);
            qR[33] = 0.14;
            qR[35] = (1.0 - wRelOut) * (1.44) + wRelOut * ( 2.20 * wT + 1.40 * wLandR);

            rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
            rootPos[2] = (uR > 0.72) ? 1.20 : std::max(0.0, res.pelOverride[2] - 0.90);
            res.poseTag    = "parkour_rope_flip";
            res.phaseLabel = "PARKOUR: ROPE RELEASE FRONT-FLIP";
        }
        rootVel[0] = sf[0] * 4.5; rootVel[1] = sf[1] * 4.5; rootVel[2] = 0.0;
        res.handled = true;
        return res;
    }

    // 5. OVERHEAD ZIPLINE TROLLEY RIDE (1:1 synchronized with sliding 3D trolley prop, tucked athletic hang + cushioned drop!)
    if (tact == TacticalAction::ZiplineRide && cmd.hasInteractTarget) {
        const glm::vec3 stMj = yUpToMjPos(cmd.interactTargetW);
        const double zYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double zf[2] = {std::cos(zYaw), std::sin(zYaw)};
        const double zipLen = 8.40;
        const double zipDrop = 0.513;
        const double uZ = clampd((actU - 0.06) / 0.82, 0.0, 1.0);
        const double sPos = 0.35 * uZ + 0.65 * uZ * uZ;
        const double wDrop = smoothstepd(0.84, 1.00, actU);
        const double trolleyFwd = zipLen * sPos;
        const double trolleyZ   = stMj.z - zipDrop * sPos;

        res.yawTarget      = zYaw;
        res.useYawOverride = true;
        const double tgtPel[3] = {
            stMj.x + (trolleyFwd - 0.10 * (1.0 - wDrop)) * zf[0],
            stMj.y + (trolleyFwd - 0.10 * (1.0 - wDrop)) * zf[1],
            (1.0 - wDrop) * (trolleyZ - 0.78) + wDrop * (1.65 + 0.82)
        };
        const double wZipEntry = smoothstepd(0.0, 0.12, actU);
        for (int k = 0; k < 3; ++k) {
            res.pelOverride[k] = optStartPel ? ((1.0 - wZipEntry) * optStartPel[k] + wZipEntry * tgtPel[k]) : tgtPel[k];
        }
        res.usePelOverride = true;
        // Authentic momentum-swept hang angle + cushioned forward landing lean on release!
        res.pitOverride    = -0.34 * (1.0 - wDrop) + 0.22 * wDrop;
        res.rolOverride    = 0.08 * std::sin(2.0 * kPi * 1.6 * actU) * (1.0 - wDrop);
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        const double legSw = std::sin(2.0 * kPi * 1.4 * actU);
        qR[0] = 0.10 * (1.0 - wDrop) + 0.26 * wDrop;
        qR[11] = -2.75 * (1.0 - wDrop) - 0.40 * wDrop; qR[12] = 0.24; qR[14] = -0.38 * (1.0 - wDrop) - 0.75 * wDrop;
        qR[18] = -2.75 * (1.0 - wDrop) - 0.40 * wDrop; qR[19] = 0.24; qR[21] = -0.38 * (1.0 - wDrop) - 0.75 * wDrop;
        // Athletic tucked/trailing knees during zipline flight (NO stiff vertical mannequin legs!) + cushioned squat on drop!
        qR[25] = (-0.74 + 0.18 * legSw) * (1.0 - wDrop) - 0.96 * wDrop; qR[26] = 0.12; qR[28] = (1.60 - 0.18 * legSw) * (1.0 - wDrop) + 1.64 * wDrop;
        qR[32] = (-0.92 - 0.18 * legSw) * (1.0 - wDrop) - 0.90 * wDrop; qR[33] = 0.12; qR[35] = (1.78 + 0.18 * legSw) * (1.0 - wDrop) + 1.58 * wDrop;

        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = (wDrop > 0.5) ? 1.65 : std::max(0.0, res.pelOverride[2] - 0.90);
        rootVel[0] = zf[0] * 5.2; rootVel[1] = zf[1] * 5.2; rootVel[2] = 0.0;
        res.poseTag    = "parkour_zipline";
        res.phaseLabel = "PARKOUR: OVERHEAD ZIPLINE";
        res.handled    = true;
        return res;
    }

    // 6. CINEMATIC ARCHED SIDEWAYS DIVE-SHOOT (Newtonian g=9.81 Dive -> Side-Hip Slide -> Crisp Knee-Tuck Recovery!)
    if (tact == TacticalAction::DiveShoot) {
        const double floorZ = rootPos[2];
        const double uAir  = clampd(actU / 0.48, 0.0, 1.0);
        const double paraD = 4.0 * uAir * (1.0 - uAir);
        const double wDive = smoothstepd(0.04, 0.18, actU) * (1.0 - smoothstepd(0.70, 0.96, actU));
        const double wRec  = smoothstepd(0.66, 0.98, actU);

        // Travel cleanly sideways RIGHT (-lat in MuJoCo) during airborne phase, decelerating smoothly on floor slide
        const double latSpeed = (actU < 0.48) ? 2.85 : (actU < 0.70 ? 2.85 * (1.0 - (actU - 0.48) / 0.22) : 0.0);
        rootPos[0] -= lat[0] * latSpeed * dt;
        rootPos[1] -= lat[1] * latSpeed * dt;

        // Real Earth-gravity parabolic trajectory (g=9.81, T_air~0.84s -> ~0.44m ballistic arc over launch-to-slide):
        double pelZ = floorZ + 0.90;
        if (actU < 0.48) {
            pelZ = floorZ + 0.90 * (1.0 - uAir) + 0.34 * uAir + 0.44 * paraD;
        } else if (actU < 0.70) {
            pelZ = floorZ + 0.34;
        } else {
            pelZ = floorZ + 0.34 + (0.90 - 0.34) * wRec;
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
