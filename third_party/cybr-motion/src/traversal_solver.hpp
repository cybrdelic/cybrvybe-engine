#pragma once

#include "motion_internal.hpp"
#include <cybr_motion/flip_arc.hpp>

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

    // 1. TRUE EARTH-GRAVITY (g = 9.81 m/s^2) + ANGULAR-MOMENTUM CONSERVING (w = L / I(t)) 360 FLIPS!
    if (tact == TacticalAction::AcroBackFlip || tact == TacticalAction::AcroFrontFlip || tact == TacticalAction::AcroSideCartwheel) {
        const bool isBack = (tact == TacticalAction::AcroBackFlip);
        const bool isSide = (tact == TacticalAction::AcroSideCartwheel);
        // Counter-movement gather (0..0.18) -> EXACT Earth-gravity (g=9.81 m/s^2) flight (0.18..0.78, T_air=0.81s, H=0.81m) -> C1 eccentric landing absorb (0.78..1.00)!
        const double uDip  = clampd(actU / 0.18, 0.0, 1.0);
        // C1 takeoff dip: deep squat at uDip=0.55 then explosive upward push reaching positive vz right at uDip=1.0!
        const double wDip  = std::sin(kPi * uDip) * std::sin(kPi * uDip) * (1.0 - 0.25 * uDip);
        const double uAir  = clampd((actU - 0.18) / 0.60, 0.0, 1.0);
        // True Newtonian ballistic parabola: z(t) = z0 + v_z0*t - 0.5*9.81*t^2 -> exact 4*H*u*(1-u) with H = 0.125 * 9.81 * (0.81)^2 = 0.805m!
        const double para  = 4.0 * uAir * (1.0 - uAir);
        // C1 eccentric landing shock absorption: non-zero initial downward slope matches impact velocity seamlessly (no brick-wall pause!)
        const double uLand = clampd((actU - 0.78) / 0.22, 0.0, 1.0);
        const double wLand = 6.75 * uLand * (1.0 - uLand) * (1.0 - uLand); // peak = 1.0 at uLand=1/3, initial slope = +6.75 -> absorbs -3.97 m/s!

        // Real Conservation of Angular Momentum: w(u) = L / I(u)
        // Extended "set" at launch (I=1.0, slow spin) -> tight shin-tuck (I=0.30, 3.3x fast snap spin!) -> untuck braking before impact (I=0.95)!
        const double uSpin = uAir;
        const double wTuck = smoothstepd(0.08, 0.26, uSpin) * (1.0 - smoothstepd(0.68, 0.94, uSpin));
        const double wPrepOpen = smoothstepd(0.68, 0.98, uAir);
        // Analytical integral of omega(u) = 1.0 + 2.3 * sin^2(pi * u) normalized to exact 2*pi rotation!
        auto angMomIntegral = [](double u) {
            return 2.15 * u - (2.30 / (4.0 * kPi)) * std::sin(2.0 * kPi * u);
        };
        const double sFlip = (uAir <= 0.0) ? 0.0 : ((uAir >= 1.0) ? 1.0 : (angMomIntegral(uSpin) / angMomIntegral(1.0)));

        // A planned target is the validated foot position at the end of recovery.
        // Keep the original solver for unplanned cinematic action commands.
        const bool planned = cmd.hasInteractTarget && optStartPel;
        const glm::vec3 end = planned ? yUpToMjPos(cmd.interactTargetW) : glm::vec3(0.f);
        const double floorZ = planned ? optStartPel[2] : rootPos[2];
        const double rise = planned ? end.z - floorZ : 0.;
        // Grounded Earth-gravity athletic flip height (H = 0.65m, T_air = 0.73s — crisp & weighted, ZERO lunar float!)
        const double apexH  = isSide ? 0.64 : (isBack ? 0.64 : 0.66);
        const double pelZ   = floorZ + 0.90 - 0.28 * wDip - 0.28 * wLand +
                              (planned ? flip::lift(actU, rise) : apexH * para);
        // Newton's 1st Law: CONSTANT horizontal momentum in ballistic flight (zero invisible wire speed-up at apex!)
        // Side flips use the sign of the otherwise unused interaction yaw.
        const double mirror = isSide && cmd.interactYawRad < 0 ? -1.0 : 1.0;
        const double stepV  = isBack ? -0.65 : (isSide ? mirror * 1.95 : 1.75);
        if (planned) {
            for (int i = 0; i < 2; ++i) {
                const double travel = end[i] - optStartPel[i];
                rootPos[i] = optStartPel[i] + actU * travel;
                rootVel[i] = travel / flip::duration;
            }
            rootPos[2] = floorZ + flip::flight(actU) * rise;
        } else if (uAir > 0.0 && uAir < 1.0) {
            if (isSide) {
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

        // Crisp takeoff set -> angular-momentum tucked spin -> forward pitch landing absorb (NEVER rolls side-flip into floor!)
        const double prePit  = isSide ? 0.0 : (isBack ? 0.24 * wDip : -0.18 * wDip);
        const double landPit = isSide ? 0.20 * wLand : 0.26 * wLand;
        const double spinAng = mirror * (isBack ? -2.0 * kPi : +2.0 * kPi) * sFlip + (isSide ? 0.0 : (prePit + landPit));
        double qYaw[4], qSpin[4], qTmp[4];
        quatFromZyx(rootYaw, 0.0, 0.0, qYaw);
        const double spinAxis[3] = {isSide ? 1.0 : 0.0, isSide ? 0.0 : 1.0, 0.0};
        quatAxisAngle(spinAxis, spinAng, qSpin);
        quatMul(qYaw, qSpin, qTmp);
        if (isSide && landPit > 1e-4) {
            // Compose sagittal forward landing pitch separately around local +Y (never sideways roll!)
            const double pitAx[3] = {0.0, 1.0, 0.0};
            double qLandPit[4];
            quatAxisAngle(pitAx, landPit, qLandPit);
            quatMul(qTmp, qLandPit, res.quatOverride);
        } else {
            for (int k = 0; k < 4; ++k) res.quatOverride[k] = qTmp[k];
        }
        res.useQuatOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        // Early explosive overhead arm-throw "set" (0.05..0.18) with velocity feedforward -> wide asymmetric athletic landing + forward gaze!
        const double wSet = smoothstepd(0.05, 0.16, actU) * (1.0 - smoothstepd(0.22, 0.34, actU));
        const double wWhipPulse = std::sin(kPi * clampd((actU - 0.05) / 0.12, 0.0, 1.0));
        qdR[11] = -13.5 * wWhipPulse;
        qdR[18] = -13.0 * wWhipPulse;
        if (isSide) {
            qR[0]  = 0.36 * wTuck + 0.34 * (wDip + wLand);
            qR[1]  = 0.36 * wTuck;
            qR[2]  = -0.08 * wLand;
            qR[3]  = 0.28 * wTuck + 0.22 * (wDip + wLand);
            qR[6]  = -0.16 * wSet - 0.16 * wLand - 0.04; // lift gaze forward on landing!
            qR[11] = (-1.15 * wTuck - 2.68 * wSet + 1.10 * wDip - 1.08 * wLand) * (1.0 - 0.40 * wPrepOpen);
            qR[12] = 0.24 + 0.44 * wLand;
            qR[14] = -1.85 * wTuck - 0.16 * wSet - 0.55 * wDip - 0.54 * wLand;
            qR[18] = (-1.08 * wTuck - 2.60 * wSet + 1.02 * wDip - 0.92 * wLand) * (1.0 - 0.40 * wPrepOpen);
            qR[19] = 0.28 + 0.50 * wLand;
            qR[21] = -1.78 * wTuck - 0.18 * wSet - 0.60 * wDip - 0.64 * wLand;
            qR[25] = -1.85 * wTuck * (1.0 - 0.65 * wPrepOpen) - 1.18 * (wDip + wLand);
            qR[26] = 0.18 * wTuck + 0.20;
            qR[28] = std::min(2.34, 2.28 * wTuck * (1.0 - 0.65 * wPrepOpen) + 1.88 * (wDip + wLand));
            qR[29] = 0.24 * wTuck - 0.52 * (wDip + wLand);
            qR[32] = -1.72 * wTuck * (1.0 - 0.65 * wPrepOpen) - 1.04 * (wDip + wLand);
            qR[33] = 0.18 * wTuck + 0.22;
            qR[35] = std::min(2.34, 2.16 * wTuck * (1.0 - 0.65 * wPrepOpen) + 1.70 * (wDip + wLand));
            qR[36] = 0.24 * wTuck - 0.46 * (wDip + wLand);
        } else {
            qR[0] = 0.66 * wTuck - 0.16 * wSet + 0.34 * (wDip + wLand);
            qR[2] = -0.07 * wLand;
            qR[3] = 0.48 * wTuck - 0.12 * wSet + 0.22 * (wDip + wLand);
            qR[6] = (isBack ? -0.24 : 0.26) * wTuck - 0.18 * wSet - 0.16 * wLand - 0.04;
            qR[11] = (-1.18 * wTuck - 2.78 * wSet + 1.16 * wDip - 1.10 * wLand) * (1.0 - 0.35 * wPrepOpen);
            qR[12] = 0.24 + 0.42 * wLand;
            qR[14] = -1.98 * wTuck - 0.14 * wSet - 0.48 * wDip - 0.56 * wLand;
            qR[18] = (-1.10 * wTuck - 2.70 * wSet + 1.08 * wDip - 0.94 * wLand) * (1.0 - 0.35 * wPrepOpen);
            qR[19] = 0.28 + 0.48 * wLand;
            qR[21] = -1.92 * wTuck - 0.16 * wSet - 0.52 * wDip - 0.64 * wLand;
            qR[25] = -2.06 * wTuck * (1.0 - 0.65 * wPrepOpen) - 1.20 * (wDip + wLand);
            qR[26] = 0.18 * wTuck + 0.20;
            qR[28] = std::min(2.34, 2.34 * wTuck * (1.0 - 0.65 * wPrepOpen) + 1.90 * (wDip + wLand));
            qR[29] = 0.26 * wTuck - 0.52 * (wDip + wLand);
            qR[32] = -1.96 * wTuck * (1.0 - 0.65 * wPrepOpen) - 1.06 * (wDip + wLand);
            qR[33] = 0.18 * wTuck + 0.22;
            qR[35] = std::min(2.34, 2.26 * wTuck * (1.0 - 0.65 * wPrepOpen) + 1.72 * (wDip + wLand));
            qR[36] = 0.26 * wTuck - 0.48 * (wDip + wLand);
        }
        // Exact analytical vertical velocity matching Earth-gravity parabola (H = 0.65m, T_air = 0.73s!)
        const double vzAir = (uAir > 0.0 && uAir < 1.0) ? ((4.0 * apexH / 0.73) * (1.0 - 2.0 * uAir)) : 0.0;
        if (!planned) {
            rootVel[0] = (uAir > 0.0 && uAir < 1.0) ? ((isSide ? -lat[0] : fwd[0]) * stepV) : 0.0;
            rootVel[1] = (uAir > 0.0 && uAir < 1.0) ? ((isSide ? -lat[1] : fwd[1]) * stepV) : 0.0;
        }
        rootVel[2] = planned ? flip::verticalSpeed(actU, rise) : vzAir;
        res.poseTag    = isBack ? "acro_backflip" : (isSide ? "acro_sideflip" : "acro_frontflip");
        res.phaseLabel = isBack ? "ACRO: 360 BACK-FLIP" : (isSide ? "ACRO: 360 TUCKED SIDE-FLIP" : "ACRO: 360 FRONT-FLIP");
        res.handled    = true;
        return res;
    }

    // 2. BASIS-DRIVEN BANKED WALL-RUN (Earth-gravity ballistic arc + natural wall-drag + clean kick-off leap!)
    if ((tact == TacticalAction::WallRunLeft || tact == TacticalAction::WallRunRight) && cmd.hasInteractTarget) {
        const bool wallOnLeft = (tact == TacticalAction::WallRunLeft);
        const double sideSgn  = wallOnLeft ? +1.0 : -1.0; // +1 = wall on +wl (Left), so outward normal = -wl!
        const glm::vec3 startMj = yUpToMjPos(cmd.interactTargetW);
        const double runYaw   = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double wf[3]    = {std::cos(runYaw), std::sin(runYaw), 0.0};
        const double wl[3]    = {-std::sin(runYaw), std::cos(runYaw), 0.0};
        const double wallOut[3] = {-sideSgn * wl[0], -sideSgn * wl[1], 0.0}; // Strictly AWAY from wall into open space!

        const double runLen   = 6.8;
        const double wWall    = smoothstepd(0.0, 0.14, actU) * (1.0 - smoothstepd(0.82, 0.98, actU));
        const double wKick    = smoothstepd(0.78, 1.0, actU);
        // True Earth-gravity parabola along wall + realistic slight wall-friction deceleration (NOT constant-speed conveyor!)
        const double uRun     = clampd(actU, 0.0, 1.0);
        const double arcH     = 0.92 * 4.0 * uRun * (1.0 - uRun);
        const double sAlong   = uRun * (1.14 - 0.14 * uRun);
        const double distAlong = runLen * sAlong;
        const double bankRad  = 0.58 * wWall; // 33.2 deg OUTWARD bank -> boots track flush ON wall face!

        const double outOff   = 0.54 + 0.52 * wKick;
        const double baseFloorZ = optStartPel ? std::max(0.0, optStartPel[2] - 0.90) : std::max(0.0, static_cast<double>(startMj.z) - 1.15);
        const double tgtPel[3] = {
            startMj.x + distAlong * wf[0] + outOff * wallOut[0],
            startMj.y + distAlong * wf[1] + outOff * wallOut[1],
            baseFloorZ + 0.90 + arcH
        };
        const double startOut = optStartPel
            ? ((optStartPel[0] - startMj.x) * wallOut[0] + (optStartPel[1] - startMj.y) * wallOut[1])
            : outOff;
        const double wWallEntry = smoothstepd(0.0, 0.22, actU);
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

        // Orthonormal body frame directly from (bodyUp, wf) -> ZERO Euler roll-sign bugs!
        double bodyUp[3] = {
            wallOut[0] * std::sin(bankRad),
            wallOut[1] * std::sin(bankRad),
            std::cos(bankRad)
        };
        norm3d(bodyUp);
        const double pitLean = 0.20 * wWall + 0.14 * wKick;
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

        // Real push-off extension (knee flex drops to 0.30 rad on push-off!) + smooth transition into tucked aerial leap on wKick (NO air-running!)
        const double wStride = 1.0 - smoothstepd(0.76, 0.94, actU);
        const double strPh = 2.0 * kPi * 4.5 * actU;
        const double sw = std::sin(strPh) * wStride;
        const double cw = std::cos(strPh) * wStride;
        qR.fill(0.0); qdR.fill(0.0);
        qR[0] = 0.14 + 0.16 * wKick; qR[3] = 0.10 + 0.10 * wKick; qR[2] = -0.14 * sw; qR[5] = -0.12 * sw; qR[6] = 0.08;
        qR[11] = wallOnLeft ? (-0.75 + 0.22 * sw) : (-0.30 + 0.95 * sw - 0.55 * wKick);
        qR[12] = wallOnLeft ? (0.58 - 0.20 * wKick) : 0.38;
        qR[14] = wallOnLeft ? -0.68 : -1.28;
        qR[18] = wallOnLeft ? (-0.30 - 0.95 * sw - 0.55 * wKick) : (-0.75 - 0.22 * sw);
        qR[19] = wallOnLeft ? 0.38 : (0.58 - 0.20 * wKick);
        qR[21] = wallOnLeft ? -1.28 : -0.68;
        // Full leg extension during wall push-off -> tucked split-leap during kick-off descent!
        const double lHipRun = -0.44 - 0.84 * sw;
        const double lKnRun  =  0.30 + 1.38 * std::max(0.0,  cw);
        const double rHipRun = -0.44 + 0.84 * sw;
        const double rKnRun  =  0.30 + 1.38 * std::max(0.0, -cw);
        qR[25] = wStride * lHipRun + (1.0 - wStride) * (-0.98); qR[26] = 0.10; qR[28] = wStride * lKnRun + (1.0 - wStride) * 1.42; qR[29] = clampd(-0.18 * sw, -0.22, 0.22);
        qR[32] = wStride * rHipRun + (1.0 - wStride) * (-0.42); qR[33] = 0.10; qR[35] = wStride * rKnRun + (1.0 - wStride) * 0.85; qR[36] = clampd(+0.18 * sw, -0.22, 0.22);

        const double vWallFwd = (runLen / 1.65) * (1.14 - 0.28 * uRun);
        const double vWallZ   = (4.0 * 0.92 / 1.65) * (1.0 - 2.0 * uRun);
        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
        rootVel[0] = wf[0] * vWallFwd; rootVel[1] = wf[1] * vWallFwd; rootVel[2] = vWallZ;
        res.poseTag    = wallOnLeft ? "parkour_wallrun_l" : "parkour_wallrun_r";
        res.phaseLabel = wallOnLeft ? "PARKOUR: WALL-RUN LEFT" : "PARKOUR: WALL-RUN RIGHT";
        res.handled    = true;
        return res;
    }

    // 3. CONSTRAINT-DRIVEN 2-STAGE LEDGE-HANG, HAND-OVER-HAND SHIMMY & EFFORT-WARPED MANTLE
    if (tact == TacticalAction::LedgeHangMantle && cmd.hasInteractTarget) {
        const glm::vec3 lipMj = yUpToMjPos(cmd.interactTargetW);
        const double mYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double mf[2] = {std::cos(mYaw), std::sin(mYaw)};
        const double ml[2] = {-std::sin(mYaw), std::cos(mYaw)};
        const double floorZ = optStartPel ? std::max(0.0, optStartPel[2] - 0.90) : std::max(0.0, static_cast<double>(lipMj.z) - 2.25);

        auto mjW = [](double a, double b, double u) {
            const double t = clampd((u - a) / std::max(b - a, 1e-6), 0.0, 1.0);
            return t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
        };
        const double wJumpDip = std::sin(kPi * clampd(actU / 0.10, 0.0, 1.0)); // quick athletic gather before jumping for lip!
        const double wGrab = mjW(0.04, 0.20, actU);
        const double wShim = mjW(0.20, 0.44, actU);
        const double wPull = mjW(0.44, 0.74, actU);
        const double wTop  = mjW(0.68, 1.00, actU);
        const double wKick = std::sin(kPi * clampd((actU - 0.38) / 0.18, 0.0, 1.0));
        // Alternating hand-over-hand shimmy rhythm (2 distinct steps instead of sliding on frozen symmetric arms!)
        const double shimAct = smoothstepd(0.20, 0.24, actU) * (1.0 - smoothstepd(0.40, 0.45, actU));
        const double shimOsc = std::sin(2.0 * kPi * 2.0 * clampd((actU - 0.20) / 0.24, 0.0, 1.0));
        const double shimLat = -0.36 * wShim;
        const double fwdOff  = -0.62 * (1.0 - wGrab)
                             + (-0.40) * wGrab * (1.0 - wPull)
                             + (-0.14) * wPull * (1.0 - wTop)
                             + (+0.56) * wTop;
        const double zHang  = lipMj.z - 0.88 - 0.04 * std::sin(kPi * clampd((actU - 0.14) / 0.20, 0.0, 1.0));
        const double zCrest = lipMj.z + 0.26;
        const double zStand = lipMj.z + 0.90;
        const double pelZ   = (floorZ + 0.90 - 0.16 * wJumpDip) * (1.0 - wGrab)
                            + zHang  * wGrab * (1.0 - wPull)
                            + zCrest * wPull * (1.0 - wTop)
                            + zStand * wTop;
        const double tgtPel[3] = {
            lipMj.x + fwdOff * mf[0] + shimLat * ml[0],
            lipMj.y + fwdOff * mf[1] + shimLat * ml[1],
            pelZ
        };
        const double wEntryLedge = mjW(0.0, 0.18, actU);
        for (int k = 0; k < 3; ++k) {
            res.pelOverride[k] = optStartPel ? ((1.0 - wEntryLedge) * optStartPel[k] + wEntryLedge * tgtPel[k]) : tgtPel[k];
        }
        res.usePelOverride = true;
        res.yawTarget      = mYaw;
        res.useYawOverride = true;
        const double wHang = wGrab * (1.0 - wPull);
        const double wUp   = wPull * (1.0 - wTop);
        res.pitOverride    = 0.12 * wJumpDip + 0.10 * wHang + 0.38 * wUp + 0.44 * std::sin(kPi * wTop);
        res.rolOverride    = 0.11 * shimOsc * shimAct - 0.08 * wKick + 0.09 * std::sin(kPi * wTop);
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        qR[0] = 0.20 * wJumpDip + 0.08 * wHang + 0.32 * wUp + 0.28 * std::sin(kPi * wTop);
        qR[1] = -0.09 * shimOsc * shimAct;
        qR[2] = -0.14 * wKick + 0.16 * std::sin(kPi * wTop) + 0.12 * shimOsc * shimAct;
        qR[3] = 0.14 * wJumpDip + 0.06 * wHang + 0.24 * wUp + 0.20 * std::sin(kPi * wTop);
        qR[6] = -0.18 * wHang + 0.14 * wUp;
        // Alternating hand-over-hand shimmy reach & pull + wide forward press-over arms (ZERO R_ForeArm vs Pelvis self-clip!)
        const double lReach = std::max(0.0,  shimOsc) * shimAct;
        const double rReach = std::max(0.0, -shimOsc) * shimAct;
        const double wTopArc = std::sin(kPi * wTop);
        qR[11] = (-2.65 + 0.36 * lReach) * wHang - 1.05 * wUp - 0.74 * wTopArc;
        qR[12] = 0.36 + 0.26 * rReach + 0.22 * (wUp + wTopArc);
        qR[14] = (-0.38 - 0.58 * rReach) * wHang - 1.52 * wUp - 0.58 * wTopArc;
        qR[18] = (-2.65 + 0.36 * rReach) * wHang - 1.05 * wUp - 0.74 * wTopArc;
        qR[19] = 0.36 + 0.26 * lReach + 0.22 * (wUp + wTopArc);
        qR[21] = (-0.38 - 0.58 * lReach) * wHang - 1.52 * wUp - 0.58 * wTopArc;
        // Jump gather -> shimmy counter-swing legs -> asymmetric wall-kick & right-knee-first drive onto deck!
        const double wKneeDrive = std::sin(kPi * wTop);
        qR[25] = -0.82 * wJumpDip + (0.10 - 0.18 * shimOsc * shimAct) * wHang - 0.78 * wUp - 0.58 * wKick - 0.64 * wKneeDrive;
        qR[26] = 0.14;
        qR[28] = 1.48 * wJumpDip + 0.92 * wHang + 1.54 * wUp + 1.25 * wKneeDrive;
        qR[32] = -0.78 * wJumpDip + (0.06 + 0.18 * shimOsc * shimAct) * wHang - 1.38 * wUp - 1.56 * wKneeDrive;
        qR[33] = 0.28 * wKneeDrive + 0.10;
        qR[35] = 1.42 * wJumpDip + 0.86 * wHang + 1.98 * wUp + 1.94 * wKneeDrive;

        // Continuous rootPos[2] -> ELIMINATES 450mm binary 2.25m floor teleport at wTop==0.55!
        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = clampd(res.pelOverride[2] - 0.90, floorZ, static_cast<double>(lipMj.z));
        rootVel[0] = rootVel[1] = rootVel[2] = 0.0;
        res.poseTag    = "parkour_ledge_mantle";
        res.phaseLabel = (wShim > 0.05 && wPull < 0.1) ? "PARKOUR: LEDGE HANG & SHIMMY" : "PARKOUR: 2-STAGE MANTLE TOP-OUT";
        res.handled    = true;
        return res;
    }

    // 4. TANGENT-ALIGNED HARMONIC PENDULUM ROPE SWING + ZERO-SNAP C1-CONTINUOUS BALLISTIC RELEASE FLIP!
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

            const double dThDt = 0.5 * (theta1 - theta0) * (kPi / 1.45) * std::sin(kPi * uS);
            const double vTan  = (L_grip + hangLen) * dThDt;
            rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
            rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
            rootVel[0] = sf[0] * vTan * std::cos(th);
            rootVel[1] = sf[1] * vTan * std::cos(th);
            rootVel[2] = vTan * std::sin(th);
            res.phaseLabel = "PARKOUR: PENDULUM ROPE SWING";
        } else {
            // C1-continuous Hermite release arc + EXACT pitch continuity from pit0 = -0.708 rad (ZERO 85.3 deg flip snap!)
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
            const double m0[3] = {2.95 * sf[0], 2.95 * sf[1], +1.35};
            const double m1[3] = {2.40 * sf[0], 2.40 * sf[1], -1.85};
            const double u2 = uR * uR;
            const double u3 = u2 * uR;
            const double h00 =  2.0 * u3 - 3.0 * u2 + 1.0;
            const double h10 =        u3 - 2.0 * u2 + uR;
            const double h01 = -2.0 * u3 + 3.0 * u2;
            const double h11 =        u3 -       u2;
            const double dh00 =  6.0 * u2 - 6.0 * uR;
            const double dh10 =  3.0 * u2 - 4.0 * uR + 1.0;
            const double dh01 = -6.0 * u2 + 6.0 * uR;
            const double dh11 =  3.0 * u2 - 2.0 * uR;
            for (int k = 0; k < 3; ++k) {
                res.pelOverride[k] = h00 * p0[k] + h10 * m0[k] + h01 * p1[k] + h11 * m1[k];
                rootVel[k] = (dh00 * p0[k] + dh10 * m0[k] + dh01 * p1[k] + dh11 * m1[k]) / 0.55;
            }
            res.usePelOverride = true;

            // Exact release pitch matching bodyUp at actU=0.759 (-40.6 deg backward lean) -> continuous forward 360+40.6 deg somersault!
            const double pit0 = -std::atan2(0.90 * std::sin(theta1), 0.90 * std::cos(theta1) + 0.10);
            const double uSpin = clampd(uR / 0.96, 0.0, 1.0);
            const double sFlip = uSpin * uSpin * (3.0 - 2.0 * uSpin);
            const double rotAng = pit0 + (2.0 * kPi - pit0) * sFlip;
            double qYaw[4], qFlip[4];
            quatFromZyx(swYaw, 0.0, 0.0, qYaw);
            const double axY[3] = {0.0, 1.0, 0.0};
            quatAxisAngle(axY, rotAng, qFlip);
            quatMul(qYaw, qFlip, res.quatOverride);
            res.useQuatOverride = true;

            qR.fill(0.0); qdR.fill(0.0);
            const double wRelOut = smoothstepd(0.0, 0.30, uR);
            const double wT      = std::sin(kPi * uSpin);
            const double wLandR  = smoothstepd(0.76, 1.00, uR);
            qR[0] = 0.50 * wT + 0.22 * wLandR; qR[3] = 0.36 * wT + 0.16 * wLandR; qR[6] = -0.14 * wLandR;
            qR[11] = (1.0 - wRelOut) * (-2.68) + wRelOut * (-0.98 * wT - 0.82 * wLandR);
            qR[12] = 0.22 + 0.14 * wT + 0.30 * wLandR;
            qR[14] = (1.0 - wRelOut) * (-0.34) + wRelOut * (-1.85 * wT - 0.54 * wLandR);
            qR[18] = (1.0 - wRelOut) * (-2.62) + wRelOut * (-0.90 * wT - 0.68 * wLandR);
            qR[19] = 0.26 + 0.14 * wT + 0.36 * wLandR;
            qR[21] = (1.0 - wRelOut) * (-0.38) + wRelOut * (-1.78 * wT - 0.62 * wLandR);
            qR[25] = (1.0 - wRelOut) * (0.10) + wRelOut * (-1.88 * wT - 0.96 * wLandR);
            qR[26] = 0.18;
            qR[28] = (1.0 - wRelOut) * (1.32) + wRelOut * ( 2.20 * wT + 1.56 * wLandR);
            qR[32] = (1.0 - wRelOut) * (-0.04) + wRelOut * (-1.78 * wT - 0.82 * wLandR);
            qR[33] = 0.20;
            qR[35] = (1.0 - wRelOut) * (1.44) + wRelOut * ( 2.12 * wT + 1.38 * wLandR);

            // Continuous rootPos[2] -> ZERO binary floor step at uR==0.72!
            rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
            rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
            res.poseTag    = "parkour_rope_flip";
            res.phaseLabel = "PARKOUR: ROPE RELEASE FRONT-FLIP";
        }
        res.handled = true;
        return res;
    }

    // 5. OVERHEAD ZIPLINE TROLLEY RIDE (Gravity-accelerated glide + authentic inertial leg swing + ballistic release drop!)
    if (tact == TacticalAction::ZiplineRide && cmd.hasInteractTarget) {
        const glm::vec3 stMj = yUpToMjPos(cmd.interactTargetW);
        const double zYaw = wrapPi(static_cast<double>(cmd.interactYawRad));
        const double zf[2] = {std::cos(zYaw), std::sin(zYaw)};
        const double zipLen = 8.40;
        const double zipDrop = 0.513;
        const double uZ = clampd((actU - 0.06) / 0.80, 0.0, 1.0);
        // Smooth gravity-accelerated glide along cable (zero instant start jerk!) + preserved forward momentum on drop!
        const double sPos = 0.25 * uZ + 0.75 * uZ * uZ;
        const double uDrop = clampd((actU - 0.86) / 0.14, 0.0, 1.0);
        const double wDrop = smoothstepd(0.84, 1.00, actU);
        const double trolleyFwd = zipLen * sPos + 0.65 * (uDrop * (1.25 - 0.25 * uDrop)); // forward momentum carry on release!
        const double trolleyZ   = stMj.z - zipDrop * sPos;
        const double zStartDrop = (stMj.z - zipDrop) - 0.78;
        const double zLandPel   = 1.65 + 0.82;
        // True downward gravity curve (uDrop^2) with eccentric landing cushion at the end!
        const double zDropPel   = zStartDrop + (zLandPel - zStartDrop) * (uDrop * uDrop) - 0.14 * std::sin(kPi * clampd((uDrop - 0.65) / 0.35, 0.0, 1.0));

        res.yawTarget      = zYaw;
        res.useYawOverride = true;
        const double tgtPel[3] = {
            stMj.x + (trolleyFwd - 0.10 * (1.0 - wDrop)) * zf[0],
            stMj.y + (trolleyFwd - 0.10 * (1.0 - wDrop)) * zf[1],
            (uDrop <= 0.0) ? (trolleyZ - 0.78) : zDropPel
        };
        const double wZipEntry = smoothstepd(0.0, 0.12, actU);
        for (int k = 0; k < 3; ++k) {
            res.pelOverride[k] = optStartPel ? ((1.0 - wZipEntry) * optStartPel[k] + wZipEntry * tgtPel[k]) : tgtPel[k];
        }
        res.usePelOverride = true;
        // Authentic physics pendulum lag: legs trail BACKWARD (+pitch) during initial launch acceleration, then swing gently forward (-pitch) before release!
        const double pitZip = (+0.26 * (1.0 - uZ) - 0.22 * uZ) * (1.0 - wDrop) + 0.22 * wDrop;
        res.pitOverride    = pitZip;
        res.rolOverride    = 0.07 * std::sin(2.0 * kPi * 1.6 * actU) * (1.0 - wDrop);
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        const double legSw = std::sin(2.0 * kPi * 1.4 * actU);
        qR[0] = 0.10 * (1.0 - wDrop) + 0.26 * wDrop;
        qR[11] = -2.75 * (1.0 - wDrop) - 0.40 * wDrop; qR[12] = 0.24; qR[14] = -0.38 * (1.0 - wDrop) - 0.75 * wDrop;
        qR[18] = -2.75 * (1.0 - wDrop) - 0.40 * wDrop; qR[19] = 0.24; qR[21] = -0.38 * (1.0 - wDrop) - 0.75 * wDrop;
        qR[25] = (-0.74 + 0.18 * legSw) * (1.0 - wDrop) - 0.96 * wDrop; qR[26] = 0.12; qR[28] = (1.60 - 0.18 * legSw) * (1.0 - wDrop) + 1.64 * wDrop;
        qR[32] = (-0.92 - 0.18 * legSw) * (1.0 - wDrop) - 0.90 * wDrop; qR[33] = 0.12; qR[35] = (1.78 + 0.18 * legSw) * (1.0 - wDrop) + 1.58 * wDrop;

        const double vZipFwd = (uDrop <= 0.0) ? ((zipLen / 1.90) * (0.25 + 1.50 * uZ)) : (4.2 * (1.0 - 0.55 * uDrop));
        rootPos[0] = res.pelOverride[0]; rootPos[1] = res.pelOverride[1];
        rootPos[2] = std::max(0.0, res.pelOverride[2] - 0.90);
        rootVel[0] = zf[0] * vZipFwd; rootVel[1] = zf[1] * vZipFwd; rootVel[2] = (uDrop > 0.0) ? (-3.2 * uDrop) : (-zipDrop / 1.90);
        res.poseTag    = "parkour_zipline";
        res.phaseLabel = "PARKOUR: OVERHEAD ZIPLINE";
        res.handled    = true;
        return res;
    }

    // 6. CINEMATIC ARCHED SIDEWAYS DIVE-SHOOT (C1 Launch Gather -> Newtonian g=9.81 Dive -> Side-Hip Slide -> Push-Up Recovery!)
    if (tact == TacticalAction::DiveShoot) {
        const double floorZ = rootPos[2];
        const double uAir  = clampd(actU / 0.48, 0.0, 1.0);
        const double paraD = 4.0 * uAir * (1.0 - uAir);
        const double wDive = smoothstepd(0.04, 0.18, actU) * (1.0 - smoothstepd(0.70, 0.96, actU));
        // Align wRec start with 0.70 branch -> ZERO +2.5cm step jump at actU==0.70!
        const double wRec  = smoothstepd(0.70, 0.98, actU);

        // Travel cleanly sideways RIGHT (-lat in MuJoCo) during airborne phase, decelerating smoothly on floor slide
        const double latSpeed = (actU < 0.48) ? 2.85 : (actU < 0.70 ? 2.85 * (1.0 - (actU - 0.48) / 0.22) : 0.0);
        rootPos[0] -= lat[0] * latSpeed * dt;
        rootPos[1] -= lat[1] * latSpeed * dt;

        // C1 continuous Earth-gravity arc + GROUND-FLUSH side-hip slide (0.24m, ZERO mid-air hover!) -> smooth recovery rise!
        double pelZ = floorZ + 0.90;
        double vzDive = 0.0;
        if (actU < 0.48) {
            pelZ = floorZ + 0.90 * (1.0 - uAir) + 0.24 * uAir + 0.38 * paraD;
            vzDive = (-0.66 + 4.0 * 0.38 * (1.0 - 2.0 * uAir)) / 0.84;
        } else if (actU < 0.70) {
            const double uSl = (actU - 0.48) / 0.22;
            const double slBounce = 0.030 * std::sin(kPi * clampd(uSl / 0.55, 0.0, 1.0));
            pelZ = floorZ + 0.24 - slBounce;
            vzDive = 0.0;
        } else {
            pelZ = floorZ + 0.24 + (0.90 - 0.24) * wRec;
            vzDive = (0.66 / 0.49) * std::sin(kPi * wRec);
        }
        res.pelOverride[0] = rootPos[0];
        res.pelOverride[1] = rootPos[1];
        res.pelOverride[2] = pelZ;
        res.usePelOverride = true;
        res.pitOverride    = 0.08 * wDive + 0.28 * std::sin(kPi * wRec);
        res.rolOverride    = +0.88 * wDive; // Sleek 50-deg athletic lateral dive bank!
        res.useRotOverride = true;

        qR.fill(0.0); qdR.fill(0.0);
        const double wPush = std::sin(kPi * wRec);
        // Athletic upper-back arch + scissored Max Payne legs + REAL aiming/bracing/push-off arm poses (NO zeroed mannequin arms!)
        qR[0] = -0.18 * wDive + 0.30 * wPush; qR[2] = -0.18 * wDive; qR[3] = -0.14 * wDive; qR[6] = -0.12 * wDive;
        // Left arm aims forward/protects chest, right arm stays elevated above floor during 50-deg right-bank slide then pushes off tarmac!
        qR[11] = -1.25 * wDive - 0.95 * wPush; qR[12] = 0.28 + 0.22 * wPush; qR[14] = -0.65 * wDive - 1.05 * wPush;
        qR[18] = -1.18 * wDive - 1.10 * wPush; qR[19] = 0.36 + 0.28 * wDive; qR[21] = -0.78 * wDive - 0.85 * wPush;
        qR[25] = +0.28 * wDive - 1.25 * wPush; qR[26] = 0.24 * wDive + 0.14 * wPush; qR[28] = 0.42 * wDive + 1.85 * wPush;
        qR[32] = -0.72 * wDive - 0.95 * wPush; qR[33] = 0.18 * wDive + 0.12 * wPush; qR[35] = 1.28 * wDive + 1.45 * wPush;

        // Live dive velocity for inertializeRoot & MuJoCo qvel!
        rootVel[0] = -lat[0] * latSpeed;
        rootVel[1] = -lat[1] * latSpeed;
        rootVel[2] = vzDive;
        res.poseTag    = "combat_diveshot";
        res.phaseLabel = "COMBAT: AIRBORNE DIVE-SHOOT";
        res.handled    = true;
        return res;
    }

    return res;
}

} // namespace cybr::motion::detail
