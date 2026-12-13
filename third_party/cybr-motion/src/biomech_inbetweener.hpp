#pragma once

#include "motion_internal.hpp"

#include <algorithm>
#include <array>
#include <cmath>

namespace cybr::motion::detail {

// =========================================================================
// First-Party Whole-Body Biomechanical Motor Control & Minimum-Jerk Inbetweener
// (100% CC0 / First-Party Math: Flash & Hogan 5th-order optimal control,
//  proximal-to-distal kinematic phase lead/lag, curved 3D Bezier arcs,
//  effort-warped timing with tactile dwell beats, and 2nd-order impulse springs!)
// =========================================================================

// Flash & Hogan (1985) C2 Minimum-Jerk trajectory: zero velocity & acceleration at endpoints.
inline double minJerk(double u) {
    const double t = clampd(u, 0.0, 1.0);
    const double t3 = t * t * t;
    return t3 * (10.0 + t * (-15.0 + 6.0 * t));
}

inline double minJerkDeriv(double u) {
    const double t = clampd(u, 0.0, 1.0);
    const double t2 = t * t;
    return 30.0 * t2 * (1.0 - 2.0 * t + t2);
}

// Smooth window [a, b] -> [0, 1] using C2 minimum-jerk (eliminates robotic linear/cubic starts!)
inline double minJerkWindow(double a, double b, double u) {
    if (b <= a + 1e-6) return (u >= b) ? 1.0 : 0.0;
    return minJerk((u - a) / (b - a));
}

// Asymmetric effort bell: rises fast across [a, peak], dwells/decays smoothly across [peak, b]
inline double effortBell(double u, double a, double peak, double b) {
    if (u <= a || u >= b) return 0.0;
    if (u < peak) return minJerkWindow(a, peak, u);
    return 1.0 - minJerkWindow(peak, b, u);
}

// Proximal-to-distal kinematic phase stagger:
// Eyes/Head lead by +leadS, Spine/Torso leads by +0.6*leadS, Shoulders by +0.25*leadS, Distal hands follow at 0!
inline double staggeredPhase(double u, double actionDurS, double leadSec) {
    const double du = leadSec / std::max(actionDurS, 0.25);
    return clampd(u + du, 0.0, 1.0);
}

// Curved 3D Cubic Bezier arc for natural hand/wrist trajectories (never straight-line lerp3!)
inline void cubicBezier3(
    const double p0[3], const double p1[3], const double p2[3], const double p3[3],
    double u, double out[3])
{
    const double t  = minJerk(u);
    const double mt = 1.0 - t;
    const double b0 = mt * mt * mt;
    const double b1 = 3.0 * mt * mt * t;
    const double b2 = 3.0 * mt * t * t;
    const double b3 = t * t * t;
    for (int k = 0; k < 3; ++k) {
        out[k] = b0 * p0[k] + b1 * p1[k] + b2 * p2[k] + b3 * p3[k];
    }
}

// Curved 3D Quadratic Bezier arc with single midpoint lift/outward bow!
inline void quadArc3(
    const double p0[3], const double pMid[3], const double p1[3],
    double u, double out[3])
{
    const double t  = minJerk(u);
    const double mt = 1.0 - t;
    const double b0 = mt * mt;
    const double b1 = 2.0 * mt * t;
    const double b2 = t * t;
    for (int k = 0; k < 3; ++k) {
        out[k] = b0 * p0[k] + b1 * pMid[k] + b2 * p1[k];
    }
}

// 2nd-Order Critically/Under-Damped Spring-Damper Impulse Oscillator
// Produces authentic physical mass reaction + brief natural overshoot on recoil, mag seat, bolt slap, & landings!
struct BiomechSpring1D {
    double x = 0.0;
    double v = 0.0;

    void reset() { x = 0.0; v = 0.0; }
    void kick(double dv) { v += dv; }

    void step(double dt, double omega, double zeta) {
        // Exact semi-implicit 2-substep integration for unconditional stability at 50Hz
        const double h = 0.5 * dt;
        for (int s = 0; s < 2; ++s) {
            const double a = -omega * omega * x - 2.0 * zeta * omega * v;
            v += a * h;
            x += v * h;
        }
        x = clampd(x, -1.5, 1.5);
        v = clampd(v, -25.0, 25.0);
    }
};

struct BiomechMotorState {
    // 2nd-order recoil & shoulder-pocket mass dynamics
    BiomechSpring1D recoilKick;     // backward shoulder compression -> spine wave
    BiomechSpring1D recoilMuzzle;   // vertical muzzle rise -> underdamped recovery
    BiomechSpring1D recoilHead;     // delayed cheek/head micro-nod follow-through
    BiomechSpring1D reloadJoltZ;    // vertical rifle bump on mag strip (-) & mag seat (+)
    BiomechSpring1D reloadJoltLat;  // lateral rifle snap on bolt-catch slap
    BiomechSpring1D contactCompress;// vertical/elbow yield on vault hand-plant & mantle heave

    // Edge-trigger trackers for discrete physical impulses
    double prevReloadU = 0.0;
    bool   reloadActivePrev = false;
    bool   vaultPlantFired  = false;
    bool   mantleHeaveFired = false;

    void reset() {
        recoilKick.reset();
        recoilMuzzle.reset();
        recoilHead.reset();
        reloadJoltZ.reset();
        reloadJoltLat.reset();
        contactCompress.reset();
        prevReloadU = 0.0;
        reloadActivePrev = false;
        vaultPlantFired = false;
        mantleHeaveFired = false;
    }

    void stepAll(double dt) {
        // Underdamped (zeta < 1) gives genuine organic human muscular settle & tiny rebound!
        recoilKick.step(dt,      24.0, 0.64);
        recoilMuzzle.step(dt,    28.0, 0.58);
        // Head follows shoulder impulse with softer cervical inertia (delayed natural bob)
        recoilHead.kick(recoilKick.x * 16.0 * dt);
        recoilHead.step(dt,      17.0, 0.68);
        reloadJoltZ.step(dt,     30.0, 0.56);
        reloadJoltLat.step(dt,   34.0, 0.52);
        contactCompress.step(dt, 18.0, 0.72);
    }
};

} // namespace cybr::motion::detail
