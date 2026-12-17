#pragma once

#include <algorithm>

namespace cybr::motion::flip {
// The path test and root solver must agree at every phase. Grounded gather
// and recovery retain speed, and the middle 720 ms follow gravity.
inline constexpr double duration = 1.2;
inline constexpr double launch = .18;
inline constexpr double touchdown = .78;
inline constexpr double airTime = duration * (touchdown - launch);
inline constexpr double peak = 9.81 * airTime * airTime / 8.;
inline constexpr double flight(double phase) {
    return std::clamp((phase-launch)/(touchdown-launch), 0., 1.);
}
inline constexpr double lift(double phase, double rise) {
    const double u = flight(phase);
    return u * (rise + 4. * peak * (1. - u));
}
inline constexpr double verticalSpeed(double phase, double rise) {
    if (phase <= launch || phase >= touchdown) return 0.;
    return (rise + 4. * peak * (1. - 2. * flight(phase))) / airTime;
}
} // namespace cybr::motion::flip
