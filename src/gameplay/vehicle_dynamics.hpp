#pragma once
#include <algorithm>
#include <cmath>

namespace aether::vehicle_dynamics {
// Hold the opposite pedal through standstill. Both pedals together brake.
// A direction change requires low longitudinal AND lateral speed.
struct Pedals { float gas, brake; };
template<class Car,class Input>
Pedals transmission(Car& v,const Input& in,float dt) {
    if(!v.engineRunning || v.range=='P') { v.reverseHoldTimer=0; return {0,1}; }
    const bool reverse=v.range=='R';
    const float opposite=reverse?in.throttle:in.brake;
    const float same=reverse?in.brake:in.throttle;
    if(opposite>.1f && same<.06f && !in.handbrake && std::abs(v.vz)<.48f && std::abs(v.vx)<.8f) {
        v.reverseHoldTimer+=dt;
        if(v.reverseHoldTimer>=.12f) {
            v.range=reverse?'D':'R';
            v.reverseHoldTimer=v.shiftTimer=v.throttleSmooth=v.handlingState.pedal=0;
            v.pendingShift=v.gear=0;
            return {opposite,0};
        }
    } else v.reverseHoldTimer=0;
    if(opposite>.06f || (reverse?v.vz:-v.vz)>.48f) return {0,std::max(opposite,same)};
    return {same,opposite};
}

// Sequential normal and Coulomb friction impulses. The cross term includes
// the change in tangential velocity induced by the first impulse.
struct Contact { float normal, tangent; };
inline Contact collide(float closing,float slip,float kn,float kt,float cross,float friction) {
    if(closing<=.01f) return {};
    const float bounce=.21f*std::clamp((closing-.4f)/3.f,0.f,1.f)/(1.f+.004f*closing*closing);
    const float j=(1+bounce)*closing/kn;
    const float jt=std::clamp(-(slip+cross*j)/kt,-friction*j,friction*j);
    return {j,jt};
}
// A contact's effective inverse mass includes rotational compliance.
// Return impulse per unit mass so translation and yaw use the same impulse.
inline float wallImpulse(float speed, float yawRate, float arm, float radiusSq) {
    const float closing=-(speed+yawRate*arm);
    if(closing<=.05f) return 0.f;
    const float restitution=.18f*std::clamp((closing-.5f)/5.5f,0.f,1.f);
    return (1.f+restitution)*closing/(1.f+arm*arm/radiusSq);
}
// Phase is in crank radians. Each cylinder fires once per two revolutions.
inline float exhaust(double phase, int kind, float throttle) {
    constexpr double pi = 3.141592653589793;
    constexpr double cycle = 4*pi;
    constexpr float six[]{1,.96f,1.03f,.97f,1.02f,.98f};
    constexpr float four[]{1,.95f,1.04f,.97f};
    constexpr double jitter[]{0,.06,-.04,.05};
    constexpr float twelve[]{1,1,1,1,1,1,1,1,1,1,1,1};
    const int count = kind == 4 ? 12 : kind == 0 ? 6 : 4;
    const double width = kind == 4 ? .30 : kind == 0 ? .56 : .72;
    const auto* amps = kind == 4 ? twelve : kind == 0 ? six : four;
    const double spacing = cycle/count;
    // Even with jitter each lobe fits within half a firing interval.
    const int nearest = int(phase/spacing + .5);
    const int i = nearest == count ? 0 : nearest;
    const double u = (phase - nearest*spacing - (kind == 2 ? jitter[i] : 0))/width;
    // Integrals of cos^2 and cos^4 over [-pi/2,pi/2] are pi/2 and 3pi/8.
    const float mean = float((kind == 4 ? 12. : kind == 0 ? 5.96 : 3.96)*width/8 * (1 + .0875*throttle));
    if (std::abs(u) >= pi/2) return -mean;
    const float c = float(std::cos(u)), s = c*c;
    return amps[i]*s*(1 + throttle*(1.45f*s - 1)) - mean;
}

// baseY is a coordinate origin shared by the chassis and all wheel hubs.
// Recentring must preserve all five world heights, including in free fall.
template<class Vehicle>
void integrateHeight(Vehicle& v, float dt) {
    v.h += dt*v.dh;
    float sum = 0;
    int supported = 0;
    for (const auto& w : v.wheels) {
        if (w.grounded) { sum += w.roadH; ++supported; }
    }
    const float shift = supported ? std::clamp(sum/supported-v.baseY, -6*dt, 6*dt) : v.h;
    v.baseY += shift;
    v.h -= shift;
    for (auto& w : v.wheels) w.y -= shift;
}
}
