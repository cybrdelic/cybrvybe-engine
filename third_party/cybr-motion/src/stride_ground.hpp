#pragma once
#include <algorithm>
#include <cmath>

namespace stride_ground {
// The movement frame may differ from the facing frame. Retain the anatomical
// left axis when stepping backwards so the stance legs never swap identities.
struct Travel {
    double x,y,speed;
};
inline Travel direction(const double* forward,const double* left,double longitudinal,double lateral,const double* velocity) {
    const double actual=std::hypot(velocity[0],velocity[1]);
    if(actual>.25) return {velocity[0]/actual,velocity[1]/actual,actual};
    double intent=std::hypot(longitudinal,lateral);
    if(intent<.05) return {forward[0],forward[1],0};
    return {(forward[0]*longitudinal+left[0]*lateral)/intent,
            (forward[1]*longitudinal+left[1]*lateral)/intent,intent};
}
// Limit the change in velocity as one vector. Never overshoot a small
// analogue request, and shed momentum before accelerating on a reversal.
inline double response(double vx,double vy,double x,double y,double dt,bool airborneCarry){
    double error=std::hypot(x-vx,y-vy);
    if(error<1e-9) return 1.;
    double speed=std::hypot(vx,vy),want=std::hypot(x,y);
    double agreement=(x*vx+y*vy)/std::max(.001,speed*want);
    double rate=want<.03?19.5:want<speed?16.:12.+3.*std::clamp(1.-speed/2.,0.,1.);
    if(speed>.3 && want>.2) rate+=4.5*std::clamp(.6-agreement,0.,1.);
    return std::clamp((airborneCarry?1.5:rate)*dt/error,0.,1.);
}
inline double scale(double x,double y,double cap) {
    return cap/std::max(cap,std::hypot(x,y));
}
inline bool supported(double floor,double root) {
    return std::isfinite(floor) && floor>=root-.25 && floor<=root+.25;
}
inline double footHeight(double heel,double toe,double root) {
    bool h=supported(heel,root), t=supported(toe,root);
    return h && t ? std::max(heel,toe) : h ? heel : t ? toe : root;
}
inline double stanceHeight(double ground,double root,double sole) {
    return supported(ground,root) ? ground+.072 : sole;
}
inline bool lateJump(bool edge,bool dropped,double time,double vertical) {
    return edge && dropped && time<.10 && vertical<=0.;
}
inline bool landingJump(bool edge,double buffer,double drop,bool crouch) {
    return (edge || buffer>0) && drop<1.85 && !crouch;
}
inline double collisionHeight(double crouch) {
    double u=std::clamp(crouch,0.,1.);
    return 1.76-.52*u*u*(3.-2.*u);
}
}
