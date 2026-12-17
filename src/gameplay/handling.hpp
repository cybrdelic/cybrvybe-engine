#pragma once
#include <algorithm>
#include <cmath>

namespace aether::handling {
enum class Mode { Street, Sport, Simulation };
// Record a route at 15 m intervals. Follow the gates in order on repeat attempts.
// Height separates roads at crossings. Reset on exit to avoid skipping gates.
struct Trial {
    struct Point { float x,y,z; };
    enum Phase { Idle, Record, Ready, Running, Finish };
    Phase phase = Idle;
    Point points[128]{};
    int count{}, next{};
    bool dirty{}, saveFailed{};
    float elapsed{}, best{}, distance{}, bearing{};
    static float range(Point a, Point b) {
        return std::hypot(std::hypot(a.x-b.x,a.z-b.z),a.y-b.y);
    }
    void tick(Point pos, float yaw, float dt, bool toggle, bool driving, bool onFoot=false) {
        if (!driving) {
            if (phase==Running) phase=Ready;
            if (phase==Record) phase=Idle;
            return;
        }
        if (toggle) {
            if (phase==Idle) {
                count=1; points[0]=pos; phase=Record; best=elapsed=0;
            } else if (phase==Record) {
                if (count>=3) {
                    if (range(points[count-1],pos)>5.f && count<128) points[count++]=pos;
                    phase=Ready; dirty=true;
                } else phase=Idle;
            } else if (phase==Finish) phase=Ready;
            else phase=Idle;
        }
        if (phase==Record && range(points[count-1],pos)>=(onFoot?6.f:15.f)) {
            points[count++]=pos;
            if (count==128) { phase=Ready; dirty=true; }
        }
        if (phase==Ready) {
            next=0;
            if (range(points[0],pos)<(onFoot?1.f:3.f)) {
                elapsed=0; next=1; phase=Running;
            }
        }
        if (phase==Running) {
            elapsed+=dt;
            if (range(points[next],pos)<(onFoot?1.6f:5.f) && ++next==count) {
                phase=Finish;
                if (!best || elapsed<best) { best=elapsed; dirty=true; }
            }
        }
        if (phase==Ready || phase==Running) {
            const Point goal=points[next];
            distance=range(goal,pos);
            float angle=std::atan2(goal.x-pos.x,goal.z-pos.z)-yaw;
            bearing=std::atan2(std::sin(angle),std::cos(angle))*57.29578f;
        }
    }
};
struct State {
    Mode mode = Mode::Street;
    bool handDown{};
    float turn{}, targetBeta{}, blend{}, grace{};
    float pressure{}, hold{}, intent{}, pedal{}, beta{}, driftTime{}, bestTime{};
    void cycle() { mode = Mode((int(mode) + 1) % 3); }
    const char* name() const {
        return mode == Mode::Street ? "STREET" : mode == Mode::Sport ? "SPORT" : "SIM";
    }
};
inline float ramp(float x, float low, float high) {
    float t = std::clamp((x-low)/(high-low), 0.f, 1.f);
    return t*t*(3.f-2.f*t);
}
struct Control {
    float steer, rate, assist, slide, correction, clutch;
};
inline Control update(State& s, float dt, float vx, float vz, float yawRate,
                      float steer, float limit, float gas, bool hand, bool forward,
                      bool supported, bool enabled) {
    const float speed = std::hypot(vx,vz);
    const float gain = !enabled ? 0.f : s.mode == Mode::Street ? 1.f :
                       s.mode == Mode::Sport ? .68f : 0.f;
    s.pressure += std::clamp(float(hand)-s.pressure, -dt*7.f, dt*5.f);
    s.pedal += std::clamp(gas-s.pedal, -dt*12.f, dt*6.f);
    const float active = forward && supported ? ramp(vz,3.f,8.f) : 0.f;
    s.beta = std::atan2(vx,std::max(1.f,vz));
    float angle = std::abs(s.beta);
    // Latch the direction of the initiating turn. Countersteer trims the
    // angle without flipping the requested drift to the opposite side.
    const bool assist=gain>0 && active>.2f;
    if(!assist) {
        s.turn=s.grace=0;
        // Fade out at a crest or grip transition. Never retain a stale target
        // after an explicit change to manual control or reverse.
        if(!forward || !enabled || gain==0) s.blend=s.targetBeta=s.intent=0;
    }
    // Re-arm only on a fresh pull. Ordinary countersteer keeps its original sign.
    const bool transfer=hand && !s.handDown && steer*s.turn<-.52f && gas>.14f;
    s.handDown=hand;
    if(assist && hand && std::abs(steer)>.16f && (s.turn==0 || angle<.09f || transfer)){
        s.turn=std::copysign(1.f,steer);
        s.grace=.68f;
    }
    const float throttle=ramp(gas,.24f,.86f);
    const float into=steer*s.turn;
    const bool power=s.turn!=0 && throttle>.12f && into>-.80f;
    if(!hand) s.grace=std::max(0.f,s.grace-dt);
    const bool engaged=s.turn!=0 && (hand || power || s.grace>0);
    const float demand=engaged ? std::clamp(.29f+.44f*throttle+.27f*into,0.f,1.f) : 0.f;
    const float angleLimit=s.mode==Mode::Street?.60f:.82f;
    const float wanted=-s.turn*angleLimit*demand*active;
    s.targetBeta+=std::clamp(wanted-s.targetBeta,-1.32f*dt,1.32f*dt);
    s.blend=std::clamp(s.blend+(engaged?5.f:-1.65f)*dt,0.f,1.f);
    if(!engaged && s.blend==0) s.turn=0;
    s.intent=hand && active>0 ? 1.f : std::max(s.blend,s.intent-dt*2.6f);
    float slide=active*ramp(angle,.045f,.25f);
    s.hold=forward && speed>5 && (hand || slide>.35f) ? .34f : std::max(0.f,s.hold-dt);
    float predicted=s.beta-.13f*yawRate;
    float correction=gain*active*std::max(ramp(angle,.055f,.29f),ramp(std::abs(predicted),.17f,.43f));
    float scale=1.f/(1.f+.0022f*speed*speed);
    float stick=std::clamp(steer,-1.f,1.f);
    float manual=stick*(.68f+.32f*stick*stick)*limit*scale;
    float catchAngle=std::clamp(1.18f*predicted,-limit,limit);
    // Preserve deliberate countersteer and reduce yaw assistance once
    // the driver has already steered into the slide.
    float authority=correction*(1.f-.62f*ramp(stick*std::copysign(1.f,predicted),.12f,.82f));
    float target=manual+authority*(catchAngle-.84f*manual);
    // Follow the velocity vector with the front tires, reserving steering
    // travel for turn-in and driver correction even at highway speed.
    const float trim=.10f*s.turn+.065f*steer;
    const float driftSteer=s.beta+.48f*(s.beta-s.targetBeta)-.09f*yawRate+trim;
    target+=s.blend*(driftSteer-target);
    bool scoring = active>.8f && angle>.17f && angle<.86f && !hand && std::abs(yawRate)>.12f;
    s.driftTime = scoring ? s.driftTime+dt : 0.f;
    s.bestTime = std::max(s.bestTime,s.driftTime);
    return {std::clamp(target,-limit,limit), 2.4f+3.f*correction, gain,
            slide, correction, 1.f-ramp(s.pressure,0.f,.65f)};
}
// 2-way accel + coast limited-slip differential: maintains predictable rear lock on lift-off drift transitions!
inline float transfer(float torque, float deltaOmega, float bias, float inertia, float dt) {
    float preload = 95.f * bias;
    float cap = std::min(std::abs(torque)*bias + preload, std::abs(deltaOmega)*inertia/(2.f*dt));
    return cap*std::tanh(deltaOmega*.18f);
}
}
