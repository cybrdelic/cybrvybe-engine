#pragma once
#include <algorithm>
#include <cmath>

namespace aether {
struct FootContact {
    bool loaded[2]{true,true};
    float delay=0;
    // A step needs an unload followed by a new transfer of body weight.
    // Return the stronger foot on double support, or -1 for silence.
    int tick(float left,float right,float dt,bool valid,float speed,bool landing) {
        delay=std::max(0.f,delay-dt);
        if(!valid) { loaded[0]=loaded[1]=false; return -1; }
        float total=left+right;
        if(total<40.f) { loaded[0]=loaded[1]=false; return -1; }
        const float share[2]={left/total,right/total};
        int foot=-1;
        for(int i=0;i<2;++i) {
            if(share[i]<.22f) loaded[i]=false;
            if(!loaded[i] && share[i]>.52f) { loaded[i]=true; foot=i; }
        }
        if(landing) foot=left>=right?0:1;
        if(foot<0 || (!landing && (speed<.25f || delay>0))) return -1;
        delay=.14f;
        return foot;
    }
};
// Exact solution of x'' + 2*w*x' + w*w*x = 0 for a single time step.
inline void settleLanding(float& x,float& v,float dt) {
    constexpr float w=16.f;
    const float b=v+w*x, decay=std::exp(-w*dt);
    x=std::clamp((x+b*dt)*decay,0.f,.052f);
    v=(v-w*b*dt)*decay;
    if(x<1e-5f && std::abs(v)<1e-4f) x=v=0;
}
}
