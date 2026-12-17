#pragma once
#include <cybr_motion/flip_arc.hpp>
#include <algorithm>
#include <cmath>
#include <glm/vec3.hpp>

namespace aether {
struct StreetGame {
    enum Screen { Play, Wheel, Map, Pause, Guide };
    enum Stunt { None, Back, Front, Left, Right };
    // A triangle inside a road crack can be vertical. If the center
    // ray fails, require a nearly level footprint before accepting.
    template<class Cast>
    static auto flipSupport(glm::vec3 from, float depth, Cast cast) {
        const glm::vec3 up(0,1,0);
        auto center=cast(from,depth);
        if(center.hit && center.normal.y>.68f) return center;
        float sum=0, lo=depth, hi=0;
        int count=0;
        for(auto d : {glm::vec3(.105f,0,0),glm::vec3(-.105f,0,0),
                      glm::vec3(0,0,.105f),glm::vec3(0,0,-.105f)}) {
            auto hit=cast(from+d,depth);
            if(!hit.hit || !(hit.normal.y>.68f)) continue;
            lo=std::min(lo,hit.distance);
            hi=std::max(hi,hit.distance);
            sum+=hit.distance;
            ++count;
        }
        if(count>=3 && hi-lo<.055f &&
           (!center.hit || std::abs(center.distance-sum/count)<.075f)) {
            center.hit=true;
            center.distance=sum/count;
            center.point=from-up*center.distance;
            center.normal=up;
        } else center.hit=false;
        return center;
    }

    struct Place { const char* name; float x, z; };
    inline static constexpr Place places[] = {
        {"North Point",91.52f,25.72f}, {"West Point",81.5f,25.6f},
        {"East Point",112.f,30.f}
    };
    inline static constexpr const char* gear[] = {"Hands", "MK18", "M4", "2011", "Slate", "Vesper"};
    static constexpr int slateChoice=4, vesperChoice=5, choices=6;
    // Screen angles, clockwise. The same boundaries drive hit testing and drawing.
    static constexpr float rad=0.01745329252f;
    static constexpr int order[]={0,1,5,2,4,3};
    static constexpr int edge[]={-135,-45,15,65,115,165,225};
    static constexpr int indexOf(int i) {
        for(int j=0;j<choices;j++) if(order[j]==i)return j;
        return 0;
    }
    static constexpr float angle(int i) {
        int j=indexOf(i);
        return (edge[j]+edge[j+1])*.5f*rad;
    }
    static constexpr float sector(int i) {
        int j=indexOf(i);
        return (edge[j+1]-edge[j])*rad;
    }
    static int direction(float x,float y) {
        float a=std::atan2(y,x)/rad;
        if(a<edge[0]) a+=360;
        for(int j=0;j<choices;j++) if(a<edge[j+1]) return order[j];
        return order[0];
    }
    static constexpr int preset(int i){ return i>=slateChoice ? 1 : i; }
    int art=0;
    int choice() const { return art ? slateChoice+art-1 : slot; }
    inline static constexpr int capacity[] = {0,24,6,12};
    Screen screen=Play;
    Stunt stunt=None;
    Stunt bufferedStunt=None;
    float stuntBuffer=0;
    float stuntEndX=0, stuntEndY=0, stuntEndZ=0;
    bool fromPause=false, blockFire=false, propsLoaded=false, aiming=false, arrived=false;
    int row=0, objective=0, slot=0, hover=0, ammo[4]={0,24,6,12};
    float queuedTap=0, reloadDuration=1.2f, reload=0, shellTimer=0, flash=0, stuntTime=0, yaw=0, denied=0, health=100;
    float peak=0, recovery=0, mouseX=0, mouseY=0;
    unsigned shots=0;
    float saveNotice=0;
    bool saveOk=false;
    int door=-1;
    float reach=0;
    bool triggerHeld=false;
    struct Events {
        bool started{}, inserted{}, finished{}, empty{};
    };
    void interrupt() {
        reload=shellTimer=queuedTap=0;
        blockFire=true;
        aiming=false;
        door=-1;
    }
    bool airborne=false, down=false;
    struct Input {
        bool pause{},map{},guide{},cancel{},accept{},up{},down{},wheel{};
        float x{},y{},dx{},dy{};
        int direct=-1;
    };
    bool paused() const { return screen!=Play; }
    void equip(int next) {
        if (next<0 || next>=choices || next==choice()) return;
        art=next>=slateChoice ? next-slateChoice+1 : 0;
        slot=preset(next);
        interrupt(); flash=0;
    }
    // Only Pause > Studio returns true. Each transition consumes the whole input frame.
    bool navigate(const Input& b, bool allowMap = true) {
        if (paused()) { blockFire=true; queuedTap=0; }
        if (b.pause || (b.cancel && paused())) {
            if (screen==Play) { screen=Pause; row=0; }
            else if ((screen==Map || screen==Guide) && fromPause) {
                row=(screen==Map)?1:(allowMap?2:1); screen=Pause;
            } else screen=Play;
        } else if (screen==Wheel) {
            if (!b.wheel) { equip(hover); screen=Play; }
            else {
                mouseX=std::clamp(mouseX+b.dx,-60.f,60.f);
                mouseY=std::clamp(mouseY+b.dy,-60.f,60.f);
                const bool stick=b.x*b.x+b.y*b.y>.09f;
                float x=stick?b.x:mouseX/45.f, y=stick?b.y:mouseY/45.f;
                if (stick) mouseX=mouseY=0;
                if (x*x+y*y>.09f) hover=direction(x,y);
            }
        } else if ((b.map && allowMap) || b.guide) {
            Screen next=(b.map && allowMap)?Map:Guide;
            if (screen==next) { screen=fromPause?Pause:Play; row=(next==Map)?1:(allowMap?2:1); }
            else { fromPause=screen==Pause; screen=next; row=objective; }
        } else if (screen==Play) {
            if (b.wheel) { screen=Wheel; hover=choice(); mouseX=mouseY=0; }
            else if (b.direct>=0 && b.direct<choices) equip(b.direct);
        } else if (screen==Guide) {
            if (b.accept) { screen=fromPause?Pause:Play; row=allowMap?2:1; }
        } else {
            int count=screen==Map?3:(allowMap?4:3);
            row=(row+count+int(b.down)-int(b.up))%count;
            if (b.accept) {
                if (screen==Map) { objective=row; screen=Play; arrived=false; }
                else if (row==(allowMap?3:2)) return true;
                else {
                    fromPause=true;
                    if (row==0) screen=Play;
                    else if (allowMap && row==1) screen=Map;
                    else screen=Guide;
                    row=objective;
                }
            }
        }
        return false;
    }
    Events tick(float dt, bool fire, bool refill, bool canReload = true, bool sprintCancel=false) {
        Events events;
        const bool pressed=fire && !triggerHeld;
        triggerHeld=fire;
        const bool cancel=sprintCancel && slot && ammo[slot]>0;
        if(!canReload || cancel) {
            reload=shellTimer=0;
            refill=false;
        }
        if(down || stunt!=None){
            interrupt();
            fire=false;
            refill=false;
        }
        events.empty=pressed && !blockFire && slot && !ammo[slot] && !reload && !refill;
        if (!fire) blockFire=false;
        queuedTap=std::max(0.f,queuedTap-dt);
        if (slot==2 && reload>0.f && fire && !blockFire && ammo[2]>0) {
            reload=0.f; shellTimer=0.f;
        }
        const bool begin=canReload && slot && refill && !reload && ammo[slot]<capacity[slot] &&
                         stunt==None && !airborne && !down;
        if (reload || stunt!=None || begin) queuedTap=0;
        else if (fire && slot && ammo[slot] && !blockFire && (slot==1 || !flash)) {
            queuedTap=.23f;
            if (slot==2 || slot==3) blockFire=true; // True semi-auto gating for M4 & 2011
        }
        denied=std::max(0.f,denied-dt);
        flash=std::max(0.f,flash-dt);
        if (begin) {
            events.started=true;
            if (slot==2) {
                const int need = std::max(1, capacity[2] - ammo[2]);
                reload = reloadDuration = need * 0.34f + 0.16f;
                shellTimer = 0.0f;
            } else {
                reload = reloadDuration = 1.2f;
            }
        }
        if (reload>0.f) {
            const float prevR = reload;
            reload = std::max(0.f, reload - dt);
            if (slot==2) {
                shellTimer += (prevR - reload);
                while (shellTimer >= 0.34f && ammo[2] < capacity[2]) {
                    shellTimer -= 0.34f;
                    ++ammo[2];
                    events.inserted=true;
                }
            }
            if(slot!=2 && prevR>.52f && reload<=.52f) events.inserted=true;
            if (reload==0.f) {
                ammo[slot]=capacity[slot];
                shellTimer=0.f;
                events.finished=true;
            }
        }
        return events;
    }
    bool observe(unsigned total, float x,float y,float z,bool air,bool ko,float dt) {
        bool fired=slot && total>shots;
        if (fired) { queuedTap=0; ammo[slot]=std::max(0,ammo[slot]-int(total-shots)); flash=.11f; }
        shots=total;
        float damage=ko&&!down?25.f:0.f;
        if (air) peak=airborne?std::max(peak,y):y;
        else if (airborne) damage=std::max(damage,(peak-y-2.8f)*12.f);
        if (damage>0) { health=std::max(0.f,health-damage); recovery=4; }
        down=ko; airborne=air;
        recovery=std::max(0.f,recovery-dt);
        if (!recovery && !ko && !air) health=std::min(100.f,health+8*dt);
        const auto& p=places[objective];
        arrived=std::hypot(x-p.x,z-p.z)<2.f && std::abs(y)<2;
        return fired;
    }
};
}
