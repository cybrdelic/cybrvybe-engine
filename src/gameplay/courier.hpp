#pragma once
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <string>

namespace aether {
struct Courier {
    enum Phase { Idle, Pickup, Board, Transit, Handoff, Complete, Failed };
    Phase phase=Idle;
    float elapsed{},stop{},damage{},score{},notice{};
    int vehicle=-1,completed{};
    float best{};
    bool saveFailed{};
    bool active() const { return phase>=Pickup && phase<=Handoff; }
    struct Goal { const char* label; float x,z; };
    Goal target() const {
        switch(phase){
        case Pickup:return {"Collect parcel on foot",112.f,30.f};
        case Board:return {"Enter a vehicle",103.8f,32.1f};
        case Transit:return {"Stop at west curb",81.5f,29.6f};
        default:return {"Deliver on foot",81.5f,25.6f};
        }
    }
    void toggle(){
        if(active()) { phase=Idle; return; }
        phase=Pickup; elapsed=stop=score=notice=damage=0;vehicle=-1;
    }
    bool tick(float dt,float x,float y,float z,bool inCar,bool driving,int kind,
              float speed,float condition,bool down) {
        notice=std::max(0.f,notice-dt);
        if(!active()) return false;
        const auto goal=target();
        const float distance=std::hypot(x-goal.x,z-goal.z);
        const bool street=std::abs(y)<2;
        if(phase!=Pickup) elapsed+=dt;
        if(down || elapsed>120 || (driving && vehicle>=0 && kind!=vehicle)){
            phase=Failed;notice=5;return false;
        }
        switch(phase) {
        case Pickup:
            if(!inCar && street && distance<1.8f) phase=Board;
            break;
        case Board:
            if(driving){phase=Transit;vehicle=kind;damage=condition;}
            break;
        case Transit:
            if(!inCar) { phase=Failed;notice=5;break; }
            if(driving && street && distance<3.5f && speed<.45f) stop+=dt;
            else stop=0;
            if(stop>=.75f){
                damage=std::max(0.f,condition-damage);
                phase=Handoff;
            }
            break;
        case Handoff:
            if(inCar && (distance>8 || speed>1.5f)) { phase=Failed;notice=5;break; }
            if(!inCar && street && distance<2.f){
                score=std::max(1.f,std::round(1500-8*elapsed-800*damage));
                best=std::max(best,score);
                completed=std::min(999999,completed+1);
                phase=Complete;notice=6;
                return true;
            }
            break;
        default:break;
        }
        return false;
    }
    bool read(std::istream& in){
        int n;float points;std::string version;
        in.imbue(std::locale::classic());
        if(!(in>>version>>n>>points) || version!="IVCourier1" || n<0 || n>999999 ||
            !(points>=0 && points<=1500)) return false;
        in>>std::ws;
        if(!in.eof()) return false;
        completed=n;best=points;
        return true;
    }
    void save(const std::filesystem::path& file){
        if(file.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(file.parent_path(),ec);
        saveFailed=true;
        if(ec) return;
        auto temp=file;
        temp+=".tmp";
        std::ofstream out(temp);
        out.imbue(std::locale::classic());
        out<<"IVCourier1 "<<completed<<' '<<best<<'\n';
        out.close();
        if(!out) return;
        std::filesystem::rename(temp,file,ec);
        saveFailed=bool(ec);
    }
};
}
