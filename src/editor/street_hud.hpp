#pragma once
#include "gameplay/controller.hpp"
#include <imgui.h>
#include <cmath>
#include <cstdio>

namespace aether::street_hud {
using G=StreetGame;
constexpr ImU32 ink=IM_COL32(10,21,30,240), paper=IM_COL32(249,249,241,255),
    sea=IM_COL32(101,238,198,255), sand=IM_COL32(255,195,95,255), fog=IM_COL32(181,202,206,255),
    dim=IM_COL32(29,47,57,255);
struct Canvas {
    ImDrawList* d;
    ImVec2 origin;
    float s;
    bool east=true;
    ImVec2 at(float x,float y)const{return {origin.x+x*s,origin.y+y*s};}
    void box(float x,float y,float w,float h,ImU32 c,float r=4){
        d->AddRectFilled(at(x,y),at(x+w,y+h),c,r*s);
    }
    void line(float x,float y,float a,float b,ImU32 c,float t=1){
        d->AddLine(at(x,y),at(a,b),c,t*s);
    }
    void text(float x,float y,float size,ImU32 c,const char* str,float align=0,bool shadow=false){
        auto* font=ImGui::GetFont();
        ImVec2 p=at(x,y);
        p.x-=align*font->CalcTextSizeA(size*s,10000,0,str).x;
        if(shadow) d->AddText(font,size*s,{p.x+1,p.y+1},ink,str);
        d->AddText(font,size*s,p,c,str);
    }
    void pin(float x,float y,ImU32 color,float r=7){
        d->AddQuadFilled(at(x,y-r),at(x+r,y),at(x,y+r),at(x-r,y),color);
        d->AddCircleFilled(at(x,y),r*s*.38f,ink);
    }
        static constexpr float lots[][4]={
            {31,-14,42,5},{45,-14,57,7},{61,-9,73,10},{78,-8,100,15},
            {106,-2,118,18},{122,-3,134,19},{136,-14,146,24},{152,4,164,13},
            {44,47,54,75},{56,41,62,69},{64,40,70,67},{76,43,82,74},
            {83,44,89,74},{91,45,96,76},{97,48,103,77},{106,45,111,75},
            {113,49,118,76},{121,48,126,77},{128,54,134,76},{135,51,141,77},
#include "east_lots.inl"
        };
    void title(float x,float y,float size,ImU32 color,const char* str,float align=0) {
        const int start=d->VtxBuffer.Size;
        text(x+1,y+1,size,ink,str,align);
        text(x-.6f,y-.4f,size,ink,str,align);
        text(x,y,size,color,str,align);
        text(x+.45f,y,size,color,str,align);
        for(int i=start;i<d->VtxBuffer.Size;++i){
            auto& p=d->VtxBuffer[i].pos;
            p.x+=.21f*(at(x,y+size*.55f).y-p.y);
        }
    }
    void radar(float cx,float cy,glm::vec3 pos,glm::vec3 f,const G::Place& p,float hp,float speed) {
        constexpr float R=62.f, pi=3.14159265f;
        const auto C=at(cx,cy);
        const float k=1.43f;
        const glm::vec2 dir=glm::normalize(glm::vec2(f.x,f.z));
        auto local=[&](float x,float z){
            const glm::vec2 v(x-pos.x,z-pos.z);
            return k*glm::vec2(glm::dot(v,glm::vec2(-dir.y,dir.x)),-glm::dot(v,dir));
        };
        auto pixel=[&](glm::vec2 a){return at(cx+a.x,cy+a.y);};
        d->AddCircleFilled(C,(R+2.5f)*s,ink,88);
        d->AddCircleFilled(C,R*s,IM_COL32(46,47,47,238),88);
        // Clip street and parcel footprints to the circular chart in map space.
        auto poly=[&](glm::vec2 a,glm::vec2 b,glm::vec2 c,glm::vec2 e,ImU32 col){
            glm::vec2 q[2][56]={{a,b,c,e}};
            int n=4;
            for(int j=0;j<44 && n>=3;j++){
                const float angle=2*pi*j/44.f;
                glm::vec2 normal(std::cos(angle),std::sin(angle));
                auto in=q[j%2], dest=q[(j+1)%2];
                int m=0;
                for(int i=0;i<n;i++){
                    auto u=in[i],v=in[(i+1)%n];
                    float du=glm::dot(u,normal)-R+.3f,dv=glm::dot(v,normal)-R+.3f;
                    if(du<=0)dest[m++]=u;
                    if((du<=0)!=(dv<=0))dest[m++]=glm::mix(u,v,du/(du-dv));
                }
                n=m;
            }
            if(n<3)return;
            ImVec2 verts[56];
            for(int i=0;i<n;i++)verts[i]=pixel(q[0][i]);
            d->AddConvexPolyFilled(verts,n,col);
        };
        for(const auto& a:lots) {
            if(!east && a[0]>200)continue;
            auto c=local((a[0]+a[2])*.5f,(a[1]+a[3])*.5f);
            if(glm::length(c)>R+28)continue;
            for(float pad : {0.f,.8f}){
                float x=a[0]+pad,z=a[1]+pad,X=a[2]-pad,Z=a[3]-pad;
                poly(local(x,z),local(X,z),local(X,Z),local(x,Z),
                    pad?IM_COL32(105,103,94,236):IM_COL32(193,180,155,222));
            }
        }
        constexpr float road[][2]={{28,19},{88,31},{119,35},{177,47},{228,54.35f},{263,60.73f},{340,74.65f},{443,91.77f}};
        constexpr float inland[][2]={{-9,-62},{219,-62},{345,-62},{448,-61},{448,6},{446,11},{442,13},{378,12},{219,12}};
        constexpr float cross[][2]={{220,-112},{219,-62},{219,12},{217,52}};
        auto drawRoad=[&](const auto& road,float radius){
        for(int i=0;i+1<int(std::size(road)) && (east || i<3);i++){
            const auto a=local(road[i][0],road[i][1]),b=local(road[i+1][0],road[i+1][1]);
            const auto m=k*radius*glm::normalize(glm::vec2(a.y-b.y,b.x-a.x));
            poly(a-m,b-m,b+m,a+m,radius>5?IM_COL32(126,121,112,255):IM_COL32(232,219,193,255));
        }
        };
        for(float radius : {6.f,4.2f}){
            drawRoad(road,radius); if(east){drawRoad(inland,radius); drawRoad(cross,radius);}
        }
        auto goal=local(p.x,p.z);
        const float dist=glm::length(goal);
        if(dist>R-7)goal*=(R-7)/dist;
        d->AddLine(C,pixel(goal),ink,4.8f*s);
        d->AddLine(C,pixel(goal),sea,2.6f*s);
        if(dist>8){pin(cx+goal.x,cy+goal.y,ink,6);pin(cx+goal.x,cy+goal.y,sand,4.4f);}
        for(float r:{9.5f,7.f})
            d->AddTriangleFilled(at(cx,cy-r),at(cx+r*.76f,cy+r*.69f),at(cx-r*.76f,cy+r*.69f),r>8?ink:paper);
        d->AddCircle(C,(R+.5f)*s,paper,88,.72f*s);
        for(int i=0;i<96;i++){
            float a=i*pi/48.f, t=(i%24==0)?5.f:(i%4?1.f:2.5f);
            glm::vec2 n(std::cos(a),std::sin(a));
            d->AddLine(pixel(n*(R-1.f)),pixel(n*(R+t)),paper,s*.62f);
        }
        auto north=glm::vec2(-dir.x,dir.y)*(R-10.f);
        title(cx+north.x,cy+north.y-5,10,paper,"N",.5f);
        auto arc=[&](float a,float b,ImU32 col,float weight){
            if(b<=a)return;
            d->PathArcTo(C,(R+6)*s,a,b,38);d->PathStroke(col,0,weight*s);
        };
        arc(.68f,1.52f,ink,6);arc(1.62f,2.46f,ink,6);
        arc(2.46f-.84f*std::clamp(hp*.01f,0.f,1.f),2.46f,hp<30?IM_COL32(255,87,64,255):sea,3.5f);
        arc(.68f,.68f+.84f*std::clamp(speed,0.f,1.f),sand,3.5f);
    }
    void map(float cx,float cy,float w,float h,glm::vec3 pos,glm::vec3 f,int chosen,bool big,
             const std::vector<WorldWaypoint>& waypoints,const std::vector<WorldMapLabel>& labels){
        auto wpAt=[&](int idx)->std::pair<float,float>{
            if(idx>=0 && static_cast<std::size_t>(idx)<waypoints.size()) return {waypoints[idx].x,waypoints[idx].z};
            const int clamped=std::clamp(idx,0,2);
            return {G::places[clamped].x,G::places[clamped].z};
        };
        const auto [tx,tz]=wpAt(chosen);
        float mx=big?(pos.x+tx)*.5f:pos.x, mz=big?(pos.z+tz)*.5f:pos.z;
        float k=big?std::min(w/(65+std::abs(pos.x-tx)),h/(47+std::abs(pos.z-tz))):1.95f;
        auto x=[&](float a){return cx+(a-mx)*k;};
        auto y=[&](float b){return cy+(b-mz)*k;};
        box(cx-w/2-3,cy-h/2-3,w+6,h+6,ink,6);
        d->PushClipRect(at(cx-w/2,cy-h/2),at(cx+w/2,cy+h/2),true);
        box(cx-w/2,cy-h/2,w,h,IM_COL32(40,62,67,253),0);
        // Plan extents from the block's Joinery meshes, in world metres.
        for(auto& a:lots) if(east || a[0]<=200) box(x(a[0]),y(a[1]),(a[2]-a[0])*k,(a[3]-a[1])*k,IM_COL32(72,97,99,255),1);
        for(int i=0;i<2;i++){
            float t=k*(i?7.f:9.f);
            auto c=i?IM_COL32(117,137,140,255):IM_COL32(177,187,180,255);
            line(x(28),y(19),x(88),y(31),c,t);
            line(x(87),y(31),x(119),y(35),c,t);
            line(x(118),y(35),x(177),y(47),c,t);
            if(!east)continue;
            line(x(177),y(47),x(228),y(54.35f),c,t);
            line(x(228),y(54.35f),x(340),y(74.65f),c,t);
            line(x(340),y(74.65f),x(443),y(91.77f),c,t);
        }
        if(big){
            for(const auto& lbl:labels){
                text(x(lbl.x),y(lbl.z),lbl.bold?13.f:14.f,lbl.bold?paper:fog,lbl.text.c_str(),.5f,lbl.bold);
            }
        }
        const int wpCount = waypoints.empty() ? 3 : static_cast<int>(waypoints.size());
        if(big) for(int i=0;i<wpCount;++i) if(i!=chosen) {
            const auto [wx,wz]=wpAt(i);
            pin(x(wx),y(wz),fog,5);
        }
        pin(std::clamp(x(tx),cx-w/2+8,cx+w/2-8),std::clamp(y(tz),cy-h/2+8,cy+h/2-8),sand);
        float px=x(pos.x),py=y(pos.z),a=std::atan2(f.z,f.x);
        for(float r:{11.f,8.f})
            d->AddTriangleFilled(at(px+r*std::cos(a),py+r*std::sin(a)),
                at(px+r*std::cos(a+2.42f),py+r*std::sin(a+2.42f)),
                at(px+r*std::cos(a-2.42f),py+r*std::sin(a-2.42f)),r>9?ink:sea);
        text(cx-w/2+7,cy-h/2+5,13,paper,"N",0,true);
        d->PopClipRect();
    }
};

// The HUD and pause guide share the same rows. Reserve space below the
// radar and telemetry, leaving the projection center unchanged.
struct Binding { const char* action; const char* keys; };
inline void controls(Canvas& c, const GameplayController& ctl, float w, float bottom, bool guide=false, bool hasStreet=true) {
    const bool drive = ctl.vehicles.isInVehicle();
    const Binding foot[] = {
        {"Move","LS / WASD"},{"Look","RS / Mouse"},{"Run","L3"},{"Sprint","Hold L3 / Shift"},
        {"Walk","Alt"},{"Auto sprint",ctl.autoSprint?"Caps ON":"Caps OFF"},
        {"Jump","Cross / Space"},{"Crouch / slide","Circle / C / Ctrl"},{"Flip","R1+Cross / Alt+Space"},
        {"Parkour","Left / H"},{"Door","Right / E"},{"Enter","Triangle / F"},
        {"Wheel","L1 / Q"},{"Select",G::choices==6?"RS / Mouse / 1-6":"RS / Mouse / 1-5"},{"Combat","Square / Z"},{"Aim","L2 / RMB"},
        {"Fire","R2 / LMB"},{"Reload","L2+Square / R"},
        {"View","Touch / V"},{"Aim view","L2+R3 / V"},{"Shoulder","L2+Left / X"},{"Zoom","L2+Up / B"},
        {"Light","Up / L"},{"Trial","Down / Y"},
        {hasStreet?"Map":"World Overlay",hasStreet?"Pause / M":"M"},{"Pause","Options / Esc"},{"Guide / Studio","F6 / Tab"},
        {hasStreet?"Courier":"Season",hasStreet?"F7":"F10 / N"},{hasStreet?"Save":"Time of Day",hasStreet?"F8":"F9"},{"Strafe lock","N key"}
    };
    const Binding car[] = {
        {"Steer","LS / A D"},{"Accelerate","R2 / W"},{"Brake / reverse","L2 / S"},
        {"Handbrake","R1 / Space"},{"Horn","L3 / E"},{"Exit","Triangle / F"},
        {"Orbit","RS / Mouse"},{"View","Touch / V"},{"Rear view","R3 / C"},
        {"Turn","O+Left/Right | , ."},{"Hazard","O+Down | /"},{"Lights","Right / H"},{"RAV4 lock","Up / B"},{"Handling","Left / G"},
        {"Manual","Cross / N"},{"Downshift","L1 / ["},{"Upshift","Square / ]"},
        {"Trial","Down / T"},{hasStreet?"Courier":"Season",hasStreet?"F7":"F10"},{hasStreet?"Save":"Time of Day",hasStreet?"F8":"F9"},
        {hasStreet?"Map":"World Overlay",hasStreet?"Pause / M":"M"},{"Pause","Options / Esc"},{"Guide / Studio","F6 / Tab"}
    };
    const auto* entries = drive ? car : foot;
    const int count = drive ? int(sizeof car/sizeof *car) : int(sizeof foot/sizeof *foot);
    const int columns = guide ? 3 : drive ? 4 : 5;
    const int rows = (count+columns-1)/columns;
    const float pitch = guide ? 27.f : 14.f;
    const float width = guide ? 704.f : w-16.f;
    const float left = (w-width)*.5f, top = bottom-rows*pitch-12.f, cell=width/columns;
    c.box(left,top,width,rows*pitch+12.f,ink,5.f);
    for(int col=1;col<columns;++col)
        c.line(left+col*cell,top+6,left+col*cell,bottom-6,dim);
    for(int i=0;i<count;++i){
        const auto& e=entries[i];
        const float x=left+(i/rows)*cell+7.f, y=top+5+(i%rows)*pitch;
        const auto measure=[&](const char* t){return ImGui::GetFont()->CalcTextSizeA(12*c.s,10000,0,t).x/c.s;};
        const float size=std::min(guide?15.f:11.5f,12.f*(cell-20)/(measure(e.action)+measure(e.keys)));
        c.text(x,y,size,paper,e.action);
        c.text(x+cell-14,y,size,sea,e.keys,1.f);
    }
}
inline void draw(const Scene& scene,const GameplayController& ctl,const PhysicalCamera& camera,bool visible,float realFps,bool generated){
    const bool east = scene.eastInstalled;
    const bool hasStreet = scene.worldProfile().hasStreetNpcsAndTraffic;
    const IWorldModule* worldMod = scene.activeWorldModule();
    const std::vector<WorldWaypoint> waypoints = worldMod ? worldMod->mapWaypoints() : std::vector<WorldWaypoint>{};
    const std::vector<WorldMapLabel> mapLabels = worldMod ? worldMod->mapLabels() : std::vector<WorldMapLabel>{};
    const auto& g=ctl.game;
    auto* vp=ImGui::GetMainViewport();
    const float scale=std::max(.05f,std::min(vp->Size.x/760.f,vp->Size.y/560.f));
    Canvas c{ImGui::GetForegroundDrawList(),vp->Pos,scale,east};
    const float w=vp->Size.x/scale,h=vp->Size.y/scale,x=w/2,y=h/2;
    const auto pos=ctl.character.position, f=camera.forward();
    G::Place p = (g.objective >= 0 && static_cast<std::size_t>(g.objective) < waypoints.size())
        ? G::Place{waypoints[g.objective].label.c_str(), waypoints[g.objective].x, waypoints[g.objective].z}
        : G::places[std::clamp(g.objective, 0, 2)];
    char buf[100];
    if(g.screen==G::Play){
        controls(c,ctl,w,h-5,false,hasStreet);
        if(!visible) return;
        const float hudBottom=h-101;
        const auto* activeVeh = ctl.vehicles.isInVehicle() ? ctl.vehicles.activeVehicle() : nullptr;
        using Trial = handling::Trial;
        const auto& trial = activeVeh ? activeVeh->trial : ctl.footTrial;
        const auto& job=ctl.courier;
        const bool trialNav = trial.phase==Trial::Ready || trial.phase==Trial::Running;
        const bool navigating=(hasStreet && job.active()) || trialNav;
        float markerY=1.65f;
        if(hasStreet && job.active()){
            const auto goal=job.target();
            p={goal.label,goal.x,goal.z};
            if(job.phase==Courier::Board){
                float nearest=1e9f;
                for(const auto& car:ctl.vehicles.vehicles()){
                    const auto d=std::hypot(pos.x-car.x,pos.z-car.z);
                    if(d<nearest){nearest=d;p.x=car.x;p.z=car.z;}
                }
            }
            const char* label=job.phase==Courier::Handoff && activeVeh ? "Exit the vehicle" :
                              job.phase==Courier::Transit && job.stop>0 ? "Hold still" : goal.label;
            std::snprintf(buf,sizeof buf,"%s   %.1fs   F7 Cancel",label,std::max(0.f,120.f-job.elapsed));
            c.title(x,56,14,sand,buf,.5f);
        } else if(hasStreet && job.notice>0){
            if(job.phase==Courier::Complete)
                std::snprintf(buf,sizeof buf,"Delivered  %.0f   Best %.0f   Jobs %d%s",job.score,job.best,job.completed,job.saveFailed?"  Unsaved":"");
            else std::snprintf(buf,sizeof buf,"Delivery failed   F7 Retry");
            c.title(x,56,14,sand,buf,.5f);
        }
        if(trialNav && !(hasStreet && job.active())){
            const auto& gate=trial.points[trial.next];
            p={"Time trial",gate.x,gate.z};
            markerY=gate.y+1.4f;
        }
        const auto vel=ctl.character.velocity;
        const float speed = activeVeh
            ? std::clamp(std::hypot(activeVeh->vx, activeVeh->vz) / 48.0f, 0.0f, 1.0f)
            : (std::hypot(vel.x,vel.z)/std::max(.1f,ctl.character.sprintSpeed));
        if(hasStreet) c.radar(84,hudBottom-86,pos,f,p,g.health,speed);
        const float heading=std::atan2(f.x,-f.z)*57.29578f;
        const char* dirs[]={"N","NE","E","SE","S","SW","W","NW"};
        for(int i=0;i<72;i++){
            float diff=std::remainder(float(i)*5.f-heading,360.f);
            if(std::abs(diff)>57)continue;
            float u=x+diff*2.74f;
            if(i%9==0)c.title(u,18,13,paper,dirs[i/9],.5f);
            float top=i%3?33.f:30.f;
            c.line(u,top,u,36,ink,2);c.line(u,top,u,35.7f,paper,.85f);
        }
        const float dx=p.x-pos.x,dz=p.z-pos.z,dist=std::hypot(dx,dz);
        const float delta=std::remainder(std::atan2(dx,-dz)*57.29578f-heading,360.f);
        if(navigating || (hasStreet && !g.arrived)) {
            float u=x+std::clamp(delta*2.74f,-157.f,157.f);
            c.pin(u,11,ink,6);c.pin(u,11,sand,4.8f);
        }
        if(realFps>0) {
            std::snprintf(buf,sizeof buf,"%.0f FPS",realFps);
            c.title(w-16,13,14,paper,buf,1);
            c.line(w-79,25,w-73,15,ink,3);c.line(w-79,25,w-73,15,sea,1.8f);
            if(generated)c.title(w-16,29,11,sea,"2x FG",1);
        }
        auto clip=camera.projMatrix()*camera.viewMatrix()*glm::vec4(p.x,markerY,p.z,1);
        if(!g.aiming && (navigating || (hasStreet && !g.arrived)) && clip.w>.03f && std::abs(clip.x)<clip.w*.88f && std::abs(clip.y)<clip.w*.72f) {
            const float u=x*(1+clip.x/clip.w),v=y*(1+clip.y/clip.w);
            if(std::hypot(u-x,v-y)>36){
                std::snprintf(buf,sizeof buf,"%.0f m",dist);
                c.pin(u,v,ink,7); c.pin(u,v,sand,5.5f); c.title(u,v+8,12,paper,buf,.5f);
            }
        }
        if(hasStreet && g.arrived && !navigating)c.title(21,hudBottom-172,13,sea,p.name);
        if(!ctl.doorPromptText.empty()) {
            const float bw = std::max(150.f, float(ctl.doorPromptText.size()) * 7.6f + 26.f);
            c.box(x - bw * 0.5f, hudBottom- 76.f, bw, 25.f, IM_COL32(10, 21, 30, 206), 6.f);
            c.line(x - bw * 0.5f + 6.f, hudBottom- 76.f, x + bw * 0.5f - 6.f, hudBottom- 76.f, sea, 1.4f);
            c.title(x, hudBottom- 71.f, 12.5f, paper, ctl.doorPromptText.c_str(), .5f);
        }
        if(g.saveNotice>0) c.title(x,hudBottom-106,13,sea,
            g.saveOk?"Saved doors and glass":"Could not save doors and glass",.5f);
        if(g.denied>0)c.title(x,hudBottom-52,14,sand,"No clear landing",.5f);
        {
            const char key=activeVeh?'T':'Y';
            switch(trial.phase) {
            case Trial::Idle: std::snprintf(buf,sizeof buf,"%c  Record time trial",key); break;
            case Trial::Record: std::snprintf(buf,sizeof buf,"RECORD  %d gates   %c  %s",trial.count,key,trial.count<3?"Cancel":"Set finish"); break;
            case Trial::Finish: std::snprintf(buf,sizeof buf,"FINISH %.2fs   BEST %.2fs   %c Retry",trial.elapsed,trial.best,key); break;
            default:
                std::snprintf(buf,sizeof buf,"%s  %d/%d   %.0fm  %s %.0f deg   %.2fs   %c Cancel",
                    trial.phase==Trial::Ready?"START":"GATE",trial.next+1,trial.count,trial.distance,
                    trial.bearing>0?"L":"R",std::abs(trial.bearing),trial.phase==Trial::Running?trial.elapsed:0.f,key);
            }
            c.title(w-20,activeVeh?hudBottom-146:54,11.f,sand,buf,1);
            if(trial.saveFailed) c.title(w-20,activeVeh?hudBottom-161:69,10.f,sand,"Trial file unavailable",1);
        }
        if (activeVeh) {
            // Sleek Coastal Vehicle Telemetry HUD (Speed KM/H, Gear, RPM bar, Twin-Turbo / AWD / 4x4 badge & Damage!)
            const float kmh = std::hypot(activeVeh->vx, activeVeh->vz) * 3.6f;
            const float rpmFrac = std::clamp((activeVeh->rpm - 700.f) / std::max(1000.f, activeVeh->profile.redlineRPM - 700.f), 0.f, 1.f);
            c.title(w-20, hudBottom-98, 11.5f, sea, activeVeh->profile.displayName.c_str(), 1);
            std::snprintf(buf, sizeof buf, "%03.0f", kmh);
            c.title(w-66, hudBottom-77, 42, (rpmFrac > 0.88f) ? sand : paper, buf, 1);
            c.title(w-20, hudBottom-58, 12.5f, fog, "KM/H", 1);
            if (activeVeh->range == 'D') std::snprintf(buf, sizeof buf, "%c%d", activeVeh->manual?'M':'D', activeVeh->gear + 1);
            else std::snprintf(buf, sizeof buf, "%c", activeVeh->range);
            c.title(w-20, hudBottom-78, 19, sand, buf, 1);
            for (int i = 0; i < 10; ++i) {
                float u = w - 114.f + i * 9.4f;
                c.line(u, hudBottom-24, u+5, hudBottom-32, ink, 5.2f);
                ImU32 barCol = ((i + .5f) < 10.f * rpmFrac) ? ((i >= 8) ? IM_COL32(255,95,72,255) : (i >= 6 ? sand : sea)) : dim;
                c.line(u, hudBottom-24, u+5, hudBottom-32, barCol, 3.2f);
            }
            if (activeVeh->profile.hasTurbo) {
                std::snprintf(buf, sizeof buf, "2JZ TWIN-TURBO  %.1f PSI   %s", activeVeh->turboBoost * 18.0f, ctl.vehicleCockpitView ? "COCKPIT" : "CHASE");
                c.title(w-20, hudBottom-112, 10.2f, activeVeh->turboBoost > 0.35f ? sand : fog, buf, 1);
            } else if (activeVeh->profile.kind == 1) {
                std::snprintf(buf, sizeof buf, "%s   %s", activeVeh->awdLock ? "4WD LOCKED" : "AUTO AWD", ctl.vehicleCockpitView ? "COCKPIT" : "CHASE");
                c.title(w-20, hudBottom-112, 10.2f, activeVeh->awdLock ? sand : fog, buf, 1);
            } else {
                std::snprintf(buf, sizeof buf, "GO-DEVIL 4x4   %s", ctl.vehicleCockpitView ? "COCKPIT" : "CHASE");
                c.title(w-20, hudBottom-112, 10.2f, fog, buf, 1);
            }
            const auto& hs = activeVeh->handlingState;
            std::snprintf(buf,sizeof buf,"%s   %.0f deg   %.1fs   BEST %.1fs",hs.name(),std::abs(hs.beta)*57.29578f,hs.driftTime,hs.bestTime);
            c.title(w-20,hudBottom-128,11.f,hs.driftTime>0?sand:fog,buf,1);
            return;
        }
        if(g.slot){
            static constexpr const char* labels[]={"","MK18 CARBINE","M4 SHOTGUN","2011 SIDEARM"};
            c.title(w-20,hudBottom-92,11,g.aiming?sea:fog,g.art==2?"VESPER":g.art==1?"SLATE":labels[std::clamp(g.slot,0,3)],1);
            std::snprintf(buf,sizeof buf,"%02d",g.ammo[g.slot]);
            c.title(w-58,hudBottom-73,41,g.flash?sand:paper,buf,1);
            std::snprintf(buf,sizeof buf,"/ %02d",G::capacity[g.slot]);
            c.title(w-20,hudBottom-59,18,paper,buf,1);
            const float fill=g.reload?std::clamp(1.f-g.reload/std::max(.001f,g.reloadDuration),0.f,1.f):float(g.ammo[g.slot])/G::capacity[g.slot];
            for(int i=0;i<8;i++){
                float u=w-90+i*8.6f;
                c.line(u,hudBottom-24,u+5,hudBottom-31,ink,5);
                c.line(u,hudBottom-24,u+5,hudBottom-31,(i+.5f)<8*fill?(g.reload?sea:paper):dim,3);
            }
            if(!g.ammo[g.slot]&&!g.reload)c.title(w-20,hudBottom-106,13,sand,"Reload   R / L2+Square",1);
            else if(g.aiming && ctl.character.firstPerson && g.slot==1)
                c.title(w-20,hudBottom-106,10.5f,ctl.character.opticMagnified()?sand:sea,
                        ctl.character.opticMagnified()?"3x G33 MAG   B":"1x EOTECH   B",1);
            else if(g.aiming && !ctl.character.firstPerson)
                c.title(w-20,hudBottom-106,10.5f,fog,"V / R3 Optic   X / L2+Left Shoulder",1);
        }
        // Dynamic hip-fire/OTS tactical reticle ONLY when NOT looking through a physical 1P path-traced firearm optic!
        // In 1st-person ADS, the 3D AR-coated optical glass & collimated laser reticle are rendered natively in the path tracer (ZERO 2D overlays!).
        const float adsA = ctl.character.adsAlpha();
        const float spread = ctl.character.reticleSpread01();
        const float hitA = ctl.character.hitMarkerAlpha();
        const bool opticView = ctl.character.firstPerson && g.slot && (g.aiming || adsA > 0.35f);
        if (!activeVeh && !opticView) {
            if (!g.slot) {
                c.d->AddCircleFilled(c.at(x,y),2.7f*scale,ink);
                c.d->AddCircleFilled(c.at(x,y),1.7f*scale,paper);
            } else {
                const ImU32 retCol = g.flash ? sand : paper;
                auto tick = [&](float x0, float y0, float x1, float y1, float thick) {
                    c.line(x0, y0, x1, y1, IM_COL32(8, 14, 18, 200), thick + 1.4f);
                    c.line(x0, y0, x1, y1, retCol, thick);
                };
                if (g.slot == 2) {
                    // Benelli M4 Scatter Shotgun: true buckshot dispersion ring + center bead
                    const float rad = (17.5f * (1.f - 0.38f * adsA) + spread * 14.0f) * scale;
                    c.d->AddCircle(c.at(x,y), rad, IM_COL32(8, 14, 18, 195), 40, 2.8f * scale);
                    c.d->AddCircle(c.at(x,y), rad, retCol, 40, 1.35f * scale);
                    c.d->AddCircleFilled(c.at(x,y), 2.3f * scale, ink);
                    c.d->AddCircleFilled(c.at(x,y), 1.4f * scale, retCol);
                } else if (g.slot == 3) {
                    // CYBR-2011 Sidearm: compact open-top 3-tick precision sight + crisp dot
                    const float gap = (7.2f * (1.f - 0.50f * adsA) + spread * 10.5f);
                    const float len = 5.4f - 1.3f * adsA;
                    tick(x - gap - len, y, x - gap, y, 1.45f);
                    tick(x + gap, y, x + gap + len, y, 1.45f);
                    tick(x, y + gap, x, y + gap + len, 1.45f);
                    c.d->AddCircleFilled(c.at(x,y), 2.3f * scale, ink);
                    c.d->AddCircleFilled(c.at(x,y), 1.35f * scale, retCol);
                } else {
                    // MK18 Carbine: crisp 4-tick dynamic tactical crosshair tightening cleanly in OTS ADS
                    const float gap = (8.5f * (1.f - 0.56f * adsA) + spread * 13.0f);
                    const float len = 6.8f - 2.0f * adsA;
                    tick(x - gap - len, y, x - gap, y, 1.45f);
                    tick(x + gap, y, x + gap + len, y, 1.45f);
                    tick(x, y - gap - len, x, y - gap, 1.45f);
                    tick(x, y + gap, x, y + gap + len, 1.45f);
                    c.d->AddCircleFilled(c.at(x,y), 2.2f * scale, ink);
                    c.d->AddCircleFilled(c.at(x,y), 1.3f * scale, retCol);
                }
            }
        }
        if (hitA > 0.02f) {
            const float r0 = (4.0f + (1.f - hitA) * 3.0f);
            const float r1 = r0 + 5.2f;
            const int a255 = int(std::clamp(hitA * 255.f, 0.f, 255.f));
            const ImU32 hmInk = IM_COL32(10, 14, 18, a255);
            const ImU32 hmCol = IM_COL32(255, 198, 96, a255);
            for (int k = 0; k < 4; ++k) {
                const float sx = (k & 1) ? 1.f : -1.f;
                const float sy = (k & 2) ? 1.f : -1.f;
                c.line(x + sx * r0, y + sy * r0, x + sx * r1, y + sy * r1, hmInk, 2.8f);
                c.line(x + sx * r0, y + sy * r0, x + sx * r1, y + sy * r1, hmCol, 1.5f);
            }
        }
        if (g.reload > 0.f && g.slot) {
            const float prog = std::clamp(1.f - g.reload / std::max(.001f,g.reloadDuration), 0.f, 1.f);
            const float rRel = 14.5f * scale;
            const float a0 = -1.5707963f;
            c.d->PathArcTo(c.at(x,y), rRel, a0, a0 + 6.2831853f * prog, 32);
            c.d->PathStroke(ink, 0, 3.4f * scale);
            c.d->PathArcTo(c.at(x,y), rRel, a0, a0 + 6.2831853f * prog, 32);
            c.d->PathStroke(sea, 0, 1.8f * scale);
        }
        return;
    }
    c.box(0,0,w,h,IM_COL32(7,12,15,194),0);
    if(g.screen==G::Wheel){
        for(int i=0;i<G::choices;i++){
            const int preset=G::preset(i);
            const float a=G::angle(i), half=G::sector(i)*.5f-.035f;
            bool hot=g.hover==i;
            c.d->PathArcTo(c.at(x,y),124.5f*scale,a-half,a+half,52);
            c.d->PathStroke(hot?sea:ink,0,91.f*scale);
            if(hot){
                c.d->PathArcTo(c.at(x,y),176*scale,a-half+.03f,a+half-.03f,48);
                c.d->PathStroke(paper,0,2.f*scale);
            }
            float u=x+119*std::cos(a),v=y+119*std::sin(a);
            c.text(u,v-17,19,hot?ink:paper,G::gear[i],.5f);
            if(i)std::snprintf(buf,sizeof buf,"%d / %d",g.ammo[preset],G::capacity[preset]);
            else std::snprintf(buf,sizeof buf,"Unarmed");
            c.text(u,v+6,14,hot?dim:fog,buf,.5f);
        }
        c.d->AddCircleFilled(c.at(x,y),73*scale,ink,72);
        c.text(x,y-23,13,sea,"EQUIP",.5f);
        c.text(x,y-3,23,paper,G::gear[g.hover],.5f);
        c.text(x,y+198,16,paper,"Mouse / Right stick     Release Q / L1 to equip",.5f,true);
        return;
    }
    bool map=hasStreet && g.screen==G::Map,guide=g.screen==G::Guide;
    float a=x-(map?321.f:guide?352.f:174.f), b=y-(guide?222.f:177.f);
    c.line(a+28,b+12,a+56,b+12,sea,3);
    const std::string worldBanner = scene.worldProfile().displayName.empty() ? std::string("CYBRVYBE WORLD") : scene.worldProfile().displayName;
    c.text(a+26,b+22,14,sea,worldBanner.c_str());
    c.title(a+25,b+41,39,paper,map?"Waypoints":guide?"Controls":"Paused");
    if(guide){
        controls(c,ctl,w,b+390,true,hasStreet);
    }else{
        const char* streetLabels[]={"Resume","Map","Controls","Return to Studio"};
        const char* openLabels[]={"Resume","Controls","Return to Studio"};
        const char** labels = hasStreet ? streetLabels : openLabels;
        const int wpCount = waypoints.empty() ? 3 : static_cast<int>(waypoints.size());
        const int rowCount = map ? wpCount : (hasStreet ? 4 : 3);
        if(map)c.map(a+438,y+13,344,213,pos,f,g.row,true,waypoints,mapLabels);
        for(int i=0;i<rowCount;i++){
            float v=b+102.f+float(i)*49.f;
            if(i==g.row)c.line(a+23,v+30,a+32,v+10,sea,3);
            const char* rowText = labels[i];
            if (map) {
                rowText = (static_cast<std::size_t>(i) < waypoints.size()) ? waypoints[i].label.c_str() : G::places[std::clamp(i,0,2)].name;
            }
            c.title(a+42,v+9,i==g.row?24.f:20.f,i==g.row?sea:paper,rowText);
        }
        if(map) c.text(a+25,b+264,16,sand,"Select to track on foot");
    }
    c.text(a+26,2*y-b-37,16,fog,guide?"Back    Esc / Circle":map?"Up / Down      Set   Enter / Cross      Back   Esc / Circle":"Up / Down      Select   Enter / Cross");
}
}
