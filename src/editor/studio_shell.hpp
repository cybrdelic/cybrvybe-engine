#pragma once
#include "editor/studio_theme.hpp"
#include "editor/ui.hpp"
#include <cstdio>
#include <cctype>
#include <cstring>
#include <algorithm>

namespace aether::studio {
constexpr ImGuiWindowFlags fixed = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
    ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus;
inline bool control(int id,const char* name,float width,bool active=false) {
    ImGui::PushID(id);
    if(active) ImGui::PushStyleColor(ImGuiCol_Button,rgba(selected));
    const bool hit=ImGui::Button(name,{width,29.f});
    if(active) ImGui::PopStyleColor();
    ImGui::PopID();
    return hit;
}

struct Layout {
    ImVec2 pos=ImGui::GetMainViewport()->WorkPos;
    ImVec2 size=ImGui::GetMainViewport()->WorkSize;
    float inset=10.f;
    float top=pos.y+inset+38.f;
    float height=std::max(100.f,size.y-58.f);
    float panelW=std::min(320.f,std::max(150.f,size.x-2*inset));
    float edgeX(float width,bool right) const {
        return pos.x+(right?size.x-inset-width:inset);
    }
};

// A single corner button is the entire idle editor hit area. The popup shares
// that edge with the active inspector, so opening it never covers both sides.
inline void chrome(StudioUI& ui,const Layout& l,PhysicalCamera& camera,Renderer& renderer,
                   float fps,EngineActions& actions,bool street) {
    constexpr float w=89, h=32;
    const auto x=l.edgeX(w,ui.rightDock);
    ImGui::SetNextWindowPos({x,l.pos.y+l.inset});
    ImGui::SetNextWindowSize({w,h});
    ImGui::SetNextWindowBgAlpha(.82f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{0,0});
    ImGui::Begin("##StudioButton",nullptr,fixed);
    ImGui::PopStyleVar();
    auto p=ImGui::GetCursorScreenPos();
    auto& d=*ImGui::GetWindowDrawList();
    if (ImGui::InvisibleButton("Studio",{w,h})) ImGui::OpenPopup("##Tools");
    const auto fg=ImGui::IsItemHovered()?accent:text;
    for(int i=-1;i<=1;i++) d.AddLine({p.x+12,p.y+16+i*4},{p.x+26,p.y+16+i*4},fg,1.5f);
    ImGui::PushFont(font(1));
    d.AddText({p.x+35,p.y+(h-ImGui::GetFontSize())*.5f},fg,"Studio");
    ImGui::PopFont();
    tip("Studio tools   /   F4 hide interface");
    const float menuW=std::min(l.panelW,218.f);
    ImGui::SetNextWindowPos({l.edgeX(menuW,ui.rightDock),l.top});
    ImGui::SetNextWindowSizeConstraints({menuW,0},{menuW,l.height});
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding,{11,10});
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,{7,4});
    if(ImGui::BeginPopup("##Tools")) {
        auto item=[&](int glyph,const char* label,const char* key="",bool on=false) {
            const auto q=ImGui::GetCursorScreenPos();
            auto& list=*ImGui::GetWindowDrawList();
            float width=ImGui::GetContentRegionAvail().x;
            ImGui::PushID(glyph);
            bool hit=ImGui::Selectable("##action",on,0,{width,24});
            ImGui::PopID();
            icon(list,glyph,{q.x+13,q.y+12},on?accent:quiet);
            const float y=q.y+(24-ImGui::GetFontSize())*.5f;
            list.AddText({q.x+34,y},text,label);
            list.AddText({q.x+width-ImGui::CalcTextSize(key).x-4,y},quiet,key);
            return hit;
        };
        if(item(Play,"Play","F3")) actions.togglePlayCharacter=true;
        if(street)tip("Triangle or V enters third person");
        if(item(Orbit,"Orbit","F1",camera.mode==CameraMode::Orbit)) {
            actions.targetCameraMode=CameraMode::Orbit; actions.setCameraMode=true;
        }
        if(item(Drone,"Drone","F2",camera.mode==CameraMode::Drone)) {
            actions.targetCameraMode=CameraMode::Drone; actions.setCameraMode=true;
        }
        ImGui::Separator();
        for (int i=0;i<ToolCount;++i) {
            const bool active=ui.inspectorOpen && ui.tool==i;
            if(item(i,headings[i],active?"Close":"",active)){
                ui.inspectorOpen=!active;
                ui.tool=i;
                ui.revealPreset=true;
            }
        }
        ImGui::Separator();
        if(item(Capture,"Capture","F12")) actions.captureScreenshot=true;
        if(item(Expand,"Hide interface","F4")) ui.visible=false;
        ImGui::Separator();
        ImGui::TextDisabled("%u x %u     %.0f fps",renderer.width(),renderer.height(),fps);
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar(2);
    ImGui::End();
}

inline bool contains(const char* name,const char* query) {
    auto eq=[](unsigned char a,unsigned char b){return std::tolower(a)==std::tolower(b);};
    auto end=name+std::strlen(name);
    return !*query || std::search(name,end,query,query+std::strlen(query),eq)!=end;
}

inline void cameraViews(StudioUI& ui,Scene& scene,PhysicalCamera& camera,EngineActions& actions,bool shortPanel) {
    const auto& shots=scene.environment().cameraPresets;
    if (shots.empty()) {ImGui::TextDisabled("No saved views in this scene.");return;}
    const int count=static_cast<int>(shots.size());
    const float full=ImGui::GetContentRegionAvail().x;
    int match=-1;
    for(int i=0;i<count;++i) {
        const auto& s=shots[i];
        if(glm::distance(camera.position,s.position)<.015f && std::abs(camera.focalLengthMm-s.focalMm)<.05f &&
           glm::dot(camera.forward(),glm::normalize(s.target-s.position))>.99995f) {match=i;break;}
    }
    if(match>=0)ui.activeCameraPreset=match;
    auto apply=[&](int i){ui.activeCameraPreset=i;actions.applyPresetIdx=i;};
    if (!shortPanel) {
        ImGui::Spacing();
        label("Camera views");
        ImGui::SameLine(full-20);
        ImGui::TextDisabled("%d",count);
    }
    const bool filtering=*ui.viewSearch!=0;
    ImGui::SetNextItemWidth(filtering?full-40:full);
    ImGui::PushStyleVar(ImGuiStyleVar_FramePadding,{31,8});
    const bool changed=ImGui::InputTextWithHint("##FindView","Find a camera view",ui.viewSearch,sizeof(ui.viewSearch));
    ImGui::PopStyleVar();
    if (changed) ui.revealPreset=!*ui.viewSearch;
    auto input=ImGui::GetItemRectMin();
    icon(*ImGui::GetWindowDrawList(),Search,{input.x+16,input.y+16},quiet);
    if (filtering) {
        ImGui::SameLine();
        if (ImGui::Button("X##clear",{32,33})) {
            ui.viewSearch[0]=0;
            ui.revealPreset=true;
        }
        tip("Clear search");
    }
    ImGui::BeginChild("##Views",{0,std::max(50.f,ImGui::GetContentRegionAvail().y)},ImGuiChildFlags_None);
    if (changed && *ui.viewSearch) ImGui::SetScrollY(0);
    int found=0;
    for (int i=0;i<count;++i) {
        const auto& shot=shots[i];
        if(*ui.viewSearch && !contains(shot.name.c_str(),ui.viewSearch))continue;
        ++found;
        auto p=ImGui::GetCursorScreenPos();
        const float width=ImGui::GetContentRegionAvail().x;
        ImGui::PushID(i);
        if (ImGui::InvisibleButton("##shot",{width,36})) apply(i);
        if (i==match && ui.revealPreset) ImGui::SetScrollHereY(.48f);
        if (ImGui::IsItemVisible()) {
            auto& list=*ImGui::GetWindowDrawList();
            const bool on=i==match;
            if (on || ImGui::IsItemHovered())
                list.AddRectFilled(p,{p.x+width,p.y+36},on?selected:hover,6);
            char index[16],mm[28];
            std::snprintf(index,sizeof(index),"%02d",i+1);
            std::snprintf(mm,sizeof(mm),"%.0f mm",shot.focalMm);
            list.AddText({p.x+9,p.y+9},on?accent:quiet,index);
            const float end=p.x+width-10-ImGui::CalcTextSize(mm).x;
            list.PushClipRect({p.x+35,p.y},{end-7,p.y+36},true);
            list.AddText({p.x+38,p.y+9},on?accent:text,shot.name.c_str());
            list.PopClipRect();
            list.AddText({end,p.y+9},on?accent:quiet,mm);
            if(ImGui::CalcTextSize(shot.name.c_str()).x>end-45-p.x)tip(shot.name.c_str());
        }
        ImGui::PopID();
    }
    if(!found) ImGui::TextWrapped("No matching views. Try a street name or house number.");
    if (ui.revealPreset && match<0) ImGui::SetScrollY(0);
    ui.revealPreset=false;
    ImGui::EndChild();
}
} // namespace aether::studio
