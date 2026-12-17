#pragma once
#include "core/engine_config.hpp"
#include <imgui.h>
#include <filesystem>
#include <cstdlib>
#include <cmath>

namespace aether::studio {
inline constexpr ImU32 text = IM_COL32(239,244,248,255);
inline constexpr ImU32 quiet = IM_COL32(188,188,194,255);
inline constexpr ImU32 accent = IM_COL32(255,202,123,255);
inline constexpr ImU32 edge = IM_COL32(255,255,255,28);
inline constexpr ImU32 selected = IM_COL32(90,67,40,255);
inline constexpr ImU32 hover = IM_COL32(66,66,71,255);
inline ImVec4 rgba(ImU32 color) { return ImGui::ColorConvertU32ToFloat4(color); }

// Called before the Vulkan font atlas upload. Always keep a built-in fallback.
inline void setup() {
    auto& io=ImGui::GetIO();
    auto& s=ImGui::GetStyle();
    ImGui::StyleColorsDark();
#ifdef _WIN32
    if (auto* dir=aether::envCStr("WINDIR")) {
        auto folder=std::filesystem::path(dir)/"Fonts";
        auto add=[&](const char* name,float size) {
            auto path=folder/name;
            std::error_code ec;
            if (std::filesystem::is_regular_file(path,ec))
                io.Fonts->AddFontFromFileTTF(path.string().c_str(),size);
        };
        add("segoeui.ttf",16);
        add("seguisb.ttf",15);
        add("seguisb.ttf",20);
    }
#endif
    if (io.Fonts->Fonts.empty()) io.Fonts->AddFontDefault();
    s.WindowPadding={12,12}; s.FramePadding={8,5}; s.ItemSpacing={8,6};
    s.ItemInnerSpacing={7,5}; s.IndentSpacing=14;
    s.WindowRounding=7; s.ChildRounding=7; s.PopupRounding=8;
    s.FrameRounding=4; s.GrabRounding=5; s.ScrollbarRounding=5;
    s.ScrollbarSize=9; s.GrabMinSize=9; s.WindowBorderSize=1;
    auto& c=s.Colors;
    c[ImGuiCol_Text]=rgba(text);
    c[ImGuiCol_TextDisabled]=rgba(quiet);
    c[ImGuiCol_WindowBg]=rgba(IM_COL32(23,23,26,240));
    c[ImGuiCol_PopupBg]=rgba(IM_COL32(26,26,29,250));
    c[ImGuiCol_Border]=c[ImGuiCol_Separator]=rgba(edge);
    c[ImGuiCol_FrameBg]=rgba(IM_COL32(46,46,50,255));
    c[ImGuiCol_FrameBgHovered]=rgba(hover);
    c[ImGuiCol_FrameBgActive]=rgba(selected);
    c[ImGuiCol_Button]=rgba(IM_COL32(55,55,60,255));
    c[ImGuiCol_ButtonHovered]=rgba(IM_COL32(71,71,77,255));
    c[ImGuiCol_ButtonActive]=rgba(selected);
    c[ImGuiCol_Header]=rgba(IM_COL32(42,42,47,255));
    c[ImGuiCol_HeaderHovered]=rgba(hover);
    c[ImGuiCol_HeaderActive]=rgba(selected);
    c[ImGuiCol_CheckMark]=rgba(accent);
    c[ImGuiCol_SliderGrabActive]=rgba(IM_COL32(142,88,30,255));
    c[ImGuiCol_SliderGrab]=rgba(IM_COL32(117,76,34,255));
    c[ImGuiCol_ScrollbarBg]={0,0,0,0};
    c[ImGuiCol_ScrollbarGrab]=rgba(IM_COL32(74,88,101,255));
}
inline ImFont* font(int idx) {
    auto& fonts=ImGui::GetIO().Fonts->Fonts;
    return fonts[idx<fonts.Size ? idx : 0];
}
inline void title(const char* label) {
    ImGui::PushFont(font(2));
    ImGui::TextUnformatted(label);
    ImGui::PopFont();
}
inline void label(const char* name) {
    ImGui::PushFont(font(1));
    ImGui::TextColored(rgba(quiet),"%s",name);
    ImGui::PopFont();
}
inline void tip(const char* msg) {
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) ImGui::SetTooltip("%s",msg);
}

enum Tool { SceneTab, Assets, Lighting, Lens, Effects, Character, Render, ToolCount };
inline constexpr const char* headings[]={"Scene","Assets","Lighting","Lens & color","Effects","Player","Rendering"};
enum Icon { Orbit=ToolCount, Drone, Play, Capture, Expand, Close, Search, Back, Forward };

// Vector marks avoid dependencies on platform symbol fonts.
inline void icon(ImDrawList& d,int type,ImVec2 at,ImU32 color) {
    auto p=[&](float x,float y){return ImVec2(at.x+x,at.y+y);};
    auto line=[&](float x,float y,float u,float v){ d.AddLine(p(x,y),p(u,v),color,1.7f); };
    auto ring=[&](float x,float y,float r){d.AddCircle(p(x,y),r,color,24,1.65f);};
    auto box=[&](float x,float y,float u,float v){d.AddRect(p(x,y),p(u,v),color,2,0,1.6f);};
    switch (type) {
    case SceneTab:
        box(-10,-8,10,8); line(-9,4,-3,-2); line(-3,-2,1,2);
        line(1,2,4,-1); line(4,-1,9,4); d.AddCircleFilled(p(4,-4),1.55f,color); break;
    case Assets:
        for(int i=0;i<2;i++)for(int j=0;j<2;j++) box(i*11-9,j*11-9,i*11-2,j*11-2); break;
    case Lighting:
        ring(0,0,5); for(int i=0;i<8;++i){float a=i*.78539816f;
            line(7.6f*std::cos(a),7.6f*std::sin(a),10*std::cos(a),10*std::sin(a));} break;
    case Lens:
        ring(0,0,9.5f); ring(0,0,4.7f); d.AddCircleFilled(p(1.5f,-1.5f),1.2f,color); break;
    case Effects:
        for(int i=0;i<2;++i){float x=i?6:-3,y=i?-6:2,r=i?3.5f:7.f;
            d.AddQuadFilled(p(x,y-r),p(x+2,y),p(x,y+r),p(x-2,y),color);
            d.AddQuadFilled(p(x-r,y),p(x,y+2),p(x+r,y),p(x,y-2),color);} break;
    case Character:
        ring(0,-5,4); d.PathArcTo(p(0,9),8,3.15f,6.28f,20); d.PathStroke(color,0,1.7f); break;
    case Render:
        for (int i=0;i<3;++i){float y=-7+i*7.f,x=i==1?4.f:-3.f;
            line(-9,y,x-2,y);line(x+2,y,9,y);ring(x,y,2);} break;
    case Orbit:
        d.AddEllipse(at,{10,5},color,-.52f,32,1.6f);d.AddCircleFilled(at,2.3f,color);break;
    case Drone:
        d.AddTriangle(p(0,-9),p(8,7),p(0,4),color,1.5f);
        line(0,-9,-8,7);line(-8,7,0,4); break;
    case Play: d.AddTriangleFilled(p(-5,-8),p(8,0),p(-5,8),color);break;
    case Capture:
        box(-10,-6,10,7);ring(0,.5f,3.7f);line(-4,-8,4,-8);break;
    case Expand:
        for(int x:{-1,1})for(int y:{-1,1}){line(4*x,8*y,8*x,8*y);line(8*x,8*y,8*x,4*y);}break;
    case Close: line(-5,-5,5,5);line(-5,5,5,-5);break;
    case Search: ring(-2,-2,5.5f);line(2,2,7,7);break;
    case Back: case Forward:{float s=type==Forward?1.f:-1.f;line(-3*s,-5,2*s,0);line(2*s,0,-3*s,5);break;}
    }
}
}
