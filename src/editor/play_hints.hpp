#pragma once

#include <imgui.h>
#include <algorithm>
#include <cmath>

namespace aether::play_hints {

enum class Face { None, Cross, Circle, Triangle, Square };
struct Binding {
    const char* action;
    const char* pad;
    const char* key;
    Face face = Face::None;
};

inline constexpr Binding common[] = {
    {"Move",         "Left stick",  "WASD"},
    {"Look",         "Right stick", "Mouse"},
    {"Sprint",       "R2 / L3",     "Shift"},
    {"Jump",         "Cross",       "Space", Face::Cross},
    {"Crouch / slide","Circle",     "Ctrl / C", Face::Circle},
    {"Switch view",  "Triangle",    "V", Face::Triangle},
    {"Flashlight",   "D-pad up",    "F"}
};
inline constexpr Binding parkour{"Parkour", "D-pad left", "H"};
inline constexpr Binding wave{"Wave", "Square", "E", Face::Square};
inline constexpr Binding leave{"Exit Play", "Options", "Tab"};

// Draw the face symbols directly. The bundled font lacks the PS shapes.
inline void symbol(ImDrawList& dl, Face face, float x, float y, float r) {
    const float w = std::max(1.5f, r * .34f);
    switch (face) {
    case Face::Cross:
        r *= .84f;
        dl.AddLine({x-r,y-r}, {x+r,y+r}, IM_COL32(126,185,255,255), w);
        dl.AddLine({x-r,y+r}, {x+r,y-r}, IM_COL32(126,185,255,255), w);
        break;
    case Face::Circle:
        dl.AddCircle({x,y},r,IM_COL32(255,134,127,255),20,w);
        break;
    case Face::Triangle:
        dl.AddTriangle({x,y-r},{x+r,y+r*.8f},{x-r,y+r*.8f},IM_COL32(101,230,193,255),w);
        break;
    case Face::Square:
        dl.AddRect({x-r,y-r},{x+r,y+r},IM_COL32(251,154,223,255),0.f,0,w);
        break;
    case Face::None: break;
    }
}

// One action per row keeps both inputs readable even with the editor collapsed.
// Foreground draw commands never take keyboard, mouse or gamepad focus.
inline void compact() {
    auto& d=*ImGui::GetForegroundDrawList();
    const auto* vp=ImGui::GetMainViewport();
    auto p=ImVec2(vp->WorkPos.x+10,vp->WorkPos.y+vp->WorkSize.y-38);
    const char* label=vp->WorkSize.x>=410 ? "Jump  Cross / Space     View  Triangle / V     F6  Controls" :
        "View  Triangle / V     F6  Controls";
    float w=ImGui::CalcTextSize(label).x+20;
    if(w+20>vp->WorkSize.x) return;
    d.AddRectFilled(p,{p.x+w,p.y+28},IM_COL32(16,16,19,187),5);
    d.AddText({p.x+10,p.y+(28-ImGui::GetFontSize())*.5f},IM_COL32(255,255,255,238),label);
}

inline void draw(bool firstPerson, bool native, bool parkourEnabled, bool hasWave) {
    auto& dl = *ImGui::GetForegroundDrawList();
    const auto* vp = ImGui::GetMainViewport();
    const float font = ImGui::GetFontSize();
    const float margin = std::min(14.f, vp->WorkSize.x * .025f);
    const float actionW = ImGui::CalcTextSize("Crouch / slide").x + font;
    const float padW = ImGui::CalcTextSize("Right stick").x + font;
    const float keyW = ImGui::CalcTextSize("Ctrl / C").x;
    const float width = actionW + padW + keyW + 2*font;
    const bool showWave = !native && hasWave;
    const int rows = IM_ARRAYSIZE(common) + 1 + int(native || showWave);
    const float row = std::floor(std::min(font*1.55f, (vp->WorkSize.y-2*margin-font)/(rows+2.5f)));
    if (row < font || vp->WorkSize.x < width+2*margin) return;
    const float height = font + (rows+2.5f)*row;
    const float right = vp->WorkPos.x + vp->WorkSize.x - margin;
    const float bottom = vp->WorkPos.y + vp->WorkSize.y - margin;
    const float left = right - width, top = bottom - height;
    const float x = left+font, padX = x+actionW, keyX = padX+padW;
    const auto white = IM_COL32(244,247,251,255);
    const auto blue = IM_COL32(147,211,255,255);
    const auto muted = IM_COL32(193,202,216,255);
    dl.AddRectFilled({left,top},{right,bottom},IM_COL32(11,17,26,222),8.f);
    dl.AddRect({left,top},{right,bottom},IM_COL32(255,255,255,40),8.f);
    float y = top + font*.5f;
    auto columns = [&](const Binding& b) {
        dl.AddText({x,y},white,b.action);
        if (b.face!=Face::None) symbol(dl,b.face,padX+font*.43f,y+font*.5f,font*.36f);
        dl.AddText({padX+(b.face==Face::None ? 0.f : font*1.2f),y},blue,b.pad);
        dl.AddText({keyX,y},muted,b.key);
        y += row;
    };
    auto rule = [&] {
        dl.AddLine({x,y},{right-font,y},IM_COL32(255,255,255,50));
        y += row*.25f;
    };
    columns({"F6  Close","PS5","PC"});
    rule();
    for (const auto& b : common) columns(b);
    if (native) columns(parkour);
    if (showWave) columns(wave);
    columns(leave);
    rule();
    dl.AddText({x,y},muted, firstPerson ? "First person" : "Third person");
    if (native) dl.AddText({padX,y},muted,parkourEnabled ? "Parkour on" : "Parkour off");
}
} // namespace aether::play_hints
