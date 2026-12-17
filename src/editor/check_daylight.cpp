// Offline ImGui control regression. Built separately by check_daylight.py.
#include "editor/scene_modifiers.hpp"
#include <imgui.h>
#include <imgui_internal.h>
#include <cstdio>
#include <cmath>
#include <stdexcept>
using namespace aether;
static void check(bool ok,const char* what) { if (!ok) throw std::runtime_error(what); }
int main() {
    ImGui::CreateContext();
    auto& io=ImGui::GetIO();
    io.IniFilename=nullptr;
    io.DisplaySize=ImVec2(720,1800);
    unsigned char* data=nullptr; int w=0,h=0;
    io.Fonts->GetTexDataAsRGBA32(&data,&w,&h);
    Scene scene;
    SceneModifiers modifiers;
    PhysicalCamera cam;
    PhysicsWorld phys;
    RendererSettings settings;
    EngineActions actions{};
    scene.environment().envMapPath="sky.hdr";
    scene.environment().envMapIntensity=17000;
    scene.environment().sunIntensity=123000;
    scene.materials().push_back({"Pane"});
    scene.materials().back().gpu.transmission=1;
    scene.materials().push_back({"Blade"});
    scene.materials().back().gpu.flags=.35f;
    modifiers.onSceneLoaded(scene,phys);
    auto frame=[&](float x,float y,bool down) {
        io.AddMousePosEvent(x,y); io.AddMouseButtonEvent(0,down);
        ImGui::NewFrame();
        ImGui::SetNextWindowSize(ImVec2(430,1700));
        ImGui::SetNextWindowPos(ImVec2(0,0));
        ImGui::Begin("Controls",nullptr,ImGuiWindowFlags_NoTitleBar|ImGuiWindowFlags_NoMove);
        ImGui::GetStateStorage()->SetInt(ImGui::GetID("Daylight & materials"),1);
        ImGui::PushID("daylight");
        ImGui::GetStateStorage()->SetInt(ImGui::GetID("Surface response"),1);
        ImGui::PopID();
        modifiers.drawLightingControls(scene,cam,settings,actions);
        ImGui::End(); ImGui::Render();
    };
    frame(-1,-1,false); frame(-1,-1,false);
    check(modifiers.inspectedMaterial==0,"initial selection");
    auto exercise=[&](const char* label,auto read,float x=83.f) {
        auto before=read();
        for(int y=46;y<960;y+=5) {
            frame(x,(float)y,false);
            frame(x,(float)y,true);
            frame(x,(float)y,false);
            if (std::abs(read()-before)>1e-5) {
                std::printf("%s  %.4f -> %.4f at row %d\n",label,(double)before,(double)read(),y);
                return;
            }
        }
        throw std::runtime_error(label);
    };
    exercise("sky fill",[&]{return scene.environment().envMapIntensity;});
    exercise("sun",[&]{return scene.environment().sunIntensity;});
    exercise("clouds",[&]{return scene.environment().cloudCover;},35.f);
    check(actions.sceneMutated,"invalidation");
    scene.clearMaterialsDirty();
    exercise("glass",[&]{return scene.materials()[0].gpu.transmission;},360.f);
    check(scene.materialsDirty(),"material upload");
    check(scene.materials()[1].gpu.flags==.35f,"other material untouched");
    modifiers.inspectedMaterial=1;
    exercise("leaf",[&]{return scene.materials()[1].gpu.flags;},360.f);
    exercise("SSS",[&]{return scene.materials()[1].gpu.subsurfaceColor.w;},360.f);
    frame(120,37,false);frame(120,37,true);frame(120,37,false);
    check(scene.materials()[1].gpu.flags==.35f && scene.materials()[0].gpu.transmission==1 &&
          scene.environment().envMapIntensity==17000 && scene.environment().sunIntensity==123000 &&
          scene.environment().cloudCover<0,"reset");
    ImGui::DestroyContext();
    std::puts("PASS daylight, materials, reset");
}
