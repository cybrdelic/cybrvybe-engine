#pragma once
#include "core/engine_config.hpp"
#include "scene/wind_breeze.hpp"
#include "renderer/renderer.hpp"
#include <array>
#include "core/street_perf.hpp"
#include <cstring>

namespace aether {
using wind::windSpeed;
using wind::brush;
struct Tide {
    float height,dx,dz;
};
inline Tide swell(glm::vec3 p,float time,float storm){
    // Fade geometric vertex swell smoothly out beyond nearshore Z=130..210m so distant ocean
    // stays silk-flat and delegates all horizon waves to the ray-footprint Nyquist-filtered shader.
    const float nearFade = 1.f - glm::smoothstep(130.f, 210.f, p.z);
    if (nearFade <= 1e-4f) return {0.f, 0.f, 0.f};
    const float a = .21f*p.z + .07f*p.x + 1.48f*time;
    const float b = .37f*p.z - .13f*p.x + 1.97f*time;
    const float c = .15f*p.z + .19f*p.x + 1.19f*time;
    const float h = (.085f + .095f*storm) * nearFade;
    return {
        h*(std::sin(a) + .42f*std::sin(b) + .28f*std::sin(c)) + .04f*nearFade*std::sin(.042f*time),
        h*(.07f*std::cos(a) - .0546f*std::cos(b) + .0532f*std::cos(c)),
        h*(.21f*std::cos(a) + .1554f*std::cos(b) + .0420f*std::cos(c))
    };
}
struct CoastalCycle {
    bool running=false;
    u32 version=0;
    float time=0,wet=0,last=-1;
    struct Lighting {
        glm::vec3 sun,color;
        float power,sky,cloud,offset,fog,wind,rain,film,puddles;
    } initial{};
    struct Surface {
        u32 mesh;
        glm::mat4 world,inv;
        std::vector<VertexGPU> rest;
    };
    std::vector<Surface> ocean;
    struct Ring {glm::vec3 center{};float start=-10,amplitude=0;};
    std::array<Ring,10> rings{};
    unsigned cursor=0;
    float lastTouch=-1;
    void tick(Scene& scene,RendererSettings& settings,bool active,float dt,glm::vec3 pos,bool car){
        auto& env=scene.environment();
        if(running && scene.clearVersion()!=version){
            windSpeed=initial.wind;
            brush={};
            *this={};
        }
        if(!active){
            if(!running) return;
            env.sunDir=initial.sun;env.sunColor=initial.color;env.sunIntensity=initial.power;
            env.envMapIntensity=initial.sky;env.cloudCover=initial.cloud;env.cloudOffset=initial.offset;
            env.fogDensity=initial.fog;windSpeed=initial.wind;
            settings.rainIntensity=initial.rain;settings.rainWetness=initial.film;settings.puddleCoverage=initial.puddles;
            for(auto& s:ocean){
                auto& mesh=scene.meshes()[s.mesh];
                mesh.deform.pending=false;mesh.vertices=std::move(s.rest);mesh.gpuDirty=mesh.resetPrevVb=true;
                computeBounds(mesh);
            }
            scene.bumpVisualVersion();
            brush={};*this={};return;
        }
        if(!running){
            version=scene.clearVersion();running=true;
            initial={env.sunDir,env.sunColor,env.sunIntensity,env.envMapIntensity,env.cloudCover,env.cloudOffset,
                env.fogDensity,windSpeed,settings.rainIntensity,settings.rainWetness,settings.puddleCoverage};
            // Prepare the hidden pool during play setup, before moving through the district.
            if(aether::envCStr("IV_CPU_RAIN") || street_perf::baseline) scene.prepareStormRain();
            wet=initial.film;
            brush.point=pos;
            auto& reg=scene.registry();
            for(auto e:reg.view<MeshRenderer>()){
                auto& r=reg.get<MeshRenderer>(e);
                if(!r.visible || r.materialId>=scene.materials().size() ||
                   scene.materials()[r.materialId].name!="Pacific water") continue;
                auto& m=scene.meshes()[r.meshId];
                auto world=reg.get<Transform>(e).matrix();
                // Cap dynamic nearshore ocean to 1 hero surface (prevents 147-BLAS refit bursts!).
                if(m.dynamic && ocean.empty() && !m.vertices.empty() && std::abs(glm::determinant(world))>1.e-8f)
                    ocean.push_back({r.meshId,world,glm::inverse(world),m.vertices});
            }
        }
        if(dt<=0) return;
        dt=std::min(.1f,dt);
        time+=dt;
        glm::vec3 vel=(pos-brush.point)/dt;vel.y=0;
        if(glm::length(vel)>70) vel={};
        brush={pos,vel,car?1.65f:.67f};
        // A weather front takes six minutes to pass. Surface water persists
        // after the cloud passes and dries more slowly in shade.
        static const bool autoWeather = aether::envCStr("IV_AUTO_WEATHER") != nullptr;
        float cover=autoWeather ? glm::smoothstep(.12f,.92f,-std::cos(time*.017453293f)) : 0.f;
        float rain=autoWeather ? std::max(initial.rain,.73f*glm::smoothstep(.58f,.98f,cover)) : initial.rain;
        static const bool testStorm=aether::envCStr("CYBRVYBE_AGENT_SESSION") && aether::envCStr("IV_FORCE_STORM");
        static const bool residualWet=aether::envCStr("CYBRVYBE_AGENT_SESSION") && aether::envCStr("IV_RESIDUAL_WET");
        if(testStorm){cover=1.f;rain=.73f;wet=.88f;}
        else if(residualWet){cover=0.06f;rain=0.f;wet=0.72f;}
        float daylight=.5f+.5f*std::cos(time*.005236f);
        if(!residualWet) {
            wet+=(std::max(initial.film,rain>0?std::sqrt(rain):0.f)-wet)*
                 (1-std::exp(-dt*(rain>.025f?.11f:.007f+.018f*daylight)));
            if(rain==0.f)wet=std::max(initial.film,wet-dt*(.0025f+.002f*daylight));
        }
        settings.rainIntensity=rain;settings.rainWetness=wet;
        // Astra LOOKDEV_SPEC Directive #3/#4: Coherent road puddles & wet gutter reflections + moody cool overcast Pacific storm!
        settings.puddleCoverage=glm::mix(initial.puddles, residualWet ? .44f : .64f, wet*wet);
        env.cloudCover=glm::mix(initial.cloud,.96f,cover);
        env.cloudOpacity=glm::mix(.82f,.88f,cover);
        env.cloudOffset=initial.offset+.009f*time;
        env.fogDensity=glm::mix(initial.fog, 0.00215f, cover);
        env.skyExposure=glm::mix(.30f, .21f, cover);
        windSpeed=initial.wind*(1.f+1.85f*cover);
        float angle=1.04f*std::sin(time*.005236f);
        auto s=initial.sun;
        env.sunDir=glm::normalize(glm::vec3(s.x*std::cos(angle)-s.z*std::sin(angle),
            s.y*(.17f+.83f*daylight),s.z*std::cos(angle)+s.x*std::sin(angle)));
        env.sunColor=glm::mix(initial.color*glm::mix(glm::vec3(1,.56f,.31f),glm::vec3(1),daylight),
                              glm::vec3(.88f,.93f,1.00f), cover);
        env.sunIntensity=glm::mix(initial.power*(.19f+.81f*daylight), 11800.f, cover);
        env.envMapIntensity=glm::mix(initial.sky*(.39f+.61f*daylight), 26500.f, cover);
        // Scale Del Playa streetlamp spotlights (flagged with spotParams.w > 1.0 rated cd) automatically in dusk/overcast/storm!
        const float lampLevel = std::clamp(
            glm::smoothstep(0.32f, 0.08f, env.sunDir.y) + 0.85f * glm::smoothstep(0.38f, 0.85f, cover) + 0.65f * rain,
            0.0f, 1.35f);
        for (auto& rl : scene.roomLights) {
            if (rl.spotParams.w > 1.0f) {
                rl.colorIntensity.w = rl.spotParams.w * lampLevel;
            }
        }
        if(ocean.empty() || time-last<1.f/30) return;
        // Skip physical nearshore ocean vertex swell when far inland or over UCSB/East away from the hero strip.
        if((pos.z < 10.f && pos.y > 4.f) || pos.x < -90.f || pos.x > 260.f) return;
        last=time;
        const float speed=glm::length(vel);
        if(std::abs(pos.y+11)<1.05f && speed>.2f && time-lastTouch>.19f){
            rings[cursor++%rings.size()]={pos,time,std::min(.19f,speed*.023f)};
            lastTouch=time;
        }
        for(auto& surface:ocean){
            auto& m=scene.meshes()[surface.mesh];
            // Same world-space displacement and inverse-transpose normal update as the CPU path.
            // Upload immutable rest vertices once. The animation stream is double buffered.
            auto& d=m.deform;
            if(d.ready && !d.validate && surface.rest.size()==m.vertices.size()){
                if(d.kind!=4 || d.fixed.size()!=surface.rest.size()*sizeof(VertexGPU)){
                    d.kind=4; ++d.revision;
                    d.fixed.resize(surface.rest.size()*sizeof(VertexGPU));
                    std::memcpy(d.fixed.data(),surface.rest.data(),d.fixed.size());
                }
                struct Frame {glm::mat4 world,inv;glm::vec4 clock,ripple[10];};
                Frame frame{surface.world,surface.inv,{time,cover,lastTouch,0},{}};
                for(size_t k=0;k<rings.size();++k){
                    auto& r=rings[k];
                    frame.ripple[k]={r.center.x,r.center.z,r.start,r.amplitude};
                }
                d.frame.resize(sizeof(frame));
                std::memcpy(d.frame.data(),&frame,sizeof(frame));
                d.pending=true;m.gpuDirty=true;
                continue;
            }
            for(size_t i=0;i<m.vertices.size();++i){
                auto& dst=m.vertices[i];
                const auto& src=surface.rest[i];
                auto p=glm::vec3(surface.world*glm::vec4(src.position,1));
                auto wave=swell(p,time,cover);
                if(time-lastTouch<2 && lastTouch>=0) for(auto& r:rings){
                    float age=time-r.start;
                    if(age>=2) continue;
                    glm::vec2 d(p.x-r.center.x,p.z-r.center.z);
                    if(glm::dot(d,d)>64) continue;
                    float radius=glm::length(d);
                    float x=radius-3*age;
                    float h=r.amplitude*std::exp(-2*x*x)*(1-age*.5f);
                    auto slope=d*(-4*x*h/std::max(.01f,radius));
                    wave.height+=h;wave.dx+=slope.x;wave.dz+=slope.y;
                }
                dst.position=src.position+glm::mat3(surface.inv)*glm::vec3(0,wave.height,0);
                auto n=glm::transpose(glm::mat3(surface.inv))*src.normal;
                n-=n.y*glm::vec3(wave.dx,0,wave.dz);
                if(glm::dot(n,n)>1e-10f) dst.normal=glm::normalize(glm::transpose(glm::mat3(surface.world))*n);
            }
            computeBounds(m);m.gpuDirty=true;
        }
        scene.bumpVisualVersion();
    }
};
}
