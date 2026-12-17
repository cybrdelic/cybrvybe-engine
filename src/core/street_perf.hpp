#pragma once
#include "core/engine_config.hpp"
#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

// Wall intervals between returns from presentation, independent of simulation clamping.
// Runs only inside an explicitly instrumented private session.
namespace aether::street_perf {
using Clock=std::chrono::steady_clock;
inline const bool enabled=engineConfig().session.profile;
inline const bool baseline=engineConfig().session.baseline;
inline Clock::time_point last{},previous{};
inline std::string row;
inline double elapsed(Clock::time_point a,Clock::time_point b){
    return std::chrono::duration<double,std::milli>(b-a).count();
}
inline void append(const char* k,double ms){
    char buf[120];std::snprintf(buf,sizeof buf," %s=%.4f",k,ms);row+=buf;
}
inline void split(const char* k){
    if(!enabled)return;
    auto now=Clock::now();
    if(last!=Clock::time_point{})append(k,elapsed(last,now));
    last=now;
}
template<class T> inline void presented(const T& times){
    if(!enabled)return;
    auto now=Clock::now();
    if(previous!=Clock::time_point{})append("frame",elapsed(previous,now));
    previous=now;
    for(auto& pass:times) append(pass.name.c_str(),pass.gpuMs);
    static auto* log=std::fopen("profile.txt","w");
    if(log)std::fprintf(log,"%s\n",row.c_str());
    row.clear();
}
}
