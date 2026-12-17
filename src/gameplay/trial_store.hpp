#pragma once
#include "core/engine_config.hpp"
#include "gameplay/handling.hpp"
#include "scene/world_module.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <string>

namespace aether::handling {
inline std::filesystem::path trialFile(unsigned kind) {
    if (aether::envCStr("CYBRVYBE_LIVE_CHECK")) return {};
    const char* base=aether::envCStr("LOCALAPPDATA");
    if (!base || !*base) return {};
    return std::filesystem::path(base)/"Cybrvybe"/WorldRegistry::instance().activeSaveSubdir()/("trial-"+std::to_string(kind)+".txt");
}
inline bool readTrial(std::istream& in, Trial& dest) {
    Trial value;
    std::string version;
    in.imbue(std::locale::classic());
    if (!(in>>version>>value.count>>value.best) || version!="IV1" ||
        value.count<3 || value.count>128 || !std::isfinite(value.best) ||
        value.best<0 || value.best>86400) return false;
    for(int i=0;i<value.count;++i) {
        auto& p=value.points[i];
        if (!(in>>p.x>>p.y>>p.z) || !(Trial::range(p,{})<100000.f)) return false;
        if (i && !(Trial::range(p,value.points[i-1])>=4.99f)) return false;
    }
    in>>std::ws;
    if(!in.eof()) return false;
    value.phase=Trial::Ready;
    dest=value;
    return true;
}
inline bool saveTrial(const std::filesystem::path& file, const Trial& value) {
    if(file.empty()) return false;
    std::error_code error;
    std::filesystem::create_directories(file.parent_path(),error);
    if(error) return false;
    auto tmp=file;
    tmp+=".tmp";
    std::ofstream out(tmp);
    out.imbue(std::locale::classic());
    out<<std::setprecision(9)<<"IV1 "<<value.count<<' '<<value.best<<'\n';
    for(int i=0;i<value.count;++i){
        const auto& p=value.points[i];
        out<<p.x<<' '<<p.y<<' '<<p.z<<'\n';
    }
    out.close();
    if(!out) return false;
    std::filesystem::rename(tmp,file,error);
    return !error;
}
}
