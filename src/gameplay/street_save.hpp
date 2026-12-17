#pragma once
#include "core/engine_config.hpp"
#include "scene/world_module.hpp"
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <locale>
#include <map>
#include <string>

namespace aether::street_save {
struct State {
    bool open{}, reverse{}, broken{};
};
using Layout=std::map<std::string,State>;
inline std::filesystem::path path() {
    const char* base=aether::envCStr("LOCALAPPDATA");
    if(!base || !*base || aether::envCStr("CYBRVYBE_LIVE_CHECK")) return {};
    return std::filesystem::path(base)/"Cybrvybe"/WorldRegistry::instance().activeSaveSubdir()/"street-layout.txt";
}
inline bool read(std::istream& input,Layout& result) {
    input.imbue(std::locale::classic());
    std::string version;
    int count;
    if(!(input>>version>>count) || version!="IVLayout1" || count<0 || count>4096) return false;
    Layout parsed;
    for(int i=0;i<count;++i) {
        std::string key;
        State entry;
        if(!(input>>std::quoted(key)>>entry.open>>entry.reverse>>entry.broken) ||
           key.empty() || key.size()>1024 || !parsed.emplace(key,entry).second) return false;
    }
    input>>std::ws;
    if(!input.eof()) return false;
    result.swap(parsed);
    return true;
}
inline bool write(const std::filesystem::path& file,const Layout& entries) {
    if(file.empty() || entries.size()>4096) return false;
    std::error_code ec;
    std::filesystem::create_directories(file.parent_path(),ec);
    if(ec) return false;
    auto tmp=file;
    tmp+=".tmp";
    std::ofstream out(tmp);
    out.imbue(std::locale::classic());
    out<<"IVLayout1 "<<entries.size()<<'\n';
    for(const auto& [key,value]:entries) {
        if(key.empty() || key.size()>1024) return false;
        out<<std::quoted(key)<<' '<<value.open<<' '<<value.reverse<<' '<<value.broken<<'\n';
    }
    out.close();
    if(!out) return false;
    std::filesystem::rename(tmp,file,ec);
    return !ec;
}
}
