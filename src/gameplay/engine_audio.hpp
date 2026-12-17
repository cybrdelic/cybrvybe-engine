#pragma once
#include <array>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdint>

namespace aether::engine_audio {
// One phase-aligned four-stroke cycle at each load and speed. Disk reads
// happen during startup, never on the mixing thread.
struct Bank {
    static constexpr int size=1024;
    using Cycle=std::array<float,size>;
    Cycle samples[3][2]{};
    bool ready=false;
    void load(const std::filesystem::path& path) {
        ready=false;
        std::ifstream in(path,std::ios::binary);
        if(!in) return;
        std::array<char,4> magic{};
        if(!in.read(magic.data(),4) || magic!=std::array<char,4>{'I','V','A','1'}) return;
        for(auto& pair:samples) for(auto& cycle:pair) {
            std::array<std::int16_t,size> raw;
            if(!in.read(reinterpret_cast<char*>(raw.data()),sizeof(raw))) return;
            for(int i=0;i<size;++i) cycle[i]=raw[i]/32768.f;
        }
        ready=in.peek()==std::char_traits<char>::eof();
    }
    mutable float lpState=0.f;
    float mix(double phase,float rpm,float load,float fallback) const {
        if(!ready) return fallback;
        double cursor=phase*(size/12.566370614359172);
        int index=int(cursor);
        float frac=float(cursor-index);
        // Catmull-Rom cubic interpolation + warm low-pass rolloff eliminates harsh 1024-sample wavetable aliasing.
        auto sample=[&](const Cycle& c) {
            const float y0=c[(index-1)&(size-1)];
            const float y1=c[index&(size-1)];
            const float y2=c[(index+1)&(size-1)];
            const float y3=c[(index+2)&(size-1)];
            const float a0=-0.5f*y0+1.5f*y1-1.5f*y2+0.5f*y3;
            const float a1=y0-2.5f*y1+2.0f*y2-0.5f*y3;
            const float a2=-0.5f*y0+0.5f*y2;
            return ((a0*frac+a1)*frac+a2)*frac+y1;
        };
        auto layer=[&](int n) {
            return std::lerp(sample(samples[n][0]),sample(samples[n][1]),load);
        };
        int lo=rpm<3000.f?0:1;
        float t=lo?(rpm-3000.f)/3000.f:(rpm-900.f)/2100.f;
        float raw=std::lerp(layer(lo),layer(lo+1),std::clamp(t,0.f,1.f));
        const float lpAlpha=std::clamp(0.14f+0.18f*load+0.08f*std::clamp((rpm-800.f)/5500.f,0.f,1.f),0.14f,0.42f);
        lpState+=(raw-lpState)*lpAlpha;
        return .42f*fallback+.32f*lpState;
    }
};
}
