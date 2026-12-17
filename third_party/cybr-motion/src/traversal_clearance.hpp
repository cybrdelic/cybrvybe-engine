#pragma once
#include <algorithm>
#include <cmath>

namespace cybr::motion::clearance {
// All distances in metres, Z up. Ray callbacks return the closest world hit.
template<class Ray>
bool route(Ray ray, const double* start, const double* lip, const double* into,
           double top, double endX, double endY, double floor) {
    constexpr double up[]{0,0,1}, down[]{0,0,-1};
    const double dx=endX-start[0], dy=endY-start[1], len=std::hypot(dx,dy);
    if (!(len>.1 && len<6 && top>=floor-.1)) return false;
    const double dir[]{dx/len,dy/len,0};
    // Check the lift, the space above the lip and the entire cross-over.
    // A balcony directly above a wall can look just like a climbable top.
    for (double side : {0.,-.20,.20}) {
        const double sx=-into[1]*side, sy=into[0]*side;
        const double from[]{start[0]+sx,start[1]+sy,start[2]+.55};
        const double rise[]{lip[0]-.30*into[0]+sx,lip[1]-.30*into[1]+sy,start[2]+.55};
        const double height=top+1.83-from[2];
        if (ray(from,up,height).hit || ray(rise,up,height).hit) return false;
        for (double z : {top+.12,top+.90,top+1.75}) {
            const double a[]{from[0],from[1],z};
            if (ray(a,dir,len+.16).hit) return false;
        }
        const double landing[]{endX+sx,endY+sy,floor+.27};
        const auto hit=ray(landing,down,.46);
        if (!hit.hit || hit.nrm[2]<.70 || std::abs(hit.dist-.27)>.16 ||
            ray(landing,up,1.58).hit) return false;
    }
    return true;
}

template<class Ray>
double ascend(Ray ray, const double* foot, double rise) {
    constexpr double up[]{0,0,1};
    for (int i=0;i<5;i++) {
        const double o[]{foot[0]+(i==1?.18:i==2?-.18:0.),
                         foot[1]+(i==3?.18:i==4?-.18:0.),foot[2]+1.10};
        const auto h=ray(o,up,.69+rise);
        if (h.hit) rise=std::min(rise,std::max(0.,h.dist-.69));
    }
    return rise;
}

// Trace from the previous sole through the proposed one. Nearby support
// across a crack counts only if it is walkable and within the step band.
template<class Ray>
double support(Ray ray, const double* foot, double lastZ, double fallback) {
    const double z=std::max(lastZ,foot[2])+.25;
    constexpr double down[]{0,0,-1};
    double best=-1.e12;
    for (int i=0;i<5;i++) {
        const double o[]{foot[0]+(i==1?.105:i==2?-.105:0.),
                         foot[1]+(i==3?.105:i==4?-.105:0.),z};
        const auto h=ray(o,down,z-foot[2]+.58);
        if (!h.hit || h.nrm[2]<.55) continue;
        const double ground=z-h.dist;
        if (!i && ground>=foot[2]-.14) return ground;
        if (!i || ground<=foot[2]+.12) best=std::max(best,ground);
    }
    if (best>-1.e11) return best;
    // Continue from the sole sweep, never from above a lintel or a table.
    const double origin[]{foot[0], foot[1], z};
    const auto hr = ray(origin, down, 8.0);
    if (hr.hit && hr.nrm[2] >= .55) return z - hr.dist;
    return std::min(fallback, foot[2] - .43);
}
}
