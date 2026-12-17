// Each world cell owns one falling drop. Both passes evaluate the same
// impact clock. No history or CPU readback is needed when the grid scrolls.
const float rainPitch=.44;
vec4 rainSample(ivec2 cell) {
    uint h=uint(cell.x)*0x9e3779b1u ^ uint(cell.y)*0x85ebca77u;
    h^=h>>16; h*=0x7feb352du; h^=h>>15; h*=0x846ca68bu; h^=h>>16;
    vec4 r=vec4(uvec4(h,h>>8,h>>16,h>>24)&255u)*(1./256.);
    vec2 impact=(vec2(cell)+.16+.68*r.xy)*rainPitch;
    return vec4(impact,fract(uSettings.time*1.25+r.z)*.8,r.w);
}
