// Lanes 0..63 sample the same directions in both kernels. All lanes must
// reach each barrier, including the other 192 in the exposure workgroup.
shared vec4 airSamples[64];
vec4 airSample(uint i) {
    vec3 sun=normalize(uSettings.sunDirIntensity.xyz);
    float u=(float(i)+.5)/64.;
    float phi=float(i)*2.39996323;
    float y=2.*u-1., r=sqrt(max(0.,1.-y*y));
    vec3 L=coastalSky(vec3(cos(phi)*r,y,sin(phi)*r),sun);
    float tau=0.;
    if(sun.y>.001 && uCam.position.y<510. && cloudExtinction()>0.){
        float lo=max(0.,(396.-uCam.position.y)/sun.y);
        float len=(510.-uCam.position.y)/sun.y-lo;
        tau=cloudDensity(marineCoord(uCam.position.xyz+sun*(lo+u*len)))*len*cloudExtinction();
    }
    return vec4(L,tau);
}
vec4 sampleAirColumn() {
    uint i = gl_LocalInvocationIndex;
    if (i < 64u) airSamples[i] = airSample(i);
    barrier();
    for (uint stride = 32u; stride > 0u; stride >>= 1u) {
        if (i < stride) airSamples[i] += airSamples[i + stride];
        barrier();
    }
    return vec4(airSamples[0].rgb / 64., exp(-airSamples[0].w / 64.));
}
