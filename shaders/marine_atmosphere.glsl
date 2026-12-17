#ifndef MARINE_ATMOSPHERE_GLSL
#define MARINE_ATMOSPHERE_GLSL

// 8 x 4 tiles. Concentrate samples near the horizon in both angles.
vec3 coastalTile(float index, vec2 pixel) {
    vec2 base = vec2(mod(index, 8.0), floor(index / 8.0)) * vec2(128,96);
    return textureLod(uEnvMap, (base + pixel + .5) / vec2(1024,384), 0.0).rgb;
}

vec3 coastalSky(vec3 rd, vec3 sunDir) {
    float k = 31.0 * sqrt(clamp(sunDir.y,0.0,1.0));
    float az = dot(rd.xz,sunDir.xz) / max(1e-7,length(rd.xz)*length(sunDir.xz));
    vec2 p = vec2(127.0 * acos(clamp(az,-1.0,1.0))/PI,
                  94.0 * sqrt(asin(clamp(rd.y,0.0,1.0)) * (2.0/PI)));
    vec3 haze=mix(vec3(1.),vec3(.055,.21,.36),smoothstep(0.,.09,-rd.y));
    return mix(coastalTile(floor(k),p),coastalTile(min(31.0,floor(k)+1.0),p),fract(k))
         * haze * uSettings.envMapParams.x;
}

float skyHash21(vec2 p) {
    // Fast FMA-friendly lattice hash without precise barriers (identical cell corners since inputs are integer floor()).
    vec2 lattice = fract(p * vec2(123.34, 456.21));
    vec2 v = lattice * (lattice + 45.32);
    vec2 q = lattice + (v.x + v.y);
    return fract(q.x * q.y);
}

float skyNoise2(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    float a = skyHash21(i);
    float b = skyHash21(i + vec2(1.0, 0.0));
    float c = skyHash21(i + vec2(0.0, 1.0));
    float d = skyHash21(i + vec2(1.0, 1.0));
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

// Advected in metres, with an independent height coordinate. Hash the
// eight lattice corners in two vectors so adjacent cells agree exactly.
vec4 vaporHash(uvec4 x) {
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    return vec4(x ^ (x >> 16u)) * (1.0/4294967296.0);
}
float vaporNoise(vec3 p) {
    uvec3 b=uvec3(ivec3(floor(p)));
    vec3 f=fract(p);
    f=f*f*(3.0-2.0*f);
    uvec4 key=uvec4(b.x+b.y*15731u+b.z*789221u)+uvec4(0u,1u,15731u,15732u);
    vec4 r=mix(vaporHash(key),vaporHash(key+789221u),f.z);
    vec2 v=mix(r.xz,r.yw,f.x);
    return mix(v.x,v.y,f.y);
}

// The deck has a flatter condensation base and a broken, rising top.
// The low-frequency field is shared by direct, indirect and visible rays.
vec3 marineCoord(vec3 p) {
    float t=uSettings.time;
    vec2 drift=vec2(.8,-.6)*uSettings.envMapParams.y*t;
    return vec3((p.xz-drift)/(420.0*max(uSettings.clouds.y,.15))+
                vec2(uSettings.clouds.w+7.2,8.3),(p.y-396.0)/114.0);
}
float cloudBody(vec3 q) {
    float h=q.z;
    float cover=uSettings.clouds.x;
    float weather=skyNoise2(q.xy+vec2(.08,-.03)*h);
    vec2 r=mat2(.8,.6,-.6,.8)*q.xy;
    float billow=vaporNoise(vec3(r*3.7+vec2(.19,-.14)*h,1.45*h));
    float profile=.21*smoothstep(.36,1.0,h)+.19*(1.0-smoothstep(.0,.22,h));
    return .64*weather+.36*billow+.78*cover-.845-profile;
}
float cloudEnvelope(float h) {
    return smoothstep(0.0,.14,h)*(1.0-smoothstep(.62,1.0,h));
}
float cloudExtinction() {
    return .035*uSettings.clouds.z*smoothstep(.0,.12,uSettings.clouds.x);
}
// The same scalar density is used on the camera path and the light path.
// Signed distance from the condensation threshold lets empty space and
// solid cores skip the erosion octaves. The bound includes the finest curl.
float cloudDensitySkip(vec3 q, out float outBody) {
    float profile=cloudEnvelope(q.z);
    if(profile<=0.){ outBody = -1.0; return 0.; }
    float body=cloudBody(q);
    outBody = body;
    if(body<-.182)return 0.;
    if(body>.295)return profile;
    // Rotation through noise space adds bounded shear and vertical overturn.
    // Tie the clock to travel so pausing the wind also freezes the edges.
    float travel=uSettings.time*uSettings.envMapParams.y;
    vec3 v=q*vec3(10.4,10.4,3.2);
    vec2 orbit=vec2(sin(.006*travel),1.-cos(.006*travel));
    v.xy+=orbit*(q.z-.24)*.72;
    v.z+=.38*sin(.009*travel);

    float fold=vaporNoise(v)-.5;
    float field=body+.17*fold;
    if(field<-.0861)return 0.;
    if(field>.1961)return profile;
    vec3 warp=fold*vec3(1.12,.56,-.82);
    float roll=vaporNoise(v.yzx*2.45+warp)-.5;
    field+=.105*roll;
    if(field<-.0336)return 0.;
    if(field>.1436)return profile;
    vec3 eddy=v.zxy*5.2+warp+roll;
    float wisp=vaporNoise(eddy)-.5;
    float lace=0.;
    if(uSettings.clouds.x>=.35){
        // Rotate the finest octave away from the underlying voxel axes on thick overcast/storm decks.
        vec3 curl=vec3(.8*eddy.x-.6*eddy.y,.6*eddy.x+.8*eddy.y,eddy.z);
        lace=vaporNoise(curl*2.17+vec3(wisp,roll,fold)*1.65)-.5;
    }
    field+=.058*wisp+.029*lace;
    return profile*smoothstep(.010,.100,field);
}
float cloudDensity(vec3 q) {
    float b;
    return cloudDensitySkip(q, b);
}

// Integrate along the *same* sampled solar-disk ray as scene occlusion.
// Temporal reconstruction integrates the finite solar disk. The shadow
// therefore softens with cloud distance, including over tilted receivers.
float cloudSunRay(vec3 receiver,vec3 lightDir) {
    if(uSettings.envMapParams.z> -1.5)return .45;
    float sigma=cloudExtinction();
    if(lightDir.y<=.001 || receiver.y>=510. || sigma<=0.)return 1.;
    float lo=max(0.,(396.-receiver.y)/lightDir.y);
    float len=(510.-receiver.y)/lightDir.y-lo;
    int n=clamp(int(ceil(len/7.4)),20,72);
    float ds=len/float(n);
    vec3 q=marineCoord(receiver+lightDir*(lo+.5*ds));
    vec3 dq=lightDir.xzy*ds/vec3(vec2(420.*max(uSettings.clouds.y,.15)),114.);
    float total=0.;
    for(int i=0;i<n;++i){
        float bodyVal;
        float rho=cloudDensitySkip(q+float(i)*dq, bodyVal);
        if(rho<.001){
            if(bodyVal < -.182 - .015*ds) ++i;
            continue;
        }
        total+=rho;
        if(total*ds*sigma>8.)break;
    }
    return exp(-total*ds*sigma);
}

// The light cone covers many small eddies. Filter the erosion at its
// footprint instead of marching all four octaves on every nested sample.
float filteredDeck(vec3 q) {
    return cloudEnvelope(q.z)*smoothstep(-.051,.161,cloudBody(q));
}
float cloudLightingDepth(vec3 p,vec3 sun,float sigma) {
    float len=min(480.,(510.-p.y)/max(sun.y,.04));
    float mass=0.;
    for(int k=0;k<4;++k){
        float u=(float(k)+.5)/4.;
        vec3 q=marineCoord(p+sun*(len*u*u));
        float rho=filteredDeck(q);
        mass+=rho*(2.*u*len/4.);
    }
    return mass*sigma;
}

float marinePath(vec3 origin, vec3 dir) {
    if(dir.y<=.001 || origin.y>=510.0 || cloudExtinction()<=0.0)return 0.0;
    float lo=max(0.0,(396.0-origin.y)/dir.y);
    float ds=((510.0-origin.y)/dir.y-lo)/9.0;
    float depth=0.0;
    for(int i=0;i<9;i++){
        vec3 q=marineCoord(origin+dir*(lo+(float(i)+.5)*ds));
        // Convolve the threshold with the small-scale erosion distribution.
        depth+=smoothstep(-.063,.173,cloudBody(q))*cloudEnvelope(q.z);
    }
    return min(15.0,depth*ds*cloudExtinction());
}

// One metre spacing at sea level. Direct radiance RGB remains per pixel.
// Its otherwise unused alpha shares the existing DI -> GI image barrier.
const int BEAM_SIZE = 160;
const int CLOUD_BEAM_SIZE = 192;
const int MARINE_IND_W = 256;
const int MARINE_IND_H = 128;

bool useBeamGrid() {
    return uSettings.envMapParams.z < -1.5 && cloudExtinction()>0. &&
        uSettings.sunDirIntensity.y > .20 && uSettings.sunDirIntensity.w > 0. &&
        min(uSettings.width,uSettings.height) >= uint(BEAM_SIZE);
}
vec2 beamAnchor() {
    return floor(uCam.position.xz) - vec2(BEAM_SIZE/2);
}
vec2 cloudBeamAnchor() {
    return floor(uCam.position.xz * 0.125) * 8.0 - vec2(CLOUD_BEAM_SIZE/2);
}

#ifdef AETHER_BIND_MARINE_LUT
layout(set = 1, binding = 48) uniform sampler2D uCloudBeamMap;
layout(set = 1, binding = 50) uniform sampler2D uMarineSkyInd;

float sampleCloudBeamMap(vec3 p, vec3 lightDir) {
    if (cloudExtinction() <= 0.0 || lightDir.y <= 0.001 || p.y >= 510.0) return 1.0;
    vec3 s = normalize(uSettings.sunDirIntensity.xyz);
    vec2 x = p.xz - cloudBeamAnchor()
           + lightDir.xz * ((453.0 - p.y) / lightDir.y)
           - s.xz * (453.0 / max(0.02, s.y));
    vec2 uv = (x + vec2(0.5)) / float(CLOUD_BEAM_SIZE);
    return textureLod(uCloudBeamMap, uv, 0.0).r;
}
#endif

#endif
