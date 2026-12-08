// First-bounce ownership rule for the preserved authored HDR profile.
// The directional support is split, not a new lamp or display gain.
#ifndef AETHER_AUTHORED_DIFFUSE_DISK_GLSL
#define AETHER_AUTHORED_DIFFUSE_DISK_GLSL
bool authoredDiffuseDiskEnabled(MaterialGPU mat, SurfaceSample surf) {
    return uSettings.envMapParams.x > 0.0 &&
           uSettings.envMapParams.z > 0.0 && uSettings.envMapParams.z < 1.0 &&
           uSettings.sunDirIntensity.w <= 0.01 &&
           dot(uSettings.sunDirIntensity.xyz, uSettings.sunDirIntensity.xyz) > 1e-6 &&
           mat.transmission <= 0.05 && mat.subsurfaceColor.w <= 0.15 &&
           surf.metallic < 1e-4;
}
bool authoredDiffuseDiskContains(vec3 direction) {
    return dot(direction, normalize(uSettings.sunDirIntensity.xyz)) >= uSettings.envMapParams.z;
}
vec3 sampleAuthoredDiffuseDisk(inout uint rng, out float solidAnglePdf) {
    const float innerProb = 0.88;
    vec3 axis = normalize(uSettings.sunDirIntensity.xyz);
    float outer = uSettings.envMapParams.z;
    float inner = mix(1.0, outer, 0.09);
    bool pickInner = rand01(rng) < innerProb;
    vec2 u = rand02(rng);
    float mu = mix(pickInner ? inner : outer, 1.0, u.x);
    float phi = TWO_PI * u.y;
    float radial = sqrt(max(0.0, 1.0 - mu * mu));
    vec3 T, B;
    buildONB(axis, T, B);
    solidAnglePdf = (1.0 - innerProb) / (TWO_PI * (1.0 - outer));
    if (mu >= inner) solidAnglePdf += innerProb / (TWO_PI * (1.0 - inner));
    return normalize(axis * mu + radial * (T * cos(phi) + B * sin(phi)));
}
#endif
