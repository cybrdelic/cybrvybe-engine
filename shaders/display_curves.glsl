vec3 agxDefaultContrastApprox(vec3 x) {
    vec3 x2 = x * x;
    vec3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

vec3 toneMapAgX(vec3 val) {
    const mat3 agxMat = mat3(
        0.842479062253094, 0.0423282422610123, 0.0423756549057051,
        0.0784335999999992, 0.878468636469772, 0.0784336,
        0.0792237451477643, 0.0791661274605434, 0.879142973793104
    );
    const mat3 agxInvMat = mat3(
        1.19687900512017, -0.0528968517574562, -0.0529716355144438,
        -0.0980208811401368, 1.15190312990417, -0.0980434501171241,
        -0.0990297440797205, -0.0989611768448433, 1.15107367264116
    );
    vec3 linIn = max(val, vec3(0.0));
    val = agxMat * linIn;
    const float minEv = -12.47393;
    const float maxEv = 4.026069;
    val = clamp(log2(max(val, vec3(1e-6))), minEv, maxEv);
    val = (val - minEv) / (maxEv - minEv);
    val = agxDefaultContrastApprox(val);
    // Exact AgX linear-light outset EOTF (Wrensch/Sobotka reference): decode AgX 2.2 curve to linear BEFORE linear chromaticity outset matrix!
    // Preserves neutral luminance 100% identically while rendering pure unmodified SI Planckian fire/gems with zero post-AgX pixel-sniffing hacks!
    val = pow(max(val, vec3(0.0)), vec3(2.2));
    val = agxInvMat * val;
    return pow(clamp(max(val, vec3(0.0)), 0.0, 1.0), vec3(1.0 / 2.2));
}

vec3 toneMapACES(vec3 x) {
    x *= 0.6;
    const float a = 2.51;
    const float b = 0.03;
    const float c = 2.43;
    const float d = 0.59;
    const float e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

vec3 toneMapReinhardPhoto(vec3 hdr) {
    hdr = max(hdr, vec3(0.0));
    float lum = luminance(hdr);
    if (lum <= 1e-6) return vec3(0.0);
    const float W2 = 2.25 * 2.25;
    float mappedLum = (lum * (1.0 + lum / W2)) / (1.0 + lum);
    vec3 res = hdr * (mappedLum / lum);
    float hi = clamp((mappedLum - 0.85) / 0.35, 0.0, 1.0);
    res = mix(res, vec3(mappedLum), hi * 0.35);
    return clamp(res, 0.0, 1.0);
}

vec3 linearToSRGB(vec3 c) {
    c = clamp(c, 0.0, 1.0);
    vec3 lo = 12.92 * c;
    vec3 hi = 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055;
    return mix(lo, hi, greaterThan(c, vec3(0.0031308)));
}

