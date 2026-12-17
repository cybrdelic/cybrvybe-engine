// Shared volumetric impact dust, tire smoke, exhaust backfire, radiator/pipe steam, and incandescent spark integrator.
// Included by BOTH dlss_prep.comp (when DLSS is ON) AND tonemap.comp (when DLSS is OFF -> zero missing VFX!).
#ifndef AETHER_FX_CLOUDS_GLSL
#define AETHER_FX_CLOUDS_GLSL

float fxHash31(vec3 p) {
    p = fract(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

float fxNoise3D(vec3 p) {
    vec3 i = floor(p);
    vec3 f = fract(p);
    vec3 u = f * f * (3.0 - 2.0 * f);
    float n000 = fxHash31(i + vec3(0.0, 0.0, 0.0));
    float n100 = fxHash31(i + vec3(1.0, 0.0, 0.0));
    float n010 = fxHash31(i + vec3(0.0, 1.0, 0.0));
    float n110 = fxHash31(i + vec3(1.0, 1.0, 0.0));
    float n001 = fxHash31(i + vec3(0.0, 0.0, 1.0));
    float n101 = fxHash31(i + vec3(1.0, 0.0, 1.0));
    float n011 = fxHash31(i + vec3(0.0, 1.0, 1.0));
    float n111 = fxHash31(i + vec3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

// Integrates TireTraces / Destruction FX clouds in pre-exposed linear HDR space.
// Updates colorHDR and (when updateMv==true) mvPx for DLSS temporal stability.
void applyFxClouds(inout vec3 colorHDR, inout vec2 mvPx, ivec2 px, vec4 gpos, bool isSky, float invLMax, bool updateMv) {
    if (particleEmitters.length() < 425) return;
    ParticleEmitterGPU trail = particleEmitters[MAX_PARTICLE_EMITTERS];
    if (trail.extra.x <= 0.0) return;

    vec3 eye = uCam.position.xyz;
    vec3 direction = isSky ? normalize(gpos.xyz) : normalize(gpos.xyz - eye);
    float limit = isSky ? 500.0 : length(gpos.xyz - eye);
    vec3 sunDirV = normalize(uSettings.sunDirIntensity.xyz);
    float cosSun = dot(direction, sunDirV);
    // Henyey-Greenstein forward scattering lobe for sunlit curling smoke & impact plaster dust
    float hgPhase = 0.55 + 0.95 * ((1.0 - 0.52 * 0.52) / pow(max(0.08, 1.0 + 0.52 * 0.52 - 1.04 * cosSun), 1.5)) * 0.22;
    vec3 sunColV = uSettings.sunColorTurbidity.rgb * clamp(uSettings.sunDirIntensity.w * invLMax * 0.16, 0.05, 1.35);
    vec3 skyAmbV = vec3(0.24, 0.28, 0.34) * clamp(uSettings.envMapParams.x * invLMax * 0.08 + 0.20, 0.12, 0.80);

    float tau = 0.0;
    vec3 smokeRadiant = vec3(0.0);
    vec3 addEmissive = vec3(0.0);
    vec3 previous = vec3(0.0);
    int count = min(int(trail.extra.x), 96);
    for (int i = 0; i < count; ++i) {
        ParticleEmitterGPU puff = particleEmitters[MAX_PARTICLE_EMITTERS + 273u + uint(i)];
        float ttl = max(0.08, puff.colorPower.w);
        float age = trail.params.x - puff.posRadius.w;
        if (age < 0.0 || age > ttl) continue;
        float uAge = age / ttl;
        float mode = puff.extra.w;
        vec3 velDrift = puff.extra.xyz;

        if (mode > 0.5 && mode < 1.5) {
            // MODE 1: Crisp incandescent ballistic metal spark streak (4..7 mm realistic core, gravity-arcing!)
            vec3 pNow = puff.posRadius.xyz + velDrift * age + vec3(0.0, -4.9 * age * age, 0.0);
            vec3 vNow = velDrift + vec3(0.0, -9.8 * age, 0.0);
            vec3 seg = vNow * 0.018;
            vec3 delta = pNow - eye;
            float along = dot(seg, direction);
            vec3 proj = seg - direction * along;
            float u = clamp(-dot(delta, proj) / max(1e-6, dot(proj, proj)), -0.5, 0.5);
            delta += seg * u;
            float t = dot(direction, delta);
            if (t < 0.05 || t > limit) continue;
            float d2 = dot(delta - t * direction, delta - t * direction);
            // Distance-compensated fine incandescent spark streak (never 5 cm sausages!)
            float sparkRad = (0.0038 + 0.0032 * (1.0 - uAge)) * clamp(1.0 + t * 0.035, 1.0, 2.2);
            if (d2 > sparkRad * sparkRad * 9.0) continue;
            float core = exp(-d2 / (sparkRad * sparkRad));
            float cool = (1.0 - uAge) * (1.0 - uAge);
            vec3 sparkCol = mix(vec3(3.4, 0.65, 0.08), vec3(9.0, 6.2, 2.6), cool) * (puff.params.x * cool * core);
            addEmissive += sparkCol;
            continue;
        }
        if (mode > 1.5 && mode < 2.5) {
            // MODE 2: Exhaust Backfire Flame Burst (blue-white core -> hot orange tip)
            vec3 pNow = puff.posRadius.xyz + puff.colorPower.xyz * (0.35 + 0.65 * uAge);
            vec3 span = puff.colorPower.xyz * (1.0 - 0.3 * uAge);
            vec3 delta = pNow - eye;
            float along = dot(span, direction);
            vec3 proj = span - direction * along;
            float u = clamp(-dot(delta, proj) / max(1e-6, dot(proj, proj)), -0.5, 0.5);
            delta += span * u;
            float t = dot(direction, delta);
            float rF = 0.095 + 0.065 * uAge;
            if (t < 0.05 || t > limit + rF) continue;
            float d2 = dot(delta - t * direction, delta - t * direction);
            if (d2 > rF * rF * 2.5) continue;
            float g = exp(-d2 / (rF * rF * 0.55)) * (1.0 - uAge) * smoothstep(0.0, 0.12, uAge);
            vec3 flameCol = mix(vec3(5.8, 2.1, 0.25), vec3(2.4, 4.6, 8.5), smoothstep(-0.1, -0.5, u)) * (puff.params.x * g);
            addEmissive += flameCol;
            continue;
        }

        // MODE 0 (Tire Smoke), MODE 3 (Impact Plaster/Concrete Dust), MODE 4 (Radiator Steam / Pipe Mist)
        vec3 span = puff.colorPower.xyz;
        bool isDust = (mode > 2.5 && mode < 3.5);
        bool isSteam = (mode > 3.5);
        // Exponential aerodynamic drag + gentle gravity settling for Mode 3 bullet/crash dust (never drifts endlessly through walls!)
        float dragT = isDust ? ((1.0 - exp(-age * 2.5)) / 2.5) : age;
        vec3 gravityDrop = isDust ? vec3(0.0, -0.24 * age * age, 0.0) : vec3(0.0);
        vec3 delta = puff.posRadius.xyz - eye + velDrift * dragT + gravityDrop;

        // Physically scaled plume radii: bullet/wall dust expands 0.075 -> 0.32m (0.65m plume, NOT 4.4m giant sphere!)
        float baseR = isSteam ? 0.11 : (isDust ? 0.075 : 0.24);
        float growR = isSteam ? 0.32 : (isDust ? 0.24  : 0.68);
        float radius = baseR + dragT * growR;

        vec3 center = puff.posRadius.xyz;
        float phase = dot(center.xz, vec2(0.81, -0.56));
        float swirlAmp = isDust ? 0.06 : 0.24;
        delta.xz += dragT * vec2(swirlAmp * sin(phase + age * 2.4), swirlAmp * 1.15 * cos(phase * 0.74 - age * 2.6));

        float along = dot(span, direction);
        vec3 projected = span - direction * along;
        float u = clamp(-dot(delta, projected) / max(1e-6, dot(projected, projected)), -0.5, 0.5);
        delta += span * u;
        float t = dot(direction, delta);
        if (t < -radius || t > limit + radius) continue;
        vec3 off = delta - t * direction;
        float weight = 1.0 - dot(off, off) / (radius * radius);
        if (weight <= 0.0) continue;
        float extent = radius * sqrt(weight);
        float chord = max(0.0, min(t + extent, limit) - max(t - extent, 0.0));
        if (chord <= 0.0) continue;
        float mid = 0.5 * (min(t + extent, limit) + max(t - extent, 0.0));
        vec3 q = eye + direction * mid - velDrift * dragT;

        // Higher spatial curl frequency for fine plaster dust wisps
        float freqScale = isDust ? 2.2 : 1.0;
        float curl1 = fxNoise3D(q * (2.1 * freqScale) + vec3(0.0, age * 0.75, 0.0));
        float curl2 = fxNoise3D(q * (5.6 * freqScale) + vec3(curl1 * 1.3, -age * 0.5, age * 0.9));
        float fine  = fxNoise3D(q * (12.4 * freqScale) + vec3(curl2, curl1, age * 1.4));
        float billow = smoothstep(0.16, 0.86, 0.50 * curl1 + 0.34 * curl2 + 0.16 * fine);
        float dilution = pow(baseR / radius, isDust ? 1.55 : 1.45);
        float envAge = smoothstep(0.0, 0.08, uAge) * (1.0 - smoothstep(0.22, 1.0, uAge));
        float densGain = isSteam ? 0.90 : (isDust ? 1.10 : 1.15);
        float softEdge = weight * weight * smoothstep(0.06, 0.78, weight + (curl1 - 0.5) * 0.52);
        float mass = chord * softEdge * (0.05 + 1.35 * billow) * puff.params.x * dilution * envAge * densGain;

        float topLit = clamp(0.5 + 0.5 * (off.y / max(0.03, radius)), 0.0, 1.0);
        float selfShade = mix(0.38, 1.12, topLit * (0.65 + 0.35 * billow));
        vec3 baseTint = isSteam ? vec3(0.84, 0.88, 0.92)
                      : (isDust ? vec3(0.68, 0.65, 0.60) : vec3(0.76, 0.78, 0.81));
        // Modulate direct sun term gently so indoor drywall dust puffs aren't blindingly glowing in shadow
        float sunMix = isDust ? 0.55 : 1.0;
        vec3 litCol = baseTint * (skyAmbV * mix(0.58, 1.02, topLit) + sunColV * sunMix * hgPhase * selfShade);
        if (mode < 0.5 && puff.params.w > 0.05) {
            litCol += vec3(0.85, 0.06, 0.02) * (puff.params.w * (1.0 - uAge) * (1.0 - topLit) * 0.55);
        }
        smokeRadiant += litCol * mass;
        tau += mass;
        previous += mass * (eye + t * direction - velDrift * (isDust ? exp(-age * 2.5) : 1.0) * uSettings.deltaTime);
    }

    if (tau > 1e-4) {
        float opacity = 1.0 - exp(-tau);
        vec3 scatter = smokeRadiant / tau;
        colorHDR = mix(colorHDR, scatter, opacity);
        if (updateMv && opacity > 0.05) {
            vec4 clip = uCam.prevViewProj * vec4(previous / tau, 1.0);
            if (clip.w > 0.001) {
                mvPx = mix(mvPx, (clip.xy / clip.w * 0.5 + 0.5) * vec2(uSettings.width, uSettings.height)
                                 - (vec2(px) + 0.5), opacity * opacity);
            }
        }
    }
    colorHDR += addEmissive;
}

#endif // AETHER_FX_CLOUDS_GLSL
