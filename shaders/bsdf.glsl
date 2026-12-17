// Physically Based OpenPBR BSDF with Exact 3-Lobe MIS Mixture PDF, Dielectric Glass & Velvet Sheen
#ifndef AETHER_BSDF_GLSL
#define AETHER_BSDF_GLSL

// Named botanical foliage tissue classes (conifer needles, broadleaves, dry golden meadow grass, wildflower petals).
// Other thin materials (cloth, curtains, umbrellas) retain their authored diffuse transmission.
bool thinBacklitLeaf(float f) {
    return (f == .19 || f == .25 || f == .28 || f == .30 || f == .38);
}

// Shared selection probability for diffuse sampling and direct-light MIS.
float thinSideProbability(float f) {
    if (thinBacklitLeaf(f)) return .5;
    return f > .20 ? clamp(f*.85,0.,.42) : 0.;
}

// Reciprocal Lambertian sheet. Estimate single-pass pigment survival from
// double-pass diffuse reflectance. Reserve 4% for interface reflection.
vec3 thinTransmission(vec3 albedo, float f) {
    if (!thinBacklitLeaf(f)) return albedo * f;
    vec3 r = clamp(albedo,0.,1.);
    // Warm golden dry-grass / straw tissue (.28) preserves golden wheat translucency without green chlorophyll shift
    vec3 tint = (f == .28) ? vec3(1.56, 1.38, 0.72) : vec3(1.22, 1.68, 0.86);
    vec3 t = sqrt(r) * f * tint;
    return min(t,max(vec3(0.),vec3(.96)-r));
}

vec3 thinProjected(vec3 albedo, float f, float ns, float ng) {
    return thinTransmission(albedo,f) * (thinBacklitLeaf(f) ? max(0.,-ng) : abs(ns));
}

float fresnelSchlickFloat(float cosTheta, float F0) {
    float m = clamp(1.0 - cosTheta, 0.0, 1.0);
    float m2 = m * m;
    return F0 + (1.0 - F0) * (m2 * m2 * m);
}

vec3 fresnelSchlickVec3(float cosTheta, vec3 F0) {
    float m = clamp(1.0 - cosTheta, 0.0, 1.0);
    float m2 = m * m;
    return F0 + (1.0 - F0) * (m2 * m2 * m);
}

float fresnelDielectric(float cosI, float eta) {
    cosI = clamp(cosI, -1.0, 1.0);
    if (cosI < 0.0) {
        eta = 1.0 / eta;
        cosI = -cosI;
    }
    float sin2T = eta * eta * (1.0 - cosI * cosI);
    if (sin2T >= 1.0) return 1.0; // Total Internal Reflection
    float cosT = sqrt(max(0.0, 1.0 - sin2T));
    float rs = (eta * cosI - cosT) / max(1e-5, eta * cosI + cosT);
    float rp = (cosI - eta * cosT) / max(1e-5, cosI + eta * cosT);
    return 0.5 * (rs * rs + rp * rp);
}

float D_GGX(float NdotH, float alpha) {
    float a2 = alpha * alpha;
    float d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / max(1e-6, PI * d * d);
}

float G1_GGX(float NdotV, float alpha) {
    float a2 = alpha * alpha;
    float denom = NdotV + sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
    return (2.0 * NdotV) / max(1e-6, denom);
}

float G2_GGX(float NdotV, float NdotL, float alpha) {
    float a2 = alpha * alpha;
    float gv = NdotL * sqrt(a2 + (1.0 - a2) * NdotV * NdotV);
    float gl = NdotV * sqrt(a2 + (1.0 - a2) * NdotL * NdotL);
    return (2.0 * NdotV * NdotL) / max(1e-6, gv + gl);
}

void computeAnisoAlpha(float alpha, float aniso, out float ax, out float ay) {
    float aspect = sqrt(1.0 - 0.9 * clamp(aniso, 0.0, 1.0));
    ax = max(0.001, alpha / aspect);
    ay = max(0.001, alpha * aspect);
}

float D_GGX_Aniso(float TdotH, float BdotH, float NdotH, float ax, float ay) {
    float d = (TdotH * TdotH) / (ax * ax) + (BdotH * BdotH) / (ay * ay) + NdotH * NdotH;
    return 1.0 / max(1e-6, PI * ax * ay * d * d);
}

float G1_GGX_Aniso(float TdotX, float BdotX, float NdotX, float ax, float ay) {
    float proj2 = ax * ax * TdotX * TdotX + ay * ay * BdotX * BdotX + NdotX * NdotX;
    return (2.0 * NdotX) / max(1e-6, NdotX + sqrt(max(0.0, proj2)));
}

float G2_GGX_Aniso(float TdotV, float BdotV, float NdotV, float TdotL, float BdotL, float NdotL, float ax, float ay) {
    float lv = NdotL * sqrt(max(0.0, ax * ax * TdotV * TdotV + ay * ay * BdotV * BdotV + NdotV * NdotV));
    float ll = NdotV * sqrt(max(0.0, ax * ax * TdotL * TdotL + ay * ay * BdotL * BdotL + NdotL * NdotL));
    return (2.0 * NdotV * NdotL) / max(1e-6, lv + ll);
}

// Heitz Visible Normal Distribution (VNDF) importance sampling
vec3 sampleGGX_VNDF(vec3 Ve, float ax, float ay, vec2 u) {
    vec3 Vh = safeNormalize(vec3(ax * Ve.x, ay * Ve.y, Ve.z), vec3(0.0, 0.0, 1.0));
    float lensq = Vh.x * Vh.x + Vh.y * Vh.y;
    vec3 T1 = lensq > 1e-7 ? vec3(-Vh.y, Vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
    vec3 T2 = cross(Vh, T1);

    float r = sqrt(clamp(u.x, 0.0, 1.0));
    float phi = TWO_PI * u.y;
    float t1 = r * cos(phi);
    float t2 = r * sin(phi);
    float s = 0.5 * (1.0 + Vh.z);
    t2 = (1.0 - s) * sqrt(max(0.0, 1.0 - t1 * t1)) + s * t2;

    vec3 Nh = t1 * T1 + t2 * T2 + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * Vh;
    return safeNormalize(vec3(ax * Nh.x, ay * Nh.y, max(0.0, Nh.z)), vec3(0.0, 0.0, 1.0));
}

// Evaluate Charlie Sheen microfacet NDF (safe against sin2h == 0)
float D_Charlie(float NdotH, float alpha) {
    float invR = 1.0 / max(0.04, alpha);
    float cos2h = NdotH * NdotH;
    float sin2h = max(1e-5, 1.0 - cos2h);
    return (2.0 + invR) * pow(sin2h, invR * 0.5) / TWO_PI;
}

void computeLobeProbabilities(MaterialGPU mat, float metallic, out float diffProb, out float specProb, out float coatProb) {
    coatProb = (mat.clearcoat > 0.01) ? clamp(0.35 * mat.clearcoat, 0.0, 0.45) : 0.0;
    float rem = 1.0 - coatProb;
    float baseSpecRatio = mix(0.25, 0.96, metallic);
    specProb = rem * baseSpecRatio;
    diffProb = rem * (1.0 - baseSpecRatio);
}

// Automotive binder lobes. Guenther et al., Table 1, ks * r at
// normal incidence. Transfer measured shape, retain authored pigment.
// The narrow interface is evaluated separately as neutral clear lacquer.
bool vehicleFinish(MaterialGPU m) {
    uint id=(m.gltfAuthored>>8u)&255u;
    return id==39u || id==28u;
}
float vehicleD(float nh,float alpha) {
    // The generic denominator floor suppresses the peak of polished paint
    // and invalidates the VNDF pdf. Rearrange to avoid cancellation at nh=1.
    float a2=alpha*alpha;
    float d=(1.-nh)*(1.+nh)+nh*nh*a2;
    return a2/(PI*d*d);
}
#include "vehicle_binder.glsl"
vec3 binderSpec(vec3 f0,float metal,vec3 pigment,float nv,float nl,float nh,float vh,
                float D,float G,float flakes) {
    // Under an IOR 1.5 clear coat the refracted angle cannot reach grazing.
    float inside=sqrt(.55555556+.44444444*vh*vh);
    vec3 result=fresnelSchlickVec3(inside,f0)*D*G;
    if(metal>.01) {
        // Polaris Silver broad distribution, reduced loading for pearl.
        float a=.38;
        vec3 wide=vec3(.065,.082,.088)*mix(vec3(1.),pigment,.52);
        result=result*flakes+wide*(metal<.2?.095:1.)*vehicleD(nh,a)*G2_GGX(nv,nl,a);
    }
    return result/max(1e-5,4.*nv*nl);
}

void evalOpaqueBSDFSplit(MaterialGPU mat, SurfaceSample surf, vec3 V, vec3 L, vec3 N, vec3 T, vec3 B,
                         out vec3 outDiff, out vec3 outSpec, out float outPdf) {
    float NdotL = dot(N, L);
    float NdotV = dot(N, V);
    if (NdotL <= 0.0 || NdotV <= 0.0) {
        outDiff = vec3(0.0);
        outSpec = vec3(0.0);
        outPdf = 0.0;
        return;
    }

    vec3 hv = V + L;
    float hLen2 = dot(hv, hv);
    vec3 H = (hLen2 > 1e-8) ? hv * inversesqrt(hLen2) : N;
    float NdotH = max(0.0, dot(N, H));
    float VdotH = max(0.0, dot(V, H));

    float rough = clamp(surf.roughness, 0.035, 1.0);
    float alpha = rough * rough;
    float metallic = clamp(surf.metallic, 0.0, 1.0);

    float F0_diel = pow((mat.ior - 1.0) / (mat.ior + 1.0), 2.0);
    vec3 F0 = mix(vec3(F0_diel), surf.albedo, metallic);
    bool paint=vehicleFinish(mat);
    if(paint) F0=binderF0(metallic,surf.albedo,mat.clearcoat<.1);
    vec3 F = fresnelSchlickVec3(VdotH, F0);

    // Specular microfacet GGX (anisotropic when mat.anisotropy > 0) + Kulla-Conty / Turquin multi-scattering energy compensation
    float D, G, g1SpecV;
    if (mat.anisotropy > 1e-3) {
        float ax, ay;
        computeAnisoAlpha(alpha, mat.anisotropy, ax, ay);
        float TdotH = dot(T, H), BdotH = dot(B, H);
        float TdotV = dot(T, V), BdotV = dot(B, V);
        float TdotL = dot(T, L), BdotL = dot(B, L);
        D = D_GGX_Aniso(TdotH, BdotH, NdotH, ax, ay);
        G = G2_GGX_Aniso(TdotV, BdotV, NdotV, TdotL, BdotL, NdotL, ax, ay);
        g1SpecV = G1_GGX_Aniso(TdotV, BdotV, NdotV, ax, ay);
    } else {
        D = D_GGX(NdotH, alpha);
        G = G2_GGX(NdotV, NdotL, alpha);
        g1SpecV = G1_GGX(NdotV, alpha);
    }
    vec3 spec = (D * G * F) / max(1e-5, 4.0 * NdotV * NdotL);
    vec3 fAvg = F0 + (1.0 - F0) / 21.0;
    float msScale = (rough * 0.62) * (1.0 - 0.35 * NdotL);
    spec *= (1.0 + F0 * msScale * fAvg * 1.85);

    if(paint) spec=binderSpec(F0,metallic,surf.albedo,NdotV,NdotL,NdotH,VdotH,D,G,1.);
    vec3 kD = (1.0 - F) * (1.0 - metallic) * (1.0 - mat.transmission);
    vec3 diff = kD * surf.albedo * INV_PI * (1.0 - mat.subsurfaceColor.w * 0.40);

    if (mat.sheen > 0.001) {
        float sheenMask = clamp(1.0 - metallic * 2.8, 0.0, 1.0);
        if (sheenMask > 0.001) {
            float Dsheen = D_Charlie(NdotH, max(0.32, rough));
            float rim = pow(clamp(1.0 - NdotV, 0.0, 1.0), 3.0);
            vec3 sheenTint = mix(vec3(1.0), surf.albedo, 0.30);
            spec += sheenMask * mat.sheen * sheenTint * min(Dsheen * rim * 0.18, 0.30);
        }
    }

    float coatWeight = mat.clearcoat;
    vec3 coatSpec = vec3(0.0);
    float coatRough = clamp(mat.clearcoatRoughness, 0.02, 1.0);
    float coatAlpha = coatRough * coatRough;
    float Dc = 0.0;
    if (coatWeight > 0.001) {
        Dc = paint ? vehicleD(clamp(NdotH,0.,1.),coatAlpha) : D_GGX(NdotH, coatAlpha);
        float Gc = G2_GGX(NdotV, NdotL, coatAlpha);
        float Fc = fresnelSchlickFloat(VdotH, 0.04) * coatWeight;
        coatSpec = vec3((Dc * Gc * Fc) / max(1e-5, 4.0 * NdotV * NdotL));
        diff *= (1.0 - Fc);
        spec *= (1.0 - Fc);
    }

    if (mat.subsurfaceColor.w > 0.001) {
        float sssWrap = max(0.0, (dot(N, L) + 0.45) / 1.45);
        diff += kD * mat.subsurfaceColor.rgb * mat.subsurfaceColor.w * sssWrap * 0.14 * INV_PI;
    }

    float diffProb, specProb, coatProb;
    computeLobeProbabilities(mat, metallic, diffProb, specProb, coatProb);
    float pdfDiff = NdotL * INV_PI;
    float pdfSpec = (D * g1SpecV) / max(1e-5, 4.0 * NdotV);
    float pdfCoat = (coatProb > 0.0) ? ((Dc * G1_GGX(NdotV, coatAlpha)) / max(1e-5, 4.0 * NdotV)) : 0.0;
    outPdf = max(1e-6, diffProb * pdfDiff + specProb * pdfSpec + coatProb * pdfCoat);

    outDiff = diff * NdotL;
    outSpec = (spec + coatSpec) * NdotL;
}

// Exact diffuse-only complement to evalOpaqueBSDFSplit (matches outDiff bit-for-bit without GGX/aniso/sheen/PDF math)
vec3 evalOpaqueBSDFDiffuseOnly(MaterialGPU mat, SurfaceSample surf, vec3 V, vec3 L, vec3 N) {
    float NdotV = dot(N, V);
    float NdotL = dot(N, L);
    if (NdotV <= 1e-4 || NdotL <= 1e-4) return vec3(0.0);

    vec3 hv = V + L;
    float hLen2 = dot(hv, hv);
    vec3 H = (hLen2 > 1e-8) ? hv * inversesqrt(hLen2) : N;
    float VdotH = max(0.0, dot(V, H));

    float metallic = clamp(surf.metallic, 0.0, 1.0);
    float F0_diel = pow((mat.ior - 1.0) / (mat.ior + 1.0), 2.0);
    vec3 F0 = mix(vec3(F0_diel), surf.albedo, metallic);
    bool paint=vehicleFinish(mat);
    if(paint) F0=binderF0(metallic,surf.albedo,mat.clearcoat<.1);
    vec3 F = fresnelSchlickVec3(VdotH, F0);

    vec3 kD = (1.0 - F) * (1.0 - metallic) * (1.0 - mat.transmission);
    vec3 diff = kD * surf.albedo * INV_PI * (1.0 - mat.subsurfaceColor.w * 0.40);
    if (mat.clearcoat > 0.001) {
        float Fc = fresnelSchlickFloat(VdotH, 0.04) * mat.clearcoat;
        diff *= (1.0 - Fc);
    }
    if (mat.subsurfaceColor.w > 0.001) {
        float sssWrap = max(0.0, (dot(N, L) + 0.45) / 1.45);
        diff += kD * mat.subsurfaceColor.rgb * mat.subsurfaceColor.w * sssWrap * 0.14 * INV_PI;
    }
    return diff * NdotL;
}

vec3 evalOpaqueBSDF(MaterialGPU mat, SurfaceSample surf, vec3 V, vec3 L, vec3 N, vec3 T, vec3 B, out float outPdf) {
    vec3 d, s;
    evalOpaqueBSDFSplit(mat, surf, V, L, N, T, B, d, s, outPdf);
    return d + s;
}

void sampleBSDF(MaterialGPU mat, SurfaceSample surf, vec3 V, vec3 geomN, vec3 N, vec3 T, vec3 B,
                bool frontFace, float dispersionIorShift, inout uint rng,
                out vec3 outL, out vec3 outWeight, out float outPdf, out bool outIsDelta,
                out bool outDidRefract, out bool outEnteredSSS) {
    outIsDelta = false;
    outDidRefract = false;
    outEnteredSSS = false;
    vec2 xi = rand02(rng);
    float rough = clamp(surf.roughness, 0.035, 1.0);
    float alpha = rough * rough;

    // 1. Transmissive dielectric glass / water
    float transProb = (mat.transmission >= 0.99) ? 1.0 : clamp(mat.transmission, 0.0, 1.0);
    if (transProb > 0.01 && (transProb >= 0.99 || rand01(rng) < transProb)) {
        outIsDelta = (surf.roughness < 0.06);
        float iorChannel = max(1.02, mat.ior + dispersionIorShift * mat.absorptionSigma.w);
        float eta = frontFace ? (1.0 / iorChannel) : iorChannel;

        vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, N)));
        vec3 Hlocal = (surf.roughness < 0.03) ? vec3(0.0, 0.0, 1.0) : sampleGGX_VNDF(Ve, alpha, alpha, xi);
        vec3 H = safeNormalize(T * Hlocal.x + B * Hlocal.y + N * Hlocal.z, N);
        if (dot(H, V) < 0.0) H = -H;

        float cosI = clamp(dot(V, H), 0.0, 1.0);
        float F = fresnelDielectric(cosI, eta);

        if (rand01(rng) < F) {
            outL = reflect(-V, H);
            if (dot(outL, geomN) <= 0.0) outL = reflect(-V, geomN);
            outWeight = vec3(1.0);
        } else {
            vec3 refr = refract(-V, H, eta);
            if (!(dot(refr, refr) >= 0.001)) {
                outL = reflect(-V, H);
                outWeight = vec3(1.0);
            } else {
                outL = safeNormalize(refr, -N);
                outWeight = surf.albedo;
                outDidRefract = true;
            }
        }
        outPdf = 1.0;
        return;
    }

    // 2. Random-Walk Subsurface Scattering entry (when refracting through diffuse dielectric boundary)
    if (mat.subsurfaceColor.w > 0.05 && frontFace) {
        float cosV = max(0.0, dot(N, V));
        float F_entry = fresnelSchlickFloat(cosV, 0.03);
        float sssEnterProb = mat.subsurfaceColor.w * (1.0 - F_entry) * 0.55;
        if (rand01(rng) < sssEnterProb) {
            // Enter solid toward inward cosine hemisphere
            vec3 t0, b0;
            buildONB(-geomN, t0, b0);
            float phi = TWO_PI * xi.x;
            float cosT = sqrt(max(0.05, xi.y));
            float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
            outL = normalize(t0 * (sinT * cos(phi)) + b0 * (sinT * sin(phi)) - geomN * cosT);
            outWeight = vec3(1.0) / max(0.25, 1.0); // energy carried by random-walk volume scattering
            outPdf = cosT * INV_PI;
            outIsDelta = true;
            outEnteredSSS = true;
            return;
        }
    }

    // 3. Thin-walled translucent foliage/fabric diffuse transmission (allows overhead sky/sun to glow through leaves from below)
    float transThinProb = (mat.flags > 0.08 && mat.transmission < 0.05 && mat.metallic < 0.1)
                        ? clamp(mat.flags * 0.55, 0.0, 0.35)
                        : 0.0;
    if (transThinProb > 0.0 && rand01(rng) < transThinProb) {
        float phi = TWO_PI * xi.x;
        float cosT = sqrt(max(thinBacklitLeaf(mat.flags) ? 0.0 : 0.01, xi.y));
        float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
        outL = normalize(T * (sinT * cos(phi)) + B * (sinT * sin(phi)) - N * cosT);
        outPdf = max(1e-5, cosT * INV_PI * transThinProb);
        outWeight = thinTransmission(surf.albedo,mat.flags) / transThinProb;
        outIsDelta = false;
        return;
    }

    // 4. Opaque OpenPBR 3-lobe importance sampling
    float opaqueSelProb = max(0.2, 1.0 - transThinProb);
    float metallic = clamp(surf.metallic, 0.0, 1.0);
    float diffProb, specProb, coatProb;
    computeLobeProbabilities(mat, metallic, diffProb, specProb, coatProb);

    float uLobe = rand01(rng);
    if (uLobe < coatProb) {
        float coatRough = clamp(mat.clearcoatRoughness, 0.02, 1.0);
        float coatAlpha = coatRough * coatRough;
        vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, N)));
        vec3 Hlocal = sampleGGX_VNDF(Ve, coatAlpha, coatAlpha, xi);
        vec3 H = safeNormalize(T * Hlocal.x + B * Hlocal.y + N * Hlocal.z, N);
        outL = reflect(-V, H);
    } else if (uLobe < coatProb + specProb) {
        float ax = alpha, ay = alpha;
        if (mat.anisotropy > 1e-3) {
            computeAnisoAlpha(alpha, mat.anisotropy, ax, ay);
        }
        vec3 Ve = vec3(dot(V, T), dot(V, B), max(1e-4, dot(V, N)));
        vec3 Hlocal = sampleGGX_VNDF(Ve, ax, ay, xi);
        vec3 H = safeNormalize(T * Hlocal.x + B * Hlocal.y + N * Hlocal.z, N);
        outL = reflect(-V, H);
    } else {
        float phi = TWO_PI * xi.x;
        float cosT = sqrt(xi.y);
        float sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
        outL = normalize(T * (sinT * cos(phi)) + B * (sinT * sin(phi)) + N * cosT);
    }

    if (dot(outL, geomN) <= 0.0 || dot(outL, N) <= 0.0) {
        outWeight = vec3(0.0);
        outPdf = 1.0;
        return;
    }

    float pdf = 0.0;
    vec3 f = evalOpaqueBSDF(mat, surf, V, outL, N, T, B, pdf);
    outPdf = pdf * opaqueSelProb;
    outWeight = f / max(1e-5, outPdf);
}

#endif
