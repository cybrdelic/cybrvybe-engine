// Physically-based 8-step Rayleigh + Mie + Ozone atmospheric sky scattering (SI cd/m^2)
#ifndef AETHER_SKY_GLSL
#define AETHER_SKY_GLSL

const float SUN_COS_RADIUS = 0.9999891; // ~0.267 deg solar half-angle
const float SUN_SOLID_ANGLE = 6.794e-5; // 2*PI*(1 - cos(0.267 deg))

vec3 sampleSunDiskDir(vec3 sunDir, vec2 u) {
    vec2 disk = concentricDiskSample(u) * sqrt(max(0.0, 1.0 - SUN_COS_RADIUS * SUN_COS_RADIUS));
    vec3 t, b;
    buildONB(sunDir, t, b);
    return normalize(sunDir + t * disk.x + b * disk.y);
}

float phaseRayleigh(float cosT) {
    return (3.0 / (16.0 * PI)) * (1.0 + cosT * cosT);
}

float phaseHG(float cosT, float g) {
    float g2 = g * g;
    float denom = max(1e-4, 1.0 + g2 - 2.0 * g * cosT);
    return (1.0 - g2) / (4.0 * PI * denom * sqrt(denom));
}

#include "marine_atmosphere.glsl"

float fbmClouds(vec2 p) {
    float s = 0.0;
    float a = 0.5;
    mat2 rot = mat2(0.80, -0.60, 0.60, 0.80);
    for (int i = 0; i < 4; ++i) {
        s += a * skyNoise2(p);
        p = rot * p * 2.07 + vec2(13.1, 7.7);
        a *= 0.5;
    }
    return s;
}

float raySphereIntersectTop(vec3 ro, vec3 rd, float r) {
    float b = dot(ro, rd);
    float c = dot(ro, ro) - r * r;
    float h = b * b - c;
    if (h < 0.0) return -1.0;
    return -b + sqrt(h);
}

// A fixed angular cloud field shared by camera, reflected and indirect rays.
// The direct beam receives the layer's mean transmittance on the CPU.
vec3 layerClouds(vec3 sky, vec3 rd, vec3 sunDir) {
    vec4 c = uSettings.clouds;
    if (c.x <= 0.0 || c.z <= 0.0 || rd.y <= 0.0) return sky;
    vec2 uv = rd.xz / ((rd.y + 0.16) * max(0.1, c.y)) + vec2(c.w, 0.0);
    float v = clamp(fbmClouds(uv), 0.0, 1.0);
    float alpha = smoothstep(0.96, 1.24, v + 1.28*c.x) * smoothstep(0.0, 0.18, rd.y);
    float scatter = pow(max(dot(rd, sunDir), 0.0), 5.0);
    float Y = dot(sky, vec3(0.2126, 0.7152, 0.0722));
    vec3 veil = mix(vec3(0.84,0.90,1.0),uSettings.sunColorTurbidity.rgb,0.45)
              * Y * (1.8 + 1.2*scatter + 0.55*v - 0.95*c.x);
    return mix(sky, veil, c.z * min(1.0, c.x*8.0) * alpha);
}


float beamFraction(vec3 receiver) {
    if(uSettings.envMapParams.z> -1.5) return .45;
    return exp(-marinePath(receiver,normalize(uSettings.sunDirIntensity.xyz)));
}

// Front-to-back integration for camera misses returning (effInscatter, effTrans).
// Only occupied samples trace toward the sun. The indirect estimator above does not run this nested loop.
vec4 visibleMarineClouds(vec3 rd) {
    vec3 sun=normalize(uSettings.sunDirIntensity.xyz);
    vec3 eye=uCam.position.xyz;
    if(rd.y<=.018 || eye.y>=510.0 || cloudExtinction()<=0.0) return vec4(0.0, 0.0, 0.0, 1.0);
    float lo=max(0.0,(396.0-eye.y)/rd.y);
    float lengthM=(510.0-eye.y)/rd.y-lo;
    int steps=clamp(int(ceil(lengthM/7.5)),24,72);
    float ds=lengthM/float(steps);
    float sigma=cloudExtinction();
    vec3 incident=uSettings.sunColorTurbidity.rgb*uSettings.sunDirIntensity.w;
    vec3 fill=coastalSky(vec3(0,1,0),sun);
    float mu=clamp(dot(rd,sun),-1.0,1.0);
    float phase=.68*phaseHG(mu,.69)+.32*phaseHG(mu,-.27);
    // Successive scattering broadens each lobe. Keep higher orders
    // bounded and nearly isotropic in the optically thick core.
    float second=.68*phaseHG(mu,.69*.69)+.32*phaseHG(mu,.27*.27);
    float trans=1.0;
    vec3 inscatter=vec3(0.0);
    // Stratification suppresses horizon bands without moving the cloud field.
    float shift=fract(52.982*fract(dot(floor(rd.xy*vec2(1537.0,1583.0)),vec2(.06711056,.00583715))));
    for(int i=0;i<steps && trans>.012;i++){
        vec3 p=eye+rd*(lo+(float(i)+.12+.76*shift)*ds);
        vec3 q=marineCoord(p);
        float bodyVal;
        float rho=cloudDensitySkip(q, bodyVal);
        if(rho<.001){
            // Lipschitz-safe empty-space skipping using signed condensation distance cloudBody(q).
            if(bodyVal < -.182 - .030*ds) i += 2;
            else if(bodyVal < -.182 - .015*ds) i += 1;
            continue;
        }
        float sunTau=cloudLightingDepth(p,sun,sigma);
        float direct=exp(-sunTau);
        float multi=.78*second*exp(-.40*sunTau)+.035*exp(-.09*sunTau);
        // Skylight is weaker below a dense cap, brighter at exposed rims.
        float cap=filteredDeck(q+vec3(0,0,.18))*(1.-q.z);
        vec3 source=fill*(.68+q.z)*exp(-.91*cap)+incident*(phase*direct+multi);
        float absorb=1.0-exp(-rho*sigma*ds);
        inscatter+=source*(trans*absorb);
        trans*=1.0-absorb;
    }
    float air=exp(-.068*lo*.001)*smoothstep(.018,.095,rd.y);
    return vec4(inscatter * air, mix(1.0, trans, air));
}

vec3 visibleMarineSky(vec3 rd,vec3 clearSky) {
    vec4 cl = visibleMarineClouds(rd);
    return clearSky * cl.a + cl.rgb;
}

vec3 evalSkyFrom(vec3 origin,vec3 rd, bool includeSunDisk) {
    vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
    float sunLux = uSettings.sunDirIntensity.w;

    if (uSettings.envMapParams.z < 0.0) {
        vec3 sky = coastalSky(rd,sunDir);
        float clearBeam=1.0;
        if(uSettings.envMapParams.z< -1.5) {
            float depth=marinePath(origin,rd);
            clearBeam=exp(-depth);
            if(depth>0.0) {
                // Single-scattering source with a hemispherical diffuse term.
                // A distant cloud bank fades into the intervening marine air.
                float c=clamp(dot(rd,sunDir),-1.0,1.0);
                vec3 sunlight=uSettings.sunColorTurbidity.rgb*sunLux;
                vec3 diffuse=coastalSky(vec3(0,1,0),sunDir);
                // Sky fill persists under the deck. The sunlit rim is
                // brighter than the optically thick, self-shadowed base.
                vec3 source=diffuse*1.25+sunlight*(max(0.0,sunDir.y)*.34+phaseHG(c,.65)*.24)
                            *(.24+.76*exp(-.32*depth));
                float nearT=exp(-.026/max(rd.y,.001));
                sky=mix(sky,source,(1.0-clearBeam)*nearT);
            }
        } else sky=layerClouds(sky,rd,sunDir);
        // The table excludes the disk. Match solid angle to the direct sampler.
        if (includeSunDisk && dot(rd,sunDir) >= SUN_COS_RADIUS && rd.y >= 0.0)
            sky += uSettings.sunColorTurbidity.rgb * (clearBeam*sunLux / SUN_SOLID_ANGLE);
        return sky;
    }

    if (uSettings.envMapParams.x > 0.0) {
        float rot = uSettings.envMapParams.y;
        float c = cos(rot);
        float s = sin(rot);
        vec3 r = vec3(c * rd.x - s * rd.z, rd.y, s * rd.x + c * rd.z);
        float u = fract(atan(-r.z, r.x) / TWO_PI + 0.5);
        float v = clamp(acos(clamp(r.y, -1.0, 1.0)) / PI, 0.001, 0.999);
        float lod = (includeSunDisk || uSettings.envMapParams.z > 0.0) ? 0.0 : 2.0;
        vec3 env = textureLod(uEnvMap, vec2(u, v), lod).rgb * uSettings.envMapParams.x;
        env = layerClouds(env,rd,sunDir);
        float cosTheta = dot(rd, sunDir);
        if (includeSunDisk && cosTheta >= SUN_COS_RADIUS && sunLux > 0.01 && rd.y > -0.02) {
            float limb = clamp((cosTheta - SUN_COS_RADIUS) / (1.0 - SUN_COS_RADIUS), 0.0, 1.0);
            float limbDark = pow(limb, 0.35);
            vec3 solarDiskRad = uSettings.sunColorTurbidity.rgb * (sunLux * 0.45 / SUN_SOLID_ANGLE) * (0.65 + 0.55 * limbDark);
            env += solarDiskRad;
        }
        return max(vec3(0.0), env);
    }

    // Explicit zero disables the procedural atmosphere. HDRI remains independently controlled.
    if (uSettings.skyExposure <= 0.0 && sunLux <= 0.0) return vec3(0.0);
    float turbidity = clamp(uSettings.sunColorTurbidity.w, 1.0, 8.0);
    float warmHaze = clamp((turbidity - 2.0) * 0.55, 0.0, 1.0);
    // Physical sky luminance calibrated to direct sun (0.45*sunLux): crisp ~2,200-4,000 nits clear alpine sky -> 4-6:1 sun/shadow contrast!
    float clearSkyBalance = mix(0.42, 0.92, warmHaze);
    float skyScale = max(0.0, uSettings.skyExposure) * (max(15000.0, sunLux) * 0.19 * clearSkyBalance);

    // Planetary spherical-shell constants (meters)
    const float R_EARTH = 6360000.0;
    const float R_ATMO  = 6420000.0;
    const float H_RAY   = 8000.0;
    const float H_MIE   = 1200.0;

    const vec3 betaR = vec3(5.8e-6, 13.5e-6, 33.1e-6);
    const vec3 betaO = vec3(0.65e-6, 1.88e-6, 0.085e-6); // Ozone Chappuis zenith depth
    float mieFactor = 21.0e-6 * (0.45 + 0.55 * turbidity);
    const vec3 betaM = vec3(mieFactor);

    vec3 viewDir = rd;
    // Reflect below-horizon rays gently onto distant aerial ground bounce so arch openings stay seamless
    float horizonFade = smoothstep(-0.08, 0.05, viewDir.y);
    if (viewDir.y < 0.01) {
        viewDir = normalize(vec3(viewDir.x, max(0.01, abs(viewDir.y) * 0.25), viewDir.z));
    }

    vec3 ro = vec3(0.0, R_EARTH + 80.0, 0.0);
    float tMax = raySphereIntersectTop(ro, viewDir, R_ATMO);
    tMax = max(1000.0, min(tMax, 140000.0));

    const int STEPS = 8;
    float dt = tMax / float(STEPS);
    float odR = 0.0;
    float odM = 0.0;
    float odO = 0.0;
    vec3 sumR = vec3(0.0);
    vec3 sumM = vec3(0.0);

    float cosTheta = dot(viewDir, sunDir);
    float pr = phaseRayleigh(cosTheta);
    float pm = phaseHG(cosTheta, 0.76);

    for (int i = 0; i < STEPS; ++i) {
        vec3 p = ro + viewDir * ((float(i) + 0.5) * dt);
        float alt = max(0.0, length(p) - R_EARTH);
        float dR = exp(-alt / H_RAY) * dt;
        float dM = exp(-alt / H_MIE) * dt;
        float dO = max(0.0, 1.0 - abs(alt - 25000.0) / 15000.0) * dt * 0.4;
        odR += dR;
        odM += dM;
        odO += dO;

        // Analytic sun optical depth approximation (2-step Chapman-like)
        float sunElev = max(0.03, sunDir.y + 0.04);
        float odSunR = exp(-alt / H_RAY) * (H_RAY / sunElev);
        float odSunM = exp(-alt / H_MIE) * (H_MIE / sunElev);
        float odSunO = exp(-max(0.0, abs(alt - 25000.0)) / 15000.0) * (15000.0 / sunElev) * 0.25;

        vec3 tau = betaR * (odR + odSunR) + betaM * 1.1 * (odM + odSunM) + betaO * (odO + odSunO);
        vec3 atten = exp(-tau);
        sumR += atten * dR;
        sumM += atten * dM;
    }

    vec3 rayCol = sumR * betaR * pr;
    // Neutralize excessive deep-blue skylight saturation in hazy daylight atmospheres
    rayCol = mix(rayCol, vec3(luminance(rayCol)) * vec3(1.02, 0.99, 0.94), warmHaze * 0.82);
    // Keep clear-sky Rayleigh scatter true azure-blue even when direct sunlight is warm golden
    vec3 sunTint = mix(vec3(1.0), uSettings.sunColorTurbidity.rgb, mix(0.16, 0.65, warmHaze));
    vec3 sky = sunTint * (rayCol + sumM * betaM * pm) * 20.0 * skyScale;

    // Physically-based atmospheric multiple scattering (true Rayleigh azure on clear alpine days, neutral daylight on hazy limestone)
    float sunElevFactor = clamp(sunDir.y * 1.8 + 0.14, 0.06, 1.0);
    float zenithLift = 1.0 + warmHaze * 0.42 * smoothstep(0.18, 0.92, viewDir.y);
    vec3 msSky = mix(vec3(0.34, 0.54, 1.00), vec3(1.01, 0.98, 0.92), warmHaze)
               * sunElevFactor * skyScale * mix(0.22, 0.29, warmHaze) * zenithLift;
    sky += msSky;

    // Subtle aerial ground bounce near & below horizon (natural atmospheric blue-white horizon, zero neon cyan!)
    vec3 horizonHaze = mix(vec3(0.60, 0.74, 0.96), vec3(0.94, 0.90, 0.84), warmHaze) * sunElevFactor * skyScale * 0.30;
    vec3 earthBounce = vec3(0.18, 0.16, 0.14) * sunElevFactor * skyScale * 0.65;
    sky = mix(earthBounce, sky, horizonFade);
    sky = mix(sky, horizonHaze * 0.8 + sky * 0.35, exp(-max(0.0, viewDir.y) * 14.0) * 0.35);

    // High-altitude sunlit cirrus & cumulus wisps
    if (uSettings.clouds.x >= 0.0) {
        sky = layerClouds(sky,rd,sunDir);
    } else if (rd.y > 0.02) {
        vec2 cloudUV = rd.xz / (rd.y + 0.16) * 0.48 + vec2(uSettings.time * 0.0025, 0.0);
        float density = smoothstep(0.46, 0.78, fbmClouds(cloudUV * 2.1));
        float cloudFade = smoothstep(0.02, 0.24, rd.y);
        float forwardScatter = 0.65 + 0.95 * pow(max(0.0, cosTheta), 5.0);
        vec3 cloudCol = mix(vec3(0.42, 0.49, 0.60), uSettings.sunColorTurbidity.rgb * 1.18, 0.68)
                      * forwardScatter * sunElevFactor * skyScale * 1.15;
        sky = mix(sky, cloudCol, density * cloudFade * mix(0.22, 0.45, warmHaze));
    }

    // Limb-darkened physical solar disk
    if (includeSunDisk && cosTheta >= SUN_COS_RADIUS && sunLux > 0.01 && rd.y > -0.02) {
        float limb = clamp((cosTheta - SUN_COS_RADIUS) / (1.0 - SUN_COS_RADIUS), 0.0, 1.0);
        float limbDark = pow(limb, 0.35);
        vec3 solarDiskRad = uSettings.sunColorTurbidity.rgb * (sunLux * 0.45 / SUN_SOLID_ANGLE) * (0.65 + 0.55 * limbDark);
        sky += solarDiskRad;
    }

    return max(vec3(0.0), sky);
}

vec3 evalSkyAtmosphere(vec3 rd,bool includeSunDisk) {
    return evalSkyFrom(uCam.position.xyz,rd,includeSunDisk);
}

#ifdef AETHER_BIND_MARINE_LUT
vec3 sampleMarineSkyInd(vec3 rd, bool includeSunDisk) {
    float u = fract(atan(rd.z, rd.x) * (1.0 / TWO_PI) + 0.5);
    float vPx = (rd.y < 0.0 && uSettings.envMapParams.z >= 0.)
        ? float(MARINE_IND_H - 1)
        : (float(MARINE_IND_H - 2) * sqrt(asin(clamp(rd.y, 0.0, 1.0)) * (2.0 / PI)));
    float v = (vPx + 0.5) / float(MARINE_IND_H);
    vec4 s = textureLod(uMarineSkyInd, vec2(u, v), 0.0);
    vec3 sky = s.rgb * preExposureLMax();
    if(uSettings.envMapParams.z<0.) sky*=mix(vec3(1.),vec3(.055,.21,.36),smoothstep(0.,.09,-rd.y));
    if (includeSunDisk) {
        vec3 sunDir = normalize(uSettings.sunDirIntensity.xyz);
        if (dot(rd, sunDir) >= SUN_COS_RADIUS && rd.y >= 0.0) {
            sky += uSettings.sunColorTurbidity.rgb * (s.a * uSettings.sunDirIntensity.w / SUN_SOLID_ANGLE);
        }
    }
    return sky;
}
#endif

vec3 evalCameraSky(vec3 rd) {
    vec3 sun=normalize(uSettings.sunDirIntensity.xyz);
    if(uSettings.envMapParams.z< -1.5 && dot(rd,sun)<SUN_COS_RADIUS) {
        // Subtle natural photographic coastal sky polarization (no cartoon cobalt inflation).
        vec3 sky = coastalSky(rd,sun);
        float y = dot(sky,vec3(.2126,.7152,.0722));
        float blue = smoothstep(.08,.58,(sky.b-sky.r)/max(y,1e-6));
        float low = min(sky.r,min(sky.g,sky.b));
        float gain = min(.16 * blue, .22 * low / max(y-low,1e-6));
        return visibleMarineSky(rd,sky + gain*(sky-vec3(y)));
    }
    return evalSkyAtmosphere(rd,true);
}

#endif
