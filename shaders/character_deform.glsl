// The renderer seeds both ping-pong vertex buffers with the complete CPU
// stream before enabling deformation. Keep the original UVs and vertex colors.
struct HairBind {
    vec4 restMobility;
    uint a;
    uint b;
    float sector;
    float segment;
};
layout(buffer_reference, scalar) readonly buffer HairBindings { HairBind bind[]; };
layout(buffer_reference, scalar) readonly buffer HairCage { vec4 delta[]; };

void deformHair(uint i) {
    HairBind h = HairBindings(pc.fixedAddr).bind[i];
    HairCage cage = HairCage(pc.frameAddr);
    vec3 low = mix(cage.delta[h.a].xyz, cage.delta[h.b].xyz, h.sector);
    vec3 high = mix(cage.delta[h.a+1u].xyz, cage.delta[h.b+1u].xyz, h.sector);
    pc.dst.v[i].position = h.restMobility.xyz + mix(low, high, h.segment)*h.restMobility.w;
}

struct SkinBind {
    vec4 position;
    vec4 normal;
    vec4 tangent;
    uvec4 joints;
    vec4 weights;
};
struct SkinBone {
    mat4 matrix;
    vec4 qr;  // GLM stores quaternion components as xyzw
};
layout(buffer_reference, scalar) readonly buffer SkinBindings { SkinBind bind[]; };
layout(buffer_reference, scalar) readonly buffer SkinPose {
    uvec4 flags; // bone count, dual-quaternion mode, shirt, reserved
    vec4 cloth;  // fallback hem sway xyz and breathing displacement
    vec4 clothRing[12]; // 12-sector radial shirt-hem cloth ring displacements
    SkinBone bones[];
};

vec3 skinRotate(vec4 q, vec3 v) {
    vec3 uv = cross(q.xyz, v);
    return v + 2.0*(q.w*uv + cross(q.xyz, uv));
}

vec4 skinDual(SkinBone b) {
    vec3 t=b.matrix[3].xyz;
    return .5*vec4(t*b.qr.w+cross(t,b.qr.xyz),-dot(t,b.qr.xyz));
}
void deformSkin(uint i) {
    SkinBind b = SkinBindings(pc.fixedAddr).bind[i];
    SkinPose pose = SkinPose(pc.frameAddr);
    vec3 p = b.position.xyz;
    vec3 n = b.normal.xyz;
    vec4 t = b.tangent;
    vec4 w = b.weights;
    if (w.x+w.y+w.z+w.w >= 1e-5) {
        uvec4 j = min(b.joints,uvec4(pose.flags.x-1u));
        bool linear = true;
        if (pose.flags.y != 0u) {
            vec4 q0 = pose.bones[j.x].qr;
            vec4 r = q0*w.x;
            vec4 d = skinDual(pose.bones[j.x])*w.x;
            for (int k=1; k<4; ++k) {
                if (w[k]<=0.0) continue;
                vec4 qr = pose.bones[j[k]].qr;
                float signedWeight = dot(q0,qr)<0.0 ? -w[k] : w[k];
                r += qr*signedWeight;
                d += skinDual(pose.bones[j[k]])*signedWeight;
            }
            float lenR = sqrt(r.w*r.w+r.x*r.x+r.y*r.y+r.z*r.z);
            if (lenR>1e-5) {
                float invL = 1.0/lenR;
                r *= invL;
                d *= invL;
                // Vector part of 2 * d * conjugate(r).
                vec3 translation = 2.0*(r.w*d.xyz - d.w*r.xyz + cross(r.xyz,d.xyz));
                p = skinRotate(r,p) + translation;
                n = skinRotate(r,n);
                t.xyz = skinRotate(r,t.xyz);
                linear = false;
            }
        }
        if (linear) {
            mat4 m = mat4(0.0);
            for (int k=0; k<4; ++k)
                if (w[k]>0.0) m += pose.bones[j[k]].matrix*w[k];
            p = (m*b.position).xyz;
            n = mat3(m)*n;
            t.xyz = mat3(m)*t.xyz;
        }
        float nl = length(n);
        float tl = length(t.xyz);
        n = nl>1e-6 ? n/nl : vec3(0.0,1.0,0.0);
        t = tl>1e-6 ? vec4(t.xyz/tl,t.w) : vec4(1.0,0.0,0.0,1.0);
    }
    if (pose.flags.z != 0u) {
        float hem = clamp((1.17-b.position.y)/0.215, 0.0, 1.0);
        if (hem>1e-3) {
            float th = atan(b.position.x, -b.position.z);
            if (th < 0.0) th += 6.28318530718;
            float fSec = th * (12.0 / 6.28318530718);
            uint s0 = uint(floor(fSec)) % 12u;
            uint s1 = (s0 + 1u) % 12u;
            float wSec = fract(fSec);
            vec3 ringOff = mix(pose.clothRing[s0].xyz, pose.clothRing[s1].xyz, wSec);
            p += ringOff * (hem * hem);
        }
        float chest = 1.0-clamp(abs(b.position.y-1.36)/0.11, 0.0, 1.0);
        if (chest>1e-3 && abs(pose.cloth.w)>1e-6)
            p += n*vec3(1.0,0.25,1.0)*(pose.cloth.w*chest);
    }
    pc.dst.v[i].position = p;
    pc.dst.v[i].normal = n;
    pc.dst.v[i].tangent = t;
}
