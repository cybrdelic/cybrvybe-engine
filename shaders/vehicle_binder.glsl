#ifndef IV_VEHICLE_BINDER
#define IV_VEHICLE_BINDER
vec3 binderF0(float metal,vec3 pigment,bool matte) {
    if(matte) return vec3(.18,.23,.28)*.046;
    // Retain the measured width but tint the buried reflection with the
    // actual pigment. Do not borrow a blue highlight for the solid red car.
    if(metal<.01) return .094*vec3(.030)*mix(vec3(1.),pigment,.76);
    if(metal<.2) return vec3(.013,.011,.0083)*.45;
    return vec3(.11,.13,.13)*.92*mix(vec3(1.),pigment,.52);
}
#endif
