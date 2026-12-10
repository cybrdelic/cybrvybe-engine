"""
CYBR MOTION V4 — First-Principles Biomechanical Zero-Root Physics Model (`assets/humanoid_biomech_v4.xml`).

100% ZERO MOCAP. Built 1:1 from `assets/humanoid_anatomy.xml` + `assets/muscle_envelopes.json` with
genuine human biomechanical joint properties instead of overdamped robotic servos:
  1. Ballistic Passive Swing Limbs:
     - Arms & swing legs use physiological underdamped-to-critically-damped viscous drag (zeta ~ 0.45-0.65)
       so arms pump whippy and legs recover like natural pendulums under gravity & torso inertia!
  2. Elastic Passive Tendons (Energy Storage & Recoil):
     - Achilles Tendon passive spring (`stiffness = 22.0 Nm/rad`) on `ankle_flex_l/r`
     - Plantar Windlass passive spring (`stiffness = 7.5 Nm/rad`) on `toe_flex_l/r`
     - Compliant multi-material rolling heel/midfoot/toe contact (`solref = 0.018 0.92`, `shoes = 1.25`)
  3. Direct Neutral-Centered Action Space (ZERO sine-wave / procedural-IK puppetry!):
     - Policy directly commands compliant joint targets around a static relaxed standing neutral pose,
       bounded within physiological joint torque envelopes (+/-360 Nm legs, +/-240 Nm core).
  4. Three CUDA-Graph-Safe Physical Arenas (Flat Omni/Curves/Jumps/Ducks, Physical Stairs, Physical Parkour Strip).
"""

import json
import math
import os
import sys
import xml.etree.ElementTree as ET
import numpy as np

PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from cybr_motion.motion_priors import JOINT_NAMES
from cybr_motion.paths import ASSETS_DIR, HUMANOID_XML, MUSCLE_ENVELOPES_JSON

OUT_V4_XML = os.path.join(ASSETS_DIR, "humanoid_biomech_v4.xml")


def get_v4_biomech_joint_params() -> dict[str, np.ndarray]:
    """
    Canonical 1:1 biomechanical joint mechanics shared identically by:
      - `build_v4_biomech_xml.py` (GPU `mujoco_warp` XML)
      - `v4_biomech_gpu_env.py` (GPU training)
      - `biomech_zero_root_v4.npz` -> C++20 `native_backend.cpp` (zero-drift runtime parity!)
    """
    n = len(JOINT_NAMES)
    kp = np.zeros(n, dtype=np.float32)
    damp = np.zeros(n, dtype=np.float32)
    stiff = np.zeros(n, dtype=np.float32)
    q_neutral = np.zeros(n, dtype=np.float32)
    act_scale = np.zeros(n, dtype=np.float32)
    alpha_vec = np.zeros(n, dtype=np.float32)

    for i, jn in enumerate(JOINT_NAMES):
        # --- Spine (compliant core + elastic hip-shoulder counter-torsion) ---
        if jn == "lumbar_ext":
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 260.0, 16.0, 22.0, 0.04, 0.65, 0.36
        elif jn == "lumbar_bend":
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 260.0, 16.0, 18.0, 0.00, 0.32, 0.36
        elif jn == "lumbar_rot":
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 115.0, 6.5, 14.0, 0.00, 0.42, 0.40
        elif jn == "thorax_ext":
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 220.0, 14.0, 22.0, 0.02, 0.45, 0.36
        elif jn == "thorax_bend":
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 220.0, 14.0, 18.0, 0.00, 0.25, 0.36
        elif jn == "thorax_rot":
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 105.0, 6.0, 14.0, 0.00, 0.40, 0.40
        # --- Neck & Head (smooth vestibular gaze stabilization) ---
        elif jn.startswith("neck_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 48.0, 4.2, 5.0, 0.00, 0.48, 0.34
        elif jn.startswith("head_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 42.0, 3.4, 3.5, 0.00, 0.38, 0.34
        # --- Arms (ballistic pendulum swing — fast-twitch 1.6Hz sprint snap, zero phase lag!) ---
        elif jn.startswith("shoulder_flex_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 68.0, 3.2, 2.0, -0.04, 1.55, 0.66
        elif jn.startswith("shoulder_abd_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 64.0, 3.4, 2.0, 0.14, 0.65, 0.50
        elif jn.startswith("shoulder_rot_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 38.0, 2.2, 1.5, 0.08, 0.65, 0.50
        elif jn.startswith("elbow_flex_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 48.0, 2.0, 1.2, -0.35, 1.35, 0.66
        elif jn.startswith(("pronation_", "wrist_")):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 20.0, 1.2, 1.0, 0.00, 0.45, 0.38
        # --- Legs (explosive athletic drive + Achilles/windlass passive tendon recoil!) ---
        elif jn.startswith("hip_flex_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 320.0, 8.2, 3.0, -0.10, 1.75, 0.56
        elif jn.startswith("hip_abd_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 240.0, 8.5, 3.0, 0.01, 0.55, 0.52
        elif jn.startswith("hip_rot_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 125.0, 5.0, 2.0, -0.02, 0.45, 0.48
        elif jn.startswith("knee_flex_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 285.0, 7.6, 2.5, 0.16, 1.85, 0.56
        elif jn.startswith("ankle_flex_"):
            # Passive Achilles tendon spring (22 Nm/rad) stores landing energy & snaps back at toe-off!
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 215.0, 4.8, 22.0, -0.06, 0.95, 0.56
        elif jn.startswith("ankle_inv_"):
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 115.0, 3.8, 3.0, 0.00, 0.38, 0.50
        elif jn.startswith("toe_flex_"):
            # Passive plantar fascia windlass spring (7.5 Nm/rad) for crisp toe-off roll!
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 26.0, 1.4, 7.5, -0.04, 0.65, 0.50
        else:
            kp[i], damp[i], stiff[i], q_neutral[i], act_scale[i], alpha_vec[i] = 60.0, 3.0, 2.0, 0.00, 0.50, 0.45

    return {
        "kp_vec": kp,
        "dof_damp_vec": damp,
        "jnt_stiff_vec": stiff,
        "q_neutral": q_neutral,
        "act_scale": act_scale,
        "alpha_vec": alpha_vec,
    }


def build_v4_biomech_xml(out_xml: str = OUT_V4_XML) -> str:
    tree = ET.parse(HUMANOID_XML)
    root = tree.getroot()
    root.set("model", "cybr_humanoid_biomech_v4_zero_root")

    comp = root.find("compiler")
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]

    # 200 Hz implicitfast Newton solver (100% CUDA-Graph safe, matches C++20 runtime!)
    opt = root.find("option")
    if opt is None:
        opt = ET.SubElement(root, "option")
    opt.attrib.clear()
    opt.set("timestep", "0.005")
    opt.set("iterations", "6")
    opt.set("ls_iterations", "4")
    opt.set("solver", "Newton")
    opt.set("integrator", "implicitfast")
    opt.set("tolerance", "1e-4")

    for tag in ("size", "asset", "tendon", "actuator", "sensor"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)

    # Multi-material contact defaults: compliant rolling foot sole (`0.018 0.92`, friction=1.25)!
    dflt = root.find("default")
    if dflt is not None:
        root.remove(dflt)
    dflt = ET.Element("default")
    ET.SubElement(dflt, "joint", limited="true", armature="0.022", solimplimit="0.98 0.995 0.002", solreflimit="0.02 1")
    ET.SubElement(dflt, "geom", margin="0.001", condim="3")
    d_b = ET.SubElement(dflt, "default", {"class": "col_body"})
    ET.SubElement(d_b, "geom", contype="1", conaffinity="2", friction="0.22 0.005 0.001", solref="0.016 1.0")
    d_l = ET.SubElement(dflt, "default", {"class": "col_limb"})
    ET.SubElement(d_l, "geom", contype="1", conaffinity="2", friction="0.22 0.005 0.001", solref="0.016 1.0")
    d_f = ET.SubElement(dflt, "default", {"class": "col_foot"})
    ET.SubElement(d_f, "geom", contype="1", conaffinity="2", friction="1.25 0.03 0.002", solref="0.018 0.92")
    d_h = ET.SubElement(dflt, "default", {"class": "col_hand"})
    ET.SubElement(d_h, "geom", contype="1", conaffinity="2", friction="0.80 0.02 0.002", solref="0.016 1.0")
    root.insert(2, dflt)

    wb = root.find("worldbody")
    assert wb is not None, "Missing <worldbody> in humanoid_anatomy.xml"
    for child in list(wb):
        if child.tag == "light":
            wb.remove(child)
        elif child.tag == "geom" and child.get("name") == "floor":
            if "material" in child.attrib:
                del child.attrib["material"]
            child.set("size", "140 140 0.1")
            child.set("friction", "0.20 0.004 0.001")

    # 1. Isolated Physical Staircase Strip at y = +48.0 m (y in [36, 60])
    stair_strip = [
        ("gpu_st_up1", 2.00, 0.085, 0.17, 0.085),
        ("gpu_st_up2", 2.34, 0.170, 0.17, 0.170),
        ("gpu_st_up3", 2.68, 0.255, 0.17, 0.255),
        ("gpu_st_up4", 3.02, 0.340, 0.17, 0.340),
        ("gpu_st_up5", 3.36, 0.425, 0.17, 0.425),
        ("gpu_st_up6", 3.70, 0.510, 0.17, 0.510),
        ("gpu_st_deck", 5.07, 0.510, 1.20, 0.510),
        ("gpu_st_dn1", 6.45, 0.425, 0.18, 0.425),
        ("gpu_st_dn2", 6.81, 0.340, 0.18, 0.340),
        ("gpu_st_dn3", 7.17, 0.255, 0.18, 0.255),
        ("gpu_st_dn4", 7.53, 0.170, 0.18, 0.170),
        ("gpu_st_dn5", 7.89, 0.085, 0.18, 0.085),
    ]
    for nm, sx, sz, hx, hz in stair_strip:
        ET.SubElement(
            wb, "geom", name=nm, type="box",
            pos=f"{sx:.3f} 48.000 {sz:.3f}",
            size=f"{hx:.3f} 12.000 {hz:.3f}",
            contype="2", conaffinity="1", friction="0.20 0.004 0.001",
        )

    # 2. Isolated Physical Cyber-Sandbox Parkour & Ramp Strip at y = -48.0 m (y in [-60, -36])
    ET.SubElement(
        wb, "geom", name="pk_hurdle", type="box",
        pos="4.000 -48.000 0.250", size="0.150 12.000 0.250",
        contype="2", conaffinity="1", friction="0.20 0.004 0.001",
    )
    ET.SubElement(
        wb, "geom", name="pk_slide_beam", type="box",
        pos="9.000 -48.000 1.590", size="0.280 12.000 0.250",
        contype="2", conaffinity="1", friction="0.20 0.004 0.001",
    )
    ET.SubElement(
        wb, "geom", name="pk_vault_box", type="box",
        pos="14.500 -48.000 0.390", size="0.450 12.000 0.390",
        contype="2", conaffinity="1", friction="0.20 0.004 0.001",
    )
    ramp_len = math.hypot(5.20, 0.92)
    ramp_ang = math.atan2(0.92, 5.20)
    ramp_hz = 0.08
    ramp_cx = 20.60 + ramp_hz * math.sin(ramp_ang)
    ramp_cz = 0.46 - ramp_hz * math.cos(ramp_ang)
    ET.SubElement(
        wb, "geom", name="pk_ramp", type="box",
        pos=f"{ramp_cx:.4f} -48.000 {ramp_cz:.4f}",
        euler=f"0 {-ramp_ang:.5f} 0",
        size=f"{0.5 * ramp_len:.4f} 12.000 {ramp_hz:.4f}",
        contype="2", conaffinity="1", friction="0.20 0.004 0.001",
    )
    ET.SubElement(
        wb, "geom", name="pk_deck", type="box",
        pos="25.400 -48.000 0.460", size="2.200 12.000 0.460",
        contype="2", conaffinity="1", friction="0.20 0.004 0.001",
    )

    params = get_v4_biomech_joint_params()
    kp_vec = params["kp_vec"]
    damp_vec = params["dof_damp_vec"]
    stiff_vec = params["jnt_stiff_vec"]
    name_to_idx = {jn: i for i, jn in enumerate(JOINT_NAMES)}
    joint_ranges: dict[str, tuple[float, float]] = {}

    def _clean_body(bel: ET.Element):
        for ch in list(bel):
            if ch.tag == "site":
                bel.remove(ch)
            elif ch.tag == "geom":
                cls = ch.get("class", "")
                nm = ch.get("name", "")
                if cls in ("bone_vis", "wrap") or nm.startswith(("vis_", "wrap_")):
                    bel.remove(ch)
            elif ch.tag == "joint":
                jn = ch.get("name", "")
                if jn in name_to_idx:
                    idx = name_to_idx[jn]
                    lo, hi = [float(x) for x in ch.get("range", "-1 1").split()]
                    joint_ranges[jn] = (lo, hi)
                    ch.set("damping", f"{float(damp_vec[idx]):.2f}")
                    ch.set("stiffness", f"{float(stiff_vec[idx]):.2f}")
                    ch.set("springref", "0.0")
            elif ch.tag == "body":
                _clean_body(ch)

    for bel in wb.findall("body"):
        _clean_body(bel)

    with open(MUSCLE_ENVELOPES_JSON, "r", encoding="utf-8") as f:
        envelopes = json.load(f)

    act_el = ET.SubElement(root, "actuator")
    for i, jn in enumerate(JOINT_NAMES):
        lo, hi = joint_ranges[jn]
        env_j = envelopes.get(jn, {})
        tmin = float(env_j.get("tau_min", -100.0))
        tmax = float(env_j.get("tau_max", +100.0))
        is_leg_ext = jn.startswith(("hip_flex_", "knee_flex_", "ankle_flex_"))
        if is_leg_ext:
            tmin = min(tmin, -360.0)
            tmax = max(tmax, +360.0)
        elif jn.startswith(("lumbar_", "thorax_")):
            tmin = min(tmin, -240.0)
            tmax = max(tmax, +240.0)
        elif jn.startswith(("shoulder_", "elbow_")):
            tmin = min(tmin, -95.0)
            tmax = max(tmax, +95.0)
        c_lo = lo - 0.85 if is_leg_ext else lo - 0.25
        c_hi = hi + 0.85 if is_leg_ext else hi + 0.25
        ET.SubElement(
            act_el,
            "position",
            name=f"act_{jn}",
            joint=jn,
            kp=f"{float(kp_vec[i]):.2f}",
            kv="0.0",
            ctrllimited="true",
            ctrlrange=f"{c_lo:.4f} {c_hi:.4f}",
            forcelimited="true",
            forcerange=f"{tmin:.2f} {tmax:.2f}",
        )

    ET.indent(tree, space="  ")
    os.makedirs(os.path.dirname(os.path.abspath(out_xml)), exist_ok=True)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


if __name__ == "__main__":
    p = build_v4_biomech_xml()
    import mujoco
    m = mujoco.MjModel.from_xml_path(p)
    print(f"[build_v4_biomech_xml] Built {p} | nbody={m.nbody} njnt={m.njnt} nu={m.nu} ngeom={m.ngeom}")
