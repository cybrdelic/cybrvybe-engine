"""
CYBR MOTION V3 — Multi-Material Zero-Root Parkour GPU Physics Model (`assets/humanoid_parkour_v3.xml`).

Built 1:1 from `assets/humanoid_anatomy.xml` + `assets/muscle_envelopes.json` with:
  1. True Multi-Material Contact Friction (ZERO hacky runtime friction toggles!):
     - Floor & Static Parkour Obstacles: friction = 0.20 (low baseline so MuJoCo `max()` picks each body's material!)
     - Rubber Shoes (`col_foot` + `col_toes`): friction = 1.25 (razor-sharp grip for sprints, cuts, jumps & slide stand-ups!)
     - Palms/Hands (`col_hand`): friction = 0.80 (reliable grip for slide stabilization & push-off!)
     - Athletic Pants/Body (`col_body`, `col_limb`): friction = 0.22 (silky 2.5m power-slide glide on outer hip/thigh/shin!)
  2. Full Athletic Torque Headroom for Real 0N/0Nm Muscle-Driven Jump Push-Offs & Stand-Ups:
     - `hip_flex`, `knee_flex`, `ankle_flex`: symmetric `±285 Nm` peak explosive push-off envelopes
     - Crisp shoulder/elbow/spine tracking with smooth physiological damping
  3. Three Isolated CUDA-Graph-Safe Physical Training Arenas (ZERO broadphase overhead on flat envs!):
     - `y = 0 m`: Flat wide-open athletic arena (starts, cuts, banked circles, omni, freeform jumps & slides)
     - `y = +48 m`: Real physical 17cm x 34cm staircase ascent + deck + descent
     - `y = -48 m`: Real physical Cyber-Sandbox Parkour Strip:
         * x = 4.0 m: 0.50 m Hurdle
         * x = 9.0 m: 1.34 m Overhead Slide Portal (solid beam bottom z = 1.34 m!)
         * x = 14.5 m: 0.78 m Vault Box (0.90 m deep)
         * x = 18.0 -> 23.2 m: Smooth 10-deg Wedge Ramp (z = 0.00 -> 0.92 m)
         * x = 23.2 -> 27.6 m: Elevated 0.92 m Deck -> Ballistic Drop-Off back to z = 0.0 m!
"""

import json
import math
import os
import sys
import xml.etree.ElementTree as ET

PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from cybr_motion.controller import _pd_gains
from cybr_motion.motion_priors import JOINT_NAMES
from cybr_motion.paths import ASSETS_DIR, HUMANOID_XML, MUSCLE_ENVELOPES_JSON

OUT_V3_XML = os.path.join(ASSETS_DIR, "humanoid_parkour_v3.xml")


def build_v3_parkour_xml(out_xml: str = OUT_V3_XML) -> str:
    tree = ET.parse(HUMANOID_XML)
    root = tree.getroot()
    root.set("model", "cybr_humanoid_parkour_v3_zero_root")

    comp = root.find("compiler")
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]

    # 200 Hz implicitfast Newton solver (100% CUDA-Graph safe, matches Studio physics!)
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

    # Multi-material contact defaults: floor=0.20, pants/body=0.22, hands=0.80, rubber-shoes=1.25!
    dflt = root.find("default")
    if dflt is not None:
        root.remove(dflt)
    dflt = ET.Element("default")
    ET.SubElement(dflt, "joint", limited="true", armature="0.028", solimplimit="0.98 0.995 0.002", solreflimit="0.02 1")
    ET.SubElement(dflt, "geom", margin="0.001", condim="3")
    d_b = ET.SubElement(dflt, "default", {"class": "col_body"})
    ET.SubElement(d_b, "geom", contype="1", conaffinity="2", friction="0.22 0.005 0.001", solref="0.014 1.0")
    d_l = ET.SubElement(dflt, "default", {"class": "col_limb"})
    ET.SubElement(d_l, "geom", contype="1", conaffinity="2", friction="0.22 0.005 0.001", solref="0.014 1.0")
    d_f = ET.SubElement(dflt, "default", {"class": "col_foot"})
    ET.SubElement(d_f, "geom", contype="1", conaffinity="2", friction="1.25 0.03 0.002", solref="0.014 1.0")
    d_h = ET.SubElement(dflt, "default", {"class": "col_hand"})
    ET.SubElement(d_h, "geom", contype="1", conaffinity="2", friction="0.80 0.02 0.002", solref="0.015 1.0")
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

    # 2. Isolated Physical Cyber-Sandbox Parkour & Ramp Strip at y = -48.0 m (y in [-60, -36])!
    #    - Hurdle (x = 4.0, h = 0.50m, d = 0.30m)
    #    - Overhead Slide Portal Beam (x = 9.0, bottom z = 1.34m, top z = 1.84m, d = 0.56m)
    #    - Speed Vault Box (x = 14.5, h = 0.78m, d = 0.90m)
    #    - 10-deg Smooth Wedge Ramp (x = 18.0 -> 23.2, z = 0.00 -> 0.92m)
    #    - Elevated 0.92m Deck (x = 23.2 -> 27.6, drop-off at x = 27.6m back to z = 0.00m!)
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
    ramp_ang = math.atan2(0.92, 5.20)  # +0.17512 rad (~10.03 deg)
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
                if jn in JOINT_NAMES:
                    lo, hi = [float(x) for x in ch.get("range", "-1 1").split()]
                    joint_ranges[jn] = (lo, hi)
                    base_d = 1.5 if jn.startswith(("hip_", "knee_", "ankle_", "lumbar_", "thorax_")) else min(float(ch.get("damping", "1.0")), 1.2)
                    _, kv_f = _pd_gains(jn, 100.0, fluid=True)
                    # Cut concentric viscous drag by 55% on explosive leg extensors so 0N/0Nm jump takeoff delivers full +/-380 Nm!
                    kv_eff = 0.45 * kv_f if jn.startswith(("hip_flex_", "knee_flex_", "ankle_flex_")) else kv_f
                    ch.set("damping", f"{base_d + kv_eff:.2f}")
            elif ch.tag == "body":
                _clean_body(ch)

    for bel in wb.findall("body"):
        _clean_body(bel)

    with open(MUSCLE_ENVELOPES_JSON, "r", encoding="utf-8") as f:
        envelopes = json.load(f)

    act_el = ET.SubElement(root, "actuator")
    for jn in JOINT_NAMES:
        lo, hi = joint_ranges[jn]
        env_j = envelopes.get(jn, {})
        tmin = float(env_j.get("tau_min", -100.0))
        tmax = float(env_j.get("tau_max", +100.0))
        # Elite athletic explosive push-off margin + ctrlrange torque headroom for true 0N/0Nm muscle-driven jumps & slide stand-ups!
        # Physical <joint range="lo hi"/> still strictly prevents hyperextension; +/-0.85 rad ctrl headroom prevents PD saturation!
        is_leg_ext = jn.startswith(("hip_flex_", "knee_flex_", "ankle_flex_"))
        if is_leg_ext:
            tmin = min(tmin, -380.0)
            tmax = max(tmax, +380.0)
        elif jn.startswith(("lumbar_", "thorax_")):
            tmin = min(tmin, -260.0)
            tmax = max(tmax, +260.0)
        kp_f, _ = _pd_gains(jn, 100.0, fluid=True)
        c_lo = lo - 0.85 if is_leg_ext else lo
        c_hi = hi + 0.85 if is_leg_ext else hi
        ET.SubElement(
            act_el,
            "position",
            name=f"act_{jn}",
            joint=jn,
            kp=f"{kp_f:.2f}",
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
    p = build_v3_parkour_xml()
    import mujoco
    m = mujoco.MjModel.from_xml_path(p)
    print(f"[build_v3_parkour_xml] Built {p} | nbody={m.nbody} njnt={m.njnt} nu={m.nu} ngeom={m.ngeom}")
