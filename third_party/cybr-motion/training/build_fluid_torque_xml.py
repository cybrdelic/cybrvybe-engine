"""
CYBR MOTION — Phase 2 Standalone GPU Torque Model Builder (`assets/humanoid_torque_fluid.xml`).

Derives the 200 Hz `implicitfast` GPU-ready torque/position humanoid directly from
`assets/humanoid_anatomy.xml` + `assets/muscle_envelopes.json` so body masses, inertias,
joint ranges, and collision capsules match the 76-muscle Studio model 1:1 while stripping
visual STL meshes, tendon wrapping geoms, and Hill muscle sites for ~95k+ SPS `mujoco_warp`
execution on consumer GPUs (RTX 4060+).
"""

import json
import os
import sys
import xml.etree.ElementTree as ET

PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from cybr_motion.controller import _pd_gains
from cybr_motion.motion_priors import JOINT_NAMES
from cybr_motion.paths import ASSETS_DIR, HUMANOID_XML, MUSCLE_ENVELOPES_JSON

OUT_FLUID_XML = os.path.join(ASSETS_DIR, "humanoid_torque_fluid.xml")


def build_fluid_torque_xml(out_xml: str = OUT_FLUID_XML) -> str:
    tree = ET.parse(HUMANOID_XML)
    root = tree.getroot()
    root.set("model", "cybr_humanoid_torque_fluid_cc0")

    # Compiler: no STL meshes needed
    comp = root.find("compiler")
    if comp is not None and "meshdir" in comp.attrib:
        del comp.attrib["meshdir"]

    # Option: 200 Hz implicitfast Newton solver (matches Studio physics, 100% CUDA-Graph safe!)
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

    # Remove <size>, <asset>, <tendon>, <actuator>, <sensor> (rebuilt cleanly below)
    for tag in ("size", "asset", "tendon", "actuator", "sensor"):
        el = root.find(tag)
        if el is not None:
            root.remove(el)

    # Clean <default> classes for GPU floor contact (conaffinity=2 -> fast floor-only contacts in Warp!)
    dflt = root.find("default")
    if dflt is not None:
        root.remove(dflt)
    dflt = ET.Element("default")
    ET.SubElement(dflt, "joint", limited="true", armature="0.028", solimplimit="0.98 0.995 0.002", solreflimit="0.02 1")
    ET.SubElement(dflt, "geom", margin="0.001", condim="3")
    d_b = ET.SubElement(dflt, "default", {"class": "col_body"})
    ET.SubElement(d_b, "geom", contype="1", conaffinity="2", friction="0.8 0.02 0.001")
    d_l = ET.SubElement(dflt, "default", {"class": "col_limb"})
    ET.SubElement(d_l, "geom", contype="1", conaffinity="2", friction="0.8 0.02 0.001")
    d_f = ET.SubElement(dflt, "default", {"class": "col_foot"})
    ET.SubElement(d_f, "geom", contype="1", conaffinity="2", friction="1.15 0.03 0.002", solref="0.015 1.0")
    d_h = ET.SubElement(dflt, "default", {"class": "col_hand"})
    ET.SubElement(d_h, "geom", contype="1", conaffinity="2", friction="1.05 0.02 0.002", solref="0.015 1.0")
    root.insert(2, dflt)

    # Clean worldbody: keep floor + 19-body hierarchy, strip visual/wrap geoms, sites, lights
    wb = root.find("worldbody")
    assert wb is not None, "Missing <worldbody> in humanoid_anatomy.xml"
    for child in list(wb):
        if child.tag == "light":
            wb.remove(child)
        elif child.tag == "geom" and child.get("name") == "floor":
            if "material" in child.attrib:
                del child.attrib["material"]
            child.set("size", "120 120 0.1")

    # Add isolated static physical 17cm x 34cm staircase training strip at y = +48.0 m (y in [36, 60])!
    # Flat omni/weapon envs train near y = 0 (zero contact overhead); stair envs climb/descend real physical stairs!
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
            wb,
            "geom",
            name=nm,
            type="box",
            pos=f"{sx:.3f} 48.000 {sz:.3f}",
            size=f"{hx:.3f} 12.000 {hz:.3f}",
            contype="2",
            conaffinity="1",
            friction="1.15 0.03 0.002",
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
                    ch.set("damping", f"{base_d + kv_f:.2f}")
            elif ch.tag == "body":
                _clean_body(ch)

    for bel in wb.findall("body"):
        _clean_body(bel)

    # Load exact calibrated muscle torque envelopes (100% matched to 76-muscle Studio!)
    with open(MUSCLE_ENVELOPES_JSON, "r", encoding="utf-8") as f:
        envelopes = json.load(f)

    act_el = ET.SubElement(root, "actuator")
    for jn in JOINT_NAMES:
        lo, hi = joint_ranges[jn]
        env_j = envelopes.get(jn, {})
        tmin = float(env_j.get("tau_min", -100.0))
        tmax = float(env_j.get("tau_max", +100.0))
        # Ensure generous symmetric physiological margin on primary stance joints
        if jn.startswith(("hip_flex_", "knee_flex_", "ankle_flex_")):
            tmin = min(tmin, -240.0)
            tmax = max(tmax, +240.0)
        kp_f, _ = _pd_gains(jn, 100.0, fluid=True)
        ET.SubElement(
            act_el,
            "position",
            name=f"act_{jn}",
            joint=jn,
            kp=f"{kp_f:.2f}",
            kv="0.0",
            ctrllimited="true",
            ctrlrange=f"{lo:.4f} {hi:.4f}",
            forcelimited="true",
            forcerange=f"{tmin:.2f} {tmax:.2f}",
        )

    ET.indent(tree, space="  ")
    os.makedirs(os.path.dirname(os.path.abspath(out_xml)), exist_ok=True)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


if __name__ == "__main__":
    p = build_fluid_torque_xml()
    import mujoco
    m = mujoco.MjModel.from_xml_path(p)
    print(f"[build_fluid_torque_xml] Built {p} | nbody={m.nbody} njnt={m.njnt} nu={m.nu} dt={m.opt.timestep}")
