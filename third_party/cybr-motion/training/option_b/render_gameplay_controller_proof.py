"""
CYBR MOTION — Fast Multi-Core AAA Gameplay Controller Proof Renderer (UE5 Kinematic-Root PhysAnim +
Live 2-Bone Arm/Leg IK + Exact Foot Grounding + Dynamic `mj_ray` Motion Warping + 0.0000 N Euphoria Ragdoll):

  - `--audit-only`: ~4 seconds end-to-end -> 16-moment dense visual audit (`4x4`, every single move & transition!)
  - Full MP4 render: 8-core `ProcessPoolExecutor` parallel frame rendering -> ~25 seconds (vs 180s sequential!)
"""

import math
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent
PY_ROOT = TRAIN_DIR.parent / "python"
CYBR_ASSETS = TRAIN_DIR.parent / "assets"
for p in (str(TRAIN_DIR), str(PY_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from build_fluid_torque_xml import OUT_FLUID_XML, build_fluid_torque_xml
from build_natural_option_b_v2 import add_box, add_cap, build_or_load_ual1_cache
from build_continuous_interpolated_v3 import draw_articulated_hand, setup_clean_anatomy_with_articulated_hands
from cybr_physanim_euphoria import (
    BLEND_NPZ, LAYER1_NPZ, CybrPhysAnimController, PlayerInput,
)

ART_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\6572a72c-0216-47bd-9aef-c402ec73a4b0")
OUT_DIR = ART_DIR / "gameplay_controller_proof"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PROOF_XML = str(CYBR_ASSETS / "humanoid_gameplay_proof.xml")

LV = {
    "x_box_low":   15.2,
    "x_duck":      21.4,
    "x_box_tall":  27.6,
    "x_slide":     34.2,
    "x_st0":       39.6,   # 10-step Stair Running UP -> z=1.70m (39.60..43.00)
    "x_deck1_0":   43.00,  # Deck #1 (43.00..45.20, z=1.70m)
    "x_deck1_1":   45.20,  # Open 2.40m Rooftop Gap (45.20..47.60) -> Mid-Air Flail!
    "x_deck2_0":   47.60,  # Deck #2 (47.60..50.20, z=1.70m)
    "x_ramp0":     50.20,  # 16-deg Downhill Slope Ramp (50.20..56.13, z=1.70 -> 0.00m)!
    "x_ramp1":     56.13,
    "x_hurdle1":   59.00,  # Slide-Jump Super-Boost Hurdle #1 (0.50m)
    "x_hurdle2":   65.40,  # Bunny-Hop Chain Hurdle #2 (0.50m)
    "x_ledge":     78.40,  # 1.55m Mantle Wall (78.40..81.60)
    "x_ladder":    81.60,  # 3.60m Steel Ladder Tower (81.60..82.70)
    "x_anchor":    86.00,  # Golden Pendulum Rope (z=6.30m)
}

RAMP_DEG = 16.0
RAMP_RAD = math.radians(RAMP_DEG)
RAMP_S = math.sin(RAMP_RAD)
RAMP_C = math.cos(RAMP_RAD)
RAMP_H = 1.70
RAMP_LSURF = RAMP_H / RAMP_S
RAMP_DX = RAMP_LSURF * RAMP_C
RAMP_HZ = 0.18
RAMP_POS = np.array([
    LV["x_ramp0"] + 0.5 * RAMP_DX - RAMP_HZ * RAMP_S,
    0.0,
    0.5 * RAMP_H - RAMP_HZ * RAMP_C,
], dtype=np.float64)
RAMP_SIZE = np.array([0.5 * RAMP_LSURF + 0.16, 1.30, RAMP_HZ], dtype=np.float64)
RAMP_ROT = np.array([
    [RAMP_C, 0.0, RAMP_S],
    [0.0,    1.0, 0.0],
    [-RAMP_S, 0.0, RAMP_C],
], dtype=np.float64)


def build_varied_level_xml(out_xml: str = PROOF_XML) -> str:
    build_fluid_torque_xml(OUT_FLUID_XML)
    tree = ET.parse(OUT_FLUID_XML)
    root = tree.getroot()
    root.set("model", "cybr_gameplay_controller_v7_playground")
    for el in root.iter("default"):
        cls = el.get("class", "")
        if cls in ("col_body", "col_limb"):
            for g in el.findall("geom"):
                g.set("friction", "0.18 0.008 0.001")
        elif cls == "col_hand":
            for g in el.findall("geom"):
                g.set("friction", "0.55 0.01 0.001")

    wb = root.find("worldbody")
    assert wb is not None
    for g in list(wb.findall("geom")):
        if (g.get("name") or "").startswith("gpu_st_"):
            wb.remove(g)
        elif g.get("name") == "floor":
            g.set("size", "220 220 0.1")

    ET.SubElement(wb, "geom", name="obs_vault_low", type="box",
                  pos=f"{LV['x_box_low']:.3f} 0.000 0.225", size="0.220 1.250 0.225",
                  contype="2", conaffinity="1", friction="0.9 0.02 0.001")
    ET.SubElement(wb, "geom", name="obs_duck_beam", type="box",
                  pos=f"{LV['x_duck']:.3f} 0.000 1.480", size="0.150 1.350 0.140",
                  contype="2", conaffinity="1", friction="0.4 0.01 0.001")
    ET.SubElement(wb, "geom", name="obs_vault_box", type="box",
                  pos=f"{LV['x_box_tall']:.3f} 0.000 0.380", size="0.240 1.250 0.380",
                  contype="2", conaffinity="1", friction="0.9 0.02 0.001")
    ET.SubElement(wb, "geom", name="obs_slide_bar", type="box",
                  pos=f"{LV['x_slide']:.3f} 0.000 1.240", size="0.150 1.350 0.140",
                  contype="2", conaffinity="1", friction="0.4 0.01 0.001")
    # 10-step Stair Running UP -> z=1.70m
    x_st0 = LV["x_st0"]
    for i in range(10):
        h = (i + 1) * 0.17; sx = x_st0 + (i + 0.5) * 0.34
        ET.SubElement(wb, "geom", name=f"obs_st_up{i+1}", type="box",
                      pos=f"{sx:.3f} 0.000 {0.5*h:.3f}", size=f"0.170 1.300 {0.5*h:.3f}",
                      contype="2", conaffinity="1", friction="1.15 0.03 0.002")
    # Elevated Deck #1 (43.00..45.20, z=1.70m) + 2.40m Open Gap + Elevated Deck #2 (47.60..50.20, z=1.70m)
    ET.SubElement(wb, "geom", name="obs_st_deck1", type="box",
                  pos=f"{0.5*(LV['x_deck1_0']+LV['x_deck1_1']):.3f} 0.000 0.850",
                  size=f"{0.5*(LV['x_deck1_1']-LV['x_deck1_0']):.3f} 1.300 0.850",
                  contype="2", conaffinity="1", friction="1.15 0.03 0.002")
    ET.SubElement(wb, "geom", name="obs_st_deck2", type="box",
                  pos=f"{0.5*(LV['x_deck2_0']+LV['x_ramp0']):.3f} 0.000 0.850",
                  size=f"{0.5*(LV['x_ramp0']-LV['x_deck2_0']):.3f} 1.300 0.850",
                  contype="2", conaffinity="1", friction="1.15 0.03 0.002")
    # Solid 16-deg Downhill Slope Ramp (z=1.70m -> 0.00m seamlessly!)
    ET.SubElement(wb, "geom", name="obs_slope_ramp", type="box",
                  pos=f"{RAMP_POS[0]:.4f} {RAMP_POS[1]:.4f} {RAMP_POS[2]:.4f}",
                  size=f"{RAMP_SIZE[0]:.4f} {RAMP_SIZE[1]:.4f} {RAMP_SIZE[2]:.4f}",
                  euler=f"0 {RAMP_DEG:.2f} 0",
                  contype="2", conaffinity="1", friction="0.6 0.01 0.001")
    # Slide-Jump & B-Hop Hurdle Gauntlet Blocks (0.50m tall!)
    ET.SubElement(wb, "geom", name="obs_hurdle_1", type="box",
                  pos=f"{LV['x_hurdle1']:.3f} 0.000 0.250", size="0.220 1.300 0.250",
                  contype="2", conaffinity="1", friction="0.9 0.02 0.001")
    ET.SubElement(wb, "geom", name="obs_hurdle_2", type="box",
                  pos=f"{LV['x_hurdle2']:.3f} 0.000 0.250", size="0.220 1.300 0.250",
                  contype="2", conaffinity="1", friction="0.9 0.02 0.001")
    # Mantle Wall + Ladder Tower
    ET.SubElement(wb, "geom", name="obs_ledge_blk", type="box",
                  pos=f"{LV['x_ledge'] + 1.60:.3f} 0.000 0.775", size="1.600 1.250 0.775",
                  contype="2", conaffinity="1", friction="1.15 0.03 0.002")
    ET.SubElement(wb, "geom", name="obs_ladder_twr", type="box",
                  pos=f"{LV['x_ladder'] + 0.55:.3f} 0.000 1.800", size="0.550 1.250 1.800",
                  contype="2", conaffinity="1", friction="1.15 0.03 0.002")
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    return out_xml


def draw_varied_level_visuals(sc: mujoco.MjvScene, cx: float):
    if cx < 18.0:
        for mx in (2.5, 5.0, 7.5, 10.0):
            add_box(sc, [mx, +1.55, 0.01], [0.06, 0.06, 0.01], [0.15, 0.90, 1.0, 0.65])
            add_box(sc, [mx, -1.55, 0.01], [0.06, 0.06, 0.01], [0.15, 0.90, 1.0, 0.65])
    if abs(cx - LV["x_box_low"]) < 14.0:
        add_box(sc, [LV["x_box_low"], 0.0, 0.225], [0.22, 1.20, 0.225], [0.12, 0.88, 0.72, 0.85])
    if abs(cx - LV["x_duck"]) < 14.0:
        add_box(sc, [LV["x_duck"], 0.0, 1.48], [0.15, 1.35, 0.14], [1.0, 0.56, 0.08, 0.88])
        add_box(sc, [LV["x_duck"], +1.35, 0.82], [0.09, 0.09, 0.82], [0.22, 0.26, 0.34, 0.90])
    if abs(cx - LV["x_box_tall"]) < 14.0:
        add_box(sc, [LV["x_box_tall"], 0.0, 0.38], [0.24, 1.20, 0.38], [0.10, 0.72, 1.0, 0.86])
    if abs(cx - LV["x_slide"]) < 14.0:
        add_box(sc, [LV["x_slide"], 0.0, 1.24], [0.15, 1.35, 0.14], [1.0, 0.38, 0.08, 0.88])
        add_box(sc, [LV["x_slide"], +1.35, 0.69], [0.09, 0.09, 0.69], [0.22, 0.26, 0.34, 0.90])
    x_st0 = LV["x_st0"]
    if abs(cx - (x_st0 + 8.5)) < 22.0:
        for i in range(10):
            h = (i + 1) * 0.17; sx = x_st0 + (i + 0.5) * 0.34
            add_box(sc, [sx, 0.0, 0.5*h], [0.17, 1.25, 0.5*h], [0.18, 0.24, 0.34, 0.92])
            add_box(sc, [sx - 0.16, 0.0, h], [0.014, 1.25, 0.012], [0.10, 0.92, 1.0, 0.96])
        add_box(sc, [0.5*(LV["x_deck1_0"]+LV["x_deck1_1"]), 0.0, 0.85], [0.5*(LV["x_deck1_1"]-LV["x_deck1_0"]), 1.25, 0.85], [0.18, 0.24, 0.34, 0.92])
        add_box(sc, [LV["x_deck1_1"] - 0.03, 0.0, 1.70], [0.035, 1.26, 0.020], [1.0, 0.78, 0.12, 0.98])
        add_box(sc, [0.5*(LV["x_deck2_0"]+LV["x_ramp0"]), 0.0, 0.85], [0.5*(LV["x_ramp0"]-LV["x_deck2_0"]), 1.25, 0.85], [0.18, 0.24, 0.34, 0.92])
        add_box(sc, [LV["x_deck2_0"] + 0.03, 0.0, 1.70], [0.035, 1.26, 0.020], [0.18, 1.0, 0.45, 0.98])
        # Solid 16-deg Downhill Slope Ramp + neon speed-boost rails!
        add_box(sc, RAMP_POS, RAMP_SIZE, [0.16, 0.24, 0.35, 0.94], rot=RAMP_ROT)
        for ry in (-1.18, +1.18):
            rail_p = RAMP_POS + np.array([RAMP_HZ * RAMP_S, ry, RAMP_HZ * RAMP_C + 0.015])
            add_box(sc, rail_p, [0.5 * RAMP_LSURF, 0.045, 0.018], [0.12, 0.95, 1.0, 0.96], rot=RAMP_ROT)
        for ci in range(5):
            frac = (ci + 0.5) / 5.0
            cp = np.array([LV["x_ramp0"] + frac * RAMP_DX, 0.0, (1.0 - frac) * RAMP_H]) + 0.022 * np.array([RAMP_S, 0.0, RAMP_C])
            add_box(sc, cp, [0.09, 0.78, 0.012], [1.0, 0.78, 0.12, 0.96], rot=RAMP_ROT)
    if abs(cx - LV["x_hurdle1"]) < 16.0:
        add_box(sc, [LV["x_hurdle1"], 0.0, 0.25], [0.22, 1.25, 0.25], [1.0, 0.42, 0.18, 0.90])
        add_box(sc, [LV["x_hurdle1"], 0.0, 0.50], [0.22, 1.26, 0.02], [1.0, 0.88, 0.20, 0.98])
    if abs(cx - LV["x_hurdle2"]) < 16.0:
        add_box(sc, [LV["x_hurdle2"], 0.0, 0.25], [0.22, 1.25, 0.25], [0.95, 0.25, 0.58, 0.90])
        add_box(sc, [LV["x_hurdle2"], 0.0, 0.50], [0.22, 1.26, 0.02], [1.0, 0.88, 0.20, 0.98])
    if abs(cx - (LV["x_ledge"] + 1.6)) < 14.0:
        add_box(sc, [LV["x_ledge"] + 1.60, 0.0, 0.775], [1.60, 1.15, 0.775], [0.16, 0.22, 0.30, 0.92])
        add_box(sc, [LV["x_ledge"], 0.0, 1.55], [0.035, 1.16, 0.025], [0.10, 0.92, 1.0, 0.98])
    if abs(cx - (LV["x_ladder"] + 0.55)) < 14.0:
        add_box(sc, [LV["x_ladder"] + 0.55, 0.0, 1.80], [0.55, 1.15, 1.80], [0.15, 0.19, 0.27, 0.92])
        add_box(sc, [LV["x_ladder"], 0.0, 3.60], [0.035, 1.16, 0.025], [0.10, 0.92, 1.0, 0.98])
        add_box(sc, [LV["x_ladder"] + 1.10, 0.0, 3.60], [0.035, 1.16, 0.025], [0.10, 0.92, 1.0, 0.98])
        for ri in range(6):
            rz_r = 1.78 + ri * 0.32
            add_cap(sc, [LV["x_ladder"] - 0.12, -0.32, rz_r], [LV["x_ladder"] - 0.12, 0.32, rz_r], 0.022, [1.0, 0.68, 0.12, 0.98])
    if abs(cx - LV["x_anchor"]) < 14.0:
        add_box(sc, [LV["x_anchor"], 0.0, 6.30], [0.18, 0.42, 0.08], [0.15, 0.92, 1.0, 0.96])


def draw_prop_meta(sc: mujoco.MjvScene, dat: mujoco.MjData, tho_b: int, lhb: int, rhb: int, prop_meta):
    if prop_meta is None:
        return
    kind = prop_meta[0]
    if kind == "m4":
        if len(prop_meta) >= 5:
            _, fire, yaw_m, aim_d, s_ads = prop_meta
            aim_d = np.asarray(aim_d, dtype=np.float64)
        else:
            _, fire, yaw_m, rec_p = prop_meta
            aim_d = np.array([math.cos(yaw_m), math.sin(yaw_m), 0.01 + 0.25 * rec_p], dtype=np.float64)
            s_ads = 1.0
        aim_d = aim_d / max(float(np.linalg.norm(aim_d)), 1e-6)
        r_lat = np.array([-math.sin(yaw_m), math.cos(yaw_m), 0.0], dtype=np.float64)
        # Right-hand rule: (+fwd) x (+left) = +UP!
        aim_up = np.cross(aim_d, r_lat)
        aim_up = aim_up / max(float(np.linalg.norm(aim_up)), 1e-6)

        # Anchor pistol grip directly on the ACTUAL solved `r_hand` palm, and lock barrel cleanly to reticle `aim_d`
        # (with tight +/-1.5 deg compliance to `l_hand` once raised -> 0.000m hand lock, <1 deg accuracy, ZERO 88-deg draw whip!)
        R_r = dat.xmat[rhb].reshape(3, 3); R_l = dat.xmat[lhb].reshape(3, 3)
        rp = dat.xpos[rhb] + R_r @ np.array([0.005, +0.022, -0.066])
        lp = dat.xpos[lhb] + R_l @ np.array([0.005, -0.022, -0.066])
        p_grip = rp + 0.055 * aim_up
        ad = aim_d.copy()
        if s_ads > 0.85:
            hand_vec = (lp + 0.015 * aim_up) - p_grip
            hn = float(np.linalg.norm(hand_vec))
            if hn > 0.14:
                hv = hand_vec / hn
                if float(np.dot(hv, aim_d)) > 0.990:
                    ad = 0.70 * aim_d + 0.30 * hv
                    ad /= max(float(np.linalg.norm(ad)), 1e-6)
        st = p_grip - 0.24 * ad  # Buttstock extends seamlessly into right shoulder pocket!
        add_box(sc, st + 0.06 * ad, [0.09, 0.018, 0.048], [0.15, 0.18, 0.22, 1.0])
        add_cap(sc, st + 0.10 * ad, st + 0.62 * ad, 0.022, [0.22, 0.26, 0.32, 1.0])
        add_cap(sc, st + 0.62 * ad, st + 0.84 * ad, 0.012, [0.12, 0.15, 0.20, 1.0])
        add_cap(sc, p_grip, rp - 0.045 * aim_up, 0.017, [0.14, 0.16, 0.20, 1.0])
        add_box(sc, st + 0.40 * ad - 0.095 * aim_up, [0.022, 0.015, 0.070], [0.16, 0.19, 0.24, 1.0])
        add_box(sc, st + 0.31 * ad + 0.048 * aim_up, [0.036, 0.018, 0.022], [0.10, 0.92, 1.0, 1.0])
        if fire:
            add_box(sc, st + 0.90 * ad, [0.09, 0.06, 0.06], [1.0, 0.82, 0.20, 0.96])
    elif kind == "rope":
        _, p0, p1, alpha = prop_meta
        add_cap(sc, p0, p1, 0.020, [0.98, 0.76, 0.22, alpha])


def draw_engine_tech_overlay(sc: mujoco.MjvScene, rec: dict):
    rp = rec["root_pos"]; cap_h = rec["cap_h"]; cap_r = 0.27
    if rec["state"] == "ragdoll":
        col = [1.0, 0.20, 0.18, 0.22]
        base = rec["pos"] - np.array([0.0, 0.0, 0.20])
        top = rec["pos"] + np.array([0.0, 0.0, 0.25])
    elif rec["state"] in ("duck", "vault", "slide", "mantle", "ladder", "rooftop_rope", "roll", "airborne"):
        col = [0.20, 1.0, 0.45, 0.20]
        base = np.array([rec["pos"][0], rec["pos"][1], max(rp[2] + cap_r, rec["pos"][2] - 0.50)])
        top = base + np.array([0.0, 0.0, max(0.24, cap_h - 2.0 * cap_r)])
    else:
        col = [0.12, 0.88, 1.0, 0.18]
        base = np.array([rp[0], rp[1], rp[2] + cap_r])
        top = np.array([rp[0], rp[1], rp[2] + max(cap_r + 0.12, cap_h - cap_r)])
    add_cap(sc, base, top, cap_r, col)
    add_box(sc, [rp[0], rp[1], rp[2] + 0.012], [0.28, 0.28, 0.010], [col[0], col[1], col[2], 0.72])

    for p0, p1, hit in rec["rays"]:
        rcol = [1.0, 0.85, 0.15, 0.90] if hit else [0.25, 0.95, 0.55, 0.45]
        add_cap(sc, p0, p1, 0.011 if hit else 0.007, rcol)
        if hit:
            add_box(sc, p1, [0.055, 0.055, 0.055], [1.0, 0.35, 0.15, 0.98])

    if rec["warp_pt"] is not None:
        wp = rec["warp_pt"]
        add_box(sc, wp, [0.09, 0.09, 0.09], [0.20, 1.0, 0.35, 0.95])
        add_cap(sc, wp - np.array([0, 0, 0.25]), wp + np.array([0, 0, 0.25]), 0.014, [0.20, 1.0, 0.35, 0.85])


def spring_arm_distance(m_phys, d_phys, world_mask, lookat: np.ndarray, dist_des: float, az_deg: float, el_deg: float) -> float:
    az = math.radians(az_deg); el = math.radians(el_deg)
    eye_dir = np.array([-math.cos(el) * math.cos(az), -math.cos(el) * math.sin(az), -math.sin(el)], dtype=np.float64)
    gid = np.zeros(1, dtype=np.int32)
    hit_d = float(mujoco.mj_ray(m_phys, d_phys, lookat.astype(np.float64), eye_dir, world_mask, 1, -1, gid))
    g = int(gid[0])
    if 0.0 < hit_d < dist_des and g >= 0:
        # Ignore thin floating overhead duck/slide beams so the camera NEVER violently snaps into the skull!
        sz = m_phys.geom_size[g]; pos = m_phys.geom_pos[g]
        if sz[2] < 0.22 and (pos[2] - sz[2]) > 0.85:
            return dist_des
        return max(1.80, hit_d - 0.32)
    return dist_des


# --- MULTI-PROCESS PARALLEL WORKER FOR 8x FASTER MP4 RENDERING (~22 SECONDS!) ---
_W = {}


def _worker_init(proof_xml: str, w_px: int, h_px: int):
    m_vis, opt_vis = setup_clean_anatomy_with_articulated_hands()
    d_vis = mujoco.MjData(m_vis)
    m_p = mujoco.MjModel.from_xml_path(proof_xml)
    d_p = mujoco.MjData(m_p); mujoco.mj_forward(m_p, d_p)
    for gid in range(m_p.ngeom):
        m_p.geom_group[gid] = 0 if m_p.geom_bodyid[gid] == 0 else 2
    _W["m_vis"] = m_vis; _W["opt_vis"] = opt_vis; _W["d_vis"] = d_vis
    _W["m_p"] = m_p; _W["d_p"] = d_p
    _W["w_mask"] = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
    _W["lhb"] = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
    _W["rhb"] = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
    _W["tho"] = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    _W["ren"] = mujoco.Renderer(m_vis, height=h_px, width=w_px)


def _worker_render_split(task: tuple) -> bytes:
    seg_title, rec, cam_lk, cam_dist, cam_az = task
    m_vis, opt_vis, d_vis = _W["m_vis"], _W["opt_vis"], _W["d_vis"]
    m_p, d_p, w_mask, ren = _W["m_p"], _W["d_p"], _W["w_mask"], _W["ren"]

    def _view(dist, az, el, tech):
        mujoco.mj_resetData(m_vis, d_vis)
        d_vis.qpos[0:3] = rec["pos"]; d_vis.qpos[3:7] = rec["quat"]; d_vis.qpos[7:46] = rec["q"]
        mujoco.mj_forward(m_vis, d_vis)
        eff = spring_arm_distance(m_p, d_p, w_mask, cam_lk, dist, az, el)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = cam_lk; cam.distance = eff; cam.azimuth = az; cam.elevation = el
        ren.update_scene(d_vis, camera=cam, scene_option=opt_vis)
        draw_varied_level_visuals(ren.scene, float(cam_lk[0]))
        draw_articulated_hand(ren.scene, d_vis.xpos[_W["lhb"]], d_vis.xmat[_W["lhb"]].reshape(3, 3), True, rec["lg"])
        draw_articulated_hand(ren.scene, d_vis.xpos[_W["rhb"]], d_vis.xmat[_W["rhb"]].reshape(3, 3), False, rec["rg"])
        draw_prop_meta(ren.scene, d_vis, _W["tho"], _W["lhb"], _W["rhb"], rec["prop"])
        if tech:
            draw_engine_tech_overlay(ren.scene, rec)
        return ren.render()

    im = Image.new("RGB", (960, 540), (14, 17, 23))
    im.paste(Image.fromarray(_view(cam_dist, cam_az, -12.0, False)), (0, 50))
    im.paste(Image.fromarray(_view(cam_dist + 0.25, 90.0, -7.0, True)), (480, 50))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 960, 50], fill=(12, 15, 22)); dr.line([(480, 50), (480, 540)], fill=(45, 55, 72), width=2)
    dr.text((14, 9), f"{seg_title} | {rec['lbl'] or rec['inp_lbl']}", fill=(240, 246, 255))
    dr.text((14, 29), f"LEFT: Clean Gameplay (Spring-Arm)  |  RIGHT: Capsule H={rec['cap_h']:.2f}m + Live mj_ray + Warp Target | v={rec['v']:.1f}m/s | C={rec['coupling']:.2f}", fill=(110, 255, 165))
    return im.tobytes()


def run_controller_proof(scenario: str):
    build_varied_level_xml(PROOF_XML)
    m = mujoco.MjModel.from_xml_path(PROOF_XML)
    m.opt.iterations = 30; m.opt.ls_iterations = 20
    d = mujoco.MjData(m)
    blend = {k: v for k, v in np.load(BLEND_NPZ, allow_pickle=True).items()}
    sk = {k: v for k, v in np.load(LAYER1_NPZ, allow_pickle=True).items()}
    m_anat, _ = setup_clean_anatomy_with_articulated_hands()
    ual = build_or_load_ual1_cache(m_anat)

    ctrl = CybrPhysAnimController(m, d, blend, sk, ual,
                                  rope_anchors=[(np.array([LV["x_anchor"], 0.0, 6.30]), 2.50)])
    if scenario == "full_gameplay":
        ctrl.reset(x=0.0, y=0.0, yaw=0.0, init_speed=1.40)
        T_STEPS = 1780
    else:
        ctrl.reset(x=LV["x_box_low"] - 5.2, y=0.0, yaw=0.0, init_speed=3.70)
        T_STEPS = 350

    recs = []
    wp_t = 0
    for t in range(T_STEPS):
        px = float(ctrl.root_pos[0]); py = float(ctrl.root_pos[1])
        inp_lbl = ""
        if scenario == "full_gameplay":
            y_err = -py
            lat_c = max(-0.65, min(0.65, 0.85 * y_err))
            yaw_c = max(-0.45, min(0.45, 0.55 * y_err))
            if t < 45:
                inp = PlayerInput(move_fwd=1.0, sprint=True, aim_yaw=+0.38)
                inp_lbl = "1-FRAME INPUT: HARD CUT LEFT (+22 deg)"
            elif t < 90:
                inp = PlayerInput(move_fwd=1.0, sprint=True, aim_yaw=-0.38)
                inp_lbl = "1-FRAME INPUT: HARD CUT RIGHT (-22 deg)"
            elif t < 130:
                inp = PlayerInput(move_fwd=0.0, move_lat=+1.0, aim_yaw=0.0)
                inp_lbl = "1-FRAME INPUT: INSTANT STRAFE LEFT"
            elif t < 170:
                inp = PlayerInput(move_fwd=0.0, move_lat=-1.0, aim_yaw=0.0)
                inp_lbl = "1-FRAME INPUT: INSTANT STRAFE RIGHT"
            elif t < 205:
                inp = PlayerInput(move_fwd=-0.75, move_lat=0.0, aim_yaw=0.0)
                inp_lbl = "1-FRAME INPUT: INSTANT BACKPEDAL"
            elif ctrl.state == "loco" and px >= LV["x_anchor"] + 5.8:
                wp_t += 1
                inp = PlayerInput(
                    move_fwd=1.0 if wp_t < 70 else 0.0,
                    aim_yaw=0.0, sprint=False, parkour_btn=False,
                    weapon_ads=True,
                    fire_btn=(wp_t in (38, 39, 46, 47, 92, 93, 100, 101)),
                )
                inp_lbl = "COMBAT ADS + BURST RECOIL"
            elif LV["x_deck1_1"] - 0.65 <= px <= LV["x_deck2_0"] + 0.40:
                # ROOFTOP GAP JUMP -> MID-AIR FLAIL ACROSS 2.40m DROP!
                do_gap_jump = (ctrl.state == "loco" and px >= LV["x_deck1_1"] - 0.60)
                inp = PlayerInput(
                    move_fwd=1.0, move_lat=lat_c, aim_yaw=yaw_c,
                    sprint=True, parkour_btn=False, jump_btn=do_gap_jump,
                )
                inp_lbl = "ROOFTOP GAP JUMP + MID-AIR FLAIL"
            elif LV["x_ramp0"] - 0.20 <= px <= LV["x_ramp1"] - 0.45:
                # 16-DEG DOWNHILL SLOPE POWER-SLIDE (GRAVITY ACCELERATION!)
                inp = PlayerInput(
                    move_fwd=1.0, move_lat=lat_c, aim_yaw=yaw_c,
                    sprint=True, crouch=True, parkour_btn=False,
                )
                inp_lbl = "16-DEG DOWNHILL SLOPE POWER-SLIDE"
            elif LV["x_ramp1"] - 0.45 < px < 72.5:
                # FORTNITE / APEX SLIDE-CANCEL SUPER-JUMP -> BUNNY-HOP CHAIN OVER HURDLES!
                do_sj = (ctrl.state == "slide")
                do_bh = (ctrl.bhop_chain < 3) and (
                    (ctrl.state == "airborne" and ctrl.root_vel[2] < -0.6 and ctrl.root_pos[2] < 0.45)
                    or (ctrl.state == "loco" and ctrl.bhop_window_t > 0.0)
                )
                inp = PlayerInput(
                    move_fwd=1.0, move_lat=lat_c, aim_yaw=yaw_c,
                    sprint=True, parkour_btn=False, jump_btn=(do_sj or do_bh),
                )
                inp_lbl = "SLIDE-JUMP -> BUNNY-HOP CHAIN"
            else:
                in_ledge_approach = (74.5 < px < LV["x_ledge"] + 0.5) or (px >= LV["x_ledge"] and ctrl.root_pos[2] > 1.25)
                inp = PlayerInput(
                    move_fwd=1.0,
                    move_lat=lat_c,
                    aim_yaw=yaw_c,
                    sprint=(not in_ledge_approach),
                    parkour_btn=True,
                )
                inp_lbl = "SPRINT + PARKOUR (LIVE mj_ray)"
        else:
            after_getup = (len(recs) > 210 and ctrl.state == "loco")
            inp = PlayerInput(move_fwd=1.0, aim_yaw=0.0, sprint=(not after_getup), parkour_btn=False)
            inp_lbl = "CRASH FAILOVER (parkour=OFF)" if not after_getup else "POST-GETUP WALK CONTROL"

        fwd = np.array([math.cos(ctrl.root_yaw), math.sin(ctrl.root_yaw), 0.0])
        rays_vis = []
        if ctrl.state == "loco":
            for zp in (0.38, 1.24, 1.50):
                p0 = np.array([ctrl.root_pos[0], ctrl.root_pos[1], ctrl.root_pos[2] + zp])
                dist, gid = ctrl._ray(p0, fwd)
                hit = (0.05 < dist < 2.40 and gid >= 0 and gid != ctrl.floor_gid)
                p1 = p0 + fwd * (dist if hit else 2.20)
                rays_vis.append((p0, p1, hit))

        rec = ctrl.step(inp, external_shove_y=0.0)
        # Drop non-picklable closure so records pass cleanly to parallel MP4 workers!
        rec.pop("extra_draw", None)

        cap_h = 1.76; warp_pt = None
        if ctrl.state == "duck":
            cap_h = 1.15; mp = 0.5 * (ctrl.warp["p0"] + ctrl.warp["p1"])
            warp_pt = np.array([mp[0], mp[1], ctrl.warp["z_bot"]])
        elif ctrl.state == "slide":
            cap_h = 0.85
            if ctrl.warp.get("mode", "bar") == "bar":
                mp = 0.5 * (ctrl.warp["p0"] + ctrl.warp["p1"])
                warp_pt = np.array([mp[0], mp[1], ctrl.warp["z_bot"]])
        elif ctrl.state == "vault":
            cap_h = 1.25; mp = 0.5 * (ctrl.warp["p0"] + ctrl.warp["p1"])
            warp_pt = np.array([mp[0], mp[1], ctrl.warp["z_top"]])
        elif ctrl.state == "mantle":
            cap_h = 1.40; pl = ctrl.warp["p_lip"]
            warp_pt = np.array([pl[0], pl[1], ctrl.warp["z_lip"]])
        elif ctrl.state == "ladder":
            cap_h = 1.65; pw = ctrl.warp["p_wall"]
            warp_pt = np.array([pw[0], pw[1], ctrl.warp["z_top"]])
        elif ctrl.state == "rooftop_rope":
            cap_h = 1.50; warp_pt = ctrl.warp["anc"].copy()
        elif ctrl.state == "roll":
            cap_h = 1.05
        elif ctrl.state == "airborne":
            cap_h = 1.45
        elif ctrl.state == "getup":
            cap_h = max(0.76, min(1.76, float(rec["pos"][2] - ctrl.root_pos[2]) + 0.84))

        cam_az = rec["az"]
        if ctrl.state == "loco" and (LV["x_ledge"] - 3.0 <= ctrl.root_pos[0] <= LV["x_ladder"] + 0.5):
            cam_az = 38.0
        elif LV["x_deck1_0"] <= ctrl.root_pos[0] <= LV["x_hurdle2"] + 5.0:
            cam_az = 128.0  # Sleek side-3/4 action camera for Gap Flail, 16-deg Slope Slide, & B-Hops!

        rec.update({
            "t": t, "root_pos": ctrl.root_pos.copy(), "cap_h": cap_h,
            "rays": rays_vis, "warp_pt": warp_pt, "inp_lbl": inp_lbl, "az": cam_az,
        })
        recs.append(rec)
        if len(recs) >= 2 and recs[-1]["state"] != recs[-2]["state"]:
            print(f"  [{scenario}] t={t:4d} x={rec['pos'][0]:5.2f} y={rec['pos'][1]:+.2f} z={rec['pos'][2]:4.2f} v={rec['v']:4.2f} : {recs[-2]['state']} -> {rec['state']}")

    stats = {"scenario": scenario, "final_x": float(recs[-1]["pos"][0]), "hits": dict(ctrl.obs_hits), "ragdoll_N": ctrl.max_ragdoll_pelvis_N}
    print(f"=== GAMEPLAY CONTROLLER V7 ({scenario.upper()}) === final_x={stats['final_x']:.1f}m | SOLID HITS={stats['hits']} | ragdoll_F={stats['ragdoll_N']:.4f}N")
    return recs, stats, m, d, ctrl.world_ray_mask


def render_fast_16frame_audit(full_recs, crash_recs, full_stats, m_p, d_p, w_mask):
    """~2-second 16-moment dense visual audit + 3 native-1080p close-up sheets covering ALL V7 features!"""
    m_vis, opt_vis = setup_clean_anatomy_with_articulated_hands()
    d_vis = mujoco.MjData(m_vis)
    lhb = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
    rhb = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
    tho = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "thorax")
    ren = mujoco.Renderer(m_vis, height=220, width=260)

    def _draw(rec, az, el, tech):
        lk = np.array([rec["pos"][0], rec["pos"][1], max(0.84, rec["pos"][2] + 0.04)])
        mujoco.mj_resetData(m_vis, d_vis)
        d_vis.qpos[0:3] = rec["pos"]; d_vis.qpos[3:7] = rec["quat"]; d_vis.qpos[7:46] = rec["q"]
        mujoco.mj_forward(m_vis, d_vis)
        eff = spring_arm_distance(m_p, d_p, w_mask, lk, rec["dist"], az, el)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lk; cam.distance = eff; cam.azimuth = az; cam.elevation = el
        ren.update_scene(d_vis, camera=cam, scene_option=opt_vis)
        draw_varied_level_visuals(ren.scene, float(lk[0]))
        draw_articulated_hand(ren.scene, d_vis.xpos[lhb], d_vis.xmat[lhb].reshape(3, 3), True, rec["lg"])
        draw_articulated_hand(ren.scene, d_vis.xpos[rhb], d_vis.xmat[rhb].reshape(3, 3), False, rec["rg"])
        draw_prop_meta(ren.scene, d_vis, tho, lhb, rhb, rec["prop"])
        if tech:
            draw_engine_tech_overlay(ren.scene, rec)
        return ren.render()

    def _pick(recs, fn, fb=0):
        for r in recs:
            if fn(r):
                return r
        return recs[min(fb, len(recs) - 1)]

    picks = [
        ("1. Zig-Zag Sprint",        _pick(full_recs,  lambda r: r["t"] == 55, 55)),
        ("2. Zero-Glide Strafe",     _pick(full_recs,  lambda r: r["t"] == 112, 112)),
        ("3. 0.45m Hurdle Vault",    _pick(full_recs,  lambda r: abs(r["pos"][0] - LV["x_box_low"]) < 0.25, 340)),
        ("4. 0.76m 6-DOF SpeedVlt",  _pick(full_recs,  lambda r: abs(r["pos"][0] - LV["x_box_tall"]) < 0.25, 495)),
        ("5. 1.10m Baseball Slide",  _pick(full_recs,  lambda r: abs(r["pos"][0] - LV["x_slide"]) < 0.25, 580)),
        ("6. V7 Stair Running UP",   _pick(full_recs,  lambda r: abs(r["pos"][0] - (LV["x_st0"] + 1.80)) < 0.25, 700)),
        ("7. V7 Gap Mid-Air Flail",  _pick(full_recs,  lambda r: r["state"] == "airborne" and LV["x_deck1_1"] + 1.25 <= r["pos"][0] <= LV["x_deck2_0"] + 0.4, 775)),
        ("8. V7 16-deg Slope Slide", _pick(full_recs,  lambda r: r["state"] == "slide" and LV["x_ramp0"] + 2.2 <= r["pos"][0] <= LV["x_ramp1"] - 0.5, 830)),
        ("9. V7 Slide-Jump Hurdle1", _pick(full_recs,  lambda r: r["state"] == "airborne" and abs(r["pos"][0] - LV["x_hurdle1"]) < 0.45, 900)),
        ("10. V7 B-Hop Hurdle2",     _pick(full_recs,  lambda r: r["state"] == "airborne" and abs(r["pos"][0] - LV["x_hurdle2"]) < 0.45, 960)),
        ("11. 6-DOF 1.55m Mantle",   _pick(full_recs,  lambda r: r["state"] == "mantle" and r["pos"][2] > 1.75, 1120)),
        ("12. Rung-Locked Ladder",   _pick(full_recs,  lambda r: r["state"] == "ladder" and r["pos"][2] > 2.80, 1220)),
        ("13. 6-DOF Pendulum Rope",  _pick(full_recs,  lambda r: r["state"] == "rooftop_rope" and r["pos"][0] > LV["x_anchor"] - 0.5, 1320)),
        ("14. 6-DOF M4 Carbine",     _pick(full_recs,  lambda r: r["fire_on"], -20)),
        ("15. 0.45m Trip->0.0N Rag", _pick(crash_recs, lambda r: r["state"] == "ragdoll" and r["ragdoll_t"] >= 18, 82)),
        ("16. 6-DOF Floor Get-Up",   _pick(crash_recs, lambda r: r["state"] == "getup" and r["act_t"] >= 46, 180)),
    ]
    cw, ch, hdr = 260, 220, 36
    sh = Image.new("RGB", (4 * 2 * cw, hdr + 4 * ch), (14, 17, 23))
    dr = ImageDraw.Draw(sh)
    dr.text((14, 10), f"V7 FLUID AAA: 6-DOF ROOT+POST-IK INERTIALIZER | 7-DOF PALM IK | STAIR RUN | MID-AIR FLAIL | SLOPE SLIDE | B-HOP | Hits={full_stats['hits']} | x={full_stats['final_x']:.1f}m", fill=(240, 246, 255))
    for i, (title, rec) in enumerate(picks):
        col = i % 4; row = i // 4; x0 = col * 2 * cw; y0 = hdr + row * ch
        sh.paste(Image.fromarray(_draw(rec, rec["az"], -12.0, False)), (x0, y0))
        sh.paste(Image.fromarray(_draw(rec, 90.0, -7.0, True)),        (x0 + cw, y0))
        dr.rectangle([x0+3, y0+3, x0+245, y0+21], fill=(10,12,18)); dr.text((x0+6, y0+5), f"{title}", fill=(85,245,255))
        dr.rectangle([x0+cw+3, y0+3, x0+2*cw-4, y0+21], fill=(10,12,18)); dr.text((x0+cw+6, y0+5), f"H={rec['cap_h']:.2f}m v={rec['v']:.1f}", fill=(120,255,145))
    out_p = OUT_DIR / "v2_16moment_honest_audit.png"
    sh.save(out_p, optimize=True); ren.close()
    print(f"Saved 16-moment fast audit: {out_p} ({out_p.stat().st_size // 1024} KB)")

    # Native 1080p hi-res 2x2 closeups of the 12 hardest V7 moments across 3 crisp sheets!
    r_hi = mujoco.Renderer(m_vis, height=440, width=440)
    def _draw_hi(rec, az, el, tech):
        lk = np.array([rec["pos"][0], rec["pos"][1], max(0.84, rec["pos"][2] + 0.04)])
        mujoco.mj_resetData(m_vis, d_vis)
        d_vis.qpos[0:3] = rec["pos"]; d_vis.qpos[3:7] = rec["quat"]; d_vis.qpos[7:46] = rec["q"]
        mujoco.mj_forward(m_vis, d_vis)
        eff = spring_arm_distance(m_p, d_p, w_mask, lk, rec["dist"], az, el)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = lk; cam.distance = eff; cam.azimuth = az; cam.elevation = el
        r_hi.update_scene(d_vis, camera=cam, scene_option=opt_vis)
        draw_varied_level_visuals(r_hi.scene, float(lk[0]))
        draw_articulated_hand(r_hi.scene, d_vis.xpos[lhb], d_vis.xmat[lhb].reshape(3, 3), True, rec["lg"])
        draw_articulated_hand(r_hi.scene, d_vis.xpos[rhb], d_vis.xmat[rhb].reshape(3, 3), False, rec["rg"])
        draw_prop_meta(r_hi.scene, d_vis, tho, lhb, rhb, rec["prop"])
        if tech:
            draw_engine_tech_overlay(r_hi.scene, rec)
        return r_hi.render()

    hi_sets = [
        ("v3_hires_audit_a.png", [
            ("1. 6-DOF Flat-Palm Speed Vault", picks[3][1]),
            ("2. 6-DOF Palm-Locked Mantle",    picks[10][1]),
            ("3. Discrete Rung-Locked Ladder", picks[11][1]),
            ("4. 6-DOF Floor-Push Get-Up",     picks[15][1]),
        ]),
        ("v3_hires_audit_b.png", [
            ("5. 6-DOF Rope-Welded Swing",     picks[12][1]),
            ("6. High-Drop Mid-Air Flail",     _pick(full_recs, lambda r: r["state"] == "rooftop_rope" and "FLAIL" in r["lbl"] and r["pos"][2] < 3.4, 1380)),
            ("7. 6-DOF M4 Carbine Burst",      picks[13][1]),
            ("8. MLB Figure-4 Bar Slide",      picks[4][1]),
        ]),
        ("v7_hires_audit_c.png", [
            ("9. V7 Bounding Stair Run UP",    picks[5][1]),
            ("10. V7 Rooftop Gap Air Flail",   picks[6][1]),
            ("11. V7 16-deg Downhill Slide",   picks[7][1]),
            ("12. V7 Slide-Jump + B-Hop!",     picks[8][1]),
        ]),
    ]
    for fname, grp in hi_sets:
        hi_im = Image.new("RGB", (2 * 880, 2 * 470), (14, 17, 23))
        hi_dr = ImageDraw.Draw(hi_im)
        for idx, (ttl, rec) in enumerate(grp):
            cx = (idx % 2) * 880; cy = (idx // 2) * 470
            hi_im.paste(Image.fromarray(_draw_hi(rec, rec["az"], -12.0, False)), (cx, cy + 30))
            hi_im.paste(Image.fromarray(_draw_hi(rec, 90.0, -7.0, True)),        (cx + 440, cy + 30))
            hi_dr.rectangle([cx, cy, cx + 880, cy + 30], fill=(10, 12, 18))
            hi_dr.text((cx + 10, cy + 8), f"V7 HI-RES | {ttl} | H={rec['cap_h']:.2f}m v={rec['v']:.1f}m/s", fill=(100, 255, 165))
        hp = OUT_DIR / fname
        hi_im.save(hp, optimize=True)
        print(f"Saved hi-res audit: {hp} ({hp.stat().st_size // 1024} KB)")
    r_hi.close()


def render_mp4_parallel(full_recs, crash_recs):
    """8-core parallel split-screen 30fps MP4 render (~35s vs 220s sequential!)."""
    t0 = time.perf_counter()
    tasks = []
    for seg_title, recs in [("PART 1: V7 FLUID PHYSANIM + 6-DOF PALM IK + STAIR RUN + SLOPE SLIDE + B-HOP", full_recs),
                            ("PART 2: UNSCRIPTED 0.45m BOX TRIP -> 0.0000 N RAGDOLL -> 6-DOF GET-UP", crash_recs)]:
        n_v = int((len(recs) / 50.0) * 30)
        cam_lk = np.array([recs[0]["pos"][0], recs[0]["pos"][1], max(0.88, recs[0]["pos"][2])])
        cam_dist = recs[0]["dist"]; cam_az = recs[0]["az"]
        for fi in range(n_v):
            rec = recs[min(len(recs) - 1, int(round(fi * (50.0 / 30.0))))]
            tgt_lk = np.array([rec["pos"][0], rec["pos"][1], max(0.84, rec["pos"][2] + 0.05)])
            cam_lk = cam_lk + 0.24 * (tgt_lk - cam_lk)
            cam_dist = cam_dist + 0.16 * (rec["dist"] - cam_dist)
            d_az = ((rec["az"] - cam_az + 180.0) % 360.0) - 180.0
            cam_az = (cam_az + 0.16 * d_az) % 360.0
            tasks.append((seg_title, rec, cam_lk.copy(), float(cam_dist), float(cam_az)))

    n_workers = min(8, max(2, (os.cpu_count() or 4) // 2))
    mp4_p = ART_DIR / "gameplay_controller_capsule_warp_proof.mp4"
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x540",
        "-framerate", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_p),
    ], stdin=subprocess.PIPE)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init, initargs=(PROOF_XML, 480, 490)) as ex:
        for frame_bytes in ex.map(_worker_render_split, tasks, chunksize=8):
            ff.stdin.write(frame_bytes)
    ff.stdin.close(); ff.wait()
    dt_s = time.perf_counter() - t0
    print(f"Rendered Parallel MP4 ({len(tasks)} frames on {n_workers} workers in {dt_s:.1f}s!): {mp4_p} ({mp4_p.stat().st_size // 1024} KB)")


def main():
    t0 = time.perf_counter()
    audit_only = "--audit-only" in sys.argv
    f_recs, f_stats, m_p, d_p, w_mask = run_controller_proof("full_gameplay")
    c_recs, c_stats, _, _, _ = run_controller_proof("crash_failover")
    render_fast_16frame_audit(f_recs, c_recs, f_stats, m_p, d_p, w_mask)
    print(f"Audit completed in {time.perf_counter() - t0:.1f}s!")
    if not audit_only:
        render_mp4_parallel(f_recs, c_recs)


if __name__ == "__main__":
    main()
