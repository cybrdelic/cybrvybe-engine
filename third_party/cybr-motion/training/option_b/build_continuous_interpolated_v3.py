"""
Option B V3 - Fixed Wrist/Hand/5-Finger Articulation + Continuous Interpolated 30fps Simple-Renderer Showreel
1. Articulated 16-segment 5-finger anatomical hands (palm + 4 multi-jointed curled fingers + opposing thumb)
   driven by exact wrist pronation/flex/deviation + 8 grip presets (Relaxed, SprintLooseFist, FlatPalmPress,
   CylinderWrap, TriggerGrip, RifleCClamp, PistolSupportWrap, MagPinch) - ZERO flat karate-chop paddles!
2. ONE continuous, unbroken, smoothly C1-interpolated (joint cubic + quaternion SLERP + finger blend + smooth camera)
   30fps flow video (`option_b_continuous_interpolated_preview.mp4`) covering ALL 13+ AAA game mechanics with ZERO hard cuts!
"""
import math
import subprocess
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE.parent.parent.parent.parent / "renders" / "motion_option_b"
OUT_IMG_DIR = OUT_ROOT / "v3_hands_interp"
OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_ROOT / "option_b_continuous_interpolated_preview.mp4"

sys.path.insert(0, str(HERE))
from build_natural_option_b_v2 import (
    ANAT_XML,
    BLEND_NPZ,
    NaturalMoveset,
    add_box,
    add_cap,
    build_or_load_ual1_cache,
    ground_bodies,
    quat_from_zyx,
    sample_clip,
    smoothstep,
    solve_arms_ik,
)

# =============================================================================
# 1. ARTICULATED 5-FINGER HAND POSE PRESETS
#    Vector: [thumb_opp, idx_curl, mid_curl, ring_curl, pinky_curl, spread]
#    (Same exact semantic presets map 1:1 to Vitruvian 30 finger bones in retargeter.cpp!)
# =============================================================================
GRIPS = {
    "relaxed":        np.array([0.36, 0.36, 0.48, 0.60, 0.72, 0.08], dtype=np.float64),
    "sprint_fist":    np.array([0.82, 0.96, 1.12, 1.22, 1.28, 0.02], dtype=np.float64),
    "flat_palm":      np.array([0.16, 0.06, 0.06, 0.08, 0.10, 0.22], dtype=np.float64),
    "cylinder_wrap":  np.array([1.15, 1.46, 1.52, 1.54, 1.50, 0.02], dtype=np.float64),
    "trigger_grip":   np.array([1.02, 0.42, 1.48, 1.52, 1.50, 0.03], dtype=np.float64),
    "rifle_cclamp":   np.array([0.58, 1.28, 1.38, 1.42, 1.40, 0.05], dtype=np.float64),
    "pistol_support": np.array([0.28, 1.32, 1.40, 1.44, 1.42, 0.03], dtype=np.float64),
    "mag_pinch":      np.array([0.96, 0.88, 1.04, 1.26, 1.36, 0.06], dtype=np.float64),
}


def draw_articulated_hand(sc: mujoco.MjvScene, hand_pos: np.ndarray, hand_rot: np.ndarray,
                          is_left: bool, grip_vec: np.ndarray):
    """
    Renders a clean sculpted palm + 4 multi-segment articulated fingers (proximal + distal)
    + opposing 2-segment thumb directly in `l_hand`/`r_hand`'s local anatomical wrist frame:
      +X = radial/thumb edge, -Z = distal finger direction, palm_n = -Y (Left) / +Y (Right).
    """
    thumb_opp, c_idx, c_mid, c_rng, c_pnk, spread = [float(v) for v in grip_vec]
    palm_sgn = -1.0 if is_left else +1.0  # local Y direction pointing OUT of the palm!
    col_palm = [0.85, 0.79, 0.73, 1.0]
    col_fing = [0.89, 0.83, 0.77, 1.0]
    col_tip  = [0.92, 0.86, 0.80, 1.0]

    def to_w(p_loc):
        return hand_pos + hand_rot @ np.asarray(p_loc, dtype=np.float64)

    # 1. Sculpted anatomical carpal/metacarpal palm (4 tapered metacarpal capsules + rounded wrist/knuckle bridge -> ZERO boxy slab!)
    add_cap(sc, to_w([+0.022, 0.0, -0.010]), to_w([-0.022, 0.0, -0.012]), 0.0125, col_palm)  # carpal wrist bridge
    add_cap(sc, to_w([+0.027, 0.0, -0.074]), to_w([-0.026, 0.0, -0.072]), 0.0105, col_palm)  # MCP knuckle arch
    for mx0, mx1, mr in [(+0.020, +0.027, 0.0110), (+0.006, +0.009, 0.0115),
                         (-0.008, -0.009, 0.0110), (-0.020, -0.026, 0.0102)]:
        add_cap(sc, to_w([mx0, 0.0, -0.014]), to_w([mx1, 0.0, -0.074]), mr, col_palm)
    # Soft thenar (thumb base) muscle pad on palm side
    add_cap(sc, to_w([+0.018, palm_sgn * 0.006, -0.016]), to_w([+0.028, palm_sgn * 0.012, -0.044]), 0.012, col_palm)

    # 2. Four 2-segment articulated fingers (Index, Middle, Ring, Pinky) curling toward `palm_sgn * Y`!
    fingers = [
        (+0.027, 0.040, 0.034, c_idx, +1.5 * spread),  # Index (radial +X)
        (+0.009, 0.044, 0.038, c_mid, +0.4 * spread),  # Middle
        (-0.009, 0.041, 0.035, c_rng, -0.6 * spread),  # Ring
        (-0.026, 0.033, 0.028, c_pnk, -1.6 * spread),  # Pinky (ulnar -X)
    ]
    for fx, l1, l2, curl, spr in fingers:
        p0 = np.array([fx, 0.0, -0.079])
        a1 = curl * 0.78          # MCP flexion (0..~1.2 rad)
        a2 = curl * 1.48          # MCP + PIP total bend (wraps naturally around grips!)
        d1 = np.array([math.sin(spr), palm_sgn * math.sin(a1), -math.cos(a1) * math.cos(spr)])
        d1 /= max(np.linalg.norm(d1), 1e-6)
        p1 = p0 + l1 * d1
        d2 = np.array([math.sin(spr) * 0.6, palm_sgn * math.sin(a2), -math.cos(a2)])
        d2 /= max(np.linalg.norm(d2), 1e-6)
        p2 = p1 + l2 * d2
        add_cap(sc, to_w(p0), to_w(p1), 0.0080, col_fing)
        add_cap(sc, to_w(p1), to_w(p2), 0.0068, col_tip)

    # 3. Opposing 2-segment Thumb on radial (+X) side curving across palm!
    t0 = np.array([+0.033, palm_sgn * 0.008, -0.030])
    # At thumb_opp=0: extends +X/-Z beside index; at thumb_opp=1.2: opposes across palm toward middle/index!
    td1 = np.array([0.78 - 0.35 * thumb_opp, palm_sgn * (0.32 + 0.58 * thumb_opp), -0.58 - 0.15 * thumb_opp])
    td1 /= np.linalg.norm(td1)
    t1 = t0 + 0.034 * td1
    td2 = np.array([0.22 - 0.72 * thumb_opp, palm_sgn * (0.48 + 0.38 * thumb_opp), -0.78 + 0.18 * thumb_opp])
    td2 /= np.linalg.norm(td2)
    t2 = t1 + 0.030 * td2
    add_cap(sc, to_w(t0), to_w(t1), 0.0092, col_fing)
    add_cap(sc, to_w(t1), to_w(t2), 0.0078, col_tip)


def slerp_mj_quat(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    """SLERP for MuJoCo [w, x, y, z] quaternions."""
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-9)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-9)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1; dot = -dot
    if dot > 0.9995:
        q = (1.0 - a) * q0 + a * q1
        return q / max(float(np.linalg.norm(q)), 1e-9)
    th = math.acos(max(-1.0, min(1.0, dot)))
    s = math.sin(th)
    return (math.sin((1.0 - a) * th) * q0 + math.sin(a * th) * q1) / s


def setup_clean_anatomy_with_articulated_hands() -> tuple[mujoco.MjModel, mujoco.MjvOption]:
    m = mujoco.MjModel.from_xml_path(str(ANAT_XML))
    m.vis.global_.offwidth = 720
    m.vis.global_.offheight = 720
    m.vis.headlight.ambient[:] = [0.42, 0.44, 0.49]
    m.vis.headlight.diffuse[:] = [0.86, 0.85, 0.82]
    m.vis.headlight.specular[:] = [0.35, 0.38, 0.42]
    lhb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
    rhb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
            if m.geom_bodyid[gi] in (lhb, rhb):
                # Hide rigid splayed-paddle hand STL so our articulated 5-finger hands render cleanly!
                m.geom_rgba[gi] = [0.0, 0.0, 0.0, 0.0]
            else:
                m.geom_rgba[gi] = [0.83, 0.78, 0.73, 1.0]
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    opt.geomgroup[3] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
    opt.sitegroup[:] = 0
    return m, opt


class HandEnhancedMoveset(NaturalMoveset):
    """Wraps NaturalMoveset with exact wrist orientation (`pronation`, `wrist_flex`, `wrist_dev`) + 5-finger grip vectors!"""

    def eval_full(self, move_id: str, u: float, d: mujoco.MjData):
        if move_id == "idle":
            # Gentle breathing relaxed idle
            b = math.sin(u * 2.0 * math.pi)
            q = np.zeros(39)
            q[0] = 0.03 + 0.012 * b; q[3] = 0.03 - 0.010 * b
            q[11] = -0.06; q[18] = -0.06; q[12] = 0.07; q[19] = 0.07
            q[14] = -0.26; q[21] = -0.26
            q[15] = 0.15;  q[22] = 0.15;  q[16] = 0.08; q[23] = 0.08
            q[25] = -0.06; q[32] = 0.04; q[26] = 0.05; q[33] = 0.05
            q[28] = 0.10;  q[35] = 0.08
            self._apply(d, [0, 0, 0.94], 0.0, 0.02, 0.0, q)
            ground_bodies(self.m, d, [self.lfb, self.rfb])
            return [0.0, 0.0, 0.92], 2.55, 148.0, None, GRIPS["relaxed"].copy(), GRIPS["relaxed"].copy()

        lk, dist, r2_az, prop_fn = self.eval_pose(move_id, u, d)
        l_grip = GRIPS["relaxed"].copy()
        r_grip = GRIPS["relaxed"].copy()

        # Apply exact anatomically calibrated wrist angles (pronation [15/22], flex [16/23], dev [17/24]) + 5-finger grips!
        q = d.qpos[7:46].copy()
        if move_id == "walk":
            q[15] = 0.18; q[22] = 0.18; q[16] = 0.10; q[23] = 0.10; q[17] = 0.05; q[24] = 0.05
            l_grip = GRIPS["relaxed"].copy(); r_grip = GRIPS["relaxed"].copy()
        elif move_id in ("sprint", "duck", "jump"):
            # Loose athletic runner hands (neutral handshake wrist, thumb gently up/inward!)
            q[15] = 0.12; q[22] = 0.12; q[16] = 0.08; q[23] = 0.08; q[17] = 0.06; q[24] = 0.06
            l_grip = GRIPS["sprint_fist"].copy(); r_grip = GRIPS["sprint_fist"].copy()
        elif move_id == "stairs":
            q[15] = 0.16; q[22] = 0.16; q[16] = 0.10; q[23] = 0.10; q[17] = 0.05; q[24] = 0.05
            l_grip = GRIPS["relaxed"].copy(); r_grip = GRIPS["relaxed"].copy()
        elif move_id == "slide":
            w = smoothstep(0.08, 0.24, u) * (1.0 - smoothstep(0.66, 0.88, u))
            # Left hand tucked soft fist; Right trailing tripod hand PRONATED + EXTENDED FLAT ON FLOOR!
            q[15] = 0.20; q[16] = 0.12; q[17] = 0.06
            q[22] = (1 - w) * 0.15 + w * (+1.18)   # palm DOWN toward floor!
            q[23] = (1 - w) * 0.08 + w * (-1.12)   # dorsal wrist extension so palm lies flat on floor!
            q[24] = 0.04
            l_grip = GRIPS["sprint_fist"].copy()
            r_grip = (1 - w) * GRIPS["sprint_fist"] + w * GRIPS["flat_palm"]
        elif move_id == "mantle":
            w_grab = smoothstep(0.08, 0.20, u) * (1.0 - smoothstep(0.38, 0.50, u))
            w_press = smoothstep(0.38, 0.50, u) * (1.0 - smoothstep(0.70, 0.82, u))
            # Re-solve palms slightly higher on top of the 1.85m deck so flat palms sit 100% ABOVE surface (zero clip!)
            if 0.14 <= u <= 0.68:
                lip_x = 0.24 + 0.18 * smoothstep(0.40, 0.66, u)
                palm_z = 1.925 if w_press > 0.35 else 1.895
                solve_arms_ik(self.m, d,
                              np.array([lip_x, +0.20, palm_z]), np.array([lip_x, -0.20, palm_z]),
                              np.array([lip_x - 0.26, +0.34, palm_z - 0.05]), np.array([lip_x - 0.26, -0.34, palm_z - 0.05]), n_iter=16)
                q = d.qpos[7:46].copy()
            # Grab cyan lip -> wrapped fingers over edge; Top-Out Press -> FLAT PALMS ON DECK!
            q[15] = q[22] = 1.18 * (w_grab + w_press) + 0.18 * (1 - w_grab - w_press)
            q[16] = q[23] = 0.35 * w_grab - 1.18 * w_press + 0.08 * (1 - w_grab - w_press)
            q[17] = q[24] = 0.0
            g_both = (w_grab * GRIPS["cylinder_wrap"] + w_press * GRIPS["flat_palm"]
                      + max(0.0, 1.0 - w_grab - w_press) * GRIPS["relaxed"])
            l_grip = g_both.copy(); r_grip = g_both.copy()
        elif move_id == "climb":
            # Overhand pronated cylinder wrap gripping the horizontal amber ladder rungs!
            q[15] = q[22] = +1.15
            q[16] = q[23] = -0.18
            q[17] = q[24] = 0.0
            l_grip = GRIPS["cylinder_wrap"].copy(); r_grip = GRIPS["cylinder_wrap"].copy()
        elif move_id == "rope":
            on_r = (u < 0.78)
            if on_r:
                # Neutral inward-palms wrapped tightly hand-over-hand around the vertical taut golden rope!
                q[15] = q[22] = +0.18
                q[16] = q[23] = +0.15
                q[17] = q[24] = +0.22
                l_grip = GRIPS["cylinder_wrap"].copy(); r_grip = GRIPS["cylinder_wrap"].copy()
                # Re-anchor rope visual directly INSIDE the closed finger curl center (not grazing wrist!)
                old_fn = prop_fn
                def draw_rope_in_curl(sc, dat, _old=old_fn):
                    anc = np.array([0.0, 0.0, 4.35])
                    add_box(sc, anc, [0.16, 0.38, 0.08], [0.15, 0.92, 1.0, 0.95])
                    # Center of curled fingers is ~0.065m distal (-Z) & 0.025m palmward from wrist origin!
                    rl = dat.xmat[self.lhb].reshape(3, 3); rr = dat.xmat[self.rhb].reshape(3, 3)
                    pl = dat.xpos[self.lhb] + rl @ np.array([0.008, -0.024, -0.068])
                    pr = dat.xpos[self.rhb] + rr @ np.array([0.008, +0.024, -0.068])
                    hm = 0.5 * (pl + pr)
                    dr2 = hm - anc; dr2 /= max(float(np.linalg.norm(dr2)), 1e-4)
                    add_cap(sc, anc, hm + 0.44 * dr2, 0.020, [0.98, 0.76, 0.22, 0.98])
                prop_fn = draw_rope_in_curl
            else:
                q[15] = q[22] = 0.25; q[16] = q[23] = 0.05
                l_grip = GRIPS["relaxed"].copy(); r_grip = GRIPS["sprint_fist"].copy()
        elif move_id == "carbine":
            w_rel = smoothstep(0.78, 0.86, u)
            # Right firing hand: ergonomic grip cant (+0.38 wrist_dev), index trigger finger on trigger guard!
            q[22] = +0.10; q[23] = +0.08; q[24] = +0.38
            r_grip = GRIPS["trigger_grip"].copy()
            # Left support hand: SUPINATED (-1.05) C-clamp cradling underside of M4 handguard -> mag_pinch on reload!
            q[15] = (1 - w_rel) * (-1.02) + w_rel * (+0.25)
            q[16] = (1 - w_rel) * (-0.18) + w_rel * (+0.12)
            q[17] = (1 - w_rel) * (+0.18) + w_rel * (+0.15)
            l_grip = (1 - w_rel) * GRIPS["rifle_cclamp"] + w_rel * GRIPS["mag_pinch"]
            # Anchor rifle receiver & pistol grip directly into BOTH palms' actual curl centers (zero offset!)
            w_ads = smoothstep(0.12, 0.24, u) * (1.0 - smoothstep(0.76, 0.84, u))
            rk = math.exp(-((u - 0.70) / 0.035) ** 2)
            def draw_m4_palm_locked(sc, dat, rel=w_rel, kick=rk, ads=w_ads):
                rr = dat.xmat[self.rhb].reshape(3, 3); rl = dat.xmat[self.lhb].reshape(3, 3)
                # Right palm grip center (where middle/ring fingers wrap!) + Left C-clamp cradle center!
                r_palm = dat.xpos[self.rhb] + rr @ np.array([0.005, +0.022, -0.068])
                l_palm = dat.xpos[self.lhb] + rl @ np.array([0.005, -0.022, -0.064])
                if rel < 0.35:
                    fd = (l_palm + np.array([0, 0, 0.035])) - (r_palm + np.array([0, 0, 0.055]))
                    fd /= max(float(np.linalg.norm(fd)), 1e-4)
                else:
                    fd = np.array([0.78, 0.28, 0.55]); fd /= np.linalg.norm(fd)
                # Receiver centerline runs right over the thumb-web (+5.5cm above r_palm grip center!)
                rec_o = r_palm + np.array([0.0, 0.0, 0.055]) - 0.25 * fd
                add_cap(sc, rec_o, rec_o + 0.64 * fd, 0.024, [0.22, 0.26, 0.32, 1.0])
                add_cap(sc, rec_o + 0.64 * fd, rec_o + 0.86 * fd, 0.013, [0.12, 0.15, 0.20, 1.0])
                # Pistol grip sits DEAD CENTER inside right curled fingers!
                add_cap(sc, r_palm + np.array([0, 0, 0.045]), r_palm + np.array([-0.018, 0, -0.055]), 0.018, [0.14, 0.16, 0.20, 1.0])
                if rel < 0.35:
                    add_box(sc, rec_o + 0.40 * fd + np.array([0, 0, -0.095]), [0.022, 0.015, 0.072], [0.16, 0.19, 0.24, 1.0])
                else:
                    add_box(sc, l_palm, [0.022, 0.015, 0.072], [0.95, 0.65, 0.14, 1.0])
                add_box(sc, rec_o + 0.29 * fd + np.array([0, 0, 0.050]), [0.036, 0.018, 0.024], [0.10, 0.92, 1.0, 1.0])
                if kick > 0.35:
                    add_box(sc, rec_o + 0.93 * fd, [0.09, 0.06, 0.06], [1.0, 0.82, 0.20, 0.94])
            prop_fn = draw_m4_palm_locked
        elif move_id == "pistol":
            w_rel = smoothstep(0.74, 0.84, u)
            w_ads = smoothstep(0.14, 0.26, u) * (1.0 - smoothstep(0.70, 0.80, u))
            rk = math.exp(-((u - 0.58) / 0.045) ** 2)
            q[22] = +0.06; q[23] = +0.06; q[24] = +0.42
            r_grip = GRIPS["trigger_grip"].copy()
            q[15] = (1 - w_rel) * (+0.22) + w_rel * (-0.15)
            q[16] = (1 - w_rel) * (+0.08) + w_rel * (+0.10)
            q[17] = (1 - w_rel) * (+0.48) + w_rel * (+0.18)
            l_grip = (1 - w_rel) * GRIPS["pistol_support"] + w_rel * GRIPS["mag_pinch"]
            # Anchor 2011 slide & grip DEAD INSIDE right thumb-web & curled fingers!
            def draw_2011_palm_locked(sc, dat, kick=rk, rel=w_rel, ads=w_ads):
                rr = dat.xmat[self.rhb].reshape(3, 3); rl = dat.xmat[self.lhb].reshape(3, 3)
                r_palm = dat.xpos[self.rhb] + rr @ np.array([0.008, +0.020, -0.062])
                l_palm = dat.xpos[self.lhb] + rl @ np.array([0.008, -0.020, -0.062])
                pitch_g = -0.35 * (1 - ads - rel) + (0.02 + 0.34 * kick) * ads + 0.22 * rel
                fd = np.array([math.cos(pitch_g), 0.16 * rel, math.sin(pitch_g)])
                fd /= np.linalg.norm(fd)
                slide_o = r_palm + np.array([0.0, 0.0, 0.036])
                add_cap(sc, slide_o - 0.025 * fd, slide_o + 0.20 * fd, 0.017, [0.24, 0.28, 0.34, 1.0])
                add_cap(sc, r_palm + np.array([0, 0, 0.030]), r_palm + np.array([-0.018, 0, -0.050]), 0.016, [0.14, 0.16, 0.20, 1.0])
                if kick > 0.35:
                    add_box(sc, slide_o + 0.26 * fd, [0.07, 0.05, 0.05], [1.0, 0.82, 0.20, 0.94])
                if rel > 0.35:
                    add_box(sc, l_palm, [0.015, 0.013, 0.050], [0.95, 0.65, 0.14, 1.0])
            prop_fn = draw_2011_palm_locked
        elif move_id == "combat_loco":
            q[15] = q[22] = 0.16; q[16] = q[23] = 0.08; q[17] = q[24] = 0.05
            l_grip = GRIPS["sprint_fist"].copy(); r_grip = GRIPS["sprint_fist"].copy()
        elif move_id == "roll_getup":
            w_push = smoothstep(0.56, 0.65, u) * (1.0 - smoothstep(0.84, 0.94, u))
            q[15] = q[22] = 1.15 * w_push + 0.18 * (1 - w_push)
            q[16] = q[23] = -1.08 * w_push + 0.10 * (1 - w_push)
            g = w_push * GRIPS["flat_palm"] + (1 - w_push) * GRIPS["relaxed"]
            l_grip = g.copy(); r_grip = g.copy()

        d.qpos[7:46] = np.clip(q, self.m.jnt_range[1:40, 0], self.m.jnt_range[1:40, 1])
        mujoco.mj_forward(self.m, d)
        return lk, dist, r2_az, prop_fn, l_grip, r_grip


def render_with_hands(renderer, m, d, opt, azim, elev, dist, lookat, prop_fn, l_grip, r_grip, lhb, rhb):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elev
    renderer.update_scene(d, camera=cam, scene_option=opt)
    draw_articulated_hand(renderer.scene, d.xpos[lhb], d.xmat[lhb].reshape(3, 3), True, l_grip)
    draw_articulated_hand(renderer.scene, d.xpos[rhb], d.xmat[rhb].reshape(3, 3), False, r_grip)
    if prop_fn is not None:
        prop_fn(renderer.scene, d)
    return renderer.render()


def run_hand_closeup_audit(m, opt, moves: HandEnhancedMoveset):
    """Renders 6 zoomed-in close-up panels directly on the hands/wrists/props (~4 seconds!) for brutal verification!"""
    d = mujoco.MjData(m)
    lhb = moves.lhb; rhb = moves.rhb
    r = mujoco.Renderer(m, height=300, width=320)
    picks = [
        ("1. Sprint Loose-Fist",  "sprint",  0.25, "l", 0.95, 132.0, -8.0),
        ("2. Slide Floor Palm",   "slide",   0.42, "r", 0.95, 128.0, -14.0),
        ("3. Mantle Flat Press",  "mantle",  0.54, "mid", 1.15, 128.0, -18.0),
        ("4. Rope Cylinder Grip", "rope",    0.58, "mid", 1.05, 128.0, -8.0),
        ("5. Carbine Trigger+CC", "carbine", 0.30, "mid", 1.05, 132.0, -10.0),
        ("6. Pistol 2H Isosceles","pistol",  0.40, "mid", 0.92, 132.0, -10.0),
    ]
    cw, ch, hdr = 320, 300, 38
    sheet = Image.new("RGB", (3 * cw, hdr + 2 * ch), (14, 17, 23))
    dr = ImageDraw.Draw(sheet)
    dr.text((12, 10), "OPTION B V3 - CLOSE-UP WRIST & 5-FINGER PLACEMENT AUDIT (6 Key Grips)", fill=(240, 246, 255))

    for idx, (tag, mid, u, focus, dist, az, el) in enumerate(picks):
        _, _, _, prop_fn, lg, rg = moves.eval_full(mid, u, d)
        if focus == "l":     lk = d.xpos[lhb].copy()
        elif focus == "r":   lk = d.xpos[rhb].copy()
        else:                lk = 0.5 * (d.xpos[lhb] + d.xpos[rhb])
        rgb = render_with_hands(r, m, d, opt, az, el, dist, lk, prop_fn, lg, rg, lhb, rhb)
        row, col = divmod(idx, 3)
        x0, y0 = col * cw, hdr + row * ch
        sheet.paste(Image.fromarray(rgb), (x0, y0))
        dr.rectangle([x0 + 4, y0 + 4, x0 + 230, y0 + 24], fill=(10, 12, 18))
        dr.text((x0 + 8, y0 + 7), tag, fill=(85, 245, 255))

    outp = OUT_IMG_DIR / "v3_hand_finger_closeup_audit.png"
    sheet.save(outp, optimize=True)
    r.close()
    print(f"Saved close-up hand audit: {outp} ({outp.stat().st_size // 1024} KB)")


def render_continuous_interpolated_video(m, opt, moves: HandEnhancedMoveset):
    """
    ONE continuous, unbroken, smoothly C1-interpolated 30fps flow video (`960x540`) across ALL 14 states
    with ZERO hard cuts: smooth 0.42s Hermite/SLERP transitions on root pos, root quat, all 39 joints,
    both 5-finger grip vectors, AND camera lookat/distance/azimuth!
    """
    d_a = mujoco.MjData(m)
    d_b = mujoco.MjData(m)
    d_out = mujoco.MjData(m)
    lhb, rhb = moves.lhb, moves.rhb

    # Continuous action storyboard: (move_id, label, hold_sec, blend_in_sec)
    timeline = [
        ("idle",        "RELAXED IDLE",                                        1.4, 0.00),
        ("walk",        "NATURAL WALK  (Vicon + 3D Hip/Thorax Twist)",         2.2, 0.45),
        ("sprint",      "OLYMPIC SPRINT  (Loose Runner Hands)",                2.2, 0.45),
        ("duck",        "FORWARD LOW-DUCK  (Under 1.34m Portal Beam)",         2.4, 0.38),
        ("jump",        "SPLIT-STRIDE PARKOUR LEAP  (Over 0.58m Vault Box)",   2.4, 0.35),
        ("slide",       "TACTICAL POWER-SLIDE  (Flat Tripod Palm, 1.10m Bar)", 2.5, 0.35),
        ("stairs",      "STAIRS UP & DOWN  (Opposite-Arm Rhythm)",             2.8, 0.42),
        ("mantle",      "LEDGE MANTLE  (Lip Grab -> Flat-Palm Top-Out, 1.85m)",2.8, 0.45),
        ("climb",       "VERTICAL LADDER CLIMB  (Wrapped Rung Grips)",         2.4, 0.45),
        ("rope",        "ROPE SWING  (Hand-over-Hand Wrap -> Release Leap!)",  3.0, 0.45),
        ("combat_loco", "COMBAT LOCO  (Strafe -> Backpedal -> Stealth Crouch)",2.8, 0.45),
        ("pistol",      "SIDEARM PISTOL 2011  (Trigger Finger + 2H Wrap + Mag)",3.2, 0.42),
        ("carbine",     "CARBINE M4/MK18  (Cheek Weld + C-Clamp + Crouch + Mag)",3.8, 0.42),
        ("roll_getup",  "PARKOUR ROLL -> HIT STAGGER -> FLAT-PALM GET-UP",     3.2, 0.42),
        ("idle",        "SMOOTH RETURN -> RELAXED IDLE",                       1.4, 0.50),
    ]

    fps = 30
    r_vid = mujoco.Renderer(m, height=490, width=480)
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x540",
        "-framerate", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT_MP4),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)

    # Track smooth camera state across the entire unbroken run (zero jump cuts!)
    cam_lk = np.array([0.0, 0.0, 0.92])
    cam_dist = 2.55
    cam_az = 148.0
    prev_end_state = None
    total_f = 0

    for seg_i, (mid, label, dur_s, blend_s) in enumerate(timeline):
        nf = max(1, int(round(dur_s * fps)))
        n_blend = int(round(blend_s * fps)) if prev_end_state is not None else 0

        # Pre-sample the entry frame (u=0) of this segment to blend smoothly from prev_end_state!
        for fi in range(nf):
            u = fi / max(nf - 1, 1)
            lk_b, dist_b, az_b, prop_b, lg_b, rg_b = moves.eval_full(mid, u, d_b)
            pos_b = d_b.qpos[0:3].copy()
            quat_b = d_b.qpos[3:7].copy()
            q_b = d_b.qpos[7:46].copy()

            if fi < n_blend and prev_end_state is not None:
                alpha = smoothstep(0.0, 1.0, (fi + 1) / float(n_blend + 1))
                pos_a, quat_a, q_a, lg_a, rg_a, prop_a, prev_lbl = prev_end_state
                pos = (1.0 - alpha) * pos_a + alpha * pos_b
                quat = slerp_mj_quat(quat_a, quat_b, alpha)
                q = (1.0 - alpha) * q_a + alpha * q_b
                lg = (1.0 - alpha) * lg_a + alpha * lg_b
                rg = (1.0 - alpha) * rg_a + alpha * rg_b
                prop_use = prop_b if alpha > 0.45 else prop_a
                hud_status = f"INTERPOLATING -> {label}"
            else:
                pos, quat, q, lg, rg, prop_use = pos_b, quat_b, q_b, lg_b, rg_b, prop_b
                hud_status = label

            mujoco.mj_resetData(m, d_out)
            d_out.qpos[0:3] = pos
            d_out.qpos[3:7] = quat
            d_out.qpos[7:46] = q
            mujoco.mj_forward(m, d_out)

            # Smooth critically-damped camera glide (zero abrupt cuts!)
            cam_lk = cam_lk + 0.14 * (np.asarray(lk_b) - cam_lk)
            cam_dist = cam_dist + 0.12 * (dist_b - cam_dist)
            # Shortest angular interpolation for azimuth
            d_az = ((az_b - cam_az + 180.0) % 360.0) - 180.0
            cam_az = (cam_az + 0.12 * d_az) % 360.0

            left_rgb = render_with_hands(r_vid, m, d_out, opt, 90.0, -7.0, cam_dist, cam_lk, prop_use, lg, rg, lhb, rhb)
            right_rgb = render_with_hands(r_vid, m, d_out, opt, cam_az, -12.0, cam_dist, cam_lk, prop_use, lg, rg, lhb, rhb)

            frame = Image.new("RGB", (960, 540), (14, 17, 23))
            frame.paste(Image.fromarray(left_rgb), (0, 50))
            frame.paste(Image.fromarray(right_rgb), (480, 50))
            dr = ImageDraw.Draw(frame)
            dr.rectangle([0, 0, 960, 50], fill=(12, 15, 22))
            dr.line([(480, 50), (480, 540)], fill=(45, 55, 72), width=2)
            dr.text((14, 9), f"CONTINUOUS INTERPOLATED SHOWREEL ({total_f/30.0:4.1f}s) | {hud_status}", fill=(240, 246, 255))
            dr.text((14, 29), "LEFT: Side Profile (Articulated Wrists + 5-Finger Grips)   RIGHT: Smooth 3/4 Follow View", fill=(90, 235, 255))
            proc.stdin.write(frame.tobytes())
            total_f += 1

        prev_end_state = (pos_b.copy(), quat_b.copy(), q_b.copy(), lg_b.copy(), rg_b.copy(), prop_b, label)

    proc.stdin.close()
    proc.wait()
    r_vid.close()
    print(f"Rendered CONTINUOUS INTERPOLATED MP4: {OUT_MP4.name} ({total_f} frames = {total_f/30.0:.1f}s, {OUT_MP4.stat().st_size // 1024} KB)")


def main():
    m, opt = setup_clean_anatomy_with_articulated_hands()
    ual = build_or_load_ual1_cache(m)
    z = np.load(BLEND_NPZ, allow_pickle=True)
    blend = {k: z[k] for k in z.files}
    moves = HandEnhancedMoveset(m, ual, blend)

    run_hand_closeup_audit(m, opt, moves)
    if "--hand-audit" in sys.argv:
        return
    render_continuous_interpolated_video(m, opt, moves)


if __name__ == "__main__":
    main()
