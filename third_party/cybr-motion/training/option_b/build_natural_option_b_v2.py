"""
Option B - Natural Human Moveset Builder & 30fps Split-Screen Showreel Renderer
Uses REAL CC0 1.0 Pro-Animated Quaternius UAL1 (`AnimationLibrary_Godot_Standard.gltf`) +
KinemIQ CC0 (`Move_climb_up_1_m.glb`, `Move_get_up_from_the_ground.glb`) +
Lencioni 200Hz Optical Stairs + Analytical 2-Bone Arm IK + Organic Human Biomechanics
(full 3D pelvis yaw/roll/pitch, thorax counter-rotation, natural asymmetry, fluid weight shift),
rendered on the SCULPTED 19-PART ANATOMICAL HUMAN MESH (`humanoid_anatomy.xml`)!
"""
import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
import mujoco
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
CYBR_ASSETS = HERE.parent.parent / "assets"
OUT_ROOT = HERE.parent.parent.parent.parent / "renders" / "motion_option_b"
OUT_IMG_DIR = OUT_ROOT / "v2_natural"
OUT_IMG_DIR.mkdir(parents=True, exist_ok=True)
OUT_MP4 = OUT_ROOT / "option_b_natural_moveset_preview.mp4"
CACHE_NPZ = HERE / "option_b_ual1_cache.npz"

UAL1_GLTF = HERE / "cc0_mocap" / "AnimationLibrary_Godot_Standard.gltf"
UAL1_BIN  = HERE / "cc0_mocap" / "AnimationLibrary_Godot_Standard.bin"
GLB_DIR   = HERE / "cc0_mocap" / "kinemiq_cc0" / "GLB"
BLEND_NPZ = CYBR_ASSETS / "commercial_blendspace.npz"
ANAT_XML  = CYBR_ASSETS / "humanoid_anatomy.xml"

sys.path.insert(0, str(HERE))
from build_cc0_blendspace import _read_accessor, _q_to_mat, _slerp, _euler_zyx, load_glb


def smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def quat_from_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    R = _euler_zyx(yaw, pitch, roll)
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def sample_clip(clip: dict, u: float, cyclic: bool = True):
    q_arr = clip["q"]
    n = q_arr.shape[0]
    if cyclic:
        f = (u % 1.0) * n
        i0 = int(math.floor(f)) % n
        i1 = (i0 + 1) % n
        a = f - math.floor(f)
    else:
        f = max(0.0, min(1.0, u)) * (n - 1)
        i0 = int(math.floor(f))
        i1 = min(n - 1, i0 + 1)
        a = f - i0
    return (
        (1.0 - a) * q_arr[i0] + a * q_arr[i1],
        float((1.0 - a) * clip["rz"][i0] + a * clip["rz"][i1]),
        float((1.0 - a) * clip["pitch"][i0] + a * clip["pitch"][i1]),
        float((1.0 - a) * clip["roll"][i0] + a * clip["roll"][i1]),
        float((1.0 - a) * clip["yaw"][i0] + a * clip["yaw"][i1]),
    )


# =============================================================================
# 1. EXACT SOCKET-ANCHORED DIFFERENTIAL-IK RETARGETER FOR UAL1 + KINEMIQ CC0
# =============================================================================
def _eval_gltf_anim(g: dict, buf: bytes, anim_idx: int, bone_map_names: dict[str, str], n_samples: int, cyclic: bool):
    nodes = g["nodes"]
    n_nodes = len(nodes)
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i

    base_T = [np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) for nd in nodes]
    base_R = [np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64) for nd in nodes]
    base_S = [np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64) for nd in nodes]

    anim = g["animations"][anim_idx]
    samplers = anim["samplers"]
    cached = []
    dur = 0.0
    for ch in anim["channels"]:
        tgt = ch["target"]
        if "node" not in tgt:
            continue
        sm = samplers[ch["sampler"]]
        ts = _read_accessor(g, buf, sm["input"])
        vs = _read_accessor(g, buf, sm["output"])
        dur = max(dur, float(ts[-1]))
        cached.append((int(tgt["node"]), tgt["path"], ts, vs))

    sample_ts = np.linspace(0.0, dur, n_samples, endpoint=(not cyclic))
    # glTF (+X left, +Y up, +Z fwd) -> MuJoCo (+X fwd, +Y left, +Z up)
    P_MJ = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    name_to_idx = {nd.get("name", ""): i for i, nd in enumerate(nodes)}

    frames_pos = {canon: np.zeros((n_samples, 3), dtype=np.float64) for canon in bone_map_names}
    p_pitch = np.zeros(n_samples); p_roll = np.zeros(n_samples); p_yaw = np.zeros(n_samples)

    for fi, t in enumerate(sample_ts):
        T = [x.copy() for x in base_T]; R = [x.copy() for x in base_R]; S = [x.copy() for x in base_S]
        for ni, path_k, ts, vs in cached:
            k = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(ts) - 1))
            k1 = min(k + 1, len(ts) - 1)
            a = 0.0 if k1 == k else float(np.clip((t - ts[k]) / max(ts[k1] - ts[k], 1e-9), 0.0, 1.0))
            if path_k == "translation": T[ni] = (1.0 - a) * vs[k] + a * vs[k1]
            elif path_k == "scale":     S[ni] = (1.0 - a) * vs[k] + a * vs[k1]
            elif path_k == "rotation":  R[ni] = _slerp(vs[k], vs[k1], a)

        M = [None] * n_nodes
        def get_m(i: int):
            if M[i] is not None: return M[i]
            loc = np.eye(4, dtype=np.float64)
            loc[:3, :3] = _q_to_mat(R[i]) * S[i][None, :]
            loc[:3, 3] = T[i]
            M[i] = get_m(parent[i]) @ loc if i in parent else loc
            return M[i]

        for canon, gname in bone_map_names.items():
            frames_pos[canon][fi] = P_MJ @ get_m(name_to_idx[gname])[:3, 3]

        # Build rig-invariant pelvis frame: Y = left hip - right hip, Z ~ spine - pelvis, X = Y x Z
        p_pel = frames_pos["pelvis"][fi]
        p_sp1 = frames_pos["lumbar"][fi]
        y_ax = frames_pos["thigh_l"][fi] - frames_pos["thigh_r"][fi]
        y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
        z_raw = p_sp1 - p_pel
        z_raw /= max(float(np.linalg.norm(z_raw)), 1e-6)
        x_ax = np.cross(y_ax, z_raw)
        x_ax /= max(float(np.linalg.norm(x_ax)), 1e-6)
        z_ax = np.cross(x_ax, y_ax)
        R_p = np.column_stack([x_ax, y_ax, z_ax])
        p_pitch[fi] = float(np.arcsin(np.clip(-R_p[2, 0], -1.0, 1.0)))
        p_roll[fi]  = float(np.arctan2(R_p[2, 1], R_p[2, 2]))
        p_yaw[fi]   = float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    # Auto-detect if character faces -X instead of +X (e.g. Godot/Blender -Z forward) and rotate 180 deg around Z!
    # Check mean dot(foot - shin, +X) or toe - foot!
    foot_fwd = float(np.mean(frames_pos["toe_l"][:, 0] - frames_pos["foot_l"][:, 0]))
    if foot_fwd < 0.0:
        for k in frames_pos:
            frames_pos[k][:, 0] = -frames_pos[k][:, 0]
            frames_pos[k][:, 1] = -frames_pos[k][:, 1]
        for fi in range(n_samples):
            p_pel = frames_pos["pelvis"][fi]
            p_sp1 = frames_pos["lumbar"][fi]
            y_ax = frames_pos["thigh_l"][fi] - frames_pos["thigh_r"][fi]
            y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
            z_raw = p_sp1 - p_pel
            z_raw /= max(float(np.linalg.norm(z_raw)), 1e-6)
            x_ax = np.cross(y_ax, z_raw); x_ax /= max(float(np.linalg.norm(x_ax)), 1e-6)
            z_ax = np.cross(x_ax, y_ax)
            R_p = np.column_stack([x_ax, y_ax, z_ax])
            p_pitch[fi] = float(np.arcsin(np.clip(-R_p[2, 0], -1.0, 1.0)))
            p_roll[fi]  = float(np.arctan2(R_p[2, 1], R_p[2, 2]))
            p_yaw[fi]   = float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    return frames_pos, p_pitch, p_roll, p_yaw, dur


def retarget_frames_to_39dof(m: mujoco.MjModel, frames_pos: dict, p_pitch, p_roll, p_yaw,
                             cyclic: bool, pitch_bias: float = 0.0, yaw_center: bool = True,
                             clamp_pitch=(-1.2, 1.4)):
    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    d.qpos[2] = 0.94; d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)

    def bid(nm): return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm)
    pel_id = bid("pelvis")
    mj_seg = lambda a, b: float(np.linalg.norm(d.xpos[bid(b)] - d.xpos[bid(a)]))
    L_lum = mj_seg("pelvis", "lumbar")
    L_tho = mj_seg("lumbar", "thorax")
    L_nck = mj_seg("thorax", "neck")
    L_hd  = mj_seg("neck", "head")
    L_ua  = mj_seg("l_upper_arm", "l_forearm")
    L_fa  = mj_seg("l_forearm", "l_hand")
    L_th  = mj_seg("l_thigh", "l_shin")
    L_sh  = mj_seg("l_shin", "l_foot")
    L_ft  = mj_seg("l_foot", "l_toes")

    b_lua, b_rua = bid("l_upper_arm"), bid("r_upper_arm")
    b_lth, b_rth = bid("l_thigh"), bid("r_thigh")
    targets_spec = [
        (bid("lumbar"), "lumbar", 1.8), (bid("thorax"), "thorax", 2.2),
        (bid("neck"), "neck", 1.6),     (bid("head"), "head", 2.0),
        (bid("l_forearm"), "forearm_l", 2.6), (bid("l_hand"), "hand_l", 3.4),
        (bid("r_forearm"), "forearm_r", 2.6), (bid("r_hand"), "hand_r", 3.4),
        (bid("l_shin"), "shin_l", 2.8), (bid("l_foot"), "foot_l", 3.6), (bid("l_toes"), "toe_l", 1.8),
        (bid("r_shin"), "shin_r", 2.8), (bid("r_foot"), "foot_r", 3.6), (bid("r_toes"), "toe_r", 1.8),
    ]

    n_f = frames_pos["pelvis"].shape[0]
    jmin = m.jnt_range[1:40, 0].copy()
    jmax = m.jnt_range[1:40, 1].copy()
    q_out = np.zeros((n_f, 39), dtype=np.float64)
    rz_out = np.zeros(n_f)

    # Measure natural yaw mean so character faces cleanly +X while preserving full dynamic hip twist!
    yaw_mean = float(np.median(p_yaw)) if yaw_center else 0.0
    yaw_out = np.clip(p_yaw - yaw_mean, -0.75, 0.75)
    # Rotate frame positions by -yaw_mean around Z so world limb directions align with +X!
    if abs(yaw_mean) > 1e-4:
        c, s = math.cos(-yaw_mean), math.sin(-yaw_mean)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        frames_pos = {k: (v @ Rz.T) for k, v in frames_pos.items()}

    pitch_out = np.clip(p_pitch + pitch_bias, clamp_pitch[0], clamp_pitch[1])
    roll_out = np.clip(p_roll, -0.55, 0.55)
    min_foot_z = float(min(frames_pos["foot_l"][:, 2].min(), frames_pos["foot_r"][:, 2].min()))

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    q_cur = np.zeros(39, dtype=np.float64)
    q_cur[28] = q_cur[35] = 0.25
    q_cur[14] = q_cur[21] = -0.35

    def udir(fi, a, b):
        v = frames_pos[b][fi] - frames_pos[a][fi]
        return v / max(float(np.linalg.norm(v)), 1e-6)

    for fi in range(n_f):
        rz_f = max(0.18, float(frames_pos["pelvis"][fi, 2] - min_foot_z) + 0.05)
        rz_out[fi] = rz_f
        d.qpos[:] = 0.0
        d.qpos[2] = rz_f
        d.qpos[3:7] = quat_from_zyx(yaw_out[fi], pitch_out[fi], roll_out[fi])
        d.qpos[7:46] = q_cur
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)

        n_it = 32 if fi == 0 else 20
        for _ in range(n_it):
            p_pel = d.xpos[pel_id]
            tgts = {}
            tgts["lumbar"] = p_pel + udir(fi, "pelvis", "lumbar") * L_lum
            tgts["thorax"] = tgts["lumbar"] + udir(fi, "lumbar", "thorax") * L_tho
            tgts["neck"]   = tgts["thorax"] + udir(fi, "thorax", "neck") * L_nck
            tgts["head"]   = tgts["neck"] + udir(fi, "neck", "head") * L_hd
            p_sl = d.xpos[b_lua]
            tgts["forearm_l"] = p_sl + udir(fi, "upper_arm_l", "forearm_l") * L_ua
            tgts["hand_l"]    = tgts["forearm_l"] + udir(fi, "forearm_l", "hand_l") * L_fa
            p_sr = d.xpos[b_rua]
            tgts["forearm_r"] = p_sr + udir(fi, "upper_arm_r", "forearm_r") * L_ua
            tgts["hand_r"]    = tgts["forearm_r"] + udir(fi, "forearm_r", "hand_r") * L_fa
            p_hl = d.xpos[b_lth]
            tgts["shin_l"] = p_hl + udir(fi, "thigh_l", "shin_l") * L_th
            tgts["foot_l"] = tgts["shin_l"] + udir(fi, "shin_l", "foot_l") * L_sh
            tgts["toe_l"]  = tgts["foot_l"] + udir(fi, "foot_l", "toe_l") * L_ft
            p_hr = d.xpos[b_rth]
            tgts["shin_r"] = p_hr + udir(fi, "thigh_r", "shin_r") * L_th
            tgts["foot_r"] = tgts["shin_r"] + udir(fi, "shin_r", "foot_r") * L_sh
            tgts["toe_r"]  = tgts["foot_r"] + udir(fi, "foot_r", "toe_r") * L_ft

            H = np.eye(39) * 0.015
            g_v = np.zeros(39)
            for wj in (15, 16, 17, 22, 23, 24, 31, 38):
                H[wj, wj] += 0.12; g_v[wj] -= 0.12 * q_cur[wj]
            if fi > 0:
                H += np.eye(39) * 0.005; g_v += 0.005 * (q_out[fi - 1] - q_cur)

            for b_i, key, w in targets_spec:
                e = tgts[key] - d.xpos[b_i]
                mujoco.mj_jacBody(m, d, jacp, None, b_i)
                J = jacp[:, 6:45]
                H += (w * w) * (J.T @ J)
                g_v += (w * w) * (J.T @ e)

            dq = np.clip(np.linalg.solve(H, g_v), -0.35, 0.35)
            q_cur = np.clip(q_cur + dq, jmin, jmax)
            d.qpos[7:46] = q_cur
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)

        q_out[fi] = q_cur.copy()

    return {"q": q_out.astype(np.float32), "rz": rz_out.astype(np.float32),
            "pitch": pitch_out.astype(np.float32), "roll": roll_out.astype(np.float32),
            "yaw": yaw_out.astype(np.float32)}


def build_or_load_ual1_cache(m: mujoco.MjModel) -> dict[str, dict]:
    if CACHE_NPZ.exists():
        z = np.load(CACHE_NPZ, allow_pickle=True)
        out = {}
        for k in z.files:
            if k.endswith("__q"):
                name = k[:-3]
                out[name] = {sub: z[f"{name}__{sub}"] for sub in ("q", "rz", "pitch", "roll", "yaw")}
        print(f"Loaded {len(out)} cached UAL1/KinemIQ CC0 clips from {CACHE_NPZ.name}")
        return out

    print("Retargeting REAL CC0 Quaternius UAL1 + KinemIQ clips via 39-DOF Differential-IK...")
    g = json.load(open(UAL1_GLTF, "r", encoding="utf-8"))
    buf = open(UAL1_BIN, "rb").read()
    name_to_ai = {a["name"]: i for i, a in enumerate(g["animations"])}
    ual1_bones = {
        "pelvis": "DEF-hips", "lumbar": "DEF-spine.001", "thorax": "DEF-spine.003",
        "neck": "DEF-neck", "head": "DEF-head",
        "upper_arm_l": "DEF-upper_arm.L", "forearm_l": "DEF-forearm.L", "hand_l": "DEF-hand.L",
        "upper_arm_r": "DEF-upper_arm.R", "forearm_r": "DEF-forearm.R", "hand_r": "DEF-hand.R",
        "thigh_l": "DEF-thigh.L", "shin_l": "DEF-shin.L", "foot_l": "DEF-foot.L", "toe_l": "DEF-toe.L",
        "thigh_r": "DEF-thigh.R", "shin_r": "DEF-shin.R", "foot_r": "DEF-foot.R", "toe_r": "DEF-toe.R",
    }
    ual1_specs = [
        ("walk",         "Walk_Loop",          48, True,  -0.14),
        ("jog",          "Jog_Fwd_Loop",       48, True,  -0.12),
        ("sprint",       "Sprint_Loop",        48, True,  -0.10),
        ("crouch_walk",  "Crouch_Fwd_Loop",    48, True,  -0.06),
        ("crouch_idle",  "Crouch_Idle_Loop",   32, True,  -0.06),
        ("jump_start",   "Jump_Start",         24, False, -0.10),
        ("jump_loop",    "Jump_Loop",          32, True,  -0.10),
        ("jump_land",    "Jump_Land",          24, False, -0.10),
        ("pistol_idle",  "Pistol_Idle_Loop",   32, True,  -0.12),
        ("pistol_aim",   "Pistol_Aim_Neutral", 24, True,  -0.12),
        ("pistol_shoot", "Pistol_Shoot",       24, False, -0.12),
        ("pistol_reload","Pistol_Reload",      48, False, -0.12),
        ("roll",         "Roll",               40, False,  0.00),
        ("hit_chest",    "Hit_Chest",          28, False, -0.12),
    ]
    clips = {}
    for key, aname, nf, cyc, pb in ual1_specs:
        fp, pp, pr, py, dur = _eval_gltf_anim(g, buf, name_to_ai[aname], ual1_bones, nf, cyc)
        clips[key] = retarget_frames_to_39dof(m, fp, pp, pr, py, cyclic=cyc, pitch_bias=pb,
                                              clamp_pitch=(-1.6, 2.2) if key == "roll" else (-0.8, 1.0))
        print(f"  [UAL1 CC0] {key:14s} ({aname:18s}) {nf}f dur={dur:.2f}s yaw=[{np.degrees(clips[key]['yaw'].min()):+.0f},{np.degrees(clips[key]['yaw'].max()):+.0f}]deg")

    # Also retarget KinemIQ CC0 Move_climb_up_1_m.glb & Move_get_up_from_the_ground.glb!
    kin_bones = {
        "pelvis": "pelvis", "lumbar": "spine_01", "thorax": "spine_03",
        "neck": "neck_01", "head": "Head",
        "upper_arm_l": "upperarm_l", "forearm_l": "lowerarm_l", "hand_l": "hand_l",
        "upper_arm_r": "upperarm_r", "forearm_r": "lowerarm_r", "hand_r": "hand_r",
        "thigh_l": "thigh_l", "shin_l": "calf_l", "foot_l": "foot_l", "toe_l": "ball_l",
        "thigh_r": "thigh_r", "shin_r": "calf_r", "foot_r": "foot_r", "toe_r": "ball_r",
    }
    for key, fname, nf, pb, cp in [
        ("mantle_1m", "Move_climb_up_1_m.glb",           48, -0.15, (-0.7, 1.1)),
        ("getup",     "Move_get_up_from_the_ground.glb", 56, -0.12, (-1.6, 1.6)),
    ]:
        gk, bk = load_glb(str(GLB_DIR / fname))
        fp, pp, pr, py, dur = _eval_gltf_anim(gk, bk, 0, kin_bones, nf, False)
        clips[key] = retarget_frames_to_39dof(m, fp, pp, pr, py, cyclic=False, pitch_bias=pb, clamp_pitch=cp)
        print(f"  [KinemIQ ] {key:14s} ({fname:30s}) {nf}f dur={dur:.2f}s")

    flat_save = {}
    for k, d_c in clips.items():
        for sub, arr in d_c.items():
            flat_save[f"{k}__{sub}"] = arr
    np.savez_compressed(CACHE_NPZ, **flat_save)
    return clips


# =============================================================================
# 2. EXACT 2-BONE / JACOBIAN ARM IK SOLVER FOR WEAPONS, ROPE & LEDGE GRIPS
# =============================================================================
def solve_arms_ik(m: mujoco.MjModel, d: mujoco.MjData,
                  l_tgt: np.ndarray | None, r_tgt: np.ndarray | None,
                  l_elb_hint: np.ndarray | None = None, r_elb_hint: np.ndarray | None = None,
                  n_iter: int = 24):
    """Exact damped-least-squares Jacobian IK on left [11..17] & right [18..24] arms so hands LOCK onto props!"""
    lhb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
    rhb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
    lfb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_forearm")
    rfb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_forearm")
    jmin = m.jnt_range[1:40, 0]
    jmax = m.jnt_range[1:40, 1]
    jacp = np.zeros((3, m.nv), dtype=np.float64)

    for side_idx, hand_b, elb_b, h_tgt, e_hint in [
        (slice(11, 16), lhb, lfb, l_tgt, l_elb_hint),
        (slice(18, 23), rhb, rfb, r_tgt, r_elb_hint),
    ]:
        if h_tgt is None:
            continue
        cols = list(range(6 + side_idx.start, 6 + side_idx.stop))
        q_sl = slice(7 + side_idx.start, 7 + side_idx.stop)
        lo = jmin[side_idx]; hi = jmax[side_idx]
        for _ in range(n_iter):
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            H = np.eye(len(cols)) * 0.015
            gv = np.zeros(len(cols))
            e_h = h_tgt - d.xpos[hand_b]
            mujoco.mj_jacBody(m, d, jacp, None, hand_b)
            Jh = jacp[:, cols]
            H += 16.0 * (Jh.T @ Jh)
            gv += 16.0 * (Jh.T @ e_h)
            if e_hint is not None:
                e_e = e_hint - d.xpos[elb_b]
                mujoco.mj_jacBody(m, d, jacp, None, elb_b)
                Je = jacp[:, cols]
                H += 1.6 * (Je.T @ Je)
                gv += 1.6 * (Je.T @ e_e)
            dq = np.clip(np.linalg.solve(H, gv), -0.30, 0.30)
            d.qpos[q_sl] = np.clip(d.qpos[q_sl] + dq, lo, hi)
    mujoco.mj_forward(m, d)


# =============================================================================
# 3. 3D PROP HELPERS & STUDIO SCENE RENDERER ON SCULPTED HUMAN ANATOMY
# =============================================================================
def add_box(sc, pos, half_size, rgba, rot=None):
    if sc.ngeom >= sc.maxgeom - 1: return
    g = sc.geoms[sc.ngeom]
    R = np.eye(3) if rot is None else np.asarray(rot, dtype=np.float64)
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_BOX, np.asarray(half_size, np.float64),
                        np.asarray(pos, np.float64), R.ravel(), np.asarray(rgba, np.float32))
    sc.ngeom += 1


def add_cap(sc, p0, p1, radius, rgba):
    if sc.ngeom >= sc.maxgeom - 1: return
    g = sc.geoms[sc.ngeom]
    mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3),
                        np.eye(3).ravel(), np.asarray(rgba, np.float32))
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
                         np.asarray(p0, np.float64), np.asarray(p1, np.float64))
    sc.ngeom += 1


def ground_bodies(m, d, bids, clearance=0.072):
    mujoco.mj_forward(m, d)
    zmin = min(float(d.xpos[b, 2]) for b in bids) - clearance
    d.qpos[2] -= zmin
    mujoco.mj_forward(m, d)


# =============================================================================
# 4. ALL 13 NATURAL AAA GAMEPLAY MOTION EVALUATORS (CONTINUOUS TIME `u in [0..1]`)
# =============================================================================
class NaturalMoveset:
    def __init__(self, m: mujoco.MjModel, ual: dict, blend: dict):
        self.m = m
        self.ual = ual
        self.blend = blend
        self.lfb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.rfb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.lhb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
        self.rhb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self.pelb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.thob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.hdb  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.rshb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_shin")
        self.lshb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_shin")

    def _apply(self, d, pos, yaw, pit, rol, q):
        mujoco.mj_resetData(self.m, d)
        d.qpos[0:3] = pos
        d.qpos[3:7] = quat_from_zyx(yaw, pit, rol)
        d.qpos[7:46] = np.clip(q, self.m.jnt_range[1:40, 0], self.m.jnt_range[1:40, 1])
        mujoco.mj_forward(self.m, d)

    def _sample_blend(self, arr_q, arr_rz, arr_p, arr_r, arr_y, ph):
        n = arr_q.shape[0]
        f = (ph % 1.0) * n
        i0 = int(math.floor(f)) % n; i1 = (i0 + 1) % n; a = f - math.floor(f)
        return ((1-a)*arr_q[i0]+a*arr_q[i1], float((1-a)*arr_rz[i0]+a*arr_rz[i1]),
                float((1-a)*arr_p[i0]+a*arr_p[i1]), float((1-a)*arr_r[i0]+a*arr_r[i1]),
                float((1-a)*arr_y[i0]+a*arr_y[i1]))

    def eval_pose(self, move_id: str, u: float, d: mujoco.MjData):
        """
        Sets `d` to the exact natural 3D pose at normalized progress `u in [0..1]`,
        returns `(look_at, dist, row2_azim, prop_draw_fn)`.
        """
        feet = [self.lfb, self.rfb]
        if move_id == "walk":
            # Real 100Hz Vicon CC0 Walk + restored full 3D pelvic yaw & thorax counter-twist + relaxed elbows!
            q, rz, pit, rol, yaw = self._sample_blend(
                self.blend["q"][1], self.blend["rz"][1],
                self.blend["pitch"][1], self.blend["roll"][1], self.blend["yaw"][1], u * 2.0)
            q = q.copy()
            leg_d = float(q[25] - q[32])
            q[14] = np.minimum(q[14], -0.28); q[21] = np.minimum(q[21], -0.28)
            q[2] = -0.14 * leg_d; q[5] = -0.16 * leg_d
            self._apply(d, [0, 0, rz], yaw + 0.14 * leg_d, pit, rol, q)
            ground_bodies(self.m, d, feet)
            return [0.0, 0.0, 0.92], 2.55, 148.0, None

        if move_id == "sprint":
            # Real 100Hz Vicon CC0 Olympic Sprint + full 3D hip yaw, swing-hip drop & cheek-to-hip arm drive!
            q, rz, pit, rol, yaw = self._sample_blend(
                self.blend["q"][3], self.blend["rz"][3],
                self.blend["pitch"][3], self.blend["roll"][3], self.blend["yaw"][3], u * 2.5)
            q = q.copy()
            leg_d = float(q[25] - q[32])
            q[0] = np.clip(q[0] + 0.06, -0.05, 0.25)
            q[3] = np.clip(q[3] + 0.05, -0.05, 0.22)
            q[2] = -0.18 * leg_d; q[5] = -0.20 * leg_d
            q[12] = np.clip(q[12], 0.04, 0.22); q[19] = np.clip(q[19], 0.04, 0.22)
            self._apply(d, [0, 0, rz], yaw + 0.18 * leg_d, pit + 0.05, rol, q)
            ground_bodies(self.m, d, feet)
            return [0.0, 0.0, 0.92], 2.65, 148.0, None

        if move_id == "duck":
            # Organic curved sprinter dip on Vicon Sprint cadence (ZERO goblin hunch, 35cm clear below 1.34m beam!)
            q, rz, pit, rol, yaw = self._sample_blend(
                self.blend["q"][3], self.blend["rz"][3],
                self.blend["pitch"][3], self.blend["roll"][3], self.blend["yaw"][3], u * 2.2)
            w = smoothstep(0.05, 0.20, u) * (1.0 - smoothstep(0.75, 0.95, u))
            q = q.copy()
            leg_d = float(q[25] - q[32])
            q[0] = (1 - w) * q[0] + w * 0.36
            q[3] = (1 - w) * q[3] + w * 0.32
            q[2] = -0.14 * leg_d; q[5] = -0.14 * leg_d
            q[6] = (1 - w) * q[6] + w * (-0.46)
            q[9] = (1 - w) * q[9] + w * (-0.34)
            # Rhythmic alternating compact arms tucked near ribs (NO chicken-wing poke!)
            q[11] = (1 - w) * q[11] + w * (-0.16 + 0.42 * q[11])
            q[18] = (1 - w) * q[18] + w * (-0.16 + 0.42 * q[18])
            q[12] = (1 - w) * q[12] + w * 0.07
            q[19] = (1 - w) * q[19] + w * 0.07
            q[14] = (1 - w) * q[14] + w * (-1.58)
            q[21] = (1 - w) * q[21] + w * (-1.58)
            # Deep springy crouch legs
            q[25] = np.clip(q[25] - 0.66 * w, -2.05, 0.50)
            q[32] = np.clip(q[32] - 0.66 * w, -2.05, 0.50)
            q[28] = np.clip(q[28] + 1.00 * w, 0.0, 2.35)
            q[35] = np.clip(q[35] + 1.00 * w, 0.0, 2.35)
            q[29] = np.clip(q[29] - 0.34 * w, -0.80, 0.85)
            q[36] = np.clip(q[36] - 0.34 * w, -0.80, 0.85)
            pit_d = (1 - w) * pit + w * 0.38
            self._apply(d, [0, 0, rz - 0.28 * w], yaw + 0.14 * leg_d, pit_d, rol, q)
            ground_bodies(self.m, d, feet)
            bx = 1.45 - 2.90 * u
            def draw_beam(sc, dat, x=bx):
                # Overhead beam (bottom = 1.34m) + far-side pillar (y=+1.15) so SIDE camera (-Y) is 100% unobstructed!
                add_box(sc, [x, 0.0, 1.48], [0.16, 1.15, 0.14], [1.0, 0.56, 0.08, 0.82])
                add_box(sc, [x, +1.15, 0.82], [0.09, 0.09, 0.82], [0.22, 0.26, 0.34, 0.85])
            return [0.0, 0.0, 0.88], 2.85, 148.0, draw_beam

        if move_id == "jump":
            # ASYMMETRICAL ATHLETIC PARKOUR SPLIT-STRIDE HURDLE / VAULT LEAP (ZERO stiff ski-jump symmetry!)
            # Blends UAL1 Sprint -> Jump_Start -> Split-Stride Hurdle Apex -> Staggered Jump_Land!
            q_s, _, pit_s, rol_s, yaw_s = sample_clip(self.ual["sprint"], u * 1.5, True)
            w_cr = smoothstep(0.02, 0.14, u) * (1.0 - smoothstep(0.18, 0.28, u))
            w_pu = smoothstep(0.16, 0.25, u) * (1.0 - smoothstep(0.34, 0.44, u))
            w_fl = smoothstep(0.32, 0.42, u) * (1.0 - smoothstep(0.68, 0.78, u))
            w_la = smoothstep(0.68, 0.78, u) * (1.0 - smoothstep(0.90, 1.00, u))
            w_sk = max(0.0, min(1.0, w_cr + w_pu + w_fl + w_la))

            q_j = np.zeros(39)
            # Spine leans smoothly forward & twists into lead knee (+yaw / -thorax_rot counterbalance!)
            q_j[0] = 0.16*w_cr + 0.06*w_pu + 0.18*w_fl + 0.20*w_la
            q_j[3] = 0.10*w_cr + 0.04*w_pu + 0.12*w_fl + 0.12*w_la
            q_j[2] = -0.14*w_pu + 0.20*w_fl - 0.10*w_la
            q_j[5] = -0.12*w_pu + 0.16*w_fl - 0.08*w_la
            q_j[6] = -0.14*w_fl; q_j[9] = -0.08*w_fl
            # ASYMMETRIC ATHLETIC ARMS: right arm pumps HIGH forward-up on takeoff/flight while left arm sweeps out-back!
            q_j[18] = +0.42*w_cr - 1.95*w_pu - 0.95*w_fl + 0.18*w_la
            q_j[19] = 0.14*w_cr + 0.16*w_pu + 0.24*w_fl + 0.18*w_la
            q_j[21] = -1.05*w_cr - 0.85*w_pu - 1.55*w_fl - 1.15*w_la
            q_j[11] = -0.45*w_cr + 0.48*w_pu + 0.42*w_fl - 0.52*w_la
            q_j[12] = 0.12*w_cr + 0.22*w_pu + 0.36*w_fl + 0.16*w_la
            q_j[14] = -1.15*w_cr - 1.25*w_pu - 1.38*w_fl - 1.22*w_la
            # ASYMMETRIC SPLIT-STRIDE HURDLE LEGS: Left lead knee drives HIGH forward, Right trail leg tucks dynamically!
            q_j[25] = -0.85*w_cr - 1.35*w_pu - 1.48*w_fl - 0.78*w_la
            q_j[26] = 0.04
            q_j[28] =  1.28*w_cr + 1.55*w_pu + 1.65*w_fl + 0.95*w_la
            q_j[29] = -0.35*w_cr - 0.15*w_pu - 0.22*w_fl - 0.24*w_la
            q_j[32] = -0.62*w_cr + 0.28*w_pu - 0.72*w_fl - 0.22*w_la
            q_j[33] = 0.04 + 0.16*w_fl
            q_j[35] =  1.12*w_cr + 0.12*w_pu + 2.05*w_fl + 1.15*w_la
            q_j[36] = -0.25*w_cr + 0.65*w_pu + 0.15*w_fl - 0.18*w_la

            q = (1.0 - w_sk) * q_s + q_j
            air_u = max(0.0, min(1.0, (u - 0.22) / 0.56))
            parab = 4.0 * air_u * (1.0 - air_u)
            rz = 0.88 - 0.14*w_cr + 0.46*parab - 0.14*w_la
            pit = 0.12 + 0.08*w_cr + 0.10*w_fl + 0.08*w_la
            yaw = 0.14*w_pu - 0.18*w_fl + 0.06*w_la
            rol = -0.08*w_fl
            self._apply(d, [0, 0, rz], yaw, pit, rol, q)
            sole = min(float(d.xpos[self.lfb, 2]), float(d.xpos[self.rfb, 2])) - 0.072
            if sole < 0.0:
                d.qpos[2] -= sole; mujoco.mj_forward(self.m, d)
            vx = 1.45 - 2.90 * u
            def draw_vault(sc, dat, x=vx):
                add_box(sc, [x, 0.0, 0.29], [0.22, 0.95, 0.29], [0.10, 0.82, 0.96, 0.68])
            return [0.0, 0.0, 1.05], 3.05, 146.0, draw_vault

        if move_id == "stairs":
            # Real Lencioni 200Hz optical stairs legs + natural rhythmic opposite-arm swing (ZERO zombie arms!)
            going_up = (u < 0.5)
            key = "stair_up" if going_up else "stair_dn"
            ph = (u * 3.0) % 1.0
            q, rz, pit, rol, yaw = self._sample_blend(
                self.blend[f"q_{key}"], self.blend[f"rz_{key}"],
                self.blend[f"pitch_{key}"], self.blend[f"roll_{key}"], self.blend[f"yaw_{key}"], ph)
            q = q.copy()
            # Drive arms naturally opposite to real thigh swing (`q[25] - q[32]`)!
            leg_diff = float(q[25] - q[32])
            s_arm = np.clip(leg_diff * 0.72, -0.65, 0.65)
            q[11] = -0.18 - s_arm; q[18] = -0.18 + s_arm
            q[12] = 0.08; q[19] = 0.08
            q[14] = -1.15 - 0.25 * max(0.0, s_arm)
            q[21] = -1.15 - 0.25 * max(0.0, -s_arm)
            q[2] = -0.18 * leg_diff; q[5] = -0.18 * leg_diff
            self._apply(d, [0, 0, rz], yaw + 0.16 * leg_diff, pit + (0.08 if going_up else 0.0), rol, q)
            ground_bodies(self.m, d, feet)
            def draw_steps(sc, dat, up=going_up, p=ph):
                sgn = 1.0 if up else -1.0
                for si in range(-2, 4):
                    sx = (si - p) * 0.38
                    sz = (si - p) * 0.16 * sgn - 0.08
                    add_box(sc, [sx, 0.0, sz - 0.20], [0.19, 0.85, 0.20], [0.18, 0.24, 0.34, 0.82])
                    add_box(sc, [sx - 0.18, 0.0, sz], [0.015, 0.85, 0.012], [0.10, 0.92, 1.0, 0.95])
            return [0.0, 0.0, 0.95], 2.85, 146.0, draw_steps

        if move_id == "slide":
            # UNCHARTED / APEX LOW HIP-SKIMMING TACTICAL POWER-SLIDE (ZERO awkward raised waving arm!)
            q_s, rz_s, pit_s, rol_s, yaw_s = sample_clip(self.ual["sprint"], u * 1.8, True)
            w = smoothstep(0.08, 0.24, u) * (1.0 - smoothstep(0.66, 0.88, u))
            w_pop = smoothstep(0.66, 0.86, u) * (1.0 - smoothstep(0.88, 1.00, u))
            q = q_s.copy() * (1.0 - w)
            # Spine curved slightly forward looking downrange + athletic 24 deg torso twist into slide!
            q[0] += w * 0.26; q[3] += w * 0.24; q[6] += w * 0.36; q[9] += w * 0.18
            q[2] += w * (-0.28); q[5] += w * (-0.22); q[8] += w * 0.38
            # Front (left) arm tucked sleekly across ribs/chest for compact aerodynamic profile!
            q[11] += w * (-0.38); q[12] += w * (-0.12); q[13] += w * 0.45; q[14] += w * (-1.68)
            # Trailing (right) arm extended low behind right hip skimming floor for tripod stability!
            q[18] += w * (+0.72); q[19] += w * 0.38; q[21] += w * (-0.28)
            # Left lead leg extended LOW & relaxed (slight natural knee flex, skimming floor, NOT pointing at ceiling!)
            q[25] += w * (-0.42); q[26] += w * 0.05; q[28] += w * 0.28; q[29] += w * 0.32
            # Right trail shin tucked cleanly beneath hip
            q[32] += w * (-0.18); q[33] += w * 0.24; q[34] += w * (-0.55); q[35] += w * 2.15; q[36] += w * 0.45
            # Pop-up knee drive
            q[0] += w_pop * 0.24; q[25] -= w_pop * 0.45; q[28] += w_pop * 0.72
            rz = (1 - w) * rz_s + 0.19 * w + 0.14 * w_pop
            pit = (1 - w) * pit_s + (-1.02) * w + 0.24 * w_pop
            rol = (1 - w) * rol_s + (-0.26) * w
            yaw = (1 - w) * yaw_s + (+0.26) * w
            self._apply(d, [0, 0, rz], yaw, pit, rol, q)
            ground_bodies(self.m, d, [self.lfb, self.rfb, self.pelb, self.rshb], clearance=0.068)
            bx = 1.40 - 2.80 * u
            def draw_bar(sc, dat, x=bx):
                add_box(sc, [x, 0.0, 1.24], [0.16, 1.15, 0.14], [1.0, 0.42, 0.08, 0.78])
            return [0.0, 0.0, 0.68], 2.85, 146.0, draw_bar

        if move_id == "mantle":
            # REAL CC0 `Move_climb_up_1_m.glb` CURVES + FLAT-PALM TOP-OUT PRESS ONTO 1.85m LEDGE!
            # u: 0.0..0.28 hang-grab -> 0.28..0.88 real KinemIQ CC0 climb-up top-out -> 0.88..1.00 proud stand!
            q_c, rz_c, pit_c, rol_c, yaw_c = sample_clip(self.ual["mantle_1m"], max(0.0, min(1.0, (u - 0.16) / 0.80)), False)
            w_h = 1.0 - smoothstep(0.12, 0.30, u)
            q = q_c.copy()
            # During initial hang (u < 0.25), reach overhead to cyan lip; then let real CC0 climb-up press & step over!
            q[11] = (1 - w_h) * q[11] + w_h * (-2.38); q[18] = (1 - w_h) * q[18] + w_h * (-2.32)
            q[14] = (1 - w_h) * q[14] + w_h * (-0.35); q[21] = (1 - w_h) * q[21] + w_h * (-0.42)
            q[12] = (1 - w_h) * q[12] + w_h * 0.14;    q[19] = (1 - w_h) * q[19] + w_h * 0.14
            # Pelvis trajectory smoothly climbs from hang (x=-0.06, z=1.18) -> over lip -> top deck (x=0.68, z=2.76)!
            px = -0.06 * (1 - smoothstep(0.28, 0.85, u)) + 0.68 * smoothstep(0.28, 0.85, u)
            pz = 1.18 * (1 - smoothstep(0.12, 0.86, u)) + 2.74 * smoothstep(0.12, 0.86, u)
            pit = (1 - w_h) * pit_c + w_h * 0.05
            self._apply(d, [px, 0.0, pz], yaw_c * (1 - w_h), pit, rol_c * (1 - w_h), q)
            # Lock hands directly onto the cyan ledge lip during grab & palm-press (u in [0.14..0.68])!
            if 0.14 <= u <= 0.68:
                lip_x = 0.24 + 0.18 * smoothstep(0.40, 0.66, u)
                solve_arms_ik(self.m, d,
                              np.array([lip_x, +0.20, 1.87]), np.array([lip_x, -0.20, 1.87]),
                              np.array([lip_x - 0.26, +0.34, 1.80]), np.array([lip_x - 0.26, -0.34, 1.80]), n_iter=18)
            def draw_ledge(sc, dat):
                add_box(sc, [0.95, 0.0, 0.925], [0.75, 0.95, 0.925], [0.16, 0.22, 0.30, 0.88])
                add_box(sc, [0.22, 0.0, 1.85], [0.04, 0.96, 0.03], [0.10, 0.92, 1.0, 0.98])
            return [0.26, 0.0, max(1.75, pz - 0.05)], 3.65, 146.0, draw_ledge

        if move_id == "climb":
            # ORGANIC ROCK-CLIMBER / UNCHARTED WALL LADDER CLIMB (hip-sway weight transfer + torso twist + rung IK!)
            ph = (u * 2.0) % 1.0
            s = math.sin(2.0 * math.pi * ph)
            c = math.cos(2.0 * math.pi * ph)
            l_up = 0.5 * (1.0 + s); r_up = 0.5 * (1.0 - s)
            q = np.zeros(39)
            q[0] = 0.08; q[3] = 0.08
            q[1] = -0.10 * s; q[4] = -0.08 * s       # organic hip-over-stance-foot lateral sway!
            q[2] = +0.16 * s; q[5] = +0.14 * s       # shoulder turns smoothly into reaching hand!
            q[6] = -0.42; q[9] = -0.26
            q[11] = -1.10 - 1.35 * l_up; q[18] = -1.10 - 1.35 * r_up
            q[12] = 0.16 + 0.12 * r_up;  q[19] = 0.16 + 0.12 * l_up
            q[14] = -1.80 + 1.35 * l_up; q[21] = -1.80 + 1.35 * r_up
            # Knees turn slightly outward like a real climber keeping hips close to wall!
            q[25] = -0.26 - 1.08 * r_up; q[32] = -0.26 - 1.08 * l_up
            q[26] = 0.14 + 0.18 * r_up;  q[33] = 0.14 + 0.18 * l_up
            q[27] = -0.16 * r_up;        q[34] = -0.16 * l_up
            q[28] = 0.42 + 1.42 * r_up;  q[35] = 0.42 + 1.42 * l_up
            q[29] = -0.14 - 0.16 * r_up; q[36] = -0.14 - 0.16 * l_up
            zc = 1.05 + 0.72 * u
            yc = -0.05 * s  # natural weight shift over weighted foot!
            self._apply(d, [-0.02, yc, zc], -0.14 * s, 0.06, -0.06 * s, q)
            def draw_wall(sc, dat):
                add_box(sc, [0.46, 0.0, 1.85], [0.14, 0.95, 1.85], [0.16, 0.20, 0.28, 0.88])
                for rz_r in [0.35, 0.70, 1.05, 1.40, 1.75, 2.10, 2.45, 2.80]:
                    add_cap(sc, [0.30, -0.34, rz_r], [0.30, 0.34, rz_r], 0.024, [1.0, 0.68, 0.12, 0.98])
            return [0.10, 0.0, zc + 0.12], 3.30, 32.0, draw_wall

        if move_id == "rope":
            # ASYMMETRIC HAND-OVER-HAND TARZAN/UNCHARTED ROPE SWING -> SPLIT-STRIDE RELEASE DIVE!
            anchor = np.array([0.0, 0.0, 4.35])
            L = 2.55
            theta = -0.68 + 1.46 * smoothstep(0.0, 0.78, u)
            released = (u >= 0.78)
            q = np.zeros(39)
            if not released:
                pump = smoothstep(0.24, 0.76, u)
                # Graceful arched backswing -> core pike on forward upswing (keep spine aligned straight toward rope grip!)
                q[0] = -0.16 * (1 - pump) + 0.18 * pump
                q[3] = -0.10 * (1 - pump) + 0.12 * pump
                q[2] = -0.10 + 0.20 * pump; q[5] = -0.08 + 0.16 * pump
                q[6] = -0.18; q[9] = -0.10
                # ASYMMETRIC STAGGERED LEGS (left leg leads, right trails -> zero glued twin-knee stiffness!)
                q[25] = +0.42 * (1 - pump) - 1.45 * pump
                q[28] =  1.25 * (1 - pump) + 1.05 * pump
                q[32] = +0.14 * (1 - pump) - 0.78 * pump
                q[35] =  0.75 * (1 - pump) + 1.85 * pump
                q[26] = 0.05; q[33] = 0.08
                q[29] = +0.35; q[36] = +0.35
                # Initial arm guess straight overhead along rope BEFORE exact hand-over-hand rope IK!
                q[11] = -2.72; q[18] = -2.55; q[14] = -0.18; q[21] = -0.35
                grip = anchor + np.array([L * math.sin(theta), 0.0, -L * math.cos(theta)])
                dir_r = (grip - anchor); dir_r /= np.linalg.norm(dir_r)
                # Hang pelvis cleanly 1.06m BELOW grip along the taut rope axis -> shoulders below grip, arms reach straight UP!
                pel = grip + 1.06 * dir_r
                # Align body axis straight up the taut rope (-dir_r) so hands NEVER reach behind head!
                pit = -theta * 0.90
                self._apply(d, pel, 0.08 * (pump - 0.5), pit, 0.04 * math.sin(u * math.pi), q)
                # Lock BOTH hands cleanly stacked hand-over-hand directly on the taut golden rope overhead!
                l_h_t = grip - 0.06 * dir_r
                r_h_t = grip + 0.07 * dir_r
                sh_mid = d.xpos[self.thob]
                solve_arms_ik(self.m, d, l_h_t, r_h_t,
                              l_elb_hint=0.5 * (sh_mid + l_h_t) + np.array([0.12, +0.18, 0.04]),
                              r_elb_hint=0.5 * (sh_mid + r_h_t) + np.array([0.12, -0.18, 0.04]), n_iter=24)
                def draw_rope(sc, dat, anc=anchor, g_pt=grip, dr=dir_r):
                    add_box(sc, anc, [0.16, 0.38, 0.08], [0.15, 0.92, 1.0, 0.95])
                    # Draw taut rope directly through the actual gripped hands!
                    hm = 0.5 * (dat.xpos[self.lhb] + dat.xpos[self.rhb])
                    dr2 = hm - anc; dr2 /= max(float(np.linalg.norm(dr2)), 1e-4)
                    add_cap(sc, anc, hm + 0.42 * dr2, 0.022, [0.98, 0.76, 0.22, 0.98])
                return [float(pel[0]), 0.0, 2.25], 4.50, 146.0, draw_rope
            else:
                # Dynamic one-arm-reaching midair parkour release leap!
                ru = (u - 0.78) / 0.22
                q[0] = 0.16; q[3] = 0.10; q[2] = -0.18; q[6] = -0.14
                q[11] = -1.75 + 0.55 * ru; q[12] = 0.18; q[14] = -0.78
                q[18] = +0.35;             q[19] = 0.32; q[21] = -1.25
                q[25] = -1.25; q[28] = 1.45; q[32] = -0.35; q[35] = 1.65
                th_r = 0.78
                g_r = anchor + np.array([L * math.sin(th_r), 0.0, -L * math.cos(th_r)])
                pel = g_r + np.array([-0.45 + 1.25 * ru, 0.0, -0.58 + 0.42 * ru - 0.55 * ru * ru])
                self._apply(d, pel, 0.14, 0.16, -0.06, q)
                def draw_rel(sc, dat, anc=anchor):
                    add_box(sc, anc, [0.16, 0.38, 0.08], [0.15, 0.92, 1.0, 0.95])
                    end_r = anc + np.array([L * math.sin(0.66), 0.0, -L * math.cos(0.66)])
                    add_cap(sc, anc, end_r, 0.022, [0.98, 0.76, 0.22, 0.82])
                return [float(pel[0]), 0.0, 2.20], 4.50, 146.0, draw_rel

        if move_id == "carbine":
            # TRUE 2-BONE JACOBIAN IK CARBINE HANDLING (M4/MK18) WITH REAL CHEEK WELD, STRAFE, CROUCH, RECOIL & RELOAD!
            # Continuous timeline u: 0.0..0.18 Low-Ready -> 0.18..0.42 ADS + Strafe -> 0.42..0.62 Crouch-ADS -> 0.62..0.78 Fire Recoil -> 0.78..1.00 Reload
            recoil_kick = math.exp(-((u - 0.70) / 0.035) ** 2)
            w_ads = smoothstep(0.12, 0.24, u) * (1.0 - smoothstep(0.76, 0.84, u))
            w_cr  = smoothstep(0.40, 0.50, u) * (1.0 - smoothstep(0.60, 0.68, u))
            w_rel = smoothstep(0.78, 0.86, u)

            q = np.zeros(39)
            # Athletic combat lower body (breathing + strafe step + smooth tactical kneel!)
            step_s = math.sin(u * 6.0 * math.pi) * (1.0 - w_cr) * smoothstep(0.20, 0.28, u) * (1.0 - smoothstep(0.38, 0.45, u))
            q[25] = -0.26 - 1.15 * w_cr - 0.14 * step_s
            q[28] =  0.34 + 1.28 * w_cr + 0.18 * max(0.0, step_s)
            q[29] = -0.10 - 0.12 * w_cr
            q[32] = +0.16 - 0.36 * w_cr + 0.14 * step_s
            q[35] =  0.24 + 1.68 * w_cr + 0.18 * max(0.0, -step_s)
            q[36] = +0.02 + 0.32 * w_cr
            q[26] = 0.11; q[33] = 0.11

            # Bladed combat torso + NATURAL RIGHT-CHEEK WELD (`neck_roll = +0.18`, eyes locked straight down optic!)
            q[0] = 0.10 + 0.08 * w_cr - 0.06 * recoil_kick
            q[3] = 0.08 + 0.06 * w_cr - 0.05 * recoil_kick
            q[2] = -0.26; q[5] = -0.24
            q[6] = 0.10 * w_ads + 0.24 * w_rel
            q[7] = +0.18 * w_ads          # authentic cheek-weld head tilt onto buttstock!
            q[8] = +0.38; q[10] = +0.12
            # Natural arm seed before exact IK
            q[18] = -0.55; q[19] = 0.16; q[21] = -1.75
            q[11] = -1.25; q[12] = -0.40; q[14] = -0.68

            rz = 0.90 - 0.34 * w_cr
            pit = 0.09 + 0.04 * w_cr - 0.05 * recoil_kick
            self._apply(d, [0, 0, rz], 0.0, pit, 0.0, q)
            ground_bodies(self.m, d, feet)

            # Define exact world-space Rifle Stock / Grip / Forend sockets anchored relative to right shoulder pocket!
            p_th = d.xpos[self.thob].copy()
            r_sh_pocket = p_th + np.array([0.04, -0.15, 0.14])
            # Rifle aim pitch: low-ready angled -26 deg down, ADS dead level (+recoil kick), reload tilted +28 deg up!
            aim_p = -0.45 * (1.0 - w_ads - w_rel) + (0.04 + 0.14 * recoil_kick) * w_ads + 0.42 * w_rel
            aim_y = -0.04 * w_ads + 0.35 * w_rel
            rfwd = np.array([math.cos(aim_p)*math.cos(aim_y), math.cos(aim_p)*math.sin(aim_y), math.sin(aim_p)])
            # Exact hand targets on the M4/MK18 receiver!
            stock_pt = r_sh_pocket + np.array([-0.04 * recoil_kick, 0.0, 0.01 * recoil_kick])
            r_grip = stock_pt + 0.25 * rfwd + np.array([0.0, 0.0, -0.05])
            l_fore = stock_pt + 0.56 * rfwd + np.array([0.0, 0.02, -0.02])
            if w_rel > 0.1:
                mag_pt = p_th + np.array([0.18, 0.04, -0.08 + 0.14 * math.sin(min(1.0, (u - 0.78) / 0.22) * math.pi)])
                l_tgt = (1 - w_rel) * l_fore + w_rel * mag_pt
            else:
                l_tgt = l_fore
            solve_arms_ik(self.m, d, l_tgt, r_grip,
                          l_elb_hint=p_th + np.array([0.24, 0.22, -0.12]),
                          r_elb_hint=p_th + np.array([0.04, -0.34, -0.14]), n_iter=24)

            def draw_m4(sc, dat, sp=stock_pt, fd=rfwd, rk=recoil_kick, rel=w_rel):
                # Buttstock + Receiver + Handguard + Suppressor Barrel + Mag + Cyan Holo Sight!
                add_cap(sc, sp, sp + 0.64 * fd, 0.025, [0.22, 0.26, 0.32, 1.0])
                add_cap(sc, sp + 0.64 * fd, sp + 0.86 * fd, 0.013, [0.12, 0.15, 0.20, 1.0])
                # Vertical pistol grip + curved magazine + holo optic
                add_box(sc, sp + 0.25 * fd + np.array([0, 0, -0.07]), [0.020, 0.015, 0.055], [0.14, 0.16, 0.20, 1.0])
                if rel < 0.35:
                    add_box(sc, sp + 0.38 * fd + np.array([0, 0, -0.10]), [0.022, 0.016, 0.075], [0.16, 0.19, 0.24, 1.0])
                else:
                    # Fresh amber mag in left hand!
                    add_box(sc, dat.xpos[self.lhb], [0.022, 0.016, 0.075], [0.95, 0.65, 0.14, 1.0])
                add_box(sc, sp + 0.29 * fd + np.array([0, 0, 0.052]), [0.036, 0.019, 0.024], [0.10, 0.92, 1.0, 1.0])
                if rk > 0.35:
                    add_box(sc, sp + 0.93 * fd, [0.09, 0.06, 0.06], [1.0, 0.82, 0.20, 0.94])
            return [0.10, 0.0, 0.94 - 0.18 * w_cr], 2.55, 146.0, draw_m4

        if move_id == "pistol":
            # TRUE 2-BONE IK MODERN ISOSCELES SIDEARM PISTOL (Low-Ready -> 2H ADS -> Fire Recoil -> Reload)
            rk = math.exp(-((u - 0.58) / 0.045) ** 2)
            w_ads = smoothstep(0.14, 0.26, u) * (1.0 - smoothstep(0.70, 0.80, u))
            w_rel = smoothstep(0.74, 0.84, u)
            q = np.zeros(39)
            q[25] = -0.22; q[28] = 0.28; q[32] = 0.14; q[35] = 0.22; q[26] = 0.10; q[33] = 0.10
            q[0] = 0.08 - 0.04 * rk; q[3] = 0.06 - 0.03 * rk
            q[6] = 0.04 * w_ads + 0.22 * w_rel; q[9] = 0.12 * w_rel
            q[11] = -1.25; q[18] = -1.25; q[14] = -0.58; q[21] = -0.58
            self._apply(d, [0, 0, 0.92], 0.0, 0.08 - 0.03 * rk, 0.0, q)
            ground_bodies(self.m, d, feet)
            p_th = d.xpos[self.thob].copy()
            # Natural Isosceles pistol grip point centered on eye-line (relaxed ~25 deg elbow bend, NOT locked robot straight!)
            p_low = p_th + np.array([0.36, -0.02, -0.14])
            p_aim = p_th + np.array([0.46, -0.01, +0.11 + 0.09 * rk])
            p_wrk = p_th + np.array([0.30, +0.02, +0.02])
            grip_pt = (1 - w_ads - w_rel) * p_low + w_ads * p_aim + w_rel * p_wrk
            if w_rel > 0.15:
                mag_pt = p_th + np.array([0.22, +0.10, -0.14 + 0.14 * math.sin(min(1.0, (u - 0.74)/0.26) * math.pi)])
                l_tgt = (1 - w_rel) * (grip_pt + np.array([0.01, +0.03, -0.01])) + w_rel * mag_pt
            else:
                l_tgt = grip_pt + np.array([0.01, +0.028, -0.008])
            r_tgt = grip_pt + np.array([-0.01, -0.022, 0.0])
            solve_arms_ik(self.m, d, l_tgt, r_tgt,
                          l_elb_hint=p_th + np.array([0.16, +0.26, -0.10]),
                          r_elb_hint=p_th + np.array([0.16, -0.26, -0.10]), n_iter=24)
            def draw_2011(sc, dat, g=grip_pt, kick=rk, rel=w_rel, ads=w_ads):
                pitch_g = -0.35 * (1 - ads - rel) + (0.02 + 0.34 * kick) * ads + 0.25 * rel
                fd = np.array([math.cos(pitch_g), 0.18 * rel, math.sin(pitch_g)])
                fd /= np.linalg.norm(fd)
                add_cap(sc, g - 0.03 * fd, g + 0.21 * fd, 0.019, [0.24, 0.28, 0.34, 1.0])
                add_box(sc, g + np.array([0, 0, -0.045]), [0.017, 0.014, 0.052], [0.14, 0.16, 0.20, 1.0])
                if kick > 0.35:
                    add_box(sc, g + 0.28 * fd, [0.07, 0.05, 0.05], [1.0, 0.82, 0.20, 0.94])
                if rel > 0.35:
                    add_box(sc, dat.xpos[self.lhb], [0.016, 0.013, 0.052], [0.95, 0.65, 0.14, 1.0])
            return [0.10, 0.0, 0.94], 2.55, 146.0, draw_2011

        if move_id == "combat_loco":
            # Athletic Combat-Guard Strafe L/R, Backpedal & Sleek Stealth Crouch-Walk (ZERO goblin hunch / zombie arms!)
            if u < 0.34:
                ph = (u / 0.34 * 1.5) % 1.0
                q, rz, pit, rol, yaw = self._sample_blend(
                    self.blend["q_strafe_l"], self.blend["rz_strafe_l"],
                    self.blend["pitch_strafe_l"], self.blend["roll_strafe_l"], self.blend["yaw_strafe_l"], ph)
                q = q.copy()
                q[11] = -0.58; q[12] = 0.08; q[14] = -1.52
                q[18] = -0.45; q[19] = 0.10; q[21] = -1.48
            elif u < 0.67:
                ph = ((u - 0.34) / 0.33 * 1.5) % 1.0
                q, rz, pit, rol, yaw = self._sample_blend(
                    self.blend["q_back"], self.blend["rz_back"],
                    self.blend["pitch_back"], self.blend["roll_back"], self.blend["yaw_back"], ph)
                q = q.copy()
                q[11] = -0.52; q[12] = 0.10; q[14] = -1.45
                q[18] = -0.48; q[19] = 0.10; q[21] = -1.45
            else:
                ph = ((u - 0.67) / 0.33 * 1.5) % 1.0
                q, rz, pit, rol, yaw = self._sample_blend(
                    self.blend["q_crouch_walk"], self.blend["rz_crouch_walk"],
                    self.blend["pitch_crouch_walk"], self.blend["roll_crouch_walk"], self.blend["yaw_crouch_walk"], ph)
                q = q.copy()
                leg_d = float(q[25] - q[32])
                q[0] = 0.24; q[3] = 0.16; q[6] = -0.22; q[9] = -0.12
                q[11] = -0.42 - 0.35 * leg_d; q[12] = 0.10; q[14] = -1.35
                q[18] = -0.42 + 0.35 * leg_d; q[19] = 0.10; q[21] = -1.35
                pit = 0.18
            self._apply(d, [0, 0, rz], yaw, pit, rol, q)
            ground_bodies(self.m, d, feet)
            return [0.0, 0.0, 0.86], 2.65, 146.0, None

        if move_id == "roll_getup":
            # REAL CC0 UAL1 `Roll` + `Hit_Chest` + KinemIQ `Move_get_up_from_the_ground.glb`!
            if u < 0.38:
                q, rz, pit, rol, yaw = sample_clip(self.ual["roll"], u / 0.38, False)
                self._apply(d, [0, 0, max(rz, 0.32)], yaw, pit, rol, q)
                ground_bodies(self.m, d, [self.lfb, self.rfb, self.pelb, self.lhb, self.rhb, self.thob], clearance=0.08)
            elif u < 0.56:
                q, rz, pit, rol, yaw = sample_clip(self.ual["hit_chest"], (u - 0.38) / 0.18, False)
                self._apply(d, [0, 0, rz], yaw, pit, rol, q)
                ground_bodies(self.m, d, feet)
            else:
                q, rz, pit, rol, yaw = sample_clip(self.ual["getup"], (u - 0.56) / 0.44, False)
                self._apply(d, [0, 0, max(rz, 0.22)], yaw, pit, rol, q)
                ground_bodies(self.m, d, [self.lfb, self.rfb, self.pelb, self.lhb, self.rhb], clearance=0.07)
            return [0.0, 0.0, 0.72], 2.95, 146.0, None


def setup_studio_model() -> tuple[mujoco.MjModel, mujoco.MjvOption]:
    m = mujoco.MjModel.from_xml_path(str(ANAT_XML))
    m.vis.global_.offwidth = 720
    m.vis.global_.offheight = 720
    # Warm clean sculpting studio lighting & sleek anatomical ceramic/titanium aesthetic!
    m.vis.headlight.ambient[:] = [0.42, 0.44, 0.49]
    m.vis.headlight.diffuse[:] = [0.85, 0.84, 0.82]
    m.vis.headlight.specular[:] = [0.35, 0.38, 0.42]
    # Tint sculpted visual body meshes a clean warm studio mannequin ivory-clay so muscle contours pop!
    for gi in range(m.ngeom):
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
            m.geom_rgba[gi] = [0.82, 0.77, 0.72, 1.0]
    opt = mujoco.MjvOption()
    mujoco.mjv_defaultOption(opt)
    # Hide collision capsules (group 3), muscle tendons, AND red attachment site dots so ONLY clean sculpted anatomy shows!
    opt.geomgroup[3] = 0
    opt.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
    opt.sitegroup[:] = 0
    return m, opt


def render_view(renderer, m, d, opt, azim, elev, dist, lookat, prop_fn):
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = dist
    cam.azimuth = azim
    cam.elevation = elev
    renderer.update_scene(d, camera=cam, scene_option=opt)
    if prop_fn is not None:
        prop_fn(renderer.scene, d)
    return renderer.render()


def main():
    m, opt = setup_studio_model()
    ual = build_or_load_ual1_cache(m)
    z = np.load(BLEND_NPZ, allow_pickle=True)
    blend = {k: z[k] for k in z.files}
    moves = NaturalMoveset(m, ual, blend)
    d = mujoco.MjData(m)

    # -------------------------------------------------------------------------
    # 1. RENDER 3 COMPACT HIGH-RES AUDIT CONTACT SHEETS FIRST (~4 SECONDS!)
    # -------------------------------------------------------------------------
    r_sh = mujoco.Renderer(m, height=270, width=320)
    groups = [
        ("v2_natural_1_loco_parkour.png", "Option B V2 Natural (Sculpted Anatomy) - Walk, Sprint, Low-Duck, Split-Stride Jump, Stairs",
         [("Walk", "walk", 0.25), ("Sprint", "sprint", 0.25), ("Low-Duck", "duck", 0.48),
          ("Jump Apex", "jump", 0.50), ("Stairs UP", "stairs", 0.20), ("Stairs DN", "stairs", 0.72)]),
        ("v2_natural_2_traversal.png", "Option B V2 Natural (Sculpted Anatomy) - Power-Slide, Ledge Mantle, Ladder Climb, Rope Swing",
         [("Power-Slide", "slide", 0.42), ("Mantle Press", "mantle", 0.56), ("Mantle Top", "mantle", 0.80),
          ("Ladder Climb", "climb", 0.32), ("Rope Upswing", "rope", 0.64), ("Rope Release", "rope", 0.88)]),
        ("v2_natural_3_weapons_combat.png", "Option B V2 Natural (Sculpted Anatomy) - Carbine ADS/Crouch/Recoil, Pistol ADS, Stealth Crouch, GetUp",
         [("Carbine ADS", "carbine", 0.30), ("Carbine Crouch", "carbine", 0.54), ("Carbine Recoil", "carbine", 0.70),
          ("Pistol ADS", "pistol", 0.38), ("Stealth Crouch", "combat_loco", 0.82), ("Roll / GetUp", "roll_getup", 0.78)]),
    ]
    for fname, title, picks in groups:
        cw, ch, hdr = 320, 270, 36
        sh = Image.new("RGB", (6 * cw, hdr + 2 * ch), (14, 17, 23))
        dr = ImageDraw.Draw(sh)
        dr.text((12, 10), title, fill=(240, 246, 255))
        for idx, (tag, mid, u) in enumerate(picks):
            lk, dist, r2_az, prop_fn = moves.eval_pose(mid, u, d)
            im_s = Image.fromarray(render_view(r_sh, m, d, opt, 90.0, -7.0, dist, lk, prop_fn))
            im_f = Image.fromarray(render_view(r_sh, m, d, opt, r2_az, -12.0, dist, lk, prop_fn))
            x0 = idx * cw
            sh.paste(im_s, (x0, hdr)); sh.paste(im_f, (x0, hdr + ch))
            dr.rectangle([x0 + 4, hdr + 4, x0 + 185, hdr + 24], fill=(10, 12, 18))
            dr.text((x0 + 8, hdr + 7), f"SIDE | {tag}", fill=(85, 245, 255))
            dr.rectangle([x0 + 4, hdr + ch + 4, x0 + 195, hdr + ch + 24], fill=(10, 12, 18))
            dr.text((x0 + 8, hdr + ch + 7), f"3/4 | {tag}", fill=(255, 210, 95))
        outp = OUT_IMG_DIR / fname
        sh.save(outp, optimize=True)
        print(f"Saved {outp.name} ({outp.stat().st_size // 1024} KB)")
    r_sh.close()

    if "--sheets-only" in sys.argv:
        return

    # -------------------------------------------------------------------------
    # 2. RENDER LIVE 30-FPS SPLIT-SCREEN SHOWREEL MP4 (`960x540`, ~31s, fast!)
    # -------------------------------------------------------------------------
    segments = [
        ("walk",        "1/13  NATURAL WALK (100Hz Vicon + 3D Pelvis Yaw & Thorax Counter-Twist)",      2.2),
        ("sprint",      "2/13  OLYMPIC SPRINT (100Hz Vicon + Cheek-to-Hip Arm Drive & Hip Twist)",     2.2),
        ("duck",        "3/13  FORWARD LOW-DUCK SPRINT (Curved Sprinter Dip under 1.34m Beam)",        2.4),
        ("jump",        "4/13  SPLIT-STRIDE PARKOUR HURDLE / VAULT LEAP (Over 0.58m Vault Box)",       2.4),
        ("stairs",      "5/13  STAIRS UP & DOWN (Optical Legs + Rhythmic Opposite-Arm Swing)",         2.6),
        ("slide",       "6/13  TACTICAL POWER-SLIDE (Low Hip-Skim under 1.10m Barrier -> Pop-Up)",     2.4),
        ("mantle",      "7/13  LEDGE MANTLE & TOP-OUT (CC0 Climb-Up + Flat-Palm Lip Press, 1.85m)",    2.6),
        ("climb",       "8/13  VERTICAL WALL / LADDER CLIMBING (Organic Weight-Shift & Twist)",        2.4),
        ("rope",        "9/13  ROPE / GRAPPLE SWINGING (Hand-over-Hand Grip -> Split-Leg Release!)",   2.8),
        ("carbine",     "10/13 TWO-HANDED CARBINE (2-Bone IK, Cheek Weld, Strafe, Crouch, Recoil, Mag)", 3.4),
        ("pistol",      "11/13 SIDEARM PISTOL (2-Bone IK Modern Isosceles ADS, Recoil & Quick Reload)", 2.8),
        ("combat_loco", "12/13 OMNI COMBAT LOCOMOTION (Combat-Guard Strafe, Backpedal, Stealth Crouch)", 2.6),
        ("roll_getup",  "13/13 PARKOUR SAFETY ROLL -> HIT STAGGER -> PHYSICAL KNOCKDOWN GET-UP",       2.8),
    ]

    r_vid = mujoco.Renderer(m, height=490, width=480)
    ff_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x540",
        "-framerate", "30", "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(OUT_MP4),
    ]
    proc = subprocess.Popen(ff_cmd, stdin=subprocess.PIPE)
    total_f = 0
    for mid, title, sec in segments:
        nf = int(round(sec * 30))
        for fi in range(nf):
            u = fi / max(nf - 1, 1)
            lk, dist, r2_az, prop_fn = moves.eval_pose(mid, u, d)
            left_rgb = render_view(r_vid, m, d, opt, 90.0, -7.0, dist, lk, prop_fn)
            right_rgb = render_view(r_vid, m, d, opt, r2_az, -12.0, dist, lk, prop_fn)

            frame = Image.new("RGB", (960, 540), (14, 17, 23))
            frame.paste(Image.fromarray(left_rgb), (0, 50))
            frame.paste(Image.fromarray(right_rgb), (480, 50))
            dr = ImageDraw.Draw(frame)
            dr.rectangle([0, 0, 960, 50], fill=(12, 15, 22))
            dr.line([(480, 50), (480, 540)], fill=(45, 55, 72), width=2)
            dr.text((14, 9), f"OPTION B V2 - NATURAL MOVESET PREVIEW (0 GPU RL MIN) | {title}", fill=(240, 246, 255))
            dr.text((14, 29), "LEFT: True Side Profile (Sculpted Human Anatomy)      RIGHT: Dynamic 3/4 Gameplay View", fill=(90, 235, 255))
            proc.stdin.write(frame.tobytes())
            total_f += 1
    proc.stdin.close()
    proc.wait()
    r_vid.close()
    print(f"Rendered live 30fps preview MP4: {OUT_MP4.name} ({total_f} frames = {total_f/30.0:.1f}s, {OUT_MP4.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
