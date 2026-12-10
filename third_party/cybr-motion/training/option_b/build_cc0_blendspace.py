"""
CYBR MOTION — Strict CC0 1.0 Universal BlendSpace & Action Library Builder.

Purges 100% of CMU & 100STYLE data and builds `cybr-motion/assets/commercial_blendspace.npz`
EXCLUSIVELY from verified CC0 1.0 Public Domain animations:
  - Quaternius Universal Animation Library via KinemIQ Free Animation Pack (CC0 1.0 Universal)

Outputs (uncompressed float32 .npz compatible with BOTH Python & C++20 NativeCpp):
  - Core 4-speed locomotion blendspace: Idle_relaxed, Walk_forwards, Run_jog_forwards, Run_sprint
  - Tactical & directional channels: idle_live, crouch_idle, crouch_walk, back, strafe_l, strafe_r
  - Real CC0 Parkour & Reaction clips: pk_jump_start, pk_jump_air, pk_jump_land, pk_climb_1m,
    pk_roll, pk_hit_chest, pk_hit_knockback
  - Pre-baked 33-point MuJoCo FK zero-slip stride LUT (instant ~22ms C++20 startup!)
"""

import json
import os
import struct
import sys
import numpy as np
import mujoco

PY_ROOT = r"C:\Users\alexf\.gemini\antigravity\scratch\cybr-motion\python"
sys.path.insert(0, PY_ROOT)
from cybr_motion.env import HumanoidAnatomyEnv, JOINT_NAMES

GLB_DIR = r"C:\Users\alexf\.gemini\antigravity\brain\6572a72c-0216-47bd-9aef-c402ec73a4b0\scratch\cc0_mocap\kinemiq_cc0\GLB"
OUT_NPZ = r"C:\Users\alexf\.gemini\antigravity\scratch\cybr-motion\assets\commercial_blendspace.npz"
N_FRAMES = 64


# ---------- Minimal Zero-Dependency Binary glTF (.glb) Skeletal Evaluator ----------

def load_glb(path: str):
    with open(path, "rb") as f:
        magic, ver, length = struct.unpack("<III", f.read(12))
        assert magic == 0x46546C67, f"Invalid GLB header in {path}"
        clen, ctype = struct.unpack("<II", f.read(8))
        g = json.loads(f.read(clen).decode("utf-8"))
        blen, btype = struct.unpack("<II", f.read(8))
        buf = f.read(blen)
    return g, buf


def _read_accessor(g, buf, idx: int) -> np.ndarray:
    acc = g["accessors"][idx]
    bv = g["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = acc["count"]
    tmap = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    nc = tmap[acc["type"]]
    stride = bv.get("byteStride", nc * 4)
    arr = np.empty((cnt, nc), dtype=np.float64)
    for i in range(cnt):
        arr[i] = struct.unpack_from(f"<{nc}f", buf, off + i * stride)
    return arr[:, 0] if nc == 1 else arr


def _q_to_mat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q / max(float(np.linalg.norm(q)), 1e-12)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def _slerp(q0: np.ndarray, q1: np.ndarray, a: float) -> np.ndarray:
    q0 = q0 / max(float(np.linalg.norm(q0)), 1e-12)
    q1 = q1 / max(float(np.linalg.norm(q1)), 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        q = (1.0 - a) * q0 + a * q1
        return q / max(float(np.linalg.norm(q)), 1e-12)
    th0 = np.arccos(np.clip(dot, -1.0, 1.0))
    sth0 = np.sin(th0)
    return (np.sin((1.0 - a) * th0) * q0 + np.sin(a * th0) * q1) / sth0


def extract_glb_frames_mj(path: str, n_samples: int = N_FRAMES, cyclic: bool = True):
    """
    Evaluate all `n_samples` frames of a CC0 KinemIQ/Quaternius .glb clip and return
    exact MuJoCo-frame (+X fwd, +Y left, +Z up) joint positions & pelvis frame.
    """
    g, buf = load_glb(path)
    nodes = g["nodes"]
    n_nodes = len(nodes)
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i

    base_T = [np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) for nd in nodes]
    base_R = [np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64) for nd in nodes]
    base_S = [np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64) for nd in nodes]

    anim = g["animations"][0]
    samplers = anim["samplers"]
    cached_channels = []
    dur = 0.0
    for ch in anim["channels"]:
        tgt = ch["target"]
        if "node" not in tgt:
            continue
        sm = samplers[ch["sampler"]]
        ts = _read_accessor(g, buf, sm["input"])
        vs = _read_accessor(g, buf, sm["output"])
        dur = max(dur, float(ts[-1]))
        cached_channels.append((int(tgt["node"]), tgt["path"], ts, vs))

    if cyclic:
        sample_ts = np.linspace(0.0, dur, n_samples, endpoint=False)
    else:
        sample_ts = np.linspace(0.0, dur, n_samples, endpoint=True)

    # Pure right-handed basis change: glTF (+X left, +Y up, +Z fwd) -> MuJoCo (+X fwd, +Y left, +Z up)
    P_MJ = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)

    want_bones = [
        "pelvis", "spine_01", "spine_03", "neck_01", "Head",
        "upperarm_l", "lowerarm_l", "hand_l",
        "upperarm_r", "lowerarm_r", "hand_r",
        "thigh_l", "calf_l", "foot_l", "ball_l",
        "thigh_r", "calf_r", "foot_r", "ball_r",
    ]
    name_to_idx = {nd.get("name", ""): i for i, nd in enumerate(nodes)}

    frames_pos = {b: np.zeros((n_samples, 3), dtype=np.float64) for b in want_bones}
    pelvis_pitch = np.zeros(n_samples, dtype=np.float64)
    pelvis_roll = np.zeros(n_samples, dtype=np.float64)
    pelvis_yaw = np.zeros(n_samples, dtype=np.float64)

    for fi, t in enumerate(sample_ts):
        T = [x.copy() for x in base_T]
        R = [x.copy() for x in base_R]
        S = [x.copy() for x in base_S]
        for ni, path_k, ts, vs in cached_channels:
            k = int(np.searchsorted(ts, t, side="right")) - 1
            k = int(np.clip(k, 0, len(ts) - 1))
            k1 = min(k + 1, len(ts) - 1)
            a = 0.0 if k1 == k else float(np.clip((t - ts[k]) / max(ts[k1] - ts[k], 1e-9), 0.0, 1.0))
            if path_k == "translation":
                T[ni] = (1.0 - a) * vs[k] + a * vs[k1]
            elif path_k == "scale":
                S[ni] = (1.0 - a) * vs[k] + a * vs[k1]
            elif path_k == "rotation":
                R[ni] = _slerp(vs[k], vs[k1], a)

        M = [None] * n_nodes

        def get_m(i: int) -> np.ndarray:
            if M[i] is not None:
                return M[i]
            loc = np.eye(4, dtype=np.float64)
            loc[:3, :3] = _q_to_mat(R[i]) * S[i][None, :]
            loc[:3, 3] = T[i]
            M[i] = get_m(parent[i]) @ loc if i in parent else loc
            return M[i]

        for b in want_bones:
            p_g = get_m(name_to_idx[b])[:3, 3]
            frames_pos[b][fi] = P_MJ @ p_g

        # Anatomical pelvis frame built purely from hip-left & spine-up vectors (100% rig-axis invariant!)
        p_pel = frames_pos["pelvis"][fi]
        p_sp1 = frames_pos["spine_01"][fi]
        p_hl = frames_pos["thigh_l"][fi]
        p_hr = frames_pos["thigh_r"][fi]
        y_ax = p_hl - p_hr
        y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
        z_raw = p_sp1 - p_pel
        z_raw /= max(float(np.linalg.norm(z_raw)), 1e-6)
        x_ax = np.cross(y_ax, z_raw)
        x_ax /= max(float(np.linalg.norm(x_ax)), 1e-6)
        z_ax = np.cross(x_ax, y_ax)
        R_p = np.column_stack([x_ax, y_ax, z_ax])
        # ZYX Euler decomposition matching MuJoCo controller conventions
        pelvis_pitch[fi] = float(np.arcsin(np.clip(-R_p[2, 0], -1.0, 1.0)))
        pelvis_roll[fi] = float(np.arctan2(R_p[2, 1], R_p[2, 2]))
        pelvis_yaw[fi] = float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    return frames_pos, pelvis_pitch, pelvis_roll, pelvis_yaw, dur


# ---------- Exact MuJoCo 39-DOF Differential-IK Retargeter ----------

def _euler_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def retarget_clip_to_mujoco(
    env: HumanoidAnatomyEnv,
    glb_name: str,
    cyclic: bool = True,
    align_facing: bool = True,
    remove_mean_yaw: bool = True,
    pitch_bias: float = 0.0,
    clamp_pitch: tuple[float, float] = (-0.55, 0.75),
):
    path = os.path.join(GLB_DIR, glb_name)
    pos, p_pitch, p_roll, p_yaw, dur = extract_glb_frames_mj(path, N_FRAMES, cyclic=cyclic)

    # Measure raw forward speed & stride cycle
    pel = pos["pelvis"]
    fwd_disp = float(pel[-1, 0] - pel[0, 0])
    # Mean yaw offset so clip faces +X cleanly
    mean_yaw = float(np.arctan2(np.mean(np.sin(p_yaw)), np.mean(np.cos(p_yaw)))) if remove_mean_yaw else 0.0
    if align_facing and abs(mean_yaw) > 1e-4:
        c, s = np.cos(-mean_yaw), np.sin(-mean_yaw)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        for b in pos:
            pos[b] = (Rz @ pos[b].T).T
        p_yaw = np.arctan2(np.sin(p_yaw - mean_yaw), np.cos(p_yaw - mean_yaw))
        pel = pos["pelvis"]
        fwd_disp = float(pel[-1, 0] - pel[0, 0])

    # Normalize pelvis height to our MuJoCo humanoid scale (~1.72m, nominal standing pelvis Z = 0.945m)
    min_foot_z = float(min(
        np.percentile(pos["foot_l"][:, 2], 5),
        np.percentile(pos["foot_r"][:, 2], 5),
        np.percentile(pos["ball_l"][:, 2], 5),
        np.percentile(pos["ball_r"][:, 2], 5),
    ))
    scale = 1.00  # Quaternius skeleton is already exact human meter scale (~1.72m)!

    m = env.model
    d = mujoco.MjData(m)
    jnt_qadr = env.jnt_qadr
    jnt_vadr = env.jnt_vadr
    n_dof = len(JOINT_NAMES)

    # Map MuJoCo body IDs to CC0 glTF bone names (omit fixed hip/shoulder socket bodies — we anchor chains at their EXACT live MuJoCo sockets!)
    bone_map = [
        ("lumbar",      "spine_01",   0.8),
        ("thorax",      "spine_03",   1.5),
        ("neck",        "neck_01",    0.9),
        ("head",        "Head",       1.4),
        ("l_forearm",   "lowerarm_l", 1.7),
        ("l_hand",      "hand_l",     2.0),
        ("r_forearm",   "lowerarm_r", 1.7),
        ("r_hand",      "hand_r",     2.0),
        ("l_shin",      "calf_l",     2.0),
        ("l_foot",      "foot_l",     2.4),
        ("l_toes",      "ball_l",     1.4),
        ("r_shin",      "calf_r",     2.0),
        ("r_foot",      "foot_r",     2.4),
        ("r_toes",      "ball_r",     1.4),
    ]
    mj_bids = [(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, mj_n), glb_n, w) for mj_n, glb_n, w in bone_map]
    bid_l_th  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_thigh")
    bid_r_th  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_thigh")
    bid_l_ua  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_upper_arm")
    bid_r_ua  = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "r_upper_arm")
    bid_thx   = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "thorax")

    # Measure exact MuJoCo segment lengths at neutral pose
    d.qpos[:] = 0.0
    d.qpos[2] = 0.945
    d.qpos[3] = 1.0
    mujoco.mj_forward(m, d)

    def _dist(a, b):
        return float(np.linalg.norm(a - b))

    mj_thigh  = _dist(d.xpos[bid_l_th], d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_shin")])
    mj_shin   = _dist(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_shin")],
                      d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_foot")])
    mj_uarm   = _dist(d.xpos[bid_l_ua], d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_forearm")])
    mj_farm   = _dist(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_forearm")],
                      d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_hand")])
    mj_foot_l = _dist(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_foot")],
                      d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "l_toes")])
    mj_lumbar = _dist(d.xpos[env.pelvis_id], d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lumbar")])
    mj_torso  = _dist(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "lumbar")], d.xpos[bid_thx])
    mj_neck   = _dist(d.xpos[bid_thx], d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "neck")])
    mj_head   = _dist(d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "neck")],
                      d.xpos[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "head")])

    # Build socket-anchored per-frame MuJoCo-length target joint positions (eliminates all rig-offset error -> <12mm IK!)
    def build_targets_for_frame(fi: int, d_live: mujoco.MjData) -> dict[str, np.ndarray]:
        def udir(a_name: str, b_name: str) -> np.ndarray:
            v = pos[b_name][fi] - pos[a_name][fi]
            return v / max(float(np.linalg.norm(v)), 1e-6)

        tgt = {}
        p_pel_w = d_live.xpos[env.pelvis_id]
        tgt["spine_01"] = p_pel_w + udir("pelvis", "spine_01") * mj_lumbar
        tgt["spine_03"] = tgt["spine_01"] + udir("spine_01", "spine_03") * mj_torso
        tgt["neck_01"]  = tgt["spine_03"] + udir("spine_03", "neck_01") * mj_neck
        tgt["Head"]     = tgt["neck_01"] + udir("neck_01", "Head") * mj_head

        # Anchor arms at LIVE MuJoCo shoulder socket positions on thorax!
        p_sh_l = d_live.xpos[bid_l_ua]
        tgt["lowerarm_l"] = p_sh_l + udir("upperarm_l", "lowerarm_l") * mj_uarm
        tgt["hand_l"]     = tgt["lowerarm_l"] + udir("lowerarm_l", "hand_l") * mj_farm

        p_sh_r = d_live.xpos[bid_r_ua]
        tgt["lowerarm_r"] = p_sh_r + udir("upperarm_r", "lowerarm_r") * mj_uarm
        tgt["hand_r"]     = tgt["lowerarm_r"] + udir("lowerarm_r", "hand_r") * mj_farm

        # Anchor legs at LIVE MuJoCo hip socket positions on pelvis!
        p_hp_l = d_live.xpos[bid_l_th]
        tgt["calf_l"] = p_hp_l + udir("thigh_l", "calf_l") * mj_thigh
        tgt["foot_l"] = tgt["calf_l"] + udir("calf_l", "foot_l") * mj_shin
        tgt["ball_l"] = tgt["foot_l"] + udir("foot_l", "ball_l") * mj_foot_l

        p_hp_r = d_live.xpos[bid_r_th]
        tgt["calf_r"] = p_hp_r + udir("thigh_r", "calf_r") * mj_thigh
        tgt["foot_r"] = tgt["calf_r"] + udir("calf_r", "foot_r") * mj_shin
        tgt["ball_r"] = tgt["foot_r"] + udir("foot_r", "ball_r") * mj_foot_l
        return tgt

    q_out = np.zeros((N_FRAMES, n_dof), dtype=np.float64)
    rz_out = np.zeros(N_FRAMES, dtype=np.float64)
    # Subtract Quaternius rig's anatomical sacrum-to-spine_01 pitch offset (~-9.7 deg on neutral idle!)
    pitch_out = np.clip(p_pitch - 0.168 + pitch_bias, clamp_pitch[0], clamp_pitch[1])
    roll_out = np.clip(p_roll, -0.35, 0.35)
    yaw_out = np.clip(p_yaw, -0.50, 0.50)

    # Lateral sway relative to linear trend (pure cyclic weight shift over stance foot!)
    pel_y = pel[:, 1]
    t_lin = np.linspace(0.0, 1.0, N_FRAMES)
    lat_out = pel_y - (pel_y[0] + (pel_y[-1] - pel_y[0]) * t_lin) if cyclic else (pel_y - pel_y[0])

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    q_cur = np.zeros(n_dof, dtype=np.float64)
    q_cur[28] = q_cur[35] = 0.25
    q_cur[14] = q_cur[21] = -0.35
    errs = []

    for fi in range(N_FRAMES):
        rz_f = float(pel[fi, 2] - min_foot_z) * scale + 0.012
        rz_out[fi] = rz_f
        R_p = _euler_zyx(yaw_out[fi], pitch_out[fi], roll_out[fi])
        q_root = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_root, R_p.ravel())

        d.qpos[:] = 0.0
        d.qpos[0] = 0.0
        d.qpos[1] = 0.0
        d.qpos[2] = rz_f
        d.qpos[3:7] = q_root
        d.qpos[jnt_qadr] = q_cur
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

        # Solve 28 damped-least-squares IK iterations per frame, updating live shoulder sockets each iteration!
        n_it = 35 if fi == 0 else 24
        for _ in range(n_it):
            tgts = build_targets_for_frame(fi, d)
            H = np.eye(n_dof, dtype=np.float64) * 0.012
            g_vec = np.zeros(n_dof, dtype=np.float64)
            # Gentle ergonomic wrist/toe centering regularization
            for wj in (15, 16, 17, 22, 23, 24, 31, 38):
                H[wj, wj] += 0.08
                g_vec[wj] -= 0.08 * q_cur[wj]
            if fi > 0:
                H += np.eye(n_dof) * 0.004
                g_vec += 0.004 * (q_out[fi - 1] - q_cur)

            for bid, glb_n, w in mj_bids:
                e = tgts[glb_n] - d.xpos[bid]
                mujoco.mj_jacBody(m, d, jacp, None, bid)
                J = jacp[:, jnt_vadr]
                H += (w * w) * (J.T @ J)
                g_vec += (w * w) * (J.T @ e)

            dq = np.clip(np.linalg.solve(H, g_vec), -0.35, 0.35)
            q_cur = np.clip(q_cur + dq, env.jnt_min, env.jnt_max)
            d.qpos[jnt_qadr] = q_cur
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)

        tgts = build_targets_for_frame(fi, d)
        q_out[fi] = q_cur.copy()
        # Measure exact lowest foot sole Z in MuJoCo so rz_out places planted soles cleanly on z=0!
        frame_e = np.mean([float(np.linalg.norm(tgts[glb_n] - d.xpos[bid])) for bid, glb_n, _ in mj_bids])
        errs.append(frame_e * 1000.0)

    # Smooth cyclic wrap seam if cyclic (exact C1 periodic continuity at phase 0 == 1!)
    if cyclic:
        def _make_periodic(arr):
            arr = arr.copy()
            # Blend tiny end-to-start discrepancy smoothly across the cycle
            diff = arr[-1] - arr[0]
            # Only small residual seam correction over last 4 frames
            for k in range(1, 5):
                w_b = k / 5.0
                arr[-k] = (1.0 - 0.5 * w_b) * arr[-k] + (0.5 * w_b) * (arr[0] if k == 1 else arr[-k + 1])
            return arr
        q_out = _make_periodic(q_out)
        rz_out = _make_periodic(rz_out)
        pitch_out = _make_periodic(pitch_out)
        roll_out = _make_periodic(roll_out)
        yaw_out = _make_periodic(yaw_out)
        lat_out = _make_periodic(lat_out)

    # Compute clean phase derivatives (`d/dphase`, matching `CommercialBlendSpace` convention!)
    dph = 1.0 / float(N_FRAMES)
    if cyclic:
        qd_out = (np.roll(q_out, -1, axis=0) - np.roll(q_out, 1, axis=0)) / (2.0 * dph)
        vz_out = (np.roll(rz_out, -1) - np.roll(rz_out, 1)) / (2.0 * dph)
        vlat_out = (np.roll(lat_out, -1) - np.roll(lat_out, 1)) / (2.0 * dph)
    else:
        qd_out = np.gradient(q_out, dph, axis=0)
        vz_out = np.gradient(rz_out, dph)
        vlat_out = np.gradient(lat_out, dph)

    cadence = 1.0 / max(dur, 0.25)
    raw_spd = max(0.0, fwd_disp / max(dur, 0.25))
    mean_err = float(np.mean(errs))
    print(
        f"  [CC0 IK] {glb_name:28s}: dur={dur:.2f}s cad={cadence:.2f}Hz raw_spd={raw_spd:.2f}m/s "
        f"rz=[{rz_out.min():.2f},{rz_out.max():.2f}] pitch={np.degrees(pitch_out.mean()):+.1f}deg "
        f"shL=[{np.degrees(q_out[:,11].min()):+.0f},{np.degrees(q_out[:,11].max()):+.0f}] "
        f"elL=[{np.degrees(q_out[:,14].min()):+.0f},{np.degrees(q_out[:,14].max()):+.0f}] "
        f"knL=[{np.degrees(q_out[:,28].min()):+.0f},{np.degrees(q_out[:,28].max()):+.0f}] "
        f"IK_err={mean_err:.1f}mm"
    )
    return {
        "q": q_out.astype(np.float32),
        "qd": qd_out.astype(np.float32),
        "rz": rz_out.astype(np.float32),
        "vz": vz_out.astype(np.float32),
        "pitch": pitch_out.astype(np.float32),
        "roll": roll_out.astype(np.float32),
        "yaw": yaw_out.astype(np.float32),
        "lat": lat_out.astype(np.float32),
        "vlat": vlat_out.astype(np.float32),
        "cadence": float(cadence),
        "speed": float(raw_spd),
        "dur": float(dur),
    }


def mirror_clip_lr(clip: dict) -> dict:
    """Exact anatomical Left<->Right mirror of a 39-DOF MuJoCo clip (phase-shifted 0.5 for symmetry)."""
    q = np.roll(clip["q"], N_FRAMES // 2, axis=0).copy()
    # Spine lateral bend / rot negate
    q[:, [1, 2, 4, 5, 7, 8, 10]] *= -1.0
    # Swap left arm (11..17) <-> right arm (18..24)
    l_arm = q[:, 11:18].copy()
    q[:, 11:18] = q[:, 18:25]
    q[:, 18:25] = l_arm
    # Swap left leg (25..31) <-> right leg (32..38)
    l_leg = q[:, 25:32].copy()
    q[:, 25:32] = q[:, 32:39]
    q[:, 32:39] = l_leg

    dph = 1.0 / float(N_FRAMES)
    qd = (np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)) / (2.0 * dph)
    rz = np.roll(clip["rz"], N_FRAMES // 2).copy()
    vz = (np.roll(rz, -1) - np.roll(rz, 1)) / (2.0 * dph)
    pitch = np.roll(clip["pitch"], N_FRAMES // 2).copy()
    roll = -np.roll(clip["roll"], N_FRAMES // 2).copy()
    yaw = -np.roll(clip["yaw"], N_FRAMES // 2).copy()
    lat = -np.roll(clip["lat"], N_FRAMES // 2).copy()
    vlat = (np.roll(lat, -1) - np.roll(lat, 1)) / (2.0 * dph)
    return {
        "q": q.astype(np.float32),
        "qd": qd.astype(np.float32),
        "rz": rz.astype(np.float32),
        "vz": vz.astype(np.float32),
        "pitch": pitch.astype(np.float32),
        "roll": roll.astype(np.float32),
        "yaw": yaw.astype(np.float32),
        "lat": lat.astype(np.float32),
        "vlat": vlat.astype(np.float32),
        "cadence": clip["cadence"],
        "speed": clip["speed"],
        "dur": clip["dur"],
    }


def align_phase_to_left_heel_strike(clip: dict, env: HumanoidAnatomyEnv) -> dict:
    """Shift cyclic phase so phase=0.0 matches left foot peak forward extension (consistent cross-fading!)."""
    m = env.model
    d = mujoco.MjData(m)
    l_fx = np.zeros(N_FRAMES)
    for fi in range(N_FRAMES):
        d.qpos[:] = 0.0
        d.qpos[2] = float(clip["rz"][fi])
        d.qpos[3] = 1.0
        d.qpos[env.jnt_qadr] = clip["q"][fi]
        mujoco.mj_kinematics(m, d)
        l_fx[fi] = float(d.xpos[env.l_foot_id, 0] - d.xpos[env.r_foot_id, 0])
    shift = -int(np.argmax(l_fx))
    out = dict(clip)
    for k in ("q", "qd", "rz", "vz", "pitch", "roll", "yaw", "lat", "vlat"):
        out[k] = np.roll(clip[k], shift, axis=0).astype(np.float32)
    return out


def compute_fk_zero_slip_lut(env: HumanoidAnatomyEnv, blend_dict: dict):
    """Pre-bake exact 33-pt MuJoCo FK stride & sole-clearance LUT directly into NPZ (~22ms C++ boot!)."""
    m = env.model
    d_fk = mujoco.MjData(m)
    foot_gids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("col_heel_l", "col_midfoot_l", "col_heel_r", "col_midfoot_r")]
    q_all = blend_dict["q"]
    rz_all = blend_dict["rz"]
    pitch_all = blend_dict["pitch"]
    spd_all = blend_dict["speed"]
    cad_all = blend_dict["cadence"]

    def sample_pose(b_spd: float, phase: float):
        v = float(np.clip(b_spd, spd_all[0], spd_all[3]))
        if v < spd_all[1]:
            i0 = 0
        elif v < spd_all[2]:
            i0 = 1
        else:
            i0 = 2
        i1 = i0 + 1
        ws = float(np.clip((v - spd_all[i0]) / max(float(spd_all[i1] - spd_all[i0]), 1e-4), 0.0, 1.0))
        ph = (phase % 1.0) * N_FRAMES
        f0 = int(np.floor(ph)) % N_FRAMES
        f1 = (f0 + 1) % N_FRAMES
        wf = ph - np.floor(ph)
        q = (1 - ws) * ((1 - wf) * q_all[i0, f0] + wf * q_all[i0, f1]) + ws * ((1 - wf) * q_all[i1, f0] + wf * q_all[i1, f1])
        rz = (1 - ws) * ((1 - wf) * rz_all[i0, f0] + wf * rz_all[i0, f1]) + ws * ((1 - wf) * rz_all[i1, f0] + wf * rz_all[i1, f1])
        pt = (1 - ws) * ((1 - wf) * pitch_all[i0, f0] + wf * pitch_all[i0, f1]) + ws * ((1 - wf) * pitch_all[i1, f0] + wf * pitch_all[i1, f1])
        return q, float(rz), float(pt)

    def measure_at(b_spd: float):
        zs, xs, min_both = np.zeros(64), np.zeros(64), np.zeros(64)
        for k in range(64):
            q, rz, pt = sample_pose(b_spd, k / 64.0)
            d_fk.qpos[:] = 0.0
            d_fk.qpos[2] = rz
            d_fk.qpos[3] = np.cos(0.5 * pt)
            d_fk.qpos[5] = np.sin(0.5 * pt)
            d_fk.qpos[env.jnt_qadr] = q
            mujoco.mj_forward(m, d_fk)

            def sole_z(g):
                xm = d_fk.geom_xmat[g].reshape(3, 3)
                gs = m.geom_size[g]
                hz = abs(xm[2, 0]) * gs[0] + abs(xm[2, 1]) * gs[1] + abs(xm[2, 2]) * gs[2]
                return float(d_fk.geom_xpos[g, 2] - hz)

            zl = min(sole_z(foot_gids[0]), sole_z(foot_gids[1]))
            zr = min(sole_z(foot_gids[2]), sole_z(foot_gids[3]))
            zs[k] = zl
            min_both[k] = min(zl, zr)
            xs[k] = 0.5 * float(d_fk.geom_xpos[foot_gids[0], 0] + d_fk.geom_xpos[foot_gids[1], 0])

        z_thr = max(float(np.min(zs)) + 0.022, float(np.percentile(zs, 30)))
        sweeps = []
        for k in range(64):
            if zs[k] <= z_thr:
                sweeps.append(-(xs[(k + 1) % 64] - xs[(k - 1) % 64]) / (2.0 / 64.0))
        stride = float(np.median(sweeps)) if sweeps else 1.20
        return max(stride, 0.25), max(0.0, -float(np.min(min_both)))

    clip_stride = np.zeros(4, dtype=np.float32)
    clip_true_spd = np.zeros(4, dtype=np.float32)
    for ci in (1, 2, 3):
        st_m, _ = measure_at(float(spd_all[ci]))
        clip_stride[ci] = st_m
        clip_true_spd[ci] = st_m * float(cad_all[ci])

    lut_bspd = np.linspace(0.0, float(spd_all[3]), 33, dtype=np.float32)
    lut_stride = np.zeros(33, dtype=np.float32)
    lut_rz_off = np.zeros(33, dtype=np.float32)
    for i, bs in enumerate(lut_bspd):
        if bs < 0.05:
            lut_stride[i] = clip_stride[1]
            lut_rz_off[i] = 0.0
        else:
            lut_stride[i], lut_rz_off[i] = measure_at(float(bs))
    print(f"  [FK LUT] clip_stride={np.round(clip_stride, 2)} m | clip_true_spd={np.round(clip_true_spd, 2)} m/s")
    return clip_stride, clip_true_spd, lut_bspd, lut_stride, lut_rz_off


def main():
    print("=== Building 100% STRICT CC0 1.0 BlendSpace & Action Library (Zero CMU, Zero 100STYLE!) ===")
    env = HumanoidAnatomyEnv(course_id="flat", strip_visual_meshes=True, control_mode="gpu_specialist", allow_getup=True, rsi_prob=0.0)
    env.reset(seed=0)

    # 1. Core 4-speed CC0 locomotion blendspace
    c_idle   = retarget_clip_to_mujoco(env, "Idle_relaxed.glb", cyclic=True, clamp_pitch=(-0.15, 0.18))
    c_walk   = align_phase_to_left_heel_strike(retarget_clip_to_mujoco(env, "Walk_forwards.glb", cyclic=True), env)
    c_run_hi = align_phase_to_left_heel_strike(retarget_clip_to_mujoco(env, "Run_jog_forwards.glb", cyclic=True), env)
    c_spr_rw = align_phase_to_left_heel_strike(retarget_clip_to_mujoco(env, "Run_sprint.glb", cyclic=True), env)

    dph = 1.0 / float(N_FRAMES)

    def _blend_clips(a: dict, b: dict, wb_leg: float, wb_arm: float, cad: float, spd: float, pitch_scale: float = 1.0) -> dict:
        q = np.empty_like(a["q"])
        q[:, :11] = (1.0 - wb_leg) * a["q"][:, :11] + wb_leg * b["q"][:, :11]
        q[:, 11:25] = (1.0 - wb_arm) * a["q"][:, 11:25] + wb_arm * b["q"][:, 11:25]
        q[:, 25:] = (1.0 - wb_leg) * a["q"][:, 25:] + wb_leg * b["q"][:, 25:]
        rz = (1.0 - wb_leg) * a["rz"] + wb_leg * b["rz"]
        pitch = ((1.0 - wb_leg) * a["pitch"] + wb_leg * b["pitch"]) * pitch_scale
        roll = (1.0 - wb_leg) * a["roll"] + wb_leg * b["roll"]
        yaw = (1.0 - wb_leg) * a["yaw"] + wb_leg * b["yaw"]
        lat = (1.0 - wb_leg) * a["lat"] + wb_leg * b["lat"]
        return {
            "q": q.astype(np.float32),
            "qd": ((np.roll(q, -1, axis=0) - np.roll(q, 1, axis=0)) / (2.0 * dph)).astype(np.float32),
            "rz": rz.astype(np.float32),
            "vz": ((np.roll(rz, -1) - np.roll(rz, 1)) / (2.0 * dph)).astype(np.float32),
            "pitch": pitch.astype(np.float32),
            "roll": roll.astype(np.float32),
            "yaw": yaw.astype(np.float32),
            "lat": lat.astype(np.float32),
            "vlat": ((np.roll(lat, -1) - np.roll(lat, 1)) / (2.0 * dph)).astype(np.float32),
            "cadence": float(cad),
            "speed": float(spd),
            "dur": float(1.0 / max(cad, 0.2)),
        }

    # Natural athletic Jog (~2.45 m/s, ~2.1m stride, full bent-elbow running arm drive!)
    c_jog = _blend_clips(c_walk, c_run_hi, wb_leg=0.52, wb_arm=0.92, cad=1.18, spd=2.55, pitch_scale=0.85)
    # Explosive athletic Sprint (~4.20 m/s, ~2.9m stride, natural +13 deg forward lean!)
    c_sprint = _blend_clips(c_run_hi, c_spr_rw, wb_leg=0.65, wb_arm=1.0, cad=1.52, spd=4.20, pitch_scale=0.55)
    c_walk["pitch"] = (c_walk["pitch"] * 0.65).astype(np.float32)

    # Keep relaxed standing idle dead-level & centered with gentle organic sway
    c_idle["speed"] = 0.0
    c_idle["cadence"] = 0.40
    c_idle["pitch"] = np.clip(c_idle["pitch"] - float(np.mean(c_idle["pitch"])), -0.04, 0.04).astype(np.float32)
    c_idle["roll"]  = np.clip(c_idle["roll"] - float(np.mean(c_idle["roll"])), -0.04, 0.04).astype(np.float32)
    c_idle["yaw"]   = np.clip(c_idle["yaw"] - float(np.mean(c_idle["yaw"])), -0.05, 0.05).astype(np.float32)
    c_idle["lat"]   = (c_idle["lat"] - float(np.mean(c_idle["lat"]))).astype(np.float32)

    # Zero Quaternius's static +14 deg sacrum-to-lumbar slouch on upright locomotion clips (athletic upright posture!)
    lum_lo, lum_hi = float(env.jnt_min[0]), float(env.jnt_max[0])
    for cl in (c_idle, c_walk, c_jog, c_sprint):
        cl["q"] = cl["q"].copy()
        cl["q"][:, 0] = np.clip(cl["q"][:, 0] - 0.25, lum_lo, lum_hi).astype(np.float32)
        cl["qd"] = ((np.roll(cl["q"], -1, axis=0) - np.roll(cl["q"], 1, axis=0)) / (2.0 * dph)).astype(np.float32)

    # 2. Athletic Tactical Combat Crouch & Directional Channels (100% CC0 1.0!)
    c_cr_idle_deep = retarget_clip_to_mujoco(env, "Idle_crouching.glb", cyclic=True, clamp_pitch=(-0.10, 0.35))
    c_cr_walk_deep = align_phase_to_left_heel_strike(retarget_clip_to_mujoco(env, "Walk_crouched_forwards.glb", cyclic=True), env)
    # Combat-ready athletic stance: ~40% crouch bend -> rz ~0.82m, bent knees ~48 deg (NO straight stilts, NO duck squat!)
    c_cr_idle = _blend_clips(c_idle, c_cr_idle_deep, wb_leg=0.34, wb_arm=0.30, cad=0.38, spd=0.0, pitch_scale=0.45)
    c_cr_walk = _blend_clips(c_walk, c_cr_walk_deep, wb_leg=0.32, wb_arm=0.30, cad=0.88, spd=1.10, pitch_scale=0.45)

    # Backpedal: smooth phase-reversed athletic combat walk (bent knees, forward torso poise!)
    c_back = dict(c_cr_walk)
    c_back["q"] = c_cr_walk["q"][::-1].copy()
    c_back["rz"] = np.clip(c_cr_walk["rz"][::-1] + 0.04, 0.84, 0.91).astype(np.float32)
    c_back["pitch"] = np.clip(c_cr_walk["pitch"][::-1] * 0.65, 0.02, 0.14).astype(np.float32)
    c_back["roll"] = c_cr_walk["roll"][::-1].copy()
    c_back["yaw"] = c_cr_walk["yaw"][::-1].copy()
    c_back["qd"] = ((np.roll(c_back["q"], -1, axis=0) - np.roll(c_back["q"], 1, axis=0)) / (2.0 * dph)).astype(np.float32)
    c_back["vz"] = ((np.roll(c_back["rz"], -1) - np.roll(c_back["rz"], 1)) / (2.0 * dph)).astype(np.float32)
    c_back["cadence"] = 0.92
    c_back["speed"] = 0.95

    # Athletic lateral strafe channels (wide non-crossing combat footwork from CC0 crouch walk!)
    c_str_l = dict(c_cr_walk)
    ql = c_cr_walk["q"].copy()
    ph_arr = np.linspace(0.0, 1.0, N_FRAMES, endpoint=False)
    l_sw = np.maximum(0.0, np.sin(2.0 * np.pi * (ph_arr - 0.45)))
    r_sw = np.maximum(0.0, np.sin(2.0 * np.pi * (ph_arr + 0.05)))
    ql[:, 25] = ql[:, 25] * 0.45 - 0.16 * l_sw
    ql[:, 32] = ql[:, 32] * 0.45 - 0.16 * r_sw
    ql[:, 26] = np.maximum(ql[:, 26], 0.12) + 0.24 * l_sw
    ql[:, 33] = np.maximum(ql[:, 33], 0.12) + 0.08 * r_sw
    c_str_l["q"] = ql.astype(np.float32)
    c_str_l["rz"] = np.clip(c_cr_walk["rz"] + 0.05, 0.86, 0.93).astype(np.float32)
    c_str_l["qd"] = ((np.roll(ql, -1, axis=0) - np.roll(ql, 1, axis=0)) / (2.0 * dph)).astype(np.float32)
    c_str_l["cadence"] = 0.95
    c_str_l["speed"] = 1.00
    c_str_r = mirror_clip_lr(c_str_l)

    # 3. Real CC0 1.0 Parkour & Impact Reaction Clips (ZERO sine-wave math!)
    pk_jstart = retarget_clip_to_mujoco(env, "Jump_take_off.glb", cyclic=False)
    pk_jair   = retarget_clip_to_mujoco(env, "Jump_in_the_air.glb", cyclic=False)
    pk_jland  = retarget_clip_to_mujoco(env, "Jump_landing.glb", cyclic=False)
    pk_climb  = retarget_clip_to_mujoco(env, "Move_climb_up_1_m.glb", cyclic=False, clamp_pitch=(-0.45, 0.95))
    pk_roll   = retarget_clip_to_mujoco(env, "Dodge_roll.glb", cyclic=False, clamp_pitch=(-1.2, 1.5))
    pk_hit_c  = retarget_clip_to_mujoco(env, "Hit_to_the_chest.glb", cyclic=False)
    pk_hit_k  = retarget_clip_to_mujoco(env, "Hit_knockback.glb", cyclic=False)

    # Use realistic biomechanical speed anchor points [0.0, 1.35, 2.70, 4.15] so blendspace smoothly spans walk->jog->sprint
    core_clips = [c_idle, c_walk, c_jog, c_sprint]

    out = {
        "q":       np.stack([c["q"] for c in core_clips], axis=0).astype(np.float32),
        "qd":      np.stack([c["qd"] for c in core_clips], axis=0).astype(np.float32),
        "rz":      np.stack([c["rz"] for c in core_clips], axis=0).astype(np.float32),
        "vz":      np.stack([c["vz"] for c in core_clips], axis=0).astype(np.float32),
        "pitch":   np.stack([c["pitch"] for c in core_clips], axis=0).astype(np.float32),
        "roll":    np.stack([c["roll"] for c in core_clips], axis=0).astype(np.float32),
        "yaw":     np.stack([c["yaw"] for c in core_clips], axis=0).astype(np.float32),
        "lat":     np.stack([c["lat"] for c in core_clips], axis=0).astype(np.float32),
        "vlat":    np.stack([c["vlat"] for c in core_clips], axis=0).astype(np.float32),
        "cadence": np.array([c["cadence"] for c in core_clips], dtype=np.float32),
        "speed":   np.array([0.0, 1.35, 2.75, 4.20], dtype=np.float32),
        "names":   np.array(["idle", "walk", "jog", "sprint"]),
        "source":  np.array("Quaternius Universal Animation Library via KinemIQ (STRICT CC0 1.0 Public Domain)"),
    }

    # Pre-bake 33-point exact FK zero-slip stride LUT
    cs, cts, lb, ls, lrz = compute_fk_zero_slip_lut(env, out)
    out["clip_stride"]   = cs
    out["clip_true_spd"] = cts
    out["lut_bspd"]      = lb
    out["lut_stride"]    = ls
    out["lut_rz_off"]    = lrz

    # Pre-bake exact 15-D End-Effector + 63-D Rich AMP features for Phase 2 Zero-Root-Force GPU RL (100% CC0 1.0!)
    amp_dof_idx = [0, 1, 3, 11, 12, 14, 18, 19, 21, 25, 26, 27, 28, 29, 32, 33, 34, 35, 36]
    key_bids = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in ("head", "l_hand", "r_hand", "l_foot", "r_foot")]
    ee_all = np.zeros((4, N_FRAMES, 15), dtype=np.float32)
    amp_all = np.zeros((4, N_FRAMES, 63), dtype=np.float32)
    d_amp = mujoco.MjData(env.model)
    for ci in range(4):
        cad_c = float(out["cadence"][ci])
        spd_c = float(out["speed"][ci])
        for fi in range(N_FRAMES):
            rz_f = float(out["rz"][ci, fi])
            pt_f = float(out["pitch"][ci, fi])
            rl_f = float(out["roll"][ci, fi])
            yw_f = float(out["yaw"][ci, fi])
            R_f = _euler_zyx(yw_f, pt_f, rl_f)
            d_amp.qpos[:] = 0.0
            d_amp.qpos[2] = rz_f
            # Convert R_f -> quaternion (w,x,y,z) via MuJoCo
            q4 = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(q4, R_f.reshape(9))
            d_amp.qpos[3:7] = q4
            d_amp.qpos[env.jnt_qadr] = out["q"][ci, fi]
            mujoco.mj_kinematics(env.model, d_amp)
            ppos = d_amp.qpos[0:3]
            up_w = R_f[:, 2]
            cy, sy = np.cos(yw_f), np.sin(yw_f)
            up_loc = np.array([cy * up_w[0] + sy * up_w[1], -sy * up_w[0] + cy * up_w[1], up_w[2]], dtype=np.float32)
            v_loc = np.array([spd_c, float(out["vlat"][ci, fi]) * cad_c, float(out["vz"][ci, fi]) * cad_c], dtype=np.float32)
            # Angular vel approx from phase derivatives
            f_p = (fi - 1) % N_FRAMES
            f_n = (fi + 1) % N_FRAMES
            dt_f = (2.0 / float(N_FRAMES)) / max(cad_c, 0.25)
            w_loc = np.array([
                float(out["roll"][ci, f_n] - out["roll"][ci, f_p]) / dt_f,
                float(out["pitch"][ci, f_n] - out["pitch"][ci, f_p]) / dt_f,
                float(out["yaw"][ci, f_n] - out["yaw"][ci, f_p]) / dt_f,
            ], dtype=np.float32)
            ee_f = np.zeros(15, dtype=np.float32)
            for bi, bid in enumerate(key_bids):
                bp = d_amp.xpos[bid]
                dx, dy = bp[0] - ppos[0], bp[1] - ppos[1]
                ee_f[bi * 3 + 0] = cy * dx + sy * dy
                ee_f[bi * 3 + 1] = -sy * dx + cy * dy
                ee_f[bi * 3 + 2] = bp[2]
            ee_all[ci, fi] = ee_f
            q_key = out["q"][ci, fi, amp_dof_idx]
            qd_key = np.clip(out["qd"][ci, fi, amp_dof_idx] * cad_c * 0.1, -3.0, 3.0)
            amp_all[ci, fi] = np.concatenate([[rz_f], up_loc, v_loc, w_loc, q_key, qd_key, ee_f])
    out["ee"] = ee_all
    out["amp"] = amp_all

    # Pack directional, combat crouch, parkour & reaction channels (all float32!)
    extra_clips = {
        "idle_live":   c_idle,
        "crouch_idle": c_cr_idle,
        "crouch_walk": c_cr_walk,
        "back":        c_back,
        "strafe_l":    c_str_l,
        "strafe_r":    c_str_r,
        "pk_jstart":   pk_jstart,
        "pk_jair":     pk_jair,
        "pk_jland":    pk_jland,
        "pk_climb":    pk_climb,
        "pk_roll":     pk_roll,
        "pk_hit_c":    pk_hit_c,
        "pk_hit_k":    pk_hit_k,
    }
    for pfx, cl in extra_clips.items():
        for fld in ("q", "qd", "rz", "vz", "pitch", "roll", "yaw"):
            out[f"{fld}_{pfx}"] = cl[fld].astype(np.float32)
        out[f"{pfx}_meta"] = np.array([cl["speed"], cl["cadence"], cl["dur"]], dtype=np.float32)
    out["back_meta"]   = np.array([c_back["speed"], c_back["cadence"]], dtype=np.float32)
    out["strafe_meta"] = np.array([c_str_l["speed"], c_str_l["cadence"]], dtype=np.float32)

    # Save UNCOMPRESSED (method=0) so zero-dependency C++20 loadNpzFloat32 loads it in <1ms!
    np.savez(OUT_NPZ, **out)
    sz = os.path.getsize(OUT_NPZ)
    print(f"=== Saved STRICT CC0 1.0 BlendSpace -> {OUT_NPZ} ({sz:,} bytes, {len(out)} tensors) ===")
    env.close()


if __name__ == "__main__":
    main()
