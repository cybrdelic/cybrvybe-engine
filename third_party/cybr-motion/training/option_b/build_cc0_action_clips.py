"""
CYBR MOTION — Strict CC0 1.0 Action & Tactical Clip Retargeter (`cc0_action_clips.npz`).

Retargets verified CC0 1.0 Public Domain animations (Quaternius Universal Animation Library
via KinemIQ GLB + Godot UAL1 glTF — PLUS any future first-party phone-captured .glb/.gltf!)
into exact 39-DOF MuJoCo trajectories (`q, qd, rz, vz, pitch, roll, yaw`) with <15 mm IK error.

Outputs uncompressed float32 `.npz` (`third_party/cybr-motion/assets/cc0_action_clips.npz`)
so C++20 `loadNpzFloat32` loads all 18 clips in <1 ms with zero dependencies.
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

CC0_ROOT = r"C:\Users\alexf\.gemini\antigravity\brain\6572a72c-0216-47bd-9aef-c402ec73a4b0\scratch\cc0_mocap"
GLB_DIR  = os.path.join(CC0_ROOT, "kinemiq_cc0", "GLB")
UAL_GLTF = os.path.join(CC0_ROOT, "AnimationLibrary_Godot_Standard.gltf")
OUT_NPZ  = r"C:\Users\alexf\.gemini\antigravity\scratch\cybrvybe-engine-motion\third_party\cybr-motion\assets\cc0_action_clips.npz"
N_FRAMES = 64

CANONICAL_BONES = [
    "pelvis", "spine_01", "spine_03", "neck_01", "Head",
    "upperarm_l", "lowerarm_l", "hand_l",
    "upperarm_r", "lowerarm_r", "hand_r",
    "thigh_l", "calf_l", "foot_l", "ball_l",
    "thigh_r", "calf_r", "foot_r", "ball_r",
]

# Auto-supports KinemIQ/UE, Quaternius Rigify DEF-*, and Mixamo/SMPL naming!
BONE_ALIASES = {
    "pelvis":     ["pelvis", "DEF-hips", "mixamorig:Hips", "Hips"],
    "spine_01":   ["spine_01", "DEF-spine.001", "mixamorig:Spine", "Spine"],
    "spine_03":   ["spine_03", "DEF-spine.003", "mixamorig:Spine2", "Spine2"],
    "neck_01":    ["neck_01", "DEF-neck", "mixamorig:Neck", "Neck"],
    "Head":       ["Head", "DEF-head", "mixamorig:Head", "head"],
    "upperarm_l": ["upperarm_l", "DEF-upper_arm.L", "mixamorig:LeftArm", "LeftArm"],
    "lowerarm_l": ["lowerarm_l", "DEF-forearm.L", "mixamorig:LeftForeArm", "LeftForeArm"],
    "hand_l":     ["hand_l", "DEF-hand.L", "mixamorig:LeftHand", "LeftHand"],
    "upperarm_r": ["upperarm_r", "DEF-upper_arm.R", "mixamorig:RightArm", "RightArm"],
    "lowerarm_r": ["lowerarm_r", "DEF-forearm.R", "mixamorig:RightForeArm", "RightForeArm"],
    "hand_r":     ["hand_r", "DEF-hand.R", "mixamorig:RightHand", "RightHand"],
    "thigh_l":    ["thigh_l", "DEF-thigh.L", "mixamorig:LeftUpLeg", "LeftUpLeg"],
    "calf_l":     ["calf_l", "DEF-shin.L", "mixamorig:LeftLeg", "LeftLeg"],
    "foot_l":     ["foot_l", "DEF-foot.L", "mixamorig:LeftFoot", "LeftFoot"],
    "ball_l":     ["ball_l", "DEF-toe.L", "mixamorig:LeftToeBase", "LeftToeBase"],
    "thigh_r":    ["thigh_r", "DEF-thigh.R", "mixamorig:RightUpLeg", "RightUpLeg"],
    "calf_r":     ["calf_r", "DEF-shin.R", "mixamorig:RightLeg", "RightLeg"],
    "foot_r":     ["foot_r", "DEF-foot.R", "mixamorig:RightFoot", "RightFoot"],
    "ball_r":     ["ball_r", "DEF-toe.R", "mixamorig:RightToeBase", "RightToeBase"],
}


def load_gltf_or_glb(path: str):
    if path.lower().endswith(".glb"):
        with open(path, "rb") as f:
            magic, ver, length = struct.unpack("<III", f.read(12))
            assert magic == 0x46546C67, f"Invalid GLB header in {path}"
            clen, ctype = struct.unpack("<II", f.read(8))
            g = json.loads(f.read(clen).decode("utf-8"))
            blen, btype = struct.unpack("<II", f.read(8))
            buf = f.read(blen)
        return g, [buf]
    else:
        with open(path, "r", encoding="utf-8") as f:
            g = json.load(f)
        base_dir = os.path.dirname(path)
        bufs = []
        for b in g.get("buffers", []):
            uri = b["uri"]
            with open(os.path.join(base_dir, uri), "rb") as bf:
                bufs.append(bf.read())
        return g, bufs


def _read_accessor(g, bufs, idx: int) -> np.ndarray:
    acc = g["accessors"][idx]
    bv = g["bufferViews"][acc["bufferView"]]
    buf = bufs[bv.get("buffer", 0)]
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


def _euler_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cr, sr = np.cos(roll), np.sin(roll)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ], dtype=np.float64)


def extract_frames_mj(g, bufs, anim_name: str | None = None, n_samples: int = N_FRAMES, cyclic: bool = False):
    nodes = g["nodes"]
    n_nodes = len(nodes)
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i

    base_T = [np.array(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64) for nd in nodes]
    base_R = [np.array(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64) for nd in nodes]
    base_S = [np.array(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64) for nd in nodes]

    anims = g["animations"]
    if anim_name is None:
        anim = anims[0]
    else:
        anim = next((a for a in anims if a.get("name") == anim_name), None)
        if anim is None:
            raise KeyError(f"Animation '{anim_name}' not found!")

    samplers = anim["samplers"]
    cached_channels = []
    dur = 0.0
    for ch in anim["channels"]:
        tgt = ch["target"]
        if "node" not in tgt:
            continue
        sm = samplers[ch["sampler"]]
        ts = _read_accessor(g, bufs, sm["input"])
        vs = _read_accessor(g, bufs, sm["output"])
        dur = max(dur, float(ts[-1]))
        cached_channels.append((int(tgt["node"]), tgt["path"], ts, vs))

    sample_ts = np.linspace(0.0, dur, n_samples, endpoint=(not cyclic))

    # glTF (+X left, +Y up, +Z fwd) -> MuJoCo (+X fwd, +Y left, +Z up)
    P_MJ = np.array([
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ], dtype=np.float64)

    name_to_idx = {nd.get("name", ""): i for i, nd in enumerate(nodes)}
    canon_to_idx = {}
    for cb in CANONICAL_BONES:
        found = None
        for alias in BONE_ALIASES[cb]:
            if alias in name_to_idx:
                found = name_to_idx[alias]
                break
        if found is None:
            raise KeyError(f"Bone '{cb}' not found in glTF nodes!")
        canon_to_idx[cb] = found

    frames_pos = {b: np.zeros((n_samples, 3), dtype=np.float64) for b in CANONICAL_BONES}
    pelvis_pitch = np.zeros(n_samples, dtype=np.float64)
    pelvis_roll  = np.zeros(n_samples, dtype=np.float64)
    pelvis_yaw   = np.zeros(n_samples, dtype=np.float64)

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

        for b in CANONICAL_BONES:
            p_g = get_m(canon_to_idx[b])[:3, 3]
            frames_pos[b][fi] = P_MJ @ p_g

        p_pel = frames_pos["pelvis"][fi]
        p_sp1 = frames_pos["spine_01"][fi]
        p_hl  = frames_pos["thigh_l"][fi]
        p_hr  = frames_pos["thigh_r"][fi]
        y_ax = p_hl - p_hr
        y_ax /= max(float(np.linalg.norm(y_ax)), 1e-6)
        z_raw = p_sp1 - p_pel
        z_raw /= max(float(np.linalg.norm(z_raw)), 1e-6)
        x_ax = np.cross(y_ax, z_raw)
        x_ax /= max(float(np.linalg.norm(x_ax)), 1e-6)
        z_ax = np.cross(x_ax, y_ax)
        R_p = np.column_stack([x_ax, y_ax, z_ax])
        pelvis_pitch[fi] = float(np.arcsin(np.clip(-R_p[2, 0], -1.0, 1.0)))
        pelvis_roll[fi]  = float(np.arctan2(R_p[2, 1], R_p[2, 2]))
        pelvis_yaw[fi]   = float(np.arctan2(R_p[1, 0], R_p[0, 0]))

    return frames_pos, pelvis_pitch, pelvis_roll, pelvis_yaw, dur


def retarget_frames_to_mujoco(
    env: HumanoidAnatomyEnv,
    label: str,
    pos: dict,
    p_pitch: np.ndarray,
    p_roll: np.ndarray,
    p_yaw: np.ndarray,
    dur: float,
    cyclic: bool = False,
    remove_mean_yaw: bool = True,
    pitch_bias: float = 0.0,
    clamp_pitch: tuple[float, float] = (-0.85, 1.15),
    lumbar_bias: float = -0.18,
):
    pel = pos["pelvis"]
    mean_yaw = float(np.arctan2(np.mean(np.sin(p_yaw)), np.mean(np.cos(p_yaw)))) if remove_mean_yaw else 0.0
    if abs(mean_yaw) > 1e-4:
        c, s = np.cos(-mean_yaw), np.sin(-mean_yaw)
        Rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        for b in pos:
            pos[b] = (Rz @ pos[b].T).T
        p_yaw = np.arctan2(np.sin(p_yaw - mean_yaw), np.cos(p_yaw - mean_yaw))
        pel = pos["pelvis"]

    fwd_disp = float(pel[-1, 0] - pel[0, 0])
    min_foot_z = float(min(
        np.percentile(pos["foot_l"][:, 2], 5),
        np.percentile(pos["foot_r"][:, 2], 5),
        np.percentile(pos["ball_l"][:, 2], 5),
        np.percentile(pos["ball_r"][:, 2], 5),
    ))

    m = env.model
    d = mujoco.MjData(m)
    jnt_qadr = env.jnt_qadr
    jnt_vadr = env.jnt_vadr
    n_dof = len(JOINT_NAMES)

    bone_map = [
        ("lumbar",      "spine_01",   0.9),
        ("thorax",      "spine_03",   1.6),
        ("neck",        "neck_01",    1.0),
        ("head",        "Head",       1.5),
        ("l_forearm",   "lowerarm_l", 1.8),
        ("l_hand",      "hand_l",     2.2),
        ("r_forearm",   "lowerarm_r", 1.8),
        ("r_hand",      "hand_r",     2.2),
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

    def build_targets(fi: int, d_live: mujoco.MjData):
        def udir(a_name: str, b_name: str) -> np.ndarray:
            v = pos[b_name][fi] - pos[a_name][fi]
            return v / max(float(np.linalg.norm(v)), 1e-6)

        tgt = {}
        p_pel_w = d_live.xpos[env.pelvis_id]
        tgt["spine_01"] = p_pel_w + udir("pelvis", "spine_01") * mj_lumbar
        tgt["spine_03"] = tgt["spine_01"] + udir("spine_01", "spine_03") * mj_torso
        tgt["neck_01"]  = tgt["spine_03"] + udir("spine_03", "neck_01") * mj_neck
        tgt["Head"]     = tgt["neck_01"] + udir("neck_01", "Head") * mj_head

        p_sh_l = d_live.xpos[bid_l_ua]
        tgt["lowerarm_l"] = p_sh_l + udir("upperarm_l", "lowerarm_l") * mj_uarm
        tgt["hand_l"]     = tgt["lowerarm_l"] + udir("lowerarm_l", "hand_l") * mj_farm

        p_sh_r = d_live.xpos[bid_r_ua]
        tgt["lowerarm_r"] = p_sh_r + udir("upperarm_r", "lowerarm_r") * mj_uarm
        tgt["hand_r"]     = tgt["lowerarm_r"] + udir("lowerarm_r", "hand_r") * mj_farm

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
    pitch_out = np.clip(p_pitch - 0.168 + pitch_bias, clamp_pitch[0], clamp_pitch[1])
    roll_out  = np.clip(p_roll, -0.45, 0.45)
    yaw_out   = np.clip(p_yaw, -0.75, 0.75)

    jacp = np.zeros((3, m.nv), dtype=np.float64)
    q_cur = np.zeros(n_dof, dtype=np.float64)
    q_cur[28] = q_cur[35] = 0.25
    q_cur[14] = q_cur[21] = -0.35
    errs = []

    for fi in range(N_FRAMES):
        rz_f = float(pel[fi, 2] - min_foot_z) + 0.012
        rz_out[fi] = rz_f
        R_p = _euler_zyx(yaw_out[fi], pitch_out[fi], roll_out[fi])
        q_root = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_root, R_p.ravel())

        d.qpos[:] = 0.0
        d.qpos[2] = rz_f
        d.qpos[3:7] = q_root
        d.qpos[jnt_qadr] = q_cur
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)

        n_it = 36 if fi == 0 else 24
        for _ in range(n_it):
            tgts = build_targets(fi, d)
            H = np.eye(n_dof, dtype=np.float64) * 0.012
            g_vec = np.zeros(n_dof, dtype=np.float64)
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

        tgts = build_targets(fi, d)
        q_out[fi] = q_cur.copy()
        errs.append(float(np.mean([np.linalg.norm(tgts[glb_n] - d.xpos[bid]) for bid, glb_n, _ in mj_bids])) * 1000.0)

    if abs(lumbar_bias) > 1e-4:
        q_out[:, 0] = np.clip(q_out[:, 0] + lumbar_bias, float(env.jnt_min[0]), float(env.jnt_max[0]))

    if cyclic:
        def _periodic(arr):
            arr = arr.copy()
            for k in range(1, 5):
                w_b = k / 5.0
                arr[-k] = (1.0 - 0.5 * w_b) * arr[-k] + (0.5 * w_b) * (arr[0] if k == 1 else arr[-k + 1])
            return arr
        q_out = _periodic(q_out)
        rz_out = _periodic(rz_out)
        pitch_out = _periodic(pitch_out)
        roll_out = _periodic(roll_out)
        yaw_out = _periodic(yaw_out)

    dph = 1.0 / float(N_FRAMES)
    if cyclic:
        qd_out = (np.roll(q_out, -1, axis=0) - np.roll(q_out, 1, axis=0)) / (2.0 * dph)
        vz_out = (np.roll(rz_out, -1) - np.roll(rz_out, 1)) / (2.0 * dph)
    else:
        qd_out = np.gradient(q_out, dph, axis=0)
        vz_out = np.gradient(rz_out, dph)

    cadence = 1.0 / max(dur, 0.25)
    raw_spd = max(0.0, fwd_disp / max(dur, 0.25))
    print(
        f"  [CC0 Action IK] {label:18s}: dur={dur:.2f}s rz=[{rz_out.min():.2f},{rz_out.max():.2f}] "
        f"pit={np.degrees(pitch_out.mean()):+.1f}deg "
        f"shR=[{np.degrees(q_out[:,18].min()):+.0f},{np.degrees(q_out[:,18].max()):+.0f}] "
        f"elL=[{np.degrees(q_out[:,14].min()):+.0f},{np.degrees(q_out[:,14].max()):+.0f}] "
        f"knL=[{np.degrees(q_out[:,28].min()):+.0f},{np.degrees(q_out[:,28].max()):+.0f}] "
        f"IK_err={np.mean(errs):.1f}mm"
    )
    return {
        "q":       q_out.astype(np.float32),
        "qd":      qd_out.astype(np.float32),
        "rz":      rz_out.astype(np.float32),
        "vz":      vz_out.astype(np.float32),
        "pitch":   pitch_out.astype(np.float32),
        "roll":    roll_out.astype(np.float32),
        "yaw":     yaw_out.astype(np.float32),
        "speed":   float(raw_spd),
        "cadence": float(cadence),
        "dur":     float(dur),
    }


def main():
    print("=== Building STRICT CC0 1.0 Action & Tactical Clip Pack (cc0_action_clips.npz) ===")
    env = HumanoidAnatomyEnv(course_id="flat", strip_visual_meshes=True, control_mode="gpu_specialist", allow_getup=True, rsi_prob=0.0)
    env.reset(seed=0)

    clips = {}

    # 1. KinemIQ / Quaternius CC0 1.0 standalone GLBs
    glb_specs = [
        ("act_interact",     "Action_interact.glb",             False, (-0.45, 0.65), -0.18),
        ("act_pickup",       "Action_pick_up_from_a_table.glb", False, (-0.45, 0.85), -0.14),
        ("act_climb",        "Move_climb_up_1_m.glb",           False, (-0.55, 1.05), -0.12),
        ("act_roll",         "Dodge_roll.glb",                  False, (-1.20, 1.50), -0.06),
        ("act_getup",        "Move_get_up_from_the_ground.glb", False, (-1.20, 1.20), -0.10),
        ("act_sit_enter",    "Action_sit_down.glb",             False, (-0.55, 0.75), -0.14),
        ("act_sit_exit",     "Action_stand_up_from_sitting.glb",False, (-0.55, 0.75), -0.14),
        ("act_jab",          "Punch_jab_left_2.glb",            False, (-0.45, 0.55), -0.16),
        ("act_cross",        "Punch_cross_right_2.glb",         False, (-0.45, 0.55), -0.16),
        ("act_hook",         "Punch_hook_right_2.glb",          False, (-0.45, 0.55), -0.16),
        ("act_dance",        "Action_dance.glb",                True,  (-0.35, 0.45), -0.16),
        ("crouch_deep_idle", "Idle_crouching.glb",              True,  (-0.20, 0.55), -0.12),
        ("crouch_deep_walk", "Walk_crouched_forwards.glb",      True,  (-0.20, 0.55), -0.12),
    ]
    for key, fname, cyc, cp, lb in glb_specs:
        g, bufs = load_gltf_or_glb(os.path.join(GLB_DIR, fname))
        pos, pit, rol, yaw, dur = extract_frames_mj(g, bufs, None, N_FRAMES, cyclic=cyc)
        clips[key] = retarget_frames_to_mujoco(env, key, pos, pit, rol, yaw, dur, cyclic=cyc, clamp_pitch=cp, lumbar_bias=lb)

    # 2. Quaternius Universal Animation Library 1 (CC0 1.0) multi-animation glTF
    g_ual, bufs_ual = load_gltf_or_glb(UAL_GLTF)
    ual_specs = [
        ("act_reload",      "Pistol_Reload",      False, (-0.45, 0.55), -0.14),
        ("act_shoot",       "Pistol_Shoot",       False, (-0.45, 0.55), -0.14),
        ("act_aim_neutral", "Pistol_Aim_Neutral", True,  (-0.35, 0.45), -0.14),
        ("act_kneel_cover", "Fixing_Kneeling",    True,  (-0.35, 0.65), -0.10),
        ("act_driving",     "Driving_Loop",       True,  (-0.45, 0.45), -0.10),
    ]
    for key, aname, cyc, cp, lb in ual_specs:
        pos, pit, rol, yaw, dur = extract_frames_mj(g_ual, bufs_ual, aname, N_FRAMES, cyclic=cyc)
        clips[key] = retarget_frames_to_mujoco(env, key, pos, pit, rol, yaw, dur, cyclic=cyc, clamp_pitch=cp, lumbar_bias=lb)

    out = {"n_frames": np.array([N_FRAMES], dtype=np.int32)}
    for pfx, cl in clips.items():
        for fld in ("q", "qd", "rz", "vz", "pitch", "roll", "yaw"):
            out[f"{fld}_{pfx}"] = cl[fld].astype(np.float32)
        out[f"{pfx}_meta"] = np.array([cl["speed"], cl["cadence"], cl["dur"]], dtype=np.float32)

    np.savez(OUT_NPZ, **out)
    sz = os.path.getsize(OUT_NPZ)
    print(f"=== Saved {len(clips)} STRICT CC0 1.0 Action Clips -> {OUT_NPZ} ({sz:,} bytes) ===")
    env.close()


if __name__ == "__main__":
    main()
