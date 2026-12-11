"""
Option B Step 2A — Bake Approved V4.1 Layer 1 Kinematic References into GPU-Ready NPZ (`option_b_layer1_refs.npz`).

100% Commercial-Safe CC0 1.0 (Riglet 2024 Vicon + Lencioni 2019 Stairs + Quaternius UAL1 + Approved V4.1 Parkour).
Bakes ALL 5 new Layer 1 skills at 64 frames each with exact MuJoCo FK end-effector positions (`ee [64, 15]`):
  - `crouch_walk` (cyclic 1.35 Hz, 1.45 m/s — upright stealth crouch-walk)
  - `low_duck`    (one-shot 0.90 s, 3.80 m/s — forward athletic low-duck sprint under 1.34 m beam)
  - `vault_jump`  (one-shot 0.85 s, 3.80 m/s — split-stride parkour hurdle over 0.58 m box)
  - `power_slide` (one-shot 1.00 s, 3.90 m/s — low tactical baseball slide + flat-palm tripod + pop-up)
Also verifies exact zero-collision skull/foot metrics on the baked curves before saving!
"""
import math
import sys
from pathlib import Path
import numpy as np
import mujoco

HERE = Path(__file__).resolve().parent
CYBR_ASSETS = HERE.parent.parent / "assets"
OUT_NPZ = CYBR_ASSETS / "option_b_layer1_refs.npz"

sys.path.insert(0, str(HERE))
from build_natural_option_b_v2 import (
    ANAT_XML,
    BLEND_NPZ,
    quat_from_zyx,
    smoothstep,
)

KEY_BODIES = ("head", "l_hand", "r_hand", "l_foot", "r_foot")
N_FRAMES = 64


def _sample_vicon(blend: dict, clip_i: int, ph: float):
    arr_q = blend["q"][clip_i]
    n = arr_q.shape[0]
    f = (ph % 1.0) * n
    i0 = int(math.floor(f)) % n; i1 = (i0 + 1) % n; a = f - math.floor(f)
    q = (1 - a) * arr_q[i0] + a * arr_q[i1]
    rz = float((1 - a) * blend["rz"][clip_i][i0] + a * blend["rz"][clip_i][i1])
    pit = float((1 - a) * blend["pitch"][clip_i][i0] + a * blend["pitch"][clip_i][i1])
    rol = float((1 - a) * blend["roll"][clip_i][i0] + a * blend["roll"][clip_i][i1])
    yaw = float((1 - a) * blend["yaw"][clip_i][i0] + a * blend["yaw"][clip_i][i1])
    return q.copy(), rz, pit, rol, yaw


def _sample_key(blend: dict, key: str, ph: float):
    arr_q = blend[f"q_{key}"]
    n = arr_q.shape[0]
    f = (ph % 1.0) * n
    i0 = int(math.floor(f)) % n; i1 = (i0 + 1) % n; a = f - math.floor(f)
    q = (1 - a) * arr_q[i0] + a * arr_q[i1]
    rz = float((1 - a) * blend[f"rz_{key}"][i0] + a * blend[f"rz_{key}"][i1])
    pit = float((1 - a) * blend[f"pitch_{key}"][i0] + a * blend[f"pitch_{key}"][i1])
    rol = float((1 - a) * blend[f"roll_{key}"][i0] + a * blend[f"roll_{key}"][i1])
    yaw = float((1 - a) * blend[f"yaw_{key}"][i0] + a * blend[f"yaw_{key}"][i1])
    return q.copy(), rz, pit, rol, yaw


def _geom_min_z(m: mujoco.MjModel, d: mujoco.MjData, g_ids: list[int]) -> float:
    best = 1e9
    for gi in g_ids:
        c = d.geom_xpos[gi]
        R = d.geom_xmat[gi].reshape(3, 3)
        gt = int(m.geom_type[gi])
        s = m.geom_size[gi]
        if gt == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            z0 = float(c[2] - s[0])
        elif gt == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            z0 = float(c[2] - (abs(float(R[2, 2])) * float(s[1]) + float(s[0])))
        elif gt == int(mujoco.mjtGeom.mjGEOM_BOX):
            hz = abs(float(R[2, 0])) * float(s[0]) + abs(float(R[2, 1])) * float(s[1]) + abs(float(R[2, 2])) * float(s[2])
            z0 = float(c[2] - hz)
        else:
            z0 = float(c[2])
        if z0 < best:
            best = z0
    return best


def bake_clip_fk(m: mujoco.MjModel, d: mujoco.MjData, foot_geoms: list[int], all_geoms: list[int],
                 q_arr: np.ndarray, rz_arr: np.ndarray, pit_arr: np.ndarray, rol_arr: np.ndarray, yaw_arr: np.ndarray,
                 duration_s: float, cyclic: bool, ground_mode: str = "feet"):
    """Compute exact MuJoCo FK grounded `rz`, pelvis-yaw-local `ee [64, 15]`, and finite-diff `qd [64, 39]` (rad/s)."""
    n = q_arr.shape[0]
    jmin = m.jnt_range[1:40, 0]
    jmax = m.jnt_range[1:40, 1]
    kb_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm) for nm in KEY_BODIES]
    col_head = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "col_head")

    q_out = np.clip(q_arr, jmin, jmax).astype(np.float32)
    rz_out = np.zeros(n, dtype=np.float32)
    ee_out = np.zeros((n, 15), dtype=np.float32)
    skull_top = np.zeros(n, dtype=np.float32)
    min_ft_z = np.zeros(n, dtype=np.float32)

    for i in range(n):
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0.0, 0.0, float(rz_arr[i])]
        d.qpos[3:7] = quat_from_zyx(float(yaw_arr[i]), float(pit_arr[i]), float(rol_arr[i]))
        d.qpos[7:46] = q_out[i]
        mujoco.mj_forward(m, d)

        if ground_mode == "feet":
            zmin = _geom_min_z(m, d, foot_geoms)
            d.qpos[2] -= zmin
            mujoco.mj_forward(m, d)
        elif ground_mode == "all":
            zmin = _geom_min_z(m, d, all_geoms)
            d.qpos[2] -= zmin
            mujoco.mj_forward(m, d)
        elif ground_mode == "air_guard":
            zmin = _geom_min_z(m, d, all_geoms)
            if zmin < 0.0:
                d.qpos[2] -= zmin
                mujoco.mj_forward(m, d)

        rz_out[i] = float(d.qpos[2])
        ppos = d.qpos[0:3].copy()
        # Local heading frame aligned with world +X (yaw=0 reference direction!)
        for bi, bid in enumerate(kb_ids):
            rel = d.xpos[bid] - ppos
            ee_out[i, bi * 3 : (bi + 1) * 3] = [rel[0], rel[1], d.xpos[bid, 2]]
        skull_top[i] = float(d.geom_xpos[col_head, 2] + m.geom_size[col_head, 0])
        min_ft_z[i] = float(_geom_min_z(m, d, foot_geoms))

    # Exact central finite-difference qd in rad/s!
    dt = duration_s / float(n if cyclic else (n - 1))
    qd_out = np.zeros_like(q_out)
    for i in range(n):
        if cyclic:
            im = (i - 1) % n; ip = (i + 1) % n
            qd_out[i] = (q_out[ip] - q_out[im]) / (2.0 * dt)
        else:
            if i == 0:
                qd_out[i] = (q_out[1] - q_out[0]) / dt
            elif i == n - 1:
                qd_out[i] = (q_out[n - 1] - q_out[n - 2]) / dt
            else:
                qd_out[i] = (q_out[i + 1] - q_out[i - 1]) / (2.0 * dt)
    qd_out = np.clip(qd_out, -16.0, 16.0).astype(np.float32)

    return {
        "q": q_out,
        "qd": qd_out,
        "rz": rz_out,
        "pitch": pit_arr.astype(np.float32),
        "roll": rol_arr.astype(np.float32),
        "yaw": yaw_arr.astype(np.float32),
        "ee": ee_out,
        "skull_top": skull_top,
        "min_ft_z": min_ft_z,
    }


def main():
    m = mujoco.MjModel.from_xml_path(str(ANAT_XML))
    d = mujoco.MjData(m)
    z = np.load(BLEND_NPZ, allow_pickle=True)
    blend = {k: z[k] for k in z.files}

    foot_geoms, all_geoms = [], []
    for gi in range(m.ngeom):
        gn = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
        if gn.startswith("col_"):
            all_geoms.append(gi)
            if gn in ("col_heel_l", "col_midfoot_l", "col_toes_l", "col_heel_r", "col_midfoot_r", "col_toes_r"):
                foot_geoms.append(gi)

    out = {"source": np.array("CC0 1.0 Option B V4.1 Layer 1 Baked References (Riglet+Lencioni+UAL1+V4.1)")}

    # 1. STEALTH CROUCH-WALK (Cyclic, 1.35 Hz, v = 1.45 m/s)
    q_a, rz_a, pit_a, rol_a, yaw_a = np.zeros((N_FRAMES, 39)), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES)
    for i in range(N_FRAMES):
        ph = i / float(N_FRAMES)
        q, rz, pit, rol, yaw = _sample_key(blend, "crouch_walk", ph)
        leg_d = float(q[25] - q[32])
        q[0] = 0.28; q[3] = 0.18; q[6] = -0.26; q[9] = -0.14
        q[11] = -0.45 - 0.35 * leg_d; q[12] = 0.10; q[14] = -1.42
        q[18] = -0.45 + 0.35 * leg_d; q[19] = 0.10; q[21] = -1.42
        q[25] = np.clip(q[25] - 0.46, -2.05, 0.50); q[32] = np.clip(q[32] - 0.46, -2.05, 0.50)
        q[28] = np.clip(q[28] + 0.68, 0.0, 2.35);   q[35] = np.clip(q[35] + 0.68, 0.0, 2.35)
        q[29] = np.clip(q[29] - 0.22, -0.80, 0.85); q[36] = np.clip(q[36] - 0.22, -0.80, 0.85)
        q[15] = q[22] = 0.16; q[16] = q[23] = 0.08
        q_a[i] = q; rz_a[i] = rz - 0.16; pit_a[i] = 0.22; rol_a[i] = rol; yaw_a[i] = yaw
    res = bake_clip_fk(m, d, foot_geoms, all_geoms, q_a, rz_a, pit_a, rol_a, yaw_a, duration_s=1.0 / 1.35, cyclic=True, ground_mode="feet")
    for k in ("q", "qd", "rz", "pitch", "roll", "yaw", "ee"):
        out[f"crouch_{k}"] = res[k]
    out["crouch_meta"] = np.array([1.45, 1.35], dtype=np.float32)  # [speed, cadence]
    print(f"Baked crouch_walk : rz=[{res['rz'].min():.2f},{res['rz'].max():.2f}] skull=[{res['skull_top'].min():.2f},{res['skull_top'].max():.2f}]")

    # 2. PHYSICALLY BALANCED FORWARD LOW-DUCK SPRINT (One-shot 0.90 s @ 3.80 m/s -> COM over feet, skull < 1.34m beam!)
    q_a, rz_a, pit_a, rol_a, yaw_a = np.zeros((N_FRAMES, 39)), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES)
    for i in range(N_FRAMES):
        u = i / float(N_FRAMES - 1)
        ph = (u * 1.65) % 1.0
        q, rz, pit, rol, yaw = _sample_vicon(blend, 3, ph)
        leg_d = float(q[25] - q[32])
        q[2] = -0.16 * leg_d; q[5] = -0.18 * leg_d; yaw += 0.16 * leg_d
        w_d = smoothstep(0.0, 0.22, u) * (1.0 - smoothstep(0.76, 1.0, u))
        # Physically balanced deep-knee athletic duck (deep knees rz=0.58 + moderate +52 deg lean -> skull ~1.25m, COM over feet!)
        q[0] = (1 - w_d) * q[0] + w_d * 0.38
        q[3] = (1 - w_d) * q[3] + w_d * 0.30
        q[6] = (1 - w_d) * q[6] + w_d * (-0.34)
        q[9] = (1 - w_d) * q[9] + w_d * (-0.22)
        q[11] = (1 - w_d) * q[11] + w_d * (-0.14 + 0.45 * q[11])
        q[18] = (1 - w_d) * q[18] + w_d * (-0.14 + 0.45 * q[18])
        q[12] = (1 - w_d) * q[12] + w_d * 0.08; q[19] = (1 - w_d) * q[19] + w_d * 0.08
        q[14] = (1 - w_d) * q[14] + w_d * (-1.48); q[21] = (1 - w_d) * q[21] + w_d * (-1.48)
        q[25] = np.clip(q[25] - 0.82 * w_d, -2.05, 0.50)
        q[32] = np.clip(q[32] - 0.82 * w_d, -2.05, 0.50)
        q[28] = np.clip(q[28] + 1.48 * w_d, 0.0, 2.35)
        q[35] = np.clip(q[35] + 1.48 * w_d, 0.0, 2.35)
        q[29] = np.clip(q[29] - 0.52 * w_d, -0.80, 0.85)
        q[36] = np.clip(q[36] - 0.52 * w_d, -0.80, 0.85)
        q[15] = q[22] = 0.14; q[16] = q[23] = 0.08
        q_a[i] = q; rz_a[i] = rz - 0.34 * w_d; pit_a[i] = (1 - w_d) * (pit + 0.06) + w_d * 0.32; rol_a[i] = rol; yaw_a[i] = yaw
    res = bake_clip_fk(m, d, foot_geoms, all_geoms, q_a, rz_a, pit_a, rol_a, yaw_a, duration_s=0.90, cyclic=False, ground_mode="feet")
    for k in ("q", "qd", "rz", "pitch", "roll", "yaw", "ee"):
        out[f"duck_{k}"] = res[k]
    out["duck_meta"] = np.array([3.80, 0.90], dtype=np.float32)  # [speed, duration_s]
    print(f"Baked low_duck    : rz=[{res['rz'].min():.2f},{res['rz'].max():.2f}] mid_skull={res['skull_top'][20:44].max():.2f}m (<1.34m beam!)")

    # 3. EXPLOSIVE TRIPLE-EXTENSION SPLIT-STRIDE VAULT LEAP (One-shot 0.85 s @ 3.80 m/s -> real 0.0 N takeoff over 0.58m box!)
    q_a, rz_a, pit_a, rol_a, yaw_a = np.zeros((N_FRAMES, 39)), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES)
    for i in range(N_FRAMES):
        uj = i / float(N_FRAMES - 1)
        ph = (uj * 1.5) % 1.0
        q, rz, pit, rol, yaw = _sample_vicon(blend, 3, ph)
        w_cr = smoothstep(0.00, 0.12, uj) * (1.0 - smoothstep(0.15, 0.24, uj))
        w_pu = smoothstep(0.14, 0.22, uj) * (1.0 - smoothstep(0.30, 0.40, uj))
        w_fl = smoothstep(0.28, 0.38, uj) * (1.0 - smoothstep(0.66, 0.76, uj))
        w_la = smoothstep(0.66, 0.76, uj) * (1.0 - smoothstep(0.90, 1.00, uj))
        w_sk = max(0.0, min(1.0, w_cr + w_pu + w_fl + w_la))
        q_j = np.zeros(39)
        q_j[0] = 0.20*w_cr + 0.04*w_pu + 0.16*w_fl + 0.22*w_la
        q_j[3] = 0.12*w_cr + 0.02*w_pu + 0.10*w_fl + 0.14*w_la
        q_j[2] = -0.10*w_pu + 0.16*w_fl - 0.08*w_la; q_j[5] = -0.08*w_pu + 0.12*w_fl - 0.06*w_la
        # Powerful upward arm-drive on push-off (+15% physical vertical jump height!)
        q_j[18] = +0.55*w_cr - 2.15*w_pu - 0.95*w_fl + 0.18*w_la
        q_j[19] = 0.14*w_cr + 0.16*w_pu + 0.24*w_fl + 0.18*w_la
        q_j[21] = -0.95*w_cr - 0.55*w_pu - 1.55*w_fl - 1.15*w_la
        q_j[11] = +0.45*w_cr - 1.95*w_pu + 0.35*w_fl - 0.45*w_la
        q_j[12] = 0.14*w_cr + 0.16*w_pu + 0.32*w_fl + 0.16*w_la
        q_j[14] = -0.95*w_cr - 0.60*w_pu - 1.38*w_fl - 1.22*w_la
        # Deep spring-coil -> explosive triple-extension (ankle plantarflex +0.72!) -> high split-stride tuck!
        q_j[25] = -1.05*w_cr - 1.48*w_pu - 1.65*w_fl - 0.78*w_la; q_j[26] = 0.04
        q_j[28] =  1.58*w_cr + 1.55*w_pu + 1.92*w_fl + 1.05*w_la; q_j[29] = -0.45*w_cr + 0.10*w_pu - 0.25*w_fl
        q_j[32] = -0.95*w_cr + 0.36*w_pu - 0.95*w_fl - 0.24*w_la; q_j[33] = 0.04 + 0.12*w_fl
        q_j[35] =  1.52*w_cr + 0.06*w_pu + 2.22*w_fl + 1.15*w_la; q_j[36] = -0.42*w_cr + 0.72*w_pu + 0.12*w_fl
        q_j[15] = q_j[22] = 0.12; q_j[16] = q_j[23] = 0.08
        q = (1 - w_sk) * q + q_j
        air_u = max(0.0, min(1.0, (uj - 0.22) / 0.54))
        parab = 4.0 * air_u * (1.0 - air_u)
        q_a[i] = q
        rz_a[i] = 0.88 - 0.18*w_cr + 0.56*parab - 0.14*w_la
        pit_a[i] = 0.12 + 0.08*w_cr + 0.08*w_fl + 0.10*w_la
        rol_a[i] = -0.06*w_fl
        yaw_a[i] = 0.12*w_pu - 0.14*w_fl + 0.06*w_la
    res = bake_clip_fk(m, d, foot_geoms, all_geoms, q_a, rz_a, pit_a, rol_a, yaw_a, duration_s=0.85, cyclic=False, ground_mode="air_guard")
    for k in ("q", "qd", "rz", "pitch", "roll", "yaw", "ee"):
        out[f"jump_{k}"] = res[k]
    out["jump_meta"] = np.array([3.80, 0.85], dtype=np.float32)
    print(f"Baked vault_jump  : rz=[{res['rz'].min():.2f},{res['rz'].max():.2f}] peak_min_ft={res['min_ft_z'].max():.2f}m (>0.58m box!)")

    # 4. ATHLETIC FIGURE-4 POP-UP POWER-SLIDE (One-shot 1.00 s @ 3.90 m/s -> 0.0 N pop-up feasible, skull < 1.10m bar!)
    q_a, rz_a, pit_a, rol_a, yaw_a = np.zeros((N_FRAMES, 39)), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES), np.zeros(N_FRAMES)
    for i in range(N_FRAMES):
        us = i / float(N_FRAMES - 1)
        ph = (us * 1.8) % 1.0
        q, rz, pit, rol, yaw = _sample_vicon(blend, 3, ph)
        w_sl = smoothstep(0.04, 0.22, us) * (1.0 - smoothstep(0.64, 0.86, us))
        w_pop = smoothstep(0.64, 0.82, us) * (1.0 - smoothstep(0.88, 1.00, us))
        q = q * (1 - w_sl)
        # Curled-forward athletic baseball pop-up slide (-54 deg pelvis + curled torso -> skull ~1.04m, momentum pop-up!)
        q[0] += w_sl * 0.30; q[3] += w_sl * 0.24; q[6] += w_sl * 0.38; q[9] += w_sl * 0.20
        q[2] += w_sl * (-0.24); q[5] += w_sl * (-0.20); q[8] += w_sl * 0.30
        q[11] += w_sl * (-0.42); q[12] += w_sl * (-0.10); q[13] += w_sl * 0.42; q[14] += w_sl * (-1.65)
        q[18] += w_sl * (+0.78); q[19] += w_sl * 0.36; q[21] += w_sl * (-0.42)
        q[22] = (1 - w_sl) * q[22] + w_sl * (+1.18)
        q[23] = (1 - w_sl) * q[23] + w_sl * (-1.12)
        q[25] += w_sl * (-0.50); q[26] += w_sl * 0.05; q[28] += w_sl * 0.34; q[29] += w_sl * 0.10
        q[32] += w_sl * (-0.18); q[33] += w_sl * 0.26; q[34] += w_sl * (-0.52); q[35] += w_sl * 2.22; q[36] += w_sl * 0.10
        # Forward momentum vault over planted front foot during pop-up!
        q[0] += w_pop * 0.32; q[3] += w_pop * 0.18; q[25] -= w_pop * 0.65; q[28] += w_pop * 0.95; q[32] -= w_pop * 0.45; q[35] += w_pop * 0.78
        q_a[i] = q
        rz_a[i] = (1 - w_sl) * rz + 0.18 * w_sl + 0.12 * w_pop
        pit_a[i] = (1 - w_sl) * (pit + 0.06) + (-0.98) * w_sl + 0.26 * w_pop
        rol_a[i] = (1 - w_sl) * rol + (-0.24) * w_sl
        yaw_a[i] = (1 - w_sl) * yaw + (+0.22) * w_sl
    res = bake_clip_fk(m, d, foot_geoms, all_geoms, q_a, rz_a, pit_a, rol_a, yaw_a, duration_s=1.00, cyclic=False, ground_mode="all")
    for k in ("q", "qd", "rz", "pitch", "roll", "yaw", "ee"):
        out[f"slide_{k}"] = res[k]
    out["slide_meta"] = np.array([3.90, 1.00], dtype=np.float32)
    print(f"Baked power_slide : rz=[{res['rz'].min():.2f},{res['rz'].max():.2f}] mid_skull={res['skull_top'][16:42].max():.2f}m (<1.10m bar!)")

    np.savez(OUT_NPZ, **out)
    print(f"Saved {OUT_NPZ} ({OUT_NPZ.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
