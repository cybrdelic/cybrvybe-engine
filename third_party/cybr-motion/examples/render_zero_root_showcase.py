"""
CYBR MOTION — Phase 2 V2 HD Showcase Renderer: True Zero-Root-Force (`0.0 N / 0.0 Nm`) Strict CC0 1.0 Neural Policy.

Transfers `assets/cc0_zero_root_policy.npz` (192-D Terrain + 360-Deg Omni + Physical Stairs + Weapon Overlay)
zero-shot into the full 76-Muscle MuJoCo 3.3.7 Studio (`HumanoidAnatomyEnv`, 100% Pure NumPy, ZERO PyTorch!):
  - Chapter 1: Flat Idle -> Walk -> Banked Jog -> Sprint -> Lateral Strafe L/R -> Backpedal -> 180 Pivot -> Shove!
  - Chapter 2: Real Physical 17cm x 34cm Staircase Ascent & Descent (`up1..up6 -> 1.02m deck -> dn1..dn5`) at 0.0 N / 0.0 Nm!
  - Chapter 3: Zero-Root Armed `CYBR-MK18` Rifle Tactical Walk, Strafe & Full-Auto Recoil (0.0 N / 0.0 Nm combat legs!)
"""

import argparse
import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw

PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, PY_ROOT)

from cybr_motion import (
    HumanoidAnatomyEnv,
    WeaponCommand,
    WeaponController,
    WeaponStance,
    make_weapon_xml_injector,
)
from cybr_motion.zero_root_policy import ZeroRootCC0Controller


def _draw_hud(img_arr: np.ndarray, t: float, chap: str, line1: str, line2: str, line3: str, frac: int = 0) -> np.ndarray:
    im = Image.fromarray(img_arr)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle([18, 16, 780, 128], radius=10, fill=(10, 14, 22, 206), outline=(70, 235, 175, 190), width=1)
    dr.text((32, 26), f"CYBR MOTION Phase 2 V2  |  {chap}  |  t = {t:5.2f}s", fill=(105, 245, 195, 255))
    dr.text((32, 50), line1, fill=(255, 242, 185, 255))
    dr.text((32, 74), line2, fill=(225, 235, 248, 255))
    dr.text((32, 98), line3, fill=(165, 245, 185, 255) if frac == 0 else (255, 110, 110, 255))
    return np.asarray(im)


def _save_contact_sheet(frames: list[np.ndarray], indices: list[int], out_path: str):
    tw, th = 400, 225
    sheet = Image.new("RGB", (tw * 4, th * 4))
    for i, idx in enumerate(indices[:16]):
        fr = frames[min(idx, len(frames) - 1)]
        tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(tile, ((i % 4) * tw, (i // 4) * th))
    sheet.save(out_path)


def _choreo_flat_omni(k: int) -> tuple[float, float, float, str]:
    t = k * 0.02
    if t < 0.8:
        return 0.0, 0.0, 0.0, "ZERO-ROOT IDLE BALANCE"
    if t < 2.2:
        return 1.25, 0.0, 0.0, "NATURAL OPTICAL WALK"
    if t < 3.6:
        return 1.95, 0.0, 0.0, "ATHLETIC CC0 JOG"
    if t < 4.9:
        return 2.65, 0.0, 0.0, "ATHLETIC CC0 SPRINT"
    if t < 6.4:
        return 1.25, 0.0, 0.0, "135N SHOVE RECOVERY (0N PELVIS)" if 5.35 <= t <= 6.15 else "POST-SPRINT WALK"
    if t < 8.0:
        return 0.0, 0.80, 0.0, "360 OMNI: LATERAL STRAFE LEFT"
    if t < 9.6:
        return 0.0, -0.80, 0.0, "360 OMNI: LATERAL STRAFE RIGHT"
    if t < 11.2:
        return -0.75, 0.0, 0.0, "360 OMNI: ATHLETIC BACKPEDAL"
    if t < 13.0:
        return 0.0, 0.0, 1.10, "360 OMNI: TURN-IN-PLACE PIVOT"
    return 0.0, 0.0, 0.0, "CALM IDLE STOP"


def render_zero_root(out_mp4: str, sheet1: str, sheet2: str, sheet3: str | None = None, width: int = 1280, height: int = 720):
    all_frames: list[np.ndarray] = []
    t_glob = 0.0

    # ---- CHAPTER 1: Flat Walk/Jog/Sprint + 360-Deg Omni (Strafe L/R, Backpedal, Pivot) + Shove (0.0 N / 0.0 Nm!) ----
    env1 = HumanoidAnatomyEnv(
        course_id="flat",
        strip_visual_meshes=False,
        control_mode="gpu_specialist",
        allow_getup=False,
        rsi_prob=0.0,
        fracture_enabled=True,
    )
    env1.reset(seed=0)
    ctrl1 = ZeroRootCC0Controller(env1)
    ctrl1.reset_state(yaw=0.0, init_pose=True)
    env1.model.vis.global_.offwidth = max(int(env1.model.vis.global_.offwidth), width)
    env1.model.vis.global_.offheight = max(int(env1.model.vis.global_.offheight), height)
    r1 = mujoco.Renderer(env1.model, height=height, width=width)

    cam1 = mujoco.MjvCamera()
    cam1.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam1.distance = 3.25
    cam1.elevation = -12.0
    cam1.azimuth = 122.0
    look1 = env1.data.xpos[env1.pelvis_id].copy()

    n1 = 700  # 14.0s
    c1_surv = 0
    c1_max_spd = 0.0
    for k in range(n1):
        t = k * 0.02
        vx, vy, wz, lbl = _choreo_flat_omni(k)
        # Apply 135 N lateral shove cleanly perpendicular to live heading during steady walk
        if 270 <= k < 273:
            R_p1 = env1.data.xmat[env1.pelvis_id].reshape(3, 3)
            lat_w = R_p1[:, 1]
            push_f = np.array([135.0 * lat_w[0], 135.0 * lat_w[1], 10.0], dtype=np.float64)
        else:
            push_f = np.zeros(3)
        tel = ctrl1.step(v_tgt=vx, vy_tgt=vy, wz_tgt=wz, push_body=env1.thorax_id, push_f=push_f, base_lbl=lbl)
        if float(tel["pz"]) > 0.55 and float(tel["up_z"]) > 0.55:
            c1_surv += 1
        c1_max_spd = max(c1_max_spd, float(tel["spd"]))

        p_now = env1.data.xpos[env1.pelvis_id].copy()
        p_now[2] = max(0.78, p_now[2])
        look1 += 0.14 * (p_now - look1)
        cam1.lookat[:] = look1
        cam1.azimuth = 118.0 + 16.0 * np.sin(0.28 * t)
        r1.update_scene(env1.data, camera=cam1)
        rgb = r1.render()
        rgb = _draw_hud(
            rgb, t_glob, "CH1: FLAT + 360 OMNI (0.0 N / 0.0 Nm)",
            f"PHASE: {lbl}   |   Pelvis Force: 0.0 N / 0.0 Nm",
            f"Cmd: vx={vx:+4.2f} vy={vy:+4.2f} wz={wz:+4.2f}   |   Actual Spd: {tel['spd']:4.2f} m/s   |   Pelvis Z: {tel['pz']:4.2f} m",
            f"GRF: {tel['grf_n']:5.0f} N   |   76-Muscle Share: {tel['mus_share']*100:4.1f}%   |   Peak Stress: {tel['pk_stress']:.2f}   |   Fractures: {tel['frac']}",
            int(tel["frac"]),
        )
        all_frames.append(rgb)
        t_glob += 0.02
    c1_frac = int(tel["frac"])
    r1.close()
    env1.close()
    print(f"[ZR-V2 CH1 Flat+Omni] survived={c1_surv}/{n1} ({100*c1_surv/n1:.1f}%) | max_spd={c1_max_spd:.2f} m/s | frac={c1_frac}")

    # ---- CHAPTER 2: Real Physical 17cm x 34cm Staircase Ascent & Descent (0.0 N / 0.0 Nm!) ----
    env2 = HumanoidAnatomyEnv(
        course_id="stair_parkour_gauntlet",
        strip_visual_meshes=False,
        control_mode="gpu_specialist",
        allow_getup=False,
        rsi_prob=0.0,
        fracture_enabled=True,
    )
    env2.reset(seed=0)
    ctrl2 = ZeroRootCC0Controller(env2)
    ctrl2.reset_state(x=0.80, y=0.0, yaw=0.0, init_pose=True)
    env2.model.vis.global_.offwidth = max(int(env2.model.vis.global_.offwidth), width)
    env2.model.vis.global_.offheight = max(int(env2.model.vis.global_.offheight), height)
    r2 = mujoco.Renderer(env2.model, height=height, width=width)

    cam2 = mujoco.MjvCamera()
    cam2.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam2.distance = 3.50
    cam2.elevation = -13.0
    cam2.azimuth = 112.0
    look2 = env2.data.xpos[env2.pelvis_id].copy()

    n2 = 650  # 13.0s full continuous physical staircase climb + deck + descent at 0.0 N / 0.0 Nm!
    c2_surv = 0
    c2_max_z = 0.0
    for k in range(n2):
        x = float(env2.data.qpos[0])
        if x < 5.8:
            vx = 0.95
            lbl = "ZERO-ROOT STAIR ASCENT (LENCIONI CC0)" if x < 3.6 else "ZERO-ROOT UPPER DECK WALK"
        elif x < 8.6:
            vx = 0.78
            lbl = "ZERO-ROOT STAIR DESCENT (LENCIONI CC0)"
        else:
            vx = 0.0
            lbl = "ZERO-ROOT STAIR FINISH"
        tel = ctrl2.step(v_tgt=vx, wz_tgt=0.0, base_lbl=lbl)
        z_rel = float(tel["pz"]) - float(tel.get("z_ground", 0.0))
        if z_rel > 0.50 and float(tel["up_z"]) > 0.55:
            c2_surv += 1
        c2_max_z = max(c2_max_z, float(tel["pz"]))

        p_now = env2.data.xpos[env2.pelvis_id].copy()
        p_now[0] += 0.35
        look2 += 0.14 * (p_now - look2)
        cam2.lookat[:] = look2
        cam2.azimuth = 108.0 + 10.0 * np.sin(0.35 * (k * 0.02))
        r2.update_scene(env2.data, camera=cam2)
        rgb = r2.render()
        rgb = _draw_hud(
            rgb, t_glob, "CH2: PHYSICAL STAIRS (0.0 N / 0.0 Nm)",
            f"PHASE: {lbl}   |   Pelvis Force: 0.0 N / 0.0 Nm",
            f"Pos X: {x:5.2f} m   |   Ground Z: {tel['z_ground']:4.2f} m   |   Pelvis Z: {tel['pz']:4.2f} m   |   Spd: {tel['spd']:4.2f} m/s",
            f"GRF: {tel['grf_n']:5.0f} N   |   76-Muscle Share: {tel['mus_share']*100:4.1f}%   |   Peak Stress: {tel['pk_stress']:.2f}   |   Fractures: {tel['frac']}",
            int(tel["frac"]),
        )
        all_frames.append(rgb)
        t_glob += 0.02
    c2_end_x = float(env2.data.qpos[0])
    c2_frac = int(tel["frac"])
    r2.close()
    env2.close()
    print(f"[ZR-V2 CH2 Stairs] survived={c2_surv}/{n2} ({100*c2_surv/n2:.1f}%) | end_x={c2_end_x:.2f} m | max_pz={c2_max_z:.2f} m | frac={c2_frac}")

    # ---- CHAPTER 3: Zero-Root Armed CYBR-MK18 Rifle Tactical Walk, Strafe & Full-Auto Recoil (0.0 N / 0.0 Nm!) ----
    env3 = HumanoidAnatomyEnv(
        course_id="flat",
        strip_visual_meshes=False,
        control_mode="gpu_specialist",
        allow_getup=False,
        rsi_prob=0.0,
        fracture_enabled=True,
        xml_transform=make_weapon_xml_injector("cybr_mk18", include_visual_mesh=True),
    )
    env3.reset(seed=0)
    ctrl3 = ZeroRootCC0Controller(env3)
    ctrl3.reset_state(yaw=0.0, init_pose=True)
    wc = WeaponController(env3, weapon_id="cybr_mk18")
    # Start cleanly shouldered & cheek-welded in ADS pose on frame 0
    wc.snap_to_stance(WeaponStance.ADS, q_prev_out=ctrl3.q_tgt_prev)
    # Settle 3 frames so initial weld & hands sit flush on frame 0
    for _ in range(3):
        ctrl3.step(v_tgt=0.0, vy_tgt=0.0, wz_tgt=0.0, weapon_ctrl=wc, weapon_cmd=WeaponCommand(stance=WeaponStance.ADS, fire=False), allow_ko=False)
    env3.model.vis.global_.offwidth = max(int(env3.model.vis.global_.offwidth), width)
    env3.model.vis.global_.offheight = max(int(env3.model.vis.global_.offheight), height)
    r3 = mujoco.Renderer(env3.model, height=height, width=width)

    cam3 = mujoco.MjvCamera()
    cam3.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam3.distance = 2.45
    cam3.elevation = -8.0
    cam3.azimuth = 132.0
    look3 = env3.data.xpos[env3.pelvis_id].copy()

    n3 = 260  # 5.2s
    c3_surv = 0
    for k in range(n3):
        t = k * 0.02
        if k < 95:
            vx, vy, wz = 1.05, 0.0, 0.0
            fire = (30 <= k <= 40) or (65 <= k <= 75)
            lbl = "ZERO-ROOT ARMED MK18 ADVANCE + BURSTS"
        elif k < 175:
            vx, vy, wz = 0.0, 0.72, 0.0
            fire = (125 <= k <= 135)
            lbl = "ZERO-ROOT ARMED MK18 STRAFE + BURSTS"
        elif k < 225:
            vx, vy, wz = 0.90, 0.0, 0.25
            fire = (195 <= k <= 203)
            lbl = "ZERO-ROOT ARMED MK18 TURN + BURSTS"
        else:
            vx, vy, wz = 0.0, 0.0, 0.0
            fire = False
            lbl = "ZERO-ROOT ARMED MK18 CALM STOP"
        aim_p = 0.04 + 0.03 * np.sin(2.0 * t)
        wcmd = WeaponCommand(stance=WeaponStance.ADS, aim_pitch_rad=aim_p, aim_yaw_rel_rad=0.10 * np.sin(1.4 * t), fire=fire)
        tel = ctrl3.step(v_tgt=vx, vy_tgt=vy, wz_tgt=wz, base_lbl=lbl, weapon_ctrl=wc, weapon_cmd=wcmd)
        if float(tel["pz"]) > 0.55 and float(tel["up_z"]) > 0.55:
            c3_surv += 1

        p_now = env3.data.xpos[env3.pelvis_id].copy()
        p_now[2] += 0.25
        look3 += 0.16 * (p_now - look3)
        cam3.lookat[:] = look3
        cam3.azimuth = 128.0 + 18.0 * np.sin(0.55 * t)
        r3.update_scene(env3.data, camera=cam3)
        rgb = r3.render()
        rgb = _draw_hud(
            rgb, t_glob, "CH3: ARMED CYBR-MK18 (0.0 N / 0.0 Nm)",
            f"PHASE: {lbl}   |   Shots: {wc.shots_fired}   |   Pelvis Force: 0.0 N / 0.0 Nm",
            f"Spd: {tel['spd']:4.2f} m/s   |   Forend Err: {wc.last_forend_err_m*1000:4.1f} mm   |   Aim Err: {wc.last_aim_err_deg:4.1f} deg   |   Pelvis Z: {tel['pz']:4.2f} m",
            f"GRF: {tel['grf_n']:5.0f} N   |   76-Muscle Share: {tel['mus_share']*100:4.1f}%   |   Peak Stress: {tel['pk_stress']:.2f}   |   Fractures: {tel['frac']}",
            int(tel["frac"]),
        )
        all_frames.append(rgb)
        t_glob += 0.02
    c3_frac = int(tel["frac"])
    r3.close()
    env3.close()
    print(f"[ZR-V2 CH3 Armed MK18] survived={c3_surv}/{n3} ({100*c3_surv/n3:.1f}%) | shots={wc.shots_fired} | frac={c3_frac}")

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    with imageio.get_writer(out_mp4, fps=50, codec="libx264", quality=8, macro_block_size=16) as w:
        for fr in all_frames:
            w.append_data(fr)

    _save_contact_sheet(all_frames, np.linspace(0, n1 - 1, 16, dtype=int).tolist(), sheet1)
    _save_contact_sheet(all_frames, np.linspace(n1, n1 + n2 - 1, 16, dtype=int).tolist(), sheet2)
    if sheet3:
        _save_contact_sheet(all_frames, np.linspace(n1 + n2, len(all_frames) - 1, 16, dtype=int).tolist(), sheet3)
    print(f"[ZERO-ROOT V2 CC0] Saved {out_mp4} ({len(all_frames)} frames @ 50 fps) | fracs=({c1_frac}, {c2_frac}, {c3_frac})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sheet-dir", required=True)
    args = ap.parse_args()
    render_zero_root(
        os.path.join(args.out_dir, "cybr_motion_cc0_zero_root.mp4"),
        os.path.join(args.sheet_dir, "zero_root_sheet1.png"),
        os.path.join(args.sheet_dir, "zero_root_sheet2.png"),
        os.path.join(args.sheet_dir, "zero_root_sheet3.png"),
    )
