"""
CYBR MOTION — Standalone 1280x720 HD Showcase Renderer for:
  1. Procedural Staircase Climbing + Multi-Height Parkour Gauntlet (`cybr_motion_stair_parkour.mp4`)
  2. Real Aether Studio Weapons Handling (`cybr_motion_weapons.mp4`: CYBR-MK18, CYBR-M4 Shotgun, CYBR-2011 Pistol)

Produces both MP4 videos + dense 16-frame verification contact sheets for visual inspection.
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
    CommercialActiveRagdoll,
    HumanoidAnatomyEnv,
    WeaponCommand,
    WeaponController,
    WeaponStance,
    make_weapon_xml_injector,
)


def _draw_hud(img_arr: np.ndarray, title: str, t: float, line1: str, line2: str, line3: str, frac: int = 0) -> np.ndarray:
    im = Image.fromarray(img_arr)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle([18, 16, 640, 122], radius=10, fill=(10, 14, 22, 198), outline=(80, 180, 255, 165), width=1)
    dr.text((32, 26), f"{title}   |   t = {t:5.2f}s", fill=(120, 215, 255, 255))
    dr.text((32, 50), line1, fill=(255, 240, 180, 255))
    dr.text((32, 74), line2, fill=(225, 235, 245, 255))
    dr.text((32, 96), line3, fill=(175, 240, 185, 255) if frac == 0 else (255, 110, 110, 255))
    return np.asarray(im)


def _save_contact_sheet(frames: list[np.ndarray], indices: list[int], out_path: str):
    tw, th = 400, 225
    sheet = Image.new("RGB", (tw * 4, th * 4))
    for i, idx in enumerate(indices[:16]):
        fr = frames[min(idx, len(frames) - 1)]
        tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(tile, ((i % 4) * tw, (i // 4) * th))
    sheet.save(out_path)


def render_stair_parkour(out_mp4: str, sheet1: str, sheet2: str, width: int = 1280, height: int = 720):
    env = HumanoidAnatomyEnv(
        course_id="stair_parkour_gauntlet",
        strip_visual_meshes=False,
        control_mode="gpu_specialist",
        allow_getup=True,
        rsi_prob=0.0,
        fracture_enabled=True,
    )
    env.reset(seed=0)
    ar = CommercialActiveRagdoll(env)
    ar.reset_state(yaw=0.0, init_pose=True)

    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(env.model, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.65
    cam.elevation = -13.0
    cam.azimuth = 112.0
    cam_look = env.data.xpos[env.pelvis_id].copy()

    n_steps = 1220  # 24.4s @ 50 fps (paced step-by-step stairs + all 4 asymmetric AAA parkour obstacles + calm idle!)
    frames: list[np.ndarray] = []
    seen_modes: set[str] = set()
    grf_list: list[float] = []

    for k in range(n_steps):
        t = k * 0.02
        x = float(env.data.qpos[0])
        if x < 8.4:
            v_cmd = 1.48
        elif x < 26.0:
            v_cmd = 2.75
        else:
            v_cmd = 0.0
        tel = ar.step(v_tgt=v_cmd, wz_tgt=0.0, allow_ko=True, enable_parkour=True, base_lbl="FULL-GRAVITY RUN")
        if ar.parkour_mode:
            seen_modes.add(ar.parkour_mode)
        grf = float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7]))
        if not ar.parkour_mode:
            grf_list.append(grf)

        p_now = env.data.xpos[env.pelvis_id].copy()
        p_now[0] += 0.55
        p_now[2] = max(0.65, p_now[2])
        cam_look += 0.14 * (p_now - cam_look)
        cam.lookat[:] = cam_look
        cam.azimuth = 108.0 + 12.0 * np.sin(0.28 * t)

        renderer.update_scene(env.data, camera=cam)
        rgb = renderer.render()
        rgb = _draw_hud(
            rgb,
            "CYBR MOTION  |  Staircase & Multi-Height Parkour",
            t,
            f"PHASE: {tel['label']}",
            f"Pos X: {env.data.qpos[0]:5.2f} m   |   Ground Z: {tel['z_ground']:4.2f} m   |   Speed: {tel['spd']:4.2f} m/s",
            f"GRF: {grf:5.0f} N   |   Balance: {tel['bal']*100:5.1f}%   |   Peak Stress: {tel['pk_stress']:.2f}   |   Fractures: {tel['frac']}",
            int(tel["frac"]),
        )
        frames.append(rgb)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    with imageio.get_writer(out_mp4, fps=50, codec="libx264", quality=8, macro_block_size=16) as w:
        for fr in frames:
            w.append_data(fr)

    _save_contact_sheet(frames, np.linspace(0, n_steps // 2 - 1, 16, dtype=int).tolist(), sheet1)
    _save_contact_sheet(frames, np.linspace(n_steps // 2, n_steps - 1, 16, dtype=int).tolist(), sheet2)
    renderer.close()
    env.close()
    print(f"[STAIR+PARKOUR] Saved {out_mp4} | final_x={env.data.qpos[0]:.2f}m, final_z={env.data.qpos[2]:.2f}m, "
          f"modes={sorted(seen_modes)}, frac={tel['frac']}, pkStress={tel['pk_stress']:.2f}")


def render_weapons_showcase(out_mp4: str, sheet1: str, sheet2: str, width: int = 1280, height: int = 720):
    """3-chapter weapons showcase featuring the real Aether Studio CYBR-Geo firearms: MK18, M4 Shotgun, 2011 Pistol."""
    chapters = [
        ("cybr_mk18", "CYBR-MK18 Carbine (3.10 kg | 750 RPM)", 300),  # 6.0s
        ("cybr_m4",   "CYBR-M4 Tactical Shotgun (3.82 kg | 12-ga Heavy Recoil)", 250),  # 5.0s
        ("cybr_2011", "CYBR-2011 Competition Pistol (1.12 kg | Isosceles ADS)", 250),  # 5.0s
    ]
    all_frames: list[np.ndarray] = []
    t_global = 0.0

    for wid, wlabel, n_steps in chapters:
        env = HumanoidAnatomyEnv(
            course_id="flat",
            strip_visual_meshes=False,
            control_mode="gpu_specialist",
            allow_getup=True,
            rsi_prob=0.0,
            fracture_enabled=True,
            xml_transform=make_weapon_xml_injector(wid, include_visual_mesh=True),
        )
        env.reset(seed=0)
        ar = CommercialActiveRagdoll(env)
        ar.reset_state(yaw=0.0, init_pose=True)
        wc = WeaponController(env, weapon_id=wid)
        init_st = WeaponStance.HIP_FIRE if wid == "cybr_m4" else WeaponStance.LOW_READY
        wc.snap_to_stance(init_st, q_prev_out=ar.q_prev)

        env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
        env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
        renderer = mujoco.Renderer(env.model, height=height, width=width)

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = 2.35
        cam.elevation = -8.0
        cam.azimuth = 52.0  # Crisp front-3/4 right-side tactical view framing weapon, muzzle flash & both hands!
        cam_look = env.data.xpos[env.pelvis_id].copy() + np.array([0.15, 0.0, 0.18])

        forend_errs, aim_errs = [], []
        for k in range(n_steps):
            t_loc = k * 0.02
            v_x, v_y, wz = 0.0, 0.0, 0.0
            fire = False
            push_f = np.zeros(3)
            push_lbl = ""

            reload_pulse = False
            if wid == "cybr_mk18":
                if t_loc < 1.0:
                    stance = WeaponStance.LOW_READY
                    aim_p, aim_y = 0.0, 0.0
                    lbl = "LOW-READY PATROL"
                elif t_loc < 2.6:
                    stance = WeaponStance.ADS
                    v_x = 1.25
                    aim_p = 0.06 * np.sin(3.0 * t_loc)
                    aim_y = 0.12 * np.cos(2.0 * t_loc)
                    fire = (1.45 <= t_loc <= 1.85) or (2.15 <= t_loc <= 2.45)
                    lbl = "ADS WALK + 3-ROUND BURSTS"
                elif t_loc < 4.5:
                    stance = WeaponStance.ADS
                    v_y = 1.05 if t_loc < 3.6 else -1.05
                    aim_p, aim_y = 0.04, 0.0
                    fire = (2.75 <= t_loc <= 3.15)
                    reload_pulse = (3.30 <= t_loc < 3.34)
                    lbl = "TACTICAL MAG RELOAD" if wc.reload_timer > 0 else "ADS TACTICAL STRAFE + FULL-AUTO"
                else:
                    stance = WeaponStance.ADS
                    v_x = 0.90
                    aim_p, aim_y = 0.0, 0.0
                    if 4.65 <= t_loc < 4.81:
                        push_f = np.array([0.0, 560.0, 45.0])
                        push_lbl = "560N SHOVE (WEAPON YIELD -> RECOVER)"
                    lbl = "ADS RE-ACQUIRE TARGET"
            elif wid == "cybr_m4":
                stance = WeaponStance.ADS if t_loc >= 0.6 else WeaponStance.HIP_FIRE
                v_x = 0.85 if t_loc < 2.2 else 0.0
                v_y = 1.00 if t_loc >= 2.2 else 0.0
                aim_p = 0.05 * np.sin(2.0 * t_loc)
                aim_y = 0.0
                fire = (1.10 <= t_loc <= 1.20) or (1.85 <= t_loc <= 1.95) or (2.70 <= t_loc <= 2.80) or (3.45 <= t_loc <= 3.55) or (4.20 <= t_loc <= 4.30)
                lbl = "12-GA PUMP-ACTION RACK" if wc.pump_timer > 0 else ("12-GA HEAVY RECOIL" if wc.recoil_pulse_timer > 0 else ("ADS STRAFE SHOTGUN" if t_loc >= 2.2 else "TACTICAL ADVANCE"))
            else:  # cybr_2011
                stance = WeaponStance.ADS if t_loc >= 0.5 else WeaponStance.LOW_READY
                v_x = -1.05 if t_loc >= 2.3 else 0.0
                wz = 0.65 if 0.8 <= t_loc < 2.1 else 0.0
                aim_p = 0.06 * np.cos(2.5 * t_loc)
                aim_y = 0.0
                fire = (1.0 <= t_loc <= 1.5) or (2.6 <= t_loc <= 3.2) or (3.8 <= t_loc <= 4.5)
                lbl = "ISOSCELES BACKPEDAL + DOUBLE-TAPS" if t_loc >= 2.3 else "ISOSCELES TARGET SWEEP"

            wcmd = WeaponCommand(stance=stance, aim_pitch_rad=aim_p, aim_yaw_rel_rad=aim_y, fire=fire, reload_pulse=reload_pulse)
            tel = ar.step(
                v_tgt=v_x,
                vy_tgt=v_y,
                wz_tgt=wz,
                push_body=env.thorax_id,
                push_f=push_f,
                push_lbl=push_lbl,
                allow_ko=True,
                enable_parkour=False,
                base_lbl=lbl,
                weapon_ctrl=wc,
                weapon_cmd=wcmd,
            )
            if k >= 25 and push_lbl == "" and not wc.is_reloading:
                forend_errs.append(wc.last_forend_err_m)
                aim_errs.append(wc.last_aim_err_deg)

            p_now = env.data.xpos[env.pelvis_id].copy() + np.array([0.14, 0.0, 0.20])
            cam_look += 0.16 * (p_now - cam_look)
            cam.lookat[:] = cam_look
            cam.azimuth = 48.0 + 18.0 * np.sin(0.55 * t_loc)

            renderer.update_scene(env.data, camera=cam)
            rgb = renderer.render()
            rgb = _draw_hud(
                rgb,
                f"CYBR MOTION  |  {wlabel}",
                t_global,
                f"STANCE: {stance.value.upper()}  |  {tel['label']}",
                f"Shots Fired: {wc.shots_fired:2d}   |   Forend IK Err: {wc.last_forend_err_m*1000:4.1f} mm   |   Aim Err: {wc.last_aim_err_deg:4.1f} deg",
                f"Speed: {tel['spd']:4.2f} m/s   |   Balance: {tel['bal']*100:5.1f}%   |   Peak Stress: {tel['pk_stress']:.2f}   |   Fractures: {tel['frac']}",
                int(tel["frac"]),
            )
            all_frames.append(rgb)
            t_global += 0.02

        print(f"[WEAPONS:{wid}] shots={wc.shots_fired}, mean_forend_err={np.mean(forend_errs)*1000:.1f}mm, "
              f"mean_aim_err={np.mean(aim_errs):.1f}deg, frac={tel['frac']}, pkS={tel['pk_stress']:.2f}")
        renderer.close()
        env.close()

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    with imageio.get_writer(out_mp4, fps=50, codec="libx264", quality=8, macro_block_size=16) as w:
        for fr in all_frames:
            w.append_data(fr)

    _save_contact_sheet(all_frames, np.linspace(0, len(all_frames) // 2 - 1, 16, dtype=int).tolist(), sheet1)
    _save_contact_sheet(all_frames, np.linspace(len(all_frames) // 2, len(all_frames) - 1, 16, dtype=int).tolist(), sheet2)
    print(f"[WEAPONS] Saved {out_mp4} ({len(all_frames)} frames @ 50 fps)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sheet-dir", required=True)
    ap.add_argument("--only", choices=("all", "parkour", "weapons"), default="all")
    args = ap.parse_args()
    if args.only in ("all", "parkour"):
        render_stair_parkour(
            os.path.join(args.out_dir, "cybr_motion_stair_parkour.mp4"),
            os.path.join(args.sheet_dir, "parkour_sheet1.png"),
            os.path.join(args.sheet_dir, "parkour_sheet2.png"),
        )
    if args.only in ("all", "weapons"):
        render_weapons_showcase(
            os.path.join(args.out_dir, "cybr_motion_weapons.mp4"),
            os.path.join(args.sheet_dir, "weapons_sheet1.png"),
            os.path.join(args.sheet_dir, "weapons_sheet2.png"),
        )
