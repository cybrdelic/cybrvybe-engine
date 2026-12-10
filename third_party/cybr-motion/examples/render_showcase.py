"""
CYBR MOTION — Standalone 1280x720 HD Showcase Renderer (Zero External Engine Dependencies!).

Demonstrates all CYBR MOTION capabilities directly from the extracted `cybr-motion` package:
  1. Calm breathing idle -> 180-deg Turn-in-Place Pivot Stepping (real alternating foot lift!)
  2. 360-deg Omnidirectional Locomotion: Forward Walk -> Strafe Left -> Strafe Right -> Backpedal -> Jog
  3. 620 N Lateral Shove Stagger + Capture-Point Recovery
  4. 940 N Knockdown Tackle -> 0% Active Ragdoll -> Floor Get-Up -> Natural Walk-Out

Writes MP4 + 2x 16-frame dense verification contact sheets for mandatory visual inspection.
"""

import argparse
import os
import sys
import numpy as np
import mujoco
import imageio.v2 as imageio
from PIL import Image, ImageDraw, ImageFont

PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, PY_ROOT)

from cybr_motion import CommercialActiveRagdoll, HumanoidAnatomyEnv


def _draw_hud(img_arr: np.ndarray, t: float, tel: dict, grf: float, ext_fz: float, brace_l: float, brace_r: float) -> np.ndarray:
    im = Image.fromarray(img_arr)
    dr = ImageDraw.Draw(im, "RGBA")
    dr.rounded_rectangle([18, 16, 560, 122], radius=10, fill=(10, 14, 22, 195), outline=(80, 180, 255, 160), width=1)
    lbl = str(tel.get("label", "IDLE"))
    spd = float(tel.get("spd", 0.0))
    bal = float(tel.get("bal", 1.0)) * 100.0
    pks = float(tel.get("pk_stress", 0.0))
    frac = int(tel.get("frac", 0))
    dr.text((32, 26), f"CYBR MOTION  |  76-Muscle Full-Gravity Active Ragdoll  |  t = {t:5.2f}s", fill=(120, 215, 255, 255))
    dr.text((32, 50), f"PHASE: {lbl}", fill=(255, 240, 180, 255))
    dr.text((32, 74), f"Speed: {spd:4.2f} m/s   |   GRF: {grf:5.0f} N ({grf/7.50:4.0f}% BW)   |   ext_Fz: {ext_fz:4.1f} N", fill=(225, 235, 245, 255))
    dr.text((32, 96), f"Balance: {bal:5.1f}%   |   Peak Bone Stress: {pks:.2f}   |   Fractures: {frac}", fill=(175, 240, 185, 255) if frac == 0 else (255, 110, 110, 255))
    return np.asarray(im)


def _save_contact_sheet(frames: list[np.ndarray], indices: list[int], out_path: str):
    tw, th = 400, 225
    sheet = Image.new("RGB", (tw * 4, th * 4))
    for i, idx in enumerate(indices[:16]):
        fr = frames[min(idx, len(frames) - 1)]
        tile = Image.fromarray(fr).resize((tw, th), Image.Resampling.BILINEAR)
        sheet.paste(tile, ((i % 4) * tw, (i // 4) * th))
    sheet.save(out_path)


def render_omni_showcase(out_mp4: str, sheet1_path: str, sheet2_path: str, width: int = 1280, height: int = 720):
    env = HumanoidAnatomyEnv(
        course_id="flat",
        strip_visual_meshes=False,
        control_mode="gpu_specialist",
        allow_getup=True,
        rsi_prob=0.0,
        fracture_enabled=True,
    )
    env.reset(seed=0)
    ar = CommercialActiveRagdoll(env)
    ar.reset_state(yaw=0.0, init_pose=True)

    # Ensure crisp high-res offscreen framebuffer
    env.model.vis.global_.offwidth = max(int(env.model.vis.global_.offwidth), width)
    env.model.vis.global_.offheight = max(int(env.model.vis.global_.offheight), height)
    renderer = mujoco.Renderer(env.model, height=height, width=width)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 3.15
    cam.elevation = -14.0
    cam.azimuth = 138.0
    cam_look = env.data.xpos[env.pelvis_id].copy()

    n_steps = 775  # 15.5 seconds @ 50 Hz (includes full recovered walk-out after floor get-up!)
    frames: list[np.ndarray] = []
    grf_upright: list[float] = []
    ext_upright: list[float] = []

    for k in range(n_steps):
        t = k * 0.02
        v_tgt, vy_tgt, wz_tgt = 0.0, 0.0, 0.0
        push_f = np.zeros(3, dtype=np.float64)
        is_ko = False
        push_lbl = ""

        if t < 0.50:
            base_lbl = "BREATHING IDLE"
        elif t < 2.20:
            wz_tgt = 1.85
            base_lbl = "180-DEG TURN-IN-PLACE PIVOT"
        elif t < 3.80:
            v_tgt = 1.45
            base_lbl = "FULL-GRAVITY WALK"
        elif t < 5.30:
            vy_tgt = 1.25
            base_lbl = "360-DEG STRAFE LEFT"
        elif t < 6.80:
            vy_tgt = -1.25
            base_lbl = "360-DEG STRAFE RIGHT"
        elif t < 8.30:
            v_tgt = -1.15
            base_lbl = "ATHLETIC BACKPEDAL"
        elif t < 9.70:
            v_tgt = 2.45
            base_lbl = "ATHLETIC JOG"
        elif t < 11.10:
            v_tgt = 1.55
            if 9.70 <= t < 9.86:
                R = env.data.xmat[env.pelvis_id].reshape(3, 3)
                push_f = R[:, 1] * 620.0 + np.array([0.0, 0.0, 55.0])
                push_lbl = "620N LATERAL SHOVE"
            base_lbl = "STAGGER RECOVERY"
        else:
            if 11.10 <= t < 11.28:
                R = env.data.xmat[env.pelvis_id].reshape(3, 3)
                push_f = (-0.82 * R[:, 0] + 0.55 * R[:, 1]) * 940.0 + np.array([0.0, 0.0, 95.0])
                is_ko = (k == 555)
                push_lbl = "940N KNOCKDOWN TACKLE"
            v_tgt = 1.45 if t >= 13.80 else 0.0
            base_lbl = "RECOVERED WALK-OUT" if t >= 13.80 else "KNOCKDOWN & FLOOR GET-UP"

        tel = ar.step(
            v_tgt=v_tgt,
            vy_tgt=vy_tgt,
            wz_tgt=wz_tgt,
            push_body=env.thorax_id,
            push_f=push_f,
            push_lbl=push_lbl,
            is_ko_hit=is_ko,
            allow_ko=True,
            base_lbl=base_lbl,
        )
        grf = float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7]))
        if not ar.ko_ragdoll and not env._getup_active:
            grf_upright.append(grf)
            ext_upright.append(float(ar.last_ext_fz))

        # Smooth 3/4 follow camera tracking pelvis
        p_now = env.data.xpos[env.pelvis_id].copy()
        p_now[2] = max(0.45, p_now[2])
        cam_look += 0.14 * (p_now - cam_look)
        cam.lookat[:] = cam_look
        cam.azimuth = 135.0 + 18.0 * np.sin(0.35 * t)

        renderer.update_scene(env.data, camera=cam)
        rgb = renderer.render()
        rgb = _draw_hud(rgb, t, tel, grf, ar.last_ext_fz, ar._brace_l_smooth, ar._brace_r_smooth)
        frames.append(rgb)

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4)), exist_ok=True)
    with imageio.get_writer(out_mp4, fps=50, codec="libx264", quality=8, macro_block_size=16) as w:
        for fr in frames:
            w.append_data(fr)

    _save_contact_sheet(frames, np.linspace(0, 349, 16, dtype=int).tolist(), sheet1_path)
    _save_contact_sheet(frames, np.linspace(350, n_steps - 1, 16, dtype=int).tolist(), sheet2_path)
    renderer.close()
    env.close()
    print(f"Saved {out_mp4} ({len(frames)} frames @ 50 fps)")
    print(f"Summary: mean upright GRF = {np.mean(grf_upright):.1f} N ({np.mean(grf_upright)/7.50:.1f}% BW), "
          f"mean ext_Fz = {np.mean(ext_upright):.2f} N, final frac = {tel['frac']}, pkStress = {tel['pk_stress']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cybr_motion_omni_showcase.mp4")
    ap.add_argument("--sheet1", default="omni_sheet1.png")
    ap.add_argument("--sheet2", default="omni_sheet2.png")
    args = ap.parse_args()
    render_omni_showcase(args.out, args.sheet1, args.sheet2)
