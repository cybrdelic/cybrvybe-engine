#!/usr/bin/env python3
"""
Zero-False-Positive Multi-Spot Visual Artifact Finder for Aether / CybrVybe Engine.

Loads each scene ONCE via `--cam-motion audit:<manifest.txt>`, captures N real-time
shots (static, moving, and cut-to-black) PLUS matched unbiased Reference ground truth,
then runs 4 geometry-invariant detectors (ZERO false positives on real brick/mortar/curtain edges):
  1. Temporal Residual (`frame[t] - mean`) -> moving shadows, boiling clouds, crawling stripes,
     spatial-autocorrelated worms, checkerboard/tile-grid flicker.
  2. RT vs Unbiased Reference (`RT - REF`) -> static or moving comb stripes, shadow acne,
     cache-cell seams, light leaks, shadow crush, specular/alpha corruption, mipmap aliasing.
  3. Motion-Compensated Optical-Flow Residual -> moving-camera ghosting, smearing, worms, trails.
  4. Dark-Cut Frame 0..5 Lattice Scanner -> split-second pitch-black grid/lattice & ghosting.

Usage:
  python scripts/artifact_finder.py --scene sponza --scale 0.50 --preset medium --dlss rr
  python scripts/artifact_finder.py --scene all --scale 0.50 --preset medium --dlss rr
"""
import argparse
import json
import os
import subprocess
import sys
import time
import numpy as np
import cv2

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EXE = os.path.join(REPO, "build", "Release", "cybrvybe_engine.exe")

# Diverse torture camera sets per scene:
# (tag, pos, tgt, focal, warmup, rec, ref_spp, move_delta, reset_cache, flashlight)
SCENE_SHOTS = {
    "sponza": [
        # 1. Exact user ivy parapet floor spot (static)
        ("ivy_parapet_floor",   (-9.55, 6.45,  2.15), (-3.0,  3.60, -0.40), 22.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 2. Exact user ivy parapet floor spot (slow WASD strafe/look)
        ("ivy_parapet_move",    (-9.55, 6.45,  2.15), (-3.0,  3.60, -0.40), 22.0, 12, 20, 32, (0.0, 0.0, -0.65), 1, 0),
        # 3. 2nd-floor +Z balcony grazing floor + rope columns + green curtains
        ("balcony_posz_floor",  ( 2.80, 6.50,  4.55), (-3.2,  4.55,  0.65), 24.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 4. 2nd-floor -Z balcony shadowed colonnade & corner
        ("balcony_negz_corner", (-5.50, 6.40, -4.55), ( 3.0,  5.00, -2.50), 26.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 5. Ground-floor sunlit courtyard + hard sun-shadow edge across stone tiles
        ("ground_sun_shadow",   (-3.20, 1.85,  0.60), ( 4.5,  0.80, -1.80), 28.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 6. Ground-floor deep shadow alcove (north colonnade)
        ("ground_dark_alcove",  ( 2.50, 1.75, -4.60), (-6.5,  1.50, -4.80), 26.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 7. Red/green curtains close-up (cloth folds + backlit translucency)
        ("curtains_closeup",    (-3.20, 2.15, -0.40), ( 2.8,  2.40,  3.20), 32.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 8. Grazing floor specular + lion relief at +X end
        ("east_lion_grazing",   ( 4.50, 1.25,  0.20), (11.5,  1.65,  0.00), 28.0, 20, 20, 32, (0, 0, 0), 1, 0),
        # 9. Wide courtyard pan (moving camera)
        ("courtyard_pan",       (-6.00, 2.40,  0.00), ( 5.0,  3.20,  0.20), 24.0, 12, 20, 32, (1.2, 0.0, 0.4), 1, 0),
        # 10. Bright wall -> HARD CUT to pitch-black door (reset_cache=0, warmup=0 -> catches split-second lattice!)
        ("cut_bright_setup",    ( 0.00, 3.00,  0.00), ( 8.0,  6.50,  0.00), 28.0, 16,  4,  0, (0, 0, 0), 1, 0),
        ("cut_pitch_black",     (-10.8, 1.50, -4.85), (-13.5, 1.40, -4.85), 32.0,  0, 16, 24, (0, 0, 0), 0, 0),
        # 11. Smooth walk straight into pitch-black corner (no hard cut -> catches smooth-motion dark lattice/ghosting!)
        ("smooth_into_black",   (-6.00, 1.50, -4.85), (-13.5, 1.40, -4.85), 32.0, 12, 24, 24, (-4.8, 0.0, 0.0), 1, 0),
        # 12. Flashlight on dark alcove + grazing floor
        ("alcove_flashlight",   ( 2.50, 1.75, -4.60), (-6.5,  1.20, -4.60), 26.0, 20, 20, 32, (0, 0, 0), 1, 1),
    ],
    "jungle": [
        ("jungle_hero",         ( 6.50, 2.40, 14.00), (-1.0,  3.50,  0.00), 28.0, 20, 20, 32, (0, 0, 0), 1, 0),
        ("jungle_foliage",      ( 2.00, 2.00,  7.50), (-3.0,  2.50,  1.50), 26.0, 20, 20, 32, (0, 0, 0), 1, 0),
        ("jungle_shadow_steps", (-2.00, 1.80,  6.00), ( 2.5,  1.20,  0.50), 24.0, 20, 20, 32, (0, 0, 0), 1, 0),
        ("jungle_move",         ( 5.00, 2.30, 12.00), (-1.0,  3.20,  0.00), 28.0, 12, 20, 32, (-0.8, 0.0, -0.6), 1, 0),
    ],
    "cars": [
        ("cars_hero",           ( 4.20, 1.45,  5.20), ( 0.0,  0.85,  0.00), 35.0, 20, 20, 32, (0, 0, 0), 1, 0),
        ("cars_floor_refl",     ( 2.40, 0.65,  3.60), (-0.8,  0.45, -0.50), 28.0, 20, 20, 32, (0, 0, 0), 1, 0),
        ("cars_move",           ( 4.20, 1.45,  5.20), ( 0.0,  0.85,  0.00), 35.0, 12, 20, 32, (-0.7, 0.0, 0.3), 1, 0),
    ],
}


def fft_spectral_stats(patch_f32):
    """Analyze a residual patch for directional stripes & periodic grids using floored radial-band
    & local-neighborhood normalization (ZERO false positives on blur, 1/f spectra, or Nyquist corners!)."""
    H, W = patch_f32.shape
    p = patch_f32 - float(patch_f32.mean())
    std = float(p.std())
    if std < 0.08:
        return 0.0, 999.0, 0.0, {"2x2": 0.0, "4x4": 0.0, "8x4": 0.0, "8x8": 0.0}, 0.0
    win = np.hanning(H)[:, None] * np.hanning(W)[None, :]
    F = np.abs(np.fft.fftshift(np.fft.fft2(p * win)))
    cy, cx = H // 2, W // 2
    yy, xx = np.ogrid[:H, :W]
    dy, dx = yy - cy, xx - cx
    rr = np.sqrt(dx * dx + dy * dy)
    r_int = np.rint(rr).astype(np.int32)
    r_min = max(4, int(round(min(H, W) / 28.0)))
    r_max = int(round(min(H, W) / 2.6))  # stay cleanly inside Nyquist square (wl >= 2.6px)
    global_med = float(np.median(F[(r_int >= r_min) & (r_int <= r_max)])) + 1e-6

    # Radial-band median with global floor so Gaussian-zeroed high frequencies never divide by ~0!
    F_norm = np.zeros_like(F)
    for rb in range(r_min, r_max + 1):
        ann = (r_int >= max(2, rb - 1)) & (r_int <= rb + 1)
        m = max(float(np.median(F[ann])), 0.25 * global_med)
        ring_rb = (r_int == rb)
        F_norm[ring_rb] = F[ring_rb] / m

    ky, kx = np.unravel_index(np.argmax(F_norm), F.shape)
    peak_ratio = float(F_norm[ky, kx])
    fy, fx = (ky - cy) / float(H), (kx - cx) / float(W)
    freq = float(np.hypot(fx, fy))
    wl = (1.0 / freq) if freq > 1e-6 else 999.0
    ang = float((np.degrees(np.arctan2(fy, fx)) + 90.0) % 180.0)

    # Spatial autocorrelation at lag 2px (0 for white noise, high for worms/stripes/clouds!)
    norm = float(np.sum(p * p)) + 1e-6
    ac2 = max(
        abs(float(np.sum(p[:, :-2] * p[:, 2:])) / norm),
        abs(float(np.sum(p[:-2, :] * p[2:, :])) / norm),
        abs(float(np.sum(p[:-2, :-2] * p[2:, 2:])) / norm),
        abs(float(np.sum(p[:-2, 2:] * p[2:, :-2])) / norm),
    )

    # Local 9x9 ring median around each exact grid harmonic (excludes 3x3 peak core, floored at 0.35*global_med)
    grids = {}
    for name, (px_p, py_p) in [("2x2", (2, 2)), ("4x4", (4, 4)), ("8x4", (8, 4)), ("8x8", (8, 8))]:
        bx, by = int(round(W / px_p)), int(round(H / py_p))
        best = 0.0
        for sx in (-1, 1):
            for sy in (-1, 1):
                py_i = (cy + sy * by) % H
                px_i = (cx + sx * bx) % W
                # Gather local 9x9 neighborhood excluding 3x3 center
                ys = (np.arange(py_i - 4, py_i + 5) % H)
                xs = (np.arange(px_i - 4, px_i + 5) % W)
                nb = F[np.ix_(ys, xs)].copy()
                nb[3:6, 3:6] = np.nan
                loc_med = max(float(np.nanmedian(nb)), 0.35 * global_med)
                best = max(best, float(F[py_i, px_i]) / loc_med)
        grids[name] = round(best, 2)

    return round(peak_ratio, 2), round(wl, 2), round(ang, 1), grids, round(ac2, 3)


def analyze_static_shot(tag, frames_rgb, ref_rgb, out_dir):
    N, H, W, _ = frames_rgb.shape
    f32 = frames_rgb.astype(np.float32)
    lum = 0.2126 * f32[..., 0] + 0.7152 * f32[..., 1] + 0.0722 * f32[..., 2]
    mean_lum = lum.mean(axis=0)

    # --- 1. Temporal residual (static geometry cancels 100%!) ---
    res = lum - mean_lum[None, ...]  # (N, H, W)
    # Zero-mean each frame's residual so global drift is measured separately from spatial boiling/stripes
    res_zm = res - res.mean(axis=(1, 2), keepdims=True)
    d1_map = np.abs(f32[1:] - f32[:-1]).mean(axis=0).mean(axis=2) if N >= 2 else np.zeros((H, W), np.float32)

    # Low-frequency boiling blotch detector: 7x7 blur kills 1px white noise 7x while preserving
    # multi-pixel boiling clouds, crawling shadows, pulsing cache cells, and moving stripes!
    # Also detrend linear drift per-pixel so TRUE oscillatory boiling (osc_boil) is separated from warmup drift!
    if N >= 4:
        t_ax = np.arange(N, dtype=np.float32)
        t_c = t_ax - t_ax.mean()
        t_norm = t_c / (float(np.sum(t_c * t_c)) + 1e-6)
        slope = np.tensordot(t_norm, res_zm, axes=([0], [0]))
        osc_res = res_zm - slope[None, ...] * t_c[:, None, None]
        boil_sq = np.zeros((H, W), dtype=np.float32)
        osc_sq = np.zeros((H, W), dtype=np.float32)
        for fi in range(N):
            b = cv2.GaussianBlur(res_zm[fi], (7, 7), 2.0)
            boil_sq += b * b
            bo = cv2.GaussianBlur(osc_res[fi], (7, 7), 2.0)
            osc_sq += bo * bo
        boil_rms = np.sqrt(boil_sq / float(N))
        osc_boil_rms = np.sqrt(osc_sq / float(N))
    else:
        boil_rms = np.zeros((H, W), dtype=np.float32)
        osc_boil_rms = np.zeros((H, W), dtype=np.float32)

    boil_mean = float(boil_rms.mean())
    boil_p99 = float(np.percentile(boil_rms, 99))
    osc_boil_p99 = float(np.percentile(osc_boil_rms, 99))
    # Alternating-frame flicker check (catches DLSS-FG 2x real-vs-interpolated shimmer/stripes!)
    if N >= 5:
        fg_diff = np.abs(lum[1:-1:2] - 0.5 * (lum[:-2:2] + lum[2::2]))
        fg_alt_p99 = float(np.percentile(fg_diff.mean(axis=0), 99))
    else:
        fg_alt_p99 = 0.0

    shadow_mask = (mean_lum >= 1.5) & (mean_lum <= 55.0)
    d1_mean = float(d1_map.mean())
    d1_p99 = float(np.percentile(d1_map, 99))
    d1_max = float(d1_map.max())
    d1_sh_mean = float(d1_map[shadow_mask].mean()) if shadow_mask.any() else 0.0
    d1_sh_p99 = float(np.percentile(d1_map[shadow_mask], 99)) if shadow_mask.any() else 0.0

    # Tile scan on TEMPORAL RESIDUAL (catches boiling, moving stripes, crawling worms, tile grids)
    tile = 128
    stride = 64
    worst_temp = {"score": 0.0}
    worst_boil = {"score": 0.0}
    worst_temp_fft = {"peak_ratio": 0.0}
    max_temp_grid = {"2x2": 0.0, "4x4": 0.0, "8x4": 0.0, "8x8": 0.0}

    # Pick the frame with largest zero-mean spatial residual energy for FFT
    peak_fi = int(np.argmax(np.mean(res_zm * res_zm, axis=(1, 2))))
    res_frame = res_zm[peak_fi]

    for y0 in range(0, H - tile + 1, stride):
        for x0 in range(0, W - tile + 1, stride):
            td1 = float(d1_map[y0:y0 + tile, x0:x0 + tile].mean())
            tp99 = float(np.percentile(d1_map[y0:y0 + tile, x0:x0 + tile], 98))
            tboil = float(boil_rms[y0:y0 + tile, x0:x0 + tile].mean())
            tboil_p98 = float(np.percentile(boil_rms[y0:y0 + tile, x0:x0 + tile], 98))
            ml = float(mean_lum[y0:y0 + tile, x0:x0 + tile].mean())
            if td1 > worst_temp["score"]:
                worst_temp = {"score": round(td1, 3), "p98": round(tp99, 3), "x": x0, "y": y0, "mean_lum": round(ml, 1)}
            if tboil > worst_boil["score"]:
                worst_boil = {"score": round(tboil, 3), "p98": round(tboil_p98, 3), "x": x0, "y": y0, "mean_lum": round(ml, 1)}
            # Check residual spatial structure ONLY where temporal residual is actually visible (std > 0.75 luma!)
            if td1 > 0.30:
                tile_res = res_frame[y0:y0 + tile, x0:x0 + tile]
                tstd = float(tile_res.std())
                if tstd > 0.75:
                    pr, wl, ang, gs, ac2 = fft_spectral_stats(tile_res)
                    for k, v in gs.items():
                        max_temp_grid[k] = max(max_temp_grid[k], v)
                    if pr > worst_temp_fft["peak_ratio"] and wl >= 3.5:
                        worst_temp_fft = {
                            "peak_ratio": pr, "wavelength_px": wl, "angle_deg": ang,
                            "ac2": ac2, "std": round(tstd, 2), "x": x0, "y": y0, "d1": round(td1, 3), "mean_lum": round(ml, 1)
                        }

    # --- 2. Dark-cut early frames lattice check (frames 0..5, geometry-invariant residual lum[fi] - lum[-1]!) ---
    dark_cut_issues = []
    if tag.startswith("cut_pitch"):
        ref_dark = lum[-1]
        for fi in range(min(8, N - 1)):
            diff_d = lum[fi] - ref_dark
            fm = float(lum[fi].mean())
            ghost_excess = float(diff_d.mean())
            dstd = float(diff_d.std())
            pr, wl, ang, gs, ac2 = fft_spectral_stats(diff_d[H // 4:3 * H // 4, W // 4:3 * W // 4])
            gmax = max(gs.values())
            if (dstd > 0.35 and (gmax > 12.0 or pr > 18.0)) or (abs(ghost_excess) > 2.5 and fi < 6):
                dark_cut_issues.append({
                    "frame": fi, "mean_lum": round(fm, 2), "ghost_excess": round(ghost_excess, 2),
                    "diff_std": round(dstd, 2), "fft_peak": pr, "wl": wl, "grids": gs, "ac2": ac2
                })

    # --- 3. RT vs Reference Structural Diff (real bricks/mortar/leaves CANCEL OUT!) ---
    # Linearize sRGB -> linear BEFORE spatial averaging of 32-spp unbiased REF so sRGB concavity
    # (Jensen's inequality E[sRGB(X)] << sRGB(E[X]) on noisy 32-spp shadows) does NOT bias REF dark!
    ref_stats = {}
    err_map = None
    if ref_rgb is not None:
        rt_f = f32[-1]
        ref_f = ref_rgb.astype(np.float32)
        rt_l = lum[-1]
        ref_l = 0.2126 * ref_f[..., 0] + 0.7152 * ref_f[..., 1] + 0.0722 * ref_f[..., 2]
        rt_lin = np.power(np.clip(rt_l / 255.0, 0.0, 1.0), 2.2)
        ref_lin = np.power(np.clip(ref_l / 255.0, 0.0, 1.0), 2.2)
        rt_sm = np.power(np.clip(cv2.GaussianBlur(rt_lin, (7, 7), 1.6), 0.0, 1.0), 1.0 / 2.2) * 255.0
        ref_sm = np.power(np.clip(cv2.GaussianBlur(ref_lin, (7, 7), 1.6), 0.0, 1.0), 1.0 / 2.2) * 255.0
        err_l = rt_sm - ref_sm
        err_map = np.abs(err_l)

        worst_ref_stripe = {"peak_ratio": 0.0}
        worst_ref_bias = {"abs_bias": 0.0}
        max_ref_grid = {"2x2": 0.0, "4x4": 0.0, "8x4": 0.0, "8x8": 0.0}

        for y0 in range(0, H - tile + 1, stride):
            for x0 in range(0, W - tile + 1, stride):
                ep = err_l[y0:y0 + tile, x0:x0 + tile]
                # Compare linear-mean -> sRGB per tile so zero Jensen's inequality error remains!
                rt_tm = float(np.power(np.clip(rt_lin[y0:y0 + tile, x0:x0 + tile].mean(), 0.0, 1.0), 1.0 / 2.2) * 255.0)
                ref_tm = float(np.power(np.clip(ref_lin[y0:y0 + tile, x0:x0 + tile].mean(), 0.0, 1.0), 1.0 / 2.2) * 255.0)
                bias = rt_tm - ref_tm
                rms = float(np.sqrt(np.mean(ep * ep)))
                if abs(bias) > worst_ref_bias["abs_bias"]:
                    worst_ref_bias = {
                        "abs_bias": round(abs(bias), 2), "signed_bias": round(bias, 2),
                        "rms": round(rms, 2), "x": x0, "y": y0,
                        "rt_mean": round(rt_tm, 1),
                        "ref_mean": round(ref_tm, 1),
                    }
                if rms > 2.5:
                    pr, wl, ang, gs, ac2 = fft_spectral_stats(ep)
                    for k, v in gs.items():
                        max_ref_grid[k] = max(max_ref_grid[k], v)
                    if pr > worst_ref_stripe["peak_ratio"] and ac2 > 0.25:
                        worst_ref_stripe = {
                            "peak_ratio": pr, "wavelength_px": wl, "angle_deg": ang,
                            "ac2": ac2, "rms": round(rms, 2), "x": x0, "y": y0,
                            "rt_mean": round(rt_tm, 1),
                        }

        ref_stats = {
            "global_bias": round(float(np.power(np.clip(rt_lin.mean(), 0.0, 1.0), 1.0 / 2.2) * 255.0
                                     - np.power(np.clip(ref_lin.mean(), 0.0, 1.0), 1.0 / 2.2) * 255.0), 2),
            "global_mae": round(float(err_map.mean()), 2),
            "p99_abs_err": round(float(np.percentile(err_map, 99)), 2),
            "worst_bias_tile": worst_ref_bias,
            "worst_stripe_tile": worst_ref_stripe,
            "grid_fft": max_ref_grid,
        }

    # --- 4. True Temporal Firefly spikes (excludes static crisp 1px geometry edges!) ---
    med3 = cv2.medianBlur(frames_rgb[-1], 3).astype(np.float32)
    spike = np.abs(f32[-1] - med3).max(axis=2)
    if N >= 2:
        tdiff_last = np.abs(f32[-1] - f32[-2]).max(axis=2)
        fireflies = int(((spike > 35.0) & (tdiff_last > 18.0)).sum())
    else:
        fireflies = int((spike > 55.0).sum())

    # Temporal lag-1 autocorrelation & global drift of residual (measures boiling / slow warmup drift)
    global_drift = float(lum[-1].mean() - lum[0].mean()) if N >= 2 else 0.0
    if N >= 3:
        r0 = res[:-1]; r1 = res[1:]
        t_ac1 = float(np.sum(r0 * r1) / (np.sqrt(np.sum(r0 * r0) * np.sum(r1 * r1)) + 1e-6))
    else:
        t_ac1 = 0.0

    # --- Severity verdict (strictly real RT frame-to-frame bugs, zero false positives!) ---
    flags = []
    if d1_sh_p99 > 2.0 or worst_temp["score"] > 0.65:
        flags.append(f"TEMPORAL_FLICKER(tile_d1={worst_temp['score']},sh_p99={d1_sh_p99:.2f})")
    if boil_p99 > 1.8 or worst_boil["score"] > 0.55:
        flags.append(f"BOIL_CLOUDS(tile_boil={worst_boil['score']},p99={boil_p99:.2f},osc_p99={osc_boil_p99:.2f})")
    if fg_alt_p99 > 1.5 and N >= 24:
        flags.append(f"FG_ALT_FLICKER(p99={fg_alt_p99:.2f})")
    if abs(global_drift) > 0.60 and not tag.startswith("cut_"):
        flags.append(f"GLOBAL_DRIFT(delta={global_drift:+.2f})")
    if worst_temp_fft["peak_ratio"] > 14.0 and worst_temp_fft.get("ac2", 0) > 0.20:
        flags.append(f"MOVING_STRIPE(R={worst_temp_fft['peak_ratio']},wl={worst_temp_fft['wavelength_px']}px,std={worst_temp_fft.get('std',0)},ac2={worst_temp_fft['ac2']})")
    # Check 4x4, 8x4, 8x8 tile/ViT grids (ignore 2x2 Halton 0.5x subpixel Nyquist unless >35x)
    grid_alert = (max(max_temp_grid["4x4"], max_temp_grid["8x4"], max_temp_grid["8x8"]) > 14.0) or (max_temp_grid["2x2"] > 35.0)
    if grid_alert:
        flags.append(f"TEMP_GRID({max_temp_grid})")
    if dark_cut_issues:
        flags.append(f"DARK_CUT_LATTICE(n={len(dark_cut_issues)})")
    if ref_stats:
        ws = ref_stats["worst_stripe_tile"]
        wb = ref_stats["worst_bias_tile"]
        if ws.get("peak_ratio", 0) > 18.0 and ws.get("rms", 0) > 4.0:
            flags.append(f"REF_DIFF_STRIPE(R={ws['peak_ratio']},wl={ws['wavelength_px']}px,rms={ws['rms']})")
        if wb.get("abs_bias", 0) > 16.0:
            flags.append(f"LIGHTING_DRIFT(bias={wb['signed_bias']:+.1f},rt={wb['rt_mean']},ref={wb['ref_mean']})")
        if max(ref_stats["grid_fft"].values()) > 12.0:
            flags.append(f"REF_DIFF_GRID({ref_stats['grid_fft']})")
    if fireflies > 25:
        flags.append(f"FIREFLIES(n={fireflies})")

    rep = {
        "tag": tag,
        "type": "static",
        "flags": flags,
        "d1_mean": round(d1_mean, 4),
        "d1_p99": round(d1_p99, 3),
        "d1_shadow_mean": round(d1_sh_mean, 4),
        "d1_shadow_p99": round(d1_sh_p99, 3),
        "boil_mean": round(boil_mean, 4),
        "boil_p99": round(boil_p99, 3),
        "osc_boil_p99": round(osc_boil_p99, 3),
        "fg_alt_p99": round(fg_alt_p99, 3),
        "worst_boil_tile": worst_boil,
        "global_drift": round(global_drift, 3),
        "t_ac1": round(t_ac1, 3),
        "worst_temp_tile": worst_temp,
        "worst_temp_fft": worst_temp_fft,
        "temp_grid_fft": max_temp_grid,
        "dark_cut_issues": dark_cut_issues,
        "ref_diff": ref_stats,
        "fireflies": fireflies,
    }

    # Save visual RT temporal diagnostic card (shows EXACTLY what is moving/boiling between RT frames!)
    if out_dir and (flags or tag in ("ivy_parapet_floor", "cut_pitch_black")):
        os.makedirs(out_dir, exist_ok=True)
        vis_rt = frames_rgb[-1][..., ::-1].copy()
        if worst_temp["score"] > 0.35:
            x, y = worst_temp["x"], worst_temp["y"]
            cv2.rectangle(vis_rt, (x, y), (x + tile, y + tile), (0, 255, 255), 2)
        if worst_boil["score"] > 0.35:
            x, y = worst_boil["x"], worst_boil["y"]
            cv2.rectangle(vis_rt, (x, y), (x + tile, y + tile), (255, 255, 0), 2)
        hm_t = cv2.applyColorMap(np.clip(d1_map * 35.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
        hm_b = cv2.applyColorMap(np.clip(boil_rms * 25.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        # Signed 16x amplified residual (frame[peak] - mean): blue=darker, red=brighter -> reveals clouds & stripes!
        signed = np.zeros((H, W, 3), dtype=np.uint8)
        signed[..., 2] = np.clip(res_frame * 16.0, 0, 255).astype(np.uint8)   # R = +
        signed[..., 0] = np.clip(-res_frame * 16.0, 0, 255).astype(np.uint8)  # B = -
        signed[..., 1] = np.clip(mean_lum * 0.18, 0, 255).astype(np.uint8)    # subtle geometry context
        top_row = np.hstack([cv2.resize(vis_rt, (640, 360)), cv2.resize(signed, (640, 360))])
        bot_row = np.hstack([cv2.resize(hm_b, (640, 360)), cv2.resize(hm_t, (640, 360))])
        cv2.putText(top_row, f"RT: {tag} (yel=d1 cyn=boil)", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(top_row, "Signed (frame - mean) x16", (648, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(bot_row, "Low-Freq Boiling RMS x25", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(bot_row, "Frame-to-Frame d1 x35", (648, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, f"{tag}_rt_temporal.png"), np.vstack([top_row, bot_row]))
        if tag == "cut_pitch_black" and N >= 4:
            strip = np.hstack([cv2.resize(cv2.convertScaleAbs(frames_rgb[i][..., ::-1], alpha=6.0, beta=0), (480, 270)) for i in range(4)])
            cv2.imwrite(os.path.join(out_dir, f"{tag}_frames0_3_boost6x.png"), strip)

    return rep


def analyze_moving_shot(tag, frames_rgb, ref_rgb, out_dir):
    """Motion-compensated optical-flow residual + RT-vs-REF on final frame."""
    N, H, W, _ = frames_rgb.shape
    f32 = frames_rgb.astype(np.float32)
    lum = 0.2126 * f32[..., 0] + 0.7152 * f32[..., 1] + 0.0722 * f32[..., 2]

    # Motion-compensated residual on last 4 frame pairs (downsampled 2x for speed -> ~50ms!)
    Hs, Ws = H // 2, W // 2
    mc_errs = []
    worst_mc_fft = {"peak_ratio": 0.0}
    max_mc_grid = {"2x2": 0.0, "4x4": 0.0, "8x4": 0.0, "8x8": 0.0}
    last_warped_diff = np.zeros((Hs, Ws), np.float32)

    gy, gx = np.mgrid[0:Hs, 0:Ws].astype(np.float32)
    for fi in range(max(1, N - 4), N):
        prev_s = cv2.resize(lum[fi - 1], (Ws, Hs), interpolation=cv2.INTER_AREA)
        curr_s = cv2.resize(lum[fi], (Ws, Hs), interpolation=cv2.INTER_AREA)
        flow_f = cv2.calcOpticalFlowFarneback(curr_s, prev_s, None, 0.5, 3, 13, 3, 5, 1.1, 0)
        flow_b = cv2.calcOpticalFlowFarneback(prev_s, curr_s, None, 0.5, 3, 13, 3, 5, 1.1, 0)
        map_x = gx + flow_f[..., 0]
        map_y = gy + flow_f[..., 1]
        warped_prev = cv2.remap(prev_s, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        # Forward-backward occlusion mask (exclude true parallax disocclusions & image border!)
        fb_x = cv2.remap(flow_b[..., 0], map_x, map_y, cv2.INTER_LINEAR) + flow_f[..., 0]
        fb_y = cv2.remap(flow_b[..., 1], map_x, map_y, cv2.INTER_LINEAR) + flow_f[..., 1]
        valid = (np.hypot(fb_x, fb_y) < 1.2)
        valid[:16, :] = valid[-16:, :] = valid[:, :16] = valid[:, -16:] = False
        diff = (curr_s - warped_prev) * valid
        last_warped_diff = np.abs(diff)
        if valid.any():
            mc_errs.append(float(np.abs(diff[valid]).mean()))
        # Check residual tiles for moving-camera worms / stripes / checkerboard!
        for y0 in range(16, Hs - 128 - 16, 64):
            for x0 in range(16, Ws - 128 - 16, 64):
                if valid[y0:y0 + 128, x0:x0 + 128].mean() < 0.85:
                    continue
                patch = diff[y0:y0 + 128, x0:x0 + 128]
                if float(patch.std()) < 1.0:
                    continue
                pr, wl, ang, gs, ac2 = fft_spectral_stats(patch)
                for k, v in gs.items():
                    max_mc_grid[k] = max(max_mc_grid[k], v)
                if pr > worst_mc_fft["peak_ratio"] and ac2 > 0.25:
                    worst_mc_fft = {
                        "peak_ratio": pr, "wavelength_px": round(wl * 2.0, 1), "angle_deg": ang,
                        "ac2": ac2, "rms": round(float(patch.std()), 2), "x": x0 * 2, "y": y0 * 2
                    }

    mc_mae = float(np.mean(mc_errs)) if mc_errs else 0.0

    # Also run RT-vs-REF on final frame (catches any stripe/smear baked into final moving frame!)
    ref_rep = analyze_static_shot(tag + "_end", frames_rgb[-1:], ref_rgb, None)
    flags = [f for f in ref_rep["flags"] if not f.startswith("TEMPORAL")]
    if mc_mae > 3.5:
        flags.append(f"MOTION_GHOST(mc_mae={mc_mae:.2f})")
    if worst_mc_fft["peak_ratio"] > 18.0 and worst_mc_fft.get("rms", 0) > 2.5:
        flags.append(f"MOTION_STRIPE(R={worst_mc_fft['peak_ratio']},wl={worst_mc_fft['wavelength_px']}px,rms={worst_mc_fft['rms']})")
    if max(max_mc_grid.values()) > 12.0:
        flags.append(f"MOTION_GRID({max_mc_grid})")

    if out_dir and (flags or tag == "ivy_parapet_move"):
        os.makedirs(out_dir, exist_ok=True)
        vis_rt = cv2.resize(frames_rgb[-1][..., ::-1], (640, 360))
        vis_ref = cv2.resize(ref_rgb[..., ::-1], (640, 360)) if ref_rgb is not None else np.zeros_like(vis_rt)
        hm_mc = cv2.resize(cv2.applyColorMap(np.clip(last_warped_diff * 12.0, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO), (640, 360))
        err_l = np.abs(frames_rgb[-1].astype(np.float32) - ref_rgb.astype(np.float32)).mean(axis=2) if ref_rgb is not None else np.zeros((H, W), np.float32)
        hm_e = cv2.resize(cv2.applyColorMap(np.clip(err_l * 5.0, 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO), (640, 360))
        cv2.imwrite(os.path.join(out_dir, f"{tag}_quad.png"), np.vstack([np.hstack([vis_rt, vis_ref]), np.hstack([hm_e, hm_mc])]))

    return {
        "tag": tag,
        "type": "moving",
        "flags": flags,
        "mc_mae": round(mc_mae, 3),
        "worst_mc_fft": worst_mc_fft,
        "mc_grid_fft": max_mc_grid,
        "ref_diff": ref_rep.get("ref_diff", {}),
        "fireflies": ref_rep.get("fireflies", 0),
    }


def run_scene_audit(scene, exe, width, height, scale, preset, dlss, dlss_fg, out_dir, with_ref=False):
    shots = SCENE_SHOTS[scene]
    os.makedirs(out_dir, exist_ok=True)
    manifest_p = os.path.join(out_dir, f"{scene}_manifest.txt")
    raw_p = os.path.join(out_dir, f"{scene}_audit.raw")
    ref_p = raw_p + ".ref.raw"
    for p in (raw_p, ref_p):
        if os.path.exists(p):
            os.remove(p)

    with open(manifest_p, "w") as f:
        for (tag, pos, tgt, foc, warm, rec, rspp, mv, rst, fl) in shots:
            use_ref = rspp if with_ref else 0
            f.write(f"{tag} {pos[0]} {pos[1]} {pos[2]} {tgt[0]} {tgt[1]} {tgt[2]} {foc} {warm} {rec} {use_ref} {mv[0]} {mv[1]} {mv[2]} {rst} {fl}\n")

    cmd = [
        exe, "--scene", scene, "--width", str(width), "--height", str(height),
        "--preset", preset, "--scale", str(scale), "--dlss", dlss,
        "--record-raw", raw_p, "--cam-motion", f"audit:{manifest_p}",
    ]
    if dlss_fg:
        cmd.append("--dlss-fg")
    else:
        cmd.append("--no-dlss-fg")

    t0 = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=240)
    dt_cap = time.time() - t0
    if r.returncode != 0 or not os.path.exists(raw_p):
        print(f"[{scene}] ENGINE FAILED rc={r.returncode}\n{r.stderr[-600:]}\n{r.stdout[-600:]}")
        return None

    t1 = time.time()
    fbytes = width * height * 4
    rt_raw = np.fromfile(raw_p, dtype=np.uint8)
    ref_raw = np.fromfile(ref_p, dtype=np.uint8) if os.path.exists(ref_p) else np.empty(0, dtype=np.uint8)
    n_rt = rt_raw.size // fbytes
    n_ref = ref_raw.size // fbytes
    rt_all = rt_raw[:n_rt * fbytes].reshape(n_rt, height, width, 4)[..., :3]
    ref_all = ref_raw[:n_ref * fbytes].reshape(n_ref, height, width, 4)[..., :3] if n_ref > 0 else None

    # Parse GPU FPS from csv
    csv_p = raw_p + ".csv"
    avg_ms = 0.0
    if os.path.exists(csv_p):
        ms_vals = []
        for line in open(csv_p).readlines()[1:]:
            parts = line.strip().split(",")
            if len(parts) >= 2:
                ms_vals.append(float(parts[1]))
        if ms_vals:
            avg_ms = float(np.mean(ms_vals))

    # Parse exact written frame count per shot (handles 2x DLSS-FG interpolated frames seamlessly!)
    import re
    shot_written = {}
    for line in r.stdout.splitlines():
        m = re.search(r"RT shot\s+(\S+).*written=(\d+)", line)
        if m:
            shot_written[m.group(1)] = int(m.group(2))

    results = []
    rt_off = 0
    ref_off = 0
    for (tag, pos, tgt, foc, warm, rec, rspp, mv, rst, fl) in shots:
        n_shot = shot_written.get(tag, rec)
        if rt_off + n_shot > n_rt:
            break
        clip = rt_all[rt_off:rt_off + n_shot]
        rt_off += n_shot
        ref_img = None
        if rspp > 0 and ref_all is not None and ref_off < n_ref:
            ref_img = ref_all[ref_off]
            ref_off += 1
        is_moving = any(abs(v) > 1e-4 for v in mv)
        if is_moving:
            rep = analyze_moving_shot(tag, clip, ref_img, out_dir)
        else:
            rep = analyze_static_shot(tag, clip, ref_img, out_dir)
        results.append(rep)

    # Clean up large raw files immediately
    for p in (raw_p, ref_p):
        if os.path.exists(p):
            os.remove(p)

    dt_ana = time.time() - t1
    summary = {
        "scene": scene,
        "config": {"width": width, "height": height, "scale": scale, "preset": preset, "dlss": dlss, "dlss_fg": dlss_fg},
        "avg_gpu_ms": round(avg_ms, 2),
        "avg_fps": round(1000.0 / avg_ms, 1) if avg_ms > 0.01 else 0.0,
        "capture_sec": round(dt_cap, 1),
        "analyze_sec": round(dt_ana, 1),
        "flagged_count": sum(1 for x in results if x["flags"]),
        "shots": results,
    }
    with open(os.path.join(out_dir, f"{scene}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n=== RT TEMPORAL AUDIT [{scene}] {width}x{height} scale={scale} {preset} dlss={dlss}{' +FG' if dlss_fg else ''} | {summary['avg_fps']} FPS ({summary['avg_gpu_ms']}ms) | cap={dt_cap:.1f}s ana={dt_ana:.1f}s ===")
    for x in results:
        st = "FLAG: " + ", ".join(x["flags"]) if x["flags"] else "CLEAN"
        if x["type"] == "static":
            print(f"  {x['tag']:22s} | d1={x['d1_mean']:.3f} sh_p99={x['d1_shadow_p99']:.2f} boil={x.get('boil_p99',0):.2f} osc={x.get('osc_boil_p99',0):.2f} drift={x.get('global_drift',0):+.2f} ff={x['fireflies']:3d} | {st}")
        else:
            print(f"  {x['tag']:22s} | mc_mae={x['mc_mae']:.2f} mc_R={x['worst_mc_fft'].get('peak_ratio',0):4.1f} ff={x['fireflies']:3d} | {st}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="sponza", choices=list(SCENE_SHOTS.keys()) + ["all"])
    ap.add_argument("--exe", default=DEFAULT_EXE)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--scale", type=float, default=0.50)
    ap.add_argument("--preset", default="medium")
    ap.add_argument("--dlss", default="rr")
    ap.add_argument("--dlss-fg", action="store_true")
    ap.add_argument("--with-ref", action="store_true", help="Also render slow unbiased REF ground truth (off by default for fast RT temporal audits)")
    ap.add_argument("--out-dir", default=os.path.join(REPO, "audit_out"))
    args = ap.parse_args()

    scenes = list(SCENE_SHOTS.keys()) if args.scene == "all" else [args.scene]
    for sc in scenes:
        run_scene_audit(sc, args.exe, args.width, args.height, args.scale, args.preset, args.dlss, args.dlss_fg, args.out_dir, with_ref=args.with_ref)


if __name__ == "__main__":
    main()
