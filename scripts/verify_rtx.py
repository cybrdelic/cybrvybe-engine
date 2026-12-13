#!/usr/bin/env python3
"""
CYBRVYBE Engine RTX Regression Suite (1-command verification gate).
Runs --self-test + key real-time scenes (Sponza DLSS-RR/SR parity, Jungle Ruins,
Automotive Showroom) and fails immediately if FPS, shadow GI brightness, or
temporal stability regress.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def locate_exe():
    cands = [
        os.path.join(REPO_ROOT, "build-fast", "cybrvybe_engine.exe"),
        os.path.join(REPO_ROOT, "build", "Release", "cybrvybe_engine.exe"),
    ]
    existing = [p for p in cands if os.path.exists(p)]
    if not existing:
        return cands[-1]
    return max(existing, key=lambda p: os.path.getmtime(p))


EXE_PATH = locate_exe()


def sync_shaders():
    src = os.path.join(REPO_ROOT, "shaders")
    dst_dir = os.path.join(os.path.dirname(EXE_PATH), "shaders")
    os.makedirs(dst_dir, exist_ok=True)
    for fn in os.listdir(src):
        if fn.endswith((".comp", ".glsl", ".rgen", ".rahit", ".rmiss")):
            s = os.path.join(src, fn)
            d = os.path.join(dst_dir, fn)
            if not os.path.exists(d) or os.path.getmtime(s) > os.path.getmtime(d):
                shutil.copy2(s, d)


def luma(rgb):
    return 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]


def run_scene_gate(tag, scene, dlss, frames=45, width=1920, height=1080, scale=0.60, motion="static", game_fx=False):
    with tempfile.TemporaryDirectory(prefix="cybrvybe_rtx_") as tmpdir:
        raw_path = os.path.join(tmpdir, f"{tag}.raw")
        cmd = [
            EXE_PATH, "--headless", "--scene", scene, "--realtime", "--dlss", dlss,
            "--width", str(width), "--height", str(height), "--scale", f"{scale:.2f}",
            "--frames", str(frames), "--cam-motion", motion, "--record-raw", raw_path,
        ]
        if game_fx:
            cmd.append("--game-fx")
        res = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        out = res.stdout + "\n" + res.stderr
        if res.returncode != 0 or not os.path.exists(raw_path):
            raise RuntimeError(f"[{tag}] failed (rc={res.returncode}):\n{out[-800:]}")
        m = re.search(r"avg=([0-9.]+) ms \(([0-9.]+) FPS\)", out)
        fps = float(m.group(2)) if m else 0.0
        ms = float(m.group(1)) if m else 0.0
        arr = np.fromfile(raw_path, dtype=np.uint8).reshape((-1, height, width, 4))
        idx = min(42, len(arr) - 2)
        f0 = arr[idx, :, :, :3].astype(np.float32)
        f1 = arr[idx + 1, :, :, :3].astype(np.float32)
        L0 = luma(f0)
        L1 = luma(f1)
        diff = np.abs(L1 - L0)
        metrics = {
            "fps": fps,
            "ms": ms,
            "mean": float(L0.mean()),
            "diff": float(diff.mean()),
            "pct20": float((diff > 20.0).mean() * 100.0),
            "L_curt": float(L0[400:700, 0:160].mean()),
            "R_curt": float(L0[400:700, 1760:1920].mean()),
            "L_col": float(L0[450:900, 220:360].mean()),
            "nans": int(np.isnan(L0).sum()),
        }
        return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-sync", action="store_true", help="Skip copying shaders/ to output shaders/")
    ap.add_argument("--skip-fps", action="store_true", help="Skip strict FPS floors (useful when sharing the GPU)")
    ap.add_argument("--fast", action="store_true", help="Fast ~12s 540p Compute-RT 6-gate verification mode for rapid iteration")
    ap.add_argument("--compute-rt", action="store_true", help="Use Compute-RayQuery (skips 13s nvoglv64 .rgen JIT)")
    ap.add_argument("--legacy-raw", action="store_true", help="Use legacy 5-process .raw disk-dump path")
    ap.add_argument("--width", type=int, default=0, help="Output width override (default 1920, or 960 with --fast)")
    ap.add_argument("--height", type=int, default=0, help="Output height override (default 1080, or 540 with --fast)")
    ap.add_argument("--frames", type=int, default=0, help="Measured frames per scene gate (default 45, or 16 with --fast)")
    args = ap.parse_args()

    exe_path = locate_exe()
    if not os.path.exists(exe_path):
        print(f"ERROR: {exe_path} not found. Build Release first.", file=sys.stderr)
        return 2

    if not args.no_sync:
        src = os.path.join(REPO_ROOT, "shaders")
        dst_dir = os.path.join(os.path.dirname(exe_path), "shaders")
        os.makedirs(dst_dir, exist_ok=True)
        for fn in os.listdir(src):
            if fn.endswith((".comp", ".glsl", ".rgen", ".rahit", ".rmiss")):
                s = os.path.join(src, fn)
                d = os.path.join(dst_dir, fn)
                if not os.path.exists(d) or os.path.getmtime(s) > os.path.getmtime(d):
                    shutil.copy2(s, d)

    # Fast single-process path: 1 Vulkan/NGX init, 1 Sponza load for RR+SR, zero 1.44 GB .raw disk I/O!
    # Note: Keep HW-RT + Ada SER enabled by default (loads from vulkan_pipelines.bin in ~1.5s and runs 2-3x faster than Compute-RT).
    if not args.legacy_raw:
        vw = args.width if args.width > 0 else 1920
        vh = args.height if args.height > 0 else 1080
        vf = args.frames if args.frames > 0 else (28 if args.fast else 45)
        cmd = [exe_path, "--verify-rtx", "--width", str(vw), "--height", str(vh), "--frames", str(vf)]
        if args.fast:
            cmd.append("--fast-gates")
        if args.skip_fps or args.fast:
            cmd.append("--skip-fps")
        run_env = os.environ.copy()
        if args.compute_rt:
            run_env["AETHER_COMPUTE_RT"] = "1"
        res = subprocess.run(cmd, cwd=REPO_ROOT, env=run_env)
        return res.returncode

    print("=== 1. Running --self-test ===")
    st = subprocess.run([EXE_PATH, "--self-test"], cwd=REPO_ROOT, capture_output=True, text=True)
    if st.returncode != 0 or "All Self-Tests Passed" not in (st.stdout + st.stderr):
        print(st.stdout, st.stderr)
        print("FAIL: --self-test failed!", file=sys.stderr)
        return 1
    print("PASS: --self-test (all compute shaders + ECS/Physics/Skeleton)")

    failures = []

    def check(cond, msg):
        if not cond:
            failures.append(msg)
            print(f"  [FAIL] {msg}")

    def check_fps(fps_val, min_fps, tag):
        if not args.skip_fps:
            check(fps_val >= min_fps, f"{tag} FPS {fps_val:.1f} < {min_fps:.1f}")

    print("=== 2. Running RTX Real-Time Regression Gates (1080p scale=0.60) ===")
    sp_rr = run_scene_gate("sponza_rr", "sponza", "rr")
    print(f"sponza_rr  : {sp_rr['fps']:5.1f} FPS ({sp_rr['ms']:5.2f}ms) | mean={sp_rr['mean']:5.2f} L_curt={sp_rr['L_curt']:4.1f} R_curt={sp_rr['R_curt']:4.1f} L_col={sp_rr['L_col']:4.1f} | diff={sp_rr['diff']:.3f} pct>20={sp_rr['pct20']:.4f}%")
    check_fps(sp_rr["fps"], 35.0, "sponza_rr")
    check(sp_rr["mean"] >= 58.0, f"sponza_rr mean {sp_rr['mean']:.2f} < 58.0")
    check(sp_rr["L_curt"] >= 12.0, f"sponza_rr L_curt {sp_rr['L_curt']:.1f} < 12.0")
    check(sp_rr["R_curt"] >= 16.0, f"sponza_rr R_curt {sp_rr['R_curt']:.1f} < 16.0")
    check(sp_rr["L_col"] >= 40.0, f"sponza_rr L_col {sp_rr['L_col']:.1f} < 40.0")
    check(sp_rr["diff"] <= 0.25, f"sponza_rr diff {sp_rr['diff']:.3f} > 0.25")
    check(sp_rr["pct20"] <= 0.01, f"sponza_rr pct>20 {sp_rr['pct20']:.4f}% > 0.01%")

    sp_sr = run_scene_gate("sponza_sr", "sponza", "sr")
    print(f"sponza_sr  : {sp_sr['fps']:5.1f} FPS ({sp_sr['ms']:5.2f}ms) | mean={sp_sr['mean']:5.2f} | diff={sp_sr['diff']:.3f} pct>20={sp_sr['pct20']:.4f}%")
    check_fps(sp_sr["fps"], 35.0, "sponza_sr")
    check(abs(sp_sr["mean"] - sp_rr["mean"]) <= 5.0, f"DLSS-SR/RR mean drift {abs(sp_sr['mean'] - sp_rr['mean']):.2f} > 5.0")

    jg_rr = run_scene_gate("jungle_rr", "jungle_ruins", "rr")
    print(f"jungle_rr  : {jg_rr['fps']:5.1f} FPS ({jg_rr['ms']:5.2f}ms) | mean={jg_rr['mean']:5.2f} | diff={jg_rr['diff']:.3f} pct>20={jg_rr['pct20']:.4f}%")
    check_fps(jg_rr["fps"], 22.0, "jungle_rr")
    check(jg_rr["mean"] >= 42.0, f"jungle_rr mean {jg_rr['mean']:.2f} < 42.0")
    check(jg_rr["diff"] <= 0.30, f"jungle_rr diff {jg_rr['diff']:.3f} > 0.30")
    check(jg_rr["pct20"] <= 0.01, f"jungle_rr pct>20 {jg_rr['pct20']:.4f}% > 0.01%")

    cars_rr = run_scene_gate("cars_rr", "cars", "rr")
    print(f"cars_rr    : {cars_rr['fps']:5.1f} FPS ({cars_rr['ms']:5.2f}ms) | mean={cars_rr['mean']:5.2f} | diff={cars_rr['diff']:.3f} pct>20={cars_rr['pct20']:.4f}%")
    check_fps(cars_rr["fps"], 36.0, "cars_rr")
    check(cars_rr["mean"] >= 52.0, f"cars_rr mean {cars_rr['mean']:.2f} < 52.0")
    check(cars_rr["diff"] <= 0.15, f"cars_rr diff {cars_rr['diff']:.3f} > 0.15")
    check(cars_rr["pct20"] <= 0.01, f"cars_rr pct>20 {cars_rr['pct20']:.4f}% > 0.01%")

    if failures:
        print(f"\nREGRESSION SUITE FAILED ({len(failures)} checks failed).", file=sys.stderr)
        return 1
    print("\nALL RTX REGRESSION GATES PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
