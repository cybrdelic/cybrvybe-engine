#!/usr/bin/env python3
"""
CYBRVYBE Fast Dev-Iteration CLI (`scripts/dev_iter.py`)
-------------------------------------------------------
1-command incremental Ninja build + parallel SPIR-V self-test + rapid single-process
1080p PNG/MP4 multi-shot capture & 1:1 native pixel crop generator.

Examples:
  # Fast build + parallel 26-shader SPIR-V check (~0.5 - 2.0s total):
  python scripts/dev_iter.py --build --test

  # Render 2 showcase frames directly to 1080p PNGs in ONE process (zero .raw I/O!):
  python scripts/dev_iter.py --shots "sponza:photo-raindrop-closeup:36:renders/dev_water.png;cars:photo-daytime-cars-rain:30:renders/dev_cars.png"
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def locate_exe():
    cands = [
        os.path.join(REPO_ROOT, "build-fast", "cybrvybe_engine.exe"),
        os.path.join(REPO_ROOT, "build", "Release", "cybrvybe_engine.exe"),
    ]
    existing = [p for p in cands if os.path.exists(p)]
    return max(existing, key=lambda p: os.path.getmtime(p)) if existing else cands[-1]


def sync_shaders_to(exe_path):
    src = os.path.join(REPO_ROOT, "shaders")
    dst_dirs = [os.path.join(os.path.dirname(exe_path), "shaders")]
    rel_shaders = os.path.join(REPO_ROOT, "build", "Release", "shaders")
    if os.path.isdir(os.path.join(REPO_ROOT, "build", "Release")) and os.path.normcase(rel_shaders) != os.path.normcase(dst_dirs[0]):
        dst_dirs.append(rel_shaders)
    copied = 0
    for dst in dst_dirs:
        os.makedirs(dst, exist_ok=True)
        for fn in os.listdir(src):
            if fn.endswith((".glsl", ".comp", ".rgen", ".rahit", ".rmiss", ".rchit", ".vert", ".frag")):
                s = os.path.join(src, fn)
                d = os.path.join(dst, fn)
                if not os.path.exists(d) or os.path.getmtime(s) > os.path.getmtime(d):
                    shutil.copy2(s, d)
                    copied += 1
    return copied


def get_msvc_env(ninja_dir, vcvars):
    cache_p = os.path.join(ninja_dir, ".vcvars_env.json")
    if os.path.exists(cache_p):
        try:
            with open(cache_p, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if "INCLUDE" in cached and "LIB" in cached:
                env = os.environ.copy()
                env.update(cached)
                return env
        except Exception:
            pass
    out = subprocess.check_output(f'call "{vcvars}" >nul && set', shell=True, text=True)
    captured = {}
    for line in out.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k.upper() in ("INCLUDE", "LIB", "LIBPATH", "PATH", "WINDOWSSDKDIR", "VCTOOLSINSTALLDIR"):
                captured[k] = v
    try:
        with open(cache_p, "w", encoding="utf-8") as f:
            json.dump(captured, f)
    except Exception:
        pass
    env = os.environ.copy()
    env.update(captured)
    return env


def fast_build(build_all=False):
    t0 = time.perf_counter()
    ninja_dir = os.path.join(REPO_ROOT, "build-fast")
    vs_dir = os.path.join(REPO_ROOT, "build")
    vcvars = r"C:\VSBuildTools\VC\Auxiliary\Build\vcvars64.bat"
    env = None
    targets = ["cybrvybe_engine", "cybrvybe_studio"] if build_all else ["cybrvybe_engine"]
    use_ninja = os.path.exists(os.path.join(ninja_dir, "build.ninja")) and (
        "INCLUDE" in os.environ or os.path.exists(vcvars)
    )
    if use_ninja:
        if "INCLUDE" not in os.environ:
            env = get_msvc_env(ninja_dir, vcvars)
        cmd = ["cmake", "--build", ninja_dir, "--target"] + targets
    else:
        cmd = ["cmake", "--build", vs_dir, "--config", "Release", "--target"] + targets
    res = subprocess.run(cmd, cwd=REPO_ROOT, env=env)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        sys.exit(res.returncode)
    if use_ninja and build_all:
        rel_dir = os.path.join(vs_dir, "Release")
        if os.path.isdir(rel_dir):
            for bin_name in ("cybrvybe_engine.exe", "cybrvybe_studio.exe"):
                src_bin = os.path.join(ninja_dir, bin_name)
                dst_bin = os.path.join(rel_dir, bin_name)
                if os.path.exists(src_bin):
                    prev_bin = dst_bin + ".prev"
                    if os.path.exists(prev_bin):
                        try:
                            os.remove(prev_bin)
                        except OSError:
                            pass
                    for attempt in range(4):
                        try:
                            shutil.copy2(src_bin, dst_bin)
                            break
                        except OSError as exc:
                            try:
                                if os.path.exists(dst_bin):
                                    os.replace(dst_bin, prev_bin)
                                shutil.copy2(src_bin, dst_bin)
                                break
                            except OSError:
                                if attempt == 3:
                                    print(f"[dev_iter] Note: skipped syncing {bin_name} to build/Release ({exc})")
                                else:
                                    time.sleep(0.25)
    label = "engine + studio + Release sync" if build_all else "cybrvybe_engine"
    print(f"[dev_iter] Incremental C++ build ({label}) finished in {dt:.2f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true", help="Incremental C++ build (uses Ninja build-fast when present)")
    ap.add_argument("--all", "--studio", dest="build_all", action="store_true", help="Also link cybrvybe_studio.exe and sync binaries to build/Release")
    ap.add_argument("--test", action="store_true", help="Run parallel 26-shader --self-test")
    ap.add_argument("--verify", action="store_true", help="Run full 6-gate 1080p HW-RT RTX regression suite")
    ap.add_argument("--verify-fast", action="store_true", help="Run fast 4-gate Sponza 1080p HW-RT RR/SR/Rain/Fire regression suite")
    ap.add_argument("--shots", type=str, default="", help="Semicolon-separated scene:motion:frames:out.png[@f0,f1] specs")
    ap.add_argument("--scale", type=float, default=0.67, help="DLSS-RR internal render scale (default 0.67)")
    ap.add_argument("--compute-rt", action="store_true", help="Force Compute-RayQuery fallback instead of cached HW-RT + Ada SER")
    ap.add_argument("--hw-rt", action="store_true", help="Use VK_KHR_ray_tracing_pipeline .rgen (default)")
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    args = ap.parse_args()

    if args.build:
        fast_build(build_all=args.build_all)

    exe = locate_exe()
    n_sync = sync_shaders_to(exe)
    if n_sync:
        print(f"[dev_iter] Synced {n_sync} modified shader file(s)")

    if args.test:
        t0 = time.perf_counter()
        res = subprocess.run([exe, "--self-test"], cwd=REPO_ROOT)
        dt = time.perf_counter() - t0
        print(f"[dev_iter] --self-test finished in {dt:.2f}s (rc={res.returncode})")
        if res.returncode != 0:
            return res.returncode

    if args.shots:
        import tempfile
        t0 = time.perf_counter()
        lines = []
        for item in args.shots.split(";"):
            item = item.strip()
            if not item:
                continue
            parts = item.split(":", 3)
            if len(parts) != 4:
                raise ValueError(f"Bad --shots entry '{item}' (expected scene:motion:frames:outPath)")
            lines.append(f'{parts[0]} {parts[1]} {parts[2]} "{parts[3]}"\n')
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.writelines(lines)
            manifest_path = tf.name
        try:
            cmd = [
                exe, "--headless", "--realtime", "--preset", "high", "--dlss", "rr", "--no-dlss-fg",
                "--width", str(args.width), "--height", str(args.height),
                "--scale", f"{args.scale:.2f}",
                "--record-batch", manifest_path,
            ]
            shot_env = os.environ.copy()
            if args.compute_rt:
                shot_env["AETHER_COMPUTE_RT"] = "1"
            res = subprocess.run(cmd, cwd=REPO_ROOT, env=shot_env)
        finally:
            try:
                os.remove(manifest_path)
            except OSError:
                pass
        dt = time.perf_counter() - t0
        print(f"[dev_iter] Batch shots completed in {dt:.2f}s (rc={res.returncode})")
        if res.returncode != 0:
            return res.returncode

    if args.verify_fast:
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "scripts", "verify_rtx.py"), "--fast"], cwd=REPO_ROOT)
        dt = time.perf_counter() - t0
        print(f"[dev_iter] verify_rtx.py --fast completed in {dt:.2f}s (rc={res.returncode})")
        if res.returncode != 0 or not args.verify:
            return res.returncode

    if args.verify:
        t0 = time.perf_counter()
        res = subprocess.run([sys.executable, os.path.join(REPO_ROOT, "scripts", "verify_rtx.py")], cwd=REPO_ROOT)
        dt = time.perf_counter() - t0
        print(f"[dev_iter] verify_rtx.py completed in {dt:.2f}s (rc={res.returncode})")
        return res.returncode

    return 0


if __name__ == "__main__":
    sys.exit(main())
