#!/usr/bin/env python3
"""
Fast Resident Shader-Iteration Daemon & Watcher for aether-engine.
Keeps Vulkan, NGX/DLSS, scene BLASes, and textures resident in VRAM so editing
any shader in shaders/ triggers dirty-only reload + live metric verify in <0.5s!

Usage:
  python scripts/dev_daemon.py --scene sponza --dlss rr --scale 0.50 --watch
  python scripts/dev_daemon.py --scene sponza --dlss rr --scale 0.50 --once "reload;verify 30"
"""
import argparse
import os
import subprocess
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHADER_DIR = os.path.join(REPO_ROOT, "shaders")


def locate_exe():
    cands = [
        os.path.join(REPO_ROOT, "build-fast", "cybrvybe_engine.exe"),
        os.path.join(REPO_ROOT, "build", "Release", "cybrvybe_engine.exe"),
    ]
    existing = [p for p in cands if os.path.exists(p)]
    return max(existing, key=lambda p: os.path.getmtime(p)) if existing else cands[-1]


def shader_mtimes():
    out = {}
    for fn in os.listdir(SHADER_DIR):
        if fn.endswith((".glsl", ".comp", ".rgen", ".rahit", ".rmiss")):
            p = os.path.join(SHADER_DIR, fn)
            try:
                out[fn] = os.path.getmtime(p)
            except OSError:
                pass
    return out


def send_cmd(proc, cmd):
    proc.stdin.write(cmd.strip() + "\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("Daemon exited unexpectedly")
        s = line.strip()
        if s.startswith(("OK ", "ERR ", "READY ")):
            return s
        print(f"  [engine] {s}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="sponza")
    ap.add_argument("--dlss", default="rr")
    ap.add_argument("--scale", type=float, default=0.50)
    ap.add_argument("--width", type=int, default=1920)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--watch", action="store_true", help="Auto-reload + verify whenever any file in shaders/ is saved")
    ap.add_argument("--once", default="", help="Semicolon-separated daemon commands to run and exit")
    args = ap.parse_args()

    exe = locate_exe()
    cmd = [
        exe, "--daemon", "--scene", args.scene, "--realtime", "--dlss", args.dlss,
        "--width", str(args.width), "--height", str(args.height), "--scale", f"{args.scale:.2f}",
    ]
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("Daemon failed to start")
            s = line.strip()
            if s.startswith("READY "):
                print(f"[daemon] {s} (booted in {time.perf_counter() - t0:.2f}s)")
                break
            elif s.startswith("ERR "):
                raise RuntimeError(s)

        if args.once:
            for c in [x.strip() for x in args.once.split(";") if x.strip()]:
                print(f">>> {c}")
                print("<<<", send_cmd(proc, c))
            send_cmd(proc, "quit")
            return 0

        if args.watch:
            print(f"[daemon] Watching {SHADER_DIR} (Ctrl+C to stop)...")
            print("<<<", send_cmd(proc, f"verify {args.frames}"))
            last = shader_mtimes()
            while True:
                time.sleep(0.15)
                cur = shader_mtimes()
                changed = [k for k, v in cur.items() if last.get(k) != v]
                if changed:
                    last = cur
                    print(f"\n[watch] Changed: {', '.join(changed)}")
                    r1 = send_cmd(proc, "reload")
                    print(f"  {r1}")
                    if r1.startswith("OK "):
                        r2 = send_cmd(proc, f"verify {args.frames}")
                        print(f"  {r2}")
        else:
            print("[daemon] Interactive mode (commands: reload, verify [N], bench [N], dlss rr|sr|off, scale X, scene NAME, png PATH, quit)")
            for line in sys.stdin:
                c = line.strip()
                if not c:
                    continue
                res = send_cmd(proc, c)
                print(res)
                if c in ("quit", "exit"):
                    break
    except KeyboardInterrupt:
        try:
            send_cmd(proc, "quit")
        except Exception:
            pass
    finally:
        proc.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
