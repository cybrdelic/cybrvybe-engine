# CYBR MOTION

**100% STRICT `CC0 1.0` Public Domain 76-muscle full-gravity humanoid active-ragdoll, true Zero-Root-Force (`0.0 N / 0.0 Nm`) GPU-trained neural RL locomotion, staircase/parkour, tactical weapons handling & skeletal retargeting module — powered by a Zero-Python Pure C++20 Native MuJoCo 3.3.7 Backend.**

Extracted from **CYBRVYBE / Aether Engine** into a standalone, engine-agnostic C++20 library (`cybr::motion`) + self-contained Python package (`cybr-motion`) with zero renderer, ECS, PyTorch, or non-CC0 mocap dependencies (**ZERO CMU, ZERO 100STYLE, ZERO LAFAN1, ZERO Mixamo**).

---

## Dual-Mode Strict CC0 1.0 Architecture (Phase 1 + Phase 2 V2)

1. **Phase 2 V2.6b — Sober True Zero-Root-Force (`0.0 N / 0.0 Nm`) Multi-Mode Strict-CC0 Real-Optical Neural RL (`192-D` + Built-In VCR)** (`ZeroRootCC0Controller` / C++20 `MotionCommand::useZeroRootPolicy = true`):
   - Fine-tuned to **`80.0M` GPU physics steps** on RTX 4060 with **1:1 built-in Vestibulo-Collic Reflex (VCR)** world-horizon head stabilization across GPU training, Python CPU, and C++20, structurally sober upper-body residual authority (`spine bend ±5.7°`, `spine pitch ±9.2°`, `neck/head ±2.3°`, `arms ±6.9°`, full athletic legs `±34°`), velocity-gated world-space sober thorax/head/idle poise rewards, per-lane stair centerline tracking, and 63-D Rich Multi-Frame AMP **exclusively on real clinical optical `CC0 1.0` human mocap**:
     - **Riglet et al. (2024)** (*Nature Scientific Data*, 100 Hz Vicon optical walk/jog/sprint, `doi:10.6084/m9.figshare.25592865`, `CC0 1.0`)
     - **Lencioni et al. (2019)** (*Nature Scientific Data*, 200 Hz clinical optical stair ascent & stair descent, `doi:10.6084/m9.figshare.c.4494755`, `CC0 1.0`)
     - Quaternius/KinemIQ `CC0 1.0` idle, strafe & backpedal loops (`training/train_cc0_zero_root_rl.py`).
   - Exported to pure uncompressed float32 [`assets/cc0_zero_root_policy.npz`](assets/cc0_zero_root_policy.npz) (`1.04 MB`, auto-detects `185-D` or `192-D` with 7-point live terrain raycasts + built-in VCR + upper-body weapon manifold projection + internal rifle spine grav-comp + smooth armed idle handoff + 8-frame `q_ref` clip-switch crossfade + full `550 N` KO → floor get-up → Zero-Root RL recovery) — **zero PyTorch at runtime** in both Python and C++20 `NativeCpp`.
   - Verified zero-shot in the 76-muscle MuJoCo 3.3.7 Studio (`cybr_motion_cc0_zero_root.mp4`, **`1,610/1,610 = 100.0%` survival, `0` fractures across ALL 3 chapters at `0.0 N / 0.0 Nm` pelvis force**):
     - **CH1 Flat + 360° Omni + `135 N` Shove**: `700/700 (100.0%)`, `max_spd = 2.65 m/s`, `IDLE th_p = +1.5° / hd_p = +1.3° / th_r = 1.9°`, `WALK hd_p = -0.2° / hd_r = 4.0° / weave = 11.7 cm`, `CALM_STOP th_r = 1.4° (max 2.6°)`, `pkStress = 0.81`, `frac = 0`.
     - **CH2 Real Physical 17×34 cm Stairs**: `650/650 (100.0%)`, `end_x = 9.15 m`, hits **all 11/11 physical stair treads (`0` skipped)**, `max_pz = 1.99 m`, upright `th_p = +2.0° / th_r = 3.8° / hd_r = 3.4°`, `weave = 20.0 cm`, `frac = 0`.
     - **CH3 Armed `CYBR-MK18` Rifle Overlay (`use_live_torso=True`)**: `260/260 (100.0%)`, `12` full-auto rounds with Newton's 3rd Law recoil, **`31.9 mm` forend lock**, `th_p = +6.4°–7.0°`, `th_r = 5.4°–6.0°` (down from `16.3° / max 57.3°`), upright calm stop (`end_pz = 0.92 m`), `frac = 0`.
2. **Phase 1 — Strict-CC0 Real-Optical Compliant Active Ragdoll, Sober VCR Head Stabilization, LIPM Capture-Point Staircase/Parkour, 3-Rocker Foot Mechanics & Tactical Weapons** (`CommercialActiveRagdoll` / C++20 `NativeMotionBackend`):
   - **Real 100 Hz Riglet + 200 Hz Lencioni Optical `CC0 1.0` BlendSpace + Sober VCR & Spine Gravity Comp**: Real optical `walk / jog / sprint` (`7.1–10.6 mm` IK) + real optical `stair_up` (`9.9 mm` IK) & `stair_dn` (`8.0 mm` IK) + grounded spine gravity compensation + **real-time Vestibulo-Collic Reflex (VCR)** world-horizon head stabilization (`IDLE hd_p = +0.8° / hd_r = 0.2°`, `WALK hd_p = +1.9° / hd_r = 2.2°`, `JOG hd_p = +2.5° / hd_r = 1.3°`), eliminating head bobbing while preserving full parkour compliance.
   - **Exact Foothold Planning & LIPM Capture-Point Swing-Foot IK**: Live 3-DOF damped-least-squares swing-foot IK (`_solve_swing_foot_ik` / `solveSwingFootIk`) with vertical-shin guard plants feet onto exact tread centers & capture points (`0` skipped treads across all 11 steps, `final_x = 27.18–28.14 m`, `final_z = 2.06 m`, all 4 parkour modes `hurdle / vault / mantle / gap`, `pkStress = 0.95`, `0` fractures).
   - **Active 3-Rocker Foot Mechanics & Live Ground-Slope Sole Alignment**: Biomechanical heel-strike dorsiflexion → mid-stance ground-slope sole conformity → late-stance heel-rise plantarflexion + MTP toe-extension push-off (`toe_flex_l/r`), plus forefoot-first touchdown anticipation on stair descent & sprint.
   - **Whole-Body Weapon Coupling, Instant Frame-0 `snap_to_stance`, Gaze-First Turn Lead & Mass-Scaled Gun Inertia**: Mass-scaled 2nd-order aim inertia (`CYBR-2011` `ω=17.5`, `CYBR-MK18` `ω=13.5`, `CYBR-M4` `ω=11.2`), ~80 ms gaze-first turn lead, frame-0 `LOW_READY` pre-solve (**`12.0 mm` forend error**, down from `726.0 mm`!), `use_live_torso` IK, and zero-clip buttstock seating (`CYBR-MK18` `36.9 mm`, `CYBR-M4` `56.8 mm`, `CYBR-2011` `16.0 mm`, `max_self_clip = 3.5–5.0 mm`, `0` falls, `0` fractures across ALL 3 firearms).

---

## Pure C++20 Native Backend vs Python IPC Benchmark (`Release /O2`)

Measured side-by-side by [`cybr_motion_tests`](tests/test_cybr_motion.cpp) (`Release` & `Debug` both passing with zero compiler warnings) over 250 full-gravity 50 Hz frames (`2,500` × 500 Hz MuJoCo substeps: real-optical walk + lateral strafe + backpedal + 19-body capsule projectile KO + 19-bone retargeting & slope-aligned 2-bone Foot-Lock IK + Phase 2 V2.3 `NativeCpp` Zero-Root RL):

| Backend (`BackendMode`) | Startup | Per-50Hz Frame | Sim Throughput | Walk Speed | Mean GRF | Steady `ext_Fz` | Python Runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`NativeCpp`** *(Default in `Auto`)* | **`16.4 ms`** (`22.6×` faster) | **`0.773 ms`** (`3.6×` faster) | **`1,294 FPS`** (`25.9×` real-time) | `1.48 m/s` | `828 N` | `5.73 N` *(0.7% BW; `0.00 N` in Phase 2 ZR)* | **None (0 processes)** |
| **`PythonIpc`** *(Win32 Shm Worker)* | `370.8 ms` | `2.798 ms` | `357 FPS` | `1.40 m/s` | `848 N` | **`0.00 N`** | Python 3.12 |

---

## Architecture

| Layer | Files | Responsibility |
| --- | --- | --- |
| **Pure C++20 Native Backend (`NativeMotionBackend`)** | [`include/cybr_motion/native_backend.hpp`](include/cybr_motion/native_backend.hpp) · [`src/native_backend.cpp`](src/native_backend.cpp) | Zero-Python in-process MuJoCo 3.3.7 engine via cross-platform dynamic loader (`LoadLibraryW` / `dlopen`), `mjVFS` in-memory XML compile with pre-baked 76-muscle `lengthrange` + 33-pt FK LUT, zero-dependency `.npz/.npy` reader, pure C++20 76-muscle Neural MLP, pure C++20 **Phase 2 Zero-Root-Force RL Actor (`NativeZeroRootActor`, `0.0 N / 0.0 Nm`)**, Strict CC0 1.0 Quaternius/KinemIQ BlendSpace + CC0 parkour/crouch/hit clips, independent per-foot stair mocap pads, 500 Hz Full-Gravity Jacobian VMC (`ext_Fz = 0.00 N`), NaN/Inf guards, physiological joint slew clamp, full 4-mode parkour + tactical weapons parity, honest live `muscleTorqueShare` telemetry, cortical bone stress/fracture monitoring, and KO ragdoll + 3-state floor get-up. |
| **C++20 Session & Retargeter (`cybr::motion`)** | [`include/cybr_motion/`](include/cybr_motion/) · [`src/`](src/) | Engine-agnostic `MotionSession` (`BackendMode::Auto / NativeCpp / PythonIpc`), `HumanoidRetargeter` (2-axis orthonormal limb calibration, `0.01`-scaled Mixamo/FBX/UE Armature scale handling, frame-rate-independent `dt` smoothing, smooth cubic Foot-Lock IK fade + world-space XZ stance-foot pinning, Head/Neck Gaze Look-At), `MotionWorkerClient` (`852 B` packed Win32 shared-memory IPC), and true **19-body point-to-capsule projectile hit solver**. Depends **only on bundled `third_party/glm` & `third_party/mujoco` headers**. |
| **Staircase Climbing & Multi-Height Parkour** | [`python/cybr_motion/controller.py`](python/cybr_motion/controller.py) · [`python/cybr_motion/courses.py`](python/cybr_motion/courses.py) | Tread-matched grounded staircase climbing & descent (**`0` skipped treads across all 11 steps `up1..6` + `dn1..5`**, `6.8%` stair air, `0.044 m/s` mean stair slip, `20.9°` upright stair lean, cliff-edge slope guard), C² quintic inertialization, world-contact Hand IK (`vault` barrier plant + `mantle` two-hand ledge lip grab), and asymmetric parkour (`0.54 m` track hurdle, `0.86 m` speed vault, `1.12 m` knee-hook ledge mantle, `1.25 m` rooftop chasm leap) with **`0` obstacle hits and `0` bone fractures**. |
| **Aether Studio Weapons Handling** | [`python/cybr_motion/weapons.py`](python/cybr_motion/weapons.py) · [`assets/weapons/`](assets/weapons/) | Real `CYBR-Geo` firearms (`CYBR-MK18 Carbine 3.10 kg`, `CYBR-M4 Pump Shotgun 3.82 kg`, `CYBR-2011 Pistol 1.12 kg`) mounted as detachable free-bodies with runtime-toggleable `<equality><weld>` (automatic physical weapon drop on KO → 0-fracture floor get-up!), ergonomic wrist mount (**`0` arm/wrist joint-limit hits across all 3 weapons**), live anterior-deltoid buttstock seating (`0` thorax clips), exterior support-hand forend cradle IK (`36–59 mm`), M4 pump-action rack, tactical magazine reload (`reload_pulse`), 3-fin star muzzle flash, and Newton's 3rd Law ballistic recoil. |
| **Self-Contained Assets** | [`assets/`](assets/) | `humanoid_anatomy.xml` (pre-baked 76-muscle `lengthrange`) + 19 CC0 bone `.stl` meshes, strict CC0 1.0 `commercial_blendspace.npz` (Quaternius/KinemIQ with pre-baked 33-pt FK LUT & 63-D AMP features), Phase 2 pure-NumPy/C++20 `cc0_zero_root_policy.npz` (`0.0 N / 0.0 Nm`), pure-NumPy `muscle_decoder.npz`, Aether Studio `.stl` firearms + `weapons_manifest.json`, and [`LICENSES.md`](assets/LICENSES.md). |
| **Engine Adapters** | [`integrations/aether/`](integrations/aether/) | Ready-to-drop C++20 adapter for **CYBRVYBE / Aether Engine** (supports 360° strafe `vyTgt` and optional `WeaponCommand*`). |

---

## Quick Start

### 1. Build Standalone C++20 Library (`Release` & `Debug`) & Run Native vs IPC Benchmark
```powershell
cmake -S . -B build
cmake --build build --config Release --parallel
cmake --build build --config Debug --parallel
ctest --test-dir build -C Release --output-on-failure
ctest --test-dir build -C Debug --output-on-failure
.\build\Release\cybr_motion_tests.exe
```

### 2. Run Standalone Python Physics, Stair/Parkour & Weapons Suite
```powershell
python tests\test_motion_physics.py
```

### 3. Embed into Any C++20 Engine (CMake — Zero Python Required!)
```cmake
add_subdirectory(path/to/cybr-motion cybr_motion)
target_link_libraries(my_engine PRIVATE cybr::motion)
```

Minimal host adapter (~25 lines):
```cpp
cybr::motion::MotionSession session;
session.bindSkeleton("hero", myJointDescs);

// Defaults to BackendMode::Auto -> runs pure C++20 NativeCpp (22.7 ms boot, zero Python!)
session.start(spawnPosYUp, spawnYawRad);

// Each frame:
cybr::motion::MotionCommand cmd{ .forwardSpeedMps = 1.55f, .lateralSpeedMps = 0.0f, .yawRateRadSec = 0.0f };
cybr::motion::RetargetedPose pose;
if (session.update(dt, cmd, myStaticRaycastFn, pose)) {
    applyLocalJointPoses(pose.rootOriginWorld, pose.joints);
}
```

---

## License & Strict CC0 1.0 Provenance
- **Source code**: MIT License ([`LICENSE`](LICENSE)).
- **Runtime assets**: **100% STRICT `CC0 1.0` Public Domain & First-Party** — MuJoCo 3.3.7 (`Apache 2.0`), **100 Hz Vicon Clinical Optical Full-Body Human Locomotion (`Riglet et al. 2024`, *Nature Scientific Data*, `doi:10.6084/m9.figshare.25592865`, `CC0 1.0 Universal`)**, **200 Hz Clinical Optical Stair Ascent & Descent (`Lencioni et al. 2019`, *Nature Scientific Data*, `doi:10.6084/m9.figshare.c.4494755`, `CC0 1.0 Universal`)**, **Quaternius Universal Animation Library via KinemIQ (`CC0 1.0 Universal`)**, Innerscene CC0 1.0 anatomy meshes, first-party CYBR-Geo firearms, and first-party Phase 2 V2 Zero-Root RL policy (`cc0_zero_root_policy.npz`, `192-D`) trained exclusively on CC0 1.0 data. **Zero CMU, zero 100STYLE, zero LAFAN1, zero Mixamo** (see [`assets/LICENSES.md`](assets/LICENSES.md)).
