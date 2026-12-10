# CYBRVYBE Motion Integration (`feature/cybr-motion`)

This branch integrates **`cybr-motion`** (pure C++20 zero-Python 39-DOF / 76-muscle MuJoCo active ragdoll + zero-root RL runtime) and the **Option B V4.1 Preview-First AAA Moveset Pipeline** directly onto `cybrvybe-engine` (`main @ 1e92ce3`).

## What's Included
1. **Self-Contained `third_party/cybr-motion/`**:
   - Pure C++20 runtime (`include/`, `src/`, `tests/`), anatomical 19-part skeleton XML & STLs (`assets/humanoid_anatomy.xml`, `assets/meshes/`), weapon meshes (`assets/weapons/cybr_m4.stl`, `cybr_mk18.stl`, `cybr_2011.stl`), and zero-root policy NPZs (`commercial_blendspace.npz`, `muscle_decoder.npz`, `cc0_zero_root_policy.npz`, `procedural_zero_root_v3.npz`, `biomech_zero_root_v4.npz`).
   - Wired directly into `CMakeLists.txt` via `third_party/cybr-motion` (zero external sibling clone required).
2. **Engine Gameplay & Showcase Integration**:
   - `ActiveRagdollBridge` (`src/physics/active_ragdoll_bridge.*`), `CharacterController` (`src/gameplay/character_controller.*` with 5-ray slalom camera whisker sweep + upstream pull-in), `SandboxCourse` (`src/gameplay/sandbox_course.hpp`), and 15-obstacle gauntlet (`assets/gauntlet_course.json`, `src/scene/showcases.cpp`).
3. **Option B V4.1 Real-Time Zero-Collision Reference Library (`third_party/cybr-motion/training/option_b/`)**:
   - Covers all 14 AAA game mechanics at real-time speed (`Walk`, `Sprint`, `Low-Duck`, `Split-Stride Vault`, `Power-Slide`, `6-Step Stairs UP/Deck/DOWN`, `1.85 m Ledge Mantle`, `Vertical Ladder Climb + 3.85 m Rooftop Launch`, `True-Gravity Pendulum Rope Swing`, `Parkour Safety Roll`, `Omni Combat Loco`, `Sidearm Pistol 2011`, `Two-Handed Carbine M4/MK18`, `Hit Stagger & Physical Get-Up`).
   - Articulated wrist (`pronation`, `wrist_flex`, `wrist_dev`) and 5-finger grip presets (`relaxed`, `sprint_fist`, `flat_palm`, `cylinder_wrap`, `trigger_grip`, `rifle_cclamp`, `pistol_support`, `mag_pinch`).
   - **Strict Unfiltered 20-Geom Collision Audit**: **0 / 873 clipped frames** across Floor, Portal Beam, Vault Box, Slide Barrier, Stairs, Ledge Block, and `3.85 m` Ladder Tower.

## Quick Verification
```powershell
# 1. Configure & build cybrvybe_engine (uses vendored third_party/cybr-motion automatically)
cmake -B build -DCYBR_MOTION_DIR="$PWD/third_party/cybr-motion"
cmake --build build --config Release --target cybrvybe_engine
.\build\Release\cybrvybe_engine.exe --self-test

# 2. Run the standalone V4.1 20-geom zero-collision audit (~5 seconds)
python third_party/cybr-motion/training/option_b/build_realtime_collisionfree_v4.py --audit-only
```

## V4.1 Visual Audits
![V4.1 Audit Sheet 1 — Parkour & Traversal](motion_previews/v4_zero_collision_audit.png)
![V4.1 Audit Sheet 2 — Rooftop, Rope, Roll & Weapons](motion_previews/v4_second_half_audit.png)
![Articulated Wrist & 5-Finger Hand Grips](motion_previews/v3_hand_finger_closeup_audit.png)
