# Third-Party Assets Attribution & Commercial Licensing

All production/shipping assets in the commercial pipeline are verified commercial-use permitted:

## 1. 3D Anatomy & Environment Assets (CC0 1.0 Public Domain)
1. **Human Skeleton (238 individual bones & cartilages)**
   - Source: Innerscene 3D Parts Library — *Full adult skeleton, standing* (`full-adult-skeleton-standing-ade55011`)
   - License: CC0 1.0 Universal
2. **Human Muscular System — Superficial & Deep Layers (291+ muscle & tendon meshes)**
   - Source: Innerscene 3D Parts Library — *Full-body muscular system - superficial layer* (`full-body-muscular-system-superficial-layer-8e9b43f6`) & *Full-body muscular system - selected deep layer* (`full-body-muscular-system-selected-deep-layer-959a514b`)
   - License: CC0 1.0 Universal
3. **Environment HDRIs & PBR Surface Textures**
   - Source: Poly Haven (`polyhaven.com`) — `hangar_interior`, `kloofendal_48d_partly_cloudy_puresky`, `hangar_concrete_floor`, `rubberized_track`, `metal_plate_02`, `oak_wood_planks`
   - License: CC0 1.0 Universal

## 2. Strictly CC0 1.0 Optical Mocap, Combat, Parkour & Zero-Root RL Assets
4. **100 Hz Vicon Clinical Optical Full-Body Human Locomotion Mocap (CC0 1.0)**
   - Source: Louis Riglet et al. (*Nature Scientific Data*, 2024) — *"3D motion analysis dataset of healthy young adult volunteers walking and running on overground and treadmill"*, Figshare `doi:10.6084/m9.figshare.25592865` (`https://figshare.com/articles/dataset/25592865`).
   - License: **CC0 1.0 Universal (Public Domain Dedication)** — verified directly via Figshare API (`https://creativecommons.org/publicdomain/zero/1.0/`).
   - Trials retargeted into `commercial_blendspace.npz` (core locomotion `walk / jog / sprint`): `AJ026` `Walk_Comfortable1.csv` (`1.36 m/s`), `Run_Comfortable1.csv` (`2.59 m/s`), `Run_Fast1.csv` (`4.43 m/s`) + `Calibration.csv`.
5. **200 Hz Clinical Optical Full-Body Human Stair Ascent & Descent Mocap (CC0 1.0)**
   - Source: Tiziana Lencioni et al. (*Nature Scientific Data*, 2019) — *"Human kinematic, kinetic and EMG data during different walking and stair ascending and descending tasks"*, Figshare Collection `doi:10.6084/m9.figshare.c.4494755`, `Subject12.mat` (`doi:10.6084/m9.figshare.9784988.v1`).
   - License: **CC0 1.0 Universal (Public Domain Dedication)** — verified directly via Figshare API (`https://creativecommons.org/publicdomain/zero/1.0/`).
   - Trials retargeted into `commercial_blendspace.npz` (`stair_up`, `stair_dn`): `Subject12` 200 Hz `StepUp` (`trial 31`, `9.9 mm` IK error) and `StepDown` (`trial 25`, `8.0 mm` IK error) + `StandingData` calibration.
6. **Quaternius Universal Animation Library via KinemIQ Free Animation Pack (CC0 1.0)**
   - Source: Quaternius (`https://quaternius.com`) — *Universal Animation Library* (`CC0 1.0 Universal`), retargeted/exported via KinemIQ Free Game Animations (`https://huggingface.co/datasets/Kinemiq/free-game-animations`, `CC0 1.0 Universal`).
   - License: **CC0 1.0 Universal (Public Domain Dedication)** — zero attribution required, unrestricted commercial & derivative use.
   - Clips retargeted into `commercial_blendspace.npz` (idle, crouch, parkour, hit-react): `Idle_relaxed`, `Idle_crouching`, `Walk_crouched_forwards`, `Jump_take_off`, `Jump_in_the_air`, `Jump_landing`, `Move_climb_up_1_m`, `Dodge_roll`, `Hit_to_the_chest`, `Hit_knockback`.
6. **Phase 2 Zero-Root-Force Neural Policy (`cc0_zero_root_policy.npz`) & GPU Fluid XML (`humanoid_torque_fluid.xml`)**
   - Source: First-party CYBR MOTION GPU PPO + 63-D Rich AMP policy (`0.0 N / 0.0 Nm` pelvis forces) trained **exclusively** on the strict CC0 1.0 optical & action clips above.
   - License: First-party / CC0-clean commercial use permitted.

## 3. Physics Engine Headers & Original Firearm Assets
7. **MuJoCo 3.3.7 C SDK Headers** (`third_party/mujoco/include/mujoco/`)
   - Source: Google DeepMind MuJoCo (`https://github.com/google-deepmind/mujoco`)
   - License: **Apache License 2.0** (commercial use permitted).
8. **CYBR-Geo Firearm Assets** (`assets/weapons/cybr_mk18.stl`, `cybr_m4.stl`, `cybr_2011.stl`)
   - Source: First-party CYBRVYBE / Aether Studio `cybr-geo` procedural firearm generator.
   - License: First-party / CC0-clean commercial use permitted.

## 4. Excluded Non-CC0 Datasets (Zero Bytes Present in `cybr-motion`)
- **CMU Graphics Lab**, **100STYLE (CC-BY 4.0)**, **LAFAN1 (CC BY-NC-ND 4.0)**, **SFU**, **Bandai Namco**, and **Mixamo** are **100% excluded** from `cybr-motion` so all bundled art, anatomy, weapon, and motion assets remain strictly **CC0 1.0 / first-party**.
