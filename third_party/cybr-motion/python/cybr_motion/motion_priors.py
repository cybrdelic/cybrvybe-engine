"""
Biomechanical Motion & Parkour Phase Synthesizer.

Generates anatomically valid target joint trajectories q_ref(skill, phase, speed)
and root height/pitch priors across the full gaming locomotion & parkour repertoire:
  0: idle_balance  - athletic ready stance
  1: walk          - natural bipedal gait (1.35 m/s, 54% stance duty)
  2: jog           - energetic run (2.35 m/s, 42% stance duty + flight phase)
  3: sprint        - high-cadence power sprint (3.35 m/s, 35% stance duty + explosive drive)
  4: hurdle_jump   - vertical/forward clearance leap + high knee tuck + soft landing
  5: vault         - speed-vault arm plant + tucked leg pass-over
  6: box_climb     - high-knee step-up & controlled climb onto tiered decks
  7: gap_leap      - long-jump takeoff + flight tuck + braced landing
  8: crouch_dash   - low-clearance athletic stealth crouch under overhead beams
  9: drop_roll     - approach + eccentric ankle-knee-hip shock absorption & tuck
"""

import numpy as np

SKILL_NAMES = [
    "idle_balance",
    "walk",
    "jog",
    "sprint",
    "hurdle_jump",
    "vault",
    "box_climb",
    "gap_leap",
    "crouch_dash",
    "drop_roll",
]

SKILL_TO_ID = {name: i for i, name in enumerate(SKILL_NAMES)}

SKILL_SPEED_MAP = {
    0: 0.0,
    1: 1.35,
    2: 2.35,
    3: 3.35,
    4: 2.75,
    5: 2.85,
    6: 1.65,
    7: 3.10,
    8: 1.55,
    9: 1.50,
}

SKILL_CADENCE = {
    0: 0.40,
    1: 1.08,
    2: 1.42,
    3: 1.54,
    4: 0.78,
    5: 0.78,
    6: 1.15,
    7: 0.78,
    8: 1.25,
    9: 0.65,
}

# Joint order matching humanoid_anatomy.xml (39 DOFs after 7-DOF freejoint root)
JOINT_NAMES = [
    "lumbar_ext", "lumbar_bend", "lumbar_rot",
    "thorax_ext", "thorax_bend", "thorax_rot",
    "neck_pitch", "neck_roll", "neck_yaw",
    "head_pitch", "head_yaw",
    "shoulder_flex_l", "shoulder_abd_l", "shoulder_rot_l",
    "elbow_flex_l", "pronation_l", "wrist_flex_l", "wrist_dev_l",
    "shoulder_flex_r", "shoulder_abd_r", "shoulder_rot_r",
    "elbow_flex_r", "pronation_r", "wrist_flex_r", "wrist_dev_r",
    "hip_flex_l", "hip_abd_l", "hip_rot_l",
    "knee_flex_l", "ankle_flex_l", "ankle_inv_l", "toe_flex_l",
    "hip_flex_r", "hip_abd_r", "hip_rot_r",
    "knee_flex_r", "ankle_flex_r", "ankle_inv_r", "toe_flex_r",
]
J_IDX = {n: i for i, n in enumerate(JOINT_NAMES)}

_LOCO_GAIT_PARAMS = {
    1: dict(duty=0.54, td_hip=0.36, swing_peak=0.48, back_ext=0.30, knee_peak=0.72, knee_base=0.11, arm_amp=0.48, lean=0.070, rot_amp=0.11, lumbar=0.055, thorax=0.025, elbow=-0.30, push=0.38),
    2: dict(duty=0.46, td_hip=0.38, swing_peak=0.78, back_ext=0.44, knee_peak=1.18, knee_base=0.18, arm_amp=0.85, lean=0.110, rot_amp=0.14, lumbar=0.085, thorax=0.038, elbow=-1.05, push=0.54),
    3: dict(duty=0.45, td_hip=0.37, swing_peak=0.86, back_ext=0.48, knee_peak=1.26, knee_base=0.19, arm_amp=1.05, lean=0.130, rot_amp=0.15, lumbar=0.095, thorax=0.042, elbow=-1.35, push=0.64),
}


def get_target_pose(skill_id: int, phase: float, speed_cmd: float = 0.0) -> tuple[np.ndarray, float, float]:
    """
    Return (q_ref[39], target_pelvis_dz, target_pitch_rad) for the given skill & phase in [0, 1).
    Convention reminders (humanoid_anatomy.xml):
      - hip_flex < 0 flexes thigh forward/up; > 0 extends leg behind
      - knee_flex > 0 bends knee (flexion); 0 = straight
      - ankle_flex < 0 dorsiflexes toes up; > 0 plantarflexes push-off
      - shoulder_flex < 0 raises arm forward/up; > 0 swings arm back
      - elbow_flex < 0 bends elbow
      - lumbar_ext > 0 leans torso forward
    """
    q = np.zeros(len(JOINT_NAMES), dtype=np.float32)
    p = phase % 1.0
    s = np.sin(2.0 * np.pi * p)
    c = np.cos(2.0 * np.pi * p)

    target_dz = 0.0
    target_pitch = 0.05

    if skill_id == 0:  # idle_balance (upright athletic ready stance, arms relaxed at sides)
        q[J_IDX["lumbar_ext"]] = 0.02
        q[J_IDX["hip_flex_l"]] = q[J_IDX["hip_flex_r"]] = -0.15
        q[J_IDX["knee_flex_l"]] = q[J_IDX["knee_flex_r"]] = 0.22
        q[J_IDX["ankle_flex_l"]] = q[J_IDX["ankle_flex_r"]] = -0.15
        q[J_IDX["shoulder_flex_l"]] = q[J_IDX["shoulder_flex_r"]] = -0.04
        q[J_IDX["shoulder_abd_l"]] = q[J_IDX["shoulder_abd_r"]] = 0.22
        q[J_IDX["elbow_flex_l"]] = q[J_IDX["elbow_flex_r"]] = -0.18
        target_dz = -0.02
        target_pitch = 0.01

    elif skill_id in (1, 2, 3):  # walk / jog / sprint with midfoot touchdown, high-knee swing, and paw-back
        cfg = _LOCO_GAIT_PARAMS[skill_id]
        duty = cfg["duty"]
        td_hip = cfg["td_hip"]
        swing_peak = cfg["swing_peak"]
        back_ext = cfg["back_ext"]
        knee_peak = cfg["knee_peak"]
        knee_base = cfg["knee_base"]
        arm_amp = cfg["arm_amp"]
        rot_amp = cfg["rot_amp"]
        v_scale = min(1.0, max(0.2, float(speed_cmd) / max(SKILL_SPEED_MAP[skill_id], 0.5))) if speed_cmd > 0.05 else 1.0

        # Organic pelvic/lumbar counter-rotation & upright shock-absorbing spine carriage
        q[J_IDX["lumbar_ext"]] = cfg["lumbar"]
        q[J_IDX["thorax_ext"]] = cfg["thorax"]
        q[J_IDX["lumbar_bend"]] = 0.030 * s
        q[J_IDX["thorax_bend"]] = -0.015 * s
        q[J_IDX["thorax_rot"]] = -rot_amp * c
        q[J_IDX["lumbar_rot"]] = -0.45 * rot_amp * c
        q[J_IDX["neck_pitch"]] = -0.06

        for side in ("l", "r"):
            ph = (p if side == "l" else (p + 0.5)) % 1.0
            if ph < duty:
                t_st = ph / duty
                hip = -td_hip + (td_hip + back_ext) * t_st
                cushion = np.sin(np.pi * min(1.0, t_st / 0.55)) * (1.0 - 0.50 * t_st)
                pre_sw = max(0.0, (t_st - 0.76) / 0.24)
                knee = knee_base + (0.14 if skill_id == 1 else 0.22) * cushion + 0.14 * pre_sw
                ank_land = -0.10 if skill_id == 1 else -0.08
                ankle = (
                    ank_land
                    - 0.08 * min(1.0, t_st / 0.58)
                    + (cfg["push"] * (0.78 + 0.22 * v_scale)) * max(0.0, (t_st - 0.58) / 0.42)
                )
                toe = -0.18 * max(0.0, (t_st - 0.58) / 0.42)
                abd = 0.035 * np.sin(np.pi * t_st)
            else:
                t_sw = (ph - duty) / (1.0 - duty)
                if t_sw < 0.68:
                    u = t_sw / 0.68
                    hip = back_ext - (back_ext + swing_peak) * (0.5 - 0.5 * np.cos(np.pi * u))
                else:
                    # Active terminal-swing paw-back pulls foot down/back for midfoot strike under COM
                    u2 = (t_sw - 0.68) / 0.32
                    hip = -swing_peak + (swing_peak - td_hip) * (0.5 - 0.5 * np.cos(np.pi * u2))
                u_k = min(1.0, t_sw / 0.80)
                knee = knee_base + 0.02 + knee_peak * (np.sin(np.pi * u_k) ** 1.15)
                ankle = -0.34 * np.sin(np.pi * u_k) - 0.08
                toe = -0.06
                abd = 0.045 * np.sin(np.pi * u_k)

            q[J_IDX[f"hip_flex_{side}"]] = hip
            q[J_IDX[f"hip_abd_{side}"]] = abd
            q[J_IDX[f"knee_flex_{side}"]] = knee
            q[J_IDX[f"ankle_flex_{side}"]] = ankle
            q[J_IDX[f"toe_flex_{side}"]] = toe

            arm_drive = -(hip + 0.05) / max(swing_peak, 0.30)
            q[J_IDX[f"shoulder_flex_{side}"]] = arm_amp * arm_drive - 0.06
            q[J_IDX[f"shoulder_abd_{side}"]] = 0.22 if skill_id == 1 else 0.26
            q[J_IDX[f"shoulder_rot_{side}"]] = 0.12 * arm_drive
            q[J_IDX[f"elbow_flex_{side}"]] = cfg["elbow"] - 0.24 * max(0.0, arm_drive)

        target_dz = -0.015 if skill_id == 1 else (-0.020 + 0.045 * np.abs(s))
        target_pitch = cfg["lean"]

    elif skill_id in (4, 5, 7):  # hurdle_jump (4), vault (5), gap_leap (7): run-up -> gather -> triple-ext launch -> high tuck -> soft land
        if p < 0.46:
            q, target_dz, target_pitch = get_target_pose(2, (p / 0.46) % 1.0, speed_cmd)
        elif p < 0.55:
            t = (p - 0.46) / 0.09
            q[J_IDX["lumbar_ext"]] = 0.04 + 0.10 * t
            q[J_IDX["hip_flex_l"]] = q[J_IDX["hip_flex_r"]] = -0.25 - 0.53 * t
            q[J_IDX["knee_flex_l"]] = q[J_IDX["knee_flex_r"]] = 0.24 + 0.94 * t
            q[J_IDX["ankle_flex_l"]] = q[J_IDX["ankle_flex_r"]] = -0.14 - 0.20 * t
            q[J_IDX["shoulder_flex_l"]] = q[J_IDX["shoulder_flex_r"]] = 0.55 * t
            q[J_IDX["shoulder_abd_l"]] = q[J_IDX["shoulder_abd_r"]] = 0.24
            q[J_IDX["elbow_flex_l"]] = q[J_IDX["elbow_flex_r"]] = -0.80
            target_dz = -0.14 * t
            target_pitch = 0.07
        elif p < 0.65:
            q[J_IDX["lumbar_ext"]] = 0.02
            q[J_IDX["hip_flex_l"]] = q[J_IDX["hip_flex_r"]] = 0.22
            q[J_IDX["knee_flex_l"]] = q[J_IDX["knee_flex_r"]] = 0.04
            q[J_IDX["ankle_flex_l"]] = q[J_IDX["ankle_flex_r"]] = 0.72
            q[J_IDX["shoulder_flex_l"]] = q[J_IDX["shoulder_flex_r"]] = -1.85
            q[J_IDX["shoulder_abd_l"]] = q[J_IDX["shoulder_abd_r"]] = 0.24
            q[J_IDX["elbow_flex_l"]] = q[J_IDX["elbow_flex_r"]] = -0.35 if skill_id == 5 else -0.55
            target_dz = 0.40
            target_pitch = 0.05
        elif p < 0.87:
            t = (p - 0.65) / 0.22
            arc = np.sin(np.pi * min(1.0, 0.28 + 0.72 * t))
            open_land = max(0.0, (t - 0.75) / 0.25)
            q[J_IDX["lumbar_ext"]] = 0.10 * (1.0 - 0.5 * open_land)
            q[J_IDX["shoulder_abd_l"]] = q[J_IDX["shoulder_abd_r"]] = 0.24
            if skill_id == 5:
                hip_tuck = -1.52 * arc * (1.0 - open_land) - 0.35 * open_land
                kn_tuck = (1.92 * arc + 0.16) * (1.0 - open_land) + 0.42 * open_land
                q[J_IDX["hip_flex_l"]] = hip_tuck - 0.08 * (1.0 - open_land)
                q[J_IDX["hip_flex_r"]] = hip_tuck + 0.06 * (1.0 - open_land)
                q[J_IDX["knee_flex_l"]] = q[J_IDX["knee_flex_r"]] = kn_tuck
                q[J_IDX["ankle_flex_l"]] = q[J_IDX["ankle_flex_r"]] = -0.32 * (1.0 - open_land) - 0.12 * open_land
                q[J_IDX["hip_abd_l"]] = 0.42 * arc * (1.0 - open_land)
                q[J_IDX["hip_abd_r"]] = 0.14 * arc * (1.0 - open_land)
                q[J_IDX["shoulder_flex_l"]] = q[J_IDX["shoulder_flex_r"]] = -1.30 * (1.0 - 0.55 * t)
                q[J_IDX["elbow_flex_l"]] = q[J_IDX["elbow_flex_r"]] = -0.25
            else:
                hip_tuck = -1.45 * arc * (1.0 - open_land) - 0.35 * open_land
                kn_tuck = (1.88 * arc + 0.12) * (1.0 - open_land) + 0.42 * open_land
                split = -0.10 * (1.0 - open_land) if skill_id == 4 else 0.0
                q[J_IDX["hip_flex_l"]] = hip_tuck + split
                q[J_IDX["hip_flex_r"]] = hip_tuck - split
                q[J_IDX["knee_flex_l"]] = kn_tuck
                q[J_IDX["knee_flex_r"]] = kn_tuck
                q[J_IDX["ankle_flex_l"]] = q[J_IDX["ankle_flex_r"]] = -0.30 * (1.0 - open_land) - 0.12 * open_land
                q[J_IDX["shoulder_flex_l"]] = q[J_IDX["shoulder_flex_r"]] = -1.35 * (1.0 - 0.60 * t)
                q[J_IDX["elbow_flex_l"]] = q[J_IDX["elbow_flex_r"]] = -0.68
            target_dz = (0.45 * arc + 0.08 * (1.0 - t)) * (1.0 - open_land)
            target_pitch = 0.08
        else:
            q, target_dz, target_pitch = get_target_pose(2, ((p - 0.87) / 0.13) % 1.0, speed_cmd)

    elif skill_id == 6:  # box_climb (smooth non-fracturing high-knee step-up gait)
        q[J_IDX["lumbar_ext"]] = 0.08
        for side in ("l", "r"):
            ph = (p if side == "l" else (p + 0.5)) % 1.0
            if ph < 0.5:
                t_st = ph / 0.5
                hip = -0.58 + 0.78 * t_st
                knee = 0.46 * (1.0 - t_st) + 0.22
                ank = -0.20 * (1.0 - t_st) + 0.24 * max(0.0, (t_st - 0.68) / 0.32)
            else:
                t_sw = (ph - 0.5) / 0.5
                u = min(1.0, t_sw / 0.72)
                s_curve = 0.5 - 0.5 * np.cos(np.pi * u)
                hip = 0.20 - 0.98 * s_curve
                knee = 0.22 + 1.22 * (np.sin(np.pi * u) ** 1.3)
                ank = -0.32 * np.sin(np.pi * u) - 0.14
            q[J_IDX[f"hip_flex_{side}"]] = hip
            q[J_IDX[f"knee_flex_{side}"]] = knee
            q[J_IDX[f"ankle_flex_{side}"]] = ank
            q[J_IDX[f"shoulder_flex_{side}"]] = -0.58 * hip - 0.10
            q[J_IDX[f"shoulder_abd_{side}"]] = 0.24
            q[J_IDX[f"elbow_flex_{side}"]] = -0.72
        target_dz = 0.02
        target_pitch = 0.07

    elif skill_id == 8:  # crouch_dash (smooth athletic crouch, non-collapsing)
        q[J_IDX["lumbar_ext"]] = 0.24
        q[J_IDX["thorax_ext"]] = 0.12
        q[J_IDX["lumbar_bend"]] = 0.03 * s
        q[J_IDX["thorax_rot"]] = -0.11 * c
        q[J_IDX["lumbar_rot"]] = -0.05 * c
        q[J_IDX["neck_pitch"]] = -0.22
        duty = 0.56
        for side in ("l", "r"):
            ph = (p if side == "l" else (p + 0.5)) % 1.0
            if ph < duty:
                t_st = ph / duty
                hip = -0.56 + 0.46 * t_st
                knee = 0.76 + 0.10 * np.sin(np.pi * t_st)
                ank = -0.24 + 0.38 * t_st
            else:
                u = (ph - duty) / (1.0 - duty)
                hip = -0.10 - 0.46 * (0.5 - 0.5 * np.cos(np.pi * u))
                knee = 0.76 + 0.46 * (np.sin(np.pi * u) ** 1.05)
                ank = -0.20 * np.sin(np.pi * u)
            q[J_IDX[f"hip_flex_{side}"]] = hip
            q[J_IDX[f"hip_abd_{side}"]] = 0.06
            q[J_IDX[f"hip_rot_{side}"]] = -0.04
            q[J_IDX[f"knee_flex_{side}"]] = knee
            q[J_IDX[f"ankle_flex_{side}"]] = ank
            arm_sw = -(hip + 0.33) / 0.23
            q[J_IDX[f"shoulder_flex_{side}"]] = -0.35 + 0.45 * arm_sw
            q[J_IDX[f"shoulder_abd_{side}"]] = 0.28
            q[J_IDX[f"elbow_flex_{side}"]] = -1.15
        target_dz = -0.18
        target_pitch = 0.08

    elif skill_id == 9:  # drop_roll (walk approach -> braced eccentric shock-absorption tuck)
        if p < 0.56:
            q, target_dz, target_pitch = get_target_pose(1, (p / 0.56) % 1.0, speed_cmd)
            target_pitch = 0.07
        else:
            t = np.sin(np.pi * np.clip((p - 0.56) / 0.44, 0.0, 1.0))
            q[J_IDX["lumbar_ext"]] = 0.34 * t + 0.08
            q[J_IDX["thorax_ext"]] = 0.15 * t
            q[J_IDX["hip_flex_l"]] = q[J_IDX["hip_flex_r"]] = -0.95 * t - 0.25
            q[J_IDX["knee_flex_l"]] = q[J_IDX["knee_flex_r"]] = 1.25 * t + 0.30
            q[J_IDX["ankle_flex_l"]] = q[J_IDX["ankle_flex_r"]] = -0.34 * t - 0.12
            q[J_IDX["shoulder_flex_l"]] = q[J_IDX["shoulder_flex_r"]] = -0.80 * t - 0.12
            q[J_IDX["shoulder_abd_l"]] = q[J_IDX["shoulder_abd_r"]] = 0.24
            q[J_IDX["elbow_flex_l"]] = q[J_IDX["elbow_flex_r"]] = -0.90 * t - 0.30
            target_dz = -0.24 * t
            target_pitch = 0.10

    return q, float(target_dz), float(target_pitch)
