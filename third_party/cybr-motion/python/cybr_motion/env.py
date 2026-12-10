"""
Gymnasium MuJoCo Musculoskeletal Locomotion & Parkour Environment.

Uses the 19-body, 39-DOF, 76-Hill-muscle anatomical model with real-time
BoneToleranceMonitor, multi-course obstacles, RSI, and skill conditioning.
"""

import json
import os
import sys
import tempfile
try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    class _DummyEnv:
        np_random = None
    class _DummyBox:
        def __init__(self, **kw): pass
    class gym:
        Env = _DummyEnv
    class spaces:
        Box = _DummyBox
import mujoco
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from .courses import COURSES, build_course_xml, sample_obstacle_lidar
from .tolerances import BoneToleranceMonitor, ToleranceConfig
from .motion_priors import (
    JOINT_NAMES,
    SKILL_CADENCE,
    SKILL_NAMES,
    SKILL_SPEED_MAP,
    SKILL_TO_ID,
    get_target_pose,
)
from .muscle_decoder import FastMuscleDecoderRuntime
from .paths import HUMANOID_XML, ANATOMY_MANIFEST_JSON, MUSCLE_ENVELOPES_JSON


def _wrap_pi(angle: float) -> float:
    return float((angle + np.pi) % (2.0 * np.pi) - np.pi)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class HumanoidAnatomyEnv(gym.Env):
    """Muscle-actuated humanoid locomotion & parkour environment with bone tolerance physics."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        course_id: str = "sprint_track",
        skill_mode: str = "mixed",
        substeps: int = 10,
        max_steps: int = 500,
        tolerance_scale: float = 1.0,
        fracture_enabled: bool = True,
        rsi_prob: float = 0.65,
        perturb_prob: float = 0.0,
        custom_obstacles: list | None = None,
        strip_visual_meshes: bool = True,
        allow_getup: bool = False,
        control_mode: str = "muscle_ppo",
        xml_transform=None,
    ):
        super().__init__()
        self.base_xml = HUMANOID_XML
        self.manifest_path = ANATOMY_MANIFEST_JSON
        self.course_id = course_id
        self.skill_mode = skill_mode
        self.substeps = substeps
        self.max_steps = max_steps
        self.rsi_prob = rsi_prob
        self.perturb_prob = perturb_prob
        self.allow_getup = allow_getup
        self.control_mode = control_mode
        self._specialist_q_target: np.ndarray | None = None
        self.strength_scale: float = 1.0
        self.muscle_decoder = FastMuscleDecoderRuntime(device="cpu")
        self.muscle_solver: str = "neural" if (control_mode == "gpu_specialist" and self.muscle_decoder.ready) else "qp"

        # Calibrated PD gains & asymmetric envelopes matching humanoid_torque_fast.xml for clean GPU-to-muscle transfer
        env_path = MUSCLE_ENVELOPES_JSON
        j_env = {}
        if os.path.exists(env_path):
            with open(env_path, "r", encoding="utf-8") as ef:
                j_env = json.load(ef).get("joints", {})
        self.pd_kp = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self.pd_kd = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self.pd_tau_min = np.full(len(JOINT_NAMES), -120.0, dtype=np.float64)
        self.pd_tau_max = np.full(len(JOINT_NAMES), 120.0, dtype=np.float64)
        for i, jn in enumerate(JOINT_NAMES):
            if jn in j_env:
                tmin = float(j_env[jn]["tau_min"]) * 1.15
                tmax = float(j_env[jn]["tau_max"]) * 1.15
                gear = 0.5 * (abs(tmin) + abs(tmax))
            else:
                gear = (150.0 if jn.startswith(("hip_", "knee_", "ankle_", "lumbar_", "thorax_")) else 60.0) * 1.15
                tmin, tmax = -gear, gear
            if jn == "lumbar_ext":
                # Erector spinae back extension matches trunk flexion capacity so torso can straighten from forward bends!
                tmin = min(tmin, -215.0)
            self.pd_tau_min[i] = tmin
            self.pd_tau_max[i] = tmax
            if jn.startswith(("lumbar_", "thorax_")):
                self.pd_kp[i], self.pd_kd[i] = 1.65 * gear, 0.045 * gear
            elif jn.startswith(("hip_", "knee_", "ankle_")):
                self.pd_kp[i], self.pd_kd[i] = 1.65 * gear, 0.028 * gear
            else:
                self.pd_kp[i], self.pd_kd[i] = 1.25 * gear, 0.040 * gear

        self._tmp_xml = tempfile.NamedTemporaryFile(suffix=".xml", delete=False).name
        try:
            _, self.obstacles = build_course_xml(
                self.base_xml,
                course_id,
                custom_obstacles=custom_obstacles,
                out_xml_path=self._tmp_xml,
                strip_visual_meshes=strip_visual_meshes,
            )
            if xml_transform is not None:
                xml_transform(self._tmp_xml)
            self.model = mujoco.MjModel.from_xml_path(self._tmp_xml)
        finally:
            if os.path.exists(self._tmp_xml):
                try:
                    os.remove(self._tmp_xml)
                except OSError:
                    pass
        self.data = mujoco.MjData(self.model)

        self.tolerance = BoneToleranceMonitor(
            self.model,
            self.manifest_path,
            ToleranceConfig(tolerance_scale=tolerance_scale, fracture_enabled=fracture_enabled),
        )

        self.jnt_qadr = np.array(
            [self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=np.int32,
        )
        self.jnt_vadr = np.array(
            [self.model.jnt_dofadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINT_NAMES],
            dtype=np.int32,
        )
        jnt_ids = np.array([mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES])
        jnt_rng = self.model.jnt_range[jnt_ids]
        self.jnt_min = jnt_rng[:, 0].astype(np.float32)
        self.jnt_max = jnt_rng[:, 1].astype(np.float32)
        self.jnt_mid = 0.5 * (jnt_rng[:, 0] + jnt_rng[:, 1])
        self.jnt_half = np.maximum(0.5 * (jnt_rng[:, 1] - jnt_rng[:, 0]), 0.1)

        # Save baseline model dynamics so gpu_specialist mode can cleanly sync sarcomere damping/armature
        # without ever altering muscle_ppo mode!
        self._base_dof_damping = self.model.dof_damping[self.jnt_vadr].copy()
        self._base_dof_armature = self.model.dof_armature[self.jnt_vadr].copy()
        self._base_integrator = int(self.model.opt.integrator)
        self._toe_gids = [
            gid for gname in ("col_toes_l", "col_toes_r")
            for gid in [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)]
            if gid >= 0
        ]
        self._toe_orig_col = [(int(self.model.geom_contype[g]), int(self.model.geom_conaffinity[g])) for g in self._toe_gids]
        self._foot_col_gids = [
            gid for gname in ("col_heel_l", "col_midfoot_l", "col_heel_r", "col_midfoot_r")
            for gid in [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, gname)]
            if gid >= 0
        ]
        self._foot_orig_solref = [self.model.geom_solref[g].copy() for g in self._foot_col_gids]
        self._sp_physics_active = False
        self._sp_fluid_lerp = False
        self._sp_q_act = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self._sp_q_prev = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self._jnt_body_idx = np.array(
            [self.model.jnt_bodyid[j] for j in jnt_ids],
            dtype=np.int32,
        )
        # Map MuJoCo body_id -> BoneToleranceMonitor index [0..18] for joint-level fracture impairment
        self._mj_to_mon_idx = {int(bid): idx for idx, bid in enumerate(self.tolerance.mj_body_ids)}

        self.muscle_forces = np.maximum(self.model.actuator_gainprm[:, 2], 400.0)
        self.nu = self.model.nu  # 76

        self.jnt_weights = np.ones(len(JOINT_NAMES), dtype=np.float32)
        for i, jn in enumerate(JOINT_NAMES):
            if any(k in jn for k in ("hip_", "knee_", "ankle_")):
                self.jnt_weights[i] = 2.0
            elif any(k in jn for k in ("lumbar_", "thorax_")):
                self.jnt_weights[i] = 1.5
            elif any(k in jn for k in ("wrist_", "neck_", "head_", "pronation_")):
                self.jnt_weights[i] = 0.35

        self.foot_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in ("l_foot", "r_foot", "l_toes", "r_toes")
        ]
        self.pelvis_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.thorax_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        if self.thorax_id < 0:
            self.thorax_id = self.pelvis_id
        self.l_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self._perturb_steps = 0
        self._perturb_cooldown = 40
        self._perturb_body_id = self.pelvis_id
        self._perturb_force = np.zeros(3, dtype=np.float64)

        # Spinal Ia stretch reflex gains per joint (tuned for vmax=6.5 fast-twitch dynamics)
        self.kp = np.full(len(JOINT_NAMES), 120.0, dtype=np.float64)
        self.kd = np.full(len(JOINT_NAMES), 12.0, dtype=np.float64)
        self.solve_w = np.ones(len(JOINT_NAMES), dtype=np.float64)
        for i, jn in enumerate(JOINT_NAMES):
            if jn.startswith(("lumbar_", "thorax_")):
                self.kp[i], self.kd[i] = 420.0, 36.0
                self.solve_w[i] = 2.0
            elif jn.startswith(("hip_flex_", "hip_abd_")):
                self.kp[i], self.kd[i] = 380.0, 28.0
                self.solve_w[i] = 2.2
            elif jn.startswith("knee_flex_"):
                self.kp[i], self.kd[i] = 360.0, 22.0
                self.solve_w[i] = 2.2
            elif jn.startswith("ankle_flex_"):
                self.kp[i], self.kd[i] = 340.0, 22.0
                self.solve_w[i] = 2.1
            elif any(k in jn for k in ("hip_", "knee_", "ankle_")):
                self.kp[i], self.kd[i] = 300.0, 22.0
                self.solve_w[i] = 2.0
            elif jn.startswith("shoulder_abd_"):
                self.kp[i], self.kd[i] = 220.0, 14.0
                self.solve_w[i] = 1.8
            elif jn.startswith(("shoulder_", "elbow_")):
                self.kp[i], self.kd[i] = 150.0, 11.0
                self.solve_w[i] = 1.2
            elif any(k in jn for k in ("wrist_", "neck_", "head_", "toe_")):
                self.kp[i], self.kd[i] = 45.0, 4.0
                self.solve_w[i] = 0.7

        self.kp *= 0.65
        self.kd *= 1.25
        self.kp[[31, 38]] = 18.0
        self.kd[[31, 38]] = 2.5

        self.jnt_act_scale = np.full(len(JOINT_NAMES), 0.56, dtype=np.float32)
        for i, jn in enumerate(JOINT_NAMES):
            if any(k in jn for k in ("hip_", "knee_", "ankle_", "lumbar_", "thorax_")):
                self.jnt_act_scale[i] = 0.80
            elif any(k in jn for k in ("wrist_", "neck_", "head_", "pronation_", "toe_")):
                self.jnt_act_scale[i] = 0.16

        self.skill_cadence = dict(SKILL_CADENCE)

        # 12 anatomical muscle group synergies -> 76 muscles map (exact MuJoCo model.nu XML order)
        self.muscle_group_mat = np.zeros((self.nu, 12), dtype=np.float32)
        for m_idx in range(self.nu):
            mid = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, m_idx) or ""
            is_l = mid.endswith("_l")
            if any(k in mid for k in ("iliopsoas", "sartorius", "tensor_fasciae", "adductor")):
                g = 0 if is_l else 1
            elif any(k in mid for k in ("gluteus", "piriformis", "hip_int")):
                g = 2 if is_l else 3
            elif any(k in mid for k in ("rectus_femoris", "vastus")):
                g = 4 if is_l else 5
            elif any(k in mid for k in ("biceps_fem", "semitendinosus")):
                g = 6 if is_l else 7
            elif any(k in mid for k in ("gastroc", "soleus", "tibialis", "peroneus", "digitorum")):
                g = 8 if is_l else 9
            else:
                g = 10 if is_l else 11
            self.muscle_group_mat[m_idx, g] = 1.0

        _leg_prime = (
            "gluteus", "iliopsoas", "rectus_femoris", "vastus", "biceps_fem",
            "semitendinosus", "gastroc", "soleus", "tibialis", "peroneus",
            "adductor", "sartorius", "tensor_fasciae", "piriformis", "hip_int",
        )
        self._gto_quiet_mask = np.array(
            [
                (not any(k in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or "") for k in _leg_prime))
                or ("digitorum" in (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) or ""))
                for i in range(self.nu)
            ],
            dtype=bool,
        )

        self.act_dim = len(JOINT_NAMES) + 12  # 51
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.act_dim,), dtype=np.float32)
        self.obs_dim = 315
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(self.obs_dim,), dtype=np.float32)

        self.skill_id = 3
        self.target_vx = SKILL_SPEED_MAP[3]
        self.target_vy = 0.0
        self.target_yaw = 0.0
        self.phase = 0.0
        self.step_count = 0
        self.prev_ctrl = np.zeros(self.nu, dtype=np.float32)
        self.prev_x = 0.0
        self.cleared_obstacles = set()
        self.user_ctrl_override = None

        self._getup_active = False
        self._getup_state = 0
        self._getup_t = 0
        self._getup_rise_t = 0
        self._getup_fade_t = 0
        self._getup_ok_steps = 0
        self._getup_stuck_t = 0
        self._getup_uncross_t = 0
        self._getup_uncross_side = 0
        self._getup_roll_dir = 1.0
        self._down_steps = 0
        self._post_getup_ramp = 0
        self._yaw_realign_active = False
        self._airborne_drop_steps = 0
        self._drop_absorb_steps = 0
        self._jump_air_steps = 0
        self._step_hop_steps = 0
        self._jump_cooldown = 0

    def close(self):
        if os.path.exists(self._tmp_xml):
            try:
                os.remove(self._tmp_xml)
            except OSError:
                pass

    def _select_skill_for_reset(self, options=None) -> tuple[int, float]:
        if options and "skill" in options:
            sid = SKILL_TO_ID.get(options["skill"], 3)
        elif self.skill_mode in SKILL_TO_ID:
            sid = SKILL_TO_ID[self.skill_mode]
        elif self.skill_mode == "locomotion":
            probs = [0.10, 0.25, 0.32, 0.33]
            sid = int(self.np_random.choice([0, 1, 2, 3], p=probs))
        elif self.skill_mode == "auto_parkour":
            sid = int(self.np_random.choice([2, 3], p=[0.75, 0.25]))
        else:
            probs = [0.08, 0.13, 0.14, 0.19, 0.10, 0.08, 0.07, 0.06, 0.11, 0.04]
            sid = int(self.np_random.choice(len(SKILL_NAMES), p=probs))

        vx = SKILL_SPEED_MAP[sid] * float(self.np_random.uniform(0.88, 1.08))
        return sid, vx

    def _ground_height_at(self, x: float, y: float) -> float:
        z = 0.0
        for ob in self.obstacles:
            ox, oy, oz = ob.pos
            hx, hy, hz = ob.size
            if abs(x - ox) <= hx and abs(y - oy) <= hy and (oz - hz) < 0.65:
                z = max(z, oz + hz)
        return float(z)

    def _next_obstacle_dist(self, x: float) -> float | None:
        """Horizontal distance to the next relevant jump/vault/gap edge ahead of x."""
        best = None
        for ob in self.obstacles:
            if ob.id in self.cleared_obstacles or ob.id.startswith("lane") or ob.id.endswith(("_post_l", "_post_r")):
                continue
            if ob.id.startswith(("tower", "g_start", "drop1")):
                d = float(ob.pos[0] + ob.size[0] - x)
            else:
                d = float(ob.pos[0] - ob.size[0] - x)
            if 0.0 < d < 8.0 and (best is None or d < best):
                best = d
        return best

    def _infer_auto_skill(self, lidar: np.ndarray, cur_ground: float, vel_x: float) -> tuple[int, float]:
        """Speed-adaptive autonomous skill selection from local obstacle lidar."""
        ahead_g = lidar[2:10] - cur_ground   # [0.35, 0.6, 0.85, 1.1, 1.4, 1.7, 2.0, 2.4]m
        ahead_c = lidar[18:26] - cur_ground

        if np.min(ahead_c[:5]) < 1.65:
            return 8, SKILL_SPEED_MAP[8]  # crouch_dash early under overhead beam

        reach_n = 5 if vel_x >= 1.8 else (4 if vel_x >= 0.90 else 3)
        max_h = float(np.max(ahead_g[:reach_n]))
        if max_h > 0.78:
            return 5, SKILL_SPEED_MAP[5]  # vault barrier
        if 0.36 < max_h <= 0.78:
            wide_hits = int(np.sum(ahead_g[:reach_n + 1] > 0.30))
            if wide_hits >= 2 and ahead_g[min(reach_n, 4)] > 0.30:
                return 6, SKILL_SPEED_MAP[6]  # wide deck -> box_climb
            return 4, SKILL_SPEED_MAP[4]      # narrow barrier -> hurdle_jump
        if 0.16 < max_h <= 0.36:
            return 6, SKILL_SPEED_MAP[6]      # step-up onto deck
        if np.min(ahead_g[1:6]) < -0.28 and cur_ground > 0.30:
            if np.max(ahead_g[3:8]) > -0.15:
                return 7, SKILL_SPEED_MAP[7]  # gap_leap across chasm
            return 9, SKILL_SPEED_MAP[9]      # drop_roll off elevated tower
        if self.data.qvel[2] < -1.8 and (self.data.xpos[self.pelvis_id, 2] - cur_ground) < 1.35:
            return 9, SKILL_SPEED_MAP[9]      # brace for hard falling impact
        if abs(self.target_vx) < 0.25:
            return 0, 0.0
        if self.target_vx < 1.65:
            return 1, self.target_vx
        if self.target_vx < 2.65:
            return 2, self.target_vx
        return 3, self.target_vx

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.tolerance.reset()

        course_spawn = COURSES.get(self.course_id, COURSES["gauntlet_pro"])["spawn"]
        self.skill_id, self.target_vx = self._select_skill_for_reset(options)
        self.target_vy = 0.0
        self.target_yaw = 0.0
        use_rsi = bool(self.np_random.random() < self.rsi_prob)
        self.stand_start = not use_rsi
        if use_rsi:
            if self.skill_id in (4, 5, 7):
                self.phase = float(self.np_random.uniform(0.18, 0.46))
            else:
                self.phase = float(self.np_random.uniform(0.0, 1.0))
        elif self.skill_id == 0:
            self.phase = 0.0
        elif self.skill_id in (4, 5, 7):
            self.phase = 0.115
        elif self.skill_id == 9:
            self.phase = 0.14
        else:
            self.phase = 0.25
        self.step_count = 0
        self._jump_push_steps = 0
        self._perturb_steps = 0
        self._perturb_cooldown = int(self.np_random.integers(25, 65))
        self._stair_brake_alpha = 0.0
        self._down_steps = 0
        self._getup_active = False
        self._getup_state = 0
        self._getup_t = 0
        self._getup_rise_t = 0
        self._getup_fade_t = 0
        self._getup_ok_steps = 0
        self._getup_stuck_t = 0
        self._getup_uncross_t = 0
        self._getup_uncross_side = 0
        self._getup_roll_dir = 1.0
        self._post_getup_ramp = 0
        self._yaw_realign_active = False
        self._airborne_drop_steps = 0
        self._drop_absorb_steps = 0
        self._jump_air_steps = 0
        self._step_hop_steps = 0
        self._jump_cooldown = 0
        self._sw_air_l = False
        self._sw_air_r = False
        self._reach_hold_steps = 0
        self._next_switch_step = int(self.np_random.integers(70, 145))
        self.cleared_obstacles.clear()

        spawn_x = float(course_spawn[0])
        spawn_y = float(course_spawn[1])
        base_z = float(course_spawn[2])

        if use_rsi and self.obstacles:
            if self.course_id == "stairs_descent":
                cand_x = float(self.np_random.uniform(0.2, 3.4))
                spawn_x = cand_x
                base_z = self._ground_height_at(spawn_x, spawn_y)
            else:
                parkour_obs = [ob for ob in self.obstacles if not ob.id.startswith("lane") and not ob.id.endswith("_post_l") and not ob.id.endswith("_post_r")]
                if parkour_obs and self.np_random.random() < 0.65:
                    ob = parkour_obs[int(self.np_random.integers(0, len(parkour_obs)))]
                    if ob.id.startswith(("tower", "g_start", "drop1")):
                        cand_x = float(ob.pos[0] + ob.size[0] - self.np_random.uniform(1.05, 1.85))
                    else:
                        cand_x = float(ob.pos[0] - ob.size[0] - self.np_random.uniform(0.95, 1.85))
                    if cand_x >= spawn_x:
                        spawn_x = cand_x
                        base_z = self._ground_height_at(spawn_x, spawn_y)

        q_ref, dz, pitch = get_target_pose(self.skill_id, self.phase, self.target_vx)

        if use_rsi:
            cadence = self.skill_cadence[self.skill_id]
            q_next, _, _ = get_target_pose(self.skill_id, (self.phase + cadence * 0.02) % 1.0, self.target_vx)
            qd_ref = (q_next - q_ref) / 0.02

            self.data.qpos[self.jnt_qadr] = np.clip(
                q_ref + self.np_random.normal(0.0, 0.03, size=len(q_ref)),
                self.jnt_min,
                self.jnt_max,
            )
            self.data.qvel[self.jnt_vadr] = qd_ref
            self.data.qpos[0] = spawn_x
            self.data.qpos[1] = spawn_y
            self.data.qpos[2] = 0.935 + base_z + max(dz, -0.25)
            half_p = 0.5 * pitch
            half_r = 0.0
            if self.skill_id in (1, 2, 3, 6, 8) and self.np_random.random() < 0.22:
                half_p += 0.5 * float(self.np_random.uniform(-0.14, 0.14))
                half_r = 0.5 * float(self.np_random.uniform(-0.14, 0.14))
                self.data.qvel[1] = float(self.np_random.uniform(-0.35, 0.35))
            else:
                self.data.qvel[1] = 0.0
            cp, sp = np.cos(half_p), np.sin(half_p)
            cr, sr = np.cos(half_r), np.sin(half_r)
            self.data.qpos[3:7] = [cp * cr, cp * sr, sp * cr, -sp * sr]
            self.data.qvel[0] = min(self.target_vx * 0.65, 2.6)
            self.data.qvel[2] = 0.0
        else:
            q_ready, _, _ = get_target_pose(0, 0.0, 0.0)
            self.data.qpos[0] = spawn_x
            self.data.qpos[1] = spawn_y
            self.data.qpos[2] = 0.920 + base_z
            n_std = 0.002 if self.control_mode == "gpu_specialist" else 0.015
            self.data.qpos[self.jnt_qadr] = np.clip(
                q_ready + self.np_random.normal(0.0, n_std, size=len(self.jnt_qadr)),
                self.jnt_min,
                self.jnt_max,
            )

        mujoco.mj_forward(self.model, self.data)
        if self.control_mode == "gpu_specialist":
            sole_zs = [
                float(self.data.xpos[self.l_foot_id, 2]) - 0.072,
                float(self.data.xpos[self.r_foot_id, 2]) - 0.072,
            ]
        else:
            sole_zs = [
                float(self.data.xpos[self.l_foot_id, 2]) - 0.070,
                float(self.data.xpos[self.r_foot_id, 2]) - 0.070,
                float(self.data.xpos[self.foot_ids[2], 2]) - 0.016,
                float(self.data.xpos[self.foot_ids[3], 2]) - 0.016,
            ]
        min_sole_z = min(sole_zs)
        ground_z = self._ground_height_at(spawn_x, spawn_y)
        self.data.qpos[2] += (ground_z + 0.003 - min_sole_z)
        mujoco.mj_forward(self.model, self.data)

        self.data.act[:] = 0.10
        self.prev_ctrl[:] = 0.10
        self._sp_q_act = self.data.qpos[self.jnt_qadr].copy()
        self.prev_x = float(self.data.qpos[0])
        return self._get_obs(), {}

    def _sync_specialist_physics(self, enable: bool):
        """Sync intrinsic sarcomere viscosity & armature when running gpu_specialist, preserving muscle_ppo untouched."""
        if enable == self._sp_physics_active:
            return
        self._sp_physics_active = enable
        if enable:
            self.model.dof_damping[self.jnt_vadr] = self._base_dof_damping + self.pd_kd
            self.model.dof_armature[self.jnt_vadr] = 0.028
            self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
            for g in self._toe_gids:
                self.model.geom_contype[g] = 0
                self.model.geom_conaffinity[g] = 0
            for g in self._foot_col_gids:
                self.model.geom_solref[g] = [0.015, 1.0]
            self._sp_q_act = self.data.qpos[self.jnt_qadr].copy()
        else:
            self.model.dof_damping[self.jnt_vadr] = self._base_dof_damping
            self.model.dof_armature[self.jnt_vadr] = self._base_dof_armature
            self.model.opt.integrator = self._base_integrator
            for g, (ct, ca) in zip(self._toe_gids, self._toe_orig_col):
                self.model.geom_contype[g] = ct
                self.model.geom_conaffinity[g] = ca
            for g, sr in zip(self._foot_col_gids, self._foot_orig_solref):
                self.model.geom_solref[g] = sr

    def _joint_fracture_impairment(self) -> np.ndarray:
        """Per-DOF impairment [0..1] for fractured bones (mirrors muscle impairment for internal stabilizers)."""
        imp = np.ones(len(JOINT_NAMES), dtype=np.float64)
        if not self.tolerance.config.fracture_enabled or not np.any(self.tolerance.fractured):
            return imp
        f_scale = 0.28 if self.allow_getup else 0.12
        for i, bid in enumerate(self._jnt_body_idx):
            mi = self._mj_to_mon_idx.get(int(bid), -1)
            if mi >= 0 and self.tolerance.fractured[mi]:
                imp[i] = f_scale
        return imp

    def _get_heading_yaw(self) -> float:
        R = quat_to_rotmat(self.data.qpos[3:7])
        fwd = R[:, 0]
        return float(np.arctan2(fwd[1], fwd[0]))

    def _is_descending_stairs(self, cy: float, sy: float) -> bool:
        """Detect step-down staircase terrain underfoot or within one step ahead."""
        if self.skill_id not in (1, 2, 6, 8):
            return False
        px_w = float(self.data.xpos[self.pelvis_id, 0])
        py_w = float(self.data.xpos[self.pelvis_id, 1])
        cur_g = self._ground_height_at(px_w, py_w)
        ahead_step_dz = self._ground_height_at(px_w + 0.32 * cy, py_w + 0.32 * sy) - cur_g
        trailing_g = self._ground_height_at(px_w - 0.26 * cy, py_w - 0.26 * sy)
        return ahead_step_dz < -0.05 or (trailing_g - cur_g) > 0.08

    def _get_obs(self) -> np.ndarray:
        ppos = self.data.qpos[:3].copy()
        R = quat_to_rotmat(self.data.qpos[3:7])
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        cy, sy = np.cos(yaw), np.sin(yaw)

        cur_g = self._ground_height_at(float(ppos[0]), float(ppos[1]))
        rel_z = float(ppos[2] - cur_g)

        R_yaw_T = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
        up_local = R_yaw_T @ R[:, 2]
        fwd_local = R_yaw_T @ R[:, 0]
        v_lin_local = R_yaw_T @ self.data.qvel[:3]
        v_ang_local = R_yaw_T @ self.data.qvel[3:6]

        q_norm = (self.data.qpos[self.jnt_qadr] - self.jnt_mid) / self.jnt_half
        qd_scaled = np.clip(self.data.qvel[self.jnt_vadr] * 0.1, -5.0, 5.0)
        act = np.clip(self.data.act, 0.0, 1.0)
        mforce = np.clip(-self.data.actuator_force / self.muscle_forces, -1.5, 2.5)
        touch = np.log1p(np.maximum(self.data.sensordata[:8], 0.0)) * 0.15
        stress = np.clip(self.tolerance.smoothed_stress, 0.0, 2.0)

        skill_oh = np.zeros(len(SKILL_NAMES), dtype=np.float32)
        skill_oh[self.skill_id] = 1.0
        px_o, py_o = float(self.data.xpos[self.pelvis_id, 0]), float(self.data.xpos[self.pelvis_id, 1])
        stair_ahead = self.skill_id == 1 and (
            self._ground_height_at(px_o + 1.05 * cy, py_o + 1.05 * sy) - cur_g < -0.04
            or self._ground_height_at(px_o + 0.65 * cy, py_o + 0.65 * sy) - cur_g < -0.04
            or self._ground_height_at(px_o - 0.65 * cy, py_o - 0.65 * sy) - cur_g > 0.04
        )
        want_brake = self._is_descending_stairs(cy, sy) or stair_ahead
        if want_brake:
            self._stair_brake_alpha = 1.0
        else:
            self._stair_brake_alpha = max(0.0, getattr(self, "_stair_brake_alpha", 0.0) - 0.010)
        obs_vx = (1.0 - self._stair_brake_alpha) * self.target_vx + self._stair_brake_alpha * 0.65
        cmd = np.array([
            obs_vx / 5.0,
            self.target_vy / 2.0,
            np.sin(2.0 * np.pi * self.phase),
            np.cos(2.0 * np.pi * self.phase),
        ], dtype=np.float32)

        lidar = sample_obstacle_lidar(ppos[:2], yaw, self.obstacles)
        self._last_lidar = lidar
        lidar_rel = np.concatenate([
            np.clip(lidar[:16] - cur_g, -1.5, 2.5),
            np.clip(lidar[16:] - cur_g, 0.0, 3.0),
        ])

        obs = np.concatenate([
            np.array([rel_z], dtype=np.float32),
            up_local.astype(np.float32),
            fwd_local[:2].astype(np.float32),
            v_lin_local.astype(np.float32),
            v_ang_local.astype(np.float32),
            q_norm.astype(np.float32),
            qd_scaled.astype(np.float32),
            act.astype(np.float32),
            mforce.astype(np.float32),
            touch.astype(np.float32),
            stress.astype(np.float32),
            cmd,
            skill_oh,
            lidar_rel.astype(np.float32),
        ])
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    def _solve_muscle_excitations(
        self, J: np.ndarray, tau_des: np.ndarray, solve_w: np.ndarray | None = None
    ) -> np.ndarray:
        """Solve box-constrained NNLS min_{a in [0.01,1]^76} || W (tau_des + (F0 J)^T a) ||^2 via warm-started Diag-FISTA."""
        w = self.solve_w if solve_w is None else solve_w
        Ma = -(self.muscle_forces[:, None] * J)
        AwT = Ma.T * w[:, None]
        H = AwT.T @ AwT
        H[np.diag_indices(self.nu)] += 3.0
        rhs = AwT.T @ (w * tau_des)
        D = np.sqrt(np.diag(H) + 1e-6)
        invD = 1.0 / D
        Hn = (H * invD[:, None]) * invD[None, :]
        rhsn = rhs * invD
        v = np.full(self.nu, 0.1147, dtype=np.float64)
        for _ in range(2):
            v = Hn @ v
            v /= (np.linalg.norm(v) + 1e-9)
        invLn = 1.0 / max(float(v @ (Hn @ v)) * 1.15, 1.0)
        b = np.clip(self.prev_ctrl, 0.01, 1.0) * D
        y = b.copy()
        t_f = 1.0
        lo = 0.01 * D
        hi = D
        for _ in range(7):
            bn = np.clip(y - invLn * (Hn @ y - rhsn), lo, hi)
            tn = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_f * t_f))
            y = bn + ((t_f - 1.0) / tn) * (bn - b)
            b = bn
            t_f = tn
        return np.clip(b * invD, 0.0, 1.0)

    def _apply_idle_balance_feedback(
        self,
        q_tgt: np.ndarray,
        R_yaw_T: np.ndarray,
        pitch_fwd: float,
        roll_lat: float,
        vx: float,
        vy: float,
        wx: float,
        wy: float,
        scale: float = 1.0,
    ) -> None:
        """Mid-arch COM-over-feet balance feedback used by idle_balance & State 3 get-up settle."""
        com_xy = R_yaw_T[:2, :2] @ self.data.subtree_com[self.pelvis_id, :2]
        foot_mid_w = (
            0.40 * (self.data.xpos[self.l_foot_id, :2] + self.data.xpos[self.r_foot_id, :2])
            + 0.10 * (self.data.xpos[self.foot_ids[2], :2] + self.data.xpos[self.foot_ids[3], :2])
        )
        foot_mid_loc = R_yaw_T[:2, :2] @ foot_mid_w
        dx_err = float(com_xy[0] - foot_mid_loc[0])
        dy_err = float(com_xy[1] - foot_mid_loc[1])
        ank_fb = np.clip(2.4 * dx_err + 0.65 * vx, -0.32, 0.32) * scale
        hip_fb = np.clip(0.85 * pitch_fwd + 0.16 * wy + 1.1 * dx_err + 0.30 * vx, -0.38, 0.38) * scale
        lat_fb = np.clip(1.4 * roll_lat + 0.22 * wx + 1.8 * dy_err + 0.35 * vy, -0.30, 0.30) * scale
        q_tgt[29] += ank_fb
        q_tgt[36] += ank_fb
        q_tgt[25] += hip_fb
        q_tgt[32] += hip_fb
        q_tgt[26] += lat_fb
        q_tgt[33] -= lat_fb
        q_tgt[30] += np.clip(0.9 * roll_lat + 0.12 * wx, -0.25, 0.25) * scale
        q_tgt[37] -= np.clip(0.9 * roll_lat + 0.12 * wx, -0.25, 0.25) * scale
        q_tgt[1] -= np.clip(0.8 * roll_lat + 0.10 * wx, -0.25, 0.25) * scale

    def _update_getup_state_machine(
        self,
        up0: np.ndarray,
        v0: np.ndarray,
        R0: np.ndarray,
        rz0: float,
        yaw0: float,
    ) -> bool:
        """Advance 3-state breakfall & height-gated get-up machine strictly ONCE per 50 Hz step."""
        is_down = (up0[2] < 0.56) or (rz0 < 0.42 and self.skill_id != 8) or (rz0 < 0.30)
        chest_up0 = float(R0[2, 0])
        lF = float(np.sum(self.data.sensordata[0:3]))
        rF = float(np.sum(self.data.sensordata[4:7]))
        lf = self.data.xpos[self.l_foot_id, :2]
        rf = self.data.xpos[self.r_foot_id, :2]
        fm_w = (
            0.40 * (lf + rf)
            + 0.10 * (self.data.xpos[self.foot_ids[2], :2] + self.data.xpos[self.foot_ids[3], :2])
        )
        cdist = float(np.linalg.norm(self.data.subtree_com[self.pelvis_id, :2] - fm_w))

        if not self._getup_active:
            if is_down:
                lin_spd = float(np.linalg.norm(self.data.qvel[:3]))
                ang_spd = float(np.linalg.norm(self.data.qvel[3:6]))
                if lin_spd < 0.95 and ang_spd < 2.8:
                    self._down_steps += 1
                else:
                    self._down_steps = max(0, self._down_steps - 1)
                if self.allow_getup and self._down_steps >= 12:
                    self._getup_active = True
                    self._getup_state = 1 if (chest_up0 > -0.30 and up0[2] < 0.60) else 2
                    self._getup_t = 0
                    self._getup_rise_t = 0
                    self._getup_fade_t = 0
                    self._getup_ok_steps = 0
                    self._getup_stuck_t = 0
            else:
                self._down_steps = 0
            return is_down

        if self._getup_uncross_t > 0:
            self._getup_uncross_t -= 1
            self._getup_t += 1
            if self._getup_uncross_t == 0:
                self._getup_rise_t = 55
                self._getup_stuck_t = 0
            return is_down

        self._getup_t += 1
        if self._getup_state == 1:  # Roll onto side/prone with tucked arms (zero kickstand)
            if chest_up0 <= -0.35 or (up0[2] >= 0.65 and (lF + rF) > 100.0):
                self._getup_state = 2
                self._getup_rise_t = 0
                self._getup_stuck_t = 0
            elif self._getup_t % 55 == 54:
                self._getup_roll_dir = -float(self._getup_roll_dir)
        elif self._getup_state == 2:  # Continuous height-gated squat-to-stand rise
            if up0[2] < 0.20 and chest_up0 > -0.10 and self._getup_rise_t < 15:
                self._getup_state = 1
                self._getup_rise_t = 0
                self._getup_stuck_t = 0
                return is_down
            s = float(np.clip(self._getup_rise_t / 60.0, 0.0, 1.0))
            z_tgt = 0.44 + 0.50 * s
            if up0[2] > 0.78 and rz0 >= (z_tgt - 0.16) and (lF + rF) > 120.0:
                self._getup_rise_t = min(65, self._getup_rise_t + 1)
            elif up0[2] < 0.55:
                self._getup_rise_t = max(0, self._getup_rise_t - 2)
            q = self.data.qpos[self.jnt_qadr]
            knees_ok = max(float(q[28]), float(q[35])) < 0.72
            cy0, sy0 = float(np.cos(yaw0)), float(np.sin(yaw0))
            d_ft = lf - rf
            dx_ft = abs(cy0 * float(d_ft[0]) + sy0 * float(d_ft[1]))
            dy_ft = -sy0 * float(d_ft[0]) + cy0 * float(d_ft[1])
            stance_ok = (dy_ft >= 0.02) and (dx_ft <= 0.36)
            feet_crossed = (dy_ft < -0.02) or (dx_ft > 0.44)
            feet_ok = ((lF + rF) > 260.0) and cdist < 0.18 and (stance_ok or self._getup_t > 120)
            if (
                self._getup_rise_t >= 48
                and up0[2] > 0.91
                and rz0 > 0.86
                and knees_ok
                and feet_ok
                and float(np.linalg.norm(v0[:2])) < 0.35
            ):
                self._getup_state = 3
                self._getup_fade_t = 0
                self._getup_ok_steps = 0
                self._getup_stuck_t = 0
            elif self._getup_rise_t >= 48 and self._getup_t < 200 and up0[2] > 0.88 and rz0 > 0.68 and (feet_crossed or (float(q[26]) < -0.22 and float(q[33]) < -0.22)):
                self._getup_stuck_t = getattr(self, "_getup_stuck_t", 0) + 1
                if self._getup_stuck_t >= 18:
                    px2 = self.data.xpos[self.pelvis_id, :2]
                    self._getup_uncross_side = (0 if np.linalg.norm(lf - px2) >= np.linalg.norm(rf - px2) else 1) if dx_ft > 0.32 else (0 if lF <= rF else 1)
                    self._getup_uncross_t = 18
                    self._getup_stuck_t = 0
            else:
                self._getup_stuck_t = 0
        else:  # State 3: fade_and_balance_settle -> pure muscle standing before resuming locomotion
            self._getup_fade_t += 1
            if up0[2] < 0.78 or rz0 < 0.72:
                self._getup_state = 2
                self._getup_rise_t = 35
                self._getup_fade_t = 0
                self._getup_ok_steps = 0
            elif self._getup_fade_t >= 25 and up0[2] > 0.90 and rz0 > 0.85 and cdist < 0.16 and float(np.linalg.norm(v0[:2])) < 0.65:
                self._getup_ok_steps += 1
                if self._getup_ok_steps >= 4:
                    self._getup_active = False
                    self._getup_state = 0
                    self._getup_t = 0
                    self._getup_rise_t = 0
                    self._getup_fade_t = 0
                    self._down_steps = 0
                    self._getup_ok_steps = 0
                    self._getup_stuck_t = 0
                    self._getup_uncross_t = 0
                    self._post_getup_ramp = 25
                    self.phase = 0.0
                    if self.skill_mode != "user_steered":
                        self.target_yaw = yaw0
                        self._yaw_realign_active = True
            else:
                self._getup_ok_steps = 0
        return is_down

    def _compute_getup_targets(
        self,
        q_tgt: np.ndarray,
        kp_eff: np.ndarray,
        kd_eff: np.ndarray,
        solve_w_eff: np.ndarray,
        R_yaw_T: np.ndarray,
        v_loc: np.ndarray,
        w_loc: np.ndarray,
        pitch_fwd: float,
        roll_lat: float,
    ) -> np.ndarray:
        """Read-only 100 Hz pose targets for the 3-state breakfall & get-up state machine."""
        vx, vy = float(v_loc[0]), float(v_loc[1])
        wx, wy = float(w_loc[0]), float(w_loc[1])
        q_tgt = np.zeros_like(q_tgt)

        if self._getup_state == 1:  # Roll onto side/prone with tucked arms (zero kickstand)
            r_sgn = float(self._getup_roll_dir)
            q_tgt[0] = 0.25
            q_tgt[1] = 0.35 * r_sgn
            q_tgt[2] = 0.72 * r_sgn
            q_tgt[5] = 0.65 * r_sgn
            q_tgt[11] = q_tgt[18] = -0.85
            q_tgt[12] = q_tgt[19] = 0.08
            q_tgt[14] = q_tgt[21] = -1.25
            if r_sgn > 0:
                q_tgt[25], q_tgt[28] = -1.30, 1.65
                q_tgt[32], q_tgt[35] = -0.25, 0.25
            else:
                q_tgt[32], q_tgt[35] = -1.30, 1.65
                q_tgt[25], q_tgt[28] = -0.25, 0.25
            kp_eff[:] = 240.0
            kd_eff[:] = 24.0
            return q_tgt

        if self._getup_state == 2:  # Continuous rise from balanced squat -> idle_balance
            s = float(np.clip(self._getup_rise_t / 60.0, 0.0, 1.0))
            q_ready, _, _ = get_target_pose(0, 0.0, 0.0)
            q_squat = np.zeros_like(q_tgt)
            q_squat[0] = 0.22
            q_squat[3] = 0.06
            q_squat[11] = q_squat[18] = -0.65
            q_squat[12] = q_squat[19] = 0.16
            q_squat[14] = q_squat[21] = -0.60
            q_squat[25] = q_squat[32] = -0.82
            q_squat[26] = q_squat[33] = 0.10
            q_squat[28] = q_squat[35] = 1.62
            q_squat[29] = q_squat[36] = -0.72

            q_tgt = (1.0 - s) * q_squat + s * q_ready
            q_tgt[26] = max(float(q_tgt[26]), 0.04)
            q_tgt[33] = max(float(q_tgt[33]), 0.04)
            legs = [0, 1, 3, 25, 26, 28, 29, 32, 33, 35, 36]
            kp_eff[legs] = (1.0 - s) * 340.0 + s * self.kp[legs]
            kd_eff[legs] = (1.0 - s) * 30.0 + s * self.kd[legs]
            solve_w_eff[[0, 25, 28, 29, 32, 35, 36]] = 2.8 - 0.6 * s
            if self._getup_uncross_t > 0:
                lift = self._getup_uncross_t > 9
                q_cur = self.data.qpos[self.jnt_qadr]
                if self._getup_uncross_side == 0:
                    h_pl = float(np.clip(q_cur[32], -0.26, 0.02))
                    q_tgt[25], q_tgt[26], q_tgt[28], q_tgt[29] = (-0.85, 0.24, 1.35, -0.30) if lift else (h_pl, 0.10, 0.25, -0.15)
                    q_tgt[32], q_tgt[33], q_tgt[35], q_tgt[36] = (-0.18, 0.08, 0.28, -0.16)
                else:
                    h_pl = float(np.clip(q_cur[25], -0.26, 0.02))
                    q_tgt[32], q_tgt[33], q_tgt[35], q_tgt[36] = (-0.85, 0.24, 1.35, -0.30) if lift else (h_pl, 0.10, 0.25, -0.15)
                    q_tgt[25], q_tgt[26], q_tgt[28], q_tgt[29] = (-0.18, 0.08, 0.28, -0.16)
                kp_eff[[25, 26, 28, 29, 32, 33, 35, 36]] = 420.0
                solve_w_eff[[25, 26, 28, 29, 32, 33, 35, 36]] = 3.2
            return q_tgt

        # State 3: fade_and_balance_settle — smooth handoff to crisp upright posture before resuming locomotion
        q_ready, _, _ = get_target_pose(0, 0.0, 0.0)
        q_tgt = q_ready.copy()
        q_tgt[0] = -0.05
        q_tgt[3] = -0.02
        kp_eff[0:6] = 360.0
        kd_eff[0:6] = 32.0
        fade = float(np.clip(1.0 - self._getup_fade_t / 25.0, 0.0, 1.0))
        fb_scale = float(np.clip(1.0 - 0.70 * fade, 0.30, 1.0))
        self._apply_idle_balance_feedback(q_tgt, R_yaw_T, pitch_fwd, roll_lat, vx, vy, wx, wy, scale=fb_scale)
        return q_tgt

    def _compute_getup_assist(
        self, up_loc_z: float, rz_pre: float, R_pre: np.ndarray
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        """Angle-gated external assist strictly during ground roll/rise; fades to 0 in State 3."""
        th_f = np.zeros(6, dtype=np.float64)
        pv_f = np.zeros(6, dtype=np.float64)
        if not (self.allow_getup and self._getup_active):
            return False, th_f, pv_f

        state = int(self._getup_state)
        R_th = self.data.xmat[self.thorax_id].reshape(3, 3)
        err_th = np.cross(R_th[:, 2], np.array([0.0, 0.0, 1.0]))
        err_pv = np.cross(R_pre[:, 2], np.array([0.0, 0.0, 1.0]))
        fm_w = (
            0.40 * (self.data.xpos[self.l_foot_id, :2] + self.data.xpos[self.r_foot_id, :2])
            + 0.10 * (self.data.xpos[self.foot_ids[2], :2] + self.data.xpos[self.foot_ids[3], :2])
        )
        lF = float(np.sum(self.data.sensordata[0:3]))
        rF = float(np.sum(self.data.sensordata[4:7]))
        foot_g = float(np.clip((lF + rF) / 220.0, 0.0, 1.0))

        if state == 1:  # ZERO vertical lift while rolling off back
            r_sgn = float(self._getup_roll_dir)
            th_f[:2] = -70.0 * self.data.qvel[:2]
            pv_f[:2] = -70.0 * self.data.qvel[:2]
            ax = R_pre[:, 2]
            th_f[3:6] = np.clip(140.0 * r_sgn * ax - 32.0 * self.data.qvel[3:6], -155.0, 155.0)
            pv_f[3:6] = np.clip(120.0 * r_sgn * ax - 30.0 * self.data.qvel[3:6], -135.0, 135.0)
            return True, th_f, pv_f

        if state == 2:  # Angle-gated continuous rise: strictly zero lift when inverted/flat
            up_gate = float(np.clip((up_loc_z - 0.25) / 0.50, 0.0, 1.0))
            s = float(np.clip(self._getup_rise_t / 60.0, 0.0, 1.0))
            z_tgt = 0.44 + 0.47 * s
            fz = float(np.clip(1400.0 * (z_tgt - rz_pre) - 260.0 * float(self.data.qvel[2]), -40.0, 460.0)) * up_gate
            cerr = np.clip(fm_w - self.data.subtree_com[self.pelvis_id, :2], -0.35, 0.35) * foot_g
            th_f[:2] = 520.0 * cerr - 110.0 * self.data.qvel[:2]
            th_f[2] = max(0.0, 0.50 * fz)
            th_f[3:6] = np.clip(240.0 * err_th - 55.0 * self.data.qvel[3:6], -240.0, 240.0)
            pv_f[:2] = 460.0 * cerr - 110.0 * self.data.qvel[:2]
            pv_f[2] = max(0.0, 0.50 * fz)
            pv_f[3:6] = np.clip(220.0 * err_pv - 52.0 * self.data.qvel[3:6], -220.0, 220.0)
            if self._getup_uncross_t > 0:
                st_id = self.r_foot_id if self._getup_uncross_side == 0 else self.l_foot_id
                cerr_u = np.clip(self.data.xpos[st_id, :2] - self.data.subtree_com[self.pelvis_id, :2], -0.30, 0.30)
                fz_u = float(np.clip(2000.0 * (0.94 - rz_pre) - 260.0 * float(self.data.qvel[2]), 0.0, 620.0))
                th_f[:2] = 480.0 * cerr_u - 110.0 * self.data.qvel[:2]
                th_f[2] = 0.50 * fz_u
                th_f[3:6] = np.clip(260.0 * err_th - 55.0 * self.data.qvel[3:6], -260.0, 260.0)
                pv_f[:2] = 420.0 * cerr_u - 110.0 * self.data.qvel[:2]
                pv_f[2] = 0.50 * fz_u
                pv_f[3:6] = np.clip(240.0 * err_pv - 52.0 * self.data.qvel[3:6], -240.0, 240.0)
            return True, th_f, pv_f

        # State 3: smooth 25-step linear fade -> 0 N / 0 Nm before returning control to policy
        fade = float(np.clip(1.0 - self._getup_fade_t / 25.0, 0.0, 1.0))
        if fade <= 0.01:
            return False, th_f, pv_f
        fz = float(np.clip(1200.0 * (0.932 - rz_pre) - 200.0 * float(self.data.qvel[2]), -40.0, 320.0)) * fade
        cerr = np.clip(fm_w - self.data.subtree_com[self.pelvis_id, :2], -0.20, 0.20) * foot_g
        th_f[:2] = (320.0 * cerr - 85.0 * self.data.qvel[:2]) * fade
        th_f[2] = max(0.0, 0.50 * fz)
        th_f[3:6] = np.clip(140.0 * err_th - 38.0 * self.data.qvel[3:6], -140.0, 140.0) * fade
        pv_f[:2] = (280.0 * cerr - 85.0 * self.data.qvel[:2]) * fade
        pv_f[2] = max(0.0, 0.50 * fz)
        pv_f[3:6] = np.clip(130.0 * err_pv - 36.0 * self.data.qvel[3:6], -130.0, 130.0) * fade
        return True, th_f, pv_f

    def _action_to_muscle_ctrl(
        self,
        action: np.ndarray,
        q_ref: np.ndarray,
        qd_ref: np.ndarray,
        pitch_fwd: float,
        roll_lat: float,
        pitch_ref: float,
        sub_ph: float | None = None,
    ) -> np.ndarray:
        """Convert 39 spinal joint offsets + 12 muscle synergies into 76 non-negative Hill muscle excitations."""
        ph_cur = self.phase if sub_ph is None else sub_ph
        act_arr = np.clip(action, -1.0, 1.0)
        dq = act_arr[:39] * self.jnt_act_scale
        dq[:6] *= 0.45
        dq[[26, 27, 30, 33, 34, 37]] *= 0.75
        dq[[29, 36]] *= 0.80
        m_res = self.muscle_group_mat @ (act_arr[39:51] * 0.25)

        R_pre = quat_to_rotmat(self.data.qpos[3:7])
        yaw_pre = float(np.arctan2(R_pre[1, 0], R_pre[0, 0]))
        cy, sy = np.cos(yaw_pre), np.sin(yaw_pre)
        R_yaw_T = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
        up_loc = R_yaw_T @ R_pre[:, 2]
        v_loc = R_yaw_T @ self.data.qvel[:3]
        w_loc = R_yaw_T @ self.data.qvel[3:6]

        vx = float(v_loc[0])
        vy = float(v_loc[1])
        wx, wy, wz = float(w_loc[0]), float(w_loc[1]), float(w_loc[2])

        px_w = float(self.data.xpos[self.pelvis_id, 0])
        py_w = float(self.data.xpos[self.pelvis_id, 1])
        cur_g_ctrl = self._ground_height_at(px_w, py_w)
        cur_rel_z = float(self.data.xpos[self.pelvis_id, 2]) - cur_g_ctrl
        is_down_pose = (up_loc[2] < 0.56) or (cur_rel_z < 0.42 and self.skill_id != 8) or (cur_rel_z < 0.30)

        # CRITICAL: Zero out-of-distribution PPO residuals during breakfall, get-up, and initial stand ramp
        if is_down_pose or self._getup_active or self._post_getup_ramp > 12:
            dq[:] = 0.0
            m_res[:] = 0.0
        elif self.skill_id == 0:
            dq = dq * 0.25
            m_res = m_res * 0.25

        q = self.data.qpos[self.jnt_qadr]
        qd = self.data.qvel[self.jnt_vadr]

        # Direct Muscle-Aware GPU Specialist Path:
        # Exact matched sarcomere damping + 76 Hill muscles (Neural MLP 0.7ms or QP) + strictly internal stabilizer!
        if (
            self.control_mode == "gpu_specialist"
            and self._specialist_q_target is not None
            and not self._getup_active
        ):
            q_sp = np.clip(self._sp_q_act, self.jnt_min, self.jnt_max)
            s_sc = float(np.clip(self.strength_scale, 0.45, 1.50))
            q_eff = np.clip(q + (q_sp - q) * s_sc, self.jnt_min, self.jnt_max)
            tau_sp = np.clip(self.pd_kp * (q_eff - q), self.pd_tau_min, self.pd_tau_max)
            if self.muscle_solver == "neural" and self.muscle_decoder.ready:
                ctrl_sp = self.muscle_decoder.predict(q, qd, tau_sp)
            else:
                J = self.data.ten_J[:, self.jnt_vadr]
                ctrl_sp = self._solve_muscle_excitations(J, tau_sp, solve_w=self.solve_w)
            impair = self.tolerance.get_muscle_impairment_mask(fractured_scale=0.28 if self.allow_getup else 0.12)
            return np.clip(ctrl_sp * impair, 0.0, 1.0).astype(np.float32)

        q_tgt = np.clip(q_ref + dq, self.jnt_min, self.jnt_max)

        kp_eff = self.kp.copy()
        kd_eff = self.kd.copy()
        solve_w_eff = self.solve_w.copy()
        qd_track = 0.85 * qd_ref

        if self._getup_active:
            qd_track = np.zeros_like(qd_ref)
            q_tgt = self._compute_getup_targets(
                q_tgt, kp_eff, kd_eff, solve_w_eff, R_yaw_T,
                v_loc, w_loc, pitch_fwd, roll_lat,
            )
        elif is_down_pose:
            qd_track = np.zeros_like(qd_ref)
            q_tgt = np.zeros_like(q_tgt)
            q_tgt[0] = 0.26
            q_tgt[3] = 0.12
            q_tgt[6] = 0.40
            fwd_brace = -1.15 if vx > 0.5 else (0.30 if vx < -0.5 else -0.80)
            q_tgt[11] = q_tgt[18] = fwd_brace
            q_tgt[12] = q_tgt[19] = 0.35
            q_tgt[14] = q_tgt[21] = -1.15
            q_tgt[25] = q_tgt[32] = -0.80
            q_tgt[28] = q_tgt[35] = 1.05
            q_tgt[29] = q_tgt[36] = -0.25
            kp_eff *= 0.25
            kd_eff *= 1.00
        elif self.skill_id == 0:
            qd_track = np.zeros_like(qd_ref)
            self._apply_idle_balance_feedback(q_tgt, R_yaw_T, pitch_fwd, roll_lat, vx, vy, wx, wy, scale=1.0)
        elif self._drop_absorb_steps > 0:
            w_fl = float(np.sin(np.pi * np.clip(self._drop_absorb_steps / 22.0, 0.0, 1.0)))
            qd_track = np.zeros_like(qd_ref)
            q_tgt[0] = 0.10 + 0.24 * w_fl
            q_tgt[3] = 0.04 + 0.12 * w_fl
            q_tgt[25] = q_tgt[32] = -0.25 - 1.00 * w_fl
            q_tgt[26] = q_tgt[33] = 0.08
            q_tgt[28] = q_tgt[35] = 0.28 + 1.27 * w_fl
            q_tgt[29] = q_tgt[36] = -0.15 - 0.27 * w_fl
            q_tgt[11] = q_tgt[18] = -0.20 - 0.65 * w_fl
            q_tgt[12] = q_tgt[19] = 0.24
            q_tgt[14] = q_tgt[21] = -0.45 - 0.65 * w_fl
            kp_eff[[0, 1, 2, 3, 4, 5]] = 180.0
            kd_eff[[0, 1, 2, 3, 4, 5]] = 34.0
            kp_eff[[25, 28, 29, 32, 35, 36]] *= 0.62
            kd_eff[[25, 28, 29, 32, 35, 36]] *= 1.55
            m_res *= 0.25
        else:
            m_res[self._gto_quiet_mask] = 0.0
            kp_eff[0:6] = 260.0
            kd_eff[0:6] = 28.0
            lF = float(np.sum(self.data.sensordata[0:3]))
            rF = float(np.sum(self.data.sensordata[4:7]))
            s_l_raw = float(np.clip((lF - 15.0) / 140.0, 0.0, 1.0))
            s_r_raw = float(np.clip((rF - 15.0) / 140.0, 0.0, 1.0))
            px_xy = self.data.xpos[self.pelvis_id, :2]
            l_dx = float((R_yaw_T[:2, :2] @ (self.data.xpos[self.l_foot_id, :2] - px_xy))[0])
            r_dx = float((R_yaw_T[:2, :2] @ (self.data.xpos[self.r_foot_id, :2] - px_xy))[0])
            if self.skill_id in (1, 2, 3, 6, 8) or (self.skill_id in (4, 5, 7, 9) and ph_cur < 0.46):
                p_gait = (ph_cur / (0.56 if self.skill_id == 9 else 0.46)) % 1.0 if self.skill_id in (4, 5, 7, 9) else ph_cur
                ph_l = p_gait % 1.0
                ph_r = (p_gait + 0.5) % 1.0
                gate_l = 0.0 if (0.50 <= ph_l < 0.85 and l_dx < 0.02 and rF > 80.0) else 1.0
                gate_r = 0.0 if (0.50 <= ph_r < 0.85 and r_dx < 0.02 and lF > 80.0) else 1.0
                s_l = s_l_raw * gate_l
                s_r = s_r_raw * gate_r
            else:
                s_l, s_r = s_l_raw, s_r_raw

            going_down_stairs = self._is_descending_stairs(cy, sy)
            going_up_step = (
                self.skill_id in (1, 2, 6)
                and (self._ground_height_at(px_w + 0.42 * cy, py_w + 0.42 * sy) - cur_g_ctrl) > 0.12
            )
            if going_down_stairs:
                pitch_ref = -0.05 - 0.14 * float(np.clip(vx - 0.70, 0.0, 1.0))
                q_tgt[0] = min(q_tgt[0], -0.01)
                q_tgt[3] = min(q_tgt[3], 0.00)

            v_des = min(float(self.target_vx), 3.6)
            v_err = vx - v_des
            v_def = max(0.0, v_des - vx)
            if not going_down_stairs and not (self.skill_id in (4, 5, 7) and ph_cur >= 0.46):
                pitch_ref = pitch_ref + 0.068 * float(np.clip(v_def, 0.0, 2.2))

            p_err = pitch_fwd - pitch_ref
            st_p = np.clip(1.65 * p_err + 0.28 * wy, -0.45, 0.75)
            q_tgt[0] += np.clip(-0.34 * p_err - 0.10 * wy - 0.25 * max(0.0, float(q[0]) - max(0.14, float(q_ref[0]) + 0.06)), -0.26, 0.26)
            q_tgt[3] += np.clip(-0.14 * p_err - 0.04 * wy, -0.14, 0.14)
            q_tgt[1] -= np.clip(0.95 * roll_lat + 0.16 * wx, -0.30, 0.30)
            q_tgt[4] -= np.clip(0.40 * roll_lat + 0.06 * wx, -0.15, 0.15)

            yaw_err = _wrap_pi(yaw_pre - self.target_yaw)
            vy_steer = float(self.target_vy) if abs(self.target_vy) > 0.05 else (
                float(np.clip(-0.28 * float(self.data.qpos[1]), -0.18, 0.18))
                if (self.skill_mode != "user_steered" and abs(self.target_yaw) < 0.25)
                else 0.0
            )
            vy_err = vy - vy_steer
            yaw_corr = float(np.clip(0.45 * yaw_err + 0.12 * wz, -0.15, 0.15))
            q_tgt[2] -= float(np.clip(0.30 * yaw_err, -0.15, 0.15))

            tilt_w = float(1.0 - np.clip((up_loc[2] - 0.62) / 0.30, 0.0, 1.0))
            if tilt_w > 0.05 or abs(vy_err) > 0.28:
                q_tgt[12] += float(np.clip(0.95 * roll_lat + 0.65 * tilt_w + 0.32 * vy_err, 0.0, 1.15))
                q_tgt[19] += float(np.clip(-0.95 * roll_lat + 0.65 * tilt_w - 0.32 * vy_err, 0.0, 1.15))
                arm_react = float(np.clip(1.60 * p_err + 0.24 * wy, -0.85, 1.25)) * (0.20 + 0.80 * tilt_w)
                q_tgt[11] -= arm_react
                q_tgt[18] -= arm_react

            dx_min = -0.20 if tilt_w > 0.15 else (-0.06 if v_def > 0.30 else 0.02)
            dx_des = float(np.clip(
                0.03 + 0.105 * vx + 0.08 * np.clip(v_err, -1.5, 0.8) + 0.30 * max(0.0, p_err),
                dx_min,
                0.42,
            ))
            if going_down_stairs:
                dx_des = float(np.clip(0.16 + 0.16 * max(0.0, vx - 0.55), 0.14, 0.32))
            v_cap = float(np.clip(vx / 1.80, 0.0, 1.0))
            w_c = float(np.clip(vx / 0.85, 0.0, 1.0)) if self.skill_id == 8 else 0.0
            crouch_off = -0.22 * w_c
            hip_fwd_lim = -0.44 + crouch_off - 0.48 * v_cap - 1.15 * max(0.0, pitch_fwd)
            v_f = float(np.clip(0.38 + 0.62 * max(0.0, vx) / max(min(v_des, 2.2) * 0.72, 0.65), 0.38, 1.0))
            base_hip = -0.08 - 0.34 * w_c

            in_jump_gather = self.skill_id in (4, 5, 7) and 0.46 <= ph_cur < 0.55
            in_jump_drive = self.skill_id in (4, 5, 7) and 0.55 <= ph_cur < 0.65
            in_jump_flight = self.skill_id in (4, 5, 7) and 0.65 <= ph_cur < 0.87
            in_drop_air = self.skill_id == 9 and self._airborne_drop_steps >= 4

            if in_drop_air:
                q_tgt[0] = 0.14
                q_tgt[3] = 0.06
                q_tgt[25] = q_tgt[32] = -0.35
                q_tgt[28] = q_tgt[35] = 0.45
                q_tgt[29] = q_tgt[36] = 0.22
                kp_eff[[0, 3]] = 220.0
                kd_eff[[0, 3]] = 34.0
            elif self._step_hop_steps > 0 and self.skill_id == 6:
                qd_track[:] = 0.0
                kp_eff[0:6] = 130.0
                kd_eff[0:6] = 24.0
                if self._step_hop_steps > 16:
                    q_tgt[0] = 0.14
                    q_tgt[11], q_tgt[18] = 0.20, 0.20
                    q_tgt[25], q_tgt[28], q_tgt[29] = -0.50, 0.78, -0.24
                    q_tgt[32], q_tgt[35], q_tgt[36] = -0.50, 0.78, -0.24
                    kp_eff[[25, 28, 29, 32, 35, 36]] = [260.0, 260.0, 280.0, 260.0, 260.0, 280.0]
                    kd_eff[[25, 28, 29, 32, 35, 36]] = [22.0, 22.0, 18.0, 22.0, 22.0, 18.0]
                elif self._step_hop_steps > 10:
                    q_tgt[0] = 0.14
                    q_tgt[11], q_tgt[18] = -1.65, -1.65
                    kp_eff[[11, 18]] = 340.0
                    q_tgt[25], q_tgt[28], q_tgt[29] = -1.35, 1.58, -0.28
                    q_tgt[32], q_tgt[35], q_tgt[36] = 0.26, 0.02, 0.62
                    kp_eff[[25, 28, 29, 32, 35, 36]] = [700.0, 740.0, 420.0, 1350.0, 1350.0, 920.0]
                    kd_eff[[25, 28, 29, 32, 35, 36]] = [14.0, 14.0, 10.0, 4.0, 4.0, 5.0]
                elif self._step_hop_steps > 4:
                    q_tgt[0] = 0.14
                    q_tgt[11], q_tgt[18] = -0.55, -0.55
                    q_tgt[25], q_tgt[28], q_tgt[29] = -0.42, 0.48, -0.14
                    q_tgt[32], q_tgt[35], q_tgt[36] = -1.25, 1.55, -0.28
                    kp_eff[[25, 28, 29, 32, 35, 36]] = [780.0, 820.0, 440.0, 680.0, 720.0, 400.0]
                    kd_eff[[25, 28, 29, 32, 35, 36]] = [16.0, 16.0, 12.0, 14.0, 14.0, 10.0]
                else:
                    q_tgt[0] = 0.06
                    q_tgt[25], q_tgt[28], q_tgt[29] = -0.18, 0.26, -0.10
                    q_tgt[32], q_tgt[35], q_tgt[36] = -0.18, 0.26, -0.10
                    kp_eff[[25, 28, 29, 32, 35, 36]] = [580.0, 620.0, 380.0, 580.0, 620.0, 380.0]
                    kd_eff[[25, 28, 29, 32, 35, 36]] = [22.0, 22.0, 16.0, 22.0, 22.0, 16.0]
            else:
                if in_jump_gather:
                    qd_track[:] = 0.0
                    q_tgt[0] = 0.14
                    q_tgt[11] = q_tgt[18] = 0.45
                    kp_eff[[11, 18]] = 220.0
                    kp_eff[0:6] = 140.0
                    kd_eff[0:6] = 26.0
                elif in_jump_drive:
                    qd_track[:] = 0.0
                    q_tgt[0] = 0.00
                    q_tgt[11] = q_tgt[18] = -2.15
                    kp_eff[[11, 18]] = 450.0
                    kp_eff[0:6] = 140.0
                    kd_eff[0:6] = 26.0
                elif in_jump_flight:
                    qd_track[:] = 0.0
                    kp_eff[0:6] = 110.0
                    kd_eff[0:6] = 24.0
                leg_specs = (
                    (1.0, 25, 26, 27, 28, 29, 30, s_l, l_dx),
                    (-1.0, 32, 33, 34, 35, 36, 37, s_r, r_dx),
                )
                for sgn, hip_i, abd_i, rot_i, kn_i, ank_i, inv_i, s_side, f_dx in leg_specs:
                    if in_jump_gather:
                        q_tgt[hip_i] = -0.66 + 0.25 * st_p * s_side
                        q_tgt[kn_i] = 1.12
                        q_tgt[ank_i] = -0.36
                        q_tgt[abd_i] += np.clip(1.8 * sgn * roll_lat + 0.22 * sgn * wx, -0.35, 0.35) * s_side
                        kp_eff[hip_i] = 380.0
                        kp_eff[kn_i] = 360.0
                        kp_eff[ank_i] = 340.0
                        kd_eff[hip_i] = 22.0
                        kd_eff[kn_i] = 22.0
                        kd_eff[ank_i] = 18.0
                    elif in_jump_drive:
                        q_tgt[hip_i] = 0.32 + 0.20 * st_p * s_side
                        q_tgt[kn_i] = 0.00
                        q_tgt[ank_i] = 0.80
                        q_tgt[31 if sgn > 0 else 38] = -0.40
                        q_tgt[abd_i] += np.clip(2.0 * sgn * roll_lat + 0.24 * sgn * wx, -0.40, 0.40) * s_side
                        q_tgt[inv_i] += s_side * np.clip(0.55 * sgn * roll_lat + 0.09 * sgn * wx, -0.20, 0.20)
                        q_tgt[rot_i] += s_side * sgn * yaw_corr
                        kp_eff[hip_i] = 2000.0
                        kp_eff[kn_i] = 2000.0
                        kp_eff[ank_i] = 1350.0
                        kd_eff[hip_i] = 2.0
                        kd_eff[kn_i] = 2.0
                        kd_eff[ank_i] = 3.0
                        solve_w_eff[hip_i] = 3.8
                        solve_w_eff[kn_i] = 4.4
                        solve_w_eff[ank_i] = 3.1
                    elif in_jump_flight:
                        q_tgt[hip_i] = q_ref[hip_i] + 0.15 * dq[hip_i]
                        q_tgt[kn_i] = q_ref[kn_i] + 0.15 * dq[kn_i]
                        q_tgt[ank_i] = q_ref[ank_i] + 0.15 * dq[ank_i]
                        if float(self.data.qvel[2]) < -0.55 and self._jump_air_steps >= 4:
                            q_tgt[hip_i] = 0.45 * q_tgt[hip_i] + 0.55 * (-0.32)
                            q_tgt[kn_i] = 0.45 * q_tgt[kn_i] + 0.55 * 0.42
                        q_tgt[abd_i] += np.clip(-1.2 * sgn * roll_lat - 0.18 * sgn * wx, -0.30, 0.35)
                        kp_eff[hip_i] = 620.0
                        kp_eff[kn_i] = 680.0
                        kd_eff[hip_i] = 16.0
                        kd_eff[kn_i] = 16.0
                        solve_w_eff[hip_i] = 3.0
                        solve_w_eff[kn_i] = 3.2
                    else:
                        sw_side = 1.0 - s_side
                        hip_base = q_tgt[hip_i]
                        if hip_base < base_hip:
                            hip_sw_ref = base_hip + (hip_base - base_hip) * v_f
                        else:
                            hip_sw_ref = hip_base
                        reach = 0.85 * max(0.0, p_err) + 1.55 * (dx_des - f_dx) + 0.08 * wy
                        q_sw_hip = (
                            0.35 * hip_sw_ref + 0.65 * (q[hip_i] - np.clip(reach, -0.45, 0.95))
                            if self.skill_id != 8
                            else (hip_sw_ref - np.clip(reach, -0.38, 0.95))
                        )
                        if p_err > 0.20:
                            q_sw_hip = min(q_sw_hip, -0.44 - 1.10 * p_err)
                        q_sw_hip = max(q_sw_hip, hip_fwd_lim)

                        q_sw_kn = q_tgt[kn_i]
                        if going_up_step and sw_side > 0.45 and f_dx < 0.16:
                            q_sw_kn = max(q_sw_kn, 1.12)
                        elif going_down_stairs and sw_side > 0.45:
                            if f_dx < 0.02:
                                q_sw_kn = max(q_sw_kn, 0.78)
                            elif f_dx < dx_des - 0.03:
                                q_sw_kn = min(q_sw_kn, 0.26)
                        elif sw_side > 0.45 and f_dx < -0.16:
                            q_sw_kn = max(q_sw_kn, 0.72)
                        elif w_c > 0.55 and sw_side > 0.45 and f_dx < dx_des - 0.04:
                            q_sw_kn = max(q_sw_kn, 0.92)
                        elif w_c <= 0.55 and (q_ref[kn_i] < 0.52 or (pitch_fwd > 0.20 and q[hip_i] < -0.20)) and f_dx < dx_des - 0.03:
                            q_sw_kn = min(q_sw_kn, 0.22 if going_up_step else 0.19)

                        q_sw_abd = max(q_tgt[abd_i] + np.clip(-1.55 * sgn * roll_lat - 0.22 * sgn * wx + 0.50 * sgn * vy_err, -0.32, 0.45), -0.09)
                        q_st_hip = q_tgt[hip_i] + st_p + (0.12 * float(np.clip(v_def, 0.0, 2.0)) if f_dx < -0.02 else 0.0)
                        if w_c > 0.55:
                            q_st_kn = max(q_tgt[kn_i], 0.22 + 0.63 * w_c)
                        elif going_down_stairs:
                            q_st_kn = max(q_tgt[kn_i], 0.36)
                        elif going_up_step:
                            q_st_kn = max(q_tgt[kn_i], 0.24)
                        else:
                            q_st_kn = q_tgt[kn_i]

                        q_st_ank = q_tgt[ank_i]
                        if going_down_stairs:
                            q_st_ank = min(q_st_ank, -0.05)
                        elif f_dx > -0.02:
                            q_st_ank = min(q_st_ank, -0.14 - 0.05 * float(np.clip(v_def, 0.0, 1.5)))
                        else:
                            q_st_ank = max(q_st_ank, 0.16 + 0.28 * min(1.0, (-f_dx) / 0.15) + 0.15 * float(np.clip(v_def, 0.0, 2.0)))
                        q_tgt[ank_i] = sw_side * q_tgt[ank_i] + s_side * q_st_ank

                        q_st_abd = q_tgt[abd_i] + np.clip(2.15 * sgn * roll_lat + 0.26 * sgn * wx, -0.42, 0.42)

                        q_tgt[hip_i] = sw_side * q_sw_hip + s_side * q_st_hip
                        q_tgt[kn_i] = sw_side * q_sw_kn + s_side * q_st_kn
                        q_tgt[abd_i] = sw_side * q_sw_abd + s_side * q_st_abd
                        q_tgt[inv_i] += s_side * np.clip(0.55 * sgn * roll_lat + 0.09 * sgn * wx, -0.20, 0.20)
                        q_tgt[rot_i] += s_side * sgn * yaw_corr
                        if w_c > 0.55:
                            kp_eff[hip_i] = 440.0 + 90.0 * s_side
                            kp_eff[kn_i] = 450.0 + 320.0 * s_side
                            solve_w_eff[kn_i] = 2.6 + 1.2 * s_side
                        else:
                            kp_eff[hip_i] = 360.0 + 90.0 * s_side
                            kp_eff[kn_i] = 380.0 + 300.0 * s_side
                            solve_w_eff[kn_i] = 2.2 + 1.1 * s_side

            if self.skill_id == 5 and 0.55 <= ph_cur < 0.85:
                h_l = float(self.data.sensordata[3])
                h_r = float(self.data.sensordata[7])
                if h_l > 8.0 or h_r > 8.0:
                    kp_eff[[11, 14, 18, 21]] = 180.0
                    solve_w_eff[[11, 14, 18, 21]] = 1.8

        q_tgt = np.clip(q_tgt, self.jnt_min, self.jnt_max)
        tau_des = kp_eff * (q_tgt - q) + kd_eff * (qd_track - qd)
        tau_des[:6] += self.data.qfrc_bias[self.jnt_vadr[:6]] * (0.35 if is_down_pose else 1.00)
        tau_des[6:25] += self.data.qfrc_bias[self.jnt_vadr[6:25]] * (0.25 if is_down_pose else 0.85)
        if not self._getup_active and self.skill_id != 0:
            in_j_all = (self.skill_id in (4, 5, 7) and 0.46 <= ph_cur < 0.90) or self._step_hop_steps > 0
            sp_cap = 52.0 if in_j_all else (80.0 if self.skill_id == 8 else 115.0)
            tau_des[0:6] = np.clip(tau_des[0:6], -sp_cap, sp_cap)
            if self._step_hop_steps > 0:
                tau_des[[25, 32]] = np.clip(tau_des[[25, 32]], -225.0, 225.0)
                tau_des[[28, 35]] = np.clip(tau_des[[28, 35]], -215.0, 215.0)
            elif self.skill_id in (4, 5, 7) and 0.54 <= ph_cur < 0.66:
                tau_des[[25, 32]] = np.clip(tau_des[[25, 32]], -285.0, 285.0)
                tau_des[[28, 35]] = np.clip(tau_des[[28, 35]], -265.0, 265.0)
            elif self.skill_id in (4, 5, 7) and 0.66 <= ph_cur < 0.90:
                tau_des[[25, 32]] = np.clip(tau_des[[25, 32]], -145.0, 145.0)
                tau_des[[28, 35]] = np.clip(tau_des[[28, 35]], -145.0, 145.0)
            else:
                tau_des[[28, 35]] = np.clip(tau_des[[28, 35]], -235.0, 235.0)
            tau_des[[29, 36]] = np.clip(tau_des[[29, 36]], -95.0, 230.0)
            tau_des[[31, 38]] = np.clip(tau_des[[31, 38]], -12.0, 12.0)
            if self.skill_id == 5:
                tau_des[[14, 15, 16, 21, 22, 23]] = np.clip(tau_des[[14, 15, 16, 21, 22, 23]], -28.0, 28.0)
        if self.muscle_solver == "neural" and self.muscle_decoder.ready and not self._getup_active:
            synergy_drive = self.muscle_decoder.predict(q, qd, tau_des)
        else:
            J = self.data.ten_J[:, self.jnt_vadr]
            synergy_drive = self._solve_muscle_excitations(J, tau_des, solve_w=solve_w_eff)

        s_sc = float(np.clip(self.strength_scale, 0.45, 1.50))
        ctrl = np.clip((synergy_drive + m_res) * s_sc, 0.0, 1.0)
        impair = self.tolerance.get_muscle_impairment_mask(fractured_scale=0.28 if self.allow_getup else 0.12)
        return (ctrl * impair).astype(np.float32)

    def step(self, action: np.ndarray):
        dt_ctrl = self.model.opt.timestep * self.substeps
        R_pre = quat_to_rotmat(self.data.qpos[3:7])
        yaw_pre = float(np.arctan2(R_pre[1, 0], R_pre[0, 0]))
        cy, sy = np.cos(yaw_pre), np.sin(yaw_pre)
        R_yaw_pre_T = np.array([[cy, sy, 0.0], [-sy, cy, 0.0], [0.0, 0.0, 1.0]])
        up_loc0 = R_yaw_pre_T @ R_pre[:, 2]
        v_loc0 = R_yaw_pre_T @ self.data.qvel[:3]
        vx_pre = float(v_loc0[0])
        vy_pre = float(v_loc0[1])
        up_loc_z = float(up_loc0[2])

        cur_g_pre = self._ground_height_at(float(self.data.xpos[self.pelvis_id, 0]), float(self.data.xpos[self.pelvis_id, 1]))
        rz_pre = float(self.data.xpos[self.pelvis_id, 2]) - cur_g_pre
        self._update_getup_state_machine(up_loc0, v_loc0, R_pre, rz_pre, yaw_pre)

        # Gently realign heading back toward 0 deg after post-fall recovery while walking
        if self._yaw_realign_active and not self._getup_active and self.skill_mode != "user_steered":
            dyaw = _wrap_pi(0.0 - self.target_yaw)
            step_turn = float(np.clip(dyaw, -0.025, 0.025))
            self.target_yaw = _wrap_pi(self.target_yaw + step_turn)
            if abs(_wrap_pi(0.0 - self.target_yaw)) < 0.03:
                self.target_yaw = 0.0
                self._yaw_realign_active = False

        cadence = self.skill_cadence[self.skill_id]
        if self.skill_id in (2, 3, 8):
            v_ramp = float(np.clip(vx_pre / 1.25, 0.0, 1.0)) if vx_pre > 0.0 else 0.0
            cadence = 1.08 + (cadence - 1.08) * v_ramp
        elif self.skill_id in (4, 5, 7, 9) and self.phase < (0.56 if self.skill_id == 9 else 0.46):
            v_ramp = float(np.clip(vx_pre / 1.35, 0.0, 1.0)) if vx_pre > 0.0 else 0.0
            base_c = 0.60 if self.skill_id == 9 else 0.50
            top_c = 0.65 if self.skill_id != 9 else cadence
            cadence = base_c + (top_c - base_c) * v_ramp
        if self.skill_id in (1, 2, 3, 6, 8):
            stumble_boost = 1.0 + 0.32 * max(0.0, 0.90 - up_loc_z) / 0.25 + 0.22 * min(1.0, abs(vy_pre) / 0.8)
            cadence *= min(1.42, stumble_boost)

        descending_step = self._is_descending_stairs(cy, sy)
        stand_ramp = 1.0
        if getattr(self, "stand_start", False) and self.step_count < 16 and self.skill_id != 0:
            stand_ramp = min(stand_ramp, float(np.clip((self.step_count + 3) / 18.0, 0.20, 1.0)))
        if self._post_getup_ramp > 0 and self.skill_id != 0 and not self._getup_active:
            stand_ramp = min(stand_ramp, float(np.clip((26 - self._post_getup_ramp) / 25.0, 0.05, 1.0)))
            self._post_getup_ramp -= 1

        def _sample_ref_at(ph_val: float) -> tuple[np.ndarray, float, float]:
            qr, dzr, pr = get_target_pose(self.skill_id, ph_val, self.target_vx)
            if descending_step:
                qi_s, _, _ = get_target_pose(0, 0.0, 0.0)
                qr = 0.45 * qi_s + 0.55 * qr
                pr = -0.05
            if self.skill_id in (2, 3, 6, 8) and vx_pre < 0.85:
                w_g = float(np.clip(vx_pre / 0.85, 0.0, 1.0)) if vx_pre > 0.0 else 0.0
                qw, dzw, pw = get_target_pose(1, ph_val, self.target_vx)
                qr = (1.0 - w_g) * qw + w_g * qr
                dzr = (1.0 - w_g) * dzw + w_g * dzr
                pr = (1.0 - w_g) * pw + w_g * pr
            elif self.skill_id in (4, 5, 7, 9) and ph_val < 0.46 and vx_pre < 1.15:
                w_g = float(np.clip(vx_pre / 1.15, 0.0, 1.0)) if vx_pre > 0.0 else 0.0
                p_run = (ph_val / 0.46) % 1.0
                qw, dzw, pw = get_target_pose(1, p_run, self.target_vx)
                qr = (1.0 - w_g) * qw + w_g * qr
                dzr = (1.0 - w_g) * dzw + w_g * dzr
                pr = (1.0 - w_g) * pw + w_g * pr
            return qr, dzr, pr

        applied_internal_perturb = False
        if self.perturb_prob > 0.0 and self.skill_id in (1, 2, 3, 6, 8) and not self._getup_active:
            if self._perturb_steps > 0:
                self.data.xfrc_applied[self._perturb_body_id, :3] += self._perturb_force
                self._perturb_steps -= 1
                applied_internal_perturb = True
            else:
                self._perturb_cooldown -= 1
                if self._perturb_cooldown <= 0:
                    self._perturb_cooldown = int(self.np_random.integers(38, 82))
                    if self.np_random.random() < self.perturb_prob and float(self.data.qpos[2]) > 0.65:
                        self._perturb_body_id = self.thorax_id if self.np_random.random() < 0.65 else self.pelvis_id
                        ang = float(self.np_random.uniform(0.0, 2.0 * np.pi))
                        mag = float(self.np_random.uniform(160.0, 380.0))
                        self._perturb_force[:] = [mag * np.cos(ang), mag * np.sin(ang), float(self.np_random.uniform(20.0, 70.0))]
                        self._perturb_steps = 3
                        self.data.xfrc_applied[self._perturb_body_id, :3] += self._perturb_force
                        applied_internal_perturb = True

        applied_getup_assist, getup_thorax_f, getup_pelvis_f = self._compute_getup_assist(
            up_loc_z, rz_pre, R_pre
        )
        if applied_getup_assist:
            self.data.xfrc_applied[self.thorax_id, :] += getup_thorax_f
            self.data.xfrc_applied[self.pelvis_id, :] += getup_pelvis_f

        use_sp_bridge = (
            self.control_mode == "gpu_specialist"
            and self._specialist_q_target is not None
            and not self._getup_active
        )
        self._sync_specialist_physics(use_sp_bridge)
        if use_sp_bridge:
            q_cur0 = self.data.qpos[self.jnt_qadr]
            qt0 = np.clip(self._specialist_q_target, self.jnt_min, self.jnt_max).copy()
            if self.skill_id == 0:
                q_idle_ref, _, _ = get_target_pose(0, 0.0, 0.0)
                qt0 = 0.25 * qt0 + 0.75 * q_idle_ref
                w_loc0 = R_yaw_pre_T @ self.data.qvel[3:6]
                p_fwd0 = float(np.arctan2(up_loc0[0], up_loc0[2]))
                r_lat0 = float(np.arctan2(-up_loc0[1], up_loc0[2]))
                self._apply_idle_balance_feedback(
                    qt0, R_yaw_pre_T, p_fwd0, r_lat0,
                    vx_pre, vy_pre, float(w_loc0[0]), float(w_loc0[1]), scale=1.0,
                )
                qt0 = np.clip(qt0, self.jnt_min, self.jnt_max)
            if self._sp_fluid_lerp:
                self._sp_q_prev = self._sp_q_act.copy()
                self._sp_q_act = qt0.copy()
            else:
                inc = np.abs(qt0 - q_cur0) > np.abs(self._sp_q_act - q_cur0)
                self._sp_q_act = np.clip(
                    self._sp_q_act + np.where(inc, 0.88, 0.56) * (qt0 - self._sp_q_act),
                    self.jnt_min,
                    self.jnt_max,
                )
            sp_impair_j = self._joint_fracture_impairment()
            sp_s_sc = float(np.clip(self.strength_scale, 0.45, 1.50))

        # 100 Hz inner spinal stretch-reflex loop (2 x 5 substeps per 50 Hz RL step)
        n_inner = 2 if self.substeps >= 2 else 1
        sub_per = self.substeps // n_inner
        sub_rem = self.substeps - sub_per * n_inner
        dt_inner = dt_ctrl / n_inner
        prev_ctrl_step = self.prev_ctrl.copy()
        ctrl = prev_ctrl_step
        q_ref = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        qd_ref = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        dz_ref = 0.0
        sub_global_idx = 0

        for sub_k in range(n_inner):
            sub_ph = (self.phase + cadence * (sub_k * dt_inner)) % 1.0
            q_r_sub, dz_r_sub, pitch_ref_sub = _sample_ref_at(sub_ph)
            q_n_sub, _, _ = _sample_ref_at((sub_ph + cadence * dt_inner) % 1.0)
            qd_r_sub = (q_n_sub - q_r_sub) / max(dt_inner, 1e-4)
            if stand_ramp < 1.0:
                q_ready, _, _ = get_target_pose(0, 0.0, 0.0)
                q_r_sub = (1.0 - stand_ramp) * q_ready + stand_ramp * q_r_sub
                qd_r_sub = qd_r_sub * stand_ramp
            if sub_k == 0:
                q_ref, qd_ref, dz_ref = q_r_sub, qd_r_sub, dz_r_sub

            R_sub = quat_to_rotmat(self.data.qpos[3:7])
            yaw_sub = float(np.arctan2(R_sub[1, 0], R_sub[0, 0]))
            cy_s, sy_s = np.cos(yaw_sub), np.sin(yaw_sub)
            up_sx = cy_s * R_sub[0, 2] + sy_s * R_sub[1, 2]
            up_sy = -sy_s * R_sub[0, 2] + cy_s * R_sub[1, 2]
            up_sz = float(R_sub[2, 2])
            pitch_fwd = float(np.arctan2(up_sx, up_sz))
            roll_lat = float(np.arctan2(-up_sy, up_sz))

            ctrl = self._action_to_muscle_ctrl(
                action, q_r_sub, qd_r_sub, pitch_fwd, roll_lat, pitch_ref_sub, sub_ph=sub_ph
            )
            if self.user_ctrl_override is not None:
                for idx, val in self.user_ctrl_override.items():
                    ctrl[idx] = val
            self.prev_ctrl = ctrl.copy()
            n_mj = sub_per + (sub_rem if sub_k == n_inner - 1 else 0)
            for _ in range(n_mj):
                sub_global_idx += 1
                self.data.ctrl[:] = ctrl
                if use_sp_bridge:
                    # 76 Hill muscles produce ~70-80% of torque; bounded internal deep-stabilizer bridges residual
                    # with strictly ZERO external root forces (qfrc_applied[0:6] == 0.0) and full fatigue/fracture scaling!
                    mujoco.mj_fwdActuation(self.model, self.data)
                    tau_mus = self.data.qfrc_actuator[self.jnt_vadr]
                    q_s = self.data.qpos[self.jnt_qadr]
                    if self._sp_fluid_lerp:
                        w_sub = float(sub_global_idx) / float(max(self.substeps, 1))
                        q_tgt_sub = self._sp_q_prev + w_sub * (self._sp_q_act - self._sp_q_prev)
                    else:
                        q_tgt_sub = self._sp_q_act
                    q_eff_s = np.clip(q_s + (q_tgt_sub - q_s) * sp_s_sc, self.jnt_min, self.jnt_max)
                    tau_des_s = np.clip(
                        self.pd_kp * (q_eff_s - q_s),
                        self.pd_tau_min,
                        self.pd_tau_max,
                    ) * sp_impair_j
                    self.data.qfrc_applied[:] = 0.0
                    self.data.qfrc_applied[self.jnt_vadr] = tau_des_s - tau_mus
                mujoco.mj_step(self.model, self.data)

        if applied_internal_perturb:
            self.data.xfrc_applied[self._perturb_body_id, :3] -= self._perturb_force
        if applied_getup_assist:
            self.data.xfrc_applied[self.thorax_id, :] -= getup_thorax_f
            self.data.xfrc_applied[self.pelvis_id, :] -= getup_pelvis_f

        # Measure cortical bone stress BEFORE clearing qfrc_applied so mj_rnePostConstraint matches exact qacc!
        # Skip stress accumulation during synthetic get-up assist so the assist wrench never falsely fractures lumbar/thorax.
        # Discount pure internal sarcomere damping torque from bending yield in gpu_specialist mode (muscle_ppo = 1.0).
        if not applied_getup_assist:
            self.tolerance.step(self.model, self.data, dt=dt_ctrl, bend_scale=0.58 if use_sp_bridge else 1.0)
        if use_sp_bridge:
            self.data.qfrc_applied[:] = 0.0
        self.step_count += 1
        if self._drop_absorb_steps > 0:
            self._drop_absorb_steps -= 1
        if self._step_hop_steps > 0:
            self._step_hop_steps -= 1
        if self._jump_cooldown > 0:
            self._jump_cooldown -= 1

        next_ph = (self.phase + cadence * dt_ctrl) % 1.0
        lF_post = float(np.sum(self.data.sensordata[0:3]))
        rF_post = float(np.sum(self.data.sensordata[4:7]))
        total_F = lF_post + rF_post
        vz_post = float(self.data.qvel[2])

        # Physics airborne/impact drop-absorption tracker
        if self.skill_id == 9 or self._airborne_drop_steps > 0:
            if total_F < 25.0 and vz_post < -1.1:
                self._airborne_drop_steps += 1
            elif self._airborne_drop_steps >= 5 and total_F > 90.0:
                self._drop_absorb_steps = 22
                self._airborne_drop_steps = 0
            elif total_F > 90.0:
                self._airborne_drop_steps = 0

        # Box-climb step-up riser trigger
        if self.skill_id == 6 and not self._getup_active and self._step_hop_steps <= 0 and self._jump_cooldown == 0 and total_F > 100.0:
            px_p, py_p = float(self.data.xpos[self.pelvis_id, 0]), float(self.data.xpos[self.pelvis_id, 1])
            vx_bc = cy * float(self.data.qvel[0]) + sy * float(self.data.qvel[1])
            step_h = self._ground_height_at(px_p + 0.42 * cy, py_p + 0.42 * sy) - self._ground_height_at(px_p, py_p)
            if 0.20 <= step_h <= 0.55 and vx_bc >= 0.45:
                self._step_hop_steps = 20
                self._jump_cooldown = 32

        if self.skill_id in (1, 2, 3, 6, 8) and not self._getup_active:
            R_post = quat_to_rotmat(self.data.qpos[3:7])
            yp = float(np.arctan2(R_post[1, 0], R_post[0, 0]))
            cyp, syp = np.cos(yp), np.sin(yp)
            pxp = self.data.xpos[self.pelvis_id, :2]
            l_dx_p = float(cyp * (self.data.xpos[self.l_foot_id, 0] - pxp[0]) + syp * (self.data.xpos[self.l_foot_id, 1] - pxp[1]))
            r_dx_p = float(cyp * (self.data.xpos[self.r_foot_id, 0] - pxp[0]) + syp * (self.data.xpos[self.r_foot_id, 1] - pxp[1]))
            ph_l = self.phase % 1.0
            ph_r = (self.phase + 0.5) % 1.0
            if 0.52 <= ph_l < 0.90 and lF_post < 15.0:
                self._sw_air_l = True
            elif ph_l < 0.50:
                self._sw_air_l = False
            if 0.52 <= ph_r < 0.90 and rF_post < 15.0:
                self._sw_air_r = True
            elif ph_r < 0.50:
                self._sw_air_r = False

            if self.step_count > 18 and self._sw_air_l and 0.86 <= ph_l < 0.97 and lF_post > 100.0 and l_dx_p > 0.07 and rF_post < 480.0:
                next_ph = 0.005
                self._sw_air_l = False
                self._reach_hold_steps = 0
            elif self.step_count > 18 and self._sw_air_r and 0.86 <= ph_r < 0.97 and rF_post > 100.0 and r_dx_p > 0.07 and lF_post < 480.0:
                next_ph = 0.505
                self._sw_air_r = False
                self._reach_hold_steps = 0
            elif self.step_count > 18 and descending_step and (
                (ph_l > 0.94 and lF_post < 18.0 and rF_post > 130.0 and l_dx_p > 0.04)
                or (ph_r > 0.94 and rF_post < 18.0 and lF_post > 130.0 and r_dx_p > 0.04)
            ) and self._reach_hold_steps < 8:
                next_ph = (self.phase + 0.28 * cadence * dt_ctrl) % 1.0
                self._reach_hold_steps += 1
            else:
                self._reach_hold_steps = 0
        elif self.skill_id in (4, 5, 7) and not self._getup_active:
            if self.phase < 0.46:
                d_obs = self._next_obstacle_dist(float(self.data.qpos[0]))
                vx_loc_post = cy * float(self.data.qvel[0]) + sy * float(self.data.qvel[1])
                base_off = 0.14 if self.skill_id == 7 else 0.30
                trig_d = float(np.clip(base_off + 0.28 * max(0.0, vx_loc_post), 0.42, 1.15))
                need_run = (
                    vx_loc_post < 0.65
                    or self._jump_cooldown > 0
                    or (d_obs is not None and d_obs > trig_d)
                )
                if need_run and next_ph >= 0.45:
                    next_ph = next_ph - 0.44
                elif self._jump_cooldown == 0 and total_F > 150.0 and vx_loc_post >= 0.65 and d_obs is not None and 0.18 <= d_obs <= trig_d:
                    next_ph = 0.46
                    self._jump_push_steps = 0
            elif self.phase < 0.55:
                self._jump_push_steps = getattr(self, "_jump_push_steps", 0)
                if next_ph >= 0.55:
                    kn_avg = 0.5 * (float(self.data.qpos[self.jnt_qadr[28]]) + float(self.data.qpos[self.jnt_qadr[35]]))
                    if (total_F < 650.0 or vz_post < -0.40 or kn_avg < 0.70) and self._jump_push_steps < 9:
                        next_ph = 0.545
                        self._jump_push_steps += 1
                    else:
                        self._jump_push_steps = 0
            elif self.phase < 0.65:
                self._jump_push_steps = getattr(self, "_jump_push_steps", 0) + 1
                if (self._jump_push_steps < 5 or (total_F >= 45.0 and vz_post < 2.75)) and self._jump_push_steps < 13:
                    next_ph = min(next_ph, 0.642)
                else:
                    next_ph = 0.655
                    self._jump_push_steps = 0
                    self._jump_air_steps = 0
            elif self.phase < 0.87:
                if total_F < 60.0:
                    self._jump_air_steps += 1
                if self._jump_air_steps >= 4 and total_F > 120.0:
                    self._drop_absorb_steps = 12
                    self._jump_air_steps = 0
                    self._jump_cooldown = 18
                    next_ph = 0.88
            else:
                if next_ph < 0.46:
                    self._jump_cooldown = max(self._jump_cooldown, 12)
        elif self.skill_id == 9 and self.phase < 0.56 and next_ph >= 0.54:
            vx_loc_post = cy * float(self.data.qvel[0]) + sy * float(self.data.qvel[1])
            d_obs_drop = self._next_obstacle_dist(float(self.data.qpos[0]))
            if vx_loc_post < 0.50 and self._airborne_drop_steps == 0 and (d_obs_drop is None or d_obs_drop > 0.35):
                next_ph = next_ph - 0.48
        self.phase = next_ph

        ppos = self.data.qpos[:3]
        R = quat_to_rotmat(self.data.qpos[3:7])
        yaw = float(np.arctan2(R[1, 0], R[0, 0]))
        cur_g = self._ground_height_at(float(ppos[0]), float(ppos[1]))
        rel_z = float(ppos[2] - cur_g)

        q_err = (self.data.qpos[self.jnt_qadr] - q_ref) * self.jnt_weights
        qd_err = (self.data.qvel[self.jnt_vadr] - qd_ref) * self.jnt_weights
        r_pose = float(np.exp(-0.90 * np.mean(q_err ** 2)))
        r_qd = float(np.exp(-0.05 * np.mean(qd_err ** 2)))

        vx = float(self.data.qvel[0])
        vy = float(self.data.qvel[1])
        v_tgt_eff = 0.78 if (self.course_id == "stairs_descent" and cur_g > 0.12) else self.target_vx
        r_vel = float(np.exp(-0.34 * ((vx - v_tgt_eff) ** 2 + 0.8 * (vy - self.target_vy) ** 2)))
        if v_tgt_eff > 1.4:
            r_vel = 0.55 * r_vel + 0.45 * float(np.clip(vx / v_tgt_eff, 0.0, 1.05))

        up_z = float(R[2, 2])
        target_z = 0.945 + dz_ref
        h_k = 14.0 if self.skill_id == 8 else 5.0
        r_height = float(np.exp(-h_k * (rel_z - target_z) ** 2))
        r_crouch_pen = -2.4 * max(0.0, rel_z - 0.78) if self.skill_id == 8 else 0.0
        r_upright = float(np.exp(-4.0 * max(0.0, 1.0 - up_z)))

        dx = float(ppos[0] - self.prev_x)
        self.prev_x = float(ppos[0])
        upright_gate = 1.0 if up_z > 0.72 else 0.0
        r_prog = np.clip(dx * 16.0, -0.5, 3.2) * upright_gate
        r_lane = -0.18 * min(abs(float(ppos[1])), 2.0) - 0.35 * abs(yaw) if self.skill_id != 0 else -0.15 * abs(yaw)
        obs_bonus = 0.0
        for ob in self.obstacles:
            if ob.id not in self.cleared_obstacles and ppos[0] > (ob.pos[0] + ob.size[0] + 0.15):
                self.cleared_obstacles.add(ob.id)
                obs_bonus += 25.0
        if self.skill_id in (4, 5, 7) and 0.65 <= self.phase < 0.87 and rel_z > 1.02:
            obs_bonus += 0.25

        peak_s = float(np.max(self.tolerance.stress_ratio))
        r_bone = -0.40 * float(np.sum(np.maximum(self.tolerance.smoothed_stress - 0.64, 0.0) ** 2))
        fractured = bool(self.tolerance.config.fracture_enabled and np.any(self.tolerance.fractured))

        r_effort = (
            -0.04 * float(np.mean(ctrl ** 2))
            - 0.08 * float(np.mean((ctrl - prev_ctrl_step) ** 2))
            - 0.04 * float(self.data.qvel[3] ** 2 + self.data.qvel[4] ** 2)
        )

        stab_r = float(np.clip((up_z - 0.58) / 0.30, 0.0, 1.0))
        if self.skill_id == 0:
            move_gate = 1.0
            vel_weight = 1.8
        else:
            move_gate = 0.10 + 0.90 * float(np.clip(vx / max(v_tgt_eff, 0.5), 0.0, 1.0))
            vel_weight = 6.2 if v_tgt_eff >= 2.2 else 4.8

        reward = (
            move_gate * ((0.30 * stab_r) * r_pose + 0.35 * r_qd + 0.85 * r_height + 1.15 * r_upright + 0.90)
            + vel_weight * r_vel * upright_gate
            + r_prog
            + r_crouch_pen
            + obs_bonus
            + r_lane
            + r_bone
            + r_effort
        )

        # Auto-skill switching during autonomous gauntlet mode (finish active jump/absorb/hop first)
        if (
            self.skill_mode == "auto_parkour"
            and not self._getup_active
            and self._drop_absorb_steps == 0
            and self._step_hop_steps == 0
        ):
            if self.skill_id in (4, 5, 7) and 0.46 <= self.phase < 0.88:
                pass
            else:
                lidar = self._last_lidar if hasattr(self, "_last_lidar") else sample_obstacle_lidar(ppos[:2], yaw, self.obstacles)
                vx_loc_cur = float(np.cos(yaw) * self.data.qvel[0] + np.sin(yaw) * self.data.qvel[1])
                next_sid, next_vx = self._infer_auto_skill(lidar, cur_g, vx_loc_cur)
                if self.skill_id in (1, 2, 3) and next_sid in (4, 5, 7) and vx_loc_cur > 0.65:
                    self.phase = 0.46
                elif next_sid in (4, 5, 7, 9) and self.skill_id != next_sid and next_sid != 9:
                    self.phase = 0.0
                self.skill_id, self.target_vx = next_sid, next_vx
        elif (
            self.skill_mode in ("mixed", "locomotion")
            and self.step_count >= getattr(self, "_next_switch_step", 9999)
            and not self._getup_active
            and not (self.skill_id in (4, 5, 7) and 0.46 <= self.phase < 0.88)
        ):
            self._next_switch_step = self.step_count + int(self.np_random.integers(80, 150))
            if self.skill_id in (0, 1, 2, 3, 8) and self._next_obstacle_dist(float(ppos[0])) is None:
                next_sid = int(self.np_random.choice([0, 1, 2, 3, 8], p=[0.08, 0.24, 0.30, 0.24, 0.14]))
                self.skill_id = next_sid
                self.target_vx = SKILL_SPEED_MAP[next_sid] * float(self.np_random.uniform(0.88, 1.10))

        fallen = False if self.allow_getup else ((rel_z < 0.36 and self.skill_id not in (8, 9)) or (rel_z < 0.28) or (up_z < 0.34))
        terminated = bool(fallen or (fractured and not self.allow_getup))
        if fractured:
            reward -= 2.5
        elif fallen:
            reward -= 1.0

        truncated = bool(self.step_count >= self.max_steps)

        info = {
            "skill": SKILL_NAMES[self.skill_id],
            "vx": vx,
            "rel_z": rel_z,
            "peak_bone_stress": peak_s,
            "fractured": fractured,
            "cleared_obstacles": len(self.cleared_obstacles),
            "r_pose": r_pose,
            "r_vel": r_vel,
        }
        return self._get_obs(), float(reward), terminated, truncated, info
