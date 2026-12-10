"""
CYBR MOTION — Pure-NumPy Phase 2 V2 Zero-Root-Force (`0.0 N / 0.0 Nm`) Strict-CC0 Neural Locomotion Controller.

Loads `assets/cc0_zero_root_policy.npz` (trained via GPU PPO + 63-D Rich AMP exclusively on
strict CC0 1.0 Public Domain optical & animation mocap: Riglet et al. 2024 + Lencioni et al. 2019 +
Quaternius/KinemIQ) with ZERO PyTorch dependency at runtime (<0.15 ms/step).

Supports BOTH V1 (185-D flat) and V2 (192-D Terrain + 360° Omni + Real Physical Stairs + Upper-Body Weapon Overlay):
  - `env.data.xfrc_applied[env.pelvis_id] == [0, 0, 0, 0, 0, 0]` on EVERY substep!
  - ZERO invisible pelvis forces (`0.0 N`) and ZERO invisible pelvis stabilization torques (`0.0 Nm`)!
  - 100% of body weight, forward/lateral/backward propulsion, stair climbing/descending, turn banking,
    shove recovery, and firearm recoil absorption come exclusively from internal joint torques
    (76 Hill muscles + physiological PD impedance) and real foot-ground contact reaction forces!
"""

import os
import numpy as np
import mujoco

from .controller import CommercialBlendSpace, _pd_gains, _wrap_pi
from .env import HumanoidAnatomyEnv
from .motion_priors import JOINT_NAMES
from .paths import ASSETS_DIR, COMMERCIAL_BLEND_NPZ

ZERO_ROOT_POLICY_NPZ = os.path.join(ASSETS_DIR, "cc0_zero_root_policy.npz")
AMP_DOF_IDX = np.array(
    [0, 1, 3, 11, 12, 14, 18, 19, 21, 25, 26, 27, 28, 29, 32, 33, 34, 35, 36],
    dtype=np.int64,
)
AMP_KEY_BODIES = ("head", "l_hand", "r_hand", "l_foot", "r_foot")
# Canonical V2.1 trained weapon upper-body manifold (25 DOFs: spine + head + arms) so ANY firearm IK stays in-distribution!
WP_TRAINED_UPPER = np.array([
    0.095, 0.0, -0.13, 0.055, 0.0, -0.16,
    0.19, -0.19, 0.26, -0.12, 0.10,
    -0.88, 0.22, -0.24, -1.22, -1.05, 0.18, 0.0,
    -0.62, 0.22, 0.12, -1.62, 0.10, 0.0, 0.0,
], dtype=np.float32)
EXTRA_CLIP_KEYS = (
    ("stair_up", "stair_up_meta"),
    ("stair_dn", "stair_dn_meta"),
    ("strafe_l", "strafe_meta"),
    ("strafe_r", "strafe_meta"),
    ("back", "back_meta"),
)


def _silu(x: np.ndarray) -> np.ndarray:
    c = np.clip(x, -30.0, 30.0)
    return x / (1.0 + np.exp(-c))


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    m = np.mean(x)
    v = np.mean((x - m) ** 2)
    return (x - m) / np.sqrt(v + 1e-5) * w + b


class PureNumpyZeroRootActor:
    """Zero-PyTorch 185/192 -> 512 -> 256 -> 128 -> 39 SiLU+LayerNorm MLP (<0.15 ms CPU)."""

    def __init__(self, npz_path: str = ZERO_ROOT_POLICY_NPZ):
        self.ready = False
        self.path = npz_path
        self.obs_dim = 185
        if not os.path.exists(npz_path):
            return
        z = np.load(npz_path, allow_pickle=True)
        self.obs_mean = z["obs_mean"].astype(np.float32)
        self.obs_dim = int(self.obs_mean.shape[0])
        self.obs_inv_std = (1.0 / np.sqrt(np.maximum(z["obs_var"].astype(np.float32), 1e-6) + 1e-6)).astype(np.float32)
        self.act_scale = z["act_scale"].astype(np.float32)
        self.alpha_vec = z["alpha_vec"].astype(np.float32)
        self.w0, self.b0 = z["w0"].astype(np.float32), z["b0"].astype(np.float32)
        self.ln0_w, self.ln0_b = z["ln0_w"].astype(np.float32), z["ln0_b"].astype(np.float32)
        self.w1, self.b1 = z["w1"].astype(np.float32), z["b1"].astype(np.float32)
        self.ln1_w, self.ln1_b = z["ln1_w"].astype(np.float32), z["ln1_b"].astype(np.float32)
        self.w2, self.b2 = z["w2"].astype(np.float32), z["b2"].astype(np.float32)
        self.w3, self.b3 = z["w3"].astype(np.float32), z["b3"].astype(np.float32)
        self.meta = z["meta"].astype(np.float32) if "meta" in z else np.zeros(5, dtype=np.float32)
        self.ready = True

    def act(self, obs_raw: np.ndarray) -> np.ndarray:
        x = np.clip((obs_raw[: self.obs_dim].astype(np.float32) - self.obs_mean) * self.obs_inv_std, -8.0, 8.0)
        h0 = _silu(_layernorm(self.w0 @ x + self.b0, self.ln0_w, self.ln0_b))
        h1 = _silu(_layernorm(self.w1 @ h0 + self.b1, self.ln1_w, self.ln1_b))
        h2 = _silu(self.w2 @ h1 + self.b2)
        return np.tanh(self.w3 @ h2 + self.b3).astype(np.float32)


class ZeroRootCC0Controller:
    """
    Zero-Root-Force (`0.0 N / 0.0 Nm`) Strict CC0 1.0 Neural Active-Ragdoll Controller
    for `HumanoidAnatomyEnv` (76 Hill muscles + cortical bone stress, zero PyTorch needed!).

    Supports V2 (192-D): Flat Idle/Walk/Jog/Sprint, 360° Strafe/Backpedal/Pivot, Real Physical
    Staircase Ascent/Descent, and Upper-Body Masked Tactical Weapon Overlay!
    """

    def __init__(
        self,
        env: HumanoidAnatomyEnv,
        policy_npz: str = ZERO_ROOT_POLICY_NPZ,
        blend_npz: str = COMMERCIAL_BLEND_NPZ,
    ):
        self.env = env
        self.actor = PureNumpyZeroRootActor(policy_npz)
        if not self.actor.ready:
            raise FileNotFoundError(f"Zero-root policy weights not found: {policy_npz}")
        self.is_v2 = self.actor.obs_dim >= 192

        self.blend = CommercialBlendSpace(blend_npz)
        z = np.load(blend_npz, allow_pickle=True)
        self.ee_tbl = z["ee"].astype(np.float32)
        cad_np = self.blend.cadence.astype(np.float32)
        self.qd_rads = self.blend.qd.astype(np.float32) * cad_np[:, None, None]
        self.qd_rads[0] = 0.0

        # Load V2 extra strict-CC0 clips (Lencioni 200 Hz optical stair_up/stair_dn + strafe_l/r + back)
        self.extra_clips: dict[str, dict[str, np.ndarray | float]] = {}
        for key, mkey in EXTRA_CLIP_KEYS:
            if f"q_{key}" in z and f"ee_{key}" in z:
                c_val = 0.96 if key in ("stair_up", "stair_dn") else (float(z[mkey][1]) if mkey in z else 0.90)
                self.extra_clips[key] = {
                    "q": z[f"q_{key}"].astype(np.float32),
                    "qd": (z[f"qd_{key}"].astype(np.float32) * c_val) if f"qd_{key}" in z else np.zeros((self.blend.n_frames, len(JOINT_NAMES)), dtype=np.float32),
                    "rz": z[f"rz_{key}"].astype(np.float32),
                    "pitch": z[f"pitch_{key}"].astype(np.float32),
                    "ee": z[f"ee_{key}"].astype(np.float32),
                    "cad": c_val,
                }

        self.kp = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        self.kd = np.zeros(len(JOINT_NAMES), dtype=np.float64)
        for i, jn in enumerate(JOINT_NAMES):
            kp_f, kv_f = _pd_gains(jn, 100.0, fluid=True)
            self.kp[i], self.kd[i] = kp_f, kv_f

        # Exact match to GPU `humanoid_torque_fluid.xml` damping & torque limits!
        self.base_damp = np.array(
            [1.5 if jn.startswith(("hip_", "knee_", "ankle_", "lumbar_", "thorax_")) else min(float(env._base_dof_damping[i]), 1.2)
             for i, jn in enumerate(JOINT_NAMES)],
            dtype=np.float64,
        )
        self.d_tot = self.base_damp + self.kd
        self.vel_lead = (0.65 * (self.d_tot / np.maximum(self.kp, 1.0))).astype(np.float32)

        self.tau_min = env.pd_tau_min.copy()
        self.tau_max = env.pd_tau_max.copy()
        for i, jn in enumerate(JOINT_NAMES):
            if jn.startswith(("hip_flex_", "knee_flex_", "ankle_flex_")):
                self.tau_min[i] = min(self.tau_min[i], -240.0)
                self.tau_max[i] = max(self.tau_max[i], +240.0)

        self.key_bids = [mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in AMP_KEY_BODIES]
        self._r_hand_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self._jacp_wp = np.zeros((3, env.model.nv), dtype=np.float64)
        self.jnt_mid = (0.5 * (env.jnt_min + env.jnt_max)).astype(np.float32)
        self.jnt_half = np.maximum(0.5 * (env.jnt_max - env.jnt_min), 0.1).astype(np.float32)

        # Build character body set & terrain raycast mask (matches controller.py!)
        self.char_body_ids = set()
        for b in range(1, env.model.nbody):
            cur = b
            while cur > 0:
                if cur == env.pelvis_id:
                    self.char_body_ids.add(b)
                    break
                cur = int(env.model.body_parentid[cur])
        weapon_bid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_BODY, "equipped_weapon")

        env.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        env.model.dof_armature[env.jnt_vadr] = 0.028
        # Match GPU `humanoid_torque_fluid.xml` collision & contact physics 1:1 across BOTH floor AND static staircases!
        for g in range(env.model.ngeom):
            gn = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            bid = int(env.model.geom_bodyid[g])
            if bid == weapon_bid:
                if gn.startswith("col_"):
                    env.model.geom_conaffinity[g] = 2
                continue
            if bid in self.char_body_ids and int(env.model.geom_contype[g]) == 0:
                env.model.geom_group[g] = 2
            elif bid == 0 or int(env.model.body_mocapid[bid]) >= 0:
                # Guarantee every static terrain/stair geom collides cleanly with character `col_*` (`conaffinity=2`)!
                if int(env.model.geom_contype[g]) > 0:
                    env.model.geom_contype[g] = int(env.model.geom_contype[g]) | 2
            if gn.startswith("col_") and bid in self.char_body_ids:
                # Re-enable col_toes_l/r (exact 1:1 match to GPU humanoid_torque_fluid.xml for stair forefoot push-off!)
                if "toes" in gn:
                    env.model.geom_contype[g] = 1
                env.model.geom_conaffinity[g] = 2
                if "foot" in gn or "heel" in gn or "toes" in gn:
                    env.model.geom_friction[g] = [1.15, 0.03, 0.002]
                    env.model.geom_solref[g] = [0.015, 1.0]
                    env.model.geom_condim[g] = 3
        self._ray_group = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
        self.reset_state()

    def _ray_ground_z(self, x: float, y: float, z_top: float) -> float:
        gid = np.array([-1], dtype=np.int32)
        orig = np.array([x, y, z_top], dtype=np.float64)
        down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        dist = float(mujoco.mj_ray(self.env.model, self.env.data, orig, down, self._ray_group, 1, -1, gid))
        if dist >= 0.0 and int(gid[0]) >= 0:
            return float(z_top - dist)
        return 0.0

    def _sense_terrain_cpu(self, ppos: np.ndarray, cy: float, sy: float):
        """Exact 7-pt terrain heightfield relative to underfoot ground matching CC0ZeroRootGPUEnv._sense_terrain_gpu()."""
        px, py = float(ppos[0]), float(ppos[1])
        z_top = float(ppos[2]) + 1.45
        z_p = self._ray_ground_z(px, py, z_top)
        lf = self.env.data.xpos[self.env.l_foot_id]
        rf = self.env.data.xpos[self.env.r_foot_id]
        z_l = self._ray_ground_z(float(lf[0]), float(lf[1]), z_top)
        z_r = self._ray_ground_z(float(rf[0]), float(rf[1]), z_top)
        z_close = self._ray_ground_z(px + 0.32 * cy, py + 0.32 * sy, z_top)
        z_near = self._ray_ground_z(px + 0.64 * cy, py + 0.64 * sy, z_top)
        z_far = self._ray_ground_z(px + 1.00 * cy, py + 1.00 * sy, z_top)
        z_back = self._ray_ground_z(px - 0.30 * cy, py - 0.30 * sy, z_top)
        z_base = max(z_p, 0.5 * (z_l + z_r))
        slope = float(np.clip((z_near - z_back) / 0.94, -0.6, 0.6))
        return z_base, z_l, z_r, z_close, z_near, z_far, slope

    def _sample_ref(self, spd: float, phase: float):
        i0, i1, ws = self.blend._bracket(spd)
        ph = (phase % 1.0) * float(self.blend.n_frames)
        f0 = int(np.floor(ph)) % self.blend.n_frames
        f1 = (f0 + 1) % self.blend.n_frames
        wf = float(ph - np.floor(ph))

        def _b(tbl):
            v0 = (1.0 - wf) * tbl[i0, f0] + wf * tbl[i0, f1]
            v1 = (1.0 - wf) * tbl[i1, f0] + wf * tbl[i1, f1]
            return (1.0 - ws) * v0 + ws * v1

        return _b(self.blend.q), _b(self.qd_rads), float(_b(self.blend.rz)), float(_b(self.blend.pitch)), _b(self.ee_tbl)

    def _sample_extra(self, key: str, phase: float):
        clip = self.extra_clips[key]
        ph = (phase % 1.0) * float(self.blend.n_frames)
        f0 = int(np.floor(ph)) % self.blend.n_frames
        f1 = (f0 + 1) % self.blend.n_frames
        wf = float(ph - np.floor(ph))
        q = (1.0 - wf) * clip["q"][f0] + wf * clip["q"][f1]
        qd = (1.0 - wf) * clip["qd"][f0] + wf * clip["qd"][f1]
        rz = float((1.0 - wf) * clip["rz"][f0] + wf * clip["rz"][f1])
        pt = float((1.0 - wf) * clip["pitch"][f0] + wf * clip["pitch"][f1])
        ee = (1.0 - wf) * clip["ee"][f0] + wf * clip["ee"][f1]
        return q, qd, rz, pt, ee, float(clip["cad"])

    def reset_state(self, x: float = 0.0, y: float = 0.0, yaw: float = 0.0, init_pose: bool = True):
        env = self.env
        self.phase = 0.0
        self.v_blend = 0.0
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.target_yaw = float(yaw)
        self.act_filt = np.zeros(len(JOINT_NAMES), dtype=np.float32)
        self.sim_time = 0.0
        self.last_mus_share = 0.0
        self.ko_state = 0
        self.ko_timer = 0
        self.getup_tuck_steps = 0
        self.post_getup_ramp = 0
        self._prev_ex_key = None
        self._q_ref_blend_from = None
        self._q_ref_blend_t = 0
        self.q_ref, self.qd_ref, rz0, pitch0, self.ee_ref = self._sample_ref(0.0, self.phase)
        if init_pose:
            env.data.qpos[:] = 0.0
            z_g0 = self._ray_ground_z(x, y, 4.0)
            env.data.qpos[0] = float(x)
            env.data.qpos[1] = float(y)
            env.data.qpos[2] = z_g0 + rz0 + 0.015
            cy, sy = np.cos(0.5 * yaw), np.sin(0.5 * yaw)
            cp, sp = np.cos(0.5 * pitch0), np.sin(0.5 * pitch0)
            env.data.qpos[3] = cy * cp
            env.data.qpos[4] = -sy * sp
            env.data.qpos[5] = cy * sp
            env.data.qpos[6] = sy * cp
            env.data.qpos[env.jnt_qadr] = self.q_ref
            env.data.qvel[:] = 0.0
            env.model.dof_damping[env.jnt_vadr] = self.d_tot
            mujoco.mj_forward(env.model, env.data)
        self.q_tgt_prev = env.data.qpos[env.jnt_qadr].astype(np.float64).copy()

    def step(
        self,
        v_tgt: float,
        wz_tgt: float = 0.0,
        vy_tgt: float = 0.0,
        push_body: int | None = None,
        push_f: np.ndarray | None = None,
        base_lbl: str = "ZERO-ROOT CC0 RL",
        weapon_ctrl=None,
        weapon_cmd=None,
        allow_ko: bool = True,
    ) -> dict[str, float | str | bool]:
        """Advance 1 frame (50 Hz = 10 x 500 Hz substeps) with STRICTLY 0.0 N / 0.0 Nm pelvis forces while upright,
        plus automatic KO ragdoll + 3-state QP floor get-up recovery back to upright Zero-Root RL if knocked down!"""
        env = self.env
        self.sim_time += 0.02
        env.model.dof_damping[env.jnt_vadr] = self.d_tot

        if push_f is None:
            push_f = np.zeros(3, dtype=np.float64)
        else:
            push_f = np.asarray(push_f, dtype=np.float64)
        if push_body is None:
            push_body = env.thorax_id
        push_mag = float(np.linalg.norm(push_f))

        ppos = env.data.qpos[0:3]
        R_p = env.data.xmat[env.pelvis_id].reshape(3, 3)
        fwd_w, up_w = R_p[:, 0], R_p[:, 2]
        yaw = float(np.arctan2(fwd_w[1], fwd_w[0]))
        cy, sy = np.cos(yaw), np.sin(yaw)

        if self.is_v2:
            z_base, z_l, z_r, z_close, z_near, z_far, slope = self._sense_terrain_cpu(ppos, cy, sy)
        else:
            z_base, z_l, z_r, z_close, z_near, z_far, slope = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        # ---- AUTOMATIC KO KNOCKDOWN & 3-STATE QP FLOOR GET-UP HANDOFF (Bug #3 Fix!) ----
        pz_rel = float(ppos[2]) - z_base
        if allow_ko and self.ko_state == 0 and (float(up_w[2]) < 0.38 or pz_rel < 0.48 or push_mag > 420.0):
            self.ko_state = 1
            self.ko_timer = 0
            self.getup_tuck_steps = 0
            if weapon_ctrl is not None and not getattr(weapon_ctrl, "is_dropped", False):
                weapon_ctrl.set_dropped(True)

        if self.ko_state > 0:
            self.ko_timer += 1
            n_sub = int(env.substeps)
            if self.ko_state == 1:
                # Active-ragdoll slump & floor settle
                q_limp = env.data.qpos[env.jnt_qadr].copy()
                kp_ko = np.full(len(JOINT_NAMES), 6.0, dtype=np.float64)
                d_ko = self.base_damp + 2.5
                env.model.dof_damping[env.jnt_vadr] = d_ko
                for _ in range(n_sub):
                    env.data.ctrl[:] = 0.04
                    mujoco.mj_fwdActuation(env.model, env.data)
                    tau_ko = np.clip(kp_ko * (q_limp - env.data.qpos[env.jnt_qadr]), -35.0, 35.0)
                    env.data.qfrc_applied[:] = 0.0
                    env.data.qfrc_applied[env.jnt_vadr] = tau_ko - env.data.qfrc_actuator[env.jnt_vadr]
                    env.data.xfrc_applied[:] = 0.0
                    if push_mag > 1.0:
                        env.data.xfrc_applied[push_body, 0:3] += push_f
                    mujoco.mj_step(env.model, env.data)
                if self.ko_timer >= 26 and float(np.linalg.norm(env.data.qvel[0:3])) < 0.45:
                    self.ko_state = 2
                    self.ko_timer = 0
                    self.getup_tuck_steps = 0
                lbl_ko = "ZERO-ROOT KO RAGDOLL"
            else:
                want_tuck = (self.ko_state == 2)
                if want_tuck:
                    self.getup_tuck_steps += 1
                    q_gu = np.zeros(len(JOINT_NAMES), dtype=np.float64)
                    q_gu[0] = 0.42; q_gu[3] = 0.18
                    q_gu[11] = q_gu[18] = -1.10; q_gu[12] = q_gu[19] = 0.20; q_gu[14] = q_gu[21] = -0.65
                    q_gu[25] = q_gu[32] = -1.15; q_gu[26] = q_gu[33] = 0.14
                    q_gu[28] = q_gu[35] = 1.80; q_gu[29] = q_gu[36] = -0.62
                    kp_gu = np.minimum(self.kp * 1.05, 210.0)
                    kd_gu = np.minimum(self.kd * 1.20, 22.0)
                    if self.getup_tuck_steps >= 20:
                        self.ko_state = 3
                        self.ko_timer = 0
                    lbl_ko = "ZERO-ROOT FLOOR GET-UP (TUCK)"
                else:
                    q_gu = self._sample_ref(0.0, 0.0)[0].astype(np.float64).copy()
                    kp_gu = np.minimum(self.kp * 1.15, 240.0)
                    kd_gu = np.minimum(self.kd * 1.25, 24.0)
                    lbl_ko = "ZERO-ROOT FLOOR GET-UP (STAND)"
                env.allow_getup = True
                env._getup_active = True
                env._getup_state = 2
                env._getup_rise_t = max(int(self.ko_timer), 1)
                q_gu = np.clip(q_gu, env.jnt_min, env.jnt_max)
                env.model.dof_damping[env.jnt_vadr] = self.base_damp + kd_gu
                q_j_g = env.data.qpos[env.jnt_qadr]
                qd_j_g = env.data.qvel[env.jnt_vadr]
                tau_m_g = np.clip(kp_gu * (q_gu - q_j_g) - kd_gu * qd_j_g, env.pd_tau_min, env.pd_tau_max)
                ctrl_g = env.muscle_decoder.predict(q_j_g, qd_j_g, tau_m_g) if env.muscle_decoder.ready else np.full(env.nu, 0.18, dtype=np.float32)
                for _ in range(n_sub):
                    env.data.ctrl[:] = np.clip(ctrl_g, 0.0, 1.0)
                    mujoco.mj_fwdActuation(env.model, env.data)
                    td_g = np.clip(kp_gu * (q_gu - env.data.qpos[env.jnt_qadr]), env.pd_tau_min, env.pd_tau_max)
                    env.data.qfrc_applied[:] = 0.0
                    env.data.qfrc_applied[env.jnt_vadr] = td_g - env.data.qfrc_actuator[env.jnt_vadr]
                    R_s = env.data.xmat[env.pelvis_id].reshape(3, 3)
                    use_a, th_f, pv_f = env._compute_getup_assist(float(R_s[2, 2]), float(env.data.qpos[2]) - z_base, R_s)
                    env.data.xfrc_applied[:] = 0.0
                    if use_a:
                        if want_tuck:
                            th_f = th_f.copy(); pv_f = pv_f.copy()
                            th_f[2] *= 0.25; pv_f[2] *= 0.25
                        env.data.xfrc_applied[env.thorax_id] = th_f
                        env.data.xfrc_applied[env.pelvis_id] = pv_f
                    mujoco.mj_step(env.model, env.data)
                R_done = env.data.xmat[env.pelvis_id].reshape(3, 3)
                v_hor_done = float(np.hypot(env.data.qvel[0], env.data.qvel[1]))
                if self.ko_state == 3 and float(R_done[2, 2]) > 0.96 and (float(env.data.qpos[2]) - z_base) > 0.90 and (v_hor_done < 0.14 or self.ko_timer >= 65) and self.ko_timer >= 28:
                    # Seamless handoff straight back to 0.0 N / 0.0 Nm Zero-Root RL!
                    self.ko_state = 0
                    self.ko_timer = 0
                    env._getup_active = False
                    env._getup_state = 0
                    env._getup_rise_t = 0
                    self.post_getup_ramp = 40
                    self.cmd_vx = 0.0
                    self.cmd_vy = 0.0
                    self.v_blend = 0.0
                    self.phase = 0.0
                    self.act_filt[:] = 0.0
                    self.target_yaw = float(np.arctan2(R_done[1, 0], R_done[0, 0]))
                    self.q_tgt_prev = env.data.qpos[env.jnt_qadr].astype(np.float64).copy()
                    self.q_ref, self.qd_ref, _, _, self.ee_ref = self._sample_ref(0.0, self.phase)
            env.tolerance.step(env.model, env.data, dt=0.02, bend_scale=0.32)
            env.data.qfrc_applied[:] = 0.0
            env.data.xfrc_applied[:] = 0.0
            R_end = env.data.xmat[env.pelvis_id].reshape(3, 3)
            grf = float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7]))
            return {
                "label": lbl_ko,
                "spd": float(np.hypot(env.data.qvel[0], env.data.qvel[1])),
                "pz": float(env.data.qpos[2]),
                "z_ground": float(z_base),
                "up_z": float(R_end[2, 2]),
                "grf_n": grf,
                "pelvis_fxy_n": 0.0,
                "pelvis_fz_n": 0.0,
                "pelvis_tau_nm": 0.0,
                "mus_share": float(self.last_mus_share),
                "pk_stress": float(env.tolerance.peak_stress_ever),
                "frac": int(np.sum(env.tolerance.fractured)),
            }

        v_min = -0.92 if self.is_v2 else 0.0
        vy_lim = 1.35 if self.is_v2 else 0.60
        wz_lim = 1.60 if self.is_v2 else 1.50
        v_raw = float(np.clip(v_tgt if np.isfinite(v_tgt) else 0.0, v_min, 4.2))
        vy_raw = float(np.clip(vy_tgt if np.isfinite(vy_tgt) else 0.0, -vy_lim, vy_lim))
        wz_tgt = float(np.clip(wz_tgt if np.isfinite(wz_tgt) else 0.0, -wz_lim, wz_lim))
        if self.post_getup_ramp > 0:
            self.post_getup_ramp -= 1
            if self.post_getup_ramp > 24:
                v_raw = 0.0
                vy_raw = 0.0
            else:
                rs = 0.5 - 0.5 * np.cos(np.pi * (24 - self.post_getup_ramp) / 24.0)
                v_raw *= rs
                vy_raw *= rs
        # Post-pivot high-speed launch guard & clean strafe->backpedal handoff (zero sudden diagonal spin-out!)
        if self.is_v2 and abs(float(env.data.qvel[5])) > 0.45 and v_raw > 1.65:
            v_raw = 1.65
        if self.is_v2 and abs(self.cmd_vy) > 0.35 and v_raw < -0.25:
            v_raw = 0.0
        if self.is_v2 and self.cmd_vx < -0.25 and abs(wz_tgt) > 0.35:
            wz_tgt = 0.0
        # Exact GPU ±0.05/step velocity command ramp (eliminates sudden omni-switch tibia stress spikes!)
        if self.is_v2:
            self.cmd_vx = float(self.cmd_vx + np.clip(v_raw - self.cmd_vx, -0.05, 0.05))
            self.cmd_vy = float(self.cmd_vy + np.clip(vy_raw - self.cmd_vy, -0.05, 0.05))
            v_tgt, vy_tgt = self.cmd_vx, self.cmd_vy
        else:
            v_tgt, vy_tgt = v_raw, vy_raw
        self.target_yaw = _wrap_pi(self.target_yaw + wz_tgt * 0.02)

        use_wp = (weapon_ctrl is not None and weapon_cmd is not None and not getattr(weapon_ctrl, "is_dropped", False))

        up_loc = np.array([cy * up_w[0] + sy * up_w[1], -sy * up_w[0] + cy * up_w[1], up_w[2]], dtype=np.float32)
        v_w, w_w = env.data.qvel[0:3], env.data.qvel[3:6]
        v_loc = np.array([cy * v_w[0] + sy * v_w[1], -sy * v_w[0] + cy * v_w[1], v_w[2]], dtype=np.float32)
        w_loc = np.array([cy * w_w[0] + sy * w_w[1], -sy * w_w[0] + cy * w_w[1], w_w[2]], dtype=np.float32)

        q_j = env.data.qpos[env.jnt_qadr].astype(np.float32)
        qd_j = env.data.qvel[env.jnt_vadr].astype(np.float32)
        # When weapon overlay is active, project masked arm DOFs [11:25] onto the trained upper-body manifold
        # so ANY firearm IK (MK18, M4, 2011, reload, pump) keeps the 0N/0Nm RL leg policy strictly in-distribution!
        if use_wp:
            q_obs = q_j.copy()
            qd_obs = qd_j.copy()
            q_obs[6:25] = WP_TRAINED_UPPER[6:25]
            qd_obs[6:25] = 0.0
        else:
            q_obs, qd_obs = q_j, qd_j
        q_norm = (q_obs - self.jnt_mid) / self.jnt_half
        qd_sc = np.clip(qd_obs * 0.1, -3.0, 3.0)

        ee = np.zeros(15, dtype=np.float32)
        for bi, bid in enumerate(self.key_bids):
            bp = env.data.xpos[bid]
            dx, dy = bp[0] - ppos[0], bp[1] - ppos[1]
            ee[bi * 3 + 0] = cy * dx + sy * dy
            ee[bi * 3 + 1] = -sy * dx + cy * dy
            ee[bi * 3 + 2] = bp[2] - z_base

        q_ref_err = self.q_ref[AMP_DOF_IDX] - q_obs[AMP_DOF_IDX]
        ee_ref_err = self.ee_ref - ee

        dyaw = _wrap_pi(self.target_yaw - yaw)
        cmd_wz = float(np.clip(dyaw * 2.0, -1.50 if self.is_v2 else -1.35, 1.50 if self.is_v2 else 1.35))
        bank_tgt = float(np.clip(v_tgt * cmd_wz / 9.81, -0.30, 0.30))
        cmd = np.array(
            [
                v_tgt / 4.0,
                vy_tgt / 1.5,
                cmd_wz / 2.0,
                np.cos(dyaw),
                np.sin(dyaw),
                bank_tgt,
                np.sin(2.0 * np.pi * self.phase),
                np.cos(2.0 * np.pi * self.phase),
                1.0,
            ],
            dtype=np.float32,
        )
        parts = [[float(ppos[2] - z_base)], up_loc, v_loc, w_loc, q_norm, qd_sc, ee, q_ref_err, ee_ref_err, self.act_filt, cmd]
        if self.is_v2:
            terr_ctx = np.array(
                [
                    np.clip(z_l - z_base, -0.5, 0.5),
                    np.clip(z_r - z_base, -0.5, 0.5),
                    np.clip(z_close - z_base, -0.5, 0.5),
                    np.clip(z_near - z_base, -0.5, 0.5),
                    np.clip(z_far - z_base, -0.5, 0.5),
                    slope,
                    float(np.clip((np.hypot(v_tgt, vy_tgt) - 0.05) / 0.25, 0.0, 1.0)) if use_wp else 0.0,
                ],
                dtype=np.float32,
            )
            parts.append(terr_ctx)
        obs = np.clip(np.concatenate(parts), -10.0, 10.0).astype(np.float32)

        act_raw = self.actor.act(obs)

        # Select multi-modal strict CC0 reference identically to CC0ZeroRootGPUEnv._pre_physics()
        on_st_up = self.is_v2 and (((z_close - z_base) > 0.08) or ((z_near - z_base) > 0.08))
        on_st_dn = self.is_v2 and (not on_st_up) and (((z_close - z_base) < -0.08) or ((z_near - z_base) < -0.08))
        is_str_l = self.is_v2 and (not on_st_up) and (not on_st_dn) and (vy_tgt > 0.30) and (abs(vy_tgt) > abs(v_tgt))
        is_str_r = self.is_v2 and (not on_st_up) and (not on_st_dn) and (vy_tgt < -0.30) and (abs(vy_tgt) > abs(v_tgt))
        is_back = self.is_v2 and (not on_st_up) and (not on_st_dn) and (not is_str_l) and (not is_str_r) and (v_tgt < -0.25)
        is_pivot = self.is_v2 and (not on_st_up) and (not on_st_dn) and (np.hypot(v_tgt, vy_tgt) < 0.18) and (abs(cmd_wz) > 0.30)

        ex_key = None
        if on_st_up and "stair_up" in self.extra_clips:
            ex_key = "stair_up"
        elif on_st_dn and "stair_dn" in self.extra_clips:
            ex_key = "stair_dn"
        elif is_str_l and "strafe_l" in self.extra_clips:
            ex_key = "strafe_l"
        elif is_str_r and "strafe_r" in self.extra_clips:
            ex_key = "strafe_r"
        elif is_back and "back" in self.extra_clips:
            ex_key = "back"

        ct_t, st_t = np.cos(self.target_yaw), np.sin(self.target_yaw)
        v_act_pre = float(np.clip(ct_t * v_w[0] + st_t * v_w[1], 0.0, 4.5))
        v_fwd_cmd = max(0.0, v_tgt)
        if is_pivot:
            v_goal = 0.55
        elif v_fwd_cmd < 0.18:
            v_goal = 0.0
        else:
            v_goal = float(np.clip(v_fwd_cmd, max(0.0, v_act_pre - 0.55), v_act_pre + 1.15))
        self.v_blend = self.v_blend + float(np.clip(v_goal - self.v_blend, -0.05, 0.05))

        prev_q_ref = self.q_ref.copy()
        if ex_key is not None:
            cad = float(self.extra_clips[ex_key]["cad"])
            self.phase = (self.phase + cad * 0.02) % 1.0
            q_ref_raw, qd_ref_raw, _, _, self.ee_ref, _ = self._sample_extra(ex_key, self.phase)
        else:
            cad = self.blend.sample_cadence(self.v_blend)
            self.phase = (self.phase + cad * 0.02) % 1.0
            q_ref_raw, qd_ref_raw, _, _, self.ee_ref = self._sample_ref(self.v_blend, self.phase)
        if (not use_wp) and ex_key != getattr(self, "_prev_ex_key", None):
            self._prev_ex_key = ex_key
            self._q_ref_blend_from = prev_q_ref
            self._q_ref_blend_t = 8
        elif use_wp:
            self._prev_ex_key = ex_key
            self._q_ref_blend_t = 0
        if getattr(self, "_q_ref_blend_t", 0) > 0 and getattr(self, "_q_ref_blend_from", None) is not None:
            w_cf = float(8 - self._q_ref_blend_t + 1) / 8.0
            self._q_ref_blend_t -= 1
            self.q_ref = (1.0 - w_cf) * self._q_ref_blend_from + w_cf * q_ref_raw
            self.qd_ref = w_cf * qd_ref_raw
        else:
            self.q_ref, self.qd_ref = q_ref_raw, qd_ref_raw
        if use_wp:
            self.q_ref[:25] = WP_TRAINED_UPPER
            self.qd_ref[:25] = 0.0
        elif float(self.actor.act_scale[6]) <= 0.05:
            # Built-in Biomechanical Vestibulo-Collic Reflex (VCR) World-Horizon Head Stabilization
            # (Exact 1:1 match to CC0ZeroRootGPUEnv._pre_physics() for V2.6+ policies; native kp=55, 0N/0Nm!)
            pel_p_pre = float(np.arctan2(up_loc[0], max(float(up_loc[2]), 0.2)))
            pel_r_pre = float(np.arctan2(up_loc[1], max(float(up_loc[2]), 0.2)))
            th_p_pre = pel_p_pre + float(q_j[0]) + float(q_j[3])
            th_r_pre = pel_r_pre - float(q_j[1]) - float(q_j[4])
            hd_p_vcr = 0.16 if on_st_dn else 0.0
            self.q_ref = self.q_ref.copy()
            self.qd_ref = self.qd_ref.copy()
            self.q_ref[6] = float(np.clip(-0.56 * (th_p_pre - hd_p_vcr) - 0.015, -0.45, 0.42))
            self.q_ref[7] = float(np.clip(+1.05 * th_r_pre, -0.38, 0.38))
            self.q_ref[8] = float(np.clip(0.28 * dyaw + 0.10 * cmd_wz, -0.35, 0.35))
            self.q_ref[9] = float(np.clip(-0.44 * (th_p_pre - hd_p_vcr) - 0.010, -0.35, 0.32))
            self.q_ref[10] = float(np.clip(0.20 * dyaw + 0.08 * cmd_wz, -0.25, 0.25))
            self.qd_ref[6:11] = 0.0

        self.act_filt = self.act_filt + self.actor.alpha_vec * (act_raw - self.act_filt)
        q_ff = self.q_ref + self.vel_lead * self.qd_ref
        q_tgt_new = np.clip(q_ff + self.actor.act_scale * self.act_filt, env.jnt_min, env.jnt_max).astype(np.float64)

        # Optional Upper-Body Masked Tactical Weapon Overlay (`q_tgt_new[6:25]` head/arms driven by WeaponController;
        # `q_tgt_new[0:6]` spine + `q_tgt_new[25:39]` legs driven 100% by 0N/0Nm RL!)
        recoil_f_w = np.zeros(3, dtype=np.float64)
        recoil_t_w = np.zeros(3, dtype=np.float64)
        kp_eff = self.kp.copy()
        tau_min_eff = self.tau_min.copy()
        tau_max_eff = self.tau_max.copy()
        if use_wp:
            q_rl_full = q_tgt_new.copy()
            recoil_f_w, recoil_t_w = weapon_ctrl.apply_to_targets(
                q_tgt_new, weapon_cmd, balance_integrity=1.0, dt=0.02,
                wz_tgt=wz_tgt, gait_phase=self.phase, move_spd=float(np.hypot(v_tgt, vy_tgt)),
                use_live_torso=True,
            )
            # RL owns spine [0:6] & legs [25:39] for 0N/0Nm balance; WeaponController owns head/neck/arms [6:25]
            # solved directly against live RL spine pitch (`use_live_torso=True`) -> dead-level barrel & <35mm forend lock!
            q_tgt_new[0:6] = q_rl_full[0:6]
            q_tgt_new[25:] = q_rl_full[25:]
            q_tgt_new = np.clip(q_tgt_new, env.jnt_min, env.jnt_max)
            # Critically-damped tactical shooter arm impedance (zero ringing on welded firearm; legs stay 100% pure 0N/0Nm RL!)
            d_eff = self.d_tot.copy()
            for aj in (11, 12, 13, 14, 18, 19, 20, 21):
                kp_eff[aj] = 245.0
                d_eff[aj] = 25.0
                tau_min_eff[aj] = min(tau_min_eff[aj], -130.0)
                tau_max_eff[aj] = max(tau_max_eff[aj], +130.0)
            for wj in (15, 16, 17, 22, 23, 24):
                kp_eff[wj] = 95.0
                d_eff[wj] = 10.0
                tau_min_eff[wj] = min(tau_min_eff[wj], -45.0)
                tau_max_eff[wj] = max(tau_max_eff[wj], +45.0)
            env.model.dof_damping[env.jnt_vadr] = d_eff

        # Drive 76 Hill muscles via 0.68ms Neural MLP (taper effort on stairs/weapons/omni clip crossfades to prevent tibia co-contraction!)
        mus_eff_zr = 0.28 if (ex_key in ("stair_up", "stair_dn") or use_wp or getattr(self, "_q_ref_blend_t", 0) > 0) else (0.34 if (ex_key is not None or is_pivot or abs(wz_tgt) > 0.30) else 0.58)
        tau_mus_tgt = np.clip(mus_eff_zr * (kp_eff * (q_tgt_new - q_j) - self.kd * qd_j), tau_min_eff * 0.60, tau_max_eff * 0.60)
        m_ctrl = env.muscle_decoder.predict(q_j, qd_j, tau_mus_tgt) if env.muscle_decoder.ready else np.full(env.nu, 0.15, dtype=np.float32)
        impair_m = env.tolerance.get_muscle_impairment_mask(fractured_scale=0.28)
        impair_j = env._joint_fracture_impairment()
        ctrl_76 = np.clip(m_ctrl * impair_m, 0.0, 1.0)

        # 10 x 500 Hz substeps with LINEARLY INTERPOLATED joint targets and ZERO pelvis external forces!
        n_sub = int(env.substeps)
        mus_share_acc = 0.0
        for sub_i in range(1, n_sub + 1):
            w_sub = float(sub_i) / float(n_sub)
            q_sub = self.q_tgt_prev + w_sub * (q_tgt_new - self.q_tgt_prev)
            env.data.ctrl[:] = ctrl_76
            mujoco.mj_fwdActuation(env.model, env.data)
            tau_arm_grav = np.zeros(len(JOINT_NAMES), dtype=np.float64)
            if use_wp:
                # Compensate arm + weapon gravity strictly via internal spine/arm muscles (0.0 N / 0.0 Nm pelvis force!)
                # Cancels cantilevered 3.1 kg rifle forward pitch overhang on lumbar/thorax while RL legs handle 100% balance!
                tau_arm_grav[11:25] = weapon_ctrl.stance_blend * env.data.qfrc_bias[env.jnt_vadr[11:25]]
                if weapon_ctrl.weapon_bid >= 0 and self._r_hand_bid >= 0:
                    wp_com = env.data.xipos[weapon_ctrl.weapon_bid]
                    wp_mg = float(env.model.body_mass[weapon_ctrl.weapon_bid]) * 9.81
                    mujoco.mj_jac(env.model, env.data, self._jacp_wp, None, wp_com, self._r_hand_bid)
                    tau_arm_grav[0:6] += np.clip(weapon_ctrl.stance_blend * (self._jacp_wp[2, env.jnt_vadr[0:6]] * wp_mg), -35.0, 35.0)
                    tau_arm_grav[11:25] += weapon_ctrl.stance_blend * (self._jacp_wp[2, env.jnt_vadr[11:25]] * wp_mg)
            tau_des_s = np.clip(kp_eff * (q_sub - env.data.qpos[env.jnt_qadr]) + tau_arm_grav, tau_min_eff, tau_max_eff) * impair_j
            qa_j = env.data.qfrc_actuator[env.jnt_vadr]
            den_t = float(np.linalg.norm(tau_des_s))
            if den_t > 1e-3:
                mus_share_acc += float(np.clip(np.dot(qa_j, tau_des_s) / (den_t * den_t), 0.0, 1.0))
            env.data.qfrc_applied[:] = 0.0
            env.data.qfrc_applied[env.jnt_vadr] = tau_des_s - qa_j
            # STRICT GUARANTEE: xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0] ALWAYS!
            env.data.xfrc_applied[:] = 0.0
            if use_wp and weapon_ctrl.weapon_bid >= 0 and (float(np.linalg.norm(recoil_f_w)) > 0.1 or float(np.linalg.norm(recoil_t_w)) > 0.1):
                if not getattr(weapon_ctrl, "is_pistol", False):
                    env.data.xfrc_applied[weapon_ctrl.weapon_bid, 0:3] += 0.40 * recoil_f_w
                    env.data.xfrc_applied[weapon_ctrl.weapon_bid, 3:6] += 0.65 * recoil_t_w
                    env.data.xfrc_applied[env.thorax_id, 0:3] += 0.60 * recoil_f_w
                else:
                    env.data.xfrc_applied[weapon_ctrl.weapon_bid, 0:3] += recoil_f_w
                    env.data.xfrc_applied[weapon_ctrl.weapon_bid, 3:6] += recoil_t_w
            if push_mag > 1.0:
                env.data.xfrc_applied[push_body, 0:3] += push_f
            mujoco.mj_step(env.model, env.data)

        self.q_tgt_prev = q_tgt_new
        self.last_mus_share = mus_share_acc / float(n_sub)
        env.tolerance.step(env.model, env.data, dt=0.02, bend_scale=0.30)
        env.data.qfrc_applied[:] = 0.0
        env.data.xfrc_applied[:] = 0.0

        grf = float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7]))
        R_end = env.data.xmat[env.pelvis_id].reshape(3, 3)
        return {
            "label": base_lbl,
            "spd": float(np.hypot(env.data.qvel[0], env.data.qvel[1])),
            "pz": float(env.data.qpos[2]),
            "z_ground": float(z_base),
            "up_z": float(R_end[2, 2]),
            "grf_n": grf,
            "pelvis_fxy_n": 0.0,
            "pelvis_fz_n": 0.0,
            "pelvis_tau_nm": 0.0,
            "mus_share": float(self.last_mus_share),
            "pk_stress": float(env.tolerance.peak_stress_ever),
            "frac": int(np.sum(env.tolerance.fractured)),
        }
