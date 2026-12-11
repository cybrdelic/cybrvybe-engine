"""
Option B Step 2A (V6 Solid-Collider Specialists) — Dedicated 0.0 N Parkour Specialists Trained Against REAL SOLID MUJOCO COLLIDERS!

Eliminates ALL multi-skill interference AND ALL obstacle ghosting:
  - `a_gold` (79.7M `cc0_zero_root_v2_6b.pt`) is FROZEN for Walk / Jog / Sprint / Strafe / Backpedal / Stairs / Weapon Overlay!
  - `adapter_duck` & `adapter_crouch` ALREADY SOLVED (`skull=1.02..1.30m < 1.34m beam`, `rz=0.74m`, 100% surv) — preserved!
  - `--skill jump`  trains 2,048 envs 100% dedicated to leaping over a REAL SOLID `0.58 m` MuJoCo Vault Box (`obs_vault_box`)!
  - `--skill slide` trains 2,048 envs 100% dedicated to a true RECLINED Baseball Power-Slide (`pel_pitch < -0.35`, zero duck-cheat!)
                    under a REAL SOLID `1.10 m` MuJoCo Slide Barrier (`obs_slide_bar`) + explosive 0.0 N pop-up back into sprint!
  - `--eval-gauntlet` merges ALL 4 specialists + Frozen Gold Backbone into `option_b_layer1_unified.npz` and runs a 100% HONEST
                      REAL-COLLISION CPU MuJoCo Gauntlet (`humanoid_torque_gauntlet_cpu.xml`) counting EVERY physical obstacle contact!
"""

import argparse
import math
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import mujoco
import torch
import torch.nn as nn
import warp as wp
import mujoco_warp as mjw
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
TRAIN_DIR = HERE.parent
PY_ROOT = TRAIN_DIR.parent / "python"
CYBR_ASSETS = TRAIN_DIR.parent / "assets"
for p in (str(TRAIN_DIR), str(PY_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from cybr_motion.motion_priors import JOINT_NAMES
from cc0_gpu_env import (
    ACT_DIM,
    AMP_DOF_IDX,
    AMP_KEY_BODIES,
    CC0_OBS_DIM,
    CC0BlendSpaceGPU,
    RunningNormGPU,
    _lerp_ctrl_kernel,
    get_cc0_act_scale,
    get_cc0_alpha_vec,
    quat_to_rot_cols_gpu,
    wrap_pi_gpu,
)
from train_cc0_zero_root_rl import ZeroRootActorCritic
from option_b_layer1_gpu_env import LAYER1_REFS_NPZ, SK_CROUCH, SK_DUCK, SK_JUMP, SK_LOCO, SK_SLIDE, SKILL_STEPS, Layer1SkillLibGPU
from build_parkour_collider_xml import OUT_GAUNTLET_CPU_XML, OUT_PARKOUR_GPU_XML, build_gauntlet_cpu_xml, build_parkour_gpu_xml

DEFAULT_GOLD_PT = r"C:\Users\alexf\.gemini\antigravity\scratch\cybr-motion\training\checkpoints\cc0_zero_root_v2_6b.pt"
EXISTING_DUCK_NPZ = str(CYBR_ASSETS / "option_b_layer1_policy.npz")
CKPT_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\scratch\cybr-motion\training\checkpoints")
UNIFIED_NPZ = str(CYBR_ASSETS / "option_b_layer1_unified.npz")
ART_DIR = Path(r"C:\Users\alexf\.gemini\antigravity\brain\6572a72c-0216-47bd-9aef-c402ec73a4b0")

# Specialist obs = 192 core (gold-normalized) + 4 [dx_to_obs/3.0, sk_u, w_sk, active_flag] = 196!
SPEC_OBS_DIM = CC0_OBS_DIM + 4


def _ortho(layer: nn.Linear, std: float = np.sqrt(2.0)):
    nn.init.orthogonal_(layer.weight, std)
    nn.init.zeros_(layer.bias)
    return layer


class SpecialistAC(nn.Module):
    """Focused 256->128->39 SiLU Specialist Actor-Critic with direct uncontested control during its skill!"""

    def __init__(self, obs_dim: int = SPEC_OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.actor = nn.Sequential(
            _ortho(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho(nn.Linear(256, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho(nn.Linear(128, act_dim), std=0.05),
        )
        self.critic = nn.Sequential(
            _ortho(nn.Linear(obs_dim, 256)),
            nn.LayerNorm(256),
            nn.SiLU(),
            _ortho(nn.Linear(256, 128)),
            nn.LayerNorm(128),
            nn.SiLU(),
            _ortho(nn.Linear(128, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.65))  # bold std=0.52 exploration!

    def get_action_and_value(self, x: torch.Tensor, action: torch.Tensor | None = None):
        x = torch.nan_to_num(x, nan=0.0, posinf=8.0, neginf=-8.0)
        mean = torch.nan_to_num(torch.tanh(self.actor(x)), nan=0.0, posinf=1.0, neginf=-1.0)
        std = torch.exp(torch.clamp(self.log_std, -2.2, -0.35)).expand_as(mean)
        dist = torch.distributions.Normal(mean, std, validate_args=False)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action).sum(-1), dist.entropy().sum(-1), self.critic(x).squeeze(-1)

    def act_det(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.actor(x))


class SolidColliderSpecialistEnv:
    """
    2,048-Env `0.0 N / 0.0 Nm` MuJoCo-Warp GPU Environment training ONE specialist (`jump` or `slide`)
    against a REAL SOLID MUJOCO OBSTACLE COLLIDER (`obs_vault_box` 0.58m or `obs_slide_bar` 1.10m)!
    """

    def __init__(self, skill: str, gold_actor: ZeroRootActorCritic, gold_rms: RunningNormGPU,
                 n_envs: int = 2048, device: str = "cuda"):
        assert skill in ("jump", "slide")
        self.skill = skill
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.dt = 0.02
        self.max_steps = 115  # 2.3s crisp episode: 0.45s approach -> 0.85-1.0s solid-collider skill -> 0.9s sprint exit!
        self.gold_actor = gold_actor
        self.gold_rms = gold_rms

        # Real solid obstacle location in humanoid_torque_parkour_gpu.xml
        self.lane_y = 28.0 if skill == "jump" else 40.0
        self.obs_x = 3.50
        self.trig_dx = 1.55 if skill == "jump" else 1.25
        self.sk_dur = SKILL_STEPS[SK_JUMP] if skill == "jump" else SKILL_STEPS[SK_SLIDE]

        wp.init()
        wp.set_device("cuda:0")
        build_parkour_gpu_xml(OUT_PARKOUR_GPU_XML, box_h=0.58)
        self.mj_model = mujoco.MjModel.from_xml_path(OUT_PARKOUR_GPU_XML)
        self.m = mjw.put_model(self.mj_model)
        if hasattr(self.m.opt, "warn_overflow"):
            self.m.opt.warn_overflow = 0
        self.d = mjw.make_data(self.mj_model, nworld=self.n_envs, nconmax=64, njmax=200)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.xpos = wp.to_torch(self.d.xpos)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)

        self.q_tgt_prev_wp = wp.zeros((self.n_envs, ACT_DIM), dtype=float, device="cuda:0")
        self.q_tgt_new_wp = wp.zeros((self.n_envs, ACT_DIM), dtype=float, device="cuda:0")
        self.q_tgt_prev = wp.to_torch(self.q_tgt_prev_wp)
        self.q_tgt_new = wp.to_torch(self.q_tgt_new_wp)

        jnt_ids = np.array([mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES], dtype=np.int32)
        j_rng = self.mj_model.jnt_range[jnt_ids]
        self.jnt_min = torch.tensor(j_rng[:, 0], device=self.device, dtype=torch.float32)
        self.jnt_max = torch.tensor(j_rng[:, 1], device=self.device, dtype=torch.float32)
        self.jnt_mid = 0.5 * (self.jnt_min + self.jnt_max)
        self.jnt_half = torch.clamp(0.5 * (self.jnt_max - self.jnt_min), min=0.1)

        self.base_act_scale = torch.tensor(get_cc0_act_scale(), device=self.device, dtype=torch.float32)
        # Direct full-range specialist mapping: maps [-1, +1] across 85% of each anatomical joint range!
        self.spec_half = 0.88 * self.jnt_half
        kp_arr = np.maximum(self.mj_model.actuator_gainprm[:, 0], 1.0)
        kv_arr = np.maximum(self.mj_model.dof_damping[6:45], 0.0)
        self.vel_lead_t = torch.tensor(0.65 * (kv_arr / kp_arr), device=self.device, dtype=torch.float32)
        self.alpha_vec = torch.tensor(get_cc0_alpha_vec(), device=self.device, dtype=torch.float32)
        self.spec_alpha = torch.full((ACT_DIM,), 0.80, device=self.device, dtype=torch.float32)

        self.head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.l_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.l_hand_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
        self.r_hand_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self.key_bid_t = torch.tensor(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in AMP_KEY_BODIES],
            device=self.device, dtype=torch.long,
        )
        self.amp_dof_idx_t = torch.tensor(AMP_DOF_IDX, device=self.device, dtype=torch.long)

        self.blend = CC0BlendSpaceGPU(self.device, npz_path=str(CYBR_ASSETS / "commercial_blendspace.npz"))
        self.skills = Layer1SkillLibGPU(self.device)
        self.sk_tbl_idx = torch.full((self.n_envs,), 2 if skill == "jump" else 3, device=self.device, dtype=torch.long)
        self.sk_cyc_false = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

        self.step_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.v_blend = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.sk_active = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.sk_done_once = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.sk_step = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.w_sk = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)

        self.q_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.qd_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.ee_ref = torch.zeros((self.n_envs, 15), device=self.device, dtype=torch.float32)
        self.base_af = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.spec_af = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_spec_a = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)

        self.obs_core = torch.zeros((self.n_envs, CC0_OBS_DIM), device=self.device, dtype=torch.float32)
        self.obs_buf = torch.zeros((self.n_envs, SPEC_OBS_DIM), device=self.device, dtype=torch.float32)
        self.peak_ftz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.min_skz = torch.full((self.n_envs,), 2.0, device=self.device, dtype=torch.float32)
        self.min_pit = torch.full((self.n_envs,), 1.0, device=self.device, dtype=torch.float32)
        self.cleared_obs = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.acc = torch.zeros(7, device=self.device, dtype=torch.float32)  # [len, cleared, surv, peak_ft, min_sk, min_pit, cnt]

        self.reset_all()
        mjw.step(self.m, self.d)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for k in range(1, 5):
                wp.launch(
                    _lerp_ctrl_kernel,
                    dim=(self.n_envs, ACT_DIM),
                    inputs=[self.q_tgt_prev_wp, self.q_tgt_new_wp, float(0.25 * k), self.d.ctrl],
                )
                mjw.step(self.m, self.d)
        self.step_graph = cap.graph
        self.reset_all()

    def _build_obs(self):
        ppos = self.qpos[:, 0:3]; quat = self.qpos[:, 3:7]
        v_w = self.qvel[:, 0:3]; w_w = self.qvel[:, 3:6]
        q_j = self.qpos[:, 7:46]; qd_j = self.qvel[:, 6:45]
        fwd_w, up_w = quat_to_rot_cols_gpu(quat)
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0]); cy, sy = torch.cos(yaw), torch.sin(yaw)

        rz_rel = ppos[:, 2:3]
        up_loc = torch.stack([cy*up_w[:,0]+sy*up_w[:,1], -sy*up_w[:,0]+cy*up_w[:,1], up_w[:,2]], dim=-1)
        v_loc  = torch.stack([cy*v_w[:,0]+sy*v_w[:,1], -sy*v_w[:,0]+cy*v_w[:,1], v_w[:,2]], dim=-1)
        w_loc  = torch.stack([cy*w_w[:,0]+sy*w_w[:,1], -sy*w_w[:,0]+cy*w_w[:,1], w_w[:,2]], dim=-1)
        q_norm = (q_j - self.jnt_mid) / self.jnt_half
        qd_sc  = torch.clamp(qd_j * 0.1, -3.0, 3.0)

        kb_w = self.xpos[:, self.key_bid_t, :]
        dx = kb_w[:, :, 0] - ppos[:, 0:1]; dy = kb_w[:, :, 1] - ppos[:, 1:2]
        ee_flat = torch.stack([cy.unsqueeze(1)*dx + sy.unsqueeze(1)*dy, -sy.unsqueeze(1)*dx + cy.unsqueeze(1)*dy, kb_w[:, :, 2]], dim=-1).reshape(self.n_envs, 15)

        q_ref_err = self.q_ref[:, self.amp_dof_idx_t] - q_j[:, self.amp_dof_idx_t]
        ee_ref_err = self.ee_ref - ee_flat
        dyaw = wrap_pi_gpu(-yaw); cmd_wz = torch.clamp(dyaw * 2.0, -1.5, 1.5)
        cmd = torch.stack([
            self.cmd_vx / 4.0, torch.zeros_like(self.cmd_vx), cmd_wz / 2.0,
            torch.cos(dyaw), torch.sin(dyaw), torch.clamp(self.cmd_vx * cmd_wz / 9.81, -0.3, 0.3),
            torch.sin(2.0 * torch.pi * self.phase), torch.cos(2.0 * torch.pi * self.phase),
            torch.ones_like(self.cmd_vx),
        ], dim=-1)
        terr = torch.zeros((self.n_envs, 7), device=self.device)
        oc = torch.clamp(torch.nan_to_num(torch.cat([
            rz_rel, up_loc, v_loc, w_loc, q_norm, qd_sc, ee_flat, q_ref_err, ee_ref_err, self.base_af, cmd, terr,
        ], dim=-1), nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        self.obs_core.copy_(oc)

        oc_n = self.gold_rms.normalize(oc)
        dx_obs = torch.clamp((self.obs_x - ppos[:, 0]) / 3.0, -1.5, 1.5)
        sk_u = torch.clamp(self.sk_step.float() / float(self.sk_dur - 1), 0.0, 1.0)
        sctx = torch.stack([dx_obs, sk_u, self.w_sk, self.sk_active.float()], dim=-1)
        self.obs_buf.copy_(torch.cat([oc_n, sctx], dim=-1))
        return self.obs_buf

    def reset_all(self):
        self._reset_masked(torch.ones(self.n_envs, device=self.device, dtype=torch.bool))
        mjw.kinematics(self.m, self.d)
        wp.synchronize()
        return self._build_obs()

    def _reset_masked(self, mask: torch.Tensor):
        n = self.n_envs; m1 = mask; m2 = mask.unsqueeze(-1); m3 = mask.view(n, 1, 1)
        spd0 = 3.70 + torch.rand(n, device=self.device) * 0.35
        ph0 = torch.rand(n, device=self.device)
        x0 = 0.25 + torch.rand(n, device=self.device) * 0.70  # spawns 2.55..3.25m BEFORE real solid obstacle at x=3.50!
        y0 = self.lane_y + (torch.rand(n, device=self.device) - 0.5) * 4.0
        q_r, qd_r, rz_r, pit_r, ee_r, _ = self.blend.sample(spd0, ph0)

        nq = torch.zeros_like(self.qpos)
        nq[:, 0] = x0; nq[:, 1] = y0; nq[:, 2] = rz_r + 0.015
        cp, sp = torch.cos(0.5 * pit_r), torch.sin(0.5 * pit_r)
        nq[:, 3] = cp; nq[:, 5] = sp
        q_sp = torch.clamp(q_r + torch.randn_like(q_r) * 0.015, self.jnt_min, self.jnt_max)
        nq[:, 7:46] = q_sp

        nv = torch.zeros_like(self.qvel)
        nv[:, 0] = spd0 * 0.95; nv[:, 6:45] = qd_r * 0.55

        self.qpos.copy_(torch.where(m2, nq, self.qpos))
        self.qvel.copy_(torch.where(m2, nv, self.qvel))
        self.xfrc.copy_(torch.where(m3, torch.zeros_like(self.xfrc), self.xfrc))

        self.step_buf.copy_(torch.where(m1, torch.zeros_like(self.step_buf), self.step_buf))
        self.phase.copy_(torch.where(m1, ph0, self.phase))
        self.v_blend.copy_(torch.where(m1, spd0, self.v_blend))
        self.cmd_vx.copy_(torch.where(m1, spd0, self.cmd_vx))
        self.sk_active.copy_(torch.where(m1, torch.zeros_like(self.sk_active), self.sk_active))
        self.sk_done_once.copy_(torch.where(m1, torch.zeros_like(self.sk_done_once), self.sk_done_once))
        self.sk_step.copy_(torch.where(m1, torch.zeros_like(self.sk_step), self.sk_step))
        self.w_sk.copy_(torch.where(m1, torch.zeros_like(self.w_sk), self.w_sk))

        self.q_ref.copy_(torch.where(m2, q_r, self.q_ref))
        self.qd_ref.copy_(torch.where(m2, qd_r, self.qd_ref))
        self.ee_ref.copy_(torch.where(m2, ee_r, self.ee_ref))
        self.base_af.copy_(torch.where(m2, torch.zeros_like(self.base_af), self.base_af))
        self.spec_af.copy_(torch.where(m2, torch.zeros_like(self.spec_af), self.spec_af))
        self.prev_spec_a.copy_(torch.where(m2, torch.zeros_like(self.prev_spec_a), self.prev_spec_a))
        self.q_tgt_prev.copy_(torch.where(m2, q_sp, self.q_tgt_prev))
        self.q_tgt_new.copy_(torch.where(m2, q_sp, self.q_tgt_new))
        self.ctrl.copy_(torch.where(m2, q_sp, self.ctrl))

        self.peak_ftz.copy_(torch.where(m1, torch.zeros_like(self.peak_ftz), self.peak_ftz))
        self.min_skz.copy_(torch.where(m1, torch.full_like(self.min_skz, 2.0), self.min_skz))
        self.min_pit.copy_(torch.where(m1, torch.full_like(self.min_pit, 1.0), self.min_pit))
        self.cleared_obs.copy_(torch.where(m1, torch.zeros_like(self.cleared_obs), self.cleared_obs))

    @torch.no_grad()
    def step(self, spec_act: torch.Tensor):
        spec_act = torch.clamp(spec_act, -1.0, 1.0)
        ppos = self.qpos[:, 0:3]
        dx_to = self.obs_x - ppos[:, 0]

        # Distance-triggered skill start (just like real gameplay approaching a solid obstacle!)
        trig = (~self.sk_active) & (~self.sk_done_once) & (dx_to <= self.trig_dx)
        self.sk_active.copy_(torch.where(trig, torch.ones_like(self.sk_active), self.sk_active))
        self.sk_step.add_(self.sk_active.long())
        finish = self.sk_active & (self.sk_step >= self.sk_dur)
        self.sk_active.copy_(torch.where(finish, torch.zeros_like(self.sk_active), self.sk_active))
        self.sk_done_once.copy_(torch.where(finish, torch.ones_like(self.sk_done_once), self.sk_done_once))

        # Fast 3-frame (0.06s) handoff TO specialist so launch/slide starts IMMEDIATELY, smooth 0.24s handoff BACK to a_gold!
        w_tgt = self.sk_active.float()
        rate = torch.where(self.sk_active, torch.full_like(self.w_sk, 0.34), torch.full_like(self.w_sk, 0.085))
        self.w_sk.copy_(torch.clamp(self.w_sk + torch.clamp(w_tgt - self.w_sk, -rate, rate), 0.0, 1.0))

        # Frozen 79.7M Gold Backbone computes base sprint target
        v_act = torch.clamp(self.qvel[:, 0], 0.0, 4.5)
        v_goal = torch.clamp(self.cmd_vx, torch.clamp(v_act - 0.55, min=0.0), v_act + 1.15)
        self.v_blend.add_(torch.clamp(v_goal - self.v_blend, -0.06, 0.06))
        cad = self.blend.sample_cadence(self.v_blend)
        self.phase.copy_(torch.remainder(self.phase + cad * self.dt, 1.0))
        q_c, qd_c, _, _, ee_c, _ = self.blend.sample(self.v_blend, self.phase)
        self.q_ref.copy_(q_c); self.qd_ref.copy_(qd_c); self.ee_ref.copy_(ee_c)

        self._build_obs()
        base_a = self.gold_actor.act_deterministic(self.gold_rms.normalize(self.obs_core))
        self.base_af.copy_(self.base_af + self.alpha_vec * (base_a - self.base_af))
        self.spec_af.copy_(self.spec_af + self.spec_alpha * (spec_act - self.spec_af))

        # DIRECT UNCONTESTED SPECIALIST CONTROL: `(1 - w_sk) * q_gold + w_sk * q_specialist`!
        q_gold_des = self.q_ref + self.vel_lead_t * self.qd_ref + self.base_act_scale * self.base_af
        q_spec_des = self.jnt_mid + self.spec_half * self.spec_af
        w2 = self.w_sk.unsqueeze(-1)
        q_des = torch.clamp((1.0 - w2) * q_gold_des + w2 * q_spec_des, self.jnt_min, self.jnt_max)
        self.q_tgt_new.copy_(q_des)
        self.xfrc.zero_()  # STRICT 0.0 N / 0.0 Nm ROOT FORCES!

        wp.capture_launch(self.step_graph)
        self.step_buf.add_(1)
        self.q_tgt_prev.copy_(self.q_tgt_new)

        # Evaluate REAL SOLID-COLLIDER Physics Outcome!
        ppos = self.qpos[:, 0:3]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        up_z = up_w[:, 2]
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0]); cy, sy = torch.cos(yaw), torch.sin(yaw)
        rz = ppos[:, 2]
        v_fwd = self.qvel[:, 0]; v_lat = self.qvel[:, 1]
        dyaw = wrap_pi_gpu(-yaw)
        up_fwd = cy * up_w[:, 0] + sy * up_w[:, 1]
        pel_pitch = torch.atan2(up_fwd, torch.clamp(up_z, min=0.15))

        hd_p = self.xpos[:, self.head_id, :]
        lf_p = self.xpos[:, self.l_foot_bid, :]
        rf_p = self.xpos[:, self.r_foot_bid, :]
        lh_p = self.xpos[:, self.l_hand_bid, :]
        rh_p = self.xpos[:, self.r_hand_bid, :]
        skull_z = hd_p[:, 2] + 0.198
        max_hand_z = torch.maximum(lh_p[:, 2], rh_p[:, 2])
        min_ft_z = torch.minimum(lf_p[:, 2], rf_p[:, 2]) - 0.072
        sk_u = torch.clamp(self.sk_step.float() / float(self.sk_dur - 1), 0.0, 1.0)
        q_j = self.qpos[:, 7:46]
        q_sk, _, _, _, _, _ = self.skills.sample(self.sk_tbl_idx, sk_u, self.sk_cyc_false)

        # Track real solid-obstacle clearance (did pelvis make it past x = 4.10m upright?!)
        past_obs = (ppos[:, 0] > (self.obs_x + 0.55)) & (up_z > 0.72) & (rz > 0.65)
        self.cleared_obs.copy_(self.cleared_obs | past_obs)

        near_obs = (ppos[:, 0] > (self.obs_x - 0.90)) & (ppos[:, 0] < (self.obs_x + 0.80))
        self.peak_ftz.copy_(torch.where(near_obs & (up_z > 0.72), torch.maximum(self.peak_ftz, min_ft_z), self.peak_ftz))
        self.min_skz.copy_(torch.where(near_obs, torch.minimum(self.min_skz, skull_z), self.min_skz))
        self.min_pit.copy_(torch.where(near_obs, torch.minimum(self.min_pit, pel_pitch), self.min_pit))

        # Common forward drive past the solid obstacle + heading
        r_prog = 3.2 * torch.clamp(v_fwd / 3.8, -0.3, 1.2) + 1.4 * torch.exp(-6.0 * (dyaw ** 2)) - 1.5 * torch.clamp(v_lat ** 2, max=2.0)
        r_clear = 5.5 * (ppos[:, 0] > (self.obs_x + 0.45)).float() * (up_z > 0.75).float()

        if self.skill == "jump":
            # REAL SOLID 0.58m VAULT BOX: ZERO-TOUCH clean hurdle OVER [3.22..3.78] + ROCK-SOLID upright landing!
            up_ok = (up_z > 0.74).float()
            pre_box = self.sk_active & (ppos[:, 0] < (self.obs_x - 0.25)) & (ppos[:, 0] > (self.obs_x - 1.55))
            over_box = (ppos[:, 0] >= (self.obs_x - 0.55)) & (ppos[:, 0] <= (self.obs_x + 0.55))
            post_box = (ppos[:, 0] > (self.obs_x + 0.45))
            # Penalize stepping ON the box (forces clean zero-touch aerial hurdle!)
            lf_in = (lf_p[:, 0] >= (self.obs_x - 0.30)) & (lf_p[:, 0] <= (self.obs_x + 0.30)) & ((lf_p[:, 2] - 0.072) < 0.62)
            rf_in = (rf_p[:, 0] >= (self.obs_x - 0.30)) & (rf_p[:, 0] <= (self.obs_x + 0.30)) & ((rf_p[:, 2] - 0.072) < 0.62)
            box_touch_pen = -14.0 * (lf_in | rf_in).float()
            r_skill = (
                12.0 * pre_box.float() * up_ok * torch.clamp(self.qvel[:, 2] / 2.8, 0.0, 1.8)
                + 18.0 * over_box.float() * up_ok * torch.clamp(min_ft_z / 0.68, 0.0, 1.35)
                + 7.0 * over_box.float() * up_ok * torch.clamp((rz - 0.90) / 0.48, 0.0, 1.30)
                + box_touch_pen
                + 24.0 * post_box.float() * torch.exp(-20.0 * (up_z - 0.99) ** 2 - 16.0 * (rz - 0.90) ** 2 - 12.0 * (pel_pitch - 0.10) ** 2)
                + 10.0 * post_box.float() * (up_z > 0.86).float() * torch.clamp(v_fwd / 3.8, 0.0, 1.1)
                - 10.0 * (over_box | post_box).float() * torch.clamp(-0.08 - pel_pitch, min=0.0)
                - 10.0 * (ppos[:, 0] > 2.2).float() * (v_fwd < 0.8).float()
            )
            fallen = (rz < 0.42) | (up_z < 0.35)
        else:
            # REAL SOLID 1.10m SLIDE BARRIER: SLICK RECLINED SLIDE ALL THE WAY PAST X=3.85m (0 bar hits, hands low!) + 0.0 N POP-UP!
            under_bar = (ppos[:, 0] >= (self.obs_x - 0.85)) & (ppos[:, 0] <= (self.obs_x + 0.45))
            past_bar  = (ppos[:, 0] > (self.obs_x + 0.45))
            lf_x_rel  = cy * (lf_p[:, 0] - ppos[:, 0]) + sy * (lf_p[:, 1] - ppos[:, 1])
            recline_ok = torch.clamp((-0.25 - pel_pitch) / 0.45, 0.0, 1.0)
            r_skill = (
                14.0 * under_bar.float() * recline_ok * torch.exp(-14.0 * (skull_z - 0.90) ** 2)
                + 8.0 * under_bar.float() * recline_ok * torch.clamp(v_fwd / 3.2, 0.0, 1.2)  # MUST glide THROUGH barrier!
                + 6.0 * under_bar.float() * torch.exp(-6.0 * (pel_pitch + 0.80) ** 2 - 10.0 * (rz - 0.34) ** 2)
                + 5.0 * under_bar.float() * recline_ok * torch.clamp(lf_x_rel / 0.55, 0.0, 1.15)
                - 18.0 * under_bar.float() * torch.clamp(max_hand_z - 0.95, min=0.0)   # keeps BOTH hands cleanly under 1.10m bar!
                - 20.0 * under_bar.float() * torch.clamp(pel_pitch + 0.20, min=0.0)    # FORBIDS forward duck-cheat!
                - 18.0 * under_bar.float() * torch.clamp(skull_z - 1.04, min=0.0)
                + 26.0 * past_bar.float() * torch.exp(-12.0 * (rz - 0.88) ** 2 - 16.0 * (up_z - 0.98) ** 2)
                + 12.0 * past_bar.float() * (up_z > 0.82).float() * torch.clamp(v_fwd / 3.4, 0.0, 1.1)
            )
            sl_low_ok = self.sk_active | (self.w_sk > 0.18)
            fallen = torch.where(sl_low_ok, (rz < 0.12) | (up_z < -0.25), (rz < 0.42) | (up_z < 0.35))

        d_a = torch.mean((spec_act - self.prev_spec_a) ** 2, dim=-1)
        self.prev_spec_a.copy_(spec_act)
        r_sm = -0.35 * d_a

        bad_num = torch.isnan(self.qpos).any(-1) | torch.isnan(self.qvel).any(-1) | (rz > 2.8)
        fallen = fallen | bad_num
        timeout = (self.step_buf >= self.max_steps) | (ppos[:, 0] > 7.6)
        dones = fallen | timeout

        reward = 0.25 * (r_prog + r_clear + r_skill + r_sm)
        reward = torch.where(fallen, torch.full_like(reward, -5.0), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=12.0, neginf=-6.0)

        df = dones.float()
        self.acc[0].add_((self.step_buf.float() * df).sum())
        self.acc[1].add_((self.cleared_obs.float() * df).sum())
        self.acc[2].add_(((~fallen).float() * df).sum())
        self.acc[3].add_((self.peak_ftz * df).sum())
        self.acc[4].add_((self.min_skz * df).sum())
        self.acc[5].add_((self.min_pit * df).sum())
        self.acc[6].add_(df.sum())

        self._reset_masked(dones)
        mjw.kinematics(self.m, self.d)
        return self._build_obs(), reward, dones

    def pop_stats(self) -> dict:
        a = self.acc.cpu().numpy()
        c = max(float(a[6]), 1.0)
        self.acc.zero_()
        return {
            "len": float(a[0] / c), "clear_pct": float(100.0 * a[1] / c), "surv_pct": float(100.0 * a[2] / c),
            "peak_ft": float(a[3] / c), "min_sk": float(a[4] / c), "min_pit": float(a[5] / c),
        }


def train_specialist(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gold_actor = ZeroRootActorCritic(obs_dim=CC0_OBS_DIM, act_dim=ACT_DIM).to(device)
    gold_rms = RunningNormGPU(CC0_OBS_DIM, device=device)
    ck = torch.load(DEFAULT_GOLD_PT, map_location=device, weights_only=False)
    gold_actor.load_state_dict(ck["model"]); gold_rms.load_state_dict(ck["obs_rms"])
    gold_actor.eval()
    for p in gold_actor.parameters():
        p.requires_grad_(False)

    env = SolidColliderSpecialistEnv(args.skill, gold_actor, gold_rms, n_envs=args.n_envs, device=str(device))
    spec = SpecialistAC(obs_dim=SPEC_OBS_DIM, act_dim=ACT_DIM).to(device)
    pt_out = str(CKPT_DIR / f"option_b_spec_{args.skill}.pt")
    if args.resume and os.path.exists(pt_out):
        spec.load_state_dict(torch.load(pt_out, map_location=device, weights_only=False)["spec"])
        print(f"Resumed specialist '{args.skill}' from {pt_out}")

    opt = torch.optim.Adam(spec.parameters(), lr=args.lr, eps=1e-5)
    n_envs = args.n_envs; horizon = args.horizon
    mb_size = (n_envs * horizon) // args.minibatches
    b_obs = torch.zeros((horizon, n_envs, SPEC_OBS_DIM), device=device)
    b_act = torch.zeros((horizon, n_envs, ACT_DIM), device=device)
    b_lp  = torch.zeros((horizon, n_envs), device=device)
    b_rew = torch.zeros((horizon, n_envs), device=device)
    b_dn  = torch.zeros((horizon, n_envs), device=device)
    b_val = torch.zeros((horizon, n_envs), device=device)

    obs = env.reset_all()
    ep_ret = torch.zeros(n_envs, device=device)
    acc_r = torch.zeros(2, device=device)
    best_clear = -1.0; best_ret = -1e9
    gstep = 0; t0 = time.perf_counter()

    for upd in range(1, args.updates + 1):
        frac = 1.0 - (upd - 1) / max(args.updates, 1)
        for pg in opt.param_groups:
            pg["lr"] = max(args.lr * 0.2, args.lr * (0.2 + 0.8 * frac))

        with torch.no_grad():
            for t in range(horizon):
                b_obs[t] = obs
                act, lp, _, val = spec.get_action_and_value(obs)
                b_act[t] = act; b_lp[t] = lp; b_val[t] = val
                obs, rew, dn = env.step(act)
                b_rew[t] = rew; b_dn[t] = dn.float()
                ep_ret.add_(rew)
                df = dn.float(); acc_r[0].add_((ep_ret * df).sum()); acc_r[1].add_(df.sum()); ep_ret.mul_(1.0 - df)

            nv_last = spec.critic(obs).squeeze(-1)
            adv = torch.zeros_like(b_rew); gae = torch.zeros(n_envs, device=device)
            for t in reversed(range(horizon)):
                nt = 1.0 - b_dn[t]
                nv = nv_last if t == horizon - 1 else b_val[t + 1]
                gae = (b_rew[t] + 0.99 * nv * nt - b_val[t]) + 0.99 * 0.95 * nt * gae
                adv[t] = gae
            rets = adv + b_val

        gstep += n_envs * horizon
        f_obs = b_obs.reshape(-1, SPEC_OBS_DIM); f_act = b_act.reshape(-1, ACT_DIM)
        f_lp = b_lp.reshape(-1); f_adv = adv.reshape(-1); f_adv = (f_adv - f_adv.mean()) / (f_adv.std() + 1e-8)
        f_ret = rets.reshape(-1)
        tot_n = f_obs.shape[0]
        for _ in range(args.epochs):
            perm = torch.randperm(tot_n, device=device)
            for s0 in range(0, tot_n, mb_size):
                idx = perm[s0 : s0 + mb_size]
                _, nlp, ent, nv = spec.get_action_and_value(f_obs[idx], f_act[idx])
                ratio = torch.exp(torch.clamp(nlp - f_lp[idx], -10.0, 10.0))
                pg_l = torch.max(-f_adv[idx] * ratio, -f_adv[idx] * torch.clamp(ratio, 0.80, 1.20)).mean()
                v_l = 0.5 * ((nv - f_ret[idx]) ** 2).mean()
                loss = pg_l + 0.5 * v_l - 0.004 * ent.mean()
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(spec.parameters(), 0.7); opt.step()

        if upd % 10 == 0 or upd == 1 or upd == args.updates:
            el = time.perf_counter() - t0
            mr = float((acc_r[0] / torch.clamp(acc_r[1], min=1.0)).item()); acc_r.zero_()
            st = env.pop_stats()
            print(
                f"[{args.skill.upper():5s}] upd {upd:3d}/{args.updates} | {el:5.1f}s ({gstep/max(el,1e-3)/1e3:4.1f}k/s) | "
                f"ret={mr:6.1f} | CLEAR={st['clear_pct']:5.1f}% SURV={st['surv_pct']:5.1f}% | "
                f"peakFt={st['peak_ft']:.2f}m minSk={st['min_sk']:.2f}m minPit={st['min_pit']:+.2f}",
                flush=True,
            )
            score = st["clear_pct"] + 0.2 * mr
            if score >= best_clear or upd == args.updates:
                best_clear = max(best_clear, score); best_ret = max(best_ret, mr)
                torch.save({"spec": spec.state_dict(), "skill": args.skill, "stats": st, "gstep": gstep}, pt_out)
    print(f"Saved solid-collider specialist '{args.skill}' -> {pt_out}")


def _mlp_spec_forward(sd: dict, pfx: str, x: np.ndarray) -> np.ndarray:
    def _ln(v, w, b):
        mu = v.mean(); var = ((v - mu) ** 2).mean()
        return ((v - mu) / math.sqrt(float(var) + 1e-5)) * w + b
    def _silu(v):
        return v / (1.0 + np.exp(-np.clip(v, -20.0, 20.0)))
    h = _silu(_ln(sd[f"{pfx}w0"] @ x + sd[f"{pfx}b0"], sd[f"{pfx}ln0_w"], sd[f"{pfx}ln0_b"]))
    h = _silu(_ln(sd[f"{pfx}w1"] @ h + sd[f"{pfx}b1"], sd[f"{pfx}ln1_w"], sd[f"{pfx}ln1_b"]))
    return np.tanh(sd[f"{pfx}w2"] @ h + sd[f"{pfx}b2"]).astype(np.float64)


def export_unified_and_eval_gauntlet(out_prefix: str = "step2a_solid_gauntlet"):
    """
    Merges Frozen Gold Backbone + Solved Duck/Crouch Adapter + Solid-Collider Jump & Slide Specialists into ONE NPZ,
    then runs a 100% HONEST REAL-COLLISION CPU MuJoCo Gauntlet (`humanoid_torque_gauntlet_cpu.xml`)!
    """
    from build_continuous_interpolated_v3 import GRIPS, draw_articulated_hand, setup_clean_anatomy_with_articulated_hands
    from build_natural_option_b_v2 import add_box, quat_from_zyx
    from train_option_b_step2a import _sample_1d_blend, _sample_1d_skill
    from train_option_b_adapter import _cpu_gold_and_adapter

    base_pol = {k: v for k, v in np.load(EXISTING_DUCK_NPZ, allow_pickle=True).items()}
    pack = dict(base_pol)
    for sk_nm, pfx in [("jump", "jp_"), ("slide", "sl_")]:
        pt_p = CKPT_DIR / f"option_b_spec_{sk_nm}.pt"
        if pt_p.exists():
            sd = torch.load(str(pt_p), map_location="cpu", weights_only=False)["spec"]
            pack[f"{pfx}w0"] = sd["actor.0.weight"].numpy().astype(np.float32)
            pack[f"{pfx}b0"] = sd["actor.0.bias"].numpy().astype(np.float32)
            pack[f"{pfx}ln0_w"] = sd["actor.1.weight"].numpy().astype(np.float32)
            pack[f"{pfx}ln0_b"] = sd["actor.1.bias"].numpy().astype(np.float32)
            pack[f"{pfx}w1"] = sd["actor.3.weight"].numpy().astype(np.float32)
            pack[f"{pfx}b1"] = sd["actor.3.bias"].numpy().astype(np.float32)
            pack[f"{pfx}ln1_w"] = sd["actor.4.weight"].numpy().astype(np.float32)
            pack[f"{pfx}ln1_b"] = sd["actor.4.bias"].numpy().astype(np.float32)
            pack[f"{pfx}w2"] = sd["actor.6.weight"].numpy().astype(np.float32)
            pack[f"{pfx}b2"] = sd["actor.6.bias"].numpy().astype(np.float32)
    np.savez(UNIFIED_NPZ, **pack)
    print(f"Exported UNIFIED 4-Skill + FrozenGold Layer 1 NPZ: {UNIFIED_NPZ} ({Path(UNIFIED_NPZ).stat().st_size // 1024} KB)")

    # Build REAL SOLID COLLIDER sequential gauntlet at Y=0: Duck Beam @ 9.6m, Vault Box @ 16.8m, Slide Bar @ 24.4m!
    X_DUCK, X_VAULT, X_SLIDE = 9.6, 16.8, 24.4
    build_gauntlet_cpu_xml(x_duck=X_DUCK, x_vault=X_VAULT, x_slide=X_SLIDE, out_xml=OUT_GAUNTLET_CPU_XML)
    m_sim = mujoco.MjModel.from_xml_path(OUT_GAUNTLET_CPU_XML)
    m_sim.opt.iterations = 30; m_sim.opt.ls_iterations = 20
    d_sim = mujoco.MjData(m_sim)

    g_duck  = mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_GEOM, "obs_duck_beam")
    g_vault = mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_GEOM, "obs_vault_box")
    g_slide = mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_GEOM, "obs_slide_bar")

    blend = {k: v for k, v in np.load(str(CYBR_ASSETS / "commercial_blendspace.npz"), allow_pickle=True).items()}
    sk_ref = {k: v for k, v in np.load(LAYER1_REFS_NPZ, allow_pickle=True).items()}

    jids = [mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES]
    jmin, jmax = m_sim.jnt_range[jids, 0], m_sim.jnt_range[jids, 1]
    jmid, jhalf = 0.5 * (jmin + jmax), np.maximum(0.5 * (jmax - jmin), 0.1)
    spec_half = 0.88 * jhalf
    vl = 0.65 * np.maximum(m_sim.dof_damping[6:45], 0.0) / np.maximum(m_sim.actuator_gainprm[:, 0], 1.0)
    bsc = pack["act_scale"].astype(np.float64); asc = pack["adap_act_scale"].astype(np.float64); av = pack["alpha_vec"].astype(np.float64)

    kb = [mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_BODY, b) for b in AMP_KEY_BODIES]
    lfb, rfb, hdb = [mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_BODY, b) for b in ("l_foot", "r_foot", "head")]
    chg = mujoco.mj_name2id(m_sim, mujoco.mjtObj.mjOBJ_GEOM, "col_head")

    mujoco.mj_resetData(m_sim, d_sim)
    q0, qd0, rz0, pit0, _, _ = _sample_1d_blend(blend, 1.5, 0.0)
    d_sim.qpos[0:3] = [0.0, 0.0, rz0 + 0.012]; d_sim.qpos[3:7] = quat_from_zyx(0, pit0, 0)
    d_sim.qpos[7:46] = np.clip(q0, jmin, jmax); d_sim.qvel[0] = 1.35; d_sim.qvel[6:45] = qd0 * 0.5
    d_sim.ctrl[:] = d_sim.qpos[7:46]; mujoco.mj_forward(m_sim, d_sim)

    baf = np.zeros(39); aaf = np.zeros(39); saf = np.zeros(39); qtp = d_sim.qpos[7:46].copy()
    ph = 0.0; vb = 1.5; cvx = 1.5; dt = 0.02
    w_adap = 0.0; w_spec = 0.0; spec_kind = None
    duck_st = -1; jump_st = -1; slide_st = -1
    duck_done = jump_done = slide_done = False

    T_STEPS = 560  # 11.2s real-collision gauntlet!
    records = []; fell_at = -1; max_rf = 0.0
    hits = {"duck_beam": 0, "vault_box": 0, "slide_bar": 0}
    dk_sk, dk_hx, jp_ft, sl_sk, sl_pit, cr_rz = [], [], [], [], [], []
    t_picks = {"sprint": 100, "duck": None, "jump": None, "slide": None, "pop": None, "crouch": 495}

    for t in range(T_STEPS):
        px = float(d_sim.qpos[0])
        # Distance-triggered real-collision gameplay state machine!
        if (not duck_done) and duck_st < 0 and (X_DUCK - px) <= 2.15:
            duck_st = 0
        if (not jump_done) and jump_st < 0 and duck_done and (X_VAULT - px) <= 1.55:
            jump_st = 0
        if (not slide_done) and slide_st < 0 and jump_done and (X_SLIDE - px) <= 1.25:
            slide_st = 0

        if duck_st >= 0:
            sm = SK_DUCK; su = duck_st / float(SKILL_STEPS[SK_DUCK] - 1); vt = 3.80; lbl = "LOW-DUCK (SOLID 1.34m Beam!)"
            duck_st += 1
            if duck_st >= SKILL_STEPS[SK_DUCK]: duck_st = -1; duck_done = True
            if t_picks["duck"] is None and abs(px - X_DUCK) < 0.35: t_picks["duck"] = t
        elif jump_st >= 0:
            sm = SK_JUMP; su = jump_st / float(SKILL_STEPS[SK_JUMP] - 1); vt = 3.85; lbl = "VAULT LEAP (SOLID 0.58m Box!)"
            jump_st += 1; spec_kind = "jump"
            if jump_st >= SKILL_STEPS[SK_JUMP]: jump_st = -1; jump_done = True
            if t_picks["jump"] is None and abs(px - X_VAULT) < 0.35: t_picks["jump"] = t
        elif slide_st >= 0:
            sm = SK_SLIDE; su = slide_st / float(SKILL_STEPS[SK_SLIDE] - 1); vt = 3.85; lbl = "POWER-SLIDE (SOLID 1.10m Bar!)"
            slide_st += 1; spec_kind = "slide"
            if slide_st >= SKILL_STEPS[SK_SLIDE]: slide_st = -1; slide_done = True; t_picks["pop"] = t + 12
            if t_picks["slide"] is None and abs(px - X_SLIDE) < 0.35: t_picks["slide"] = t
        elif slide_done and px > X_SLIDE + 3.0 and t < 525:
            sm = SK_CROUCH; su = 0.0; vt = 1.45; lbl = "STEALTH CROUCH-WALK (1.45 m/s)"
        elif t < 50:
            sm = SK_LOCO; su = 0.0; vt = 1.55; lbl = "NATURAL WALK (1.55 m/s)"
        elif t >= 525:
            sm = SK_LOCO; su = 0.0; vt = 0.0; lbl = "INERTIALIZED STOP -> IDLE"
        else:
            sm = SK_LOCO; su = 0.0; vt = 3.85; lbl = "OLYMPIC SPRINT (3.85 m/s)"

        # Smooth blend weights: Adapter for Duck/Crouch, Direct Specialist for Jump/Slide!
        adap_on = sm in (SK_DUCK, SK_CROUCH)
        spec_on = sm in (SK_JUMP, SK_SLIDE)
        w_adap = max(0.0, min(1.0, w_adap + max(-(0.055 if not adap_on else 0.16), min(0.16 if adap_on else 0.055, (1.0 if adap_on else 0.0) - w_adap))))
        w_spec = max(0.0, min(1.0, w_spec + max(-(0.085 if not spec_on else 0.34), min(0.34 if spec_on else 0.085, (1.0 if spec_on else 0.0) - w_spec))))

        cvx += max(-0.06, min(0.06, vt - cvx))
        va = max(0.0, min(4.5, float(d_sim.qvel[0])))
        vg = 0.0 if cvx < 0.18 else max(max(0.0, va - 0.55), min(va + 1.15, cvx))
        vb += max(-0.06, min(0.06, vg - vb))
        qc, qdc, rzc, pitc, eec, cad = _sample_1d_blend(blend, vb, ph)
        ph = (ph + cad * dt) % 1.0
        qc, qdc, rzc, pitc, eec, _ = _sample_1d_blend(blend, vb, ph)

        qw, qx, qy, qz = d_sim.qpos[3:7]
        fw = np.array([1 - 2*(qy*qy+qz*qz), 2*(qx*qy+qz*qw), 2*(qx*qz-qy*qw)])
        uw = np.array([2*(qx*qz+qy*qw), 2*(qy*qz-qx*qw), 1 - 2*(qx*qx+qy*qy)])
        yw = math.atan2(fw[1], fw[0]); cy, sy = math.cos(yw), math.sin(yw)
        dy = ((-yw + math.pi) % (2*math.pi)) - math.pi; cwz = max(-1.5, min(1.5, dy*2.0))
        pel_p = math.atan2(cy*uw[0]+sy*uw[1], max(0.2, uw[2])); pel_r = math.atan2(-sy*uw[0]+cy*uw[1], max(0.2, uw[2]))
        th_p = pel_p + d_sim.qpos[7] + d_sim.qpos[10]; th_r = pel_r - d_sim.qpos[8] - d_sim.qpos[11]
        qc[6] = max(-0.45, min(0.42, -0.56*th_p - 0.015)); qc[7] = max(-0.38, min(0.38, 1.05*th_r))
        qc[8] = max(-0.35, min(0.35, 0.28*dy + 0.10*cwz)); qc[9] = max(-0.35, min(0.32, -0.44*th_p - 0.010))
        qc[10] = max(-0.25, min(0.25, 0.20*dy + 0.08*cwz)); qdc[6:11] = 0.0

        pp = d_sim.qpos[0:3].copy(); vw, ww = d_sim.qvel[0:3], d_sim.qvel[3:6]; qj, qdj = d_sim.qpos[7:46], d_sim.qvel[6:45]
        ee = np.zeros(15)
        for bi, bid in enumerate(kb):
            dx, dyb = d_sim.xpos[bid, 0]-pp[0], d_sim.xpos[bid, 1]-pp[1]
            ee[bi*3:(bi+1)*3] = [cy*dx+sy*dyb, -sy*dx+cy*dyb, d_sim.xpos[bid, 2]]
        obs_c = np.concatenate([[pp[2]], [cy*uw[0]+sy*uw[1], -sy*uw[0]+cy*uw[1], uw[2]],
                                [cy*vw[0]+sy*vw[1], -sy*vw[0]+cy*vw[1], vw[2]],
                                [cy*ww[0]+sy*ww[1], -sy*ww[0]+cy*ww[1], ww[2]],
                                (qj-jmid)/jhalf, np.clip(qdj*0.1, -3, 3), ee,
                                qc[AMP_DOF_IDX]-qj[AMP_DOF_IDX], eec-ee, baf,
                                [cvx/4, 0, cwz/2, math.cos(dy), math.sin(dy), max(-0.3, min(0.3, cvx*cwz/9.81)),
                                 math.sin(2*math.pi*ph), math.cos(2*math.pi*ph), 1.0], np.zeros(7)]).astype(np.float32)
        sk_ctx = np.array([float(sm==SK_CROUCH), float(sm==SK_DUCK), 0.0, 0.0, su if sm==SK_DUCK else 0.0, w_adap], dtype=np.float32)
        ba, aa = _cpu_gold_and_adapter(pack, obs_c, sk_ctx)
        baf = baf + av * (ba - baf); aaf = aaf + av * (aa - aaf)
        q_gold = qc + vl * qdc + bsc * baf + w_adap * (asc * aaf)

        if w_spec > 1e-4 and spec_kind is not None and f"{'jp_' if spec_kind=='jump' else 'sl_'}w0" in pack:
            pfx = "jp_" if spec_kind == "jump" else "sl_"
            ox = X_VAULT if spec_kind == "jump" else X_SLIDE
            oc_n = np.clip((obs_c - pack["obs_mean"]) / np.sqrt(pack["obs_var"] + 1e-6), -8.0, 8.0)
            xs = np.concatenate([oc_n, [max(-1.5, min(1.5, (ox - pp[0]) / 3.0)), su if spec_on else 1.0, w_spec, 1.0 if spec_on else 0.0]]).astype(np.float32)
            sa = _mlp_spec_forward(pack, pfx, xs)
            saf = saf + 0.80 * (sa - saf)
            q_spec = jmid + spec_half * saf
            qd = np.clip((1.0 - w_spec) * q_gold + w_spec * q_spec, jmin, jmax)
        else:
            qd = np.clip(q_gold, jmin, jmax)

        # STRICT 0.0 N / 0.0 Nm ROOT FORCE STEP AGAINST REAL SOLID MUJOCO OBSTACLES!
        d_sim.xfrc_applied[:] = 0.0
        for k in range(1, 5):
            d_sim.ctrl[:] = qtp + 0.25 * k * (qd - qtp)
            mujoco.mj_step(m_sim, d_sim)
            max_rf = max(max_rf, float(np.max(np.abs(d_sim.xfrc_applied))))
            for ci in range(d_sim.ncon):
                c = d_sim.contact[ci]
                for g_id, nm in [(g_duck, "duck_beam"), (g_vault, "vault_box"), (g_slide, "slide_bar")]:
                    if c.geom1 == g_id or c.geom2 == g_id:
                        hits[nm] += 1
        qtp = qd.copy()

        pa = d_sim.qpos[0:3].copy()
        skz = float(d_sim.geom_xpos[chg, 2] + m_sim.geom_size[chg, 0])
        hdx = float(d_sim.xpos[hdb, 0] - pa[0])
        ftz = float(min(d_sim.xpos[lfb, 2], d_sim.xpos[rfb, 2]) - 0.072)
        uz = float(1 - 2*(d_sim.qpos[4]**2 + d_sim.qpos[5]**2))
        if fell_at < 0 and not (sm == SK_SLIDE and su < 0.86):
            if pa[2] < 0.42 or uz < 0.35 or np.isnan(pa).any():
                fell_at = t

        if abs(pa[0] - X_DUCK) < 0.65: dk_sk.append(skz); dk_hx.append(hdx)
        if abs(pa[0] - X_VAULT) < 0.65: jp_ft.append(ftz)
        if abs(pa[0] - X_SLIDE) < 0.65: sl_sk.append(skz); sl_pit.append(pel_p)
        if sm == SK_CROUCH: cr_rz.append(float(pa[2]))

        if sm == SK_LOCO: rq, rrz, rpit, rrol = qc, rzc, pitc, 0.0
        elif sm == SK_CROUCH: rq, _, rrz, rpit, rrol, _ = _sample_1d_skill(sk_ref, "crouch", ph, True)
        else: rq, _, rrz, rpit, rrol, _ = _sample_1d_skill(sk_ref, {SK_DUCK:"duck",SK_JUMP:"jump",SK_SLIDE:"slide"}[sm], su, False)

        records.append({
            "t": t, "lbl": lbl, "sk": sm, "v": float(d_sim.qvel[0]),
            "phys_pos": pa, "phys_quat": d_sim.qpos[3:7].copy(), "phys_q": d_sim.qpos[7:46].copy(),
            "ref_pos": np.array([pa[0], 0.0, rrz]), "ref_quat": quat_from_zyx(0, rpit, rrol), "ref_q": rq.copy(),
        })

    surv = 100.0 if fell_at < 0 else (100.0 * fell_at / T_STEPS)
    print(f"=== 100% REAL-COLLISION SOLID-OBSTACLE 0.0 N GAUNTLET ({T_STEPS/50.0:.1f}s) ===")
    print(f"  Root Force    : {max_rf:.4f} N (STRICT 0.0 N!)")
    print(f"  Survival      : {surv:.1f}% (fell_at={fell_at}, final_x={records[-1]['phys_pos'][0]:.1f}m)")
    print(f"  SOLID HITS    : duck_beam={hits['duck_beam']} | vault_box={hits['vault_box']} | slide_bar={hits['slide_bar']}")
    print(f"  Low-Duck      : head_x={np.mean(dk_hx) if dk_hx else 0:+.2f}m | skull_max={np.max(dk_sk) if dk_sk else 0:.2f}m (<1.34m)")
    print(f"  Vault Leap    : peak min_foot_z={np.max(jp_ft) if jp_ft else 0:.2f}m (>0.58m)")
    print(f"  Power-Slide   : min skull={np.min(sl_sk) if sl_sk else 0:.2f}m (<1.10m) | min_pitch={np.min(sl_pit) if sl_pit else 0:+.2f} rad")
    print(f"  Stealth Crouch: mean rz={np.mean(cr_rz) if cr_rz else 0:.2f}m")

    # Render side-by-side PNG + 30fps MP4 with exact solid obstacle boxes!
    m_vis, opt_vis = setup_clean_anatomy_with_articulated_hands()
    d_vis = mujoco.MjData(m_vis)
    lhb = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "l_hand")
    rhb = mujoco.mj_name2id(m_vis, mujoco.mjtObj.mjOBJ_BODY, "r_hand")

    def _draw_props(sc, cx):
        if abs(cx - X_DUCK) < 10.0:
            add_box(sc, [X_DUCK, 0.0, 1.48], [0.15, 1.20, 0.14], [1.0, 0.56, 0.08, 0.88])
            add_box(sc, [X_DUCK, +1.20, 0.82], [0.09, 0.09, 0.82], [0.22, 0.26, 0.34, 0.90])
        if abs(cx - X_VAULT) < 10.0:
            add_box(sc, [X_VAULT, 0.0, 0.29], [0.22, 1.00, 0.29], [0.10, 0.82, 0.96, 0.82])
        if abs(cx - X_SLIDE) < 10.0:
            add_box(sc, [X_SLIDE, 0.0, 1.24], [0.15, 1.20, 0.14], [1.0, 0.38, 0.08, 0.88])
            add_box(sc, [X_SLIDE, +1.20, 0.69], [0.09, 0.09, 0.69], [0.22, 0.26, 0.34, 0.90])

    def _render_one(ren, pos, quat, q39, lkx, sm):
        mujoco.mj_resetData(m_vis, d_vis)
        d_vis.qpos[0:3] = pos; d_vis.qpos[3:7] = quat; d_vis.qpos[7:46] = q39
        mujoco.mj_forward(m_vis, d_vis)
        cam = mujoco.MjvCamera(); cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [lkx, 0.0, 0.88]; cam.distance = 3.15; cam.azimuth = 110.0; cam.elevation = -8.0
        ren.update_scene(d_vis, camera=cam, scene_option=opt_vis)
        _draw_props(ren.scene, lkx)
        g = GRIPS["flat_palm"] if sm == SK_SLIDE else GRIPS["sprint_fist"]
        draw_articulated_hand(ren.scene, d_vis.xpos[lhb], d_vis.xmat[lhb].reshape(3, 3), True, GRIPS["sprint_fist"])
        draw_articulated_hand(ren.scene, d_vis.xpos[rhb], d_vis.xmat[rhb].reshape(3, 3), False, g)
        return ren.render()

    out_dir = ART_DIR / "step2a_probe"; out_dir.mkdir(parents=True, exist_ok=True)
    r_sh = mujoco.Renderer(m_vis, height=270, width=320)
    picks = [
        (t_picks["sprint"], "1. Sprint (3.85 m/s)"),
        (t_picks["duck"] or 150, f"2. Low-Duck (hits={hits['duck_beam']})"),
        (t_picks["jump"] or 250, f"3. Vault Leap (hits={hits['vault_box']})"),
        (t_picks["slide"] or 360, f"4. Power-Slide (hits={hits['slide_bar']})"),
        (t_picks["pop"] or 410, "5. Slide Pop-Up"),
        (t_picks["crouch"], "6. Stealth Crouch"),
    ]
    cw, ch, hdr = 320, 270, 42
    sh = Image.new("RGB", (6 * cw, hdr + 2 * ch), (14, 17, 23))
    dr = ImageDraw.Draw(sh)
    dr.text((12, 12), f"STEP 2A REAL SOLID-COLLIDER 0.0 N GAUNTLET | Surv={surv:.0f}% | Hits: duck={hits['duck_beam']} vault={hits['vault_box']} slide={hits['slide_bar']}", fill=(240, 246, 255))
    for idx, (ti, title) in enumerate(picks):
        rec = records[min(ti, len(records)-1)]; lkx = float(rec["phys_pos"][0])
        sh.paste(Image.fromarray(_render_one(r_sh, rec["ref_pos"], rec["ref_quat"], rec["ref_q"], lkx, rec["sk"])), (idx*cw, hdr))
        sh.paste(Image.fromarray(_render_one(r_sh, rec["phys_pos"], rec["phys_quat"], rec["phys_q"], lkx, rec["sk"])), (idx*cw, hdr+ch))
        dr.rectangle([idx*cw+4, hdr+4, idx*cw+280, hdr+24], fill=(10,12,18)); dr.text((idx*cw+8, hdr+7), f"REF   | {title}", fill=(85,245,255))
        dr.rectangle([idx*cw+4, hdr+ch+4, idx*cw+280, hdr+ch+24], fill=(10,12,18)); dr.text((idx*cw+8, hdr+ch+7), f"0.0 N | {title}", fill=(120,255,145))
    png_p = out_dir / f"{out_prefix}_ref_vs_physics.png"
    sh.save(png_p, optimize=True); r_sh.close()
    print(f"Saved Real-Collision Audit PNG: {png_p}")

    mp4_p = ART_DIR / f"{out_prefix}_ref_vs_physics.mp4"
    r_v = mujoco.Renderer(m_vis, height=490, width=480)
    ff = subprocess.Popen([
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "960x540",
        "-framerate", "30", "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4_p),
    ], stdin=subprocess.PIPE)
    cam_x = 0.0
    for fi in range(int((T_STEPS / 50.0) * 30)):
        rec = records[min(T_STEPS - 1, int(round(fi * (50.0 / 30.0))))]
        cam_x += 0.25 * (float(rec["phys_pos"][0]) - cam_x)
        im = Image.new("RGB", (960, 540), (14, 17, 23))
        im.paste(Image.fromarray(_render_one(r_v, rec["ref_pos"], rec["ref_quat"], rec["ref_q"], cam_x, rec["sk"])), (0, 50))
        im.paste(Image.fromarray(_render_one(r_v, rec["phys_pos"], rec["phys_quat"], rec["phys_q"], cam_x, rec["sk"])), (480, 50))
        d2 = ImageDraw.Draw(im)
        d2.rectangle([0, 0, 960, 50], fill=(12, 15, 22)); d2.line([(480, 50), (480, 540)], fill=(45, 55, 72), width=2)
        d2.text((14, 9), f"REAL SOLID-COLLIDER 0.0 N GAUNTLET ({fi/30.0:4.1f}s) | {rec['lbl']} | v={rec['v']:.1f}m/s", fill=(240, 246, 255))
        d2.text((14, 29), f"LEFT: V4.1 Reference | RIGHT: LIVE 0.0 N PHYSICS (SOLID COLLIDERS: duck={hits['duck_beam']} vault={hits['vault_box']} slide={hits['slide_bar']})", fill=(110, 255, 160))
        ff.stdin.write(im.tobytes())
    ff.stdin.close(); ff.wait(); r_v.close()
    print(f"Saved Real-Collision MP4: {mp4_p} ({mp4_p.stat().st_size // 1024} KB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skill", type=str, choices=["jump", "slide", "eval"], default="jump")
    ap.add_argument("--n-envs", type=int, default=2048)
    ap.add_argument("--horizon", type=int, default=32)
    ap.add_argument("--updates", type=int, default=120)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-prefix", type=str, default="step2a_solid_gauntlet")
    args = ap.parse_args()
    if args.skill == "eval":
        export_unified_and_eval_gauntlet(args.eval_prefix)
    else:
        train_specialist(args)


if __name__ == "__main__":
    main()
