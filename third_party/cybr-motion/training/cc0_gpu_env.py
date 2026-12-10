"""
CYBR MOTION — Phase 2 V2 Strict CC0 1.0 Zero-Root-Force (`0.0 N / 0.0 Nm`) GPU Active-Ragdoll Env.

100% CUDA-Graphed 2,048-environment MuJoCo-Warp environment trained EXCLUSIVELY on
strict CC0 1.0 Public Domain motion capture:
  - Riglet et al. (2024) 100 Hz Vicon Optical Walk / Jog / Sprint (CC0 1.0)
  - Lencioni et al. (2019) 200 Hz Clinical Optical Stair Ascent & Descent (CC0 1.0)
  - Quaternius / KinemIQ Idle / Directional Clips (CC0 1.0)
  - ZERO LAFAN1, ZERO CMU, ZERO 100STYLE, ZERO Mixamo!
  - ZERO invisible pelvis god-forces (`xfrc_applied[pelvis] == [0, 0, 0, 0, 0, 0]` always!)

V2 Capabilities (192-D obs: 185-D core + 7-D terrain heightfield & weapon-overlay context):
  1. Flat Idle <-> Walk <-> Jog <-> Sprint (`0..4.1 m/s`) + Banked Turns + Shove Recovery
  2. True 360-Deg Omnidirectional Locomotion (Lateral Strafe L/R, Athletic Backpedal, Turn-in-Place Pivots)
  3. Real Physical 17cm x 34cm Staircase Ascent & Descent on GPU (isolated `y = +48m` stair strip)
  4. Upper-Body Masked Tactical Weapon Overlay (`weapon_overlay = 1.0`: external ADS arm/torso pose +
     3.5 kg cantilevered weapon load + ballistic recoil impulses -> rock-solid 0N/0Nm combat legs!)
"""

import os
import sys
import numpy as np
import mujoco
import torch
import torch.nn as nn
import warp as wp
import mujoco_warp as mjw

PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
if PY_ROOT not in sys.path:
    sys.path.insert(0, PY_ROOT)

from cybr_motion.motion_priors import JOINT_NAMES
from cybr_motion.paths import COMMERCIAL_BLEND_NPZ
from build_fluid_torque_xml import OUT_FLUID_XML, build_fluid_torque_xml

ACT_DIM = len(JOINT_NAMES)  # 39
AMP_DOF_IDX = [
    0, 1, 3,
    11, 12, 14,
    18, 19, 21,
    25, 26, 27, 28, 29,
    32, 33, 34, 35, 36,
]
AMP_KEY_BODIES = ("head", "l_hand", "r_hand", "l_foot", "r_foot")
AMP_RICH_DIM = 1 + 3 + 3 + 3 + len(AMP_DOF_IDX) * 2 + len(AMP_KEY_BODIES) * 3  # 63
# 185 core + 7 (z_rel_l, z_rel_r, z_rel_close, z_rel_near, z_rel_far, slope, weapon_overlay) = 192
CC0_OBS_DIM = 192
AMP_STACK = 2
AMP_STRIDE = 2
AMP_HIST_LEN = 3
AMP_WINDOW_DIM = AMP_STACK * AMP_RICH_DIM  # 126


def quat_to_rot_cols_gpu(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return forward (+X) and up (+Z) world columns from batched (w, x, y, z) quaternions [N, 4]."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    fwd = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w)], dim=-1)
    up = torch.stack([2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y)], dim=-1)
    return fwd, up


def wrap_pi_gpu(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + torch.pi, 2.0 * torch.pi) - torch.pi


def eval_stair_strip_z_gpu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Exact closed-form GPU height of the static y in [36, 60] 17cm x 34cm staircase strip (0.005 ms, CUDA-Graph safe!)."""
    in_y = (y >= 36.0) & (y <= 60.0)
    z = torch.zeros_like(x)
    z = torch.where((x >= 1.83) & (x < 2.17), torch.full_like(x, 0.17), z)
    z = torch.where((x >= 2.17) & (x < 2.51), torch.full_like(x, 0.34), z)
    z = torch.where((x >= 2.51) & (x < 2.85), torch.full_like(x, 0.51), z)
    z = torch.where((x >= 2.85) & (x < 3.19), torch.full_like(x, 0.68), z)
    z = torch.where((x >= 3.19) & (x < 3.53), torch.full_like(x, 0.85), z)
    z = torch.where((x >= 3.53) & (x < 6.27), torch.full_like(x, 1.02), z)
    z = torch.where((x >= 6.27) & (x < 6.63), torch.full_like(x, 0.85), z)
    z = torch.where((x >= 6.63) & (x < 6.99), torch.full_like(x, 0.68), z)
    z = torch.where((x >= 6.99) & (x < 7.35), torch.full_like(x, 0.51), z)
    z = torch.where((x >= 7.35) & (x < 7.71), torch.full_like(x, 0.34), z)
    z = torch.where((x >= 7.71) & (x < 8.07), torch.full_like(x, 0.17), z)
    return torch.where(in_y, z, torch.zeros_like(x))


@wp.kernel
def _lerp_ctrl_kernel(
    q_prev: wp.array2d(dtype=float),
    q_new: wp.array2d(dtype=float),
    w: float,
    ctrl_out: wp.array2d(dtype=float),
):
    i, j = wp.tid()
    ctrl_out[i, j] = q_prev[i, j] + w * (q_new[i, j] - q_prev[i, j])


def get_cc0_act_scale() -> np.ndarray:
    """Athletic active-ragdoll residual bounds: crisp leg balance + supple natural upper body."""
    sc = np.full(ACT_DIM, 0.16, dtype=np.float32)
    for i, jn in enumerate(JOINT_NAMES):
        if any(k in jn for k in ("hip_flex_", "knee_flex_", "ankle_flex_")):
            sc[i] = 0.60
        elif any(k in jn for k in ("hip_abd_", "hip_rot_", "ankle_inv_")):
            sc[i] = 0.38
        elif jn in ("lumbar_ext", "thorax_ext"):
            sc[i] = 0.08
        elif jn in ("lumbar_bend", "thorax_bend"):
            sc[i] = 0.05
        elif jn in ("lumbar_rot", "thorax_rot"):
            sc[i] = 0.10
        elif any(k in jn for k in ("shoulder_flex_", "elbow_flex_")):
            sc[i] = 0.12
        elif any(k in jn for k in ("shoulder_abd_", "shoulder_rot_")):
            sc[i] = 0.08
        elif any(k in jn for k in ("neck_", "head_")):
            sc[i] = 0.04
        elif any(k in jn for k in ("wrist_", "pronation_", "toe_")):
            sc[i] = 0.06
    return sc


def get_cc0_alpha_vec() -> np.ndarray:
    """Per-region low-pass bandwidth: crisp 20ms leg balance reflex (0.75) + silky upper-body arms/spine (0.35)."""
    a = np.full(ACT_DIM, 0.35, dtype=np.float32)
    a[25:39] = 0.75
    return a


class RunningNormGPU:
    """Fast GPU tensor running mean/variance normalizer (zero CPU syncs)."""

    def __init__(self, dim: int, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        self.mean = torch.zeros(dim, device=self.device, dtype=torch.float32)
        self.var = torch.ones(dim, device=self.device, dtype=torch.float32)
        self.count = 1e-4

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_cnt = float(x.shape[0])
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean.add_(delta * (b_cnt / tot))
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        m2 = m_a + m_b + delta * delta * (self.count * b_cnt / tot)
        self.var.copy_(torch.clamp(m2 / tot, min=1e-6))
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-6), -8.0, 8.0)

    def state_dict(self) -> dict:
        return {
            "mean": self.mean.detach().cpu().numpy(),
            "var": self.var.detach().cpu().numpy(),
            "count": float(self.count),
        }

    def load_state_dict(self, d: dict):
        m_in = torch.as_tensor(d["mean"], device=self.device, dtype=torch.float32)
        v_in = torch.as_tensor(d["var"], device=self.device, dtype=torch.float32)
        k = min(len(m_in), len(self.mean))
        self.mean[:k].copy_(m_in[:k])
        self.var[:k].copy_(v_in[:k])
        cnt = float(d["count"])
        if len(m_in) < len(self.mean):
            cnt = min(cnt, 4_000_000.0)
        self.count = cnt


class MultiFrameAMPDiscriminator(nn.Module):
    """Multi-Frame LSGAN Style Discriminator with R1 Gradient Penalty operating on 2x63-D CC0 motion windows."""

    def __init__(self, input_dim: int = AMP_WINDOW_DIM, hidden_dim: int = 256, device: str | torch.device = "cuda"):
        super().__init__()
        self.input_dim = input_dim
        self.device = torch.device(device)
        self.norm = RunningNormGPU(input_dim, device=self.device)
        self.trunk = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
        ).to(self.device)
        self.logit = nn.Linear(hidden_dim // 2, 1).to(self.device)
        for m in self.trunk:
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)
        nn.init.uniform_(self.logit.weight, -0.05, 0.05)
        nn.init.zeros_(self.logit.bias)

    def forward(self, x: torch.Tensor, update_norm: bool = False) -> torch.Tensor:
        if update_norm:
            self.norm.update(x)
        xn = self.norm.normalize(x)
        return self.logit(self.trunk(xn)).squeeze(-1)

    @torch.no_grad()
    def predict_reward(self, x: torch.Tensor) -> torch.Tensor:
        d = self.forward(x, update_norm=False)
        return torch.clamp(1.0 - 0.25 * (d - 1.0) ** 2, 0.0, 1.0)

    def compute_loss(
        self,
        exp_x: torch.Tensor,
        pol_x: torch.Tensor,
        gp_weight: float = 15.0,
        logit_reg: float = 0.05,
        weight_decay: float = 1e-4,
    ) -> tuple[torch.Tensor, float]:
        with torch.no_grad():
            self.norm.update(exp_x)
            self.norm.update(pol_x)

        exp_n = (self.norm.normalize(exp_x) + torch.randn_like(exp_x) * 0.03).detach().requires_grad_(True)
        pol_n = (self.norm.normalize(pol_x) + torch.randn_like(pol_x) * 0.03).detach()

        d_exp = self.logit(self.trunk(exp_n)).squeeze(-1)
        d_pol = self.logit(self.trunk(pol_n)).squeeze(-1)

        loss_exp = 0.5 * torch.mean((d_exp - 1.0) ** 2)
        loss_pol = 0.5 * torch.mean((d_pol + 1.0) ** 2)

        grad = torch.autograd.grad(
            outputs=d_exp.sum(),
            inputs=exp_n,
            create_graph=True,
            retain_graph=True,
        )[0]
        r1_gp = 0.5 * gp_weight * torch.mean(torch.sum(grad * grad, dim=-1))
        reg_logit = logit_reg * torch.sum(self.logit.weight ** 2)
        reg_w = weight_decay * sum(
            torch.sum(p ** 2) for m in self.trunk if isinstance(m, nn.Linear) for p in (m.weight,)
        )

        total_loss = loss_exp + loss_pol + r1_gp + reg_logit + reg_w
        with torch.no_grad():
            acc = 0.5 * (float((d_exp > 0).float().mean().item()) + float((d_pol < 0).float().mean().item()))
        return total_loss, acc


class CC0BlendSpaceGPU:
    """
    100% STRICT CC0 1.0 Multi-Modal Optical BlendSpace on GPU:
      - Core [0..3]: idle, Riglet walk (1.36), Riglet jog (2.59), Riglet sprint (4.43)
      - Extra [4..8]: Lencioni stair_up, Lencioni stair_dn, strafe_l, strafe_r, back
    """

    def __init__(self, device: torch.device | str = "cuda", npz_path: str = COMMERCIAL_BLEND_NPZ):
        assert os.path.exists(npz_path), f"Missing strict CC0 BlendSpace: {npz_path}"
        z = np.load(npz_path, allow_pickle=True)
        src = str(z["source"]) if "source" in z else ""
        assert "CC0" in src.upper(), f"Refusing non-CC0 blendspace source: {src}"
        assert "ee" in z and "amp" in z, "BlendSpace missing pre-baked ee/amp tensors"

        self.device = torch.device(device)
        cad_core = z["cadence"].astype(np.float32)  # [4]
        q_core = z["q"].astype(np.float32)          # [4, 64, 39]
        qd_core = z["qd"].astype(np.float32) * cad_core[:, None, None]
        qd_core[0] = 0.0
        rz_core = z["rz"].astype(np.float32)
        pt_core = z["pitch"].astype(np.float32)
        ee_core = z["ee"].astype(np.float32)
        amp_core = z["amp"].astype(np.float32)

        self.q = torch.from_numpy(q_core).to(self.device)
        self.qd = torch.from_numpy(qd_core).to(self.device)
        self.rz = torch.from_numpy(rz_core).to(self.device)
        self.pitch = torch.from_numpy(pt_core).to(self.device)
        self.ee = torch.from_numpy(ee_core).to(self.device)
        self.amp = torch.from_numpy(amp_core).to(self.device)
        self.cadence = torch.from_numpy(cad_core).to(self.device)
        self.speed = torch.from_numpy(z["speed"].astype(np.float32)).to(self.device)
        self.n_frames = int(self.q.shape[1])

        # Load 5 specialized strict-CC0 clips (stair_up, stair_dn, strafe_l, strafe_r, back) -> [5, 64, ...]
        extra_names = ("stair_up", "stair_dn", "strafe_l", "strafe_r", "back")
        eq, eqd, erz, ept, eee, ecad = [], [], [], [], [], []
        for nm in extra_names:
            meta_k = "strafe_meta" if nm.startswith("strafe") else f"{nm}_meta"
            cad_n = float(z[meta_k][1]) if meta_k in z else 0.90
            # Scale Lencioni clinical stair cadence (0.57 -> 0.96 Hz) for brisk 1:1 tread-matched athletic stair climbing!
            if nm in ("stair_up", "stair_dn"):
                cad_n = 0.96
            qn = z[f"q_{nm}"].astype(np.float32)
            qdn = z[f"qd_{nm}"].astype(np.float32) * cad_n
            rzn = z[f"rz_{nm}"].astype(np.float32)
            ptn = z[f"pitch_{nm}"].astype(np.float32)
            een = z[f"ee_{nm}"].astype(np.float32) if f"ee_{nm}" in z else ee_core[1]
            eq.append(qn); eqd.append(qdn); erz.append(rzn); ept.append(ptn); eee.append(een); ecad.append(cad_n)
        self.ex_q = torch.from_numpy(np.stack(eq, axis=0)).to(self.device)
        self.ex_qd = torch.from_numpy(np.stack(eqd, axis=0)).to(self.device)
        self.ex_rz = torch.from_numpy(np.stack(erz, axis=0)).to(self.device)
        self.ex_pitch = torch.from_numpy(np.stack(ept, axis=0)).to(self.device)
        self.ex_ee = torch.from_numpy(np.stack(eee, axis=0)).to(self.device)
        self.ex_cad = torch.tensor(ecad, device=self.device, dtype=torch.float32)

    def _speed_bracket(self, spd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s0, s1, s2, s3 = self.speed[0], self.speed[1], self.speed[2], self.speed[3]
        v = torch.clamp(spd, s0, s3)
        seg0 = v < s1
        seg1 = (v >= s1) & (v < s2)
        i0 = torch.where(
            seg0,
            torch.zeros_like(v, dtype=torch.long),
            torch.where(seg1, torch.ones_like(v, dtype=torch.long), torch.full_like(v, 2, dtype=torch.long)),
        )
        i1 = i0 + 1
        v_lo = self.speed[i0]
        v_hi = self.speed[i1]
        w = torch.clamp((v - v_lo) / torch.clamp(v_hi - v_lo, min=1e-4), 0.0, 1.0)
        return i0, i1, w

    def sample_cadence(self, spd: torch.Tensor) -> torch.Tensor:
        i0, i1, w = self._speed_bracket(spd)
        c_base = (1.0 - w) * self.cadence[i0] + w * self.cadence[i1]
        s3 = self.speed[3]
        over = torch.clamp(spd / torch.clamp(s3, min=1.0), 1.0, 1.15)
        return c_base * over

    def sample(self, spd: torch.Tensor, phase: torch.Tensor):
        i0, i1, ws = self._speed_bracket(spd)
        ph = torch.remainder(phase, 1.0) * float(self.n_frames)
        f0 = torch.floor(ph).long() % self.n_frames
        f1 = (f0 + 1) % self.n_frames
        wf = ph - torch.floor(ph)

        def _bilerp(tbl: torch.Tensor) -> torch.Tensor:
            v00 = tbl[i0, f0]
            v01 = tbl[i0, f1]
            v10 = tbl[i1, f0]
            v11 = tbl[i1, f1]
            wf_e = wf.unsqueeze(-1) if tbl.ndim == 3 else wf
            ws_e = ws.unsqueeze(-1) if tbl.ndim == 3 else ws
            v0 = (1.0 - wf_e) * v00 + wf_e * v01
            v1 = (1.0 - wf_e) * v10 + wf_e * v11
            return (1.0 - ws_e) * v0 + ws_e * v1

        return (
            _bilerp(self.q),
            _bilerp(self.qd),
            _bilerp(self.rz),
            _bilerp(self.pitch),
            _bilerp(self.ee),
            _bilerp(self.amp),
        )

    def sample_extra(self, ex_idx: torch.Tensor, phase: torch.Tensor):
        """Sample specialized clip by batched index [N] in {0=stair_up, 1=stair_dn, 2=strafe_l, 3=strafe_r, 4=back}."""
        ph = torch.remainder(phase, 1.0) * float(self.n_frames)
        f0 = torch.floor(ph).long() % self.n_frames
        f1 = (f0 + 1) % self.n_frames
        wf = ph - torch.floor(ph)

        def _lerp(tbl: torch.Tensor) -> torch.Tensor:
            wf_e = wf.unsqueeze(-1) if tbl.ndim == 3 else wf
            return (1.0 - wf_e) * tbl[ex_idx, f0] + wf_e * tbl[ex_idx, f1]

        return _lerp(self.ex_q), _lerp(self.ex_qd), _lerp(self.ex_rz), _lerp(self.ex_pitch), _lerp(self.ex_ee)

    def sample_amp_windows(self, batch_size: int, dt: float = 0.02) -> torch.Tensor:
        """Sample balanced 2-frame (40 ms stride) strict CC0 63-D expert windows across [0..4.0 m/s]."""
        u = torch.rand(batch_size, device=self.device)
        v_id = torch.zeros(batch_size, device=self.device)
        v_wk = 0.80 + torch.rand(batch_size, device=self.device) * 0.95
        v_jg = 1.75 + torch.rand(batch_size, device=self.device) * 1.15
        v_sp = 2.90 + torch.rand(batch_size, device=self.device) * 1.15
        spd = torch.where(u < 0.14, v_id, torch.where(u < 0.44, v_wk, torch.where(u < 0.74, v_jg, v_sp)))
        ph1 = torch.rand(batch_size, device=self.device)
        cad = self.sample_cadence(spd)
        ph0 = torch.remainder(ph1 - cad * (dt * AMP_STRIDE), 1.0)
        _, _, _, _, _, a0 = self.sample(spd, ph0)
        _, _, _, _, _, a1 = self.sample(spd, ph1)
        return torch.cat([a0, a1], dim=-1)


class CC0ZeroRootGPUEnv:
    """
    100% CUDA-Graphed Strict CC0 1.0 Zero-Root-Force (`0.0 N / 0.0 Nm` pelvis) Active-Ragdoll GPU Env V2:
      - Flat Walk/Jog/Sprint + 360-Deg Omni (Strafe/Backpedal/Pivot) + Physical Staircase + Weapon Overlay!
    """

    def __init__(
        self,
        n_envs: int = 2048,
        device: str = "cuda",
        eval_mode: bool = False,
        max_steps: int = 300,
    ):
        self.n_envs = int(n_envs)
        self.device = torch.device(device)
        self.eval_mode = bool(eval_mode)
        self.max_steps = int(max_steps)

        wp.init()
        wp.set_device("cuda:0")

        build_fluid_torque_xml(OUT_FLUID_XML)
        self.mj_model = mujoco.MjModel.from_xml_path(OUT_FLUID_XML)

        self.m = mjw.put_model(self.mj_model)
        if hasattr(self.m.opt, "warn_overflow"):
            self.m.opt.warn_overflow = 0
        self.d = mjw.make_data(self.mj_model, nworld=self.n_envs, nconmax=64, njmax=200)

        self.qpos = wp.to_torch(self.d.qpos)
        self.qvel = wp.to_torch(self.d.qvel)
        self.xpos = wp.to_torch(self.d.xpos)
        self.ctrl = wp.to_torch(self.d.ctrl)
        self.xfrc = wp.to_torch(self.d.xfrc_applied)
        self.act_force = wp.to_torch(self.d.actuator_force)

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

        f_rng = self.mj_model.actuator_forcerange
        gear_arr = 0.5 * (np.abs(f_rng[:, 0]) + np.abs(f_rng[:, 1]))
        self.gear_t = torch.tensor(np.maximum(gear_arr, 15.0), device=self.device, dtype=torch.float32)

        self.act_scale = torch.tensor(get_cc0_act_scale(), device=self.device, dtype=torch.float32)
        kp_arr = np.maximum(self.mj_model.actuator_gainprm[:, 0], 1.0)
        kv_arr = np.maximum(self.mj_model.dof_damping[6:45], 0.0)
        self.vel_lead_t = torch.tensor(0.65 * (kv_arr / kp_arr), device=self.device, dtype=torch.float32)
        self.alpha_vec = torch.tensor(get_cc0_alpha_vec(), device=self.device, dtype=torch.float32)

        self.thorax_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.head_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.r_hand_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_hand")
        self.key_bid_t = torch.tensor(
            [mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, bn) for bn in AMP_KEY_BODIES],
            device=self.device,
            dtype=torch.long,
        )
        self.l_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "l_foot")
        self.r_foot_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "r_foot")
        self.amp_dof_idx_t = torch.tensor(AMP_DOF_IDX, device=self.device, dtype=torch.long)

        # Realistic Tactical Rifle ADS upper-body pose template (25 DOFs: spine + head + both arms) for weapon-overlay envs!
        wp_up = np.zeros(25, dtype=np.float32)
        wp_up[0] = 0.095; wp_up[2] = -0.13; wp_up[3] = 0.055; wp_up[5] = -0.16
        wp_up[6] = 0.19;  wp_up[7] = -0.19; wp_up[8] = 0.26;  wp_up[9] = -0.12; wp_up[10] = 0.10
        wp_up[11] = -0.88; wp_up[12] = 0.22; wp_up[13] = -0.24; wp_up[14] = -1.22; wp_up[15] = -1.05; wp_up[16] = 0.18
        wp_up[18] = -0.62; wp_up[19] = 0.22; wp_up[20] = 0.12;  wp_up[21] = -1.62; wp_up[22] = 0.10
        self.wp_upper_pose = torch.tensor(wp_up, device=self.device, dtype=torch.float32)

        self.blend = CC0BlendSpaceGPU(self.device)

        self.step_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.phase = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.v_blend = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vx_tgt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vy = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_vy_tgt = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_wz = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.target_yaw = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.turn_rate = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.cmd_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.strength_scale = torch.ones(self.n_envs, device=self.device, dtype=torch.float32)

        # Env curriculum role flags: is_stair (y = 48m) & is_weapon (upper-body masked ADS overlay!)
        self.is_stair_env = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.spawn_y_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.is_weapon_env = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)
        self.wp_upper_tgt = torch.zeros((self.n_envs, 25), device=self.device, dtype=torch.float32)
        self.wp_recoil_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)

        self.q_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.qd_ref = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.rz_ref = torch.full((self.n_envs,), 0.935, device=self.device, dtype=torch.float32)
        self.pitch_ref = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self.ee_ref = torch.zeros((self.n_envs, 15), device=self.device, dtype=torch.float32)
        self.amp_mask_buf = torch.ones(self.n_envs, device=self.device, dtype=torch.float32)

        self.act_filt = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev2_act = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_force = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_qd = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self.prev_lf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)
        self.prev_rf_xy = torch.zeros((self.n_envs, 2), device=self.device, dtype=torch.float32)

        self.push_timer = torch.zeros(self.n_envs, device=self.device, dtype=torch.long)
        self.push_cd = torch.randint(50, 140, (self.n_envs,), device=self.device, dtype=torch.long)
        self.push_vec = torch.zeros((self.n_envs, 3), device=self.device, dtype=torch.float32)

        self.amp_hist = torch.zeros((self.n_envs, AMP_HIST_LEN, AMP_RICH_DIM), device=self.device, dtype=torch.float32)
        self._hist_tmp = torch.zeros((self.n_envs, AMP_HIST_LEN - 1, AMP_RICH_DIM), device=self.device, dtype=torch.float32)
        self.amp_win_buf = torch.zeros((self.n_envs, AMP_WINDOW_DIM), device=self.device, dtype=torch.float32)
        self.win_sel_t = torch.tensor([0, 2], device=self.device, dtype=torch.long)

        self.obs_buf = torch.zeros((self.n_envs, CC0_OBS_DIM), device=self.device, dtype=torch.float32)
        self._act_in = torch.zeros((self.n_envs, ACT_DIM), device=self.device, dtype=torch.float32)
        self._rew_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.float32)
        self._done_buf = torch.zeros(self.n_envs, device=self.device, dtype=torch.bool)

        # Capture 4-substep 200 Hz linearly-interpolated Warp physics CUDA Graph!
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

        # Capture PyTorch pre & post CUDA graphs (ZERO per-step Python overhead!)
        self.reset_all()
        for _ in range(3):
            self._pre_physics()
            wp.capture_launch(self.step_graph)
            self._post_physics()
        torch.cuda.synchronize()
        self._pre_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._pre_graph):
            self._pre_physics()
        self._post_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._post_graph):
            self._post_physics()
        self.reset_all()

    def _sense_terrain_gpu(self, ppos: torch.Tensor, cy: torch.Tensor, sy: torch.Tensor):
        """Evaluate exact 7-pt terrain heightfield relative to underfoot ground (0.005 ms GPU!)."""
        px, py = ppos[:, 0], ppos[:, 1]
        z_p = eval_stair_strip_z_gpu(px, py)
        lf = self.xpos[:, self.l_foot_bid, :]
        rf = self.xpos[:, self.r_foot_bid, :]
        z_l = eval_stair_strip_z_gpu(lf[:, 0], lf[:, 1])
        z_r = eval_stair_strip_z_gpu(rf[:, 0], rf[:, 1])
        z_close = eval_stair_strip_z_gpu(px + 0.32 * cy, py + 0.32 * sy)
        z_near  = eval_stair_strip_z_gpu(px + 0.64 * cy, py + 0.64 * sy)
        z_far   = eval_stair_strip_z_gpu(px + 1.00 * cy, py + 1.00 * sy)
        z_back  = eval_stair_strip_z_gpu(px - 0.30 * cy, py - 0.30 * sy)
        z_base = torch.maximum(z_p, 0.5 * (z_l + z_r))
        slope = torch.clamp((z_near - z_back) / 0.94, -0.6, 0.6)
        return z_base, z_l, z_r, z_close, z_near, z_far, slope

    def _compute_state(self, use_ref_ee: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        ppos = self.qpos[:, 0:3]
        quat = self.qpos[:, 3:7]
        v_w = self.qvel[:, 0:3]
        w_w = self.qvel[:, 3:6]
        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]

        fwd_w, up_w = quat_to_rot_cols_gpu(quat)
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        z_base, z_l, z_r, z_close, z_near, z_far, slope = self._sense_terrain_gpu(ppos, cy, sy)
        rz_rel = (ppos[:, 2] - z_base).unsqueeze(-1)

        up_local = torch.stack([cy * up_w[:, 0] + sy * up_w[:, 1], -sy * up_w[:, 0] + cy * up_w[:, 1], up_w[:, 2]], dim=-1)
        v_loc = torch.stack([cy * v_w[:, 0] + sy * v_w[:, 1], -sy * v_w[:, 0] + cy * v_w[:, 1], v_w[:, 2]], dim=-1)
        w_loc = torch.stack([cy * w_w[:, 0] + sy * w_w[:, 1], -sy * w_w[:, 0] + cy * w_w[:, 1], w_w[:, 2]], dim=-1)

        q_norm = (q_j - self.jnt_mid) / self.jnt_half
        qd_scaled = torch.clamp(qd_j * 0.1, -3.0, 3.0)

        if use_ref_ee:
            ee_flat = self.ee_ref
        else:
            kb_w = self.xpos[:, self.key_bid_t, :]
            dx = kb_w[:, :, 0] - ppos[:, 0:1]
            dy = kb_w[:, :, 1] - ppos[:, 1:2]
            kb_lx = cy.unsqueeze(1) * dx + sy.unsqueeze(1) * dy
            kb_ly = -sy.unsqueeze(1) * dx + cy.unsqueeze(1) * dy
            kb_lz = kb_w[:, :, 2] - z_base.unsqueeze(1)
            ee_flat = torch.stack([kb_lx, kb_ly, kb_lz], dim=-1).reshape(self.n_envs, 15)

        q_key = q_j[:, self.amp_dof_idx_t]
        q_ref_err = self.q_ref[:, self.amp_dof_idx_t] - q_key
        ee_ref_err = self.ee_ref - ee_flat

        dyaw = wrap_pi_gpu(self.target_yaw - yaw)
        bank_tgt = torch.clamp(self.cmd_vx * self.cmd_wz / 9.81, -0.30, 0.30)
        cmd = torch.stack([
            self.cmd_vx / 4.0,
            self.cmd_vy / 1.5,
            self.cmd_wz / 2.0,
            torch.cos(dyaw),
            torch.sin(dyaw),
            bank_tgt,
            torch.sin(2.0 * torch.pi * self.phase),
            torch.cos(2.0 * torch.pi * self.phase),
            self.strength_scale,
        ], dim=-1)

        terr_ctx = torch.stack([
            torch.clamp(z_l - z_base, -0.5, 0.5),
            torch.clamp(z_r - z_base, -0.5, 0.5),
            torch.clamp(z_close - z_base, -0.5, 0.5),
            torch.clamp(z_near - z_base, -0.5, 0.5),
            torch.clamp(z_far - z_base, -0.5, 0.5),
            slope,
            self.is_weapon_env.float(),
        ], dim=-1)

        obs = torch.cat([
            rz_rel,
            up_local,
            v_loc,
            w_loc,
            q_norm,
            qd_scaled,
            ee_flat,
            q_ref_err,
            ee_ref_err,
            self.act_filt,
            cmd,
            terr_ctx,
        ], dim=-1)
        obs = torch.clamp(torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)

        amp_f = torch.cat([
            rz_rel,
            up_local,
            v_loc,
            w_loc,
            q_key,
            qd_scaled[:, self.amp_dof_idx_t],
            ee_flat,
        ], dim=-1)
        amp_f = torch.clamp(torch.nan_to_num(amp_f, nan=0.0, posinf=10.0, neginf=-10.0), -10.0, 10.0)
        return obs, amp_f

    def reset_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        mask = torch.ones(self.n_envs, device=self.device, dtype=torch.bool)
        self._reset_masked(mask)
        mjw.kinematics(self.m, self.d)
        wp.synchronize()
        obs, _ = self._compute_state()
        self.obs_buf.copy_(obs)
        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])
        self.amp_win_buf.copy_(self.amp_hist[:, self.win_sel_t, :].reshape(self.n_envs, AMP_WINDOW_DIM))
        return self.obs_buf, self.amp_win_buf

    def _reset_masked(self, mask: torch.Tensor):
        n = self.n_envs
        m1 = mask
        m2 = mask.unsqueeze(-1)
        m3 = mask.view(n, 1, 1)

        if self.eval_mode:
            new_vx = torch.linspace(0.0, 4.0, n, device=self.device)
            new_vy = torch.zeros(n, device=self.device)
            new_ph = torch.zeros(n, device=self.device)
            yaw = torch.zeros(n, device=self.device)
            new_tr = torch.zeros(n, device=self.device)
            new_s = torch.ones(n, device=self.device)
            new_stair = torch.zeros(n, device=self.device, dtype=torch.bool)
            new_weapon = torch.zeros(n, device=self.device, dtype=torch.bool)
            spawn_x = torch.zeros(n, device=self.device)
            spawn_y = torch.zeros(n, device=self.device)
            rsi_mask = torch.ones(n, device=self.device, dtype=torch.bool)
        else:
            # V2.1 Balanced Curriculum: 24% Flat Riglet | 24% 360 Omni | 32% Physical Stairs | 20% Weapon Overlay
            role_u = torch.rand(n, device=self.device)
            new_stair  = (role_u >= 0.48) & (role_u < 0.80)
            new_weapon = (role_u >= 0.80)
            is_omni    = (role_u >= 0.24) & (role_u < 0.48)

            # Flat forward speeds (idle/walk/jog/sprint)
            u = torch.rand(n, device=self.device)
            v_id = torch.zeros(n, device=self.device)
            v_wk = 0.80 + torch.rand(n, device=self.device) * 0.90
            v_jg = 1.70 + torch.rand(n, device=self.device) * 1.20
            v_sp = 2.90 + torch.rand(n, device=self.device) * 1.40
            vx_flat = torch.where(u < 0.14, v_id, torch.where(u < 0.44, v_wk, torch.where(u < 0.74, v_jg, v_sp)))

            # Omni commands: strafe L/R, backpedal, diagonal, turn-in-place pivot!
            uo = torch.rand(n, device=self.device)
            vx_omni = torch.where(uo < 0.35, torch.zeros_like(u), torch.where(uo < 0.68, -(0.65 + torch.rand(n, device=self.device) * 0.55), torch.zeros_like(u)))
            vy_omni = torch.where(uo < 0.35, (torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)) * (0.70 + torch.rand(n, device=self.device) * 0.55), torch.zeros_like(u))
            tr_omni = torch.where(uo >= 0.68, (torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)) * (0.65 + torch.rand(n, device=self.device) * 0.85), torch.zeros_like(u))

            # Weapon-overlay commands: tactical walk, lateral strafe, backpedal, sweep pivot!
            uw = torch.rand(n, device=self.device)
            vx_wp = torch.where(uw < 0.40, 0.70 + torch.rand(n, device=self.device) * 0.75, torch.where(uw < 0.72, torch.zeros_like(u), -(0.65 + torch.rand(n, device=self.device) * 0.45)))
            vy_wp = torch.where((uw >= 0.40) & (uw < 0.72), (torch.where(torch.rand(n, device=self.device) < 0.5, 1.0, -1.0)) * (0.65 + torch.rand(n, device=self.device) * 0.50), torch.zeros_like(u))
            tr_wp = torch.where(uw < 0.25, (torch.rand(n, device=self.device) * 2.0 - 1.0) * 0.90, torch.zeros_like(u))

            # Stair commands: exact tread-matched athletic climb/descent pace along +X on y=48m strip (0.68..0.96 m/s)!
            vx_st = 0.68 + torch.rand(n, device=self.device) * 0.28

            new_vx = torch.where(new_stair, vx_st, torch.where(new_weapon, vx_wp, torch.where(is_omni, vx_omni, vx_flat)))
            new_vy = torch.where(new_stair, torch.zeros_like(u), torch.where(new_weapon, vy_wp, torch.where(is_omni, vy_omni, torch.zeros_like(u))))
            want_tr_flat = (torch.rand(n, device=self.device) < 0.52) & (vx_flat > 0.40)
            tr_flat = torch.where(want_tr_flat, (torch.rand(n, device=self.device) * 2.0 - 1.0) * 1.15, torch.zeros_like(u))
            new_tr = torch.where(new_stair, torch.zeros_like(u), torch.where(new_weapon, tr_wp, torch.where(is_omni, tr_omni, tr_flat)))

            # Spawn location: flat near (0,0), stairs either approaching ascent [0.70..1.65] or on deck approaching descent [4.90..5.95]
            st_dn_spawn = torch.rand(n, device=self.device) < 0.45
            sx_st = torch.where(st_dn_spawn, 4.90 + torch.rand(n, device=self.device) * 1.05, 0.70 + torch.rand(n, device=self.device) * 0.95)
            spawn_x = torch.where(new_stair, sx_st, torch.zeros(n, device=self.device))
            spawn_y = torch.where(new_stair, 48.0 + (torch.rand(n, device=self.device) - 0.5) * 14.0, torch.zeros(n, device=self.device))

            rsi_mask = (~new_stair) & (~is_omni) & (~new_weapon) & (torch.rand(n, device=self.device) < 0.70)
            new_ph = torch.where(rsi_mask, torch.rand(n, device=self.device), torch.zeros(n, device=self.device))
            yaw_rand = (torch.rand(n, device=self.device) * 2.0 - 1.0) * torch.pi
            yaw = torch.where(new_stair, (torch.rand(n, device=self.device) - 0.5) * 0.14, yaw_rand)
            new_s = 0.85 + torch.rand(n, device=self.device) * 0.25

        spawn_spd = torch.where(rsi_mask, torch.clamp(new_vx, min=0.0), torch.zeros_like(new_vx))
        q_r, qd_r, rz_r, pitch_r, ee_r, amp_r = self.blend.sample(spawn_spd, new_ph)

        # Randomized slight ADS aim pitch/yaw variation for weapon-overlay envs
        wp_up_rand = self.wp_upper_pose.unsqueeze(0).expand(n, -1).clone()
        aim_p_j = (torch.rand(n, device=self.device) - 0.5) * 0.26
        aim_y_j = (torch.rand(n, device=self.device) - 0.5) * 0.30
        wp_up_rand[:, 18] -= 0.75 * aim_p_j
        wp_up_rand[:, 11] -= 0.70 * aim_p_j
        wp_up_rand[:, 5]  += 0.35 * aim_y_j
        wp_up_rand[:, 8]  += 0.40 * aim_y_j
        wp_up_rand = torch.clamp(wp_up_rand, self.jnt_min[:25], self.jnt_max[:25])

        z_sp_ground = eval_stair_strip_z_gpu(spawn_x, spawn_y)
        new_qpos = torch.zeros_like(self.qpos)
        new_qpos[:, 0] = spawn_x
        new_qpos[:, 1] = spawn_y
        new_qpos[:, 2] = z_sp_ground + rz_r + 0.015
        cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
        cp, sp = torch.cos(0.5 * pitch_r), torch.sin(0.5 * pitch_r)
        new_qpos[:, 3] = cy * cp
        new_qpos[:, 4] = -sy * sp
        new_qpos[:, 5] = cy * sp
        new_qpos[:, 6] = sy * cp
        q_noise = 0.0 if self.eval_mode else 0.020
        q_sp_j = torch.clamp(q_r + torch.randn_like(q_r) * q_noise, self.jnt_min, self.jnt_max)
        q_sp_j[:, :25] = torch.where(new_weapon.unsqueeze(-1), wp_up_rand, q_sp_j[:, :25])
        new_qpos[:, 7:46] = q_sp_j

        new_qvel = torch.zeros_like(self.qvel)
        v0 = spawn_spd * 0.90
        new_qvel[:, 0] = v0 * torch.cos(yaw)
        new_qvel[:, 1] = v0 * torch.sin(yaw)
        new_qvel[:, 6:45] = torch.where(new_weapon.unsqueeze(-1), torch.zeros_like(qd_r), qd_r * 0.55)

        self.qpos.copy_(torch.where(m2, new_qpos, self.qpos))
        self.qvel.copy_(torch.where(m2, new_qvel, self.qvel))

        self.is_stair_env.copy_(torch.where(m1, new_stair, self.is_stair_env))
        self.spawn_y_ref.copy_(torch.where(m1, spawn_y, self.spawn_y_ref))
        self.is_weapon_env.copy_(torch.where(m1, new_weapon, self.is_weapon_env))
        self.wp_upper_tgt.copy_(torch.where(m2, wp_up_rand, self.wp_upper_tgt))
        self.wp_recoil_timer.copy_(torch.where(m1, torch.zeros_like(self.wp_recoil_timer), self.wp_recoil_timer))

        self.phase.copy_(torch.where(m1, new_ph, self.phase))
        self.q_ref.copy_(torch.where(m2, q_r, self.q_ref))
        self.qd_ref.copy_(torch.where(m2, qd_r, self.qd_ref))
        self.rz_ref.copy_(torch.where(m1, rz_r, self.rz_ref))
        self.pitch_ref.copy_(torch.where(m1, pitch_r, self.pitch_ref))
        self.ee_ref.copy_(torch.where(m2, ee_r, self.ee_ref))

        self.act_filt.copy_(torch.where(m2, torch.zeros_like(self.act_filt), self.act_filt))
        self.prev_act.copy_(torch.where(m2, torch.zeros_like(self.prev_act), self.prev_act))
        self.prev2_act.copy_(torch.where(m2, torch.zeros_like(self.prev2_act), self.prev2_act))
        self.q_tgt_prev.copy_(torch.where(m2, q_sp_j, self.q_tgt_prev))
        self.q_tgt_new.copy_(torch.where(m2, q_sp_j, self.q_tgt_new))
        self.ctrl.copy_(torch.where(m2, q_sp_j, self.ctrl))
        self.prev_force.copy_(torch.where(m2, torch.zeros_like(self.prev_force), self.prev_force))
        self.prev_qd.copy_(torch.where(m2, new_qvel[:, 6:45], self.prev_qd))
        self.xfrc.copy_(torch.where(m3, torch.zeros_like(self.xfrc), self.xfrc))

        self.cmd_vx.copy_(torch.where(m1, spawn_spd, self.cmd_vx))
        self.v_blend.copy_(torch.where(m1, spawn_spd, self.v_blend))
        self.cmd_vx_tgt.copy_(torch.where(m1, new_vx, self.cmd_vx_tgt))
        self.cmd_vy.copy_(torch.where(m1, torch.zeros_like(new_vy), self.cmd_vy))
        self.cmd_vy_tgt.copy_(torch.where(m1, new_vy, self.cmd_vy_tgt))
        self.turn_rate.copy_(torch.where(m1, new_tr, self.turn_rate))
        self.cmd_wz.copy_(torch.where(m1, new_tr, self.cmd_wz))
        self.target_yaw.copy_(torch.where(m1, yaw, self.target_yaw))
        self.cmd_timer.copy_(torch.where(m1, torch.randint(75, 150, (n,), device=self.device), self.cmd_timer))
        self.strength_scale.copy_(torch.where(m1, new_s, self.strength_scale))
        self.step_buf.copy_(torch.where(m1, torch.zeros_like(self.step_buf), self.step_buf))
        self.push_timer.copy_(torch.where(m1, torch.zeros_like(self.push_timer), self.push_timer))
        self.push_cd.copy_(torch.where(m1, torch.randint(60, 145, (n,), device=self.device), self.push_cd))

        hist_r = amp_r.unsqueeze(1).expand(-1, AMP_HIST_LEN, -1)
        self.amp_hist.copy_(torch.where(m3, hist_r, self.amp_hist))

    def _pre_physics(self):
        act = torch.clamp(self._act_in, -1.0, 1.0)
        q_cur = self.qpos[:, 7:46]
        ppos = self.qpos[:, 0:3]

        if not self.eval_mode:
            self.cmd_timer.sub_(1)
            resamp = (self.cmd_timer <= 0) & (~self.is_stair_env)
            u = torch.rand(self.n_envs, device=self.device)
            v_id = torch.zeros(self.n_envs, device=self.device)
            v_wk = 0.80 + torch.rand(self.n_envs, device=self.device) * 0.95
            v_jg = 1.75 + torch.rand(self.n_envs, device=self.device) * 1.15
            v_sp = 2.90 + torch.rand(self.n_envs, device=self.device) * 1.25
            nxt_v_flat = torch.where(u < 0.14, v_id, torch.where(u < 0.44, v_wk, torch.where(u < 0.74, v_jg, v_sp)))

            # Resample omni & weapon commands cleanly (strafe, backpedal, pivot, tactical walk!)
            u2 = torch.rand(self.n_envs, device=self.device)
            nxt_vx_o = torch.where(u2 < 0.36, 0.75 + torch.rand(self.n_envs, device=self.device) * 0.80,
                       torch.where(u2 < 0.68, torch.zeros_like(u), -(0.65 + torch.rand(self.n_envs, device=self.device) * 0.50)))
            nxt_vy_o = torch.where((u2 >= 0.36) & (u2 < 0.68), (torch.where(torch.rand(self.n_envs, device=self.device) < 0.5, 1.0, -1.0)) * (0.70 + torch.rand(self.n_envs, device=self.device) * 0.55), torch.zeros_like(u))
            use_omni_resamp = self.is_weapon_env | (torch.rand(self.n_envs, device=self.device) < 0.32)

            nxt_v = torch.where(use_omni_resamp, nxt_vx_o, nxt_v_flat)
            nxt_vy = torch.where(use_omni_resamp, nxt_vy_o, torch.zeros_like(u))
            want_tr = torch.rand(self.n_envs, device=self.device) < 0.55
            nxt_tr = torch.where(want_tr, (torch.rand(self.n_envs, device=self.device) * 2.0 - 1.0) * 1.25, torch.zeros_like(self.turn_rate))

            self.cmd_vx_tgt.copy_(torch.where(resamp, nxt_v, self.cmd_vx_tgt))
            self.cmd_vy_tgt.copy_(torch.where(resamp, nxt_vy, self.cmd_vy_tgt))
            self.turn_rate.copy_(torch.where(resamp, nxt_tr, self.turn_rate))
            self.cmd_timer.copy_(torch.where(resamp, torch.randint(80, 160, (self.n_envs,), device=self.device), self.cmd_timer))

            self.cmd_vx.add_(torch.clamp(self.cmd_vx_tgt - self.cmd_vx, -0.05, 0.05))
            self.cmd_vy.add_(torch.clamp(self.cmd_vy_tgt - self.cmd_vy, -0.05, 0.05))
            self.target_yaw.copy_(wrap_pi_gpu(self.target_yaw + self.turn_rate * 0.02))

        fwd_w, up_w_pre = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        yaw_pre = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy_p, sy_p = torch.cos(yaw_pre), torch.sin(yaw_pre)
        dyaw_pre = wrap_pi_gpu(self.target_yaw - yaw_pre)
        self.cmd_wz.copy_(torch.clamp(dyaw_pre * 2.0, -1.50, 1.50))

        # Live terrain perception for automatic Lencioni optical stair clip selection!
        z_base, _, _, z_close, z_near, _, _ = self._sense_terrain_gpu(ppos, cy_p, sy_p)
        on_st_up = ((z_close - z_base) > 0.08) | ((z_near - z_base) > 0.08)
        on_st_dn = (~on_st_up) & (((z_close - z_base) < -0.08) | ((z_near - z_base) < -0.08))
        is_str_l = (~on_st_up) & (~on_st_dn) & (self.cmd_vy > 0.30) & (torch.abs(self.cmd_vy) > torch.abs(self.cmd_vx))
        is_str_r = (~on_st_up) & (~on_st_dn) & (self.cmd_vy < -0.30) & (torch.abs(self.cmd_vy) > torch.abs(self.cmd_vx))
        is_back  = (~on_st_up) & (~on_st_dn) & (~is_str_l) & (~is_str_r) & (self.cmd_vx < -0.25)
        is_pivot = (~on_st_up) & (~on_st_dn) & (torch.hypot(self.cmd_vx, self.cmd_vy) < 0.18) & (torch.abs(self.cmd_wz) > 0.30)
        use_extra = on_st_up | on_st_dn | is_str_l | is_str_r | is_back

        # Track core Riglet speed for flat forward locomotion + stationary pivot
        ct_p, st_p = torch.cos(self.target_yaw), torch.sin(self.target_yaw)
        v_act_pre = torch.clamp(ct_p * self.qvel[:, 0] + st_p * self.qvel[:, 1], 0.0, 4.5)
        v_lo = torch.clamp(v_act_pre - 0.55, min=0.0)
        v_hi = v_act_pre + 1.15
        v_fwd_cmd = torch.clamp(self.cmd_vx, min=0.0)
        v_goal = torch.where(is_pivot, torch.full_like(v_fwd_cmd, 0.55),
                 torch.where(v_fwd_cmd < 0.18, torch.zeros_like(v_fwd_cmd), torch.clamp(v_fwd_cmd, v_lo, v_hi)))
        self.v_blend.add_(torch.clamp(v_goal - self.v_blend, -0.05, 0.05))

        ex_idx = torch.where(on_st_up, torch.zeros_like(self.step_buf),
                 torch.where(on_st_dn, torch.ones_like(self.step_buf),
                 torch.where(is_str_l, torch.full_like(self.step_buf, 2),
                 torch.where(is_str_r, torch.full_like(self.step_buf, 3), torch.full_like(self.step_buf, 4)))))
        cad_core = self.blend.sample_cadence(self.v_blend)
        cad_ex = self.blend.ex_cad[ex_idx]
        cad = torch.where(use_extra, cad_ex, cad_core)
        self.phase.copy_(torch.remainder(self.phase + cad * 0.02, 1.0))

        q_c, qd_c, rz_c, pt_c, ee_c, _ = self.blend.sample(self.v_blend, self.phase)
        q_e, qd_e, rz_e, pt_e, ee_e = self.blend.sample_extra(ex_idx, self.phase)
        ue2 = use_extra.unsqueeze(-1)
        q_r = torch.where(ue2, q_e, q_c)
        qd_r = torch.where(ue2, qd_e, qd_c)
        rz_r = torch.where(use_extra, rz_e, rz_c)
        pt_r = torch.where(use_extra, pt_e, pt_c)
        ee_r = torch.where(ue2, ee_e, ee_c)

        # On weapon-overlay envs, replace upper-body reference with the tactical weapon pose!
        q_r[:, :25] = torch.where(self.is_weapon_env.unsqueeze(-1), self.wp_upper_tgt, q_r[:, :25])
        qd_r[:, :25] = torch.where(self.is_weapon_env.unsqueeze(-1), torch.zeros_like(qd_r[:, :25]), qd_r[:, :25])

        # Built-in Biomechanical Vestibulo-Collic Reflex (VCR) World-Horizon Head Stabilization on unarmed envs!
        # Exact 1:1 match across GPU training, Python CPU runtime, and C++20 runtime (zero sim-to-sim gap, native kp=55!).
        up_fwd_p = cy_p * up_w_pre[:, 0] + sy_p * up_w_pre[:, 1]
        up_lat_p = -sy_p * up_w_pre[:, 0] + cy_p * up_w_pre[:, 1]
        pel_p_pre = torch.atan2(up_fwd_p, torch.clamp(up_w_pre[:, 2], min=0.2))
        pel_r_pre = torch.atan2(up_lat_p, torch.clamp(up_w_pre[:, 2], min=0.2))
        th_p_pre = pel_p_pre + q_cur[:, 0] + q_cur[:, 3]
        th_r_pre = pel_r_pre - q_cur[:, 1] - q_cur[:, 4]
        hd_p_vcr = torch.where(on_st_dn, torch.full_like(th_p_pre, 0.16), torch.zeros_like(th_p_pre))
        unarmed_m = ~self.is_weapon_env
        q_r[:, 6] = torch.where(unarmed_m, torch.clamp(-0.56 * (th_p_pre - hd_p_vcr) - 0.015, -0.45, 0.42), q_r[:, 6])
        q_r[:, 7] = torch.where(unarmed_m, torch.clamp(+1.05 * th_r_pre, -0.38, 0.38), q_r[:, 7])
        q_r[:, 8] = torch.where(unarmed_m, torch.clamp(0.28 * dyaw_pre + 0.10 * self.cmd_wz, -0.35, 0.35), q_r[:, 8])
        q_r[:, 9] = torch.where(unarmed_m, torch.clamp(-0.44 * (th_p_pre - hd_p_vcr) - 0.010, -0.35, 0.32), q_r[:, 9])
        q_r[:, 10] = torch.where(unarmed_m, torch.clamp(0.20 * dyaw_pre + 0.08 * self.cmd_wz, -0.25, 0.25), q_r[:, 10])
        qd_r[:, 6:11] = torch.where(unarmed_m.unsqueeze(-1), torch.zeros_like(qd_r[:, 6:11]), qd_r[:, 6:11])

        self.q_ref.copy_(q_r)
        self.qd_ref.copy_(qd_r)
        self.rz_ref.copy_(rz_r)
        self.pitch_ref.copy_(pt_r)
        self.ee_ref.copy_(ee_r)
        # Apply Riglet flat AMP strongly on unarmed flat forward envs, softly on omni/stairs/weapons!
        self.amp_mask_buf.copy_(torch.where(use_extra | self.is_weapon_env | is_pivot, torch.full_like(self.amp_mask_buf, 0.25), torch.ones_like(self.amp_mask_buf)))

        self.act_filt.copy_(self.act_filt + self.alpha_vec * (act - self.act_filt))
        q_ff = self.q_ref + self.vel_lead_t * self.qd_ref
        q_des = torch.clamp(q_ff + self.act_scale * self.act_filt, self.jnt_min, self.jnt_max)
        # On weapon-overlay envs, mask head/neck+arms [6..24] so WeaponController owns aim while RL drives spine [0..5] + legs [25..38]!
        q_des[:, 6:25] = torch.where(self.is_weapon_env.unsqueeze(-1), self.wp_upper_tgt[:, 6:25], q_des[:, 6:25])
        q_eff = torch.clamp(q_cur + (q_des - q_cur) * self.strength_scale.unsqueeze(-1), self.jnt_min, self.jnt_max)
        self.q_tgt_new.copy_(q_eff)

        self.prev_lf_xy.copy_(self.xpos[:, self.l_foot_bid, 0:2])
        self.prev_rf_xy.copy_(self.xpos[:, self.r_foot_bid, 0:2])

        # ZERO pelvis god-forces! Only external shoves + simulated 3.2 kg firearm gravity & realistic burst recoil on weapon-overlay envs!
        self.xfrc.zero_()
        if not self.eval_mode:
            # 1. Occasional external thorax shoves for real 0N/0Nm balance recovery
            self.push_cd.sub_(1)
            trig = (self.push_cd <= 0) & (torch.rand(self.n_envs, device=self.device) < 0.06) & ((ppos[:, 2] - z_base) > 0.72)
            ang = torch.rand(self.n_envs, device=self.device) * 6.283
            mag = 95.0 + torch.rand(self.n_envs, device=self.device) * 125.0
            new_pv = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang), torch.full_like(mag, 20.0)], dim=-1)
            self.push_vec.copy_(torch.where(trig.unsqueeze(-1), new_pv, self.push_vec))
            self.push_timer.copy_(torch.where(trig, torch.full_like(self.push_timer, 3), self.push_timer))
            self.push_cd.copy_(torch.where(self.push_cd <= 0, torch.randint(70, 150, (self.n_envs,), device=self.device), self.push_cd))
            active_p = self.push_timer > 0
            self.xfrc[:, self.thorax_id, 0:3].copy_(torch.where(active_p.unsqueeze(-1), self.push_vec, self.xfrc[:, self.thorax_id, 0:3]))
            self.push_timer.copy_(torch.clamp(self.push_timer - 1, min=0))

            # 2. Simulated 3.2 kg cantilevered rifle weight on r_hand + realistic burst recoil on weapon-overlay envs!
            wp_m = self.is_weapon_env.float()
            self.xfrc[:, self.r_hand_id, 2].add_(-31.5 * wp_m)
            trig_rec = self.is_weapon_env & (self.wp_recoil_timer <= 0) & (torch.rand(self.n_envs, device=self.device) < 0.035)
            self.wp_recoil_timer.copy_(torch.where(trig_rec, torch.full_like(self.wp_recoil_timer, 2), self.wp_recoil_timer))
            rec_on = (self.wp_recoil_timer > 0).float() * wp_m
            self.xfrc[:, self.thorax_id, 0].add_(-115.0 * rec_on * cy_p)
            self.xfrc[:, self.thorax_id, 1].add_(-115.0 * rec_on * sy_p)
            self.wp_recoil_timer.copy_(torch.clamp(self.wp_recoil_timer - 1, min=0))

    def _post_physics(self):
        self.step_buf.add_(1)
        self.q_tgt_prev.copy_(self.q_tgt_new)

        obs, amp_f = self._compute_state()
        self._hist_tmp.copy_(self.amp_hist[:, 1:, :])
        self.amp_hist[:, :-1, :].copy_(self._hist_tmp)
        self.amp_hist[:, -1, :].copy_(amp_f)
        self.amp_win_buf.copy_(self.amp_hist[:, self.win_sel_t, :].reshape(self.n_envs, AMP_WINDOW_DIM))

        ppos = self.qpos[:, 0:3]
        fwd_w, up_w = quat_to_rot_cols_gpu(self.qpos[:, 3:7])
        up_z = up_w[:, 2]
        yaw = torch.atan2(fwd_w[:, 1], fwd_w[:, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)

        z_base, z_l, z_r, _, _, _, _ = self._sense_terrain_gpu(ppos, cy, sy)
        rz_rel = ppos[:, 2] - z_base

        ct, st = torch.cos(self.target_yaw), torch.sin(self.target_yaw)
        v_fwd_t = ct * self.qvel[:, 0] + st * self.qvel[:, 1]
        v_lat_t = -st * self.qvel[:, 0] + ct * self.qvel[:, 1]
        wz = self.qvel[:, 5]
        dyaw = wrap_pi_gpu(self.target_yaw - yaw)

        q_j = self.qpos[:, 7:46]
        qd_j = self.qvel[:, 6:45]
        dq_low = q_j[:, 25:39] - self.q_ref[:, 25:39]
        dq_up = q_j[:, 0:25] - self.q_ref[:, 0:25]
        dqd_k = (qd_j[:, self.amp_dof_idx_t] - self.qd_ref[:, self.amp_dof_idx_t]) * 0.1
        dee_k = amp_f[:, 48:63] - self.ee_ref
        dee_feet = dee_k[:, 9:15]  # l_foot + r_foot relative to local terrain!

        # 1. Sharp DeepMimic / PHC Imitation (feet + lower body always; upper body masked on weapon-overlay envs!)
        w_up_imit = torch.where(self.is_weapon_env, torch.full_like(up_z, 0.20), torch.ones_like(up_z))
        r_q = 2.20 * torch.exp(-1.15 * torch.sum(dq_low ** 2, dim=-1)) + 1.80 * w_up_imit * torch.exp(-2.60 * torch.sum(dq_up ** 2, dim=-1))
        r_qd = 0.70 * torch.exp(-1.5 * torch.mean(dqd_k ** 2, dim=-1))
        r_ee = torch.where(
            self.is_weapon_env,
            2.60 * torch.exp(-32.0 * torch.mean(dee_feet ** 2, dim=-1)),
            2.60 * torch.exp(-36.0 * torch.mean(dee_k ** 2, dim=-1)),
        )
        r_rz = 1.35 * torch.exp(-52.0 * (rz_rel - self.rz_ref) ** 2)

        # 2. Natural athletic pelvis poise & centripetal banking (0.0 Nm external torque!)
        up_fwd = cy * up_w[:, 0] + sy * up_w[:, 1]
        up_lat = -sy * up_w[:, 0] + cy * up_w[:, 1]
        wx_loc = cy * self.qvel[:, 3] + sy * self.qvel[:, 4]
        wy_loc = -sy * self.qvel[:, 3] + cy * self.qvel[:, 4]
        bank_tgt = torch.clamp(v_fwd_t * wz / 9.81, -0.26, 0.26)
        pitch_tgt = torch.sin(self.pitch_ref)
        r_rot = 2.60 * torch.exp(-55.0 * (up_lat - bank_tgt) ** 2 - 36.0 * (up_fwd - pitch_tgt) ** 2)
        r_angvel = 2.00 * torch.exp(-2.4 * (wx_loc ** 2 + wy_loc ** 2)) + 1.60 * torch.exp(-3.6 * ((wz - self.cmd_wz) ** 2))

        # 3. Crisp 360-Deg Command Velocity (forward, backpedal, lateral strafe, pivot!) + Heading Alignment
        v_cmd_mag = torch.hypot(self.cmd_vx, self.cmd_vy)
        is_omni_flat = (~self.is_stair_env) & ((self.cmd_vx < -0.20) | (torch.abs(self.cmd_vy) > 0.25))
        v_err2 = (v_fwd_t - self.cmd_vx) ** 2 + 3.40 * (v_lat_t - self.cmd_vy) ** 2
        omni_boost = torch.where(is_omni_flat, torch.full_like(up_z, 1.65), torch.ones_like(up_z))
        r_vel = omni_boost * (3.20 * torch.exp(-1.10 * v_err2) + 2.40 * torch.exp(-4.20 * v_err2))
        v_dot = v_fwd_t * self.cmd_vx + v_lat_t * self.cmd_vy
        v_ratio = torch.clamp(v_dot / torch.clamp(v_cmd_mag * v_cmd_mag, min=0.25), -0.35, 1.05)
        r_prog = (1.50 + 0.90 * is_omni_flat.float()) * v_ratio * (v_cmd_mag > 0.25).float() * (up_z > 0.78).float()
        vel_gate_std = torch.where(v_cmd_mag > 0.30, 0.22 + 0.78 * torch.exp(-0.65 * v_err2), torch.ones_like(v_fwd_t))
        vel_gate_omni = 0.06 + 0.94 * torch.exp(-2.10 * v_err2)
        vel_gate = torch.where(is_omni_flat, vel_gate_omni, vel_gate_std)
        r_head = 1.90 * torch.exp(-8.0 * (dyaw ** 2))

        # 4. Terrain-relative stance foot-slip + SOBER HUMAN WORLD-ATTITUDE (STRICTLY inside vel_gate -> zero stair-freeze!)
        lf_p = self.xpos[:, self.l_foot_bid, :]
        rf_p = self.xpos[:, self.r_foot_bid, :]
        lf_vxy2 = torch.sum(((lf_p[:, 0:2] - self.prev_lf_xy) / 0.02) ** 2, dim=-1)
        rf_vxy2 = torch.sum(((rf_p[:, 0:2] - self.prev_rf_xy) / 0.02) ** 2, dim=-1)
        lf_on = ((lf_p[:, 2] - z_l) < 0.088).float()
        rf_on = ((rf_p[:, 2] - z_r) < 0.088).float()
        valid_slip = (self.step_buf > 1).float()
        r_slip = -0.52 * valid_slip * (lf_on * torch.clamp(lf_vxy2, max=4.0) + rf_on * torch.clamp(rf_vxy2, max=4.0))

        # Soft anatomical joint-limit margin on spine [0:6]
        q_norm_sp = torch.abs((q_j[:, 0:6] - self.jnt_mid[0:6]) / self.jnt_half[0:6])
        r_lim = -0.80 * torch.sum(torch.clamp(q_norm_sp - 0.84, min=0.0) ** 2, dim=-1)

        # World-space sober thorax & head attitude computed directly from pelvis up_w + spine/neck angles (CUDA-Graph rock-solid!)
        # Exact verified joint signs: +q[0,3,6,9] -> +pitch (fwd), +q[1,4,7] -> -roll (tilts right; +up_lat = left tilt)
        pel_pitch = torch.atan2(up_fwd, torch.clamp(up_z, min=0.2))
        pel_roll = torch.atan2(up_lat, torch.clamp(up_z, min=0.2))
        th_pitch = pel_pitch + q_j[:, 0] + q_j[:, 3]
        th_roll = pel_roll - q_j[:, 1] - q_j[:, 4]
        hd_pitch = th_pitch + q_j[:, 6] + q_j[:, 9]
        hd_roll = th_roll - q_j[:, 7]
        in_st_up_r = self.is_stair_env & (ppos[:, 0] < 5.0)
        in_st_dn_r = self.is_stair_env & (ppos[:, 0] > 5.5)
        th_p_tgt = torch.where(
            self.is_weapon_env, torch.full_like(up_z, 0.12),
            torch.where(in_st_up_r, torch.full_like(up_z, 0.15),
            torch.where(in_st_dn_r, torch.full_like(up_z, 0.07),
            torch.where(is_omni_flat, torch.full_like(up_z, 0.075),
            torch.where(v_cmd_mag < 0.20, torch.full_like(up_z, 0.045),
            torch.where(self.cmd_vx > 2.60, torch.full_like(up_z, 0.14), torch.full_like(up_z, 0.09))))))
        )
        k_roll_th = torch.where(self.is_stair_env, torch.full_like(up_z, 55.0), torch.full_like(up_z, 90.0))
        r_sober_th_pos = 3.80 * torch.exp(-48.0 * (th_pitch - th_p_tgt) ** 2 - k_roll_th * (th_roll - bank_tgt) ** 2)
        r_sober_pen = (
            -4.2 * torch.clamp(torch.clamp(-th_pitch, min=0.0) ** 2, max=0.25)
            - 3.8 * (~self.is_stair_env).float() * torch.clamp((th_roll - bank_tgt) ** 2, max=0.25)
            - 2.2 * torch.clamp(torch.clamp(th_pitch - 0.24, min=0.0) ** 2, max=0.25)
            - 2.5 * self.is_weapon_env.float() * torch.clamp(th_roll ** 2, max=0.25)
        )

        # World-horizon level head gaze + clean opposite-phase arm tracking + calm upright idle stop (gated by vel_gate!)
        r_sober_hd_pos = 1.45 * w_up_imit * torch.exp(-48.0 * (hd_pitch ** 2) - 60.0 * (hd_roll ** 2))
        dq_arms = q_j[:, 11:25] - self.q_ref[:, 11:25]
        r_arms_pos = 1.40 * w_up_imit * torch.exp(-3.2 * torch.sum(dq_arms ** 2, dim=-1))
        is_idle_cmd = (~self.is_stair_env) & (v_cmd_mag < 0.15) & (torch.abs(self.cmd_wz) < 0.15)
        r_idle_poise = 1.80 * is_idle_cmd.float() * torch.exp(-14.0 * (v_fwd_t ** 2 + v_lat_t ** 2) - 90.0 * (th_roll ** 2) - 50.0 * (th_pitch - 0.045) ** 2)

        # Bounded stance-width & zero-weave penalties (flat straight walking + stairs centerline!)
        lat_sep = -sy * (lf_p[:, 0] - rf_p[:, 0]) + cy * (lf_p[:, 1] - rf_p[:, 1])
        is_strafe_cmd = (~self.is_stair_env) & (torch.abs(self.cmd_vy) > 0.25)
        is_straight_flat = (~self.is_stair_env) & (~is_strafe_cmd) & (torch.abs(self.turn_rate) < 0.10)
        r_step_w = -12.0 * is_straight_flat.float() * torch.clamp(torch.clamp(0.14 - lat_sep, min=0.0) ** 2, max=0.09)
        r_noweave = -2.8 * is_straight_flat.float() * torch.clamp(v_lat_t ** 2, max=0.6) - 1.5 * self.is_stair_env.float() * torch.clamp(v_lat_t ** 2, max=0.5)
        r_spine_sym = -2.8 * torch.clamp(q_j[:, 1] ** 2 + q_j[:, 4] ** 2, max=0.25) - 3.2 * torch.clamp(torch.clamp(-(q_j[:, 0] + q_j[:, 3]), min=0.0) ** 2, max=0.25)
        r_hunch = r_sober_pen + r_step_w + r_noweave + r_spine_sym

        # 5. Anti-jitter smoothness
        act_cur = torch.clamp(self._act_in, -1.0, 1.0)
        d1_act = torch.mean((act_cur - self.prev_act) ** 2, dim=-1)
        d2_act = torch.mean((act_cur - 2.0 * self.prev_act + self.prev2_act) ** 2, dim=-1)
        dtau = torch.mean(((self.act_force - self.prev_force) / self.gear_t) ** 2, dim=-1)
        tau_norm = torch.mean((self.act_force / self.gear_t) ** 2, dim=-1)
        qdd_norm = torch.mean(((qd_j - self.prev_qd) / 15.0) ** 2, dim=-1)

        self.prev2_act.copy_(self.prev_act)
        self.prev_act.copy_(act_cur)
        self.prev_force.copy_(self.act_force)
        self.prev_qd.copy_(qd_j)

        valid_sm = (self.step_buf > 2).float()
        r_smooth = valid_sm * (-2.2 * d1_act - 3.8 * d2_act - 8.0 * dtau - 1.0 * qdd_norm - 0.30 * tau_norm)

        r_form = vel_gate * (r_q + r_qd + r_ee + r_rz + r_rot + r_angvel + r_sober_th_pos + r_sober_hd_pos + r_arms_pos + r_idle_poise + 0.50)
        r_stair_prog = 2.25 * self.is_stair_env.float() * torch.clamp(ppos[:, 0] / 8.5, 0.0, 1.0) * (up_z > 0.78).float()
        # Strong stair lane lock around each env's own spawn_y_ref (eliminates stair weaving cleanly!) + grounded descent step contact
        r_stair_ctr = 1.65 * self.is_stair_env.float() * torch.exp(-20.0 * (ppos[:, 1] - self.spawn_y_ref) ** 2) * (up_z > 0.78).float()
        in_st_dn = self.is_stair_env & (ppos[:, 0] > 5.5) & (ppos[:, 0] < 8.4)
        r_stair_air = -0.45 * in_st_dn.float() * (1.0 - lf_on) * (1.0 - rf_on)
        reward = 0.28 * (r_form + r_vel + r_prog + r_head + r_slip + r_lim + r_hunch + r_smooth + r_stair_prog + r_stair_ctr + r_stair_air)

        bad_num = torch.isnan(self.qpos).any(dim=-1) | torch.isnan(self.qvel).any(dim=-1) | (rz_rel > 2.4)
        fallen = (rz_rel < 0.42) | (up_z < 0.35) | bad_num
        # Reset stair envs cleanly once they walk past the staircase end (x > 9.2m) so they keep cycling stairs!
        stair_done = self.is_stair_env & (ppos[:, 0] > 9.2)
        timeout = (self.step_buf >= self.max_steps) | stair_done
        dones = fallen | timeout
        reward = torch.where(fallen, torch.full_like(reward, -1.5), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=6.0, neginf=-2.0)

        self._rew_buf.copy_(reward)
        self._done_buf.copy_(dones)

        self._reset_masked(dones)
        obs_reset, _ = self._compute_state(use_ref_ee=True)
        self.obs_buf.copy_(torch.where(dones.unsqueeze(-1), obs_reset, obs))

    def step(self, actions: torch.Tensor):
        self._act_in.copy_(actions)
        self._pre_graph.replay()
        wp.capture_launch(self.step_graph)
        self._post_graph.replay()
        return self.obs_buf, self._rew_buf, self._done_buf, self.amp_win_buf
