"""
Biomechanical Bone Structural Tolerance & Fracture Monitor.

Uses MuJoCo post-constraint internal spatial forces (cfrc_int) and external contact
impulses (cfrc_ext) to compute per-bone axial compression (N), transverse shear (N),
bending/torsional moment (Nm), combined yield stress ratio, and Miner's fatigue damage.
"""

from dataclasses import dataclass
import json
import os
import numpy as np
import mujoco


@dataclass
class ToleranceConfig:
    tolerance_scale: float = 1.0  # 1.0 = physiological human cortical bone, 0.55 = fragile, 2.5 = superhuman
    fracture_enabled: bool = True
    fatigue_rate: float = 0.015


class BoneToleranceMonitor:
    """Computes real-time bone loads and detects structural yield / fractures across all 19 bone groups."""

    # Primary longitudinal axis of each bone in its body-local MuJoCo frame
    BONE_LONG_AXIS = {
        "pelvis": np.array([0.0, 1.0, 0.0]),
        "lumbar": np.array([0.0, 0.0, 1.0]),
        "thorax": np.array([0.0, 0.0, 1.0]),
        "neck": np.array([0.0, 0.0, 1.0]),
        "head": np.array([0.0, 0.0, 1.0]),
        "l_upper_arm": np.array([0.0, 0.0, 1.0]),
        "l_forearm": np.array([0.0, 0.0, 1.0]),
        "l_hand": np.array([0.0, 0.0, 1.0]),
        "r_upper_arm": np.array([0.0, 0.0, 1.0]),
        "r_forearm": np.array([0.0, 0.0, 1.0]),
        "r_hand": np.array([0.0, 0.0, 1.0]),
        "l_thigh": np.array([0.0, 0.0, 1.0]),
        "l_shin": np.array([0.0, 0.0, 1.0]),
        "l_foot": np.array([1.0, 0.0, 0.0]),
        "l_toes": np.array([1.0, 0.0, 0.0]),
        "r_thigh": np.array([0.0, 0.0, 1.0]),
        "r_shin": np.array([0.0, 0.0, 1.0]),
        "r_foot": np.array([1.0, 0.0, 0.0]),
        "r_toes": np.array([1.0, 0.0, 0.0]),
    }

    def __init__(self, model: mujoco.MjModel, manifest_path: str, config: ToleranceConfig | None = None):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.config = config or ToleranceConfig()
        self.bodies = manifest["bodies"]
        self.n_bodies = len(self.bodies)
        self.body_names = [b["name"] for b in self.bodies]
        self.mj_body_ids = np.array(
            [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in self.body_names],
            dtype=np.int32,
        )

        self.max_comp = np.array([b["tolerance"]["max_compression_N"] for b in self.bodies], dtype=np.float64)
        self.max_bend = np.array([b["tolerance"]["max_bending_Nm"] for b in self.bodies], dtype=np.float64)
        self.max_impact = np.array([b["tolerance"]["max_impact_N"] for b in self.bodies], dtype=np.float64)
        self.local_axes = np.array([self.BONE_LONG_AXIS[name] for name in self.body_names], dtype=np.float64)

        # Actuator -> attached bodies map in exact MuJoCo model.nu order for fracture muscle impairment
        self.actuator_body_indices = []
        name_to_idx = {n: i for i, n in enumerate(self.body_names)}
        mus_by_id = {m["id"]: (name_to_idx[m["bodyA"]], name_to_idx[m["bodyB"]]) for m in manifest["muscles"]}
        for a_idx in range(model.nu):
            m_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a_idx)
            self.actuator_body_indices.append(mus_by_id.get(m_name, (0, 0)))

        self.reset()

    def reset(self):
        self.stress_ratio = np.zeros(self.n_bodies, dtype=np.float64)
        self.smoothed_stress = np.zeros(self.n_bodies, dtype=np.float64)
        self.axial_N = np.zeros(self.n_bodies, dtype=np.float64)
        self.bending_Nm = np.zeros(self.n_bodies, dtype=np.float64)
        self.impact_N = np.zeros(self.n_bodies, dtype=np.float64)
        self.fatigue = np.zeros(self.n_bodies, dtype=np.float64)
        self.fractured = np.zeros(self.n_bodies, dtype=bool)
        self.peak_stress_ever = 0.0
        self.fracture_events = []

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, dt: float = 0.002, bend_scale: float = 1.0):
        # Populate internal constraint spatial forces (cfrc_int) & external contact forces (cfrc_ext)
        mujoco.mj_rnePostConstraint(model, data)

        scale = max(self.config.tolerance_scale, 0.1)
        cfrc_int = data.cfrc_int[self.mj_body_ids]  # (19, 6) [rot(3), trans(3)] centered at subtree_com[root]
        cfrc_ext = data.cfrc_ext[self.mj_body_ids]  # (19, 6) centered at subtree_com[root]
        xmats = data.xmat[self.mj_body_ids].reshape(self.n_bodies, 3, 3)
        xipos = data.xipos[self.mj_body_ids]
        com_ref = data.subtree_com[self.mj_body_ids[0]]

        # World-space longitudinal axis for each bone
        world_axes = np.einsum("bij,bj->bi", xmats, self.local_axes)

        forces = cfrc_int[:, 3:]
        # Shift spatial torque from subtree_com[root] to each bone's own inertial center xipos[b]
        torques = cfrc_int[:, :3] - np.cross(xipos - com_ref, forces)
        ext_forces = np.linalg.norm(cfrc_ext[:, 3:], axis=1)

        axial = np.abs(np.sum(forces * world_axes, axis=1))
        # Bending moment is perpendicular torque to bone shaft + smaller contribution from torsion
        t_axial = np.sum(torques * world_axes, axis=1, keepdims=True) * world_axes
        bending = np.linalg.norm(torques - t_axial, axis=1) + 0.55 * np.abs(np.sum(torques * world_axes, axis=1))

        # Ignore pelvis freejoint artifact on cfrc_int[0] by using combined lower-limb reaction / contact
        axial[0] = np.maximum(axial[1] + axial[11] + axial[15], ext_forces[0]) * 0.5
        bending[0] = np.maximum(bending[1], 0.5 * (bending[11] + bending[15]))

        # Combined biomechanical interaction stress index (Von Mises-like yield criterion)
        comp_term = axial / (self.max_comp * scale)
        bend_term = (bending * bend_scale) / (self.max_bend * scale)
        imp_term = ext_forces / (self.max_impact * scale)
        raw_ratio = np.maximum(np.sqrt(comp_term ** 2 + bend_term ** 2), imp_term)

        # Clamp brief 2ms numerical contact spikes with physiological 45ms cortical impulse integration
        alpha = float(1.0 - np.exp(-max(dt, 1e-4) / 0.045))
        self.smoothed_stress = (1.0 - alpha) * self.smoothed_stress + alpha * raw_ratio
        self.stress_ratio = raw_ratio
        self.axial_N = axial
        self.bending_Nm = bending
        self.impact_N = ext_forces

        # Cumulative micro-fatigue above 65% yield (with physiological recovery decay under normal load)
        excess = np.maximum(self.smoothed_stress - 0.65, 0.0)
        recovery = np.where(self.smoothed_stress < 0.55, 0.18 * dt, 0.0)
        self.fatigue = np.clip(self.fatigue + (excess ** 2) * self.config.fatigue_rate * (dt / 0.002) - recovery, 0.0, 1.5)

        effective_stress = np.maximum(self.smoothed_stress, self.fatigue)
        self.peak_stress_ever = max(self.peak_stress_ever, float(np.max(self.smoothed_stress)))

        if self.config.fracture_enabled and data.time > 0.04:
            newly_broken = (effective_stress >= 1.0) & (~self.fractured)
            if np.any(newly_broken):
                for idx in np.where(newly_broken)[0]:
                    self.fractured[idx] = True
                    self.fracture_events.append({
                        "time": round(float(data.time), 3),
                        "body": self.body_names[idx],
                        "clinical": self.bodies[idx]["tolerance"]["clinical"],
                        "stress_ratio": round(float(raw_ratio[idx]), 3),
                        "axial_N": round(float(axial[idx]), 1),
                        "bending_Nm": round(float(bending[idx]), 1),
                    })

    def get_muscle_impairment_mask(self, fractured_scale: float = 0.18) -> np.ndarray:
        """Return multiplier [0..1] per muscle actuator based on fractured attachment bones."""
        if not self.config.fracture_enabled or not np.any(self.fractured):
            return np.ones(len(self.actuator_body_indices), dtype=np.float64)
        mask = np.ones(len(self.actuator_body_indices), dtype=np.float64)
        for i, (bA, bB) in enumerate(self.actuator_body_indices):
            if self.fractured[bA] or self.fractured[bB]:
                mask[i] = fractured_scale  # impaired muscle tension when bone anchor fractures
        return mask

    def has_leg_fracture(self) -> bool:
        """True if any weight-bearing lower-limb bone (pelvis, thighs, shins, feet) is fractured."""
        leg_names = {"pelvis", "l_thigh", "l_shin", "l_foot", "r_thigh", "r_shin", "r_foot"}
        return any(bool(self.fractured[i]) for i, n in enumerate(self.body_names) if n in leg_names)

    def heal(self):
        """Heal all bone fractures and clear micro-fatigue without moving the character."""
        self.fractured[:] = False
        self.fatigue[:] = 0.0
        self.smoothed_stress[:] = 0.0
        self.fracture_events.clear()

    def summary(self) -> dict:
        peak_idx = int(np.argmax(self.smoothed_stress))
        return {
            "peak_body": self.body_names[peak_idx],
            "peak_stress": float(self.smoothed_stress[peak_idx]),
            "raw_peak_stress": float(np.max(self.stress_ratio)),
            "any_fractured": bool(np.any(self.fractured)),
            "fracture_count": int(np.sum(self.fractured)),
            "fracture_events": self.fracture_events[-6:],
        }
