"""
CYBR MOTION — Standalone Python Physics Verification Suite.
Validates zero external repo coupling, full-gravity VMC (ext_Fz=0), turn-in-place stepping,
6-point external BVH terrain perception, and repeatable knockdown -> floor get-up -> walk-out.
"""

import os
import sys
import numpy as np
import mujoco

# Strictly import ONLY from cybr-motion/python (zero dependency on any other repo!)
PY_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "python"))
sys.path.insert(0, PY_ROOT)

from cybr_motion import (
    CommercialActiveRagdoll,
    HumanoidAnatomyEnv,
    RagdollShmPacket,
    WeaponCommand,
    WeaponController,
    WeaponStance,
    build_motion_env,
    make_weapon_xml_injector,
    reset_character,
    sync_world_proxies,
)


def test_full_gravity_walk_and_turn_in_place():
    env, floor_mid, wall_mids, _ = build_motion_env()
    ar = CommercialActiveRagdoll(env)
    shm = RagdollShmPacket()
    shm.reset_pos_mj[:] = (0.0, 5.2, 0.0)
    shm.reset_yaw_mj = -np.pi / 2.0
    shm.terrain_z_mj[:] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    shm.floor_normal_mj[:] = (0.0, 0.0, 1.0)
    shm.wall_count = 0
    reset_character(env, ar, floor_mid, wall_mids, shm)

    # 1. Stationary 180-deg pivot turn: verify turn-in-place stepping lifts feet & turns smoothly!
    turn_foot_lifts = []
    for _ in range(75):  # 1.5s at 50Hz
        ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm)
        mujoco.mj_forward(env.model, env.data)
        ar.step(v_tgt=0.0, wz_tgt=1.65, allow_ko=True, external_terrain_z=ext_tz)
        lz = float(env.data.xpos[env.l_foot_id, 2])
        rz = float(env.data.xpos[env.r_foot_id, 2])
        turn_foot_lifts.append(max(lz, rz))
    R_end = env.data.xmat[env.pelvis_id].reshape(3, 3)
    yaw_end = float(np.arctan2(R_end[1, 0], R_end[0, 0]))
    yaw_delta = abs(float((yaw_end - (-np.pi / 2.0) + np.pi) % (2.0 * np.pi) - np.pi))
    max_turn_lift = max(turn_foot_lifts)
    print(f"[PASS/CHECK] Turn-in-place: yaw_delta={np.degrees(yaw_delta):.1f} deg, max_foot_z={max_turn_lift:.3f} m")
    assert yaw_delta > 1.3, f"Expected significant turn-in-place rotation, got {yaw_delta:.2f} rad"
    assert max_turn_lift > 0.085, f"Expected feet to lift during pivot step, max_z={max_turn_lift:.3f}"

    # 2. Reset & test full-gravity walk (ext_Fz == 0 N, high real GRF, zero fractures)
    reset_character(env, ar, floor_mid, wall_mids, shm)
    grfs, ext_fzs, spds = [], [], []
    for k in range(120):  # 2.4s
        ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm)
        mujoco.mj_forward(env.model, env.data)
        tel = ar.step(v_tgt=1.55, wz_tgt=0.0, allow_ko=True, external_terrain_z=ext_tz)
        if k >= 30:
            grfs.append(float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7])))
            ext_fzs.append(float(ar.last_ext_fz))
            spds.append(float(tel["spd"]))
    mean_grf = float(np.mean(grfs))
    mean_ext = float(np.mean(ext_fzs))
    mean_spd = float(np.mean(spds[30:]))
    print(f"[PASS/CHECK] Full-gravity walk: mean_spd={mean_spd:.2f} m/s, GRF={mean_grf:.0f} N, ext_Fz={mean_ext:.1f} N, frac={tel['frac']}")
    assert mean_spd > 1.20, f"Walk too slow: {mean_spd:.2f}"
    assert mean_grf > 600.0, f"GRF too low for full gravity: {mean_grf:.0f} N"
    assert mean_ext < 5.0, f"Expected zero steady upward assist, got {mean_ext:.1f} N"
    assert int(tel["frac"]) == 0, f"Unexpected fracture: {tel['frac']}"

    # 2B. Verify 360-deg Omnidirectional Strafe Left, Strafe Right, and Backpedal (zero fall, zero fractures!)
    reset_character(env, ar, floor_mid, wall_mids, shm)
    x0, y0 = float(env.data.qpos[0]), float(env.data.qpos[1])
    for _ in range(70):  # Strafe left (+Y_local; at yaw=-pi/2, +Y_local = +X_world!)
        ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm)
        mujoco.mj_forward(env.model, env.data)
        tel = ar.step(v_tgt=0.0, vy_tgt=1.25, wz_tgt=0.0, allow_ko=True, external_terrain_z=ext_tz)
    dx_left = float(env.data.qpos[0]) - x0
    assert dx_left > 0.75 and env.data.qpos[2] > 0.78 and int(tel["frac"]) == 0, f"Strafe left failed: dx={dx_left:.2f}, pz={env.data.qpos[2]:.2f}"
    for _ in range(90):  # Instant +1.25 -> -1.25 m/s cut reversal & sustained right strafe (-X_world)
        ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm)
        mujoco.mj_forward(env.model, env.data)
        tel = ar.step(v_tgt=0.0, vy_tgt=-1.25, wz_tgt=0.0, allow_ko=True, external_terrain_z=ext_tz)
    dx_right = float(env.data.qpos[0]) - (x0 + dx_left)
    assert dx_right < -0.95 and env.data.qpos[2] > 0.78 and int(tel["frac"]) == 0, f"Strafe right failed: dx={dx_right:.2f}, pz={env.data.qpos[2]:.2f}"
    y_pre_back = float(env.data.qpos[1])
    for _ in range(70):  # Backpedal (-X_local; at yaw=-pi/2, -X_local = +Y_world!)
        ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm)
        mujoco.mj_forward(env.model, env.data)
        tel = ar.step(v_tgt=-1.15, vy_tgt=0.0, wz_tgt=0.0, allow_ko=True, external_terrain_z=ext_tz)
    dy_back = float(env.data.qpos[1]) - y_pre_back
    print(f"[PASS/CHECK] 360-deg Omni: strafe_L={dx_left:+.2f} m, strafe_R={dx_right:+.2f} m, backpedal={dy_back:+.2f} m, pz={env.data.qpos[2]:.2f} m, frac={tel['frac']}")
    assert dy_back > 0.70 and env.data.qpos[2] > 0.78 and int(tel["frac"]) == 0, f"Backpedal failed: dy={dy_back:.2f}, pz={env.data.qpos[2]:.2f}"

    # 3. Verify external 6-point BVH terrain curb & drop perception
    terr_curb = ar._sense_terrain_and_obstacles(
        env.data.qpos[0:3],
        -np.pi / 2.0,
        external_terrain_z=np.array([0.0, 0.0, 0.0, 0.18, 0.18, 0.0], dtype=np.float64),
    )
    terr_drop = ar._sense_terrain_and_obstacles(
        np.array([0.0, 2.0, 1.45]),
        -np.pi / 2.0,
        external_terrain_z=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64),
    )
    print(f"[PASS/CHECK] External 6-pt terrain: curb step_up={terr_curb['step_up']:.3f} m, drop_h={terr_drop['drop_h']:.3f} m")
    assert abs(terr_curb["step_up"] - 0.18) < 1e-4
    assert terr_drop["drop_h"] > 0.40

    # 4. Verify repeatable knockdown -> floor get-up -> walk-out
    for round_i in range(2):
        saw_ko = False
        saw_getup = False
        saw_getup_done = False
        for k in range(260):
            push_f = np.array([520.0, 720.0, 100.0]) if k < 9 else np.zeros(3)
            is_ko = (k == 0)
            v_cmd = 1.50 if k >= 210 else 0.0
            ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm, allow_close_walls=(not ar.ko_ragdoll and not env._getup_active))
            mujoco.mj_forward(env.model, env.data)
            tel = ar.step(v_tgt=v_cmd, wz_tgt=0.0, push_body=env.thorax_id, push_f=push_f, is_ko_hit=is_ko, allow_ko=True, external_terrain_z=ext_tz)
            saw_ko = saw_ko or bool(ar.ko_ragdoll)
            saw_getup = saw_getup or bool(env._getup_active)
            saw_getup_done = saw_getup_done or bool(ar.getup_completed)
        print(f"[PASS/CHECK] Knockdown round {round_i + 1}: saw_ko={saw_ko}, saw_getup={saw_getup}, saw_done={saw_getup_done}, pz={env.data.qpos[2]:.2f} m, spd={tel['spd']:.2f} m/s, frac={tel['frac']}")
        assert saw_ko and saw_getup and saw_getup_done, f"Incomplete KO->getup cycle in round {round_i + 1}"
        assert env.data.qpos[2] > 0.80, f"Not standing upright after get-up: pz={env.data.qpos[2]:.2f}"
        assert int(tel["frac"]) == 0, f"Fracture during knockdown/get-up round {round_i + 1}"

    # 5. Verify NaN/Inf input immunity (never poisons qpos or crashes MuJoCo!)
    reset_character(env, ar, floor_mid, wall_mids, shm)
    tel_nan = ar.step(v_tgt=float("nan"), vy_tgt=float("inf"), wz_tgt=float("-inf"), allow_ko=True)
    assert bool(np.all(np.isfinite(env.data.qpos))) and np.isfinite(ar.v_smooth), "NaN/Inf input poisoned simulation!"
    print(f"[PASS/CHECK] NaN/Inf input guard: qpos_finite=True, pz={env.data.qpos[2]:.3f} m")

    # 6. Verify multi-height independent per-foot pads on stairs (L foot +17cm higher than R foot!)
    shm.terrain_z_mj[:] = (0.085, 0.17, 0.00, 0.34, 0.51, 0.00)
    for _ in range(30):
        ext_tz = sync_world_proxies(env, floor_mid, wall_mids, shm)
        mujoco.mj_forward(env.model, env.data)
        tel_st = ar.step(v_tgt=0.85, wz_tgt=0.0, allow_ko=True, external_terrain_z=ext_tz)
    assert not ar.ko_ragdoll and int(tel_st["frac"]) == 0, "Multi-height stair foot pads failed!"
    print(f"[PASS/CHECK] Multi-height per-foot stair pads: pz={env.data.qpos[2]:.2f} m, frac={tel_st['frac']}")

    env.close()


def test_staircase_and_multi_height_parkour():
    env = HumanoidAnatomyEnv(
        course_id="stair_parkour_gauntlet",
        strip_visual_meshes=True,
        control_mode="gpu_specialist",
        allow_getup=True,
        rsi_prob=0.0,
        fracture_enabled=True,
    )
    env.reset(seed=0)
    ar = CommercialActiveRagdoll(env)
    ar.reset_state(yaw=0.0, init_pose=True)
    seen_modes: set[str] = set()
    stair_frames, stair_air = 0, 0
    max_frac = 0
    ever_ko = False
    step_hits = {
        f"obs_st_{s}": 0
        for s in ["up1", "up2", "up3", "up4", "up5", "up6", "dn1", "dn2", "dn3", "dn4", "dn5"]
    }
    foot_gids = {
        g for g in range(env.model.ngeom)
        if env.model.geom_bodyid[g] in (env.l_foot_id, env.r_foot_id)
    }
    for _ in range(1250):
        x = float(env.data.qpos[0])
        v_cmd = 1.48 if x < 8.4 else (2.75 if x < 26.8 else 0.0)
        tel = ar.step(v_tgt=v_cmd, wz_tgt=0.0, allow_ko=True, enable_parkour=True)
        max_frac = max(max_frac, int(tel["frac"]))
        if ar.ko_ragdoll:
            ever_ko = True
        if ar.parkour_mode:
            seen_modes.add(ar.parkour_mode)
        if 1.7 <= x <= 8.2:
            stair_frames += 1
            grf = float(np.sum(env.data.sensordata[0:3]) + np.sum(env.data.sensordata[4:7]))
            if grf < 20.0:
                stair_air += 1
        if 1.5 <= x <= 9.2:
            for ci in range(env.data.ncon):
                c = env.data.contact[ci]
                g1, g2 = int(c.geom1), int(c.geom2)
                if g1 in foot_gids or g2 in foot_gids:
                    other = g2 if g1 in foot_gids else g1
                    oname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other) or ""
                    if oname in step_hits:
                        step_hits[oname] += 1
    final_x = float(env.data.qpos[0])
    final_z = float(env.data.qpos[2])
    stair_air_pct = 100.0 * stair_air / max(stair_frames, 1)
    skipped_steps = [k for k, v in step_hits.items() if v == 0]
    print(f"[PASS/CHECK] Stair+Parkour Gauntlet: final_x={final_x:.2f} m, final_z={final_z:.2f} m, stair_air={stair_air_pct:.1f}%, skipped={skipped_steps}, modes={sorted(seen_modes)}, mus_share={tel.get('mus_share', 0.0):.2f}, frac={tel['frac']}, pkS={tel['pk_stress']:.2f}")
    assert final_x > 26.0, f"Expected full gauntlet completion (>26m), got {final_x:.2f}m"
    assert stair_air_pct < 10.0, f"Too much airborne stair skipping: {stair_air_pct:.1f}%"
    assert len(skipped_steps) == 0, f"Skipped stair treads: {skipped_steps}"
    assert {"hurdle", "vault", "mantle", "gap"}.issubset(seen_modes), f"Missing parkour modes: {seen_modes}"
    assert 0.0 < float(tel.get("mus_share", 0.0)) <= 1.0, f"Invalid muscle share telemetry: {tel.get('mus_share')}"
    assert int(tel["frac"]) == 0 and max_frac == 0, f"Unexpected fracture during stair+parkour: end={tel['frac']} max={max_frac}"
    assert not ever_ko, "Unexpected knockdown during stair+parkour gauntlet!"
    env.close()


def test_aether_studio_weapons_handling():
    for wid in ("cybr_mk18", "cybr_m4", "cybr_2011"):
        env = HumanoidAnatomyEnv(
            course_id="flat",
            strip_visual_meshes=True,
            control_mode="gpu_specialist",
            allow_getup=True,
            rsi_prob=0.0,
            fracture_enabled=True,
            xml_transform=make_weapon_xml_injector(wid, include_visual_mesh=False),
        )
        env.reset(seed=0)
        ar = CommercialActiveRagdoll(env)
        ar.reset_state(yaw=0.0, init_pose=True)
        wc = WeaponController(env, wid)
        m = env.model
        excl = {(min(int(m.exclude_signature[e]) >> 16, int(m.exclude_signature[e]) & 0xFFFF),
                 max(int(m.exclude_signature[e]) >> 16, int(m.exclude_signature[e]) & 0xFFFF)) for e in range(m.nexclude)}
        self_pairs = [
            (g1, g2) for g1 in range(m.ngeom) if m.geom_contype[g1] > 0 and m.geom_bodyid[g1] > 0 and m.body_mocapid[m.geom_bodyid[g1]] < 0
            for g2 in range(g1 + 1, m.ngeom) if m.geom_contype[g2] > 0 and m.geom_bodyid[g2] > 0 and m.body_mocapid[m.geom_bodyid[g2]] < 0
            and m.geom_bodyid[g1] != m.geom_bodyid[g2]
            and m.body_parentid[m.geom_bodyid[g1]] != m.geom_bodyid[g2]
            and m.body_parentid[m.geom_bodyid[g2]] != m.geom_bodyid[g1]
            and (min(int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2])), max(int(m.geom_bodyid[g1]), int(m.geom_bodyid[g2]))) not in excl
        ]
        ft = np.zeros(6)
        max_clip_mm = 0.0
        ferrs, aerrs = [], []
        for s in range(200):
            t = s * 0.02
            vx = 1.15 if t < 1.5 else 0.2
            vy = 0.0 if t < 1.5 else (1.05 if t < 2.8 else -1.05)
            reload_pulse = (wid == "cybr_mk18") and (s == 110)
            fire = (t > 0.5) and (int(t * 4) % 2 == 0) and (not wc.is_reloading)
            tel = ar.step(
                v_tgt=vx,
                vy_tgt=vy,
                wz_tgt=0.0,
                allow_ko=True,
                weapon_ctrl=wc,
                weapon_cmd=WeaponCommand(stance=WeaponStance.ADS, fire=fire, reload_pulse=reload_pulse),
            )
            if t > 0.45 and not wc.is_reloading:
                ferrs.append(wc.last_forend_err_m * 1000.0)
                aerrs.append(wc.last_aim_err_deg)
            if s % 5 == 0:
                for g1, g2 in self_pairs:
                    d = float(mujoco.mj_geomDistance(m, env.data, g1, g2, 0.04, ft))
                    if d < 0.0:
                        max_clip_mm = max(max_clip_mm, -d * 1000.0)
        mean_f = float(np.mean(ferrs))
        mean_a = float(np.mean(aerrs))
        print(f"[PASS/CHECK] Weapon {wid}: shots={wc.shots_fired}, pumps={wc.pumps_cycled}, reloads={wc.reloads_completed}, forend_err={mean_f:.1f} mm, aim_err={mean_a:.1f} deg, max_self_clip={max_clip_mm:.1f} mm, frac={tel['frac']}")
        assert wc.shots_fired >= 4, f"Expected shots fired for {wid}, got {wc.shots_fired}"
        if wid == "cybr_m4":
            assert wc.pumps_cycled >= 3, f"Expected M4 shotgun pump cycles, got {wc.pumps_cycled}"
        if wid == "cybr_mk18":
            assert wc.reloads_completed >= 1, f"Expected MK18 tactical reload completion, got {wc.reloads_completed}"
        assert max_clip_mm < 10.0, f"Self-clipping regression on {wid}: {max_clip_mm:.1f} mm"
        assert mean_f < 90.0, f"Forend IK error too high for {wid}: {mean_f:.1f} mm"
        assert mean_a < 18.0, f"Aim error too high for {wid}: {mean_a:.1f} deg"
        assert int(tel["frac"]) == 0, f"Fracture during {wid} handling"

        # Verify armed KO automatically releases weapon weld and completes 0-fracture floor get-up!
        if wid == "cybr_mk18":
            saw_drop = False
            saw_getup_done = False
            for k in range(280):
                push_f = np.array([500.0, 680.0, 90.0]) if k < 9 else np.zeros(3)
                tel_ko = ar.step(
                    v_tgt=0.0,
                    wz_tgt=0.0,
                    push_body=env.thorax_id,
                    push_f=push_f,
                    is_ko_hit=(k == 0),
                    allow_ko=True,
                    weapon_ctrl=wc,
                    weapon_cmd=WeaponCommand(stance=WeaponStance.ADS, fire=False),
                )
                saw_drop = saw_drop or bool(wc.is_dropped)
                saw_getup_done = saw_getup_done or bool(ar.getup_completed)
            print(f"[PASS/CHECK] Armed KO weapon drop + get-up ({wid}): dropped={saw_drop}, getup_done={saw_getup_done}, pz={env.data.qpos[2]:.2f} m, frac={tel_ko['frac']}")
            assert saw_drop, "Expected armed character to drop free-body weapon on KO!"
            assert saw_getup_done and env.data.qpos[2] > 0.78, f"Armed get-up failed: done={saw_getup_done}, pz={env.data.qpos[2]:.2f}"
            assert int(tel_ko["frac"]) == 0, f"Fracture during armed KO/get-up: {tel_ko['frac']}"
        env.close()


def test_phase2_zero_root_cc0_rl():
    """Verify Phase 2 V1/V2 pure-NumPy strict-CC0 Zero-Root-Force (0.0 N / 0.0 Nm) neural locomotion in 76-muscle Studio."""
    from cybr_motion import ZERO_ROOT_POLICY_NPZ, ZeroRootCC0Controller

    if not os.path.exists(ZERO_ROOT_POLICY_NPZ):
        print("[SKIP] test_phase2_zero_root_cc0_rl (cc0_zero_root_policy.npz not trained yet)")
        return

    env = HumanoidAnatomyEnv(
        course_id="flat",
        strip_visual_meshes=True,
        control_mode="gpu_specialist",
        allow_getup=False,
        rsi_prob=0.0,
        fracture_enabled=True,
    )
    env.reset(seed=0)
    ctrl = ZeroRootCC0Controller(env)
    ctrl.reset_state(yaw=0.0, init_pose=True)

    spds, grfs, pzs, upzs = [], [], [], []
    for k in range(250):  # 5.0s: idle -> walk -> jog -> decel with 0.0 N / 0.0 Nm pelvis forces!
        t = k * 0.02
        v_cmd = 1.45 if t < 2.2 else (2.55 if t < 4.0 else 1.10)
        wz = 0.35 if (2.4 <= t < 3.6) else 0.0
        push_f = np.array([0.0, 120.0, 10.0]) if (195 <= k < 198) else np.zeros(3)
        tel = ctrl.step(v_tgt=v_cmd, wz_tgt=wz, push_body=env.thorax_id, push_f=push_f)
        assert tel["pelvis_fxy_n"] == 0.0 and tel["pelvis_fz_n"] == 0.0 and tel["pelvis_tau_nm"] == 0.0
        spds.append(float(tel["spd"]))
        grfs.append(float(tel["grf_n"]))
        pzs.append(float(tel["pz"]))
        upzs.append(float(tel["up_z"]))

    print(
        f"[PASS/CHECK] Phase 2 Zero-Root CC0 RL Flat (0.0 N / 0.0 Nm): max_spd={max(spds):.2f} m/s, "
        f"min_pz={min(pzs):.2f} m, mean_upz={np.mean(upzs):.3f}, mean_GRF={np.mean(grfs):.0f} N, "
        f"mus_share={tel['mus_share']*100:.1f}%, frac={tel['frac']}"
    )
    assert min(pzs) > 0.60 and float(np.mean(upzs)) > 0.85, f"Zero-root RL fell: min_pz={min(pzs):.2f}, upz={np.mean(upzs):.3f}"
    assert max(spds) > 1.60, f"Zero-root RL failed to track jog speed: max_spd={max(spds):.2f}"
    assert int(tel["frac"]) == 0, f"Zero-root RL caused fractures: {tel['frac']}"

    if ctrl.is_v2:
        # V2 Test B: 360-Deg Omni (Strafe L/R, Backpedal, Pivot) at 0.0 N / 0.0 Nm
        ctrl.reset_state(yaw=0.0, init_pose=True)
        y0 = float(env.data.qpos[1])
        for _ in range(90):
            tel = ctrl.step(v_tgt=0.0, vy_tgt=0.95, wz_tgt=0.0)
            assert tel["pelvis_fxy_n"] == 0.0 and tel["pelvis_fz_n"] == 0.0 and tel["pelvis_tau_nm"] == 0.0
        dy_l = float(env.data.qpos[1]) - y0
        for _ in range(25):
            ctrl.step(v_tgt=0.0, vy_tgt=0.0, wz_tgt=0.0)
        x0 = float(env.data.qpos[0])
        for _ in range(110):
            tel = ctrl.step(v_tgt=-1.10, vy_tgt=0.0, wz_tgt=0.0)
        dx_b = x0 - float(env.data.qpos[0])
        yaw0 = float(np.arctan2(env.data.xmat[env.pelvis_id, 3], env.data.xmat[env.pelvis_id, 0]))
        for _ in range(75):
            tel = ctrl.step(v_tgt=0.0, vy_tgt=0.0, wz_tgt=1.30)
        yaw1 = float(np.arctan2(env.data.xmat[env.pelvis_id, 3], env.data.xmat[env.pelvis_id, 0]))
        dyaw_deg = abs(np.degrees((yaw1 - yaw0 + np.pi) % (2.0 * np.pi) - np.pi))
        print(f"[PASS/CHECK] Phase 2 V2 360-Omni (0N/0Nm): strafe_L={dy_l:+.2f} m, backpedal={dx_b:+.2f} m, pivot={dyaw_deg:.1f} deg, pz={env.data.qpos[2]:.2f} m, frac={tel['frac']}")
        assert dy_l > 0.35 and dx_b > 0.20 and dyaw_deg > 35.0 and float(env.data.qpos[2]) > 0.65 and int(tel["frac"]) == 0
    env.close()

    if ctrl.is_v2:
        # V2 Test C: Real Physical Staircase Ascent + Deck + Descent at 0.0 N / 0.0 Nm!
        env_st = HumanoidAnatomyEnv(
            course_id="stair_parkour_gauntlet",
            strip_visual_meshes=True,
            control_mode="gpu_specialist",
            allow_getup=False,
            rsi_prob=0.0,
            fracture_enabled=True,
        )
        env_st.reset(seed=0)
        c_st = ZeroRootCC0Controller(env_st)
        c_st.reset_state(x=0.80, y=0.0, yaw=0.0, init_pose=True)
        max_zg, max_pz, min_rel = 0.0, 0.0, 9.0
        for _ in range(650):
            x = float(env_st.data.qpos[0])
            vx_s = 0.95 if x < 5.8 else (0.82 if x < 8.6 else 0.0)
            tel_s = c_st.step(v_tgt=vx_s, wz_tgt=0.0)
            assert tel_s["pelvis_fxy_n"] == 0.0 and tel_s["pelvis_fz_n"] == 0.0 and tel_s["pelvis_tau_nm"] == 0.0
            max_zg = max(max_zg, float(tel_s["z_ground"]))
            max_pz = max(max_pz, float(tel_s["pz"]))
            min_rel = min(min_rel, float(tel_s["pz"]) - float(tel_s["z_ground"]))
        end_x = float(env_st.data.qpos[0])
        print(f"[PASS/CHECK] Phase 2 V2 Physical Stairs (0N/0Nm): end_x={end_x:.2f} m, max_zg={max_zg:.2f} m, max_pz={max_pz:.2f} m, min_rel_z={min_rel:.2f} m, frac={tel_s['frac']}")
        assert max_zg >= 0.98 and end_x >= 8.5 and min_rel > 0.65 and int(tel_s["frac"]) == 0
        env_st.close()

        # V2 Test D: Zero-Root Armed CYBR-MK18 Walk + Strafe + Turn + Ballistic Recoil (0.0 N / 0.0 Nm!)
        env_wp = HumanoidAnatomyEnv(
            course_id="flat",
            strip_visual_meshes=True,
            control_mode="gpu_specialist",
            allow_getup=False,
            rsi_prob=0.0,
            fracture_enabled=True,
            xml_transform=make_weapon_xml_injector("cybr_mk18", include_visual_mesh=False),
        )
        env_wp.reset(seed=0)
        c_wp = ZeroRootCC0Controller(env_wp)
        c_wp.reset_state(yaw=0.0, init_pose=True)
        wc = WeaponController(env_wp, weapon_id="cybr_mk18")
        q0_a = env_wp.data.qpos[env_wp.jnt_qadr].copy()
        for _ in range(12):
            wc.stance_blend = 1.0
            wc.apply_to_targets(q0_a, WeaponCommand(stance=WeaponStance.ADS, fire=False), 1.0, dt=0.02)
        env_wp.data.qpos[env_wp.jnt_qadr[6:25]] = q0_a[6:25]
        mujoco.mj_forward(env_wp.model, env_wp.data)
        wc.sync_weapon_to_hand()
        c_wp.q_tgt_prev = env_wp.data.qpos[env_wp.jnt_qadr].copy()
        min_pz_w = 9.0
        for k in range(220):
            vx_w = 1.05 if k < 95 else (0.0 if k < 170 else 1.05)
            vy_w = 0.0 if k < 95 else (0.75 if k < 170 else 0.0)
            wz_w = 0.35 if k >= 170 else 0.0
            wcmd = WeaponCommand(stance=WeaponStance.ADS, fire=((30 <= k <= 40) or (65 <= k <= 75) or (125 <= k <= 135) or (190 <= k <= 200)))
            tel_w = c_wp.step(v_tgt=vx_w, wz_tgt=wz_w, vy_tgt=vy_w, weapon_ctrl=wc, weapon_cmd=wcmd)
            assert tel_w["pelvis_fxy_n"] == 0.0 and tel_w["pelvis_fz_n"] == 0.0 and tel_w["pelvis_tau_nm"] == 0.0
            min_pz_w = min(min_pz_w, float(tel_w["pz"]))
        print(f"[PASS/CHECK] Phase 2 V2 Armed MK18 (0N/0Nm): shots={wc.shots_fired}, forend_err={wc.last_forend_err_m*1000:.1f} mm, min_pz={min_pz_w:.2f} m, frac={tel_w['frac']}")
        assert wc.shots_fired >= 8 and min_pz_w > 0.72 and int(tel_w["frac"]) == 0
        env_wp.close()


if __name__ == "__main__":
    test_full_gravity_walk_and_turn_in_place()
    test_staircase_and_multi_height_parkour()
    test_aether_studio_weapons_handling()
    test_phase2_zero_root_cc0_rl()
    print("=== ALL CYBR MOTION PYTHON PHYSICS TESTS PASSED ===")
