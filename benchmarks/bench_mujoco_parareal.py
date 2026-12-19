"""
Reproducible Benchmark 1: Parallel-in-Time Parareal vs. Native C++ DeepMind MuJoCo Rollout.
Uses an underdamped, fast-excitation 7-DOF arm where coarse stepping alone (dt_coarse = 2.0 ms)
incurs a large 1.05 deg (0.0183 rad) trajectory error, and checks accuracy across ALL 60,000
fine timesteps (not just slab boundaries).
Run: python benchmarks/bench_mujoco_parareal.py
"""
from time import perf_counter
import numpy as np
import mujoco
from mujoco import rollout
from robotics_accel import parareal_rollout

ARM_XML = """
<mujoco model="7dof_underdamped_arm">
  <option timestep="{dt}" integrator="Euler" gravity="0 0 -9.81"/>
  <default>
    <joint damping="0.25" armature="0.05"/>
    <geom type="capsule"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="link1" pos="0 0 0.333">
      <inertial pos="0 0 0" mass="4.97" diaginertia="0.70 0.70 0.01"/>
      <joint name="j1" axis="0 0 1"/>
      <geom fromto="0 0 -0.15 0 0 0.15" size="0.06"/>
      <body name="link2" pos="0 0 0.15">
        <inertial pos="0 0 0.15" mass="3.22" diaginertia="0.30 0.30 0.01"/>
        <joint name="j2" axis="0 1 0"/>
        <geom fromto="0 0 0 0 0 0.316" size="0.055"/>
        <body name="link3" pos="0 0 0.316">
          <inertial pos="0 0 0.1" mass="3.22" diaginertia="0.25 0.25 0.01"/>
          <joint name="j3" axis="0 0 1"/>
          <geom fromto="0 0 0 0 0 0.20" size="0.05"/>
          <body name="link4" pos="0.08 0 0.20">
            <inertial pos="0 0 0.15" mass="3.58" diaginertia="0.25 0.25 0.01"/>
            <joint name="j4" axis="0 -1 0"/>
            <geom fromto="0 0 0 -0.08 0 0.30" size="0.048"/>
            <body name="link5" pos="-0.08 0 0.30">
              <inertial pos="0 0 0.1" mass="1.22" diaginertia="0.10 0.10 0.01"/>
              <joint name="j5" axis="0 0 1"/>
              <geom fromto="0 0 0 0 0 0.20" size="0.042"/>
              <body name="link6" pos="0 0 0.20">
                <inertial pos="0 0 0.05" mass="1.66" diaginertia="0.06 0.06 0.01"/>
                <joint name="j6" axis="0 1 0"/>
                <geom fromto="0 0 0 0.08 0 0.10" size="0.038"/>
                <body name="link7" pos="0.08 0 0.10">
                  <inertial pos="0 0 0.05" mass="0.73" diaginertia="0.02 0.02 0.01"/>
                  <joint name="j7" axis="0 0 1"/>
                  <geom fromto="0 0 0 0 0 0.10" size="0.032"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="120" kv="4.0"/>
    <position name="a2" joint="j2" kp="120" kv="4.0"/>
    <position name="a3" joint="j3" kp="100" kv="3.5"/>
    <position name="a4" joint="j4" kp="100" kv="3.5"/>
    <position name="a5" joint="j5" kp="50"  kv="2.0"/>
    <position name="a6" joint="j6" kp="50"  kv="2.0"/>
    <position name="a7" joint="j7" kp="25"  kv="1.0"/>
  </actuator>
</mujoco>
"""


def target_ctrl_vec(t_arr: np.ndarray) -> np.ndarray:
    return np.stack([
        0.9 * np.sin(2.5 * t_arr),
        0.6 * np.cos(2.0 * t_arr) - 0.3,
        0.8 * np.sin(3.0 * t_arr + 0.4),
        -1.2 + 0.5 * np.sin(2.7 * t_arr),
        0.9 * np.cos(3.3 * t_arr),
        1.4 + 0.5 * np.sin(2.2 * t_arr),
        0.7 * np.sin(3.8 * t_arr),
    ], axis=-1).astype(np.float64)


def run_benchmark(T=6.0, dt_fine=0.0001, dt_coarse=0.002, n_slabs=12):
    model_f = mujoco.MjModel.from_xml_string(ARM_XML.format(dt=dt_fine))
    model_c = mujoco.MjModel.from_xml_string(ARM_XML.format(dt=dt_coarse))
    nq = model_f.nq
    nstate = mujoco.mj_stateSize(model_f, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    slab_T = T / n_slabs
    steps_f = int(round(slab_T / dt_fine))
    steps_c = int(round(slab_T / dt_coarse))
    total_f = steps_f * n_slabs

    ctrl_f_all = target_ctrl_vec(np.arange(total_f) * dt_fine)
    ctrl_f_slabs = ctrl_f_all.reshape(n_slabs, steps_f, 7)
    ctrl_c_slabs = target_ctrl_vec(np.arange(n_slabs * steps_c) * dt_coarse).reshape(n_slabs, steps_c, 7)

    init_state = np.zeros((1, nstate), dtype=np.float64)
    init_state[0, 1 : 1 + nq] = target_ctrl_vec(np.array([0.0]))[0]

    data_ref = mujoco.MjData(model_f)
    data_c = mujoco.MjData(model_c)
    datas_f = [mujoco.MjData(model_f) for _ in range(n_slabs)]

    # Warmup C++ rollout engine & persistent thread pool
    _ = rollout.rollout(model_f, data_ref, init_state, ctrl_f_all[:100][None, :, :])
    _ = rollout.rollout(model_f, datas_f, np.repeat(init_state, n_slabs, axis=0), ctrl_f_slabs[:, :20, :], persistent_pool=True)

    # Serial native C++ MuJoCo reference
    t0 = perf_counter()
    states_ref, _ = rollout.rollout(model_f, data_ref, init_state, ctrl_f_all[None, :, :])
    t_serial = perf_counter() - t0
    Y_ref = np.vstack([init_state, states_ref[0, steps_f - 1 :: steps_f, :]])

    # Round 0: Coarse dt alone (proves fine dt is genuinely needed)
    Yc = np.zeros((n_slabs + 1, nstate))
    Yc[0] = init_state[0]
    for s in range(n_slabs):
        stc, _ = rollout.rollout(model_c, data_c, Yc[s : s + 1], ctrl_c_slabs[s : s + 1])
        Yc[s + 1] = stc[0, -1]
    r0_err = float(np.max(np.abs(Yc[:, 1 : 1 + nq] - Y_ref[:, 1 : 1 + nq])))

    print(f"MuJoCo {mujoco.__version__} | 7-DOF Underdamped Arm | T={T:.1f}s ({total_f} fine steps, P={n_slabs})")
    print(f"Serial Native C++ MuJoCo: {t_serial*1e3:.2f} ms")
    print(f"Round 0 (dt_coarse={dt_coarse*1e3:.1f} ms alone): max |dq| = {r0_err:.4f} rad ({np.degrees(r0_err):.2f} deg)\n")
    print(f"{'Round':>6} | {'Wall Time':>10} | {'Speedup':>8} | {'Max |dq| (All 60k Steps)':>26}")
    print("-" * 60)
    for r in [1, 2, 3, 4]:
        res = parareal_rollout(
            model_f, model_c, init_state, ctrl_f_slabs, ctrl_c_slabs,
            n_slabs=n_slabs, tol=0.0, max_rounds=r, datas_fine=datas_f, data_coarse=data_c,
        )
        st_f_full, _ = rollout.rollout(model_f, datas_f, res.slab_states[:-1], ctrl_f_slabs, persistent_pool=True)
        all_step_err = float(np.max(np.abs(st_f_full.reshape(-1, nstate)[:, 1 : 1 + nq] - states_ref[0, :, 1 : 1 + nq])))
        print(f"{r:>6} | {res.wall_s*1e3:>7.2f} ms | {t_serial/res.wall_s:>7.2f}x | {all_step_err:>12.2e} rad ({np.degrees(all_step_err):.5f} deg)")


if __name__ == "__main__":
    run_benchmark()
