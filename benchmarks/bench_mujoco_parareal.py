"""
Reproducible Benchmark 1: Parallel-in-Time Parareal vs. Native C++ DeepMind MuJoCo Rollout.
Run: python benchmarks/bench_mujoco_parareal.py
"""
from time import perf_counter
import numpy as np
import mujoco
from mujoco import rollout
from robotics_accel import parareal_rollout

ARM_XML = """
<mujoco model="7dof_industrial_arm">
  <option timestep="{dt}" integrator="implicitfast" gravity="0 0 -9.81"/>
  <default>
    <joint damping="2.5" armature="0.1"/>
    <geom type="capsule" rgba="0.2 0.5 0.8 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1"/>
    <body name="link1" pos="0 0 0.333">
      <inertial pos="0 0 0" mass="4.97" diaginertia="0.70 0.70 0.01"/>
      <joint name="j1" axis="0 0 1" range="-2.9 2.9"/>
      <geom fromto="0 0 -0.15 0 0 0.15" size="0.06"/>
      <body name="link2" pos="0 0 0.15">
        <inertial pos="0 0 0.15" mass="3.22" diaginertia="0.30 0.30 0.01"/>
        <joint name="j2" axis="0 1 0" range="-1.76 1.76"/>
        <geom fromto="0 0 0 0 0 0.316" size="0.055"/>
        <body name="link3" pos="0 0 0.316">
          <inertial pos="0 0 0.1" mass="3.22" diaginertia="0.25 0.25 0.01"/>
          <joint name="j3" axis="0 0 1" range="-2.9 2.9"/>
          <geom fromto="0 0 0 0 0 0.20" size="0.05"/>
          <body name="link4" pos="0.08 0 0.20">
            <inertial pos="0 0 0.15" mass="3.58" diaginertia="0.25 0.25 0.01"/>
            <joint name="j4" axis="0 -1 0" range="-3.0 0.0"/>
            <geom fromto="0 0 0 -0.08 0 0.30" size="0.048"/>
            <body name="link5" pos="-0.08 0 0.30">
              <inertial pos="0 0 0.1" mass="1.22" diaginertia="0.10 0.10 0.01"/>
              <joint name="j5" axis="0 0 1" range="-2.9 2.9"/>
              <geom fromto="0 0 0 0 0 0.20" size="0.042"/>
              <body name="link6" pos="0 0 0.20">
                <inertial pos="0 0 0.05" mass="1.66" diaginertia="0.06 0.06 0.01"/>
                <joint name="j6" axis="0 1 0" range="-0.1 3.7"/>
                <geom fromto="0 0 0 0.08 0 0.10" size="0.038"/>
                <body name="link7" pos="0.08 0 0.10">
                  <inertial pos="0 0 0.05" mass="0.73" diaginertia="0.02 0.02 0.01"/>
                  <joint name="j7" axis="0 0 1" range="-2.9 2.9"/>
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
    <position name="a1" joint="j1" kp="180" kv="24"/>
    <position name="a2" joint="j2" kp="180" kv="24"/>
    <position name="a3" joint="j3" kp="150" kv="20"/>
    <position name="a4" joint="j4" kp="150" kv="20"/>
    <position name="a5" joint="j5" kp="80"  kv="12"/>
    <position name="a6" joint="j6" kp="80"  kv="12"/>
    <position name="a7" joint="j7" kp="40"  kv="6"/>
  </actuator>
</mujoco>
"""


def target_ctrl_vec(t_arr: np.ndarray) -> np.ndarray:
    return np.stack([
        0.9 * np.sin(0.8 * t_arr),
        0.5 * np.cos(0.6 * t_arr) - 0.3,
        0.7 * np.sin(1.1 * t_arr + 0.4),
        -1.4 + 0.45 * np.sin(0.9 * t_arr),
        0.8 * np.cos(1.3 * t_arr),
        1.5 + 0.4 * np.sin(0.7 * t_arr),
        0.6 * np.sin(1.5 * t_arr),
    ], axis=-1).astype(np.float64)


def run_benchmark(T=24.0, dt_fine=0.0002, dt_coarse=0.005, n_slabs=12, tol=1e-4):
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

    # Serial native C++ MuJoCo
    t0 = perf_counter()
    states_ref, _ = rollout.rollout(model_f, data_ref, init_state, ctrl_f_all[None, :, :])
    t_serial = perf_counter() - t0
    Y_ref = np.vstack([init_state, states_ref[0, steps_f - 1 :: steps_f, :]])

    # Parareal-over-MuJoCo
    res = parareal_rollout(
        model_f, model_c, init_state, ctrl_f_slabs, ctrl_c_slabs,
        n_slabs=n_slabs, tol=tol, datas_fine=datas_f, data_coarse=data_c,
    )

    max_q_err = float(np.max(np.abs(res.slab_states[:, 1 : 1 + nq] - Y_ref[:, 1 : 1 + nq])))
    print(f"MuJoCo {mujoco.__version__} | 7-DOF Arm | T={T:.1f}s ({total_f} steps, P={n_slabs})")
    print(f"  Serial C++ MuJoCo:   {t_serial*1e3:.2f} ms")
    print(f"  Parareal-over-MuJoCo:{res.wall_s*1e3:.2f} ms ({res.rounds} rounds) -> {t_serial/res.wall_s:.2f}x speedup")
    print(f"  Max Joint Pos Error: {max_q_err:.3e} rad ({np.degrees(max_q_err):.6f} deg)")


if __name__ == "__main__":
    run_benchmark()
