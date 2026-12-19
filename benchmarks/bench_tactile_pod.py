"""
Reproducible Benchmark 2: Fixed-Geometry rSVD POD Tactile Elastomer Compliance
vs. Native C++ MuJoCo 3D <flexcomp> FEM + Exact 3D Sparse LU + Rank Pareto Sweep.
Run: python benchmarks/bench_tactile_pod.py
"""
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu
import mujoco
from robotics_accel import TactilePODCompliance, assemble_box_tet_elasticity

TACTILE_XML = """
<mujoco model="gelsight_tactile_pad">
  <option timestep="0.001" integrator="discrete" gravity="0 0 0"/>
  <worldbody>
    <body name="probe" pos="0 0 0.013">
      <joint name="px" type="slide" axis="1 0 0"/>
      <joint name="py" type="slide" axis="0 1 0"/>
      <joint name="pz" type="slide" axis="0 0 1"/>
      <geom name="probe_geom" type="sphere" size="0.004"/>
    </body>
    <flexcomp name="elastomer" type="grid" count="9 9 4" spacing="0.003 0.003 0.00267"
              radius="0.001" pos="0 0 0.004" dim="3" mass="0.005">
      <contact condim="3" solref="0.005 1"/>
      <elasticity young="2e5" poisson="0.45" damping="0.002"/>
      <pin id="0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80"/>
    </flexcomp>
  </worldbody>
  <actuator>
    <position name="ax" joint="px" kp="50" kv="5"/>
    <position name="ay" joint="py" kp="50" kv="5"/>
    <position name="az" joint="pz" kp="50" kv="5"/>
  </actuator>
</mujoco>
"""


def main():
    n_poses = 256
    # 1. Native C++ MuJoCo 3D <flexcomp>
    m = mujoco.MjModel.from_xml_string(TACTILE_XML)
    d = mujoco.MjData(m)
    for _ in range(10):
        d.ctrl[:] = [0.0, 0.0, -0.002]
        mujoco.mj_step(m, d)
    t0 = perf_counter()
    for k in range(n_poses):
        ang = 2.0 * np.pi * k / n_poses
        d.ctrl[:] = [0.005 * np.cos(ang), 0.005 * np.sin(ang), -0.0025]
        mujoco.mj_step(m, d)
    t_mj = perf_counter() - t0

    # 2. Exact 3D Linear Elasticity Sparse LU
    K_ff, free_dofs, top_in_free, nodes, top_nodes, n_tets = assemble_box_tet_elasticity()
    lu = splu(K_ff)
    M_top = len(top_in_free)

    top_xy = nodes[top_nodes, :2]
    center_xy = np.mean(top_xy, axis=0)
    F_patches = np.zeros((n_poses, M_top), dtype=np.float64)
    for k in range(n_poses):
        ang = 2.0 * np.pi * k / n_poses
        p_xy = center_xy + 0.005 * np.array([np.cos(ang), np.sin(ang)])
        w = np.exp(-np.sum((top_xy - p_xy) ** 2, axis=1) / (2.0 * (0.0035 ** 2)))
        w /= max(np.sum(w), 1e-12)
        F_patches[k, 0::3] = 0.05 * np.cos(ang) * w
        F_patches[k, 1::3] = 0.05 * np.sin(ang) * w
        F_patches[k, 2::3] = -0.50 * w

    U_lu = np.zeros((n_poses, len(free_dofs)), dtype=np.float64)
    rhs = np.zeros(len(free_dofs), dtype=np.float64)
    t0 = perf_counter()
    for k in range(n_poses):
        rhs[:] = 0.0
        rhs[top_in_free] = F_patches[k]
        U_lu[k] = lu.solve(rhs)
    t_lu = perf_counter() - t0
    u_lu_top = U_lu[:, top_in_free]

    print(f"MuJoCo {mujoco.__version__} 3D <flexcomp> (256 poses): {t_mj*1e3:.2f} ms ({t_mj*1e3/n_poses:.3f} ms/step)")
    print(f"Exact 3D FEM Sparse LU (256 poses):          {t_lu*1e3:.2f} ms ({t_lu*1e3/n_poses:.3f} ms/step)\n")
    print(f"{'Rank r':>8} | {'L2 Err':>8} | {'Max |du|':>10} | {'CPU 256':>10} | {'vs MuJoCo':>10}")
    print("-" * 58)
    for r in [96, 128, 144, 208, 243]:
        pod = TactilePODCompliance.from_stiffness_matrix(K_ff, top_in_free, rank=r)
        t0 = perf_counter()
        U_pod = pod.solve_numpy(F_patches)
        t_cpu = perf_counter() - t0
        u_pod_top = U_pod[:, top_in_free]
        rel_l2 = 100.0 * float(np.linalg.norm(u_pod_top - u_lu_top) / np.linalg.norm(u_lu_top))
        max_um = 1e6 * float(np.max(np.abs(u_pod_top - u_lu_top)))
        print(f"{r:>8} | {rel_l2:>7.2f}% | {max_um:>7.2f} um | {t_cpu*1e3:>7.3f} ms | {t_mj/t_cpu:>9.0f}x")


if __name__ == "__main__":
    main()
