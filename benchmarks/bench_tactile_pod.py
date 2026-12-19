"""
Reproducible Benchmark 2: Strictly Apples-to-Apples 3D Tactile Elastomer Compliance
High-Resolution Pad (17x17x4 = 1,156 nodes, 3,840 tets, M = 867 surface contact DOFs)
batched across 4,096 parallel RL environments (Isaac Lab / TacEx regime).

Compares strictly on the EXACT same static 3D linear elasticity operator K u = f:
  1. Exact 3D FEM Sparse LU (SciPy splu)
  2. Full Uncompressed Surface Compliance G_surf (867 x 867, 0.00% error)
  3. Pillar A: Fixed-Geometry rSVD POD Compliance (u = U_r @ (proj_r @ f))
Run: python benchmarks/bench_tactile_pod.py
"""
from time import perf_counter
import numpy as np
from scipy.sparse.linalg import splu
from robotics_accel import TactilePODCompliance, assemble_box_tet_elasticity

try:
    import mlx.core as mx
    HAS_MLX = True
except Exception:
    HAS_MLX = False


def main():
    nx, ny, nz = 17, 17, 4
    K_ff, free_dofs, top_in_free, nodes, top_nodes, n_tets = assemble_box_tet_elasticity(
        nx=nx, ny=ny, nz=nz, dx=0.0015, dy=0.0015, dz=0.00267, young=2.0e5, poisson=0.45
    )
    lu = splu(K_ff)
    M = len(top_in_free)
    B_envs = 4096

    top_xy = nodes[top_nodes, :2]
    center_xy = np.mean(top_xy, axis=0)
    rng = np.random.default_rng(42)
    F_envs = np.zeros((B_envs, M), dtype=np.float32)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=B_envs)
    radii = rng.uniform(0.0, 0.007, size=B_envs)
    for k in range(B_envs):
        p_xy = center_xy + radii[k] * np.array([np.cos(angles[k]), np.sin(angles[k])])
        w = np.exp(-np.sum((top_xy - p_xy) ** 2, axis=1) / (2.0 * (0.003 ** 2)))
        w /= max(np.sum(w), 1e-12)
        F_envs[k, 0::3] = 0.05 * np.cos(angles[k]) * w
        F_envs[k, 1::3] = 0.05 * np.sin(angles[k]) * w
        F_envs[k, 2::3] = -0.50 * w

    # 1. Exact 3D Sparse LU reference (timed on 128 envs, scaled linearly to 4,096)
    n_ref = 128
    U_ref = np.zeros((n_ref, M), dtype=np.float64)
    rhs = np.zeros(len(free_dofs), dtype=np.float64)
    t0 = perf_counter()
    for k in range(n_ref):
        rhs[:] = 0.0
        rhs[top_in_free] = F_envs[k]
        U_ref[k] = lu.solve(rhs)[top_in_free]
    t_lu_ref = perf_counter() - t0
    t_lu_4096 = t_lu_ref * (B_envs / n_ref)
    max_disp_um = 1e6 * float(np.max(np.abs(U_ref)))

    # 2. Full Uncompressed Surface Compliance G_surf (M x M)
    B_eye = np.zeros((len(free_dofs), M), dtype=np.float64)
    B_eye[top_in_free, np.arange(M)] = 1.0
    G_surf = lu.solve(B_eye)[top_in_free, :].astype(np.float32)

    backend = "MLX GPU" if HAS_MLX else "CPU BLAS"
    if HAS_MLX:
        G_mx = mx.array(G_surf.T)
        F_mx = mx.array(F_envs)
        mx.eval(G_mx, F_mx)
        _ = F_mx @ G_mx
        mx.eval(_)
        t0 = perf_counter()
        for _ in range(20):
            out_full = F_mx @ G_mx
            mx.eval(out_full)
        t_full = (perf_counter() - t0) / 20.0
    else:
        _ = F_envs @ G_surf.T
        t0 = perf_counter()
        for _ in range(10):
            _ = F_envs @ G_surf.T
        t_full = (perf_counter() - t0) / 10.0

    print(f"3D Tactile Pad: {nx}x{ny}x{nz} ({len(nodes)} nodes, {n_tets} tets, M={M} contact DOFs) | Batch={B_envs} RL envs ({backend})")
    print(f"Max indentation: {max_disp_um:.1f} um")
    print(f"Exact 3D Sparse LU (4,096 envs):        {t_lu_4096*1e3:.1f} ms ({t_lu_ref*1e3/n_ref:.3f} ms/env)")
    print(f"Full G_surf ({M}x{M}, {G_surf.nbytes/1e6:.2f} MB, 0.00% err): {t_full*1e3:.3f} ms ({t_lu_4096/t_full:.0f}x vs 3D LU)\n")
    print(f"{'Rank r':>7} | {'VRAM':>8} | {'L2 Err':>8} | {'Max |du|':>9} | {'4,096 Envs':>10} | {'vs G_surf':>9} | {'vs 3D LU':>9}")
    print("-" * 76)
    for r in [128, 192, 256, 384]:
        pod = TactilePODCompliance.from_stiffness_matrix(K_ff, top_in_free, rank=r, surface_only=True)
        if HAS_MLX:
            P_mx, U_mx = pod.to_mlx_arrays()
            _ = (F_mx @ P_mx) @ U_mx
            mx.eval(_)
            t0 = perf_counter()
            for _ in range(20):
                out_p = (F_mx @ P_mx) @ U_mx
                mx.eval(out_p)
            t_pod = (perf_counter() - t0) / 20.0
            u_pod_ref = np.array(out_p[:n_ref])
        else:
            _ = pod.solve_numpy(F_envs)
            t0 = perf_counter()
            for _ in range(10):
                out_p = pod.solve_numpy(F_envs)
            t_pod = (perf_counter() - t0) / 10.0
            u_pod_ref = out_p[:n_ref]
        rel_l2 = 100.0 * float(np.linalg.norm(u_pod_ref - U_ref) / np.linalg.norm(U_ref))
        max_um = 1e6 * float(np.max(np.abs(u_pod_ref - U_ref)))
        mb = (pod.U_r.nbytes + pod.proj_r.nbytes) / 1e6
        print(f"{r:>7} | {mb:>5.2f} MB | {rel_l2:>7.2f}% | {max_um:>6.2f} um | {t_pod*1e3:>7.3f} ms | {t_full/t_pod:>8.2f}x | {t_lu_4096/t_pod:>8.0f}x")


if __name__ == "__main__":
    main()
