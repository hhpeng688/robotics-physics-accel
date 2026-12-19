# `robotics-physics-accel`: Parareal for MuJoCo & rSVD POD Tactile Compliance for MuJoCo / Isaac Lab

Lightweight, physics-structured acceleration primitives for open-source robotics simulators (**DeepMind MuJoCo** & **NVIDIA Isaac Lab / TacEx**):

1. **`parareal_rollout` (Parallel-in-Time for MuJoCo)**: Breaks the sequential time-stepping bottleneck for long-horizon, low-batch rollouts (MPC, trajectory optimization, digital twins) on top of MuJoCo's native multi-threaded C++ `mujoco.rollout`.
2. **`TactilePODCompliance` & `IsaacLabTactilePODAdapter` (Fixed-Geometry rSVD POD)**: Replaces repeated 3D tetrahedral FEM solves (`K u = f`) on visuotactile elastomer pads (GelSight, DIGIT, TacTip) with a precomputed low-rank compliance operator `u = U_r @ (proj_r @ f)` running in `<1 ms` for `4,096` batched RL environments on GPU.

---

## Strictly Apples-to-Apples Benchmarks (Apple Silicon M-Series, MuJoCo 4.2.0)

### 1. Pillar B: `parareal_rollout` vs. Native C++ MuJoCo Rollout
7-DOF underdamped, fast-excitation arm (`T = 6.0 s`, `Δt_fine = 0.1 ms` = `60,000` fine steps, `P = 12` slabs of `0.5 s`, `Δt_coarse = 2.0 ms`):
- **Serial Native C++ MuJoCo (`mujoco.rollout`)**: **`103.35 ms`**
- **Round 0 (`dt_coarse = 2.0 ms` alone, no Parareal)**: **`0.0183 rad` (`1.05°`)** error — proving `dt_fine` is genuinely required.

| Parareal Round | Wall-Clock Time | Speedup vs. C++ MuJoCo | Max `|Δq|` Across **All 60,000 Fine Steps** |
| :---: | :---: | :---: | :---: |
| Round 0 (`dt_coarse` only) | — | — | `1.83 × 10⁻² rad` (`1.05°`) |
| **Round 1** | **`26.36 ms`** | **`3.92×`** | `5.51 × 10⁻⁴ rad` (`0.032°`) |
| **Round 2** | **`42.56 ms`** | **`2.43×`** | **`1.53 × 10⁻⁵ rad` (`0.00088°`)** |
| Round 3 | `62.43 ms` | `1.66×` | `2.06 × 10⁻⁷ rad` |
| Round 4 | `81.07 ms` | `1.27×` | `3.87 × 10⁻⁹ rad` |

### 2. Pillar A: `TactilePODCompliance` vs. Exact 3D FEM Sparse LU & Full `G_surf` (`4,096` RL Envs)
High-resolution GelSight-style 3D elastomer pad (`17×17×4` = `1,156` nodes, `3,840` tets, `M = 867` surface contact DOFs, `E = 200 kPa`, `ν = 0.45`, batched across **`4,096` RL environments**, `max disp = 161.7 µm`, Apple Silicon MLX GPU):
- **Exact 3D FEM Sparse LU (`4,096` envs)**: **`996.7 ms`** (`0.243 ms/env`)
- **Full Uncompressed Surface Compliance `G_surf` (`867×867`, `3.01 MB`, `0.00%` err)**: **`1.624 ms`** (`614×` vs. 3D LU)

| Rank `r` | VRAM | L2 Error | Max `|Δu|` | GPU Time (`4,096` envs) | vs. Full `G_surf` | vs. 3D Sparse LU |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `128` | `0.89 MB` | `10.83%` | `22.6 µm` | `1.184 ms` | `1.37×` | `841×` |
| **`192`** | **`1.33 MB`** | **`2.94%`** | **`4.29 µm`** | **`1.174 ms`** | **`1.38×`** | **`849×`** |
| **`256`** | **`1.78 MB`** | **`1.49%`** | **`2.56 µm`** | **`0.939 ms`** | **`1.73×`** | **`1,061×`** |
| `384` | `2.66 MB` | `0.46%` | `1.13 µm` | `1.585 ms` | `1.02×` | `629×` |

*(Scope note: This table compares strictly apples-to-apples on the static 3D linear elasticity solve `K u = f` given contact forces `f`. It does **not** include dynamic inertia or collision detection, making `TactilePODCompliance` a drop-in compliance module inside rigid-body MuJoCo / Isaac Lab rather than a replacement for rigid-body collision detection.)*

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest
python benchmarks/bench_mujoco_parareal.py
python benchmarks/bench_tactile_pod.py
```

### Usage in NVIDIA Isaac Lab / TacEx (`torch.Tensor` on CUDA)

```python
from robotics_accel import TactilePODCompliance, IsaacLabTactilePODAdapter, assemble_box_tet_elasticity

# 1. Precompute once per tactile elastomer mesh
K_ff, free_dofs, top_in_free, *_ = assemble_box_tet_elasticity(nx=17, ny=17, nz=4, dx=0.0015, dy=0.0015)
pod = TactilePODCompliance.from_stiffness_matrix(K_ff, top_in_free, rank=256, surface_only=True)
tactile_gpu = IsaacLabTactilePODAdapter(pod, device="cuda")

# 2. Inside Isaac Lab RL step (num_envs = 4096, zero CPU sync):
# contact_forces: torch.Tensor of shape (4096, M_contact) on CUDA
surface_disp = tactile_gpu(contact_forces)  # (4096, M_contact) in <1 ms
```

## License
MIT
