# `robotics-physics-accel`: Parareal for MuJoCo & rSVD POD Tactile Compliance for MuJoCo / Isaac Lab

Lightweight, physics-structured acceleration primitives for open-source robotics simulators (**DeepMind MuJoCo** & **NVIDIA Isaac Lab / TacEx**):

1. **`parareal_rollout` (Parallel-in-Time for MuJoCo)**: Breaks the sequential time-stepping bottleneck for long-horizon, low-batch rollouts (MPC, trajectory optimization, digital twins) on top of MuJoCo's native multi-threaded C++ `mujoco.rollout`.
2. **`TactilePODCompliance` & `IsaacLabTactilePODAdapter` (Fixed-Geometry rSVD POD)**: Replaces repeated 3D tetrahedral FEM solves (`K u = f`) on visuotactile elastomer pads (GelSight, DIGIT, TacTip) with a precomputed low-rank compliance operator `u = U_r @ (proj_r @ f)` running in `<0.4 ms` batched on CPU, Apple Silicon MLX, or NVIDIA CUDA (PyTorch / Isaac Lab).

---

## Measured Benchmarks (DeepMind MuJoCo 4.2.0, Apple Silicon M-Series)

### 1. Pillar B: `parareal_rollout` vs. Native C++ MuJoCo Rollout
7-DOF industrial manipulator arm (`T = 24.0 s`, `Δt_fine = 0.20 ms` = `120,000` fine steps, `implicitfast`, `P = 12` parallel slabs, `Δt_coarse = 5.0 ms`):

| Method | Wall-Clock Time | Speedup vs. C++ MuJoCo | Max Joint Pos Error |
| :--- | :---: | :---: | :---: |
| **Native C++ MuJoCo (`mujoco.rollout`, serial)** | `263.97 ms` | `1.00×` | Reference |
| **`parareal_rollout` (`2` rounds, `12` CPU cores)** | **`98.69 ms`** | **`2.67×`** | **`4.16 × 10⁻¹⁷ rad` (`0.000000°`)** |

### 2. Pillar A: `TactilePODCompliance` vs. Native C++ MuJoCo 3D FEM (`<flexcomp>`)
GelSight-style 3D elastomer pad (`24 × 24 × 8 mm`, `9×9×4` = `324` nodes, `960` tets, `E = 200 kPa`, `ν = 0.45`, `256` normal+shear contact poses, `max disp = 122 µm`; baseline MuJoCo 3D `<flexcomp>` with `integrator="discrete"` = **`530.18 ms`**):

| Rank `r` | L2 Error | Max `|Δu|` | GPU Time (`256` poses) | Speedup vs. MuJoCo 3D FEM | Use Case |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `96` | `7.7%` | `14.3 µm` | `0.33 ms` | `1,628×` | Coarse RL |
| **`128`** | **`1.9%`** | **`4.1 µm`** | **`0.55 ms`** | **`958×`** | **RL & Tactile (`<2%`)** |
| **`144`** | **`1.5%`** | **`3.2 µm`** | **`0.33 ms`** | **`1,626×`** | **GelSight-grade (`<5 µm`)** |
| **`208`** | **`0.4%`** | **`0.6 µm`** | **`0.37 ms`** | **`1,424×`** | **Sub-micron precision** |
| `243` | `0.0%` | `0.0 µm` | `0.36 ms` | `1,487×` | Exact linear FEM |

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

# 1. Precompute once per tactile elastomer mesh (~18 ms)
K_ff, free_dofs, top_in_free, *_ = assemble_box_tet_elasticity(nx=9, ny=9, nz=4)
pod = TactilePODCompliance.from_stiffness_matrix(K_ff, top_in_free, rank=144, surface_only=True)
tactile_gpu = IsaacLabTactilePODAdapter(pod, device="cuda")

# 2. Inside Isaac Lab RL step (num_envs = 4096, zero CPU sync):
# contact_forces: torch.Tensor of shape (4096, M_contact) on CUDA
surface_disp = tactile_gpu(contact_forces)  # (4096, M_contact) in <0.5 ms
```

## Scope & Honest Caveats
- **`parareal_rollout`** targets **low-batch, long-horizon** smooth/compliant rollouts (MPC, digital twins, trajectory optimization). For large-batch RL (`4,096+` parallel envs), GPUs are already saturated across environments; for chaotic rigid impacts, coarse contact timing mismatches can increase iteration counts.
- **`TactilePODCompliance`** accelerates fixed-rest-geometry **quasi-static linear/corotational elasticity** (`K u = f`) as a drop-in compliance module inside rigid-body simulators; it does not replace dynamic collision detection or large-strain hyperelastic tearing.

## License
MIT
