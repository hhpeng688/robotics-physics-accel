# Draft Post for `google-deepmind/mujoco` Discussions (Show and tell)

**Title**: Prototype: Parallel-in-Time Parareal on top of `mujoco.rollout` (2.43× wall-clock speedup at 1.5e-5 rad error across 60k steps) + rSVD POD Tactile Compliance

Hi MuJoCo team and community,

I built a small open-source prototype exploring two physics-structured acceleration ideas on top of **MuJoCo 4.2.0** (without modifying core C++ physics) and would love feedback on whether either would be useful as an example or companion utility (especially for `mujoco_warp` / MJX):

### 1. Parallel-in-Time `parareal_rollout` on top of `mujoco.rollout`
For large-batch RL, environment-level parallelism already saturates hardware. However, for **low-batch, long-horizon rollouts** (single-robot MPC, trajectory optimization, digital twins), stepping `N` fine timesteps is strictly serial.

On an underdamped, fast-excitation 7-DOF arm (`T = 6.0 s`, `Δt_fine = 0.1 ms` = `60,000` fine steps, `P = 12` slabs of `0.5 s`, `Δt_coarse = 2.0 ms`, evaluated across **all 60,000 fine timesteps**, not just slab boundaries):
- **Serial native C++ `mujoco.rollout`**: `103.35 ms`
- **Round 0 (`Δt_coarse = 2.0 ms` alone, no Parareal)**: `1.83 × 10⁻² rad` (`1.05°`) error — proving `Δt_fine` is needed.
- **Round 1 (`parareal_rollout`, 12 CPU cores)**: **`26.36 ms` (`3.92×`)**, max error = `5.51 × 10⁻⁴ rad` (`0.032°`)
- **Round 2 (`parareal_rollout`, 12 CPU cores)**: **`42.56 ms` (`2.43×`)**, max error = **`1.53 × 10⁻⁵ rad` (`0.00088°`)**
- **Round 3 / 4**: `2.06 × 10⁻⁷ rad` / `3.87 × 10⁻⁹ rad`

On GPU (`mujoco_warp`), running `P = 64–128` parallel slabs could scale this further for low-batch planning in smooth/compliant regimes (recognizing that stiff discontinuous impacts are harder for coarse predictors).

### 2. Fixed-Geometry rSVD POD Compliance for Tactile Elastomer Pads
For visuotactile sensors (GelSight/TacTip) with a fixed rest mesh, precomputing a low-rank rSVD compliance operator (`u = U_r @ (proj_r @ f)`) on a high-res `17×17×4` (`3,840`-tet, `M = 867` contact DOFs) silicone pad batched across `4,096` RL envs (strictly apples-to-apples on the static linear elasticity solve `K u = f`):
- **Exact 3D FEM Sparse LU (`4,096` envs)**: `996.7 ms`
- **Full uncompressed `G_surf` (`867×867`, `3.01 MB`, `0.00%` err)**: `1.624 ms` (`614×` vs. 3D LU)
- **rSVD POD (`r = 256`, `1.78 MB`)**: **`0.939 ms`** (`1,061×` vs. 3D LU, `1.73×` vs. full `G_surf`), **`1.49%` Rel L2 (`2.56 µm` max error)**

**Repo (MIT, reproducible benchmarks + tests)**: https://github.com/hhpeng688/robotics-physics-accel

Would love to hear thoughts from the team on:
1. Whether a `parareal_rollout` example for low-batch long-horizon planning would be useful in `mujoco` / `mujoco_warp`.
2. Best practices for handling `qacc_warmstart` / contact state when injecting slab initial states via `mjSTATE_FULLPHYSICS`.
