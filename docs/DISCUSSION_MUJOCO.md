# Draft Post for `google-deepmind/mujoco` Discussions (Show and Tell / Ideas)

**Title**: Prototype: Parallel-in-Time Parareal on top of `mujoco.rollout` (2.67× wall-clock speedup at 10⁻¹⁷ rad error) + rSVD POD Tactile Elastomer Compliance

Hi MuJoCo team and community,

I built a small open-source prototype exploring two complementary acceleration ideas on top of **MuJoCo 4.2.0** (without modifying core C++ physics) and would love feedback on whether either would be useful as an example or companion utility (especially for `mujoco_warp` / MJX):

### 1. Parallel-in-Time `parareal_rollout` on top of `mujoco.rollout`
For large-batch RL, MuJoCo's environment-level parallelism already saturates hardware. However, for **low-batch, long-horizon rollouts** (single-robot MPC, trajectory optimization, digital twins), stepping `N` fine timesteps is strictly serial.

Using `mujoco.rollout(..., persistent_pool=True)` to run `P` fine time slabs in parallel with a coarser `Δt_coarse` predictor (`25×` coarser), on a 7-DOF industrial arm (`T = 24 s`, `Δt_fine = 0.2 ms` = `120k` steps, `implicitfast`, `P = 12` slabs on 12 CPU cores):
- **Serial native C++ `mujoco.rollout`**: `263.97 ms`
- **`parareal_rollout` (`2` rounds)**: **`98.69 ms` (`2.67×` real wall-clock speedup)**
- **Max joint position error vs. serial**: **`4.16 × 10⁻¹⁷ rad`**

On GPU (`mujoco_warp`), running `P = 64–128` parallel slabs could potentially scale this further for low-batch planning in smooth/compliant regimes (recognizing that stiff discontinuous impacts are harder for coarse predictors).

### 2. Fixed-Geometry rSVD POD Compliance for Tactile Elastomer Pads
For visuotactile sensors (GelSight/TacTip) where the elastomer pad has a fixed rest geometry, precomputing a low-rank rSVD compliance operator (`u = U_r @ (proj_r @ f)`) on a `9×9×4` (`960`-tet) silicone pad gives:
- `1.5%` Rel L2 (`3.2 µm` max error) at `r = 144` in **`0.33 ms` for 256 batched poses** (vs. `530.2 ms` for full dynamic 3D `<flexcomp>` with `integrator="discrete"`).

**Repo (MIT, reproducible benchmarks + tests)**: https://github.com/hhpeng688/robotics-physics-accel

Would love to hear thoughts from the team on:
1. Whether a `parareal_rollout` example for low-batch long-horizon planning would be useful in `mujoco` / `mujoco_warp`.
2. Any known pitfalls with `mjSTATE_FULLPHYSICS` state injection across slabs (e.g., warm-start `qacc_warmstart` or contact state).
