"""
Parallel-in-Time Parareal wrapper on top of DeepMind MuJoCo's native C++ `mujoco.rollout`.

Accelerates long-horizon, low-batch single-robot rollouts (e.g., MPC, trajectory optimization,
digital twins) where standard environment-level batching cannot utilize multi-core CPUs or GPUs.
"""
from dataclasses import dataclass
from time import perf_counter
from typing import Optional
import numpy as np
import mujoco
from mujoco import rollout


@dataclass
class PararealResult:
    slab_states: np.ndarray       # (n_slabs + 1, nstate) converged states at slab boundaries
    rounds: int                   # Parareal iterations executed
    wall_s: float                 # Measured end-to-end wall time (seconds)
    final_diff: float             # Max |Δqpos| on final iteration (rad or m)
    converged: bool


def parareal_rollout(
    model_fine: mujoco.MjModel,
    model_coarse: mujoco.MjModel,
    init_state: np.ndarray,
    ctrl_fine: np.ndarray,
    ctrl_coarse: np.ndarray,
    n_slabs: int = 10,
    tol: float = 1e-4,
    max_rounds: Optional[int] = None,
    datas_fine: Optional[list] = None,
    data_coarse: Optional[mujoco.MjData] = None,
) -> PararealResult:
    """
    Execute a parallel-in-time Parareal rollout using MuJoCo's multi-threaded C++ rollout engine.

    Args:
        model_fine: High-fidelity MuJoCo model (small timestep dt_fine).
        model_coarse: Coarse MuJoCo model (larger timestep dt_coarse, e.g., 10x-25x dt_fine).
        init_state: Initial full physics state of shape (nstate,) or (1, nstate).
        ctrl_fine: Fine control schedule of shape (n_slabs, steps_f_per_slab, nu).
        ctrl_coarse: Coarse control schedule of shape (n_slabs, steps_c_per_slab, nu).
        n_slabs: Number of parallel time slabs P.
        tol: Convergence tolerance on max |Δqpos| across all slab boundaries.
        max_rounds: Maximum Parareal iterations (defaults to n_slabs).
        datas_fine: Optional pre-allocated list of `n_slabs` MjData instances for reuse.
        data_coarse: Optional pre-allocated coarse MjData instance for reuse.

    Returns:
        PararealResult with converged slab boundary states and timing metadata.
    """
    y0 = np.asarray(init_state, dtype=np.float64).reshape(-1)
    nstate = y0.shape[0]
    nq = model_fine.nq
    slab_T = float(ctrl_fine.shape[1]) * float(model_fine.opt.timestep)
    max_r = max_rounds if max_rounds is not None else n_slabs

    if datas_fine is None:
        datas_fine = [mujoco.MjData(model_fine) for _ in range(n_slabs)]
    if data_coarse is None:
        data_coarse = mujoco.MjData(model_coarse)

    t0 = perf_counter()
    Y = np.zeros((n_slabs + 1, nstate), dtype=np.float64)
    Y[0] = y0

    # Round 0: Serial coarse predictor sweep
    for s in range(n_slabs):
        st_c, _ = rollout.rollout(model_coarse, data_coarse, Y[s : s + 1], ctrl_coarse[s : s + 1])
        Y[s + 1] = st_c[0, -1]

    G_old = Y[1:].copy()
    rounds = 0
    q_diff = float("inf")
    converged = False

    for r in range(1, max_r + 1):
        rounds = r
        # Parallel C++ fine evaluation across all n_slabs simultaneously (releases GIL!)
        st_f, _ = rollout.rollout(
            model_fine,
            datas_fine,
            Y[:-1],
            ctrl_fine,
            persistent_pool=True,
        )
        F_vals = st_f[:, -1, :]

        # Serial coarse predictor-corrector sweep: Y^{k+1}_{s+1} = G(Y^{k+1}_s) + F(Y^k_s) - G(Y^k_s)
        Y_new = np.zeros_like(Y)
        Y_new[0] = y0
        G_new = np.zeros_like(G_old)
        for s in range(n_slabs):
            st_c, _ = rollout.rollout(
                model_coarse, data_coarse, Y_new[s : s + 1], ctrl_coarse[s : s + 1]
            )
            g_val = st_c[0, -1]
            G_new[s] = g_val
            Y_new[s + 1] = g_val + F_vals[s] - G_old[s]
            Y_new[s + 1, 0] = y0[0] + (s + 1) * slab_T

        q_diff = float(np.max(np.abs(Y_new[:, 1 : 1 + nq] - Y[:, 1 : 1 + nq])))
        Y = Y_new
        G_old = G_new
        if q_diff < tol:
            converged = True
            break

    return PararealResult(
        slab_states=Y,
        rounds=rounds,
        wall_s=perf_counter() - t0,
        final_diff=q_diff,
        converged=converged,
    )
