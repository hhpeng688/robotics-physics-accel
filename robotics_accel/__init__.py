"""
robotics_accel: Physics-structured acceleration primitives for robotics simulators.
  - parareal_rollout: Parallel-in-time Parareal wrapper on top of MuJoCo's native C++ rollout
  - TactilePODCompliance: Fixed-geometry rSVD POD 3D elastomer compliance (NumPy / PyTorch CUDA / MLX)
  - IsaacLabTactilePODAdapter: Drop-in batched PyTorch adapter for Isaac Lab / TacEx RL environments
"""
from .parareal import parareal_rollout, PararealResult
from .tactile_pod import (
    TactilePODCompliance,
    IsaacLabTactilePODAdapter,
    assemble_box_tet_elasticity,
)

__all__ = [
    "parareal_rollout",
    "PararealResult",
    "TactilePODCompliance",
    "IsaacLabTactilePODAdapter",
    "assemble_box_tet_elasticity",
]
