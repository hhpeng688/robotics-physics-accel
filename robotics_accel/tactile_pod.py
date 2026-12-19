"""
Fixed-Geometry rSVD POD 3D Tactile Elastomer Compliance (`TactilePODCompliance`)
and drop-in PyTorch / Isaac Lab adapter (`IsaacLabTactilePODAdapter`).

Replaces repeated 3D tetrahedral FEM solves (K u = f) on fixed-rest-geometry soft
fingertips / visuotactile pads (GelSight, DIGIT, TacTip) with a precomputed low-rank
randomized-SVD compliance operator:
    u(f) = U_r @ (proj_r @ f)
supporting NumPy (CPU), Apple Silicon MLX (Metal GPU), and PyTorch (NVIDIA CUDA / Isaac Lab).
"""
from time import perf_counter
from typing import Optional, Tuple
import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu


def assemble_box_tet_elasticity(
    nx: int = 9,
    ny: int = 9,
    nz: int = 4,
    dx: float = 0.003,
    dy: float = 0.003,
    dz: float = 0.00267,
    young: float = 2.0e5,
    poisson: float = 0.45,
) -> Tuple[csc_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Assemble exact 3D P1 tetrahedral linear elasticity stiffness matrix K_ff for a rectangular elastomer pad."""
    xs = np.arange(nx) * dx
    ys = np.arange(ny) * dy
    zs = np.arange(nz) * dz
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    n_nodes = len(nodes)

    def nid(i: int, j: int, k: int) -> int:
        return (i * ny + j) * nz + k

    tets = []
    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                v000 = nid(i, j, k)
                v100 = nid(i + 1, j, k)
                v010 = nid(i, j + 1, k)
                v110 = nid(i + 1, j + 1, k)
                v001 = nid(i, j, k + 1)
                v101 = nid(i + 1, j, k + 1)
                v011 = nid(i, j + 1, k + 1)
                v111 = nid(i + 1, j + 1, k + 1)
                if (i + j + k) % 2 == 0:
                    tets.extend([
                        [v000, v100, v110, v101],
                        [v000, v110, v010, v011],
                        [v000, v011, v101, v001],
                        [v110, v111, v101, v011],
                        [v000, v110, v101, v011],
                    ])
                else:
                    tets.extend([
                        [v100, v110, v010, v111],
                        [v000, v100, v010, v001],
                        [v100, v101, v111, v001],
                        [v010, v011, v001, v111],
                        [v100, v010, v001, v111],
                    ])
    tets_arr = np.array(tets, dtype=np.int32)

    lam = young * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = young / (2.0 * (1.0 + poisson))
    D = np.array([
        [lam + 2 * mu, lam, lam, 0, 0, 0],
        [lam, lam + 2 * mu, lam, 0, 0, 0],
        [lam, lam, lam + 2 * mu, 0, 0, 0],
        [0, 0, 0, mu, 0, 0],
        [0, 0, 0, 0, mu, 0],
        [0, 0, 0, 0, 0, mu],
    ], dtype=np.float64)

    rows, cols, vals = [], [], []
    for tet in tets_arr:
        coords = nodes[tet]
        M4 = np.hstack([np.ones((4, 1)), coords])
        vol = abs(np.linalg.det(M4)) / 6.0
        invM = np.linalg.inv(M4)
        grads = invM[1:4, :]
        B = np.zeros((6, 12), dtype=np.float64)
        for a in range(4):
            gx, gy, gz = grads[:, a]
            B[0, 3 * a] = gx
            B[1, 3 * a + 1] = gy
            B[2, 3 * a + 2] = gz
            B[3, 3 * a + 1] = gz
            B[3, 3 * a + 2] = gy
            B[4, 3 * a] = gz
            B[4, 3 * a + 2] = gx
            B[5, 3 * a] = gy
            B[5, 3 * a + 1] = gx
        Ke = vol * (B.T @ D @ B)
        dofs = np.array([3 * v + c for v in tet for c in range(3)], dtype=np.int32)
        rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
        rows.append(rr.ravel())
        cols.append(cc.ravel())
        vals.append(Ke.ravel())

    K = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(3 * n_nodes, 3 * n_nodes),
    ).tocsc()

    bottom_nodes = [nid(i, j, 0) for i in range(nx) for j in range(ny)]
    top_nodes = np.array([nid(i, j, nz - 1) for i in range(nx) for j in range(ny)], dtype=np.int32)
    fixed_mask = np.zeros(3 * n_nodes, dtype=bool)
    for v in bottom_nodes:
        fixed_mask[3 * v : 3 * v + 3] = True
    free_dofs = np.flatnonzero(~fixed_mask)
    top_dofs = np.array([3 * v + c for v in top_nodes for c in range(3)], dtype=np.int32)
    top_in_free = np.searchsorted(free_dofs, top_dofs)

    return K[free_dofs][:, free_dofs].tocsc(), free_dofs, top_in_free, nodes, top_nodes, len(tets_arr)


class TactilePODCompliance:
    """Fixed-geometry rSVD POD compliance operator: u = U_r @ (proj_r @ f)."""

    def __init__(
        self,
        U_r: np.ndarray,
        proj_r: np.ndarray,
        top_in_free: np.ndarray,
        precompute_s: float = 0.0,
    ):
        self.U_r = np.ascontiguousarray(U_r, dtype=np.float32)          # (n_out, r)
        self.proj_r = np.ascontiguousarray(proj_r, dtype=np.float32)    # (r, M_contact)
        self.top_in_free = np.asarray(top_in_free, dtype=np.int32)
        self.precompute_s = precompute_s
        self.rank = self.U_r.shape[1]
        self.m_contact = self.proj_r.shape[1]

    @classmethod
    def from_stiffness_matrix(
        cls,
        K_ff: csc_matrix,
        contact_dofs_in_free: np.ndarray,
        rank: int = 144,
        oversample: int = 12,
        n_iter: int = 2,
        surface_only: bool = False,
        seed: int = 2026,
    ) -> "TactilePODCompliance":
        """Precompute the rSVD POD compliance basis once from a fixed 3D FEM stiffness matrix K_ff."""
        t0 = perf_counter()
        lu = splu(K_ff)
        n_free = K_ff.shape[0]
        M = len(contact_dofs_in_free)

        B = np.zeros((n_free, M), dtype=np.float64)
        B[contact_dofs_in_free, np.arange(M)] = 1.0
        G_full = lu.solve(B).astype(np.float32)
        G_target = G_full[contact_dofs_in_free, :] if surface_only else G_full

        r = min(rank, G_target.shape[0], M)
        if r == M:
            U_r, s, Vt = np.linalg.svd(G_target, full_matrices=False)
            U_r = U_r[:, :r]
            proj_r = s[:r, None] * Vt[:r, :]
        else:
            rng = np.random.default_rng(seed)
            k = min(r + oversample, G_target.shape[0], M)
            Omega = rng.standard_normal((M, k), dtype=np.float32)
            Y = G_target @ Omega
            for _ in range(n_iter):
                Q, _ = np.linalg.qr(Y, mode="reduced")
                Qz, _ = np.linalg.qr(G_target.T @ Q, mode="reduced")
                Y = G_target @ Qz
            Q, _ = np.linalg.qr(Y, mode="reduced")
            Ub, s, Vt = np.linalg.svd(Q.T @ G_target, full_matrices=False)
            U_r = (Q @ Ub)[:, :r]
            proj_r = s[:r, None] * Vt[:r, :]

        return cls(
            U_r=U_r,
            proj_r=proj_r,
            top_in_free=contact_dofs_in_free,
            precompute_s=perf_counter() - t0,
        )

    def solve_numpy(self, forces: np.ndarray) -> np.ndarray:
        """Evaluate displacements for a single force vector (M,) or batch (B, M) on CPU."""
        f32 = np.asarray(forces, dtype=np.float32)
        if f32.ndim == 1:
            return self.U_r @ (self.proj_r @ f32)
        return (f32 @ self.proj_r.T) @ self.U_r.T

    def to_mlx_arrays(self):
        """Return (proj_r_T, U_r_T) as Apple Silicon MLX arrays for zero-copy Metal GPU matmuls."""
        import mlx.core as mx

        P_mx = mx.array(self.proj_r.T)
        U_mx = mx.array(self.U_r.T)
        mx.eval(P_mx, U_mx)
        return P_mx, U_mx


class IsaacLabTactilePODAdapter:
    """
    Drop-in batched PyTorch GPU adapter for NVIDIA Isaac Lab / TacEx RL environments.

    Given batched contact force tensors `contact_forces` of shape `(num_envs, M_contact)`
    (e.g., from Isaac Lab's ContactSensor or TacEx rigid-contact query), computes full 3D
    elastomer surface/nodal displacements in two fused GEMMs on CUDA with zero CPU sync:
        u = (contact_forces @ proj_r_T) @ U_r_T
    """

    def __init__(self, pod: TactilePODCompliance, device: Optional[str] = None):
        import torch

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.proj_r_T = torch.as_tensor(pod.proj_r.T, dtype=torch.float32, device=self.device).contiguous()
        self.U_r_T = torch.as_tensor(pod.U_r.T, dtype=torch.float32, device=self.device).contiguous()

    def __call__(self, contact_forces):
        """Forward pass: (num_envs, M_contact) -> (num_envs, n_out) displacement tensor on GPU."""
        return (contact_forces @ self.proj_r_T) @ self.U_r_T
