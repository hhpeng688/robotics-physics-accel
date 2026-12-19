import numpy as np
from scipy.sparse.linalg import splu
import mujoco
from mujoco import rollout
from robotics_accel import parareal_rollout, TactilePODCompliance, assemble_box_tet_elasticity
from benchmarks.bench_mujoco_parareal import ARM_XML, target_ctrl_vec


def test_parareal_matches_serial_mujoco():
    dt_f, dt_c, T, n_slabs = 0.0005, 0.005, 2.0, 4
    model_f = mujoco.MjModel.from_xml_string(ARM_XML.format(dt=dt_f))
    model_c = mujoco.MjModel.from_xml_string(ARM_XML.format(dt=dt_c))
    nq = model_f.nq
    nstate = mujoco.mj_stateSize(model_f, mujoco.mjtState.mjSTATE_FULLPHYSICS)

    steps_f = int(round((T / n_slabs) / dt_f))
    steps_c = int(round((T / n_slabs) / dt_c))
    ctrl_f_all = target_ctrl_vec(np.arange(steps_f * n_slabs) * dt_f)
    ctrl_f = ctrl_f_all.reshape(n_slabs, steps_f, 7)
    ctrl_c = target_ctrl_vec(np.arange(steps_c * n_slabs) * dt_c).reshape(n_slabs, steps_c, 7)

    init_state = np.zeros((1, nstate), dtype=np.float64)
    init_state[0, 1 : 1 + nq] = target_ctrl_vec(np.array([0.0]))[0]

    states_ref, _ = rollout.rollout(model_f, mujoco.MjData(model_f), init_state, ctrl_f_all[None, :, :])
    Y_ref = np.vstack([init_state, states_ref[0, steps_f - 1 :: steps_f, :]])

    res = parareal_rollout(model_f, model_c, init_state, ctrl_f, ctrl_c, n_slabs=n_slabs, tol=1e-5)
    max_q_err = float(np.max(np.abs(res.slab_states[:, 1 : 1 + nq] - Y_ref[:, 1 : 1 + nq])))
    assert res.converged
    assert max_q_err < 1e-6, f"Expected <1e-6 rad, got {max_q_err}"


def test_tactile_pod_accuracy():
    K_ff, free_dofs, top_in_free, nodes, top_nodes, _ = assemble_box_tet_elasticity()
    lu = splu(K_ff)
    M = len(top_in_free)

    top_xy = nodes[top_nodes, :2]
    center_xy = np.mean(top_xy, axis=0)
    w = np.exp(-np.sum((top_xy - center_xy) ** 2, axis=1) / (2.0 * (0.0035 ** 2)))
    w /= np.sum(w)
    f = np.zeros(M, dtype=np.float64)
    f[2::3] = -0.50 * w

    rhs = np.zeros(len(free_dofs), dtype=np.float64)
    rhs[top_in_free] = f
    u_exact = lu.solve(rhs)[top_in_free]

    pod = TactilePODCompliance.from_stiffness_matrix(K_ff, top_in_free, rank=144)
    u_pod = pod.solve_numpy(f)[top_in_free]
    rel_l2 = float(np.linalg.norm(u_pod - u_exact) / np.linalg.norm(u_exact))
    assert rel_l2 < 0.02, f"Expected <2% L2 error, got {rel_l2*100:.2f}%"
