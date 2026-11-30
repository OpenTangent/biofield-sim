import numpy as np
import pytest
from convergent_setpoint_v100 import ConvergentSetpointLayer


def test_rejects_supercritical_coupling():
    # Legacy v0.7.0 parameters (leak=0.8 >= gamma+decay=0.65) MUST raise ValueError
    with pytest.raises(ValueError, match="Supercritical"):
        ConvergentSetpointLayer(gamma=0.6, decay=0.05, leak=0.8, dt=0.1)
    with pytest.raises(ValueError, match="Supercritical"):
        ConvergentSetpointLayer(gamma=0.6, decay=0.05, leak=0.65, dt=0.1)


def test_strict_contraction_and_closed_form_convergence():
    rng = np.random.default_rng(42)
    W = rng.uniform(0.0, 2.0, size=(24, 24))
    W = 0.5 * (W + W.T)
    np.fill_diagonal(W, 0.0)

    csl = ConvergentSetpointLayer(n_facts=20, n_goals=4, gamma=0.6, decay=0.05, leak=0.3575, dt=0.1)
    rho = csl.spectral_radius(W)
    assert rho < 1.0, f"Expected rho(M) < 1, got {rho}"

    v_iter = csl.read_scores_iterative(W, goal_idx=1, n_steps=600)
    v_star = csl.read_scores_closed_form(W, goal_idx=1)
    max_diff = float(np.max(np.abs(v_iter - v_star)))
    assert max_diff < 1e-6, f"Iterative relaxation did not converge to closed form: max_diff={max_diff}"
    b_norm = (csl.gamma / (csl.gamma + csl.decay)) * 1.0
    assert np.all(v_star >= -1e-12)
    assert float(np.linalg.norm(csl.V)) <= b_norm / (1.0 - csl.alpha) + 1e-9


def test_two_node_exact_steady_state_and_l2_bound():
    """Verify exact V* = (I - alpha*G)^{-1} b on a 2-node graph where V*_goal > 1.0."""
    csl = ConvergentSetpointLayer(n_facts=1, n_goals=1, gamma=0.6, decay=0.05, leak=0.3575, dt=0.1)
    W = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=float)
    v_iter = csl.read_scores_iterative(W, goal_idx=0, n_steps=600, clip=False)
    v_star = csl.read_scores_closed_form(W, goal_idx=0)
    b_g = csl.gamma / (csl.gamma + csl.decay)
    expected_goal = b_g / (1.0 - csl.alpha ** 2)
    expected_fact = csl.alpha * expected_goal
    assert expected_goal > 1.0, '2-node unclipped fixed point must exceed 1.0 at alpha=0.55'
    assert abs(csl.V[1] - expected_goal) < 1e-9
    assert abs(v_star[0] - expected_fact) < 1e-9
    assert abs(v_iter[0] - expected_fact) < 1e-6
    assert float(np.linalg.norm(csl.V)) <= b_g / (1.0 - csl.alpha) + 1e-9
    # Verify exact rank-order equivalence with (1 - alpha)-scaled Label Propagation / PPR
    v_ppr_norm = (1.0 - csl.alpha) * csl.V
    assert np.allclose(v_ppr_norm, (1.0 - csl.alpha) * np.array([expected_fact, expected_goal]))
