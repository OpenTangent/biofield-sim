#!/usr/bin/env python3
"""
biofield_sim/convergent_setpoint_v100.py — Strictly Contracting Setpoint Readout (v1.0.0)
Author: Andrew Craucamp (with autonomous AI engineering support from Amity / Open Amity)

Repairs the supercritical Euler instability discovered in v0.7.0 (`setpoint_layer.py`,
where leak=0.8 > gamma+decay=0.65 yielded spectral radius rho(M)=1.015 > 1 and
collapsed recall@8 at t=1100 to 0.004 by K=200).

Mathematical formulation:
  dV/dt = -gamma * (V - V_target) + leak * (G @ V) - decay * V
where G = D^{-1/2} W D^{-1/2} is the symmetrically normalized adjacency matrix
(with lambda_max(G) <= 1 for any symmetric non-negative W).

Strict contraction conditions enforced in __init__:
  1. leak < gamma + decay  (damping alpha = leak / (gamma + decay) in [0, 1))
  2. dt * (gamma + decay) < 1.0  (ensures non-negative monotone Euler operator M)

Under these conditions:
  - The discrete Euler operator M = (1 - dt*(gamma+decay))*I + dt*leak*G has
    spectral radius rho(M) <= 1 - dt*(gamma + decay - leak) < 1.
  - The continuous-time system matrix A = (gamma + decay)*I - leak*G is strictly
    symmetric positive definite (an M-matrix), guaranteeing a unique Lyapunov-stable
    fixed point with quadratic energy bounded below:
      V* = (I - alpha * G)^{-1} * b,   where b = (gamma / (gamma + decay)) * V_target.
  - Because (I - alpha * G)^{-1} = sum_{k>=0} alpha^k G^k and ||G||_2 <= 1, the exact
    steady state satisfies ||V*||_2 <= ||b||_2 / (1 - alpha). Note that on small or
    tightly coupled graphs (e.g., a 2-node connected pair at alpha=0.55), individual
    entries of the unclipped linear fixed point can exceed 1.0 (V*_g = b_g / (1 - alpha^2)
    approx 1.323 > 1); multiplying by the positive scalar (1 - alpha) recovers the
    exact Label Propagation / Local and Global Consistency normalisation (Zhou et al.,
    NeurIPS 2003) and symmetric damped Personalized PageRank (Haveliwala, WWW 2002)
    without altering node rankings.
"""

from __future__ import annotations
import numpy as np


class ConvergentSetpointLayer:
    """Strictly contracting goal-conditioned graph diffusion readout (damped PPR / Label Propagation)."""

    def __init__(
        self,
        n_facts: int = 160,
        n_goals: int = 4,
        gamma: float = 0.6,
        dt: float = 0.1,
        decay: float = 0.05,
        leak: float = 0.3575,  # default alpha = 0.3575 / 0.65 = 0.55 < 1
        norm: str = "weighted",
    ):
        if gamma <= 0 or decay < 0 or leak < 0 or dt <= 0:
            raise ValueError("Parameters must satisfy gamma>0, decay>=0, leak>=0, dt>0.")
        total_damping = gamma + decay
        if leak >= total_damping:
            raise ValueError(
                f"Supercritical coupling rejected: leak={leak} >= gamma+decay={total_damping:.4f}. "
                f"Strict contraction requires leak < gamma + decay (damping alpha < 1)."
            )
        if dt * total_damping >= 1.0:
            raise ValueError(
                f"Euler step size too large: dt*(gamma+decay)={dt * total_damping:.4f} >= 1.0."
            )

        self.n_facts = n_facts
        self.n_goals = n_goals
        self.total_nodes = n_facts + n_goals
        self.gamma = float(gamma)
        self.dt = float(dt)
        self.decay = float(decay)
        self.leak = float(leak)
        self.alpha = self.leak / total_damping  # damping factor in [0, 1)
        self.norm = norm

        self.V = np.zeros(self.total_nodes, dtype=float)
        self.V_target = np.zeros(self.total_nodes, dtype=float)

    def _compute_coupling(self, W: np.ndarray) -> np.ndarray:
        W_sym = 0.5 * (W + W.T)
        if self.norm == "binary":
            deg = np.sum(W_sym > 0, axis=1, keepdims=True) + 1e-12
        else:
            deg = np.sum(W_sym, axis=1, keepdims=True) + 1e-12
        return W_sym / np.sqrt(deg @ deg.T)

    def spectral_radius(self, W: np.ndarray) -> float:
        G = self._compute_coupling(W)
        n = W.shape[0]
        M = (1.0 - self.dt * (self.gamma + self.decay)) * np.eye(n) + self.dt * self.leak * G
        evals = np.linalg.eigvalsh(M)
        return float(np.max(np.abs(evals)))

    def set_goal(self, goal_idx: int):
        assert 0 <= goal_idx < self.n_goals, f"Invalid goal_idx: {goal_idx}"
        self.V_target.fill(0.0)
        self.V.fill(0.0)
        gn = self.n_facts + goal_idx
        self.V_target[gn] = 1.0
        self.V[gn] = 1.0

    def read_scores_iterative(
        self, W: np.ndarray, goal_idx: int, n_steps: int = 15, clip: bool = False
    ) -> np.ndarray:
        """
        Execute n_steps of strictly contracting Euler relaxation.
        Because rho(M) < 1 and M is non-negative, V converges monotonically to the
        unique fixed point V* = (I - alpha*G)^{-1} b with ||V*||_2 <= ||b||_2/(1 - alpha)
        (clip=False by default for exact linearity; Open Amity production morphological_layer.py
        applies [0, 1] clipping plus Concentric Sphere target weights and W_max=10.0).
        """
        self.set_goal(goal_idx)
        G = self._compute_coupling(W)
        for _ in range(n_steps):
            dV = (
                -self.gamma * (self.V - self.V_target)
                + self.leak * (G @ self.V)
                - self.decay * self.V
            ) * self.dt
            self.V = self.V + dV
            if clip:
                self.V = np.clip(self.V, 0.0, 1.0)
        return self.V[: self.n_facts].copy()

    def read_scores_closed_form(self, W: np.ndarray, goal_idx: int) -> np.ndarray:
        """
        Exact Lyapunov-stable steady state:
          A * V* = gamma * V_target,  where A = (gamma + decay)*I - leak*G (strictly SPD).
        """
        self.set_goal(goal_idx)
        G = self._compute_coupling(W)
        n = W.shape[0]
        A = (self.gamma + self.decay) * np.eye(n) - self.leak * G
        V_star = np.linalg.solve(A, self.gamma * self.V_target)
        self.V = V_star
        return V_star[: self.n_facts].copy()
