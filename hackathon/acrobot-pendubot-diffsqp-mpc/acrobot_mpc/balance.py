"""Upright balance LQR (numpy only, used by sim_mpc.py and hw_mpc.py).

Discrete LQR at 1 kHz about x* = [pi, 0, 0, 0] for the model linearized
with Coulomb friction smoothed as tanh(v / fric_eps). The actuation delay is handled by augmenting
the state with the last n_d commanded torques:

    z = [dx, u_{k-n_d}, ..., u_{k-1}],  dx_{k+1} = A dx_k + B u_{k-n_d}

so the gain K = [Kx, Ku] is u_k = -Kx dx_k - Ku [past torques].
"""

from dataclasses import replace

import numpy as np

from plant import DPParams, Plant

DT = 0.001


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def upright_error(x):
    """x - x* with the angles wrapped (q1 upright at pi mod 2 pi)."""
    return np.array([wrap(x[0] - np.pi), wrap(x[1]), x[2], x[3]])


def _linearize(p, dt=DT, eps=1e-6, fric_eps=1.0):
    # Coulomb friction enters as its smoothed slope cf * (pi/2) / fric_eps
    # (same smoothing as the MPC model; without it the design ignores the
    # strong friction near v = 0 and the loop fails in simulation)
    k = np.pi / 2 / fric_eps if fric_eps else 0.0
    p0 = replace(p, b1=p.b1 + p.cf1 * k, b2=p.b2 + p.cf2 * k, cf1=0.0, cf2=0.0, d1=0.0, d2=0.0)
    pl = Plant(p0, torque_limit=10.0)
    xs = np.array([np.pi, 0.0, 0.0, 0.0])
    A = np.zeros((4, 4))
    for j in range(4):
        e = np.zeros(4); e[j] = eps
        A[:, j] = (pl.step(xs + e, 0.0, dt, 1) - pl.step(xs - e, 0.0, dt, 1)) / (2 * eps)
    B = ((pl.step(xs, eps, dt, 1) - pl.step(xs, -eps, dt, 1)) / (2 * eps))[:, None]
    return A, B


def _dare(A, B, Q, R, iters=200000, tol=1e-10):
    P = Q.copy()
    for _ in range(iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        Pn = Q + A.T @ P @ (A - B @ K)
        if np.abs(Pn - P).max() < tol * max(1.0, np.abs(P).max()):
            P = Pn
            break
        P = Pn
    return np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)


def design(p: DPParams, Q=(1.0, 1.0, 0.01, 0.01), R=1e4, delay=None, dt=DT, fric_eps=1.0):
    """Returns (Kx (4,), Ku (n_d,)) for u = -Kx dx - Ku u_past."""
    A, B = _linearize(p, dt, fric_eps=fric_eps)
    n_d = int(round((p.tau_delay if delay is None else delay) / dt))
    n = 4 + n_d
    Aa = np.zeros((n, n)); Ba = np.zeros((n, 1))
    Aa[:4, :4] = A
    if n_d == 0:
        Ba[:4] = B
    else:
        Aa[:4, 4:5] = B          # oldest queued torque acts now
        for i in range(n_d - 1):  # shift the queue
            Aa[4 + i, 5 + i] = 1.0
        Ba[n - 1, 0] = 1.0        # newest command enters the queue
    Qa = np.zeros((n, n)); Qa[:4, :4] = np.diag(Q)
    Qa[4:, 4:] = 1e-9 * np.eye(n_d)
    K = _dare(Aa, Ba, Qa, np.array([[R]]))[0]
    return K[:4], K[4:]


class BalanceController:
    def __init__(self, p: DPParams, Q=(1.0, 1.0, 0.01, 0.01), R=1e4, delay=None, tau_clip=0.15,
                 fric_eps=1.0):
        self.Kx, self.Ku = design(p, Q, R, delay, fric_eps=fric_eps)
        self.tau_clip = tau_clip
        self.past = np.zeros(len(self.Ku))  # oldest first

    def reset(self, past_torques=None):
        self.past[:] = 0.0
        if past_torques is not None and len(self.past):
            pt = np.asarray(past_torques, float)[-len(self.past):]
            self.past[len(self.past) - len(pt):] = pt

    def __call__(self, x):
        u = -self.Kx @ upright_error(x) - self.Ku @ self.past
        u = float(np.clip(u, -self.tau_clip, self.tau_clip))
        if len(self.past):
            self.past = np.r_[self.past[1:], u]
        return u

    def push(self, u):
        """Record a torque commanded by another controller."""
        if len(self.past):
            self.past = np.r_[self.past[1:], u]
