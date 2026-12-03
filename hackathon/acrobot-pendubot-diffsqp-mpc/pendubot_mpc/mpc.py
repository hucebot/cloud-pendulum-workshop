"""Tracking MPC for the pendubot with diffsqp.

At every control step:
  1. the reference window [k, k + H] is copied into the stage costs,
  2. the previous solution is shifted one step as the warm start,
  3. the measured state is written into x[:, 0] (initial-state embedding;
     diffsqp keeps x_0 fixed and the SQP closes the resulting gap),
  4. a few SQP iterations are run and the first torque is returned.
After the reference ends, the window is padded with the upright goal (u = 0),
so the same MPC catches and balances the pendubot.
"""

import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

from diffsqp.solvers import sqp_solve  # noqa: E402

from model import PendubotDP, DPParams  # noqa: E402
from ocp import make_problem, empty_guess, sqp_params, lqr_cost  # noqa: E402


def upright_cost_to_go(dyn, x_goal, dt, Q, R):
    """DARE solution at the goal (u = 0) for the model discretized at dt."""
    import scipy.linalg as sl
    x = torch.as_tensor(x_goal, dtype=torch.float64)[None]
    u = torch.zeros(1, 1, dtype=torch.float64)
    A = dyn.fx(x, u, dt)[0].numpy()
    B = dyn.fu(x, u, dt)[0].numpy()
    return sl.solve_discrete_are(A, B, Q, R)


class PendubotMPC:
    def __init__(
        self,
        ref_path="swingup.npz",
        params: DPParams | None = None,
        horizon=40,
        sqp_iters=2,
        admm_iters=30,
        tau_max=0.1,
        vel_max=(30.0, 30.0),
        Q=(10.0, 10.0, 0.1, 0.1),
        R=0.1,
        Qf=(100.0, 100.0, 1.0, 1.0),
        line_search=True,
        tau_clip=0.15,
        coulomb_eps=1.0,
        dt=None,
        admm_tol=1e-4,
        R_prox=0.0,
        upright_terminal=True,
        term_scale=1.0,
    ):
        ref = np.load(ref_path)
        ref_dt = float(ref["dt"])
        self.dt = dt or ref_dt
        self.tau_max = tau_max
        self.tau_clip = tau_clip
        x_r, u_r = ref["x"], ref["u"]
        if abs(self.dt - ref_dt) > 1e-12:
            # Resample: linear interpolation of states, zero-order hold of torques
            t_r = np.arange(len(x_r)) * ref_dt
            t = np.arange(0.0, t_r[-1] + 1e-9, self.dt)
            x_r = np.stack([np.interp(t, t_r, x_r[:, i]) for i in range(4)], -1)
            u_r = u_r[np.minimum((t[:-1] / ref_dt + 1e-9).astype(int), len(u_r) - 1)]
        x_ref = torch.as_tensor(x_r)
        u_ref = torch.as_tensor(u_r) / tau_max  # normalized control
        # Pad with the final (upright) state so the window never runs out
        n_pad = horizon + 1
        self.x_ref = torch.cat([x_ref, x_ref[-1:].expand(n_pad, 4).clone()])
        self.x_ref[len(x_ref):, 2:] = 0.0
        self.u_ref = torch.cat([u_ref, torch.zeros(n_pad)])[:, None]
        self.n_ref = len(x_ref)
        self.x_goal = self.x_ref[-1].clone()

        self.H = horizon
        self.params = params or DPParams.from_yaml()
        dyn = PendubotDP(self.params, u_scale=tau_max, coulomb_eps=coulomb_eps)
        self.problem = make_problem(dyn, horizon + 1, self.dt, 1.0, vel_max=vel_max)
        self.stage_costs = []
        self.prox_costs = []
        for _ in range(horizon):
            c = lqr_cost(Q, [R], x_des=torch.zeros(1, 4), u_des=torch.zeros(1, 1))
            self.stage_costs.append(c)
            stage = [c]
            if R_prox > 0:
                # Proximal term: keep torques close to the previous (shifted)
                # plan, so consecutive plans do not flip between the limits
                cp = lqr_cost([0.0] * 4, [R_prox], u_des=torch.zeros(1, 1))
                self.prox_costs.append(cp)
                stage.append(cp)
            self.problem.costs.append(stage)
        self.term_cost = lqr_cost(Qf, x_des=torch.zeros(1, 4))
        self.problem.costs.append([self.term_cost])
        # Terminal cost once the horizon ends on the upright goal: the
        # infinite-horizon LQR cost-to-go there, so the 0.4 s horizon acts
        # like an infinite one (with Qf alone the upright is barely stabilized)
        self.Qf_default = self.term_cost.Q.clone()
        self.upright_terminal = upright_terminal
        self.term_scale = term_scale
        self.P_up = torch.as_tensor(upright_cost_to_go(
            dyn, self.x_goal, self.dt, np.diag(Q), np.array([[R]])))[None]

        self.sqp = sqp_params(
            sqp_max_iter=sqp_iters,
            admm_max_iter=admm_iters,
            ls_max_iter=5 if line_search else 0,
            sqp_cost_eps=0.0,  # always run the fixed number of iterations
            sqp_viol_eps=0.0,
            admm_abs_tolerance=admm_tol,
            admm_rel_tolerance=admm_tol,
        )
        self.guess = None
        self.k = 0
        self.last_solve_time = 0.0

    def reset(self, x0, k=0):
        """Warm start from the reference window at index k, measured x0."""
        self.k = k
        kk = min(k, self.n_ref - 1)
        g = empty_guess(1, self.H + 1)
        g.x[0] = self.x_ref[kk: kk + self.H + 1]
        g.u[0] = self.u_ref[kk: kk + self.H]
        g.x[0, 0] = torch.as_tensor(x0)
        self.guess = g

    def _set_window(self, k):
        k = min(k, self.n_ref - 1)
        for i, c in enumerate(self.stage_costs):
            c.x_des.copy_(self.x_ref[k + i][None])
            c.u_des.copy_(self.u_ref[k + i][None])
        self.term_cost.x_des.copy_(self.x_ref[k + self.H][None])
        at_goal = self.upright_terminal and k + self.H >= self.n_ref - 1
        self.term_cost.Q.copy_(self.Qf_default + self.term_scale * self.P_up if at_goal else self.Qf_default)

    def _shift(self, sol, steps):
        if steps <= 0:
            return sol
        g = empty_guess(1, self.H + 1)
        s = min(steps, self.H)
        g.x[:, : self.H + 1 - s] = sol.x[:, s:]
        g.u[:, : self.H - s] = sol.u[:, s:]
        # Fill the tail with the reference window of the new index self.k
        kk = min(self.k, self.n_ref - 1)
        g.x[0, self.H + 1 - s:] = self.x_ref[kk + self.H + 1 - s: kk + self.H + 1]
        g.u[0, self.H - s:] = self.u_ref[kk + self.H - s: kk + self.H]
        return g

    def step(self, x_meas, k):
        """Torque [Nm] for measured state `x_meas` at reference index `k`."""
        if self.guess is None or k < self.k:
            self.reset(x_meas, k)  # first call, or a new swing-up attempt
        shift = k - self.k
        self.k = k
        guess = self._shift(self.guess, shift)
        guess.x[0, 0] = torch.as_tensor(np.asarray(x_meas, dtype=np.float64))
        self._set_window(k)
        for i, cp in enumerate(self.prox_costs):
            cp.u_des.copy_(guess.u[:, i])
        t0 = time.perf_counter()
        sol, _ = sqp_solve(self.problem, self.sqp, guess)
        self.last_solve_time = time.perf_counter() - t0
        if not torch.isfinite(sol.u).all() or not torch.isfinite(sol.x).all():
            # Fall back to the reference and restart the warm start
            self.reset(x_meas, k)
            return float(self.tau_max * self.u_ref[min(k, len(self.u_ref) - 1), 0])
        self.guess = sol
        self.prediction = sol.x[0].numpy()
        tau = float(self.tau_max * sol.u[0, 0, 0])
        return max(-self.tau_clip, min(self.tau_clip, tau))


class MPCPlanner:
    """MPC at `mpc.dt` + time-varying LQR gains for a fast (fb_dt) feedback loop.

    The gains come from a Riccati recursion on the model linearized along the
    MPC prediction: coarse (MPC dt) from the end of the horizon back to knot
    `n_periods`, then fine (fb_dt) over the first `n_periods` MPC intervals,
    which is the part the fast loop actually uses.
    """

    def __init__(self, mpc: PendubotMPC, fb_dt=0.001, n_periods=3,
                 Q_fb=(10.0, 10.0, 0.1, 0.1), R_fb=0.1, Qf_fb=None, coulomb_eps=1.0, term_scale=1.0,
                 R_bal=None):
        self.mpc = mpc
        self.fb_dt = fb_dt
        self.r = int(round(mpc.dt / fb_dt))
        self.n_periods = n_periods
        self.Q = np.diag(Q_fb)
        self.R = np.array([[R_fb]])
        self.R_track = self.R
        # Torque weight once the reference is over (balancing at the upright)
        self.R_bal = self.R if R_bal is None else np.array([[R_bal]])
        self.Qf = np.diag(Qf_fb) if Qf_fb is not None else 10 * self.Q
        self.dyn = PendubotDP(mpc.params, u_scale=mpc.tau_max, coulomb_eps=coulomb_eps)
        self.last_plan_time = 0.0
        # Feedback cost-to-go at the upright (coarse dt), the Riccati
        # terminal condition when the horizon ends on the goal
        self.P_up = self.Qf + term_scale * upright_cost_to_go(self.dyn, mpc.x_goal, mpc.dt, self.Q, self.R)

    def _riccati(self, A, B, P):
        """Backward recursion over stacked (A, B); returns gains and P_0."""
        n = len(A)
        K = np.zeros((n, 1, 4))
        for i in range(n - 1, -1, -1):
            a, b = A[i], B[i]
            BtP = b.T @ P  # (1, 4): scalar input, so no matrix solve
            K[i] = (BtP @ a) / (self.R[0, 0] + (BtP @ b)[0, 0])
            P = self.Q + a.T @ P @ (a - b @ K[i])
        return K, P

    def plan(self, x_meas, k, t0):
        from feedback import FeedbackPlan

        t_start = time.perf_counter()
        self.R = self.R_bal if k >= self.mpc.n_ref - 1 else self.R_track
        self.mpc.step(x_meas, k)
        sol = self.mpc.guess
        xp = sol.x[0]  # (H+1, 4)
        up = sol.u[0]  # (H, 1) normalized
        H, m, r = self.mpc.H, self.n_periods, self.r

        # Coarse Riccati from the end of the horizon to knot m
        A_c = self.dyn.fx(xp[:-1], up, self.mpc.dt).numpy()
        B_c = self.dyn.fu(xp[:-1], up, self.mpc.dt).numpy()
        at_goal = self.mpc.upright_terminal and self.mpc.k + H >= self.mpc.n_ref - 1
        _, P_m = self._riccati(A_c[m:], B_c[m:], self.P_up if at_goal else self.Qf)

        # Fine nominal over the first m intervals: torque held, states by
        # cubic Hermite (positions) / linear (velocities) between knots
        s = (np.arange(m * r) % r) / r
        i0 = np.arange(m * r) // r
        X = xp.numpy()
        x0, x1 = X[i0], X[i0 + 1]
        T = self.mpc.dt
        h00, h10 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s
        h01, h11 = -2 * s**3 + 3 * s**2, s**3 - s**2
        q = (h00[:, None] * x0[:, :2] + h10[:, None] * T * x0[:, 2:]
             + h01[:, None] * x1[:, :2] + h11[:, None] * T * x1[:, 2:])
        v = (1 - s)[:, None] * x0[:, 2:] + s[:, None] * x1[:, 2:]
        x_fine = np.concatenate([q, v], -1)
        u_fine = up.numpy()[i0, 0]

        # Fine Riccati along the fine nominal
        xf = torch.as_tensor(x_fine)
        uf = torch.as_tensor(u_fine)[:, None]
        A_f = self.dyn.fx(xf, uf, self.fb_dt).numpy()
        B_f = self.dyn.fu(xf, uf, self.fb_dt).numpy()
        K_f, _ = self._riccati(A_f, B_f, P_m)

        self.last_plan_time = time.perf_counter() - t_start
        return FeedbackPlan(
            t0=t0,
            fb_dt=self.fb_dt,
            x_nom=x_fine,
            u_nom=self.mpc.tau_max * u_fine,
            K=self.mpc.tau_max * K_f[:, 0, :],
            k=k,
        )
