"""Pendubot model of the CloudPendulum double pendulum (shoulder actuated).

Equations follow `double_pendulum.model.plant.DoublePendulumPlant`
("UnderactuatedLecture" formulas), the model that sysid_fit.py identifies:

    M(q) ddq + C(q, dq) dq - G(q) + F(dq) = B tau,   B = [1, 0]^T

State x = [q1, q2, dq1, dq2] (q1 from the downward vertical, q2 relative to
link 1); control u = [tau1] (shoulder torque).

* `PendubotDP` -- a diffsqp `Dynamics` (torch, batched) used by the optimizer:
  RK4 discretization, closed-form Jacobians, smooth Coulomb friction.
* `Plant` (in plant.py, numpy only) -- RK4 "true" plant with the exact
  atan(100 v) friction of the identified model, used as the simulated robot.
"""

import math

import numpy as np
import torch

from diffsqp.dynamics import Dynamics

from plant import DPParams, Plant, tip_height, _accel, DEFAULT_PARAMS  # noqa: F401


class PendubotDP(Dynamics):
    """diffsqp dynamics of the identified pendubot (u = shoulder torque)."""

    def __init__(self, params: DPParams, coulomb_eps: float = 0.1, u_scale: float = 0.1):
        """The control is normalized: tau1 = u_scale * u (better QP scaling)."""
        super().__init__(nx=4, nu=1, nq=2, nv=2)
        self.p = params
        self.u_scale = u_scale
        self.eps = coulomb_eps
        k = math.pi / 2  # atan(100 v) saturates at pi/2

        def fric(dq1, dq2):
            return (
                params.b1 * dq1 + params.cf1 * k * torch.tanh(dq1 / self.eps)
                + params.d1 * dq1 * torch.abs(dq1),
                params.b2 * dq2 + params.cf2 * k * torch.tanh(dq2 / self.eps)
                + params.d2 * dq2 * torch.abs(dq2),
            )

        self._fric = fric

        def fc_single(x, u):
            ddq1, ddq2 = _accel(self.p, x[0], x[1], x[2], x[3], self.u_scale * u[0], self._fric)
            return torch.stack([x[2], x[3], ddq1, ddq2])

        self._fc_single = fc_single
        self._jac_x = torch.vmap(torch.func.jacfwd(fc_single, argnums=0))
        self._jac_u = torch.vmap(torch.func.jacfwd(fc_single, argnums=1))

    def fc(self, x, u):
        ddq1, ddq2 = _accel(
            self.p, x[..., 0], x[..., 1], x[..., 2], x[..., 3], self.u_scale * u[..., 0],
            self._fric,
        )
        return torch.stack([x[..., 2], x[..., 3], ddq1, ddq2], dim=-1)

    def _jacobians(self, x, u):
        """Closed-form d(ddq)/dx and d(ddq)/du: d ddq = M^-1 (df - dM ddq).
        (The functorch jacfwd above is kept as a reference for tests; it is
        ~5x slower because of its Python overhead.)"""
        p = self.p
        q1, q2, dq1, dq2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        s2, c2 = torch.sin(q2), torch.cos(q2)
        c1, c12 = torch.cos(q1), torch.cos(q1 + q2)
        h = p.h
        m11 = p.A + 2 * h * c2
        m12 = p.Bp + h * c2
        m22 = p.D
        det = m11 * m22 - m12 * m12
        i11, i12, i22 = m22 / det, -m12 / det, m11 / det
        ddq1, ddq2 = _accel(p, q1, q2, dq1, dq2, self.u_scale * u[..., 0], self._fric)

        k = math.pi / 2
        dF1 = (p.b1 + p.cf1 * k / self.eps * (1 - torch.tanh(dq1 / self.eps) ** 2)
               + 2 * p.d1 * torch.abs(dq1))
        dF2 = (p.b2 + p.cf2 * k / self.eps * (1 - torch.tanh(dq2 / self.eps) ** 2)
               + 2 * p.d2 * torch.abs(dq2))
        g2 = -p.g2 * c12
        z = torch.zeros_like(q1)
        # df/dx_j for j = q1, q2, dq1, dq2 (f = G - C dq - F + B tau)
        df1 = [
            -p.g1 * c1 - p.g2 * c12,
            g2 + 2 * h * c2 * dq1 * dq2 + h * c2 * dq2 * dq2,
            2 * h * s2 * dq2 - dF1,
            2 * h * s2 * (dq1 + dq2),
        ]
        df2 = [g2, g2 - h * c2 * dq1 * dq1, -2 * h * s2 * dq1 - z, -dF2 + z]
        # dM/dq2 only
        dm11, dm12 = -2 * h * s2, -h * s2
        r1 = list(df1)
        r2 = list(df2)
        r1[1] = r1[1] - (dm11 * ddq1 + dm12 * ddq2)
        r2[1] = r2[1] - dm12 * ddq1
        Jx = torch.zeros((*x.shape[:-1], 4, 4), dtype=x.dtype, device=x.device)
        Jx[..., 0, 2] = 1.0
        Jx[..., 1, 3] = 1.0
        for j in range(4):
            Jx[..., 2, j] = i11 * r1[j] + i12 * r2[j]
            Jx[..., 3, j] = i12 * r1[j] + i22 * r2[j]
        Ju = torch.zeros((*x.shape[:-1], 4, 1), dtype=x.dtype, device=x.device)
        Ju[..., 2, 0] = i11 * self.u_scale * p.tau_gain
        Ju[..., 3, 0] = i12 * self.u_scale * p.tau_gain
        return Jx, Ju

    # --- RK4 discretization (overrides the base semi-implicit Euler) -------
    # The swing-up runs at ~20 rad/s and the upright is very unstable, so the
    # 10 ms semi-implicit Euler step of the base class is too inaccurate.

    def _rk4(self, x, u, dt, jac):
        h = dt
        k1 = self.fc(x, u)
        x2 = x + 0.5 * h * k1
        k2 = self.fc(x2, u)
        x3 = x + 0.5 * h * k2
        k3 = self.fc(x3, u)
        x4 = x + h * k3
        k4 = self.fc(x4, u)
        xn = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not jac:
            return xn
        eye = torch.eye(4, dtype=x.dtype, device=x.device)
        A1, B1 = self._jacobians(x, u)
        A2, B2 = self._jacobians(x2, u)
        A3, B3 = self._jacobians(x3, u)
        A4, B4 = self._jacobians(x4, u)
        # dk_i/dx and dk_i/du via the chain rule through the stage points
        K1x, K1u = A1, B1
        K2x = A2 @ (eye + 0.5 * h * K1x)
        K2u = A2 @ (0.5 * h * K1u) + B2
        K3x = A3 @ (eye + 0.5 * h * K2x)
        K3u = A3 @ (0.5 * h * K2u) + B3
        K4x = A4 @ (eye + h * K3x)
        K4u = A4 @ (h * K3u) + B4
        Fx = eye + h / 6 * (K1x + 2 * K2x + 2 * K3x + K4x)
        Fu = h / 6 * (K1u + 2 * K2u + 2 * K3u + K4u)
        return xn, Fx, Fu

    def f(self, x, u, dt):
        return self._rk4(x, u, dt, jac=False)

    def _rk4_jac_cached(self, x, u, dt):
        # diffsqp calls fx and fu back to back on the same tensors: reuse the
        # RK4 sweep (keyed on storage + in-place version counters)
        key = (x.data_ptr(), x._version, tuple(x.shape), u.data_ptr(), u._version, dt)
        if getattr(self, "_jac_key", None) != key:
            self._jac_val = self._rk4(x, u, dt, jac=True)
            self._jac_key = key
        return self._jac_val

    def fx(self, x, u, dt):
        return self._rk4_jac_cached(x, u, dt)[1]

    def fu(self, x, u, dt):
        return self._rk4_jac_cached(x, u, dt)[2]

    def fcx(self, x, u):
        return self._jacobians(x, u)[0]

    def fcu(self, x, u):
        return self._jacobians(x, u)[1]

    def fcx_autodiff(self, x, u):
        lead = x.shape[:-1]
        J = self._jac_x(x.reshape(-1, 4), u.reshape(-1, 1))
        return J.reshape(*lead, 4, 4)

    def fcu_autodiff(self, x, u):
        lead = x.shape[:-1]
        J = self._jac_u(x.reshape(-1, 4), u.reshape(-1, 1))
        return J.reshape(*lead, 4, 1)
