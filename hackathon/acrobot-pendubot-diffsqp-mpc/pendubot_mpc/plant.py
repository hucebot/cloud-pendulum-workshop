"""Numpy-only parts of the pendubot model (no torch / diffsqp needed), shared by
the MPC process and the hardware loop.

Same robot and identified parameters as ../acrobot_mpc, but in Pendubot mode:
the SHOULDER is actuated and the elbow is passive.

Equations follow `double_pendulum.model.plant.DoublePendulumPlant`
("UnderactuatedLecture" formulas), which the system identification fits:

    M(q) ddq + C(q, dq) dq - G(q) + F(dq) = B tau,   B = [1, 0]^T

State x = [q1, q2, dq1, dq2] (q1 from the downward vertical, q2 relative to
link 1); control = shoulder torque tau1 [Nm].
"""

from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
IDENTIFIED_PARAMS = HERE / "params_identified.yml"  # copied from ../acrobot_mpc
# Pendubot-mode refit (shoulder torque gain and friction), see sysid_fit.py
PENDUBOT_PARAMS = HERE / "params_pendubot.yml"
DEFAULT_PARAMS = PENDUBOT_PARAMS if PENDUBOT_PARAMS.exists() else IDENTIFIED_PARAMS

BASE_KEYS = ("A", "Bp", "D", "h", "g1", "g2", "b1", "b2", "cf1", "cf2")


@dataclass
class DPParams:
    """Base (identifiable) parameters of the double-pendulum dynamics:

        M = [[A + 2 h c2, Bp + h c2], [Bp + h c2, D]]
        C dq = [-h s2 (2 dq1 dq2 + dq2^2), h s2 dq1^2]
        G = -[g1 s1 + g2 s12, g2 s12]
        F = [b1 dq1 + cf1 atan(100 dq1) + d1 dq1|dq1|, (same for joint 2)]

    The masses, inertias, COM distances and rotor inertia of the full model
    only enter through these combinations (see `from_physical`).
    """

    A: float
    Bp: float
    D: float
    h: float
    g1: float
    g2: float
    b1: float
    b2: float
    cf1: float
    cf2: float
    l1: float = 0.05
    l2: float = 0.05
    d1: float = 0.0  # quadratic (speed^2) friction, F_i += d_i dq_i |dq_i|
    d2: float = 0.0
    tau_delay: float = 0.0  # actuation delay [s] (not part of the dynamics)
    tau_gain: float = 1.0  # delivered / commanded (shoulder) torque

    @staticmethod
    def from_physical(d: dict) -> "DPParams":
        g = float(d.get("g", 9.81))
        gr, Ir = float(d.get("gr", 1.0)), float(d.get("Ir", 0.0))
        m1, m2, l1, l2 = (float(d[k]) for k in ("m1", "m2", "l1", "l2"))
        r1, r2, I1, I2 = (float(d[k]) for k in ("r1", "r2", "I1", "I2"))
        return DPParams(
            A=I1 + I2 + m2 * l1**2 + gr**2 * Ir + Ir,
            Bp=I2 - gr * Ir,
            D=I2 + gr**2 * Ir,
            h=m2 * l1 * r2,
            g1=(m1 * r1 + m2 * l1) * g,
            g2=m2 * r2 * g,
            b1=float(d["b1"]), b2=float(d["b2"]),
            cf1=float(d["cf1"]), cf2=float(d["cf2"]),
            l1=l1, l2=l2,
        )

    @staticmethod
    def from_yaml(path=None) -> "DPParams":
        with open(path or DEFAULT_PARAMS) as f:
            d = yaml.safe_load(f)
        if "A" in d:
            return DPParams(**{k: float(v) for k, v in d.items()
                               if k in DPParams.__dataclass_fields__})
        return DPParams.from_physical(d)

    def to_yaml(self, path, comment=""):
        with open(path, "w") as f:
            if comment:
                f.write("".join(f"# {line}\n" for line in comment.splitlines()))
            yaml.safe_dump({k: float(getattr(self, k)) for k in self.__dataclass_fields__}, f)

    def as_vector(self):
        return np.array([getattr(self, k) for k in BASE_KEYS])

    def perturbed(self, inertia=1.0, fric=1.0) -> "DPParams":
        """Model-mismatch copy: inertial terms and friction scaled."""
        return replace(self, A=self.A * inertia, Bp=self.Bp * inertia, D=self.D * inertia,
                       h=self.h * inertia, b1=self.b1 * fric, b2=self.b2 * fric,
                       cf1=self.cf1 * fric, cf2=self.cf2 * fric)


def _accel(p: DPParams, q1, q2, dq1, dq2, tau1, fric):
    """Joint accelerations; works elementwise on numpy arrays or torch tensors."""
    torch = sys.modules.get("torch")
    lib = torch if torch is not None and isinstance(q1, torch.Tensor) else np
    s1, s2, c2 = lib.sin(q1), lib.sin(q2), lib.cos(q2)
    s12 = lib.sin(q1 + q2)
    h = p.h

    m11 = p.A + 2 * h * c2
    m12 = p.Bp + h * c2
    m22 = p.D

    # C dq
    cdq1 = -2 * h * s2 * dq2 * dq1 - h * s2 * dq2 * dq2
    cdq2 = h * s2 * dq1 * dq1
    # Gravity (on the right-hand side)
    G1 = -p.g1 * s1 - p.g2 * s12
    G2 = -p.g2 * s12
    F1, F2 = fric(dq1, dq2)

    f1 = G1 - cdq1 - F1 + p.tau_gain * tau1
    f2 = G2 - cdq2 - F2
    det = m11 * m22 - m12 * m12
    ddq1 = (m22 * f1 - m12 * f2) / det
    ddq2 = (-m12 * f1 + m11 * f2) / det
    return ddq1, ddq2


class Plant:
    """Simulated robot: identified model with exact friction, RK4 integration."""

    def __init__(self, params: DPParams, torque_limit: float = 0.15):
        self.p = params
        self.tau_max = torque_limit

        def fric(dq1, dq2):
            return (
                params.b1 * dq1 + params.cf1 * np.arctan(100 * dq1) + params.d1 * dq1 * np.abs(dq1),
                params.b2 * dq2 + params.cf2 * np.arctan(100 * dq2) + params.d2 * dq2 * np.abs(dq2),
            )

        self._fric = fric

    def f(self, x, tau1):
        ddq1, ddq2 = _accel(self.p, x[0], x[1], x[2], x[3], tau1, self._fric)
        return np.array([x[2], x[3], ddq1, ddq2])

    def step(self, x, tau1, dt, substeps=4):
        tau1 = float(np.clip(tau1, -self.tau_max, self.tau_max))
        h = dt / substeps
        for _ in range(substeps):
            k1 = self.f(x, tau1)
            k2 = self.f(x + 0.5 * h * k1, tau1)
            k3 = self.f(x + 0.5 * h * k2, tau1)
            k4 = self.f(x + h * k3, tau1)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return x


def tip_height(p: DPParams, x):
    x = np.asarray(x)
    return -p.l1 * np.cos(x[..., 0]) - p.l2 * np.cos(x[..., 0] + x[..., 1])
