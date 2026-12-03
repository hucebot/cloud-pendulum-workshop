"""1 kHz feedback layer between MPC updates (numpy only, any Python version).

Each MPC solve produces a `FeedbackPlan`: a nominal state/torque trajectory
sampled at `fb_dt` (1 ms) starting at the measurement time `t0`, and
time-varying LQR gains along it. The fast loop applies

    tau(t) = u_nom[j] - K[j] (x - x_nom[j]),   j = floor((t - t0) / fb_dt)

and keeps using the previous plan until the next one arrives, so the MPC
compute delay is covered by the tail of the previous plan.
"""

from dataclasses import dataclass
import struct

import numpy as np

_HDR = struct.Struct("<ddqq")  # t0, fb_dt, n, k (reference index)


@dataclass
class FeedbackPlan:
    t0: float
    fb_dt: float
    x_nom: np.ndarray  # (n, 4)
    u_nom: np.ndarray  # (n,)  [Nm]
    K: np.ndarray  # (n, 4) [Nm / state unit]
    k: int = 0

    def index(self, t):
        j = int((t - self.t0) / self.fb_dt)
        return min(max(j, 0), len(self.u_nom) - 1)

    def control(self, t, x, tau_clip, delay=0.0):
        """Torque for state x measured at time t. With an actuation delay the
        torque acts at t + delay: use the nominal there and predict x forward
        (positions with the measured velocities, velocities with the nominal
        velocity change)."""
        x = np.asarray(x, dtype=float)
        j = self.index(t + delay)
        if delay > 0:
            j0 = self.index(t)
            x = x.copy()
            x[:2] += delay * x[2:]
            x[2:] += self.x_nom[j, 2:] - self.x_nom[j0, 2:]
        tau = self.u_nom[j] - self.K[j] @ (x - self.x_nom[j])
        return float(np.clip(tau, -tau_clip, tau_clip)), j

    # --- wire format (no pickle, so the two ends may run different Pythons)
    def to_bytes(self) -> bytes:
        n = len(self.u_nom)
        body = np.concatenate([self.x_nom.ravel(), self.u_nom.ravel(), self.K.ravel()])
        return _HDR.pack(self.t0, self.fb_dt, n, self.k) + body.astype("<f8").tobytes()

    @staticmethod
    def from_bytes(b: bytes) -> "FeedbackPlan":
        t0, fb_dt, n, k = _HDR.unpack_from(b)
        a = np.frombuffer(b, dtype="<f8", offset=_HDR.size)
        x = a[: 4 * n].reshape(n, 4)
        u = a[4 * n: 5 * n]
        K = a[5 * n: 9 * n].reshape(n, 4)
        return FeedbackPlan(t0, fb_dt, x.copy(), u.copy(), K.copy(), int(k))


def pack_state(t, k, x) -> bytes:
    return struct.pack("<dq4d", t, k, *map(float, x))


def unpack_state(b: bytes):
    t, k, *x = struct.unpack("<dq4d", b)
    return t, k, np.array(x)


class VelocityFilter:
    """First-order low-pass on the measured joint velocities (positions pass
    through). tau = 0 disables it."""

    def __init__(self, tau, dt=0.001):
        self.a = 1.0 if tau <= 0 else dt / (tau + dt)
        self.v = None

    def __call__(self, x):
        x = np.array(x, dtype=float)
        if self.v is None:
            self.v = x[2:].copy()
        else:
            self.v += self.a * (x[2:] - self.v)
        x[2:] = self.v
        return x
