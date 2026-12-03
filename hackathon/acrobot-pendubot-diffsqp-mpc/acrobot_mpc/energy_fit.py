"""Friction from the energy balance of swing-up logs.

Over a window, dE = int(tau(t - delay) dq2) - int(F1 dq1 + F2 dq2) with
F_i = b_i dq_i + cf_i sign(dq_i) + d_i dq_i |dq_i|. The inertial/gravity
parameters are kept from params_identified.yml; only friction and an elbow
torque gain are fitted (nonnegative least squares on the window integrals).
"""
import argparse
import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import butter, filtfilt

from plant import DPParams, IDENTIFIED_PARAMS


def energy(p, x):
    q1, q2, d1, d2 = x.T
    c2 = np.cos(q2)
    T = 0.5 * ((p.A + 2 * p.h * c2) * d1 * d1 + 2 * (p.Bp + p.h * c2) * d1 * d2 + p.D * d2 * d2)
    return T - p.g1 * np.cos(q1) - p.g2 * np.cos(q1 + q2)


def segments(path):
    """(t, x, tau) of contiguous logged pieces (hw_mpc logs)."""
    L = np.load(path)["log"]
    L = L[~np.isnan(L[:, 5])]
    cut = np.where(np.diff(L[:, 0]) > 0.02)[0] + 1
    return [(s[:, 0], s[:, 1:5], s[:, 5]) for s in np.split(L, cut) if len(s) > 500]


def rows(p, t, x, tau, delay, win):
    b, a = butter(4, 30 / 500)
    v = filtfilt(b, a, x[:, 2:], axis=0)
    xs = np.c_[x[:, :2], v]
    E = energy(p, xs)
    d = int(round(delay / 1e-3))
    taud = np.r_[np.full(d, tau[0]), tau[:-d]] if d else tau
    dt = np.gradient(t)
    d1, d2 = v[:, 0], v[:, 1]
    # integrands: elbow input power, then friction power columns
    cols = np.stack([taud * d2,
                     -d1 * d1, -d2 * d2, -np.abs(d1), -np.abs(d2), -np.abs(d1) ** 3, -np.abs(d2) ** 3], -1)
    n = int(win / 1e-3)
    Y, y, sp = [], [], []
    for i in range(50, len(t) - n - 50, n // 2):
        s = slice(i, i + n)
        Y.append((cols[s] * dt[s, None]).sum(0))
        y.append(E[i + n] - E[i])
        sp.append(np.abs(v[s]).max())
    return np.array(Y), np.array(y), np.array(sp)


KEYS = ["gain", "b1", "b2", "cf1", "cf2", "d1", "d2"]


def fit(p, files, delay, win, fix_gain=None):
    Ys, ys = [], []
    for f in files:
        for seg in segments(f):
            Y, y, _ = rows(p, *seg, delay, win)
            Ys.append(Y); ys.append(y)
    Y, y = np.concatenate(Ys), np.concatenate(ys)
    lo = np.zeros(Y.shape[1]); hi = np.full(Y.shape[1], np.inf)
    if fix_gain is not None:
        lo[0], hi[0] = fix_gain - 1e-9, fix_gain + 1e-9
    s = np.abs(Y).max(0) + 1e-12
    th = lsq_linear(Y / s, y, bounds=(lo * s, hi * s)).x / s
    return dict(zip(KEYS, th)), np.sqrt(np.mean((Y @ th - y) ** 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--win", type=float, default=0.2)
    args = ap.parse_args()
    p = DPParams.from_yaml(IDENTIFIED_PARAMS)
    print("current:", {k: getattr(p, k) for k in KEYS[1:]})
    for fg in (None, 0.955, 1.0):
        th, r = fit(p, args.files, p.tau_delay, args.win, fg)
        print(f"gain {'free' if fg is None else fg}: resid {r * 1e3:.2f} mJ", {k: f"{v:.3g}" for k, v in th.items()})
