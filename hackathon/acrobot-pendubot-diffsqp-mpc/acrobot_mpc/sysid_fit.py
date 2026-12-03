"""Fit the acrobot base parameters (plant.DPParams) to robot data.

The dynamics are linear in theta = [A, Bp, D, h, g1, g2, b1, b2, cf1, cf2]:

  shoulder (passive): A ddq1 + Bp ddq2 + h (2 c2 ddq1 + c2 ddq2 - 2 s2 dq1 dq2 - s2 dq2^2)
                      + g1 s1 + g2 s12 + b1 dq1 + cf1 atan(100 dq1) = 0
  elbow:              Bp ddq1 + D ddq2 + h (c2 ddq1 + s2 dq1^2)
                      + g2 s12 + b2 dq2 + cf2 atan(100 dq2) = tau2

Velocities are zero-phase low-pass filtered and differentiated for the
accelerations; the torque command gets the same filter. Bounded least squares
(all parameters >= 0) on both rows. Validation: multi-step open-loop
simulations (0.25 s windows) on held-out files, old vs new parameters.

    uv run sysid_fit.py
"""

import argparse
import glob

import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import butter, filtfilt

from plant import BASE_KEYS, IDENTIFIED_PARAMS, DPParams, Plant


def load(path):
    z = np.load(path, allow_pickle=True)
    if "data" in z:
        d = z["data"]
        return d[:, 0], d[:, 1:5], d[:, 5]
    log = z["log"]  # hw_mpc.py runs: t, x(4), tau, ...
    x = log[:, 1:5].copy()
    vfilt = 0.0
    if "args" in z:
        a = str(z["args"])
        if "'vfilt': " in a:
            vfilt = float(a.split("'vfilt': ")[1].split(",")[0].strip("}"))
    if vfilt > 0:
        # Undo the logged first-order velocity filter: v_f[i] = v_f[i-1] + a (v[i] - v_f[i-1])
        al = 0.001 / (vfilt + 0.001)
        vf = x[:, 2:].copy()
        x[1:, 2:] = vf[:-1] + (vf[1:] - vf[:-1]) / al
    return log[:, 0], x, log[:, 5]


TAU_DELAY = [0]  # samples; the torque acting at sample i is tau[i - delay]


def _delayed(tau):
    d = TAU_DELAY[0]
    return tau if d == 0 else np.concatenate([np.full(d, tau[0]), tau[:-d]])


def regressors(t, x, tau, fc):
    dt = np.median(np.diff(t))
    b, a = butter(4, fc / (0.5 / dt))
    v = filtfilt(b, a, x[:, 2:], axis=0)
    acc = np.gradient(v, dt, axis=0)
    tauf = filtfilt(b, a, tau)
    q1, q2 = x[:, 0], x[:, 1]
    dq1, dq2 = v[:, 0], v[:, 1]
    a1, a2 = acc[:, 0], acc[:, 1]
    s1, s2, c2, s12 = np.sin(q1), np.sin(q2), np.cos(q2), np.sin(q1 + q2)
    z = np.zeros_like(q1)
    # columns: A, Bp, D, h, g1, g2, b1, b2, cf1, cf2
    Y1 = np.stack([a1, a2, z, 2 * c2 * a1 + c2 * a2 - 2 * s2 * dq1 * dq2 - s2 * dq2**2,
                   s1, s12, dq1, z, np.arctan(100 * dq1), z], -1)
    Y2 = np.stack([z, a1, a2, c2 * a1 + s2 * dq1**2, z, s12, z, dq2, z, np.arctan(100 * dq2)], -1)
    # Optional quadratic friction columns d1, d2
    Y1 = np.concatenate([Y1, np.stack([dq1 * np.abs(dq1), z], -1)], -1)
    Y2 = np.concatenate([Y2, np.stack([z, dq2 * np.abs(dq2)], -1)], -1)
    speed = np.abs(v).max(-1)
    keep = slice(100, -100)  # filter edge effects
    return Y1[keep], Y2[keep], tauf[keep], speed[keep]


KEYS = BASE_KEYS + ("d1", "d2")


def fit(files, fc, w1, quad=False, speed_w=0.0):
    """Returns a dict of parameters. speed_w > 0 weights samples by
    1 + speed / speed_w (emphasizes the fast swing-up regime)."""
    Ys, ys = [], []
    for f in files:
        t_, x_, tau_ = load(f)
        Y1, Y2, tau, sp = regressors(t_, x_, _delayed(tau_), fc)
        w = (1 + sp / speed_w) if speed_w > 0 else np.ones_like(sp)
        Ys += [w1 * w[:, None] * Y1, w[:, None] * Y2]
        ys += [np.zeros(len(Y1)), w * tau]
    Y, y = np.concatenate(Ys), np.concatenate(ys)
    n = len(KEYS) if quad else len(BASE_KEYS)
    Y = Y[:, :n]
    # Scale columns for conditioning
    s = np.abs(Y).max(0) + 1e-12
    res = lsq_linear(Y / s, y, bounds=(0, np.inf))
    theta = res.x / s
    r = Y @ theta - y
    return dict(zip(KEYS[:n], theta)), np.sqrt(np.mean(r**2))


def rollout_error(p, files, horizon=0.25, stride=0.1):
    """RMS angle error of open-loop simulations with the logged torque."""
    plant = Plant(p, torque_limit=1.0)
    errs = []
    for f in files:
        t, x, tau = load(f)
        tau = _delayed(tau)
        dt = np.median(np.diff(t))
        n = int(horizon / dt)
        for i0 in range(0, len(t) - n, int(stride / dt)):
            xs = x[i0].copy()
            e = []
            for i in range(i0, i0 + n):
                xs = plant.step(xs, tau[i], dt, substeps=1)
                e.append(np.abs(xs[:2] - x[i + 1, :2]))
            errs.append(np.sqrt(np.mean(np.square(e))))
    return np.mean(errs), np.median(errs)


def main(args):
    TAU_DELAY[0] = args.delay
    files = sorted(glob.glob("data/free_*.npz") + glob.glob("data/excite_*.npz")) + args.extra
    val = [f for f in files if any(v in f for v in args.val)]
    train = [f for f in files if f not in val]
    print("train:", train)
    print("validation:", val)

    # Baseline for comparison: the current params_identified.yml
    old = DPParams.from_yaml(IDENTIFIED_PARAMS)
    best = None
    for fc in args.fc:
        theta, rms = fit(train, fc, args.w1, args.quad, args.speed_w)
        p = DPParams(**theta, l1=old.l1, l2=old.l2,
                     tau_delay=args.delay * 1e-3)
        ev = rollout_error(p, val)
        print(f"fc {fc:5.1f} Hz: residual {rms * 1e3:.2f} mNm, validation rollout RMS "
              f"mean/median {ev[0]:.3f}/{ev[1]:.3f} rad")
        if best is None or ev[0] < best[0]:
            best = (ev[0], fc, p)
    ev_old = rollout_error(old, val)
    print(f"old parameters:       validation rollout RMS mean/median {ev_old[0]:.3f}/{ev_old[1]:.3f} rad")

    _, fc, p = best
    print(f"\nBest cutoff {fc} Hz. Parameters (old -> new):")
    for k in KEYS:
        o, n_ = getattr(old, k), getattr(p, k)
        print(f"  {k:4s} {o:.4e} -> {n_:.4e}" + (f"  (x{n_ / o:.2f})" if o else ""))
    # Full-data refit with the chosen cutoff for the final parameters
    theta, _ = fit(files, fc, args.w1, args.quad, args.speed_w)
    p_all = DPParams(**theta, l1=old.l1, l2=old.l2,
                     tau_delay=args.delay * 1e-3)
    ev_all = rollout_error(p_all, val)
    print(f"Refit on all data: validation rollout RMS mean/median {ev_all[0]:.3f}/{ev_all[1]:.3f} rad")
    if args.save:
        p_all.to_yaml("params_identified.yml",
                      comment=f"Base parameters fitted by sysid_fit.py (cutoff {fc} Hz, w1 {args.w1}, "
                f"actuation delay {args.delay} ms) on:\n"
                              + "\n".join(files))
        print("Saved params_identified.yml")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc", type=float, nargs="+", default=[10.0, 20.0, 30.0, 50.0])
    ap.add_argument("--w1", type=float, default=0.3, help="Weight of the shoulder rows")
    ap.add_argument("--delay", type=int, default=3, help="Actuation delay [ms]")
    ap.add_argument("--val", nargs="+", default=["free_5", "excite_4"])
    ap.add_argument("--extra", nargs="*", default=[], help="Swing-up logs from hw_mpc.py to add to the fit")
    ap.add_argument("--quad", action="store_true", help="Fit quadratic friction d1, d2")
    ap.add_argument("--speed_w", type=float, default=0.0, help="Speed weighting scale [rad/s]")
    ap.add_argument("--save", action="store_true")
    main(ap.parse_args())
