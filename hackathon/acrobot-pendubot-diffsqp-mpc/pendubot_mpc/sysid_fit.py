"""Refit the double-pendulum parameters to Pendubot-mode data (shoulder torque).

The acrobot fit (../acrobot_mpc/params_identified.yml) is the starting point.
In Pendubot mode the elbow motor is unpowered and the shoulder carries the
torque, so the elbow friction and the shoulder torque gain can differ.

Rows (linear in theta = [A, Bp, D, h, g1, g2, b1, b2, cf1, cf2]):
  shoulder: Y1 theta = tau1(t - delay) / tau_gain ... we fit theta' = theta / tau_gain
  elbow:    Y2 theta = 0

Modes:
  full      all ten parameters free (bounded >= 0)
  friction  inertia/gravity fixed to the acrobot fit; fit b1, b2, cf1, cf2 and
            the torque gain

Validation: 0.25 s open-loop rollouts with the logged torque.

    uv run sysid_fit.py --save friction
"""

import argparse
import glob
from dataclasses import replace

import numpy as np
from scipy.optimize import lsq_linear
from scipy.signal import butter, filtfilt

from plant import BASE_KEYS, DPParams, Plant, IDENTIFIED_PARAMS


def load(path):
    z = np.load(path, allow_pickle=True)
    if "data" in z:
        d = z["data"]
        return d[:, 0], d[:, 1:5], d[:, 5]
    log = z["log"]  # hw_mpc.py runs: t, x(4), tau, ...
    x = log[:, 1:5].copy()
    a = str(z["args"]) if "args" in z else ""
    vfilt = float(a.split("'vfilt': ")[1].split(",")[0].strip("}")) if "'vfilt': " in a else 0.0
    if vfilt > 0:  # undo the logged first-order velocity filter
        al = 0.001 / (vfilt + 0.001)
        vf = x[:, 2:].copy()
        x[1:, 2:] = vf[:-1] + (vf[1:] - vf[:-1]) / al
    keep = log[:, 12] == 0  # SWING mode only
    return log[keep, 0], x[keep], log[keep, 5]


def delayed(tau, d):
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
    k = slice(100, -100)
    return Y1[k], Y2[k], tauf[k]


def stack(files, fc, d, w2):
    Ys, ys = [], []
    for f in files:
        t, x, tau = load(f)
        Y1, Y2, tf = regressors(t, x, delayed(tau, d), fc)
        Ys += [Y1, w2 * Y2]
        ys += [tf, np.zeros(len(Y2))]
    return np.concatenate(Ys), np.concatenate(ys)


def fit(files, mode, base: DPParams, fc, d, w2):
    Y, y = stack(files, fc, d, w2)
    if mode == "full":
        s = np.abs(Y).max(0) + 1e-12
        th = lsq_linear(Y / s, y, bounds=(0, np.inf)).x / s
        # theta' = theta / gain: keep the acrobot g1 scale to read off the gain
        gain = base.g1 / th[4]
        return replace(base, **{k: v * gain for k, v in zip(BASE_KEYS, th)}, tau_gain=gain)
    # friction mode: unknowns [b1, b2, cf1, cf2] (Nm) and 1/gain (multiplies tau)
    th0 = base.as_vector()
    fixed = [0, 1, 2, 3, 4, 5]
    free = [6, 7, 8, 9]
    r = -Y[:, fixed] @ th0[fixed]
    X = np.concatenate([Y[:, free], -y[:, None]], -1)  # Y_free th_free - tau/gain = r
    s = np.abs(X).max(0) + 1e-12
    sol = lsq_linear(X / s, r, bounds=(0, np.inf)).x / s
    b1, b2, cf1, cf2, inv_gain = sol
    return replace(base, b1=b1, b2=b2, cf1=cf1, cf2=cf2, tau_gain=1.0 / inv_gain)


def rollout_error(p, files, d, horizon=0.25, stride=0.1):
    plant = Plant(p, torque_limit=1.0)
    errs = []
    for f in files:
        t, x, tau = load(f)
        tau = delayed(tau, d)
        n = int(horizon / 0.001)
        for i0 in range(0, len(t) - n, int(stride / 0.001)):
            xs = x[i0].copy()
            e = []
            for i in range(i0, i0 + n):
                xs = plant.step(xs, tau[i], 0.001, substeps=4)
                e.append(np.abs(xs[:2] - x[i + 1, :2]))
            errs.append(np.sqrt(np.mean(np.square(e))))
    return float(np.mean(errs))


def main(args):
    files = sorted(glob.glob("data/excite_*.npz") + glob.glob("data/free_*.npz")) + args.extra
    base = DPParams.from_yaml(IDENTIFIED_PARAMS)
    d = args.delay
    val = [f for f in files if any(v in f for v in args.val)]
    train = [f for f in files if f not in val]
    print("train:", train, "\nval:", val)
    print(f"acrobot parameters: val rollout RMS {rollout_error(base, val, d):.3f} rad, "
          f"train {rollout_error(base, train, d):.3f} rad")
    results = {}
    for mode in ["friction", "full"]:
        for fc in args.fc:
            p = fit(train, mode, base, fc, d, args.w2)
            ev = rollout_error(p, val, d)
            results[(mode, fc)] = (ev, p)
            print(f"{mode:8s} fc {fc:4.0f}: val {ev:.3f} rad | gain {p.tau_gain:.3f} b1 {p.b1:.2e} "
                  f"b2 {p.b2:.2e} cf1 {p.cf1:.2e} cf2 {p.cf2:.2e} | A {p.A:.2e} Bp {p.Bp:.2e} "
                  f"D {p.D:.2e} h {p.h:.2e} g2 {p.g2:.3e}")
    if args.save:
        cands = {k: v for k, v in results.items() if k[0] == args.save}
        (mode, fc), (ev, _) = min(cands.items(), key=lambda kv: kv[1][0])
        p = fit(files, mode, base, fc, d, args.w2)  # refit on all data
        p = replace(p, tau_delay=d * 1e-3)
        p.to_yaml("params_pendubot.yml", comment=(
            f"Pendubot-mode fit (sysid_fit.py {mode}, fc {fc} Hz, delay {d} ms, w2 {args.w2}),\n"
            f"starting from ../acrobot_mpc/params_identified.yml. Data:\n" + "\n".join(files)))
        print(f"Saved params_pendubot.yml ({mode}, fc {fc}); val rollout of the train fit {ev:.3f} rad")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fc", type=float, nargs="+", default=[10.0, 20.0])
    ap.add_argument("--delay", type=int, default=4, help="Actuation delay [ms]")
    ap.add_argument("--w2", type=float, default=1.0, help="Weight of the elbow rows")
    ap.add_argument("--val", nargs="+", default=["excite_2", "free_2"])
    ap.add_argument("--extra", nargs="*", default=[], help="Swing-up logs from hw_mpc.py to add to the fit")
    ap.add_argument("--save", choices=["friction", "full"], default=None)
    main(ap.parse_args())
