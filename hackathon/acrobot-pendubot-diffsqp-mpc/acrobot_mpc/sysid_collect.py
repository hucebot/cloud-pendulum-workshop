"""System-identification experiments on the local CloudPendulum (acrobot mode).

    uv run sysid_collect.py free --q0 1.2 0.0 --out data/free_1.npz
    uv run sysid_collect.py excite --amp 0.08 --T 15 --out data/excite_1.npz
    uv run sysid_collect.py rest --T 5 --out data/rest_1.npz

free:   position-control to q0 (client.go_to_state), then release with zero
        torque and record the free swing.
excite: from rest, apply a multisine elbow torque (with a slow amplitude ramp)
        minus kd * dq2, which keeps the light elbow from spinning up.
        If any |velocity| exceeds --v_stop, the torque goes to zero for the
        rest of the run (the motion is still logged).
rest:   zero torque, hanging still (sensor noise).
Logs raw t, q1, q2, dq1, dq2, tau_cmd, tau_meas1, tau_meas2 at 1 kHz.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from cloud_pendulum_local import Client


def multisine(t, amp, seed=0):
    rng = np.random.default_rng(seed)
    freqs = np.array([0.4, 0.7, 1.1, 1.6, 2.3, 3.1, 4.3, 5.9, 7.7])
    phases = rng.uniform(0, 2 * np.pi, len(freqs))
    s = np.sin(2 * np.pi * freqs[None, :] * np.atleast_1d(t)[:, None] + phases).sum(-1)
    return amp * s / np.sqrt(len(freqs)) / 1.5


def main(args):
    client = Client()
    init = list(args.q0) if args.mode == "free" else None
    client.start_experiment(experiment_type="Acrobot", initial_position=init)
    rows = []
    stopped = None
    try:
        client.set_torque(0.0)
        if args.mode != "free":
            time.sleep(1.0)
        t0 = time.perf_counter()
        deadline = t0
        while True:
            deadline += 0.001
            t = time.perf_counter() - t0
            if t > args.T:
                break
            q = client.get_position()
            v = client.get_velocity()
            tau = 0.0
            if args.mode == "excite" and stopped is None:
                ramp = min(1.0, t / 2.0)
                tau = ramp * multisine(t, args.amp, args.seed)[0] - args.kd * v[1]
                tau = float(np.clip(tau, -0.12, 0.12))
            if stopped is None and max(abs(v[0]), abs(v[1])) > args.v_stop:
                stopped = t
                tau = 0.0
            client.set_torque(tau)
            try:
                meas = client.get_torque()  # motor-reported torques, both joints
            except RuntimeError:
                meas = [np.nan, np.nan]
            rows.append([t, q[0], q[1], v[0], v[1], tau, meas[0], meas[1]])
            rem = deadline - time.perf_counter()
            if rem > 0.0003:
                time.sleep(rem - 0.0003)
            while time.perf_counter() < deadline:
                pass
    finally:
        try:
            client.set_torque(0.0)
        finally:
            client.stop_experiment()
    d = np.array(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, data=d, mode=args.mode, q0=np.array(args.q0), amp=args.amp,
             stopped=-1.0 if stopped is None else stopped)
    print(f"{args.mode}: {len(d)} samples, max |v| = {np.abs(d[:, 3:5]).max(0).round(2)}, "
          f"velocity guard at {stopped}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["free", "excite", "rest"])
    ap.add_argument("--q0", type=float, nargs=2, default=[1.2, 0.0])
    ap.add_argument("--amp", type=float, default=0.08)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--v_stop", type=float, default=25.0)
    ap.add_argument("--kd", type=float, default=0.004, help="Elbow damping in excite [Nm s/rad]")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    main(ap.parse_args())
