"""Closed-loop simulation of the pendubot tracking MPC.

The plant is the identified model with the exact atan friction, integrated
with RK4 at 1 ms. Every control period the MPC gets a (noisy) measurement; its
torque is applied after a compute delay (the previous torque is held until
then) and kept constant until the next update.

    uv run sim_mpc.py --delay 0.004 --mismatch 1.1 --noise 0.02
"""

import argparse

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model import DPParams, Plant, tip_height  # noqa: E402
from mpc import PendubotMPC, MPCPlanner  # noqa: E402


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def simulate(args):
    p = DPParams.from_yaml(args.params)
    true_p = p.perturbed(inertia=args.mismatch, fric=args.fric)
    plant = Plant(true_p, torque_limit=0.15)
    mpc = PendubotMPC(params=p, ref_path=args.ref, horizon=args.horizon, sqp_iters=args.sqp_iters,
                     admm_iters=args.admm_iters, line_search=not args.no_ls,
                     Q=args.Q, R=args.R, Qf=args.Qf, dt=args.dt,
                     admm_tol=args.admm_tol, R_prox=args.R_prox,
                     vel_max=(args.mpc_vmax, args.mpc_vmax), coulomb_eps=args.ceps,
                     term_scale=args.term_mpc)
    dt = mpc.dt
    sim_dt = 0.001
    rng = np.random.default_rng(args.seed)

    n_steps = int(args.T / dt)
    x = np.zeros(4)
    k_offset = 0
    if args.upright:
        # Stabilization test: start next to the goal, track the hold segment
        x = mpc.x_goal.numpy().copy()
        x[:2] += args.upright
        k_offset = mpc.n_ref
        mpc.reset(x, k_offset)
    u_prev = 0.0
    log = dict(t=[], x=[], u=[], solve=[])
    n_sub = int(round(dt / sim_dt))
    noise_std = np.array([1e-3, 1e-3, *args.noise])

    if args.fb:
        # MPC every dt, 1 kHz TVLQR feedback along the latest plan. A plan
        # computed from the measurement at t_k becomes active at t_k + delay
        # (the measured planning time unless --delay is given).
        planner = MPCPlanner(mpc, fb_dt=sim_dt, Q_fb=args.Q_fb, R_fb=args.R_fb, coulomb_eps=args.ceps,
                               term_scale=args.term_fb)
        # The MPC runs in its own process on hardware, so a new solve starts
        # every dt (or when the previous one finishes, if it takes longer)
        from feedback import VelocityFilter
        vf = VelocityFilter(args.vfilt, sim_dt)
        act_delay = p.tau_delay if args.act_delay is None else args.act_delay
        n_act = int(round(act_delay / sim_dt))
        tau_queue = [0.0] * n_act  # torques commanded but not yet acting
        y_f = vf(x)
        active, pending = None, []
        busy_until = -1.0
        for k in range(n_steps):
            t_k = k * dt
            if t_k >= busy_until - 1e-9:
                new = planner.plan(y_f, k + k_offset, t_k)
                delay = args.delay if args.delay > 0 else planner.last_plan_time
                busy_until = t_k + delay
                if active is None:
                    active = new
                else:
                    pending.append((t_k + delay, new))
            for i in range(n_sub):
                t = t_k + i * sim_dt
                while pending and t >= pending[0][0]:
                    active = pending.pop(0)[1]
                y_f = vf(x + rng.normal(0, 1, 4) * noise_std)
                u, _ = active.control(t, y_f, 0.15, delay=p.tau_delay if args.comp_delay else 0.0)
                tau_queue.append(u)
                x = plant.step(x, tau_queue.pop(0), sim_dt, substeps=4)
                log["t"].append(t + sim_dt)
                log["x"].append(x.copy())
                log["u"].append(u)
                log["solve"].append(planner.last_plan_time)
            if not np.isfinite(x).all() or np.abs(x[2:]).max() > 30:
                print(f"Velocity limit exceeded / diverged at t = {t_k:.2f}s")
                break
        n_steps = 0  # skip the plain-MPC loop below

    for k in range(n_steps):
        y = x + rng.normal(0, 1, 4) * noise_std
        u = mpc.step(y, k + k_offset)
        # Hold the old torque during the compute delay, then the new one
        n_delay = int(round(args.delay / sim_dt))
        for i in range(n_sub):
            x = plant.step(x, u_prev if i < n_delay else u, sim_dt, substeps=4)
        u_prev = u
        log["t"].append(k * dt)
        log["x"].append(x.copy())
        log["u"].append(u)
        log["solve"].append(mpc.last_solve_time)
        if not np.isfinite(x).all() or np.abs(x[2:]).max() > 30:
            print(f"Velocity limit exceeded / diverged at t = {k * dt:.2f}s")
            break
    log = {k: np.array(v) for k, v in log.items()}

    goal = mpc.x_goal.numpy()
    final_err = np.abs(wrap(log["x"][-1, :2] - goal[:2])).max()
    hold = log["t"] > log["t"][-1] - 1.0  # final second
    hold_err = np.abs(wrap(log["x"][hold, :2] - goal[:2])).max() if hold.any() else np.nan
    solve_ms = 1e3 * log["solve"][5:]
    print(f"Final angle error {final_err:.3f} rad, max error over the final second {hold_err:.3f} rad")
    print(f"Max |v| = {np.abs(log['x'][:, 2:]).max(0).round(1)} rad/s, "
          f"max |u| = {np.abs(log['u']).max():.3f} Nm")
    print(f"Solve time p50/p95/max: {np.percentile(solve_ms, 50):.1f} / "
          f"{np.percentile(solve_ms, 95):.1f} / {solve_ms.max():.1f} ms")
    du = np.abs(np.diff(log["u"]))
    print(f"Chatter: mean |du| per sample {du.mean() * 1e3:.2f} mNm, "
          f"fraction of samples saturated {np.mean(np.abs(log['u']) >= 0.1499):.2f}")
    tip = tip_height(true_p, log["x"])
    late = log["t"] > log["t"][-1] - 2.0
    print(f"Balance: time with tip > 0.09 m {np.mean(tip > 0.09) * (log['t'][-1] - log['t'][0]):.2f} s, "
          f"last 2 s: elbow |v| rms {np.sqrt(np.mean(log['x'][late, 3] ** 2)):.2f} rad/s, "
          f"|u| rms {np.sqrt(np.mean(np.square(log['u'][late]))) * 1e3:.1f} mNm")
    success = hold_err < 0.5 and np.abs(log["x"][-1, 2:]).max() < 1.0
    print("SUCCESS" if success else "FAILED")

    if args.plot:
        ref = np.load(args.ref)
        fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
        labels = ["q1 [rad]", "q2 [rad]", "dq1 [rad/s]", "dq2 [rad/s]"]
        for i in range(4):
            a = ax.flat[i]
            a.plot(ref["t"], ref["x"][:, i], "k--", lw=1, label="reference")
            a.plot(log["t"], log["x"][:, i], lw=1.2, label="closed loop")
            a.set_ylabel(labels[i]); a.grid(alpha=.3)
        ax[0, 0].legend(fontsize=8)
        ax[2, 0].plot(ref["t"][:-1], ref["u"], "k--", lw=1)
        ax[2, 0].plot(log["t"], log["u"], lw=1.2)
        ax[2, 0].set_ylabel("tau1 [Nm]"); ax[2, 0].grid(alpha=.3)
        ax[2, 1].plot(log["t"], tip_height(true_p, log["x"]), lw=1.2)
        ax[2, 1].axhline(p.l1 + p.l2, color="k", ls="--", lw=.8)
        ax[2, 1].set_ylabel("tip height [m]"); ax[2, 1].grid(alpha=.3)
        for a in ax[-1]:
            a.set_xlabel("t [s]")
        fig.suptitle(f"Simulated MPC: delay {args.delay*1e3:.0f} ms, mismatch x{args.mismatch}, "
                     f"friction x{args.fric}, noise {args.noise}, vfilt {args.vfilt}")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=110)
        print(f"Saved {args.plot}")
    return success, log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="swingup.npz")
    ap.add_argument("--T", type=float, default=6.0)
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--sqp_iters", type=int, default=2)
    ap.add_argument("--admm_iters", type=int, default=30)
    ap.add_argument("--delay", type=float, default=0.0, help="Compute delay [s]")
    ap.add_argument("--mismatch", type=float, default=1.0, help="Mass/inertia scale")
    ap.add_argument("--fric", type=float, default=1.0, help="Friction scale")
    ap.add_argument("--noise", type=float, nargs=2, default=[0.0, 0.0],
                    help="Velocity noise std per joint (robot: ~0.3 1.0)")
    ap.add_argument("--R_prox", type=float, default=0.0, help="Plan-to-plan torque penalty")
    ap.add_argument("--act_delay", type=float, default=None,
                    help="Actuation delay of the simulated robot [s] (default: params tau_delay; the controller always compensates tau_delay)")
    ap.add_argument("--comp_delay", type=int, default=1, help="Compensate it in the feedback")
    ap.add_argument("--params", default=None, help="Parameter yaml (default: identified)")
    ap.add_argument("--mpc_vmax", type=float, default=30.0, help="MPC velocity bounds [rad/s]")
    ap.add_argument("--vfilt", type=float, default=0.0, help="Velocity low-pass time constant [s]")
    ap.add_argument("--ceps", type=float, default=1.0, help="Coulomb smoothing velocity in the MPC/LQR model")
    ap.add_argument("--term_mpc", type=float, default=1.0, help="Scale of the upright LQR terminal cost in the MPC")
    ap.add_argument("--term_fb", type=float, default=1.0, help="Scale of the upright cost-to-go in the feedback Riccati")
    ap.add_argument("--no_ls", action="store_true", help="Full SQP steps (RTI)")
    ap.add_argument("--Q", type=float, nargs=4, default=[10.0, 10.0, 0.1, 0.1])
    ap.add_argument("--R", type=float, default=0.1)
    ap.add_argument("--Qf", type=float, nargs=4, default=[100.0, 100.0, 1.0, 1.0])
    ap.add_argument("--dt", type=float, default=None, help="MPC step (default: reference dt)")
    ap.add_argument("--upright", type=float, nargs=2, default=None,
                    help="Stabilization test: initial angle offsets from upright")
    ap.add_argument("--admm_tol", type=float, default=1e-4)
    ap.add_argument("--fb", action="store_true", help="1 kHz TVLQR feedback layer")
    ap.add_argument("--Q_fb", type=float, nargs=4, default=[10.0, 10.0, 0.1, 0.1])
    ap.add_argument("--R_fb", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", default=None)
    simulate(ap.parse_args())
