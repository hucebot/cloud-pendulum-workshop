"""Offline pendubot swing-up trajectory with diffsqp.

Used by hw_mpc.py (which passes the measured start pose as --q0) and can also
be run on its own.

Solves a batch of swing-up problems (goal q1 = +pi and -pi, perturbed initial
guesses), keeps the best feasible one, re-simulates it on the RK4 plant and
saves it to `swingup.npz` (t, x, u, dt).

    uv run trajopt.py --tf 4.0 --tau_max 0.1
"""

import argparse
import math
import time

import numpy as np
import torch

torch.set_default_dtype(torch.float64)

from diffsqp.solvers import sqp_solve  # noqa: E402

from model import DPParams, PendubotDP, Plant, tip_height  # noqa: E402
from ocp import make_problem, empty_guess, sqp_params, lqr_cost  # noqa: E402


def solve(args):
    p = DPParams.from_yaml(args.params) if args.params else DPParams.from_yaml()
    dyn = PendubotDP(p, u_scale=args.tau_max)
    n = int(round(args.tf / args.dt)) + 1
    q0 = torch.tensor(args.q0)
    B = args.batch_size
    torch.manual_seed(args.seed)

    problem = make_problem(dyn, n, args.dt, 1.0, vel_max=args.vel_max,
                           batch_size=B)  # joints spin freely: no angle bounds
    # Half the batch goes for +pi, half for -pi
    sign = torch.tensor([1.0 if b % 2 == 0 else -1.0 for b in range(B)])
    x_goal = torch.zeros(B, 4)
    x_goal[:, 0] = sign * math.pi
    run = lqr_cost(args.q_w, [args.r_w] * 1, x_des=torch.zeros(B, 4), batch_size=B)
    # Running cost pulls loosely towards the goal so energy gets pumped in
    run.x_des = x_goal.clone()
    term = lqr_cost([args.qf_w] * 4, x_des=x_goal.clone(), batch_size=B)
    for _ in range(n - 1):
        problem.costs.append([run])
    problem.costs.append([term])

    guess = empty_guess(B, n)
    s = torch.linspace(0, 1, n)[None, :, None]
    q_goal = x_goal[:, None, :2]
    # Interpolated guess with a few swings superposed (different amplitude per element)
    t = torch.linspace(0, args.tf, n)[None, :, None]
    amp = 0.5 + torch.rand(B, 1, 1)
    w = 2 * math.pi * 1.6
    osc = torch.cat([amp * torch.sin(w * t) * (1 - s), -2 * amp * torch.sin(w * t) * (1 - s)], -1)
    q = (1 - s) * q0 + s * q_goal + osc
    v = torch.gradient(q, spacing=args.dt, dim=1)[0]
    guess.x = torch.cat([q, v], -1)
    guess.x[:, 0] = torch.cat([q0, torch.zeros(2)])  # start at rest at q0

    params = sqp_params(sqp_max_iter=args.iters, verbose=args.verbose,
                        admm_max_iter=args.admm_iters, admm_update_rho=True)
    t0 = time.time()
    sol, log = sqp_solve(problem, params, guess)
    print(f"Solved {B} problems in {time.time() - t0:.1f} s")
    gaps, _ = problem.equality_residuals(sol.x, sol.u)
    gap = gaps.abs().amax(dim=(1, 2))
    err = (sol.x[:, -1] - x_goal).norm(dim=-1)
    for b in range(B):
        print(f"  [{b}] goal {sign[b]:+.0f}pi  final err {err[b]:.2e}  gap {gap[b]:.2e}  "
              f"max|u| {args.tau_max * sol.u[b].abs().max():.3f} Nm")
    score = err + 100 * gap
    best = int(torch.argmin(score))
    print(f"Best: {best}")
    x = sol.x[best].numpy()
    u = args.tau_max * sol.u[best, :, 0].numpy()  # [Nm]

    # Open-loop replay on the RK4 plant (shows how much feedback is needed)
    plant = Plant(p)
    xs = [np.array([*args.q0, 0.0, 0.0])]
    for k in range(n - 1):
        xs.append(plant.step(xs[-1], u[k], args.dt))
    xs = np.array(xs)
    print(f"Open-loop replay on the RK4 plant: final state {xs[-1].round(3)}, "
          f"tip height {tip_height(p, xs[-1]):.3f} / {p.l1 + p.l2:.3f} m")

    np.savez(args.out, t=np.arange(n) * args.dt, x=x, u=u, dt=args.dt,
             tau_max=args.tau_max, x_openloop=xs,
             final_err=float(err[best]), gap=float(gap[best]))
    print(f"Saved {args.out}")
    return x, u, xs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--q0", type=float, nargs=2, default=[0.0, 0.0], help="Start pose [rad]")
    ap.add_argument("--tf", type=float, default=5.0)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--tau_max", type=float, default=0.1, help="Planning torque limit [Nm]")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--q_w", type=float, nargs=4, default=[0.0, 0.0, 1e-3, 1e-3])
    ap.add_argument("--r_w", type=float, default=1e-2)
    ap.add_argument("--qf_w", type=float, default=1e4)
    ap.add_argument("--vel_max", type=float, nargs=2, default=[30.0, 30.0])
    ap.add_argument("--admm_iters", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--params", type=str, default=None)
    ap.add_argument("--out", type=str, default="swingup.npz")
    ap.add_argument("--verbose", action="store_true")
    solve(ap.parse_args())
