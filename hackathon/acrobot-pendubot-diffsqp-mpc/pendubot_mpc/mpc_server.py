"""MPC planning server (separate process from the control loop).

Listens on 127.0.0.1:<port> for one connection. Each request is a measured
state (t, k, x); each reply is a FeedbackPlan (1 ms nominal + TVLQR gains).
Messages are length-prefixed raw float64 buffers (see feedback.py), so the
client does not depend on the server's Python objects.

Started by hw_mpc.py; prints READY once warmed up.
"""

import argparse
import os
import socket
import struct
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

from feedback import unpack_state  # noqa: E402
from mpc import PendubotMPC, MPCPlanner  # noqa: E402
from dataclasses import replace  # noqa: E402
from plant import DPParams  # noqa: E402


def recv_exact(conn, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("client closed")
        buf += chunk
    return bytes(buf)


def recv_msg(conn):
    (n,) = struct.unpack("<I", recv_exact(conn, 4))
    return recv_exact(conn, n)


def send_msg(conn, b):
    conn.sendall(struct.pack("<I", len(b)) + b)


def build_planner(args):
    p = DPParams.from_yaml()
    if args.elbow_fc > 0:
        # The elbow motor cancels this fraction of the elbow friction on the
        # robot, so the model keeps only the remainder
        p = replace(p, b2=p.b2 * (1 - args.elbow_fc), cf2=p.cf2 * (1 - args.elbow_fc))
    mpc = PendubotMPC(ref_path=args.ref, params=p, horizon=args.horizon, sqp_iters=args.sqp_iters,
                     admm_iters=30, line_search=args.sqp_iters > 1,
                     Q=args.Q, R=args.R, Qf=[10 * q for q in args.Q], R_prox=args.R_prox,
                     vel_max=(args.mpc_vmax, args.mpc_vmax), coulomb_eps=args.ceps,
                     term_scale=args.term_mpc)
    return MPCPlanner(mpc, fb_dt=0.001, n_periods=args.n_periods,
                      Q_fb=args.Q_fb, R_fb=args.R_fb, coulomb_eps=args.ceps,
                      term_scale=args.term_fb, R_bal=args.R_fb_bal)


def main(args):
    planner = build_planner(args)
    # Warm up (first solves allocate / cache solver handles), then reset
    for i in range(5):
        planner.plan(np.zeros(4), i, 0.01 * i)
    planner.mpc.guess = None

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print("READY", flush=True)
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    n = 0
    try:
        while True:
            t, k, x = unpack_state(recv_msg(conn))
            plan = planner.plan(x, k, t)
            send_msg(conn, plan.to_bytes())
            n += 1
    except (ConnectionError, KeyboardInterrupt):  # Ctrl-C reaches this process too
        pass
    finally:
        print(f"Server: {n} plans served", file=sys.stderr, flush=True)
        conn.close()
        srv.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=50777)
    ap.add_argument("--ref", default="swingup_5s.npz")
    ap.add_argument("--horizon", type=int, default=40)
    ap.add_argument("--n_periods", type=int, default=8)
    ap.add_argument("--Q_fb", type=float, nargs=4, default=[1.0, 1.0, 0.01, 0.01])
    ap.add_argument("--R_fb", type=float, default=10.0)
    ap.add_argument("--Q", type=float, nargs=4, default=[10.0, 10.0, 0.1, 0.1])
    ap.add_argument("--R", type=float, default=1.0)
    ap.add_argument("--R_prox", type=float, default=10.0)
    ap.add_argument("--sqp_iters", type=int, default=1)
    ap.add_argument("--mpc_vmax", type=float, default=22.0)
    # Coulomb smoothing velocity of the MPC/feedback model: near v = 0 the
    # tanh(v / ceps) friction acts as viscous damping; with ceps = 1 it makes
    # the modelled upright nearly uncontrollable (wrong-sign LQR gains)
    ap.add_argument("--ceps", type=float, default=3.0)
    ap.add_argument("--term_mpc", type=float, default=1.0, help="Upright LQR terminal cost scale")
    ap.add_argument("--R_fb_bal", type=str, default="None", help="Feedback torque weight while balancing")
    ap.add_argument("--term_fb", type=float, default=0.0, help="Upright cost-to-go scale in the feedback Riccati")
    ap.add_argument("--elbow_fc", type=float, default=0.0, help="Fraction of elbow friction compensated on the robot")
    args = ap.parse_args()
    args.R_fb_bal = None if args.R_fb_bal == "None" else float(args.R_fb_bal)
    main(args)
