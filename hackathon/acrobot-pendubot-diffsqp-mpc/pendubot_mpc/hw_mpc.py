"""Pendubot swing-up on the local CloudPendulum: diffsqp MPC + 1 kHz feedback.

Same stack as ../acrobot_mpc/hw_mpc.py, with the shoulder actuated.

Run with uv (environment defined in ../pyproject.toml); the MPC runs in a
separate process and talks to this loop over a local socket:

    uv run hw_mpc.py --sim                 # real-time sim robot
    uv run hw_mpc.py                       # real robot: plan a swing-up, then track it
    uv run hw_mpc.py --save my_ref.npz     # ... and keep the planned reference
    uv run hw_mpc.py --load my_ref.npz     # track a saved reference (no planning)

Without --load, the joint positions are read after the experiment has started,
a swing-up from that pose is optimised with trajopt.py (about a minute, zero
torque meanwhile), and the MPC tracks it. A solution that did not converge is
neither saved nor run.

Every 10 ms the loop sends the measured state to the MPC server (when no
request is pending) and, every 1 ms, applies
    tau = u_nom(t) - K(t) (x - x_nom(t))
from the latest plan. Safety: torque clipped to 0.15 Nm, zero torque and stop
if any |velocity| > --v_stop (below the client's 30 rad/s abort), if the plan
gets older than --max_plan_age, or at the end of the experiment.

The pendulum must hang at rest when the experiment starts (the encoders are
zeroed there, so the positions read for planning are relative to that pose) and
stay at rest while the swing-up is being planned.
"""

import argparse
import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from feedback import FeedbackPlan, VelocityFilter, pack_state
from plant import DPParams, Plant

HERE = Path(__file__).resolve().parent
DIFFSQP_PY = Path(sys.executable)
TAU_CLIP = 0.15
POS_LIMIT = 50.27  # robot.json pos_limit [rad]
ACT_DELAY = DPParams.from_yaml().tau_delay  # identified actuation delay [s]
REF_FOR_PLOT = [None]
REF_MAX_ERR = 0.05  # accepted distance of a planned trajectory from the goal
REF_MAX_GAP = 0.05  # accepted dynamics defect of a planned trajectory
MPC_DT = 0.01
LOOP_DT = 0.001
ELBOW_GAIN = 0.955  # delivered / commanded torque of the elbow motor (params_identified.yml)
ELBOW_FC_CLIP = 0.02  # [Nm] cap on the elbow friction compensation


class SimClient:
    """Stand-in for cloud_pendulum_local.Client: the identified plant
    integrated in wall-clock time (tests the whole real-time stack)."""

    def __init__(self, noise=(0.06, 0.27), mismatch=1.0, elbow_fc=0.0):
        p = DPParams.from_yaml().perturbed(inertia=mismatch)
        # Elbow friction compensation, emulated by removing that share of the
        # elbow friction (the plant has no elbow torque input)
        p = replace(p, b2=p.b2 * (1 - elbow_fc), cf2=p.cf2 * (1 - elbow_fc))
        self.plant = Plant(p, TAU_CLIP)
        self.delay = p.tau_delay
        self.queue = []
        self.noise = noise
        self.rng = np.random.default_rng(0)

    def start_experiment(self, **_):
        self.x = np.zeros(4)
        self.tau = 0.0
        self.t_last = time.perf_counter()

    def _advance(self):
        now = time.perf_counter()
        while now - self.t_last >= 0.0005:
            h = min(now - self.t_last, 0.001)
            self.x = self.plant.step(self.x, self.tau, h, substeps=4)  # passive elbow friction is stiff
            self.t_last += h

    def get_position(self):
        self._advance()
        return list(self.x[:2])

    def get_velocity(self):
        self._advance()
        return list(self.x[2:] + self.rng.normal(0, 1, 2) * np.asarray(self.noise))

    def set_torque(self, tau):
        self._advance()
        if isinstance(tau, (list, tuple)):
            tau = tau[0]
        # Actuation delay: the command acts tau_delay later
        self.queue.append((time.perf_counter() + self.delay, float(np.clip(tau, -TAU_CLIP, TAU_CLIP))))
        while self.queue and self.queue[0][0] <= time.perf_counter():
            self.tau = self.queue.pop(0)[1]

    def stop_experiment(self):
        pass

    def get_torque(self):
        return [self.tau, 0.0]


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("MPC server closed the connection")
        buf += chunk
    return bytes(buf)


def start_server(args):
    cmd = [str(DIFFSQP_PY), "-W", "ignore", str(HERE / "mpc_server.py"),
           "--port", str(args.port), "--ref", args.ref,
           "--Q_fb", *map(str, args.Q_fb), "--R_fb", str(args.R_fb),
           "--Q", *map(str, args.Q), "--R", str(args.R), "--R_prox", str(args.R_prox),
           "--sqp_iters", str(args.sqp_iters), "--mpc_vmax", str(args.mpc_vmax), "--ceps", str(args.ceps),
           "--term_mpc", str(args.term_mpc), "--term_fb", str(args.term_fb),
           "--R_fb_bal", str(args.R_fb_bal), "--elbow_fc", str(args.elbow_fc)]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, env=env, text=True)
    print("Starting MPC server (warm-up)...", flush=True)
    for line in proc.stdout:
        if line.strip() == "READY":
            break
    else:
        raise RuntimeError("MPC server exited before becoming ready")
    sock = socket.create_connection(("127.0.0.1", args.port))
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return proc, sock


def request(sock, t, k, x):
    b = pack_state(t, k, x)
    sock.sendall(struct.pack("<I", len(b)) + b)


def receive(sock):
    (n,) = struct.unpack("<I", recv_exact(sock, 4))
    return FeedbackPlan.from_bytes(recv_exact(sock, n))


def read_state(client):
    q = client.get_position()
    v = client.get_velocity()
    return np.array([q[0], q[1], v[0], v[1]], dtype=float)


def read_rest_state(client):
    """Averaged state (to remove velocity noise); fails if not hanging at rest."""
    xs = []
    for _ in range(50):
        xs.append(read_state(client))
        time.sleep(0.001)
    x = np.mean(xs, axis=0)
    if np.abs(x[:2]).max() > 0.15 or np.abs(x[2:]).max() > 0.5:
        raise RuntimeError(f"not at rest: x = {x.round(3)}")
    return x


def plan_reference(args, q0, out, idle):
    """Optimise a swing-up from rest at `q0` with trajopt.py and write it to
    `out`. It runs in its own process, so torch never enters this one; `idle`
    is called every 10 ms while waiting."""
    cmd = [sys.executable, "-W", "ignore", str(HERE / "trajopt.py"),
           "--q0", *(f"{q:.6f}" for q in q0), "--out", str(out),
           "--tf", str(args.tf), "--tau_max", str(args.tau_max),
           "--vel_max", *map(str, args.vel_max), "--q_w", *map(str, args.q_w),
           "--iters", str(args.iters), "--batch_size", str(args.batch_size),
           "--seed", str(args.seed)]
    print(f"Planning a swing-up from q = {np.round(q0, 3)} rad (about a minute)...", flush=True)
    proc = subprocess.Popen(cmd, cwd=HERE)
    try:
        while proc.poll() is None:
            idle()
            time.sleep(0.01)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"trajopt.py failed (exit code {proc.returncode})")
    with np.load(out) as ref:
        err, gap = float(ref["final_err"]), float(ref["gap"])
    print(f"Planned trajectory: final error {err:.1e}, dynamics gap {gap:.1e}", flush=True)
    if not (err <= REF_MAX_ERR and gap <= REF_MAX_GAP):  # also rejects NaN
        raise RuntimeError(f"planned trajectory did not converge (error {err:.2g}, gap {gap:.2g}); "
                           "try another --seed or more --iters")


def run(args):
    # Resolve the paths and check the reference before touching the robot
    save = None
    if args.save:
        save = Path(args.save).resolve()
        if save.suffix != ".npz":
            save = save.with_name(save.name + ".npz")
        if not save.parent.is_dir():
            sys.exit(f"--save: no such directory: {save.parent}")
    tmp = tempfile.TemporaryDirectory()
    if args.load:
        args.ref = str(Path(args.load).resolve())
        with np.load(args.ref) as ref:
            missing = {"t", "x", "u", "dt"} - set(ref.files)
            ref_dt = None if missing else float(ref["dt"])
        if missing or abs(ref_dt - MPC_DT) > 1e-9:
            sys.exit(f"--load: {args.ref} is not a reference with a {MPC_DT} s time step")
        if save and save != Path(args.ref):
            shutil.copyfile(args.ref, save)
            print(f"Saved reference {save}")
    else:
        args.ref = str(Path(tmp.name) / "ref.npz")
    REF_FOR_PLOT[0] = None
    proc = sock = None
    if args.sim:
        client = SimClient(noise=args.sim_noise, mismatch=args.sim_mismatch, elbow_fc=args.elbow_fc)
    else:
        from cloud_pendulum_local import Client
        client = Client()

    # Elbow friction compensation drives the elbow motor, so the robot has
    # to run as a DoublePendulum (Pendubot mode only accepts a shoulder torque)
    fc_on = args.elbow_fc > 0
    exp_type = "DoublePendulum" if fc_on else "Pendubot"
    p_fc = DPParams.from_yaml()

    def elbow_comp(dq2):
        # Same friction form as the MPC model (model.py), smoothed with tanh
        f = p_fc.b2 * dq2 + p_fc.cf2 * (np.pi / 2) * np.tanh(dq2 / args.elbow_fc_eps)
        return float(np.clip(args.elbow_fc * f / ELBOW_GAIN, -ELBOW_FC_CLIP, ELBOW_FC_CLIP))

    def command(tau, tau2=0.0):
        client.set_torque([tau, tau2] if fc_on else tau)

    n_ticks = int(args.T / LOOP_DT)
    log = np.full((n_ticks, 16), np.nan)  # t, x(4), tau, j, plan_t0, loop_dt, x_nom q1 q2, k, mode, attempt, tau_meas, tau2
    reason = "completed"
    started = False
    i = 0
    try:
        client.start_experiment(experiment_type=exp_type)
        started = True
        command(0.0)
        time.sleep(0.5)
        x = read_rest_state(client)

        def idle():
            command(0.0)
            read_state(client)

        if not args.load:
            plan_reference(args, x[:2], args.ref, idle)
            if save:
                shutil.copyfile(args.ref, save)
                print(f"Saved reference {save}", flush=True)
        REF_FOR_PLOT[0] = args.ref
        proc, sock = start_server(args)
        command(0.0)
        # The arm may have been moved while planning or warming up
        x = read_rest_state(client)
        with np.load(args.ref) as ref:
            q_ref0 = ref["x"][0, :2]
        if np.abs(x[:2] - q_ref0).max() > 0.15:
            raise RuntimeError(f"pose {x[:2].round(3)} is not the reference's start {q_ref0.round(3)}")

        vf = VelocityFilter(args.vfilt, LOOP_DT)
        x = vf(x)
        ref_T = float(np.load(args.ref)["t"][-1])
        x_goal = np.load(args.ref)["x"][-1]
        n_ref = len(np.load(args.ref)["x"])
        # Catch: once the arm is near upright, jump the MPC reference index to
        # the end of the reference (the upright goal with the LQR terminal
        # cost) instead of following the reference's slow final approach
        caught, k_shift = False, 0
        was_up = False  # tip reached the top in this attempt
        p_geo = DPParams.from_yaml()

        def tip(xa):
            return -p_geo.l1 * np.cos(xa[0]) - p_geo.l2 * np.cos(xa[0] + xa[1])

        # Attempt state: SWING tracks the reference (time t_rel since the
        # attempt started, angles relative to `offset`); RELEASE applies zero
        # torque until the pendulum hangs at rest, then a new attempt starts.
        SWING, RELEASE = 0, 1
        mode, attempt = SWING, 1
        offset = np.zeros(4)
        # Mirror sign: the acrobot is symmetric, so the swing-up can be run
        # mirrored (x -> -x, tau -> -tau). Used to unwind the joints between
        # attempts (the robot faults at |q| > POS_LIMIT).
        sgn = -1.0 if args.mirror else 1.0
        ref_dir = np.sign(np.load(args.ref)["x"][-1, 0])
        t_start = time.perf_counter()
        t_att = 0.0  # start time of the current attempt
        low_since = hang_since = rel_since = None
        epoch = 0

        def first_plan(x_rel):
            nonlocal_pending = state["pending"]
            if nonlocal_pending:  # drain the reply of a request from the old attempt
                receive(sock)
                state["pending"] = False
            request(sock, 0.0, 0, x_rel)
            return receive(sock)

        state = {"pending": False}
        plan = first_plan(sgn * x)
        pending, pending_epoch = False, epoch
        next_req = MPC_DT
        deadline = t_start
        t_prev = 0.0
        n_up = 0  # samples near upright
        for i in range(n_ticks):
            deadline += LOOP_DT
            t = time.perf_counter() - t_start
            x_raw = read_state(client)
            x = vf(x_raw)
            h_tip = tip(x)

            if np.abs(x_raw[2:]).max() > args.v_stop:
                reason = f"velocity guard |v| = {np.abs(x_raw[2:]).max():.1f} rad/s at t = {t:.3f}s"
                break

            # A reply always arrives for each request; drop stale-epoch ones
            if pending and select.select([sock], [], [], 0)[0]:
                new = receive(sock)
                pending = False
                if pending_epoch == epoch:
                    plan = new

            t_rel = t - t_att
            if mode == SWING:
                x_rel = sgn * (x - offset)
                if not pending and t_rel >= next_req:
                    err = (x_rel[:2] - x_goal[:2] + np.pi) % (2 * np.pi) - np.pi
                    if (not caught and t_rel > args.catch_after and np.abs(err).max() < args.catch_ang
                            and np.abs(x_rel[2:]).max() < args.catch_vel):
                        caught = True
                        k_shift = max(0, n_ref - int(round(t_rel / MPC_DT)))
                        print(f"t = {t:.2f}s: caught (angle error {err.round(2)}), balancing", flush=True)
                    request(sock, t_rel, int(round(t_rel / MPC_DT)) + k_shift, x_rel)
                    pending, pending_epoch = True, epoch
                    next_req = max(next_req + MPC_DT, t_rel)
                if t_rel - plan.t0 > args.max_plan_age:
                    reason = f"plan too old ({(t_rel - plan.t0) * 1e3:.0f} ms) at t = {t:.3f}s"
                    break
                tau, j = plan.control(t_rel, x_rel, TAU_CLIP, delay=ACT_DELAY)
                tau *= sgn
                # Shoulder velocity governor: fade out torque that accelerates
                # a fast shoulder (braking is never limited)
                if tau * x[2] > 0:
                    tau *= float(np.clip((args.gov_hi - abs(x[2])) / (args.gov_hi - args.gov_lo), 0.0, 1.0))
                n_up += h_tip > 0.09
                # Soft velocity limit: give up this attempt and brake the elbow
                if np.abs(x_raw[2:]).max() > args.v_soft and attempt < args.attempts:
                    mode, rel_since, hang_since = RELEASE, t, None
                    print(f"t = {t:.2f}s: attempt {attempt} hit |v| > {args.v_soft}, releasing", flush=True)
                # Fallen after the catch, or (tip below the shoulder) after the
                # reference ended: release at once, before the MPC builds up
                # speed flailing
                was_up = was_up or h_tip > 0.095
                if (caught or was_up) and h_tip < args.fall_tip and attempt < args.attempts:
                    mode, rel_since, hang_since = RELEASE, t, None
                    print(f"t = {t:.2f}s: attempt {attempt} dropped from the top, releasing", flush=True)
                elif t_rel > ref_T and h_tip < 0.0 and attempt < args.attempts:
                    mode, rel_since, hang_since = RELEASE, t, None
                    print(f"t = {t:.2f}s: attempt {attempt} fell, releasing", flush=True)
                elif t_rel > ref_T + args.grace and h_tip < 0.085:
                    low_since = t if low_since is None else low_since
                    if t - low_since > 0.5 and attempt < args.attempts:
                        mode, rel_since, hang_since = RELEASE, t, None
                        print(f"t = {t:.2f}s: attempt {attempt} failed, releasing", flush=True)
                else:
                    low_since = None
            else:
                j = 0
                # Bring the arm down: soft PD of the shoulder to the nearest
                # hanging angle; the passive elbow is damped by its friction
                q1w = (x[0] + np.pi) % (2 * np.pi) - np.pi
                # (gently: braking the shoulder hard whips the passive elbow)
                if abs(x[2]) > 12.0:
                    tau = -0.004 * x[2]  # brake the shoulder first
                else:
                    tau = -args.kp_release * q1w - args.kd_release * x[2]
                tau = float(np.clip(tau, -0.05, 0.05))
                at_rest = h_tip < -0.095 and np.abs(x[2:]).max() < 0.8
                hang_since = (t if hang_since is None else hang_since) if at_rest else None
                if hang_since is not None and t - hang_since > 0.5:
                    if np.abs(x[:2]).max() > POS_LIMIT - 4 * np.pi:
                        reason = f"joint wound up to {x[:2].round(1)} rad (limit {POS_LIMIT}), not starting attempt {attempt + 1}"
                        break
                    attempt += 1
                    epoch += 1
                    offset = np.zeros(4)
                    command(0.0)
                    if np.abs(x[:2]).max() > args.rezero:
                        # Unwind: restarting the experiment re-zeros the encoders
                        # (hanging at rest, so this is the true zero). The robot
                        # is not mirror-symmetric, so mirrored swing-ups fail.
                        print(f"t = {t:.2f}s: re-zeroing encoders at q = {x[:2].round(2)}", flush=True)
                        client.stop_experiment()
                        client.start_experiment(experiment_type=exp_type)
                        command(0.0)
                        time.sleep(0.3)
                        x = np.mean([read_state(client) for _ in range(50)], axis=0)
                        vf = VelocityFilter(args.vfilt, LOOP_DT)
                        x = vf(x)
                    offset[:2] = 2 * np.pi * np.round(x[:2] / (2 * np.pi))
                    state["pending"] = pending
                    plan = first_plan(sgn * (x - offset))
                    pending = False
                    t_att = time.perf_counter() - t_start
                    mode, low_since, next_req = SWING, None, MPC_DT
                    caught, k_shift, was_up = False, 0, False
                    print(f"t = {t:.2f}s: starting attempt {attempt}", flush=True)
                    continue
            # No elbow compensation while released: the elbow friction damps
            # the swinging down
            tau2 = elbow_comp(x[3]) if (fc_on and mode == SWING) else 0.0
            command(tau, tau2)
            # No client.get_torque() here: it raises TorqueLimitViolation when
            # the motor reports |tau| >= 0.15 (i.e. whenever we command the
            # limit), and the client then resets the motors and sleeps 2 s
            tau_meas = np.nan
            log[i] = [t, *x, tau, j, plan.t0 + t_att, t - t_prev,
                      *(sgn * plan.x_nom[j, :2] + offset[:2]), plan.k, mode, attempt, tau_meas, tau2]
            t_prev = t

            # Wait for the next 1 ms tick (sleep, then spin the last bit)
            rem = deadline - time.perf_counter()
            if rem > 0.0003:
                time.sleep(rem - 0.0003)
            while time.perf_counter() < deadline:
                pass
            if time.perf_counter() - deadline > 0.05:
                deadline = time.perf_counter()  # do not try to catch up bursts
        print(f"Attempts: {attempt}; time near upright (tip > 0.09 m): {n_up * LOOP_DT:.2f} s")
    except KeyboardInterrupt:
        reason = "interrupted"
    except Exception as e:  # noqa: BLE001 -- report and fall through to a safe stop
        if reason == "completed":
            reason = f"error: {e!r}"
    finally:
        if started:
            try:
                command(0.0)
            except Exception:  # noqa: BLE001
                pass
            try:
                client.stop_experiment()
            except Exception as e:  # noqa: BLE001
                print(f"stop_experiment: {e!r}")
        if sock is not None:
            sock.close()
        if proc is not None:
            if sock is None:  # never connected: it would wait forever
                proc.kill()
            proc.wait(timeout=10)

    log = log[~np.isnan(log[:, 0])]
    print(f"Stopped: {reason}")
    out = Path(args.out)
    if not len(log):  # never started: do not overwrite an earlier log
        tmp.cleanup()
        return reason
    np.savez(out, log=log, reason=reason, args=str(vars(args)))
    print(f"Saved {out} ({len(log)} samples)")
    summarize(log, title=("SIM " if args.sim else "HW ") + reason)
    tmp.cleanup()
    return reason


def summarize(log, title=""):
    """Print loop statistics and show the plots (blocks until closed)."""
    import matplotlib.pyplot as plt

    t, x, tau = log[:, 0], log[:, 1:5], log[:, 5]
    age = 1e3 * (t - log[:, 7])
    ldt = 1e3 * log[1:, 8]
    p = DPParams.from_yaml()
    tip = -p.l1 * np.cos(x[:, 0]) - p.l2 * np.cos(x[:, 0] + x[:, 1])
    print(f"Loop period p50/p99/max: {np.percentile(ldt, 50):.2f} / "
          f"{np.percentile(ldt, 99):.2f} / {ldt.max():.2f} ms; plan age p50/max: "
          f"{np.percentile(age, 50):.1f} / {age.max():.1f} ms")
    print(f"Max |v| = {np.abs(x[:, 2:]).max(0).round(1)} rad/s; "
          f"tip height over the last 1 s: min {tip[t > t[-1] - 1].min():.3f} m (upright 0.100)")

    ref = np.load(REF_FOR_PLOT[0])
    fig, ax = plt.subplots(3, 2, figsize=(11, 8), sharex=True)
    for i, lab in enumerate(["q1 [rad]", "q2 [rad]", "dq1 [rad/s]", "dq2 [rad/s]"]):
        a = ax.flat[i]
        a.plot(ref["t"], ref["x"][:, i], "k--", lw=1, label="reference")
        a.plot(t, x[:, i], lw=1, label="measured")
        if i < 2:
            a.plot(t, log[:, 9 + i], lw=.8, alpha=.7, label="MPC nominal")
        a.set_ylabel(lab); a.grid(alpha=.3)
    ax[0, 0].legend(fontsize=8)
    ax[2, 0].plot(t, tau, lw=.8, label="tau1")
    if log.shape[1] > 15 and np.any(log[:, 15] != 0):
        ax[2, 0].plot(t, log[:, 15], lw=.8, label="tau2 (elbow friction comp.)")
        ax[2, 0].legend(fontsize=8)
    ax[2, 0].set_ylabel("tau [Nm]"); ax[2, 0].grid(alpha=.3)
    ax[2, 1].plot(t, tip, lw=1); ax[2, 1].axhline(0.1, color="k", ls="--", lw=.8)
    ax[2, 1].set_ylabel("tip height [m]"); ax[2, 1].grid(alpha=.3)
    for a in ax[-1]:
        a.set_xlabel("t [s]")
    fig.suptitle(title)
    fig.tight_layout()
    try:
        plt.show()
    except KeyboardInterrupt:  # Ctrl-C also closes the plots
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="Real-time simulated robot")
    ap.add_argument("--sim_noise", type=float, nargs=2, default=[0.06, 0.27])
    ap.add_argument("--sim_mismatch", type=float, default=1.0)
    ap.add_argument("--T", type=float, default=60.0, help="Experiment length [s]")
    ap.add_argument("--v_stop", type=float, default=29.0, help="Velocity guard [rad/s]")
    ap.add_argument("--max_plan_age", type=float, default=0.08, help="[s]")
    ap.add_argument("--load", metavar="NPZ", help="Track this saved reference instead of planning one")
    ap.add_argument("--save", metavar="NPZ", help="Save the reference to this file")
    g = ap.add_argument_group("swing-up planning (ignored with --load)")
    g.add_argument("--tf", type=float, default=4.0, help="Swing-up duration [s]")
    g.add_argument("--tau_max", type=float, default=0.07, help="Planning torque limit [Nm]")
    g.add_argument("--vel_max", type=float, nargs=2, default=[18.0, 18.0], help="[rad/s]")
    g.add_argument("--q_w", type=float, nargs=4, default=[0.0, 0.0, 1e-3, 1e-3], help="Running state weights")
    g.add_argument("--iters", type=int, default=300, help="SQP iterations")
    g.add_argument("--batch_size", type=int, default=8)
    g.add_argument("--seed", type=int, default=0)
    ap.add_argument("--Q_fb", type=float, nargs=4, default=[1.0, 1.0, 0.01, 0.01])
    ap.add_argument("--R_fb", type=float, default=3.0)
    ap.add_argument("--Q", type=float, nargs=4, default=[10.0, 10.0, 0.1, 0.1], help="MPC state weights")
    ap.add_argument("--R", type=float, default=5.0, help="MPC torque weight (normalized)")
    ap.add_argument("--R_prox", type=float, default=30.0, help="Plan-to-plan torque penalty")
    ap.add_argument("--sqp_iters", type=int, default=1)
    ap.add_argument("--mpc_vmax", type=float, default=22.0, help="MPC velocity bounds [rad/s]")
    ap.add_argument("--vfilt", type=float, default=0.002, help="Velocity low-pass [s]")
    ap.add_argument("--attempts", type=int, default=6, help="Swing-up attempts")
    ap.add_argument("--ceps", type=float, default=1.0, help="Coulomb smoothing of the MPC model [rad/s] (the passive elbow's friction must be modelled sharply)")
    ap.add_argument("--term_mpc", type=float, default=1.0, help="Upright LQR terminal cost scale (MPC)")
    ap.add_argument("--term_fb", type=float, default=0.0, help="Upright cost-to-go scale (feedback Riccati)")
    ap.add_argument("--gov_lo", type=float, default=18.0, help="Shoulder governor start [rad/s]")
    ap.add_argument("--gov_hi", type=float, default=24.0, help="Shoulder governor zero torque [rad/s]")
    ap.add_argument("--mirror", action="store_true", help="Run the swing-ups mirrored")
    ap.add_argument("--rezero", type=float, default=2 * np.pi + 0.5,
                    help="Restart the experiment (re-zero encoders) between attempts beyond this |q| [rad]")
    ap.add_argument("--v_soft", type=float, default=20.0, help="Abort the attempt (release) above this speed [rad/s]")
    ap.add_argument("--kd_release", type=float, default=0.005, help="Shoulder damping while released [Nm s/rad]")
    ap.add_argument("--kp_release", type=float, default=0.03, help="Shoulder stiffness while released [Nm/rad]")
    ap.add_argument("--grace", type=float, default=1.5, help="Time after the reference ends before an attempt counts as failed [s]")
    ap.add_argument("--catch_after", type=float, default=99.0, help="Earliest catch time in an attempt [s]; off by default (it made robot catches worse)")
    ap.add_argument("--catch_ang", type=float, default=0.35, help="Catch when both angles are within this of upright [rad]")
    ap.add_argument("--catch_vel", type=float, default=4.0, help="... and both speeds below this [rad/s]")
    ap.add_argument("--fall_tip", type=float, default=0.07, help="Release when the tip drops below this after having been at the top [m]")
    ap.add_argument("--R_fb_bal", type=float, default=None, help="Feedback torque weight while balancing (default: R_fb)")
    ap.add_argument("--elbow_fc", type=float, default=0.0,
                    help="Fraction of the identified elbow friction cancelled with the elbow motor "
                         "(0 = off, pure pendubot; >0 runs the robot as a DoublePendulum)")
    ap.add_argument("--elbow_fc_eps", type=float, default=0.5, help="tanh smoothing of the Coulomb compensation [rad/s]")
    ap.add_argument("--port", type=int, default=50777)
    ap.add_argument("--out", default="run.npz")
    sys.exit(0 if run(ap.parse_args()) in ("completed",) else 1)
