"""Pendubot swing-up for the local rig: the shoulder is driven, the elbow is passive.

The controller is the model predictive controller (SSQP) of the IJCAI 2026 AI
Olympics winning team (../02_Winning_Team_IJCAI_2026_AI_Olympics), with two
changes for this rig:
  * the model uses this rig's identified dynamics (dp_spin.DPParams) instead
    of the cloud rig's URDF values;
  * the torque limit is 0.14 Nm instead of 0.10 Nm (the arm is heavier).
It also gives a short push at the start, because the MPC returns zero torque
when the arm hangs exactly at rest.

Balancing: on the real rig the passive elbow STICKS (dry friction), so near
upright the arm is effectively one rigid, slightly bent body. The MPC assumes a
free elbow and lets the arm tip over again (seen on hardware: it reached the top
five times but never held). Near upright the controller therefore switches to
a rigid-arm balancer: computed-torque PD on the shoulder for the arm bent at the
current elbow angle, aiming the combined centre of mass straight up.

Angles are measured from the hanging pose, q2 relative to link 1; upright is (pi, 0).
"""

import os
import time

import numpy as np

from dp_spin import DPParams, mass_matrix, bias, wrap

HERE = os.path.dirname(os.path.abspath(__file__))


def ssqp_dynamic_parameters(P, l1=0.05, m1=0.25, m2=0.0694):
    """Per-link [m, mc_x, mc_y, mc_z, Ixx, Ixy, Iyy, Ixz, Iyz, Izz] (inertia about
    the joint) for ssqpy, reproducing the fitted base parameters. The links rotate
    about x; m1 and m2 only need to keep the inertias about the COMs positive."""
    mr2 = P.g2
    mr1 = P.g1 - m2 * l1
    I1 = P.Ia - m2 * l1**2
    return np.array(
        [
            m1,
            0,
            0,
            -mr1,
            I1,
            0,
            I1,
            0,
            0,
            1e-6,
            m2,
            0,
            0,
            -mr2,
            P.I2,
            0,
            P.I2,
            0,
            0,
            1e-6,
        ]
    )


class PendubotSwingUp:
    def __init__(
        self,
        params=None,
        dt=0.005,
        torque_limit=0.14,
        horizon=20,
        mpc_dt=0.01,
        sqp_iters=4,
        velocity_weight=0.03,
        start_push=0.05,
        start_push_time=0.05,
        max_turns=6.0,
        balance_wn=10.0,
        catch_angle=0.4,
        catch_velocity=6.0,
        fall_angle=0.8,
    ):
        """
        torque_limit    -- shoulder torque limit [Nm] (the driver aborts above 0.15 Nm)
        balance_wn      -- bandwidth of the rigid-arm balancer [rad/s]
        catch_angle     -- switch from MPC to balancing within this angle of upright [rad]
        catch_velocity  -- ... and below this shoulder speed [rad/s]
        fall_angle      -- back to the MPC beyond this angle from upright [rad]
        horizon, mpc_dt -- MPC look-ahead of horizon*mpc_dt seconds
        velocity_weight -- MPC penalty on joint speeds (IJCAI value)
        start_push      -- shoulder torque during the first start_push_time seconds [Nm]
        max_turns       -- stop driving after this many shoulder turns
                           (the driver aborts beyond +-50.27 rad = 8 turns)
        """
        import ssqpy

        ssqpy.setSilentMode()
        self.ssqpy = ssqpy
        self.P = params if params is not None else DPParams()
        self.dt = dt
        self.torque_limit = torque_limit
        self.horizon, self.mpc_dt, self.sqp_iters = horizon, mpc_dt, sqp_iters
        self.velocity_weight = velocity_weight
        self.start_push, self.start_push_time = start_push, start_push_time
        self.max_turns = max_turns
        self.balance_wn = balance_wn
        self.catch_angle, self.catch_velocity, self.fall_angle = (
            catch_angle,
            catch_velocity,
            fall_angle,
        )
        self.reset()

    def reset(self):
        """Build a fresh MPC (no warm start carried over between runs)."""
        ssqpy, H = self.ssqpy, self.horizon
        model = ssqpy.model.Model(
            H,
            self.mpc_dt,
            urdf_path=os.path.join(HERE, "pendubot.urdf"),
            actuated_joints=[0],
            solver_mode=ssqpy.model.SolverMode.InverseDynamics,
        )
        model.setAllDynamicParameters(ssqp_dynamic_parameters(self.P))
        C = ssqpy.model.costs
        velocity = C.SquaredJointVelocityCost(model, self.velocity_weight)
        control = C.SquaredControlCost(model, 0.002)
        tip = C.FrameSquaredTranslationErrorCost(
            model, "tip", np.array([0.0, 0.0, 0.20]), 4.2
        )
        elbow = C.SquaredConfigurationErrorCost(
            model, np.array([np.pi, 0.0]), np.array([0.0, 2.0])
        )
        for k in range(H):
            for cost in (velocity, control, tip, elbow):
                model.addCost(k, cost)
        for cost in (velocity, tip, elbow):  # terminal state, no terminal control
            model.addCost(H, cost)
        params = ssqpy.solvers.ssqpParams()
        params.tolerance = 0.1
        qp = ssqpy.solvers.admmParams()
        qp.abs_tolerance = 0.01
        qp.rel_tolerance = 0.01
        qp.warm_start = True
        params.admmParams = qp
        self.model = model
        self.mpc = ssqpy.solvers.MPC(
            model, params, sqp_iters=self.sqp_iters, qp_iters=100
        )
        self.solver_failures = 0
        self.stopped = False
        self.phase = "swingup"
        self.events = [(0.0, "swingup")]

    def _rigid_balance(self, x):
        """Balancer for the arm with the elbow stuck at its current angle c:
        returns (torque, angle error from the upright of the bent arm)."""
        P, c = self.P, x[1]
        inertia = P.Ia + P.I2 + 2 * P.p * np.cos(c)
        # shoulder angle that puts the combined centre of mass straight up
        turns = np.round((x[0] - np.pi) / (2 * np.pi))
        q1_up = (
            np.pi
            + 2 * np.pi * turns
            - np.arctan2(P.g2 * np.sin(c), P.g1 + P.g2 * np.cos(c))
        )
        error = x[0] - q1_up
        gravity = P.g * (P.g1 * np.sin(x[0]) + P.g2 * np.sin(x[0] + c))
        wn = self.balance_wn
        acceleration = -(wn**2) * error - 2 * wn * x[2]
        torque = gravity + inertia * acceleration + P.fc1 * np.tanh(x[2] / 0.1)
        return torque, error

    def get_control_output(self, x, t):
        """x = [q1, q2, qd1, qd2], t = time since start [s]. Returns the shoulder torque [Nm]."""
        x = np.asarray(x, dtype=float)
        if abs(x[0]) > 2 * np.pi * self.max_turns:
            self.stopped = True
        if self.stopped:
            return float(np.clip(-0.01 * x[2], -self.torque_limit, self.torque_limit))
        if t < self.start_push_time:
            return self.start_push

        torque, error = self._rigid_balance(x)
        bend = abs(wrap(x[1]))
        if (
            self.phase == "swingup"
            and abs(error) < self.catch_angle
            and abs(x[2]) < self.catch_velocity
            and abs(x[3]) < 1.5
            and bend < 0.3
        ):
            self.phase = "balance"
            self.events.append((t, "balance"))
        elif self.phase == "balance" and (abs(error) > self.fall_angle or bend > 0.5):
            # fell, or the elbow folded (the balancer would hold a folded arm)
            self.phase = "swingup"
            self.events.append((t, "swingup"))
        if self.phase == "balance":
            return float(np.clip(torque, -self.torque_limit, self.torque_limit))

        try:
            acceleration = self.mpc.step(x)[1].stage(0)
        except RuntimeError:
            self.solver_failures += 1
            acceleration = np.zeros(2)
        torque = self.model.inverseDynamics(x[:2].copy(), x[2:].copy(), acceleration)
        return float(np.clip(torque[0], -self.torque_limit, self.torque_limit))


# -- simulation ----------------------------------------------------------------
def f_stick_slip(P, x, u, v_stick=0.01, tau_stick=0.002, eps1=0.05):
    """Pendubot dynamics with stick-slip dry friction at the passive elbow
    (the rig's elbow sticks: a hand-bent elbow stays bent)."""
    q, qd = x[:2], x[2:]
    tau = np.array([u, 0.0])
    M = mass_matrix(P, q)
    h = bias(P, q, qd, friction=0.0) + np.array(
        [P.b1 * qd[0] + P.fc1 * np.tanh(qd[0] / eps1), P.b2 * qd[1]]
    )
    if abs(qd[1]) < v_stick:
        a2 = -qd[1] / tau_stick
        a1 = (tau[0] - h[0] - M[0, 1] * a2) / M[0, 0]
        F2 = tau[1] - h[1] - M[1, 0] * a1 - M[1, 1] * a2
        if abs(F2) <= P.fc2:
            return np.r_[qd, a1, a2]
        friction2 = P.fc2 * np.sign(F2)
    else:
        friction2 = P.fc2 * np.sign(qd[1])
    return np.r_[qd, np.linalg.solve(M, tau - h - np.array([0.0, friction2]))]


def simulate(
    controller,
    plant=None,
    tf=12.0,
    substeps=10,
    noise=(0.001, 0.05),
    delay_steps=1,
    seed=0,
):
    """Simulate the rig: torque held over each control period, stick-slip elbow
    friction, sensor noise and a measurement delay. Starts hanging at rest."""
    P = plant if plant is not None else DPParams()
    dt = controller.dt
    rng = np.random.default_rng(seed)
    controller.reset()
    x = np.zeros(4)
    h = dt / substeps
    n = int(round(tf / dt))
    T, X, U = np.zeros(n), np.zeros((n, 4)), np.zeros(n)
    history = [x.copy()] * (delay_steps + 1)
    for i in range(n):
        t = i * dt
        meas = history[0] + rng.normal(0, [noise[0]] * 2 + [noise[1]] * 2)
        u = controller.get_control_output(meas, t)
        T[i], X[i], U[i] = t, x, u
        for _ in range(substeps):
            k1 = f_stick_slip(P, x, u)
            k2 = f_stick_slip(P, x + h / 2 * k1, u)
            k3 = f_stick_slip(P, x + h / 2 * k2, u)
            k4 = f_stick_slip(P, x + h * k3, u)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        history = history[1:] + [x.copy()]
    return dict(t=T, x=X, tau=U)


# -- hardware ------------------------------------------------------------------
def run_on_hardware(controller, tf=15.0, release_before_end=3.0):
    """Run on the local double pendulum as a pendubot: only the shoulder gets
    torque; the elbow motor is passive (zero gains, zero torque). For the last
    `release_before_end` seconds only damping is applied so the arm comes down.
    Let the arm hang still before starting: the encoders are zeroed at the start."""
    from cloud_pendulum_local import Client

    client = Client()
    if len(client.robot_config["robot-joints"]) != 2:
        raise RuntimeError("The pendubot needs the double pendulum (two motors).")
    controller.reset()
    dt = controller.dt
    n = int(round(tf / dt))
    T, X, U, UM = np.zeros(n), np.zeros((n, 4)), np.zeros(n), np.zeros((n, 2))
    i = 0
    client.start_experiment(
        experiment_type="Pendubot", experiment_time=tf, initial_position=None
    )
    try:
        # Pendubot mode: values for the shoulder only; the driver sets the elbow to 0
        client.set_impedance_controller_params([0.0], [0.0])
        t0 = time.time()
        next_tick = t0
        while i < n:
            t = time.time() - t0
            q = client.get_position()
            qd = client.get_velocity()
            x = np.array([q[0], q[1], qd[0], qd[1]])
            if t < tf - release_before_end:
                u = controller.get_control_output(x, t)
            else:
                u = float(np.clip(-0.01 * x[2], -0.14, 0.14))
            client.set_torque([u])
            T[i], X[i], U[i] = t, x, u
            UM[i] = client.get_torque()  # the driver aborts above its torque limit
            i += 1
            next_tick += dt
            while time.time() < next_tick:
                pass
    finally:
        try:
            client.stop_experiment()
        except (
            Exception
        ) as e:  # the driver may already have stopped after a limit violation
            print("stop_experiment:", e)
    return dict(t=T[:i], x=X[:i], tau=U[:i], tau_meas=UM[:i])


# -- evaluation ----------------------------------------------------------------
def upright_mask(x, tol=0.15):
    return (np.abs(wrap(x[:, 0] - np.pi)) < tol) & (np.abs(wrap(x[:, 1])) < tol)


def summarize(result, hold_window=3.0):
    t, x = result["t"], result["x"]
    if "tau_meas" in result:
        tm = result["tau_meas"]
        print(
            f"  measured torque: shoulder max {np.abs(tm[:, 0]).max():.4f} Nm, "
            f"elbow max {np.abs(tm[:, 1]).max():.4f} Nm, elbow rms {np.sqrt(np.mean(tm[:, 1]**2)):.4f} Nm"
        )
    else:
        print("  simulation: the elbow motor applies no torque (passive joint)")
    up = upright_mask(x)
    if not up.any():
        print("  never reached upright")
        return
    k = t >= t[-1] - hold_window
    print(
        f"  first upright at {t[np.argmax(up)]:.2f} s; upright {100*up[k].mean():.0f}% "
        f"of the last {hold_window:.0f} s; max {np.abs(x[:, 0]).max()/(2*np.pi):.1f} shoulder turns, "
        f"max speed {np.abs(x[:, 2:]).max():.1f} rad/s"
    )


def plot(result, title=""):
    import matplotlib.pyplot as plt

    t, x, tau = result["t"], result["x"], result["tau"]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    axes[0].plot(t, wrap(x[:, 0] - np.pi), label="shoulder: angle from upright")
    axes[0].plot(t, wrap(x[:, 1]), label="elbow: bend")
    axes[0].axhline(0, color=".5", lw=0.8)
    axes[0].set_ylabel("angle [rad]")
    axes[1].plot(t, x[:, 2], label="shoulder")
    axes[1].plot(t, x[:, 3], label="elbow")
    axes[1].set_ylabel("velocity [rad/s]")
    axes[2].plot(t, tau, label="shoulder command")
    if "tau_meas" in result:
        axes[2].plot(t, result["tau_meas"][:, 0], ":", label="shoulder measured")
        axes[2].plot(t, result["tau_meas"][:, 1], label="elbow measured (passive)")
    else:
        axes[2].plot(t, np.zeros_like(t), label="elbow (passive: 0)")
    axes[2].set_ylabel("torque [Nm]")
    axes[2].set_xlabel("time [s]")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_title(title)
    plt.show()


def save(result, path):
    if "tau_meas" in result:
        np.savetxt(
            path,
            np.c_[result["t"], result["x"], result["tau"], result["tau_meas"]],
            delimiter=",",
            comments="",
            header="time,pos1,pos2,vel1,vel2,tau1,tau1_meas,tau2_meas",
        )
    else:
        np.savetxt(
            path,
            np.c_[result["t"], result["x"], result["tau"]],
            delimiter=",",
            comments="",
            header="time,pos1,pos2,vel1,vel2,tau1",
        )
