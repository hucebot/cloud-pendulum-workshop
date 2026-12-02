"""Swing-up, balance and elbow spin for the fully actuated double pendulum.

Angles are measured from the hanging position, q2 relative to link 1, so the
upright pose is q = (pi, 0). Both joints are driven.

Phases of SwingUpSpinController:
  swingup  -- the elbow is held straight; the shoulder pumps the energy of the
              rigid arm up to the upright energy (energy shaping).
  balance  -- near upright: computed-torque control holds q = (pi, 0).
  spin     -- the shoulder stays upright while the elbow follows a smooth
              (quintic) 360 degree turn; the arm then balances again.
  release  -- damping only, so the arm comes down gently before the run ends.
"""
from dataclasses import dataclass
import time

import numpy as np


@dataclass
class DPParams:
    """Base parameters of the double pendulum, fitted to the local rig
    (04_Dynamics_and_Control/03_SysID_of_Double_Pendulum/data/sysid_modelbased_exp_data.csv).

    Ia  = I1 + m2*l1**2  (I1: link 1 inertia about the shoulder)  [kg m^2]
    I2  = link 2 inertia about the elbow                           [kg m^2]
    p   = m2*l1*r2                                                 [kg m^2]
    g1  = m1*r1 + m2*l1                                            [kg m]
    g2  = m2*r2                                                    [kg m]
    b*  = viscous friction [Nm s/rad],  fc* = dry friction [Nm]
    """
    Ia: float = 5.992e-4
    I2: float = 1.691e-4
    p: float = 1.543e-4
    g1: float = 1.2068e-2
    g2: float = 3.2265e-3
    b1: float = 7.5e-5
    fc1: float = 2.638e-3
    b2: float = 6.80e-4
    fc2: float = 3.161e-3
    g: float = 9.81


def mass_matrix(P, q):
    c = np.cos(q[1])
    m12 = P.I2 + P.p*c
    return np.array([[P.Ia + P.I2 + 2*P.p*c, m12], [m12, P.I2]])


def bias(P, q, qd, friction=1.0, eps=None):
    """Coriolis + gravity + friction torques. `eps` smooths the dry friction
    (tanh) for simulation; None uses sign()."""
    s2 = np.sin(q[1])
    s12 = np.sin(q[0] + q[1])
    sg = np.sign(qd) if eps is None else np.tanh(np.asarray(qd)/eps)
    return np.array([
        -P.p*s2*(2*qd[0]*qd[1] + qd[1]**2) + P.g*(P.g1*np.sin(q[0]) + P.g2*s12)
        + friction*(P.b1*qd[0] + P.fc1*sg[0]),
        P.p*s2*qd[0]**2 + P.g*P.g2*s12
        + friction*(P.b2*qd[1] + P.fc2*sg[1]),
    ])


def energy(P, q, qd):
    qd = np.asarray(qd)
    kinetic = 0.5*qd @ mass_matrix(P, q) @ qd
    potential = -P.g*(P.g1*np.cos(q[0]) + P.g2*np.cos(q[0] + q[1]))
    return kinetic + potential


def upright_energy(P):
    return P.g*(P.g1 + P.g2)


def wrap(a):
    return (a + np.pi) % (2*np.pi) - np.pi


def quintic(tau):
    """Smooth 0 -> 1 profile with zero velocity and acceleration at both ends."""
    tau = np.clip(tau, 0.0, 1.0)
    s = 10*tau**3 - 15*tau**4 + 6*tau**5
    ds = 30*tau**2 - 60*tau**3 + 30*tau**4
    dds = 60*tau - 180*tau**2 + 120*tau**3
    return s, ds, dds


class SwingUpSpinController:
    def __init__(self, params=None, torque_limit=(0.12, 0.12),
                 k_energy=2.0, swingup_torque=0.10,
                 elbow_hold_wn=30.0,
                 catch_angle=0.5, catch_velocity=6.0, fall_angle=1.0,
                 balance_wn=(14.0, 20.0), zeta=1.0,
                 hold_time=2.0, spin_time=2.0, spin_direction=+1,
                 release_time=None, release_damping=0.004,
                 friction_compensation=0.8):
        """
        torque_limit   -- per-joint command limit [Nm] (driver aborts above 0.15 Nm)
        k_energy       -- energy-shaping gain
        swingup_torque -- shoulder torque limit during swing-up [Nm]
        elbow_hold_wn  -- bandwidth holding the elbow straight in swing-up [rad/s]
        catch_angle    -- switch to balancing within this angle of upright [rad]
        catch_velocity -- ... and below this shoulder speed [rad/s]
        fall_angle     -- back to swing-up if the shoulder leaves upright by this [rad]
        balance_wn     -- tracking bandwidth per joint when balancing/spinning [rad/s]
        hold_time      -- balance this long before the spin [s]
        spin_time      -- duration of the 360 degree elbow turn [s]
        spin_direction -- +1 or -1
        release_time   -- time to switch to damping only [s] (None: never)
        """
        self.P = params if params is not None else DPParams()
        self.torque_limit = np.asarray(torque_limit, dtype=float)
        self.k_energy = k_energy
        self.swingup_torque = swingup_torque
        self.kp_hold = elbow_hold_wn**2
        self.kd_hold = 2*elbow_hold_wn
        self.catch_angle = catch_angle
        self.catch_velocity = catch_velocity
        self.fall_angle = fall_angle
        wn = np.asarray(balance_wn, dtype=float)
        self.kp = wn**2
        self.kd = 2*zeta*wn
        self.hold_time = hold_time
        self.spin_time = spin_time
        self.spin_direction = 1 if spin_direction >= 0 else -1
        self.release_time = release_time
        self.release_damping = release_damping
        self.friction_compensation = friction_compensation
        self.reset()

    def reset(self):
        self.phase = "swingup"
        self.phase_start = 0.0
        self.q_goal = np.array([np.pi, 0.0])
        self.q2_hold = 0.0
        self.spins_done = 0
        self.falls = 0
        self.events = []   # (time, phase) switches

    def _switch(self, phase, t):
        self.phase = phase
        self.phase_start = t
        self.events.append((t, phase))

    # -- phase controllers -------------------------------------------------
    def _swingup(self, q, qd):
        P = self.P
        E, Eg = energy(P, q, qd), upright_energy(P)
        tau1 = self.k_energy*qd[0]*(Eg - E) + self.friction_compensation*P.fc1*np.sign(qd[0])
        if abs(qd[0]) < 0.1 and E < Eg:
            tau1 = self.swingup_torque   # at rest the energy law gives no torque: push
        tau1 = np.clip(tau1, -self.swingup_torque, self.swingup_torque)
        # Hold the elbow straight: choose tau2 so the model gives the desired elbow
        # acceleration, whatever the shoulder does.
        M = mass_matrix(P, q)
        h = bias(P, q, qd, friction=self.friction_compensation)
        a2 = -self.kp_hold*(q[1] - self.q2_hold) - self.kd_hold*qd[1]
        a1 = (tau1 - h[0] - M[0, 1]*a2)/M[0, 0]
        tau2 = M[1, 0]*a1 + M[1, 1]*a2 + h[1]
        return np.array([tau1, tau2])

    def _track(self, q, qd, q_ref, qd_ref, qdd_ref):
        a = qdd_ref + self.kp*(q_ref - q) + self.kd*(qd_ref - qd)
        return mass_matrix(self.P, q) @ a + bias(self.P, q, qd, friction=self.friction_compensation)

    # -- main entry ----------------------------------------------------------
    def get_control_output(self, x, t):
        """x = [q1, q2, qd1, qd2], t = time since start [s]. Returns [tau1, tau2]."""
        q = np.asarray(x[:2], dtype=float)
        qd = np.asarray(x[2:], dtype=float)

        if self.release_time is not None and t >= self.release_time and self.phase != "release":
            self._switch("release", t)

        if self.phase == "swingup":
            near_top = abs(wrap(q[0] - np.pi)) < self.catch_angle
            if near_top and abs(qd[0]) < self.catch_velocity and abs(q[1] - self.q2_hold) < 0.3:
                self.q_goal = np.array([q[0] - wrap(q[0] - np.pi), self.q2_hold])
                self._switch("balance", t)

        if self.phase in ("balance", "spin", "balance_after") and \
                abs(q[0] - self.q_goal[0]) > self.fall_angle:
            self.falls += 1
            self.q2_hold = self.q_goal[1]
            self._switch("swingup", t)

        if self.phase == "balance" and t - self.phase_start >= self.hold_time and self.spins_done == 0:
            self._switch("spin", t)

        if self.phase == "swingup":
            tau = self._swingup(q, qd)
        elif self.phase in ("balance", "balance_after"):
            tau = self._track(q, qd, self.q_goal, np.zeros(2), np.zeros(2))
        elif self.phase == "spin":
            s, ds, dds = quintic((t - self.phase_start)/self.spin_time)
            turn = self.spin_direction*2*np.pi
            q_ref = self.q_goal + np.array([0.0, turn*s])
            qd_ref = np.array([0.0, turn*ds/self.spin_time])
            qdd_ref = np.array([0.0, turn*dds/self.spin_time**2])
            tau = self._track(q, qd, q_ref, qd_ref, qdd_ref)
            if t - self.phase_start >= self.spin_time:
                self.q_goal = self.q_goal + np.array([0.0, turn])
                self.q2_hold = self.q_goal[1]
                self.spins_done += 1
                self._switch("balance_after", t)
        else:  # release
            tau = -self.release_damping*qd

        return np.clip(tau, -self.torque_limit, self.torque_limit)


# -- simulation ----------------------------------------------------------------
def simulate(controller, plant=None, tf=12.0, dt=0.005, substeps=5, x0=(0, 0, 0, 0),
             noise=(0.001, 0.05), delay_steps=1, seed=0):
    """Simulate with a model of the rig: zero-order-hold torques at `dt`, dry
    friction, position/velocity noise and a measurement delay of `delay_steps`."""
    P = plant if plant is not None else DPParams()
    rng = np.random.default_rng(seed)
    controller.reset()
    x = np.array(x0, dtype=float)
    h = dt/substeps

    def f(x, tau):
        qdd = np.linalg.solve(mass_matrix(P, x[:2]), tau - bias(P, x[:2], x[2:], eps=0.02))
        return np.r_[x[2:], qdd]

    n = int(round(tf/dt))
    T, X, U, PH = np.zeros(n), np.zeros((n, 4)), np.zeros((n, 2)), []
    history = [x.copy()]*(delay_steps + 1)
    for i in range(n):
        t = i*dt
        meas = history[0] + rng.normal(0, [noise[0]]*2 + [noise[1]]*2)
        tau = controller.get_control_output(meas, t)
        T[i], X[i], U[i] = t, x, tau
        PH.append(controller.phase)
        for _ in range(substeps):  # RK4
            k1 = f(x, tau); k2 = f(x + h/2*k1, tau); k3 = f(x + h/2*k2, tau); k4 = f(x + h*k3, tau)
            x = x + h/6*(k1 + 2*k2 + 2*k3 + k4)
        history = history[1:] + [x.copy()]
    return dict(t=T, x=X, tau=U, phase=np.array(PH), events=list(controller.events))


# -- hardware ------------------------------------------------------------------
def run_on_hardware(controller, tf=15.0, dt=0.005, release_before_end=3.0):
    """Run on the local double pendulum (cloud_pendulum_local). Let the arm hang
    still before starting: the encoders are zeroed at the start."""
    from cloud_pendulum_local import Client

    client = Client()
    if len(client.robot_config["robot-joints"]) != 2:
        raise RuntimeError("This controller needs the double pendulum (two motors).")
    controller.reset()
    if release_before_end is not None:
        controller.release_time = tf - release_before_end

    n = int(round(tf/dt))
    T, X, U, UM, PH = np.zeros(n), np.zeros((n, 4)), np.zeros((n, 2)), np.zeros((n, 2)), []
    i = 0
    client.start_experiment(experiment_type="DoublePendulum", experiment_time=tf,
                            initial_position=None)
    try:
        client.set_impedance_controller_params([0.0, 0.0], [0.0, 0.0])
        t0 = time.time()
        next_tick = t0
        while i < n:
            t = time.time() - t0
            q = client.get_position()
            qd = client.get_velocity()
            x = np.array([q[0], q[1], qd[0], qd[1]])
            tau = controller.get_control_output(x, t)
            client.set_torque([float(tau[0]), float(tau[1])])
            T[i], X[i], U[i] = t, x, tau
            UM[i] = client.get_torque()   # the driver aborts the run above its torque limit
            PH.append(controller.phase)
            i += 1
            next_tick += dt
            while time.time() < next_tick:
                pass
    finally:
        try:
            client.stop_experiment()
        except Exception as e:   # the driver may already have stopped after a limit violation
            print("stop_experiment:", e)
    return dict(t=T[:i], x=X[:i], tau=U[:i], tau_meas=UM[:i], phase=np.array(PH),
                events=list(controller.events))


def fit_params(csv_path, window=31):
    """Least-squares fit of DPParams to a recorded run with columns
    time, pos1, pos2, vel1, vel2, tau1, tau2 (any header names, in that order).
    The equations of motion are linear in these base parameters."""
    from scipy.signal import savgol_filter
    t, q1, q2, v1, v2, u1, u2 = np.loadtxt(csv_path, delimiter=",", skiprows=1).T
    dt = np.median(np.diff(t))
    sm = lambda y, d=0: savgol_filter(y, window, 3, deriv=d, delta=dt)
    v1s, v2s, a1, a2, u1s, u2s = sm(v1), sm(v2), sm(v1, 1), sm(v2, 1), sm(u1), sm(u2)
    g = 9.81
    c2, s2, Z = np.cos(q2), np.sin(q2), np.zeros_like(t)
    R1 = np.c_[a1, a1 + a2, c2*(2*a1 + a2) - s2*(2*v1s*v2s + v2s**2),
               g*np.sin(q1), g*np.sin(q1 + q2), v1s, np.sign(v1s), Z, Z]
    R2 = np.c_[Z, a1 + a2, c2*a1 + s2*v1s**2, Z, g*np.sin(q1 + q2), Z, Z, v2s, np.sign(v2s)]
    k = slice(window, -window)
    th, *_ = np.linalg.lstsq(np.vstack([R1[k], R2[k]]), np.r_[u1s[k], u2s[k]], rcond=None)
    r2 = [1 - np.var(y - R @ th)/np.var(y) for R, y in ((R1[k], u1s[k]), (R2[k], u2s[k]))]
    print(f"fit R^2: shoulder {r2[0]:.3f}, elbow {r2[1]:.3f}")
    return DPParams(*th)


def plot_result(result, title=""):
    import matplotlib.pyplot as plt
    t, x, tau, phase = result["t"], result["x"], result["tau"], result["phase"]
    colors = {"swingup": "#f2e3c9", "balance": "#d5ecd4", "spin": "#cfe0f3",
              "balance_after": "#d5ecd4", "release": "#e6e6e6"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for ax in axes:
        start = 0
        for i in range(1, len(phase) + 1):
            if i == len(phase) or phase[i] != phase[start]:
                ax.axvspan(t[start], t[min(i, len(t) - 1)], color=colors.get(phase[start], "w"), lw=0)
                start = i
        ax.grid(alpha=.3)
    axes[0].plot(t, x[:, 0], label="shoulder q1")
    axes[0].plot(t, x[:, 1], label="elbow q2")
    for y in (np.pi, -np.pi):
        axes[0].axhline(y, color=".4", ls="--", lw=.8)
    axes[0].set_ylabel("angle [rad]")
    axes[1].plot(t, x[:, 2], label="shoulder")
    axes[1].plot(t, x[:, 3], label="elbow")
    axes[1].set_ylabel("velocity [rad/s]")
    axes[2].plot(t, tau[:, 0], label="shoulder (command)")
    axes[2].plot(t, tau[:, 1], label="elbow (command)")
    if "tau_meas" in result:
        axes[2].plot(t, result["tau_meas"][:, 0], ":", label="shoulder (measured)")
        axes[2].plot(t, result["tau_meas"][:, 1], ":", label="elbow (measured)")
    axes[2].set_ylabel("torque [Nm]")
    axes[2].set_xlabel("time [s]")
    for ax in axes:
        ax.legend(fontsize=8, loc="upper right")
    axes[0].set_title(title + "   (tan: swing-up, green: balance, blue: spin, grey: release)")
    plt.show()


def save_result(result, path):
    x, tau = result["x"], result["tau"]
    np.savetxt(path, np.c_[result["t"], x, tau], delimiter=",", comments="",
               header="time,pos1,pos2,vel1,vel2,tau1,tau2")


def summarize(result):
    """Print the phase switches and whether one full elbow turn was completed."""
    x, t = result["x"], result["t"]
    for te, ph in result["events"]:
        print(f"  t = {te:6.2f} s  -> {ph}")
    spin = result["phase"] == "spin"
    after = result["phase"] == "balance_after"
    if spin.any() and after.any():
        turned = x[np.argmax(after), 1] - x[np.argmax(spin), 1]
        shoulder_err = np.max(np.abs(wrap(x[spin, 0] - np.pi)))
        upright_end = np.abs(wrap(x[after, 0] - np.pi))[-1]
        print(f"  elbow turned {np.degrees(turned):.0f} deg, shoulder error during spin "
              f"<= {np.degrees(shoulder_err):.1f} deg, at end {np.degrees(upright_end):.1f} deg")
    else:
        print("  spin not completed")
