# CloudPendulum Workshop: swing-up and balance with diffsqp MPC

This repo has controllers that swing up and balance the local CloudPendulum, a small double pendulum (two 5 cm links, 0.15 Nm torque limit). There are two versions:

| Folder | Mode | Actuated joint | Passive joint |
|---|---|---|---|
| `acrobot_mpc/` | Acrobot | elbow | shoulder |
| `pendubot_mpc/` | Pendubot | shoulder | elbow |

Both folders use the same controller:

1. **Swing-up plan** (`trajopt.py`): a 4 s swing-up from hanging to upright, planned offline with the [diffsqp](https://github.com/itsikelis/diffsqp) SQP solver.
2. **MPC** (`mpc_server.py`): replans every 10 ms to track that swing-up and then hold the upright. It runs as a separate process.
3. **1 kHz feedback loop** (`hw_mpc.py`): tracks the latest MPC plan with time-varying LQR gains and sends torques to the robot (or to a simulated robot). It talks to the MPC process over a local socket.

The model parameters come from system identification on the real robot (`sysid_collect.py`, `sysid_fit.py`, results in `params_identified.yml` and `params_pendubot.yml`). [How the controller works](#how-the-controller-works) gives the details.

**Status:** the swing-up works reliably on the robot in both modes. Balancing at the top is not yet reliable: the pendubot holds it in about 1 of 4 attempts, and the acrobot's best hold so far is about 5 s.

## Requirements

- Linux, Python 3.13
- [uv](https://docs.astral.sh/uv/) to manage the environment
- SSH access to the `diffsqp` repository on GitHub: it is installed over SSH (`git@github.com:itsikelis/diffsqp.git`), so you need a GitHub SSH key with access to it
- For the real robot only: the CloudPendulum connected through its USB-CAN adapter (CANdle). You don't need the robot to run in simulation.

PyTorch is installed from the CUDA 13.2 wheel index. An NVIDIA GPU is optional, since the controllers also run on the CPU.

## Installation

```bash
# 1. Install uv (skip if you already have it)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code and install the dependencies
git clone https://github.com/hucebot/cloud-pendulum-workshop.git
cd cloud-pendulum-workshop/hackathon/acrobot-pendubot-diffsqp-mpc
uv sync
```

`uv sync` creates a `.venv/` with Python 3.13 and every dependency pinned in `uv.lock`, including diffsqp and the robot client [`cloud-pendulum-local`](https://github.com/hucebot/cloudpendulum-local). If it fails on diffsqp, check your SSH access with `ssh -T git@github.com`.

## Running in simulation (no robot needed)

Run commands from inside one of the two folders. The `--sim` flag runs the whole real-time stack (MPC process and 1 kHz loop) against a simulated robot that uses the identified model plus sensor noise.

**Pendubot:**

```bash
cd pendubot_mpc
uv run hw_mpc.py --sim --save my_ref.npz
```

This first plans a swing-up (about a minute), saves it to `my_ref.npz`, and then runs it. Next time, skip the planning by loading the saved swing-up:

```bash
uv run hw_mpc.py --sim --load my_ref.npz
```

**Acrobot** (a planned swing-up is already included):

```bash
cd acrobot_mpc
uv run hw_mpc.py --sim --load swingup_4s_v15b.npz
```

Each run saves a log to `run.npz`, or to the file you name with `--out`. Use `uv run hw_mpc.py --help` to list all options.

## Running on the robot

> **Safety:** keep clear of the pendulum while it runs. Both joints can spin at up to 30 rad/s. The script cuts the torque if any joint goes above 29 rad/s, if the MPC stops sending plans, or when you press Ctrl-C.

1. Connect the robot and power it on.
2. Make sure the pendulum **hangs still at the bottom**. The encoders are zeroed when the experiment starts, so the controller assumes it starts from that pose. It must also stay still while a swing-up is being planned.
3. Run the same command without `--sim`:

```bash
# Pendubot: plan from the measured pose, then swing up and balance (60 s)
cd pendubot_mpc
uv run hw_mpc.py --T 60 --out hw_run1.npz

# Acrobot: track the included swing-up
cd acrobot_mpc
uv run hw_mpc.py --load swingup_4s_v15b.npz --out hw_run1.npz
```

If the pendulum doesn't reach the top or falls, the script lets it swing down to rest and tries again, up to 6 times (`--attempts`). When the run ends, the torque goes to zero and the experiment stops.

The robot client looks for its configuration (`robot.json`) in `$CLOUD_PENDULUM_CONFIG_DIR`, then in the current folder, and finally uses the default that comes with the package. The default works for the standard setup.

## How the controller works

Both modes use the same model and controller structure; only some settings differ. The tables below give both values where they differ.

### Model

A rigid double pendulum, written in ten "base" parameters chosen so the equations are linear in them, which makes the system identification an ordinary least-squares problem:

```
M(q) q̈ + C(q,q̇) q̇ − G(q) + F(q̇) = B · τ_gain · τ(t − τ_delay)

M   = [[A + 2h cos q2,  Bp + h cos q2],
       [Bp + h cos q2,  D           ]]
G   = −[g1 sin q1 + g2 sin(q1+q2),  g2 sin(q1+q2)]
F_i = b_i q̇_i + cf_i · atan(100 q̇_i)      (viscous + Coulomb friction)
B   = [0, 1]ᵀ (acrobot: elbow torque) or [1, 0]ᵀ (pendubot: shoulder torque)
```

- **Fixed values:** both link lengths are 0.05 m.
- **State:** x = [q1, q2, q̇1, q̇2]. The shoulder angle q1 is measured from the downward vertical; the elbow angle q2 is relative to link 1.
- **Simulated robot:** uses this model exactly, including the sharp atan(100 q̇) friction.
- **Optimiser's version:** uses a smooth tanh(q̇ / `ceps`) friction instead (see [Tuning tips](#tuning-tips)).

### 1. Offline swing-up plan (`trajopt.py`)

| Setting | Acrobot | Pendubot |
|---|---|---|
| Horizon | 4.0 s, 400 knots at dt = 10 ms | same |
| Integrator | RK4 with closed-form Jacobians | same |
| Solver | diffsqp SQP with the bocqp ADMM QP solver (100 ADMM iterations) | same |
| SQP iterations | 400 | 300 |
| Batch | 8 initial guesses, half going to +π and half to −π; the best is kept | same |
| Torque bound | ±0.1 Nm | ±0.07 Nm |
| Velocity bounds | ±15 rad/s | ±18 rad/s |
| Joint angles | unbounded (the joints spin freely) | same |
| Running cost | velocities 3e-3, torque 1e-2 (torque normalised by the bound) | velocities 1e-3, torque 1e-2 |
| Terminal cost | 1e4 on reaching upright [π, 0, 0, 0] | same |

Without `--load`, `hw_mpc.py` plans a swing-up with these settings from the measured pose. A plan is rejected if its final error or its dynamics gap is above 0.05; try another `--seed` if that happens. Passing that check doesn't guarantee good tracking.

### 2. MPC (`mpc_server.py`, a separate process)

| Setting | Value (both modes) |
|---|---|
| Horizon | 40 steps × 10 ms = 0.4 s, replanned every 10 ms (plans arrive about 13 ms old) |
| Solver | 1 SQP iteration per plan (real-time iteration), no line search, 30 ADMM iterations, warm-started from the shifted previous plan |
| Model | identified parameters, RK4, Coulomb friction smoothed as tanh(v / `ceps`): `ceps` = 3 (acrobot) or 1 (pendubot) |
| Stage weights | Q = diag(10, 10, 0.1, 0.1) on tracking the reference; R = 5 on torque (normalised) |
| Plan smoothing | `R_prox` = 30, penalising torque changes from the previous plan |
| Terminal cost | 10·Q while tracking; once the horizon reaches the goal, the infinite-horizon LQR cost-to-go at the upright is added |
| Bounds | torque ±0.1 Nm, velocity ±22 rad/s |
| After the reference ends | the reference stays at upright, so the MPC keeps balancing |

### 3. 1 kHz feedback loop (`hw_mpc.py`)

| Setting | Acrobot | Pendubot |
|---|---|---|
| Control law | u = u_nom − K(x − x_nom) along the latest MPC plan | same |
| Gains | time-varying LQR along the plan: 1 ms steps for the first 80 ms, then 10 ms steps | same |
| Feedback weights | Q_fb = diag(1, 1, 0.01, 0.01), R_fb = 30 | R_fb = 3 |
| Delay compensation | the state is predicted 4 ms ahead before applying the gains | same |
| Velocity filter | first-order low-pass, 2 ms | same |
| Torque clip | ±0.15 Nm | same |
| Speed governor | on the elbow: torque that speeds it up fades out between 15 and 21 rad/s | on the shoulder: 18 to 24 rad/s |

Braking is never limited by the governor. The loop and the MPC talk over a local TCP socket (127.0.0.1:50777) using raw float64 messages.

### Safety and retries

- **Stopping:** the run stops at 29 rad/s on any joint (the robot itself faults at 30 rad/s), or if the current MPC plan is older than 80 ms.
- **Retries:**
  - **When an attempt fails:** the arm isn't up 1.5 s after the reference ends.
  - **Recovery:** the actuated joint then damps the swing down to rest (about 5 s), and the next attempt starts.
  - **Pendubot only:** it also gives up an attempt when a joint exceeds 20 rad/s, or when the tip drops below 7 cm after having been at the top.
- **Re-zeroing:** if a joint has wound up past about 2 turns, the experiment is restarted between attempts to re-zero the encoders. The robot's position limit is ±50.27 rad.
- **Ctrl-C:** stops the run safely; the torque goes to zero and the experiment stops.

## System identification

The controllers use the model parameters in these files:

| Mode | Parameter file |
|---|---|
| Acrobot | `acrobot_mpc/params_identified.yml` |
| Pendubot | `pendubot_mpc/params_pendubot.yml`, starting from the acrobot fit (`pendubot_mpc/params_identified.yml` is a copy of the acrobot file) |

The current files match the robot they were measured on. Redo the identification when you use a different robot or change its hardware. Identify the acrobot first: the pendubot fit starts from the acrobot's parameters.

The parameters are those of the [model](#model) above:
- inertias (`A`, `Bp`, `D`, `h`)
- gravity (`g1`, `g2`)
- viscous friction (`b1`, `b2`)
- Coulomb friction (`cf1`, `cf2`)
- the actuation delay (`tau_delay`)
- the torque gain, delivered over commanded torque (`tau_gain`)

**How the fit works** (`sysid_fit.py`):
- **Accelerations:** velocities are low-passed with a zero-phase Butterworth filter (cutoffs from 10 Hz up are tried) and differentiated.
- **Equations:** each sample gives two equations, one per joint: the passive joint's must equal zero, and the actuated joint's must equal the delayed torque.
- **Solver:** bounded least squares, with all parameters ≥ 0.
- **Validation:** 0.25 s open-loop simulations with the logged torque, on held-out files.

### 1. Record data on the robot

Run these from `acrobot_mpc/` (the robot runs in Acrobot mode) or from `pendubot_mpc/` (Pendubot mode). Each one logs positions, velocities, and commanded and measured torques at 1 kHz into `data/`. During excitation the torque is clipped to ±0.12 Nm, and it is cut to zero above 25 rad/s (`--v_stop`).

```bash
# Free swings: move to a start pose, release with zero torque, record
uv run sysid_collect.py free --q0 1 0 --out data/free_1.npz
uv run sysid_collect.py free --q0 1 1.5 --out data/free_2.npz
uv run sysid_collect.py free --q0 0 2 --out data/free_3.npz
uv run sysid_collect.py free --q0 -1.5 -1 --out data/free_4.npz
uv run sysid_collect.py free --q0 2 0 --out data/free_5.npz

# Torque excitation: a multisine torque on the actuated joint (0.4-7.7 Hz)
uv run sysid_collect.py excite --amp 0.08 --T 15 --seed 1 --out data/excite_1.npz
uv run sysid_collect.py excite --amp 0.10 --T 15 --seed 2 --out data/excite_2.npz
uv run sysid_collect.py excite --amp 0.05 --T 15 --seed 3 --out data/excite_3.npz
uv run sysid_collect.py excite --amp 0.08 --T 15 --seed 4 --out data/excite_4.npz

# Rest: hanging still with zero torque, to measure sensor noise
uv run sysid_collect.py rest --T 5 --out data/rest_1.npz
```

The excitation can't reach the high speeds of a swing-up. A few swing-up logs from `hw_mpc.py` (for example `hw_run1.npz`) fill that gap and noticeably improve the friction fit.

### 2. Fit the parameters

**Acrobot** (from `acrobot_mpc/`):

```bash
uv run sysid_fit.py --delay 4 --val free_5 excite_4 --extra hw_run1.npz hw_run2.npz
```

- **What it fits:** every `data/free_*.npz` and `data/excite_*.npz` file, plus any swing-up logs you pass with `--extra` (by default, none).
- **How it's checked:** the files named in `--val` are held out. The script reports the error of 0.25 s open-loop simulations on them, for the new parameters and for the current `params_identified.yml`.
- **Saving:** add `--save` to overwrite `params_identified.yml`. Only do this if the new parameters predict better than the current ones.

**Pendubot** (from `pendubot_mpc/`, after copying the acrobot's `params_identified.yml` into this folder):

```bash
uv run sysid_fit.py --val excite_2 free_2 --extra hw_run1.npz
```

This compares two fits, each scored on the held-out files:
- **`friction`:** inertia and gravity stay at the acrobot values; only friction and the shoulder torque gain are refit.
- **`full`:** all parameters are refit.

`--save friction` or `--save full` writes `params_pendubot.yml`.

### 3. Set the delay and torque gain by hand

The fits don't estimate the delay or the torque gain; `--save` writes `tau_gain: 1.0`. Measure both from an excitation log by comparing the motor's measured torque with the commanded torque:

```bash
uv run python -c "
import numpy as np
d = np.load('data/excite_1.npz')['data']   # t, q1, q2, dq1, dq2, tau_cmd, tau_meas1, tau_meas2
col = 7                                    # 7 = elbow (acrobot), 6 = shoulder (pendubot)
c, m = d[:, 5], d[:, col]
fit = lambda k: np.dot(c[:len(c)-k], m[k:]) / np.dot(c[:len(c)-k], c[:len(c)-k])
err = [np.mean((m[k:] - fit(k) * c[:len(c)-k])**2) for k in range(20)]
k = int(np.argmin(err)); print(f'delay {k} ms, torque gain {fit(k):.3f}')
"
```

Then edit `tau_delay` (in seconds) and `tau_gain` in the parameter file.

Treat the motor's torque reading as a starting point, and check the gain against the open-loop rollout error too. On the original robot:
- **Elbow (acrobot):** 4 ms and a gain of about 0.96. The file uses 0.955, which an energy fit of swing-up logs also found.
- **Shoulder (pendubot):** the reading matched the command (5 ms, gain about 1.0), but open-loop rollouts on swing-up logs fit much better with a gain of 0.8. `params_pendubot.yml` uses 0.8 and 4 ms.

### 4. Check the shoulder friction (acrobot)

The fit tends to underestimate the passive shoulder's Coulomb friction (`cf1`). `energy_fit.py` refits friction from the energy balance of swing-up logs:

```bash
uv run energy_fit.py hw_run1.npz hw_run2.npz
```

On the original robot, this together with open-loop rollout error on swing-up logs put `cf1` at 2 mNm. For the pendubot, the shoulder's `cf1` was raised to 3 mNm the same way.

### 5. Sensor noise and a final check

- **Sensor noise:** the velocity noise is the standard deviation of `dq1` and `dq2` in the rest log (columns 3 and 4). The simulated robot uses it through `--sim_noise` (default 0.06 / 0.27 rad/s).
- **Final check:** before using new parameters on the robot, run `uv run hw_mpc.py --sim` with them to check that the controller still swings up in simulation.

## Tuning tips

The defaults in each `hw_mpc.py` are the best settings found so far on the robot. These are the things that mattered most.

**What makes the swing-up work**

- **Use the identified model, not the nominal one.** The robot has a 4 ms actuation delay. Its motors deliver less torque than commanded (0.955× on the elbow, 0.8× on the shoulder). Coulomb friction is about 2–3 mNm per joint, which is large next to the 0.15 Nm torque limit.
- **Compensate the delay.** The 1 kHz loop predicts the state 4 ms ahead before applying its feedback gains.
- **Keep the MPC cheap and let the fast loop do the tracking.** The MPC runs one SQP iteration per plan, warm-started from the previous plan, in its own process with `OMP_NUM_THREADS=1`. Its plans arrive about 13 ms old, and the 1 kHz LQR loop covers that gap.
- **Plan well below the 30 rad/s hardware limit.** The swing-ups are planned at 15–18 rad/s (`--vel_max`). A governor fades out any torque that would speed a joint up further near the limit (braking is never limited).
- **Smooth the torque.** `--R_prox` penalises changes from one plan to the next.
- **Filter the velocity lightly.** Use a 2 ms filter (`--vfilt 0.002`); 5 ms made things worse.

**Settings that are easy to get wrong**

- **Friction smoothing (`--ceps`) goes in opposite directions in the two modes.**
  - Acrobot: use `ceps=3`. With `ceps=1`, the smoothed friction acts like heavy damping on the light actuated elbow, the upright looks almost uncontrollable to the model, and the LQR gains get the wrong sign.
  - Pendubot: use `ceps≤1`. The passive elbow's stiction has to be modelled sharply.
- **Keep the upright terminal cost on (`--term_mpc 1`).** Large terminal weights are only safe with `ceps≥3`.
- **Don't use `--mirror`.** The robot isn't mirror-symmetric, so mirrored swing-ups fail.
- **Don't call `client.get_torque()` in the control loop.** When the measured torque reaches 0.15 Nm it raises an exception, and the client then sleeps for 2 s, which freezes the loop.

**Tried on the pendubot and made it worse:** catch mode (jumping the reference straight to the goal), higher torque weights (`--R 20`, `--R_fb` 10–30), a 5 ms velocity filter, `--ceps 0.5`, and references that keep the elbow straight or arrive early.

**Open problems at the top**

- **Acrobot:** a 6–8 Hz elbow oscillation builds up at the top and trips the speed guard. The simulator doesn't reproduce it, so the next step is to measure how the elbow responds near upright and fix the model.
- **Pendubot:** it balances when it arrives with the elbow straight. It fails when it arrives slightly bent with the elbow stuck by friction; the elbow then breaks free with a velocity spike and tips it over. `--elbow_fc` (the elbow motor cancels the elbow's friction, so the robot runs as a full double pendulum) hasn't been tested on the robot yet.

## Other scripts

All are run with `uv run <script> --help` from inside a controller folder.

| Script | Purpose |
|---|---|
| `trajopt.py` | Plan a swing-up offline and save it as `.npz` |
| `sim_mpc.py` | Offline (not real-time) closed-loop simulation, handy for tuning and plots |
| `sysid_collect.py` | Record system-identification data on the robot (free swings, torque excitation, rest) |
| `sysid_fit.py` | Fit the model parameters to that data |
| `energy_fit.py` | Fit friction and torque gain from the energy balance of swing-up logs (acrobot only) |
| `model.py`, `plant.py`, `ocp.py`, `mpc.py`, `feedback.py` | Shared model, optimisation problem, MPC and feedback code |
