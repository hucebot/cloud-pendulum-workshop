# Pendubot swing-up with MPC on a local double pendulum

This controller swings a double pendulum up from hanging and balances it upright, using **only the shoulder motor**. The elbow is **passive**: its motor gets zero torque and zero gains, so the arm is a pendubot.

The swing-up uses the model predictive controller (MPC) of the IJCAI 2026 AI Olympics winning team (`../02_Winning_Team_IJCAI_2026_AI_Olympics`). It is adapted to a local rig driven by `cloud_pendulum_local`, and adds a balancer that works when the elbow joint has noticeable dry friction.

## Files

| File | Contents |
| --- | --- |
| `pendubot_swingup.ipynb` | Notebook: simulation with an animation, then the hardware run, plots and CSV export |
| `pendubot_swingup.py` | Controller (`PendubotSwingUp`), stick-slip simulator, hardware runner, `summarize`, `plot`, `save` |
| `dp_spin.py` | Double-pendulum model: parameters (`DPParams`), mass matrix, Coriolis/gravity/friction terms, and `fit_params` to identify the parameters from a recording. It also contains a fully actuated controller, which this folder doesn't use. |
| `pendubot.urdf` | Link geometry for the MPC. Its masses and inertias are replaced by `DPParams` at run time. |
| `pendubot_swingup_hardware.csv` | An example of a successful hardware run (columns `time, pos1, pos2, vel1, vel2, tau1, tau1_meas, tau2_meas`) |

## Requirements

- A double pendulum with two motors, driven through `cloud_pendulum_local`. With two motors connected, the driver selects the double-pendulum configuration automatically.
- A Python environment with:
  - `ssqp` (provides `ssqpy`, the MPC solver)
  - `cloud_pendulum_local`
  - `numpy`, `scipy`, `matplotlib`, `ipykernel`
- In Jupyter, select the kernel of that environment. The kernel name saved in the notebook may not exist on your machine.

## How to run

1. **Fit your rig's parameters** (next section). The defaults in `DPParams` belong to the rig this was developed on and will be wrong for another rig.
2. **Let both links hang still.** The driver zeroes the encoders at the start of each run, so the hanging pose must be the start.
3. **Run the simulation cell.** Check that the controller swings up and balances on your parameters.
4. **Set `RUN_HARDWARE = True`** in the last cell and run it. The notebook may have been saved with `RUN_HARDWARE = True`, in which case running all cells starts the robot.
5. **Keep clear of the arm.** It passes the bottom at up to about 20 rad/s.

The hardware run prints a summary: when the arm first reached upright, how long it stayed, and the motors' measured torques. It also plots the run and saves it as `pendubot_swingup_hardware.csv`. If a run doesn't catch, let the arm settle and run the hardware cell again.

## Fitting your rig's parameters

The equations of motion are linear in nine base parameters, so they can be fitted by least squares.

1. Record a run in which both joints move a lot, for example with the system-identification tutorial in `04_Dynamics_and_Control/03_SysID_of_Double_Pendulum`. Its hardware cell saves a CSV with columns `time, pos1, pos2, vel1, vel2, tau1, tau2`.
2. Fit and use the parameters:

   ```python
   from dp_spin import fit_params
   params = fit_params("path/to/your_recording.csv")   # prints the fit quality (R²)
   controller = PendubotSwingUp(params=params)
   ```

3. Look for an R² of at least about 0.9 for both joints. Lower values usually mean the recording didn't excite the arm enough.

Check that the recording comes from your own rig. Example data shipped with a tutorial gives another rig's parameters.

Angles are measured from hanging, with q2 relative to link 1; upright is q = (π, 0).

| Parameter | Meaning | Default (development rig) |
| --- | --- | --- |
| `Ia` | link-1 inertia about the shoulder + m2·l1² | 5.992e-4 kg·m² |
| `I2` | link-2 inertia about the elbow | 1.691e-4 kg·m² |
| `p` | m2·l1·r2 (coupling between the links) | 1.543e-4 kg·m² |
| `g1` | m1·r1 + m2·l1 | 1.2068e-2 kg·m |
| `g2` | m2·r2 | 3.2265e-3 kg·m |
| `b1`, `fc1` | shoulder viscous and dry friction | 7.5e-5 N·m·s/rad, 2.638e-3 N·m |
| `b2`, `fc2` | elbow viscous and dry friction | 6.80e-4 N·m·s/rad, 3.161e-3 N·m |

## Changes compared with the IJCAI controller

The original is `../02_Winning_Team_IJCAI_2026_AI_Olympics/pendubot_mpc.ipynb`. Its costs, horizon (20 steps of 10 ms) and solver settings are unchanged.

1. **Fitted dynamics instead of the URDF values.** `ssqp_dynamic_parameters()` turns `DPParams` into the per-link format of `ssqpy`, and `setAllDynamicParameters()` loads them into the MPC model. The URDF values describe one particular rig. On a rig with a different arm, the MPC may not swing up at all.
2. **Torque limit 0.14 Nm instead of 0.10 Nm.** The MPC needs torque comparable to the arm's maximum gravity torque, g·(g1 + g2). That's about 0.15 Nm for the default parameters, and 0.10 Nm wasn't enough. The driver's default limit is 0.15 Nm per joint, and the driver stops the run above it.
3. **Start-up push.** The shoulder gets 0.05 Nm for the first 0.05 s. With the arm hanging exactly still, the MPC outputs zero torque and never starts.
4. **Rigid-arm balancer near upright.** Many rigs' elbow joints have enough dry friction to stick near upright. Gravity on link 2 is too weak there to overcome it, so the arm acts as one rigid, slightly bent body. The MPC assumes a freely swinging elbow, and lets the arm tip over again. The controller therefore switches to a computed-torque PD on the shoulder, bandwidth 10 rad/s, which aims the combined centre of mass straight up for the current elbow angle.
   - It switches to balancing within 0.4 rad of upright, below 6 rad/s at the shoulder and 1.5 rad/s at the elbow, with the elbow bent less than 0.3 rad.
   - It returns to the MPC beyond 0.8 rad from upright, or if the elbow bends more than 0.5 rad (the balancer would otherwise hold a folded arm).
5. **Turn guard.** After 6 net shoulder turns, the controller applies damping only. The driver's default position limit is ±50.27 rad (8 turns).
6. **Release at the end.** The hardware runner applies damping only for the last `release_before_end` seconds (default 3 s), so the arm comes down before the run ends.
7. **Pendubot-mode driver calls.**
   - The experiment starts as `"Pendubot"`, so the driver sends torque to the shoulder only.
   - Impedance gains are set with one value each, `[0.0], [0.0]`. In Pendubot mode the driver expects values for the shoulder only and sets the elbow to zero itself; two values raise an error.
8. **Measured torques in the output.** The summary, the plot and the CSV include both motors' measured torques (`tau1_meas`, `tau2_meas`), so you can check that the elbow stays passive.
9. **Auto-reload in the notebook.** `%autoreload 2` reloads `pendubot_swingup.py` after edits, so the kernel doesn't need a restart.

## How the solution was developed

1. **Ran the IJCAI MPC in simulation on a model fitted to the rig.** With the URDF values it never swung the arm up. With the fitted values and 0.14 Nm, it swung up and held (changes 1 and 2).
2. **Added the start-up push** after the MPC stayed idle in a noise-free simulation started exactly at rest (change 3).
3. **Ran it on hardware.** The arm reached the top several times but never stayed up.
4. **Found the cause: elbow stiction.** A quick test confirmed it: bend the hanging elbow slightly by hand with the motor passive. If it stays bent, the joint sticks. The simulator in `pendubot_swingup.py` was extended with stick-slip elbow friction to reproduce this.
5. **Added the rigid-arm balancer** (change 4), and the safety and driver changes (changes 5 to 7). With these, the hardware swung up and balanced.

## Settings (`PendubotSwingUp` arguments)

| Argument | Default | Meaning |
| --- | --- | --- |
| `params` | `DPParams()` | rig parameters (see above) |
| `torque_limit` | 0.14 | shoulder torque limit [Nm] |
| `horizon`, `mpc_dt` | 20, 0.01 | MPC look-ahead of 0.2 s |
| `velocity_weight` | 0.03 | MPC penalty on joint speeds |
| `start_push`, `start_push_time` | 0.05, 0.05 | start-up torque [Nm] and duration [s] |
| `balance_wn` | 10.0 | balancer bandwidth [rad/s] |
| `catch_angle`, `catch_velocity` | 0.4, 6.0 | switch to balancing below these [rad], [rad/s] |
| `fall_angle` | 0.8 | back to the MPC beyond this [rad] |
| `max_turns` | 6.0 | damping only after this many shoulder turns |

The controller runs at a 5 ms period (`dt=0.005`). `run_on_hardware(controller, tf, release_before_end)` sets the run length and the damping-only time at the end.

## Limits

- **Not every run catches.** The catch only works if the arm arrives near upright slowly. If it arrives fast, stopping it breaks the elbow loose, the elbow folds, and the arm falls. Rerun if that happens.
- **Sensitive to the model.** In simulation, the balance failed often with the elbow's dry friction halved, or the parameters off by about 10%. Fitted parameters for your own rig matter.
- **Stiction is assumed.** The balancer is designed for an elbow that sticks near upright. On a rig with a nearly frictionless elbow, the original MPC alone may balance better; compare both in simulation and on the rig.
- **Check the driver limits.** The torque, speed and position limits quoted here are the driver's defaults (`robot.json` in `cloud_pendulum_local`). If yours differ, adjust `torque_limit` and `max_turns`.
