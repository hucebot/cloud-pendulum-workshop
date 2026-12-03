"""Record the hanging pendulum at rest with zero torque to measure sensor noise.

    uv run measure_noise.py
"""

import time

import numpy as np
from cloud_pendulum_local import Client

client = Client()
client.start_experiment(experiment_type="Acrobot")
try:
    client.set_torque(0.0)
    time.sleep(1.0)
    rows = []
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0:
        q = client.get_position()
        v = client.get_velocity()
        client.set_torque(0.0)
        rows.append([time.perf_counter() - t0, *q, *v])
        time.sleep(0.001)
finally:
    client.set_torque(0.0)
    client.stop_experiment()

d = np.array(rows)
np.save("noise_rest.npy", d)
print(f"{len(d)} samples")
print("position mean", d[:, 1:3].mean(0).round(5), "std", d[:, 1:3].std(0).round(5))
print("velocity mean", d[:, 3:5].mean(0).round(4), "std", d[:, 3:5].std(0).round(4))
