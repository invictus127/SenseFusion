"""Simulated machine room: hidden state drives four noisy sensors.
Swap this file for real data (ESP32 / dataset) later; keep the same shapes."""
import numpy as np

STATES = ["Normal", "Overload", "Bearing wear", "Cooling fault"]
SENSORS = ["temperature", "vibration", "power", "humidity", "acoustic"]
UNITS = ["degC", "mm/s", "kW", "%RH", "dB"]
# rows = states, cols = sensors. Marginal ranges follow data/machine_monitor_synthetic.csv
# (Temperature ~70, Vibration ~50, Power ~10, Humidity ~30). The coupling between sensors is an ASSUMPTION:
# that dataset is independent noise (see audit_data.py). Humidity is deliberately uninformative.
MEANS = np.array([[70, 50, 10, 30, 65], [82, 55, 15, 30, 78], [76, 63, 11, 30, 84], [100, 51, 10.5, 30, 66]], float)
SDS = np.array([5, 2.5, 1, 5, 3], float)
LO = np.array([35, 35, 3, 14, 50.])
HI = np.array([115, 70, 19, 47, 95.])
NORM_MU = MEANS.mean(0)
NORM_SD = MEANS.std(0) + SDS


def sample(state, rng, noise_mult=None):
    """One reading of all sensors. noise_mult (len 5) simulates silent degradation."""
    nm = np.ones(len(SDS)) if noise_mult is None else np.asarray(noise_mult, float)
    return np.clip(MEANS[state] + rng.normal(size=len(SDS)) * SDS * nm, LO, HI)


def sample_ar(state, rng, eps, rho, noise_mult=None):
    """Like sample() but the noise is AR(1) with coefficient rho (real sensors have memory). eps is the previous
    unit-variance noise vector; returns (reading, new eps). rho = 0 gives independent noise, same as sample()."""
    nm = np.ones(len(SDS)) if noise_mult is None else np.asarray(noise_mult, float)
    eps = rho * eps + np.sqrt(1 - rho ** 2) * rng.normal(size=len(SDS))
    return np.clip(MEANS[state] + eps * SDS * nm, LO, HI), eps


def make_dataset(n, seed=0, stay=0.97):
    """Sticky state sequence -> (X[n,5], y[n])."""
    rng = np.random.default_rng(seed)
    y = np.empty(n, int)
    s = 0
    for t in range(n):
        if rng.random() > stay:
            s = rng.choice(4, p=[.5, .2, .2, .1])
        y[t] = s
    X = np.stack([sample(s, rng) for s in y])
    return X, y
