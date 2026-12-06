"""Are the uncertainty bands honest?  python calibration.py   (numpy only, ~5 s)

A band that claims 80% should contain the true reading 80% of the time, at EVERY level, not just 90%.
Also reports reconstruction error per sensor in standardized units (RMSE / sensor spread), because evaluate.py pools
degC, mm/s, kW, %RH and dB into one RMSE. Caveat: the simulator is generated from the same Gaussians the model
assumes, so this proves the maths is consistent, not that real machines behave like the simulator.
Writes results/calibration.json."""
import json, os
import numpy as np
from sensefusion.simulator import make_dataset, MEANS, SDS, SENSORS
from sensefusion.bayes import BayesFusion, BASE

LEVELS = {.5: .6745, .8: 1.2816, .9: 1.6449, .95: 1.96}   # central interval -> z
SPREAD = np.sqrt(MEANS.var(0) + SDS ** 2)                # marginal sd of each sensor
X, y = make_dataset(6000, seed=7)
rng = np.random.default_rng(1)
out = {"levels": {}, "per_sensor": {}}
hits = {k: {l: [] for l in LEVELS} for k in (1, 2, 3)}
per = {i: {"hit": [], "se": [], "w": []} for i in range(len(SENSORS))}
for r in range(len(X)):
    k = int(rng.integers(1, 4)); miss = rng.choice(len(SENSORS), k, replace=False)
    o = X[r].copy(); o[miss] = np.nan
    p = BayesFusion.posterior(o, BASE, np.ones(len(SENSORS)))
    for i in miss:
        mu, sd = BayesFusion.predict(p, i); e = abs(X[r, i] - mu)
        for l, z in LEVELS.items(): hits[k][l].append(e <= z * sd)
        per[i]["hit"].append(e <= 1.6449 * sd); per[i]["se"].append((e / SPREAD[i]) ** 2); per[i]["w"].append(1.6449 * sd / SPREAD[i])

print("Observed coverage of the true value, by band level and number of sensors missing")
print(f"{'claimed':>8} " + " ".join(f"{k} missing".rjust(10) for k in hits))
for l in LEVELS:
    row = [np.mean(hits[k][l]) for k in hits]; out["levels"][str(l)] = dict(zip(map(str, hits), map(float, row)))
    print(f"{l:>8.0%} " + " ".join(f"{v:>10.1%}" for v in row))
print(f"\n{'sensor':<12} {'90% coverage':>13} {'std. RMSE':>10} {'band half-width / sd':>21}   (1.00 RMSE = no better than the sensor's average)")
for i, s in enumerate(SENSORS):
    c, rm, w = np.mean(per[i]["hit"]), np.sqrt(np.mean(per[i]["se"])), np.mean(per[i]["w"])
    out["per_sensor"][s] = {"coverage90": float(c), "std_rmse": float(rm), "band_halfwidth_over_sd": float(w)}
    print(f"{s:<12} {c:>13.1%} {rm:>10.2f} {w:>21.2f}")
print("\nHumidity is independent of the machine state in the simulator, so it cannot be reconstructed (RMSE ~ 1.0): the band stays wide, which is the honest answer.")
os.makedirs("results", exist_ok=True); json.dump(out, open("results/calibration.json", "w"), indent=1)
