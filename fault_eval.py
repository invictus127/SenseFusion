"""How well are faults detected, and what does a fault cost?  python fault_eval.py   (numpy only, ~20 s)
Runs the same health + fusion logic as server.py (quarantine, trust re-earn on restore, self-check cap).
Writes results/fault_eval.json."""
import json, os
import numpy as np
from sensefusion.simulator import sample, MEANS, SDS, LO, HI, SENSORS
from sensefusion.bayes import BayesFusion
from sensefusion.health import SensorHealth, QUARANTINE, NOISY_TRUST_CAP

N = len(SENSORS)
def truth_at(t): return [0, 1, 2, 3][(t // 40) % 4]


def run(T, seed, fault=None):
    """fault = (sensor, kind, t0, t1); kind in off | deg | stuck | glitch. Yields one dict per tick."""
    rng, bf = np.random.default_rng(seed), BayesFusion()
    hl = [SensorHealth(SENSORS[i], LO[i], HI[i], ref=(MEANS[:, i], SDS[i])) for i in range(N)]
    quar, frozen = [False] * N, None
    for t in range(T):
        on = fault is not None and fault[2] <= t < fault[3]
        nm = np.ones(N)
        if on and fault[1] == "deg": nm[fault[0]] = 4
        x = sample(truth_at(t), rng, nm); raw = x.copy()
        if on:
            i, kind = fault[0], fault[1]
            if kind == "off": raw[i] = np.nan
            if kind == "stuck": frozen = x[i] if frozen is None else frozen; raw[i] = frozen
            if kind == "glitch": raw[i] = HI[i] * 1.3
        else: frozen = None
        for i in range(N): hl[i].update(raw[i])
        q = [hl[i].status(bf.rel[i]) in QUARANTINE for i in range(N)]
        for i in range(N):
            if quar[i] and not q[i]: bf.on_restore(i)
        quar = q
        belief, recon = bf.step(np.where(q, np.nan, raw))
        for i in range(N):
            if hl[i].noisy(): bf.rel[i] = min(bf.rel[i], NOISY_TRUST_CAP)
        yield dict(t=t, truth=truth_at(t), x=x, belief=belief, recon=recon, status=[hl[i].status(bf.rel[i]) for i in range(N)])


res = {}
fa = n = acc = 0
for seed in range(10):
    for d in run(2000, seed):
        if d["t"] < 20: continue
        n += N; fa += sum(s != "healthy" for s in d["status"]); acc += d["belief"].argmax() == d["truth"]
res["healthy"] = {"false_alarm_rate": fa / n, "state_accuracy": acc / (n / N)}
print(f"No fault, {n // N} ticks x {N} sensors: false alarms {fa}/{n} ({fa / n:.2%}), state accuracy {acc / (n / N):.1%}\n")

print("Silent degradation (noise x4 from t=100, system is not told): ticks until the sensor is flagged 'degraded'")
res["degraded_detection"] = {}
for i, s in enumerate(SENSORS):
    lat = []
    for seed in range(30):
        for d in run(400, seed, (i, "deg", 100, 400)):
            if d["t"] >= 100 and d["status"][i] == "degraded": lat.append(d["t"] - 100); break
    res["degraded_detection"][s] = {"detected": len(lat), "of": 30, "median_ticks": float(np.median(lat)) if lat else None}
    print(f"  {s:<12} detected {len(lat):>2}/30, median {np.median(lat):.0f} ticks" if lat else f"  {s:<12} detected  0/30")

print("\nState accuracy while one sensor is faulty (sensor 'vibration', t>=100; no fault = " f"{res['healthy']['state_accuracy']:.1%})")
res["state_accuracy_under_fault"] = {}
vi = SENSORS.index("vibration")
for kind in ("off", "deg", "stuck", "glitch"):
    a = [d["belief"].argmax() == d["truth"] for seed in range(20) for d in run(400, seed, (vi, kind, 60, 400)) if d["t"] >= 100]
    res["state_accuracy_under_fault"][kind] = float(np.mean(a)); print(f"  {kind:<7} {np.mean(a):.1%}")

print("\nBand check at restore: sensor offline t=60..110, truth changes at t=80; does the 90% band contain the true reading at t=109?")
res["restore_coverage"] = {}
for i, s in enumerate(SENSORS):
    h = w = m = 0
    for seed in range(200):
        for d in run(110, seed, (i, "off", 60, 110)):
            if d["t"] == 109 and i in d["recon"]: mu, sd = d["recon"][i]; m += 1; h += abs(d["x"][i] - mu) <= 1.645 * sd; w += 1.645 * sd
    res["restore_coverage"][s] = {"coverage": h / m, "mean_halfwidth": w / m}; print(f"  {s:<12} {h / m:.1%}  (half-width {w / m:.2f})")
os.makedirs("results", exist_ok=True); json.dump(res, open("results/fault_eval.json", "w"), indent=1)
