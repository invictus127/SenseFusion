"""Benchmark the four reconstruction models from the brief on both real datasets.   python benchmark.py
Protocol: hide known readings, reconstruct, compare with the truth. Writes results/benchmark.json."""
import json
import numpy as np
from sensefusion.realdata import load_machine, load_temperature
from sensefusion.imputers import build
from temporal import find_faults

PS, Z, rng = [.1, .3, .5], 1.645, np.random.default_rng(0)


def metrics(est, tr, sd=None):
    e = est - tr
    out = dict(mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))), r2=float(1 - np.sum(e ** 2) / np.sum((tr - tr.mean()) ** 2)))
    if sd is not None: out["cov"] = float(np.mean(np.abs(e) <= Z * sd))
    return out


def machine():
    d = load_machine(); Xtr, ytr, Xte = d["Xtr"], d["ytr"], d["Xte"]
    M = build(Xtr, ytr); res = {"cols": d["cols"], "n_test": len(Xte), "p": {}, "per_sensor": {}}
    for p in PS:
        mask = rng.random(Xte.shape) < p
        mask[np.arange(len(Xte)), rng.integers(0, Xte.shape[1], len(Xte))] = False   # keep >=1 sensor per row
        obs = np.where(mask, np.nan, Xte); res["p"][str(p)] = {}
        for n, f in M.items():
            est, sd = f(obs); res["p"][str(p)][n] = metrics(est[mask], Xte[mask], None if sd is None else sd[mask])
    for j, c in enumerate(d["cols"]):                                              # one sensor missing at a time
        obs = Xte.copy(); obs[:, j] = np.nan; res["per_sensor"][c] = {}
        for n, f in M.items():
            est, _ = f(obs); res["per_sensor"][c][n] = float(np.sqrt(np.mean((est[:, j] - Xte[:, j]) ** 2)))
    return res


def temporal(K=3):
    t, v = load_temperature(); s, _ = find_faults(t, v)
    idx = ((t - t[0]) / 300).round().astype(int); g = np.full(idx.max() + 1, np.nan); g[idx] = v; g[idx[s]] = np.nan
    ok = ~np.isnan(g); W, T0 = [], []
    for i in range(K, len(g) - K):                      # windows of 2K+1 consecutive clean readings
        if ok[i - K:i + K + 1].all(): W.append(g[i - K:i + K + 1]); T0.append(i)
    W, T0 = np.array(W), np.array(T0); h = ((T0 * 300 + t[0]) % 86400) / 86400 * 2 * np.pi
    F = np.c_[W, np.sin(h), np.cos(h)]; n = int(len(F) * .7)
    Ftr, Fte = F[:n], F[n:]; sub = np.random.default_rng(1).choice(len(Ftr), 6000, replace=False)
    M = build(Ftr[sub]); M.pop("Mean fill"); res = {"n_test": len(Fte), "p": {}}
    for p in PS:
        mask = rng.random((len(Fte), 2 * K + 1)) < p; mask[:, K] = True               # centre reading always missing
        obs = Fte.copy(); obs[:, :2 * K + 1][mask] = np.nan; truth = Fte[:, K]; res["p"][str(p)] = {}
        def interp(o):
            out = np.empty(len(o))
            for r in range(len(o)):
                w = o[r, :2 * K + 1]; a = ~np.isnan(w)
                out[r] = np.interp(K, np.flatnonzero(a), w[a]) if a.any() else Ftr[:, K].mean()
            return out
        res["p"][str(p)]["Linear interpolation"] = metrics(interp(obs), truth)
        for nme, f in M.items(): res["p"][str(p)][nme] = metrics(f(obs)[0][:, K], truth)
    return res


if __name__ == "__main__":
    out = {"machine": machine(), "temporal": temporal()}
    import os; os.makedirs("results", exist_ok=True); json.dump(out, open("results/benchmark.json", "w"), indent=1)
    for k, title in [("machine", "MACHINE FAILURE DATA (9 real sensors; units = standardized)"), ("temporal", "TEMPERATURE SERIES (real; gap in a 7-step window; units = degC)")]:
        print("\n" + title)
        for p, r in out[k]["p"].items():
            print(f" missing {int(float(p)*100)}%:", *[f"{n} rmse {m['rmse']:.2f} r2 {m['r2']:.2f}" + (f" cov {m['cov']:.0%}" if "cov" in m else "") + " |" for n, m in r.items()])
    print("\nPER-SENSOR (one sensor missing, rmse):")
    for c, r in out["machine"]["per_sensor"].items(): print(f" {c:<12}", *[f"{n[:8]} {x:.2f}" for n, x in r.items()])
