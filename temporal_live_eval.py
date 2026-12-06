"""Does the live temporal correction help, and are its bands honest?   python temporal_live_eval.py
Streams the simulator through the real Engine, blacks one sensor out for h ticks, and scores the estimate at the end of
the outage against the reading the sensor WOULD have given. Errors are in units of that sensor's noise sd, so sensors
can be pooled. Run with independent noise (rho=0, the default stream) and with AR(1) noise (rho=.8, a stream with memory),
with and without the temporal correction."""
import json, sys
import numpy as np
from sensefusion.engine import Engine
from sensefusion.simulator import sample, sample_ar, SDS

HORIZONS = (1, 3, 10, 30)


def outage_eval(rho, temporal, h, ticks=14000, seed=0, nets=()):
    rng = np.random.default_rng(seed); e = Engine(nets=list(nets))
    if not temporal:
        for tc in e.tc: tc.adjust = lambda mu, sd: (mu, sd, 0.0)
    state, eps, err, hit, wid, un, ev, t = 0, np.zeros(len(SDS)), [], [], [], 0, 0, 0
    while t < ticks:
        j, plan = ev % len(SDS), 25 + h; ev += 1
        for k in range(plan):
            t += 1
            if rng.random() > .97: state = rng.choice(4, p=[.5, .2, .2, .1])
            x, eps = sample_ar(state, rng, eps, rho) if rho else (sample(state, rng), eps)
            raw = x.copy()
            if k >= 25: raw[j] = np.nan
            m = e.step(raw)
            if k == plan - 1 and t > 600:                     # end of the outage, after the history has had time to build up
                s = m["sensors"][j]
                if s["source"] == "inferred":
                    err.append((s["value"] - x[j]) / SDS[j]); hit.append(s["lo"] <= x[j] <= s["hi"]); wid.append((s["hi"] - s["lo"]) / 2 / SDS[j])
                else: un += 1
    err = np.array(err)
    return {"n": len(err), "unavailable": un, "rmse": float(np.sqrt((err ** 2).mean())), "coverage": float(np.mean(hit)), "half_width": float(np.mean(wid))}


if __name__ == "__main__":
    out = {}
    print(f"{'noise':>6} {'outage':>7} {'temporal':>9} {'n':>5} {'unavail':>8} {'RMSE (sd)':>10} {'90% cover':>10} {'half-width':>11}")
    for rho in (0.0, .8):
        for h in HORIZONS:
            for temporal in (False, True):
                r = outage_eval(rho, temporal, h); out[f"rho{rho}_h{h}_{'on' if temporal else 'off'}"] = r
                print(f"{'iid' if not rho else 'AR.8':>6} {h:>5}t {'on' if temporal else 'off':>9} {r['n']:>5} {r['unavailable']:>8} {r['rmse']:>10.3f} {r['coverage']:>10.1%} {r['half_width']:>11.2f}")
    json.dump(out, open("results/temporal_live.json", "w"), indent=1)
