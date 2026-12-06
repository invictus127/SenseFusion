"""AR component of the live temporal correction on the REAL temperature series (data/temperature_sensor.csv).
Only the corrector is tested here: one sensor, so the 'cross-sensor expectation' is replaced by the trailing 1-day mean.
Forecast h steps ahead from a healthy run; compare with that mean alone and with hold-last.   python temporal_real_check.py"""
import json
import numpy as np
from sensefusion.realdata import load_temperature
from sensefusion.temporal_live import TemporalCorrector

t, v = load_temperature(); STEP, DAY = 300, 288
med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826; ok = np.abs(v - med) <= 8 * mad       # drop the impossible 149.6 sentinels
res = {}
for h in (1, 6, 36):
    ea, eh, ee, hit, wd, n = [], [], [], [], [], 0
    for s in range(DAY + 400, len(v) - h, 40):
        w = slice(s - DAY - 300, s + h + 1)
        if not ok[w].all() or t[s + h] - t[s - DAY - 300] != STEP * (DAY + 300 + h): continue          # contiguous, valid stretch only
        tc = TemporalCorrector()
        for k in range(s - 300, s + 1):                                                                 # history up to s
            mu = v[k - DAY:k].mean(); tc.observe(v[k] - mu)
        for _ in range(h): tc.lose()
        mu, sd = v[s + h - DAY:s].mean() if False else v[s - DAY + 1:s + 1].mean(), v[s - DAY + 1:s + 1].std()
        m, sdd, k = tc.adjust(mu, sd)
        y = v[s + h]; ea.append(y - m); eh.append(y - v[s]); ee.append(y - mu); hit.append(abs(y - m) <= 1.645 * sdd); wd.append(1.645 * sdd); n += 1
    r = lambda e: float(np.sqrt(np.mean(np.square(e))))
    res[h] = {"n": n, "rmse_mean_only": r(ee), "rmse_hold_last": r(eh), "rmse_ar_correction": r(ea), "coverage90": float(np.mean(hit)), "half_width": float(np.mean(wd))}
    x = res[h]; print(f"h={h*5:>4} min  n={n:>5}  RMSE mean-only {x['rmse_mean_only']:.2f}  hold-last {x['rmse_hold_last']:.2f}  AR correction {x['rmse_ar_correction']:.2f}  90% band covers {x['coverage90']:.1%} (half-width {x['half_width']:.2f} C)")
json.dump(res, open("results/temporal_real.json", "w"), indent=1)
