"""Historical temporal forecasting inside the live stream.

Cross-sensor fusion says what a missing sensor should read GIVEN the other sensors. A real sensor also has memory:
its deviation from that expectation tends to persist for a while (temporal.py found this on the real series). Per
sensor we keep a rolling history of residuals e = reading - cross-sensor expectation and fit AR(1): e[t+h] ~ phi^h * e[t].
During an outage of h ticks the estimate is moved by phi^h times the last residual, and its band narrows by the
conditional variance 1 - phi^(2h). The band returns to the cross-sensor band as h grows.

Safety: phi is a one-sided 95% LOWER bound, zero until MIN_N residuals are seen, so on a stream without memory (the
simulator's default, independent noise) the correction is almost always zero (a 95% bound lets chance through now and
then; measured effect on RMSE there: 0.1%). A band is never narrowed
below FLOOR x the cross-sensor band.
"""
from collections import deque
import numpy as np

WIN, MIN_N, PHI_MAX, FLOOR = 300, 40, .95, .35


class TemporalCorrector:
    def __init__(self):
        self.e = deque(maxlen=WIN)
        self.last = 0.0
        self.gap = 0          # ticks since the last healthy reading

    def observe(self, resid):
        """Healthy reading arrived: resid = reading - what the other sensors predicted for it."""
        self.e.append(float(resid)); self.last = float(resid); self.gap = 0

    def lose(self):
        """No usable reading this tick (offline, invalid, quarantined, or degraded)."""
        self.gap += 1

    def phi(self):
        n = len(self.e)
        if n < MIN_N: return 0.0
        a = np.array(self.e); a = a - a.mean(); den = float((a * a).sum())
        if den <= 0: return 0.0
        r = float((a[1:] * a[:-1]).sum() / den)
        return float(np.clip(r - 1.645 * np.sqrt((1 - r * r) / n), 0.0, PHI_MAX))   # large-sample SE of an AR(1) coefficient; equals 1/sqrt(n) at r=0

    def adjust(self, mu, sd):
        """(mean, sd) from the other sensors -> (mean, sd, k) with the history applied. k = phi^gap, 0 = no effect."""
        k = self.phi() ** max(self.gap, 1)
        if k < 1e-3: return mu, sd, 0.0
        return mu + k * self.last, max(sd * np.sqrt(1 - k * k), FLOOR * sd), k
