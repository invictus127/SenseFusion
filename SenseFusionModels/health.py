"""Why did a sensor stop being trustworthy?  Pattern labels only, never root causes.

Statuses (in priority order):
  offline     no data arrived
  invalid     a reading arrived but is NaN or Infinity (not a number): rejected, never used in any calculation
  impossible  reading outside the physical range (e.g. the repeated 149.6 in the real temperature series)
  stuck       exactly the same value STUCK_N times in a row (real series: 10 x 5 min = 50 min)
  degraded    trust score is low (it keeps disagreeing with the other sensors), OR its readings scatter far more
              than its own normal spread (self-check, see below)
  healthy

The data can show the PATTERN ("flat for 85 minutes"). It cannot show the CAUSE (loose wire, dead battery,
frozen firmware), so every message says "consistent with ... inspect it" and never names a cause as fact.
"""
from collections import deque
import numpy as np

STUCK_N = 10          # identical consecutive readings before we call it stuck (matches temporal.py: >= 50 min)
DEGRADED_BELOW = .45  # trust score under this = degraded (same threshold as the dashboard)

# Self-check for sensors that no other sensor can vouch for. Trust is "agreement with the other sensors", which is
# vacuous when a sensor carries no information about them (humidity in the simulator): any value "agrees". So a
# sensor can also be given ref=(state_means, sd) and is compared with its own normal scatter: r = distance to the
# NEAREST state mean in sd units (never larger than the distance to the true state, so a healthy sensor is not
# penalised). Over NOISE_WINDOW readings sum(r^2) ~ chi-square(20) when healthy (99.999th percentile ~ 60).
NOISE_WINDOW = 20
NOISE_LIMIT = 60.0
NOISY_TRUST_CAP = .3  # a sensor failing the self-check cannot be trusted more than this
STABLE_BELOW = 30.0   # sum of squared distances still counted as normal scatter (expected ~20 for a healthy sensor)

# Quarantined sensors are NOT fed to the fusion: their value is shown as inferred, not measured.
QUARANTINE = {"offline", "invalid", "impossible", "stuck"}


class SensorHealth:
    """One instance per sensor. Call update() once per tick with the raw reading (NaN = nothing arrived)."""

    def __init__(self, name, lo, hi, ref=None):
        """ref = (state_means, sd) is optional. Without it the self-check is off and behaviour is unchanged."""
        self.name, self.lo, self.hi = name, lo, hi
        self.ref = None if ref is None else (np.asarray(ref[0], float), float(ref[1]))
        self.res = deque(maxlen=NOISE_WINDOW)  # recent squared distances to the nearest normal state
        self.last = np.nan
        self.run = 0        # consecutive identical readings
        self.bad_run = 0    # consecutive impossible readings
        self.gap = 0        # consecutive missing readings
        self.inv = 0        # consecutive NaN / Infinity readings

    def update(self, x, invalid=False):
        """x = reading (NaN = nothing arrived). invalid=True means a NaN that was REPORTED by the sensor, not a gap."""
        if invalid or np.isinf(x):
            self.inv += 1; self.gap = 0; self.run = 0; self.bad_run = 0; self.last = np.nan; self.res.clear()
            return
        self.inv = 0
        if np.isnan(x):
            self.gap += 1; self.run = 0; self.bad_run = 0; self.last = np.nan; self.res.clear()
            return
        self.gap = 0
        self.bad_run = self.bad_run + 1 if (x < self.lo or x > self.hi) else 0
        if self.ref is not None and not self.bad_run:
            self.res.append(float(np.min(np.abs(x - self.ref[0])) / self.ref[1]) ** 2)
        self.run = self.run + 1 if x == self.last else 1
        self.last = x

    def noisy(self):
        """True when the last NOISE_WINDOW readings scatter far more than this sensor's normal spread."""
        return self.ref is not None and len(self.res) == NOISE_WINDOW and sum(self.res) > NOISE_LIMIT

    def stability(self):
        """1.0 = normal scatter, falling to 0 at the noise limit. None until a full window of valid readings exists
        (or when the self-check is off), because a short window cannot say anything about scatter."""
        if self.ref is None or len(self.res) < NOISE_WINDOW: return None
        s = sum(self.res)
        return 1.0 if s <= STABLE_BELOW else max(0.0, (NOISE_LIMIT - s) / (NOISE_LIMIT - STABLE_BELOW))

    def status(self, trust=1.0):
        if self.gap: return "offline"
        if self.inv: return "invalid"
        if self.bad_run: return "impossible"
        if self.run >= STUCK_N: return "stuck"
        if trust < DEGRADED_BELOW or self.noisy(): return "degraded"
        return "healthy"

    def pattern(self, trust=1.0, unit=""):
        """The observed pattern in plain facts, with no advice and no cause. The diagnosis (diagnosis.py) adds the evidence."""
        s = self.status(trust)
        if s == "offline": return f"No data for {self.gap} reading{'s' if self.gap != 1 else ''}."
        if s == "invalid": return f"NaN or Infinity reported {self.inv} time{'s' if self.inv != 1 else ''} in a row."
        if s == "impossible": return f"Reported {self.last:g} {unit}, outside the physical range {self.lo:g} to {self.hi:g} ({self.bad_run} in a row)."
        if s == "stuck": return f"Same value {self.last:g} {unit} for {self.run} readings in a row."
        if s == "degraded" and self.noisy(): return "Readings scatter or sit far outside this sensor's normal spread (noise or drift)."
        if s == "degraded": return f"Trust {trust:.0%}: readings keep disagreeing with the other sensors."
        return ""

    def message(self, trust=1.0, unit=""):
        s = self.status(trust)
        if s == "offline":
            return f"No data for {self.gap} reading{'s' if self.gap != 1 else ''}. See the diagnosis for the evidence."
        if s == "invalid":
            return (f"Reported NaN or Infinity ({self.inv} in a row). Rejected and excluded from all calculations. "
                    "Pattern consistent with a conversion or communication error: inspect it.")
        if s == "impossible":
            return (f"Reported {self.last:g} {unit}, outside the physical range {self.lo:g} to {self.hi:g} "
                    f"({self.bad_run} in a row). Pattern consistent with an error code or fault value: inspect it.")
        if s == "stuck":
            return f"Same value {self.last:g} {unit} for {self.run} readings in a row. Pattern consistent with a frozen sensor: inspect it."
        if s == "degraded" and self.noisy():
            return ("Readings scatter far more widely than this sensor normally does. Pattern consistent with added noise "
                    "or interference: inspect it. Other sensors cannot cross-check it, so this comes from its own history.")
        if s == "degraded":
            return f"Trust {trust:.0%}: it keeps disagreeing with the other sensors. Pattern consistent with drift or added noise: recalibrate or inspect it."
        return ""


def describe_run(kind, minutes):
    """Human wording for the offline report (temporal.py)."""
    if kind == "stuck":
        return f"stuck for {minutes:.0f} minutes: pattern consistent with a frozen sensor, inspect it"
    return f"impossible value: pattern consistent with an error code, inspect it"
