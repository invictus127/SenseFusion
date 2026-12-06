"""Sensor reliability from VALID observations only.

Every tick a sensor is in one of three states: valid (usable reading), rejected (a reading arrived but is invalid,
impossible or stuck, so it is quarantined) or missing (nothing arrived). Over the last WINDOW ticks:

  agreement     mean agreement with the other sensors, taken over valid readings only (missing and rejected ticks are not
                counted as agreeing or disagreeing). Not used for a sensor no other sensor carries information about.
  validity      valid / (valid + rejected): of the readings that arrived, how many were usable.
  stability     self-check of the sensor's own scatter (health.stability); only once a full window of valid readings exists.
  availability  valid / all ticks. Reported separately and NOT part of reliability: an outage says the sensor was unreachable,
                not that its readings are wrong.

reliability = agreement x validity x stability, over the factors that can be computed.
It is "Insufficient Data" until MIN_VALID valid readings are in the window, or when no factor can be computed.
"""
from collections import deque

WINDOW = 60
MIN_VALID = 20


class Reliability:
    def __init__(self, crosscheck=True):
        self.crosscheck = crosscheck               # False: other sensors carry no information about this one (agreement is vacuous)
        self.w = deque(maxlen=WINDOW)              # ("valid", agreement) | ("rejected", None) | ("missing", None)

    def add(self, kind, agree=None): self.w.append((kind, agree))

    def clear_history(self):
        """Forget the window: after a long outage the old readings no longer describe the sensor (it may have drifted)."""
        self.w.clear()

    def summary(self, stability=None, state="active"):
        n = len(self.w); val = [a for k, a in self.w if k == "valid"]; rej = sum(k == "rejected" for k, _ in self.w); mis = sum(k == "missing" for k, _ in self.w)
        nv = len(val)
        agreement = (sum(val) / nv) if (nv and self.crosscheck) else None
        validity = nv / (nv + rej) if (nv + rej) else None
        avail = nv / n if n else None
        factors = [
            {"name": "Agreement with other sensors", "value": agreement, "used": agreement is not None,
             "note": "How well its valid readings match what the other sensors predict." if self.crosscheck else "Not used: no other sensor carries information about this one, so agreement would mean nothing."},
            {"name": "Valid readings", "value": validity, "used": validity is not None,
             "note": f"{nv} usable of {nv + rej} readings that arrived; {rej} rejected as invalid, impossible or stuck."},
            {"name": "Stability", "value": stability, "used": stability is not None,
             "note": "Its own scatter compared with its normal spread." if stability is not None else "Needs 20 consecutive valid readings."},
            {"name": "Availability", "value": avail, "used": False,
             "note": f"{mis} missing of the last {n} ticks. Shown for information; missing readings do not lower reliability."}]
        used = [f["value"] for f in factors if f["used"]]
        usable = nv >= MIN_VALID and (agreement is not None or stability is not None)
        value = None
        if usable and state != "unavailable":
            value = 1.0
            for u in used: value *= u
        if value is not None: status, reason = "ok", None
        elif state == "unavailable": status, reason = "unavailable", "Not measurable while the sensor is not delivering valid readings."
        elif nv < MIN_VALID: status, reason = "insufficient", f"Insufficient Data: {nv} of {MIN_VALID} valid readings collected."
        else: status, reason = "insufficient", "Insufficient Data: this sensor cannot be cross-checked and its noise self-check has no full window yet."
        return {"value": value, "status": status, "reason": reason, "n_valid": nv, "n_rejected": rej, "n_missing": mis, "window": n, "min_valid": MIN_VALID, "factors": factors}
