"""Failure Lab scenarios. Each one makes the sensor stream misbehave AND produces the telemetry a real device would
report while that happens, tick by tick and deterministically (no randomness, so a run is repeatable and reversible).

The diagnosis never sees the scenario name. It only sees the readings and whatever telemetry is reported, exactly as it
would for a real failure. The coverage setting decides how much of the telemetry is reported:
  full     every channel the failure would show
  limited  the single most commonly available channel only
  none     no diagnostic telemetry at all (the diagnosis must then say it cannot tell the cause)
All telemetry produced here is flagged simulated=True.
"""
from .diagnosis import V_MIN

CATS = ("power", "network", "hardware", "environmental", "firmware", "data_quality", "unknown")
COVERAGE = ("full", "limited", "none")
TITLE = {"power": "Power failure", "network": "Network failure", "hardware": "Sensor hardware failure", "environmental": "Environmental stress",
         "firmware": "Firmware / software failure", "data_quality": "Data quality anomaly (drift)", "unknown": "Unknown failure"}
DESC = {"power": "Supply voltage sags, then the sensor browns out and goes silent.",
        "network": "Signal weakens, then the gateway link drops and the sensor goes silent.",
        "hardware": "The sensor stops answering on its bus; the device itself stays alive.",
        "environmental": "Enclosure heats past its rating; readings turn noisy.",
        "firmware": "The firmware crashes and reboots in a loop; no data is published.",
        "data_quality": "Readings drift downward while every device signal looks normal. Only detectable where other sensors can contradict it.",
        "unknown": "The sensor goes silent and no diagnostic telemetry exists."}


def nominal():
    return {"hb": {"state": "alive", "resets": 0}, "volt": 3.30, "link": {"gateway": "up", "mqtt": "connected", "rssi": -58.0},
            "selftest": {"result": "pass", "code": None}, "env": {"temp_c": 41.0, "limit_c": 70.0}, "logs": [], "simulated": True}


def effects(cat, t):
    """t = ticks since the scenario started (1 on its first tick) -> (offline, noise multiplier, drift in sd units, full telemetry | None)."""
    tele = nominal(); off, noise, drift = False, 1.0, 0.0
    if cat == "power":
        if t <= 16: tele["volt"] = 3.30 - .45 * t / 16; noise = 1 + t / 16
        else:
            off = True; tele["volt"] = max(.4, 2.85 - .12 * (t - 16)); tele["hb"] = {"state": "lost", "resets": 0}
            if tele["volt"] < V_MIN: tele["logs"] = ["BROWNOUT"]
    elif cat == "network":
        if t <= 10: tele["link"]["rssi"] = -62.0 - 2.8 * t
        else: off = True; tele["link"] = {"gateway": "down", "mqtt": "disconnected", "rssi": -92.0}; tele["hb"] = {"state": "lost", "resets": 0}
    elif cat == "hardware":
        if t > 4: off = True; tele["selftest"] = {"result": "fail", "code": "SENSOR_NOT_DETECTED"}; tele["logs"] = ["I2C_NACK"]
    elif cat == "environmental":
        temp = min(86.0, 45.0 + 1.7 * t); tele["env"]["temp_c"] = temp
        noise = 1 + 2.5 * min(1.0, max(0.0, (temp - 55) / 31))
        if temp > 70: tele["logs"] = ["TEMP_WARN"]
    elif cat == "firmware":
        if t > 4: off = True; tele["hb"] = {"state": "alive", "resets": (t - 4) // 3 + 1}; tele["logs"] = ["WDT_RESET"]
    elif cat == "data_quality":
        drift = -min(5.0, .1 * t)     # downward: away from the other sensors' picture of a running machine, so it can be cross-checked
    elif cat == "unknown":
        off = t > 2; tele = None
    return off, noise, drift, tele


LIMITED = {"power": lambda t: {"volt": t["volt"]}, "network": lambda t: {"link": {"rssi": t["link"]["rssi"]}},
           "hardware": lambda t: {"selftest": t["selftest"]}, "environmental": lambda t: {"env": t["env"]},
           "firmware": lambda t: {"logs": t["logs"]}, "data_quality": lambda t: t}


def report(cat, tele, coverage):
    """What is actually reported out of the full telemetry."""
    if tele is None or coverage == "none": return None
    if coverage == "limited": return {**LIMITED[cat](tele), "simulated": True}
    return tele


def step(cat, t, coverage="full"):
    """-> {"offline", "noise", "drift", "tele"} for tick t of a scenario."""
    off, noise, drift, tele = effects(cat, t)
    return {"offline": off, "noise": noise, "drift": drift, "tele": report(cat, tele, coverage)}
