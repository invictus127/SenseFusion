"""Evidence-based failure diagnosis: WHY is a sensor missing or misbehaving, and how sure are we?

Inputs: the sensor's health status (health.py), a factual pattern sentence, and an optional telemetry snapshot.
Telemetry is whatever the device side REPORTS. A channel that is absent (None) is "not reported", never "fine":

  hb        {"state": "alive" | "lost", "resets": int}         heartbeat and reboot counter
  volt      float                                                supply voltage from the power monitor (V)
  link      {"gateway": "up"|"down", "mqtt": "connected"|"disconnected", "rssi": dBm}
  selftest  {"result": "pass" | "fail", "code": str}
  env       {"temp_c": float, "limit_c": float}                  enclosure temperature vs its rating
  logs      [code, ...]    BROWNOUT WDT_RESET CRASH CONFIG_ERROR I2C_NACK SENSOR_FAULT TEMP_WARN
  simulated True when the telemetry comes from a Failure Lab scenario rather than a real device

Seven categories (the user-facing taxonomy): power, network, hardware, environmental, firmware, data_quality, unknown.

Rules (nothing is invented; every statement below is backed by a reported signal or by the readings themselves):
  - A signal is DIRECT (a measurement or log that names the cause) or INDIRECT (circumstantial).
  - Confirmed  = one category has direct evidence from at least TWO independent channels and no other category has direct evidence.
  - Suspected  = one category has some evidence but not enough to confirm it.
  - Unknown    = nothing reported, or the evidence is conflicting or ties between categories. The reason is spelled out.
  - A normal signal can RULE OUT a cause (supply voltage normal rules out power), never prove another one.
  - Offline = availability failure. Stuck / impossible / invalid / noisy / drifting = data-quality failure; there the
    readings are the evidence, so the PATTERN is confirmed, and a root cause is named only if telemetry supports it.
  - "Confidence" is an ordinal label with its basis (how many independent signals agree). It is not a probability.
The same rules are mirrored in frontend/diagnosis.js (used when the dashboard runs without the server);
tests/diagnosis_cases.json is checked against both.
"""

ROOT = ("power", "network", "hardware", "environmental", "firmware")
LABEL = {"power": "Power Failure", "network": "Network Failure", "hardware": "Sensor Hardware Failure",
         "environmental": "Environmental Stress", "firmware": "Firmware / Software Failure",
         "data_quality": "Data Quality Anomaly", "unknown": "Unknown Failure"}
SCOPE = {"power": "Battery, voltage, power supply or wiring", "network": "Wi-Fi, gateway, connectivity or MQTT",
         "hardware": "Damaged, disconnected or faulty sensor", "environmental": "Temperature, humidity, dust or vibration",
         "firmware": "Crashes, configuration or processing issues", "data_quality": "Stuck, noisy, invalid or drifting readings",
         "unknown": "Not enough diagnostic evidence"}
CHANNELS = {"hb": "heartbeat", "volt": "supply voltage", "link": "network status", "selftest": "self-test",
            "env": "environment", "logs": "device logs"}
V_NOM, V_MIN, V_LOW = 3.3, 2.7, 3.0      # volts: nominal, minimum operating, sag warning
RSSI_WEAK = -85.0                        # dBm
ENV_WARN = .9                            # share of the enclosure rating at which we warn
RESET_LOOP = 3                           # reboots that count as a reboot loop
DQ_STATUSES = ("invalid", "impossible", "stuck", "degraded")

LOGS = {"BROWNOUT": ("power", "Brown-out reset logged by the device."),
        "WDT_RESET": ("firmware", "Watchdog reset logged: the firmware stopped responding and was restarted."),
        "CRASH": ("firmware", "Firmware crash logged."), "CONFIG_ERROR": ("firmware", "Configuration error logged."),
        "I2C_NACK": ("hardware", "Bus error logged: the sensor did not answer (I2C NACK)."),
        "SENSOR_FAULT": ("hardware", "Sensor fault logged by the driver."),
        "TEMP_WARN": ("environmental", "Over-temperature warning logged by the device.")}

ACTIONS = {
    "power": ("Inspect the power supply and wiring.",
              ["Measure the supply voltage at the sensor while it runs.", "Check the battery or adapter, connectors and cable runs for damage or loose contacts.",
               "Replace parts only after a measurement shows the supply is out of range."]),
    "network": ("Check the gateway and connectivity.",
                ["Check that the gateway and its uplink are powered and reachable.", "Check Wi-Fi signal at the sensor and the MQTT broker connection and credentials.",
                 "Move the sensor or the access point closer if the signal is weak."]),
    "hardware": ("Inspect the sensor and run self-tests.",
                 ["Check the sensor's connector and cable, and reseat it.", "Run the device self-test and read the error code.", "Swap in a known-good sensor to separate a damaged sensor from its channel."]),
    "environmental": ("Check operating conditions.",
                      ["Compare temperature, humidity, dust and vibration at the sensor with its rated limits.", "Improve ventilation, shielding or mounting if a limit is exceeded.",
                       "Re-check the readings once conditions are back within rating."]),
    "firmware": ("Inspect logs and configuration.",
                 ["Read the device logs around the first reset or crash.", "Check the configuration and the firmware version against the last known good one.",
                  "Roll back or update the firmware if the fault repeats."]),
    "data_quality": ("Check calibration and measurement consistency.",
                     ["Compare the sensor with a reference instrument.", "Check calibration date and offsets, and whether the readings repeat or jump without a physical reason.",
                      "Recalibrate or replace the sensor if it stays inconsistent."]),
    "unknown": ("Inspect power, connectivity and sensor hardware.",
                ["Check the power supply and wiring first.", "Check the gateway, Wi-Fi and MQTT connection.", "Inspect the sensor and its connector, then enable heartbeat, voltage and log reporting so the next failure can be diagnosed."]),
}


def _ev(src, strength, text): return {"src": src, "strength": strength, "text": text}


def collect(tele, avail):
    """Turn a telemetry snapshot into evidence per category, ruled-out causes and normal signals."""
    hits = {c: [] for c in ROOT}; ruled = []; normal = []
    add = lambda c, *a: hits[c].append(_ev(*a))
    v = tele.get("volt")
    if v is not None:
        if v < V_MIN: add("power", "voltage", "direct", f"Supply voltage {v:.2f} V is below the {V_MIN} V minimum operating voltage.")
        elif v < V_LOW: add("power", "voltage", "indirect", f"Supply voltage {v:.2f} V is sagging (nominal {V_NOM} V).")
    link = tele.get("link")
    if link:
        gw, mq, rs = link.get("gateway"), link.get("mqtt"), link.get("rssi")
        if gw == "down": add("network", "gateway", "direct", "The gateway reports its uplink is down.")
        if mq == "disconnected": add("network", "mqtt", "direct", "The MQTT broker reports this client disconnected (keep-alive timeout).")
        if rs is not None and rs < RSSI_WEAK: add("network", "signal", "indirect", f"Signal strength {rs:.0f} dBm is weak (below {RSSI_WEAK:.0f} dBm).")
    hb = tele.get("hb"); alive = bool(hb) and hb.get("state") == "alive"
    resets = hb.get("resets") if hb else None
    if resets is not None and resets >= RESET_LOOP: add("firmware", "heartbeat", "direct", f"The device has rebooted {resets} times (reboot loop).")
    st = tele.get("selftest"); st_ok = bool(st) and st.get("result") == "pass"
    if st and not st_ok: add("hardware", "selftest", "direct", f"Self-test failed ({st.get('code') or 'no code'}).")
    logs = tele.get("logs"); fw_log = False
    for code in (logs or []):
        cat, text = LOGS.get(code, (None, None))
        if cat: add(cat, "logs", "direct", text); fw_log = fw_log or cat == "firmware"
    env = tele.get("env")
    if env and env.get("temp_c") is not None:
        t, lim = env["temp_c"], env.get("limit_c", 70.0)
        if t > lim: add("environmental", "environment", "direct", f"Enclosure temperature {t:.0f} \u00b0C exceeds the {lim:.0f} \u00b0C rating.")
        elif t >= ENV_WARN * lim: add("environmental", "environment", "indirect", f"Enclosure temperature {t:.0f} \u00b0C is close to the {lim:.0f} \u00b0C rating.")
        else: normal.append(f"Enclosure temperature {t:.0f} \u00b0C is within the {lim:.0f} \u00b0C rating.")
    # normal signals rule a cause out (only if nothing else points at it)
    if v is not None and not hits["power"]: ruled.append({"category": "power", "text": f"Supply voltage {v:.2f} V is normal."})
    if link and link.get("gateway") == "up" and link.get("mqtt") == "connected" and not hits["network"]:
        ruled.append({"category": "network", "text": "The gateway is up and MQTT is connected."})
    if alive and not hits["power"] and not hits["network"]:
        if not any(r["category"] == "power" for r in ruled): ruled.append({"category": "power", "text": "The device heartbeat is alive, so it has power."})
        if not any(r["category"] == "network" for r in ruled): ruled.append({"category": "network", "text": "The device heartbeat is alive, so it is reachable."})
    if st_ok: normal.append("Self-test passed.")
    if resets == 0: normal.append("No reboots since the sensor went quiet.")
    if logs is not None and not logs: normal.append("No error entries in the device log.")
    # offline, powered, reachable, but silent: points at the sensor or its firmware, no more than that
    if avail and alive and not hits["power"] and not hits["network"]:
        fw_clean = resets == 0 and logs is not None and not fw_log
        text = "The device is alive, powered and reachable but publishes no data, which points to the sensor or its firmware."
        if not st_ok: add("hardware", "heartbeat", "indirect", text)
        if not fw_clean: add("firmware", "heartbeat", "indirect", text)
    return hits, ruled, normal


def _nd(h): return sum(e["strength"] == "direct" for e in h)
def _ns(h): return len({e["src"] for e in h})


def pick(hits):
    """-> (category | None, state, others). state: confirmed | suspected | conflict | tie | none."""
    R = [c for c in ROOT if hits[c]]; D = [c for c in R if _nd(hits[c])]
    if len(D) == 1: return D[0], ("confirmed" if _ns(hits[D[0]]) >= 2 else "suspected"), [c for c in R if c != D[0]]
    if len(D) >= 2: return None, "conflict", D
    if len(R) == 1: return R[0], "suspected", []
    if len(R) >= 2: return None, "tie", R
    return None, "none", []


def _confidence(state, h):
    if state == "confirmed":
        n = _nd(h)
        return {"level": "High" if n >= 2 else "Moderate", "basis": f"{_ns(h)} independent signals agree ({n} direct)."}
    if state == "suspected":
        return {"level": "Low", "basis": "Based on a single signal." if _ns(h) == 1 else "Based on indirect signals only."}
    return None


def _confirm_text(h): return f"Confirmed from {_ns(h)} independent signals: " + ", ".join(sorted({e['src'] for e in h})) + "."
def _suspect_text(h): return "Based on a single signal, which is not enough to confirm the cause." if _ns(h) == 1 else "Based on weaker, indirect signals, which are not enough to confirm the cause."


def diagnose(status, facts, tele):
    """status: health status. facts: {"pattern": str, "noisy": bool}. tele: telemetry snapshot or None.
    Returns None for a healthy sensor with nothing abnormal reported, else the diagnosis dict (see keys below)."""
    tele = tele or {}; facts = facts or {}
    avail, dq = status == "offline", status in DQ_STATUSES
    hits, ruled, normal = collect(tele, avail)
    not_reported = [CHANNELS[k] for k in CHANNELS if tele.get(k) is None]
    n_reported = len(CHANNELS) - len(not_reported)
    base = {"simulated": bool(tele.get("simulated")), "evidence": [], "ruled_out": ruled, "normal": normal, "not_reported": not_reported,
            "alternatives": [], "confidence": None, "symptom": facts.get("pattern"), "contributing": None}

    def out(kind, cat, state, headline, summary, ev, alts=(), conf=None, action_cat=None, contributing=None):
        a, steps = ACTIONS[action_cat or cat]
        return {**base, "kind": kind, "category": cat, "label": LABEL[cat], "status": state, "headline": headline, "summary": summary,
                "evidence": ev, "alternatives": [LABEL[c] for c in alts], "confidence": conf, "action": a, "steps": steps, "contributing": contributing}

    cat, state, others = pick(hits)
    if status == "healthy":                      # precursor: telemetry warns before any reading is lost
        R = [c for c in ROOT if hits[c]]
        if not R: return None
        c = max(R, key=lambda x: (_nd(hits[x]), _ns(hits[x])))
        ev = [e for x in R for e in hits[x]] if len(R) > 1 else hits[c]
        return out("precursor", c, "suspected", f"Early warning: possible {LABEL[c].lower()}",
                   "The sensor is still reporting valid data, but telemetry shows warning signs. Nothing has failed yet.", ev,
                   [x for x in R if x != c], {"level": "Low", "basis": "Warning signs only; no reading has been lost."})
    if dq:
        pattern_ev = [_ev("readings", "direct", facts.get("pattern") or "Readings are anomalous.")]
        strong = status in ("invalid", "impossible", "stuck")
        conf = {"level": "High" if strong else "Moderate", "basis": "Deterministic check on the readings." if strong else "Statistical check over recent readings."}
        if state == "confirmed":
            return out("data_quality", cat, "confirmed", f"{LABEL[cat]} confirmed", _confirm_text(hits[cat]) + " The readings are anomalous in the way described below.",
                       hits[cat] + pattern_ev, others, _confidence("confirmed", hits[cat]))
        contrib = None
        if state == "suspected":
            contrib = {"category": cat, "label": LABEL[cat], "status": "suspected", "evidence": hits[cat], "note": _suspect_text(hits[cat])}
        why = ("Device telemetry shows nothing abnormal, so the cause of the anomaly is not identified." if n_reported and state == "none"
               else "No device telemetry is reported, so the cause of the anomaly is not identified." if not n_reported
               else "The cause of the anomaly is not identified." if state != "suspected" else f"Telemetry hints at {LABEL[cat].lower()}, but one weak signal is not enough to name it.")
        return out("data_quality", "data_quality", "confirmed", "Data Quality Anomaly confirmed", f"The readings are confirmed anomalous. {why}",
                   pattern_ev, [], conf, contributing=contrib)
    # availability failure (offline)
    if state == "confirmed": return out("availability", cat, "confirmed", f"{LABEL[cat]} confirmed", _confirm_text(hits[cat]), hits[cat], others, _confidence("confirmed", hits[cat]))
    if state == "suspected": return out("availability", cat, "suspected", f"{LABEL[cat]} suspected", _suspect_text(hits[cat]), hits[cat], others, _confidence("suspected", hits[cat]))
    allev = [e for c in ROOT for e in hits[c]]
    if state == "conflict": why = f"The evidence points to more than one cause ({', '.join(LABEL[c] for c in others)}), so none can be named."
    elif state == "tie": why = f"Equally weak evidence points to {' and '.join(LABEL[c] for c in others)}; the reported signals cannot separate them."
    elif not n_reported: why = ("No diagnostic telemetry (heartbeat, supply voltage, network status, self-test, device logs) is reported for this sensor, so power, network, "
                               "hardware and firmware failures cannot be told apart. This does not mean any of them is fine.")
    else: why = "The signals that are reported do not point to a cause" + (f", and they rule out {' and '.join(LABEL[r['category']].lower() for r in ruled if r['category'] in ('power','network'))}." if any(r["category"] in ("power", "network") for r in ruled) else ".")
    return out("availability", "unknown", "unknown", "Cause Unknown", why, allev, others if state in ("conflict", "tie") else [], None)
