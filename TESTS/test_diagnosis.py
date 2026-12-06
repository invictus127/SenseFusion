"""Diagnosis rules, Failure Lab scenarios, reliability, and parity with the browser copy.   pytest -q tests/test_diagnosis.py"""
import json, os, shutil, subprocess
import numpy as np
import pytest
from sensefusion import diagnosis as D, scenarios as S
from sensefusion.engine import Engine
from sensefusion.reliability import Reliability, MIN_VALID
from sensefusion.simulator import sample, SDS, LO, HI

HERE = os.path.dirname(__file__)
CASES = json.load(open(os.path.join(HERE, "diagnosis_cases.json")))


def brief(d): return None if d is None else {"kind": d["kind"], "category": d["category"], "status": d["status"]}


@pytest.mark.parametrize("c", CASES, ids=[c["name"] for c in CASES])
def test_hand_written_cases(c):
    assert brief(D.diagnose(c["status"], {"pattern": "p"}, c["tele"])) == c["expect"]


def test_unknown_explains_itself_and_invents_nothing():
    d = D.diagnose("offline", {}, None)
    assert d["headline"] == "Cause Unknown" and d["confidence"] is None and d["evidence"] == []
    assert "cannot be told apart" in d["summary"] and len(d["not_reported"]) == 6
    assert "Inspect power, connectivity and sensor hardware" in d["action"]
    d = D.diagnose("offline", {}, S.nominal())
    assert d["status"] == "unknown" and {r["category"] for r in d["ruled_out"]} == {"power", "network"}


def test_confidence_only_when_justified():
    for c in CASES:
        d = D.diagnose(c["status"], {"pattern": "p"}, c["tele"])
        if d and d["status"] == "unknown": assert d["confidence"] is None
        if d and d["kind"] == "availability" and d["status"] == "suspected": assert d["confidence"]["level"] == "Low"
        if d: assert all(isinstance(v, (str, type(None), dict)) for v in [d["confidence"] and d["confidence"]["level"]])   # a label, never a number


def test_every_category_has_the_specified_action():
    want = {"power": "power supply and wiring", "network": "gateway and connectivity", "hardware": "self-tests", "environmental": "operating conditions",
            "firmware": "logs and configuration", "data_quality": "calibration", "unknown": "power, connectivity and sensor hardware"}
    for k, w in want.items(): assert w in D.ACTIONS[k][0]


def run(cat, cov, sensor=1, ticks=70, seed=1):
    rng = np.random.default_rng(seed); eng = Engine(nets=[], seed=seed)
    for _ in range(30): eng.step(sample(0, rng), telemetry=[S.nominal()] * 5 if cov != "none" else None)
    seen, last = [], None
    for t in range(1, ticks + 1):
        fx = S.step(cat, t, cov); nm = [1] * 5; nm[sensor] = fx["noise"]; x = sample(0, rng, nm)
        x[sensor] = float(np.clip(x[sensor] + fx["drift"] * SDS[sensor], LO[sensor], HI[sensor]))
        if fx["offline"]: x[sensor] = np.nan
        tele = [None] * 5; tele[sensor] = fx["tele"]; s = eng.step(x, telemetry=tele)["sensors"][sensor]
        seen.append(s["diagnosis"]); last = s
    return seen, last


@pytest.mark.parametrize("cat,full", [("power", "power"), ("network", "network"), ("hardware", "hardware"), ("environmental", "environmental"),
                                       ("firmware", "firmware"), ("data_quality", "data_quality"), ("unknown", "unknown")])
def test_scenarios_diagnose_consistently_through_the_engine(cat, full):
    seen, last = run(cat, "full", ticks=90)
    d = last["diagnosis"]; assert d and d["category"] == full and d["status"] == ("unknown" if cat == "unknown" else "confirmed")
    if cat in ("power", "network", "environmental"): assert any(x and x["kind"] == "precursor" for x in seen)   # early warning before the failure
    allowed = {full, "data_quality", "unknown"} | ({"power"} if cat == "power" else set())
    assert {x["category"] for x in seen if x and x["kind"] != "precursor"} <= allowed          # never a misleading detour


def test_without_telemetry_the_same_failures_become_unknown_not_guesses():
    for cat in ("power", "network", "hardware", "firmware"):
        _, last = run(cat, "none"); assert last["diagnosis"]["status"] == "unknown", cat
    for cat in ("power", "network", "hardware", "firmware"):
        _, last = run(cat, "limited"); assert last["diagnosis"]["status"] == "suspected" and last["diagnosis"]["category"] == cat, cat


def test_scenario_is_reversible():
    rng = np.random.default_rng(3); eng = Engine(nets=[], seed=3)
    for t in range(1, 40):
        fx = S.step("hardware", t, "full"); x = sample(0, rng)
        if fx["offline"]: x[1] = np.nan
        m = eng.step(x, telemetry=[None, fx["tele"], None, None, None])
    assert m["sensors"][1]["status"] == "offline"
    for _ in range(60): m = eng.step(sample(0, rng), telemetry=[None, S.nominal(), None, None, None])
    s = m["sensors"][1]; assert s["status"] == "healthy" and s["source"] == "measured" and s["diagnosis"] is None


def test_reliability_uses_valid_observations_only():
    r = Reliability(); [r.add("valid", 1.0) for _ in range(5)]
    assert r.summary()["status"] == "insufficient" and "5 of 20" in r.summary()["reason"]
    [r.add("valid", 1.0) for _ in range(MIN_VALID)]; assert r.summary()["value"] == 1.0
    [r.add("missing") for _ in range(30)]                                          # an outage does not lower reliability...
    s = r.summary(); assert s["value"] == 1.0 and s["factors"][3]["value"] < 1      # ...but it shows up as availability
    assert r.summary(state="unavailable")["status"] == "unavailable"
    r2 = Reliability(); [r2.add("valid", 1.0) for _ in range(20)]; [r2.add("rejected") for _ in range(20)]
    assert abs(r2.summary()["value"] - .5) < 1e-9                                   # rejected readings do reduce it
    h = Reliability(crosscheck=False); [h.add("valid", 1.0) for _ in range(30)]
    assert h.summary()["status"] == "insufficient" and h.summary(stability=1.0)["value"] == 1.0   # an uncheckable sensor needs its own self-check


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_browser_copy_matches_python():
    scn = [(c, t, v) for c in S.CATS for v in S.COVERAGE for t in range(1, 80, 3)]
    diag = [{"status": c["status"], "facts": {"pattern": "p"}, "tele": c["tele"]} for c in CASES]
    for cat, t, cov in scn:
        e = S.step(cat, t, cov)
        for st in ("offline" if e["offline"] else "healthy", "degraded"): diag.append({"status": st, "facts": {"pattern": "p"}, "tele": e["tele"]})
    out = subprocess.run(["node", os.path.join(HERE, "diag_node.js")], input=json.dumps({"diag": diag, "scn": scn}), capture_output=True, text=True, check=True).stdout
    js = json.loads(out)
    assert js["tables"]["LABEL"] == D.LABEL and js["tables"]["SCOPE"] == D.SCOPE and js["tables"]["CATS"] == list(S.CATS)
    assert js["tables"]["ACTIONS"] == {k: [v[0], v[1]] for k, v in D.ACTIONS.items()}
    for c, j in zip(scn, js["scn"]):
        p = S.step(*c); assert (p["offline"], p["tele"] is None) == (j["offline"], j["tele"] is None)
        assert abs(p["noise"] - j["noise"]) < 1e-9 and abs(p["drift"] - j["drift"]) < 1e-9
    key = lambda d: None if d is None else (d["kind"], d["category"], d["status"], d["headline"], d["action"], tuple(d["alternatives"]), (d["confidence"] or {}).get("level"),
                                            tuple((e["src"], e["strength"]) for e in d["evidence"]), tuple(r["category"] for r in d["ruled_out"]), len(d["normal"]), tuple(d["not_reported"]))
    for i, (inp, j) in enumerate(zip(diag, js["diag"])): assert key(D.diagnose(inp["status"], inp["facts"], inp["tele"])) == key(j), (i, inp)
