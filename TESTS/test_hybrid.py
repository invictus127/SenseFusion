"""Pause, non-finite input, transformer, temporal correction, source classes, gate, adaptive recovery.   pytest -q tests/test_hybrid.py"""
import json, os, subprocess, sys, time
import numpy as np
import pytest
from fastapi.testclient import TestClient
from server import app
from sensefusion.engine import Engine, models
from sensefusion.simulator import sample, sample_ar
from sensefusion import hybrid

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def stream(e, ticks, truth=1, down=(), seed=0, rho=0.0, start=0):
    rng, eps, m = np.random.default_rng(seed), np.zeros(5), None
    for t in range(ticks):
        x, eps = sample_ar(truth, rng, eps, rho) if rho else (sample(truth, rng), eps)
        x[list(down)] = np.nan; m = e.step(x)
    return m


# ---- 1. pause / WebSocket as the only source ------------------------------------------------------------------
def test_pause_freezes_server_and_ignores_controls():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        for _ in range(3): ws.receive_json()
        ws.send_json({"pause": True})
        while True:                                          # ack arrives at once, from the SERVER's real state
            m = ws.receive_json()
            if m.get("ack"): break
        assert m["paused"] is True
        for msg in ({"fail": 1}, {"truth": 2}, {"nan": 0}, {"inf": 3}, {"stuck": 2}, {"pause": "false"}, {"pause": 0}):
            ws.send_json(msg)                                # controls while paused, and non-boolean pause values
        ws.send_json({"pause": False})
        got = [ws.receive_json() for _ in range(4)]
        assert any(g.get("ack") and g["paused"] is False for g in got)
        m = [g for g in got if "sensors" in g][-1]
        assert m["truth"] == 0 and not any(m["faults"]["fail"]) and not any(m["faults"]["nan"]) and not any(m["faults"]["inf"])
        assert all(s["source"] == "measured" for s in m["sensors"])
        ws.send_json({"pause": True}); ws.send_json({"reset": 1})      # reset always works and un-pauses
        acks = []
        for _ in range(6):
            g = ws.receive_json()
            if g.get("ack"): acks.append(g["paused"])
            if "sensors" in g: break
        assert "sensors" in g and acks[-1] is False


def test_no_data_while_paused():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        ws.receive_json(); ws.send_json({"pause": True})
        while not ws.receive_json().get("ack"): pass
        import threading, queue
        q = queue.Queue(); threading.Thread(target=lambda: q.put(ws.receive_json()), daemon=True).start()
        with pytest.raises(queue.Empty): q.get(timeout=1.5)   # nothing at all arrives while paused
        ws.send_json({"pause": False})


# ---- 2. NaN / Infinity ----------------------------------------------------------------------------------------
def test_infinity_over_websocket_is_invalid_and_json_safe():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        ws.send_json({"inf": 2})
        for _ in range(4): text = ws.receive_text()
        def no_constants(tok): raise ValueError(tok)
        m = json.loads(text, parse_constant=no_constants)
        p = {s["name"]: s for s in m["sensors"]}["power"]
        assert p["status"] == "invalid" and p["source"] == "inferred" and "NaN or Infinity" in p["message"]
        assert any(a["sensor"] == "Power" and a["sev"] == "critical" and "inspect" in a["action"].lower() for a in m["alerts"])


def test_rest_rejects_bad_rows_without_crashing():
    c = TestClient(app)
    ok = [1, 2, 3, 4, 5, 6, 7, 8, 9]
    for raw, code in (('{"row":[1,2]}', 422), ('{"row":["a",2,3,4,5,6,7,8,9]}', 422), ('{"row":[true,2,3,4,5,6,7,8,9]}', 422), ('[]', 422), ('{}', 422)):
        for url in ("/api/reconstruct", "/api/explain"):
            assert c.post(url, content=raw, headers={"content-type": "application/json"}).status_code == code, (url, raw)
    for tok in ("Infinity", "-Infinity", "NaN"):
        raw = '{"row":[1,2,3,4,5,6,7,8,%s]}' % tok
        r = c.post("/api/reconstruct", content=raw, headers={"content-type": "application/json"})
        assert r.status_code == 200 and r.json()["invalid"] == ["Temperature"] and "Temperature" in r.json()["missing"], tok   # rejected, then reconstructed
        json.loads(r.text, parse_constant=lambda t: (_ for _ in ()).throw(ValueError(t)))                                        # no NaN tokens in the answer
        r = c.post("/api/explain", content=raw, headers={"content-type": "application/json"}); assert r.status_code == 200 and r.json()["invalid"] == ["Temperature"]
    r = c.post("/api/reconstruct", json={"row": [-5] + ok[1:]}); assert r.status_code == 200


# ---- 4. transformer -------------------------------------------------------------------------------------------
def test_checkpoints_load_from_any_directory_and_inf_is_never_observed():
    code = "import sys;sys.path.insert(0,%r);from sensefusion.model import load_ensemble;print(len(load_ensemble()))" % ROOT
    assert int(subprocess.check_output([sys.executable, "-c", code], cwd="/tmp").split()[-1]) >= 1
    from sensefusion.model import ensemble_predict
    nets = models(); assert nets
    x = np.array([[70, np.inf, 10, 30, 65.]]); mask = np.array([[True, True, True, True, True]])
    mu, sd, pr = ensemble_predict(nets, x, mask)
    assert np.isfinite(mu).all() and np.isfinite(sd).all() and abs(pr.sum() - 1) < 1e-4


def test_transformer_runs_live_and_verifies_bayes():
    e = Engine(); assert e.nets, "no checkpoints: run python train.py"
    m = stream(e, 60, truth=1, down=(1,))
    assert m["neural"]["running"] and m["neural"]["models"] == len(e.nets) and len(m["neural"]["belief"]) == 4
    assert int(np.argmax(m["neural"]["belief"])) == 1 and int(np.argmax(m["bayes_belief"])) == 1
    assert m["gate"]["agreement"] > .9 and "vibration" in m["neural"]["recon"]            # second opinion is published
    # a sensor reading the transformer cannot be told to distrust is hidden from it when its trust falls
    e = Engine(); stream(e, 30, truth=0)
    rng = np.random.default_rng(1)
    for _ in range(40):
        x = sample(0, rng, [4, 1, 1, 1, 1]); m = e.step(x)
    assert abs(sum(m["belief"]) - 1) < 1e-6 and np.isfinite(m["confidence"])


def test_blend_weight_is_a_working_knob(monkeypatch):
    e0, e1 = Engine(), Engine(); a = stream(e0, 40, down=(1, 2)); monkeypatch.setattr(hybrid, "W_STATE", 1.0); b = stream(e1, 40, down=(1, 2))
    assert np.allclose(a["belief"], a["bayes_belief"]) and np.allclose(b["belief"], b["neural"]["belief"]) and not np.allclose(a["belief"], b["belief"])


def test_transformer_absent_is_handled():
    m = stream(Engine(nets=[]), 20, down=(1,))
    assert m["neural"] is None and m["gate"]["agreement"] is None and m["sensors"][1]["source"] == "inferred"


# ---- 5. measured / inferred / unavailable, gate ---------------------------------------------------------------
def test_three_source_classes():
    m = stream(Engine(nets=[]), 30, down=(1, 3))
    by = {s["name"]: s for s in m["sensors"]}
    assert by["temperature"]["source"] == "measured" and by["temperature"]["lo"] is None and by["temperature"]["trust"] > .5
    v = by["vibration"]; assert v["source"] == "inferred" and v["lo"] < v["value"] < v["hi"] and v["trust"] is None and v["method"]
    h = by["humidity"]; assert h["source"] == "unavailable" and h["value"] is None and h["lo"] is None and h["hi"] is None and h["reason"]
    assert any(a["sensor"] == "Humidity" and a["title"] == "No usable estimate" for a in m["alerts"])


def test_confidence_gate():
    m = stream(Engine(nets=[]), 30, truth=1)
    assert m["gate"]["decision"] == "act" and m["gate"]["predicted_state"] == "Overload"
    m = stream(Engine(nets=[]), 40, truth=1, down=(0, 1, 2, 4))                         # only humidity left: it says nothing about the state
    g = m["gate"]; assert g["decision"] == "escalate" and g["predicted_state"] is None and g["confidence"] < hybrid.VERIFY_AT
    assert any(a["title"] == "Machine state uncertain" and "human" in a["action"] for a in m["alerts"])
    d, why = hybrid.gate(.6, .5, 0, 0); assert d == "verify" and len(why) == 2           # middle band + models disagree
    assert hybrid.gate(.9, .95, 0, 0) == ("act", [])


# ---- 3. temporal ----------------------------------------------------------------------------------------------
def test_temporal_does_nothing_on_independent_noise_and_helps_with_memory():
    from temporal_live_eval import outage_eval
    a = outage_eval(0.0, False, 1, ticks=3000); b = outage_eval(0.0, True, 1, ticks=3000)
    assert abs(a["rmse"] - b["rmse"]) < .02 * a["rmse"] and abs(a["coverage"] - b["coverage"]) < .02   # phi is almost always 0 (a 95% bound lets chance through now and then): negligible
    on, off = outage_eval(.8, True, 1, ticks=4000), outage_eval(.8, False, 1, ticks=4000)
    assert on["rmse"] < .85 * off["rmse"] and on["half_width"] < off["half_width"] and .85 <= on["coverage"] <= .98
    assert on["unavailable"] < off["unavailable"]                                      # humidity becomes estimable from its own history


def test_temporal_band_returns_to_cross_sensor_band_as_outage_grows():
    from sensefusion.temporal_live import TemporalCorrector
    rng, tc, e = np.random.default_rng(0), TemporalCorrector(), 0.0
    for _ in range(300): e = .8 * e + .6 * rng.normal(); tc.observe(e)
    sds = []
    for g in range(1, 40):
        tc.lose(); mu, sd, k = tc.adjust(0.0, 1.0); sds.append(sd)
    assert sds[0] < .8 and sds[-1] == pytest.approx(1.0, abs=1e-6) and all(b >= a - 1e-9 for a, b in zip(sds, sds[1:]))


# ---- 6. adaptive recovery -------------------------------------------------------------------------------------
def trust_curve(script, T=220):
    rng, e, out = np.random.default_rng(0), Engine(nets=[]), []
    for t in range(T):
        x = sample(1, rng)
        if script(t): x[1] = np.nan
        out.append(e.step(x)["sensors"][1])
    return out


def ticks_to(curve, start, thr=.75):
    return next(k for k in range(80) if curve[start + k]["trust"] is not None and curve[start + k]["trust"] > thr)


def test_recovery_is_adaptive():
    short = trust_curve(lambda t: 20 <= t < 25); long_ = trust_curve(lambda t: 20 <= t < 140)
    ts, tl = ticks_to(short, 25), ticks_to(long_, 140)
    assert ts <= 12 and tl > ts                                                        # a healthy sensor recovers; after a long outage it takes longer
    assert short[26]["recovery"]["phase"] == "probation" and short[26]["trust"] <= .6   # probation: capped
    flap = trust_curve(lambda t: 40 <= t < 120 and (t // 5) % 2 == 0)
    ends = [flap[t]["trust"] for t in range(49, 120, 10)]
    assert ends[0] > .5 and ends[-1] < .25 and all(b <= a + 1e-9 for a, b in zip(ends, ends[1:]))   # a flapping sensor is trusted less each time
    assert flap[-1]["trust"] is not None and trust_curve(lambda t: 40 <= t < 45)[-1]["trust"] > .95   # ...while one clean fault is forgiven
    rng, e, titles = np.random.default_rng(0), Engine(nets=[]), []
    for t in range(40):
        x = sample(1, rng)
        if 20 <= t < 25: x[1] = np.nan
        titles.append([a["title"] for a in e.step(x)["alerts"] if a["sensor"] == "Vibration"])
    assert "Offline: no data" in titles[22] and any("Recalibrating" in t for t in titles[26:32]) and titles[-1] == []   # alert follows the recovery


def test_relapse_resets_probation():
    from sensefusion.bayes import BayesFusion
    bf = BayesFusion(); bf.on_fault(1); bf.on_restore(1, 0)
    assert bf.probation(1) == 0 and bf.rel[1] == pytest.approx(.2)
    obs = np.array([70, 55, 10, 30, 65.]); 
    for _ in range(3): bf.step(obs)
    assert bf.probation(1) > 0
    bad = obs.copy(); bad[1] = 80                                                      # reads far from what the others predict
    bf.step(bad); assert bf.probation(1) == 0 and bf.faults[1] > 1
