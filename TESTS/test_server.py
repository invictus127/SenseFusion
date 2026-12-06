"""Smoke test:  pip install httpx pytest && pytest -q"""
from fastapi.testclient import TestClient
from server import app


def test_stream_and_failure():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        m = ws.receive_json()
        assert len(m["sensors"]) == 5 and all(s["source"] == "measured" for s in m["sensors"])
        ws.send_json({"fail": 1})
        for _ in range(4):
            m = ws.receive_json()
        v = m["sensors"][1]
        assert v["source"] == "inferred" and v["lo"] < v["value"] < v["hi"]
        assert abs(sum(m["belief"]) - 1) < 1e-6
        ws.send_json({"fail": 1})
        for _ in range(4):
            m = ws.receive_json()
        assert m["sensors"][1]["source"] == "measured"
    assert c.get("/").status_code == 200


def test_fault_patterns_are_labelled_and_quarantined():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        ws.send_json({"stuck": 2}); ws.send_json({"glitch": 0})
        for _ in range(16):
            m = ws.receive_json()
        by = {s["name"]: s for s in m["sensors"]}
        assert by["power"]["status"] == "stuck" and by["power"]["source"] == "inferred"
        assert by["temperature"]["status"] == "impossible" and by["temperature"]["source"] in ("inferred", "unavailable")
        # with power frozen too, Normal vs Cooling fault differ ONLY in temperature, so depending on the noise the estimate is
        # either usable ("inferred", wide band) or not ("unavailable", no value): both are correct, "measured" never is
        assert (by["temperature"]["value"] is None) == (by["temperature"]["source"] == "unavailable")
        assert by["vibration"]["status"] == "healthy"
        assert abs(sum(m["evidence"]["posterior"]) - 1) < 1e-6 and m["evidence"]["summary"]
        ws.send_json({"stuck": 2}); ws.send_json({"glitch": 0})
        for _ in range(4):
            m = ws.receive_json()
        assert all(s["source"] == "measured" for s in m["sensors"])


def test_noisy_uninformative_sensor_is_flagged_and_recovers():
    """Humidity is independent of the machine state, so no other sensor can vouch for it: only its own history can."""
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        for _ in range(30): m = ws.receive_json()
        h = {s["name"]: s for s in m["sensors"]}["humidity"]
        assert h["status"] == "healthy" and h["trust"] > .9
        ws.send_json({"deg": 3})
        for _ in range(40): m = ws.receive_json()
        h = {s["name"]: s for s in m["sensors"]}["humidity"]
        assert h["status"] == "degraded" and h["trust"] <= .3 and h["source"] == "measured" and "scatter" in h["message"]
        ws.send_json({"deg": 3})
        for _ in range(60): m = ws.receive_json()
        assert {s["name"]: s for s in m["sensors"]}["humidity"]["status"] == "healthy"


def test_malformed_messages_do_not_break_the_stream():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        ws.receive_json()
        for bad in ('not json', '{"truth":9}', '{"fail":-1}', '{"fail":99}', '{"deg":"x"}', '[]'):
            ws.send_text(bad)
        for _ in range(5): m = ws.receive_json()
        assert all(s["source"] == "measured" for s in m["sensors"])
        ws.send_json({"fail": 4})                          # the control channel is still alive
        for _ in range(4): m = ws.receive_json()
        assert m["sensors"][4]["source"] == "inferred"


def test_nan_and_infinity_are_rejected_and_json_is_safe():
    import numpy as np
    from sensefusion.health import SensorHealth
    from server import clean
    h = SensorHealth("t", 35, 115)
    h.update(60.0); h.update(np.inf); assert h.status() == "invalid" and "NaN or Infinity" in h.message()
    h.update(np.nan, invalid=True); assert h.status() == "invalid"           # a reported NaN is not the same as a gap
    h.update(np.nan); assert h.status() == "offline"                          # no data at all is offline
    h.update(61.0); assert h.status() == "healthy"
    assert clean({"a": float("nan"), "b": [float("inf"), 1.5]}) == {"a": None, "b": [None, 1.5]}
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        ws.send_json({"nan": 0})
        for _ in range(4):
            text = ws.receive_text()
        import json
        def no_constants(tok): raise ValueError(tok)                          # browsers' JSON.parse rejects bare NaN / Infinity tokens
        by = {s["name"]: s for s in json.loads(text, parse_constant=no_constants)["sensors"]}
        assert by["temperature"]["status"] == "invalid" and by["temperature"]["source"] == "inferred"


def test_reset_clears_faults():
    c = TestClient(app)
    with c.websocket_connect("/ws") as ws:
        ws.send_json({"fail": 1}); ws.send_json({"truth": 2})
        for _ in range(3): ws.receive_json()
        ws.send_json({"reset": 1})
        for _ in range(3): m = ws.receive_json()
        assert m["truth"] == 0 and not any(m["faults"]["fail"]) and m["sensors"][1]["source"] == "measured"
