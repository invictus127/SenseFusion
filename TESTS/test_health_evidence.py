"""Sensor-health patterns and the evidence table.   pytest -q"""
import numpy as np
from sensefusion.health import SensorHealth, STUCK_N
from sensefusion.bayes import BayesFusion, explain
from sensefusion.simulator import sample, STATES
from sensefusion.nb import GaussNB, explain_binary


def feed(h, xs):
    for x in xs: h.update(x)


def test_status_patterns():
    h = SensorHealth("t", 35, 115)
    feed(h, [60.1, 60.5, 61.0]); assert h.status() == "healthy"
    feed(h, [np.nan]); assert h.status() == "offline"
    feed(h, [60.0] * STUCK_N); assert h.status() == "stuck" and "frozen sensor" in h.message()
    feed(h, [149.6]); assert h.status() == "impossible"
    feed(h, [60.2]); assert h.status(trust=.3) == "degraded"
    assert h.status(trust=.9) == "healthy"


def test_messages_never_claim_a_cause():
    h = SensorHealth("t", 35, 115)
    for xs in ([np.nan] * 3, [149.6] * 2, [50.0] * 12):
        h2 = SensorHealth("t", 35, 115); feed(h2, xs)
        m = h2.message().lower()
        assert (h2.status() == "offline" or "inspect" in m) and not any(w in m for w in ("wire is", "battery is", "firmware is", "broken"))   # offline defers to the diagnosis, which names evidence, not a guess


def test_evidence_reproduces_posterior():
    rng, bf = np.random.default_rng(3), BayesFusion()
    for k in range(40):
        x = sample(1 if k < 25 else 2, rng); x[1] = np.nan; x[3] = np.nan
        belief, _ = bf.step(x)
        e = explain(bf.last_obs, bf.last_prior, bf.last_rel)
        assert np.allclose(e["posterior"], belief, atol=1e-9)            # same maths as the fusion
        assert np.allclose(np.sum([r["bits"] for r in e["rows"]], 0) + e["prior_bits"], e["total_bits"])
    assert e["top"] in STATES and e["summary"]


def test_missing_sensor_named_as_remaining_doubt():
    bf = BayesFusion(); rng = np.random.default_rng(0)
    for _ in range(30):
        x = sample(1, rng); x[1] = np.nan; x[2] = 12.5      # power between Overload (15) and Bearing wear (11)
        bf.step(x)
    e = explain(bf.last_obs, bf.last_prior, bf.last_rel)
    assert "remaining doubt" in e["summary"]


def test_real_data_explanation_names_no_cause():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3)); y = (X[:, 0] + .3 * rng.normal(size=400) > .8).astype(int)
    nb = GaussNB().fit(X, y)
    out = explain_binary(nb, np.array([2.0, np.nan, 0.0]), ["VOC", "AQ", "CS"])
    assert 0 < out["risk"] <= 1 and "VOC high" in out["summary"] and out["missing"] == ["AQ"]
    assert "not a named cause" in out["note"]


# ---- self-check for sensors that no other sensor can cross-check (health.NOISE_*) ----
from sensefusion.simulator import MEANS, SDS, LO, HI, SENSORS
from sensefusion.health import NOISE_WINDOW


def _humidity(noise, n, seed=0):
    rng, i = np.random.default_rng(seed), SENSORS.index("humidity")
    h = SensorHealth("humidity", LO[i], HI[i], ref=(MEANS[:, i], SDS[i]))
    for t in range(n):
        x = sample(t // 50 % 4, rng, [1, 1, 1, noise, 1])   # state keeps changing, humidity does not depend on it
        h.update(x[i])
    return h


def test_noisy_sensor_is_caught_without_any_cross_check():
    assert _humidity(1, 400).status() == "healthy"          # no false alarm across state changes
    h = _humidity(4, 80)
    assert h.noisy() and h.status(trust=1.0) == "degraded"  # trust alone would say 100%
    m = h.message(trust=1.0).lower()
    assert "scatter" in m and "inspect" in m and "wire is" not in m


def test_selfcheck_is_opt_in_and_resets_on_outage():
    rng = np.random.default_rng(1)
    plain = SensorHealth("humidity", 14, 47)                # no ref: behaviour identical to before
    for _ in range(60): plain.update(float(rng.choice([14.0, 47.0])))
    assert not plain.noisy() and plain.status() == "healthy"
    h = _humidity(4, 80); assert h.noisy()
    h.update(np.nan); assert not h.noisy() and h.status() == "offline"   # outage clears the window
    for _ in range(NOISE_WINDOW - 1): h.update(30.0)
    assert not h.noisy()                                    # needs a full fresh window before it can judge again
