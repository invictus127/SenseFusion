"""Dashboard end-to-end: pause, data source, alerts.  Needs playwright + chromium (skipped otherwise).   pytest -q tests/test_dashboard.py"""
import os, subprocess, sys, time
import pytest

sync = pytest.importorskip("playwright.sync_api")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PORT = 8766


@pytest.fixture(scope="module")
def server():
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "server:app", "--port", str(PORT)], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import urllib.request
    for _ in range(60):                       # wait until it answers (importing torch and loading the models takes a few seconds)
        try: urllib.request.urlopen(f"http://localhost:{PORT}/", timeout=1); break
        except Exception: time.sleep(.5)
    yield p; p.kill()


@pytest.fixture(scope="module")
def browser():
    try:
        pw = sync.sync_playwright().start(); b = pw.chromium.launch()
    except Exception as e:
        pytest.skip(f"no browser: {e}")
    yield b; b.close(); pw.stop()


def open_page(browser, url):
    pg = browser.new_page(viewport={"width": 1300, "height": 1600}); errs = []
    pg.on("pageerror", lambda e: errs.append(str(e))); pg.on("console", lambda m: errs.append(m.text) if m.type == "error" and "ERR_NAME_NOT_RESOLVED" not in m.text else None)  # the sandbox has no internet for web fonts
    pg.goto(url); pg.wait_for_timeout(1800); return pg, errs


def snap(pg):
    return pg.evaluate("({tn,ev:ev.length,evt:JSON.stringify(ev),hist:hist.map(h=>h.length),hm:hmsg.slice(),stat:stat.slice(),rel:rel.slice(),bel:belief.slice(),rec:document.getElementById('rmsg').textContent+document.getElementById('alr').textContent,rand:window.__r||0,msgs:window.__n||0})")


def spy(pg):
    pg.evaluate("window.__r=0;const o=Math.random;Math.random=()=>{window.__r++;return o()};window.__n=0;if(ws){const f=ws.onmessage;ws.onmessage=e=>{window.__n++;f(e)}};0")


def check_pause(pg):
    pg.evaluate("toggleStuck(2)")
    pg.wait_for_timeout(1200)
    pg.click("#pzbig"); pg.wait_for_timeout(500); a = snap(pg)
    pg.wait_for_timeout(2500); b = snap(pg)
    assert pg.evaluate("paused") is True
    assert a == b, "state changed while paused"                     # ticks, events, hist, stuck counters, trust, belief, recommendations, messages
    assert pg.is_disabled("#f0") and pg.is_disabled("#demo")
    pg.click("#pz3"); pg.wait_for_timeout(1500); c = snap(pg)       # any pause button resumes everything
    assert pg.evaluate("paused") is False and c["tn"] > b["tn"] and c["hm"][2] != b["hm"][2]


def test_pause_server_mode(server, browser):
    pg, errs = open_page(browser, f"http://localhost:{PORT}/"); spy(pg)
    assert "server" in pg.inner_text("#src").lower()
    check_pause(pg); assert not errs, errs


def test_pause_offline_fallback(browser):
    pg, errs = open_page(browser, "file://" + os.path.join(ROOT, "frontend", "index.html"))
    assert "built-in" in pg.inner_text("#src").lower()
    check_pause(pg); assert not errs, errs


def test_dashboard_uses_server_as_single_source(server, browser):
    pg, errs = open_page(browser, f"http://localhost:{PORT}/"); spy(pg)
    assert pg.evaluate("srv") is True
    pg.wait_for_timeout(1500)
    assert pg.evaluate("window.__r") == 0, "local simulator is still generating data"      # no Math.random in the page: nothing is simulated in the browser
    assert pg.evaluate("window.__n") >= 3
    pg.evaluate("setTruth(1)"); pg.wait_for_timeout(5000)                                    # the truth button changes the SERVER's state
    assert pg.evaluate("truth") == 1 and pg.evaluate("belief[1]") > .6
    pg.evaluate("toggleFail(1)"); pg.wait_for_timeout(1500)
    assert pg.evaluate("quar[1]") == 1 and pg.evaluate("stat[1]") == "offline"                # fault injected on the server, detected by the server
    pg.evaluate("toggleFail(3)"); pg.wait_for_timeout(1500)                                  # humidity: nothing can reconstruct it
    assert pg.evaluate("unav[3]") == 1 and "No info" in pg.inner_text("#vl3") and pg.evaluate("unav[1]") == 0   # the SERVER decides "unavailable"
    assert "Inferred" in pg.inner_text("#vl1") and pg.evaluate("srvAl") is not None and pg.evaluate("srvGate") is not None
    assert "transformer" in pg.inner_text("#mdl") and "Agreement" in pg.inner_text("#mdl")
    assert pg.evaluate("window.__r") == 0, "browser computed something randomly (VOI or simulation) while a sensor was down"
    pg.click("#reset"); pg.wait_for_timeout(1200)
    assert pg.evaluate("truth") == 0 and pg.evaluate("quar[1]") == 0
    assert not errs, errs


def alerts_for(pg):
    return pg.evaluate("alerts().map(a=>[a.sensor,a.sev,a.title])")


FAULTS = [("toggleDeg(3)", "Humidity", "Noisy readings", {"medium", "high"}, 9000),
          ("toggleStuck(2)", "Power", "Frozen sensor", {"high"}, 3500),
          ("toggleFail(1)", "Vibration", "Offline: no data", {"high"}, 1500),
          ("toggleGlitch(0)", "Temperature", "Impossible reading", {"high"}, 1500),
          ("toggleNaN(4)", "Acoustic", "Invalid reading (NaN or Infinity)", {"critical"}, 1500)]


def run_alert_checks(pg, errs):
    for call, sensor, title, sevs, wait in FAULTS:
        pg.click("#reset"); pg.wait_for_timeout(500)
        pg.evaluate(call); pg.wait_for_timeout(wait)
        got = [a for a in alerts_for(pg) if a[0] == sensor]
        assert got and got[0][2] == title and got[0][1] in sevs, (call, alerts_for(pg))
        pg.evaluate("document.querySelector('#nav [data-p=rec]').click()"); pg.wait_for_timeout(400)
        assert title in pg.inner_text("#recs") and any(t in pg.inner_text("#recs") for t in ("Critical", "High", "Medium"))   # Insights page
        pg.evaluate("document.querySelector('#nav [data-p=ov]').click()"); pg.wait_for_timeout(400)
        assert title in pg.inner_text("#alr")                                                                                  # Dashboard card
        bad = pg.evaluate("[...document.querySelectorAll('[id^=vl],[id^=rl],#k1,#k2,#k3,#k4,#conf,#hv,#rconf,#why')].map(e=>e.textContent).filter(t=>/NaN|Infinity|undefined/.test(t))")
        assert not bad, bad                                                                                                   # no NaN / Infinity leaks into the UI
    pg.click("#reset"); pg.wait_for_timeout(500)
    for call, *_ in FAULTS[1:]: pg.evaluate(call)                                                                              # 4 sensors unavailable at once
    pg.wait_for_timeout(4500)                                                                                                  # a frozen sensor needs 10 identical readings (about 3 s)
    assert ("System", "critical", "4 of 5 sensors unavailable") in [tuple(a) for a in alerts_for(pg)]
    assert not errs, errs


def test_alerts_server_mode(server, browser):
    pg, errs = open_page(browser, f"http://localhost:{PORT}/"); run_alert_checks(pg, errs)


def test_alerts_offline_fallback(browser):
    pg, errs = open_page(browser, "file://" + os.path.join(ROOT, "frontend", "index.html")); run_alert_checks(pg, errs)


# ---- failure scenarios, diagnosis, reliability, branding (server mode AND the offline fallback) ----
SCN = [("power", "Power Failure", "confirmed", 9000), ("network", "Network Failure", "confirmed", 6000), ("hardware", "Sensor Hardware Failure", "confirmed", 4000),
       ("firmware", "Firmware / Software Failure", "confirmed", 4000), ("unknown", "Unknown Failure", "unknown", 4000)]


def fresh(pg):
    pg.click("#nav [data-p=ov]"); pg.click("#reset"); pg.wait_for_timeout(400)


def run_scenario_checks(pg, errs):
    assert pg.locator("#nav [data-p=rec]").count() == 1 and pg.locator("aside .logo").count() == 0   # one compact Insights entry, no big sidebar branding block
    assert pg.locator(".top .brand img").evaluate("i=>i.complete&&i.naturalWidth>0")                 # header logo loads
    pg.click("#nav [data-p=lab]"); pg.select_option("#fs", "1")
    for cat, label, status, wait in SCN:
        fresh(pg); pg.click("#nav [data-p=lab]"); pg.select_option("#fs", "1"); pg.select_option("#fc", "full"); pg.wait_for_timeout(300)
        pg.click(f"#scn button[data-c={cat}]"); pg.wait_for_timeout(wait)
        d = pg.evaluate("dgx[1]"); assert d and d["category"] == cat and d["status"] == status, (cat, d)
        assert pg.evaluate("stat[1]") == "offline" and ("Cause Unknown" if cat == "unknown" else label) in pg.inner_text("#fd")
        pg.click("#nav [data-p=ov]"); pg.wait_for_timeout(400)
        assert ("Cause Unknown" if cat == "unknown" else label) in pg.inner_text("#dg1") and pg.inner_text("#rl1") == "Not measurable"
        assert pg.evaluate("alerts().find(a=>a.sensor=='Vibration').cause") == ("Cause Unknown" if cat == "unknown" else f"{label} confirmed")
        assert pg.evaluate("SFD.ACTIONS[alerts().find(a=>a.sensor=='Vibration').category][0]") in pg.inner_text("#ract")
        pg.click("#nav [data-p=lab]"); pg.click(f"#scn button[data-c={cat}]"); pg.wait_for_timeout(5000)   # reversible: same button ends it
        assert pg.evaluate("stat[1]") != "offline" and pg.evaluate("quar[1]") == 0 and not pg.evaluate("scnS[1]")
    fresh(pg); pg.click("#nav [data-p=lab]"); pg.select_option("#fs", "1"); pg.select_option("#fc", "none"); pg.click("#scn button[data-c=power]"); pg.wait_for_timeout(9000)
    d = pg.evaluate("dgx[1]"); assert d["status"] == "unknown" and d["confidence"] is None       # same failure, no telemetry: no guess
    bad = pg.evaluate("[...document.querySelectorAll('[id^=vl],[id^=rl],[id^=dg],#fd')].map(e=>e.textContent).filter(t=>/NaN|Infinity|undefined|null/.test(t))"); assert not bad, bad
    assert not errs, errs


def test_scenarios_server_mode(server, browser):
    pg, errs = open_page(browser, f"http://localhost:{PORT}/"); run_scenario_checks(pg, errs)


def test_scenarios_offline_fallback(browser):
    pg, errs = open_page(browser, "file://" + os.path.join(ROOT, "frontend", "index.html")); run_scenario_checks(pg, errs)


def test_reliability_shows_insufficient_data_first(browser):
    pg, errs = open_page(browser, "file://" + os.path.join(ROOT, "frontend", "index.html"))
    pg.click("#reset"); pg.wait_for_timeout(600)
    assert "Insufficient Data" in pg.inner_text("#rl0") and "of 20 valid readings" in pg.inner_text("#rs0")
    pg.wait_for_timeout(9000); assert pg.inner_text("#rl0").endswith("%") and not errs, errs
