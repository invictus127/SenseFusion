"""Live stream:  uvicorn server:app --reload   then open http://localhost:8000
WebSocket /ws sends JSON each 250 ms; every number in it comes from sensefusion/engine.py. Client may send
{"truth":k}, {"fail":i}, {"deg":i}, {"stuck":i}, {"glitch":i}, {"nan":i}, {"inf":i} (each toggles a demo fault),
{"pause":true|false} (stops ALL simulation, fusion and detection until resumed; the server answers at once with
{"ack":true,"paused":<its real state>}; while paused every other control except reset is ignored) and {"reset":1}.
Failure Lab scenarios (sensefusion/scenarios.py): {"scenario":{"i":0,"cat":"power","cov":"full"}} starts one of the seven
failure categories on sensor i (cat: power network hardware environmental firmware data_quality unknown; cov: full limited none
= how much diagnostic telemetry the device reports); {"scenario":{"i":0,"cat":null}} or {"clear":i} ends it, {"clear_all":1} ends all.
A scenario is reversible: the sensor returns to normal and re-earns trust. The system is never told which scenario is running;
it sees only the readings and the simulated telemetry, and diagnoses from those.
SENSEFUSION_AR=0.8 makes the simulated sensor noise autocorrelated (like real sensors); default 0 = independent noise."""
import asyncio, json, math, os
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.staticfiles import StaticFiles
from sensefusion.simulator import STATES, SENSORS, HI, LO, SDS, sample, sample_ar
from sensefusion.engine import Engine, models
from sensefusion import scenarios as scn

MODELS = models()
AR_RHO = min(max(float(os.environ.get("SENSEFUSION_AR", 0)), 0.0), .95)

app = FastAPI()
HERE = os.path.dirname(os.path.abspath(__file__))
_IMP = {}


def clean(o):
    """JSON cannot carry NaN/Infinity (the browser's JSON.parse rejects them): send null instead."""
    if isinstance(o, float): return o if math.isfinite(o) else None
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    return o


def imputers():
    """Fit the reconstruction models once, on first use (Random Forest takes a few seconds)."""
    if not _IMP:
        from sensefusion.realdata import load_machine
        from sensefusion.imputers import build
        d = load_machine()
        _IMP.update(models=build(d["Xtr"], d["ytr"]), d=d)
    return _IMP


def parse_row(body, n=9):
    """Validate a sensor row. null = missing. NaN / +-Infinity (accepted by Python's JSON parser) = a REPORTED invalid
    reading: rejected, never used, listed under `invalid`. Anything else that is not a number is a 422, not a crash."""
    row = body.get("row") if isinstance(body, dict) else None
    if not isinstance(row, list) or len(row) != n: raise HTTPException(422, f"row must be a list of {n} numbers (null = missing)")
    x, bad = np.full(n, np.nan), []
    for j, v in enumerate(row):
        if v is None: continue
        if isinstance(v, bool) or not isinstance(v, (int, float)): raise HTTPException(422, f"row[{j}] is not a number")
        if math.isfinite(v): x[j] = float(v)
        else: bad.append(j)
    return x, bad


@app.get("/api/benchmark")
def benchmark():
    """Results of benchmark.py (four models x 10/30/50% missing x both real datasets)."""
    return json.load(open(os.path.join(HERE, "results", "benchmark.json")))


@app.post("/api/reconstruct")
def reconstruct(body: dict):
    """Body: {"row": [footfall, tempMode, AQ, USS, CS, VOC, RP, IP, Temperature]} raw units, null = missing.
    Returns every model's estimate for the missing sensors (SenseFusion also returns a 90% band)."""
    I = imputers(); d = I["d"]
    x, bad = parse_row(body)
    if x[0] < 0: bad.append(0); x[0] = np.nan          # footfall cannot be negative: invalid, not clamped
    if x[0] == x[0]: x[0] = np.log1p(x[0])
    z = ((x - d["mu"]) / d["sd"])[None]
    back = lambda a: np.where(np.arange(len(a)) == 0, np.expm1(a * d["sd"][0] + d["mu"][0]), a * d["sd"] + d["mu"])
    out = {"missing": [d["cols"][j] for j in np.where(np.isnan(z[0]))[0]], "invalid": [d["cols"][j] for j in bad], "models": {}}
    for name, f in I["models"].items():
        est, sd = f(z)
        r = {d["cols"][j]: float(back(est[0])[j]) for j in np.where(np.isnan(z[0]))[0]}
        if sd is not None:
            lo, hi = est[0] - 1.645 * sd[0], est[0] + 1.645 * sd[0]
            r = {c: {"value": v, "lo": float(back(lo)[d["cols"].index(c)]), "hi": float(back(hi)[d["cols"].index(c)])} for c, v in r.items()}
        out["models"][name] = r
    return clean(out)


@app.post("/api/explain")
def explain_machine(body: dict):
    """Body: {"row": [footfall, tempMode, AQ, USS, CS, VOC, RP, IP, Temperature]} raw units, null = missing.
    Evidence for failure risk on the REAL machine data. Its label is only fail / no fail, so no cause is named."""
    from sensefusion.nb import GaussNB, explain_binary
    I = imputers(); d = I["d"]
    if "nb" not in I: I["nb"] = GaussNB().fit(d["Xtr"], d["ytr"])
    x, bad = parse_row(body)
    if x[0] < 0: bad.append(0); x[0] = np.nan          # footfall cannot be negative: invalid, not clamped
    if x[0] == x[0]: x[0] = np.log1p(x[0])
    return clean({**explain_binary(I["nb"], (x - d["mu"]) / d["sd"], d["cols"]), "invalid": [d["cols"][j] for j in bad]})


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    n = len(SENSORS)
    rng = np.random.default_rng()
    wake = asyncio.Event()                         # pause / reset interrupt the 250 ms wait so the answer is immediate

    def fresh():
        return ({"truth": 0, "fail": [False] * n, "deg": [False] * n, "stuck": [None] * n, "glitch": [False] * n,
                 "nan": [False] * n, "inf": [False] * n, "paused": False, "eps": np.zeros(n),
                 "scn": [None] * n, "tele_on": [False] * n}, Engine(seed=int(rng.integers(1 << 30))))
    st, eng = fresh()

    def idx(v, size):
        if isinstance(v, bool): raise TypeError(v)
        i = int(v)
        if not 0 <= i < size: raise IndexError(i)   # a bad index must not crash the stream (truth=9) or flip sensor -1
        return i

    async def reader():
        try:
            while True:
                text = await sock.receive_text()      # a disconnect raises here and ends the reader
                try:
                    m = json.loads(text)
                    if "pause" in m:
                        if not isinstance(m["pause"], bool): raise TypeError("pause must be true or false")   # "false" must not mean paused
                        st["paused"] = m["pause"]; st["ack"] = True; wake.set()
                    if "reset" in m: st["reset"] = True; st["ack"] = True; wake.set()
                    if st["paused"]: continue              # paused = frozen: nothing else may change the system until resume or reset
                    if "truth" in m: st["truth"] = idx(m["truth"], len(STATES))
                    for k in ("deg", "fail", "glitch", "nan", "inf"):
                        if k in m: st[k][idx(m[k], n)] ^= True
                    if "scenario" in m:
                        sc = m["scenario"]
                        if not isinstance(sc, dict): raise TypeError(sc)
                        i = idx(sc.get("i"), n); cat, cov = sc.get("cat"), sc.get("cov", "full")
                        if cat is None: st["scn"][i] = None
                        elif cat in scn.CATS and cov in scn.COVERAGE:
                            st["scn"][i] = {"cat": cat, "cov": cov, "t": 0}
                            if cov != "none": st["tele_on"][i] = True     # a device that reports telemetry keeps reporting it after the scenario ends
                        else: raise ValueError(cat)
                    if "clear" in m: st["scn"][idx(m["clear"], n)] = None
                    if "clear_all" in m: st["scn"] = [None] * n
                    if "stuck" in m:                       # freeze at the next value, flip back to release
                        i = idx(m["stuck"], n); st["stuck"][i] = "arm" if st["stuck"][i] is None else None
                except (ValueError, TypeError, IndexError, KeyError, AttributeError):
                    continue                               # ignore one malformed message, keep listening
        except Exception:
            pass

    task = asyncio.create_task(reader())
    try:
        while True:
            if st.pop("reset", False):                 # Reset: fresh state, not paused
                st, eng = fresh(); st["ack"] = True
            if st.pop("ack", False):
                await sock.send_text(json.dumps({"ack": True, "paused": st["paused"]}))
            if st["paused"]:                           # Pause stops everything: no sampling, fusion, detection or data messages
                try: await asyncio.wait_for(wake.wait(), .5)
                except asyncio.TimeoutError: pass
                wake.clear(); continue
            fx = [None] * n                            # per sensor: what the running scenario does to it this tick
            for i in range(n):
                if st["scn"][i]: st["scn"][i]["t"] += 1; fx[i] = scn.step(st["scn"][i]["cat"], st["scn"][i]["t"], st["scn"][i]["cov"])
            nm = [max(4 if d else 1, fx[i]["noise"] if fx[i] else 1) for i, d in enumerate(st["deg"])]
            if AR_RHO: x, st["eps"] = sample_ar(st["truth"], rng, st["eps"], AR_RHO, nm)
            else: x = sample(st["truth"], rng, nm)
            for i in range(n):
                if fx[i] and fx[i]["drift"]: x[i] = float(np.clip(x[i] + fx[i]["drift"] * SDS[i], LO[i], HI[i]))   # calibration drift: slow, in the sensor's own units
            for i in range(n):                         # demo faults: the system is never told which one is active
                if st["stuck"][i] == "arm": st["stuck"][i] = float(x[i])
                if st["stuck"][i] is not None: x[i] = st["stuck"][i]
                if st["glitch"][i]: x[i] = HI[i] * 1.3  # impossible, like the 149.6 in the real series
                if st["nan"][i]: x[i] = np.nan          # reported as NaN (not a gap): flagged invalid
                if st["inf"][i]: x[i] = np.inf
            off = np.array([bool(st["fail"][i]) or bool(fx[i] and fx[i]["offline"]) for i in range(n)])   # a scenario that silences a sensor acts like a failed link
            raw = np.where(off, np.nan, x)
            tele = [fx[i]["tele"] if fx[i] else (scn.nominal() if st["tele_on"][i] else None) for i in range(n)]
            msg = eng.step(raw, invalid=np.array(st["nan"]) & ~off, telemetry=tele)
            msg["paused"] = False; msg["truth"] = st["truth"]
            msg["faults"] = {"fail": st["fail"], "deg": st["deg"], "stuck": [v is not None for v in st["stuck"]], "glitch": st["glitch"], "nan": st["nan"], "inf": st["inf"],
                          "scenario": [None if s is None else {"cat": s["cat"], "cov": s["cov"], "t": s["t"]} for s in st["scn"]]}
            msg["models"] = {"bayes": True, "transformer": len(eng.nets)}
            await sock.send_text(json.dumps(clean(msg), allow_nan=False))
            try: await asyncio.wait_for(wake.wait(), .25)
            except asyncio.TimeoutError: pass
            wake.clear()
    finally:
        task.cancel()


app.mount("/", StaticFiles(directory=os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend"), html=True), name="frontend")
