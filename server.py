"""Live stream:  uvicorn server:app --reload   then open http://localhost:8000
WebSocket /ws sends JSON each 250 ms. Client may send {"truth":k}, {"fail":i} (toggle), {"deg":i} (toggle)."""
import asyncio, json
import numpy as np
from fastapi import FastAPI, WebSocket
from fastapi.staticfiles import StaticFiles
from sensefusion.simulator import STATES, SENSORS, UNITS, sample
from sensefusion.bayes import BayesFusion

try:
    from sensefusion.model import load_ensemble, ensemble_predict
    MODELS = load_ensemble()
except ImportError:
    MODELS = []

app = FastAPI()


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    st = {"truth": 1, "fail": [False] * 4, "deg": [False] * 4}
    rng, bf = np.random.default_rng(), BayesFusion()

    async def reader():
        try:
            while True:
                m = json.loads(await sock.receive_text())
                if "truth" in m: st["truth"] = int(m["truth"])
                if "deg" in m: st["deg"][int(m["deg"])] ^= True
                if "fail" in m:
                    i = int(m["fail"]); st["fail"][i] ^= True
                    if not st["fail"][i]: bf.on_restore(i)
        except Exception:
            pass

    task = asyncio.create_task(reader())
    try:
        while True:
            x = sample(st["truth"], rng, [4 if d else 1 for d in st["deg"]])
            obs = np.where(st["fail"], np.nan, x)
            belief, recon = bf.step(obs)
            nn_out = None
            if MODELS:
                mu, sd, pr = ensemble_predict(MODELS, obs[None], ~np.isnan(obs[None]))
                nn_out = {"belief": pr[0].tolist(), "recon": {SENSORS[i]: [float(mu[0, i]), float(sd[0, i])] for i in recon}}
            sensors = []
            for i, name in enumerate(SENSORS):
                miss = i in recon
                sensors.append({"name": name, "unit": UNITS[i], "source": "inferred" if miss else "measured",
                                "value": float(recon[i][0] if miss else obs[i]),
                                "lo": float(recon[i][0] - 1.645 * recon[i][1]) if miss else None,
                                "hi": float(recon[i][0] + 1.645 * recon[i][1]) if miss else None,
                                "trust": None if miss else float(bf.rel[i])})
            H = -(belief * np.log(belief + 1e-12)).sum() / np.log(4)
            await sock.send_text(json.dumps({"states": STATES, "sensors": sensors, "belief": belief.tolist(),
                                             "confidence": float(1 - H), "truth": st["truth"], "neural": nn_out}))
            await asyncio.sleep(.25)
    finally:
        task.cancel()


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
