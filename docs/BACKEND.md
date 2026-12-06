# SenseFusion backend

Python 3 + FastAPI (WebSocket) + NumPy + PyTorch. No database; state is in memory per connection.

## Layout
- `server.py` FastAPI app, I/O only. `/ws` streams JSON every 250 ms, `/` serves `frontend/`.
- `sensefusion/engine.py` one tick of the pipeline (health -> adaptive trust -> Bayes + transformer -> temporal correction -> gate -> alerts). `hybrid.py` transformer filter, gate, source classes. `temporal_live.py` per-sensor AR(1) memory.
- `sensefusion/simulator.py` Stage 1 machine monitor: temperature, vibration, power, humidity, acoustic; states Normal, Overload, Bearing wear, Cooling fault.
- `sensefusion/bayes.py` Bayesian fusion: sticky prior (0.92 prev + 0.08 base rates), per-sensor trust from leave-one-out agreement, mixture-based reconstruction with 90% band (1.645 sd), `on_restore` resets trust to 0.2.
- `sensefusion/nb.py` Gaussian naive Bayes with NaN = missing, fitted from data. `explain_binary` gives per-sensor evidence for fail vs no fail.
- `sensefusion/health.py` `SensorHealth`: per-sensor streaming status (offline, impossible, stuck, degraded, healthy). `STUCK_N = 10` identical readings; range = simulator `LO`/`HI`. `QUARANTINE` statuses are removed from the fusion input.
  Optional `ref=(state_means, sd)` turns on a self-check: squared distance to the nearest normal state over the last 20 readings; above `NOISE_LIMIT = 60` (chi-square 99.999th percentile) the sensor is `degraded` and its trust is capped at `NOISY_TRUST_CAP = 0.3`. Needed because trust is agreement with the other sensors, which is meaningless for a sensor that carries no information about them (humidity). Off when `ref` is omitted. The dashboard mirrors it (`noisy()` in `index.html`).
- `bayes.explain(obs, prior, rel)` evidence table in bits (log2), centred per sensor so + pushes toward a state and - away. Same formula as `BayesFusion.posterior`, so prior + sensor rows sum to the belief. Also writes the summary sentence (leader vs runner-up, strongest sensor, missing sensor that would settle it).
- `sensefusion/model.py` Masked multimodal transformer (per-sensor encoders, learned mask token, 2 layers, width 32). Outputs mean + log-variance per sensor and a state head. Ensemble variance = mean variance + disagreement of means.
- `sensefusion/realdata.py` loaders for the real datasets in `data/`.
- `train.py` / `train_machine.py` train ensembles with random sensor dropout. `evaluate.py` / `evaluate_real.py` / `temporal.py` / `audit_data.py` produce the tables.

## WebSocket API
Client to server: `{"truth": k}`, `{"fail": i}` (toggle sensor offline), `{"deg": i}` (toggle heavy noise), `{"stuck": i}` (freeze at last value), `{"glitch": i}` (report an impossible value), `{"nan": i}`, `{"inf": i}` (report NaN / Infinity), `{"pause": true|false}` (strict booleans; the server answers `{"ack":true,"paused":..}` at once, sends no data and ignores every other control except reset while paused), `{"reset": 1}`. The system is never told which fault is active; it detects the pattern. Indices are range-checked and a malformed message is ignored, so one bad message cannot stop the stream.
Server to client (every 250 ms):
```json
{"states": ["Normal","Overload","Bearing wear","Cooling fault"],
 "sensors": [{"name":"vibration","unit":"mm/s","source":"inferred","value":57.2,"lo":52.1,"hi":62.3,"trust":null,"status":"stuck","message":"Same value 57.2 mm/s for 12 readings in a row. Pattern consistent with a frozen sensor: inspect it."}],
 "belief": [0.1,0.7,0.15,0.05], "confidence": 0.62, "truth": 1, "neural": null,
 "evidence": {"states": [...], "prior_bits": [...], "rows": [{"sensor":"power","unit":"kW","value":15.1,"trust":0.97,"bits":[-9.1,8.0,2.6,-7.2]}], "total_bits": [...], "posterior": [...], "top":"Overload", "runner_up":"Bearing wear", "summary":"Power 15.1 kW favours Overload over Bearing wear by about 25 to 1. Vibration is missing, so the remaining doubt is Overload versus Bearing wear."}}
```
`source` is one of three: **measured** (valid reading, has `trust`), **inferred** (reconstructed: `value`, 90% band `lo`/`hi`, `method` naming what it came from, no `trust`), **unavailable** (the other sensors say nothing about it: `value`, `lo`, `hi` are null and `reason` says why). Sensors coming back carry `recovery: {phase: probation|regaining, progress}`.
Also in every data message: `gate {decision: act|verify|escalate, confidence, agreement, reasons, predicted_state (null when escalating)}`, `alerts [{sev, sensor, title, action, msg}]`, `voi`, `bayes_belief`, `models`, and `neural` (null when no checkpoints: the transformer's filtered belief, agreement with Bayes, and its own reconstructions as a second opinion).
`belief` equals `bayes_belief` unless `SENSEFUSION_NN_WEIGHT` > 0 (see below). `SENSEFUSION_AR=0.8` makes the simulated noise autocorrelated.

- `POST /api/explain` with `{"row":[...9 raw sensor values, null = missing]}` returns failure risk and the sensors pushing it, for the real machine data (fail / no fail only, no named cause).

## Reconstruction models (the four from the brief)
`sensefusion/imputers.py` fits mean fill, KNN imputer (k=7), Iterative imputer (BayesianRidge), Random Forest (Iterative imputer with a 40-tree forest) and SenseFusion (naive-Bayes mixture with 90% bands). `benchmark.py` hides readings at 10/30/50% on both real datasets and writes `results/benchmark.json` (MAE, RMSE, R2, band coverage). Temperature track also compares linear interpolation.
- `GET /api/benchmark` returns the results. `POST /api/reconstruct` with `{"row":[footfall,tempMode,AQ,USS,CS,VOC,RP,IP,Temperature]}` (null = missing) returns each model's estimate; SenseFusion adds `lo`/`hi`.
- Headline: on the machine data every model is close to mean fill (only VOC, AQ, USS recoverable); on the temperature series linear interpolation beats all learned models.

## Run
```
pip install -r requirements.txt   # fastapi is pinned: newer releases crashed WebSocket handshakes in my test
python evaluate.py && python evaluate_real.py && python temporal.py && python audit_data.py
python train.py && python train_machine.py     # needs torch
uvicorn server:app --reload                    # http://localhost:8000
pytest -q                                      # pip install -r requirements-dev.txt
docker build -t sensefusion . && docker run -p 8000:8000 sensefusion
```

## Measured results
- Simulator (Bayes, 5 sensors): state accuracy 99.8% / 97.8% / 93.0% / 84.3% / 69.8% with 0-4 sensors missing; 90% bands cover 89-90% of true values.
- Calibration (`calibration.py`): claimed 50 / 80 / 90 / 95% bands contain the true reading 52 / 82 / 91 / 95% of the time with 1-3 sensors missing. Humidity cannot be reconstructed (standardized RMSE 1.00), so its band stays wide.
- Faults (`fault_eval.py`, 10 seeds): 0 false alarms in 99,000 healthy sensor-ticks. Silent noise (x4) is flagged in a median of 6-17 ticks for all five sensors (before the self-check, humidity was never flagged: 0/30, trust stayed near 70-100%). State accuracy with one sensor faulty stays 99.5-99.9%. After a 50-tick outage with a state change, the 90% band holds the true reading 87-93% of the time (power 86.5%, within noise for 200 trials).
- Real machine data (9 sensors): failure accuracy ~91% with all sensors, ~82% with 5 missing. Only VOC (RMSE 0.73) and AQ (0.88) beat mean-fill.
- Real temperature series: 3,129 outages (longest ~503 h), 8 sentinel values (149.6), ~9% stuck readings. Learned forecaster did not beat hold-last; its 90% bands covered ~82-84%.
- Synthetic machine data: max sensor correlation 0.05, failure AUC 0.48 (noise). Used for ranges only.

## Added in the problem-statement pass (all numbers from the simulator unless stated; scripts in the repo root)
- **Transformer** (3 nets, `checkpoints/`, `python train.py --ensemble 3 --epochs 12 --n 40000`): 0-4 sensors missing, state accuracy equals Bayes (99.9 / 97.9 / 92.9 / 84.5 / 70.0 vs 99.8 / 97.8 / 93.0 / 84.3 / 69.8%), 90% bands cover 90.0-90.6%. On the live stream it is memoryless, so alone it scores 90.9% against Bayes 95.7%; as a scaled likelihood inside its own temporal filter 93.8%. Blending it into the belief lowered accuracy at every weight tried, and into reconstructions raised RMSE ~2%, so the default weight is 0. Its measured use is as a **verifier**: filters agreeing (>= 90% overlap) -> Bayes right 99.2% (97.6% with a noisy sensor); disagreeing (< 70%) -> 66% (56%).
- **Gate** (`gate_eval.py`, 9,600 ticks with random outages): `act` 64% of ticks, 99.8% accurate; `verify` 32%, 93.9%; `escalate` 4%, 66.5%. With a noisy sensor: 99.4 / 93.9 / 54.6%.
- **Temporal correction** (`temporal_live_eval.py`): independent noise -> effect ~0 (RMSE and coverage unchanged within 0.1%). Noise with memory (AR 0.8), 1 tick into an outage: RMSE 0.91 -> 0.62 sd, band 1.69 -> 1.20 sd, coverage 93.2 -> 93.9%, and humidity becomes estimable (107 -> 4 unavailable of 516); 3 ticks: 1.00 -> 0.87; no effect from ~10 ticks. **Real temperature series** (`temporal_real_check.py`, AR part only, trailing-day mean as baseline): RMSE at 5 / 30 / 180 min 0.11 / 0.47 / 1.47 C against 1.47 / 1.50 / 1.63 for the mean alone, but hold-last is better (0.08 / 0.24 / 1.07), and the 90% band covers 99.8 / 97.5 / 71.4%.
- **Adaptive recovery**: first short fault: back above 75% trust in ~7 ticks, as before. After a 120-tick outage ~11 ticks. A sensor flapping 5 on / 5 off: trust at the end of each ON phase 0.65, 0.41, 0.30, 0.24, ... 0.15 (before: 0.65 every time). A sensor that returns noisy stays capped at 30%.
- **Regression**: `fault_eval.py` unchanged (0 false alarms in 99,000 healthy ticks; noise flagged in a median 6-17 ticks).

## Known limitations
- The AR correction is not better than hold-last on the real temperature series and its 3-hour band is overconfident there (71% coverage for a 90% band): the series is non-stationary. The live pipeline's baseline is the cross-sensor prediction, which could not be tested on real multi-sensor data. Its benefit in the live stream is shown only on the simulator with AR(1) noise.
- The simulator is exactly the model Bayes assumes, so no learned model can beat it there: the transformer's value over Bayes (robustness if the real sensors are not Gaussian) is untested. `train_machine.py` and the real-data neural track were not run.
- With strongly autocorrelated noise (rho 0.8) the noise self-check assumes independence and raises 0.55% false alarms (0 for independent noise): `SENSEFUSION_AR` is for evaluation.
- Recovery rates, probation lengths and the fault-memory half-life (~140 ticks) are design choices, tested on simulated faults only. Fault history is per connection and not persisted.
- Pause is per WebSocket connection; if the connection drops the dashboard falls back to its built-in simulator (labelled in the header) and does not reconnect by itself.
- Infinity has a WebSocket injector but no dashboard button. The server has no ingestion endpoint for real sensors: NaN/Infinity handling is tested on the simulated stream and on `/api/reconstruct` and `/api/explain`.
- Sensor-health labels are patterns, not causes. Stuck and impossible thresholds are rules, not learned; a legitimately flat signal would be flagged stuck.
- Calibration and fault numbers come from the simulator, which is built from the same Gaussians the model assumes, so they show the maths is consistent, not that a real machine behaves like it. The self-check also needs a known normal spread per sensor; a real deployment must learn it.
- The evidence table is only as real as the simulator: its four states and sensor patterns are assumptions.
- `train_machine.py` (real-data transformer) is untested. `train.py` and the server's transformer branch are tested.
- `frontend/index.html` is the full dashboard (Dashboard, Failure Lab, Analytics, Insights, Reports). It reads `/ws`; its built-in simulator runs only when the server cannot be reached. Any pause button toggles one global pause (the server holds it); Reset clears it.
- Sensor coupling in the simulator is an assumption. The two real datasets share no timeline, so they are not fused.
- Server loads neural checkpoints only from `checkpoints/`. No auth, persistence or rate limiting.
