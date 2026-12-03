# SenseFusion: AI for missing-sensor intelligence

When a sensor fails, SenseFusion doesn't say "sensor unavailable". It reasons about the missing information,
labels it as **inferred** (never as observed), attaches an uncertainty band, and recalibrates when the sensor returns.

## Pieces
| File | Role |
|---|---|
| `sensefusion/simulator.py` | Machine-room simulator: 4 sensors (camera, mic, vibration, temperature) driven by a hidden state |
| `sensefusion/bayes.py` | Classical baseline: Bayesian fusion, per-sensor trust, mixture-based reconstruction |
| `sensefusion/model.py` | Neural core: masked multimodal transformer, outputs mean + variance per sensor, ensemble for uncertainty |
| `train.py` | Trains the ensemble with random modality dropout |
| `evaluate.py` | Table: mean-fill vs Bayes vs neural as 0-3 sensors go missing, incl. 90% band coverage |
| `server.py` | FastAPI WebSocket stream (measured vs inferred, bands, belief, confidence) |
| `frontend/index.html` | Standalone dashboard prototype (runs its own in-browser simulator) |

## Run
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python evaluate.py            # baselines only, works without training
python train.py               # then evaluate.py includes the neural model
uvicorn server:app --reload   # http://localhost:8000 serves the prototype; /ws streams live JSON
```

## Roadmap
- [ ] Point the dashboard at `/ws` instead of its built-in simulator
- [ ] Calibration chart (coverage vs confidence level)
- [ ] Learned sensor-health classifier (healthy / noisy / stuck / dead) trained on injected faults
- [ ] Temporal memory (GRU) for historical context
- [ ] "Which sensor should come back first?" (value of information)
- [ ] Real data: ESP32 + MPU6050 + mic over MQTT, or a public vibration/sound dataset
- [ ] Confidence-gated action: act above a threshold, escalate to a human below it
