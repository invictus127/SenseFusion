

<p align="center">
  <img src="frontend/sensefusion-logo.png" alt="SenseFusion" width="260">
</p>

# 🔍 SenseFusion – AI for Missing-Sensor Intelligence

> **Don't just detect missing sensors. Reconstruct what they cannot see.**

*Adaptive intelligence. Even when sensors fail.*

--- <img width="1896" height="867" alt="image" src="https://github.com/user-attachments/assets/117b4cb7-7696-4ec1-b29e-3fcc2f258fbe" />

## 🚀 Overview

Real-world AI systems rarely operate with perfect sensor availability. Sensors can fail, become noisy, freeze, or disconnect unexpectedly.

Traditional monitoring systems simply report that a sensor is unavailable.

**SenseFusion takes a different approach.**

It is an AI-powered missing-sensor intelligence system that detects sensor failures, evaluates the reliability of available sensors, reconstructs missing information, and quantifies the uncertainty of its predictions.

Most importantly, SenseFusion distinguishes between information that is **actually measured** and information that is **inferred by AI**. Every value on screen is tagged `measured`, `inferred` or `unavailable`, and an inferred value is never shown as if it were observed.

## 🎯 Problem Statement

> **How can an intelligent system continue operating when one or more sensors become unavailable?**

SenseFusion addresses this challenge through adaptive multimodal sensor fusion, uncertainty-aware reconstruction, and sensor reliability estimation.

| What systems do today | What goes wrong |
|---|---|
| Show "sensor unavailable" | The operator is blind exactly when something is wrong |
| Fill the gap with the last or average value | A made-up number looks like a real measurement |
| Keep trusting a degraded sensor | Bad data silently poisons every decision downstream |
<img width="1896" height="867" alt="image" src="https://github.com/user-attachments/assets/04d70e09-acec-4736-8058-c0741d0bcace" />

## ✨ Key Features

- **Sensor Failure Detection:** Identifies offline, stuck, impossible and degraded sensor readings. Bad sensors are quarantined from the fusion automatically.
- **Adaptive Sensor Trust:** Dynamically evaluates the reliability of available sensors, using how well each one agrees with the others.
- **Missing Information Reconstruction:** Estimates missing readings using Bayesian fusion and a masked multimodal Transformer ensemble.
- **Uncertainty Quantification:** Provides prediction variance and a 90% uncertainty interval on every reconstructed value.
- **Historical Context:** Uses temporal AR(1) correction to improve short-term reconstruction during an outage.
- **Failure Diagnosis:** Explains failure patterns using available sensor data and simulated device telemetry (heartbeat, voltage, network, self-test, environment, logs). Each diagnosis is rated Confirmed, Suspected or Unknown, and a cause is never invented.
- **Sensor Recovery:** Gradually restores trust when failed sensors return. A flapping sensor is trusted less each time, and a sensor that returns noisy stays capped.
- **Confidence-Gated Decisions:** Decides whether to **act**, **verify** or **escalate** to human review.
- **Explainable by design:** An evidence table shows, in bits, how much each sensor pushes toward each machine state. The rows add up exactly to the belief.
<img width="1590" height="857" alt="image" src="https://github.com/user-attachments/assets/a2bdb58a-6f00-411b-bcc5-3463a4b9b8ea" />

## 🧠 How It Works

1. **Sensor Monitoring:** Continuously monitors five sensor channels (temperature, vibration, power, humidity, acoustic).
2. **Failure Detection:** Identifies missing, noisy, frozen or invalid readings.
3. **Reliability Assessment:** Evaluates the trustworthiness of the remaining sensors.
4. **AI Reconstruction:** Uses Bayesian fusion and Transformer-based estimates to reconstruct missing information.
5. **Uncertainty Estimation:** Calculates the uncertainty associated with reconstructed values.
6. **Confidence Gating:** Determines whether the prediction is reliable enough to use.
7. **Recovery:** Recalibrates sensor trust when the missing sensor becomes available again.

```
 raw readings + optional device telemetry
            |
            v
   1-2  Sensor health      offline / impossible / stuck / degraded -> quarantine
            |
            v
   3    Adaptive trust     per-sensor, from leave-one-out agreement
            |
            v
   4-5  Bayesian fusion + transformer ensemble  ->  value + 90% band
            |
            v
        Temporal AR(1) correction on each sensor's own residuals
            |
            v
   6    Confidence gate    ->  ACT  /  VERIFY  /  ESCALATE
            |
            v
   7    Recovery           probation, then trust is re-earned gradually
```

The whole pipeline lives in `sensefusion/engine.py`. The server (`server.py`) is a thin FastAPI WebSocket wrapper that streams a JSON frame every 250 ms.

## 📡 The Dashboard

One standalone page (`frontend/index.html`), no build step.

| Page | What you get |
|---|---|
| **System Monitoring** | Live waveforms for all five sensors, health score, machine-state belief, a status chip per sensor, and a pause/resume toggle on every chart |
| **Failure Lab** | Inject a fault on any sensor (power, network, hardware, environmental, firmware, data quality, unknown), watch SenseFusion react, then reverse it |
| **Model Analytics** | Reconstruction accuracy and band calibration for the models |
| **Insights** | Prioritised alerts, the recommended action, and which sensor to restore first |
| **Reports** | Exportable summary of the run |

The **bell icon** next to the user avatar opens a small popup naming the sensors that are failing right now, with a red dot whenever at least one is.

If the backend is unreachable, the dashboard falls back to its own in-browser simulator and says so in the header, so a demo never shows a dead screen.

## 📊 Results

All numbers come from scripts in this repo and are saved in `results/`.

**Simulator (five sensors, four hidden machine states)** 
<img width="1602" height="758" alt="image" src="https://github.com/user-attachments/assets/c6259e45-8cec-428d-ab4e-6b694720932e" />


| Sensors missing | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| State accuracy | 99.8% | 97.8% | 93.0% | 84.3% | 69.8% |

- **Honest uncertainty:** bands claimed at 50 / 80 / 90 / 95% contain the true reading about 52 / 82 / 91 / 95% of the time.
- **Fault detection:** 0 false alarms in 99,000 healthy sensor-ticks. Silent 4x noise is flagged in a median of 6 to 17 ticks on all five sensors. State accuracy stays at 99.5 to 99.9% with one sensor faulty.
- **Confidence gate:** `act` covers 64% of ticks at 99.8% accuracy, `verify` covers 32% at 93.9%, and `escalate` covers 4% at 66.5%. The gate sends the uncertain cases to a human.
- **Temporal memory:** with autocorrelated noise, one tick into an outage the error drops from 0.91 to 0.62 standard deviations and the band tightens from 1.69 to 1.20.

**Real data**

- **Machine failure data (944 rows, 9 sensors):** about 91% failure accuracy with every sensor, about 82% with five missing.
- **Real temperature series (13 months, 5-minute samples):** 3,129 real outages, stuck runs and a 149.6 sentinel value, used to test fault signatures and outage forecasting.

## ⚠️ Honest Limits

- Simulator results show the maths is consistent, because the simulator is built from the same Gaussians the model assumes. They do not prove a real machine behaves the same way.
- On the real temperature series, simple hold-last beats the AR correction, and its 3-hour band is overconfident (71% coverage for a 90% band). Interpolation beats every learned model there.
- On the real machine data only VOC and AQ are recoverable from the other sensors. The rest stays close to mean fill.
- The synthetic machine dataset has no usable failure signal (AUC 0.48), so it is used only for realistic value ranges.
- Health labels are patterns, not root causes. Telemetry thresholds (2.7 V, -85 dBm, 70 C) are demo values, and device telemetry is simulated.
- The server has no real-sensor ingestion endpoint yet, and no auth or persistence.

See `docs/BACKEND.md` for details and `docs/MODULES.md` for the per-module reference.

## ⚡ Quick Start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn server:app --reload
```

Open **http://localhost:8000**. No server? Open `frontend/index.html` directly and the built-in simulator runs.

With Docker:

```bash
docker build -t sensefusion . && docker run -p 8000:8000 sensefusion
```

**Reproduce the numbers**

```bash
python evaluate.py            # state accuracy as 0-4 sensors go missing
python calibration.py         # are the bands honest?
python fault_eval.py          # false alarms, detection latency
python gate_eval.py           # does the gate separate reliable from unreliable?
python temporal_live_eval.py  # outage forecasts with and without memory
python benchmark.py           # SenseFusion vs mean fill, KNN, Iterative, Random Forest
python temporal.py            # the real temperature series
python train.py               # train the transformer ensemble (needs torch)
pytest -q                     # pip install -r requirements-dev.txt
```

## 🎬 60-Second Demo

1. Open **System Monitoring** and let the five sensors run. Everything reads `measured`.
2. Go to **Failure Lab**, pick a sensor, and trigger a fault.
3. Return to the dashboard. The sensor turns `inferred` with a band, the bell shows a red dot, and the popup names the failing sensor.
4. Open **Insights** to see the diagnosis, how confident it is, and which sensor to restore first.
5. Clear the fault and watch trust come back gradually instead of instantly.
6. Fault a second sensor and watch the gate move from `act` toward `verify` and `escalate`.

## 🗂️ Project Layout

| Path | Role |
|---|---|
| `sensefusion/engine.py` | One tick of the whole pipeline |
| `sensefusion/bayes.py` | Bayesian fusion, per-sensor trust, reconstruction, evidence table |
| `sensefusion/model.py` | Masked multimodal transformer, mean and variance per sensor |
| `sensefusion/health.py` | Offline / impossible / stuck / degraded detection |
| `sensefusion/diagnosis.py`, `scenarios.py` | Failure diagnosis and the Failure Lab scenarios |
| `sensefusion/reliability.py` | Reliability from valid readings only |
| `sensefusion/hybrid.py`, `temporal_live.py` | Confidence gate and temporal memory |
| `sensefusion/imputers.py`, `benchmark.py` | Baseline comparison on real data |
| `server.py` | FastAPI WebSocket stream and REST helpers |
| `frontend/` | The dashboard and its in-browser fallback |
| `data/`, `results/`, `docs/`, `tests/` | Datasets, saved results, backend reference, test suite |

## 🛣️ Roadmap

- Learned sensor-health classifier trained on injected faults
- Live ingestion from real hardware (ESP32 with MPU6050 and a mic over MQTT)
- Calibration chart inside the dashboard
- Validation on a real multi-sensor dataset with ground-truth failures

---

<p align="center"><b>SenseFusion</b>: the system that tells you what it knows, what it guessed, and when to ask a human.</p>

