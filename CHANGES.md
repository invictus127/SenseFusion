# Changes from the uploaded version (audit pass)

Nothing was removed or rewritten. Defaults are unchanged: without `ref=` the new health check is off.

| Area | Change | Why |
|---|---|---|
| `sensefusion/health.py` | Optional `ref=(state_means, sd)` self-check; `noisy()`; `NOISY_TRUST_CAP` | Humidity noise x4 was never flagged (0/30) and stayed "healthy" at ~70-100% trust: trust is agreement with other sensors, which is meaningless for a sensor that carries no information about them |
| `server.py` | Passes `ref`, caps trust of a noisy sensor; ranges-checks client messages | `{"truth": 9}` crashed the sampler, and any bad message silently killed the control channel |
| `frontend/index.html` | Same self-check in the JS engine; reason-specific messages; mobile `minmax(0,1fr)`; Model Analytics tables scroll; header named a file that does not exist (`machine_failure_dataset.csv` -> `machine_monitor_synthetic.csv`) | Page scrolled sideways on a phone (586 px in a 390 px viewport) |
| `calibration.py`, `fault_eval.py` (+ `results/*.json`) | New | Coverage at 50/80/90/95%; false alarms, latency, accuracy under faults, band check on restore |
| `tests/` | +2 health tests, +2 server tests | Lock in the above |
| `requirements-dev.txt`, `.dockerignore` | New | Tests needed pytest/httpx; keep caches out of the image |
| `simulator.py`, `bayes.py` comments | "4 sensors" -> 5 | Stale after humidity/acoustic were added |

Not verified here (no network, so no torch/fastapi/pytest): the neural model and its two train scripts, and `tests/test_server.py` under real FastAPI.
The server logic was run with a stubbed FastAPI and a fake socket instead; the two existing server tests' assertions passed there.

# Dashboard merge

`frontend/index.html` is now the redesigned dashboard (it already contains the audit-pass health logic). Added a pause/resume toggle on each sensor card's waveform and on the main "Sensor fusion analysis" chart. Pausing freezes the drawing only; the engine keeps running, so the value line, reliability, chips and events stay live. The main chart keeps its tooltip confidence and "Why" text from the moment of pausing. Backend, tests and results are unchanged.

Added the LogicLab hero particle effect as a fixed background layer: 36 dots rising and fading (8 to 18 s each, random start), tinted with the lavender token so it works in light and dark mode. Hidden under prefers-reduced-motion.

Background: removed the decorative wave lines. Bubbles now use the page's own wave tone (tan in light mode, brown in dark) at about 35% opacity, so they read as texture rather than dots.

# Fixes: global pause, single data source, actionable alerts

| Area | Change |
|---|---|
| Pause | Any pause button (card waveform or main chart) now toggles ONE global pause. Paused = no simulation, no fusion or trust updates, no fault detection, no events, no recommendations or alerts changing; fault/truth/demo buttons are disabled; the guided demo's timers wait. `server.py` accepts `{"pause":true/false}` and stops sampling and sending entirely. |
| Data source | The dashboard used to run its own browser simulator and never opened `/ws`. It now connects to `/ws` and applies every server message (belief, per-sensor status and messages, evidence, faults). Controls (truth, fail, noise, freeze, glitch, NaN, reset) are sent to the server. The built-in simulator runs only if the server cannot be reached (e.g. `file://`), and the header says which source is active. `server.py` also sends `faults`, supports `{"reset":1}`, and never emits NaN/Infinity tokens (they are sent as null). |
| Invalid readings | New `invalid` status (NaN or Infinity reported by a sensor), separate from `offline` (no data). Rejected, quarantined, never used in any calculation. Same in `health.py` and the dashboard engine. New "Report NaN" fault button. |
| Alerts | One `alerts()` function builds severity-tagged, actionable alerts: Critical (invalid reading, 3+ sensors unavailable), High (offline, impossible, frozen, trust under 30%), Medium (noisy or disagreeing), Low (recalibrating). Shown in an "Active alerts" list on the Dashboard's Recommendation Centre and as cards on Insights. Messages describe patterns and say "inspect"; none names a cause. |

Files: `server.py`, `sensefusion/health.py`, `frontend/index.html`, `tests/test_server.py`, `tests/test_dashboard.py` (new).

# Problem-statement pass: pause, faults, temporal memory, transformer, gate, recovery

| # | Area | Change | Evidence |
|---|---|---|---|
| 1 | Pause / single source | `server.py` is now only I/O around `sensefusion/engine.py`, which produces every number. Pause is held by the server and acknowledged at once (`{"ack":true,"paused":..}`); the dashboard follows the ack. While paused the server ignores every control except reset (before, a second client could change truth/faults during a pause and they hit on resume). `"pause":"false"` no longer means paused (strict booleans). Dashboard in server mode takes alerts, gate, value of information, `unavailable` and recovery from the server instead of recomputing them (the browser used to run a random Monte-Carlo for VOI) | `tests/test_hybrid.py`, `tests/test_dashboard.py` (no `Math.random` call with sensors down) |
| 2 | Faults / NaN / Infinity | `/api/reconstruct` and `/api/explain` crashed (HTTP 500) on `Infinity`, wrong-length or non-numeric rows, and treated a reported NaN as an ordinary gap: now 422 for malformed rows, NaN/Infinity/negative footfall listed under `invalid`, rejected, never used. Transformer never treats non-finite values as observed. WebSocket `{"inf":i}` fault (no button). Alerts are built on the server; new: "No usable estimate", "Machine state uncertain", "Models disagree". Dashboard noise limit `NL` was 120 vs 60 in Python, so humidity noise was missed about a third of the time (flaky offline test): now 60 | tests; offline alert test 5/5 (was ~1 in 2) |
| 3 | Temporal forecasting | `sensefusion/temporal_live.py`: per-sensor AR(1) on the residual (reading minus what the other sensors predicted), learned from the sensor's own rolling history; moves a missing sensor's estimate by phi^h x last residual, narrows the band, returns to the cross-sensor band as the outage grows | `temporal_live_eval.py`, `temporal_real_check.py` |
| 4 | Transformer | Trained ensemble committed (`checkpoints/model_0..2.pt`; the folder was empty, so the server silently ran without it; paths were also relative to the working directory). Runs every tick on the sensors that are valid and trusted, with its own temporal filter (scaled likelihood). Verifier role: its disagreement with Bayes feeds the gate and an alert | `gate_eval.py`, `evaluate.py` |
| 5 | Uncertainty, gate, sources | Every sensor is `measured`, `inferred` (value + 90% band + method) or `unavailable` (no value, no band, reason). Gate: act / verify / escalate on state confidence (70% / 45%), model agreement, sensors lost; below 45% no state is asserted | `gate_eval.py` |
| 6 | Adaptive recovery | After a restore a sensor is on probation: starts at 20% trust (first fault), trust capped at 60% until a streak of consistent readings, relapse resets it. Earlier faults on record (flapping) lower the restart trust, slow the rate and lengthen the streak; long outages lengthen it too. Recovery state is sent to the dashboard (`recovery`) | `tests/test_hybrid.py` |

Unchanged: UI layout and every existing control; the 13 original backend tests and 5 dashboard tests still pass (the dashboard fixture now waits for the server instead of sleeping 5 s). New files: `sensefusion/{engine,hybrid,temporal_live}.py`, `temporal_live_eval.py`, `temporal_real_check.py`, `gate_eval.py`, `tests/test_hybrid.py`, `results/{temporal_live,temporal_real,gate_eval}.json`.


# Dashboard intelligence pass: diagnosis, Failure Lab scenarios, reliability, branding

| Area | Change |
|---|---|
| Messages | The confusing offline text ("The data cannot say why...") is gone. A card now shows the factual pattern plus a diagnosis block: category, Confirmed / Suspected / Unknown, evidence, ruled-out causes, what is not reported, confidence with its basis, and the recommended action |
| Diagnosis | New `diagnosis.py` (+ `frontend/diagnosis.js`): seven categories, offline vs data-quality kinds, early warnings (telemetry shows trouble while data is still valid) |
| Failure Lab | New live scenarios for all seven categories, three telemetry coverage levels, reversible. The system is never told which scenario runs. Existing reconstruction benchmark kept below |
| Reliability | Valid observations only; "Insufficient Data" / "Not measurable"; expandable list of what affects it |
| Recommendations | Alerts and the Recommendation Centre use the diagnosed category's action; Insights page lists diagnoses. Existing alert titles unchanged |
| Branding / nav | Logo in the header (your uploaded mark, transparent PNG); sidebar branding block removed; one compact Insights button (with alert count) replaces the duplicate Insights nav item |
| Bubbles | Larger, translucent, gently floating, behind the UI; cards are slightly translucent so they show through; static under reduced motion |
| Bug fix | Sidebar logo used `/assets/...`, which broke when the page was opened from `file://` (offline fallback). Now relative |
| Tests | `test_diagnosis.py` (rules, scenarios through the engine, reliability, Python-vs-browser parity), scenario tests in `test_dashboard.py` for server and offline modes |

Not verifiable here: torch is not installable in this sandbox, so 3 transformer tests in `test_hybrid.py` and one transformer assertion in `test_dashboard.py` failed before and after; run them where torch is installed.
