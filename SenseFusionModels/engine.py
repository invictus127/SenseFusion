"""One tick of the whole pipeline. The WebSocket server only feeds it readings and sends back what it returns, so
every number the dashboard shows is produced here (single source of truth) and the pipeline can be tested without
sockets.

  readings -> health (offline / invalid / impossible / stuck / degraded) -> quarantine bad sensors
           -> Bayesian fusion (+ adaptive trust recovery) and masked transformer (if checkpoints exist)
           -> hybrid state belief + confidence gate
           -> for each unusable sensor: cross-sensor estimate (Bayes + transformer) -> temporal correction from its own
              history -> measured / inferred / unavailable
           -> failure diagnosis per sensor (diagnosis.py: telemetry + readings, Confirmed / Suspected / Unknown)
           -> reliability per sensor from valid observations only (reliability.py)
           -> alerts with actions chosen from the diagnosed category
"""
import numpy as np
from .simulator import STATES, SENSORS, UNITS, LO, HI, MEANS, SDS
from .bayes import BayesFusion, BASE, explain, voi
from .health import SensorHealth, QUARANTINE, NOISY_TRUST_CAP, DEGRADED_BELOW
from .temporal_live import TemporalCorrector
from .diagnosis import diagnose
from .reliability import Reliability
from . import hybrid

try:
    from .model import load_ensemble, ensemble_predict
except ImportError:                    # no torch: Bayesian fusion only
    load_ensemble = ensemble_predict = None

N = len(SENSORS)
RESTART_AFTER = 15      # outage length (ticks) after which reliability is rebuilt from fresh valid readings
PRIOR_SD = np.array([BayesFusion.predict(BASE, i)[1] for i in range(N)])   # spread when nothing is known about a sensor
SEV = {"critical": 0, "high": 1, "medium": 2, "low": 3}
# A sensor can be cross-checked only if the other sensors carry information about it (humidity does not in the simulator)
CROSSCHECK = [bool((MEANS[:, i].max() - MEANS[:, i].min()) / SDS[i] >= 1.0) for i in range(N)]
_MODELS = []


def models():
    """Transformer ensemble, loaded once. Empty when torch or the checkpoints are missing."""
    global _MODELS
    if not _MODELS and load_ensemble:
        _MODELS = load_ensemble()
    return _MODELS


class Engine:
    def __init__(self, nets=None, seed=0):
        self.nets = models() if nets is None else nets
        self.bf = BayesFusion()
        self.hl = [SensorHealth(SENSORS[i], LO[i], HI[i], ref=(MEANS[:, i], SDS[i])) for i in range(N)]  # ref: self-check for sensors nobody can cross-check
        self.tc = [TemporalCorrector() for _ in range(N)]
        self.rl = [Reliability(crosscheck=CROSSCHECK[i]) for i in range(N)]
        self.quar = [False] * N
        self.outage = [0] * N
        self.recov = [False] * N
        self.voi = np.zeros(N)
        self.nn_belief = BASE.copy()          # the transformer's own temporal filter
        self.rng = np.random.default_rng(seed)

    def step(self, raw, invalid=None, telemetry=None):
        """raw: N readings (NaN = nothing arrived, +-inf allowed). invalid: N flags, True = a NaN the sensor REPORTED
        (as opposed to a gap). telemetry: N snapshots (heartbeat, voltage, network, self-test, environment, logs) or None
        per sensor = nothing reported. Returns the message dict."""
        raw = np.asarray(raw, float)
        invalid = np.zeros(N, bool) if invalid is None else np.asarray(invalid, bool)
        bf, hl = self.bf, self.hl
        for i in range(N): hl[i].update(raw[i], invalid=bool(invalid[i]))
        stat = [hl[i].status(bf.rel[i]) for i in range(N)]
        q = [s in QUARANTINE for s in stat]
        for i in range(N):
            if q[i] and not self.quar[i]: bf.on_fault(i); self.outage[i] = 0
            if q[i]: self.outage[i] += 1
            if self.quar[i] and not q[i]:
                bf.on_restore(i, self.outage[i]); self.recov[i] = True   # valid again: probation, not instant trust
                if self.outage[i] >= RESTART_AFTER: self.rl[i].clear_history()   # readings from before a long outage are stale evidence
        self.quar = q
        obs = np.where(np.array(q), np.nan, raw); obs[~np.isfinite(obs)] = np.nan                   # nothing unusable reaches any model
        pb, recon = bf.step(obs)
        for i in range(N):                       # self-check failed: trust cannot stay high just because nobody can contradict the sensor
            if hl[i].noisy(): bf.rel[i] = min(bf.rel[i], NOISY_TRUST_CAP)
        stat = [hl[i].status(bf.rel[i]) for i in range(N)]
        for i in range(N):
            if self.recov[i] and bf.prob[i] is None and bf.rel[i] > .75: self.recov[i] = False
        ev = explain(bf.last_obs, bf.last_prior, bf.last_rel)
        tel = [None] * N if telemetry is None else list(telemetry)
        for i in range(N):                       # reliability sees valid observations only: missing and rejected ticks are counted apart
            if hl[i].gap: self.rl[i].add("missing")
            elif q[i]: self.rl[i].add("rejected")
            else: self.rl[i].add("valid", bf.agree.get(i, 1.0))

        # transformer: sees only sensors that are valid AND trusted (it has no trust weighting of its own)
        nn = None
        seen = np.isfinite(obs) & (bf.rel >= DEGRADED_BELOW) & ~np.array([h.noisy() for h in hl])
        if self.nets and ensemble_predict and seen.any():
            mu, sd, pr = ensemble_predict(self.nets, obs[None], seen[None])
            nn = {"belief": pr[0], "mu": mu[0], "sd": sd[0]}
        if self.nets and ensemble_predict:
            self.nn_belief = hybrid.nn_filter(self.nn_belief, None if nn is None else nn["belief"], BASE)
        belief, agree = hybrid.fuse_state(pb, self.nn_belief if self.nets and ensemble_predict else None)
        conf = hybrid.confidence(belief)

        # history: healthy readings teach each sensor's temporal model, anything else lengthens its outage
        for i in range(N):
            if np.isfinite(obs[i]) and stat[i] == "healthy" and i in bf.loo: self.tc[i].observe(obs[i] - bf.loo[i][0])
            else: self.tc[i].lose()

        sensors = []
        for i, name in enumerate(SENSORS):
            diag = diagnose(stat[i], {"pattern": hl[i].pattern(bf.rel[i], UNITS[i]), "noisy": hl[i].noisy()}, tel[i])
            rel = self.rl[i].summary(stability=hl[i].stability(), state="unavailable" if q[i] else "active")
            base = {"name": name, "unit": UNITS[i], "status": stat[i], "message": hl[i].message(bf.rel[i], UNITS[i]),
                    "recovery": self._recovery(i), "diagnosis": diag, "reliability": rel, "telemetry": tel[i]}
            if np.isfinite(obs[i]):
                sensors.append({**base, "source": "measured", "value": float(obs[i]), "lo": None, "hi": None,
                                "trust": float(bf.rel[i]), "method": "measured"})
                self.voi[i] = 0.0
                continue
            mb, sb = recon.get(i, BayesFusion.predict(belief, i))
            use_nn = nn is not None and hybrid.W_RECON > 0       # label only what was really blended in
            m, s = hybrid.fuse_recon(mb, sb, nn["mu"][i] if use_nn else None, nn["sd"][i] if use_nn else None)
            m, s, k = self.tc[i].adjust(m, s)
            how = ["other sensors (Bayesian)"] + (["transformer"] if use_nn else []) + ([f"its own history (persistence {k:.0%} after {self.tc[i].gap} ticks)"] if k else [])
            self.voi[i] = .85 * self.voi[i] + .15 * voi(belief, i, self.rng)
            if hybrid.is_unavailable(s, PRIOR_SD[i]):
                sensors.append({**base, "source": "unavailable", "value": None, "lo": None, "hi": None, "trust": None, "method": None,
                                "reason": "The other sensors carry no usable information about this one, so any estimate would be a guess."})
            else:
                sensors.append({**base, "source": "inferred", "value": float(m), "lo": float(m - 1.645 * s), "hi": float(m + 1.645 * s),
                                "trust": None, "method": " + ".join(how), "temporal_k": float(k)})
        nq = sum(q); ndg = sum(1 for i in range(N) if not q[i] and bf.rel[i] < .5)
        decision, why = hybrid.gate(conf, agree, nq, ndg)
        gate = {"decision": decision, "confidence": conf, "agreement": agree, "reasons": why,
                "predicted_state": STATES[int(np.argmax(belief))] if decision != "escalate" else None,
                "thresholds": {"act": hybrid.ACT_AT, "verify": hybrid.VERIFY_AT}}
        neural = None if not self.nets else {"belief": self.nn_belief.tolist(), "agreement": agree, "models": len(self.nets),
                                             "weight": hybrid.W_STATE, "running": nn is not None,
                                             "recon": {} if nn is None else {SENSORS[i]: [float(nn["mu"][i]), float(nn["sd"][i])] for i in range(N) if not seen[i]}}
        return {"states": STATES, "sensors": sensors, "belief": belief.tolist(), "confidence": conf, "neural": neural,
                "bayes_belief": pb.tolist(), "evidence": ev, "gate": gate, "voi": self.voi.tolist(),
                "alerts": self.alerts(sensors, gate, nq)}

    def _recovery(self, i):
        if not self.recov[i]: return None
        p = self.bf.probation(i)
        return {"phase": "probation" if p is not None else "regaining", "progress": p if p is not None else min(1., self.bf.rel[i] / .75)}

    def alerts(self, sensors, gate, nq):
        a = []
        for i, s in enumerate(sensors):
            t, nm, d = s["status"], s["name"].capitalize(), s.get("diagnosis"); A = None
            if t == "invalid": A = ("critical", "Invalid reading (NaN or Infinity)", "Rejected and excluded from all calculations. Inspect the sensor, its converter and its wiring or link. Trust it again only after valid readings return.")
            elif t == "offline": A = ("high", "Offline: no data", "Estimating it from the other sensors; verify critical readings manually until it returns.")
            elif t == "impossible": A = ("high", "Impossible reading", "Outside the physical range, so it is rejected. Inspect or recalibrate the sensor.")
            elif t == "stuck": A = ("high", "Frozen sensor", "The same value keeps repeating, so it is rejected. Inspect the sensor and restart it if possible.")
            elif t == "degraded": A = ("high" if self.bf.rel[i] < .3 else "medium", "Noisy readings" if self.hl[i].noisy() else "Readings disagree with the other sensors",
                                       "It is trusted less until it recovers. Inspect for interference or drift and recalibrate.")
            elif s["recovery"]: A = ("low", "Recalibrating", "Valid again and trust is being re-earned. No action needed.")
            elif d and d["kind"] == "precursor": A = ("medium", d["headline"], "No reading has been lost yet; act before it is.")
            if A:
                act = A[2] if (t == "healthy" and s["recovery"]) else f"{d['action']} {A[2]}" if d else A[2]
                al = {"i": i, "sev": A[0], "sensor": nm, "title": A[1], "action": act, "msg": s["message"]}
                if d: al.update(category=d["category"], diag=d["status"], cause=d["headline"], steps=d["steps"], kind=d["kind"])
                a.append(al)
            if s["source"] == "unavailable":
                a.append({"i": i, "sev": "high", "sensor": nm, "title": "No usable estimate", "msg": s["message"],
                          "action": "This sensor is independent of the others, so it cannot be reconstructed. Hold the last measured value, flag it, and verify manually."})
        if nq >= 3: a.append({"i": -1, "sev": "critical", "sensor": "System", "title": f"{nq} of {N} sensors unavailable", "msg": "",
                              "action": "Reconstruction is unreliable. Do not rely on estimates; verify manually."})
        if gate["agreement"] is not None and gate["agreement"] < hybrid.AGREE_MIN:
            a.append({"i": -1, "sev": "medium", "sensor": "System", "title": "Models disagree", "msg": "",
                      "action": "The Bayesian and transformer models read the machine state differently. One of the sensors may be misleading both: verify the most influential readings."})
        if gate["decision"] == "escalate":
            a.append({"i": -1, "sev": "high", "sensor": "System", "title": "Machine state uncertain", "msg": "",
                      "action": f"Confidence {gate['confidence']:.0%} is below the {hybrid.VERIFY_AT:.0%} gate. No state is asserted: escalate to a human."})
        return sorted(a, key=lambda x: SEV[x["sev"]])
