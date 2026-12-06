"""Classical baseline: Bayesian fusion with per-sensor trust and mixture-based reconstruction."""
import numpy as np
from .simulator import MEANS, SDS, STATES, SENSORS, UNITS

BASE = np.array([.55, .2, .15, .1])  # historical base rates


PROB_CAP = .6       # trust ceiling while a restored sensor is on probation
Z_OK, Z_BAD = 1.6, 2.5  # agreement with the other sensors: consistent below Z_OK, a relapse above Z_BAD


class BayesFusion:
    def __init__(self):
        self.belief = BASE.copy()
        self.rel = np.ones(len(SDS))
        self.faults = np.zeros(len(SDS))   # recent faults per sensor, decays (half-life ~140 ticks): flapping sensors accumulate
        self.prob = [None] * len(SDS)      # probation after a restore: {streak, need, gain}
        self.loo = {}                      # sensor -> (mean, sd) predicted from the OTHER sensors at the last step
        self.agree = {}                    # sensor -> agreement score (0..1) of its reading at the last step, valid readings only

    @staticmethod
    def posterior(obs, prior, rel, exclude=None):
        lp = np.log(prior + 1e-9)
        for i, x in enumerate(obs):
            if i == exclude or np.isnan(x):
                continue
            sd = SDS[i] / np.sqrt(max(rel[i], .05))
            lp = lp - .5 * ((x - MEANS[:, i]) / sd) ** 2 - np.log(sd)
        p = np.exp(lp - lp.max())
        return p / p.sum()

    @staticmethod
    def predict(p, i):
        """Expected reading of sensor i under belief p -> (mean, std)."""
        mu = p @ MEANS[:, i]
        var = p @ (SDS[i] ** 2 + MEANS[:, i] ** 2) - mu ** 2
        return mu, np.sqrt(max(var, 1e-4))

    def step(self, obs):
        """obs: array(5) with NaN for missing. Returns (belief, {sensor: (mu, sd)})."""
        prior = .92 * self.belief + .08 * BASE
        self.last_prior, self.last_obs, self.last_rel = prior, np.array(obs, float), self.rel.copy()
        self.loo = {}; self.agree = {}
        for i, x in enumerate(obs):  # trust update: does sensor i agree with the others?
            if np.isnan(x):
                continue
            mu, sd = self.predict(self.posterior(obs, prior, self.rel, exclude=i), i)
            self.loo[i] = (mu, sd)
            z = abs(x - mu) / np.hypot(sd, SDS[i])
            p = self.prob[i]
            g = p["gain"] if p else .15       # a restored or flapping sensor re-earns trust more slowly
            ag = 1.0 if z < Z_OK else float(np.exp(-(z - Z_OK))); self.agree[i] = ag
            self.rel[i] = (1 - g) * self.rel[i] + g * ag
            if p:                              # probation: needs a streak of consistent readings before trust is uncapped
                if z < Z_OK: p["streak"] += 1
                elif z > Z_BAD: p["streak"] = 0; self.faults[i] += .5   # relapse: start over, remember it
                if p["streak"] >= p["need"]: self.prob[i] = None
                else: self.rel[i] = min(self.rel[i], PROB_CAP)
        self.faults *= .995
        self.belief = self.posterior(obs, prior, self.rel)
        self.last_rel = self.rel.copy()
        return self.belief, {i: self.predict(self.belief, i) for i in range(len(SDS)) if np.isnan(obs[i])}

    def on_fault(self, i):
        """Sensor became unusable (offline / invalid / impossible / stuck)."""
        self.faults[i] += 1; self.prob[i] = None

    def on_restore(self, i, outage=0):
        """Sensor valid again. Adaptive probation: a first, short fault restarts at 20% trust with the usual rate;
        earlier faults still on record (flapping) and long outages (calibration may have drifted) lower the restart
        trust, slow the rate and lengthen the streak of consistent readings required."""
        nf = max(0., self.faults[i] - 1)   # earlier faults; the one that just ended does not count
        self.rel[i] = max(.05, .2 / (1 + nf))
        self.prob[i] = {"streak": 0, "need": int(4 + 4 * nf + min(outage // 15, 6)), "gain": .15 / (1 + nf)}

    def probation(self, i):
        """None, or progress 0..1 of the consistent-reading streak a restored sensor still has to earn."""
        p = self.prob[i]
        return None if p is None else min(1., p["streak"] / p["need"])


def voi(belief, i, rng, n=60):
    """Value of information: expected drop in state entropy (as a share of ln 4) if sensor i were observed."""
    ent = lambda p: -(p * np.log(p + 1e-12)).sum()
    e = 0.
    for _ in range(n):
        k = rng.choice(len(belief), p=belief)
        x = MEANS[k, i] + rng.normal() * SDS[i]
        w = belief * np.exp(-.5 * ((x - MEANS[:, i]) / SDS[i]) ** 2)
        e += ent(w / w.sum())
    return max(0., ent(belief) - e / n) / np.log(len(belief))


def ratio_text(r):
    """Likelihood ratio as plain words: 25 -> 'about 25 to 1'."""
    return "more than 1000 to 1" if r >= 1000 else f"about {r:.0f} to 1" if r >= 10 else f"about {r:.1f} to 1"


def explain(obs, prior, rel):
    """Evidence table with the SAME maths as BayesFusion.posterior.

    log posterior(k) = log prior(k) + sum_i l_i(k),  l_i(k) = -0.5 * ((x_i - mean_ik) / sd_i)^2   (sd_i = SDS_i / sqrt(trust_i))
    Each sensor's term is centred (minus its average over states) so + means 'pushes toward k', - 'pushes away'.
    Centring subtracts one constant per sensor from every state, so it cannot change the posterior.
    Returns bits (log2) per sensor per state, the prior row, the total row, the posterior, and a plain-language summary."""
    obs = np.asarray(obs, float)
    used = [i for i in range(len(SDS)) if not np.isnan(obs[i])]
    ll = {i: -.5 * ((obs[i] - MEANS[:, i]) / (SDS[i] / np.sqrt(max(rel[i], .05)))) ** 2 for i in used}
    bits = lambda v: (v - v.mean()) / np.log(2)
    prior_bits = bits(np.log(prior + 1e-9))
    rows = [{"sensor": SENSORS[i], "unit": UNITS[i], "value": float(obs[i]), "trust": float(rel[i]), "bits": bits(ll[i]).tolist()} for i in used]
    total = prior_bits + sum((np.array(r["bits"]) for r in rows), np.zeros(len(STATES)))
    post = np.exp((total - total.max()) * np.log(2)); post /= post.sum()
    order = np.argsort(-post); top, run = int(order[0]), int(order[1])
    # which observed sensor separates the leader from the runner-up most?
    sep = sorted(((ll[i][top] - ll[i][run], i) for i in used), reverse=True)
    parts = []
    if sep and sep[0][0] > np.log(2):
        d, i = sep[0]
        parts.append(f"{SENSORS[i].capitalize()} {obs[i]:.1f} {UNITS[i]} favours {STATES[top]} over {STATES[run]} by {ratio_text(np.exp(d))}.")
    elif sep and sep[-1][0] < -np.log(2):
        d, i = sep[-1]
        parts.append(f"{SENSORS[i].capitalize()} {obs[i]:.1f} {UNITS[i]} actually leans toward {STATES[run]} over {STATES[top]} by {ratio_text(np.exp(-d))}.")
    else:
        parts.append(f"No observed sensor separates {STATES[top]} from {STATES[run]}; the lead comes from the prior.")
    # unobserved sensors that WOULD separate them (>= 1.5 sd apart): this is the remaining doubt
    miss = [(abs(MEANS[top, i] - MEANS[run, i]) / SDS[i], i) for i in range(len(SDS)) if i not in used]
    miss = [m for m in sorted(miss, reverse=True) if m[0] >= 1.5]
    if miss and post[run] > .03:
        parts.append(f"{SENSORS[miss[0][1]].capitalize()} is missing, so the remaining doubt is {STATES[top]} versus {STATES[run]}.")
    return {"states": STATES, "prior_bits": prior_bits.tolist(), "rows": rows, "total_bits": total.tolist(),
            "posterior": post.tolist(), "top": STATES[top], "runner_up": STATES[run], "summary": " ".join(parts)}
