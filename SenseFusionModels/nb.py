"""Gaussian naive-Bayes fusion over any number of sensors, NaN = missing (marginalised out).
Same idea as bayes.py but fitted from data. Missing sensors are reconstructed as a mixture over classes."""
import numpy as np


class GaussNB:
    def fit(self, X, y):
        self.cls = np.unique(y)
        self.pri = np.array([(y == c).mean() for c in self.cls])
        self.m = np.array([X[y == c].mean(0) for c in self.cls])
        self.s = np.array([X[y == c].std(0) + .1 for c in self.cls])
        return self

    def posterior(self, x):
        lp = np.log(self.pri)
        for j, v in enumerate(x):
            if not np.isnan(v):
                lp = lp - .5 * ((v - self.m[:, j]) / self.s[:, j]) ** 2 - np.log(self.s[:, j])
        p = np.exp(lp - lp.max())
        return p / p.sum()

    def predict(self, p, j):
        mu = p @ self.m[:, j]
        var = p @ (self.s[:, j] ** 2 + self.m[:, j] ** 2) - mu ** 2
        return mu, np.sqrt(max(var, 1e-6))


def explain_binary(nb, x, names, top=2):
    """Why does the real machine data say 'failure risk is p'?  Only fail / no fail exists in that data, so this
    names no cause. Per-sensor evidence in bits for fail vs no fail, from the same Gaussians as GaussNB.posterior.
    x is in the model's (standardized) units, NaN = missing."""
    pos, neg = 1, 0
    ev = {}
    for j, v in enumerate(x):
        if np.isnan(v): continue
        l = lambda c: -.5 * ((v - nb.m[c, j]) / nb.s[c, j]) ** 2 - np.log(nb.s[c, j])
        ev[names[j]] = (l(pos) - l(neg)) / np.log(2)
    risk = float(nb.posterior(x)[list(nb.cls).index(1)])
    prior_bits = float(np.log(nb.pri[1] / nb.pri[0]) / np.log(2))
    ranked = sorted(ev.items(), key=lambda kv: -abs(kv[1]))
    drivers = [(n, b) for n, b in ranked if abs(b) >= .5][:top]
    word = lambda n, b: "high" if (b > 0) == (nb.m[1, names.index(n)] > nb.m[0, names.index(n)]) else "low"
    up = [f"{n} {word(n, b)}" for n, b in drivers if b > 0]
    down = [f"{n} {word(n, b)}" for n, b in drivers if b < 0]
    pct = "over 99%" if risk >= .995 else "under 1%" if risk < .005 else f"{risk:.0%}"
    if up:
        text = f"{' and '.join(up)} push toward failure, so failure risk is {pct}."
    elif down:
        text = f"{' and '.join(down)} push away from failure, so failure risk is {pct}."
    else:
        text = f"No single sensor is a strong signal, so failure risk is {pct}, close to the historical rate."
    missing = [n for j, n in enumerate(names) if np.isnan(x[j])]
    return {"risk": risk, "prior_bits": prior_bits, "evidence_bits": ev, "summary": text, "missing": missing,
            "note": "Data only labels fail / no fail, so this is evidence for failure risk, not a named cause. Naive Bayes treats sensors as independent, so extreme percentages are overconfident."}
