"""Is the hybrid better than Bayes alone, and does the confidence gate separate reliable from unreliable predictions?
python gate_eval.py   Random sensor outages (0-4 at once) and noisy sensors on a sticky-state stream, scored on state accuracy."""
import json
import numpy as np
from sensefusion.engine import Engine, models
from sensefusion.simulator import sample

def run(nets, ticks=12000, seed=5, noisy=False):
    rng = np.random.default_rng(seed); e = Engine(nets=nets); state = 0; down = set(); deg = set(); rows = []
    for t in range(ticks):
        if t % 40 == 0:
            down = set(rng.choice(5, rng.choice([0, 0, 1, 2, 3, 4]), replace=False).tolist())
            deg = set(rng.choice(5, 1).tolist()) if noisy and rng.random() < .5 else set()
        if rng.random() > .97: state = int(rng.choice(4, p=[.5, .2, .2, .1]))
        x = sample(state, rng, [4 if i in deg else 1 for i in range(5)])
        m = e.step(np.array([np.nan if i in down else x[i] for i in range(5)]))
        if t % 40 >= 8:                                  # let the detectors settle after each change
            g = m["gate"]; rows.append((state, int(np.argmax(m["belief"])), int(np.argmax(m["bayes_belief"])), g["decision"], m["confidence"], g["agreement"]))
    return rows

if __name__ == "__main__":
    out = {}
    for noisy in (False, True):
        R = run(models(), noisy=noisy); y = np.array([r[0] for r in R]); ph = np.array([r[1] for r in R]); pb = np.array([r[2] for r in R]); d = np.array([r[3] for r in R])
        tag = "with a noisy sensor" if noisy else "outages only"
        print(f"\n== {tag}: {len(R)} ticks")
        print(f"state accuracy  bayes {np.mean(pb==y):.1%}   hybrid {np.mean(ph==y):.1%}")
        out[tag] = {"bayes": float(np.mean(pb == y)), "hybrid": float(np.mean(ph == y)), "gate": {}}
        for k in ("act", "verify", "escalate"):
            s = d == k
            if s.any(): print(f"gate {k:<9} {s.mean():6.1%} of ticks   hybrid accuracy {np.mean(ph[s]==y[s]):.1%}"); out[tag]["gate"][k] = {"share": float(s.mean()), "accuracy": float(np.mean(ph[s] == y[s]))}
    json.dump(out, open("results/gate_eval.json", "w"), indent=1)
