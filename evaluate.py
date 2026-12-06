"""Compare mean-fill vs Bayesian vs neural ensemble as sensors are removed. Run: python evaluate.py"""
import numpy as np
from sensefusion.simulator import make_dataset, MEANS, SDS
from sensefusion.bayes import BayesFusion, BASE

try:
    from sensefusion.model import load_ensemble, ensemble_predict
    models = load_ensemble()
except ImportError:
    models = []

X, y = make_dataset(3000, seed=123)
rng = np.random.default_rng(0)
Z = 1.645
print(f"{'missing':>7} {'method':<8} {'state acc':>9} {'recon RMSE':>11} {'90% coverage':>13}")
for k in range(X.shape[1]):
    mask = np.ones_like(X, bool)
    for r in range(len(X)):
        if k: mask[r, rng.choice(X.shape[1], k, replace=False)] = False
    obs = np.where(mask, X, np.nan)
    res = {}
    gmu, gsd = MEANS.mean(0), np.sqrt(MEANS.var(0) + SDS ** 2)
    res["meanfill"] = (None, np.where(mask, np.nan, gmu), np.where(mask, np.nan, gsd))
    P, MU, SD = [], np.full_like(X, np.nan), np.full_like(X, np.nan)
    for r in range(len(X)):
        p = BayesFusion.posterior(obs[r], BASE, np.ones(X.shape[1])); P.append(p.argmax())
        for i in np.where(~mask[r])[0]:
            MU[r, i], SD[r, i] = BayesFusion.predict(p, i)
    res["bayes"] = (np.array(P), MU, SD)
    if models:
        mu, sd, pr = ensemble_predict(models, obs, mask)
        res["neural"] = (pr.argmax(1), np.where(mask, np.nan, mu), np.where(mask, np.nan, sd))
    for name, (pred, mu, sd) in res.items():
        acc = f"{(pred == y).mean():.2%}" if pred is not None else "-"
        if k:
            m = ~mask
            rmse = np.sqrt(np.mean((X[m] - mu[m]) ** 2)); cov = np.mean(np.abs(X[m] - mu[m]) <= Z * sd[m])
            print(f"{k:>7} {name:<8} {acc:>9} {rmse:>11.2f} {cov:>13.1%}")
        else:
            print(f"{k:>7} {name:<8} {acc:>9} {'-':>11} {'-':>13}")
print("\nCalibrated bands should show ~90% coverage. Overconfident methods fall below it.")
