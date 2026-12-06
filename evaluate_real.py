"""Machine-failure dataset: how well do methods cope as sensors go missing?   python evaluate_real.py"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.metrics import roc_auc_score
from sensefusion.realdata import load_machine
from sensefusion.nb import GaussNB

d = load_machine()
Xtr, ytr, Xte, yte, cols = d["Xtr"], d["ytr"], d["Xte"], d["yte"], d["cols"]
M, Z, rng = Xtr.shape[1], 1.645, np.random.default_rng(0)
nb = GaussNB().fit(Xtr, ytr)

# learned baseline 1: gradient boosting trained WITH random sensor dropout (handles NaN natively)
aug = np.vstack([Xtr] * 6); ya = np.tile(ytr, 6)
aug[rng.random(aug.shape) < rng.uniform(0, .6, (len(aug), 1))] = np.nan
hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=.06).fit(aug, ya)
# learned baseline 2: iterative cross-sensor imputer (value only, no uncertainty)
imp = IterativeImputer(max_iter=10, random_state=0).fit(Xtr)

try:
    from sensefusion.model import load_ensemble, ensemble_predict
    models = load_ensemble("checkpoints/machine")
except ImportError:
    models = []

print(f"test rows {len(Xte)}, sensors {M}: {cols}")
print(f"{'missing':>7} {'method':<10} {'fail acc':>9} {'AUC':>6} {'recon RMSE':>11} {'90% cov':>8}")
for k in [0, 1, 2, 3, 5]:
    mask = np.ones(Xte.shape, bool)
    for r in range(len(Xte)):
        if k: mask[r, rng.choice(M, k, replace=False)] = False
    obs = np.where(mask, Xte, np.nan)
    gm, gs = Xtr.mean(0), Xtr.std(0)
    rows = {}
    P = np.array([nb.posterior(o) for o in obs]); MU = np.full(Xte.shape, np.nan); SD = MU.copy()
    for r in range(len(Xte)):
        for j in np.where(~mask[r])[0]: MU[r, j], SD[r, j] = nb.predict(P[r], j)
    rows["mean-fill"] = (None, np.where(mask, np.nan, gm), np.where(mask, np.nan, gs), None)
    rows["naive-bayes"] = (P[:, 1], MU, SD, None)
    rows["gbm+dropout"] = (hgb.predict_proba(obs)[:, 1], None, None, None)
    rows["iter-impute"] = (None, np.where(mask, np.nan, imp.transform(obs)), None, None)
    if models:
        mu, sd, pr = ensemble_predict(models, obs, mask, np.zeros(M), np.ones(M))
        rows["neural-ens"] = (pr[:, 1], np.where(mask, np.nan, mu), np.where(mask, np.nan, sd), None)
    for name, (p1, mu, sd, _) in rows.items():
        acc = f"{((p1 > .5) == yte).mean():.1%}" if p1 is not None else "-"
        auc = f"{roc_auc_score(yte, p1):.3f}" if p1 is not None else "-"
        m = ~mask
        rmse = f"{np.sqrt(np.mean((Xte[m] - mu[m]) ** 2)):.2f}" if (k and mu is not None) else "-"
        cov = f"{np.mean(np.abs(Xte[m] - mu[m]) <= Z * sd[m]):.1%}" if (k and sd is not None) else "-"
        print(f"{k:>7} {name:<10} {acc:>9} {auc:>6} {rmse:>11} {cov:>8}")
print("\nRMSE is in standardized units. A calibrated 90% band should cover ~90%.")
