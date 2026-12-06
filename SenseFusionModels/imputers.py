"""The reconstruction models: mean fill, KNN imputer, Iterative imputer, Random Forest, SenseFusion (Bayes).
Each is fitted once on complete training rows and returns fn(obs) -> (filled, sd or None). obs has NaN for missing."""
import warnings
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import KNNImputer, IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import RandomForestRegressor
from .nb import GaussNB

warnings.filterwarnings("ignore")


def build(Xtr, ytr=None, seed=0):
    mean = Xtr.mean(0)
    knn = KNNImputer(n_neighbors=7).fit(Xtr)
    it = IterativeImputer(estimator=BayesianRidge(), max_iter=10, random_state=seed).fit(Xtr)
    rf = IterativeImputer(estimator=RandomForestRegressor(n_estimators=40, max_depth=8, min_samples_leaf=3,
                          n_jobs=-1, random_state=seed), max_iter=4, random_state=seed).fit(Xtr)
    models = {
        "Mean fill": lambda o: (np.where(np.isnan(o), mean, o), None),
        "KNN imputer": lambda o: (knn.transform(o), None),
        "Iterative imputer": lambda o: (it.transform(o), None),
        "Random Forest": lambda o: (rf.transform(o), None),
    }
    if ytr is not None:
        nb = GaussNB().fit(Xtr, ytr)

        def sf(o):
            out, sd = o.copy(), np.full(o.shape, np.nan)
            for r in range(len(o)):
                p = nb.posterior(o[r])
                for j in np.where(np.isnan(o[r]))[0]:
                    out[r, j], sd[r, j] = nb.predict(p, j)
            return out, sd
        models["SenseFusion (Bayes)"] = sf
    return models
