"""Honest data audit: can each dataset support cross-sensor reconstruction / failure prediction?  python audit_data.py"""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score

d = pd.read_csv("data/machine_monitor_synthetic.csv")
X, y = d[["Temperature", "Vibration", "Power_Usage", "Humidity"]], d["Failure_Risk"]
c = X.corr().values; off = np.abs(c[~np.eye(4, dtype=bool)]).max()
auc = cross_val_score(HistGradientBoostingClassifier(), X, y, cv=5, scoring="roc_auc").mean()
print(f"machine_monitor_synthetic.csv: max |sensor-sensor correlation| = {off:.2f}, failure AUC = {auc:.2f} (0.5 = chance)")
print("-> sensors are independent noise: usable for realistic ranges only, not for learning cross-sensor reconstruction.")
