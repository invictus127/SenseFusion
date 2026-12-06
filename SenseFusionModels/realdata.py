"""Loaders for the two real datasets (put the CSVs in data/).
machine_failure.csv      : 944 rows, 9 sensor channels + binary `fail` label (no time axis)
temperature_sensor.csv   : one temperature sensor, 5-min sampling for ~13 months, ';'-separated, shuffled rows
They share no timeline, so they are used as two separate evaluation tracks."""
import os
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(__file__), "..", "data")
MACHINE_COLS = ["footfall", "tempMode", "AQ", "USS", "CS", "VOC", "RP", "IP", "Temperature"]


def load_machine(seed=0, test=.25):
    """Standardized train/test split. footfall is heavy-tailed so it is log-transformed first."""
    df = pd.read_csv(f"{D}/machine_failure.csv").drop_duplicates()
    X = df[MACHINE_COLS].astype(float).values
    X[:, 0] = np.log1p(X[:, 0])
    y = df["fail"].values
    idx = np.random.default_rng(seed).permutation(len(X))
    nt = int(len(X) * test)
    te, tr = idx[:nt], idx[nt:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    return dict(Xtr=Z[tr], ytr=y[tr], Xte=Z[te], yte=y[te], mu=mu, sd=sd, cols=MACHINE_COLS)


def load_temperature():
    """Time-sorted series -> (t seconds, values)."""
    df = pd.read_csv(f"{D}/temperature_sensor.csv", sep=";")
    t = pd.to_datetime(df["Timestamp"], utc=True)
    df["t"] = (t - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    df = df.sort_values("t")
    return df["t"].values, df["Value"].values
