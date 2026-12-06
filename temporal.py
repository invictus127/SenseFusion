"""Temperature sensor track: real faults + real outages. Forecast a dead sensor from its own history
with an uncertainty band that widens as the outage gets longer.   python temporal.py"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as win
from sklearn.ensemble import HistGradientBoostingRegressor
from sensefusion.realdata import load_temperature
from sensefusion.health import STUCK_N, describe_run

K, STEP = 12, 300
HORIZONS = {1: "5 min", 6: "30 min", 12: "1 h", 36: "3 h", 144: "12 h"}


def find_faults(t, v):
    """Health signals from the raw stream: impossible sentinel values and stuck (flat) runs."""
    med = np.median(v); mad = np.median(np.abs(v - med)) * 1.4826
    sentinel = np.abs(v - med) > 8 * mad
    ch = np.r_[True, (np.diff(v) != 0) | (np.diff(t) != STEP)]
    start = np.where(ch)[0]; length = np.diff(np.r_[start, len(v)])
    stuck = np.zeros(len(v), bool)
    for s, L in zip(start, length):
        if L >= STUCK_N: stuck[s:s + L] = True
    return sentinel, stuck


def fault_report(t, v, top=5):
    """Human-readable patterns found in the raw stream: longest stuck runs and impossible readings.
    Pattern only: the data cannot say whether a loose wire, dead battery or frozen firmware caused it."""
    sentinel, stuck = find_faults(t, v)
    ch = np.r_[True, (np.diff(v) != 0) | (np.diff(t) != STEP)]
    start = np.where(ch)[0]; length = np.diff(np.r_[start, len(v)])
    runs = sorted(((L, s) for s, L in zip(start, length) if L >= STUCK_N), reverse=True)[:top]
    lines = [f"{describe_run('stuck', (L - 1) * STEP / 60)} (value {v[s]:.2f}, {L} readings, from t={t[s]:.0f})" for L, s in runs]
    for i in np.where(sentinel)[0]:
        lines.append(f"{v[i]:.1f} at t={t[i]:.0f}: {describe_run('impossible', 0)}")
    return lines


def features(t, v, sentinel, h):
    n = len(v); idx = np.arange(K - 1, n - h)
    cs = np.r_[0, np.cumsum(sentinel)]
    ok = (t[idx + h] - t[idx - K + 1] == STEP * (K - 1 + h)) & (cs[idx + h + 1] - cs[idx - K + 1] == 0)
    idx = idx[ok]
    w = win(v, K)[idx - K + 1]
    th = ((t[idx] + h * STEP) % 86400) / 86400 * 2 * np.pi
    td = ((t[idx] + h * STEP) / 86400 % 365.25) / 365.25 * 2 * np.pi
    F = np.c_[v[idx], w.mean(1), w.std(1), v[idx] - w[:, 0], np.sin(th), np.cos(th), np.sin(td), np.cos(td)]
    return idx, F, v[idx + h] - v[idx]


if __name__ == "__main__":
    t, v = load_temperature()
    sentinel, stuck = find_faults(t, v)
    gaps = np.diff(t) > STEP
    print(f"{len(v)} readings over {(t[-1]-t[0])/86400:.0f} days")
    print(f"missing-data outages: {gaps.sum()} (longest {np.diff(t).max()/3600:.0f} h)")
    print(f"sentinel/impossible values: {sentinel.sum()} (value {v[sentinel][0]:.1f}); stuck-flat readings (>=50 min): {stuck.mean():.1%}")
    print("\nFault patterns (longest stuck runs, then impossible readings):")
    for line in fault_report(t, v, top=3): print("  " + line)
    print(f"\n{'outage':>8} {'hold-last RMSE':>15} {'learned RMSE':>13} {'hold 90% half-width':>20} {'learned half-width':>19} {'learned coverage':>17}")
    for h, name in HORIZONS.items():
        idx, F, y = features(t, v, sentinel, h)
        n = len(y); a, b = int(n * .6), int(n * .8)          # chronological train / calibrate / test
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=.08).fit(F[:a], y[:a])
        res_cal = np.abs(y[a:b] - m.predict(F[a:b])); q = np.quantile(res_cal, .9)     # conformal 90% half-width
        qh = np.quantile(np.abs(y[a:b]), .9)
        res_te = y[b:] - m.predict(F[b:])
        print(f"{name:>8} {np.sqrt(np.mean(y[b:]**2)):>15.3f} {np.sqrt(np.mean(res_te**2)):>13.3f} {qh:>20.2f} {q:>19.2f} {np.mean(np.abs(res_te)<=q):>17.1%}")
    print("\nHalf-widths are in degrees. The band widens with outage length: that is the uncertainty to display as 'inferred'.")
