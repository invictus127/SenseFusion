"""Bayesian fusion + masked transformer side by side; confidence gate; measured / inferred / unavailable.

The transformer looks at one tick at a time, Bayesian fusion carries the machine state forward in time. So the
transformer's output is used as a SCALED LIKELIHOOD (its posterior divided by the prior it was trained with) inside a
temporal filter of its own (nn_filter), the standard hybrid NN/HMM construction. Without it the transformer was
5 points less accurate than Bayes on the live stream; with it, 2.

Measured on the simulator (gate_eval.py, temporal_live_eval.py), which is exactly Gaussian, so a learned model cannot
beat the Bayesian one there: blending the transformer into the state belief costs 0.5 to 1 point of accuracy and into
reconstructions about 2% RMSE. So the blend weights default to 0 (SENSEFUSION_NN_WEIGHT turns them up) and the
transformer's job is VERIFIER: when its filtered belief disagrees with Bayes (overlap < 70%), Bayes is right only
~55-65% of the time, against 97-99% when they agree. That disagreement feeds the confidence gate and an alert.
"""
import os
import numpy as np

NN_PRIOR = np.array([.5, .2, .2, .1])   # state frequencies train.py's make_dataset() draws from: the prior the network learned
W_STATE = W_RECON = min(max(float(os.environ.get("SENSEFUSION_NN_WEIGHT", 0)), 0.0), 1.0)

ACT_AT, VERIFY_AT = .7, .45      # state-confidence gate (same cut-offs the dashboard has always used)
AGREE_MIN = .7                   # models are said to disagree when their beliefs overlap less than this
USELESS = .9                     # an estimate whose band is >= 90% as wide as the no-information band is not an estimate


def nn_filter(prev, pn, base, stay=.92):
    """One step of the transformer's own temporal filter. pn = transformer's state probabilities this tick (None when it
    could not run: the belief then just relaxes toward the base rates)."""
    p = stay * np.asarray(prev, float) + (1 - stay) * base
    if pn is not None: p = p * (np.asarray(pn, float) / NN_PRIOR)    # scaled likelihood
    return p / p.sum()


def fuse_state(pb, pn, w=None):
    """-> (belief, agreement). pn = the transformer's filtered belief, None = transformer not running."""
    w = W_STATE if w is None else w
    pb = np.asarray(pb, float)
    if pn is None: return pb, None
    pn = np.asarray(pn, float); pn = pn / pn.sum()
    p = (1 - w) * pb + w * pn
    return p / p.sum(), float(1 - .5 * np.abs(pb - pn).sum())


def fuse_recon(mb, sb, mn=None, sn=None, w=None):
    """Moment-matched mixture of the two Gaussians (w = transformer's weight; 0 returns Bayes unchanged)."""
    w = W_RECON if w is None else w
    if mn is None or w == 0: return mb, sb
    mu = (1 - w) * mb + w * mn
    var = (1 - w) * (sb ** 2 + mb ** 2) + w * (sn ** 2 + mn ** 2) - mu ** 2
    return float(mu), float(np.sqrt(max(var, 1e-8)))


def confidence(p):
    p = np.asarray(p); return float(1 + (p * np.log(p + 1e-12)).sum() / np.log(len(p)))


def is_unavailable(sd, prior_sd):
    return bool(sd >= USELESS * prior_sd)


def gate(conf, agree, n_quarantined, n_degraded):
    """Act above the threshold, verify in the middle, escalate to a human below it. Returns the decision and why."""
    why = []
    if conf < VERIFY_AT: why.append(f"state confidence {conf:.0%} is below {VERIFY_AT:.0%}")
    elif conf < ACT_AT: why.append(f"state confidence {conf:.0%} is below {ACT_AT:.0%}")
    if agree is not None and agree < AGREE_MIN: why.append(f"Bayesian and transformer models disagree (overlap {agree:.0%})")
    if n_quarantined >= 3: why.append(f"{n_quarantined} sensors unavailable")
    if n_degraded: why.append(f"{n_degraded} sensor(s) degraded")
    if conf < VERIFY_AT: d = "escalate"
    elif why: d = "verify"
    else: d = "act"
    return d, why
