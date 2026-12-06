"""Masked multimodal transformer: one token per sensor, missing tokens replaced by a learned mask token.
Outputs mean + log-variance for every sensor (reconstruction + uncertainty) and a state classifier."""
import glob, os
import numpy as np
import torch
import torch.nn as nn
from .simulator import NORM_MU, NORM_SD


class SenseFusionNet(nn.Module):
    def __init__(self, n_sensors=5, n_states=4, d=32):
        super().__init__()
        self.embed = nn.ModuleList([nn.Linear(1, d) for _ in range(n_sensors)])  # per-modality encoder
        self.mod_emb = nn.Parameter(torch.randn(n_sensors, d) * .02)
        self.mask_tok = nn.Parameter(torch.randn(d) * .02)
        layer = nn.TransformerEncoderLayer(d, 4, 64, batch_first=True, dropout=0.0)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.recon = nn.Linear(d, 2)          # mean, logvar per sensor token
        self.state = nn.Linear(d, n_states)   # from pooled tokens

    def forward(self, x, mask):
        """x: (B,M) normalized, mask: (B,M) bool, True = observed."""
        toks = torch.stack([self.embed[i](x[:, i:i + 1]) for i in range(x.shape[1])], 1)
        toks = torch.where(mask.unsqueeze(-1), toks, self.mask_tok.expand_as(toks)) + self.mod_emb
        h = self.enc(toks)
        mu, logvar = self.recon(h).unbind(-1)
        return mu, logvar.clamp(-6, 4), self.state(h.mean(1))


def loss_fn(out, x, mask, y):
    mu, logvar, logits = out
    nll = .5 * (logvar + (x - mu) ** 2 / logvar.exp())
    miss = (~mask).float()
    l_miss = (nll * miss).sum() / miss.sum().clamp(min=1)       # what the model could not see
    l_obs = (nll * mask.float()).sum() / mask.float().sum() * .1
    return l_miss + l_obs + .5 * nn.functional.cross_entropy(logits, y)


def load_ensemble(folder=None):
    """Loads checkpoints/model_*.pt next to the project (not relative to the working directory, which silently
    gave an empty ensemble when the server was started from another folder)."""
    folder = folder or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "checkpoints")
    models = []
    for p in sorted(glob.glob(f"{folder}/model_*.pt")):
        ck = torch.load(p, map_location="cpu")
        n_sensors, n_states = ck["cfg"]
        m = SenseFusionNet(n_sensors, n_states)
        m.load_state_dict(ck["sd"])
        models.append(m.eval())
    return models


@torch.no_grad()
def ensemble_predict(models, x_raw, mask, mu0=NORM_MU, sd0=NORM_SD):
    """x_raw: (B,M) with NaN ok, mask: (B,M) bool (True = observed). mu0/sd0 = normalisation used in training
    (pass zeros/ones if x is already standardized). Returns mean, std (same units as x_raw), state probs."""
    x_raw = np.asarray(x_raw, float); mask = np.asarray(mask, bool) & np.isfinite(x_raw)   # NaN / Infinity are never "observed"
    x = torch.tensor((np.where(mask, x_raw, 0.0) - mu0) / sd0, dtype=torch.float32)
    m = torch.tensor(mask)
    outs = [mdl(x, m) for mdl in models]
    mus = torch.stack([o[0] for o in outs]); vars_ = torch.stack([o[1].exp() for o in outs])
    mu = mus.mean(0)
    var = (vars_ + mus ** 2).mean(0) - mu ** 2   # aleatoric + model (ensemble) uncertainty
    probs = torch.stack([o[2].softmax(-1) for o in outs]).mean(0)
    return (mu.numpy() * sd0 + mu0, var.clamp(min=1e-6).sqrt().numpy() * sd0, probs.numpy())
