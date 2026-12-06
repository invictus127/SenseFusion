"""Train an ensemble with random sensor dropout:  python train.py --ensemble 3 --epochs 15"""
import argparse
import torch
from sensefusion.simulator import make_dataset, NORM_MU, NORM_SD
from sensefusion.model import SenseFusionNet, loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("--ensemble", type=int, default=3)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--n", type=int, default=60000)
a = ap.parse_args()

X, y = make_dataset(a.n, seed=1)
X = torch.tensor((X - NORM_MU) / NORM_SD, dtype=torch.float32)
y = torch.tensor(y)

for k in range(a.ensemble):
    torch.manual_seed(k)
    net = SenseFusionNet(len(NORM_MU), 4)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for ep in range(a.epochs):
        perm, tot = torch.randperm(len(X)), 0.0
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            xb, yb = X[idx], y[idx]
            mask = torch.rand_like(xb) > .35                      # random modality dropout
            empty = ~mask.any(1)
            mask[empty, torch.randint(0, xb.shape[1], (int(empty.sum()),))] = True  # keep >=1 sensor
            loss = loss_fn(net(xb, mask), xb, mask, yb)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        print(f"model {k} epoch {ep + 1}/{a.epochs} loss {tot / (len(X) / 256):.3f}")
    torch.save({"cfg": (len(NORM_MU), 4), "sd": net.state_dict()}, f"checkpoints/model_{k}.pt")
