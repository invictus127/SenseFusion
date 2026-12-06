"""Train the masked multimodal ensemble on the REAL machine-failure data:  python train_machine.py"""
import argparse, os
import torch
from sensefusion.realdata import load_machine
from sensefusion.model import SenseFusionNet, loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("--ensemble", type=int, default=5)
ap.add_argument("--epochs", type=int, default=200)
a = ap.parse_args()
d = load_machine()
X, y = torch.tensor(d["Xtr"], dtype=torch.float32), torch.tensor(d["ytr"])
M = X.shape[1]
os.makedirs("checkpoints/machine", exist_ok=True)
for k in range(a.ensemble):
    torch.manual_seed(k)
    net = SenseFusionNet(M, 2)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    for ep in range(a.epochs):
        perm, tot = torch.randperm(len(X)), 0.0
        for i in range(0, len(X), 64):
            xb, yb = X[perm[i:i + 64]], y[perm[i:i + 64]]
            mask = torch.rand_like(xb) > torch.rand(len(xb), 1) * .6      # random modality dropout
            empty = ~mask.any(1)
            mask[empty, torch.randint(0, M, (int(empty.sum()),))] = True
            loss = loss_fn(net(xb, mask), xb, mask, yb)
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        if ep % 20 == 0: print(f"model {k} epoch {ep} loss {tot / (len(X) / 64):.3f}")
    torch.save({"cfg": (M, 2), "sd": net.state_dict()}, f"checkpoints/machine/model_{k}.pt")
