#!/usr/bin/env python3
"""2D-CNN full-matrix OD baseline (OD matrix as image, masked MSE)."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from isa_od.baselines.cnn2d import CNN2D_OD
from isa_od.baselines.harness import masked_mse
from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows


def evaluate(model, ds, device, batch_size=4):
    model.eval()
    mses, maes, ns = [], [], []
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), batch_size):
            b = ds.collate(ds.valid_starts[i : i + batch_size])
            x = b["y"].to(device) if False else None
            hist = torch.stack([ds.x[s : s + ds.H].to(device) for s in ds.valid_starts[i : i + batch_size]])
            y = torch.stack([ds.x[s + ds.H : s + ds.H + ds.K].to(device) for s in ds.valid_starts[i : i + batch_size]])
            m = torch.stack([ds.m_obs[s + ds.H : s + ds.H + ds.K].to(device) for s in ds.valid_starts[i : i + batch_size]])
            pred = model(hist)
            sel = m.bool()
            if sel.any():
                e = pred[sel] - y[sel]
                mses.append((e ** 2).sum().item())
                maes.append(e.abs().sum().item())
                ns.append(sel.sum().item())
    if not ns:
        return float("nan"), float("nan")
    return math.sqrt(sum(mses) / sum(ns)), sum(maes) / sum(ns)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("outputs/baselines"))
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = SydneyWindows(args.processed, "201907", IN_REGIME["train"], args.H, args.K)
    val_ds = SydneyWindows(args.processed, "201907", IN_REGIME["val"], args.H, args.K, norm_stats=train_ds.stats())
    test_ds = SydneyWindows(args.processed, "201907", IN_REGIME["test"], args.H, args.K, norm_stats=train_ds.stats())

    model = CNN2D_OD(N=train_ds.N, K=args.K, hidden=args.hidden).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CNN2D params {n_params/1e6:.2f}M | train {len(train_ds.valid_starts)} val {len(val_ds.valid_starts)} test {len(test_ds.valid_starts)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_rmse = math.inf
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(train_ds.valid_starts))
        tot = 0.0
        nb = 0
        for i in range(0, len(order), args.batch_size):
            starts = [train_ds.valid_starts[j] for j in order[i : i + args.batch_size]]
            hist = torch.stack([train_ds.x[s : s + train_ds.H] for s in starts]).to(device)
            y = torch.stack([train_ds.x[s + train_ds.H : s + train_ds.H + train_ds.K] for s in starts]).to(device)
            m = torch.stack([train_ds.m_obs[s + train_ds.H : s + train_ds.H + train_ds.K] for s in starts]).to(device)
            pred = model(hist)
            loss = masked_mse(pred, y, m)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        val_rmse, val_mae = evaluate(model, val_ds, device)
        if val_rmse < best_rmse - 1e-4:
            best_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1:3d} | mse {tot/max(nb,1):.1f} | val RMSE {val_rmse:.2f} MAE {val_mae:.2f} (best {best_rmse:.2f}) | es {bad}/{args.patience}")
        if bad >= args.patience:
            print(f"early stop at {epoch+1}")
            break

    model.load_state_dict(best_state)
    test_rmse, test_mae = evaluate(model, test_ds, device)
    print(f"\n=== CNN2D full-matrix test RMSE {test_rmse:.2f} MAE {test_mae:.2f} | best val {best_rmse:.2f} ===")
    tag = f"cnn2d_H{args.H}_K{args.K}_h{args.hidden}_seed{args.seed}"
    out = {"model": "CNN2D", "H": args.H, "K": args.K, "seed": args.seed, "n_params": n_params, "test_rmse": test_rmse, "test_mae": test_mae, "best_val_rmse": best_rmse}
    (args.out / f"{tag}.json").write_text(json.dumps(out, indent=2, default=str))
    if args.save:
        torch.save(best_state, args.out / f"{tag}.pt")
    print(f"saved {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
