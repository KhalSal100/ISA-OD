#!/usr/bin/env python3
"""Vector-LSTM full-matrix baseline (shared LSTM per OD pair)."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from isa_od.baselines.harness import masked_mse
from isa_od.baselines.vector_lstm import VectorLSTM
from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows


def evaluate(model, ds, device, batch_size=8):
    model.eval()
    mses, maes, ns = [], [], []
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), batch_size):
            starts = ds.valid_starts[i : i + batch_size]
            b = ds.collate(starts)
            hist = b["pair_hist"][..., 0].to(device) if False else None
            ys, ms, preds = [], [], []
            for s in starts:
                xh = ds.x[s : s + ds.H].unsqueeze(0).to(device)
                pred = model(xh)
                y = ds.x[s + ds.H : s + ds.H + ds.K].to(device)
                m = ds.m_obs[s + ds.H : s + ds.H + ds.K].to(device)
                sel = m.bool()
                if sel.any():
                    e = pred[0][sel] - y[sel].float()
                    mses.append((e ** 2).sum().item())
                    maes.append(e.abs().sum().item())
                    ns.append(sel.sum().item())
    return (math.sqrt(sum(mses) / sum(ns)), sum(maes) / sum(ns)) if ns else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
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
    for ds in [train_ds, val_ds, test_ds]:
        ds.to(device)

    model = VectorLSTM(hidden=args.hidden, K=args.K).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"VectorLSTM h={args.hidden} params {n_params/1e3:.1f}K | train {len(train_ds.valid_starts)} val {len(val_ds.valid_starts)} test {len(test_ds.valid_starts)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = math.inf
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
        vr, vm = evaluate(model, val_ds, device)
        if vr < best - 1e-4:
            best = vr
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1:3d} | mse {tot/max(nb,1):.1f} | val RMSE {vr:.2f} MAE {vm:.2f} (best {best:.2f}) | es {bad}/{args.patience}")
        if bad >= args.patience:
            print(f"early stop at {epoch+1}")
            break

    model.load_state_dict(best_state)
    tr, tm = evaluate(model, test_ds, device)
    print(f"\n=== VectorLSTM full-matrix test RMSE {tr:.2f} MAE {tm:.2f} | best val {best:.2f} ===")
    tag = f"vector_lstm_h{args.hidden}_H{args.H}_K{args.K}_seed{args.seed}"
    (args.out / f"{tag}.json").write_text(json.dumps({"model": "VectorLSTM", "hidden": args.hidden, "H": args.H, "K": args.K, "seed": args.seed, "n_params": n_params, "test_rmse": tr, "test_mae": tm, "best_val_rmse": best}, indent=2, default=str))
    if args.save:
        torch.save(best_state, args.out / f"{tag}.pt")
    print(f"saved {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
