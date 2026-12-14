#!/usr/bin/env python3
"""Train ODformer on full OD matrices using masked squared error."""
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
from isa_od.baselines.odformer import ODformer
from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows
from isa_od.metrics.od_metrics import observed_rmse_mae_per_h


def _batch(ds, starts, device):
    hist = torch.stack([ds.x[s : s + ds.H] for s in starts]).to(device).float()
    y = torch.stack([ds.x[s + ds.H : s + ds.H + ds.K] for s in starts]).to(device).float()
    m = torch.stack([ds.m_obs[s + ds.H : s + ds.H + ds.K] for s in starts]).to(device)
    return hist, y, m


def evaluate(model, ds, device, batch_size=2):
    model.eval()
    preds, ys, ms = [], [], []
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), batch_size):
            hist, y, m = _batch(ds, ds.valid_starts[i : i + batch_size], device)
            preds.append(model(hist).cpu())
            ys.append(y.cpu())
            ms.append(m.cpu())
    return observed_rmse_mae_per_h(torch.cat(preds), torch.cat(ys), torch.cat(ms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--channels", type=int, default=8)
    ap.add_argument("--n-heads", type=int, default=2)
    ap.add_argument("--period-p", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=2)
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

    g = np.load(args.processed / "graphs.npz")
    phys = g["physical"].astype(np.float32)
    phys = phys / phys.sum(1, keepdims=True).clip(min=1e-6)
    supports = np.stack([np.eye(train_ds.N, dtype=np.float32), phys])

    model = ODformer(
        n_stations=train_ds.N, supports=supports, H=args.H, K=args.K,
        channels=args.channels, n_heads=args.n_heads, period_p=args.period_p,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"ODformer C={args.channels} p={args.period_p} params {n_params/1e6:.3f}M | "
        f"train {len(train_ds.valid_starts)} val {len(val_ds.valid_starts)} test {len(test_ds.valid_starts)}"
    )

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_rmse = math.inf
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(train_ds.valid_starts))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            starts = [train_ds.valid_starts[j] for j in order[i : i + args.batch_size]]
            hist, y, m = _batch(train_ds, starts, device)
            model.extractor.observe(hist)
            loss = masked_mse(model(hist), y, m)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        idx = model.extractor.refresh()  # period sets from the previous epoch

        val = evaluate(model, val_ds, device, args.batch_size)
        val_rmse = float(np.mean([r for r, _ in val]))
        val_mae = float(np.mean([m for _, m in val]))
        if val_rmse < best_rmse - 1e-4:
            best_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"epoch {epoch+1:3d} | mse {tot/max(nb,1):.1f} | val RMSE {val_rmse:.2f} "
                f"MAE {val_mae:.2f} (best {best_rmse:.2f}) | periods {idx.tolist()} | es {bad}/{args.patience}"
            )
        if bad >= args.patience:
            print(f"early stop at {epoch+1}")
            break

    model.load_state_dict(best_state)
    test = evaluate(model, test_ds, device, args.batch_size)
    print("\n=== ODformer full-matrix test (July 29-31), observed cells ===")
    for h, (r, m) in enumerate(test):
        print(f"{h+1:>4}h     | RMSE {r:9.2f} MAE {m:7.2f}")
    print(f"best val RMSE {best_rmse:.2f} | period set {model.extractor.period_idx.tolist()}")

    tag = f"odformer_C{args.channels}_H{args.H}_K{args.K}_seed{args.seed}"
    out = {
        "model": "ODformer",
        "config": vars(args) | {"n_params": n_params},
        "test": [{"rmse": r, "mae": m} for r, m in test],
        "best_val_rmse": best_rmse,
        "period_idx": model.extractor.period_idx.tolist(),
    }
    (args.out / f"{tag}.json").write_text(json.dumps(out, indent=2, default=str))
    if args.save:
        torch.save(best_state, args.out / f"{tag}.pt")
    print(f"saved {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
