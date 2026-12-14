#!/usr/bin/env python3
"""DCRNN key-pair baseline (diffusion GCN + seq2seq GRU, masked MSE)."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch

from isa_od.baselines.dcrnn import DCRNN
from isa_od.baselines.harness import KeyPairWindows, masked_mse, select_key_pairs
from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows


def _adj_from_pairs(pairs):
    K = len(pairs)
    adj = np.zeros((K, K), dtype=np.float32)
    for i in range(K):
        for j in range(K):
            if pairs[i][0] == pairs[j][0] or pairs[i][1] == pairs[j][1]:
                adj[i, j] = 1.0
    adj /= adj.sum(1, keepdims=True).clip(min=1)
    return adj


def _eval(model, kp_ds, device, batch_size=16):
    model.eval()
    mses, maes, ns = [], [], []
    with torch.no_grad():
        for i in range(0, len(kp_ds.valid_starts), batch_size):
            b = kp_ds.collate(kp_ds.valid_starts[i : i + batch_size])
            x = b["x_hist"].to(device).unsqueeze(-1).float()
            y = b["y"].to(device)
            m = b["m_obs"].to(device)
            pred = model(x)
            sel = m.bool()
            if sel.any():
                e = pred[sel] - y[sel].float()
                mses.append((e ** 2).sum().item())
                maes.append(e.abs().sum().item())
                ns.append(sel.sum().item())
    return (math.sqrt(sum(mses) / sum(ns)), sum(maes) / sum(ns)) if ns else (float("nan"), float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k-sel", type=int, default=1000)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rnn-units", type=int, default=64)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("outputs/baselines"))
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = select_key_pairs(args.processed, "201907", IN_REGIME["train"], k=args.k_sel)
    adj = _adj_from_pairs(pairs)
    print(f"key pairs: {len(pairs)}")

    train_ds = SydneyWindows(args.processed, "201907", IN_REGIME["train"], args.H, args.K)
    val_ds = SydneyWindows(args.processed, "201907", IN_REGIME["val"], args.H, args.K, norm_stats=train_ds.stats())
    test_ds = SydneyWindows(args.processed, "201907", IN_REGIME["test"], args.H, args.K, norm_stats=train_ds.stats())
    for ds in [train_ds, val_ds, test_ds]:
        ds.to(device)
    kp_train = KeyPairWindows(train_ds, pairs)
    kp_val = KeyPairWindows(val_ds, pairs)
    kp_test = KeyPairWindows(test_ds, pairs)

    model = DCRNN(num_nodes=len(pairs), input_dim=1, rnn_units=args.rnn_units, horizon=args.K, adj_mx=adj).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"DCRNN K_sel={len(pairs)} params {n_params/1e6:.2f}M | train {len(kp_train.valid_starts)} val {len(kp_val.valid_starts)} test {len(kp_test.valid_starts)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best = math.inf
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(kp_train.valid_starts))
        tot = 0.0
        nb = 0
        for i in range(0, len(order), args.batch_size):
            starts = [kp_train.valid_starts[j] for j in order[i : i + args.batch_size]]
            b = kp_train.collate(starts)
            x = b["x_hist"].to(device).unsqueeze(-1).float()
            y = b["y"].to(device)
            m = b["m_obs"].to(device)
            pred = model(x)
            loss = masked_mse(pred, y, m)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1
        vr, vm = _eval(model, kp_val, device)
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
    tr, tm = _eval(model, kp_test, device)
    print(f"\n=== DCRNN key-pair test RMSE {tr:.2f} MAE {tm:.2f} | best val {best:.2f} ===")
    tag = f"dcrnn_k{len(pairs)}_H{args.H}_K{args.K}_seed{args.seed}"
    (args.out / f"{tag}.json").write_text(json.dumps({"model": "DCRNN", "k_sel": len(pairs), "H": args.H, "K": args.K, "seed": args.seed, "n_params": n_params, "test_rmse": tr, "test_mae": tm, "best_val_rmse": best}, indent=2, default=str))
    if args.save:
        torch.save(best_state, args.out / f"{tag}.pt")
    print(f"saved {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
