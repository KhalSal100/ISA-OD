#!/usr/bin/env python3
"""Train AGCRN on the busiest OD pairs using masked squared error."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from isa_od.baselines.agcrn import AGCRN
from isa_od.baselines.harness import KeyPairWindows, masked_mse, select_key_pairs
from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--k-sel", type=int, default=1000)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=25)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rnn-units", type=int, default=64)
    ap.add_argument("--embed-dim", type=int, default=10)
    ap.add_argument("--cheb-k", type=int, default=2)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--test-key", type=str, default=None, help="if set, zero-shot eval on this month (no training)")
    ap.add_argument("--out", type=Path, default=Path("outputs/baselines"))
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    pairs = select_key_pairs(args.processed, "201907", IN_REGIME["train"], k=args.k_sel)
    print(f"key pairs: {len(pairs)} (requested {args.k_sel})")

    if args.test_key is not None:
        train_ds = SydneyWindows(args.processed, "201907", IN_REGIME["train"], args.H, args.K)
        test_dates = ["2020-05-29", "2020-05-30", "2020-05-31"] if args.test_key == "202005" else IN_REGIME["test"]
        test_ds = KeyPairWindows(SydneyWindows(args.processed, args.test_key, test_dates, args.H, args.K, norm_stats=train_ds.stats()), pairs).sydney
        kp_test = KeyPairWindows(test_ds, pairs)
        print(f"zero-shot: 201907 -> {args.test_key} | test windows {len(kp_test.valid_starts)}")
        return

    train_ds = SydneyWindows(args.processed, "201907", IN_REGIME["train"], args.H, args.K)
    hm = None
    try:
        from train_isa_od import compute_hm_table

        hm = compute_hm_table(train_ds)
    except Exception:
        pass
    val_ds = SydneyWindows(args.processed, "201907", IN_REGIME["val"], args.H, args.K, norm_stats=train_ds.stats(), hm_table=hm)
    test_ds = SydneyWindows(args.processed, "201907", IN_REGIME["test"], args.H, args.K, norm_stats=train_ds.stats(), hm_table=hm)
    for ds in [train_ds, val_ds, test_ds]:
        ds.to(device)
    kp_train = KeyPairWindows(train_ds, pairs)
    kp_val = KeyPairWindows(val_ds, pairs)
    kp_test = KeyPairWindows(test_ds, pairs)

    n_params = None
    model = AGCRN(num_nodes=len(pairs), input_dim=1, rnn_units=args.rnn_units, embed_dim=args.embed_dim, cheb_k=args.cheb_k, horizon=args.K, num_layers=args.num_layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"AGCRN K_sel={len(pairs)} params {n_params/1e6:.2f}M | H={args.H} K={args.K} train {len(kp_train.valid_starts)} val {len(kp_val.valid_starts)} test {len(kp_test.valid_starts)}")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_rmse = math.inf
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
            x_hist = b["x_hist"].to(device).unsqueeze(-1).float()
            y = b["y"].to(device)
            m = b["m_obs"].to(device)
            pred = model(x_hist)
            loss = masked_mse(pred, y, m)
            if not torch.isfinite(loss):
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
            nb += 1

        val_rmse, val_mae = evaluate(model, kp_val, pairs) if False else _eval_kp(model, kp_val, device)
        if val_rmse < best_rmse - 1e-4:
            best_rmse = val_rmse
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch+1:3d} | mse {tot/max(nb,1):.3f} | val RMSE {val_rmse:.2f} MAE {val_mae:.2f} (best {best_rmse:.2f}) | es {bad}/{args.patience}")
        if bad >= args.patience:
            print(f"early stop at {epoch+1}")
            break

    model.load_state_dict(best_state)
    test_rmse, test_mae = _eval_kp(model, kp_test, device)
    print(f"\n=== AGCRN key-pair (K_sel={len(pairs)}) test RMSE {test_rmse:.2f} MAE {test_mae:.2f} | best val {best_rmse:.2f} ===")
    tag = f"agcrn_k{len(pairs)}_H{args.H}_K{args.K}_seed{args.seed}"
    out = {"model": "AGCRN", "k_sel": len(pairs), "H": args.H, "K": args.K, "seed": args.seed, "n_params": n_params, "test_rmse": test_rmse, "test_mae": test_mae, "best_val_rmse": best_rmse}
    (args.out / f"{tag}.json").write_text(json.dumps(out, indent=2, default=str))
    if args.save:
        torch.save(best_state, args.out / f"{tag}.pt")
    print(f"saved {args.out}/{tag}.json")


def _eval_kp(model, kp_ds, device, batch_size=16):
    model.eval()
    mses, maes, ns = [], [], []
    with torch.no_grad():
        for i in range(0, len(kp_ds.valid_starts), batch_size):
            b = kp_ds.collate(kp_ds.valid_starts[i : i + batch_size])
            x_hist = b["x_hist"].to(device).unsqueeze(-1).float()
            y = b["y"].to(device)
            m = b["m_obs"].to(device)
            pred = model(x_hist)
            sel = m.bool()
            if sel.any():
                e = pred[sel] - y[sel].float()
                mses.append((e ** 2).sum().item())
                maes.append(e.abs().sum().item())
                ns.append(sel.sum().item())
    if not ns:
        return float("nan"), float("nan")
    return math.sqrt(sum(mses) / sum(ns)), sum(maes) / sum(ns)


if __name__ == "__main__":
    main()
