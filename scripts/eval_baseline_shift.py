#!/usr/bin/env python3
"""Evaluate a baseline checkpoint with optional adaptation before the test window."""
import argparse
import json
import math
import random
import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from isa_od.baselines.harness import KeyPairWindows, masked_mse, select_key_pairs
from isa_od.data.splits import IN_REGIME, chronological_split, daterange
from isa_od.data.sydney import SydneyWindows
from isa_od.metrics.od_metrics import observed_rmse_mae_per_h
from train_isa_od import compute_hm_table

KEY_PAIR_MODELS = {"agcrn", "dcrnn"}
FULL_MATRIX_MODELS = {"odformer", "cnn2d", "vector_lstm"}
TEST_DATES = {
    "202005": ["2020-05-29", "2020-05-30", "2020-05-31"],
    "202006": ["2020-06-28", "2020-06-29", "2020-06-30"],
    "201907": IN_REGIME["test"],
}


def build_model(args, N: int, pairs, supports, device):
    if args.model == "agcrn":
        from isa_od.baselines.agcrn import AGCRN

        return AGCRN(
            num_nodes=len(pairs), input_dim=1, rnn_units=args.rnn_units,
            embed_dim=args.embed_dim, cheb_k=args.cheb_k, horizon=args.K,
            num_layers=args.num_layers,
        ).to(device)
    if args.model == "dcrnn":
        from isa_od.baselines.dcrnn import DCRNN
        from train_baseline_dcrnn import _adj_from_pairs

        return DCRNN(
            num_nodes=len(pairs), input_dim=1, rnn_units=args.rnn_units,
            horizon=args.K, adj_mx=_adj_from_pairs(pairs),
        ).to(device)
    if args.model == "odformer":
        from isa_od.baselines.odformer import ODformer

        return ODformer(
            n_stations=N, supports=supports, H=args.H, K=args.K,
            channels=args.channels, n_heads=2, period_p=args.period_p,
        ).to(device)
    if args.model == "cnn2d":
        from isa_od.baselines.cnn2d import CNN2D_OD

        return CNN2D_OD(N=N, K=args.K, hidden=args.hidden).to(device)
    if args.model == "vector_lstm":
        from isa_od.baselines.vector_lstm import VectorLSTM

        return VectorLSTM(hidden=args.hidden, K=args.K).to(device)
    raise ValueError(args.model)


def _forward(model, name, ds, starts, kp, device):
    """Returns pred, y, m_obs as [B, K, ...] on the model's native support."""
    if name in KEY_PAIR_MODELS:
        b = kp.collate(starts)
        x = b["x_hist"].to(device).unsqueeze(-1).float()
        return model(x), b["y"].to(device).float(), b["m_obs"].to(device)
    hist = torch.stack([ds.x[s : s + ds.H] for s in starts]).to(device).float()
    y = torch.stack([ds.x[s + ds.H : s + ds.H + ds.K] for s in starts]).to(device).float()
    m = torch.stack([ds.m_obs[s + ds.H : s + ds.H + ds.K] for s in starts]).to(device)
    return model(hist), y, m


def evaluate(model, name, ds, kp, device, batch_size, oi=None, di=None):
    """Native-support metrics, plus key-pair-restricted metrics for full-matrix models."""
    model.eval()
    preds, ys, ms = [], [], []
    kp_preds, kp_ys, kp_ms = [], [], []
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), batch_size):
            starts = ds.valid_starts[i : i + batch_size]
            pred, y, m = _forward(model, name, ds, starts, kp, device)
            preds.append(pred.cpu())
            ys.append(y.cpu())
            ms.append(m.cpu())
            if name in FULL_MATRIX_MODELS and oi is not None:
                k = torch.arange(pred.shape[1])[:, None]
                kp_preds.append(pred[:, k, oi, di].cpu())
                kp_ys.append(y[:, k, oi, di].cpu())
                kp_ms.append(m[:, k, oi, di].cpu())
    native = observed_rmse_mae_per_h(torch.cat(preds), torch.cat(ys), torch.cat(ms))
    if kp_preds:
        return native, observed_rmse_mae_per_h(torch.cat(kp_preds), torch.cat(kp_ys), torch.cat(kp_ms))
    return native, (native if name in KEY_PAIR_MODELS else None)


def hm_baseline(hm_table, ds, K):
    x = ds.x.cpu().numpy()
    mo = ds.m_obs.cpu().numpy()
    dh = ds.dow_hour.cpu().numpy()
    hm = hm_table.numpy()
    se, ae, n = np.zeros(K), np.zeros(K), np.zeros(K)
    for s in ds.valid_starts:
        for h in range(K):
            t = s + ds.H + h
            m = mo[t]
            if not m.any():
                continue
            e = (hm[dh[t]] - x[t])[m]
            se[h] += (e**2).sum()
            ae[h] += np.abs(e).sum()
            n[h] += e.size
    return [(float(np.sqrt(se[h] / max(n[h], 1))), float(ae[h] / max(n[h], 1))) for h in range(K)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(KEY_PAIR_MODELS | FULL_MATRIX_MODELS))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--test-key", default="202005", choices=sorted(TEST_DATES))
    ap.add_argument("--adapt-days", type=int, default=0, help="0 = zero-shot")
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--k-sel", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--adapt-mode", choices=["recent", "early"], default="recent")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rnn-units", type=int, default=64)
    ap.add_argument("--embed-dim", type=int, default=10)
    ap.add_argument("--cheb-k", type=int, default=2)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--channels", type=int, default=48)
    ap.add_argument("--period-p", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("outputs/baselines"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    july = SydneyWindows(args.processed, "201907", IN_REGIME["train"], args.H, args.K)
    hm_july = compute_hm_table(july)
    pairs = select_key_pairs(args.processed, "201907", IN_REGIME["train"], k=args.k_sel)

    test_key = args.test_key
    test_ds = SydneyWindows(
        args.processed, test_key, TEST_DATES[test_key], args.H, args.K,
        norm_stats=july.stats(), hm_table=hm_july,
    ).to(device)
    kp_test = KeyPairWindows(test_ds, pairs)
    oi, di = kp_test.oi, kp_test.di

    g = np.load(args.processed / "graphs.npz")
    phys = g["physical"].astype(np.float32)
    phys = phys / phys.sum(1, keepdims=True).clip(min=1e-6)
    supports = np.stack([np.eye(july.N, dtype=np.float32), phys])

    model = build_model(args, july.N, pairs, supports, device)
    sd = torch.load(args.ckpt, map_location=device)
    known = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    missing = [k for k in sd if k not in known]
    if missing:
        print(f"warning: {len(missing)} checkpoint keys not in model, ignored: {missing[:5]}")
    model.load_state_dict({k: v for k, v in sd.items() if k in known}, strict=False)
    if args.model == "odformer" and "period_buf" not in sd:
        # Reconstruct missing period indices using the original batch size of one.
        for s in july.valid_starts:
            model.extractor.observe(july.x[s : s + args.H].unsqueeze(0).float())
        model.period_buf = model.extractor.refresh().to(device)
        print(f"odformer: rebuilt period set {model.period_buf.tolist()} from the training windows")
    print(f"loaded {args.ckpt} | model={args.model} | 201907 -> {test_key} {TEST_DATES[test_key]}")

    if args.adapt_days > 0:
        if args.adapt_mode == "recent":
            last = date.fromisoformat(TEST_DATES["202005"][0]) - timedelta(days=1)
            first = last - timedelta(days=args.adapt_days - 1)
        else:
            first = date(2020, 5, 1)
            last = first + timedelta(days=args.adapt_days - 1)
        adapt_dates = daterange(first.isoformat(), last.isoformat())
        adapt_ds = SydneyWindows(
            args.processed, "202005", adapt_dates, args.H, args.K,
            norm_stats=july.stats(), hm_table=hm_july,
        ).to(device)
        kp_adapt = KeyPairWindows(adapt_ds, pairs)

        all_starts = list(adapt_ds.valid_starts)
        fit_starts, val_starts = chronological_split(all_starts, args.K, args.val_frac)
        if not val_starts:
            print("warning: adapt window too small for a val split -- using a fixed epoch budget")
        print(f"adapt {adapt_dates[0]}..{adapt_dates[-1]} | fit {len(fit_starts)} val {len(val_starts)} (gap {args.K}h)")

        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        best = math.inf
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        bad = 0
        for epoch in range(args.epochs):
            model.train()
            order = np.random.permutation(len(fit_starts))
            tot, nb = 0.0, 0
            for i in range(0, len(order), args.batch_size):
                starts = [fit_starts[j] for j in order[i : i + args.batch_size]]
                pred, y, m = _forward(model, args.model, adapt_ds, starts, kp_adapt, device)
                loss = masked_mse(pred, y, m)
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                tot += loss.item()
                nb += 1
            if val_starts:
                saved = adapt_ds.valid_starts
                adapt_ds.valid_starts = val_starts
                kp_adapt.valid_starts = val_starts
                v, _ = evaluate(model, args.model, adapt_ds, kp_adapt, device, args.batch_size, oi, di)
                adapt_ds.valid_starts = saved
                kp_adapt.valid_starts = saved
                val_rmse = float(np.mean([r for r, _ in v]))
            else:
                val_rmse = -float(epoch)
            if val_rmse < best - 1e-4:
                best = val_rmse
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                bad = 0
            else:
                bad += 1
            print(f"epoch {epoch+1:3d} | mse {tot/max(nb,1):.1f} | val RMSE {val_rmse:.2f} (best {best:.2f}) | es {bad}/{args.patience}")
            if bad >= args.patience:
                print(f"early stop at {epoch+1}")
                break
        model.load_state_dict(best_state)

    native, keypair = evaluate(model, args.model, test_ds, kp_test, device, args.batch_size, oi, di)
    hm = hm_baseline(hm_july.cpu(), test_ds, args.K)

    label = "zero-shot" if args.adapt_days == 0 else f"{args.adapt_days}d finetune"
    print(f"\n=== {args.model} {label} | 201907 -> {test_key}, observed cells ===")
    print(f"{'h':>3} | {'RMSE':>8} {'MAE':>7} | {'kp RMSE':>8} {'kp MAE':>7} | {'HM RMSE':>8} {'HM MAE':>7}")
    for h in range(args.K):
        r, m = native[h]
        kr, km = keypair[h] if keypair else (float("nan"), float("nan"))
        hr, hmae = hm[h]
        print(f"{h+1:>3} | {r:8.2f} {m:7.2f} | {kr:8.2f} {km:7.2f} | {hr:8.2f} {hmae:7.2f}")

    tag = f"shift_{args.model}_{test_key}_a{args.adapt_days}_seed{args.seed}"
    (args.out / f"{tag}.json").write_text(json.dumps({
        "model": args.model,
        "ckpt": str(args.ckpt),
        "test_key": test_key,
        "test_dates": TEST_DATES[test_key],
        "adapt_days": args.adapt_days,
        "scope": "key-pair" if args.model in KEY_PAIR_MODELS else "full-matrix",
        "k_sel": len(pairs),
        "native": [{"rmse": r, "mae": m} for r, m in native],
        "key_pair": [{"rmse": r, "mae": m} for r, m in keypair] if keypair else None,
        "hm_july": [{"rmse": r, "mae": m} for r, m in hm],
        "n_windows": len(test_ds.valid_starts),
        "config": vars(args),
    }, indent=2, default=str))
    print(f"saved {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
