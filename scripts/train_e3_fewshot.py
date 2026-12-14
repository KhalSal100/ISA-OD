#!/usr/bin/env python3
"""E3b: few-shot adaptation — pretrain on July 2019, finetune on K days of May 2020.

Adapt window: the K days immediately preceding the test window (K in {3,7,14}),
which is the data an operator would actually have. Test on held-out May 29-31.

Adapting on 1-K May instead (--adapt-mode early) conflates two things: how much
adaptation data there is, and how stale it is. May 2020 is not one regime --
published volume rises 138 % from May 1-3 to May 29-31 as restrictions eased --
so early-May windows train the model toward less than half the test period's
level, and more of that data makes the fit worse, not better.

Model selection uses a chronological tail of the *adapt* window as validation,
separated from the finetuning windows by a K-hour gap so their target hours never
overlap. The test set is scored exactly once, after the best epoch is chosen.

  .venv/bin/python -u scripts/train_e3_fewshot.py --ckpt outputs/e1/e1_201907_H24_K6_d128_seed1.pt --adapt-days 7
"""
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

from isa_od.data.splits import chronological_split
from isa_od.data.sydney import SydneyWindows
from isa_od.losses.censored import censored_nb_nll, nb_censored_log_cdf, nb_truncated_mean
from isa_od.metrics.od_metrics import observed_rmse_mae_per_h
from isa_od.models.isa_od import ISAOD
from train_isa_od import build_pair_mask, compute_hm_table

IN_TRAIN = [f"2019-07-{d:02d}" for d in range(1, 25)]
TEST_DATES = ["2020-05-29", "2020-05-30", "2020-05-31"]


def daterange(a: str, b: str):
    s = date.fromisoformat(a)
    e = date.fromisoformat(b)
    out = []
    cur = s
    while cur <= e:
        out.append(cur.isoformat())
        cur += timedelta(days=1)
    return out


def evaluate(model, ds, batch_size=8):
    model.eval()
    mus, alphas, ys, mos, mcs = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), batch_size):
            b = ds.collate(ds.valid_starts[i : i + batch_size])
            mu, alpha = model(b["station_feats"], b["pair_hist"], b["tf_hist"], b["tf_tgt"], b["hm_tgt"],
                          b.get("dev_out"), b.get("dev_in"), b.get("recent_pair"), b.get("rate_drop"))
            mus.append(mu)
            alphas.append(alpha)
            ys.append(b["y"])
            mos.append(b["m_obs"])
            mcs.append(b["m_cens"])
    mu = torch.cat(mus)
    alpha = torch.cat(alphas)
    y = torch.cat(ys)
    m_obs = torch.cat(mos)
    m_cens = torch.cat(mcs)
    raw = observed_rmse_mae_per_h(mu, y, m_obs)
    mu_t = mu.clone()
    obs = m_obs.bool()
    if obs.any():
        mu_t[obs] = nb_truncated_mean(mu[obs], alpha[obs])
    trunc = observed_rmse_mae_per_h(mu_t, y, m_obs)
    sel = (m_obs | m_cens).flatten()
    auc = float("nan")
    if sel.any():
        from sklearn.metrics import roc_auc_score

        labels = m_cens.flatten()[sel].cpu().numpy().astype(int)
        scores = nb_censored_log_cdf(mu.flatten()[sel], alpha.flatten()[sel]).exp().cpu().numpy()
        ok = np.isfinite(scores)
        if ok.any() and labels[ok].min() != labels[ok].max():
            auc = float(roc_auc_score(labels[ok], scores[ok]))
    return raw, trunc, auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--adapt-days", type=int, default=7, choices=[1, 3, 7, 14])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--val-frac", type=float, default=0.2, help="chronological tail of the adapt window held out for model selection")
    ap.add_argument(
        "--adapt-drift-ref", action="store_true",
        help="let the adaptive head's drift reference track the adaptation data "
             "(default: frozen, so drift stays measured against the training regime)",
    )
    ap.add_argument(
        "--adapt-mode", choices=["recent", "early"], default="recent",
        help="'recent' adapts on the D days immediately before the test window; "
             "'early' adapts on 1-D May, which conflates data quantity with staleness",
    )
    ap.add_argument(
        "--head-mode", choices=["softplus", "logmu", "blend", "adaptive", "residual"], default="softplus",
        help="conditional-mean head: v5 softplus (default), multiplicative logmu, or gated HM blend",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.adapt_mode == "recent":
        # the D days immediately before the test window -- what an operator has
        last = date.fromisoformat(TEST_DATES[0]) - timedelta(days=1)
        first = last - timedelta(days=args.adapt_days - 1)
    else:
        # legacy: the first D days of the month, which are up to four weeks stale
        first = date(2020, 5, 1)
        last = first + timedelta(days=args.adapt_days - 1)
    adapt_dates = daterange(first.isoformat(), last.isoformat())
    print(f"adapt: {adapt_dates[0]} .. {adapt_dates[-1]} ({args.adapt_days} days) | test: {TEST_DATES}")

    train_ds_july = SydneyWindows(args.processed, "201907", IN_TRAIN, args.H, args.K)
    hm_july = compute_hm_table(train_ds_july)
    adapt_ds = SydneyWindows(args.processed, "202005", adapt_dates, args.H, args.K, norm_stats=train_ds_july.stats(), hm_table=hm_july).to(device)
    test_ds = SydneyWindows(args.processed, "202005", TEST_DATES, args.H, args.K, norm_stats=train_ds_july.stats(), hm_table=hm_july).to(device)

    all_starts = list(adapt_ds.valid_starts)
    fit_starts, val_starts = chronological_split(all_starts, args.K, args.val_frac)
    if not val_starts:
        print("warning: adapt window too small for a val split -- using a fixed epoch budget")
    print(
        f"adapt windows {len(all_starts)} (fit {len(fit_starts)} / val {len(val_starts)}, gap {args.K}h) "
        f"| test windows {len(test_ds.valid_starts)}"
    )

    graphs = np.load(args.processed / "graphs.npz")
    G = np.stack([graphs["physical"], graphs["dtw_similarity"], graphs["correlation"]])
    model = ISAOD(n_stations=train_ds_july.N, graphs=G, d_model=args.d_model, H=args.H, K_max=max(32, args.K), head_mode=args.head_mode).to(device)
    sd = torch.load(args.ckpt, map_location=device)
    sd = {k: v for k, v in sd.items() if k in {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}}
    model.load_state_dict(sd, strict=False)
    print(f"loaded {args.ckpt}")
    if args.head_mode == "residual":
        # The reference characterises the training regime; letting it track the
        # adaptation data re-references the correction to that data and switches
        # it off exactly while adapting.
        model.freeze_dev_ref = not args.adapt_drift_ref
        print(f"level reference {float(model.dev_ref_out):+.4f}/{float(model.dev_ref_in):+.4f}, "
              f"{'adapting' if args.adapt_drift_ref else 'frozen'}")
    if args.head_mode == "adaptive":
        model.freeze_stale_ref = not args.adapt_drift_ref
        print(
            f"drift reference {float(model.stale_ref):+.4f}, "
            f"{'adapting' if args.adapt_drift_ref else 'frozen'} during fine-tuning"
        )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_trunc = math.inf
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    for epoch in range(args.epochs):
        model.train()
        order = np.random.permutation(len(fit_starts))
        tot, nb = 0.0, 0
        for i in range(0, len(order), 8):
            starts = [fit_starts[j] for j in order[i : i + 8]]
            b = adapt_ds.collate(starts)
            mu, alpha = model(b["station_feats"], b["pair_hist"], b["tf_hist"], b["tf_tgt"], b["hm_tgt"],
                          b.get("dev_out"), b.get("dev_in"), b.get("recent_pair"), b.get("rate_drop"))
            pm = build_pair_mask(b["m_obs"], b["m_cens"], 0.5, 0.05)
            mm_obs = b["m_obs"] & pm.unsqueeze(1)
            mm_cens = b["m_cens"] & pm.unsqueeze(1)
            loss = censored_nb_nll(mu, alpha, b["y"], mm_obs, mm_cens)
            if not torch.isfinite(loss):
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            tot += loss.item()
            nb += 1
        if val_starts:
            saved = adapt_ds.valid_starts
            adapt_ds.valid_starts = val_starts
            _, v_trunc, v_auc = evaluate(model, adapt_ds)
            adapt_ds.valid_starts = saved
            val_rmse = (
                float(np.mean([r for r, _ in v_trunc]))
                if all(np.isfinite(r) for r, _ in v_trunc)
                else math.inf
            )
        else:  # no val split: last epoch wins
            val_rmse, v_auc = -float(epoch), float("nan")
        print(
            f"epoch {epoch+1:3d} | nll {tot/max(nb,1):.3f} | val trunc RMSE {val_rmse:.2f} "
            f"(best {best_trunc:.2f}) | es {bad}/{args.patience} | val auc {v_auc:.3f}"
        )
        if val_rmse < best_trunc - 1e-4:
            best_trunc = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if bad >= args.patience:
            print(f"early stop at {epoch+1}")
            break

    model.load_state_dict(best_state)
    raw, trunc, auc = evaluate(model, test_ds)
    hm_trunc = hm_rmse(trunc, raw, test_ds, hm_july, args.K)

    print(f"\n=== E3b few-shot ({args.adapt_days}d adapt) vs HM_July ===")
    print(f"{'h':>3} | {'raw RMSE':>8} {'MAE':>6} | {'trunc RMSE':>10} {'MAE':>6} | {'HM RMSE':>8} {'MAE':>6}")
    for h in range(args.K):
        rr, rm = raw[h]
        tr, tm = trunc[h]
        print(f"{h+1:>3} | {rr:8.2f} {rm:6.2f} | {tr:10.2f} {tm:6.2f} |")

    out = {"adapt_days": args.adapt_days, "ckpt": str(args.ckpt), "raw": [{"rmse": r, "mae": m} for r, m in raw], "trunc": [{"rmse": r, "mae": m} for r, m in trunc], "auc": auc, "best_trunc": best_trunc}
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2, default=str))
        print(f"saved {args.out}")


def hm_rmse(trunc, raw, test_ds, hm_table, K):
    x_te = test_ds.x.cpu().numpy()
    mo_te = test_ds.m_obs.cpu().numpy()
    dh_te = test_ds.dow_hour.cpu().numpy()
    hm_np = hm_table.cpu().numpy()
    out = []
    for h in range(K):
        se = ae = n = 0
        for s in test_ds.valid_starts:
            t = s + test_ds.H + h
            pred = hm_np[dh_te[t]]
            m = mo_te[t]
            if not m.any():
                continue
            e = (pred - x_te[t])[m]
            se += (e ** 2).sum()
            ae += np.abs(e).sum()
            n += e.size
        out.append((float(np.sqrt(se / max(n, 1))), float(ae / max(n, 1))))
    return out


if __name__ == "__main__":
    main()
