#!/usr/bin/env python3
"""Train ISA-OD and score forecasts on published targets.

Suppressed targets can contribute interval probabilities, receive a fixed
value or be excluded from the loss.
"""
import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows
from isa_od.losses.censored import (
    CENSOR_THRESHOLD,
    censored_nb_nll,
    nb_censored_log_cdf,
    nb_lower_truncated_mean,
    nb_truncated_mean,
)
from isa_od.metrics.od_metrics import observed_rmse_mae_per_h
from isa_od.models.isa_od import ISAOD

def surrogate_value(mode: str, threshold: int) -> int:
    """Return the point imputation for a suppressed target."""
    return {"ones": 1, "zeros": 0, "midpoint": (threshold - 1) // 2}[mode]


def build_pair_mask(m_obs, m_cens, p_cens=0.5, p_rand=0.05):
    with torch.no_grad():
        obs_any = m_obs.any(1)
        cens_any = m_cens.any(1)
        r = torch.rand_like(obs_any, dtype=torch.float32)
        mask = obs_any | (cens_any & (r < p_cens)) | (r < p_rand)
    return mask


def evaluate(model, ds, batch_size=8, compute_auc=True, cmax=None, alpha_scale=1.0):
    """Score published cells and any artificially hidden targets."""
    cmax = CENSOR_THRESHOLD - 1 if cmax is None else cmax
    model.eval()
    mus, ys, mos, mcs, alphas = [], [], [], [], []
    yts, mss = [], []
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), batch_size):
            starts = ds.valid_starts[i : i + batch_size]
            b = ds.collate(starts)
            mu, alpha = model(b["station_feats"], b["pair_hist"], b["tf_hist"], b["tf_tgt"], b["hm_tgt"],
                          b.get("dev_out"), b.get("dev_in"), b.get("recent_pair"), b.get("rate_drop"))
            mus.append(mu)
            alphas.append(alpha)
            ys.append(b["y"])
            mos.append(b["m_obs"])
            mcs.append(b["m_cens"])
            if "m_synth" in b:
                yts.append(b["y_true"])
                mss.append(b["m_synth"])
    mu = torch.cat(mus)
    alpha = torch.cat(alphas) * alpha_scale
    y = torch.cat(ys)
    m_obs = torch.cat(mos)
    m_cens = torch.cat(mcs)
    raw = observed_rmse_mae_per_h(mu, y, m_obs)
    obs = m_obs.to(torch.bool)
    mu_t = mu.clone()
    if obs.any():
        mu_t[obs] = nb_truncated_mean(mu[obs], alpha[obs], cmax)
    trunc = observed_rmse_mae_per_h(mu_t, y, m_obs)
    auc = float("nan")
    if compute_auc:
        sel = (m_obs | m_cens).flatten()
        mu_sel = mu.flatten()[sel]
        alpha_sel = alpha.flatten()[sel]
        p_lt = nb_censored_log_cdf(mu_sel, alpha_sel, cmax).exp()
        auc = _auc_from_cells(p_lt, m_obs.flatten()[sel], m_cens.flatten()[sel])
    sub = None
    if yts:
        sub = subthreshold_recovery(mu, alpha, torch.cat(yts), torch.cat(mss), cmax)
    return raw, trunc, auc, sub


def subthreshold_recovery(mu, alpha, y_true, m_synth, cmax):
    """Compare the lower truncated mean with fixed predictions on artificially hidden cells."""
    sel = m_synth.to(torch.bool)
    n = int(sel.sum())
    if n == 0:
        return None
    yt = y_true[sel].to(torch.float64)
    pred = nb_lower_truncated_mean(mu[sel], alpha[sel], cmax).to(torch.float64)

    def score(p):
        e = p - yt
        return {"rmse": float(torch.sqrt((e ** 2).mean())), "mae": float(e.abs().mean())}

    return {
        "n_cells": n,
        "true_mean": float(yt.mean()),
        "model": score(pred),
        "midpoint": score(torch.full_like(yt, (cmax) / 2.0)),
        "ones": score(torch.ones_like(yt)),
        "zeros": score(torch.zeros_like(yt)),
    }


def _auc_from_cells(p_lt, m_obs_sel, m_cens_sel):
    from sklearn.metrics import roc_auc_score

    scores = p_lt.cpu().numpy()
    labels = m_cens_sel.cpu().numpy().astype(int)
    ok = np.isfinite(scores)
    n_bad = int((~ok).sum())
    if n_bad:
        print(f"warning: {n_bad} non-finite P(Y<40) scores dropped from AUC")
    scores, labels = scores[ok], labels[ok]
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def compute_hm_table(train_ds, return_rate: bool = False):
    """Compute training means by weekday, hour and station pair, shaped [168, N, N].

    Optionally return the proportion of released observations that were published.
    """
    N = train_ds.N
    sums = np.zeros(N * N * 168, dtype=np.float64)
    cnts = np.zeros(N * N * 168, dtype=np.int64)
    slots = np.zeros(N * N * 168, dtype=np.int64)
    x = train_ds.x.cpu().numpy()
    mo = train_ds.m_obs.cpu().numpy()
    mc = train_ds.m_cens.cpu().numpy()
    dh = train_ds.dow_hour.cpu().numpy()
    allowed = train_ds.allowed.cpu().numpy()
    for t in np.nonzero(allowed)[0]:
        ii, jj = np.nonzero(mo[t])
        if ii.size:
            keys = (ii * N + jj) * 168 + dh[t]
            np.add.at(sums, keys, x[t, ii, jj])
            np.add.at(cnts, keys, 1)
        ri, rj = np.nonzero(mo[t] | mc[t])
        if ri.size:
            np.add.at(slots, (ri * N + rj) * 168 + dh[t], 1)
    hm = np.zeros(N * N * 168, dtype=np.float32)
    nz = cnts > 0
    hm[nz] = (sums[nz] / cnts[nz]).astype(np.float32)
    hm = torch.from_numpy(hm.reshape(N, N, 168).transpose(2, 0, 1).copy())
    if not return_rate:
        return hm
    rate = np.zeros(N * N * 168, dtype=np.float32)
    ok = slots > 0
    rate[ok] = (cnts[ok] / slots[ok]).astype(np.float32)
    rate = torch.from_numpy(rate.reshape(N, N, 168).transpose(2, 0, 1).copy())
    return hm, rate


def hm_rmse_mae(hm_table, test_ds, K):
    x_te = test_ds.x.cpu().numpy()
    mo_te = test_ds.m_obs.cpu().numpy()
    dh_te = test_ds.dow_hour.cpu().numpy()
    hm_np = hm_table.numpy()
    se = np.zeros(K)
    ae = np.zeros(K)
    n = np.zeros(K)
    for s in test_ds.valid_starts:
        for h in range(K):
            t = s + test_ds.H + h
            pred = hm_np[dh_te[t]]
            m = mo_te[t]
            if not m.any():
                continue
            e = (pred - x_te[t])[m]
            se[h] += (e**2).sum()
            ae[h] += np.abs(e).sum()
            n[h] += e.size
    return [
        (float(np.sqrt(se[h] / n[h])), float(ae[h] / n[h])) if n[h] else (float("nan"), float("nan"))
        for h in range(K)
    ]


def apply_regime_aug(b, max_log_k: float, generator=None):
    """Simulate a demand shift by rescaling each sample's historical means.

    Adjust pair deviations by the full log scale and station deviations by
    a random fraction of it. Keep recent values and targets unchanged.
    """
    if max_log_k <= 0.0:
        return b
    hm = b["hm_tgt"]
    dev = hm.new_empty(hm.shape[0]).uniform_(0.0, max_log_k, generator=generator)
    logk = dev
    k = torch.exp(logk)
    out = dict(b)
    out["hm_tgt"] = torch.log1p(torch.expm1(hm.clamp_min(0.0)) * k[:, None, None, None])

    ph = b.get("pair_hist")
    if ph is not None and ph.shape[-1] >= 5:
        ph = ph.clone()
        kb = k.view(-1, *([1] * (ph.dim() - 2)))
        lkb = logk.view(-1, *([1] * (ph.dim() - 2)))
        hm_hist = torch.expm1(ph[..., 3].clamp_min(0.0))
        # A zero deviation can also mean the observation equals its historical mean.
        defined = (ph[..., 3] > 0) & (ph[..., 1] > 0.5)
        ph[..., 3] = torch.log1p(hm_hist * kb)
        ph[..., 4] = torch.where(defined, ph[..., 4] - lkb, ph[..., 4])
        out["pair_hist"] = ph

    alpha = logk.new_empty(logk.shape).uniform_(0.0, 1.0, generator=generator)
    part = (alpha * logk)[:, None]
    for key in ("dev_out", "dev_in"):
        if b.get(key) is not None:
            out[key] = b[key] - part
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--key", default="201907")
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--enc-layers", type=int, default=2)
    ap.add_argument("--dec-layers", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--p-cens", type=float, default=0.5)
    ap.add_argument("--p-rand", type=float, default=0.05)
    ap.add_argument("--use-hm", action="store_true", default=True)
    ap.add_argument("--no-hm", dest="use_hm", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=Path("outputs/e1"))
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--load", type=Path, default=None, help="checkpoint to load (eval-only)")
    ap.add_argument("--use-pair-alpha", action="store_true")
    ap.add_argument(
        "--head-mode", choices=["softplus", "logmu", "blend", "adaptive", "residual"], default="residual",
        help="conditional-mean head: v5 softplus (default), multiplicative logmu, or gated HM blend",
    )
    ap.add_argument(
        "--loss-mode", choices=["censored", "ones", "zeros", "midpoint", "drop"], default="censored"
    )
    ap.add_argument(
        "--regime-aug", type=float, default=0.0,
        help="max log-scale of the simulated regime shift applied to the historical "
             "anchor during training (0 disables; 1.1 covers a 3x collapse)"
    )
    ap.add_argument(
        "--no-alpha-calib", action="store_true",
        help="skip the post-hoc dispersion calibration (fitted on validation)",
    )
    ap.add_argument(
        "--drift-kappa", type=float, default=100.0,
        help="adaptive head: pooling of the per-pair drift toward the network-wide "
             "estimate (0 = pair-level only)",
    )
    ap.add_argument(
        "--absent-as-censored", action="store_true",
        help="E2c: treat cells absent from the release as suppressed rather than zero",
    )
    ap.add_argument(
        "--synth-threshold", type=int, default=None,
        help="E2b: raise the suppression threshold to this value, hiding published "
             "cells below it so sub-threshold accuracy can be scored against known truth",
    )
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out.mkdir(parents=True, exist_ok=True)

    threshold = args.synth_threshold or CENSOR_THRESHOLD
    cmax = threshold - 1

    train_ds = SydneyWindows(args.processed, args.key, IN_REGIME["train"], args.H, args.K)
    if args.synth_threshold:
        # Hide targets before computing historical features.
        n_moved = int(train_ds.apply_synthetic_censoring(threshold, recompute_stats=True).sum())
        print(f"E2b: threshold {CENSOR_THRESHOLD} -> {threshold}, hid {n_moved:,} train cells")
    if args.absent_as_censored:
        n_flipped = train_ds.treat_absent_as_censored()
        print(f"E2c: reclassified {n_flipped:,} absent train cells as suppressed")
    train_ds = train_ds.to(device)
    if args.use_hm:
        hm_table, hm_rate = compute_hm_table(train_ds, return_rate=True)
        hm_table, hm_rate = hm_table.to(device), hm_rate.to(device)
    else:
        hm_table = hm_rate = None
    # Rebuild training features before sharing their statistics with other splits.
    if hm_table is not None:
        train_ds.set_hm(hm_table, hm_rate=hm_rate)
    val_ds = SydneyWindows(
        args.processed, args.key, IN_REGIME["val"], args.H, args.K,
        norm_stats=train_ds.stats(), hm_table=hm_table, hm_rate=hm_rate,
    )
    test_ds = SydneyWindows(
        args.processed, args.key, IN_REGIME["test"], args.H, args.K,
        norm_stats=train_ds.stats(), hm_table=hm_table, hm_rate=hm_rate,
    )
    if args.absent_as_censored:
        val_ds.treat_absent_as_censored()
        test_ds.treat_absent_as_censored()
    if args.synth_threshold:
        val_ds.apply_synthetic_censoring(threshold)
        n_test = int(test_ds.apply_synthetic_censoring(threshold).sum())
        print(f"E2b: hid {n_test:,} test cells (ground truth retained for scoring)")
    val_ds = val_ds.to(device)
    test_ds = test_ds.to(device)
    N = train_ds.N
    print(f"windows: train {len(train_ds.valid_starts)} | val {len(val_ds.valid_starts)} | test {len(test_ds.valid_starts)} | N={N}")

    graphs = np.load(args.processed / "graphs.npz")
    G = np.stack([graphs["physical"], graphs["dtw_similarity"], graphs["correlation"]])
    model = ISAOD(
        n_stations=N,
        graphs=G,
        d_model=args.d_model,
        n_heads=args.n_heads,
        enc_layers=args.enc_layers,
        dec_layers=args.dec_layers,
        dim_feedforward=args.ffn,
        H=args.H,
        K_max=max(32, args.K),
        dropout=args.dropout,
        use_pair_alpha=args.use_pair_alpha,
        head_mode=args.head_mode,
        drift_kappa=args.drift_kappa,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params/1e6:.2f}M | device {device}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    if args.load is not None:
        model.load_state_dict(torch.load(args.load, map_location=device), strict=False)
        print(f"loaded {args.load}")

    best_val = math.inf
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    bad = 0
    for epoch in range(0 if args.load is None else args.epochs, args.epochs):
        model.train()
        order = np.random.permutation(len(train_ds.valid_starts))
        tot, nb = 0.0, 0
        for i in range(0, len(order), args.batch_size):
            starts = [train_ds.valid_starts[j] for j in order[i : i + args.batch_size]]
            b = train_ds.collate(starts)
            if args.regime_aug > 0.0:
                b = apply_regime_aug(b, args.regime_aug)
            mu, alpha = model(b["station_feats"], b["pair_hist"], b["tf_hist"], b["tf_tgt"], b["hm_tgt"],
                          b.get("dev_out"), b.get("dev_in"), b.get("recent_pair"), b.get("rate_drop"))
            if args.loss_mode == "censored":
                pm = build_pair_mask(b["m_obs"], b["m_cens"], args.p_cens, args.p_rand)
                mm_obs = b["m_obs"] & pm.unsqueeze(1)
                mm_cens = b["m_cens"] & pm.unsqueeze(1)
                y = b["y"]
            else:
                y = b["y"].clone()
                mm_obs, mm_cens = b["m_obs"], b["m_cens"]
                if args.loss_mode == "drop":
                    mm_cens = torch.zeros_like(mm_cens)
                else:
                    y = torch.where(mm_cens, surrogate_value(args.loss_mode, threshold), y)
                    mm_obs = mm_obs | mm_cens
                    mm_cens = torch.zeros_like(mm_cens)
            loss = censored_nb_nll(mu, alpha, y, mm_obs, mm_cens, cmax)
            if not torch.isfinite(loss):
                print(f"warning: non-finite loss at step {i}, skipping batch")
                opt.zero_grad()
                continue
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            tot += loss.item()
            nb += 1
        sched.step()

        raw, trunc, auc_val, _ = evaluate(model, val_ds, compute_auc=False, cmax=cmax)
        val_rmse = float(np.mean([r for r, _ in trunc])) if all(
            np.isfinite(r) for r, _ in trunc
        ) else math.inf
        if val_rmse < best_val - 1e-4:
            best_val = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"epoch {epoch+1:3d} | nll {tot/nb:.3f} | val RMSE {val_rmse:.2f} (best {best_val:.2f}) | es {bad}/{args.patience}"
            )
        if bad >= args.patience:
            print(f"early stop at {epoch+1}")
            break

    model.load_state_dict(best_state)

    # Fit the dispersion multiplier on validation windows only.
    alpha_scale = 1.0
    if not args.no_alpha_calib:
        best_s, best_r = 1.0, math.inf
        for cand in (0.25, 0.4, 0.6, 0.8, 1.0, 1.25, 1.6, 2.5, 4.0):
            _, tr_v, _, _ = evaluate(model, val_ds, compute_auc=False, cmax=cmax,
                                     alpha_scale=cand)
            r = float(np.mean([x for x, _ in tr_v]))
            if np.isfinite(r) and r < best_r:
                best_s, best_r = cand, r
        alpha_scale = best_s
        print(f"dispersion calibration: alpha x {alpha_scale:g} (val trunc RMSE {best_r:.2f})")

    if args.head_mode == "residual":
        if float(model.dev_ref_seen) == 0.0:
            raise SystemExit("residual head finished with dev_ref unset: the level "
                             "correction never calibrated against the training regime")
        print(f"level reference: dev_out {float(model.dev_ref_out):+.4f} "
              f"dev_in {float(model.dev_ref_in):+.4f}")
    if args.head_mode == "adaptive":
        ref = float(model.stale_ref)
        if abs(ref) < 1e-6:
            raise SystemExit(
                "adaptive head finished with stale_ref == 0: the drift calibration "
                "never engaged, so this checkpoint is not the configuration it claims. "
                "Check that the reference averages over memory-bearing cells only."
            )
        print(f"drift reference (stale_ref) = {ref:+.4f}")
    raw, trunc, auc, sub = evaluate(model, test_ds, cmax=cmax, alpha_scale=alpha_scale)
    hm = hm_rmse_mae(hm_table.cpu() if hm_table is not None else torch.zeros(168, test_ds.N, test_ds.N), test_ds, args.K)

    print("\n=== E1 test (July 29-31), observed cells ===")
    print(f"{'Horizon':>8} | {'raw RMSE':>9} {'MAE':>7} | {'trunc RMSE':>9} {'MAE':>7} | {'HM RMSE':>8} {'MAE':>7}")
    for h, (rr, rm) in enumerate(raw):
        tr, tm = trunc[h]
        hr, hmn = hm[h]
        print(f"{h+1:>4}h     | {rr:9.2f} {rm:7.2f} | {tr:9.2f} {tm:7.2f} | {hr:8.2f} {hmn:7.2f}")
    print(f"censoring AUC (all horizons): {auc:.3f}")
    if sub:
        print(f"\n=== E2b sub-threshold recovery on {sub['n_cells']:,} hidden cells "
              f"(true mean {sub['true_mean']:.1f}) ===")
        print(f"{'predictor':>26} | {'RMSE':>7} {'MAE':>7}")
        for name in ("model", "midpoint", "ones", "zeros"):
            label = {"model": "censored NB E[Y|Y<c]", "midpoint": "interval midpoint",
                     "ones": "naive -1 -> 1", "zeros": "zero"}[name]
            print(f"{label:>26} | {sub[name]['rmse']:7.2f} {sub[name]['mae']:7.2f}")

    out = {
        "config": vars(args) | {"n_params": n_params},
        "test_raw": [{"rmse": r, "mae": m} for r, m in raw],
        "test_truncated": [{"rmse": r, "mae": m} for r, m in trunc],
        "hm_rmse_mae": [{"rmse": r, "mae": m} for r, m in hm],
        "censoring_auc": auc,
        "alpha_scale": alpha_scale,
        "best_val_rmse": best_val,
        "subthreshold": sub,
    }
    tag = f"e1_{args.key}_H{args.H}_K{args.K}_d{args.d_model}_seed{args.seed}"
    if args.loss_mode != "censored":
        tag += f"_{args.loss_mode}"
    if args.head_mode != "softplus":
        tag += f"_{args.head_mode}"
    if args.synth_threshold:
        tag += f"_synth{args.synth_threshold}"
    if args.absent_as_censored:
        tag += "_absentcens"
    (args.out / f"{tag}.json").write_text(json.dumps(out, indent=2, default=str))
    if args.save:
        torch.save(best_state, args.out / f"{tag}.pt")
    print(f"saved {args.out}/{tag}.json")


if __name__ == "__main__":
    main()
