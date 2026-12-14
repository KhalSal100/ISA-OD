#!/usr/bin/env python3
"""E3a: zero-shot regime transfer — July-2019 model evaluated on May/June 2020.

Loads an E1 checkpoint (trained on 201907), rebuilds the July-2019 HM table and
normalisation stats, and evaluates on May/June 2020 test windows. Reports the
same metric suite as E1 plus the cross-regime HM baseline.

  .venv/bin/python -u scripts/eval_cross_regime.py --ckpt outputs/e1/e1_201907_H24_K6_d128_seed1.pt
  .venv/bin/python -u scripts/eval_cross_regime.py --ckpt ... --test-key 202006 --test-dates 2020-06-29 2020-06-30
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows
from isa_od.losses.censored import nb_censored_log_cdf, nb_truncated_mean
from isa_od.metrics.od_metrics import observed_rmse_mae_per_h
from isa_od.models.isa_od import ISAOD
from train_isa_od import compute_hm_table


def evaluate(ckpt: Path, train_key: str, test_key: str, test_dates: list[str], H: int, K: int, d_model: int, processed: Path, device: torch.device, head_mode: str = "softplus"):
    train_ds = SydneyWindows(processed, train_key, IN_REGIME["train"], H, K)
    hm_july = compute_hm_table(train_ds)

    graphs = np.load(processed / "graphs.npz")
    G = np.stack([graphs["physical"], graphs["dtw_similarity"], graphs["correlation"]])
    model = ISAOD(n_stations=train_ds.N, graphs=G, d_model=d_model, H=H, K_max=max(32, K), head_mode=head_mode).to(device)
    sd = torch.load(ckpt, map_location=device)
    sd = {k: v for k, v in sd.items() if k in {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}}
    model.load_state_dict(sd, strict=False)
    model.eval()

    test_ds = SydneyWindows(processed, test_key, test_dates, H, K, norm_stats=train_ds.stats(), hm_table=hm_july).to(device)

    mus, alphas, ys, mos, mcs = [], [], [], [], []
    with torch.no_grad():
        for i in range(0, len(test_ds.valid_starts), 8):
            b = test_ds.collate(test_ds.valid_starts[i : i + 8])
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
    obs = m_obs.bool()
    mu_t = mu.clone()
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

    hm_rmse = hm_evaluate(hm_july.cpu(), test_ds, K)
    return {"raw": raw, "trunc": trunc, "auc": auc, "hm_july": hm_rmse, "n_obs": int(m_obs.sum()), "n_cens": int(m_cens.sum()), "n_windows": len(test_ds.valid_starts)}


def hm_evaluate(hm_table, test_ds, K):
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
            se[h] += (e ** 2).sum()
            ae[h] += np.abs(e).sum()
            n[h] += e.size
    return [(float(np.sqrt(se[h] / max(n[h], 1))), float(ae[h] / max(n[h], 1))) for h in range(K)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--train-key", default="201907")
    ap.add_argument("--test-key", default="202005")
    ap.add_argument("--test-dates", nargs="+", default=None, help="explicit test dates YYYY-MM-DD")
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument(
        "--head-mode", choices=["softplus", "logmu", "blend", "adaptive", "residual"], default="softplus",
        help="conditional-mean head: v5 softplus (default), multiplicative logmu, or gated HM blend",
    )
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.test_dates is None:
        if args.test_key == "202005":
            args.test_dates = ["2020-05-29", "2020-05-30", "2020-05-31"]
        elif args.test_key == "202006":
            args.test_dates = ["2020-06-28", "2020-06-29", "2020-06-30"]
        else:
            args.test_dates = IN_REGIME["test"]

    res = evaluate(args.ckpt, args.train_key, args.test_key, args.test_dates, args.H, args.K, args.d_model, args.processed, device, args.head_mode)
    print(f"ckpt: {args.ckpt} | {args.train_key} -> {args.test_key} {args.test_dates} | windows {res['n_windows']} obs {res['n_obs']} cens {res['n_cens']}")
    print(f"{'h':>3} | {'raw RMSE':>8} {'MAE':>6} | {'trunc RMSE':>10} {'MAE':>6} | {'HM_July RMSE':>12} {'MAE':>6}")
    for h in range(args.K):
        rr, rm = res["raw"][h]
        tr, tm = res["trunc"][h]
        hr, hm = res["hm_july"][h]
        print(f"{h+1:>3} | {rr:8.2f} {rm:6.2f} | {tr:10.2f} {tm:6.2f} | {hr:12.2f} {hm:6.2f}")
    print(f"AUC: {res['auc']:.3f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({k: ([{"rmse": r, "mae": m} for r, m in v] if k in ("raw", "trunc", "hm_july") else v) for k, v in res.items()}, indent=2, default=str))
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
