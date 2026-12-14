#!/usr/bin/env python3
"""Evaluate ISA-OD with optional retrospective batch recalibration.

The adjustment combines recent activity relative to history with the
within-window trend. A single factor applies to all evaluation windows.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, torch
from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows
from isa_od.losses.censored import nb_truncated_mean
from isa_od.metrics.od_metrics import observed_rmse_mae_per_h
from isa_od.models.isa_od import ISAOD
from train_isa_od import compute_hm_table
from isa_od.data.tensors import load_month


def window_scale(ph: torch.Tensor) -> torch.Tensor:
    xh = torch.expm1(ph[..., 0])
    obs = ph[..., 1] > 0.5
    hmh = torch.expm1(ph[..., 3].clamp_min(0.0))
    m = obs & (hmh > 0)
    B, H = xh.shape[0], xh.shape[1]
    out = torch.ones(B, dtype=torch.double)
    for i in range(B):
        mi = m[i]
        if not mi.any():
            continue
        lvl = float(xh[i][mi].sum()) / max(float(hmh[i][mi].sum()), 1e-9)
        mr, me = mi[H - 6:], mi[:H - 6]
        trend = 1.0
        if mr.any() and me.any():
            rr = float(xh[i][H - 6:][mr].sum()) / max(float(hmh[i][H - 6:][mr].sum()), 1e-9)
            re = float(xh[i][:H - 6][me].sum()) / max(float(hmh[i][:H - 6][me].sum()), 1e-9)
            trend = rr / max(re, 1e-9)
        out[i] = lvl * trend
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--test-key", default="202006")
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--head-mode", default="residual")
    ap.add_argument("--H", type=int, default=24)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--no-recal", action="store_true")
    ap.add_argument("--clip-lo", type=float, default=0.3)
    ap.add_argument("--clip-hi", type=float, default=1.5)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    torch.set_num_threads(8)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = SydneyWindows(a.processed, "201907", IN_REGIME["train"], a.H, a.K)
    hm_july, hm_rate = compute_hm_table(tr, return_rate=True)
    tr.set_hm(hm_july, hm_rate=hm_rate)
    g = np.load(a.processed / "graphs.npz")
    G = np.stack([g["physical"], g["dtw_similarity"], g["correlation"]])
    model = ISAOD(n_stations=tr.N, graphs=G, d_model=a.d_model, H=a.H,
                  K_max=max(32, a.K), head_mode=a.head_mode).to(dev)
    sd = torch.load(a.ckpt, map_location=dev)
    keep = {n for n, _ in model.named_parameters()} | {n for n, _ in model.named_buffers()}
    model.load_state_dict({k: v for k, v in sd.items() if k in keep}, strict=False)
    model.eval()

    dates = (IN_REGIME["test"] if a.test_key == "201907"
             else list(load_month(a.processed, a.test_key).dates)[-3:])
    ds = SydneyWindows(a.processed, a.test_key, dates, a.H, a.K,
                       norm_stats=tr.stats(), hm_table=hm_july, hm_rate=hm_rate).to(dev)

    MU, Y, MO, shats = [], [], [], []
    num = den = 0.0
    with torch.no_grad():
        for i in range(0, len(ds.valid_starts), 4):
            b = ds.collate(ds.valid_starts[i:i + 4])
            mu, al = model(b["station_feats"], b["pair_hist"], b["tf_hist"], b["tf_tgt"],
                           b["hm_tgt"], b.get("dev_out"), b.get("dev_in"),
                           b.get("recent_pair"), b.get("rate_drop"))
            mo = b["m_obs"].bool()
            mut = mu.clone()
            if mo.any():
                mut[mo] = nb_truncated_mean(mu[mo], al[mo])
            hm = torch.expm1(b["hm_tgt"].clamp_min(0.0))
            shats.append(window_scale(b["pair_hist"].cpu()))
            num += float((mut * mo).sum()); den += float((hm * mo).sum())
            MU.append(mut); Y.append(b["y"]); MO.append(b["m_obs"])
    mu = torch.cat(MU); y = torch.cat(Y); mo = torch.cat(MO)

    s_hat = float(torch.cat(shats).median())
    cur = num / max(den, 1e-9)
    adj = 1.0 if a.no_recal else min(max(s_hat / max(cur, 1e-9), a.clip_lo), a.clip_hi)
    trunc = observed_rmse_mae_per_h(mu * adj, y, mo)

    out = {
        "test_key": a.test_key, "dates": dates, "ckpt": str(a.ckpt),
        "recalibrated": not a.no_recal, "s_hat": s_hat, "implied_ratio": cur, "adj": adj,
        "trunc": [{"rmse": r, "mae": m} for r, m in trunc],
        "n_windows": len(ds.valid_starts),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{a.test_key} s_hat {s_hat:.3f} implied {cur:.3f} adj x{adj:.3f} "
          f"-> h=1 RMSE {trunc[0][0]:.2f} MAE {trunc[0][1]:.2f}")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
