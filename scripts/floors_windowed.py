"""Score constant and historical predictors on the same forecast windows."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path("scripts").resolve()))
import numpy as np, torch

from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows
from train_isa_od import compute_hm_table

ap = argparse.ArgumentParser()
ap.add_argument("--test-key", default="202005")
ap.add_argument("--test-dates", nargs="*", default=None)
ap.add_argument("--H", type=int, default=24)
ap.add_argument("--K", type=int, default=6)
ap.add_argument("--processed", type=Path, default=Path("data/processed"))
ap.add_argument("--out", default=None)
ap.add_argument("--h1", action="store_true", help="score the first forecast horizon only")
a = ap.parse_args()

torch.set_num_threads(4)
train_ds = SydneyWindows(a.processed, "201907", IN_REGIME["train"], a.H, a.K)
hm_july, hm_rate = compute_hm_table(train_ds, return_rate=True)
train_ds.set_hm(hm_july, hm_rate=hm_rate)

if a.test_dates:
    dates = a.test_dates
else:
    from isa_od.data.tensors import load_month
    dates = list(load_month(a.processed, a.test_key).dates)[-3:]
print(f"test key {a.test_key}, dates {dates}")

ds = SydneyWindows(a.processed, a.test_key, dates, a.H, a.K,
                   norm_stats=train_ds.stats(), hm_table=hm_july, hm_rate=hm_rate)

ys, hms = [], []
for i in range(0, len(ds.valid_starts), 8):
    b = ds.collate(ds.valid_starts[i:i+8])
    mo = b["m_obs"].bool()
    yy, hh = b["y"], torch.expm1(b["hm_tgt"].clamp_min(0.0))
    if a.h1:
        mo, yy, hh = mo[:, :1], yy[:, :1], hh[:, :1]
    ys.append(yy[mo].double())
    hms.append(hh[mo].double())
y = torch.cat(ys).numpy(); hm = torch.cat(hms).numpy()

tr_vals = []
for i in range(0, len(train_ds.valid_starts), 8):
    b = train_ds.collate(train_ds.valid_starts[i:i+8])
    tr_vals.append(b["y"][b["m_obs"].bool()].double())
july_mean = float(torch.cat(tr_vals).mean())

def rm(p): return float(np.sqrt(((p - y)**2).mean()))
def ma(p): return float(np.abs(p - y).mean())

res = {
  "test_key": a.test_key, "dates": dates, "n_obs": int(y.size),
  "n_windows": len(ds.valid_starts),
  "zero":          {"rmse": rm(np.zeros_like(y)),        "mae": ma(np.zeros_like(y))},
  "july_mean":     {"rmse": rm(np.full_like(y, july_mean)), "mae": ma(np.full_like(y, july_mean)),
                    "value": july_mean},
  "best_const":    {"rmse": rm(np.full_like(y, y.mean())), "mae": ma(np.full_like(y, y.mean())),
                    "value": float(y.mean())},
  "hm_july":       {"rmse": rm(hm), "mae": ma(hm)},
}
# The mean minimises squared error and the median minimises absolute error.
med = float(np.median(y))
res["best_const_mae"] = {"rmse": rm(np.full_like(y, med)), "mae": ma(np.full_like(y, med)), "value": med}

print(f"scored cells {y.size:,} over {len(ds.valid_starts)} windows, mean {y.mean():.1f}\n")
for k in ("zero", "july_mean", "hm_july", "best_const", "best_const_mae"):
    v = res[k]
    extra = f"  (value {v['value']:.1f})" if "value" in v else ""
    print(f"  {k:16s} RMSE {v['rmse']:7.2f}   MAE {v['mae']:7.2f}{extra}")

out = a.out or f"outputs/baselines/floors_windowed_{a.test_key}.json"
Path(out).parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print("\nwrote", out)
