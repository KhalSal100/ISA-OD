"""Score conditional, unconditional and floored forecasts on matched published cells."""
import argparse
import csv
from io import StringIO
from pathlib import Path

import torch

from isa_od.data.splits import IN_REGIME
from isa_od.data.sydney import SydneyWindows
from isa_od.baselines.harness import KeyPairWindows, select_key_pairs
from isa_od.baselines.agcrn import AGCRN
from isa_od.baselines.dcrnn import DCRNN
from isa_od.models.isa_od import ISAOD
from isa_od.losses.censored import nb_truncated_mean
from train_baseline_dcrnn import _adj_from_pairs
from train_isa_od import compute_hm_table

MONTHS = {
    "201907": IN_REGIME["test"],
    "202005": ["2020-05-29", "2020-05-30", "2020-05-31"],
    "202006": ["2020-06-28", "2020-06-29", "2020-06-30"],
}


def weights(path):
    return torch.load(Path("outputs") / path, map_location="cpu", weights_only=True)


@torch.no_grad()
def compare(work, stream):
    torch.set_num_threads(4)
    train = SydneyWindows(work, "201907", IN_REGIME["train"], 24, 6)
    hm, rate = compute_hm_table(train, return_rate=True)
    train.set_hm(hm, hm_rate=rate)
    stats = train.stats()
    pairs = select_key_pairs(work, "201907", IN_REGIME["train"], k=1000)
    assert len(pairs) == 1000
    state = weights("final/e1_201907_H24_K6_d64_seed2_residual.pt")
    isa = ISAOD(train.N, state["graphs"], d_model=64, H=24, K_max=32, head_mode="residual")
    isa.load_state_dict(state, strict=True)
    isa.eval()
    del train
    graph = {"DCRNN": DCRNN(1000, adj_mx=_adj_from_pairs(pairs)), "AGCRN": AGCRN(1000)}
    for name, model in graph.items():
        model.load_state_dict(weights(f"baselines/{name.lower()}_k1000_H24_K6_seed1.pt"), strict=True)
        model.eval()

    writer = csv.writer(stream)
    writer.writerow(["period", "model", "rule", "published_cells_h1", "RMSE", "MAE"])
    for month, dates in MONTHS.items():
        ds = SydneyWindows(work, month, dates, 24, 6, norm_stats=stats, hm_table=hm, hm_rate=rate)
        kp = KeyPairWindows(ds, pairs)
        errors = {}
        for start in range(0, len(ds.valid_starts), 4):
            starts = ds.valid_starts[start:start+4]
            b, g = ds.collate(starts), kp.collate(starts)
            mu, alpha = isa(b["station_feats"], b["pair_hist"], b["tf_hist"], b["tf_tgt"],
                            b["hm_tgt"], b["dev_out"], b["dev_in"], b["recent_pair"], b.get("rate_drop"))
            def subset(t):
                return t[:, 0, kp.oi, kp.di]
            mask = subset(b["m_obs"]).bool()
            target = subset(b["y"])[mask].double()
            assert torch.equal(mask, g["m_obs"][:, 0].bool())
            assert torch.equal(target, g["y"][:, 0][mask].double())
            assert (target >= 40).all()
            if not mask.any():
                continue
            u = subset(mu)[mask]
            a = subset(alpha)[mask] * (1.25 if month == "201907" else 1.)
            scores = {("ISA-OD", "unconditional"): u,
                      ("ISA-OD", "conditional"): nb_truncated_mean(u, a)}
            raw = {"Historical mean": torch.expm1(subset(b["hm_tgt"])[mask].clamp_min(0))}
            for name, model in graph.items():
                raw[name] = model(g["x_hist"].unsqueeze(-1).float()).reshape(len(starts), 6, 1000)[:, 0][mask]
            for name, value in raw.items():
                scores[name, "original"] = value
                scores[name, "floor 40"] = value.clamp_min(40)
            for spec, value in scores.items():
                assert value.shape == target.shape and torch.isfinite(value).all()
                errors.setdefault(spec, []).append(value.double() - target)
        for (name, rule), parts in errors.items():
            e = torch.cat(parts)
            writer.writerow([month, name, rule, e.numel(), f"{e.square().mean().sqrt():.6f}", f"{e.abs().mean():.6f}"])
        del ds, kp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("outputs/point_rules.csv"))
    args = parser.parse_args()

    data = StringIO()
    compare(args.processed, data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(data.getvalue(), encoding="utf-8")
