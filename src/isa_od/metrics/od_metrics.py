"""Evaluation metrics for censored OD forecasting."""
from __future__ import annotations

import numpy as np
import torch


def observed_rmse_mae_per_h(
    mu: torch.Tensor, y: torch.Tensor, m_obs: torch.Tensor
) -> list[tuple[float, float]]:
    """mu, y, m_obs: [B, K, N, N]. Observed cells only."""
    out = []
    for h in range(mu.shape[1]):
        sel = m_obs[:, h]
        if sel.any():
            e = (mu[:, h] - y[:, h])[sel]
            out.append((float(torch.sqrt((e**2).mean())), float(e.abs().mean())))
        else:
            out.append((float("nan"), float("nan")))
    return out


def censoring_auc(p_lt: torch.Tensor, m_obs: torch.Tensor, m_cens: torch.Tensor) -> float:
    """AUC of classifying censored vs observed cells from P(Y < 40)."""
    from sklearn.metrics import roc_auc_score

    sel = (m_obs | m_cens).flatten()
    labels = m_cens.flatten()[sel].cpu().numpy().astype(int)
    scores = p_lt.flatten()[sel].cpu().numpy()
    if labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def expected_counts_log_prob(
    mu: torch.Tensor, alpha: torch.Tensor, y: torch.Tensor, m_cens: torch.Tensor
) -> float:
    """Return the mean log probability of suppression over censored cells."""
    from isa_od.losses.censored import nb_censored_log_cdf, nb_log_pmf

    mu_c, al_c = mu[m_cens], alpha[m_cens]
    if mu_c.numel() == 0:
        return float("nan")
    log_cdf = nb_censored_log_cdf(mu_c, al_c)
    return float((log_cdf).mean())
