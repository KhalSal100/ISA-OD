"""Likelihoods for published and left-censored counts.

The publication threshold is cmax + 1. Cells outside both masks are
excluded from the loss.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CENSOR_THRESHOLD = 40
CENSOR_MAX = CENSOR_THRESHOLD - 1  # largest suppressed true value


def nb_log_pmf(k: torch.Tensor, mu: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """Negative-binomial log PMF with variance mu + alpha * mu**2.

    The size is 1 / alpha and the success probability is size / (size + mu).
    """
    mu = mu.clamp(1e-6, 1e6).to(torch.float64)
    alpha = alpha.clamp(1e-6, 1e4).to(torch.float64)
    r = 1.0 / alpha
    k = k.to(torch.float64)
    return (
        torch.lgamma(k + r)
        - torch.lgamma(r)
        - torch.lgamma(k + 1)
        + torch.xlogy(r, r)
        + torch.xlogy(k, mu)
        - torch.xlogy(k + r, r + mu)
    )


def nb_censored_log_cdf(mu: torch.Tensor, alpha: torch.Tensor, cmax: int = CENSOR_MAX) -> torch.Tensor:
    """log P(Y <= cmax) for NB(mu, alpha), via logsumexp over the exact pmf sum."""
    ks = torch.arange(cmax + 1, device=mu.device, dtype=torch.float64)
    pmf = nb_log_pmf(ks.view(-1, *([1] * (mu.dim()))), mu.unsqueeze(0), alpha.unsqueeze(0))
    return torch.logsumexp(pmf, dim=0)


def nb_truncated_mean(mu: torch.Tensor, alpha: torch.Tensor, cmax: int = CENSOR_MAX) -> torch.Tensor:
    """Return E[Y | Y > cmax], clipped to the interval [cmax + 1, 3000]."""
    ks = torch.arange(cmax + 1, device=mu.device, dtype=torch.float64)
    pmf = nb_log_pmf(ks.view(-1, *([1] * (mu.dim()))), mu.unsqueeze(0), alpha.unsqueeze(0)).exp()
    cdf = pmf.sum(dim=0)
    e_lt = (ks.view(-1, *([1] * (mu.dim()))) * pmf).sum(dim=0)
    p_gt = (1.0 - cdf).clamp_min(1e-9)
    out = (mu.to(torch.float64) - e_lt) / p_gt
    return out.clamp(cmax + 1, 3000.0).to(mu.dtype)


def nb_lower_truncated_mean(mu: torch.Tensor, alpha: torch.Tensor, cmax: int = CENSOR_MAX) -> torch.Tensor:
    """Return E[Y | Y <= cmax] for suppressed cells."""
    ks = torch.arange(cmax + 1, device=mu.device, dtype=torch.float64)
    kv = ks.view(-1, *([1] * (mu.dim())))
    log_p = nb_log_pmf(kv, mu.unsqueeze(0), alpha.unsqueeze(0))
    # Use log space because both sums can underflow when mu is large.
    log_num = torch.logsumexp(torch.log(kv) + log_p, dim=0)  # k=0 contributes -inf
    log_den = torch.logsumexp(log_p, dim=0)
    return (log_num - log_den).exp().clamp(0.0, float(cmax)).to(mu.dtype)


def censored_nb_nll(
    mu: torch.Tensor,
    alpha: torch.Tensor,
    y_obs: torch.Tensor,
    m_obs: torch.Tensor,
    m_cens: torch.Tensor,
    cmax: int = CENSOR_MAX,
) -> torch.Tensor:
    """Mean negative log-likelihood over published and suppressed targets.

    All tensors share the same shape. Only published targets use y_obs.
    Suppressed targets contribute the log probability of Y <= cmax.
    """
    mu = mu.clamp(1e-6, 1e6)
    alpha = alpha.clamp(1e-6, 1e4)
    obs = m_obs.to(torch.bool)
    cens = m_cens.to(torch.bool)

    nll = torch.zeros_like(mu)
    if obs.any():
        ll_obs = nb_log_pmf(y_obs[obs], mu[obs], alpha[obs])
        nll_obs = -ll_obs
        nll = nll.masked_scatter(obs, nll_obs.float() if nll_obs.dtype != nll.dtype else nll_obs)
    if cens.any():
        nll_cens = -nb_censored_log_cdf(mu[cens], alpha[cens], cmax)
        nll = nll.masked_scatter(cens, nll_cens.float() if nll_cens.dtype != nll.dtype else nll_cens)

    n_cells = (obs | cens).sum()
    return nll.sum() / n_cells.clamp_min(1)


def tobit_gaussian_nll(
    mu: torch.Tensor,
    sigma: torch.Tensor,
    y_obs: torch.Tensor,
    m_obs: torch.Tensor,
    m_cens: torch.Tensor,
    cmax: int = CENSOR_MAX,
) -> torch.Tensor:
    """Gaussian censored loss with a half-count continuity correction."""
    sigma = sigma.clamp_min(1e-6)
    obs = m_obs.to(torch.bool)
    cens = m_cens.to(torch.bool)

    nll = torch.zeros_like(mu)
    if obs.any():
        z = (y_obs[obs] - mu[obs]) / sigma[obs]
        nll_obs = 0.5 * z**2 + torch.log(sigma[obs]) + 0.5 * math.log(2 * math.pi)
        nll = nll.masked_scatter(obs, nll_obs)
    if cens.any():
        zc = (cmax + 0.5 - mu[cens]) / sigma[cens]
        nll_cens = -torch.log(0.5 * (1.0 + torch.erf(zc / math.sqrt(2.0))))
        nll = nll.masked_scatter(cens, nll_cens)

    n_cells = (obs | cens).sum()
    return nll.sum() / n_cells.clamp_min(1)
