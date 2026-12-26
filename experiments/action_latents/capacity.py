"""Encoder diagnostics and regularizers, implemented here from their equations.

The supply correction follows the reference-excitation free-energy form in
Sun et al., https://arxiv.org/abs/2611.21596. A sketch of the normal
characteristic function gives a demand D and a closed-form D(0). We use a
single population of independent starts. Each contributes one embedding in
a given optimizer step. No train/validation or cross-time BatchNorm is used.
"""

from __future__ import annotations

import math
import torch
from torch.nn import functional as F

EPS = 1.0e-6
SNR = 9.0
RIDGE = 1.0e-3


def gram(x):
    centered = x - x.mean(0)
    return centered.T @ centered / len(x)


def variance_covariance(z):
    cov = gram(z)
    var = F.relu(1.0 - torch.sqrt(cov.diag() + 1.0e-4)).mean()
    off = cov - torch.diag_embed(cov.diag())
    return var + 0.04 * off.square().sum() / z.size(1)


def normal_sketch(z, directions):
    """Integrated squared empirical characteristic-function error."""
    freq = torch.linspace(0.0, 3.0, 17, device=z.device, dtype=z.dtype)
    target = (-0.5 * freq.square()).exp()
    angle = (z @ F.normalize(directions, dim=0)).unsqueeze(-1) * freq
    real = angle.cos().mean(0) - target
    imag = angle.sin().mean(0)
    err = real.square() + imag.square()

    # Both halves of the frequency axis, one trapezoid sum per direction.
    def statistic(v):
        return 2 * len(z) * torch.trapezoid(v * target, freq, dim=-1).mean()

    return statistic(err), statistic((1.0 - target).square())


def volume(cov):
    # Log product of 1 + SNR times each variance, per dimension in units
    # of the isotropic reference. The ridge never lifts a zero covariance.
    n = len(cov)
    eye = torch.eye(n, device=cov.device, dtype=cov.dtype)
    factor = torch.linalg.cholesky_ex(eye + SNR * cov)[0]
    return (2 * factor.diag().log().sum() / (n * math.log1p(SNR))).clamp(0.0, 1.0)


def excitation(x):
    return volume(gram(x) / x.square().mean().clamp_min(EPS))


def transmission(h, z):
    """Regularized canonical correlations via two whitened sample matrices."""

    def whiten(v):
        delta = (v - v.mean(0)) / math.sqrt(len(v))
        n = delta.size(-1)
        eye = torch.eye(n, device=v.device, dtype=v.dtype)
        ridge = RIDGE * delta.square().sum(0).mean().clamp_min(EPS)
        factor = torch.linalg.cholesky_ex(delta.T @ delta + eye * ridge)[0]
        return torch.linalg.solve_triangular(factor, delta.T, upper=False)

    a, b = whiten(h), whiten(z)
    if a.size(0) > b.size(0):
        a, b = b, a
    c = a @ b.T
    return volume(c @ c.T)


def shortage(h, z, demand, collapsed):
    """The requested capacity and both paths through Z are detached."""
    with torch.no_grad():
        target = z.detach()
        adequacy = (1.0 - demand / collapsed.clamp_min(EPS)).clamp(0.0, 1.0)
        request = (adequacy * excitation(target)).sqrt()
    available = torch.minimum(excitation(h), transmission(h, target))
    penalty = F.relu((request + EPS).log() - (available + EPS).log()).square()
    return penalty, request, available.detach()


def regularize(h, z, kind, *, directions=None):
    if h.ndim != 2 or z.ndim != 2 or len(h) != len(z) or len(h) < 2:
        raise ValueError("one representation pair per independent start")
    if kind == "none":
        return h.new_zeros(())
    if kind == "variance":
        return 0.25 * variance_covariance(z)
    if kind not in ("sig", "sadl"):
        raise ValueError("unknown regularizer")
    if directions is None:
        directions = torch.randn((z.size(1), 64), device=z.device, dtype=z.dtype)
    demand, zero = normal_sketch(z, directions)
    if kind == "sig":
        return 0.015 * demand
    supply, _, _ = shortage(h, z, demand, zero)
    return 0.015 * demand + 0.01 * supply


@torch.no_grad()
def description(x):
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("sample matrix")
    x = x.detach().cpu().double()
    v = x - x.mean(0)
    spectrum = torch.linalg.svdvals(v)
    p = spectrum / spectrum.sum().clamp_min(1e-15)
    rank = (-(p * p.clamp_min(1.0e-15).log()).sum()).exp()
    return dict(
        width=x.size(1),
        n=len(x),
        energy=float(x.square().mean()),
        centered_fraction=float(v.square().mean() / x.square().mean().clamp_min(1e-15)),
        rank=float(rank) if spectrum.sum() > 1e-12 else 0.0,
        mean_std=float(v.std(dim=0, unbiased=False).mean()),
        relative_capacity=float(excitation(x)),
    )
