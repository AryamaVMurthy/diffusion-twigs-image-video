"""VP forward marginals and the exact Gaussian ancestral posterior."""
import torch


def expand(value, tensor):
    value = torch.as_tensor(value, device=tensor.device, dtype=tensor.dtype)
    return value.reshape(value.shape + (1,) * (tensor.ndim - value.ndim))


def perturb(clean, alpha, sigma, noise=None):
    if noise is None:
        noise = torch.randn_like(clean)
    return expand(alpha, clean) * clean + expand(sigma, clean) * noise


def posterior(noisy, clean_pred, alpha_t, sigma_t, alpha_s, sigma_s):
    """q(z_s | z_t, predicted z_0), with 0 <= s < t <= T.

    Noise is supplied by the caller so positions, symmetric edges, and scalar
    properties can use their correct constrained Gaussian distributions.
    """
    ratio = alpha_t / alpha_s
    conditional_variance = (sigma_t.square() - ratio.square() * sigma_s.square()).clamp_min(0)
    variance_t = sigma_t.square().clamp_min(torch.finfo(noisy.dtype).tiny)
    mean = expand(ratio * sigma_s.square() / variance_t, noisy) * noisy
    mean = mean + expand(alpha_s * conditional_variance / variance_t, noisy) * clean_pred
    std = torch.sqrt(conditional_variance * sigma_s.square() / variance_t)
    return mean, std
