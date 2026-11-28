import torch

from twigs.constants import FLOW_SHIFT


def shift_t(u, shift=FLOW_SHIFT):
    return shift * u / (1 + (shift - 1) * u)


def sample_t(B, gen, scheme="shifted_logit_normal", shift=FLOW_SHIFT):
    if scheme == "uniform_shift1":
        return torch.rand(B, generator=gen)
    u = torch.sigmoid(torch.randn(B, generator=gen))
    return shift_t(u, shift)


def corrupt(x0, t, eps):
    tt = t.view(-1, *([1] * (x0.ndim - 1))).to(x0.dtype)
    return (1 - tt) * x0 + tt * eps, eps - x0


def masked_mse(pred, target, weight=None):
    se = (pred.float() - target.float()).pow(2).mean(dim=1, keepdim=True)
    if weight is None:
        return se.mean()
    w = weight.float()
    return (se * w).sum() / w.sum().clamp_min(1.0)


def clean_states(batch):
    """Clean states in the centred range: rgb latent, twig 2p-1."""
    return {
        "rgb": batch["latent"].float(),
        "seg": 2 * batch["seg_frac"].float() - 1,
        "depth": 2 * batch["depth"].float() - 1,
        "box": 2 * batch["box_occ"].float() - 1,
    }


def twig_weights(batch):
    return {"seg": batch["seg_valid"].float(), "depth": None, "box": None}
