"""Explicit 2D Twigs interpretation: GCN stems and higher-order edge attention.

Heads predict clean data, using VP perturbations and an ancestral reverse kernel.
Stem node contributions have the SAME shape as the trunk feature prediction;
scalar property heads are never implicitly broadcast into graph-valued scores.
This is a documented implementation choice for Appendix B.2's ambiguous sum.
"""
import math

import torch
from torch import nn

from diffusion import NoiseScheduleVP
from .diffusion import perturb, posterior, expand


def edge_mask(mask):
    return mask[..., None] * mask[:, None, :] * (1 - torch.eye(mask.shape[1], device=mask.device))


def symmetric_noise(adj, mask):
    noise = torch.randn_like(adj).triu(1)
    return (noise + noise.transpose(1, 2)) * edge_mask(mask)


class GCN(nn.Module):
    def __init__(self, input_dim, hidden, layers):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim if i == 0 else hidden, hidden) for i in range(layers)])

    def forward(self, features, adjacency, mask):
        # Signed noisy edges remain signed; absolute degree keeps normalization finite.
        adj = adjacency * edge_mask(mask) + torch.diag_embed(mask)
        degree = adj.abs().sum(-1).clamp_min(1).rsqrt()
        norm = adj * degree[..., None] * degree[:, None, :]
        h = features
        for layer in self.layers:
            h = torch.nn.functional.silu(layer(torch.bmm(norm, h))) * mask[..., None]
        return h


class GraphTwigs(nn.Module):
    def __init__(self, feature_dim, nprops, hidden=64, layers=3, powers=3, baseline=False):
        super().__init__()
        self.feature_dim, self.nprops, self.baseline = feature_dim, nprops, baseline
        self.powers = powers
        self.trunk = GCN(feature_dim + nprops + 3, hidden, layers)
        self.node_head = nn.Linear(hidden, feature_dim)
        self.stems = nn.ModuleList([GCN(feature_dim + nprops + 4, hidden, layers) for _ in range(nprops)])
        self.stem_props = nn.ModuleList([nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1)) for _ in range(nprops)])
        self.stem_nodes = nn.ModuleList([nn.Linear(hidden, feature_dim) for _ in range(nprops)])
        self.edge_query = nn.ModuleList([nn.Linear(hidden, hidden, bias=False) for _ in range(powers)])
        self.edge_head = nn.Sequential(nn.Linear(2 * powers, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, x, adj, noisy_properties, context, t, mask):
        n = x.shape[1]
        time = torch.stack([t, torch.sin(t * math.pi), torch.cos(t * math.pi)], -1)
        common = torch.cat([context, time], -1)[:, None].expand(-1, n, -1)
        h = self.trunk(torch.cat([x, common], -1), adj, mask)
        x_pred = self.node_head(h)
        prop_predictions = []
        if not self.baseline:
            for i, stem in enumerate(self.stems):
                p = noisy_properties[:, i:i + 1, None].transpose(1, 2).expand(-1, n, -1)
                stem_h = stem(torch.cat([x, common, p], -1), adj, mask)
                pooled = stem_h.sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
                prop_predictions.append(self.stem_props[i](pooled))
                x_pred = x_pred + self.stem_nodes[i](stem_h) / self.nprops
                h = h + stem_h / self.nprops
        x_pred = x_pred * mask[..., None]
        emask = edge_mask(mask)
        # Higher powers capture long-range structure as in the GMH construction.
        normalized_adj = adj * emask / mask.sum(1)[:, None, None].clamp_min(1)
        power = normalized_adj
        maps = []
        for query in self.edge_query:
            q = query(h)
            attention = torch.bmm(q, q.transpose(1, 2)) / math.sqrt(h.shape[-1])
            maps.extend([attention, power])
            power = torch.bmm(power, normalized_adj)
        adj_pred = self.edge_head(torch.stack(maps, -1)).squeeze(-1) * emask
        adj_pred = .5 * (adj_pred + adj_pred.transpose(1, 2))
        props = torch.cat(prop_predictions, -1) if prop_predictions else torch.zeros_like(context)
        return x_pred, adj_pred, props


def graph_loss(model, x, adj, properties, mask, schedule=None):
    schedule = schedule or NoiseScheduleVP('cosine')
    t = torch.rand(x.shape[0], device=x.device) * (schedule.T - 1e-4) + 1e-4
    alpha, sigma = schedule.marginal_prob(t)
    x_t = perturb(x, alpha, sigma) * mask[..., None]
    adj_t = perturb(adj, alpha, sigma, symmetric_noise(adj, mask)) * edge_mask(mask)
    p_t = perturb(properties, alpha, sigma)
    pred_x, pred_a, pred_p = model(x_t, adj_t, p_t, properties, t, mask)
    lx = ((pred_x - x).square() * mask[..., None]).sum((1, 2)) / (mask.sum(1) * x.shape[-1]).clamp_min(1)
    la = ((pred_a - adj).square() * edge_mask(mask)).sum((1, 2)) / edge_mask(mask).sum((1, 2)).clamp_min(1)
    lp = (pred_p - properties).square().mean(-1) if not model.baseline else torch.zeros_like(lx)
    # JODO-style data-prediction weighting; recorded as an implementation choice.
    weight = (alpha / sigma).sqrt()
    return ((lx + la + .25 * lp) * weight).mean()


@torch.no_grad()
def graph_sample(model, mask, context, steps=1000, loop_guidance=True, schedule=None):
    if steps < 1:
        raise ValueError('sampling steps must be positive')
    schedule = schedule or NoiseScheduleVP('cosine')
    x = torch.randn(*mask.shape, model.feature_dim, device=mask.device) * mask[..., None]
    adj = symmetric_noise(torch.zeros(mask.shape[0], mask.shape[1], mask.shape[1], device=mask.device), mask)
    p = torch.randn_like(context)
    times = torch.linspace(schedule.T, 1e-3, steps, device=mask.device)
    model.eval()
    for i, t in enumerate(times):
        s = times[i + 1] if i + 1 < len(times) else torch.zeros_like(t)
        at, st = schedule.marginal_prob(t)
        ass, ss = schedule.marginal_prob(s)
        px, pa, pp = model(x, adj, p, context, t.expand(mask.shape[0]), mask)
        px, pa = px.clamp(0, 1), pa.clamp(-1, 1)
        xm, std = posterior(x, px, at, st, ass, ss)
        am, _ = posterior(adj, pa, at, st, ass, ss)
        x = (xm + expand(std, xm) * torch.randn_like(xm)) * mask[..., None]
        adj = (am + expand(std, am) * symmetric_noise(adj, mask)) * edge_mask(mask)
        if not model.baseline:
            pm, _ = posterior(p, pp.clamp(-10, 10), at, st, ass, ss)
            p_noise = torch.randn_like(pm)
            if loop_guidance:
                p = pm + expand(std, pm) * p_noise
    return xm * mask[..., None], am * edge_mask(mask), p
