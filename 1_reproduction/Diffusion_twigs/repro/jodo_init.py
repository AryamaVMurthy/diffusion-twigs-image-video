"""Warm-start QM9 alpha/mu Twigs from the published JODO checkpoint."""

import torch

from .qm9 import build_config, synthetic_batch


@torch.no_grad()
def initialize_from_jodo(model, checkpoint_path):
    from models.utils import _MODELS

    config = build_config(['alpha', 'mu'], 'paper', 'jodo', 'cpu')
    source = _MODELS[config.model.name](config).eval()
    # The published JODO checkpoint pickles its step counter as a NumPy scalar. Keep the safe loader and
    # allowlist only the types it actually references (numpy scalar/dtype, codecs.encode for the scalar bytes).
    import codecs
    import numpy as np
    allowed = [np.core.multiarray.scalar, np.dtype, codecs.encode]
    allowed += [getattr(np.dtypes, name) for name in dir(np.dtypes) if name.endswith('DType')]
    with torch.serialization.safe_globals(allowed):
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    weights = {key.removeprefix('module.'): value for key, value in checkpoint['model'].items()}
    source.load_state_dict(weights, strict=True)
    shadow = checkpoint['ema']['shadow_params']
    parameters = list(source.parameters())
    if len(parameters) != len(shadow):
        raise ValueError('JODO EMA parameter count does not match the source architecture')
    for parameter, value in zip(parameters, shadow, strict=True):
        if parameter.shape != value.shape or not value.isfinite().all():
            raise ValueError('JODO EMA shape or value mismatch')
        parameter.copy_(value)

    missing, unexpected = model.load_state_dict(source.state_dict(), strict=False)
    new_prefixes = ('cls.', 'cls2.', 'cond_mlp2.', 'cond_lin2.')
    expected_new = {name for name in model.state_dict() if name.startswith(new_prefixes)}
    if unexpected or set(missing) != expected_new or not expected_new:
        raise ValueError(f'Unexpected transfer keys. Missing: {missing}. Unexpected: {unexpected}')
    model.cond_lin2.weight.zero_()
    model.cond_lin2.bias.zero_()

    model.eval()
    batch = synthetic_batch(config)['batch']
    mask = batch['atom_mask'].unsqueeze(-1)
    edge_mask = batch['edge_mask']
    x = torch.cat([batch['positions'], batch['atom_one_hot'], batch['formal_charges']], dim=-1)
    t = torch.full((x.shape[0],), 0.5)
    kwargs = dict(edge_x=batch['edge_one_hot'], noise_level=torch.zeros_like(t),
                  context=batch['context'], cond_x=None, cond_edge_x=None)
    reference = source(t, x, mask, edge_mask, **kwargs)
    candidate = model(t, x, mask, edge_mask, context_noise=torch.randn_like(batch['context']), **kwargs)
    for actual, expected in zip(candidate[:2], reference, strict=True):
        torch.testing.assert_close(actual, expected)
    print(f'JODO EMA transfer passed trunk parity at source step {checkpoint["step"]}; '
          f'{len(expected_new)} new tensors', flush=True)
