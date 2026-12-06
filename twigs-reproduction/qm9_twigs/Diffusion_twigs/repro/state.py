"""Exact update budgets, atomic checkpoints, and stochastic-state restoration."""
import os
from pathlib import Path
import random
import time
from contextlib import nullcontext

import numpy as np
import torch

from models.ema import ExponentialMovingAverage


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def make_state(model, lr=2e-4, weight_decay=0., ema_decay=.999):
    return {'model': model, 'optimizer': torch.optim.AdamW(model.parameters(), lr=lr,
            weight_decay=weight_decay, amsgrad=True), 'step': 0,
            'ema': ExponentialMovingAverage(model.parameters(), ema_decay)}


def capture_rng_state(current_cuda_only=False):
    result = {'python': random.getstate(), 'numpy': np.random.get_state(),
              'torch': torch.get_rng_state()}
    if current_cuda_only:
        result['cuda_current'] = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
    else:
        result['cuda'] = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
    return result


def save_state(path, state, metadata, extra=None, rank_rng=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = {name: state[name].state_dict() for name in ['model', 'optimizer', 'ema']}
    value.update(step=state['step'], metadata=metadata, extra=extra or {},
                 grad_norm_history=state.get('grad_norm_history', [3000.]),
                 rng=capture_rng_state(current_cuda_only=rank_rng is not None))
    if rank_rng is not None:
        value['rank_rng'] = rank_rng
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def load_state(path, state, expected_metadata=None, restore_rng=True, rank=None):
    device = next(state['model'].parameters()).device
    # Dataset tensors in `extra` stay on the CPU. Only model/optimizer/EMA
    # tensors belong on the selected compute device.
    value = torch.load(path, map_location='cpu', weights_only=False)
    if expected_metadata is not None and value['metadata'] != expected_metadata:
        raise ValueError('checkpoint metadata does not match requested experiment')
    for name in ['model', 'optimizer']:
        state[name].load_state_dict(value[name])
    ema = dict(value['ema'])
    ema['shadow_params'] = [p.to(device) for p in ema['shadow_params']]
    state['ema'].load_state_dict(ema)
    state['step'] = value['step']
    state['grad_norm_history'] = value.get('grad_norm_history', [3000.])
    if restore_rng:
        rng = value['rank_rng'][rank] if rank is not None else value['rng']
        random.setstate(rng['python'])
        np.random.set_state(rng['numpy'])
        torch.set_rng_state(rng['torch'].cpu())
        if rng.get('cuda_current') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(rng['cuda_current'])
        elif rng.get('cuda') and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([x.cpu() for x in rng['cuda']])
    return value


def train_updates(state, objective, target_step, warmup=0, grad_clip=10., on_step=None,
                  accumulation_steps=1, adaptive_clip=False, should_stop=None, forward_model=None):
    if target_step < state['step']:
        raise ValueError('requested target step precedes checkpoint')
    optimizer = state['optimizer']
    model = forward_model if forward_model is not None else state['model']
    distributed = isinstance(model, torch.nn.parallel.DistributedDataParallel)
    device = next(model.parameters()).device
    for group in optimizer.param_groups:
        group.setdefault('base_lr', group['lr'])
    model.train()
    while state['step'] < target_step:
        stop = bool(should_stop is not None and should_stop())
        if distributed:
            flag = torch.tensor(int(stop), device=device)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
            stop = bool(flag.item())
        if stop:
            break
        start = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.
        for micro in range(accumulation_steps):
            context = model.no_sync() if distributed and micro < accumulation_steps-1 else nullcontext()
            with context:
                loss = objective(model)
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise FloatingPointError(f'non-finite or nonscalar loss at update {state["step"]}: {loss}')
                (loss / accumulation_steps).backward()
            total_loss += float(loss.detach()) / accumulation_steps
        if distributed:
            value = torch.tensor(total_loss, device=device, dtype=torch.float64)
            torch.distributed.all_reduce(value)
            total_loss = float(value / torch.distributed.get_world_size())
        clip_limit = grad_clip
        if adaptive_clip:
            history = state.setdefault('grad_norm_history', [3000.])
            clip_limit = min(grad_clip, 1.5 * np.mean(history) + 2 * np.std(history))
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip_limit, error_if_nonfinite=True))
        if adaptive_clip:
            history.insert(0, min(norm, clip_limit))
            del history[50:]
        state['last_gradient'] = {'grad_norm': norm, 'clip_limit': float(clip_limit)}
        for group in optimizer.param_groups:
            group['lr'] = group['base_lr'] * (min((state['step'] + 1) / warmup, 1.) if warmup else 1.)
        optimizer.step()
        state['step'] += 1
        state['ema'].update(model.parameters())
        if on_step:
            on_step(state, total_loss, time.monotonic() - start)


def use_ema(state):
    """Copy EMA weights for a sampling-only state."""
    state['ema'].copy_to(state['model'].parameters())
    state['model'].eval()
