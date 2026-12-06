"""Single-node distributed QM9 training with one checkpoint writer."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .state import capture_rng_state, load_state, make_state, save_state, seed_all, train_updates


def _sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def bounded_checkpoint(folder, state, metadata, extra, rank_rng=None, reserve_bytes=2*1024**3):
    """Keep latest and previous only; called exclusively by rank zero."""
    folder = Path(folder)
    latest, previous = folder / 'last.pt', folder / 'previous.pt'
    estimate = latest.stat().st_size if latest.exists() else sum(p.numel()*20 for p in state['model'].parameters()) + 16*1024**2
    if shutil.disk_usage(folder).free < estimate + reserve_bytes:
        raise OSError('Insufficient free space for atomic checkpoint plus 2 GiB reserve; existing checkpoints preserved')
    if latest.exists():
        link = folder / 'previous.pt.tmp'
        link.unlink(missing_ok=True)
        os.link(latest, link)
        link.replace(previous)
    save_state(latest, state, metadata, extra, rank_rng=rank_rng)


def collective_checkpoint(folder, state, metadata, extra):
    rank, world = dist.get_rank(), dist.get_world_size()
    rngs = [None] * world if rank == 0 else None
    local_rng = capture_rng_state(current_cuda_only=True)
    digest = hashlib.sha256()
    for parameter in state['model'].parameters():
        digest.update(parameter.detach().cpu().numpy().tobytes())
    local_rng['model_sha256'] = digest.hexdigest()
    dist.gather_object(local_rng, rngs, dst=0)
    error = [None]
    if rank == 0:
        try:
            if len({value['model_sha256'] for value in rngs}) != 1:
                raise RuntimeError('DDP model replicas differ; refusing to checkpoint inconsistent weights')
            bounded_checkpoint(folder, state, metadata, extra, rngs)
        except Exception as exc:
            error[0] = f'{type(exc).__name__}: {exc}'
    dist.broadcast_object_list(error, src=0)
    if error[0]:
        raise RuntimeError(error[0])
    dist.barrier()


def qm9_distributed_train(args):
    from .cli import provenance, write_json
    from .qm9 import build_config, load_reference, make_batch, reference_hashes, synthetic_batch
    from models.utils import _MODELS
    from diffusion import NoiseScheduleVP
    from utils import get_data_scaler
    import losses

    started = time.monotonic()
    torch.set_num_threads(1)
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=10))
    rank, world = dist.get_rank(), dist.get_world_size()
    device = torch.device('cuda', local_rank)
    microbatch = args.batch_size // (world * args.accumulation_steps)
    seed_all(args.seed)  # Identical initialization; independent data RNG follows DDP construction.
    config = build_config(args.properties, args.profile, args.variant, str(device), not args.no_self_cond)
    config.training.reduce_mean = args.reduce_mean
    config.training.batch_size = args.batch_size
    config.optim.warmup = args.warmup
    resolved = config.to_dict()
    resolved['device'] = 'cuda'
    metadata = {'task': 'qm9', 'properties': args.properties, 'profile': args.profile,
                'variant': args.variant, 'seed': args.seed, 'batch_size': args.batch_size,
                'lr': args.lr, 'grad_clip': args.grad_clip, 'warmup': args.warmup,
                'self_cond': not args.no_self_cond, 'synthetic': args.synthetic,
                'data_root': str(args.data_root.resolve()), 'limit': args.limit,
                'reduce_mean': args.reduce_mean, 'world_size': world,
                'accumulation_steps': args.accumulation_steps, 'microbatch_size': microbatch,
                'adaptive_clip': args.adaptive_clip, 'precision': 'float32',
                'time_interval': [1e-5, .9946], 'max_hours': args.max_hours,
                'resolved_config': resolved, 'checkpoint_policy': 'latest-and-previous-only',
                'optimizer': {'name': 'AdamW', 'amsgrad': True, 'betas': [.9, .999],
                              'eps': 1e-8, 'weight_decay': 0., 'ema_decay': .999}}
    if args.synthetic:
        norm = {p: {'mean': 0., 'mad': 1.} for p in args.properties}
        get_batch = lambda: synthetic_batch(config, microbatch)['batch']
    else:
        dataset, indices, norm = load_reference(config, args.data_root, args.properties, args.limit)
        metadata.update(train_size=len(indices), data_files_sha256=reference_hashes(args.data_root))
        get_batch = lambda: make_batch(dataset, indices, microbatch)
    folder, latest = args.workdir, args.workdir / 'last.pt'
    model = _MODELS[config.model.name](config)
    if args.jodo_checkpoint:
        if (args.properties, args.profile, args.variant, args.no_self_cond) != (
            ['alpha', 'mu'], 'paper', 'official-fixed', False
        ) or args.synthetic:
            raise ValueError('This JODO checkpoint requires paper-profile alpha/mu Twigs with self-conditioning')
        with args.jodo_checkpoint.open('rb') as stream:
            metadata['jodo_checkpoint_sha256'] = _sha256(stream)
        if rank == 0 and not latest.exists():
            from .jodo_init import initialize_from_jodo
            initialize_from_jodo(model, args.jodo_checkpoint)
    model.to(device)
    parallel = DistributedDataParallel(model, device_ids=[local_rank], broadcast_buffers=False,
                                       find_unused_parameters=True)
    state = make_state(model, args.lr)
    metadata['model_parameters'] = sum(p.numel() for p in model.parameters())
    extra = {'normalizer': norm}
    if rank == 0:
        folder.mkdir(parents=True, exist_ok=True)
    dist.barrier()
    seed_all(args.seed + rank * 100003)
    if latest.exists():
        if rank == 0:
            previous = json.loads((folder / 'provenance.json').read_text())
            if previous['source_files_sha256'] != provenance()['source_files_sha256']:
                raise ValueError('Distributed training source changed since checkpoint creation')
        load_state(latest, state, expected_metadata=metadata, rank=rank)
    elif rank == 0:
        if (folder / 'config.json').exists() and json.loads((folder / 'config.json').read_text()) != metadata:
            raise ValueError('Workdir configuration differs; select another workdir')
        write_json(folder / 'config.json', metadata)
        write_json(folder / 'provenance.json', provenance())
    dist.barrier()
    schedule = NoiseScheduleVP('cosine')
    factory = losses.get_sde_graph_loss_fn if args.variant == 'jodo' else losses.get_sde_graph_loss_fn_twigs_multi
    loss_fn = factory(schedule, True, get_data_scaler(config), config, norm)
    stopped = []
    def request_stop(signum, frame):
        stopped.append(signum)
    handlers = {sig: signal.signal(sig, request_stop) for sig in [signal.SIGTERM, signal.SIGUSR1]}
    training_started = time.monotonic()
    deadline = training_started + args.max_hours * 3600 if args.max_hours else float('inf')
    stream = (folder / 'train.jsonl').open('a') if rank == 0 else None
    if rank == 0:
        print(f'DDP ready: {world} GPUs; {metadata["model_parameters"]:,} parameters; '
              f'{microbatch} examples/GPU x {args.accumulation_steps} accumulation x {world} GPUs '
              f'= {args.batch_size}; warmup={args.warmup}; max_hours={args.max_hours}', flush=True)
    last_checkpoint = state['step'] if latest.exists() else -1
    def on_step(state, loss, elapsed):
        nonlocal last_checkpoint
        if rank == 0 and (state['step'] == 1 or state['step'] % args.log_every == 0 or state['step'] == args.steps):
            row = {'step': state['step'], 'loss': loss, 'seconds': elapsed,
                   'elapsed_seconds': time.monotonic()-started,
                   'lr': state['optimizer'].param_groups[0]['lr'],
                   'world_size': world, 'peak_vram_bytes_rank0': torch.cuda.max_memory_allocated(),
                   **state['last_gradient']}
            stream.write(json.dumps(row)+'\n')
            stream.flush()
            progress = {'step': min(int(time.monotonic() - training_started), int(args.max_hours * 3600)),
                        't': time.monotonic(), 'm': {'train_loss': loss, 'updates': state['step']}}
            print('::orx:: ' + json.dumps(progress), flush=True)
            print(json.dumps(row), flush=True)
        if state['step'] == 1 or state['step'] % args.save_every == 0:
            collective_checkpoint(folder, state, metadata, extra)
            last_checkpoint = state['step']
    try:
        train_updates(state, lambda m: loss_fn(m, get_batch()), args.steps,
                      warmup=args.warmup, grad_clip=args.grad_clip, on_step=on_step,
                      accumulation_steps=args.accumulation_steps, adaptive_clip=args.adaptive_clip,
                      should_stop=lambda: bool(stopped) or time.monotonic() >= deadline,
                      forward_model=parallel)
        if state['step'] != last_checkpoint:
            collective_checkpoint(folder, state, metadata, extra)
        if rank == 0:
            write_json(folder / 'completion.json', {'step': state['step'], 'world_size': world,
                       'elapsed_seconds': time.monotonic()-started,
                       'reason': 'update-budget' if state['step'] == args.steps else 'signal-or-wall-time'})
            print(f'DDP stopped at update {state["step"]}; latest/previous checkpoints preserved', flush=True)
    finally:
        if stream is not None:
            stream.close()
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        dist.destroy_process_group()
