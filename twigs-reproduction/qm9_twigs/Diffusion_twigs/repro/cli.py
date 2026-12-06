import argparse
import csv
import time
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import numpy as np
import torch

from .state import seed_all, make_state, train_updates, save_state, load_state, use_ema

PROJECT = Path(__file__).resolve().parents[2]


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def comparison_signature(metadata):
    configuration = {k:v for k,v in metadata.items() if k not in ['seed','data_root']}
    if 'source' in configuration:
        configuration['source'] = {k:v for k,v in configuration['source'].items() if k != 'path'}
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode()).hexdigest()


def evaluation_protocol(args):
    settings = {'sampling_steps': args.sampling_steps, 'batch_size': args.batch_size,
                'target_policy': 'fixed' if args.targets else 'reference-distribution',
                'targets': args.targets or None}
    return settings, hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def provenance():
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, check=False)
    diff = subprocess.run(['git', 'diff', 'HEAD'], cwd=Path(__file__).resolve().parents[1],
                          capture_output=True, check=False)
    root = Path(__file__).resolve().parents[1]
    source_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted(root.rglob('*.py')) if 'tests' not in p.parts}
    return {'upstream_commit': result.stdout.strip(), 'tracked_diff_sha256': hashlib.sha256(diff.stdout).hexdigest(),
            'source_files_sha256': source_hashes,
            'python': sys.version, 'torch': torch.__version__, 'cuda': torch.version.cuda}


def device_for(name):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable; use --device cpu')
    return torch.device(name)


def training_output(args, metadata, state, extra, objective, warmup=0):
    folder = args.workdir
    folder.mkdir(parents=True, exist_ok=True)
    config_path = folder / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != metadata:
        raise ValueError('workdir configuration differs; choose a new --workdir')
    path = folder / 'last.pt'
    if path.exists():
        previous = json.loads((folder / 'provenance.json').read_text())
        if previous['source_files_sha256'] != provenance()['source_files_sha256']:
            raise ValueError('training source changed since checkpoint creation; use the original source to resume')
        load_state(path, state, expected_metadata=metadata)
        print(f'Resumed update {state["step"]}', flush=True)
    else:
        write_json(config_path, metadata)
        write_json(folder / 'provenance.json', provenance())
    stopped = []
    def request_stop(signum, frame):
        stopped.append(signum)
    handlers = {sig: signal.signal(sig, request_stop) for sig in [signal.SIGTERM, signal.SIGUSR1]}
    with (folder / 'continuations.jsonl').open('a') as history:
        history.write(json.dumps({'initial_step': state['step'], 'target_step': args.steps,
                                  'argv': sys.argv[1:], 'provenance': provenance()}) + '\n')
    with (folder / 'train.jsonl').open('a') as stream:
        def on_step(state, loss, elapsed):
            row = {'step': state['step'], 'loss': loss, 'seconds': elapsed,
                   'lr': state['optimizer'].param_groups[0]['lr']}
            row.update(state.get('last_gradient', {}))
            if torch.cuda.is_available() and next(state['model'].parameters()).is_cuda:
                row['peak_vram_bytes'] = torch.cuda.max_memory_allocated()
            if state['step'] == 1 or state['step'] % args.log_every == 0 or state['step'] == args.steps:
                stream.write(json.dumps(row) + '\n')
                stream.flush()
                print(json.dumps(row), flush=True)
            keep_every = getattr(args, 'keep_every', 100000)
            if state['step'] == 1 or state['step'] % args.save_every == 0 or state['step'] % keep_every == 0:
                save_state(path, state, metadata, extra)
            if state['step'] % keep_every == 0:
                snapshot = folder / f'checkpoint-{state["step"]:09d}.pt'
                if not snapshot.exists():
                    os.link(path, snapshot)
                snapshots = sorted(folder.glob('checkpoint-*.pt'))
                for old in snapshots[:-getattr(args, 'keep_checkpoints', 2)]:
                    old.unlink()
        try:
            train_updates(state, objective, args.steps, warmup=warmup,
                          grad_clip=args.grad_clip, on_step=on_step,
                          accumulation_steps=getattr(args, 'accumulation_steps', 1),
                          adaptive_clip=getattr(args, 'adaptive_clip', False),
                          should_stop=lambda: bool(stopped))
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    save_state(path, state, metadata, extra)
    print(f'Saved {path} at update {state["step"]}', flush=True)
    if stopped:
        write_json(folder / 'interrupted.json', {'step': state['step'], 'signals': stopped})
        raise SystemExit(75)


def qm9_train(args):
    if int(os.environ.get('WORLD_SIZE', '1')) > 1:
        from .distributed import qm9_distributed_train
        return qm9_distributed_train(args)
    if args.jodo_checkpoint:
        raise ValueError('This warm-start recipe requires the distributed entry point')
    from .qm9 import build_config, synthetic_batch, load_reference, make_batch, reference_hashes
    from models.utils import _MODELS
    from diffusion import NoiseScheduleVP
    from utils import get_data_scaler
    import losses
    device = device_for(args.device)
    config = build_config(args.properties, args.profile, args.variant, str(device), not args.no_self_cond)
    config.training.reduce_mean = args.reduce_mean
    microbatch = args.batch_size // args.accumulation_steps
    metadata = {'task': 'qm9', 'properties': args.properties, 'profile': args.profile,
                'variant': args.variant, 'seed': args.seed, 'batch_size': args.batch_size,
                'lr': args.lr, 'grad_clip': args.grad_clip, 'warmup': args.warmup, 'self_cond': not args.no_self_cond,
                'synthetic': args.synthetic, 'data_root': str(args.data_root.resolve()),
                'limit': args.limit, 'reduce_mean': args.reduce_mean}
    resolved = config.to_dict()
    resolved['device'] = str(config.device)
    metadata.update(accumulation_steps=args.accumulation_steps, microbatch_size=microbatch,
                    adaptive_clip=args.adaptive_clip, precision='float32',
                    time_interval=[1e-5, 0.9946], resolved_config=resolved,
                    optimizer={'name': 'AdamW', 'amsgrad': True, 'betas': [0.9, 0.999],
                               'eps': 1e-8, 'weight_decay': 0., 'ema_decay': .999})
    if args.synthetic:
        norm = {p: {'mean': 0., 'mad': 1.} for p in args.properties}
        get_batch = lambda: synthetic_batch(config, microbatch)['batch']
    else:
        dataset, indices, norm = load_reference(config, args.data_root, args.properties, args.limit)
        get_batch = lambda: make_batch(dataset, indices, microbatch)
        metadata['train_size'] = len(indices)
        metadata['data_files_sha256'] = reference_hashes(args.data_root)
    model = _MODELS[config.model.name](config).to(device)
    state = make_state(model, args.lr)
    metadata['model_parameters'] = sum(p.numel() for p in model.parameters())
    noise = NoiseScheduleVP('cosine')
    loss_factory = losses.get_sde_graph_loss_fn if args.variant == 'jodo' else losses.get_sde_graph_loss_fn_twigs_multi
    objective = loss_factory(noise, True, get_data_scaler(config), config, norm)
    print(f'{sum(p.numel() for p in model.parameters()):,} parameters; {device}; variant={args.variant}; synthetic={args.synthetic}', flush=True)
    training_output(args, metadata, state, {'normalizer': norm}, lambda m: objective(m, get_batch()), args.warmup)


def graph_train(args):
    from .graphs import load_graphs, tensorize
    from .graph_model import GraphTwigs, graph_loss
    device = device_for(args.device)
    source_path = args.graphs
    if source_path is None:
        name = 'ENZYMES.pkl' if args.dataset == 'enzymes' else 'community_small.pkl'
        candidate = PROJECT / 'third_party/GDSS/data' / name
        source_path = candidate if candidate.exists() else None
    graphs, source = load_graphs(source_path, args.dataset, args.dataset_seed)
    # GDSS uses the first 20% as held-out graphs, with the remaining 80% for training.
    split = max(1, int(.2 * len(graphs)))
    x, adj, properties, mask = tensorize(graphs, args.properties)
    if len(graphs) - split < 2:
        raise ValueError('dataset needs at least two training graphs')
    train_properties = properties[split:]
    mean = train_properties.mean(0)
    mad = (train_properties - mean).abs().mean(0)
    if torch.any(mad < 1e-8):
        raise ValueError('a requested property is constant in the training split')
    pnorm = (properties - mean) / mad
    metadata = {'task': 'graph', 'properties': args.properties, 'seed': args.seed,
                'batch_size': args.batch_size, 'lr': args.lr, 'grad_clip': args.grad_clip, 'hidden': args.hidden,
                'layers': args.layers, 'feature_dim': x.shape[-1], 'powers': 3,
                'baseline': args.baseline, 'source': source, 'test_count': split,
                'train_size': len(graphs) - split, 'schedule': 'cosine',
                'architecture': 'documented-GCN-stems-higher-order-edge-attention'}
    extra = {'x': x, 'adj': adj, 'properties': properties, 'mask': mask,
             'mean': mean, 'mad': mad}
    x, adj, pnorm, mask = [v.to(device) for v in [x, adj, pnorm, mask]]
    model = GraphTwigs(metadata['feature_dim'], len(args.properties), args.hidden, args.layers, baseline=args.baseline).to(device)
    state = make_state(model, args.lr)
    def objective(model):
        idx = torch.randint(split, len(graphs), (args.batch_size,), device=device)
        return graph_loss(model, x[idx], adj[idx], pnorm[idx], mask[idx])
    training_output(args, metadata, state, extra, objective)


def load_experiment(args, make_model):
    metadata = json.loads((args.workdir / 'config.json').read_text())
    device = device_for(args.device)
    model = make_model(metadata, device).to(device)
    state = make_state(model)
    value = load_state(args.workdir / 'last.pt', state, expected_metadata=metadata, restore_rng=False)
    use_ema(state)
    seed_all(args.seed)  # Model construction must not change the sampling seed.
    return metadata, device, model, value['extra'], value['step']


def graph_sample_command(args):
    from .graph_model import GraphTwigs, graph_sample
    from .graphs import decode_adjacency, graph_properties
    def make(meta, device):
        return GraphTwigs(meta['feature_dim'], len(meta['properties']), meta['hidden'], meta['layers'],
                          meta['powers'], meta['baseline'])
    meta, device, model, extra, step = load_experiment(args, make)
    if meta['task'] != 'graph':
        raise ValueError('checkpoint is not a graph experiment')
    if args.targets and len(args.targets) != len(meta['properties']):
        raise ValueError('--targets must match the number/order of properties in config.json')
    records, all_targets, all_predictions, all_graphs = [], [], [], []
    condition_rng = torch.Generator().manual_seed(args.seed)
    planned_indices = torch.randint(meta['test_count'], (args.samples,), generator=condition_rng)
    for start in range(0, args.samples, args.batch_size):
        size = min(args.batch_size, args.samples - start)
        idx = planned_indices[start:start+size]
        mask = extra['mask'][idx].to(device)
        targets = torch.tensor(args.targets).repeat(size, 1) if args.targets else extra['properties'][idx]
        context = ((targets - extra['mean']) / extra['mad']).to(device)
        _, adj, _ = graph_sample(model, mask, context, args.sampling_steps, not args.no_loop)
        graphs = decode_adjacency(adj, mask)
        predicted = np.asarray([graph_properties(g, meta['properties'], undefined='nan') for g in graphs])
        all_targets.append(targets.numpy())
        all_predictions.append(predicted)
        all_graphs.extend(graphs)
        for graph in graphs:
            import networkx as nx
            records.append(nx.node_link_data(graph, edges='links'))
    targets, predicted = np.concatenate(all_targets), np.concatenate(all_predictions)
    metrics, undefined = {}, {}
    for i, name in enumerate(meta['properties']):
        valid = np.isfinite(predicted[:, i])
        undefined[name] = int((~valid).sum())
        metrics[name] = float(np.abs(predicted[valid, i] - targets[valid, i]).mean()) if valid.any() else None
    report = {'task': 'graph', 'variant': 'conditional-structural-baseline' if meta['baseline'] else 'twigs-gcn',
              'comparison_signature': comparison_signature(meta),
              'training_seed': meta['seed'], 'properties': meta['properties'],
              'num_samples': args.samples, 'step': step, 'seed': args.seed,
              'loop_guidance': not args.no_loop, 'property_mae': metrics,
              'undefined_property_counts': undefined, 'source': meta['source'],
              'metric_units': 'original property units (not percent)'}
    report['sampling_settings'], report['evaluation_signature'] = evaluation_protocol(args)
    output = args.output_dir or args.workdir
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / 'samples_graphs.json', records)
    write_json(output / 'sample_metrics.json', report)
    with (output / 'sample_properties.csv').open('w') as stream:
        writer = csv.writer(stream)
        writer.writerow([f'{p}_{suffix}' for suffix in ['target', 'pred'] for p in meta['properties']])
        writer.writerows(np.concatenate([targets, predicted], -1))
    print(json.dumps(report, indent=2))


def qm9_sample(args):
    from .qm9 import build_config, sampling_inputs, load_reference, evaluate_properties, UNITS, validate_reference_hashes
    from models.utils import _MODELS
    from diffusion import NoiseScheduleVP
    from sampling import AncestralSampler, AncestralSamplerTwigs, post_process, mol_process
    from utils import get_self_cond_fn, get_data_inverse_scaler
    from cond_gen.property_distribution import DistributionProperty
    saved = json.loads((args.workdir / 'config.json').read_text())
    if saved['task'] != 'qm9':
        raise ValueError('checkpoint is not a QM9 experiment')
    config = build_config(saved['properties'], saved['profile'], saved['variant'], str(device_for(args.device)), saved['self_cond'])
    meta, device, model, extra, step = load_experiment(args, lambda m, d: _MODELS[config.model.name](config))
    norm, properties = extra['normalizer'], meta['properties']
    if args.targets and len(args.targets) != len(properties):
        raise ValueError('--targets must match number/order of properties')
    mean = torch.tensor([norm[p]['mean'] for p in properties])
    mad = torch.tensor([norm[p]['mad'] for p in properties])
    data_root = args.data_root or Path(meta['data_root'])
    train_mols = None
    if not meta['synthetic']:
        validate_reference_hashes(data_root, meta.get('data_files_sha256'))
        dataset, indices, _ = load_reference(config, data_root, properties, meta['limit'])
        prop_dist = DistributionProperty(dataset.index_select(indices), {p: __import__('repro.qm9', fromlist=['PROPERTIES']).PROPERTIES[p] for p in properties}, normalizer=norm)
        train_mols = [dataset.get(int(i)).rdmol for i in indices]
    schedule = NoiseScheduleVP('cosine')
    times = torch.linspace(schedule.T, 1e-3, args.sampling_steps, device=device)
    sampler_cls = AncestralSampler if meta['variant'] == 'jodo' else AncestralSamplerTwigs
    sampler = sampler_cls(schedule, times, True, True, meta['self_cond'], get_self_cond_fn(config))
    model._feature_cache = None
    if getattr(args, 'cache_interval', 1) > 1:
        from .caching import TaylorFeatureCache
        model._feature_cache = TaylorFeatureCache(args.cache_interval, args.cache_order,
                                                  args.cache_sign, args.cache_scheme)
        print(f'feature caching: interval={args.cache_interval} order={args.cache_order} '
              f'scheme={args.cache_scheme} sign={args.cache_sign}', flush=True)
    # Fix all node counts and targets BEFORE diffusion consumes random draws.
    # Baselines and ablations therefore evaluate identical requested conditions.
    condition_rng = torch.Generator().manual_seed(args.seed)
    if meta['synthetic']:
        all_counts = [6] * args.samples
    else:
        if meta.get('jodo_checkpoint_sha256'):
            from datasets.datasets_config import get_dataset_info
            from models.node_distribution import get_node_dist
            all_counts = get_node_dist(get_dataset_info(config.data.info_name)).sample(args.samples).tolist()
        else:
            selected = indices[torch.randint(len(indices), (args.samples,), generator=condition_rng)]
            all_counts = [int(dataset.get(int(i)).num_atom) for i in selected]
    if args.targets:
        all_targets = torch.tensor(args.targets).repeat(args.samples, 1)
        all_context = (all_targets-mean)/mad
    elif meta['synthetic']:
        all_context = torch.randn(args.samples, len(properties), generator=condition_rng)
        all_targets = all_context*mad+mean
    else:
        all_context = prop_dist.sample_batch(all_counts)
        all_targets = all_context*mad+mean
    molecules, target_list = [], []
    if device.type == 'cuda':
        torch.cuda.synchronize()
    sampling_start = time.perf_counter()
    for start in range(0, args.samples, args.batch_size):
        size = min(args.batch_size, args.samples-start)
        counts = all_counts[start:start+size]
        context = all_context[start:start+size].to(device)
        targets = all_targets[start:start+size]
        x, edge, mask, emask = sampling_inputs(config, counts)
        with torch.no_grad():
            x, edge = sampler.sampling(model, x, mask, emask, edge, context,
                                       context_noise=torch.randn_like(context), loop_guidance=not args.no_loop)
        if not torch.isfinite(x).all() or not torch.isfinite(edge).all():
            raise FloatingPointError('sampler produced non-finite tensors')
        pos, one_hot, fc, edge_types = post_process(x, 5, True, mask, get_data_inverse_scaler(config), edge, emask, True)
        molecules += mol_process(one_hot, pos, fc, counts, edge_types)
        target_list.append(targets)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    sampling_seconds = time.perf_counter() - sampling_start
    print(f'sampling wall-clock: {sampling_seconds:.1f} s for {len(molecules)} molecules '
          f'at {args.sampling_steps} steps', flush=True)
    targets = torch.cat(target_list)
    output = args.output_dir or args.workdir
    output.mkdir(parents=True, exist_ok=True)
    torch.save({'molecules': molecules, 'targets': targets, 'properties': properties,
                'metadata': meta, 'step': step, 'sampling_seed': args.seed}, output / 'samples.pt')
    from .molecular_metrics import molecular_metrics
    report, valid_mols, spatial_mols, fcd_inputs = molecular_metrics(molecules, train_mols)
    report.update(task='qm9', variant=meta['variant'], profile=meta['profile'], properties=properties,
                  comparison_signature=comparison_signature(meta),
                  training_seed=meta['seed'], num_samples=len(molecules), step=step, seed=args.seed,
                  loop_guidance=not args.no_loop, synthetic_training=meta['synthetic'],
                  sampling_seconds=sampling_seconds,
                  cache=(model._feature_cache.summary() if getattr(model, '_feature_cache', None) else None))
    report['sampling_settings'], report['evaluation_signature'] = evaluation_protocol(args)
    if args.evaluate_properties:
        if meta['synthetic']:
            raise ValueError('Independent QM9 property evaluation requires a real-data training checkpoint')
        mae, predicted = evaluate_properties(molecules, targets, properties, norm, data_root, device)
        report.update(property_mae=mae, property_units={p: UNITS[p] for p in properties})
        with (output / 'sample_properties.csv').open('w') as stream:
            writer = csv.writer(stream)
            writer.writerow([f'{p}_{suffix}' for suffix in ['target', 'pred'] for p in properties])
            writer.writerows(torch.cat([targets, predicted], -1).tolist())
    if args.fcd:
        if meta['synthetic']:
            raise ValueError('FCD requires real QM9 reference data')
        from fcd_torch import FCD
        from rdkit import Chem, rdBase
        reference = []
        for i in dataset.get_cond_idx_split()['test']:
            try:
                with rdBase.BlockLogs():
                    mol = Chem.Mol(dataset.get(int(i)).rdmol)
                    Chem.SanitizeMol(mol)
                    reference.append(Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False))
            except (ValueError, RuntimeError):
                continue
        reference = sorted(set(reference))
        if len(reference) < 2:
            raise ValueError('FCD requires at least two valid reference molecules')
        report['fcd_reference_unique_count'] = len(reference)
        report['fcd_protocol'] = 'JODO: unique full sanitized molecules, nonisomeric SMILES, including disconnected components'
        metric = FCD(device=str(device), n_jobs=1)
        reference_stats = metric.precalc(reference)
        for name, generated in fcd_inputs.items():
            report[f'fcd_{name}'] = (float(metric(pref=reference_stats, gen=generated))
                                      if len(generated) >= 2 else None)
            report[f'fcd_{name}_unique_count'] = len(generated)
    write_json(output / 'sample_metrics.json', report)
    from rdkit import Chem
    with Chem.SDWriter(str(output / 'samples_valid.sdf')) as writer:
        for mol in valid_mols:
            writer.write(mol)
    with Chem.SDWriter(str(output / 'samples_valid_3d.sdf')) as writer:
        for mol in spatial_mols:
            writer.write(mol)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    for task in ['qm9', 'graph']:
        train = sub.add_parser(f'{task}-train')
        train.add_argument('--workdir', type=Path, required=True)
        train.add_argument('--device', default='auto')
        train.add_argument('--seed', type=int, default=42)
        train.add_argument('--steps', type=int, default=1000, help='Total optimizer updates, including resumed updates')
        train.add_argument('--batch-size', type=int, default=4 if task == 'qm9' else 32)
        train.add_argument('--lr', type=float, default=2e-4 if task == 'qm9' else 1e-3)
        train.add_argument('--grad-clip', type=float, default=10.)
        train.add_argument('--save-every', type=int, default=1000)
        train.add_argument('--log-every', type=int, default=10)
        train.add_argument('--properties', nargs='+', default=['alpha', 'mu'] if task == 'qm9' else ['density'])
        if task == 'qm9':
            train.add_argument('--profile', choices=['smoke', 'laptop', 'paper'], default='laptop')
            train.add_argument('--variant', choices=['official-fixed', 'twigs-sde', 'jodo'], default='twigs-sde')
            train.add_argument('--synthetic', action='store_true', help='Only a shape/gradient smoke test; never a QM9 experiment')
            train.add_argument('--data-root', type=Path, default=PROJECT / 'data/QM9')
            train.add_argument('--limit', type=int, default=0, help='Explicit training-set cap for development; 0 keeps the full split')
            train.add_argument('--warmup', type=int, default=0)
            train.add_argument('--accumulation-steps', type=int, default=1,
                               help='Microbatches per optimizer update; --batch-size remains the effective batch')
            train.add_argument('--adaptive-clip', action='store_true', help='Released adaptive clipping rule capped by --grad-clip')
            train.add_argument('--keep-every', type=int, default=100000)
            train.add_argument('--keep-checkpoints', type=int, default=2)
            train.add_argument('--jodo-checkpoint', type=Path)
            train.add_argument('--max-hours', type=float, default=0., help='Training wall-time budget; 0 means update budget only')
            train.add_argument('--reduce-mean', action='store_true')
            train.add_argument('--no-self-cond', action='store_true')
            train.set_defaults(func=qm9_train)
        else:
            train.add_argument('--graphs', type=Path, help='Trusted GDSS pickle or node-link JSON graph list')
            train.add_argument('--dataset', choices=['community-small', 'enzymes'], default='community-small')
            train.add_argument('--dataset-seed', type=int, default=42)
            train.add_argument('--hidden', type=int, default=64)
            train.add_argument('--layers', type=int, default=3)
            train.add_argument('--baseline', action='store_true', help='Conditional structural model without stem processes; not a claim of exact GDSS baseline')
            train.set_defaults(func=graph_train)
        sample = sub.add_parser(f'{task}-sample')
        sample.add_argument('--workdir', type=Path, required=True)
        sample.add_argument('--device', default='auto')
        sample.add_argument('--seed', type=int, default=11)
        sample.add_argument('--samples', type=int, default=100)
        sample.add_argument('--batch-size', type=int, default=16)
        sample.add_argument('--sampling-steps', type=int, default=1000)
        sample.add_argument('--targets', type=float, nargs='+', help='Fixed targets in original units, in checkpoint property order; energies in eV')
        sample.add_argument('--no-loop', action='store_true', help='Freeze the initial stem noise; a loop ablation')
        sample.add_argument('--cache-interval', type=int, default=1,
                            help='Predictive feature caching: run the equivariant blocks every N solver steps (1 = off)')
        sample.add_argument('--cache-order', type=int, default=1,
                            help='Taylor order for cached-feature forecasting (0 = naive reuse)')
        sample.add_argument('--cache-sign', type=int, default=1, choices=[1, -1],
                            help="Sign of the Taylor offset; only used by --cache-scheme taylor")
        sample.add_argument('--cache-scheme', default='newton', choices=['newton', 'taylor'],
                            help="newton: Newton backward differences, exact for polynomials up to "
                                 "--cache-order. taylor: the published Eq. 6, for comparison.")
        sample.add_argument('--output-dir', type=Path, help='Separate output folder for seeds/loop ablations')
        if task == 'qm9':
            sample.add_argument('--data-root', type=Path)
            sample.add_argument('--evaluate-properties', action='store_true')
            sample.add_argument('--fcd', action='store_true', help='Requires fcd-torch')
            sample.set_defaults(func=qm9_sample)
        else:
            sample.set_defaults(func=graph_sample_command)
    from .zinc_cli import add_commands
    add_commands(sub)
    args = parser.parse_args()
    if hasattr(args, 'accumulation_steps'):
        world = int(os.environ.get('WORLD_SIZE', '1'))
        if args.accumulation_steps < 1 or args.batch_size % (args.accumulation_steps * world):
            parser.error('--accumulation-steps times WORLD_SIZE must divide effective --batch-size')
        if args.max_hours < 0:
            parser.error('--max-hours must be nonnegative')
        if args.max_hours and world == 1:
            parser.error('--max-hours currently requires distributed training through torchrun')
        if args.keep_every < 1 or args.keep_checkpoints < 1:
            parser.error('checkpoint retention arguments must be positive')
    if getattr(args, 'cache_interval', 1) and args.cache_interval < 1:
        parser.error('--cache-interval must be positive')
    for key in ['steps', 'samples', 'batch_size', 'sampling_steps', 'save_every', 'log_every']:
        if hasattr(args, key) and getattr(args, key) < 1:
            parser.error(f'--{key.replace("_", "-")} must be positive')
    for key in ['limit', 'warmup']:
        if hasattr(args, key) and getattr(args, key) < 0:
            parser.error(f'--{key} must be nonnegative')
    torch.set_num_threads(1)
    seed_all(args.seed)
    args.func(args)
