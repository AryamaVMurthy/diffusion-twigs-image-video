"""2D molecular Twigs training and explicit independent docking evaluation."""
import csv
import hashlib
import json
from pathlib import Path

import torch

from .graph_model import GraphTwigs, graph_loss, graph_sample
from .state import make_state
from .zinc import load_csv, encode_smiles, decode_molecules, score_smiles, HIT_THRESHOLDS, FEATURE_DIM


def train(args):
    from .cli import device_for, training_output
    device = device_for(args.device)
    smiles, targets = load_csv(args.csv, args.properties, args.limit)
    split_path = args.valid_indices or args.csv.parent / 'valid_idx_zinc250k.json'
    if split_path.exists():
        valid = {int(i) for i in json.loads(split_path.read_text()) if int(i) < len(smiles)}
        split_name = 'MOOD validation indices'
    else:
        valid = set(range(max(1, len(smiles)//5)))
        split_name = 'development first-20-percent; not MOOD reference split'
    train_ids = torch.tensor([i for i in range(len(smiles)) if i not in valid])
    if len(train_ids) < 2 or not valid:
        raise ValueError('need at least two training molecules and a held-out split')
    mean = targets[train_ids].mean(0)
    mad = (targets[train_ids] - mean).abs().mean(0)
    if torch.any(mad < 1e-8):
        raise ValueError('constant target property in the training split')
    metadata = {'task': 'zinc', 'properties': args.properties, 'seed': args.seed,
                'batch_size': args.batch_size, 'lr': args.lr, 'hidden': args.hidden,
                'layers': args.layers, 'feature_dim': FEATURE_DIM, 'powers': 3, 'baseline': False,
                'grad_clip': args.grad_clip,
                'csv_sha256': hashlib.sha256(args.csv.read_bytes()).hexdigest(),
                'data_size': len(smiles), 'train_size': len(train_ids), 'split': split_name,
                'held_out_indices': sorted(valid), 'max_nodes': 38,
                'objective': 'clip(positive_affinity,0,20)/20 * QED * (10-SA)/9',
                'architecture': 'GCN-stems-higher-order-edge-attention-continuous-bond-order'}
    model = GraphTwigs(FEATURE_DIM, len(args.properties), args.hidden, args.layers).to(device)
    state = make_state(model, args.lr)
    def objective(model):
        idx = train_ids[torch.randint(len(train_ids), (args.batch_size,))]
        x, adj, mask = encode_smiles([smiles[int(i)] for i in idx])
        properties = ((targets[idx] - mean) / mad).to(device)
        return graph_loss(model, x.to(device), adj.to(device), properties, mask.to(device))
    training_output(args, metadata, state, {'mean': mean, 'mad': mad, 'csv': str(args.csv.resolve())}, objective)


def sample(args):
    from rdkit import Chem
    from .cli import device_for, load_experiment, write_json, evaluation_protocol, comparison_signature
    def make(meta, device):
        if meta['task'] != 'zinc':
            raise ValueError('not a ZINC experiment')
        return GraphTwigs(meta['feature_dim'], len(meta['properties']), meta['hidden'], meta['layers'])
    meta, device, model, extra, step = load_experiment(args, make)
    source = args.csv or Path(extra['csv'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != meta['csv_sha256']:
        raise ValueError('ZINC CSV differs from training data')
    smiles, values = load_csv(source, meta['properties'], meta['data_size'])
    if args.targets and len(args.targets) != len(meta['properties']):
        raise ValueError('--targets must match the checkpoint properties')
    if args.targets and any(not 0 <= t <= 1 for t in args.targets):
        raise ValueError('ZINC targets are normalized DS*QED*SA products in [0,1]')
    rows = []
    valid_ids = torch.tensor(meta['held_out_indices'])
    condition_rng = torch.Generator().manual_seed(args.seed)
    planned_ids = valid_ids[torch.randint(len(valid_ids), (args.samples,), generator=condition_rng)]
    for start in range(0, args.samples, args.batch_size):
        size = min(args.batch_size, args.samples-start)
        ids = planned_ids[start:start+size]
        _, _, mask = encode_smiles([smiles[int(i)] for i in ids])
        targets = torch.tensor(args.targets).repeat(size, 1) if args.targets else values[ids]
        context = ((targets-extra['mean'])/extra['mad']).to(device)
        x, adj, _ = graph_sample(model, mask.to(device), context, args.sampling_steps, not args.no_loop)
        decoded = decode_molecules(x, adj, mask)
        for text, target in zip(decoded, targets.tolist()):
            rows.append({'smiles': text, **{f'target_{p}': y for p, y in zip(meta['properties'], target)}})
    folder = args.output_dir or args.workdir
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'samples_zinc.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    valid_smiles = [row['smiles'] for row in rows if row['smiles']]
    report = {'task': 'zinc', 'num_samples': len(rows), 'step': step, 'seed': args.seed,
              'training_seed': meta['seed'], 'loop_guidance': not args.no_loop,
              'validity_connected': len(valid_smiles)/len(rows),
              'uniqueness_among_valid': len(set(valid_smiles))/max(len(valid_smiles),1),
              'property_evaluation': 'not evaluated; use zinc-score for independent docking'}
    report['sampling_settings'], report['evaluation_signature'] = evaluation_protocol(args)
    report['comparison_signature'] = comparison_signature(meta)
    write_json(folder / 'sample_metrics.json', report)
    print(json.dumps(report, indent=2))


def score(args):
    from .cli import write_json
    with args.generated.open() as stream:
        reader = csv.DictReader(stream)
        if not args.qvina and args.protein not in reader.fieldnames:
            raise ValueError('provide --qvina and --receptor, or a column containing measured positive affinities named after --protein')
        rows = list(reader)
    with args.training_csv.open() as stream:
        training_smiles = [row['smiles'] for row in csv.DictReader(stream)]
    scored, report = score_smiles(rows, training_smiles, args.protein, args.receptor, args.qvina, args.obabel, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    with args.output.with_suffix('.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=['smiles','affinity','qed','sa','similarity','error'])
        writer.writeheader()
        writer.writerows(scored)
    print(json.dumps(report, indent=2))


def add_commands(sub):
    p = sub.add_parser('zinc-train')
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--csv', type=Path, required=True)
    p.add_argument('--valid-indices', type=Path)
    p.add_argument('--properties', nargs='+', choices=list(HIT_THRESHOLDS), default=['parp1'])
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--layers', type=int, default=3)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--grad-clip', type=float, default=10.)
    p.add_argument('--save-every', type=int, default=1000)
    p.add_argument('--log-every', type=int, default=10)
    p.set_defaults(func=train)
    p = sub.add_parser('zinc-sample')
    p.add_argument('--workdir', type=Path, required=True)
    p.add_argument('--csv', type=Path, help='Override the training CSV location (checksum must match)')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=11)
    p.add_argument('--samples', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--sampling-steps', type=int, default=1000)
    p.add_argument('--targets', nargs='+', type=float, help='Normalized affinity*QED*SA product(s), in [0,1]')
    p.add_argument('--no-loop', action='store_true')
    p.add_argument('--output-dir', type=Path)
    p.set_defaults(func=sample)
    p = sub.add_parser('zinc-score')
    p.add_argument('--generated', type=Path, required=True)
    p.add_argument('--training-csv', type=Path, required=True, help='Training pool for Morgan/Tanimoto novelty evaluation')
    p.add_argument('--protein', choices=list(HIT_THRESHOLDS), required=True)
    p.add_argument('--qvina', type=Path)
    p.add_argument('--receptor', type=Path)
    p.add_argument('--obabel', default='obabel')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=Path, required=True)
    p.set_defaults(func=score)
