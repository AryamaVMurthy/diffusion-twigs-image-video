"""QM9 reference data preparation, explicit configurations, and sample evaluation."""
from pathlib import Path
import hashlib

import numpy as np
import torch
import torch.nn.functional as F

PROPERTIES = {'mu': 0, 'alpha': 1, 'homo': 2, 'lumo': 3, 'gap': 4, 'Cv': 11}
UNITS = {'mu': 'D', 'alpha': 'bohr^3', 'gap': 'meV', 'homo': 'meV', 'lumo': 'meV', 'Cv': 'cal/(mol K), atom-reference corrected'}


def reference_hashes(root):
    result = {}
    for name in ['data_qm9.pt', 'split_dict_cond_qm9.pt']:
        digest = hashlib.sha256()
        with (Path(root) / 'processed' / name).open('rb') as stream:
            for chunk in iter(lambda: stream.read(4*1024*1024), b''):
                digest.update(chunk)
        result[name] = digest.hexdigest()
    return result


def validate_reference_hashes(root, expected):
    if not expected or reference_hashes(root) != expected:
        raise ValueError('QM9 data/split checksum does not match the training checkpoint')


def build_config(properties, profile='laptop', variant='twigs-sde', device='cpu', self_cond=True):
    from configs.vpsde_qm9_cond_multi_twigs import get_config
    if not 1 <= len(properties) <= 3 or len(set(properties)) != len(properties):
        raise ValueError('choose one to three distinct properties')
    if any(p not in PROPERTIES for p in properties):
        raise ValueError('unknown QM9 property')
    config = get_config()
    config.nprops = len(properties)
    config.model.name = 'cond_DGT_concat' if variant == 'jodo' else 'cond_DGT_twigs'
    config.model.cond_ch = len(properties)
    config.model.variant = variant
    config.model.self_cond = self_cond
    config.data.num_workers = 0
    config.device = torch.device(device)
    config.cond_property = properties[0]
    for i in range(3):
        setattr(config, f'cond_property{i + 1}', properties[i] if i < len(properties) else properties[-1])
    if len(properties) == 1:
        config.exp_type = 'vpsde_edge_cond'
        config.data.transform = 'EdgeComCond'
    if profile == 'smoke':
        config.model.nf, config.model.n_layers, config.model.n_heads = 32, 2, 4
        config.model.dropout = 0.
    elif profile == 'laptop':
        config.model.nf, config.model.n_layers, config.model.n_heads = 128, 4, 8
    elif profile != 'paper':
        raise ValueError(f'unknown profile: {profile}')
    return config


def synthetic_batch(config, size=2, nodes=6):
    """Shape/gradient smoke data. These are NOT QM9 molecules."""
    properties = [getattr(config, 'cond_property', config.cond_property1)] if config.nprops == 1 else [getattr(config, f'cond_property{i + 1}') for i in range(config.nprops)]
    mask = torch.ones(size, nodes)
    mask[0, -1] = 0
    emask = mask[..., None] * mask[:, None, :] * (1 - torch.eye(nodes))
    batch = {'positions': torch.randn(size, nodes, 3) * mask[..., None],
             'atom_one_hot': F.one_hot(torch.randint(0, 5, (size, nodes)), 5).float() * mask[..., None],
             'formal_charges': torch.zeros(size, nodes, 1),
             'edge_one_hot': torch.zeros(size, nodes, nodes, 2),
             'atom_mask': mask, 'edge_mask': emask.reshape(-1, 1),
             'context': torch.randn(size, config.nprops)}
    return {'batch': batch, 'properties': properties}


def load_reference(config, root, properties, limit=0):
    from datasets.qm9_dataset import QM9Dataset
    from datasets.build_dataset import EdgeComCondTransform, EdgeComCondMultiTransform
    root = Path(root).resolve()
    required = [root / 'processed/data_qm9.pt', root / 'processed/split_dict_cond_qm9.pt']
    if not all(p.exists() for p in required):
        raise FileNotFoundError(f'QM9 reference assets missing in {root}. Run: python3 scripts/prepare_qm9.py')
    dataset = QM9Dataset(str(root))
    split = dataset.get_cond_idx_split()
    indices = torch.as_tensor(split['second_train'], dtype=torch.long)
    validation = torch.as_tensor(split['valid'], dtype=torch.long)
    test = torch.as_tensor(split['test'], dtype=torch.long)
    if set(indices.tolist()) & (set(validation.tolist()) | set(test.tolist()) | set(np.asarray(split['first_train']).tolist())):
        raise ValueError('QM9 splits overlap')
    # Preserve JODO's validation-set mean/MAD protocol exactly, also on CPU.
    prop_index = {p: PROPERTIES[p] for p in properties}
    normalizer = dataset.index_select(validation).compute_property_mean_mad(prop_index)
    if any(v['mad'] <= 0 for v in normalizer.values()):
        raise ValueError('property has zero MAD')
    if limit:
        indices = indices[:limit]
    atom_types = range(5)
    if len(properties) == 1:
        dataset.transform = EdgeComCondTransform(atom_types, False, PROPERTIES[properties[0]])
    else:
        ids = [PROPERTIES[p] for p in properties]
        dataset.transform = EdgeComCondMultiTransform(atom_types, False, ids[0], ids[1], ids[-1], len(ids))
    return dataset, indices, normalizer


def make_batch(dataset, indices, batch_size):
    from datasets.build_dataset import collate_cond
    chosen = indices[torch.randint(len(indices), (batch_size,))]
    return collate_cond([dataset[int(i)] for i in chosen])


def sampling_inputs(config, counts):
    from models.utils import sample_combined_position_feature_noise, sample_symmetric_edge_feature_noise
    counts = torch.as_tensor(counts, device=config.device)
    n = int(counts.max())
    mask = (torch.arange(n, device=config.device)[None] < counts[:, None]).float()[..., None]
    emask = mask[..., 0, None] * mask[..., 0].unsqueeze(1) * (1 - torch.eye(n, device=config.device))
    emask = emask.reshape(-1, 1)
    x = sample_combined_position_feature_noise(len(counts), n, 6, mask)
    edge = sample_symmetric_edge_feature_noise(len(counts), n, 2, emask)
    return x, edge, mask, emask


@torch.no_grad()
def evaluate_properties(molecules, targets, properties, normalizer, data_root, device):
    """Independent pretrained EGNN estimates; never use the model's own stems."""
    if len(molecules) > 32:
        reports, predictions, sizes = [], [], []
        for i in range(0, len(molecules), 32):
            report, prediction = evaluate_properties(molecules[i:i+32], targets[i:i+32], properties,
                                                       normalizer, data_root, device)
            reports.append(report)
            predictions.append(prediction)
            sizes.append(len(prediction))
        return ({p: sum(r[p]*n for r, n in zip(reports, sizes))/sum(sizes) for p in properties},
                torch.cat(predictions))
    from cond_gen.model import get_classifier
    from cond_gen.utils import get_adj_matrix_fn
    max_nodes = max(len(m[1]) for m in molecules)
    size = len(molecules)
    positions = torch.zeros(size, max_nodes, 3, device=device)
    atoms = torch.zeros(size, max_nodes, 5, device=device)
    mask = torch.zeros(size, max_nodes, 1, device=device)
    for i, (pos, atom_types, *_) in enumerate(molecules):
        n = len(atom_types)
        positions[i, :n] = pos.to(device)
        atoms[i, :n] = F.one_hot(atom_types.to(device), 5).float()
        mask[i, :n] = 1
    emask = mask[..., 0, None] * mask[..., 0].unsqueeze(1) * (1 - torch.eye(max_nodes, device=device))
    edges = get_adj_matrix_fn()(max_nodes, size, device)
    results, predictions = {}, []
    for i, name in enumerate(properties):
        folder = Path(data_root) / 'property_classifier' / f'evaluate_{name}'
        if not (folder / 'best_checkpoint.npy').exists():
            raise FileNotFoundError(f'Independent evaluator missing: {folder}; prepare this property with scripts/prepare_qm9.py')
        classifier = get_classifier(str(folder / 'best_checkpoint.npy'), str(folder / 'args.pickle'), str(device)).to(device).eval()
        pred = classifier(atoms.reshape(-1, 5), positions.reshape(-1, 3), edges,
                          None, mask.reshape(-1, 1), emask.reshape(-1, 1), max_nodes)
        pred = pred * normalizer[name]['mad'] + normalizer[name]['mean']
        factor = 1000. if name in ['gap', 'homo', 'lumo'] else 1.
        results[name] = float((pred.cpu() - targets[:, i]).abs().mean()) * factor
        predictions.append(pred.cpu())
        del classifier
    return results, torch.stack(predictions, -1)
