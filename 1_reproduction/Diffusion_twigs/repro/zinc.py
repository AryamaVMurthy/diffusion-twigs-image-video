"""ZINC graph encoding and MOOD-compatible docking metric contracts.

Score normalization/thresholds follow SeulLee05/MOOD (MIT), evaluate.py and
utils/data_loader_mol.py. This module predicts clean continuous bond orders;
that is an explicit 2D Twigs interpretation, not the unreleased authors' model.
"""
import csv
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch

ATOM_NUMBERS = [6, 7, 8, 9, 15, 16, 17, 35, 53]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
FEATURE_DIM = len(ATOM_NUMBERS) + len(FORMAL_CHARGES)
HIT_THRESHOLDS = {'parp1': 10., 'fa7': 8.5, '5ht1b': 8.7845, 'jak2': 9.1, 'braf': 10.3}
BOXES = {
    'jak2': ((114.758, 65.496, 11.345), (19.033, 17.929, 20.283)),
    'braf': ((84.194, 6.949, -7.081), (22.032, 19.211, 14.106)),
    'fa7': ((10.131, 41.879, 32.097), (20.673, 20.198, 21.362)),
    'parp1': ((26.413, 11.282, 27.238), (18.521, 17.479, 19.995)),
    '5ht1b': ((-26.602, 5.277, 17.898), (22.5, 22.5, 22.5)),
}


def objective_value(affinity, qed, normalized_sa):
    return np.clip(affinity, 0, 20) / 20 * qed * normalized_sa


def encode_smiles(smiles, max_nodes=38):
    from rdkit import Chem
    x = torch.zeros(len(smiles), max_nodes, FEATURE_DIM)
    adjacency = torch.zeros(len(smiles), max_nodes, max_nodes)
    mask = torch.zeros(len(smiles), max_nodes)
    for i, text in enumerate(smiles):
        mol = Chem.MolFromSmiles(text)
        if mol is None or not 1 <= mol.GetNumAtoms() <= max_nodes:
            raise ValueError(f'invalid or oversized ZINC molecule: {text}')
        Chem.Kekulize(mol, clearAromaticFlags=True)
        n = mol.GetNumAtoms()
        mask[i, :n] = 1
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() not in ATOM_NUMBERS:
                raise ValueError(f'unsupported ZINC atom: {atom.GetSymbol()}')
            x[i, atom.GetIdx(), ATOM_NUMBERS.index(atom.GetAtomicNum())] = 1
            charge = atom.GetFormalCharge()
            if charge not in FORMAL_CHARGES:
                raise ValueError(f'unsupported ZINC formal charge: {charge}')
            x[i, atom.GetIdx(), len(ATOM_NUMBERS)+FORMAL_CHARGES.index(charge)] = 1
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            adjacency[i, a, b] = adjacency[i, b, a] = bond.GetBondTypeAsDouble() / 3
    from .graph_model import edge_mask
    adjacency = (2 * adjacency - 1) * edge_mask(mask)
    return x, adjacency, mask


def decode_molecules(features, adjacency, mask):
    from rdkit import Chem
    result = []
    for x, adj, active in zip(features.detach().cpu(), adjacency.detach().cpu(), mask.detach().cpu()):
        n = int(active.sum())
        mol = Chem.RWMol()
        for features in x[:n]:
            atom = Chem.Atom(ATOM_NUMBERS[int(features[:len(ATOM_NUMBERS)].argmax())])
            if features.shape[-1] > len(ATOM_NUMBERS):
                atom.SetFormalCharge(FORMAL_CHARGES[int(features[len(ATOM_NUMBERS):].argmax())])
            mol.AddAtom(atom)
        orders = ((adj + 1) * 1.5).round().clamp(0, 3).long()
        for i in range(n):
            for j in range(i + 1, n):
                order = int(orders[i, j])
                if order:
                    mol.AddBond(i, j, [None, Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE][order])
        try:
            Chem.SanitizeMol(mol)
            if len(Chem.GetMolFrags(mol)) != 1:
                result.append('')
            else:
                result.append(Chem.MolToSmiles(mol))
        except (ValueError, RuntimeError):
            result.append('')
    return result


def load_csv(path, proteins, limit=0):
    smiles, values = [], []
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            if limit and len(smiles) >= limit:
                break
            smiles.append(row['smiles'])
            values.append([objective_value(float(row[p]), float(row['qed']), float(row['sa'])) for p in proteins])
    values = torch.tensor(values, dtype=torch.float32)
    if len(smiles) < 5 or not torch.isfinite(values).all():
        raise ValueError('need at least five molecules with finite property labels')
    return smiles, values


def summarize_docking(rows, total, protein):
    """Positive affinity = negative Vina energy, normalized SA = (10-SA)/9.

    Keep the first occurrence of each canonical molecule as MOOD does. Invalid,
    duplicate, or failed-docking samples remain in the requested denominator.
    """
    if total < len(rows) or total < 1:
        raise ValueError('total must include every generated sample')
    seen, eligible = set(), []
    for row in rows:
        key = row.get('smiles')
        if not key or key in seen:
            continue
        seen.add(key)
        affinity = row.get('affinity')
        if affinity is None or not np.isfinite(affinity):
            continue
        if affinity < 0:
            raise ValueError('affinity must be positive (-Vina energy); convert negative energies explicitly')
        if row['qed'] > .5 and row['sa'] > (10-5)/9 and row['similarity'] < .4:
            eligible.append(float(affinity))
    eligible.sort(reverse=True)
    count = int(total * .05)
    top = eligible[:count]
    return {'protein': protein, 'num_samples': total, 'eligible_unique_count': len(eligible),
            'top5_requested_count': count, 'top5_actual_count': len(top),
            'novel_top5_affinity': float(np.mean(top)) if top else None,
            'novel_top5_vina_kcal_mol': -float(np.mean(top)) if top else None,
            'novel_hit_ratio_percent': 100*sum(v > HIT_THRESHOLDS[protein] for v in eligible)/total}


def dock(smiles, protein, receptor, qvina, obabel='obabel', seed=42, timeout=120):
    """Run ligand preparation and QuickVina without shell interpolation."""
    receptor, qvina = Path(receptor).resolve(), Path(qvina).resolve()
    if not receptor.exists() or not qvina.exists():
        raise FileNotFoundError('provide the MOOD receptor PDBQT and QuickVina executable')
    center, size = BOXES[protein]
    with tempfile.TemporaryDirectory(prefix='twigs-dock-') as directory:
        folder = Path(directory)
        ligand, prepared, pose = [folder / name for name in ['ligand.mol', 'ligand.pdbqt', 'pose.pdbqt']]
        subprocess.run([obabel, f'-:{smiles}', '--gen3D', '-O', str(ligand)],
                       capture_output=True, text=True, check=True, timeout=timeout)
        subprocess.run([obabel, str(ligand), '-O', str(prepared)],
                       capture_output=True, text=True, check=True, timeout=timeout)
        command = [str(qvina), '--receptor', str(receptor), '--ligand', str(prepared),
                   '--out', str(pose), '--cpu', '1', '--exhaustiveness', '1', '--num_modes', '10', '--seed', str(seed)]
        for axis, c, s in zip('xyz', center, size):
            command += [f'--center_{axis}', str(c), f'--size_{axis}', str(s)]
        response = subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout)
        match = re.search(r'^\s*1\s+(-?\d+(?:\.\d+)?)\s+', response.stdout, re.MULTILINE)
        if not match:
            raise RuntimeError('QuickVina did not return a first pose affinity')
        return max(0., -float(match.group(1)))


def score_smiles(rows, training_smiles, protein, receptor=None, qvina=None, obabel='obabel', seed=42):
    from rdkit import Chem, DataStructs
    from rdkit.Chem import QED, rdFingerprintGenerator
    from rdkit.Contrib.SA_Score import sascorer
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    train_fingerprints = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in training_smiles]
    if not train_fingerprints:
        raise ValueError('training SMILES are required for novelty filtering')
    scored = []
    for i, row in enumerate(rows):
        mol = Chem.MolFromSmiles(row.get('smiles', ''))
        record = {'smiles': '', 'affinity': None, 'qed': 0., 'sa': 0., 'similarity': 1.}
        if mol is not None and mol.GetNumAtoms() and len(Chem.GetMolFrags(mol)) == 1:
            record.update(smiles=Chem.MolToSmiles(mol), qed=QED.qed(mol),
                          sa=(10-sascorer.calculateScore(mol))/9,
                          similarity=max(DataStructs.BulkTanimotoSimilarity(generator.GetFingerprint(mol), train_fingerprints)))
            try:
                record['affinity'] = dock(record['smiles'], protein, receptor, qvina, obabel, seed+i) if qvina else float(row[protein])
            except (KeyError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as error:
                record['error'] = str(error)
        scored.append(record)
    result = summarize_docking(scored, len(rows), protein)
    result.update(docking_failure_count=sum(r['affinity'] is None for r in scored),
                  scoring='QuickVina' if qvina else 'provided positive affinity column',
                  rdkit_version=__import__('rdkit').__version__)
    return scored, result
