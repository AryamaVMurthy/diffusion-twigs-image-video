"""Validity and stability metrics with explicit denominators and no predictor reuse."""
from rdkit import Chem


def molecular_metrics(molecules, training_molecules=None):
    from datasets.datasets_config import get_dataset_info
    from evaluation.stability import check_stability, check_2D_stability
    info = get_dataset_info('qm9_second_half')
    stable_atoms, stable_mols, atoms = 0, 0, 0
    stable_2d_atoms, stable_2d_mols = 0, 0
    valid, smiles, complete = [], [], 0
    spatial_valid, spatial_smiles, spatial_complete = [], [], 0
    full_smiles = {'2d': set(), '3d': set()}

    def largest_valid(mol):
        Chem.SanitizeMol(mol)
        fragments = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        largest = max(fragments, key=lambda m: m.GetNumAtoms())
        canonical = Chem.MolToSmiles(Chem.RemoveHs(largest), isomericSmiles=False)
        full = Chem.MolToSmiles(Chem.RemoveHs(mol), isomericSmiles=False)
        return largest, canonical, len(fragments) == 1, full

    for pos, types, edges, charges in molecules:
        sm, sa, n, spatial = check_stability(pos, types, info)
        stable_atoms += sa
        stable_mols += sm
        atoms += n
        sm2, sa2, _, mol = check_2D_stability(pos, types, charges, edges, info)
        stable_2d_atoms += sa2
        stable_2d_mols += sm2
        try:
            largest, canonical, connected, full = largest_valid(spatial)
            full_smiles['3d'].add(full)
            spatial_valid.append(largest)
            spatial_smiles.append(canonical)
            spatial_complete += connected
        except (ValueError, RuntimeError):
            pass
        try:
            # Report largest-fragment validity separately from completeness.
            largest, canonical, connected, full = largest_valid(mol)
            full_smiles['2d'].add(full)
            complete += connected
            smiles.append(canonical)
            valid.append(largest)
        except (ValueError, RuntimeError):
            continue
    total = max(len(molecules), 1)
    report = {'atom_stability_3d': stable_atoms / max(atoms, 1),
              'molecule_stability_3d': stable_mols / total,
              'atom_stability_2d': stable_2d_atoms / max(atoms, 1),
              'molecule_stability_2d': stable_2d_mols / total,
              'validity_3d': len(spatial_valid) / total,
              'connected_valid_fraction_3d': spatial_complete / total,
              'uniqueness_among_valid_3d': len(set(spatial_smiles)) / max(len(spatial_smiles), 1),
              'validity_2d': len(valid) / total, 'connected_valid_fraction': complete / total,
              'uniqueness_among_valid': len(set(smiles)) / max(len(smiles), 1)}
    if training_molecules is not None:
        from rdkit import rdBase
        training_smiles, invalid = set(), 0
        for reference in training_molecules:
            try:
                with rdBase.BlockLogs():
                    reference = Chem.Mol(reference)
                    Chem.SanitizeMol(reference)
                    canonical = Chem.MolToSmiles(Chem.RemoveHs(reference), isomericSmiles=False)
                training_smiles.add(canonical)
            except (ValueError, RuntimeError):
                invalid += 1
        report['invalid_reference_molecules'] = invalid
        report['novelty_reference_unique_count'] = len(training_smiles)
        report['novelty_among_unique_valid'] = (len(set(smiles) - training_smiles) / max(len(set(smiles)), 1)) if training_smiles else None
    return report, valid, spatial_valid, {k: sorted(v) for k, v in full_smiles.items()}
