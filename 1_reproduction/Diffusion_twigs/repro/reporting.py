"""Aggregate property MAEs across independent training seeds."""
from collections import defaultdict
import json
import statistics


def summarize(paths):
    groups = defaultdict(lambda: defaultdict(dict))
    for path in paths:
        value = json.loads(path.read_text())
        if value.get('synthetic_training'):
            continue
        if value.get('property_mae') and (not value.get('comparison_signature') or not value.get('evaluation_signature')):
            raise ValueError(f'legacy report lacks comparison/evaluation signatures; rerun sampling: {path}')
        key = (value.get('task'), value.get('variant'), value.get('profile'),
               tuple(value.get('properties', [])), value.get('step'), value.get('num_samples'),
               value.get('loop_guidance'), value.get('comparison_signature'), value.get('evaluation_signature'))
        for prop, error in value.get('property_mae', {}).items():
            if error is not None:
                sample_key = (value['training_seed'], value['seed'])
                if sample_key in groups[key][prop]:
                    raise ValueError(f'duplicate training/sampling seed report for {key}: {path}')
                groups[key][prop][sample_key] = float(error)
    rows = []
    for key, properties in groups.items():
        for prop, values in properties.items():
            by_seed = defaultdict(list)
            for (training_seed, sampling_seed), error in values.items():
                by_seed[training_seed].append(error)
            estimates = [statistics.mean(errors) for errors in by_seed.values()]
            rows.append(dict(task=key[0],variant=key[1],profile=key[2],properties=' '.join(key[3]),
                step=key[4],samples=key[5],loop_guidance=key[6],comparison_signature=key[7],evaluation_signature=key[8],
                property=prop,training_seeds=len(estimates),sampling_runs=len(values),
                mean=statistics.mean(estimates),std=statistics.stdev(estimates) if len(estimates)>1 else None))
    return rows
