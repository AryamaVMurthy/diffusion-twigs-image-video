"""Collect caching sweep results, emit ::orx:: rows, and pick configurations to confirm.

Usage:
  cache_report.py <out_dir> screen|confirm   -> print a table and emit ::orx:: rows
  cache_report.py <out_dir> pick             -> print "tag:flags" lines for the configs to confirm
"""

import json
import sys
from pathlib import Path

BASELINE = {'screen': 'screen_baseline', 'confirm': 'confirm_baseline'}


def load(out: Path, prefix: str):
    rows = {}
    for path in sorted(out.glob(f'{prefix}*/sample_metrics.json')):
        with path.open() as stream:
            rows[path.parent.name] = json.load(stream)
    return rows


def describe(report):
    cache = report.get('cache')
    if not cache:
        return 'no cache', 1.0
    return (f"D={cache['interval']} order={cache['order']} {cache['scheme']}",
            1.0 / max(cache['block_eval_fraction'], 1e-9))


def emit(rows, baseline_tag):
    base = rows.get(baseline_tag)
    base_t = base['sampling_seconds'] if base else None
    base_mae = base['property_mae'] if base else None
    print(f"{'config':<26}{'desc':<26}{'sec':>8}{'speedup':>9}"
          f"{'MAE alpha':>11}{'MAE mu':>9}{'valid3D':>9}")
    for tag, report in sorted(rows.items(), key=lambda kv: kv[1]['sampling_seconds']):
        desc, ideal = describe(report)
        secs = report['sampling_seconds']
        speed = base_t / secs if base_t else float('nan')
        mae = report.get('property_mae', {})
        d_alpha = (mae.get('alpha', 0) - base_mae['alpha']) if base_mae and mae else float('nan')
        print(f'{tag:<26}{desc:<26}{secs:>8.0f}{speed:>9.2f}'
              f"{mae.get('alpha', float('nan')):>11.3f}{mae.get('mu', float('nan')):>9.3f}"
              f"{report.get('validity_3d', float('nan')):>9.3f}")
        print('::orx:: ' + json.dumps({'row': 'configs', 'm': {
            'config': tag, 'desc': desc, 'seconds': round(secs, 1),
            'speedup': round(speed, 3) if base_t else None,
            'ideal_speedup': round(ideal, 2),
            'mae_alpha': mae.get('alpha'), 'mae_mu': mae.get('mu'),
            'delta_mae_alpha': round(d_alpha, 4) if base_mae and mae else None,
            'validity_3d': report.get('validity_3d'),
            'mol_stability_3d': report.get('molecule_stability_3d'),
        }}))
    return base


def main():
    out, mode = Path(sys.argv[1]), sys.argv[2]
    if mode == 'pick':
        rows = load(out, 'screen')
        base = rows.get(BASELINE['screen'])
        if not base:
            raise SystemExit('screen baseline missing; cannot pick configurations')
        budget = base['property_mae']['alpha'] * 1.10   # accept up to 10% worse MAE on alpha
        scored = []
        for tag, report in rows.items():
            if tag == BASELINE['screen'] or not report.get('cache'):
                continue
            mae = report.get('property_mae', {}).get('alpha')
            if mae is None or mae > budget:
                continue
            scored.append((base['sampling_seconds'] / report['sampling_seconds'], tag, report))
        scored.sort(reverse=True)
        for _, tag, report in scored[:3]:
            cache = report['cache']
            flags = (f"--cache-interval {cache['interval']} --cache-order {cache['order']} "
                     f"--cache-scheme {cache['scheme']}")
            print(f"{tag.replace('screen_', '')}:{flags}")
        if not scored:
            print('# no configuration stayed within the MAE budget', file=sys.stderr)
        return

    rows = load(out, mode)
    base = emit(rows, BASELINE[mode])
    if mode == 'confirm' and base:
        best = None
        for tag, report in rows.items():
            if tag == BASELINE['confirm'] or not report.get('cache'):
                continue
            speed = base['sampling_seconds'] / report['sampling_seconds']
            if best is None or speed > best[0]:
                best = (speed, tag, report)
        if best:
            speed, tag, report = best
            print('::orx:: ' + json.dumps({'step': 1, 'of': 1, 'm': {
                'best_speedup': round(speed, 3),
                'best_mae_alpha': report['property_mae']['alpha'],
                'best_mae_mu': report['property_mae']['mu'],
                'baseline_mae_alpha': base['property_mae']['alpha'],
                'baseline_mae_mu': base['property_mae']['mu'],
                'baseline_seconds': round(base['sampling_seconds'], 1),
            }}))
            print(f'BEST {tag}: {speed:.2f}x at MAE alpha '
                  f"{report['property_mae']['alpha']:.3f} vs baseline "
                  f"{base['property_mae']['alpha']:.3f}", flush=True)


if __name__ == '__main__':
    main()
