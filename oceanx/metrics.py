"""Point, ensemble and archive scoring. All reductions are over ocean area."""
import csv
import io
import json
from pathlib import Path
import numpy as np
from .data import LEADS, origins, sha256

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
ARCHIVE = json.loads((ROOT / 'models/registry.json').read_text(encoding='utf8'))
METRICS = ('rmse', 'mae', 'acc', 'crps')
HORIZONS = ('avg', *map(str, LEADS))


def crps_score(members, y, w):
    """Exact empirical CRPS with a sorted-member reduction."""
    import torch
    m = members.size(1)
    k = (2 * torch.arange(m, device=y.device) + 1 - m).float().view(1, -1, 1, 1, 1) / m
    first = (members - y[:, None]).abs().mean(1)
    spread = (members.sort(dim=1).values * k).mean(1)
    return ((first - spread) * w).sum((-1, -2))


def daily_stats(members, y, w):
    import torch
    if members.ndim != 5 or members[:, 0].shape != y.shape or w.shape != y.shape[-2:]:
        raise ValueError('Expected [batch, member, lead, latitude, longitude] and matching targets')
    p = members.mean(1)
    e = p - y
    fields = [(v * w).sum((-2, -1)) for v in (e.square(), e.abs(), p * y, p.square(), y.square())]
    return torch.stack([*fields, crps_score(members, y, w)], -1)


def aggregate(values):
    """Six daily sums -> [mean over leads, D1, D3, D7, D14, D30] x four scores."""
    if values.shape[1:] != (5, 6) or not np.isfinite(values).all():
        raise ValueError('Non-finite values or incorrect shape')
    mse, mae, xy, xx, yy, crps = values.mean(axis=0, dtype='f8').T
    norm = np.sqrt(xx * yy)
    acc = np.divide(xy, norm, where=norm > 0, out=np.full_like(norm, np.nan))
    table = np.column_stack([np.sqrt(mse), mae, acc, crps])
    return np.vstack([table.mean(axis=0), table])


def csv_text(rows):
    doc = io.StringIO()
    writer = csv.DictWriter(doc, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return doc.getvalue()


def cols(array, suffix=''):
    return {metric + suffix: (format(v, '.12f') if np.isfinite(v) else '') for metric, v in zip(METRICS, array)}


def recompute():
    with (RESULTS / 'manifest.csv').open() as f:
        manifest = list(csv.DictReader(f))
    remaining = {(r['split'], r['model'], r['seed']): r for r in manifest}
    if len(remaining) != len(manifest):
        raise ValueError('Duplicate archive record')
    runs, scores = [], []
    for split in ('val', 'test'):
        ix = origins(split)
        for name, spec in ARCHIVE.items():
            common = dict(split=split, model=name, label=spec['label'], members=spec['members'], origins=len(ix))
            stack = []
            for seed in spec['seeds'] or ['']:
                row = remaining.pop((split, name, str(seed)))
                path = RESULTS / row['file']
                if (sha256(path) != row['sha256'] or int(row['members']) != spec['members'] or
                        int(row['origins']) != len(ix)):
                    raise ValueError(f'Archive mismatch for {path.name}')
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z['ix'], ix)
                    a = z['values']
                    if len(a) != len(ix):
                        raise ValueError('Truncated series')
                    if spec['members'] == 1:
                        np.testing.assert_array_equal(a[..., 1], a[..., 5])
                table = aggregate(a)
                if not (np.isnan(table[:, 2]) == (name == 'climatology')).all():
                    raise ValueError(f'Unexpected ACC in {path.name}')
                stack.append(table)
                for lead, sample in zip(HORIZONS, table):
                    runs.append(dict(**common, seed=seed, lead=lead, **cols(sample)))
            avg = np.mean(stack, axis=0)
            std = np.std(stack, axis=0, ddof=1) if len(stack) > 1 else np.full_like(avg, np.nan)
            for lead, mu, sd in zip(HORIZONS, avg, std):
                scores.append(dict(**common, runs=len(stack), lead=lead, **cols(mu), **cols(sd, '_std')))
    if remaining:
        raise ValueError(f'Unexpected runs: {list(remaining)}')
    return runs, scores


def verify(write=False):
    runs, scores = recompute()
    for name, rows in [('runs', runs), ('scores', scores)]:
        path = RESULTS / f'{name}.csv'
        text = csv_text(rows)
        if write:
            path.write_text(text, newline='\n')
        else:
            with path.open() as f:
                stored = list(csv.DictReader(f))
            if len(stored) != len(rows):
                raise ValueError(f'Unexpected row count in {path}')
            for a, b in zip(stored, rows):
                for k, v in b.items():
                    if a[k] == str(v):
                        continue
                    if k.split('_')[0] not in METRICS or not a[k] or not v or abs(float(a[k])-float(v)) > 2e-12 or not np.isfinite(float(a[k])):
                        raise ValueError(f"{path.name} {a['model']} {k} mismatch")
    print(f'{len(ARCHIVE)} baselines | {len(runs)//6} records | {len(runs)} run rows | {len(scores)} summary rows')
