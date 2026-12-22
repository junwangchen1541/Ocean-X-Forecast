"""Run the OISST benchmark from a clean checkout with python -m oceanx."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .data import Ocean, prepare
from . import MODELS
from .metrics import (RESULTS, HORIZONS, METRICS, aggregate, cols,
                      csv_text, daily_stats, verify)


def show_board(split, metric, lead):
    with (RESULTS / 'scores.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['split'] == split and r['lead'] == lead]
    def order(row):
        if not row[metric]:
            return float('inf')
        return float(row[metric]) * (-1 if metric == 'acc' else 1)
    print(f'{split} | lead {lead} | {rows[0]["origins"]} origins | mean and sample SD')
    print('Model'.ljust(35) + ''.join(m.upper().rjust(20) for m in METRICS))
    for row in sorted(rows, key=order):
        values = []
        for m in METRICS:
            v = f'{float(row[m]):.6f}' if row[m] else 'n/a'
            if row[m + '_std']:
                v += f" ±{float(row[m + '_std']):.6f}"
            values.append(v.rjust(20))
        print(row['label'].ljust(35) + ''.join(values))


def evaluate(o, name, seed, work):
    import torch
    from .forecast import predictor
    folder = work / name / (str(seed) if seed else 'fixed')
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / 'validation.npz'
    if dest.exists() or (folder / 'validation.csv').exists():
        raise FileExistsError(f'Validation already exists in {folder}')
    ix = o.splits['val']
    predict, batch = predictor(o, name, seed, work)
    torch.manual_seed(50000 + (seed or 0))
    stats = []
    with torch.inference_mode():
        for j in torch.as_tensor(ix, device=o.device).split(batch):
            paths = predict(j)
            if paths.shape != (len(j), MODELS[name]['members'], 5, 180, 360):
                raise ValueError('Unexpected forecast shape')
            stats.append(daily_stats(paths, o.targets(j), o.w).cpu().numpy())
    values = np.concatenate(stats)
    table = aggregate(values)
    rows = [dict(model=name, seed=seed or '', origins=len(ix), lead=lead, **cols(scores))
            for lead, scores in zip(HORIZONS, table)]
    np.savez_compressed(dest, ix=ix, values=values)
    (folder / 'validation.csv').write_text(csv_text(rows), newline='\n')
    print(csv_text(rows), end='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('list', help='List benchmark model keys')
    sub.add_parser('verify', help='Recompute every archived score from daily statistics')
    board = sub.add_parser('board', help='Show a sorted scoreboard')
    board.add_argument('--split', choices=['val', 'test'], default='val')
    board.add_argument('--metric', choices=METRICS, default='rmse')
    board.add_argument('--lead', choices=HORIZONS, default='avg')
    prep = sub.add_parser('prepare', help='Read a 1-degree file or a folder of daily AVHRR files')
    prep.add_argument('source', type=Path)
    prep.add_argument('--data', type=Path, default=Path('data'))
    for cmd in ['train', 'evaluate']:
        p = sub.add_parser(cmd)
        p.add_argument('model', choices=[k for k, v in MODELS.items() if cmd == 'evaluate' or v['seeds']])
        p.add_argument('--seed', type=int, choices=(41, 73, 101))
        p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda' if cmd == 'train' else 'cpu')
        p.add_argument('--data', type=Path, default=Path('data'))
        p.add_argument('--work', type=Path, default=Path('work'))
    args = parser.parse_args()
    if args.action == 'list':
        for key, spec in MODELS.items():
            print(f"{key:<22}{spec['family']:<14}{spec['members']:>2}  {spec['label']}")
    elif args.action == 'board':
        show_board(args.split, args.metric, args.lead)
    elif args.action == 'verify':
        verify()
    elif args.action == 'prepare':
        prepare(args.source, args.data)
    else:
        import torch
        if MODELS[args.model]['seeds']:
            if args.seed is None:
                parser.error('Choose an explicit --seed for this model')
        elif args.seed is not None:
            parser.error('Fixed forecasts have no independent training seed')
        if args.device == 'cuda' and not torch.cuda.is_available():
            parser.error('No CUDA device detected. Use --device cpu for local checks.')
        if args.work.resolve().is_relative_to(RESULTS.resolve()):
            parser.error('Choose a work directory outside the archived results')
        torch.set_num_threads(8 if args.device == 'cpu' else 2)
        o = Ocean(args.data, args.device)
        if args.action == 'train':
            from .train import train
            train(o, args.model, args.seed, args.work)
        else:
            evaluate(o, args.model, args.seed, args.work)


if __name__ == '__main__':
    main()
