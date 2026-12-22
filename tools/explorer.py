"""Build a portable offline dashboard and the full Markdown score tables."""
import csv
import json
from pathlib import Path
from oceanx.metrics import RESULTS, ROOT, ARCHIVE, METRICS, HORIZONS, verify


def build():
    verify()
    data = [ARCHIVE]
    for name in ('scores', 'runs'):
        with (RESULTS / (name + '.csv')).open() as f:
            data.append(list(csv.DictReader(f)))
    template = Path(__file__).with_name('explorer.html').read_text(encoding='utf8')
    page = template.replace('__DATA__', json.dumps(data, separators=(',', ':')).replace('<', r'\u003c'))
    (ROOT / 'docs/index.html').write_text(page, encoding='utf8', newline='\n')
    for split, title in [('val', 'Validation · 2016–2020'), ('test', 'Frozen test · 2021–2025')]:
        lines = ['# ' + title, '', ' · '.join(f'[Day {d}](#day-{d})' for d in HORIZONS[1:]), '',
                 'Sorted by RMSE. Bold denotes the best mean per column. Mean ± sample SD is shown for three independent seeds. '
                 'The other rows represent one fixed forecast. RMSE, MAE and CRPS are in °C. Climatology has undefined ACC.', '',
                 '[Protocol](protocol.md) · [Per-seed scores](../results/runs.csv) · [All scores](../results/scores.csv)', '']
        for lead in HORIZONS:
            rows = sorted((r for r in data[1] if r['lead'] == lead and r['split'] == split), key=lambda r: float(r['rmse']))
            best = {m: (max if m == 'acc' else min)(float(r[m]) for r in rows if r[m]) for m in METRICS}
            lines += ['## '+('Five-lead mean' if lead == 'avg' else 'Day ' + lead), '',
                      '| Model | Members | RMSE ↓ | MAE ↓ | ACC ↑ | CRPS ↓ |', '|---|---:|---:|---:|---:|---:|']
            for r in rows:
                columns = [r['label'], r['members']]
                for m in METRICS:
                    v = f"{float(r[m]):.6f}" if r[m] else '—'
                    if r[m] and float(r[m]) == best[m]:
                        v = '**' + v + '**'
                    if r[m+'_std']:
                        v += f" ± {float(r[m+'_std']):.6f}"
                    columns.append(v)
                lines.append('| '+' | '.join(columns)+' |')
            lines.append('')
        (ROOT / f'docs/{split}.md').write_text('\n'.join(lines), encoding='utf8', newline='\n')


if __name__ == '__main__':
    build()
