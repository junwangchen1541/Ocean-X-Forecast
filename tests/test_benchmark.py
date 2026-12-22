"""Run with python -m unittest discover -s tests. No data, weights or GPU required."""
import csv
import unittest
import numpy as np
from oceanx.data import DATES, SPLITS, origins, month_days
from oceanx.metrics import RESULTS, ARCHIVE, aggregate, verify


class EvidenceTests(unittest.TestCase):
    def test_calendar(self):
        for split, n in zip(('train', 'val', 'test'), (12361, 1770, 1769)):
            idx = origins(split)
            self.assertEqual(len(idx), n)
            a, b = SPLITS[split]
            self.assertEqual(str(DATES[0] + idx[0] - 27), f'{a}-01-01')
            self.assertEqual(str(DATES[0] + idx[-1] + 30), f'{b}-12-31')
        self.assertEqual(len(DATES), origins('val')[-1]+31)
        self.assertEqual(month_days(['2020-02-28', '2020-02-29', '2020-03-01']).tolist(), [58, 365, 59])

    def test_archive(self):
        verify()
        self.assertEqual(len(ARCHIVE), 21)
        self.assertEqual(sum(len(m['seeds']) for m in ARCHIVE.values()), 42)
        with (RESULTS / 'training.csv').open() as f:
            training = list(csv.DictReader(f))
        self.assertEqual(len(training), 48)
        with (RESULTS / 'curves.csv').open() as f:
            curves = list(csv.DictReader(f))
        for item in training:
            points = [r for r in curves if all(r[k] == item[k] for k in ('model', 'seed', 'stage'))]
            self.assertEqual(min(points, key=lambda x: float(x['objective']))['step'], item['selected_step'])
            self.assertEqual(points[-1]['step'], item['stop_step'])

    def test_rmse_order_and_zero_acc(self):
        x = np.zeros((2, 5, 6))
        x[1, :, 0] = 2 * np.arange(1, 6)**2
        scores = aggregate(x)
        self.assertEqual(scores[0, 0], 3)
        self.assertTrue(np.isnan(scores[:, 2]).all())


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'Torch required for model checks')
class ForecastTests(unittest.TestCase):
    def test_ensemble_crps(self):
        from oceanx.metrics import crps_score
        torch.manual_seed(42)
        x = torch.randn(2, 7, 5, 4, 6)
        y = torch.randn(2, 5, 4, 6)
        area = torch.rand(4, 6)
        area[0] = 0
        area /= area.sum()
        expected = (x-y[:, None]).abs().mean(1) - .5*(x[:, :, None]-x[:, None, :]).abs().mean((1, 2))
        torch.testing.assert_close(crps_score(x, y, area), (expected*area).sum((-1, -2)))
        torch.testing.assert_close(crps_score(x[:, :1], y, area), ((x[:, 0]-y).abs()*area).sum((-1, -2)))

    def test_factories(self):
        from oceanx.forecast import build
        from models.other_references import MEMBERS
        for name, spec in ARCHIVE.items():
            if name in MEMBERS:
                self.assertEqual(MEMBERS[name], spec['members'])
            if spec['seeds']:
                with self.subTest(model=name):
                    net = build(name, 8.)
                    self.assertTrue(any(p.requires_grad for p in net.parameters()))
                    if name in ('predrnnv2', 'earthformer'):
                        self.assertEqual(net.name, name+'_sst')

    def test_training_calendar_and_clim24(self):
        from oceanx.train import split_indices
        from models.other_references.statistics import seasonal_indices
        from types import SimpleNamespace
        years = DATES.astype('datetime64[Y]').astype(int)+1970
        o = SimpleNamespace(splits={k: origins(k) for k in ['train', 'val']}, years=years, device='cpu')
        for phase in ['codec', 'bridge', 'forecast']:
            tr, va = split_indices(o, phase, True)
            self.assertLess(tr[-1].item()+30, va[0].item()-27)
        mask = years <= 2015
        calendar = seasonal_indices(years[mask], month_days(DATES[mask]))
        self.assertEqual(calendar.shape, (366, 24))
        self.assertLess(calendar.max()+30, mask.sum())


if __name__ == '__main__':
    unittest.main()
