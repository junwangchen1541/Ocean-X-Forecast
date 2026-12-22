"""OISST v2.1 daily preprocessing. Only development data enter the model store."""
import hashlib
import json
from pathlib import Path
import numpy as np

LEADS = (1, 3, 7, 14, 30)
SPLITS = {'train': (1982, 2015), 'val': (2016, 2020), 'test': (2021, 2025)}
DATES = np.arange('1982-01-01', '2021-01-01', dtype='datetime64[D]')
SOURCE_SHA = '910667ca08064604b664ed73d308e3e7b01a176f560311fc9997ae12f9e1411e'


def origins(split):
    a, b = SPLITS[split]
    first = np.datetime64(f'{a}-01-01') - DATES[0]
    stop = np.datetime64(f'{b+1}-01-01') - DATES[0]
    return np.arange(int(first.astype(int)) + 27, int(stop.astype(int)) - 30)


def sha256(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def month_days(dates):
    bins = {str(d)[5:]: i for i, d in enumerate(np.arange('2001-01-01', '2002-01-01', dtype='datetime64[D]'))}
    return np.array([bins.get(str(d)[5:], 365) for d in dates])


def native_files(folder):
    """Read final daily AVHRR files, using the packed values, ordered by date."""
    import h5py
    files = {}
    for path in folder.rglob('oisst-avhrr-v02r01.*.nc'):
        day = path.name.split('.')[1]
        if len(day) != 8 or not day.isdigit() or 'preliminary' in path.name:
            continue
        if day in files:
            raise ValueError(f'Duplicate daily file for {day}')
        files[day] = path
    for i, date in enumerate(DATES):
        key = str(date).replace('-', '')
        if key not in files:
            raise FileNotFoundError(f'Missing final AVHRR file for {date}')
        with h5py.File(files[key], 'r') as f:
            s = f['sst']
            a = s[...].squeeze()
            np.testing.assert_allclose(f['lat'][:], np.arange(-89.875, 90, .25))
            np.testing.assert_allclose(f['lon'][:], np.arange(.125, 360, .25))
            x = a.astype('f4') * np.asarray(s.attrs['scale_factor']).item() + np.asarray(s.attrs.get('add_offset', 0)).item()
            ok = np.isfinite(x) & (a != np.asarray(s.attrs['_FillValue']).item())
            def total(v):
                return v.reshape(180, 4, 360, 4).sum((1, 3))
            count = total(ok)
            y = total(np.where(ok, x, 0)) / np.maximum(count, 1)
            yield i, y[None], (count > 0)[None]


def prepared_file(path):
    import h5py
    with h5py.File(path, 'r') as f:
        np.testing.assert_array_equal(f['time'][:len(DATES)].astype('datetime64[D]'), DATES)
        np.testing.assert_allclose(f['lat'][:], np.arange(-89.5, 90))
        np.testing.assert_allclose(f['lon'][:], np.arange(.5, 360))
        s = f['sst']
        for i in range(0, len(DATES), 180):
            x = s[i:min(i + 180, len(DATES))]
            yield i, x, np.isfinite(x) & (x != np.asarray(s.attrs['_FillValue']).item())


def prepare(src, dest):
    """Create a development-only cache. Never overwrite an existing data store."""
    src, dest = Path(src), Path(dest)
    dest.mkdir(exist_ok=True, parents=True)
    if any((dest / f).exists() for f in ('meta.npz', 'anomalies.npy', 'source.json')):
        raise FileExistsError('Use a new --data directory')
    if not src.exists():
        raise FileNotFoundError(src)
    digest = sha256(src) if src.is_file() else None
    mode = 'historical 1 degree file' if digest == SOURCE_SHA else 'independent reconstruction'
    print(mode, digest, flush=True)
    blocks = prepared_file(src) if src.is_file() else native_files(src)
    raw = np.lib.format.open_memmap(dest / 'sst.tmp', mode='w+', dtype='f4', shape=(len(DATES), 180, 360))
    mask = None
    for i, x, valid in blocks:
        if mask is None:
            mask = valid[0].copy()
            if mask.sum() != 45152:
                raise ValueError(f'Expected 45152 ocean points, got {mask.sum()}')
        if not (valid == mask).all():
            raise ValueError(f'Mask changed near {DATES[i]}')
        raw[i:i + len(x)] = np.where(valid, x, 0.)
    years = DATES.astype('datetime64[Y]').astype(int) + 1970
    doy = month_days(DATES)
    daily = np.zeros((365, 180, 360), 'f8')
    for yr in range(1982, 2016):
        idx = np.where((years == yr) & (doy < 365))[0]
        np.testing.assert_array_equal(doy[idx], np.arange(365))
        daily += raw[idx]
    daily /= 34
    pad = np.concatenate([daily[-7:], daily, daily[:7]])
    sums = np.cumsum(np.concatenate([np.zeros_like(daily[:1]), pad]), axis=0)
    smooth = (sums[15:] - sums[:-15]) / 15
    clim = np.concatenate([smooth, (smooth[58:59] + smooth[59:60]) * .5]).astype('f4')
    for k in range(0, len(DATES), 180):
        raw[k:k+180] -= clim[doy[k:k+180]]
    raw.flush()
    del raw
    area = mask * np.cos(np.deg2rad(np.arange(-89.5, 90)))[:, None]
    (dest / 'sst.tmp').rename(dest / 'anomalies.npy')
    np.savez(dest / 'meta.npz', dates=DATES, years=years, doy=doy, mask=mask, weights=area / area.sum())
    metadata = dict(mode=mode, sha256=digest, cache_sha256=sha256(dest / 'anomalies.npy'))
    (dest / 'source.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Ready', len(DATES), 'days,', mask.sum(), 'ocean points')


class Ocean:
    def __init__(self, folder, device='cpu'):
        import torch
        self.device = torch.device(device)
        folder = Path(folder)
        self.source_hash = sha256(folder / 'source.json')
        with np.load(folder / 'meta.npz') as m:
            self.years, self.dates = m['years'], m['dates']
            np.testing.assert_array_equal(self.dates, DATES)
            self.doy = torch.as_tensor(m['doy'], device=device)
            self.mask = torch.as_tensor(m['mask'], device=device).float()
            self.w = torch.as_tensor(m['weights'], device=device).float()
        self.splits = {s: origins(s) for s in ('train', 'val')}
        raw = np.load(folder / 'anomalies.npy', mmap_mode='c')
        if raw.shape != (len(DATES), 180, 360):
            raise ValueError('Expected a development-only anomaly store')
        self.sst = torch.as_tensor(raw, device=device)
        self.leads = torch.tensor(LEADS, device=device)

    def targets(self, j):
        return self.sst[j[:, None] + self.leads]
