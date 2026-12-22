"""OISST factories and forecast functions. Every predictor returns [B,M,5,H,W]."""
import json
from pathlib import Path
import torch
from models.extra_observers import Extra, training_key
from models.observer_baselines import Observer, NAMES, training_bound
from models.other_references.models import Forecast
from models.other_references.statistics import fit as fit_stat
from . import MODELS
from .data import sha256

MICRO = {'simvp': 2, 'tau': 2, 'earthformer': 4}


def build(name, bound=None):
    family = MODELS[name]['family']
    if family == 'diffusion':
        return Forecast(name)
    if family != 'neural':
        raise ValueError('Use predictor() for statistical methods and ensembles')
    if name in NAMES:
        return Observer(name, bound)
    model = Extra(training_key(name), bound)
    if name == 'predrnnv2':
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    if name == 'simvp':
        # TAU used contiguous convolution weights in the archived runs.
        torch.nn.utils.convert_conv2d_weight_memory_format(model, torch.channels_last)
    return model


def history(o, j):
    return o.sst[j[:, None] + torch.arange(-27, 1, device=j.device)]


def amp(device):
    enabled = torch.device(device).type == 'cuda' and torch.cuda.is_bf16_supported()
    return torch.autocast('cuda', enabled=enabled, dtype=torch.bfloat16)


@torch.no_grad()
def ensemble(net, h, mask, members, chunk=8):
    values = []
    with amp(h.device):
        for i in range(0, members, chunk):
            n = min(chunk, members-i)
            y = net.sample(h.repeat_interleave(n, dim=0), mask, scored_only=True)
            values.append(y.unflatten(0, (len(h), n)))
    return torch.cat(values, dim=1)


def checkpoint(root, name, seed, phase='forecast'):
    return Path(root) / name / str(seed) / phase


def load_net(o, name, seed, root, bound):
    if seed not in MODELS[name]['seeds']:
        raise ValueError(f'Unsupported seed {seed} for {name}')
    path = checkpoint(root, name, seed)
    info = json.loads((path / 'fit.json').read_text())
    if (info['model'], info['seed'], info['sha256']) != (name, seed, sha256(path / 'best.pt')):
        raise ValueError(f'Invalid checkpoint for {name} {seed}')
    model = build(name, bound)
    model.load_state_dict(torch.load(path / 'best.pt', map_location='cpu', weights_only=True))
    if bound is not None and abs(float(model.bound) - bound) > 1e-5:
        raise ValueError('Weight and training data scales differ')
    return model.to(o.device).eval().requires_grad_(False)


def predictor(o, name, seed, root):
    spec = MODELS[name]
    if name in ('climatology', 'anomaly_persistence'):
        def basic(j):
            v = o.sst[j, None, None].expand(-1, 1, 5, -1, -1)
            return torch.zeros_like(v) if name == 'climatology' else v
        return basic, 16
    if spec['family'] == 'statistical':
        return fit_stat(name, o), 2 if name == 'clim24' else 8
    if spec['family'] == 'diffusion':
        net = load_net(o, name, seed, root, None)
        return lambda j: ensemble(net, history(o, j), o.mask, spec['members']), 2
    bound = training_bound(o)
    pairs = [('ffno', s) for s in MODELS['ffno']['seeds']] if name == 'deep' else [(name, seed)]
    nets = [load_net(o, k, s, root, bound) for k, s in pairs]

    def predict(j):
        h = history(o, j)
        return torch.stack([net(h, o.mask).index_select(1, o.leads-1) for net in nets], 1)
    return predict, 4 if name == 'deep' else MICRO.get(name, 8)
