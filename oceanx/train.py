"""Validation-only training, with independent EMA, checkpoints and stopping per stage."""
import copy
import json
from pathlib import Path
import numpy as np
import torch
from .data import sha256
from .forecast import MICRO, amp, build, checkpoint, ensemble, history, training_bound
from . import MODELS
from .metrics import ROOT, crps_score

P = json.loads((ROOT / 'models/protocol.json').read_text())


def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def future(o, j):
    return o.sst[j[:, None] + torch.arange(1, 31, device=j.device)]


def split_indices(o, phase, generative):
    train = o.splits['train']
    if phase == 'forecast':
        monitor = o.splits['val'][::43 if generative else P['check_stride']]
    else:
        monitor = train[o.years[train-27] == 2015][::5]
        train = train[o.years[train+30] < 2015]
    if train[-1]+30 >= monitor[0]-27 or monitor[-1]+30 >= len(o.years):
        raise ValueError('Overlapping or incomplete forecast windows')
    return [torch.as_tensor(v, device=o.device) for v in (train, monitor)]


def step_loss(net, name, phase, o, j, step):
    h = history(o, j)
    if MODELS[name]['family'] == 'diffusion':
        with amp(o.device):
            return net.loss(h, future(o, j), o.mask, o.w, phase)
    scale = h.new_tensor(P['lead_scale'])[None, :, None, None]
    if name == 'predrnnv2':
        return net.training_loss(h, o.mask, o.w, future(o, j), scale, step)
    err = (net(h, o.mask).index_select(1, o.leads-1) - o.targets(j)) / scale
    return (err.square() * o.w).sum((-2, -1)).mean()


@torch.no_grad()
def objective(net, name, phase, o, indices):
    if MODELS[name]['family'] == 'neural':
        squared = []
        for j in indices.split(MICRO.get(name, 8)):
            pred = net(history(o, j), o.mask).index_select(1, o.leads-1)
            squared.append(((pred - o.targets(j)).square() * o.w).sum((-1, -2)))
        return float(np.mean(torch.cat(squared).mean(0).sqrt().tolist()))
    with torch.random.fork_rng(devices=[torch.cuda.current_device()] if indices.is_cuda else []):
        torch.manual_seed(10911)
        vals = []
        for j in indices.split(2 if phase == 'forecast' else 8):
            if phase == 'forecast':
                paths = ensemble(net, history(o, j), o.mask, 4, chunk=4)
                vals.append(crps_score(paths, o.targets(j), o.w))
            else:
                vals.append(step_loss(net, name, phase, o, j, 0).reshape(1))
        return torch.cat(vals).mean().item()


def stage(net, name, seed, phase, o, root):
    directory = checkpoint(root, name, seed, phase)
    directory.mkdir(parents=True, exist_ok=True)
    best_file, state_file, log_file = [directory / s for s in ('best.pt', 'last.resume', 'fit.json')]
    gen = MODELS[name]['family'] == 'diffusion'
    micro = 4 if gen else MICRO.get(name, P['batch'])
    config = dict(model=name, seed=seed, stage=phase, micro=micro, protocol=P,
                  source_hash=o.source_hash, device=str(o.device), torch=str(torch.__version__))
    if log_file.exists():
        previous = json.loads(log_file.read_text())
        if previous.get('config') != config or sha256(best_file) != previous['sha256']:
            raise ValueError(f'Incompatible files in {directory}. Choose a new work directory.')
        net.load_state_dict(torch.load(best_file, map_location=o.device, weights_only=True))
        return
    train, monitor = split_indices(o, phase, gen)
    if gen:
        torch.manual_seed(seed + 1000 * int(phase == 'forecast'))
    part = net.set_phase(phase) if gen else net
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    ema = getattr(avg, 'net' if phase == 'forecast' else phase) if gen else avg
    opt = torch.optim.AdamW(part.parameters(), lr=P['lr'], weight_decay=P['weight_decay'], fused=False)
    i = stale = best_step = 0
    best = plateau = float('inf')
    log = []
    if state_file.exists():
        st = torch.load(state_file, map_location='cpu', weights_only=True)
        if st['config'] != config:
            raise ValueError(f'Resume protocol changed in {directory}')
        net.load_state_dict(st['model'])
        avg.load_state_dict(st['ema'])
        opt.load_state_dict(st['opt'])
        i, stale, best_step, best, plateau, log = st['status']
        torch.set_rng_state(st['rng'])
        if train.is_cuda:
            torch.cuda.set_rng_state(st['cuda_rng'])
        del st
    elif best_file.exists():
        raise FileExistsError(best_file)
    running = torch.zeros((), device=o.device)
    while i < P['min_steps'] or stale < P['patience']:
        i += 1
        if i <= P['warmup']:
            opt.param_groups[0]['lr'] = P['lr'] * (.1 + .9*i/P['warmup'])
        batch = train[torch.randint(len(train), (P['batch'],), device=o.device)]
        opt.zero_grad(set_to_none=True)
        for j in batch.split(micro):
            loss = step_loss(net, name, phase, o, j, i) * (len(j) / len(batch))
            loss.backward()
            running.add_(loss.detach())
        torch.nn.utils.clip_grad_norm_(part.parameters(), P['clip'], error_if_nonfinite=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(part.parameters()), max(P['ema'], 1/i))
            if not gen:
                for src, dst in zip(net.buffers(), avg.buffers()):
                    dst.copy_(src)
        if i % P['interval']:
            continue
        score = objective(avg, name, phase, o, monitor)
        if not np.isfinite([score, running.item()]).all():
            raise FloatingPointError(f'{name} at step {i}')
        if score < best:
            best, best_step = score, i
            save(avg.state_dict(), best_file)
        if score < plateau - P['min_delta']:
            plateau, stale = score, 0
        else:
            stale += 1
        lr = opt.param_groups[0]['lr']
        if stale and stale % P['lr_patience'] == 0:
            opt.param_groups[0]['lr'] = max(lr * P['lr_factor'], 1e-5)
        log.append(dict(step=i, objective=score, loss=running.item()/P['interval'], lr=lr, stale=stale))
        running.zero_()
        print(name, seed, phase, log[-1], flush=True)
        save(dict(config=config, model=net.state_dict(), ema=avg.state_dict(), opt=opt.state_dict(),
                  status=(i, stale, best_step, best, plateau, log), rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state() if train.is_cuda else None), state_file)
    save(net.state_dict(), directory / 'last.pt')
    save(avg.state_dict(), directory / 'last_ema.pt')
    report = dict(config=config, model=name, seed=seed, selected_step=best_step, stop_step=i,
                  sha256=sha256(best_file), history=log)
    tmp = log_file.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    tmp.replace(log_file)
    net.load_state_dict(torch.load(best_file, map_location=o.device, weights_only=True))


def train(o, name, seed, root):
    if seed not in MODELS[name]['seeds']:
        raise ValueError('Training requires a trainable model and a registered seed')
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = MODELS[name]['family'] == 'diffusion'
    net = build(name, None if gen else training_bound(o)).to(o.device)
    for phase in net.phases() if gen else ['forecast']:
        stage(net, name, seed, phase, o, root)
        if phase == 'codec':
            tr = o.splits['train']
            tr = torch.as_tensor(tr[o.years[tr+30] < 2015][::23], device=o.device)
            net.normalize_latent((future(o, j) for j in tr.split(8)), o.w)
