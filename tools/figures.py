"""Regenerate the benchmark figures. Only --case needs SST and FFNO weights."""
import argparse
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from oceanx.metrics import RESULTS, ROOT, ARCHIVE, METRICS
from oceanx.data import LEADS

ASSETS = ROOT/'assets'
INK = '#102d44'
SUB = '#46657a'
BLUE = '#255eac'
TEAL = '#007c72'
ORANGE = '#c54c27'
GRAY = '#6b7183'
FAMILY = {'statistical': GRAY, 'neural': BLUE, 'ensemble': '#8a479c', 'diffusion': TEAL}
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': INK,
                     'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.spines.bottom': False, 'xtick.major.size': 0, 'ytick.major.size': 0})


def data(split):
    with (RESULTS/'scores.csv').open() as f:
        return {(r['model'], r['lead']): r for r in csv.DictReader(f) if r['split'] == split}


def header(fig, title, eyebrow, description, x=.046):
    fig.text(x, .943, eyebrow, color=TEAL, weight='bold', fontsize=11)
    fig.text(x, .87, title, weight='bold', fontsize=23)
    fig.text(x, .815, description, fontsize=12, color=SUB)


def leads():
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))
    header(fig, 'Forecast error across five lead times', 'OCEAN-X-FORECAST     /     OISST v2.1     /     01',
           'Frozen test  ·  2021–2025  ·  1,769 forecast origins  ·  Lower is better')
    fig.subplots_adjust(top=.69, bottom=.225, left=.085, right=.96, wspace=.25)
    table = data('test')
    for ax, metric in zip(axes, ['rmse', 'crps']):
        for key, color, marker in [('anomaly_persistence', GRAY, 'o'), ('fno', BLUE, 's'),
                                   ('latent', ORANGE, '^'), ('residual', TEAL, 'D')]:
            v = np.array([float(table[key, str(k)][metric]) for k in LEADS])
            sd = np.array([float(table[key, str(k)][metric+'_std'] or 0) for k in LEADS])
            ax.fill_between(LEADS, v-sd, v+sd, color=color, alpha=.15)
            ax.plot(LEADS, v, marker=marker, color=color, lw=2.1, ms=6, label=ARCHIVE[key]['label'],
                    markeredgewidth=.8, markeredgecolor='white')
        ax.set_title(metric.upper()+'  (°C)', loc='left', color=INK, fontsize=13, weight='bold', pad=10)
        ax.set_xticks(LEADS, [f'D{k}' for k in LEADS])
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, 31)
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dbe4e9', linewidth=.85)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=4, bbox_to_anchor=(.5, .066),
               frameon=False, columnspacing=2.1, fontsize=10.5)
    fig.text(.5, .03, 'Shading shows ±1 sample SD across independent training seeds where available.',
             ha='center', color=SUB, fontsize=10)
    fig.savefig(ASSETS/'lead-times.png', dpi=155)
    plt.close(fig)


def board(split):
    table = data(split)
    names = sorted(ARCHIVE, key=lambda n: float(table[n, 'avg']['rmse']))
    fig, ax = plt.subplots(figsize=(13.2, 10.7))
    fig.subplots_adjust(top=.808, bottom=.068, left=.038, right=.965)
    fig.text(.046, .963, 'OCEAN-X-FORECAST     /     OISST v2.1     /     02', color=TEAL, weight='bold')
    title = 'Frozen test   ·   2021–2025' if split == 'test' else 'Validation   ·   2016–2020'
    fig.text(.046, .92, title, fontsize=23, weight='bold')
    fig.text(.046, .885, 'Scores averaged over days 1, 3, 7, 14 and 30. Darker cells indicate better ranks in each column.', color=SUB)
    ax.set_xlim(0, 13)
    ax.set_ylim(21, -.85)
    ax.axis('off')
    ax.text(.18, -.35, 'Model', weight='bold')
    ax.text(4.23, -.35, 'Members', weight='bold', ha='center', fontsize=10)
    for i, name in enumerate(names):
        ax.add_patch(plt.Rectangle((.02, i+.12), .055, .76, color=FAMILY[ARCHIVE[name]['family']]))
        ax.text(.18, i+.5, ARCHIVE[name]['label'], va='center', fontsize=10.5)
        ax.text(4.23, i+.5, str(ARCHIVE[name]['members']), ha='center', va='center')
    palette = LinearSegmentedColormap.from_list('rank', ['#eaf4f6', '#8bd4cc', '#096467'])
    for k, metric in enumerate(METRICS):
        x = 4.91 + k*2.02
        ax.text(x+1, -.35, metric.upper()+(' ↑' if metric=='acc' else ' ↓'), weight='bold', ha='center')
        valid = sorted([float(table[n,'avg'][metric]) for n in names if table[n,'avg'][metric]], reverse=metric=='acc')
        for i, name in enumerate(names):
            row = table[name,'avg']
            value, sd = row[metric], row[metric+'_std']
            rank = 1-valid.index(float(value))/(len(valid)-1) if value else 0
            c = palette(rank) if value else '#f3f3f3'
            ax.add_patch(plt.Rectangle((x, i+.035), 1.99, .93, color=c))
            text = f'{float(value):.4f}' if value else '—'
            if sd:
                text += f' ± {float(sd):.4f}'
            ax.text(x+1, i+.5, text, color='white' if rank>.82 else INK, ha='center', va='center',
                    fontsize=10.3, weight='bold' if rank==1 else 'normal')
    for i,(k,c) in enumerate(FAMILY.items()):
        fig.text(.046+.157*i, .033, '▌ '+k.title(), color=c, weight='bold', fontsize=10)
    fig.text(.96, .033, 'Mean ± sample SD where available   ·   ACC is unitless', ha='right', color=SUB, fontsize=10)
    fig.savefig(ASSETS/f'{split}.png', dpi=145)
    plt.close(fig)


def learning_curves():
    with (RESULTS / 'curves.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['stage'] == 'forecast']
    with (RESULTS / 'training.csv').open() as f:
        best = {(r['model'], r['seed']): int(r['selected_step']) for r in csv.DictReader(f) if r['stage']=='forecast'}
    fig, axes = plt.subplots(5, 3, figsize=(14.4, 13.6))
    fig.subplots_adjust(top=.868, bottom=.06, left=.07, right=.967, hspace=.65, wspace=.26)
    fig.text(.042, .965, 'OCEAN-X-FORECAST     /     TRAINING     /     04', color=TEAL, weight='bold')
    fig.text(.042, .931, 'Validation monitors during forecast training', fontsize=22, weight='bold')
    fig.text(.042, .904, 'Neural models use RMSE and diffusion models use four-member CRPS on separate validation subsets. Scales vary by panel.', color=SUB)
    names = [n for n,s in ARCHIVE.items() if s['seeds']]
    for ax, name in zip(axes.flat,names):
        for seed, color in zip(['41','73','101'], [BLUE,ORANGE,TEAL]):
            r = [v for v in rows if v['model']==name and v['seed']==seed]
            steps = np.array([int(v['step']) for v in r])
            y = np.array([float(v['objective']) for v in r])
            idx = list(steps).index(best[name,seed])
            ax.plot(steps/1000,y,color=color,lw=1.5,label='Seed '+seed)
            ax.scatter(steps[idx]/1000,y[idx],s=40,edgecolor='white',linewidth=.7,color=color,zorder=5)
        ax.set_title(ARCHIVE[name]['label'],loc='left',color=INK,fontsize=12,weight='bold')
        ax.tick_params(labelsize=10)
        ax.grid(axis='y',color='#e1e9ef',lw=.8)
    ax=axes.flat[-1]
    ax.axis('off')
    ax.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',frameon=False)
    ax.text(.03,.22,'X   Optimizer updates (thousands)\nY   Monitor score (°C)\n●   Selected EMA checkpoint',color=SUB,transform=ax.transAxes,va='center',linespacing=1.65)
    fig.savefig(ASSETS/'training.png',dpi=130)
    plt.close(fig)


def case(folder, work):
    import torch
    from oceanx.data import Ocean
    from oceanx.forecast import predictor
    torch.set_num_threads(8)
    o = Ocean(folder)
    predict, _ = predictor(o, 'deep', None, work)
    j = torch.as_tensor(o.splits['val'][:4])
    with torch.inference_mode():
        forecast = predict(j)[0, :, 2].mean(0)
        obs = o.targets(j)[0, 2]
        prior = o.sst[j[0]]
    rmse = float(((forecast-obs).square()*o.w).sum().sqrt())
    ref = np.sqrt(np.load(RESULTS/'daily/val_deep.npz')['values'][0,2,0])
    print(f'D7 RMSE {rmse:.7f} °C, archive {ref:.7f} °C')
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.75))
    fig.subplots_adjust(left=.044, right=.956, top=.80, bottom=.119, wspace=.07, hspace=.26)
    fig.text(.046,.949,'OCEAN-X-FORECAST     /     OISST v2.1     /     03',color=TEAL,weight='bold')
    fig.text(.046,.898,'A seven-day forecast of sea surface temperature anomalies',fontsize=20,weight='bold')
    fig.text(.046,.85,'Issued 28 Jan 2016   ·   Valid 04 Feb 2016   ·   First validation origin   ·   FFNO ensemble mean over three members',color=SUB)
    pal = LinearSegmentedColormap.from_list('SST', ['#123470','#286ea6','#76bfcc','#f6f6ee','#fac280','#d35434','#842045'])
    pal.set_bad('#c8cfd5')
    for ax, values, label in zip(axes.flat, [prior,obs,forecast,forecast-obs],
              ['A   Anomaly persistence', 'B   Observed anomaly', 'C   Deep ensemble (FFNO)', 'D   Forecast minus observation']):
        a = np.where(o.mask.numpy()>0,values.numpy(),np.nan)
        im = ax.imshow(a,origin='lower',extent=(0,360,-90,90),vmin=-3,vmax=3,cmap=pal,interpolation='nearest',aspect='equal')
        ax.set_title(label, loc='left', fontsize=11.5, color=INK, weight='bold', pad=7)
        ax.set_xticks([])
        ax.set_yticks([])
    cbar=fig.colorbar(im,cax=fig.add_axes([.235,.064,.53,.016]),orientation='horizontal',extend='both')
    cbar.outline.set_visible(False)
    cbar.set_label('°C   ·   Relative to the training climatology   ·   Land in grey',fontsize=10)
    fig.savefig(ASSETS/'forecast.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',action='store_true')
    p.add_argument('--data',default='data')
    p.add_argument('--work',default='work')
    a=p.parse_args()
    ASSETS.mkdir(exist_ok=True)
    leads()
    learning_curves()
    for split in ('val','test'):
        board(split)
    if a.case:
        case(a.data,a.work)
