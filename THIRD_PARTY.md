# Method provenance and third-party notices

[Home](README.md) · [Model keys](models/registry.json) · [Running guide](docs/running.md)

All scores describe the implementations in this OISST comparison. They should not be cited as official benchmark numbers from the upstream authors. The code uses one SST variable and static land support. Parameter counts, auxiliary stages and sampling costs vary. Upstream software retains its respective license and copyright notices. No additional license is granted for all files as a group.

## Statistical forecasts

The [statistical estimators](models/other_references/statistics.py) fit on training dates only. [Forecast dispatch](oceanx/forecast.py) includes the basic forecasts and ensemble composition.

| Key | Forecast rule |
|---|---|
| `climatology` | Zero anomaly relative to the training calendar. |
| `anomaly_persistence` | Repeat the last observed anomaly at each lead. |
| `damped` | Multiply the latest anomaly by a local, lead-specific training lag correlation clipped to [0, 1]. |
| `trend` | Extrapolate a local linear fit to the training anomaly time series. |
| `clim24` | Select 24 distinct calendar-matched historical trajectories from 1982–2014, with enough future observations inside training. |
| `lim` | [Linear inverse modeling](https://psl.noaa.gov/forecasts/sstlim/descr.html) in 64 area-weighted EOFs with a stabilized daily propagator. |

## Single forecasts and deep ensemble

| Key | Implementation and provenance |
|---|---|
| `unet3d` | [Task-specific 3D U-Net](models/observer_baselines/unet3d.py) with a coarse space-time volume. |
| `ffno` | [Separable-axis Fourier operator](models/observer_baselines/ffno.py) following [fourierflow](https://github.com/alasdairtran/fourierflow/tree/82d1689e02c95f7656a7eaa1d88d0ab407b2483d). [MIT notice](licenses/fourierflow.txt). |
| `sstode` | [SST-only implementation](models/observer_baselines/sstode.py) inspired by [SSTODE](https://github.com/nicezheng/SSTODE-code/tree/f4f9e7ae63b102f7edc3501eef6fe836ccdcf8a9). Local PyTorch advection, diffusion and learned forcing. No upstream source tree or ERA5 inputs are bundled. |
| `neuralom` | [Native PyTorch grid implementation](models/observer_baselines/neuralom.py) adapted from [NeuralOM](https://github.com/YuanGao-YG/NeuralOM/tree/ef917de9ee85a63db9526820dc21a0cff2091957). [MIT notice](licenses/NeuralOM.txt). |
| `convlstm` | [ConvLSTM](models/extra_observers/convlstm.py) with 8×8 patches, two recurrent layers and static ocean support. |
| `fno` | [2D Fourier operator](models/extra_observers/fno.py) based on [Li et al.](https://openreview.net/forum?id=c8P9NQVtmnO), with four layers, width 32 and 12 modes. |
| `simvp` | [SimVP (gSTA)](models/extra_observers/simvp.py) predicts 28 frames and extends its output by two days. [Method](https://arxiv.org/abs/2211.12509). |
| `tau` | [TAU](models/extra_observers/simvp.py) uses temporal attention with the same 28+2 rollout. The archived implementation used contiguous convolution weights and the shared five-lead loss. [Method](https://arxiv.org/abs/2206.12126). |
| `predrnnv2` | [PredRNNv2](models/extra_observers/predrnnv2.py), signed FP32 anomalies, static support, land masking after each step, training-only reverse scheduled sampling and decoupling loss. |
| `earthformer` | [Earthformer](models/extra_observers/earthformer.py) with cuboid attention and a linear anomaly projection. |
| `deep` | An empirical distribution from the three separately trained FFNO forecasts, with one score per origin and lead. |

The [OpenSTL modules](models/extra_observers/stl/) use selected code from [OpenSTL at eecf8a3](https://github.com/chengtan9907/OpenSTL/tree/eecf8a3078f0a178dbc7b28723da20f94ce36985), under the [Apache 2.0 license](models/extra_observers/stl/LICENSE). Local changes include isolated dependencies, OISST input handling, recurrent masking and batched readout. The [Earthformer modules](models/extra_observers/earth/) derive from [earth-forecasting-transformer at 7732b03](https://github.com/amazon-science/earth-forecasting-transformer/tree/7732b03bdb366110563516c3502315deab4c2026), with [license](models/extra_observers/earth/LICENSE) and [notice](models/extra_observers/earth/NOTICE). Local changes address time-only padding, chunked encoding and output projection. The benchmark uses the repaired temperature regression versions of Earthformer and PredRNNv2 throughout. Earlier failed adapters do not enter score averages.

## Generative methods

The [generative networks](models/other_references/models.py) are task-specific implementations. Each seed produces 24 trajectories at evaluation. These models do not use upstream checkpoints.

| Key | Design |
|---|---|
| `ddpm` | [Conditional field diffusion](https://arxiv.org/abs/2006.11239) over 30 SST anomaly fields with a cosine schedule, velocity prediction and five DDIM steps. |
| `latent` | [Latent diffusion](https://arxiv.org/abs/2112.10752) on continuous 24 × 90 × 180 codes after fitting an autoencoder. |
| `dyffusion` | [DYffusion](https://arxiv.org/abs/2306.01984) adaptation using a stochastic bridge and endpoint predictor at the five target leads. |
| `residual` | [GenCast](https://www.nature.com/articles/s41586-024-08252-9)-inspired residual sampling on a regular grid with a U-Net, five autoregressive six-day blocks and five DDIM steps per block. |

## Data

Derived evaluation statistics and validation visualizations use the [NOAA Daily Optimum Interpolation Sea Surface Temperature v2.1 product](https://www.ncei.noaa.gov/products/optimum-interpolation-sst). See [Huang et al.](https://doi.org/10.1175/JCLI-D-20-0166.1) for the product description. The 1° aggregation, anomaly processing and model scores are specific to this benchmark. Reuse should acknowledge NOAA and the respective methods.
