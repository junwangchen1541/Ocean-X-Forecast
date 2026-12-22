# Ocean-X-Forecast

[中文主页](../README.md) · [Interactive explorer](https://junwangchen1541.github.io/Ocean-X-Forecast/) · [Validation](val.md) · [Frozen test](test.md) · [Scoring protocol](protocol.md) · [Implementation notes](../THIRD_PARTY.md)

Compare 21 statistical, deterministic and probabilistic methods on global daily sea surface temperature. The benchmark uses 28 days of observations and forecasts up to 30 days ahead. The five verification leads are 1, 3, 7, 14 and 30 days. Each partition has 49 scored forecasts, including separate runs for each of 14 trainable models with seeds 41, 73 and 101.

![Lead-time curves for the frozen test period](../assets/lead-times.png)

## Explore the scores

Open the downloaded [HTML explorer](index.html) locally for interactive model comparisons, individual seed scores and CSV export. The HTML file is self-contained. To verify the archived numbers from the daily statistics, run these commands from the repository root with Python 3.11 or 3.12.

```bash
python -m pip install numpy
python -m oceanx list
python -m oceanx verify
python -m oceanx board --split test --metric acc --lead 14
```

The [results directory](../results/) contains aggregate scores, individual runs, training monitors and lossless extracts of daily sufficient statistics. For frozen test averages, the GenCast-style residual model has the lowest RMSE, MAE and CRPS. FNO-2D has the highest ACC. Small differences in means alone do not establish significance. Compare the ensemble sizes as well as the scores. The models are task-specific adaptations, with different architectures and computational budgets.

## Run a validation experiment

Install the [full dependencies](../requirements.txt). Supply a folder of daily final NOAA OISST v2.1 AVHRR NetCDF files covering 1982–2020, or use the 1° file format described in the [running guide](running.md). The training store ends in 2020. Use a CUDA-capable machine with sufficient memory for the neural models.

```bash
python -m pip install -r requirements.txt
python -m oceanx prepare /path/to/avhrr
python -m oceanx evaluate anomaly_persistence --device cpu
python -m oceanx train fno --seed 41 --device cuda
python -m oceanx evaluate fno --seed 41 --device cuda
python -m unittest discover -s tests
```

Validation experiments go to `work/`. Archived weights, raw SST data and full prediction fields are excluded. Use the [model registry](../models/registry.json) for CLI names and [attribution notes](../THIRD_PARTY.md) for upstream projects. Cite the relevant methods and NOAA OISST product when using the results.
