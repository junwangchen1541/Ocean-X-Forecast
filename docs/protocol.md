# Evaluation protocol

[Home](../README.md) · [Validation](val.md) · [Frozen test](test.md) · [Run an experiment](running.md)

## Dates and spatial support

| Split | Years | First and last forecast origins | Count |
|---|---|---|---:|
| Training | 1982–2015 | 1982-01-28 to 2015-12-01 | 12,361 |
| Validation | 2016–2020 | 2016-01-28 to 2020-12-01 | 1,770 |
| Frozen test | 2021–2025 | 2021-01-28 to 2025-12-01 | 1,769 |

An origin is the final observed date. The history spans offsets −27 through 0. Predictions cover the following 30 days. All 58 days belong to the same split. Early stopping uses validation subsets. Final validation scores use all origins. A preceding pilot evaluated the same test period, so the frozen scores are historical comparisons without a claim of a never-inspected holdout. The public trainer and inference commands only use development data.

The 1° product uses 4 × 4 nonmissing block means of 0.25° daily SST. The archived mask is fixed at 45,152 ocean cells. Each cell has weight proportional to cosine latitude, normalized over the ocean. Month-day means use 1982–2015 only, excluding leap days. The seasonal curve is smoothed with a circular 15-day moving average, then February 29 is interpolated between the two adjacent dates. Forecasts and targets are anomalies relative to this curve. The [protocol file](../results/protocol.json) includes the SHA-256 of the original derived NetCDF.

## Metrics

At each lead let $p$ be the ensemble mean and $y$ the observed SST anomaly. Let $E$ average over normalized ocean area and then forecast origins. All errors are in °C except the dimensionless ACC.

| Metric | Definition | Direction |
|---|---|---|
| RMSE | $\sqrt{E[(p-y)^2]}$ | Lower |
| MAE | $E[\lvert p-y\rvert]$ | Lower |
| ACC | $E[py]/\sqrt{E[p^2]E[y^2]}$ | Higher |
| CRPS | Empirical score of the finite ensemble | Lower |

For $M$ equally weighted members, the score at each grid cell and forecast origin is

$$
\frac{1}{M}\sum_i |x_i-y|-\frac{1}{2M^2}\sum_{i,j}|x_i-x_j|.
$$

The shared scorer averages this quantity with the same weights. Single-member CRPS equals MAE. Anomaly climatology has zero norm and undefined ACC, represented by empty CSV values. Scores use pooled moments across origins before taking the root or correlation ratio. The five-lead average gives each lead equal weight. Each seed is scored first, then the seed mean and sample SD are computed with denominator $n-1$. An ensemble of three FFNO members is scored once. Its CRPS differs from the mean of three separate FFNO runs.

## Recompute from archived evidence

`python -m oceanx verify` checks the manifest, every file digest, all origin indices, the seed roster, single-member score identities and the two CSV outputs. All 98 compressed files are read without pickle. They store global reductions, so they support alternative aggregations over dates and leads, but cannot reconstruct maps, regional errors, individual ensemble members or new trajectory metrics.

| File | Contents |
|---|---|
| [manifest.csv](../results/manifest.csv) | Exported file, hash and original daily archive hash per run. Two simple methods shared one validation source. |
| [daily/](../results/daily/) | `ix` counts days since 1982-01-01. `values` has shape `[origins, 5, 6]` in lead order 1, 3, 7, 14, 30. The last axis stores area means of squared error, absolute error, forecast × observation, forecast squared, observation squared and CRPS. |
| [runs.csv](../results/runs.csv) | 588 score rows including each run’s five-lead average. |
| [scores.csv](../results/scores.csv) | 252 rows covering 21 models, two splits and six lead summaries. Values are rounded to twelve decimal places. |
| [training.csv](../results/training.csv) | Selected step, stopping step and best weight hash for 42 forecast stages and six auxiliary stages. |
| [curves.csv](../results/curves.csv) | Early-stopping monitor, logged training loss and learning rate. The deterministic loss is an interval average. The diffusion loss is the last sampled batch. |

### Reproducibility limits

The published scores come from the archived evaluation runs. At export, all nonempty aggregate scores and standard deviations matched their original tables within 5 × 10⁻¹³. The portable runner uses eager PyTorch. Four historical deterministic jobs used CUDA graph capture. Precision, random draws, hardware and independent reconstructions of the 1° file can affect training and inference. One CPU validation example with the same inputs, weights and random draws gave identical outputs for the original and packaged code across all 14 trainable methods. The diffusion check used one draw per model. It does not establish end-to-end GPU reproducibility. The two basic validation forecasts were independently replayed for all 1,770 origins. Their scores differed from the original values by less than 2 × 10⁻⁹.
