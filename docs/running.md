# 数据准备与训练

[返回首页](../README.md) · [评分公式和证据结构](protocol.md) · [模型来源与适配](../THIRD_PARTY.md)

## 只查看归档成绩

在仓库根目录使用 Python 3.11 或 3.12。查看和复算成绩只需 NumPy。图表还需要 Matplotlib。训练和新验证使用 PyTorch、einops 和 h5py。

```bash
python -m pip install numpy
python -m oceanx list
python -m oceanx verify
python -m oceanx board --split val --metric acc --lead 30
```

`board` 读取现有表格。`verify` 从逐日统计重新计算并比对表格。两个命令均不会运行测试预测。

## 生成训练和验证缓存

```bash
python -m pip install -r requirements.txt
python -m oceanx prepare /path/to/avhrr
```

数据来源是 [NOAA OISST v2.1 AVHRR](https://www.ncei.noaa.gov/data/sea-surface-temperature-optimum-interpolation/v2.1/access/avhrr/)。准备输入有两种方式。

1. 提供覆盖 1982-01-01 到 2020-12-31 的原生逐日最终版 NetCDF 目录。程序递归查找 `oisst-avhrr-v02r01.YYYYMMDD.nc`，屏蔽 SST 填充值，应用文件内缩放参数，随后对 4×4 子网格的有效值取算术平均。全陆地块保持缺测。经度从 0° 向东，纬度从南向北。请保留原始日期文件名。
2. 将上述目录换成一个预聚合 1° NetCDF4 文件。该路径要求数值已解码为 °C，变量 `sst` 的轴为 `[time, lat, lon]`，带 `_FillValue`。`time` 使用从 1970-01-01 起算的整日数，首日为 1982-01-01。纬度中心 −89.5 到 89.5，经度中心 0.5 到 359.5。历史文件至 2025 年底，开发缓存仅读取至 2020 年底的 SST。程序将原文件摘要与 [归档摘要](../results/protocol.json) 对照。

独立聚合的文件会标记为 `independent reconstruction`。原生文件可能有版本差异，历史文件只记载忽略缺测值的 4×4 均值。重新聚合不能保证逐字节一致。程序检查实际日期范围、网格、固定海陆掩膜与海点数。生成的 `data/anomalies.npy` 含 14,245 天逐日异常，约 3.44 GiB。`data/meta.npz` 记录日期、气候日序、掩膜和面积权重。已有数据请使用新目录 `--data path/to/cache`。目录位置应在后续训练和验证中保持一致。

## 新实验

```bash
python -m oceanx evaluate climatology --device cpu
python -m oceanx evaluate anomaly_persistence --device cpu
python -m oceanx evaluate damped --device cpu
python -m oceanx train fno --seed 41 --device cuda
python -m oceanx evaluate fno --seed 41 --device cuda
```

每个训练模型分别运行 41、73、101。可用 `CUDA_VISIBLE_DEVICES` 选择显卡。历史训练使用 RTX 5090 和 PyTorch 2.8.0。完整训练默认在 CUDA 上运行，数据和模型均驻留设备。扩散模型验证按每批两个起报日、每组八个成员采样。`--device cpu` 可用于本地功能检查。固定统计方法与 FFNO 深度集成的原验证使用 CPU。

用以下命令生成 FFNO 集合并重画验证样例。按顺序在相同 `--work` 路径中创建三个独立权重。

```bash
python -m oceanx train ffno --seed 41
python -m oceanx train ffno --seed 73
python -m oceanx train ffno --seed 101
python -m oceanx evaluate deep --device cpu
python -m tools.figures --case
```

每个训练阶段在 `work/<model>/<seed>/<phase>/` 保存 `best.pt`、`last.pt`、`last_ema.pt`、`last.resume` 与 `fit.json`。中断后可用相同配置重启。恢复文件包含优化器、模型、EMA、随机数状态与监控历史。已完成的阶段校验后直接载入。验证生成 `validation.npz` 和 `validation.csv`，同一位置不覆盖。另开实验可统一追加 `--work work/run2`。归档表独立保存在 `results/`。

## 训练细节

[训练配置](../models/protocol.json)规定有效批量 8，AdamW 学习率 0.001，权重衰减 0.01，前 300 步预热，梯度范数裁剪为 1，EMA 更新系数取 0.01 与 1/步数的较大值。每 300 步检查一次，平台期阈值为 0.0001。连续 3 次无足够改善时学习率乘 0.35，最低为 0.00001。训练至少 3,600 步，在连续 9 次无足够改善后停止。始终保存监控值最低的 EMA 权重。

- 单值网络用五时效尺度归一化的面积加权 MSE，PredRNNv2 采用自身的有符号重建与解耦损失。每隔 13 个验证起报日监控五时效平均 RMSE。
- 扩散预报阶段每隔 43 个验证起报日监控 4 成员 CRPS，正式评分每种子 24 成员。Latent diffusion 的编解码阶段和 DYffusion 的插值阶段只用 1982–2014 年拟合，2015 年用于辅助阶段早停。
- 训练曲线中的监控值采用子集，不能直接当作全量验证分数。模型用同一时空划分与评分定义，训练成本及采样调用次数各异。

## 扩展与自检

新模型可在 `models/` 添加适配器，用 `oceanx/forecast.py` 的 `build` 或 `predictor` 接入。单值网络输入为 `[B,28,180,360]` 和固定海陆掩膜，输出为 `[B,30,180,360]`。计分前统一转换为 `[B,M,5,180,360]`，保持摄氏度异常坐标。未来帧只在训练监督和评分时可用。新模型的训练损失可在 `oceanx/train.py` 中设置。

要在本地添加方法并保持历史校验，请复制 `models/registry.json` 为 `models/local.json`，仅在副本中保留新增模型的配置项。注册信息包括 `label`、`family`、`members` 和 `seeds`。训练模型使用 `neural` 或 `diffusion`，独立种子为 `[41,73,101]`。固定方法使用空列表。`models/local.json` 只供本地运行，归档核验和图表始终使用原始注册表。

```bash
python -m unittest discover -s tests -v
python -m tools.explorer
python -m tools.figures
```

最后两条命令重新生成交互榜、逐时效 Markdown 表格、误差曲线、热图和训练监控图。只有加 `--case` 才会重新绘制海温图。测试集在此仓库中仅提供归档评分与复算材料。
