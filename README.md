# Ocean-X-Forecast

**全球海表温度预测基准 · Global sea surface temperature forecasting**

[在线交互榜单](https://junwangchen1541.github.io/Ocean-X-Forecast/) · [验证结果](docs/val.md) · [冻结测试结果](docs/test.md) · [评分协议](docs/protocol.md) · [English](docs/english.md)

给定过去 28 天的全球海表温度（SST），预测未来 30 天。这里收录 21 个基线在同一份 OISST v2.1 数据上的结果，覆盖统计方法、神经网络、深度集成和扩散模型。只安装 NumPy 就能从逐日起报统计重算全部 252 行汇总成绩。

![七天海温异常预报、观测与预报误差](assets/forecast.png)

图中选取验证集第一个起报日 2016 年 1 月 28 日，预报 2 月 4 日。上排是异常持续法和观测，下排是三个 FFNO 成员的均值及其有符号误差。四幅图使用相同色标。该日该时效的 FFNO 集合均值 RMSE 为 0.46113 °C。

## 从哪里开始

| 想做什么 | 入口 |
|---|---|
| 切换数据分区、时效和指标，对照最多四条曲线 | [在线使用](https://junwangchen1541.github.io/Ocean-X-Forecast/) · 下载 [HTML 文件](docs/index.html) 后也可离线打开 |
| 查看五个时效的完整排名 | [验证集](docs/val.md) · [冻结测试集](docs/test.md) |
| 下载逐时效成绩 | [分模型汇总](results/scores.csv) · [逐种子明细](results/runs.csv) · [逐日起报统计](results/daily/) |
| 查看训练过程、最佳步和停止步 | [训练曲线](assets/training.png) · [2,243 条监控记录](results/curves.csv) · [权重校验值](results/training.csv) |
| 运行模型或接入新方法 | [数据与训练指南](docs/running.md) · [模型注册表](models/registry.json) · [来源与改动](THIRD_PARTY.md) |

```bash
git clone https://github.com/junwangchen1541/Ocean-X-Forecast.git
cd Ocean-X-Forecast
python -m pip install numpy
python -m oceanx verify
python -m oceanx board --split test --metric crps
python -m oceanx board --split val --metric rmse --lead 7
```

## 哪些方法表现较好

在 2021–2025 年冻结测试中，GenCast 风格残差扩散的五时效平均 RMSE、MAE 和 CRPS 最低，FNO-2D 的 ACC 最高。两者平均 RMSE 相差约 0.00071 °C，仅凭排名无法判断差异是否显著。前者输出 24 成员分布，后者是单值预报，解读 CRPS 时应考虑这个区别。

![冻结测试集逐时效 RMSE 与 CRPS](assets/lead-times.png)

![21 个基线的四项指标和跨种子标准差](assets/test.png)

[查看验证集热图](assets/val.png) · [查看训练监控曲线](assets/training.png)

## 模型目录

| 类型 | 模型 | 每次评分的成员数 |
|---|---|---:|
| 统计与线性 | Climatology、Anomaly persistence、Damped anomaly persistence、Trend-adjusted climatology、EOF-LIM | 1 |
| 气候集合 | Climatological ensemble | 24 |
| 卷积与循环网络 | 3D U-Net、ConvLSTM、SimVP (gSTA)、TAU、PredRNNv2 | 1 |
| 神经算子、海洋建模与 Transformer | FNO-2D、FFNO、SSTODE、NeuralOM、Earthformer | 1 |
| 深度集成 | Deep ensemble (FFNO) | 3 |
| 生成式 | Conditional field DDPM、Latent diffusion、DYffusion (SST adaptation)、GenCast-style residual diffusion | 24 |

上述名称表示本基准中的任务适配版。特别是 GenCast 风格模型采用规则网格分块残差扩散，DYffusion 采用随机插值与终点预测。不能将这些分数归为上游论文的官方成绩。差异还可能来自参数量、计算量、早停和集合规模。

## 比较口径

- 数据来自 [NOAA OISST v2.1](https://www.ncei.noaa.gov/products/optimum-interpolation-sst)，按 4×4 有效网格均值转为全球逐日 1° 网格。在 45,152 个有效海点上按纬度余弦加权。
- 1982–2015 年训练，2016–2020 年验证，2021–2025 年冻结测试。完整的输入与预报窗口位于同一分区。正式验证 1,770 个起报日，测试 1,769 个。先导实验曾查看同一测试时段。
- 对第 1、3、7、14、30 天分别计分，再对五个时效等权平均。14 个训练模型分别用 41、73、101 训练和评分，汇报均值与样本标准差。其余 7 个方法各评分一次。FFNO 深度集成复用三个 FFNO 权重，按一个集合计分。
- 榜单是归档成绩。新实验仅使用训练和验证数据，输出保存在 `work/`。仓库提供复算所需的逐日统计、训练与推理代码。原始 SST、完整格点预报和训练权重需另行准备。

## 复现与引用

如使用这些实验，请记录仓库提交、数据版本、分区、时效与集合规模，并引用使用的原始方法及 NOAA 数据。组织方式参考 [HSI-X-classify-backbone](https://github.com/oucailab/HSI-X-classify-backbone)。模型出处、适配说明和上游许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。
