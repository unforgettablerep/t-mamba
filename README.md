# T-Mamba

T-Mamba（time-lag Mamba，时间滞后 Mamba）是一个多变量时序预测模型。它把预测看成状态空间模型在最后一个观测之后的自由运行：变量之间的**时间滞后（领先–跟随）关系直接写进预测起点处的状态**，由一层 **Mamba-3** 根据输入选择每个变量怎样响应。状态从哪里开始，模型两种都做：一条流把状态从训练段带过来，另一条在窗口开头把状态清零，两个预测按每个变量的可信程度加权。

**所有数据集用同一个模型、同一套超参数、同一条训练命令。** 没有按数据集打开或关闭的模块，也没有按数据集调的学习率、宽度或层数。

*T-Mamba is a multivariate time series forecaster built on the state-space recursion of Mamba-3. Lead–lag relations are written into the states at the forecast origin. Two streams, one that carries its state over from the training part and one that resets it at the start of the window, are averaged with a weight for every variate. One architecture, one set of hyperparameters and one training command are used for every data set.*

> **状态**：13 个公开数据集 × 4 个预测长度，再加上机场气压的 3 个长度，每个任务 3 个种子，全部用同一套配置在一块 GPU（NVIDIA L4）上跑完。和公布的结果相比，MSE / MAE 的平均变化（负数表示 T-Mamba 的误差更低）：基于 Mamba 的 S-Mamba −10.4 % / −9.8 %、CMamba −3.3 % / −3.9 %、2026 年的 DeMa +1.4 % / −1.2 %；线性的 OLinear −1.7 % / −0.8 %、2026 年的 vLinear +0.4 % / −0.7 %。还有几项实验目前只有 CPU 上的结果，回看长度的实验还没有做，见[还缺的 GPU 实验](#还缺的-gpu-实验)。


## 结果

回看窗口 96 步，四个预测长度的平均（PEMS 是 12 / 24 / 48 / 96，其余是 96 / 192 / 336 / 720），3 个种子的平均，测试集 MSE / MAE：

| MSE / MAE | T-Mamba | vLinear (2026) | OLinear | DeMa (2026) | CMamba | TimeMixer++ | S-Mamba |
|---|---|---|---|---|---|---|---|
| ETTh1 | 0.428 / 0.418 | 0.416 / 0.420 | 0.424 / 0.424 | 0.423 / 0.419 | 0.433 / 0.425 | 0.419 / 0.432 | 0.455 / 0.450 |
| ETTh2 | 0.375 / 0.394 | 0.358 / 0.385 | 0.367 / 0.388 | 0.370 / 0.396 | 0.368 / 0.391 | 0.339 / 0.380 | 0.381 / 0.405 |
| ETTm1 | 0.368 / 0.374 | 0.369 / 0.378 | 0.374 / 0.377 | 0.367 / 0.389 | 0.376 / 0.379 | 0.369 / 0.378 | 0.398 / 0.405 |
| ETTm2 | 0.271 / 0.313 | 0.268 / 0.310 | 0.270 / 0.313 | 0.270 / 0.318 | 0.273 / 0.316 | 0.269 / 0.320 | 0.288 / 0.332 |
| Weather | 0.229 / 0.258 | 0.233 / 0.256 | 0.237 / 0.260 | 0.221 / 0.262 | 0.237 / 0.259 | 0.226 / 0.262 | 0.251 / 0.276 |
| Exchange | 0.339 / 0.389 | 0.341 / 0.391 | 0.355 / 0.399 | 0.342 / 0.387 | 0.359 / 0.405 | 0.357 / 0.409 | 0.367 / 0.408 |
| ECL | 0.161 / 0.250 | 0.153 / 0.245 | 0.159 / 0.248 | 0.165 / 0.236 | 0.169 / 0.258 | 0.165 / 0.253 | 0.170 / 0.265 |
| Traffic | 0.445 / 0.262 | 0.440 / 0.252 | 0.451 / 0.247 | 0.372 / 0.241 | 0.444 / 0.265 | 0.416 / 0.264 | 0.414 / 0.276 |
| Solar | 0.213 / 0.217 | 0.209 / 0.226 | 0.215 / 0.217 | 0.231 / 0.258 | 0.245 / 0.276 | 0.203 / 0.258 | 0.240 / 0.273 |
| PEMS03 | 0.101 / 0.202 | 0.093 / 0.197 | 0.095 / 0.199 |  |  | 0.165 / 0.263 | 0.122 / 0.228 |
| PEMS04 | 0.081 / 0.179 | 0.090 / 0.190 | 0.091 / 0.190 |  |  | 0.136 / 0.251 | 0.103 / 0.211 |
| PEMS07 | 0.072 / 0.161 | 0.076 / 0.164 | 0.077 / 0.164 |  |  | 0.152 / 0.258 | 0.089 / 0.188 |
| PEMS08 | 0.110 / 0.182 | 0.111 / 0.195 | 0.113 / 0.194 |  |  | 0.200 / 0.279 | 0.148 / 0.224 |
| T-Mamba against it | | +0.4 % / -0.7 % | -1.7 % / -0.8 % | +1.4 % / -1.2 % | -3.3 % / -3.9 % | -15.4 % / -12.9 % | -10.4 % / -9.8 % |

- 和**基于 Mamba 的模型**比：
  - **DeMa**（2026，同样利用变量之间的时延；9 个数据集，PEMS 它只报了 12 / 24 / 48 步，没法比）：MSE 的几何平均 +1.4 %，MAE −1.2 %；MSE 在 3 个数据集上更低，MAE 在 6 个上更低。MSE 最好的是 Solar（−7.9 %），落后最多的是 Traffic（+19.6 %）、Weather（+3.4 %）。以数据集为样本做符号秩检验，两者没有显著差别（MSE p = 0.57，MAE p = 0.65）。
  - **CMamba**（9 个数据集）：MSE −3.3 %，MAE −3.9 %；MSE 在 7 个数据集上更低，MAE 在 8 个上更低，例外是 ETTh2 和 Traffic 的 MSE、ETTh2 的 MAE（p = 0.04 和 0.01）。
  - **S-Mamba**（13 个数据集）：MSE −10.4 %，MAE −9.8 %；MSE 在 12 个数据集上更低（例外是 Traffic），MAE 在全部 13 个上更低。
- 和**线性模型**比（都是 13 个数据集）：
  - **vLinear**（2026）：MSE 的几何平均 +0.4 %，MAE −0.7 %；MSE 在 6 个数据集上更低，MAE 在 7 个上更低。MSE 最好的是 PEMS04（−10.4 %）、PEMS07（−5.1 %）、Weather（−1.9 %），落后最多的是 PEMS03（+8.9 %）、ECL（+5.2 %）、ETTh2（+4.7 %）。没有显著差别（p = 0.59 和 0.79）。
  - **OLinear**：MSE −1.7 %，MAE −0.8 %；MSE 在 8 个数据集上更低，MAE 在 7 个上更低、2 个上持平。MSE 最好的是 PEMS04（−11.4 %）、PEMS07（−6.3 %）、Exchange（−4.5 %），落后最多的是 PEMS03（+6.6 %）、ETTh2（+2.2 %）、ECL（+1.3 %）。没有显著差别（p = 0.17 和 0.31）。
- 其他模型的数字抄自论文，没有重跑，每个数都和原文的表对照过：vLinear 是 [arXiv 2601.13768](https://arxiv.org/abs/2601.13768) 的表 4、27、28，OLinear 和 TimeMixer++ 是 [arXiv 2505.08550](https://arxiv.org/abs/2505.08550)（第 2 版）的表 15，DeMa 是 [arXiv 2601.05527](https://arxiv.org/abs/2601.05527) 的表 2，CMamba 是 [arXiv 2406.05316](https://arxiv.org/abs/2406.05316)（第 3 版）的表 11（它自己没有 Exchange 和 Solar，这两个取自 DeMa 的表 2），S-Mamba 是 [arXiv 2403.11144](https://arxiv.org/abs/2403.11144) 的表 2–4。它们可以为每个数据集单独选参数，例如 OLinear 的官方脚本里学习率从 1e-4 到 1e-3、层数从 1 到 3、轮数从 1 到 50；T-Mamba 只有一套配置。
- 每个预测长度的误差、两条流各自的误差、多个种子的标准差和消融，见 [`results/README.md`](results/README.md)。

## 时间滞后加在哪里

假设变量 j 领先变量 n 共 τ 步。窗口结束时，n 在未来 τ 步里要发生的事，j 已经走完了。所以对预测有用的不是在窗口内把两条序列对齐，而是把 j 最近的 τ 步带过预测起点。在状态空间模型里，起点之后唯一还在运行的就是状态，因此滞后关系加在**起点处的状态**上（`tmamba/leadlag.py`），有两种形式：

- **传递函数**：领先变量在起点的状态（自己最近 1、2、3、6、…、48 步的均值）按每一对变量自己的响应写进跟随变量的预测段。时延、符号、宽度都含在响应里，不需要先估计时延。
- **选择时延**：时延会变的时候，固定的响应只能取平均。这里对每个窗口计算时延的后验分布 `p(τ) ∝ prior(τ) · (1 − ρ(τ)²)^(−m/2)`，其中 ρ 是窗口内的滞后相关。延迟后的领先变量本身就是预测；在旋转模式（频谱）的基里，延迟 τ 步就是旋转 `exp(−iωτ)`，和 Mamba-3 的复数状态是同一回事。

一个变量到底有没有领先变量，由训练集上的同一条检验决定（见“一套配置”），不是人为设置。

还有一种关系没有单个的领先者，例如一片云同时影响许多光伏电站。所以全部变量另外通过**一个共享的响应**交换状态：`ŷ_n(h) += a_n · Σ_j P_nj · g(h)·z_j`，其中 P 的每一行为正、和为 1。这部分从 0 开始，由梯度下降训练。

| 测试 MSE | 固定时延 | 漂移时延 | 气压 24 h | 气压 48 h | 气压 96 h |
|---|---|---|---|---|---|
| **T-Mamba** | 0.438（93 %） | 0.456（85 %） | 0.148 | 0.366 | 0.585 |
| 去掉选择时延 | 0.459（89 %） | 0.659（41 %） | 0.148 | 0.366 | 0.585 |
| 只有全体变量的交换 | 0.596（58 %） | 0.690（35 %） | 0.174 | 0.407 | 0.607 |
| 去掉所有变量间关系 | 0.856 | 0.851 | 0.202 | 0.435 | 0.623 |
| 理论最优 | 0.408（100 %） | 0.385（100 %） |  |  |  |
| 向量自回归（岭回归） | 0.472（86 %） | 0.701（32 %） | 0.149 | 0.369 | 0.595 |
| OLinear（官方代码，气压上重新训练） |  |  | 0.187 | 0.470 | 0.741 |

合成序列：2 个领先变量、6 个跟随变量，时延 4–40 步，5 个种子；括号里是收回的可达收益，即误差从“没有关系”降到“理论最优”这段距离里走了百分之几。气压：美国十个机场的海平面气压（NOAA），3 个种子。气压上 T-Mamba 一行来自 GPU，其余各行和合成序列目前只有 CPU 上的结果。论文里的百分比从没有滞后信息的 S-Mamba 算起，所以 T-Mamba 在那里是 93 % 和 86 %。

- 变量间的关系使气压的 MSE 在 24 / 48 / 96 小时上降低 27 % / 16 % / 6 %。24 和 48 小时上，检验只对丹佛没有接受领先变量：它是最西边的站，天气系统从西向东移动。
- 选择时延主要在时延漂移时起作用：去掉它，收回的收益从 85 % 降到 41 %。时延固定时只差 5 个百分点；气压上（站点不会动）MSE 的变化不超过 0.1 %，传递函数已经够了。
- 时延固定、变量很少时，经典的向量自回归也很强，在气压上 MSE 只比 T-Mamba 高 0.7–1.7 %。它给每一对变量、每个滞后、每个预测步都单独一个权重，所以变量多了就用不了，时延漂移时也跟不上。

## 模型

状态空间模型必须从某个状态开始。状态可以从训练段带过来（周期稳定时，窗口之前的规律仍然有效），也可以在窗口开头清零（周期会变时，只相信眼前的 96 步）。哪一种更好，事先不知道，而且同一个数据集里的变量也不一样。T-Mamba 两种都算：

```
            ┌─► 流 1：状态从训练段带过来，周历继续运行 ──► ŷ₁ ─┐
 窗口 x ────┤                                                  ├──► b_n·ŷ₁ + (1 − b_n)·ŷ₂ ──► 预测 y
            └─► 流 2：状态在窗口开头清零 ───────────────► ŷ₂ ─┘

 每条流：    ① 携带状态 ──► 新息 z ──► ② 领先–跟随 ──► ③ 自由响应 ──► ④ Mamba-3 选择
             周历 + 水平               起点处的状态交换      随时刻变化的        选择响应
             （越过起点继续运行）        （传递函数、时延、交换）  线性系统
```

两条流结构相同，各有自己的权重和自己的损失，唯一的区别是流 2 没有周历。

| 部分 | 作用 | 文件 |
|---|---|---|
| ① 携带状态 | 周历是不衰减、只旋转的模式，水平是只衰减、不旋转的模式；窗口用闭式的观测器增益修正周历的幅度。其余部分只处理它解释不了的新息 | `carried.py` |
| ② 领先–跟随 | 见上一节：传递函数、选择时延、全体变量的交换 | `leadlag.py` |
| ③ 自由响应 | 所有变量共享的线性系统，响应随一天、一周中的时刻变化；另有一份截断的输入，区分持续偏离和单个尖峰 | `response.py` |
| ④ 选择 | 一层 Mamba-3 扫描 [窗口 \| 预测段]，为每个变量、每一段预测选择阻尼旋转模式里的响应 | `selection.py`、`mamba3.py` |
| 两条流的权重 | 变量 n 对流 1 的信任程度 b_n，在验证段上用最小二乘估计，再按可靠程度收缩到所有变量共同的权重 | `model.py` |

①–③ 对给定的时刻和时延是线性的，先在训练集上**闭式求解**（交换除外）；然后 ①–④ 一起用梯度下降训练，闭式求解时选定的先验继续留在损失里。最后在验证段上求权重 b。

## 一套配置

下面的数值对所有数据集、所有预测长度都一样，就是 `TMamba(...)` 和 `train.fit(...)` 的默认值：

| | |
|---|---|
| 回看窗口 | 96 步 |
| Mamba-3 | 1 层，宽 32，状态 8，不扩张；窗口切成 8 个 12 步的片，预测段分 4 段 |
| 选择 | 8 个响应，dropout 0.1 |
| 领先–跟随 | 每个变量 8 个候选领先变量，时延 0–48 步，相关的记忆 48 步 |
| 响应 | 随时刻变化的部分和传递函数的秩都是 16；一天 4 个谐波，一周 2 个谐波 |
| 周历 | 一周的 84 个谐波，5 块交叉拟合；预期幅度不超过训练集里的幅度 |
| 先验 | 所有岭回归用同一组 13 档候选强度（100 到 1e-4，以回归量的功率为单位），由训练集内的交叉验证选择 |
| 水平 | 只有在训练集的每一块里都会回归，而且衰减率离 0 至少两个标准误（等于一块里容得下 8 个时间常数），才算会回归 |
| 训练 | Adam，学习率 1e-3，预热 20 % 后余弦衰减；6 轮，每轮最多 500 步；每步约 2048 条序列（按变量数是 4–32 个窗口）；权重滑动平均 0.99；每条流取自己验证 MAE 最低的一轮 |
| 镜像窗口 | x → −x，份量固定相当于 1000 个互不重叠的窗口（所有变量合计），但不超过训练段自己的窗口数，即最多占一半 |
| 两条流的权重 | 验证段切成 5 块；每个变量的最小二乘权重只在它和共同权重的差超过块间波动时才算数（经验贝叶斯） |

岭回归的先验强度不手动调，全部由训练集内的同一条规则得到：把训练集按时间切成 5 块，做留一块交叉验证（跨进被留出那一块的窗口不参与拟合），取误差不比最好的差超过一个标准误的**最简单**的拟合。领先–跟随再多一条：只有把未见过的块上的误差降低超过两个标准误，变量才接受领先变量。周历的每个谐波、水平的衰减也都用“前面的块预测后面的块”来定。于是在没有周期的汇率数据上周历的增益自动趋于 0，在水平漂移的序列上水平不衰减，而模型结构不变。

梯度下降之后还有两件事由验证段决定，对所有数据集用同一条规则：每条流取哪一轮，以及每个变量对两条流各信任多少。权重不是开关：两条流总是都在，权重是 0 到 1 之间的连续值。镜像的作用是让训练段里水平恰好往哪个方向漂移不影响模型：在汇率这样的数据上，不镜像的训练会记住漂移方向。镜像窗口是一种先验（计量经济学里叫“虚拟观测”），所以份量不随数据量增加：规则处处相同，在 ETTh、汇率这样的小数据集上它占一半，在 ECL、Traffic 这样的大数据集上只占百分之几。

训练前的闭式解、两条流各自的误差和平均权重都列在 [`results/README.md`](results/README.md)。

| data | variates | calendar explains | level returns | own states | leaders | selected delays | belief |
|---|---|---|---|---|---|---|---|
| ETTh1 | 7 | 11 % | 0 | 1 | 0 | 0 | 43 % |
| ETTh2 | 7 | 3 % | 0 | 1 | 0 | 0 | 53 % |
| ETTm1 | 7 | 11 % | 3 | 6 | 4 | 0 | 63 % |
| ETTm2 | 7 | 3 % | 0 | 1 | 0 | 0 | 76 % |
| Weather | 21 | 14 % | 11 | 19 | 17 | 0 | 55 % |
| Exchange | 8 | 0 % | 0 | 0 | 0 | 0 | 32 % |
| ECL | 321 | 60 % | 40 | 211 | 170 | 47 | 90 % |
| Traffic | 862 | 67 % | 479 | 638 | 520 | 187 | 87 % |
| Solar | 137 | 78 % | 137 | 136 | 135 | 7 | 44 % |
| PEMS03 | 358 | 90 % | 358 | 297 | 274 | 51 | 86 % |
| PEMS04 | 307 | 85 % | 306 | 275 | 270 | 68 | 88 % |
| PEMS07 | 883 | 85 % | 876 | 725 | 705 | 332 | 81 % |
| PEMS08 | 170 | 83 % | 167 | 151 | 143 | 49 | 78 % |
| NOAA | 10 | 1 % | 10 | 10 | 9 | 3 | 66 % |

## 哪些部分起作用

每次只留一条流（基准里的全部种子），或者去掉一个部分重新辨识、重新训练，其余完全不变（1 个种子，和同一个种子的完整模型比较）。最短预测长度上，测试误差相对完整模型的变化（MSE / MAE，正数表示变差；PEMS03 和 PEMS07 的消融还没有跑）：

|  | T-Mamba | carried only | reset only | no relations | no selection |
|---|---|---|---|---|---|
| ETTh1-96 | 0.373 / 0.383 | +2.8 % / +1.7 % | +0.3 % / +0.4 % | -0.2 % / +0.0 % | +2.6 % / +0.8 % |
| ETTh2-96 | 0.287 / 0.332 | +1.3 % / +1.6 % | +1.0 % / +0.2 % | -0.1 % / +0.1 % | -0.1 % / +0.2 % |
| ETTm1-96 | 0.298 / 0.333 | +1.5 % / +1.1 % | +2.5 % / +2.0 % | +0.3 % / -0.4 % | +2.2 % / +2.9 % |
| ETTm2-96 | 0.164 / 0.244 | +1.3 % / +1.8 % | +4.3 % / +1.9 % | +1.0 % / -0.2 % | +0.4 % / +1.1 % |
| Weather-96 | 0.142 / 0.183 | +2.9 % / +2.2 % | +2.2 % / +2.0 % | +3.0 % / +1.2 % | +2.6 % / +6.8 % |
| Exchange-96 | 0.081 / 0.197 | +0.4 % / +0.3 % | -0.0 % / -0.0 % | +0.5 % / +0.2 % | +0.7 % / +0.6 % |
| ECL-96 | 0.131 / 0.221 | +0.6 % / +0.2 % | +22.9 % / +12.3 % | +0.8 % / +0.5 % | +2.9 % / +1.6 % |
| Traffic-96 | 0.407 / 0.248 | +7.0 % / +0.5 % | +9.5 % / +17.5 % | -0.2 % / +0.2 % | +3.3 % / +2.8 % |
| Solar-96 | 0.169 / 0.197 | +7.8 % / +0.6 % | +0.2 % / +1.3 % | +6.5 % / +4.3 % | -0.8 % / +0.0 % |
| PEMS04-12 | 0.065 / 0.162 | +0.8 % / +0.5 % | +15.9 % / +10.8 % | +3.7 % / +2.1 % | +1.5 % / +1.0 % |
| PEMS08-12 | 0.067 / 0.158 | +3.9 % / +2.1 % | +9.6 % / +6.7 % | -6.4 % / +0.1 % | +2.0 % / +2.0 % |
| mean |  | +2.7 % / +1.1 % | +6.0 % / +4.9 % | +0.8 % / +0.7 % | +1.6 % / +1.8 % |

- **两条流**：全部 52 个任务上，只用携带状态的流，MSE / MAE 平均 +2.6 % / +1.1 %；只用在窗口开头清零的流，+10.3 % / +7.9 %。13 个数据集上，两条流合起来的平均误差都比其中任何一条低。对第一条流的平均权重从 PEMS04 的 91 % 到 Solar 和 ETTh1 的 46 %。
- **不只是平均两次训练**：两条流都携带状态、只有初始权重不同时，平均比单独一条好 1.0 % / 0.4 %；一条携带、一条清零时好 3.1 % / 1.5 %（MSE / MAE，8 个数据集，最短预测长度）。
- **Mamba-3 选择**：去掉后，最短预测长度上 MAE 在 9 个数据集上变差 0.5 % 以上，最多 +6.8 %（Weather）；在 ETTh2、Solar 上变化不到 0.5 %。最长预测长度上，ETTm1、Weather、Solar、PEMS08 的 MAE 变化 +0.5 % / +3.0 % / +2.3 % / +2.5 %。但这一层不需要自己的状态：去掉状态、去掉输入依赖或者去掉旋转，六个数据集上 MAE 的变化都不超过 0.5 %，不比换一个种子的影响大。跨过预测起点的是模型里写明的状态（周历、水平、新息），不是 Mamba-3 层的隐藏状态。
- **变量间的关系**只在有东西传播的地方有用：去掉后气压的 MSE 在 24 / 48 / 96 小时上 +36 % / +19 % / +7 %（去掉关系的模型只在 CPU 上跑过）；公开数据集上 MSE 变化超过 2 % 的是 Solar（+6.5 %）、PEMS08（−6.4 %）、PEMS04（+3.7 %）、Weather（+3.0 %）。Solar 主要靠全体变量的交换（只去掉它，MSE +4.9 %），Weather 主要靠领先变量（只去掉它们，+2.9 %）。PEMS08 上的反向变化来自一个传感器（训练段之后读数大幅升高）；在其余 169 个传感器上，关系使 MSE / MAE 降低 1.8 % / 0.8 %（CPU 上的结果）。
- **没有看到收益的部分**：自由响应里随时刻变化的部分。在 ETTm1、Weather、Solar、PEMS08 的最短预测长度上，去掉它，MSE / MAE 平均 −0.9 % / −0.2 %。
- **镜像**：完全不镜像时，四个长度平均的 MSE / MAE 变化：ETTh1 +0.4 % / 0.0 %；ETTh2 −1.2 % / −0.8 %；ETTm2 −0.7 % / −0.5 %；Exchange +9.7 % / +5.1 %。这一项是用滚动起点评估定的，只用测试段之前的数据（CPU 上的结果）；在那里不镜像的变化是 Exchange +2.8 % / +1.9 %，ETTh1 +2.8 % / +2.4 %，ETTh2 +3.3 % / +1.4 %，ETTm1 −1.4 % / −1.2 %，ETTm2 0.0 % / +0.1 %。
- 每个变体的定义、另外几个更细的变体和最长预测长度上的结果，见 [`results/README.md`](results/README.md)。

## 效率、鲁棒性、敏感性和个例

这几项要和训练好的基线比较，所以另外训练了六个基线：OLinear（线性），S-Mamba 和 CMamba（基于 Mamba：前者沿变量扫描，后者在每个变量内部沿时间片扫描），iTransformer、TimeMixer、PatchTST。模型代码来自公开仓库；OLinear 和 CMamba 用官方脚本里每个数据集各自的设置（CMamba 没有给 Exchange 设置，用它的四套 ETT 设置里验证误差最低的一套，即 ETTh1 的），其余每个模型一套设置，没有调参；1 个种子。五个在 GPU（NVIDIA L4，24 GB）上训练，**CMamba 是后来加入的，目前只在 CPU 上训练过**，所以它的误差来自 CPU，耗时和显存要等 GPU（[还缺的 GPU 实验](#还缺的-gpu-实验)的第一项）。完整的表见 [`results/README.md`](results/README.md)，解释见论文附录 E。

以前这里还有一个线性基线 DLinear。它不再参加比较，脚本也不再运行它；它的记录仍在 `results/` 里，没有删掉。

**效率**：96 步预测 96 步，一步和一次预测都是 16 个窗口；每个数是 100 步、三遍测量的中位数，三遍之间最多差 6 %。

| | 参数量（ETTm1 / ECL） | 训练一步 ms（ETTm1 / Weather / ECL） | 一次预测 ms（ETTm1 / ECL） | 训练显存 MiB（ETTm1 / ECL） | 更新步数 × 每步时间，min（ETTm1 / ECL） |
|---|---|---|---|---|---|
| T-Mamba | 250k / 1.69M | 47 / 54 / 62 | 12.5 / 16.5 | 29 / 427 | 2.4 / 3.1 |
| OLinear | 4.52M / 5.94M | 8.1 / 7.5 / 29 | 2.2 / 9.2 | 103 / 508 | 1.7 / 8.2 |
| S-Mamba | 1.41M / 2.23M | 12.1 / 12.1 / 24 | 4.1 / 6.9 | 53 / 498 | 1.3 / 4.6 |
| CMamba | 464k / 1.06M | 待 GPU | 待 GPU | 待 GPU | 待 GPU |
| iTransformer | 1.10M / 1.63M | 7.8 / 8.0 / 27 | 2.3 / 7.6 | 45 / 648 | 0.8 / 5.1 |
| TimeMixer | 75k / 78k | 25 / 25 / 68 | 7.4 / 25 | 53 / 1558 | 1.8 / 13 |
| PatchTST | 416k / 549k | 7.9 / 7.9 / 128 | 2.3 / 35 | 46 / 1738 | 0.8 / 24 |

- **单步速度不是它的长处**。变量少时 T-Mamba 比测过的基线都慢：ETTm1 上训练一步 47 ms，其他模型 8–25 ms。可能的原因是它由两条流、许多小运算组成，Mamba-3 层也没有编译好的 CUDA 核。这个时间几乎不随变量数增长：Traffic 上取 10 到 400 个传感器都是 62–63 ms，862 个时 110 ms，这时 iTransformer、TimeMixer、PatchTST 比它慢，S-Mamba 和 OLinear 比它快。ECL（321 个变量）上只有 TimeMixer 和 PatchTST 比它慢。
- **训练显存比测过的基线都少**，三个数据集都是如此；参数比 OLinear 和 S-Mamba 少。
- **更新步数少**：T-Mamba 固定最多 3000 步，基线要把数据过几遍直到早停，在 ECL 上是 11380–17070 步（CMamba 还没有在 ECL 上训练过，在 ETTm1 上它 2148 步就早停了）。按每步 16 个窗口折算，和测过的基线比，ECL 上整个训练 T-Mamba 最短，ETTm1 上最长。另外还要做一次闭式辨识，在 CPU 上算，28–103 秒，占 1.2–2.1 GB 内存。

以前在 4 核 CPU 上测得的结论（ECL 上它最快）在 GPU 上不成立。

**鲁棒性**：模型在干净数据上训练，测试时干扰窗口。噪声的单位是训练段的标准差；缺失的值用最后一个已知的值代替；尖峰是 ±5 个标准差。T-Mamba 是 3 个种子的平均。

| 测试 MSE 的升幅 | 噪声 0.5，ETTm1、ETTm2 | 缺失 50 %，ETTm1、ETTm2 | 尖峰 5 %，ETTm1、ETTm2 | 噪声 0.5，Weather | 缺失 50 %，Weather | 尖峰 5 %，Weather |
|---|---|---|---|---|---|---|
| T-Mamba | +7.7 % | +1.9 % | +36 % | +199 % | +1.8 % | +924 % |
| OLinear | +14 % | +2.5 % | +79 % | +474 % | +2.1 % | +1247 % |
| S-Mamba | +22 % | +1.6 % | +143 % | +19 % | +2.7 % | +70 % |
| CMamba（CPU） | +15 % | +2.8 % | +89 % | +116 % | +2.5 % | +269 % |
| iTransformer | +22 % | +1.7 % | +148 % | +16 % | +2.7 % | +56 % |
| TimeMixer | +29 % | +2.8 % | +169 % | +74 % | +2.2 % | +394 % |
| PatchTST | +10 % | +2.7 % | +81 % | +13 % | +2.3 % | +25 % |

ETTm1、ETTm2 是四个预测长度的平均，Weather 是 96 步。按这个平均，ETTm1 和 ETTm2 上几乎每种干扰、每个强度下，T-Mamba 的 MSE 和 MAE 都最低；例外是 ETTm2 的干净窗口和缺失 10 % 时，OLinear 的 MSE 低不到 0.5 %。干扰越强，T-Mamba 的领先越多。单个长度上，OLinear 有时更好：ETTm2 从 192 步起，干扰较弱时，最多好 1.3 %；CMamba 在 ETTm2 的 720 步、干净窗口和噪声 0.1 时低不到 0.2 %。Weather 上加强噪声或尖峰时，T-Mamba 的误差升得比 OLinear 以外的基线都多：气压这类很光滑的变量，预测会沿着最后几步的走势往前推，也就把干扰一起推了出去（噪声 0.5 时，这一个变量占升幅的 48 %）；领先–跟随关系又用到几乎相同的变量之差，例如气温和位温。

**超参数敏感性**：每次只改一个，96 步，3 个种子，ETTh1、ETTh2、ETTm1、Weather、Exchange。

| 超参数 | 取值（* 为默认） | 五个数据集平均 MSE 的变化 |
|---|---|---|
| 学习率 | 0.00025 / 0.0005 / 0.001\* / 0.002 | +0.7 % / +0.3 % / 0.0 % / −0.1 % |
| 扫描的通道数 | 16 / 32\* / 64 / 128 | +0.3 % / 0.0 % / −0.2 % / −0.2 % |
| 状态维数 | 4 / 8\* / 16 / 32 | 0.0 % / 0.0 % / +0.1 % / 0.0 % |
| Mamba-3 层数 | 1\* / 2 / 3 / 4 | 0.0 % / −0.1 % / −0.1 % / −0.3 % |
| 候选领先变量数 | 2 / 4 / 8\* / 16 | +0.2 % / 0.0 % / 0.0 % / +0.1 % |
| 镜像窗口数 | 100 / 300 / 1000\* / 3000 | 0.0 % / 0.0 % / 0.0 % / +0.1 % |

默认值在全部 30 个组合（参数 × 数据集）里，MSE 和 MAE 和最好的取值都相差不到 1 %。变化最大的一次是 Weather 上学习率降到四分之一，MSE +2.2 %（步数固定，还没有训练完）。Weather 和 ETTm1 上默认值不是最好的：通道更多或层数更多，两种误差都还能低一些，最多 0.9 %。五个数据集统一只改一处的话，4 层最好（测试 MSE 平均 −0.3 %，验证误差选中的也是它）。默认值在这些实验之前就定了，没有因此改动。

**个例**：窗口按不偏向任何模型的规则选取，图见论文附录 E。ETTm2、ETTm1、Exchange 三行的五个模型都是在 CPU 上训练的；ECL 一行是 GPU 上的旧名单，当时有 DLinear，没有 CMamba。下表是这一个变量在全部测试窗口上的误差。单个窗口的名次可以很不一样：按规则选出的窗口（误差居中的那一个）里，Exchange 上 T-Mamba 和 OLinear 并列最好，ETTm1 上 T-Mamba 第三，ECL 上只比 S-Mamba 好，ETTm2 上五个模型里最差（0.130，其他 0.006–0.066）：那天油温在夜里不降反升，T-Mamba 按日周期预测它会下降。

| 全部测试窗口上这一个变量的 MSE | T-Mamba | OLinear | S-Mamba | CMamba | iTransformer | T-Mamba 误差最低的窗口 |
|---|---|---|---|---|---|---|
| ETTm2，油温 | **0.065** | 0.069 | 0.077 | 0.073 | 0.085 | 42 % |
| ETTm1，HUFL | **0.576** | 0.590 | 0.619 | 0.617 | 0.622 | 34 % |
| ECL，第 321 个用户 | **0.197** | 0.207 | 0.234 | 待 GPU | 0.253 | 30 % |
| Exchange，最后一列 | **0.066** | 0.069 | 0.070 | 0.071 | 0.068 | 29 % |

按全部变量算，Exchange 的 96 步上 PatchTST（0.080）和不在这六个基线里的 DLinear（官方原版，0.077）的 MSE 都比 T-Mamba（0.081）低；ECL 的 96 步上 OLinear（0.1306）和 T-Mamba（0.1309）持平；ETTm1、ETTm2、Weather 的 96 步上，T-Mamba 比自己训练的所有基线都低。

## 使用

```bash
pip install -r requirements.txt            # torch 和 numpy；有 g++ 时会自动编译 Mamba-3 的 CPU 核，没有也能运行

# 把常用的数据文件（ETTh1.csv、weather.csv、electricity.csv、traffic.csv、solar_AL.txt、PEMS04.npz …）放进 dataset/
python -m tmamba.data --data_dir dataset   # 列出找到的数据集；加 --convert 另存一份读得更快的副本

python -m tmamba.train --data ETTm1 --pred_len 96 --data_dir dataset
python -m tmamba.train --data Traffic --pred_len 720 --data_dir dataset --device cuda      # 其余脚本也有 --device
python -m tmamba.train --data Weather --pred_len 96 --data_dir dataset --save weather.pt   # 保存权重，用 load_state_dict 读回

python scripts/benchmark.py --data_dir dataset --jobs 4 --out results/benchmark.jsonl      # 整个基准
python scripts/table.py results/benchmark.jsonl                                            # 结果表；--full 列出每个预测长度
python scripts/identify.py --data_dir dataset                                              # 只做闭式辨识，不训练：找到了什么，误差多少

python examples/synthetic_lag.py           # 时延已知的合成序列：模型用上了滞后关系的多少
python -m tmamba.noaa --out dataset/noaa_pressure.npz && python examples/air_pressure.py   # 十个机场的气压：谁领先谁
python tests/test_tmamba.py                # 自检，约一分钟，不需要数据
python tests/test_studies.py               # 下面几个脚本的自检
python tests/test_relations.py             # scripts/relations.py 的自检
```

和基线比较速度、鲁棒性和单个预测的脚本。基线的模型代码不在本仓库里，从本地的官方代码读取：`--olinear` 是 [OLinear](https://github.com/jackyue1994/OLinear) 的克隆，`--cmamba` 是 [CMamba](https://github.com/zclzcl0223/CMamba) 的克隆，`--code` 是含有 `src/model/{S_Mamba,iTransformer,TimeMixer,PatchTST}.py` 和 `src/layers` 的目录（Time-Series-Library 的结构）。

```bash
BASE="--data_dir dataset --olinear ../OLinear --cmamba ../CMamba --code ../baselines"
python scripts/baselines.py OLinear --data ETTm1 --pred_len 96 $BASE --out results/baselines.jsonl --save olinear.pt        # 训练一个基线
python scripts/efficiency.py OLinear --data ETTm1 --pred_len 96 $BASE --threads 4                                           # 参数量、每步耗时、内存；机器上不要同时跑别的程序
python scripts/robustness.py OLinear --data ETTm1 --pred_len 96 $BASE --weights olinear.pt                                  # 测试窗口加噪声、缺失或尖峰
python scripts/case_study.py --data ETTm1 --variate 0 $BASE --weights T-Mamba=tmamba.pt OLinear=olinear.pt --out case.json  # 单个变量的预测，以及 T-Mamba 各部分的贡献
python scripts/relations.py host --data fixed drift --places none input output $BASE --out results/placement.jsonl          # 滞后信息加在 S-Mamba 的什么位置
python scripts/relations.py LightMTS --data NOAA --lift ../LIFT $BASE --out results/relations.jsonl                         # LIFT 的领先–滞后模块；VAR 是向量自回归
```

`--lift` 是 [LIFT](https://github.com/SJTU-DMTai/LIFT) 官方代码的克隆。训练脚本都有 `--seq_len`（窗口长度，默认 96）。窗口更长时，T-Mamba 的自由响应里随时刻变化的那一部分仍然只读最后 96 步，其余部分读整个窗口；这条规则对所有数据集相同，96 步时没有任何区别。

S-Mamba 和 CMamba 用到的 Mamba-1 扫描在 CPU 上没有官方的快速实现，`scripts/mamba1_cpu.cpp` 补上了这一块（和 PyTorch 算子版的输出、梯度一致，见 `tests/test_studies.py`），否则速度比较对它们不公平。在 GPU 上两个模型都用官方 `mamba_ssm` 的 CUDA 核；CMamba 自己的代码是用 PyTorch 算子写的同一个扫描。

### 在 GPU 上跑全部实验

`scripts/gpu.sh` 依次跑完整个基准和所有研究，数据集、预测长度和各项设置与 [results/README.md](results/README.md) 里的相同。结果写到 `results/gpu/`，不会覆盖仓库里的记录。

```bash
mkdir -p dataset && ln -s /你的数据目录 dataset/raw           # 数据已经在别处时建一个链接就行，子目录随意
python -m tmamba.data --data_dir dataset --convert            # 列出找到的数据集，在 dataset/ 里另存一份读得更快的副本，不改原文件
git clone https://github.com/jackyue1994/OLinear ../OLinear
git clone https://github.com/zclzcl0223/CMamba ../CMamba
git clone https://github.com/SJTU-DMTai/LIFT ../LIFT          # 只有 relations 这一部分用到
export DATA=dataset CODE=../baselines OLINEAR=../OLinear CMAMBA=../CMamba LIFT=../LIFT     # 前四个就是上面的 --data_dir、--code、--olinear、--cmamba
bash scripts/gpu.sh check                                     # 先做这一步：GPU、自检、数据文件，每个模型在 GPU 上训练两步
bash scripts/gpu.sh                                           # 全部；也可以只跑几部分，例如 bash scripts/gpu.sh benchmark efficiency tables
```

- 各部分是 `check benchmark baselines efficiency ablation robustness sensitivity lookback cases extras relations tables`，脚本开头有说明。已有的结果会跳过，中断后重新运行同一条命令就接着跑。某条命令失败不影响其他命令，脚本最后会列出失败的命令。`PRINT=1 bash scripts/gpu.sh` 只列出全部命令（五百多条），不执行；后面加部分的名字就只列出那几部分。
- `JOBS`（默认 4）是同时训练的任务数，显存不够就调小；`THREADS`（默认 1）是每个任务的 CPU 线程数。T-Mamba 的闭式辨识始终在 CPU 上算，所以 CPU 核数也决定总时间。
- 效率实验（`efficiency`）进行时，GPU 上不要有别的程序。
- 基线在长窗口、多变量时可能放不进显存（例如 720 步的 PatchTST 跑 ECL）。`scripts/baselines.py` 遇到显存不足时，把一个批次拆开算梯度，再合起来更新一次：更慢，梯度不变（只有 PatchTST 的 BatchNorm 会因此按拆开后的小批次计算统计量）。
- 只有 S-Mamba 和 CMamba 需要官方的 `mamba_ssm`（带 CUDA 核）。没有它时它们的误差仍然有效，但训练慢得多、更占显存，耗时不是它们真实的水平；脚本会提示，并在效率的记录里标成 `S-Mamba (PyTorch)`、`CMamba (PyTorch)`。在 Python 3.12、torch 2.8.0（CUDA 12.8）上这样安装：

  ```bash
  conda install -c conda-forge cuda-nvcc=12.8 && conda deactivate && conda activate 环境名       # 编译器；大版本要和 torch 的 CUDA 一致
  pip install einops setuptools wheel packaging ninja "transformers<5"                         # transformers 5 里没有 mamba_ssm 2.2.6 要导入的名字
  CUDA_HOME=$CONDA_PREFIX MAMBA_FORCE_BUILD=TRUE pip install mamba-ssm==2.2.6.post3 --no-build-isolation      # 编译要几十分钟；2.3.2 要求的 triton 和 torch 2.8 冲突
  python -c "import torch, selective_scan_cuda, mamba_ssm"                                     # 没有输出就是装好了
  ```

  不加 `MAMBA_FORCE_BUILD=TRUE` 时，它先到 GitHub 上找现成的安装包，找不到再编译，连不上 GitHub 就报错。

### 还缺的 GPU 实验

仓库里 `results/` 的记录来自 GPU。下面几项还没有 GPU 结果，按重要程度排列：

| 部分 | 内容 | 训练次数 | 现在的情况 |
|---|---|---|---|
| `baselines` | 新加入的基线 CMamba：ETTm1、ETTm2 的四个长度，Weather、Exchange、ECL 的 96 步 | 11 | 只有 CPU 结果，在 `results/cpu/`；ECL 还没有训练过 |
| `efficiency` | CMamba 的参数量、耗时和显存（9 行），随变量数的增长（7 行）。要和已有的记录比较，得用同一种显卡（L4） | 不训练 | 从来没有测过 |
| `robustness` | CMamba 在 9 个任务上的鲁棒性（99 行），Weather 每个变量的误差（2 行） | 不训练 | 只有 CPU 结果，在 `results/cpu/` |
| `cases` | 四个个例，换成现在的五个模型 | 没有权重的模型重新训练，最多 16 | ETTm2、ETTm1、Exchange 的新名单只有 CPU 结果，在 `results/cpu/cases/`；ECL 还是 `results/cases/` 里的旧名单（有 DLinear，没有 CMamba） |
| `lookback` | 窗口 48 / 192 / 336 / 720 步，预测 96 步，ETTm1、Weather、ECL：T-Mamba 3 个种子，六个基线各 1 个种子（96 步的用上面 `baselines` 的） | 36 + 72 | 从来没有跑过 |
| `ablation` | PEMS03、PEMS07 上去掉变量间关系、去掉选择（12 步），补齐 13 个数据集的消融表 | 4 | 从来没有跑过 |
| `extras` | 时延已知的合成序列（40 次）、气压上的三个变体（27 次）和谁领先谁的分析（6 次）、滚动起点评估（54 次）、PEMS08 每个传感器的误差（4 次） | 131 | 只有 CPU 结果，在 `results/cpu/` |
| `relations` | 滞后信息加在 S-Mamba 的不同位置（176 次）、LIFT（32 次）、OLinear 在气压上（18 次）；向量自回归没有训练，闭式求解 | 226 | 只有 CPU 结果，在 `results/cpu/` |

一条命令补齐，先把已有的记录复制过去，它们就不会重跑：

```bash
mkdir -p results/gpu && cp -r results/*.jsonl results/cases results/gpu/
bash scripts/gpu.sh check                                                                 # 环境变量同上
bash scripts/gpu.sh baselines efficiency robustness cases lookback ablation extras relations tables       # 也可以一部分一部分地跑，只是 robustness 和 cases 要在 baselines 之后
```

- `baselines`、`robustness`、`extras` 和 `relations` 的结论预计不会因为换成 GPU 而改变：92 次在两种机器上都跑过的训练（同一任务、同一种子），误差平均只差 0.23 %（MSE）和 0.09 %（MAE），最多 1.7 % 和 0.5 %（都是 T-Mamba 的训练）。`lookback` 是全新的实验，没有结果可以参考。窗口越长，T-Mamba 在 CPU 上的闭式辨识越久：ECL、720 步在 CPU 上实测（2 个线程，机器上还有别的任务）18 分钟、2.8 GB 内存。默认同时训练 4 个任务，内存不够时用 `JOBS=2`。
- 可选：消融（PEMS08 的一组除外）和自己训练的基线目前都只有 1 个种子。多跑几个种子用 `scripts/benchmark.py` 的 `--seeds` 和 `scripts/baselines.py` 的 `--seed`。
- 这几部分的命令只在模拟的 GPU 上走过一遍（每个模型只训练几步），没有在真的 GPU 上跑过，所以请先运行 `check`。最占显存的是 720 步窗口的 ECL：按中间结果的大小估计，16 个窗口训练一步，TimeMixer 要 10 GB 左右，PatchTST 要 20 GB 以上，24 GB 的显卡放不下时会自动拆开。这两个任务在模拟时也没有走完，因为那台机器的内存不够。
- 跑完之后，把 `results/gpu/` 里的文件按原来的名字放进这里的 `results/` 和论文仓库的 `results/`（不用带 `weights/`）。一次运行有了 GPU 结果，论文的脚本就不再用 `results/cpu/` 里的那一次；回看长度的图也由它画出来。

已有的 675 次 T-Mamba 训练（基准、消融、敏感性）在 L4 上每次 1–9 分钟，包括 CPU 上的闭式辨识和测试；小任务同时跑几个，所以这不是单独运行的速度，那要看上面的效率表。
不同机器上的结果不会逐位相同，差别见上一段。在 CPU 上用 1 个线程（`--threads 1`，`scripts/benchmark.py` 的默认值）时结果基本可以重复：同一台机器上重跑 32 个任务，31 个的误差四位小数完全相同，只有 ECL 的 MSE 和 MAE 各差 0.0001（`results/cpu/repeated.jsonl`）。

在自己的数据上：

```python
import torch
from tmamba import TMamba

# x_train [T, N]：按训练集标准化的序列；clock [T]：每一行的时间步编号；day_len：一天多少步
model = TMamba(seq_len=96, pred_len=96, n_vars=x_train.shape[1], day_len=24)
model.identify(x_train, clock)             # 闭式部分，不训练就能直接预测
y = model(window, t0)                      # window [B, 96, N]，t0 [B]：窗口第一行的编号  ->  [B, 96, N]
model.found()                              # 辨识的结果：周历解释多少方差，多少变量有领先变量，等等
model.belief                               # 每个变量对流 1（携带状态）的信任程度，train.fit 或 model.weigh 之后有效
model.streams[0].leadlag.driven[:, 1]      # 哪些变量被判定有领先变量
model.streams[0].leadlag.leader            # 每个变量的 8 个候选领先变量
```

## 评测协议

- 回看 96 步（回看长度的实验除外），划分和常用设置一致：ETT 用前 20 个月按 12 / 4 / 4，PEMS 60 / 20 / 20，其余 70 / 10 / 20；用训练集的均值和标准差标准化。
- 测试误差在**全部**测试窗口上计算，不丢弃最后一个不完整的批次；轮数和两条流的权重只由验证集决定。
- 模型只看窗口内的 96 个观测和窗口所处的时刻（一天、一周中的位置）；不使用窗口之前的观测。
- 损失函数和 OLinear 相同：按 h^(−1/2) 加权的绝对误差；另加闭式求解选定的先验（岭惩罚）。

## 局限

- **时滞关系只在变量之间真的有传播时有用**。ETTh1、ETTh2、ETTm2、Exchange 的变量同涨同落或互不相关，检验没有接受任何领先变量，这部分自动为零。
- **规模**：基准每个任务 3 个种子；消融和自己训练的基线只有 1 个种子。每个任务最多 3000 步。
- **窗口长度**：全部结果都用 96 步的窗口，更长或更短的窗口还没有结果（[还缺的 GPU 实验](#还缺的-gpu-实验)里的 `lookback`）。
- **PEMS03 上比 OLinear 差**：MSE +6.6 %，是 13 个数据集里落后最多的一个。
- **单步速度**：在 GPU 上，变量少时每一步比测过的基线都慢。
- **结果表里的基线是引用的**。自己训练的基线只用在效率、鲁棒性和个例里：1 个种子，除 OLinear 和 CMamba 外没有按数据集调参。
- **不抗强噪声**：训练和选择都在干净数据上。Weather 上窗口加标准差 0.5 的噪声时，MSE 升高 199 %；5 % 的值跳变 ±5 个标准差时升高 924 %。六个基线里只有 OLinear 升得更多。
- **开发时能看到测试误差**。配置按验证误差选择，但稳妥的做法是在没有参与开发的数据上再验证一次。
- 模型读取时间戳（一天、一周中的位置），OLinear 不读。周历在辨识之后固定，周期改变时需要重新辨识（闭式，几秒到几分钟）。
- 名称：医学图像领域已有一个同名的 T-Mamba（[牙齿分割，2024](https://arxiv.org/abs/2404.01065)），和本项目无关。

## 文件

| 路径 | 内容 |
|---|---|
| `tmamba/model.py` | 两条流、它们的权重和唯一的一套默认配置 |
| `tmamba/identification.py` | 交叉验证、一个标准误规则和两个标准误的检验 |
| `tmamba/mamba3.py`、`mamba3_cpu.cpp` | Mamba-3 层：PyTorch 版和等价的 C++ CPU 核 |
| `tmamba/train.py`、`tmamba/data.py`、`tmamba/noaa.py` | 训练、数据读取、气压数据的下载 |
| `scripts/`、`tests/`、`examples/` | 基准、研究与制表，测试，例子 |
| `results/` | 原始记录：直接放在这里的来自 GPU，`results/cpu/` 里的目前只有 CPU 上的 |
| `T-Mamba-results-only.zip` | GPU 结果的原始压缩包，`results/` 里的 GPU 记录取自这里，数值未改 |

论文草稿：[t-mamba-paper](https://github.com/unforgettablerep/t-mamba-paper)。
