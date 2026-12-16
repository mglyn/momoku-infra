# Mix9 训练后半程与价值损失对照

## v9.1 的八个 EMA 快照

固定 v7 数据、B1024 配方。使用 CPU FP32 原始 Mix9s 前向，
筛掉与训练集有完全相同或 D4 等价棋盘的局面。两个集合分别是
1,554 个 Oracle v2 参考局面和 691 个来自历史对局的中盘局面。
后者包含按评估值剧变挑选的样本，不能代表自然对局分布。

| S1 步数 | 参考集胜率 MSE | 参考集策略 Top-3 | 实战集胜率 MSE | 实战集策略 Top-3 |
|---:|---:|---:|---:|---:|
| 24,000 | .059419 | 72.78% | .052678 | 67.15% |
| 48,000 | .056562 | 72.84% | .051281 | 68.02% |
| 72,000 | .055549 | 73.55% | .051909 | 68.16% |
| 96,000 | .055073 | 73.87% | .051633 | 68.89% |
| 120,000 | .055260 | 73.75% | .051681 | 69.75% |
| 144,000 | .055570 | 74.20% | .051773 | 69.03% |
| 168,000 | .055462 | 74.07% | .052035 | 69.18% |
| 192,000 | .055419 | 74.32% | .052082 | 69.03% |

从 96k 到 192k，按同一局面配对计算的 MSE 变化分别为
+0.000346 和 +0.000449。用逐行标准误乘 1.96 估计，误差范围分别为
±0.001317 和 ±0.001878。局面间可能相关，这些数值只用于描述。
现有结果不足以证明后半程过拟合，也不支持继续单纯增加训练步数。

在 799 个去重的参考集中盘局面上，v9.1 导出后的 MSE 为 .08201，
官方 Mix9 为 .07107。以 50% 为中心拟合一个线性缩放系数，v9.1
在同一批局面上的 MSE 最低只能降到 .08191。按教师得分分桶，
444 个得分不高于 10% 或不低于 90% 的局面，v9.1 和官方 MSE
分别为 .12004 和 .10356。该分桶描述的是教师信心，不能据此断定标签正确。

## 实验设计

检验在已有的 v9.1 终版上增加大误差样本的价值梯度能否提升实战棋力。
两路均加载 56,000 步 S2 EMA，SHA-256 为
`e93726fda0fedff5e07d9f2cbba308c11eabeb1cb77208f1183d6f4a9acdcf93`。
都重新初始化 AdamW 和学习率调度器，保留映射、价值头、策略头和两个码本。
全量 v7 数据，初始学习率 0.0001，余弦退火，batch 1024，4,096 步，
EMA 0.998，种子 20261216。RTX 5090 使用 KeOps 码本查找。

- control 使用原始 W/L/D KL。
- residual 对每个局面计算预测得分和训练目标得分的绝对差 e。
  得分为胜率加一半和率。将权重设为 1 + 2 × min(e, 0.5)，
  除以批内平均权重，停止对权重反向传播。最高权重为最低权重的两倍。
- 只改变训练期价值损失。保留原始验证目标、策略损失、码本损失和导出格式。
  加权训练损失与对照组的未加权训练损失不可直接比较。
- 两组都使用最后一步 EMA。原始与去重的离线基准均保留。
  两个导出通过检查后，首要对照为 residual 对 control 真时钟 STC。
  挑战 v7 另行对战，仅在对 v7 的 STC 过关后进入留出 LTC。

## 复现

从 infra 根目录运行。先按照 [Mix9 诊断](MIX9_DIAGNOSTICS.md)
生成去重后的评测副本。曲线脚本读取包含 stage1.yaml 和 mix9s/ckpts/ 的目录。
使用独立的训练器副本，版本见 [Mix9 训练包](../training/models/mix9/README.md)。
配套数据和输入 EMA 由本地提供，不写入 Git。

```bash
export PYTHONPATH="$PWD:$TRAINER"
PY="$TRAINER/.venv/bin/python"
CUDA_VISIBLE_DEVICES=-1 "$PY" eval/s1_curve.py --run "$S1" \
    --oracle "$ORACLE_EXCLUSIVE" "$DECISIONS_EXCLUSIVE" --output "$CURVE"
git -C "$TRAINER" apply --ignore-whitespace "$PWD/patches/trainer-residual.patch"
CUDA_VISIBLE_DEVICES=-1 "$PY" tests/verify_residual.py
CUDA_VISIBLE_DEVICES=-1 "$PY" training/scripts/prepare_residual.py \
    --data "$BLENDED_V7" --ema "$EMA" --out "$PAIR"
TRAINER_DIR="$TRAINER" PAIR="$PAIR" bash training/scripts/train_residual.sh
```

在 whj 上运行训练命令时通过 gpu run 预约。原始验证集存在重复，
解释结果时优先看去重集和审计通过的实战。

## 4,096 步导出后的配对检查

使用同一 Momoku AVX2 引擎 1c1bb84，分别读取两份 EMA 导出文件。分析单位为局面。
同一场对局的中盘和残局按 g 编号合并，STC 实战样本按开局合并双方与两个颜色。
参考集中的开局每个 ID 独立成组。对差值按组求中心化残差之和，再计算聚类标准误。
区间为点估计加减 1.96 倍标准误，只用于诊断。不同组也可能相关。

| 集合 | 局面数 / 组数 | 对照 MSE | 价值加权 MSE | 差值的近似 95% 区间 |
|---|---:|---:|---:|---:|
| 去重参考集 | 1554 / 582 | .055522 | .055134 | [−.001034, +.000256] |
| 去重实战集 | 691 / 153 | .051740 | .051284 | [−.001120, +.000208] |

原始验证价值损失从 .142184 升至 .143783。外部集合的 MSE 点估计小幅下降，
两个差值区间都包括零。原始验证目标使用混合标签，外部参考使用高访问量搜索。
记录导出 SHA-256，便于核对比赛用的文件。

- 对照组 `b4e43b6d82778e9409c086386a6ce39aa8a29838170a777967069bff6fb457db`
- 价值加权组 `d288d80a0c3d311faaa728e1e10138503ba634a02533fbc7d56a3974b85fe179`

```bash
python eval/paired_weights.py --engine "$ENGINE" --oracle "$ORACLE_EXCLUSIVE" \
  --base "$PAIR/control/model.bin.lz4" --candidate "$PAIR/residual/model.bin.lz4" \
  --output "$OUT/residual.json"
```

## 独立的开局策略加权实验

在 455 个去重开局上，v7 的 Top-1 为 47.69%，官方 Mix9 为 54.29%。
按局面配对后的差值为 −6.59 个百分点，近似 95% 区间 [−10.45, −2.74]。
在 799 个中盘局面上，v7 的 Top-1 比官方高 1.25 个百分点。
据此额外测试一个策略损失权重。该参考集已参与实验设计，不能视为独立验证。

复用同一组 control，保持初始权重、种子、学习率、训练步数和数据一致，
关闭残差加权。以己方和对方两张棋盘输入平面上的总子数 n 估算阶段。
当 n ≤ 12 时策略 KL 权重为 2，n ≥ 24 时为 1，中间线性过渡。
除以批内平均权重，保留原有价值损失和验证口径。
用包含残差补丁的训练器独立副本，在已完成 control 的原目录执行。

```bash
export PYTHONPATH="$PWD:$TRAINER"
PY="$TRAINER/.venv/bin/python"
git -C "$TRAINER" apply --ignore-whitespace "$PWD/patches/trainer-opening-policy.patch"
CUDA_VISIBLE_DEVICES=-1 "$PY" tests/verify_opening.py
CUDA_VISIBLE_DEVICES=-1 "$PY" training/scripts/prepare_opening.py --pair "$PAIR"
OPENING_ONLY=1 TRAINER_DIR="$TRAINER" PAIR="$PAIR" bash training/scripts/train_residual.sh
```

两项筛选共用对照组，结果存在相关性。对照赛均用原始 STC 参数，各自到界。
只有对 v7 独立通过 STC 与留出 LTC 的版本才能替换基线。
