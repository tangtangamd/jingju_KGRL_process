# V6 Round 3 训练分析报告

**日期**: 2026-07-01  
**硬件**: NVIDIA L40 48GB, gpu-l40-1, SLURM job 12320  
**状态**: 首次完整执行 300 epoch，训练正常结束

## R3 配置

| 参数 | R1 | R2 | R3 |
|------|----|----|----|
| aria_edge_weight | 0.3 | 0.15 | **0.3** (恢复R1) |
| warmup_epochs | 0 | 15 | **5** |
| stage1/2/3 | 100/100/100 | 80/120/100 | 80/120/100 |
| scheduler | ReduceLROnPlateau | MultiStepLR | MultiStepLR (milestones=80,200, gamma=0.5) |
| early_stopping | patience=15 | 关闭 | 关闭 |
| inverse_relation_loss | 有bug(未触发) | 有bug(触发崩溃) | **已修复** |

## 训练结果

### Stage 1 (Epoch 1-80, KG-only InfoNCE)

| 指标 | R1 | R2 | R3 |
|------|----|----|----|
| Best MRR | 0.2944 (ep 70) | **0.3014** (ep 35) | 0.2753 (ep 80) |
| Best Hits@10 | **0.3911** | 0.3757 | 0.3814 |

R3 Stage 1 收敛速度介于 R1/R2 之间。Epoch 20 时 MRR=0.2475（R2 同期更高），最终在 epoch 80 达到 0.2753。MRR 在 epoch 50-80 之间振荡（0.24-0.27），未像 R2 那样持续上升。**Stage 1 80 epoch 对于本次随机种子偏短**——如果延长到 100 epoch 可能更接近 R1 水平。

### Stage 2 (Epoch 81-200, +aria +L_hier +warmup=5)

| 指标 | R1 | R2 | R3 |
|------|----|----|----|
| Best MRR | **0.3459** (ep 125) | 0.2889 | 0.2785 (ep 110) |
| Best Hits@10 | **0.4372** | 0.3964 | 0.4010 |
| 趋势 | 跃升 +5.1pp | 持续走低 | 平坦振荡 |

**R3 的 Stage 2 未复现 R1 的跃升效果。** MRR 在 0.23-0.28 区间持续振荡，最高仅 0.2785（相比 Stage 1 提升 +0.003，几乎为零）。尽管恢复了 aria_edge_weight=0.3 且缩短 warmup 至 5，Stage 2 表现仍接近 R2 的退化模式。

阶段切换时（epoch 80→81）：
- Loss 从 1.09 跳至 2.42（+122%）
- MRR 从 0.275 跌至 0.253（-8%）
- **MultiStepLR 在该边界将 LR 减半** (gamma=0.5)

### Stage 3 (Epoch 201-300, +recog +L_inv +L_alias +warmup=5)

| 指标 | R1 | R2 | R3 |
|------|----|----|----|
| Best MRR | — | — | 0.2377 (ep 245) |
| Best Hits@10 | — | — | 0.3541 |
| 执行状态 | 未进入 | CUDA 崩溃 | **首次完成** |

**inverse_relation_loss 修复有效，Stage 3 成功启动并完成 100 轮训练。** 但 MRR 从 Stage 2 的 0.25 水平进一步跌至 0.18-0.24 区间。recog + inv + alias 三项损失未能提升链接预测指标，反而拖累了整体性能。

阶段切换时（epoch 200→201）：
- LR 再次减半（MultiStepLR 第二个 milestone）
- MRR 从 0.246 暴跌至 0.181（-26%）
- 之后缓慢恢复至 0.20-0.24 区间，但从未回到 Stage 2 水平

### 最终测试集 (Test)

```
MRR:       0.2834
Hits@1:    0.2216
Hits@3:    0.3099
Hits@10:   0.3993
Best model: epoch 110 (Stage 2)
```

## R1 vs R2 vs R3 全貌对比

| 维度 | R1 | R2 | R3 |
|------|----|----|----|
| S1 最佳 MRR | 0.2944 | **0.3014** | 0.2753 |
| S2 最佳 MRR | **0.3459** | 0.2889 | 0.2785 |
| S3 最佳 MRR | — | — | **0.2377** |
| S3 执行 | 否 (early stop) | 否 (CUDA crash) | **是 (首次完成)** |
| Test MRR | **0.3469** | 无 | 0.2834 |
| Test Hits@10 | 0.4329 | 无 | 0.3993 |

## 根因分析：为何 R3 不如 R1

### 假设 1 (最可能): MultiStepLR 在阶段边界的 LR 减半是核心杀手

R1 使用 ReduceLROnPlateau，只有验证指标停滞才降 LR。R3 的 MultiStepLR 在 epoch 80 和 200 强制将 LR 减半——恰好与 Stage 2、Stage 3 开始时间重合。模型刚引入新损失项（aria, hier, recog, inv, alias），需要足够的学习率来适应扩展后的目标函数，但 LR 却在此刻被大幅削减。

**证据**:
- Epoch 80→81: LR×0.5 + Stage 2 开始 → Loss 跳变 +122%, MRR 跌 8%
- Epoch 200→201: LR×0.5 + Stage 3 开始 → MRR 暴跌 26%
- R1 的 ReduceLROnPlateau 未在阶段边界降 LR → Stage 2 MRR 跃升 +5.1pp

### 假设 2: Stage 1 长度偏短 (80 vs R1 100 epoch)

R3 Stage 1 最终 MRR 0.2753，低于 R1 的 0.2944。R2 在 epoch 35 就达到 0.3014 是特例（有利的随机种子），80 epoch 对于 R3 的种子不够。R1 在 epoch 70 才达到 0.2944，说明 Stage 1 需要更多时间。

### 假设 3: Stage 3 损失项 (recog+inv+alias) 实际无益于链接预测

R3 Stage 3 MRR 持续低于 Stage 2，意味着识别边（~80K 条弱监督信号）、逆关系、别名三项对 MRR 有负贡献。这些损失项可能：
- 与链接预测目标不完全对齐
- 权重需要进一步调低
- 识别边噪声过大（i_识别来自启发式匹配）

### 假设 4: warmup=5 虽然比 15 好，但仍不够

warmup=5 意味着前 5 个 Stage 轮次中新损失项权重线性增长。但 LR 已减半，即使权重全量生效，模型的学习能力已被压制。

## 关键教训

1. **不要在阶段边界降 LR**：新损失项加入时需要更高的 LR 来适应，而非更低。应保持 LR 不变，或仅在 MRR 停滞时才降。
2. **恢复 ReduceLROnPlateau**：R1 证明该策略是有效的。对于渐进训练，基于 plateau 的自适应调度比固定 milestone 更合理。
3. **Stage 3 损失项需重新评估**：recog+inv+alias 在 R3 中未显正面效果。考虑降低权重、仅保留最有信息量的识别边、或将 L_inv 替换为参数共享方案。
4. **Stage 1 恢复到 100 epoch**：R2 的 80 epoch 缩短是基于有利种子的特例，不具有普适性。
5. **inverse_relation_loss 修复有效**：可保留用于后续实验。

## R4 建议配置

```
scheduler = ReduceLROnPlateau  # 恢复 R1 策略，不在阶段边界强制降 LR
stage1/2/3 = 100/100/100       # 恢复 R1 的 epoch 分配
aria_edge_weight = 0.3         # 保持
warmup_epochs = 5              # 保持
early_stopping = 关闭           # 保持
recog_edge_weight = 0.05       # 降低 (从 0.1)
lambda_inv = 0.0               # 关闭 (或改为参数共享)
lambda_alias = 0.02            # 降低 (从 0.05)
```

## 附录：R3 完整训练曲线

```
Epoch   1 [S1] loss=1340.54 MRR=0.0225 H@10=0.0326
Epoch   5 [S1] loss=2.58    MRR=0.1415 H@10=0.2021
Epoch  20 [S1] loss=1.34    MRR=0.2475 H@10=0.2979
Epoch  40 [S1] loss=1.20    MRR=0.2425 H@10=0.3258
Epoch  60 [S1] loss=1.12    MRR=0.2647 H@10=0.3654
Epoch  80 [S1] loss=1.09    MRR=0.2753 H@10=0.3814  ← Stage 1 最佳
Epoch  85 [S2] loss=2.42    MRR=0.2533 H@10=0.3639  ← warmup 结束
Epoch 110 [S2] loss=1.18    MRR=0.2785 H@10=0.4010  ← R3 全局最佳
Epoch 150 [S2] loss=1.06    MRR=0.2499 H@10=0.3710
Epoch 200 [S2] loss=1.00    MRR=0.2455 H@10=0.3554  ← Stage 2 结束
Epoch 205 [S3] loss=1.10    MRR=0.1814 H@10=0.3071  ← warmup 结束，暴跌
Epoch 245 [S3] loss=1.03    MRR=0.2377 H@10=0.3541  ← Stage 3 最佳
Epoch 300 [S3] loss=1.02    MRR=0.1960 H@10=0.2933  ← 训练结束
```
