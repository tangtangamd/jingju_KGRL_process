# V6 Round 2 训练分析报告

**日期**: 2026-07-01  
**硬件**: NVIDIA L40 48GB, gpu-l40-1, SLURM job 12297

## 修改内容

| 变更 | R1 值 | R2 值 | 理由 |
|------|-------|-------|------|
| aria_edge_weight | 0.3 | 0.15 | 降低防止 KG 边被压制 |
| stage1_epochs | 100 | 80 | 缩短 Stage 1（KG 收敛快） |
| stage2_epochs | 100 | 120 | 延长 Stage 2 稳定期 |
| warmup | 无 | 15 epoch 线性预热 | 避免 Stage 切换 loss 跳变 |
| early_stopping | patience=15 | 关闭 | 确保完成全训练 |
| scheduler | ReduceLROnPlateau | MultiStepLR | 衰减更可控 |

## 训练结果

### Stage 1 (Epoch 1-80, KG-only InfoNCE)

| 指标 | R1 (epoch 70) | R2 (epoch 35) |
|------|---------------|---------------|
| Best MRR | 0.2944 | **0.3014** |
| Best Hits@10 | 0.3911 | **0.3757** |

R2 在 epoch 35 就达到 0.3014，比 R1 更快（R1 达到相近值需 70 epoch）。Stage 1 缩短到 80 epoch 是合理的。

### Stage 2 (Epoch 81-200, +aria +L_hier +warmup)

| 指标 | R1 (best epoch 125) | R2 (epoch 175-200) |
|------|---------------------|---------------------|
| Best MRR | **0.3459** | 0.2889 |
| Best Hits@10 | **0.4372** | 0.3964 |
| 趋势 | 跃升后振荡回落 | 持续走低 |

**R2 的 Stage 2 表现显著劣于 R1。** MRR 非但没有提升，反而从 Stage 1 的 0.30 跌至 0.23-0.29。

### Stage 3 (Epoch 201-300)

**未执行。** Epoch 201 刚进入 Stage 3，`inverse_relation_loss` 调用时 CUDA 崩溃。

## 崩溃原因

```
File "losses.py", line 147, in inverse_relation_loss
    r1 = rel_emb[inv_pairs[:, 0]]
    r2 = rel_emb[inv_pairs[:, 1]]
torch.AcceleratorError: CUDA error: device-side assert triggered
```

根本原因：`data.inv_edges` 是 `[M, 3]` 三元组 (h, r, t)，但 `inverse_relation_loss` 错误地按 `[P, 2]` 关系对索引。取 `inv_pairs[:, 0]` 时拿到的是 head **node ID**（最大 39689），去索引只有 29 行的 relation embedding 表，触发 CUDA 越界断言。

**修复**（已在 `/tmp/v6_fix_losses.py`）：自动检测输入格式，三元组提取 relation 列，加越界保护。

## Stage 2 为何退化？主要假设

**假设 1 (最可能): aria_edge_weight 过低。** R1 用 0.3，R2 降为 0.15。a_对应 8635 条边的信号被削弱到不足，无法有效驱动跨模态对齐。证据：R1 Stage 2 跃升 +5.1pp MRR，R2 反而下降。

**假设 2: 预热时间长。** 15 epoch 预热意味着前 15 个 Stage 2 epoch（81-95）的 aria 和 hier 信号被大幅衰减，相当于 Stage 2 有效训练时间只有 105 epoch。

**建议**: R3 恢复 `aria_edge_weight=0.3`，保持 5 epoch 短预热。

## R1 vs R2 对比

| 维度 | R1 | R2 |
|------|----|----|
| Stage 1 最高 MRR | 0.2944 | **0.3014** |
| Stage 2 最高 MRR | **0.3459** | 0.2889 |
| 训练完整度 | 200 epoch (early stop) | 200 epoch (crash) |
| Stage 3 执行 | 否 | 否（进入即崩溃） |
| 最终测试 MRR | **0.3469** | 无（崩溃） |

## 结论

1. **Stage 1 改进有效**：缩短到 80 epoch 合理，MRR 收敛更快
2. **aria_weight=0.15 是失败的**：a_对应边信号过弱，应恢复 0.3
3. **inverse_relation_loss bug**：R1 也潜伏了这个 bug，只是没触发（R1 在 Stage 2 就 early stop 了）
4. **预热机制本身正确**：缩短到 5 epoch 即可
5. **关闭早停正确**：R1 因早停在 Stage 2 结束就停了，R3 需要跑满 300 epoch

## R3 建议配置

```
aria_edge_weight = 0.3   # 恢复 R1 值
warmup_epochs = 5        # 缩短预热
stage1/2/3 = 80/120/100  # 保持不变
early_stopping = 关闭    # 保持不变
```

修复文件已就位：`/tmp/v6_fix_losses.py`, `/tmp/v6_fix_config.py`, `/tmp/v6_fix_train.py`
一键启动：`bash /tmp/v6_deploy_r3.sh`
