# V6 本体显式引导的表示学习方案

基于RGAT + ComplEx + Poincaré双曲嵌入 + BGE-M3文本编码 + 统一InfoNCE对比学习框架的京剧知识图谱多模态表示学习pipeline。

## 架构概览

```
                    ┌─────────────────────────────────┐
                    │        V6Model (v6_model.py)     │
                    │                                  │
  ┌──────────┐      │  ┌────────────┐  ┌───────────┐  │
  │ BGE-M3   │──────┼──│ Text Proj  │  │  ComplEx  │  │
  │ (1024d)  │      │  │ 1024→128   │  │  Decoder  │  │
  └──────────┘      │  └────────────┘  │  (256d)   │  │
                    │                  └─────┬─────┘  │
  ┌──────────┐      │  ┌────────────┐        │        │
  │ Timbre   │──────┼──│Timbre Proj │   Link Pred   │
  │ (64d)    │      │  │  64→128    │   Scores       │
  └──────────┘      │  └────────────┘                │
                    │                  ┌───────────┐  │
  ┌──────────┐      │  ┌────────────┐ │  Poincaré │  │
  │ Image    │──────┼──│ Image Proj │ │  Hyperbolic│  │
  │ (768d)   │      │  │ 768→128    │ │  Init      │  │
  └──────────┘      │  └────────────┘ └───────────┘  │
                    │        ↓                         │
                    │  ┌──────────────────┐           │
                    │  │ RGAT Encoder     │           │
                    │  │ K=4 heads, B=8   │           │
                    │  │ L=1 layer        │           │
                    │  └──────────────────┘           │
                    └─────────────────────────────────┘
```

**核心组件**:
- **RGAT** (关系感知图注意力网络): K=4注意力头, B=8基分解, 处理行当节点度18,814的hub问题
- **ComplEx解码器**: 复数嵌入 d→2d=256 双线性评分
- **Poincaré双曲嵌入**: 16d→128d, 在IS_A层次结构上预训练500轮
- **BGE-M3文本编码器**: 1024d→128d, 离线编码39,689节点文本属性
- **统一InfoNCE损失**: 替换V5的6项手工加权损失, 批内负采样

## 文件说明

### 核心模块 (`v6_model/`)

| 文件 | 说明 | 行数 |
|------|------|------|
| `config.py` | V6Config数据类, 所有超参数 (d, heads, bases, tau, lambda等) | 84 |
| `data_loader.py` | Neo4j图加载 + Milvus向量加载, V6GraphData数据结构, train/val/test划分 | ~550 |
| `train.py` | 3阶段渐进训练主pipeline (`run_training`入口), warmup + MultiStepLR | 399 |
| `evaluate.py` | 链接预测评估: MRR, Hits@1/3/10 (双ranking: 头+尾) | 134 |
| `losses.py` | InfoNCE对比损失 + 层次/逆关系/别名结构正则 | ~170 |
| `hyperbolic.py` | Poincaré球双曲嵌入训练 (Nickel & Kiela方法) | ~170 |
| `text_encoder.py` | BGE-M3离线文本编码, 支持磁盘缓存 | ~120 |
| `run_ablation.py` | A0-A9架构消融 + D1-D6设计消融 + B1-B5基线 | ~160 |
| `query_schema.py` | Neo4j图schema查询工具 | ~60 |
| `deploy_remote.py` | SSH/SFTP远程GPU部署 (paramiko) | 206 |
| `remote_launch.py` | 远程GPU训练启动脚本 (tmux + GPU节点直连) | 83 |
| `run_remote_train.py` | 远程GPU独立训练脚本 (/tmp工作目录) | 28 |
| `launch_round2.sh` | GPU节点上的训练启动shell脚本 | 24 |

### 模型子模块 (`v6_model/models/`)

| 文件 | 说明 | 行数 |
|------|------|------|
| `v6_model.py` | V6Model主模型: 特征投影 + RGAT编码 + ComplEx/DistMult解码 | 180 |
| `rgat.py` | RGAT核心: RGATLayer (每关系注意力向量a_r) + RGATEncoder堆叠 + edges_to_coo工具 | ~210 |
| `decoder.py` | ComplEx和DistMult解码器, 含score_all_tails()评估方法 | ~110 |

### 数据文件

| 路径 | 说明 | 大小 |
|------|------|------|
| `exported_data/jingju_timbre/` | Milvus导出音色向量 (64d, 7,494条映射) | ~2MB |
| `exported_data/jingju_image/` | Chinese-CLIP图像向量 (768d, 25,204条) | ~77MB |
| `exported_data/jingju_image_b32/` | CLIP ViT-B-32图像向量 (512d, 25,204条) | ~51MB |
| `graph_export/graph_data.pt` | PyTorch导出的完整图数据 (39,689节点, 29关系, 所有边集) | ~490MB |
| `feature_cache.pt` | BGE-M3文本编码缓存 (39,689×1024) | 远程生成 |

### 设计文档

| 文件 | 说明 |
|------|------|
| `new/本体显示表示方案V6.md` | V6完整设计方案 (架构、数据、消融实验设计) |
| `new/本体显示表示方案V5_V2.md` | V5方案 (V6的前置版本) |
| `new/val_design.md` | 验证设计方案 |
| `new/论文GNN编码机制逐篇分析.md` | 相关论文GNN机制分析 |
| `TRAINING_R2_ANALYSIS.md` | Round 2 训练详细分析报告 |
| `TRAINING_R3_ANALYSIS.md` | Round 3 训练详细分析报告 |
| `r3_train_output.log` | Round 3 完整训练日志（129行） |
| `connect.md` | Neo4j/SSH连接凭据 |

## 数据规模

```
V6GraphData: 39,689 nodes, 29 relations
  KG edges (事实边):          63,829
  Ontology edges (IS_A等):        58
  Recognition edges (识别边):  79,968  (i_识别 75,279 + a_识别 4,689)
  Aria edges (a_对应):         8,635
  Alias edges (别名):            415
  Inverse edges (逆关系):         19
  GNN message-passing edges: 167,463  (含逆边+自环)
  Concept nodes:                  54
  Timbre features:       [39689, 64]
  Image features:        [39689, 768]
```

## 训练配置

| 参数 | R1 值 | R2 值 | R3 值 |
|------|-------|-------|-------|
| 嵌入维度 d | 128 | 128 | 128 |
| RGAT 注意力头数 K | 4 | 4 | 4 |
| 基分解 B | 8 | 8 | 8 |
| RGAT 层数 L | 1 | 1 | 1 |
| 优化器 | AdamW (lr=0.001, wd=1e-5) | 同 | 同 |
| 学习率调度 | ReduceLROnPlateau | **MultiStepLR** | MultiStepLR (milestones=80,200, gamma=0.5) |
| Batch size | 256 | 256 | 256 |
| 负采样数 | 128 | 128 | 128 |
| InfoNCE温度 τ | 0.07 | 0.07 | 0.07 |
| aria_edge_weight | 0.3 | **0.15** | **0.3** (恢复R1) |
| warmup_epochs | 无 | **15** | **5** |
| early_stopping | patience=15 | **关闭** | 关闭 |
| 层次损失权重 λ_hier | 0.05 | 0.05 | 0.05 |
| 逆关系损失权重 λ_inv | 0.01 | 0.01 | 0.01 |
| 别名损失权重 λ_alias | 0.05 | 0.05 | 0.05 |
| 识别边权重 | 0.1 | 0.1 | 0.1 |
| 唱腔边权重 | 0.3 | 0.3 | 0.3 |
| 总参数量 | ~1.84M | ~1.84M | ~1.84M |

### 3阶段渐进训练

| 阶段 | R1 Epoch | R2/R3 Epoch | 激活组件 |
|------|----------|-------------|----------|
| Stage 0 | 预训练 | 预训练 | Poincaré双曲嵌入 (IS_A层次, 500轮) + BGE-M3离线编码 |
| Stage 1 | 1-100 | **1-80** | L_InfoNCE (仅KG事实边, w=1.0) |
| Stage 2 | 101-200 | **81-200** | + a_对应边 (w=0.3) + L_hier (λ=0.05) |
| Stage 3 | 201-300 | **201-300** | + 识别边 (w=0.1) + L_inv + L_alias |

**Stage切换机制**: Stage 2/3 开始时使用线性warmup（R3: 5 epoch），新引入的损失项权重从0线性增长到目标值，避免loss跳变。

## 训练历史

### Round 1 (2026-06-30)

**环境**: NVIDIA L40 48GB, SLURM job 12297 @ gpu-l40-1, tmux会话
**时长**: Stage 0 (~2min Poincaré + ~2min BGE-M3) + Stage 1-2 (~30min)
**配置**: aria_weight=0.3, ReduceLROnPlateau, patience=15, 无warmup

**最终测试结果 (ComplEx decoder)**:

| 指标 | 值 | 目标 |
|------|-----|------|
| **MRR** | **0.3469** | >0.30 ✓ |
| Hits@1 | 0.2966 | — |
| Hits@3 | 0.3704 | — |
| Hits@10 | 0.4329 | — |

**关键发现**: Stage 2 引入的 a_对应边和层次约束是 MRR 提升的核心驱动 (S1→S2: +5.1pp, 从 0.2944 跃升至 0.3459)。但 epoch 125 后 MRR 持续回落，epoch 200 触发 early stopping，**Stage 3 未进入**。

### Round 2 (2026-07-01)

**变更**: aria_weight 0.3→0.15, warmup=15, MultiStepLR, 关闭early stopping, stage1 缩短到80 epoch

**结果: 失败**。

| 指标 | R1 (best) | R2 (best) |
|------|-----------|-----------|
| Stage 1 MRR | 0.2944 | **0.3014** (更快收敛) |
| Stage 2 MRR | **0.3459** | 0.2889 (退化) |
| Stage 3 | 未进入 | **CUDA崩溃** |

**失败原因**:
1. **aria_weight=0.15 过低**: a_对应 8,635 条边的跨模态信号被削弱，Stage 2 MRR 不升反降
2. **inverse_relation_loss 索引越界**: `data.inv_edges` 是 `[M, 3]` 三元组，但函数错误地按 `[P, 2]` 关系对取索引。`inv_pairs[:, 0]` 拿到 head node ID (最大39689)，去索引仅29行的 relation embedding 表，触发 CUDA device-side assert。**R1 同样潜伏此 bug，只因 Stage 2 就 early stop 而未触发 Stage 3。**

**已修复** (losses.py 第127-155行): 自动检测输入格式（三元组 vs 关系对），提取正确的 relation 列，加越界保护。

### Round 3 (2026-07-01) — 首次完成 300 epoch

**环境**: NVIDIA L40 48GB, SLURM job 12320 @ gpu-l40-1, tmux会话 `v6_r3`

**配置**:
```
aria_edge_weight = 0.3   # 恢复 R1 值
warmup_epochs = 5        # 缩短预热 (R1: 0, R2: 15)
stage1/2/3 = 80/120/100  # 保持 R2 的 epoch 分配
early_stopping = 关闭     # 保持
scheduler = MultiStepLR   # 保持 (milestones=80,200, gamma=0.5)
inverse_relation_loss     # 已修复索引越界 bug
```

**最终测试结果 (ComplEx decoder)**:

| 指标 | 值 | R1 对比 |
|------|-----|---------|
| **MRR** | **0.2834** | R1: 0.3469 (-18%) |
| Hits@1 | 0.2216 | R1: 0.2966 |
| Hits@3 | 0.3099 | R1: 0.3704 |
| Hits@10 | 0.3993 | R1: 0.4329 |

**关键发现**:
1. **Stage 3 首次成功执行**: `inverse_relation_loss` 修复有效，训练完整跑完 300 epoch
2. **MRR 未超越 R1**: 最佳 val MRR 仅 0.2785 (ep 110, Stage 2)，比 R1 低 19%
3. **MultiStepLR 是主要嫌疑**: 在 epoch 80/200 将 LR 减半恰好与 Stage 2/3 开始重合，压制了模型对新损失项的适应能力
4. **Stage 3 损失项未显正面效果**: recog+inv+alias 加入后 MRR 不升反降 (0.25→0.18→0.20)
5. **Stage 1 偏短**: 80 epoch 对于 R3 的随机种子不够，最终 MRR 0.275 低于 R1 的 0.294

**详细分析**: 见 [TRAINING_R3_ANALYSIS.md](TRAINING_R3_ANALYSIS.md)

## R1 vs R2 vs R3 关键数据对比

| 维度 | R1 | R2 | R3 |
|------|----|----|----|
| Stage 1 最高 MRR | 0.2944 (ep 70) | **0.3014** (ep 35) | 0.2753 (ep 80) |
| Stage 2 最高 MRR | **0.3459** (ep 125) | 0.2889 | 0.2785 (ep 110) |
| Stage 3 最高 MRR | — | — | **0.2377** (ep 245) |
| Stage 3 执行 | 否 (early stop) | 否 (CUDA crash) | **是 (首次完成)** |
| 最终测试 MRR | **0.3469** | 无 | 0.2834 |
| 最终测试 Hits@10 | **0.4329** | 无 | 0.3993 |
| 训练完成度 | 200/300 | 200/300 (crash) | **300/300** |

## 已知问题与修复

训练过程中修复的9个bug：

1. **Device mismatch** (train.py:163): `_init_with_features`在`data.to(device)`之前调用 → 显式将特征张量移至device
2. **num_nodes 未定义** (v6_model.py:121): 使用未定义变量`num_nodes` → 改为`self.num_nodes`
3. **MRR=inf** (evaluate.py:70): rank计算使用`>=`导致0分母 → 改为`>` + 1实现1-indexed rank
4. **torch.load UnpicklingError** (train.py:345): PyTorch 2.6 `weights_only=True`拒绝自定义类 → 添加`weights_only=False`
5. **Python输出缓冲**: 日志文件为空 → `export PYTHONUNBUFFERED=1` + `python -u`
6. **磁盘配额溢出**: /home配额耗尽导致模型下载失败 → 使用/tmp (126GB可用), 设置`HF_HOME=/tmp/hf_cache_091`
7. **feature_cache.pt损坏**: 前次失败的BGE-M3编码留下不完整缓存 → 重新生成前删除旧文件
8. **SSH断开杀死训练进程** → 使用tmux (`tmux new-session -d -s v6_train`) 防止断开影响
9. **inverse_relation_loss CUDA越界** (losses.py:141-155): `data.inv_edges`是三元组但函数按关系对索引 → 自动检测格式 + 越界保护

## 远程服务器信息

```
登录节点: 172.18.101.241:20058
用户: u202420081000091
GPU节点: gpu-l40-1 (NVIDIA L40 48GB)
SLURM分区: gpu, gpu-a800

远程路径:
  代码: /home/u202420081000091/v6_training/v6_model/
  数据: /home/u202420081000091/v6_training/exported_data/
        /home/u202420081000091/v6_training/graph_export/
  工作目录: /tmp/v6_work/ (每次重启后清理, 符号链接到NFS)
  模型缓存: /tmp/hf_cache_091/
  模型检查点: /home/u202420081000091/v6_training/v6_best_model.pt (60MB)

SLURM job 12297: 交互式GPU会话 (gpu-l40-1)
```

## 运行方式

### 本地训练 (CPU/GPU)

```bash
cd d:/pythonProject/binding_representation
python -m v6_model.train
```

需要本地Neo4j运行在 `bolt://localhost:7687`。

### 远程GPU训练

```bash
# 方式1: 完整部署 (上传代码+数据+提交SLURM作业)
python v6_model/deploy_remote.py

# 方式2: 快速启动 (代码已在远程, 直接启动tmux训练)
python v6_model/remote_launch.py

# 方式3: 手动SSH
ssh -p 20058 u202420081000091@172.18.101.241
cd /home/u202420081000091/v6_training
bash run_v6_train.sh
```

### 消融实验

```bash
python v6_model/run_ablation.py
```

## 版本历史

| 版本 | 日期 | 主要变更 |
|------|------|----------|
| V5 | 2026-06 | R-GCN + 6项手工损失, RoBERTa文本编码 |
| V6 R1 | 2026-06-29 | RGAT + ComplEx + Poincaré + BGE-M3 + InfoNCE统一框架 |
| V6 R2 | 2026-07-01 | aria_weight=0.15, warmup=15, MultiStepLR, 无早停 → **失败** |
| V6 R3 | 2026-07-01 | 恢复aria=0.3, warmup=5, 修复inv_loss越界, **首次完成300 epoch** |

---

*训练时间: 2026-06-30 ~ 2026-07-01 | 作者: u202420081000091*
