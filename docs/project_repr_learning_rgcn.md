# 基于本体的京剧多模态知识图谱表示学习方案（R-GCN版）

**Why:** 在现有京剧知识图谱（TBox+ABox共存）上做表示学习，支持跨模态检索和知识问答。本文档使用 **R-GCN（Relational Graph Convolutional Network）** 作为图结构编码器，与 HGT 版和 RGAT 版形成对比。

> 与 HGT 版本的主要区别：步骤2（图编码器）完全不同；其余步骤（数据准备、本体编码器、多模态编码器、融合对齐、损失函数、下游任务）结构一致，本文档仅标注与 HGT 版的差异点。

---

## 目标任务与约束

- **目标**：跨模态检索（唱词↔音频、关键帧↔剧目）+ 知识问答
- **本体利用**：完整本体驱动（类型感知采样 + IS_A层级嵌入 + 辅助正则损失）
- **模态**：图结构 + 图像(712d) + 音频(64d) + 文本(唱词/剧情)
- **硬件约束**：单卡 GPU ≤24GB
- **向量数据**：Milvus → 本地 HDF5（unique_id 对应）

---

## 总体架构

```
[TBox本体编码器]
  Class嵌入(128d) + Poincaré层级嵌入 + OWL约束
        │ rdf_type 类型偏置注入
        ▼
[ABox 图编码器：R-GCN × 2层 + 基分解]  统一嵌入空间 R^256
        │
        ├── 图像MLP(712→256)   视频剧照节点
        ├── 音频MLP(64→256)    音频节点
        └── BERT投影(768→256)  唱词/剧情文本（BERT冻结）
                │
        [Gated 多模态融合]
                │
        [跨模态对比损失 InfoNCE]
                │
        统一实体嵌入 → FAISS检索 / KGQA问答
```

---

## 步骤0：数据准备（同 HGT 版）

### 写入 rdf_type 关系
```cypher
MATCH (n)
WHERE any(lbl IN labels(n) WHERE lbl IN [
  '视频剧照','音频','角色','剧目','演员','折子戏','视频','作者','唱腔','流派'
])
WITH n, [lbl IN labels(n) WHERE lbl <> 'Entity' | lbl][0] AS typeName
MATCH (c:Class {name: typeName})
MERGE (n)-[:rdf_type]->(c)
```

### Milvus → HDF5 导出
- 图像向量：(25410, 712) → `/img/ids` + `/img/vecs`
- 音频向量：(7525, 64)  → `/aud/ids` + `/aud/vecs`

### PyG HeteroData 构建

> **R-GCN 与 HGT 构图差异**：R-GCN 是多关系图模型，区分关系类型但**不区分节点类型**——所有节点共用同一套关系权重矩阵，节点类型不进入矩阵选择。因此在 PyG 实现中，`RGCNConv` 接受一个全局节点张量 + edge_type 编号，需将11类节点拼成一个大张量、边合并为全局索引。HGT 则同时区分关系类型和节点类型（每对源/目标节点类型有独立参数），原生接受 `HeteroData`，无需展平。

```python
# 构建时同 HGT，11类节点 + 31类边
# 额外：为每条边分配 relation_id (0~30)，供基分解使用
data['all_edges'].edge_type = torch.tensor(relation_ids)
```

---

## 步骤1：TBox 本体编码器（同 HGT 版）

```python
class OntologyEncoder(nn.Module):
    def __init__(self, n_classes=54, embed_dim=128):
        self.class_embed = nn.Embedding(n_classes, embed_dim)
        self.poincare = PoincareEmbedding(n_classes, embed_dim)  # geoopt
```

OWL 约束利用方式（同 HGT 版）：
1. HAS_DOMAIN/RANGE → 类型感知负采样
2. IS_INVERSE → 参数共享（`师承` rel = −`徒弟` rel）
3. IS_EQUAL_TO → 余弦相似度对齐正则

---

## 步骤2：ABox 图编码器（核心差异：R-GCN）

### R-GCN 原理

R-GCN（Relational GCN）专为**多关系图（知识图谱）**设计，核心思想是为每种关系类型 r 维护一个独立的权重矩阵 W_r。与 HGT 的关键区别：R-GCN **区分关系类型，但不区分节点类型**，即同一关系 r 下无论源/目标节点是"演员"还是"剧目"，使用的是同一个 W_r。

```
h_v^(l+1) = σ( W_0 h_v^(l)                              # 自连接
            + Σ_r Σ_{u∈N_r(v)} (1/c_{v,r}) W_r h_u^(l) )  # 邻居聚合
```

其中 c_{v,r} = |N_r(v)| 是关系 r 下节点 v 的邻居数（归一化系数）。

**本图谱有 31 类关系**，若每类独立 W_r（256×256），参数量 = 31 × 256 × 256 ≈ 200M，过大。必须用**基分解**压缩：

```
W_r = Σ_{b=1}^{B} a_{rb} · V_b
```

- V_b：B 个共享基矩阵（256×256），所有关系共享
- a_{rb}：关系 r 在基 b 上的系数（标量，可学习）
- B = 16（推荐，31类关系用16个基已足够表达）
- 参数量 = 16 × 256 × 256 + 31 × 16 ≈ 1.05M，大幅压缩

### 实现代码

```python
from torch_geometric.nn import RGCNConv

class RGCNEncoder(nn.Module):
    def __init__(self, in_dim_dict, hidden=256, n_relations=31,
                 n_bases=16, num_layers=2):
        super().__init__()
        # 输入投影：各节点类型 → 统一 hidden 维
        self.proj = nn.ModuleDict({
            '视频剧照': nn.Linear(712, hidden),
            '音频':     nn.Linear(64, hidden),
            'Class':    nn.Linear(128, hidden),
            '演员':     nn.Embedding(1448, hidden),
            '角色':     nn.Embedding(2702, hidden),
            '剧目':     nn.Embedding(1525, hidden),
            '折子戏':   nn.Embedding(490, hidden),
            '视频':     nn.Embedding(331, hidden),
            '作者':     nn.Embedding(160, hidden),
            '唱腔':     nn.Embedding(17, hidden),
            '流派':     nn.Embedding(4, hidden),
        })
        # R-GCN 层（基分解，共享基矩阵）
        self.convs = nn.ModuleList([
            RGCNConv(hidden, hidden,
                     num_relations=n_relations,
                     num_bases=n_bases,   # 基分解数量
                     aggr='mean')         # 归一化聚合
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x_dict, edge_index, edge_type, ontology_enc, rdf_type_ids):
        # 1. 输入投影到统一维度
        # 将所有节点类型拼接为单一张量（按类型顺序）
        h_list = []
        type_offsets = {}
        offset = 0
        for ntype, proj in self.proj.items():
            x = x_dict[ntype]
            h = proj(x) if isinstance(proj, nn.Linear) else proj(x.squeeze())
            # TBox 类型嵌入注入（同 HGT 版）
            if ntype != 'Class':
                type_emb = ontology_enc.class_embed(rdf_type_ids[ntype])
                h = h + type_emb
            h_list.append(h)
            type_offsets[ntype] = offset
            offset += h.size(0)
        h = torch.cat(h_list, dim=0)   # (total_nodes, hidden)

        # 2. 逐层 R-GCN 消息传递
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index, edge_type)   # edge_type: (E,) 关系id
            h = norm(h_new + h)                       # 残差连接
            h = self.dropout(h)

        # 3. 分离回各节点类型的嵌入
        h_dict = {}
        for ntype, off in type_offsets.items():
            size = x_dict[ntype].size(0)
            h_dict[ntype] = h[off:off+size]
        return h_dict
```

### R-GCN 与本图谱的适配要点

**归一化系数选择**：
- `aggr='mean'`：1/|N_r(v)|，适合邻居数量差异大的情况（如`i_识别`有75k条 vs `创立`只有5条）
- `aggr='sum'`：度数归一化，信息更完整但受高度节点主导

**高度节点处理**（`i_识别` 平均3条/帧，最多20条）：
```python
# 在 NeighborLoader 中限制每类关系最大采样邻居数
NeighborLoader(data, num_neighbors={'i_识别': 10, 'a_演唱': 20, ...}, batch_size=512)
```

**边转换**（HeteroData → 全局边索引）：
```python
# 将各类型边合并为全局 edge_index 和 edge_type 张量
edge_index_list = []
edge_type_list  = []
for rel_id, (src_type, rel, dst_type) in enumerate(edge_types):
    src_local = data[src_type, rel, dst_type].edge_index[0]
    dst_local = data[src_type, rel, dst_type].edge_index[1]
    # 转换为全局节点索引
    src_global = src_local + type_offsets[src_type]
    dst_global = dst_local + type_offsets[dst_type]
    edge_index_list.append(torch.stack([src_global, dst_global]))
    edge_type_list.append(torch.full((src_local.size(0),), rel_id))
edge_index = torch.cat(edge_index_list, dim=1)
edge_type  = torch.cat(edge_type_list)
```

---

## 步骤3：多模态特征编码器（同 HGT 版）

| 模态 | 输入 | 结构 | 输出 |
|------|------|------|------|
| 图像 | 712d | Linear(712,512)→LN→GELU→Linear(512,256)→LN | 256d |
| 音频 | 64d | Linear(64,256)→LN→GELU→Linear(256,256)→LN | 256d |
| 文本 | 中文 | 冻结 chinese-roberta-wwm-ext + Linear(768,256)+LN | 256d |

---

## 步骤4：多模态融合与对齐（同 HGT 版）

**Gated 融合** → `final_emb = graph_emb + α × modal_emb`

**三组 InfoNCE 正对**（temperature=0.07）：
1. 图像 ↔ 音频（同剧目路径）
2. 音色 ↔ 唱词文本（同音频节点）
3. 剧目文本 ↔ 音频唱词（`有音频`关系）

---

## 步骤5：损失函数（同 HGT 版）

```
L = 1.0 × L_struct        (RotatE 三元组)
  + 0.5 × L_cross_modal   (InfoNCE 三组)
  + 0.3 × L_onto_hier     (IS_A 双曲约束)
  + 0.2 × L_onto_sym      (逆关系+IS_EQUAL_TO)
  + 0.1 × L_type          (节点类型分类辅助)
```

**课程学习**：前5 epoch 只训 L_struct+L_onto，第5-10 epoch 线性增大 L_cross_modal 至0.5

---

## 步骤6：下游任务（同 HGT 版）

**跨模态检索**：FAISS IndexFlatIP，评估 H@1 / H@10 / MRR
**知识问答**：文本编码 → 实体链接 → 关系分类 → 1-2跳遍历

---

## 内存优化（24GB约束）

| 措施 | 节省量 | R-GCN 特有说明 |
|------|--------|---------------|
| 冻结BERT | ~6GB | 同 HGT |
| FP16 混合精度 | ~50%激活值 | 同 HGT |
| 基分解 n_bases=16 | 参数量从200M→1.05M | **R-GCN 特有** |
| NeighborLoader 批采样 | 避免全图上GPU | 同 HGT |
| 梯度检查点 | ~30%激活值 | 同 HGT |
| **估算总显存** | **~7-10 GB** | 比 HGT 低约 2-4GB（无注意力计算） |

R-GCN 无注意力矩阵，显存比 HGT 更低，适合在资源紧张时优先考虑。

---

## 关键超参数（R-GCN 特有项标注）

```yaml
embed_dim: 256
ontology_dim: 128
rgcn_layers: 2
rgcn_num_bases: 16          # 基分解数，31类关系推荐 14-20
rgcn_aggr: mean             # 归一化方式：mean / sum
rgcn_dropout: 0.1
neighbors_per_layer: 20     # i_识别建议限制10，其余20
batch_size: 512
temperature: 0.07
neg_samples: 64
lr: 3e-4
weight_decay: 1e-4
warmup_steps: 1000
max_epochs: 100
fp16: true
```

---

## 技术栈

| 组件 | 选型 |
|------|------|
| 图框架 | PyTorch Geometric 2.5+ |
| 图模型 | **RGCNConv** (torch_geometric.nn) |
| 双曲嵌入 | geoopt (Poincaré) |
| 文本编码 | hfl/chinese-roberta-wwm-ext |
| KGE | RotatE |
| 向量检索 | FAISS (IndexFlatIP) |
| 向量存储 | HDF5 (h5py) |

---

## 实施计划

| 周期 | 内容 |
|------|------|
| 第1-2周 | 步骤0：rdf_type写入 + Milvus导出 + PyG图构建 + 全局边索引构建 |
| 第3-4周 | 步骤1-2：图+本体编码器（R-GCN），仅L_struct，链接预测基线 |
| 第5-6周 | 步骤3-4：接入多模态 + L_cross_modal，验证检索MRR |
| 第7-8周 | 步骤5：全损失调权重，消融（n_bases 灵敏度分析） |
| 第9-10周 | 步骤6：KGQA接口 + 与 HGT/RGAT 版横向对比评估 |

---

## 与 HGT 版的差异对比

| 维度 | R-GCN | HGT |
|------|-------|-----|
| 核心机制 | 关系专属权重矩阵（均匀聚合） | 关系+类型双重注意力 |
| 邻居区分 | 同类关系内所有邻居等权 | 同类关系内可按节点区分重要性 |
| 参数量 | 基分解后极小（~1M） | 中等（~5-10M） |
| 显存 | 最低（~7-10 GB） | 中等（~10-14 GB） |
| 训练速度 | 最快 | 中等 |
| 表达能力 | 中等 | 较强 |
| 适用场景 | 快速基线、资源受限、关系类型多且稀疏 | 节点类型异质性强、需区分邻居重要性 |
| 本图谱适配性 | `i_识别`75k条噪声边用均匀聚合反而鲁棒 | 注意力可能被噪声边主导 |

**推荐使用场景**：作为计算效率基线；或在关系类型极多（>30）时的首选；或在有大量 AI 标注噪声边（`i_识别`）时鲁棒性更好。

---

## 核心设计决策

1. **基分解 n_bases=16**：31类关系用16个共享基矩阵，参数压缩至原来1/20，避免过拟合小数据关系（如`师承`只有7条）
2. **均匀聚合对噪声鲁棒**：`i_识别`75k条 AI 标注含误差，均匀聚合 + 归一化比注意力机制受噪声干扰更小
3. **全局节点索引**：R-GCN 在 PyG 中需将 HeteroData 展平为带 edge_type 的同构图，是实现时的主要工程差异
4. **本体软约束（同 HGT 版）**：损失项引导满足 OWL 语义，非硬规则
5. **RotatE（同 HGT 版）**：覆盖对称/逆/一对多三类关系模式
