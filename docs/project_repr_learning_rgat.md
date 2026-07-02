# 基于本体的京剧多模态知识图谱表示学习方案（RGAT版）

**Why:** 在现有京剧知识图谱（TBox+ABox共存）上做表示学习，支持跨模态检索和知识问答。本文档使用 **RGAT（Relational Graph Attention Network）** 作为图结构编码器，与 HGT 版和 R-GCN 版形成对比。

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
[ABox 图编码器：RGAT × 2层，关系感知注意力]  统一嵌入空间 R^256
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

> **RGAT 与 HGT 构图差异**：RGAT 保持 HeteroData 结构，在每类关系的边上计算注意力分数。与 R-GCN 不同，不需要展平为全局节点索引；与 HGT 不同，注意力在**节点对**级别计算（而非类型对级别），能区分同类关系下不同邻居的重要性。

```python
# 构建方式同 HGT，11类节点 + 31类边，使用 HeteroData
# 注意：RGAT 需要在每条边上计算 (h_src || h_dst) 的注意力分数
# 确保 edge_index 保留 src→dst 方向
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

## 步骤2：ABox 图编码器（核心差异：RGAT）

### RGAT 原理

RGAT 对每种关系类型 r 维护独立的线性变换和注意力向量，聚合公式：

```
e_{ij}^r = LeakyReLU( a_r^T [W_r h_i || W_r h_j] )      # 注意力分数
α_{ij}^r = softmax_{j ∈ N_r(i)}( e_{ij}^r )              # 归一化
h_i^(l+1) = σ( Σ_r Σ_{j ∈ N_r(i)} α_{ij}^r · W_r h_j ) # 加权聚合
```

与 R-GCN 的关键区别：
- R-GCN：同类关系下所有邻居等权（1/|N_r|）
- RGAT：同类关系下每个邻居有独立注意力权重 α_{ij}^r，能区分重要性

与 HGT 的关键区别：
- HGT：注意力在**节点类型对**级别，使用 Transformer 风格的 K/Q/V 投影
- RGAT：注意力在**单条边**级别，使用 GAT 风格的拼接+线性，计算更直接

### 实现代码

```python
from torch_geometric.nn import RGATConv

class RGATEncoder(nn.Module):
    def __init__(self, in_dim_dict, hidden=256, n_relations=31,
                 heads=4, num_layers=2):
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
        # RGAT 层（关系感知多头注意力）
        # 每层输入/输出均为 hidden，heads 头并行后 concat 再压回 hidden
        self.convs = nn.ModuleList([
            RGATConv(
                in_channels=hidden,
                out_channels=hidden // heads,  # 每头 64d，concat 后仍 256d
                num_relations=n_relations,
                heads=heads,
                concat=True,
                dropout=0.1,
                edge_dim=None    # 本图谱无边特征
            )
            for _ in range(num_layers)
        ])
        self.norms = nn.ModuleList([
            nn.LayerNorm(hidden) for _ in range(num_layers)
        ])
        self.dropout = nn.Dropout(0.1)

    def forward(self, x_dict, edge_index, edge_type, ontology_enc, rdf_type_ids):
        # 1. 输入投影 + TBox 类型偏置注入
        h_list = []
        type_offsets = {}
        offset = 0
        for ntype, proj in self.proj.items():
            x = x_dict[ntype]
            h = proj(x) if isinstance(proj, nn.Linear) else proj(x.squeeze())
            if ntype != 'Class':
                type_emb = ontology_enc.class_embed(rdf_type_ids[ntype])
                h = h + type_emb
            h_list.append(h)
            type_offsets[ntype] = offset
            offset += h.size(0)
        h = torch.cat(h_list, dim=0)   # (total_nodes, hidden)

        # 2. 逐层 RGAT 消息传递
        for conv, norm in zip(self.convs, self.norms):
            h_new = conv(h, edge_index, edge_type)  # (N, hidden)
            h = norm(h_new + h)                      # 残差
            h = self.dropout(h)

        # 3. 分离回各节点类型嵌入
        h_dict = {}
        for ntype, off in type_offsets.items():
            size = x_dict[ntype].size(0)
            h_dict[ntype] = h[off:off+size]
        return h_dict
```

> **注**：`RGATConv` 在 PyG 2.3+ 中可用。同 R-GCN，需将 HeteroData 展平为全局节点索引 + edge_type 张量（构图代码与 R-GCN 版相同）。

### RGAT 与本图谱的适配要点

**注意力头数选择**：
- heads=4，每头 64d，concat 后 256d——平衡表达能力与显存
- 显存比 heads=8 节省约 1/2 注意力矩阵

**噪声边处理**（`i_识别` AI 标注误差）：
- RGAT 的注意力机制可自动降低噪声邻居的权重（α_{ij} 趋近0）
- 相比 R-GCN 均匀聚合，RGAT 对噪声有更强的自适应能力
- 但注意：若噪声占比过高（>50%），注意力可能被噪声主导，建议对 `i_识别` 边进行采样过滤（每节点最多保留 top-10 个 `i_识别` 边）

**稀疏关系处理**（`师承`只有7条、`创立`只有5条）：
- 这类关系节点数少，注意力分母（softmax 分母）极小，梯度可能不稳定
- 解决：对这类关系添加**自环**（self-loop），确保 softmax 至少有2个元素

```python
# 为极稀疏关系添加自环
for sparse_rel in ['师承', '徒弟', '创立']:
    rel_id = rel2id[sparse_rel]
    self_loop_idx = torch.arange(n_nodes_for_type)
    edge_index = torch.cat([edge_index, 
                             torch.stack([self_loop_idx, self_loop_idx])], dim=1)
    edge_type  = torch.cat([edge_type, 
                             torch.full((n_nodes,), rel_id)], dim=0)
```

**注意力可视化**（RGAT 独有优势）：
```python
# 训练后可提取注意力权重，分析哪些邻居对节点嵌入贡献最大
# 例：查看"梅兰芳"节点在"参演"关系下最重要的剧目邻居
attn_weights = conv.attn  # (E, heads) —— 各边注意力权重
# 可用于解释性分析和知识图谱质量检验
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

**RGAT 特有补充损失**（可选）：注意力熵正则，防止注意力过度集中在单一邻居：

```python
# 鼓励注意力分布分散，避免过拟合到少数邻居
attn = conv.attn   # (E, heads)
L_attn_entropy = -torch.mean(
    torch.sum(attn * torch.log(attn + 1e-8), dim=-1)
)
L_total += 0.05 * L_attn_entropy   # 权重小，辅助正则
```

**课程学习**（同 HGT 版）：前5 epoch 只训 L_struct+L_onto，第5-10 epoch 线性增大 L_cross_modal 至0.5

---

## 步骤6：下游任务（同 HGT 版）

**跨模态检索**：FAISS IndexFlatIP，评估 H@1 / H@10 / MRR
**知识问答**：文本编码 → 实体链接 → 关系分类 → 1-2跳遍历

**RGAT 额外能力**：注意力权重可作为关系重要性的解释依据，辅助知识问答的答案推理路径可视化。

---

## 内存优化（24GB约束）

| 措施 | 节省量 | RGAT 特有说明 |
|------|--------|--------------|
| 冻结BERT | ~6GB | 同 HGT |
| FP16 混合精度 | ~50%激活值 | 同 HGT |
| heads=4（非8） | 注意力矩阵减半 | **RGAT 特有** |
| NeighborLoader 批采样 | 避免全图上GPU | `i_识别`限制top-10 |
| 梯度检查点 | ~30%激活值 | 同 HGT |
| **估算总显存** | **~9-12 GB** | 比 HGT 略低（无 K/Q/V 三路投影） |

---

## 关键超参数（RGAT 特有项标注）

```yaml
embed_dim: 256
ontology_dim: 128
rgat_layers: 2
rgat_heads: 4               # 注意力头数，heads × head_dim = embed_dim
rgat_head_dim: 64           # 每头维度（256/4）
rgat_dropout: 0.1
rgat_attn_dropout: 0.1      # RGAT 特有：注意力权重 dropout
sparse_rel_selfloop: true   # 为稀疏关系添加自环
i_shi_bie_max_neighbors: 10 # i_识别 关系每节点最多保留10条边
batch_size: 512
temperature: 0.07
neg_samples: 64
lr: 3e-4
weight_decay: 1e-4
warmup_steps: 1000
max_epochs: 100
fp16: true
lambda_attn_entropy: 0.05   # 注意力熵正则权重（可选）
```

---

## 技术栈

| 组件 | 选型 |
|------|------|
| 图框架 | PyTorch Geometric 2.3+ |
| 图模型 | **RGATConv** (torch_geometric.nn) |
| 双曲嵌入 | geoopt (Poincaré) |
| 文本编码 | hfl/chinese-roberta-wwm-ext |
| KGE | RotatE |
| 向量检索 | FAISS (IndexFlatIP) |
| 向量存储 | HDF5 (h5py) |

---

## 实施计划

| 周期 | 内容 |
|------|------|
| 第1-2周 | 步骤0：rdf_type写入 + Milvus导出 + PyG图构建 + 全局边索引 + 稀疏关系自环 |
| 第3-4周 | 步骤1-2：图+本体编码器（RGAT），仅L_struct，链接预测基线 |
| 第5-6周 | 步骤3-4：接入多模态 + L_cross_modal，验证检索MRR |
| 第7-8周 | 步骤5：全损失调权重，注意力可视化分析，消融实验 |
| 第9-10周 | 步骤6：KGQA接口 + 与 HGT/R-GCN 版横向对比评估 |

---

## 三模型横向对比

| 维度 | R-GCN | RGAT | HGT |
|------|-------|------|-----|
| 核心机制 | 关系权重矩阵，均匀聚合 | 关系权重矩阵+**边级注意力** | 类型对权重+**类型级注意力** |
| 邻居区分粒度 | 无（关系内等权） | **节点对级**（最细） | 节点类型对级（粗） |
| 参数量 | 最少（基分解后~1M） | 中等（~3-6M） | 最多（~5-10M） |
| 显存 | 最低（~7-10 GB） | 中低（~9-12 GB） | 最高（~10-14 GB） |
| 训练速度 | 最快 | 中等 | 较慢 |
| 表达能力 | 中 | 强（可区分邻居） | 强（可区分类型） |
| 可解释性 | 低 | **最高**（注意力权重） | 中 |
| 噪声鲁棒性 | 高（均匀聚合稀释噪声） | 中（注意力可过滤，也可被噪声主导） | 中 |
| 本图谱适配 | `i_识别`噪声鲁棒，快速基线 | **演员-剧目、角色-剧照**关系中邻居重要性差异大时最优 | 节点类型异质性强时最优 |

**推荐选择策略**：
- 资源受限 / 快速验证 → **R-GCN**
- 需要可解释性 / 邻居重要性差异显著 → **RGAT**
- 异质性复杂 / 追求最佳性能 → **HGT**

---

## 核心设计决策

1. **边级注意力的核心价值**：同一`参演`关系下，梅兰芳参演24部剧目，重要性各不同；RGAT 的 α_{ij} 能自动学到哪部剧目对其表示贡献更大（而 R-GCN 无法区分）
2. **稀疏关系自环**：`师承`(7条)/`创立`(5条) 等极稀疏关系，softmax 只有1个元素会退化，自环解决分母过小问题
3. **注意力熵正则（可选）**：防止注意力过度集中于单一邻居，增强泛化；在剧照识别（`i_包含`）场景中尤其有效
4. **与 R-GCN 共享边索引构图**：两者均需将 HeteroData 展平为全局索引，代码可复用
5. **本体软约束（同 HGT 版）**：损失项引导满足 OWL 语义，非硬规则
6. **RotatE（同 HGT 版）**：覆盖对称/逆/一对多三类关系模式
