---
name: project-repr-learning
description: 京剧知识图谱多模态表示学习完整方案（架构/损失/技术栈/实施计划）
metadata: 
  node_type: memory
  type: project
  originSessionId: bc28fdc0-8e28-435b-8680-20ba78997a35
---

# 基于本体的京剧多模态知识图谱表示学习方案

**Why:** 在现有京剧知识图谱（TBox+ABox共存）上做表示学习，支持跨模态检索和知识问答。
**How to apply:** 实施时按6步骤推进；调参时参考关键超参数表；遇到显存问题查内存优化章节。

---

## 目标任务与约束

- **目标**：跨模态检索（唱词↔音频、关键帧↔剧目）+ 知识问答
- **本体利用**：完整本体驱动（类型感知采样 + IS_A层级嵌入 + 辅助正则损失）
- **模态**：图结构 + 图像(712d) + 音频(64d) + 文本(唱词/剧情)
- **硬件约束**：单卡 GPU ≤24GB（RTX 3090/4090）
- **向量数据**：Milvus中，通过 unique_id 对应，**需先导出到本地 HDF5**

---

## 总体架构

```
[TBox本体编码器]
  Class嵌入(128d) + Poincaré层级嵌入 + OWL约束
        │ rdf_type 类型偏置注入
        ▼
[ABox 异构图编码器 HGTConv × 2层]  统一嵌入空间 R^256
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

## 步骤0：数据准备

### 写入 rdf_type 关系（尚未写入，需执行）
```cypher
MATCH (n)
WHERE any(lbl IN labels(n) WHERE lbl IN [
  '视频剧照','音频','角色','剧目','演员','折子戏','视频','作者','唱腔','流派'
])
WITH n, [lbl IN labels(n) WHERE lbl <> 'Entity' | lbl][0] AS typeName
MATCH (c:Class {name: typeName})
MERGE (n)-[:rdf_type]->(c)
```
分批执行（每批10k节点），用 APOC 或 Python Driver。

### Milvus → HDF5 导出
- 图像向量：(25410, 712), float32，key=unique_id → `/img/ids` + `/img/vecs`
- 音频向量：(7525, 64),  float32，key=unique_id → `/aud/ids` + `/aud/vecs`

### PyG HeteroData 构建
- 11类节点（10种实例 + Class），31类边（含rdf_type和TBox关系）
- 视频剧照.x = 712d；音频.x = 64d；其余用 Embedding 初始化

---

## 步骤1：TBox 本体编码器

```python
class OntologyEncoder(nn.Module):
    def __init__(self, n_classes=54, embed_dim=128):
        self.class_embed = nn.Embedding(n_classes, embed_dim)
        self.poincare = PoincareEmbedding(n_classes, embed_dim)  # geoopt
```

OWL 约束三种利用方式：
1. **HAS_DOMAIN/RANGE → 类型感知负采样**（如`饰演`的 range=角色，负样本只从角色集采）
2. **IS_INVERSE → 参数共享**（`师承`与`徒弟` rel向量令 r_徒弟 = -r_师承）
3. **IS_EQUAL_TO → 对齐正则**（10对同义类余弦相似度损失）

IS_A 层级损失：`L_hier = Σ relu(hyp_dist(child, parent) - margin)`

---

## 步骤2：ABox 图编码器（HGTConv × 2层）

选型理由：多关系类型独立参数；显存低于全图Transformer；无需手工元路径；原生支持HAS_DOMAIN/RANGE类型约束。

TBox 联动：第一层前将 Class 嵌入注入实例节点：
```python
h[node_type] += ontology_encoder.class_embed(rdf_type_ids[node_type])
```

邻居采样：`NeighborLoader(data, num_neighbors={rel: 20}, batch_size=512)`

---

## 步骤3：多模态特征编码器

| 模态 | 输入维度 | 结构 | 输出 |
|------|---------|------|------|
| 图像 | 712d | Linear(712,512)→LN→GELU→Linear(512,256)→LN | 256d |
| 音频 | 64d | Linear(64,256)→LN→GELU→Linear(256,256)→LN | 256d |
| 文本 | 中文长文本 | 冻结RoBERTa-wwm-ext + Linear(768,256)+LN | 256d |

BERT 选型：`hfl/chinese-roberta-wwm-ext`（中文古典/半文言最优）
缺失处理：零向量 + 掩码，不参与该模态对应的损失计算

---

## 步骤4：多模态融合与对齐

**Gated 融合**：concat有效模态 → softmax门控 → 加权求和（valid_mask屏蔽缺失）

**最终嵌入**：`final_emb = graph_emb + α × modal_emb`（α 可学习，初始0.5）

**三组 InfoNCE 对比正对**（temperature=0.07）：
1. 图像 ↔ 音频：同一剧目下（`有视频图像+有视频+有音频`路径）
2. 音色 ↔ 唱词文本：同一音频节点的两种特征（最强正对）
3. 剧目文本 ↔ 音频唱词：通过`有音频`关系连接

---

## 步骤5：损失函数

```
L = 1.0 × L_struct        (RotatE 三元组)
  + 0.5 × L_cross_modal   (InfoNCE 三组)
  + 0.3 × L_onto_hier     (IS_A 双曲约束)
  + 0.2 × L_onto_sym      (逆关系+IS_EQUAL_TO)
  + 0.1 × L_type          (节点类型分类辅助)
```

**课程学习**：前5 epoch 只训 L_struct+L_onto；第5-10 epoch 线性增大 L_cross_modal 至0.5

选用 RotatE 而非 TransE 的理由：数据含大量对称(`另命名`)、逆(`师承↔徒弟`)、一对多(`有音频`)关系，RotatE 理论覆盖全。

---

## 步骤6：下游任务

**跨模态检索**：
- 预计算全量嵌入 → FAISS IndexFlatIP（嵌入L2归一化后用内积）
- 评估：H@1, H@10, MRR；测试集从`有音频`/`i_包含`/`参演`等关系保留10%

**知识问答**：
1. 文本编码查询 → FAISS检索候选实体
2. 关系分类器预测意图（31类关系）
3. 图中1-2跳遍历 → 嵌入相似度排序

---

## 内存优化（24GB约束，估算总显存 ~10-14GB）

| 措施 | 节省 |
|------|------|
| 冻结BERT参数 | ~6GB |
| FP16 混合精度 | ~50%激活值 |
| NeighborLoader 批采样 | 避免全图上GPU |
| 梯度检查点（每层HGT） | ~30%激活值 |
| 图像向量按批懒加载 | 不预装全量712d |

---

## 关键超参数

```yaml
embed_dim: 256
ontology_dim: 128
hgt_layers: 2
hgt_heads: 4
hgt_dropout: 0.1
neighbors_per_layer: 20
batch_size: 512
temperature: 0.07   # InfoNCE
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
| 图模型 | HGTConv |
| 双曲嵌入 | geoopt (Poincaré) |
| 文本编码 | hfl/chinese-roberta-wwm-ext |
| KGE | RotatE |
| 向量检索 | FAISS (IndexFlatIP) |
| 向量存储 | HDF5 (h5py) |

---

## 实施计划

| 周期 | 内容 |
|------|------|
| 第1-2周 | 步骤0：rdf_type写入 + Milvus导出 + PyG图构建 |
| 第3-4周 | 步骤1-2：图+本体编码器，仅L_struct，链接预测基线 |
| 第5-6周 | 步骤3-4：接入多模态 + L_cross_modal，验证检索MRR |
| 第7-8周 | 步骤5：全损失调权重，消融实验 |
| 第9-10周 | 步骤6：KGQA接口 + 评估报告 |

---

## 核心设计决策

1. **本体软约束**：AI标注(i_识别75k条)有噪声，软约束比硬规则鲁棒
2. **双曲空间行当层级**：4层树状行当体系，双曲空间参数效率比欧氏高5-10倍
3. **冻结BERT**：唱词文言文无需微调，节省6GB显存
4. **RotatE**：覆盖对称/逆/一对多三类关系模式
5. **rdf_type桥梁**：TBox↔ABox连接，消息传递携带语义类型信息
