# R-GCN 表示学习验证任务设计

## 核心思路

链接预测和节点分类是**代理任务**——它们测的是"某个特定解码器的性能"，不是"嵌入本身的质量"。
如果真正的下游目标是 KGQA 或检索，验证任务需要**直接检验嵌入空间的几何性质**，绕过额外的可学习参数。

原则：**好嵌入 = 语义相近的实体在向量空间中靠近 + 关系编码为可组合的几何变换。**

---

## 验证任务矩阵

| 层级 | 任务 | 测什么 | 与 KGQA 的关系 | 是否需要额外训练 |
|------|------|--------|---------------|:---:|
| L1 基础 | 语义相似度检索 | 同类实体是否靠近 | 候选实体召回 | 否 |
| L2 关系 | 关系一致性 | 关系是否编码为几何模式 | 单跳推理 | 提取关系向量 |
| L3 组合 | 多跳路径检索 | 嵌入是否支持链式推理 | 多跳推理 | 提取关系向量 |
| L4 全局 | 聚类纯度 | 全局语义结构是否合理 | 语义组织 | 否 |
| L4 鲁棒 | 对抗鲁棒性 | 对噪声/缺失的容忍度 | 真实 KG 不完整 | 否 |

---

## 任务 1：语义相似度检索 (Nearest Neighbor Recall)

### 测什么

同一语义类型的实体在嵌入空间中是否自然靠近。

### 数据构造

从知识图谱的类型系统（rdf:type）或手工标注中抽取同类型实体组：

```
{
  "city":     ["北京", "东京", "巴黎", "伦敦", "纽约"],
  "country":  ["中国", "日本", "法国", "英国", "美国"],
  "person":   ["爱因斯坦", "牛顿", "达尔文", "居里夫人"],
  "animal":   ["狗", "猫", "马", "牛"],
  ...
}
```

也可以按 `(entity, relation)` 的谓词共现模式自动聚类构造。

### 评估方法

```python
def evaluate_semantic_retrieval(embeddings, type_groups, K=[1, 5, 10, 50]):
    """
    embeddings: [N, d]    R-GCN 输出的节点向量
    type_groups: {type_name: [(entity_id, entity_name), ...]}
    """
    embeddings = F.normalize(embeddings, dim=1)

    recalls = {k: [] for k in K}
    for type_name, entities in type_groups.items():
        entity_ids = [eid for eid, _ in entities]
        for i, eid in enumerate(entity_ids):
            query_vec = embeddings[eid]
            sims = query_vec @ embeddings.T          # 余弦相似度
            sims[eid] = -float('inf')                # 排除自身

            # 同组内其他实体作为正确答案
            targets = set(entity_ids) - {eid}
            _, top_indices = torch.topk(sims, max(K))
            for k in K:
                hit = len(set(top_indices[:k].tolist()) & targets) > 0
                recalls[k].append(hit)

    return {k: sum(v)/len(v) for k, v in recalls.items()}
```

### 解读

- Recall@1 > 0.8：嵌入空间的局部结构很好，同类实体高度聚集
- Recall@1 < 0.3：嵌入未能捕捉实体的语义类型，KGQA 中的候选检索会很吃力
- 随机初始化的模型通常 Recall 更低，BERT 初始化会显著提升这一指标

---

## 任务 2：关系一致性 (Relation Translation Consistency)

### 测什么

同一关系下的实体对，其向量差是否方向一致。这是 TransE 思想在 R-GCN 嵌入上的直接应用：

$$\mathbf{v}_r \approx \mathbf{e}_{\text{tail}} - \mathbf{e}_{\text{head}}$$

### 数据构造

对每个关系 r，收集所有训练集中的实体对 (head, tail)，按 7:3 划分。

### 评估方法

```python
def evaluate_relation_consistency(embeddings, relation_pairs, K=10):
    """
    relation_pairs: {relation_name: [(head_id, tail_id), ...]}
    """
    results = {}
    for rel_name, pairs in relation_pairs.items():
        split = int(0.7 * len(pairs))
        train_pairs = pairs[:split]
        test_pairs  = pairs[split:]

        # 计算该关系的平均平移向量
        translations = []
        for h, t in train_pairs:
            translations.append(embeddings[t] - embeddings[h])
        v_rel = torch.stack(translations).mean(dim=0)

        # 对测试集: head + v_rel 检索 tail
        hits = 0
        for h, t in test_pairs:
            query = embeddings[h] + v_rel
            sims = F.cosine_similarity(query.unsqueeze(0), embeddings, dim=1)
            _, top_k = torch.topk(sims, K)
            if t in top_k:
                hits += 1

        results[rel_name] = hits / len(test_pairs)

    return results
```

### 为什么这个任务重要

如果"首都"关系下所有平移向量都指向相似的方向，那么对于未见过的实体对 `(X, 首都, ?)`，直接算 `X + v_首都` 再检索近邻即可——不需要重新训练。这是 KGQA 单跳推理的几何基础。

---

## 任务 3：多跳路径检索 (Multi-hop Path Retrieval)

### 测什么

嵌入是否支持链式推理——两个关系的组合是否等于两次平移的组合。这是 KGQA 的**核心能力**。

### 数据构造

从知识图谱中抽取长度 ≥ 2 的路径：

```
路径模板: (start_entity, [rel_1, rel_2, ..., rel_k], target_entity)

示例 (来自 WN18):
  (苹果, [hypernym, hypernym], 水果)           "苹果的上位词的上位词是水果"
  (北京, [located_in, capital_of], 中国)       "北京位于的城市是某国的首都 → 中国"
  (莫言, [born_in, located_in], 山东)          "莫言出生地的所在地是山东"
```

### 评估方法

```python
def evaluate_multihop_retrieval(embeddings, relation_vectors, path_queries, K=[1, 5, 10]):
    """
    path_queries: [(start_id, [rel_id_1, rel_id_2, ...], target_id), ...]
    relation_vectors: 从任务 2 中提取的每个关系的平移向量
    """
    hits = {k: 0 for k in K}
    total = 0

    for start_id, rels, target_id in path_queries:
        # 沿路径做向量加法
        query = embeddings[start_id].clone()
        for r_id in rels:
            query = query + relation_vectors[r_id]

        # 检索最近邻
        sims = F.cosine_similarity(query.unsqueeze(0), embeddings, dim=1)
        sims[start_id] = -float('inf')
        _, top_indices = torch.topk(sims, max(K))

        for k in K:
            if target_id in top_indices[:k]:
                hits[k] += 1
        total += 1

    return {k: v/total for k, v in hits.items()}
```

### 对 KGQA 的意义

这是 KGQA 多跳推理的最小可验证单元。如果这个任务的 Recall 不达标，意味着嵌入空间中**路径组合不等于关系语义的几何组合**——这样的嵌入无法支撑多跳问答。

### 细分指标

| 路径长度 | 评估难度 | 预期 Recall@10 |
|---------|---------|:---:|
| 2 跳 | 基础 | > 0.5 |
| 3 跳 | 中等 | > 0.3 |
| 4+ 跳 | 困难 | > 0.1 |

同时按关系是否对称、是否传递等语义特性做分组分析。

---

## 任务 4：聚类纯度 (Cluster Purity / NMI)

### 测什么

嵌入空间的全局结构——不经任何训练，直接聚类，看聚类结果是否与真实语义类别对齐。

### 评估方法

```python
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score

def evaluate_cluster_quality(embeddings, true_labels, num_clusters):
    """
    embeddings:  [N, d]    R-GCN 输出
    true_labels: [N]       真实的类别/类型标签
    """
    embeddings_np = embeddings.cpu().numpy()
    kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
    cluster_labels = kmeans.fit_predict(embeddings_np)

    nmi = normalized_mutual_info_score(true_labels, cluster_labels)
    ari = adjusted_rand_score(true_labels, cluster_labels)

    return {"NMI": nmi, "ARI": ari}
```

### 解读

- NMI > 0.6：嵌入的全局结构已经编码了语义类别
- NMI < 0.2：嵌入空间几乎没有可识别的语义结构——嵌入质量差，或信息被过度平滑

这个任务**不关心某个特定下游任务**，只关心嵌入本身的组织质量。

---

## 任务 5：对抗鲁棒性 (Adversarial Robustness)

### 测什么

在知识图谱不完整（真实场景）的情况下，嵌入是否稳定。

### 数据构造

从图中随机删除 {10%, 30%, 50%} 的三元组，重新运行 R-GCN。

### 评估方法

```python
def evaluate_robustness(original_embeddings, perturbed_embeddings, entity_pairs, K=10):
    """
    比较删除三元组前后，语义检索 Recall 的变化。
    """
    original_recall = evaluate_semantic_retrieval(original_embeddings, entity_pairs, K)
    perturbed_recall = evaluate_semantic_retrieval(perturbed_embeddings, entity_pairs, K)

    degradation = {
        k: (original_recall[k] - perturbed_recall[k]) / original_recall[k]
        for k in original_recall
    }
    return degradation
```

### 追加：节点级别的漂移分析

```python
def node_drift_analysis(original_embeddings, perturbed_embeddings, node_ids):
    """
    计算每个节点在扰动前后的余弦距离变化。
    返回漂移最大的 top-N 节点，分析它们是否属于特定类型（如低频实体）。
    """
    orig = F.normalize(original_embeddings[node_ids], dim=1)
    pert = F.normalize(perturbed_embeddings[node_ids], dim=1)
    drifts = 1 - (orig * pert).sum(dim=1)    # 余弦距离
    return drifts
```

### 解读

- 低频实体（出现次数 < 5）的漂移通常远大于高频实体
- BERT 初始化的嵌入对边删除更鲁棒（语义先验提供了稳定锚点）
- 图结构冗余度高的区域（多个等价路径），嵌入更稳定

---

## 初始化方式对比实验设计

所有上述 5 个任务，统一跑两组对比：

| 实验组 | 初始化方式 | 说明 |
|--------|----------|------|
| A (baseline) | 随机初始化 (schlichtkrull-normal) | 项目默认 |
| B (semantic) | BERT / 预训练文本编码 | 外部语义注入 |
| C (hybrid) | 随机嵌入 + BERT 编码拼接 | 结构 + 语义融合 |
| D (feature-based) | 手工特征 (原论文方式) | 仅节点分类场景 |

在每个验证任务上记录：

```
任务       A(随机)    B(BERT)    C(混合)    D(手工)
─────────────────────────────────────────────────
语义检索    Recall@10
关系一致性  平均 Recall@10
多跳检索    Recall@10 (按路径长度)
聚类纯度    NMI
鲁棒性     退化率 @30% 删除
```

### 预期结论

| 发现 | 意味着什么 |
|------|----------|
| A ≈ B 在所有任务上 | 图结构本身就足够，外部语义是冗余的（强图信号场景） |
| A < B 在 L1（语义检索）| 图结构不足以捕捉语义类型，需要外部先验 |
| A < B 在 L3（多跳）| 单靠图结构学的表示在几何组合上不如语义初始化 |
| A < B 在 L5（鲁棒性）| 语义初始化提供了对噪声的结构性免疫力 |
| A » B 在 L5（低频实体）| BERT 对罕见实体的编码作为"锚点"特别有效 |

---

## 关键设计原则

1. **绕过解码器**：所有任务直接操作嵌入向量（余弦距离、向量加减），不引入额外可学习参数。测的是嵌入本身，不是"嵌入 + 某个分类器"的组合。

2. **分层验证**：从局部的语义聚类 (L1) 到关系的几何编码 (L2) 到多跳的组合推理 (L3)，每一层都是上一层的必要条件。

3. **量化的初始化差异**：不只看最终数字，还要分析"差异出现在哪一层最多"——这直接告诉我们在哪个语义层级上外部编码最有价值。

4. **真实场景模拟**：鲁棒性测试 (L5) 是为了确保实验室结论能迁移到不完整的真实知识图谱上。
