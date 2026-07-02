# 下游任务使用方式

## 核心思想：向量即服务的范式

一旦 822 首歌都有了 128 维向量，所有下游任务都**不需要重新训练模型**，只需要做向量运算。这就是学习通用表征的意义。

---

## 1. 音乐推荐（检索式）

最直接的方式，项目中也是这样用的：

```
用户喜欢某首歌 → 拿这首歌的128维向量 → FAISS搜索最相似的K个向量 → 返回对应歌曲
```

```python
# 建索引（离线，一次完成）
index = faiss.IndexFlatL2(128)
index.add(all_822_embeddings)   # 822个128维向量

# 推荐（在线，毫秒级）
query_vec = model.encode("True Colors")  # (1, 128)
distances, indices = index.search(query_vec, k=10)  # 返回Top-10最相似歌曲
```

距离最近的 10 首歌就是推荐结果。这个方式叫 **content-based retrieval**，本质是在联合嵌入空间做 k-NN。

---

## 2. 音乐分类

```python
# 有标签数据: (track, genre_label)
# 训练一个简单分类器即可，不需要动原始模型
classifier = LogisticRegression()
classifier.fit(train_embeddings, train_labels)  # 输入是128维向量

# 预测
predicted_genre = classifier.predict(encode(new_track))
```

因为嵌入空间已经将相似歌曲聚在一起了，线性分类器就能工作得很好。

---

## 3. 跨模态检索

这是多模态联合空间的核心优势——**不同模态的数据被映射到了同一个空间**：

```python
# 用文本搜歌（不需要音频）
text_query = "a sad song about heartbreak"
text_vec = text_encoder.encode(text_query)   # 纯文本 → 联合空间
similar_songs = faiss.search(text_vec, k=10) # 找到对应的歌曲

# 用图片搜歌
image_vec = CLIP.encode(album_cover_image)
similar_songs = faiss.search(image_vec, k=10)

# 用音频搜歌（听歌识曲 / 找相似）
audio_vec = VGGish.encode(audio_clip)
similar_songs = faiss.search(audio_vec, k=10)
```

但注意：单模态查询需要额外训练一个**投影矩阵**，把单模态向量映射到联合空间。当前项目中的模型输出的是四模态融合后的向量，单模态输入需要：

```python
# 把缺失的模态填零或均值，让模型用已有信息推理
partial_input = concat(audio_features, zero_image, text_features, zero_graph)
embedding = model.encode_from_partial(partial_input)
```

或者更优雅的方式是训练时就加入 **modality dropout**（随机丢弃某些模态），让模型学会从部分信息推断。

---

## 4. 嵌入空间算术（类比推理）

这是向量空间的经典操作，与 word2vec 的 "国王 - 男人 + 女人 = 王后" 同理：

```python
# "这首歌" - "悲伤情绪" + "快乐情绪" = 情感反转后的对应歌曲
sad_song_vec = encode("sad_song_id")
vector_offset = happy_centroid - sad_centroid
query_vec = sad_song_vec + vector_offset
recommended = faiss.search(query_vec, k=10)  # 返回情绪反转后的类似歌曲
```

---

## 5. 聚类与可视化

```python
from sklearn.cluster import KMeans
# 发现歌曲的自然分组（可能对应流派/情绪等）
clusters = KMeans(n_clusters=10).fit_predict(all_embeddings)

# 用 Nomic Atlas / t-SNE 可视化（项目中已经做了）
# 可以交互式地探索音乐空间
```

---

## 6. 新歌冷启动

这是实际系统中最关键的场景：

```
新歌入库 → 获取四种模态数据（歌词文本、专辑封面、音频、图结构位置）
    → encode() → 128维向量 → 加入FAISS索引
    → 立即可以参与检索和推荐，不需要任何微调
```

---

## 总结

```
                         离线阶段                          在线阶段
                     ───────────────                ───────────────
822首歌 × 4模态
    ↓
多模态模型 ──→ 822个128维向量 ──→ FAISS索引 ──→ 给定查询歌曲
                                               → k-NN检索 <1ms
                                               → 推荐列表

                                               → 新歌encode后直接加入索引
                                               → 冷启动解决

                                               → 向量作为特征输入分类器
                                               → 流派/情绪分类

                                               → 向量算术
                                               → "这首歌但更快乐"
```

本质上，多模态表征学习就是把"理解音乐"这个复杂问题转化为"计算欧氏距离"这个简单问题。
