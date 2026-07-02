# Milvus Windows 路径拼接 Bug 解决方案

## 问题描述

在 Windows 上使用 Milvus 时，调用 `query()` 或 `search()` 获取向量字段（float vector）会失败，
报错路径重复：

```
CreateFile d:\milvus_data\data/d:\milvus_data\data/insert_log/.../.../104:
The filename, directory name, or volume label syntax is incorrect.
```

**标量字段**（unique_id, node_id, type 等）查询不受影响，能正常返回。

## 根本原因

Milvus Go 代码中使用 **字符串拼接** 而非 `filepath.Join` 来构造文件路径：

```go
path := localStorage.path + "/" + segmentPath
```

- `localStorage.path` = `d:\milvus_data\data`（来自 `milvus.yaml` 配置）
- `segmentPath` = `d:\milvus_data\data\insert_log\...`（etcd 中存的绝对路径）

拼接结果：`d:\milvus_data\data/d:\milvus_data\data/insert_log/...` → **路径非法**。

Linux 上不存在此问题，因为 etcd 中存的是相对路径。

## 尝试过的无效方案

| 方案 | 结果 |
|------|------|
| 设 `localStorage.path = ""` | 无效 — Milvus 检测到空值会使用默认路径 |
| 不带 `--data` 启动 | 无效 — 配置文件不会被正确加载 |
| 修改 `milvus.yaml` 中的路径 | 无效 — etcd 中存的绝对路径不变 |
| 用 `search()` 替代 `query()` | 无效 — 同一套代码路径，同样报错 |

## 有效方案：绕过 API，直接解析二进制 segment 文件

**原理**：Milvus 的向量数据在磁盘上以二进制 `insert_log` 文件存储。
直接读取这些文件可以完全绕过 Milvus API 的路径拼接 bug。

**实现脚本**：`export_milvus.py`

### 工作流程

1. **读取向量数据**：遍历 `d:/milvus_data/data/insert_log/` 目录下各集合的 segment，
   从 binlog 文件中提取嵌入的 Parquet 数据，解析出 float32 向量。

2. **读取元数据**：同样从各 scalar 字段的 binlog 文件中提取 Parquet 数据，
   解析得到 unique_id、node_id、type、title 等标量字段。

3. **对齐与保存**：向量与元数据行数自动对齐（同一 segment 内各字段行数一致），
   保存为 `.pt`、`.npy`、`.json` 文件。

### 二进制文件格式（Parquet）

Milvus binlog 文件结构：

```
[MAGIC: 4 bytes = 0x00FFFABC]
[Event Header: ts(8) + type(4) + length(4) + next_pos(4) = 20 bytes]
[Event Body: 包含 protobuf 元数据和嵌入的 Parquet 文件]
  - Descriptor 事件：包含 JSON（如 "original_size"）和 Parquet 起始标记
  - Parquet 数据从文件内第一个 PAR1 标记开始，延伸到文件末尾
```

**关键发现**（2026-06-30 修正）：早期的 numpy brute-force 解析方案（扫描 raw float32 偏移）
仅提取到 7 条向量。实际格式为 **Parquet 列式存储**，向量以 `fixed_size_binary` 类型编码。

各字段分别存储在不同的 field 目录下（field 0, 101, 104, 109 等），
每个 field 目录内的文件包含该字段的 Parquet 数据，列名统一为 `val`。

### 数据文件映射

| Milvus 集合 | 实体数 | 维度 | insert_log 目录 | 向量字段 ID |
|------------|-------|------|----------------|------------|
| jingju_timbre | 7,978 | 64 | `465904386316723908` | 109 |
| jingju_image | 25,204 | 768 | `466105304765141848` | 104 |
| jingju_image_b32 | 25,204 | 512 | `466122473218790617` | 104 |

### 字段 ID 映射

**jingju_timbre**（`465904386316723908`）：

| Field ID | 类型 | 含义 |
|----------|------|------|
| 101 | string (UUID) | unique_id |
| 102 | string | type |
| 104 | string | title |
| 107 | string | coarse_label |
| 108 | int64 | node_id |
| 109 | fixed_size_binary[256] | 64-dim 向量 |

**jingju_image**（`466105304765141848`） / **jingju_image_b32**（`466122473218790617`）：

| Field ID | 类型 | 含义 |
|----------|------|------|
| 101 | string (UUID) | unique_id |
| 102 | int64 | node_id |
| 103 | string | image_path |
| 104 | fixed_size_binary | 向量（768d/512d） |
| 105 | string | type |

### 依赖

- **pyarrow**：解析嵌入的 Parquet 数据（conda install pyarrow 或 pip install pyarrow）
- numpy、torch：向量处理和保存
- pymilvus：无需服务器连接，不依赖

### 使用方法

```bash
cd d:\pythonProject\binding_representation
E:\ProgramData\Anaconda3\envs\jingju-neo4j\python.exe export_milvus.py
```

输出文件（在 `exported_data/` 目录下）：
- `{collection_name}.pt` — PyTorch 文件，包含 unique_id, node_id, vectors, extra
- `{collection_name}_vectors.npy` — 纯向量矩阵
- `{collection_name}_ids.json` — unique_id ↔ node_id 映射

### 按 unique_id 查询向量

```python
import torch

data = torch.load('exported_data/jingju_image.pt')
vectors = data['vectors']        # shape: (N, dim)
unique_ids = data['unique_id']   # list of N strings
node_ids = data['node_id']       # tensor of N ints

# 查找特定 unique_id 的向量
target = 'a20a1131-4069-4014-81a1-cd90f2c32627'
for i, uid in enumerate(unique_ids):
    if uid == target:
        vec = vectors[i]
        print(f"Found: node_id={node_ids[i]}, vector shape={vec.shape}")
        break
```

## 相关文件

- `export_milvus.py` — 导出脚本（主文件）
- `exported_data/` — 导出数据目录

## 日期

- 首次记录：2026-06-29
- 最后更新：2026-06-30（修正二进制格式为 Parquet，重写导出逻辑）
