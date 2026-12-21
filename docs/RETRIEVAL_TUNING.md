# 检索质量提升指南

## 当前瓶颈（来自 RAGAS 10 条报告）

| 指标 | 分数 | 主要问题 |
|------|------|----------|
| Faithfulness | 95% | 回答较忠实，不是主要瓶颈 |
| Context Precision | 35% | 召回了太多无关 chunk |
| Context Recall | 60% | 有时没抽到含答案的 chunk |

根因：**之前使用 fallback 哈希向量**，语义检索弱，BM25 也救不回来。

---

## 提升步骤（按优先级）

### 第 1 步：换用 API 向量（已完成配置）

`.env` 已改为：

```env
USE_LOCAL_EMBEDDING=false
USE_FALLBACK_EMBEDDING=false
EMBEDDING_MODEL=text-embedding-v3
```

**必须重新构建索引**（向量维度 384→1024）：

```powershell
cd F:\Project3\tcm-rag\backend
.\venv\Scripts\python.exe -m scripts.build_index
```

或前端点「构建索引」。

### 第 2 步：跑完全量 RAGAS（55 条）

`.env` 已设 `EVAL_SAMPLE_LIMIT=0`，重启后端后点「运行评估」，约 30–60 分钟。

### 第 3 步：开启 Reranker（可选，+精确度）

```env
USE_RERANKER=true
```

首次会下载 `bge-reranker-base`（约 1.1GB）。不需要重新建索引。

### 第 4 步：继续调参（若仍不达标）

| 参数 | 建议 | 作用 |
|------|------|------|
| `CHUNK_SIZE` | 300–400 | 更小 chunk，检索更精细 |
| `CHUNK_OVERLAP` | 64–100 | 避免答案被切断 |
| `SEMANTIC_THRESHOLD` | 0.82–0.90 | 越高越少合并段落 |
| `TOP_K_RECALL` | 30–50 | 扩大初筛候选 |
| `TOP_K_RERANK` | 10–15 | 送入重排的条数 |

每次改切分参数后需 **重新 build_index**。

### 第 5 步：扩充语料

文档越多、chunk 切得越合理，Context Precision/Recall 越高。可向 `data/raw/` 添加更多 MD/JSON。

---

## 预期效果

| 阶段 | 预期 Context Precision | 预期 Context Recall |
|------|------------------------|---------------------|
| fallback 向量 | ~35% | ~60% |
| API 向量 (text-embedding-v3) | 50–70% | 70–85% |
| + Reranker | 60–80% | 75–90% |
| + 更多文档/调参 | 向 90% 靠近 |

简历中的 90%+ 通常需要：**好向量 + rerank + 充足语料 + 700 条测试集** 共同作用。
