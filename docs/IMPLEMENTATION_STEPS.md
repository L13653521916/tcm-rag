# 实施步骤详解

## 阶段 0：环境与数据（已完成）
- [x] 项目骨架 `tcm-rag/`
- [x] 7 份样例文档（古籍 3 + 教材 2 + 医案 2）
- [x] 15 条评估测试集（可扩展至 700 条）
- [x] API 配置模板 `.env.example`

## 阶段 1：文档解析流水线（已完成）
- [x] MD 解析（frontmatter 元数据）
- [x] JSON 医案解析
- [x] PDF 解析接口（PyMuPDF）
- [x] 语义切分（标题边界 + 段落 embedding 合并）
- [x] Token 回退切分（tiktoken + overlap）

## 阶段 2：混合检索（已完成）
- [x] BGE 本地 embedding
- [x] Faiss HNSW 向量索引
- [x] BM25 稀疏检索 + RRF 融合
- [x] bge-reranker 重排
- [x] 二次过滤（OCR 噪声、短文本、低分）

## 阶段 3：CoT+ReAct Agent（已完成）
- [x] search / answer / refuse 动作循环
- [x] 证据一致性评估
- [x] 置信度控制与拒答
- [x] 证据引用输出

## 阶段 4：分层记忆（已完成）
- [x] 短期：滑动窗口 + 轮次衰减
- [x] 医疗实体 NER 加权（词典版）
- [x] 长期：importance 阈值 + BGE 检索
- [x] NLI 冲突检测（规则 + 嵌入）

## 阶段 5：评估闭环（已完成）
- [x] 55 条测试集 + 评估脚本
- [x] API `/api/eval/ragas`
- [x] RAGAS 库集成（faithfulness / context_precision / context_recall）
- [x] 报告保存至 `data/eval/last_report.json`

## 阶段 6：全栈前端（已完成）
- [x] Vue3 + Element Plus 对话界面
- [x] 证据展示 + Agent 决策链可视化
- [x] 建索引 / 评估按钮

## 下一步可做
1. 扩展测试集至 700 条
2. `.env` 设置 `EVAL_SAMPLE_LIMIT=0` 跑全量 RAGAS
3. 增加 PDF 样例文档
4. Celery 异步建索引 / 异步评估
