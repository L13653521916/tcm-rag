# 中医领域知识检索增强问答系统 (TCM-RAG)

面向中医古籍、教材与医案的 RAG 问答系统，支持混合检索、CoT+ReAct Agent、分层记忆与 RAGAS 评估。

## 界面展示

### 系统首页

后端连接状态、系统操作（构建索引 / 运行评估）、样例问题、文档库与问答区一览。

![系统首页](docs/screenshots/01-home-overview.png)

### 知识问答

提问后基于检索证据生成回答，标注来源并显示置信度。

![知识问答](docs/screenshots/02-chat-qa.png)

### 检索证据

每条回答对应的证据片段可展开查看，含文档、章节与相关性分数，证据可追溯。

![检索证据](docs/screenshots/03-retrieval-evidence.png)

### Agent 决策链

CoT + ReAct Agent 的每一步思考与工具调用以时间线展示。

![Agent 决策链](docs/screenshots/04-agent-trace.png)

### 文档库

已入库的古籍、教材与医案文档列表，显示类别与分块数。

![文档库](docs/screenshots/05-document-library.png)

### 构建索引

一键重建 FAISS-HNSW + BM25 混合检索索引，完成后提示文档数与 chunk 数。

![构建索引](docs/screenshots/06-build-index.png)

### 全页总览

![全页总览](docs/screenshots/07-full-page.png)

## 快速开始

### 1. 后端

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env 填入 API Key
python -m scripts.build_index
uvicorn app.main:app --reload --port 8008
```

### 2. 前端

```bash
cd frontend
npm install
npm run dev
```

访问 http://localhost:3008

## 环境变量

见 `backend/.env.example`

## 项目结构

```
tcm-rag/
├── backend/          # FastAPI 后端
├── frontend/         # Vue3 前端
├── data/
│   ├── raw/          # 样例中医文档
│   └── eval/         # 评估测试集
└── scripts/          # 建索引、跑评估
```
