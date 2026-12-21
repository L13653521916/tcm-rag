<script setup>
import { onMounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import {
  buildIndex,
  healthCheck,
  listDocuments,
  newSession,
  runEval,
  sendQuestion,
} from './api'

const sessionId = ref('')
const question = ref('')
const loading = ref(false)
const messages = ref([])
const evidence = ref([])
const trace = ref(null)
const documents = ref([])
const evalReport = ref(null)
const backendOk = ref(false)

const sampleQuestions = [
  '太阳中风的主要证候是什么？',
  '桂枝汤由哪些药物组成？',
  '温病卫分证有哪些表现？',
  '感冒误汗医案为何不宜再用麻黄汤？',
]

onMounted(async () => {
  try {
    await healthCheck()
    backendOk.value = true
    sessionId.value = await newSession()
    documents.value = await listDocuments()
  } catch {
    backendOk.value = false
    ElMessage.warning('后端未启动，请先运行 uvicorn')
  }
})

async function handleAsk() {
  if (!question.value.trim()) return
  loading.value = true
  const q = question.value.trim()
  messages.value.push({ role: 'user', content: q })
  question.value = ''

  try {
    const res = await sendQuestion(q, sessionId.value)
    messages.value.push({
      role: 'assistant',
      content: res.answer,
      confidence: res.confidence,
      refused: res.refused,
    })
    evidence.value = res.evidence || []
    trace.value = res.trace
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || '请求失败')
  } finally {
    loading.value = false
  }
}

async function handleBuildIndex() {
  loading.value = true
  try {
    const res = await buildIndex()
    ElMessage.success(`${res.message}: ${res.document_count} 文档, ${res.chunk_count} chunks`)
    documents.value = await listDocuments()
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || '建索引失败')
  } finally {
    loading.value = false
  }
}

async function handleEval() {
  loading.value = true
  try {
    ElMessage.info('RAGAS 评估进行中，默认 10 条样本，约需 5–15 分钟…')
    evalReport.value = await runEval()
    ElMessage.success(`RAGAS 评估完成（${evalReport.value.total}/${evalReport.value.dataset_total} 条）`)
  } catch (e) {
    ElMessage.error(e.response?.data?.detail || e.message || '评估失败')
  } finally {
    loading.value = false
  }
}

function askSample(q) {
  question.value = q
  handleAsk()
}
</script>

<template>
  <div class="layout">
    <header class="header">
      <div>
        <h1>中医领域知识检索增强问答系统</h1>
        <p class="sub">CoT + ReAct Agent · 混合检索 · 分层记忆 · 证据可追溯</p>
      </div>
      <div class="status">
        <el-tag :type="backendOk ? 'success' : 'danger'">
          {{ backendOk ? '后端已连接' : '后端未连接' }}
        </el-tag>
        <el-tag type="info">Session: {{ sessionId || '-' }}</el-tag>
      </div>
    </header>

    <div class="main">
      <aside class="sidebar">
        <el-card shadow="never">
          <template #header>系统操作</template>
          <el-space direction="vertical" fill style="width: 100%">
            <el-button type="primary" :loading="loading" @click="handleBuildIndex" style="width:100%">
              构建索引
            </el-button>
            <el-button :loading="loading" @click="handleEval" style="width:100%">运行评估</el-button>
          </el-space>
        </el-card>

        <el-card shadow="never" class="mt">
          <template #header>样例问题</template>
          <el-button
            v-for="q in sampleQuestions"
            :key="q"
            text
            class="sample-btn"
            @click="askSample(q)"
          >{{ q }}</el-button>
        </el-card>

        <el-card shadow="never" class="mt">
          <template #header>文档库 ({{ documents.length }})</template>
          <div v-for="d in documents" :key="d.doc_id" class="doc-item">
            <strong>{{ d.title }}</strong>
            <div class="meta">{{ d.category }} · {{ d.chunk_count }} chunks</div>
          </div>
          <el-empty v-if="!documents.length" description="请先构建索引" :image-size="60" />
        </el-card>

        <el-card v-if="evalReport" shadow="never" class="mt">
          <template #header>RAGAS 评估报告</template>
          <p class="eval-meta">
            引擎: {{ evalReport.engine || 'ragas' }} v{{ evalReport.ragas_version || '-' }}
            · 样本: {{ evalReport.total }}/{{ evalReport.dataset_total }}
          </p>
          <p>忠实度 (Faithfulness): {{ (evalReport.faithfulness * 100).toFixed(1) }}%</p>
          <p>上下文精确度 (Context Precision): {{ (evalReport.context_precision * 100).toFixed(1) }}%</p>
          <p>上下文召回 (Context Recall): {{ (evalReport.context_recall * 100).toFixed(1) }}%</p>
          <p class="note">{{ evalReport.note }}</p>
          <el-collapse v-if="evalReport.samples?.length" class="eval-samples">
            <el-collapse-item title="样本明细（前8条）">
              <div v-for="s in evalReport.samples" :key="s.id" class="eval-item">
                <strong>{{ s.id }}</strong> {{ s.question }}
                <div class="meta">
                  F {{ ((s.faithfulness ?? 0) * 100).toFixed(0) }}%
                  · P {{ ((s.context_precision ?? 0) * 100).toFixed(0) }}%
                  · R {{ ((s.context_recall ?? 0) * 100).toFixed(0) }}%
                </div>
              </div>
            </el-collapse-item>
          </el-collapse>
        </el-card>
      </aside>

      <section class="chat">
        <el-card shadow="never" class="chat-card">
          <div class="messages">
            <div
              v-for="(m, i) in messages"
              :key="i"
              :class="['msg', m.role]"
            >
              <div class="bubble">
                <div class="role">{{ m.role === 'user' ? '你' : '助手' }}</div>
                <div class="content">{{ m.content }}</div>
                <div v-if="m.confidence !== undefined" class="meta">
                  置信度 {{ (m.confidence * 100).toFixed(0) }}%
                  <el-tag v-if="m.refused" size="small" type="warning">拒答</el-tag>
                </div>
              </div>
            </div>
            <el-empty v-if="!messages.length" description="输入中医相关问题开始对话" />
          </div>

          <div class="input-area">
            <el-input
              v-model="question"
              type="textarea"
              :rows="3"
              placeholder="例如：苓桂术甘汤主治什么证候？"
              @keydown.ctrl.enter="handleAsk"
            />
            <el-button type="primary" :loading="loading" @click="handleAsk">发送 (Ctrl+Enter)</el-button>
          </div>
        </el-card>

        <el-card shadow="never" class="mt evidence-card">
          <template #header>检索证据</template>
          <el-collapse v-if="evidence.length">
            <el-collapse-item
              v-for="(e, i) in evidence"
              :key="e.chunk_id"
              :title="`[${i+1}] ${e.doc_id} / ${e.section} (score: ${e.score?.toFixed(3)})`"
            >
              <p>{{ e.content }}</p>
            </el-collapse-item>
          </el-collapse>
          <el-empty v-else description="暂无证据" :image-size="60" />
        </el-card>

        <el-card v-if="trace" shadow="never" class="mt">
          <template #header>Agent 决策链</template>
          <el-timeline>
            <el-timeline-item
              v-for="(t, i) in trace.thoughts"
              :key="i"
              :timestamp="`Step ${i+1}`"
            >
              <pre class="trace-pre">{{ t }}</pre>
            </el-timeline-item>
          </el-timeline>
        </el-card>
      </section>
    </div>
  </div>
</template>

<style>
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background: #f3f6f5;
  color: #1f2d2a;
}
.layout { min-height: 100vh; }
.header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 20px 28px;
  background: linear-gradient(135deg, #1f4d3a, #2d6a4f);
  color: #fff;
}
.header h1 { margin: 0 0 6px; font-size: 22px; }
.sub { margin: 0; opacity: 0.85; font-size: 13px; }
.status { display: flex; gap: 8px; }
.main {
  display: grid;
  grid-template-columns: 300px 1fr;
  gap: 16px;
  padding: 16px;
  max-width: 1400px;
  margin: 0 auto;
}
.sidebar .mt, .chat .mt { margin-top: 12px; }
.doc-item { margin-bottom: 10px; font-size: 13px; }
.doc-item .meta { color: #888; font-size: 12px; }
.sample-btn { display: block; text-align: left; white-space: normal; height: auto; margin-bottom: 4px; }
.chat-card { min-height: 520px; display: flex; flex-direction: column; }
.messages { flex: 1; overflow-y: auto; max-height: 420px; padding: 8px; }
.msg { display: flex; margin-bottom: 12px; }
.msg.user { justify-content: flex-end; }
.bubble {
  max-width: 80%;
  padding: 10px 14px;
  border-radius: 12px;
  background: #fff;
  border: 1px solid #e5ebe8;
}
.msg.user .bubble { background: #e8f5ee; }
.role { font-size: 12px; color: #666; margin-bottom: 4px; }
.content { white-space: pre-wrap; line-height: 1.6; }
.input-area { display: flex; gap: 8px; align-items: flex-end; margin-top: 12px; }
.evidence-card p { white-space: pre-wrap; line-height: 1.6; font-size: 13px; }
.trace-pre {
  white-space: pre-wrap;
  font-size: 12px;
  background: #f8faf9;
  padding: 8px;
  border-radius: 6px;
  max-height: 200px;
  overflow: auto;
}
.note { font-size: 12px; color: #888; }
.eval-meta { font-size: 12px; color: #666; margin-top: 0; }
.eval-item { margin-bottom: 8px; font-size: 13px; }
.eval-samples { margin-top: 8px; }
@media (max-width: 900px) {
  .main { grid-template-columns: 1fr; }
}
</style>
