import axios from 'axios'

const api = axios.create({
  baseURL: '/api',
  timeout: 120000,
})

export async function newSession() {
  const { data } = await api.post('/chat/session')
  return data.session_id
}

export async function sendQuestion(question, sessionId) {
  const { data } = await api.post('/chat', {
    question,
    session_id: sessionId,
  })
  return data
}

export async function listDocuments() {
  const { data } = await api.get('/documents')
  return data
}

export async function buildIndex() {
  const { data } = await api.post('/documents/build-index')
  return data
}

export async function runEval(limit = -1) {
  const { data } = await api.post('/eval/ragas', null, {
    params: { limit },
    timeout: 600000,
  })
  return data
}

export async function healthCheck() {
  const { data } = await api.get('/health')
  return data
}
