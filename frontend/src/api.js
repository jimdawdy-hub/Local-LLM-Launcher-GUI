// Thin fetch wrapper. Backend errors arrive as {"detail": "..."} from FastAPI.
async function request(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Content-Type': 'application/json' },
    ...options,
  })
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const body = await res.json()
      if (Array.isArray(body?.detail)) detail = body.detail.map(e => e.loc.slice(1).join(' ') + ' · ' + e.msg).join('. ')
      else if (body?.detail) detail = body.detail
    } catch { /* keep fallback */ }
    throw new Error(detail)
  }
  return res.json()
}

export const api = {
  checkUpdate: (engine) => request(`/api/updates/check/${engine}`, { method: 'POST' }),
  startUpdate: (checkId) => request('/api/updates', { method: 'POST', body: JSON.stringify({ check_id: checkId }) }),
  updateStatus: () => request('/api/updates'),
  hardware: () => request('/api/hardware'),
  engineVersions: () => request('/api/engine-versions'),
  about: () => request('/api/about'),
  exit: () => request('/api/exit', { method: 'POST', headers: { 'X-Launcher-Intent': 'exit' } }),
  models: () => request('/api/models?include_fit=false'),
  search: (q) => request(`/api/models/search?q=${encodeURIComponent(q)}`),
  repoDetail: (repoId) => request(`/api/models/repo/${repoId}`),
  startDownload: (repoId, filename) =>
    request('/api/downloads', { method: 'POST', body: JSON.stringify({ repo_id: repoId, filename }) }),
  downloads: () => request('/api/downloads'),
  catalog: (engine, mode) => request(`/api/catalog/${engine}${mode === 'vllm-docker' ? '?mode=vllm-docker' : ''}`),
  advise: (engine, repoId, config, engineMode) =>
    request('/api/advise', { method: 'POST', body: JSON.stringify({ engine, repo_id: repoId, config, engine_mode: engineMode }) }),
  presets: (engine, repoId) =>
    request(`/api/presets?engine=${engine}&repo_id=${encodeURIComponent(repoId)}`),
  launch: (engineMode, repoId, config) =>
    request('/api/servers', { method: 'POST', body: JSON.stringify({ engine_mode: engineMode, repo_id: repoId, config }) }),
  servers: () => request('/api/servers'),
  favorites: () => request('/api/favorites'),
  archiveFavorite: (id) => request(`/api/favorites/${id}`, { method: 'DELETE' }),
  previousLaunch: (repoId) => request(`/api/previous-launch?repo_id=${encodeURIComponent(repoId)}`),
  saveFavorite: (id, name, remember) => request(`/api/servers/${id}/favorites`, { method: 'POST', body: JSON.stringify({ name, default_for_model: remember }) }),
  clearDefault: id => request(`/api/favorites/${id}/default`, { method: 'DELETE' }),
  launchFavorite: (id) => request(`/api/favorites/${id}/launch`, { method: 'POST' }),
  benchmarks: () => request('/api/benchmarks'),
  benchmarkJob: () => request('/api/benchmarks/job', { cache: 'no-store' }),
  runBenchmark: body => request('/api/benchmarks/run', { method: 'POST', body: JSON.stringify(body) }),
  testServer: id => request(`/api/servers/${id}/benchmark/run`, { method: 'POST' }),
  cancelBenchmark: id => request(`/api/benchmarks/job/${id}/cancel`, { method: 'POST' }),
  benchmark: (id) => request(`/api/servers/${id}/benchmark`, { method: 'POST' }),
  serverLogs: (id, n = 200) => request(`/api/servers/${id}/logs?n=${n}`),
  lastTiming: () => request('/api/timing/last', { cache: 'no-store' }),
  clearGpu: ids => request('/api/gpu/clear', { method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Launcher-Intent': 'model-control' },
    body: JSON.stringify({ ids }) }),
  stopModel: id => request(`/api/servers/${encodeURIComponent(id)}/stop-model`, {
    method: 'POST', headers: { 'X-Launcher-Intent': 'model-control' } }),
  stopServer: (id) => request(`/api/servers/${id}/stop`, { method: 'POST' }),
  removeServer: (id) => request(`/api/servers/${id}`, { method: 'DELETE' }),
  chat: (id, messages) =>
    request(`/api/servers/${id}/chat`, { method: 'POST', body: JSON.stringify({ messages }) }),
  settings: () => request('/api/settings'),
  saveSettings: (data) => request('/api/settings', { method: 'PUT', body: JSON.stringify(data) }),
  openwebui: () => request('/api/openwebui'),
  launchOpenwebui: () => request('/api/openwebui/launch', { method: 'POST' }),
  stopOpenwebui: () => request('/api/openwebui/stop', { method: 'POST' }),
}

export function gb(bytes) {
  if (bytes == null) return '?'
  return (bytes / 1024 ** 3).toFixed(1)
}

export const ENGINE_LABELS = {
  'vllm-native': 'vLLM',
  'vllm-docker': 'vLLM (Docker)',
  llamacpp: 'llama.cpp',
  ikllama: 'ik_llama.cpp',
  exllamav3: 'ExLlamaV3 (TabbyAPI)',
  strata: 'Strata',
  ninfer: 'NInfer',
  tensorfold: 'TensorFold',
  sglang: 'SGLang',
  tgi: 'Hugging Face TGI',
}

export async function streamChat(id, messages, receive, signal) {
  const response = await fetch(`/api/servers/${encodeURIComponent(id)}/chat`, {
    method: 'POST', signal,
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ messages, stream: true }),
  })
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail || `Chat failed (HTTP ${response.status}).`)
  }
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader()
  let pending = ''
  let complete = false
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      const lines = (pending + value).split('\n')
      pending = lines.pop()
      for (const line of lines) {
        if (!line.trim()) continue
        const event = JSON.parse(line)
        if (event.error) throw new Error(event.error)
        if (event.done) complete = true
        else receive(event)
      }
    }
    if (!complete) throw new Error('The model connection closed before the reply finished.')
  } finally {
    await reader.cancel().catch(() => {})
    reader.releaseLock()
  }
}
