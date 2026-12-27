import { useEffect, useState } from 'react'
import { api, ENGINE_LABELS } from '../api.js'
import './benchmark-runner.css'

const fields = [
  ['batch_size', 'Batch · -b', '512, 2048', 'Tokens read together'],
  ['ubatch_size', 'Micro-batch · -ub', '128, 512', 'Tokens handled in one hardware step'],
  ['n_gpu_layers', 'Layers on GPU · -ngl', '0, 24', 'Use 0 for CPU only'],
  ['split_mode', 'GPU split · -sm', 'layer, row', 'none, layer, row or tensor'],
  ['n_cpu_moe', 'Expert layers on CPU · -ncmoe', '0, 8', 'For mixture-of-experts models'],
  ['flash_attn', 'Flash Attention · -fa', 'on, off', 'auto, on or off'],
  ['cache_type_k', 'Key cache · -ctk', 'f16, q8_0', 'Try q8_0 or q4_0 to save memory'],
  ['cache_type_v', 'Value cache · -ctv', 'f16, q8_0', 'Smaller values may need Flash Attention'],
  ['threads', 'CPU threads · -t', '4, 8', 'CPU workers used together'],
  ['numa', 'Memory placement · --numa', 'off, distribute', 'off, distribute, isolate or numactl'],
]
const counts = [
  ['prompt_tokens', 'Input tokens', 131072],
  ['generation_tokens', 'Output tokens', 8192],
  ['repetitions', 'Repetitions', 50],
]
const defaults = { prompt_tokens: 512, generation_tokens: 128, repetitions: 5, combined: false }

function modelChoices(models) {
  return models.flatMap(m => (m.gguf_files ?? []).filter(f =>
    !f.companion && !/-(?!00001)\d{5}-of-\d{5}\.gguf$/i.test(f.filename)
  ).map(f => ({ repo_id: m.repo_id, gguf_file: f.filename })))
}

function modelLabel(target) {
  return target.gguf_file.toLowerCase() === target.repo_id.toLowerCase() + '.gguf'
    ? target.gguf_file : target.repo_id + ' · ' + target.gguf_file
}

function busy(job) {
  return ['running', 'stopping'].includes(job?.state)
}

export default function BenchmarkRunner({ onResult, servers }) {
  const [job, setJob] = useState(null)
  const [models, setModels] = useState([])
  const [mode, setMode] = useState('native')
  const [first, setFirst] = useState('0')
  const [second, setSecond] = useState('')
  const [serverId, setServerId] = useState('')
  const [work, setWork] = useState(defaults)
  const [settings, setSettings] = useState({})
  const [error, setError] = useState('')
  const [sending, setSending] = useState(false)
  const native = mode === 'native'
  const currentServer = servers.find(s => s.id === serverId) ?? servers[0]
  const selected = second ? [models[first], models[second]] : [models[first]]
  const total = Object.values(settings).reduce((n, v) =>
    n * Math.max(1, new Set(v.toLowerCase().split(',').map(s => s.trim()).filter(Boolean)).size), selected.length)

  useEffect(() => {
    let active = true
    const fail = err => { if (active) setError(err.message) }
    api.models().then(r => { if (active) setModels(modelChoices(r.models)) }).catch(fail)
    api.benchmarkJob().then(r => { if (active) setJob(r) }).catch(fail)
    return () => { active = false }
  }, [])

  useEffect(() => {
    if (!busy(job)) return
    let active = true
    const poll = async () => {
      try {
        const next = await api.benchmarkJob()
        if (!active) return
        if (next.completed !== job.completed || !busy(next)) onResult()
        setJob(next)
        setError('')
      } catch (err) {
        if (active) {
          setError(err.message)
          timer = setTimeout(poll, 2500)
        }
      }
    }
    let timer = setTimeout(poll, 700)
    return () => { active = false; clearTimeout(timer) }
  }, [job, onResult])

  async function submit(e) {
    e.preventDefault()
    setError('')
    setSending(true)
    try {
      const result = busy(job) ? await api.cancelBenchmark(job.id)
        : native ? await api.runBenchmark({ models: selected, ...work, settings })
        : await api.testServer(currentServer.id)
      setJob(previous => ({ binary: previous.binary, ...result }))
      if (!busy(result)) onResult()
    } catch (err) {
      setError(err.message)
    } finally {
      setSending(false)
    }
  }

  const status = { complete: 'Complete', failed: 'Stopped', cancelled: 'Cancelled', running: 'Running', stopping: 'Stopping…' }
  return <form className="section bench-runner" onSubmit={submit}>
    <div className="row">
      <h2>Run a benchmark</h2>
      <select aria-label="Benchmark method" value={mode} disabled={sending || busy(job)} onChange={e => { setMode(e.target.value); setError('') }}>
        <option value="native">llama-bench · GGUF</option>
        <option value="live">Running server · Chat</option>
      </select>
    </div>
    <fieldset disabled={sending || busy(job)}>
      {native ? <>
        <div className="bench-choices">
          <label>Model
            <select value={first} onChange={e => { setFirst(e.target.value); if (second === e.target.value) setSecond('') }}>
              {!models.length && <option value="0">No GGUF models found</option>}
              {models.map((m, i) => <option key={i} value={i}>{modelLabel(m)}</option>)}
            </select>
          </label>
          <label>Compare with
            <select value={second} onChange={e => setSecond(e.target.value)}>
              <option value="">Same model across runs</option>
              {models.map((m, i) => String(i) !== first && <option key={i} value={i}>{modelLabel(m)}</option>)}
            </select>
          </label>
          <label>Context depth · -d
            <input value={settings.context_depth ?? ''} placeholder="0" onChange={e => setSettings({ ...settings, context_depth: e.target.value })} />
          </label>
        </div>
        <p>Depth is the number of tokens already in memory. Enter 0, 4096 to test both an empty and a longer chat.</p>
        <details>
          <summary>Workload and hardware settings</summary>
          <div className="bench-choices">
            {counts.map(([key, label, max]) => <label key={key}>{label}
              <input type="number" min="1" max={max} required value={work[key]} onChange={e =>
                setWork({ ...work, [key]: e.target.value === '' ? '' : Number(e.target.value) })} />
            </label>)}
          </div>
          <label className="row"><input type="checkbox" checked={work.combined} onChange={e => setWork({ ...work, combined: e.target.checked })} />
            Include combined test (-pg) · read and reply in one pass</label>
          <p>Blank uses the engine default. Commas test every combination, up to 64 runs. Hardware and build support varies.</p>
          <div className="bench-parameters">
            {fields.map(([key, label, example, hint]) => <label key={key}>{label}
              <input placeholder={example} value={settings[key] ?? ''} onChange={e => setSettings({ ...settings, [key]: e.target.value })} />
              <span>{hint}</span>
            </label>)}
          </div>
          <button className="text-link" type="button" onClick={() => { setWork(defaults); setSettings({}) }}>Reset workload and hardware</button>
        </details>
        {job && !job.binary && <p className="why yellow">Install llama-bench next to llama-server or on PATH. The llama.cpp source build in Settings includes it.</p>}
        {!!servers.length && <p className="why yellow">This loads another copy into memory. Stop other servers first for a fair test.</p>}
      </> : <>
        <label>Running server
          <select value={currentServer?.id || ''} onChange={e => setServerId(e.target.value)}>
            {!servers.length && <option value="">Launch a model, then return here</option>}
            {servers.map(s => <option key={s.id} value={s.id}>{s.model} · {ENGINE_LABELS[s.engine]} · port {s.port}</option>)}
          </select>
        </label>
        <p>Send one fixed message asking for water-saving tips, capped at 128 output tokens. End to end counts output tokens over the whole request. Only servers that report reading or writing speed show those bars. Repeated prompts may be cached.</p>
      </>}
    </fieldset>
    <div className="row">
      <button className={'btn ' + (busy(job) ? 'btn-ghost' : 'btn-primary')} disabled={sending || job?.state === 'stopping' || !job ||
        (!busy(job) && (native ? !job.binary || !models.length || total > 64 : !servers.length))}>
        {busy(job) ? 'Cancel benchmark' : 'Run benchmark'}
      </button>
      {busy(job) || !native ? null : <span>{total} {total === 1 ? 'run' : 'runs'} · pp{work.prompt_tokens} prefill · tg{work.generation_tokens} decode
        {work.combined ? ' · combined' : ''} · {work.repetitions} repetitions</span>}
      {status[job?.state] && <strong role="status">{status[job.state]} · {job.completed} of {job.total} saved</strong>}
    </div>
    {native && total > 64 && <p role="alert">Choose fewer values to stay within 64 runs.</p>}
    {(error || job?.error) && <p role="alert">{error || job.error}</p>}
  </form>
}
