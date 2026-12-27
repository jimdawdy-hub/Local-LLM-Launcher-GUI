import { useState } from 'react'
import { ENGINE_LABELS } from '../api.js'
import './benchmark-comparison.css'

const settings = {
  threads: 'Threads', batch_size: 'Batch', ubatch_size: 'Micro-batch',
  n_gpu_layers: 'GPU layers', split_mode: 'Split', n_cpu_moe: 'MoE layers on CPU',
  flash_attn: 'Flash attention', cache_type_k: 'Key cache', cache_type_v: 'Value cache', numa: 'NUMA',
  build: 'Build', backend: 'Backend', gpu: 'GPU', cpu: 'CPU',
}
const rates = [
  ['prefill_tps', 'Prefill', 'var(--blue)'],
  ['generation_tps', 'Decode', 'var(--violet)'],
  ['combined_tps', 'Combined', 'var(--caution)'],
  ['request_tps', 'End to end', 'var(--accent)'],
]
const number = n => n > 0 && n < 0.005 ? '<0.01' : n.toLocaleString(undefined, { maximumFractionDigits: 2 })
const isLog = row => (row.source ?? 'server-log') === 'server-log'
const isServer = row => isLog(row) || row.source === 'server-request'

function testName(row) {
  const { workload, metrics } = row
  const source = isLog(row) ? `Server log · ${metrics.basis ?? 'unknown method'}` : row.source
  const repeats = workload?.repetitions == null ? '' : ` · ×${workload.repetitions}`
  // All live requests send the same text. Token counts depend on the model.
  if (source === 'server-request') return `Server request · up to ${workload.generation_tokens} out${repeats}`
  const prompt = workload?.prompt_tokens ?? metrics.prompt_tokens
  const reply = workload?.generation_tokens ?? metrics.generated_tokens
  const size = prompt == null && reply == null ? '' : ` · ${prompt ?? '?'} in / ${reply ?? '?'} out`
  return source + size + (workload?.combined ? ' + combined' : '') + repeats
}

function context(row) {
  const cfg = row.config ?? {}
  // An allocated window and a count of tokens already in it are different measurements.
  const n = isServer(row)
    ? cfg.ctx_size ?? cfg.max_model_len ?? cfg.context_length ?? cfg.max_seq_len ?? cfg.max_total_tokens
    : cfg.context_depth
  return n == null || n === '' ? 'Unknown' : String(n)
}

function Picker({ label, options, value, onChange }) {
  return <label>{label}
    <select value={value} title={value} onChange={event => onChange(event.target.value)}>
      {options.map(option => <option key={option}>{option}</option>)}
    </select>
  </label>
}

function Chart({ groups, depthLabel }) {
  const [expanded, setExpanded] = useState(false)
  const rows = groups.flat()
  const differences = Object.keys(settings).filter(key => new Set(rows.map(row => row.config?.[key])).size > 1)
  const columns = rates.filter(([key], i) =>
    i < 2 || rows.some(row => row.metrics[key] != null || (key === 'combined_tps' && row.workload?.combined))
  ).map(([key, name, color]) => ({
    key, name, color, max: rows.reduce((max, row) => Math.max(max, row.metrics[key] ?? 0), 0),
  }))
  const limit = groups.length === 1 ? 8 : 4
  return (
    <div className="compare-chart" style={{ '--metrics': columns.length }}>
      <p className="muted">
        Prefill reads the prompt. Decode writes the reply.
        {columns.some(c => c.key === 'combined_tps') && ' Combined times both steps together.'}
        {columns.some(c => c.key === 'request_tps') && ' End to end counts output tokens per second including prompt time.'}
        {' '}Each scale shows tokens per second. A dash means unavailable.
        {isLog(rows[0]) && ' Server logs can include different prompts and idle time.'}
      </p>
      <div className="compare-grid compare-axis" aria-hidden="true">
        <strong>{rows.length} {rows.length === 1 ? 'run' : 'runs'} · newest first</strong>
        {columns.map(({ key, name, max }) => <div key={key}>
          <strong>{name}</strong>{max > 0 && <span>0 – {number(max)}</span>}
        </div>)}
      </div>
      {groups.map(group => <div key={group[0].model}>
        <h3>{group[0].model}</h3>
        {group.slice(0, expanded ? group.length : limit).map(row => (
          <div className="compare-grid compare-run" key={row.id}>
            <div>
              <strong>#{row.index} · {depthLabel} {row.depth}</strong>
              <p className="muted">{ENGINE_LABELS[row.engine_mode] ?? row.engine_mode} · {new Date(row.created_at).toLocaleString()}</p>
              {row.source === 'server-request' &&
                <p>{row.metrics.prompt_tokens ?? row.workload.prompt_tokens ?? '—'} in / {row.metrics.generated_tokens ?? '—'} out</p>}
              {!!differences.length && <p>{differences.map(key =>
                `${settings[key]} ${row.config?.[key] ?? '—'}`).join(' · ')}</p>}
            </div>
            {columns.map(({ key, name, color, max }) => {
              const value = row.metrics[key]
              return <div className="compare-rate" key={key}>
                <span>{name}</span>
                <div className={value == null ? undefined : 'compare-track'} aria-hidden="true">
                  {value > 0 && <div style={{ background: color, width: `${100 * value / max}%` }} />}
                </div>
                <span className="mono">{value == null ? '—' : number(value)}</span>
              </div>
            })}
          </div>
        ))}
      </div>)}
      {groups.some(group => group.length > limit) &&
        <button type="button" className="btn btn-secondary" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>
          {expanded ? 'Show recent runs' : `Show all ${rows.length} runs`}
        </button>}
    </div>
  )
}

export default function BenchmarkComparison({ records }) {
  return records.length ? <Comparison key={records.at(-1).id} records={records} /> : null
}

function Comparison({ records }) {
  const latestJob = records.at(-1).job_id
  const [pair, setPair] = useState(() => !!latestJob && records.some(r => r.job_id === latestJob &&
    (r.repo_id !== records.at(-1).repo_id || r.config?.gguf_file !== records.at(-1).config?.gguf_file)))
  const [filter, setFilter] = useState({})
  const entries = records.map((row, i) => ({
    ...row, index: i + 1, test: testName(row), depth: context(row),
    model: row.config?.gguf_file === row.repo_id + '.gguf' ? row.config.gguf_file
      : [row.config?.gguf_file, row.repo_id].filter(Boolean).join(' · '),
  })).reverse()
  const tests = [...new Set(entries.map(row => row.test))]
  const test = tests.includes(filter.test) ? filter.test : tests[0]
  const runs = entries.filter(row => row.test === test)
  const models = [...new Set(runs.map(row => row.model))]
  const first = models.includes(filter.first) ? filter.first : models[0]
  const others = models.filter(model => model !== first)
  const second = others.includes(filter.second) ? filter.second : others[0]
  const selected = (pair ? [first, second] : [first]).map(model => runs.filter(row => row.model === model))
  const server = isServer(runs[0])
  const depthLabel = server ? 'Context size' : 'Context depth'
  const depths = [...new Set(selected[0].map(row => row.depth))]
    .filter(depth => !pair || selected[1].some(row => row.depth === depth))
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))
  const any = server ? 'All sizes' : 'All depths'
  if (!pair && depths.length > 1) depths.unshift(any)
  const depth = depths.includes(filter.depth) ? filter.depth : depths[0]
  const groups = selected.map(group => group.filter(row => depth === any || row.depth === depth))

  return (
    <section className="section benchmark-comparison" aria-label="Compare runs">
      <div className="section-head">
        <h2>Compare runs</h2>
        <div className="compare-mode">
          <button type="button" aria-pressed={!pair} onClick={() => setPair(false)}>One model</button>
          <button type="button" aria-pressed={pair} onClick={() => setPair(true)}>Model vs model</button>
        </div>
      </div>
      <div className="compare-filters">
        <Picker label="Workload" options={tests} value={test} onChange={test => setFilter({ test })} />
        <Picker label={pair ? 'First model' : 'Model'} options={models} value={first}
          onChange={first => setFilter({ ...filter, first })} />
        {pair && others.length > 0 && <Picker label="Second model" options={others} value={second}
          onChange={second => setFilter({ ...filter, second })} />}
        {!!depths.length && <Picker label={depthLabel} options={depths} value={depth}
          onChange={depth => setFilter({ ...filter, depth })} />}
      </div>
      {!depths.length ? <p className="muted" role="status">
        {!others.length ? 'Run this workload on another model to compare them.'
          : `These models have no runs at the same ${depthLabel.toLowerCase()}. Try another model or run the same test on both.`}
      </p> : <Chart key={JSON.stringify([test, first, pair && second, depth])} groups={groups} depthLabel={depthLabel} />}
    </section>
  )
}
