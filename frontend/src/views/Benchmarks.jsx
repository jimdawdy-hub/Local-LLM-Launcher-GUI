import { useCallback, useEffect, useState } from 'react'
import { api } from '../api.js'
import { LaunchSettings } from '../components.jsx'
import RecordExport from '../RecordExport.jsx'
import BenchmarkRunner from './BenchmarkRunner.jsx'
import BenchmarkComparison from './BenchmarkComparison.jsx'

const number = value => value == null ? '—' : value.toLocaleString(undefined, { maximumFractionDigits: 2 })

export default function Benchmarks({ servers }) {
  const [benchmarks, setBenchmarks] = useState(null)
  const [error, setError] = useState('')
  const [revision, setRevision] = useState(0)
  const refresh = useCallback(() => setRevision(n => n + 1), [])
  useEffect(() => {
    let alive = true
    api.benchmarks().then(r => { if (alive) { setBenchmarks(r.benchmarks); setError('') } })
      .catch(err => { if (alive) setError(err.message) })
    return () => { alive = false }
  }, [revision])

  return (
    <div className="stack">
      <BenchmarkRunner servers={servers.filter(s => s.running && s.healthy && s.managed)} onResult={refresh} />
      {error && <p role="alert">{error}</p>}
      {benchmarks?.length === 0 && <div className="empty">Run a test to see how fast your model reads (prefill) and writes (decode). Repeat with different settings to compare results here.</div>}
      {!!benchmarks?.length && <>
        <BenchmarkComparison records={benchmarks} />
        <RecordExport kind="benchmarks" records={benchmarks} />
        <details className="stack">
        <summary>All results and settings</summary>
        <p className="muted">Rates are tokens per second (TPS). A dash means unavailable. Log snapshots cover the whole log. llama.cpp uses total tokens divided by measured time. vLLM averages logged intervals. For llama-bench, counts are per test and times are averages.</p>
        <div className="section benchmark-scroll" tabIndex={0} role="region" aria-label="Benchmark results">
          <table className="data-table benchmark-table">
            <caption className="sr-only">Recorded model performance and launch settings</caption>
            <thead><tr>
              <th scope="col">Model / settings</th><th scope="col">Prefill TPS</th><th scope="col">Decode TPS</th>
              <th scope="col">Combined TPS</th><th scope="col">End to end TPS</th>
              <th scope="col">Prompt tokens</th><th scope="col">Generated tokens</th>
              <th scope="col">Prefill / generation time (ms)</th><th scope="col">Samples (prefill / generation)</th><th scope="col">Measurement / captured</th>
            </tr></thead>
            <tbody>{[...benchmarks].reverse().map(b => (
              <tr key={b.id}>
                <td className="benchmark-model"><strong>{b.repo_id}</strong><p className="small muted">{b.engine_mode}</p>
                  <details><summary>Launch settings</summary><LaunchSettings config={b.config} />
                    {b.config_note && <p className="small muted">Some settings are omitted because they contain credentials or invalid quoting.</p>}
                  </details>
                </td>
                <td className="mono">{number(b.metrics?.prefill_tps)}</td>
                <td className="mono">{number(b.metrics?.generation_tps)}</td>
                <td className="mono">{number(b.metrics?.combined_tps)}</td>
                <td className="mono">{number(b.metrics?.request_tps)}</td>
                <td>{number(b.metrics?.prompt_tokens)}</td><td>{number(b.metrics?.generated_tokens)}</td>
                <td>{number(b.metrics?.prefill_ms)} / {number(b.metrics?.generation_ms)}</td>
                <td>{number(b.metrics?.prefill_samples)} / {number(b.metrics?.generation_samples)}</td>
                <td>{b.metrics?.basis}<p className="small muted">{new Date(b.created_at).toLocaleString()}</p></td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        </details>
      </>}
    </div>
  )
}
