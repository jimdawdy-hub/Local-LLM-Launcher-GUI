import { useCallback, useEffect, useRef, useState } from 'react'
import { api, gb, ENGINE_LABELS } from '../api.js'
import { StatusBadge } from '../components.jsx'

function InstalledCard({ model, goLaunch }) {
  const cached = model.source === 'hf-cache'
  const title = cached ? model.repo_id : model.repo_id.split(/[\\/]/).pop()
  return (
    <div className="modelcard local-model">
      <div className="local-model-label">
        <div className="title">{cached
          ? <a href={`https://huggingface.co/${model.repo_id}`} target="_blank" rel="noreferrer">{title}</a>
          : title}</div>
        <div className="meta small muted">
          <span>{model.format === 'gguf' ? 'GGUF' : model.format}</span>
          {model.quant && <span>{model.quant}</span>}
          {model.format === 'strata' ? <span>Run config</span> : <span>{model.size_gb} GB</span>}
          <span>{cached ? 'Hugging Face cache' : 'Local folder'}</span>
        </div>
        {!cached && <code className="local-path" title={model.path}>{model.path}</code>}
      </div>
      <div className="model-actions">
        <button className="btn btn-secondary sm" onClick={() => goLaunch(model)}>Configure launch</button>
      </div>
    </div>
  )
}

function DownloadRow({ d }) {
  const level = d.status === 'error' ? 'red' : d.status === 'done' ? 'green' : 'amber'
  return (
    <div className="row" style={{ padding: '7px 0' }}>
      <StatusBadge level={level}>{d.status}</StatusBadge>
      <div style={{ flex: 1 }}>
        <span className="mono small">{d.repo_id}{d.filename ? ` · ${d.filename}` : ''}</span>
        {d.status === 'running' && (
          <div className="gpubar" style={{ marginTop: 4 }}>
            {d.percent == null
              ? <span className="small muted">Downloading — progress unavailable</span>
              : <div className="track"><div className="fill" style={{ width: `${d.percent}%` }} /></div>}
          </div>
        )}
        {d.error && <p className="small" style={{ color: 'var(--nogo)' }}>{d.error}</p>}
      </div>
      <span className="mono small muted">
        {d.status === 'running' ? (d.percent == null ? 'In progress' : `${gb(d.bytes_done)} / ${gb(d.bytes_total)} GB`) : d.status}
      </span>
    </div>
  )
}

function SearchResult({ r, onPick, busy }) {
  return (
    <div className="modelcard">
      <div style={{ flex: 1 }}>
        <div className="title">
          <a href={`https://huggingface.co/${r.repo_id}`} target="_blank" rel="noreferrer">{r.repo_id}</a>
        </div>
        <div className="meta small muted">
          {r.is_gguf && <StatusBadge>GGUF</StatusBadge>}
          {r.gated && <StatusBadge level="amber">license required</StatusBadge>}
          {r.downloads != null && <span>{r.downloads.toLocaleString()} downloads</span>}
        </div>
      </div>
      <button className="btn btn-ghost sm" disabled={busy} onClick={() => onPick(r)}>Download…</button>
    </div>
  )
}

function DownloadFit({ fit }) {
  if (!fit) return <p className="small muted">Memory fit unknown</p>
  const [label, color] = {
    green: ['Likely fits', 'var(--go)'],
    yellow: ['Tight fit', 'var(--caution)'],
    red: ['May run out of memory', 'var(--nogo)'],
  }[fit.level]
  return (
    <p className="small">
      <strong style={{ color }}>{label}</strong>
      {' · '}~{fit.needed_gb.toFixed(1)} GB to run
    </p>
  )
}

function PickFileModal({ repo, onClose, onStart }) {
  const modalRef = useRef(null)

  useEffect(() => {
    if (!repo) return
    const handleKey = (e) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', handleKey)
    const el = modalRef.current
    if (el) {
      const first = el.querySelector('button, [href], input, select, textarea, [tabindex]:not([tabindex="-1"])')
      if (first) first.focus()
    }
    return () => document.removeEventListener('keydown', handleKey)
  }, [repo, onClose])

  if (!repo) return null
  const estimate = repo.memory_estimate
  return (
    <div className="overlay" onClick={onClose}>
      <div className="modal" ref={modalRef} role="dialog" aria-modal="true"
        aria-label={`Download options for ${repo.repo_id}`}
        onClick={(e) => e.stopPropagation()}>
        <h2 style={{ overflowWrap: 'anywhere' }}>{repo.repo_id}</h2>
        {estimate && (
          <p style={{ marginTop: 8 }}>
            Estimated for one chat with {estimate.context.toLocaleString()} tokens in {ENGINE_LABELS[estimate.engine]}.
            {' '}Budget ~{estimate.available_gb.toFixed(1)} GB ({estimate.basis}).
            {' '}Actual use can vary. Check again on Launch.
          </p>
        )}
        {repo.is_gguf ? (
          <>
            <p className="small muted" style={{ margin: '8px 0 12px' }}>
              Pick one main file. Q4_K_M usually balances quality and size.
              Drafts and image projectors are optional files that need a matching model.
            </p>
            <table className="plain">
              <tbody>
                {repo.gguf_files.map((f) => (
                  <tr key={f.filename}>
                    <td className="small" style={{ overflowWrap: 'anywhere' }}>
                      <div className="mono small">{f.filename}</div>
                      {!f.companion && <DownloadFit fit={f.fit} />}
                      {f.companion && <div className="muted">{f.companion} · requires the main model</div>}
                      {f.parts > 1 && (
                        <div className="muted">
                          {f.missing_parts?.length
                            ? `${f.parts}-part set · ${f.missing_parts.length} missing on Hugging Face`
                            : `${f.parts}-part set · all parts download together`}
                        </div>
                      )}
                    </td>
                    <td className="mono small muted">
                      {!f.size_bytes || f.size_unknown || f.missing_parts?.length
                        ? 'Size unknown' : f.size_gb + ' GB' + (f.parts > 1 ? ' total' : '')}
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <button className="btn btn-primary sm" disabled={f.missing_parts?.length > 0}
                        onClick={() => onStart(repo.repo_id, f.filename)}>
                        Download
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </>
        ) : (
          <>
            <div style={{ margin: '8px 0 12px' }}>
              <DownloadFit fit={repo.fit} />
            </div>
            <button className="btn btn-primary" onClick={() => onStart(repo.repo_id, null)}>
              Download full model{repo.safetensors_total_bytes > 0 && ' · ' + gb(repo.safetensors_total_bytes) + ' GB of weights'}
            </button>
          </>
        )}
        <div style={{ marginTop: 14 }}>
          <button className="btn btn-ghost sm" onClick={onClose}>Cancel</button>
        </div>
      </div>
    </div>
  )
}

export default function Models({ goLaunch, notify, openSettings }) {
  const [models, setModels] = useState(null)
  const [localQuery, setLocalQuery] = useState('')
  const [scanning, setScanning] = useState(true)
  const [scanError, setScanError] = useState(false)
  const [query, setQuery] = useState('')
  const [results, setResults] = useState(null)
  const [searching, setSearching] = useState(false)
  const [pickRepo, setPickRepo] = useState(null)
  const [downloads, setDownloads] = useState([])
  const completedDownloads = useRef(new Set())
  const modelRequest = useRef(null)

  const refreshModels = useCallback(() => {
    if (modelRequest.current) return modelRequest.current
    setScanning(true)
    setScanError(false)
    modelRequest.current = api.models().then(r => setModels(r.models)).catch(() => setScanError(true))
      .finally(() => { setScanning(false); modelRequest.current = null })
    return modelRequest.current
  }, [])

  useEffect(() => {
    refreshModels()
    const t = setInterval(async () => {
      try {
        const r = await api.downloads()
        const list = r?.downloads ?? []
        setDownloads(list)
        const done = list.filter((d) => d.status === 'done')
        if (done.some((d) => !completedDownloads.current.has(d.id))) refreshModels()
        for (const d of done) completedDownloads.current.add(d.id)
      } catch { /* ignore poll errors */ }
    }, 2000)
    return () => clearInterval(t)
  }, [refreshModels])

  const doSearch = async (e) => {
    e.preventDefault()
    if (!query.trim()) return
    setSearching(true)
    try {
      const r = await api.search(query.trim())
      setResults(r?.results ?? [])
    } catch (err) {
      notify(err.message, true)
    } finally {
      setSearching(false)
    }
  }

  const pick = async (r) => {
    try {
      setPickRepo(await api.repoDetail(r.repo_id))
    } catch (err) {
      notify(err.message, true)
    }
  }

  const startDownload = async (repoId, filename) => {
    setPickRepo(null)
    try {
      await api.startDownload(repoId, filename)
      notify(`Download started: ${repoId}`)
    } catch (err) {
      notify(err.message, true)
    }
  }

  const active = downloads.filter((d) => d.status !== 'done')
  const filter = localQuery.trim().toLowerCase()
  const visible = models?.filter(m => [m.repo_id, m.path, m.format, m.quant]
    .some(value => value?.toLowerCase().includes(filter))) ?? []

  return (
    <>
      <section className="section" aria-labelledby="installed-models">
        <div className="section-head library-header">
          <div>
            <h2 id="installed-models">Installed models</h2>
            {models && <p className="section-subtitle">{models.length} found on this computer</p>}
          </div>
          <div className="section-actions">
            <button className="btn btn-ghost sm" onClick={openSettings}>Model folders</button>
            <button className="btn btn-secondary sm" onClick={refreshModels} disabled={scanning}>
              {scanning ? 'Scanning…' : 'Rescan'}
            </button>
          </div>
        </div>
        <div className="library-body">
          {scanError && <p className="inline-error" role="status">Could not scan model files. Check your folders or try Rescan.</p>}
          {!models && scanning && <p className="muted" role="status">Looking for local files…</p>}
          {models?.length > 0 && <input className="local-search" type="search" value={localQuery}
            onChange={event => setLocalQuery(event.target.value)} placeholder="Filter installed models" aria-label="Filter installed models" />}
          {models?.length === 0 && !scanError && <p className="muted">Add a model folder or download a model below.</p>}
          {models?.length > 0 && visible.length === 0 && <p className="muted">No installed models match your filter.</p>}
          <div className="stack">
            {visible.map(m => <InstalledCard key={m.repo_id + m.path} model={m} goLaunch={goLaunch} />)}
          </div>
        </div>
      </section>
      {/* SEARCH */}
      <div className="section">
        <div className="section-head">
          <div>
            <h2>Download models</h2>
            <div className="section-subtitle">Search Hugging Face</div>
          </div>
        </div>
        <div style={{ padding: '14px 20px' }}>
          <form className="row" onSubmit={doSearch}>
            <input style={{ flex: 1 }} value={query} onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. Qwen3 8B GGUF" aria-label="Search models" />
            <button className="btn btn-primary" disabled={searching}>
              {searching ? 'Searching…' : 'Search'}
            </button>
          </form>
          {results && (
            <div className="stack" style={{ marginTop: 12 }}>
              {results.length === 0 && <p className="muted small">No matches — try different words.</p>}
              {results.map((r) => <SearchResult key={r.repo_id} r={r} onPick={pick} />)}
            </div>
          )}
        </div>
      </div>

      {/* DOWNLOADS */}
      {active.length > 0 && (
        <div className="section">
          <div className="section-head">
            <div className="section-title">Downloads</div>
          </div>
          <div style={{ padding: '10px 16px' }}>
            {active.map((d) => <DownloadRow key={d.id} d={d} />)}
          </div>
        </div>
      )}

      <PickFileModal repo={pickRepo} onClose={() => setPickRepo(null)} onStart={startDownload} />
    </>
  )
}
