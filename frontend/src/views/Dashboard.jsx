import { useEffect, useRef, useState } from 'react'
import { api, ENGINE_LABELS } from '../api.js'
import { ServerState, StatusBadge } from '../components.jsx'
import ModelChat from '../ModelChat.jsx'

function OpenWebUIPanel({ notify, hardware }) {
  const [status, setStatus] = useState(null)
  const [busy, setBusy] = useState(false)

  useEffect(() => {
    let current = true
    api.openwebui().then(result => { if (current) setStatus(result) })
      .catch(() => { if (current) setStatus(null) })
    return () => { current = false }
  }, [hardware])

  const launch = async () => {
    setBusy(true)
    try {
      const s = await api.launchOpenwebui()
      setStatus(s)
      const n = s.connected_models || 0
      notify(
        n > 0
          ? `Open WebUI is starting and will connect to your ${n} running model${n > 1 ? 's' : ''}. Your browser opens automatically when it's ready (first run can take a minute).`
          : "Open WebUI is starting; your browser opens when it's ready. Start a model on the Launch tab to chat with it.",
      )
    } catch (e) {
      notify(e.message, true)
    } finally {
      setBusy(false)
    }
  }

  const stop = async () => {
    setBusy(true)
    try {
      setStatus(await api.stopOpenwebui())
      notify('Open WebUI stopped.')
    } catch (e) {
      notify(e.message, true)
    } finally {
      setBusy(false)
    }
  }

  const installed = !!status?.installed
  const running = !!status?.running

  return (
    <div className="webui-panel">
      <div className="webui-info">
        <div className="webui-header">
          <span className="webui-title">Open WebUI</span>
          <StatusBadge level={running ? 'green' : 'neutral'}>{!status ? 'Unknown' : running ? 'Running' : installed ? 'Stopped' : 'Unavailable'}</StatusBadge>
        </div>
        <p className="webui-desc">Open the standalone chat interface in a browser tab.</p>
        <div style={{ display: 'flex', gap: 8 }}>
          {running ? (
            <>
              <a className="btn btn-primary" href={status.url} target="_blank" rel="noreferrer">Open in browser</a>
              <button className="btn btn-secondary" onClick={stop} disabled={busy}>Stop</button>
            </>
          ) : (
            <button className="btn btn-primary" onClick={launch} disabled={!installed || busy}>
              {busy ? 'Launching…' : 'Launch Open WebUI'}
            </button>
          )}
        </div>
      </div>
    </div>
  )
}

const ENGINE_ROWS = [
  ['vllm', 'vllm-native', 'vllm_native'],
  ['vllm_docker', 'vllm-docker', 'vllm_docker'],
  ['llamacpp', 'llamacpp', 'llamacpp_path'],
  ['ikllama', 'ikllama', 'ikllama_path'],
  ['exllamav3', 'exllamav3', 'tabbyapi_path'],
  ['sglang', 'sglang', 'sglang'],
  ['tgi', 'tgi', 'tgi'],
  ['strata', 'strata', 'strata_path'],
  ['ninfer', 'ninfer', 'ninfer_path'],
  ['tensorfold', 'tensorfold', 'tensorfold_path'],
]

function versionLabel(versions, engine) {
  const info = versions?.[engine]
  if (!info) return ''
  const latest = ['ikllama', 'ninfer'].includes(engine) ? 'latest source' : 'latest release'
  let label = info.installed || 'Version unknown'
  if (info.latest) label += ' (' + latest + ' ' + info.latest + ')'
  const tabby = versions.tabbyapi
  if (engine === 'exllamav3' && tabby) {
    label += ' · TabbyAPI ' + (tabby.installed || 'revision unknown')
    if (tabby.latest) label += ' (latest source ' + tabby.latest + ')'
  }
  return label
}

function EngineRow({ name, version, path }) {
  return (
    <div className="engine-row">
      <span className="engine-dot on" aria-hidden="true" />
      <div className="engine-info">
        <div className="engine-heading">
          <span className="engine-name">{name}</span>
          <span className="engine-note">Available</span>
        </div>
        {version && <div className="engine-version">{version}</div>}
        {path && <div className="engine-path" title={path}>{path}</div>}
      </div>
    </div>
  )
}

function RateGauge({ title, phase }) {
  const rate = phase?.tps
  const available = Number.isFinite(rate) && rate >= 0
  const magnitude = 10 ** Math.floor(Math.log10(Math.max(10, rate || 0)))
  const limit = ([1, 2.5, 5, 10].find(step => step * magnitude >= rate) || 1) * magnitude
  const scale = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1, notation: 'compact' })
  const seconds = phase?.seconds
  let duration
  if (Number.isFinite(seconds)) {
    duration = seconds < 1 ? `${Number((seconds * 1000).toPrecision(2))} ms` : `${Number(seconds.toFixed(2))} s`
  }
  const interval = phase?.basis === 'phase' ? 'Full-phase average' : 'Window average'
  const sample = duration ? `${interval} · ${duration}` : interval
  const path = 'M 12 86 A 76 76 0 0 1 164 86'
  return (
    <section className={`rate-gauge ${title === 'Decode' ? 'decode' : 'prefill'}`} aria-label={title}>
      <h3>{title}</h3>
      <div className="dial">
        <svg viewBox="0 0 176 94" aria-hidden="true">
          <path d={path} className="dial-track" />
          {available && rate > 0 && <path d={path} className="dial-fill" pathLength="100"
            strokeDasharray={`${rate / limit * 100} 100`} />}
          <path d="M 22 86 A 66 66 0 0 1 154 86" className="dial-ticks" pathLength="100" strokeDasharray=".6 4.37" />
        </svg>
        <div className="dial-reading">
          <strong>{available ? rate.toLocaleString(undefined, { maximumSignificantDigits: 4 }) : '—'}</strong>
          <span>tokens/s</span>
        </div>
      </div>
      {available && <div className="dial-scale" aria-label={`Scale 0 to ${limit} tokens per second`}><span>0</span><span>{scale.format(limit)}</span></div>}
      <p className="dial-sample">{available ? sample : 'Timing unavailable'}</p>
    </section>
  )
}

function Performance({ timing }) {
  const sample = timing.sample
  const completed = sample?.completed_at ? new Date(sample.completed_at) : null
  return (
    <section className="section performance" aria-labelledby="performance-title">
      <div className="section-head">
        <h2 id="performance-title">Inference speed</h2>
        <span className="panel-meta">Last model call</span>
      </div>
      <div className="dial-grid">
        <RateGauge title="Decode" phase={sample?.decode} />
        <RateGauge title="Prefill" phase={sample?.prefill} />
      </div>
      <div className="snapshot-note">
        <span>{timing.status === 'loading' ? 'Fetching last call…' : timing.status === 'error' ? 'Timing request failed.'
          : sample?.model || 'No measured call yet.'}
          {completed && Number.isFinite(completed.getTime()) && <> · <time dateTime={completed.toISOString()}>{completed.toLocaleString()}</time></>}
        </span>
        <span>Click Refresh to update.</span>
      </div>
    </section>
  )
}

const gib = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 })

function DeviceMemory({ gpu }) {
  const total = gpu.vram_total_mb / 1024
  const used = total - gpu.vram_free_mb / 1024
  const tick = 2 ** Math.max(0, Math.ceil(Math.log2(total / 32)))
  const majorTick = tick * Math.max(1, Math.ceil(total / (4 * tick)))
  const labels = [majorTick, 2 * majorTick, 3 * majorTick].filter(value => value < total * 0.85)
  const label = `GPU ${gpu.index} · ${gpu.name}`
  return <li>
    <div className="device-heading"><strong>{label}</strong>
      {total > 0 && <span>{gib.format(used)} / {gib.format(total)} GiB</span>}
    </div>
    {total > 0 ? <>
      <progress value={used} max={total} aria-label={`${label} allocated memory`}
        aria-valuetext={`${gib.format(used)} of ${gib.format(total)} GiB used`} />
      <div className="device-ticks" aria-hidden="true" style={{ '--tick-spacing': `${100 * tick / total}%` }} />
      <div className="device-scale" aria-hidden="true" title={`${tick} GiB per tick`}>
        <span>0</span>
        {labels.map(value => <span key={value} className="device-scale-mark"
          style={{ left: `${100 * value / total}%` }}>{gib.format(value)}</span>)}
        <span>{gib.format(total)} GiB</span>
      </div>
    </> : <span>Capacity unavailable</span>}
  </li>
}

function GPUMemory({ hardware, running, serverStatus, refreshSystem }) {
  const devices = hardware?.gpus ?? []
  const total = devices.reduce((sum, gpu) => sum + gpu.vram_total_mb, 0)
  const used = devices.reduce((sum, gpu) => sum + gpu.vram_total_mb - gpu.vram_free_mb, 0)
  const percent = total > 0 ? Math.min(100, Math.max(0, Math.round(used * 100 / total))) : null
  const dialog = useRef(null)
  const [targets, setTargets] = useState([])
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const open = () => {
    setTargets(running.map(({ id, model, engine }) => ({ id, model, engine })))
    setError('')
    dialog.current.showModal()
  }
  const clear = async () => {
    setBusy(true)
    setError('')
    try {
      const report = await api.clearGpu(targets.map(server => server.id))
      setResult(report)
      dialog.current?.close()
      await refreshSystem()
    } catch (err) {
      setError(err.message)
    } finally {
      setBusy(false)
    }
  }
  return (
    <section className="section memory-card" aria-labelledby="memory-title">
      <div className="section-head"><h2 id="memory-title">GPU memory</h2>
        <span className="panel-meta">{devices.length ? `${devices.length} GPU${devices.length > 1 ? 's' : ''}` : 'VRAM'}</span>
      </div>
      <div className="memory-body">
        <div className="memory-ring" style={{ '--usage': `${percent ?? 0}%` }}>
          <div><strong>{percent ?? '—'}{percent != null && <small>%</small>}</strong><span>Allocated</span></div>
        </div>
        <p className="sb-status">{percent != null ? `${(used / 1024).toFixed(1)} / ${gib.format(total / 1024)} GiB`
          : hardware ? 'No GPU memory reported' : 'Checking memory…'}</p>
        <ul className="device-list">{devices.map(gpu => <DeviceMemory key={gpu.index} gpu={gpu} />)}</ul>
        <button className="btn btn-secondary clear-btn" onClick={open}
          disabled={!running.length || serverStatus !== 'ready' || busy}>Clear GPU</button>
        {result && <div className="clear-result" role="status">
          <p>Stopped {result.stopped.length} model server{result.stopped.length === 1 ? '' : 's'}.</p>
          {Number.isFinite(result.before_mib) && Number.isFinite(result.after_mib) &&
            <p>Driver-reported memory: {result.before_mib.toLocaleString()} → {result.after_mib.toLocaleString()} MiB.</p>}
          {result.failed.map(failure => <p key={failure.id} className="inline-error">{failure.id} · {failure.detail}</p>)}
        </div>}
      </div>
      <dialog className="exit-dialog" ref={dialog} aria-labelledby="clear-title"
        onCancel={event => { if (busy) event.preventDefault() }}>
        <h2 id="clear-title">Clear GPU memory?</h2>
        <p>Stopping the following model servers releases their GPU allocations. Other applications keep their memory.</p>
        <ul className="clear-targets">{targets.map(server => <li key={server.id}>
          <strong>{server.model}</strong> · {ENGINE_LABELS[server.engine] || server.engine} <code>{server.id}</code>
        </li>)}</ul>
        {error && <p role="alert" className="inline-error">{error}</p>}
        <div className="row exit-actions">
          <button type="button" className="btn btn-ghost" autoFocus disabled={busy} onClick={() => dialog.current.close()}>Cancel</button>
          <button type="button" className="btn btn-danger" disabled={busy} onClick={clear}>{busy ? 'Clearing…' : 'Stop and clear'}</button>
        </div>
      </dialog>
    </section>
  )
}

function RunningServers({ running, serverStatus, setTab }) {
  return (
    <section className="section runtime-panel">
      <div className="section-head"><h2>Running servers</h2>
        <button className="text-link" onClick={() => setTab('servers')}>View servers <span aria-hidden="true">↗</span></button>
      </div>
      {serverStatus === 'loading' && <p className="view-message" role="status">Checking local processes…</p>}
      {serverStatus === 'error' && <p className="view-message inline-error" role="status">Server status unavailable. Try Refresh.</p>}
      {serverStatus === 'ready' && !running.length && <p className="view-message">No model servers are running.</p>}
      {running.length > 0 && <ul className="runtime-list">
        {running.map(server => <li className="runtime-row" key={server.id}>
          <div className="runtime-name"><strong>{server.model}</strong>
            <span className="small muted">{ENGINE_LABELS[server.engine] ?? server.engine} · {server.managed === false ? 'External process' : 'Launcher managed'}</span>
          </div>
          <code className="runtime-port">{server.port ? `:${server.port}` : 'No port'}</code><ServerState server={server} />
        </li>)}
      </ul>}
    </section>
  )
}

export default function Dashboard({ hardware, servers, serverStatus, setTab, notify, timing, refreshSystem }) {
  const [versions, setVersions] = useState(null)
  const [showEngines, setShowEngines] = useState(false)
  useEffect(() => {
    if (!showEngines) return
    let active = true
    api.engineVersions().then(result => { if (active) setVersions(result) }).catch(() => {})
    return () => { active = false }
  }, [showEngines])
  const running = servers.filter(server => server.running)
  const engines = hardware?.engines ?? {}
  const activeModes = [...new Set(serverStatus === 'ready' ? running.map(server => server.engine) : [])]
  const alternatives = ENGINE_ROWS.filter(([, mode, key]) => engines[key] && !activeModes.includes(mode))
  const engineStatus = serverStatus === 'loading' ? 'Checking processes…'
    : serverStatus === 'error' ? 'Process status unavailable' : 'No active engine'
  const stats = [
    ['Running servers', serverStatus === 'ready' ? running.length : null, ''],
    ['System RAM', hardware?.ram_gb, 'GB'],
    ['CPU cores', hardware?.cpu_cores, ''],
    ['Disk free', hardware?.disk_free_gb?.toLocaleString(), 'GB'],
  ]
  return (
    <div className="dashboard">
      <div className="dash-grid">
        <div className="dash-column">
          <section className="section overview"><div className="section-head"><h2>System overview</h2></div>
            <dl className="metrics">{stats.map(([label, value, unit]) => <div key={label}>
              <dt>{label}</dt><dd>{value ?? '—'}{unit && value != null && <small>{unit}</small>}</dd>
            </div>)}</dl>
          </section>
          <Performance timing={timing} />
        </div>
        <GPUMemory hardware={hardware} running={running} serverStatus={serverStatus} refreshSystem={refreshSystem} />
      </div>
      <RunningServers running={running} serverStatus={serverStatus} setTab={setTab} />
      <ModelChat servers={servers} />
      <OpenWebUIPanel notify={notify} hardware={hardware} />
      <details className="section engines" onToggle={event => setShowEngines(event.currentTarget.open)}>
        <summary>
          <span className="engine-summary-title">Inference engines</span>
          <span className="engine-summary-status">{activeModes.length ? activeModes.map(mode =>
            <span className="engine-active" key={mode}><i aria-hidden="true" />{ENGINE_LABELS[mode] ?? mode} · active</span>
          ) : engineStatus}</span>
        </summary>
        {showEngines && <>
          {activeModes.map(mode => {
            const entry = ENGINE_ROWS.find(([, id]) => id === mode)
            if (!entry) return null
            const [version, , key] = entry
            const path = engines[key]
            const installed = versionLabel(versions, version)
            if (!installed && typeof path !== 'string') return null
            return <div className="engine-installation" key={mode}>
              <span>{ENGINE_LABELS[mode]} installation{installed && ` · ${installed}`}</span>
              {typeof path === 'string' && <code>{path}</code>}
            </div>
          })}
          {alternatives.map(([version, mode, key]) => {
            return <EngineRow key={mode} name={ENGINE_LABELS[mode]}
              version={versionLabel(versions, version)}
              path={typeof engines[key] === 'string' ? engines[key] : null} />
          })}
          {!alternatives.length && <p className="view-message">{!hardware ? 'Checking installed engines…'
            : activeModes.length ? 'No other installed engines.' : 'No installed engines detected.'}</p>}
        </>}
      </details>
    </div>
  )
}
