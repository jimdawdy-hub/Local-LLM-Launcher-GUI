import { useEffect, useRef, useState } from 'react'
import ModelChat from '../ModelChat.jsx'
import { api, ENGINE_LABELS } from '../api.js'
import { LaunchSettings, ServerState } from '../components.jsx'

function uptime(startedAt) {
  if (!startedAt) return ''
  const secs = Math.max(0, (Date.now() - new Date(startedAt).getTime()) / 1000)
  const h = Math.floor(secs / 3600)
  const m = Math.floor((secs % 3600) / 60)
  return h > 0 ? `${h}h ${m}m` : `${m}m`
}

function LogViewer({ serverId }) {
  const [lines, setLines] = useState([])
  const boxRef = useRef(null)
  const pinned = useRef(true)

  useEffect(() => {
    let alive = true
    const poll = async () => {
      try {
        const r = await api.serverLogs(serverId, 1000)
        if (alive) setLines(r?.lines ?? [])
      } catch { /* server may be gone */ }
    }
    poll()
    const t = setInterval(poll, 2000)
    return () => { alive = false; clearInterval(t) }
  }, [serverId])

  useEffect(() => {
    const box = boxRef.current
    if (box && pinned.current) box.scrollTop = box.scrollHeight
  }, [lines])

  return (
    <div className="logbox" ref={boxRef}
      onScroll={(e) => {
        const b = e.target
        pinned.current = b.scrollHeight - b.scrollTop - b.clientHeight < 40
      }}>
      {lines.length === 0 ? 'No log output yet…' : lines.join('\n')}
    </div>
  )
}

function StopModel({ server, refresh, notify }) {
  const [stopping, setStopping] = useState(false)
  const stop = async () => {
    if (!window.confirm(`Stop ${server.model} on port ${server.port ?? 'unknown'}? Any active request will end.`)) return
    setStopping(true)
    try {
      if (server.managed === false) await api.stopModel(server.id)
      else await api.stopServer(server.id)
      notify('Model stopped.')
      await refresh()
    } catch (error) {
      notify(error.message, true)
    } finally {
      setStopping(false)
    }
  }
  return <button className="btn btn-danger sm" onClick={stop} disabled={stopping}>
    {stopping ? 'Stopping…' : 'Stop Model'}
  </button>
}

function Endpoint({ endpoint, notify }) {
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(endpoint)
      notify('Endpoint address copied.')
    } catch {
      notify('Could not copy. Select the endpoint address to copy it.', true)
    }
  }
  return <div className="endpoint-line">
    <span className="small muted">API endpoint</span>
    <code>{endpoint}</code>
    <button className="btn btn-secondary sm" onClick={copy}>Copy</button>
  </div>
}

function DetectedServer({ server, notify, refresh }) {
  return <article className="section server-card">
    <div className="section-head server-card-header">
      <div className="server-title">
        <h3>{server.model}</h3>
        <p className="small muted">{ENGINE_LABELS[server.engine] ?? server.engine} · PID {server.pid} · up {uptime(server.started_at)}</p>
      </div>
      <div className="section-actions"><ServerState server={server} />
        <StopModel server={server} refresh={refresh} notify={notify} /></div>
    </div>
    <div className="server-card-body">
      {server.endpoint ? <Endpoint endpoint={server.endpoint} notify={notify} />
        : <p className="small muted">No listening API port verified.</p>}
      {server.endpoint && <ModelChat servers={[server]} />}
    </div>
  </article>
}

function ServerCard({ server, refresh, notify, selected }) {
  const [openLogs, setOpenLogs] = useState(selected || !server.running)
  const [naming, setNaming] = useState(false)
  const [remember, setRemember] = useState(false)
  const loaded = server.healthy || server.load_status === 'successful'
  const [name, setName] = useState('')
  const [saving, setSaving] = useState(false)
  const [benchmarking, setBenchmarking] = useState(false)
  const cardRef = useRef(null)

  useEffect(() => {
    if (selected) cardRef.current?.scrollIntoView({ block: 'start' })
  }, [selected])

  const saveFavorite = async (e) => {
    e.preventDefault()
    if (!name.trim() || saving) return
    setSaving(true)
    try {
      await api.saveFavorite(server.id, name.trim(), remember && loaded)
      setRemember(false)
      notify(`Saved “${name.trim()}” to Favorites.`)
      setNaming(false)
      setName('')
    } catch (err) {
      notify(err.message, true)
    } finally {
      setSaving(false)
    }
  }

  const benchmark = async () => {
    setBenchmarking(true)
    try {
      await api.benchmark(server.id)
      notify('Results saved. Open Benchmarks to compare recorded performance.')
    } catch (err) {
      notify(err.message, true)
    } finally {
      setBenchmarking(false)
    }
  }

  const remove = async () => {
    try {
      await api.removeServer(server.id)
      refresh()
    } catch (err) {
      notify(err.message, true)
    }
  }

  return (
    <div className="section server-card" ref={cardRef}>
      <div className="section-head">
        <div className="server-heading">
          <ServerState server={server} />
          <div>
            <div className="section-title" style={{ border: 'none', padding: 0, margin: 0, textTransform: 'none', letterSpacing: 0, fontSize: 14 }}>
              {server.model}
            </div>
            <div className="small muted" style={{ display: 'flex', gap: 8, marginTop: 2 }}>
              <span>{ENGINE_LABELS[server.engine] ?? server.engine}</span>
              <span className="mono">port {server.port}</span>
              {server.running && <span>up {uptime(server.started_at)}</span>}
            </div>
          </div>
        </div>
        <div className="section-actions">
          {server.running ? (
            <StopModel server={server} notify={notify} refresh={refresh} />
          ) : (
            <button className="btn btn-ghost sm" onClick={remove}>Remove</button>
          )}
        </div>
      </div>

      <div style={{ padding: '14px 20px' }} className="stack">
        <LaunchSettings config={server.config} />
        {server.config_save_error && <p className="small muted">{server.config_save_error}</p>}
        {server.failure_explanation && (
          <div className="why red" style={{ borderLeft: '3px solid var(--nogo)', background: 'var(--nogo-bg)', padding: '8px 10px', borderRadius: 'var(--radius-sm)', fontSize: 12.5 }}>
            <strong>What went wrong:</strong> {server.failure_explanation}
          </div>
        )}

        {server.running && server.healthy && <Endpoint endpoint={server.endpoint} notify={notify} />}

        <div className="row server-controls">
          <button className="btn btn-ghost sm" onClick={() => setOpenLogs(!openLogs)}>
            {openLogs ? 'Hide log' : 'Show log'}
          </button>
          <button className="btn btn-ghost sm" onClick={() => setNaming(!naming)}
            disabled={server.config == null || !!server.config_save_error} aria-expanded={naming}>
            Save Launch Settings to Favorites
          </button>
          {['llamacpp', 'ikllama', 'vllm', 'vllm-native', 'vllm-docker'].includes(server.engine) &&
            <button className="btn btn-ghost sm" onClick={benchmark} disabled={benchmarking}>
              {benchmarking ? 'Reading log…' : 'Save log benchmark'}
            </button>}
        </div>

        {naming && (
          <form className="row favorite-form" onSubmit={saveFavorite}>
            <label htmlFor={`favorite-${server.id}`}>Settings name</label>
            <input id={`favorite-${server.id}`} value={name} onChange={e => setName(e.target.value)}
              placeholder="Qwen3.8 Unsloth Best" maxLength={120} required autoFocus disabled={saving} />
            {loaded && !server.config?.trust_remote_code && !server.config?.extra_args &&
              <label><input type="checkbox" checked={remember} onChange={e => setRemember(e.target.checked)} />
                {' '}Use these settings next time for this model</label>}
            <button className="btn btn-primary sm" disabled={saving || !name.trim()}>{saving ? 'Saving…' : 'Save favorite'}</button>
            <button type="button" className="btn btn-ghost sm" onClick={() => setNaming(false)} disabled={saving}>Cancel</button>
          </form>
        )}

        {openLogs && (
          <>
            <LogViewer serverId={server.id} />
            <p className="small faint mono">Full log file: {server.log_path}</p>
          </>
        )}
        {server.running && server.healthy && <ModelChat servers={[server]} />}
      </div>
    </div>
  )
}

export default function Servers({ servers, serverStatus, refresh, notify, selectedServer, goLaunch }) {
  const detected = servers.filter(server => server.managed === false)
  const managed = servers.filter(server => server.managed !== false)
  return (
    <>
      {serverStatus === 'loading' && <p role="status" className="view-message">Checking local processes…</p>}
      {serverStatus === 'error' && <p role="status" className="view-message inline-error">Server status unavailable. Try Refresh.</p>}
      {servers.length === 0 && serverStatus === 'ready' && (
        <div className="section view-message row between">
          <p>No model servers are running.</p>
          <button className="btn btn-secondary sm" onClick={() => goLaunch(null)}>Launch a model</button>
        </div>
      )}
      {detected.length > 0 && <section aria-labelledby="detected-servers">
        <div className="view-heading">
          <h2 id="detected-servers">External processes</h2>
          <p className="small muted">Detected from local engine processes.</p>
        </div>
        {detected.map(server => <DetectedServer key={server.id} server={server} notify={notify} refresh={refresh} />)}
      </section>}
      {managed.length > 0 && <section aria-labelledby="managed-servers">
        <div className="view-heading"><h2 id="managed-servers">Launcher managed</h2></div>
        {managed.map(s => (
          <ServerCard key={s.id} server={s} refresh={refresh} notify={notify} selected={s.id === selectedServer} />
        ))}
      </section>}
    </>
  )
}
