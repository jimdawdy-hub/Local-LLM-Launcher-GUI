import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api.js'
import { PALETTES } from './palettes.js'
import { Toast, TopBar, ThemeToggle } from './components.jsx'
import Dashboard from './views/Dashboard.jsx'
import Models from './views/Models.jsx'
import Launch from './views/Launch.jsx'
import Servers from './views/Servers.jsx'
import Settings from './views/Settings.jsx'
import Favorites from './views/Favorites.jsx'
import Benchmarks from './views/Benchmarks.jsx'
import Help from './Help.jsx'

const TABS = [
  { id: 'dashboard', label: 'Dashboard' },
  { id: 'models', label: 'Models' },
  { id: 'launch', label: 'Launch' },
  { id: 'favorites', label: 'Favorites' },
  { id: 'servers', label: 'Servers' },
  { id: 'benchmarks', label: 'Benchmarks' },
  { id: 'settings', label: 'Settings' },
]

const BREADCRUMBS = {
  dashboard: '',
  models: 'Local files and downloads',
  launch: 'Choose a model and check how much memory it needs',
  favorites: 'Saved launch settings',
  servers: 'Processes and launch history',
  benchmarks: 'Measure and compare model speed',
  settings: 'Model folders and engine options',
}

export default function App() {
  const [tab, setTab] = useState('dashboard')
  const [hardware, setHardware] = useState(null)
  const [servers, setServers] = useState([])
  const [serverStatus, setServerStatus] = useState('loading')
  const [toast, setToast] = useState(null)
  const [launchModel, setLaunchModel] = useState(null)
  const [launchKey, setLaunchKey] = useState(0)
  const [refreshing, setRefreshing] = useState(false)
  const [version, setVersion] = useState(null)
  const [selectedServer, setSelectedServer] = useState(null)
  const serversRequest = useRef(null)
  const hardwareRequest = useRef(null)
  const timingRequest = useRef(null)
  const [timing, setTiming] = useState({ status: 'loading' })
  const [theme, setTheme] = useState(() => localStorage.getItem('theme') === 'light' ? 'light' : 'dark')
  const [palette, setPalette] = useState(() => {
    const stored = localStorage.getItem('palette')
    return Object.hasOwn(PALETTES, stored) ? stored : 'navy'
  })
  const exitDialog = useRef(null)
  const helpDialog = useRef(null)
  const showHelp = () => {
    helpDialog.current.showModal()
    helpDialog.current.querySelector('input').focus()
  }
  const [exitBusy, setExitBusy] = useState(false)
  const [exitError, setExitError] = useState(null)
  const [exited, setExited] = useState(false)

  const toggleTheme = useCallback(() => {
    setTheme(previous => previous === 'light' ? 'dark' : 'light')
  }, [])

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    document.documentElement.dataset.palette = palette
    localStorage.setItem('theme', theme)
    localStorage.setItem('palette', palette)
  }, [theme, palette])

  useEffect(() => {
    api.about().then(r => setVersion(r?.version ?? null)).catch(() => setVersion(null))
  }, [])

  const notify = useCallback((message, error = false) => setToast({ message, error, at: Date.now() }), [])

  const refreshServers = useCallback(() => {
    if (serversRequest.current) return serversRequest.current
    serversRequest.current = (async () => {
      try {
        const r = await api.servers()
        setServers(r?.servers ?? [])
        setServerStatus('ready')
        return true
      } catch {
        setServerStatus('error')
        return false
      } finally {
        serversRequest.current = null
      }
    })()
    return serversRequest.current
  }, [])

  const refreshHardware = useCallback(() => {
    if (hardwareRequest.current) return hardwareRequest.current
    hardwareRequest.current = (async () => {
      try {
        setHardware(await api.hardware())
        return true
      } catch {
        return false
      } finally {
        hardwareRequest.current = null
      }
    })()
    return hardwareRequest.current
  }, [])

  const refreshTiming = useCallback(() => {
    if (timingRequest.current) return timingRequest.current
    timingRequest.current = api.lastTiming()
      .then(sample => { setTiming({ status: 'ready', sample }); return true })
      .catch(() => { setTiming({ status: 'error' }); return false })
      .finally(() => { timingRequest.current = null })
    return timingRequest.current
  }, [])

  const refreshSystem = useCallback(() =>
    Promise.all([refreshHardware(), refreshServers()]), [refreshHardware, refreshServers])

  const refresh = async () => {
    setRefreshing(true)
    try {
      const results = await Promise.all([refreshSystem(), tab === 'dashboard' ? refreshTiming() : true])
      const ok = results.flat().every(Boolean)
      notify(ok ? 'Status refreshed.' : 'Refresh incomplete. Check the launcher connection.', !ok)
    } finally {
      setRefreshing(false)
    }
  }

  useEffect(() => {
    if (exited) return
    refreshSystem()
    if (tab === 'dashboard') {
      refreshTiming()
      const returnToDashboard = () => {
        if (document.visibilityState === 'visible') {
          refreshTiming()
          refreshSystem()
        }
      }
      document.addEventListener('visibilitychange', returnToDashboard)
      return () => document.removeEventListener('visibilitychange', returnToDashboard)
    }
    const t = setInterval(refreshServers, 3000)
    const hw = setInterval(refreshHardware, 6000)
    return () => { clearInterval(t); clearInterval(hw) }
  }, [refreshServers, refreshHardware, refreshTiming, refreshSystem, exited, tab])

  const goLaunch = useCallback((model) => {
    setLaunchModel(model)
    setLaunchKey(value => value + 1)
    setTab('launch')
  }, [])

  const running = servers.filter((s) => s.running).length
  const favoriteLaunched = async (server) => {
    await refreshServers()
    setSelectedServer(server.id)
    setTab(current => current === 'favorites' ? 'servers' : current)
  }
  const exit = async () => {
    setExitBusy(true)
    setExitError(null)
    try {
      await api.exit()
      exitDialog.current.close()
      setExited(true)
    } catch (error) {
      setExitError(error.message)
    } finally {
      setExitBusy(false)
    }
  }

  if (exited) {
    return <main className="exit-screen">
      <div className="section exit-message">
        <div className="brand-mark" aria-hidden="true" />
        <h1>Launcher closed</h1>
        <p className="muted">You can close this tab. Reopen Local LLM Launcher to return.</p>
      </div>
    </main>
  }

  return (
    <div className="frame">
      <header className="masthead">
        <button className="brand" onClick={() => setTab('dashboard')} aria-label="Local LLM Launcher dashboard">
          <span className="brand-mark" aria-hidden="true" />
          <span><strong>Local LLM</strong><small>Launcher{version && ` v${version}`}</small></span>
        </button>
        <nav className="primary-nav" aria-label="Main">
          {TABS.map(t => (
            <button key={t.id} onClick={() => setTab(t.id)}
              aria-current={tab === t.id ? 'page' : undefined}>
              {t.label}
              {t.id === 'servers' && running > 0 && <span className="nav-count">{running}</span>}
            </button>
          ))}
          <button aria-haspopup="dialog" onClick={showHelp}>Help</button>
        </nav>
        <div className="masthead-tools">
          <ThemeToggle theme={theme} onToggle={toggleTheme} />
          {['127.0.0.1', 'localhost'].includes(window.location.hostname) && (
            <button className="sb-exit" onClick={() => { setExitError(null); exitDialog.current.showModal() }}>
              Exit launcher
            </button>
          )}
        </div>
      </header>

      <main className="main">
        <TopBar title={TABS.find(t => t.id === tab)?.label} breadcrumb={BREADCRUMBS[tab]}>
          <button className="topbar-btn topbar-btn-ghost" onClick={refresh} disabled={refreshing}
            aria-busy={refreshing}>{refreshing ? 'Refreshing…' : 'Refresh'}</button>
          {tab !== 'launch' && <button className="topbar-btn topbar-btn-primary" onClick={() => goLaunch(null)}>Launch a model</button>}
        </TopBar>

        <div className="content">
          {tab === 'dashboard' && (
            <Dashboard hardware={hardware} servers={servers} serverStatus={serverStatus}
              setTab={setTab} notify={notify} timing={timing} refreshSystem={refreshSystem} />
          )}
          {tab === 'models' && <Models goLaunch={goLaunch} notify={notify} openSettings={() => setTab('settings')} />}
          {tab === 'launch' && (
            <Launch key={launchKey} hardware={hardware} initialModel={launchModel} notify={notify}
              onModels={() => setTab('models')} onHelp={showHelp}
              onLaunched={() => { refreshServers(); setTab('servers') }} />
          )}
          {tab === 'favorites' && <Favorites onLaunched={favoriteLaunched} onEdit={goLaunch} notify={notify} />}
          {tab === 'servers' && <Servers servers={servers} serverStatus={serverStatus} refresh={refreshServers}
            goLaunch={goLaunch} notify={notify} selectedServer={selectedServer} />}
          {tab === 'benchmarks' && <Benchmarks servers={servers} />}
          {tab === 'settings' && <Settings hardware={hardware} notify={notify} palette={palette} onPalette={setPalette}
            theme={theme} onTheme={setTheme} />}
        </div>
      </main>

      <Help dialog={helpDialog} />
      <dialog className="exit-dialog" ref={exitDialog} aria-labelledby="exit-title"
        onCancel={event => { if (exitBusy) event.preventDefault() }}>
        <h2 id="exit-title">Exit launcher?</h2>
        <p className="muted">Servers started outside the launcher will keep running.</p>
        {exitError && <p role="alert" className="inline-error">{exitError}</p>}
        <div className="row exit-actions">
          <button className="btn btn-ghost" type="button" autoFocus disabled={exitBusy}
            onClick={() => exitDialog.current.close()}>Cancel</button>
          <button className="btn btn-danger" type="button" disabled={exitBusy}
            onClick={exit}>{exitBusy ? 'Exiting…' : 'Exit launcher'}</button>
        </div>
      </dialog>
      <Toast toast={toast} onDone={() => setToast(null)} />
    </div>
  )
}
