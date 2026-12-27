import { PALETTES } from '../palettes.js'
import { useEffect, useRef, useState } from 'react'
import { api, ENGINE_LABELS } from '../api.js'

const optionalEngines = [
  ['strata', 'strata', 'Niko1221/Strata'],
  ['ninfer', 'ninfer-serve', 'Neroued/ninfer'],
  ['tensorfold', 'tensorfold', 'ashhart/TensorFold'],
]

const LLAMA_INSTALL = {
  linux: `# Easiest: prebuilt binary via your package manager, or build with CUDA:
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j
# binary lands at llama.cpp/build/bin/llama-server`,
  mac: `# Homebrew (Apple Silicon — Metal acceleration included):
brew install llama.cpp`,
}

const SGLANG_INSTALL = `# Install SGLang (requires Python 3.11+ and an NVIDIA GPU):
pip install 'sglang==1.0.1'

# On Linux, SGLang's first GPU launch may also need a matching CUDA toolkit,
# a C++ compiler, and Ninja for JIT kernels.

# Or with uv (faster):
pip install uv
uv pip install 'sglang==1.0.1'`

const TGI_INSTALL = `docker pull ghcr.io/huggingface/text-generation-inference:3.3.7`

export default function Settings({ hardware, notify, palette, onPalette, theme, onTheme }) {
  const [settings, setSettings] = useState(null)
  const [token, setToken] = useState('')
  const [clearToken, setClearToken] = useState(false)
  const [folders, setFolders] = useState('')
  const [llamaPath, setLlamaPath] = useState('')
  const [ikPath, setIkPath] = useState('')
  const [tabbyPath, setTabbyPath] = useState('')
  const [localPaths, setLocalPaths] = useState({})
  const [localModels, setLocalModels] = useState(null)
  const [vllmPath, setVllmPath] = useState('')
  const [checks, setChecks] = useState({})
  const [checking, setChecking] = useState(null)
  const [job, setJob] = useState(null)
  const [updateError, setUpdateError] = useState('')
  const [lanAccess, setLanAccess] = useState(false)
  const [about, setAbout] = useState(null)
  const [saving, setSaving] = useState(false)
  const updateGeneration = useRef(0)
  const startingUpdate = useRef(false)
  const observedBuild = useRef(null)
  const pathEdits = useRef({ llamacpp: 0, vllm: 0, ikllama: 0, tabbyapi: 0 })

  useEffect(() => {
    api.settings().then((s) => {
      setSettings(s)
      setFolders((s.gguf_folders ?? []).join('\n'))
      if (!pathEdits.current.llamacpp) setLlamaPath(s.llamacpp_path ?? '')
      if (!pathEdits.current.ikllama) setIkPath(s.ikllama_path ?? '')
      if (!pathEdits.current.tabbyapi) setTabbyPath(s.tabbyapi_path ?? '')
      if (!pathEdits.current.vllm) setVllmPath(s.vllm_path ?? '')
      setLanAccess(!!s.lan_access)
    }).catch(() => setSettings({}))
    api.about().then(setAbout).catch(() => setAbout(null))
  }, [])

  const acceptStatus = (status, edits) => {
    if (status.state === 'running' && observedBuild.current?.path !== status.path) {
      observedBuild.current = { path: status.path, engine: status.engine, edits: edits[status.engine] }
    } else if (status.state === 'complete') {
      const observed = observedBuild.current
      // Historical completed jobs must not undo a saved rollback on remount.
      // An edit made while this build ran also takes precedence in the form.
      if (observed && observed.path === status.path && observed.engine === status.engine
        && observed.edits === pathEdits.current[status.engine]) {
        pathEdits.current[status.engine]++
        if (status.engine === 'llamacpp') setLlamaPath(status.executable)
        else setVllmPath(status.executable)
      }
      observedBuild.current = null
    } else if (status.state !== 'running') {
      observedBuild.current = null
    }
    setJob(status)
  }

  useEffect(() => {
    // Status is local only. Upstream checks and builds require a button click.
    let cancelled = false
    let timer
    const poll = async () => {
      const generation = updateGeneration.current
      const edits = { ...pathEdits.current }
      try {
        if (startingUpdate.current) return
        const status = await api.updateStatus()
        if (!cancelled && generation === updateGeneration.current) acceptStatus(status, edits)
      } catch { /* LAN viewers cannot use the local updater. Check explains why. */ }
      finally {
        // Schedule only after the previous request finishes, avoiding old replies
        // replacing newer status. A POST also invalidates pre-start requests.
        if (!cancelled) timer = setTimeout(poll, 2000)
      }
    }
    poll()
    return () => { cancelled = true; clearTimeout(timer) }
  }, [])

  const checkUpdate = async (engine) => {
    setChecking(engine)
    setUpdateError('')
    try {
      const result = await api.checkUpdate(engine)
      setChecks((previous) => ({ ...previous, [engine]: result }))
    } catch (err) { setUpdateError(err.message) }
    finally { setChecking(null) }
  }

  const startUpdate = async (check) => {
    updateGeneration.current++
    startingUpdate.current = true
    const edits = { ...pathEdits.current }
    setChecking(check.engine)
    setUpdateError('')
    try { acceptStatus(await api.startUpdate(check.check_id), edits) }
    catch (err) { setUpdateError(err.message) }
    finally { startingUpdate.current = false; setChecking(null) }
  }

  const save = async (e) => {
    e.preventDefault()
    setSaving(true)
    try {
      const updated = await api.saveSettings({
        ...(clearToken ? { hf_token: null } : token ? { hf_token: token } : {}),
        gguf_folders: folders.split('\n').map((f) => f.trim()).filter(Boolean),
        ...Object.fromEntries(Object.entries(localPaths).map(([k, v]) => [k, v.trim() || null])),
        ...(localModels === null ? {} : { local_model_paths: localModels.split('\n').map(s => s.trim()).filter(Boolean) }),
        llamacpp_path: llamaPath || null,
        ikllama_path: ikPath.trim() || null,
        tabbyapi_path: tabbyPath.trim() || null,
        vllm_path: vllmPath || null,
        lan_access: lanAccess,
      })
      setSettings(updated)
      setToken('')
      setClearToken(false)
      notify('Settings saved.')
    } catch (err) {
      notify(err.message, true)
    } finally {
      setSaving(false)
    }
  }

  const isMac = !!hardware?.apple_silicon
  const llamaFound = !!hardware?.engines?.llamacpp_path
  const sglangFound = !!hardware?.engines?.sglang
  const tgiFound = !!hardware?.engines?.tgi

  return (
    <>
      <section className="section" aria-labelledby="appearance-title">
        <div className="section-head"><h2 id="appearance-title" className="section-title">Appearance</h2></div>
        <div className="appearance-controls">
          <label>Color theme
            <select value={palette} onChange={event => onPalette(event.target.value)}>
              {Object.entries(PALETTES).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
            </select>
          </label>
          <label>Mode
            <select value={theme} onChange={event => onTheme(event.target.value)}>
              <option value="light">Day</option><option value="dark">Night</option>
            </select>
          </label>
        </div>
      </section>
      <form className="section" onSubmit={save}>
        <div className="section-head">
          <div>
            <div className="section-title">Settings</div>
            <div className="section-subtitle">Configure tokens, paths, and preferences</div>
          </div>
          <button className="btn btn-primary" disabled={saving || job?.state === 'running'}>{saving ? 'Saving…' : 'Save settings'}</button>
        </div>

        <div style={{ padding: '14px 20px' }} className="stack">
          <div>
            <h3>Hugging Face access token</h3>
            <p className="small muted" style={{ margin: '4px 0 8px' }}>
              Only needed for "gated" models (like Meta's Llama) where you must accept a license
              first. Create one at{' '}
              <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">
                huggingface.co/settings/tokens
              </a>{' '}
              — a "read" token is enough. It is stored only on this computer.
            </p>
            <input type="password" aria-label="Hugging Face access token" value={token}
              onChange={(e) => { setToken(e.target.value); setClearToken(false) }}
              placeholder={settings?.hf_token_set ? 'Saved (hidden)' : 'hf_…'}
              style={{ width: '100%', maxWidth: 420 }} />
            {settings?.hf_token_set && (
              <label className="row small" style={{ marginTop: 8 }}>
                <input type="checkbox" checked={clearToken}
                  onChange={(e) => { setClearToken(e.target.checked); setToken('') }} />
                Remove saved token when saving
              </label>
            )}
          </div>

          <div>
            <h3>Model folders</h3>
            <p className="small muted" style={{ margin: '4px 0 8px' }}>
              The library scans ~/models and the Hugging Face and llama.cpp caches. Add other
              GGUF folders here, one path per line. Subfolders are scanned too.
            </p>
            <textarea rows={3} value={folders} aria-label="Additional GGUF folders" onChange={(e) => setFolders(e.target.value)}
              placeholder={'/mnt/storage/gguf'}
              style={{ width: '100%', maxWidth: 560, fontFamily: 'var(--font-mono)', fontSize: 12.5 }} />
          </div>

          <div>
            <h3>llama.cpp location</h3>
            <p className="small muted" style={{ margin: '4px 0 8px' }}>
              {llamaFound
                ? <>Found at <code className="mono">{hardware.engines.llamacpp_path}</code>. Set a path here only to use a different copy.</>
                : 'llama-server was not found automatically. If you installed it somewhere unusual, give the full path here.'}
            </p>
            <input value={llamaPath} onChange={(e) => { pathEdits.current.llamacpp++; setLlamaPath(e.target.value) }}
              placeholder="/path/to/llama-server"
              style={{ width: '100%', maxWidth: 560, fontFamily: 'var(--font-mono)', fontSize: 12.5 }} />
          </div>

          <div>
            <h3>ik_llama.cpp location</h3>
            <p className="small muted">
              {hardware?.engines?.ikllama_path
                ? <>Found at <code className="mono">{hardware.engines.ikllama_path}</code>.</>
                : 'Enter the path to the llama-server executable from your ik_llama.cpp build.'}
            </p>
            <input aria-label="ik_llama.cpp location" value={ikPath}
              onChange={(e) => { pathEdits.current.ikllama++; setIkPath(e.target.value) }}
              placeholder="/path/to/ik_llama.cpp/build/bin/llama-server" style={{ width: '100%', maxWidth: 560 }} />
          </div>
          <div>
            <h3>ExLlamaV3 via TabbyAPI</h3>
            <p className="small muted">
              {hardware?.engines?.tabbyapi_path
                ? <>Found at <code className="mono">{hardware.engines.tabbyapi_path}</code>.</>
                : <>Enter the folder of an installed <a href="https://github.com/theroyallab/tabbyAPI" target="_blank" rel="noreferrer">TabbyAPI</a> checkout.</>}
            </p>
            <input aria-label="TabbyAPI location" value={tabbyPath}
              onChange={(e) => { pathEdits.current.tabbyapi++; setTabbyPath(e.target.value) }}
              placeholder="/path/to/tabbyAPI" style={{ width: '100%', maxWidth: 560 }} />
          </div>
          <div>
            <h3>Native vLLM location</h3>
            <p className="small muted">Optional path to the vllm executable. Managed source builds fill this in; Docker launches use their existing image.</p>
            <input aria-label="Native vLLM location" value={vllmPath} onChange={(e) => { pathEdits.current.vllm++; setVllmPath(e.target.value) }}
              placeholder="/path/to/venv/bin/vllm" style={{ width: '100%', maxWidth: 560 }} />
          </div>

          <details>
            <summary>Strata, NInfer and TensorFold</summary>
            <div className="stack" style={{ marginTop: 14 }}>
              <p>These servers accept connections on this computer only. Leave paths blank for automatic detection.</p>
              {optionalEngines.map(([engine, binary, repo]) => {
                const key = engine + '_path'
                return <div key={engine}>
                  <h3><a href={'https://github.com/' + repo} target="_blank" rel="noreferrer">{ENGINE_LABELS[engine]}</a></h3>
                  <p className="small muted">{hardware?.engines?.[key] || 'Executable not found'}</p>
                  <input aria-label={ENGINE_LABELS[engine] + ' location'} value={localPaths[key] ?? settings?.[key] ?? ''}
                    placeholder={'/path/to/' + binary} style={{ width: '100%', maxWidth: 560 }}
                    onChange={e => setLocalPaths({ ...localPaths, [key]: e.target.value })} />
                </div>
              })}
              <label>Local models and profiles · one full path per line
                <p className="small muted">Add a .ninfer file, a TensorFold folder containing config.json and safetensors, or a Strata JSON run config.
                  Only add Strata configs you trust. They can run programs on this computer.</p>
                <textarea rows={3} aria-label="Local models and profiles" style={{ width: '100%', maxWidth: 650 }}
                  value={localModels ?? (settings?.local_model_paths ?? []).join('\n')}
                  onChange={e => setLocalModels(e.target.value)} />
              </label>
            </div>
          </details>
          <div>
            <h3>Allow local network access</h3>
            <p className="small muted" style={{ margin: '4px 0 8px' }}>
              When off (default), model servers only listen on this computer (127.0.0.1) —
              the safe choice. Turn this on to let other devices on your local network reach
              the models, e.g. from your phone.
            </p>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <input type="checkbox" checked={lanAccess} onChange={(e) => setLanAccess(e.target.checked)} />
              Expose servers to my local network
            </label>
          </div>
        </div>
      </form>

      <div className="section">
        <div className="section-head"><div className="section-title">Build current engine source</div></div>
        <div className="stack" style={{ padding: '14px 20px' }}>
          <p className="small muted">Optional Linux source builds download official upstream code and dependencies, then compile a separate copy.
            The latest source may contain unreleased changes. Builds can take a long time and several gigabytes.
            Only a successful build changes future launches; running servers and older copies are retained.
            Use a browser on this computer to update.</p>
          {['llamacpp', 'vllm'].map((engine) => {
            const check = checks[engine]
            return <div key={engine}>
              <h3>{engine === 'llamacpp' ? 'llama.cpp' : 'vLLM (native NVIDIA CUDA)'}</h3>
              <button type="button" className="btn" disabled={!!checking || job?.state === 'running'}
                onClick={() => checkUpdate(engine)}>{checking === engine ? 'Working…' : 'Check requirements and source'}</button>
              {check && <div className="small" style={{ marginTop: 8 }}>
                <div>Current executable: <code>{check.current_path || 'Automatic discovery'}</code></div>
                {check.current_revision && <div>Current managed source revision: <code>{check.current_revision}</code></div>}
                {check.revision && <div>Target source revision (commit): <code>{check.revision}</code></div>}
                <div>{check.backend.toUpperCase()} build · Up to {check.jobs} compiler jobs</div>
                {check.reasons.map((reason) => <p key={reason}>{reason}</p>)}
                {check.supported && <button type="button" className="btn btn-primary" disabled={!!checking || job?.state === 'running'}
                  onClick={() => startUpdate(check)}>Build and use this revision</button>}
              </div>}
            </div>
          })}
          {updateError && <p role="alert">{updateError}</p>}
          {job && job.state !== 'idle' && <div aria-live="polite">
            <strong>{job.engine}: {job.state}</strong><p>{job.stage}</p>
            {job.error && <p role="alert">{job.error}</p>}
            {job.log && <pre className="logbox" style={{ maxHeight: 240, overflow: 'auto', whiteSpace: 'pre-wrap' }}>{job.log}</pre>}
          </div>}
        </div>
      </div>

      {!llamaFound && (
        <div className="section">
          <div className="section-head">
            <div className="section-title">Installing llama.cpp</div>
          </div>
          <div style={{ padding: '14px 20px' }}>
            <p className="small muted" style={{ marginBottom: 10 }}>
              llama.cpp is the engine for GGUF models — the most beginner-friendly format.
              Install it with the commands below, then come back here.
            </p>
            <div className="logbox" style={{ height: 'auto', maxHeight: 200 }}>
              {isMac ? LLAMA_INSTALL.mac : LLAMA_INSTALL.linux}
            </div>
          </div>
        </div>
      )}

      {!sglangFound && (
        <div className="section">
          <div className="section-head">
            <div className="section-title">Installing SGLang</div>
          </div>
          <div style={{ padding: '14px 20px' }}>
            <p className="small muted" style={{ marginBottom: 10 }}>
              SGLang is a high-performance serving framework with RadixAttention prefix caching
              and structured generation. Great for agents and repeated prompts.
            </p>
            <div className="logbox" style={{ height: 'auto', maxHeight: 200 }}>
              {SGLANG_INSTALL}
            </div>
          </div>
        </div>
      )}

      {!tgiFound && (
        <div className="section">
          <div className="section-head"><div className="section-title">Installing Hugging Face TGI</div></div>
          <div style={{ padding: '14px 20px' }}>
            <p className="small muted" style={{ marginBottom: 10 }}>
              TGI runs through Docker with an NVIDIA GPU. Hugging Face archived TGI in March 2026;
              version 3.3.7 is its final published release. Newer models may work better with vLLM or SGLang.
            </p>
            <div className="logbox" style={{ height: 'auto' }}>{TGI_INSTALL}</div>
          </div>
        </div>
      )}

      <div className="section">
        <div className="section-head">
          <div className="section-title">About</div>
        </div>
        <div style={{ padding: '14px 20px' }}>
          <p className="small muted">
            Local-LLM-Launcher-GUI {about?.version && `v${about.version}`} — a friendly way to run
            large language models on your own computer.
          </p>
          <p className="small">
            <a href="/assets/frontend-licenses.txt" target="_blank" rel="noreferrer">Frontend licenses</a>
            {' · '}
            <a href="/assets/font-licenses.txt" target="_blank" rel="noreferrer">Font licenses</a>
          </p>
          {about?.credits?.map((c) => (
            <p key={c.url} className="small" style={{ padding: '3px 0' }}>
              <a href={c.url} target="_blank" rel="noreferrer">{c.name}</a>
              {c.note && <span className="muted"> — {c.note}</span>}
            </p>
          ))}
        </div>
      </div>
    </>
  )
}
