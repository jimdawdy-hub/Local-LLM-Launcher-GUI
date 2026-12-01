import { useEffect, useId, useRef, useState, useSyncExternalStore } from 'react'
import { streamChat } from './api.js'
import './ModelChat.css'

// One conversation per engine instance for the lifetime of this browser tab.
const sessions = new Map()
const listeners = new Set()
const emptySession = { turns: [], request: null, error: '' }
const sessionFor = id => sessions.get(id) || emptySession

function subscribe(listener) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

function save(id, change) {
  sessions.set(id, { ...sessionFor(id), ...change })
  for (const listener of listeners) listener()
}

async function send(id, prompt) {
  const session = sessionFor(id)
  if (!prompt || session.request) return
  const messages = [...session.turns.filter(turn => turn.content)
    .map(({ role, content }) => ({ role, content })), { role: 'user', content: prompt }]
  const turns = [...session.turns, { role: 'user', content: prompt }]
  const reply = { role: 'assistant', content: '', reasoning: '' }
  const request = new AbortController()
  save(id, { turns: [...turns, reply], request, error: '' })
  try {
    await streamChat(id, messages, event => {
      reply.content += event.content || ''
      reply.reasoning += event.reasoning_content || event.reasoning || ''
      save(id, { turns: [...turns, { ...reply }] })
    }, request.signal)
  } catch (error) {
    save(id, { error: request.signal.aborted ? 'Generation stopped.' : error.message })
  } finally {
    if (!reply.content && !reply.reasoning) save(id, { turns })
    save(id, { request: null })
  }
}

export default function ModelChat({ servers }) {
  const available = servers.filter(s => s.running && s.endpoint)
  const [choice, setChoice] = useState('')
  const server = available.find(s => s.id === choice) || available[0]
  return <section className="tiny-chat section" aria-label="Model chat">
    <header className="tiny-head">
      <h2>Model chat</h2>
      {available.length > 1
        ? <select aria-label="Chat model" value={server.id} onChange={e => setChoice(e.target.value)}>
          {available.map(s => <option key={s.id} value={s.id}>{s.model}</option>)}</select>
        : server && <span className="tiny-model" title={server.model}>{server.model}</span>}
    </header>
    {server ? <Conversation key={server.id} id={server.id} />
      : <p className="view-message">Start a model to open a conversation.</p>}
  </section>
}

function Conversation({ id }) {
  const { turns, request, error } = useSyncExternalStore(subscribe, () => sessionFor(id))
  const [draft, setDraft] = useState('')
  const label = useId()
  const log = useRef(null)
  const follow = useRef(true)
  useEffect(() => {
    if (follow.current && log.current) log.current.scrollTop = log.current.scrollHeight
  }, [turns])
  const submit = event => {
    event.preventDefault()
    const prompt = draft.trim()
    if (!prompt || request) return
    setDraft('')
    follow.current = true
    void send(id, prompt)
  }
  return <>
    <div className="tiny-log" role="log" aria-label="Conversation" aria-live="off" ref={log}
      onScroll={() => { const el = log.current; follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48 }}>
      {turns.length === 0 && <p className="tiny-empty">Send the first message to this model.</p>}
      {turns.map((turn, index) => <div key={index} className={`tiny-turn ${turn.role}`}>
        <strong>{turn.role === 'user' ? 'You' : 'Model'}</strong>
        {turn.reasoning && <details><summary>Reasoning</summary><p>{turn.reasoning}</p></details>}
        <p>{turn.content || (!turn.reasoning && request ? 'Generating…' : '')}</p>
      </div>)}
    </div>
    {error && <p role="status" className="tiny-error">{error}</p>}
    <form className="tiny-form" onSubmit={submit}>
      <label className="sr-only" htmlFor={label}>Message the model</label>
      <textarea id={label} rows={2} value={draft} placeholder="Message the model…"
        onChange={e => setDraft(e.target.value)}
        onKeyDown={e => {
          if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault()
            e.currentTarget.form.requestSubmit()
          }
        }} />
      <div className="tiny-actions">
        <button type="button" className="btn btn-ghost sm" disabled={!!request || !turns.length}
          onClick={() => save(id, { turns: [], error: '' })}>New chat</button>
        {request ? <button type="button" className="btn btn-secondary" onClick={() => request.abort()}>Stop reply</button>
          : <button type="submit" disabled={!draft.trim()} className="btn btn-primary">Send</button>}
      </div>
    </form>
  </>
}
