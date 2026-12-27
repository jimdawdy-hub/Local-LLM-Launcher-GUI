import { useState } from 'react'

const columns = {
  favorites: ['name', 'repo_id', 'engine_mode', 'created_at', 'id'],
  benchmarks: ['repo_id', 'engine_mode', 'source', 'created_at', 'id', 'server_id', 'config_note'],
}

function cell(value) {
  if (value == null) return ''
  let text = typeof value === 'object' ? JSON.stringify(value) : String(value)
  // A quoted spreadsheet cell can still be interpreted as a formula.
  if (typeof value === 'string' && /^(?:\s*[=+@-]|[\t\r\n])/.test(text)) text = "'" + text
  return '"' + text.replaceAll('"', '""') + '"'
}

function csv(records, kind) {
  const fields = columns[kind].map(key => ({ key, title: key }))
  for (const group of ['workload', 'metrics', 'config']) {
    const keys = new Set(records.flatMap(record => Object.keys(record[group] ?? {})))
    for (const key of [...keys].sort()) fields.push({ key, group, title: `${group}.${key}` })
  }
  const lines = [fields.map(field => cell(field.title)).join(',')]
  for (const record of records) {
    lines.push(fields.map(({ key, group }) => cell(group ? record[group]?.[key] : record[key])).join(','))
  }
  return '\uFEFF' + lines.join('\r\n') + '\r\n'
}

function plainText(records, kind) {
  const title = kind === 'favorites' ? 'Favorite' : 'Benchmark'
  const labels = { name: 'Name', repo_id: 'Model', engine_mode: 'Engine', created_at: 'Saved',
    id: 'ID', server_id: 'Server ID', config_note: 'Settings note', source: 'Source' }
  function display(value) {
    if (value == null) return 'Unavailable'
    return typeof value === 'object' ? JSON.stringify(value) : String(value).replaceAll('\n', '\n    ')
  }
  return records.map((record, index) => {
    const lines = [`${title} ${index + 1}`]
    for (const key of columns[kind]) {
      if (record[key] != null) lines.push(`${labels[key]} = ${display(record[key])}`)
    }
    for (const [key, heading] of [['workload', 'Workload'], ['metrics', 'Measurements'], ['config', 'Launch settings']]) {
      if (key === 'workload' && !record.workload) continue
      if (key === 'metrics' && kind === 'favorites') continue
      lines.push(heading)
      const entries = Object.entries(record[key] ?? {})
      if (!entries.length) lines.push(record[key] == null ? '  Unavailable' : '  None')
      for (const [name, value] of entries) lines.push(`  ${name} = ${display(value)}`)
    }
    return lines.join('\n')
  }).join('\n\n') + '\n'
}

function download(records, kind, format) {
  const isCsv = format === 'csv'
  const contents = isCsv ? csv(records, kind) : plainText(records, kind)
  const blob = new Blob([contents], { type: isCsv ? 'text/csv;charset=utf-8' : 'text/plain;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `launcher-${kind}.${format}`
  document.body.append(link)
  link.click()
  link.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export default function RecordExport({ kind, records }) {
  const [format, setFormat] = useState('csv')
  const label = kind === 'favorites' ? 'favorite' : 'benchmark'
  return <div className="record-export">
    <span className="small muted">{records.length} saved {label}{records.length === 1 ? '' : 's'}</span>
    <select aria-label="Export format" value={format} onChange={event => setFormat(event.target.value)}>
      <option value="csv">CSV</option>
      <option value="txt">Plain text (.txt)</option>
    </select>
    <button type="button" className="btn btn-secondary" disabled={!records.length}
      onClick={() => download(records, kind, format)}>Export</button>
  </div>
}
