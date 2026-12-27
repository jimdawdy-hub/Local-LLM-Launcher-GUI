// Built UI. Keep the real launcher catalog, supply a small library and a warning.
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'

const url = process.argv[2] || 'http://127.0.0.1:18765'
assert.equal(new URL(url).hostname, '127.0.0.1')
function browser(...args) {
  const result = JSON.parse(execFileSync('agent-browser', ['--session', 'help-' + process.pid, '--json', ...args],
    { encoding: 'utf8', timeout: 30000 }))
  assert.equal(result.success, true, result.error)
  return result.data
}
const evaluate = code => browser('eval', code).result
const search = '[aria-label="Search launch settings"]'
const context = '[aria-label="Context window size"]'
const help = '[aria-label="Search help"]'

try {
  browser('open', url)
  evaluate(`(() => {
    const original = window.fetch.bind(window);
    window.fetch = async (path, options) => {
      if (path === '/api/models?include_fit=false') return Response.json({models:[
        {repo_id:'test/model', format:'gguf', size_gb:1}
      ]});
      if (path.startsWith('/api/presets')) return Response.json({presets:[{name:'Test', config:{ctx_size:8192}}]});
      if (path === '/api/advise') {
        window.checkedConfig = JSON.parse(options.body).config;
        return Response.json({overall:{level:'yellow', headline:'Check settings.', details:[]},
          flags:{threads:{level:'yellow', message:'Example CPU warning'}}});
      }
      if (path === '/api/servers' && options?.method === 'POST') throw new Error('Unexpected launch');
      return original(path, options);
    };
    [...document.querySelectorAll('nav button')].find(b => b.textContent.endsWith('Launch')).click();
  })()`)
  browser('wait', '.flag-group summary .badge')
  assert.deepEqual(evaluate(`[...document.querySelectorAll('.flagrow .name')].filter(n=>n.checkVisibility()).map(n=>n.innerText)`),
    ['Context window size', 'Layers on GPU', 'Sampling temperature', 'Port'])
  assert.ok(evaluate("parseFloat(getComputedStyle(document.querySelector('.flagrow .help')).fontSize)") >= 15)
  assert.equal(evaluate("document.querySelector('details.flag-group[open]')"), null)
  assert.match(evaluate("document.querySelector('.flag-group summary').innerText"), /1 warning/i)
  browser('fill', context, '4096')
  browser('fill', search, '--threads')
  browser('wait', '[aria-label="CPU threads"]')
  assert.match(evaluate("document.querySelector('.flag-panel').innerText"), /Example CPU warning/)
  browser('click', '.launch-review .text-link')
  assert.equal(evaluate('document.activeElement.getAttribute("aria-label")'), 'Search help')
  browser('fill', help, 'inkling')
  assert.equal(evaluate("document.querySelectorAll('.help-topics details[open]').length"), 1)
  browser('click', '.help-dialog button')
  assert.equal(browser('get', 'value', search).value, '--threads')
  browser('fill', search, 'no-such-setting')
  browser('wait', '.flag-panel [role=status]')
  browser('click', '.flag-search button')
  assert.equal(browser('get', 'value', context).value, '4096')
  browser('click', '[aria-label="Reset Context window size"]')
  assert.equal(browser('get', 'value', context).value, '8192')
  browser('fill', search, '--log-prefix')
  browser('select', '[aria-label="Upstream CLI option"]', '--log-prefix')
  browser('click', '.upstream-flags button')
  browser('wait', '--fn', 'window.checkedConfig?.extra_args?.trim() === "--log-prefix"')
  browser('click', '.flag-search button')
  evaluate("document.querySelectorAll('details.flag-group').forEach(d => d.open = true)")
  for (const width of ['320', '390', '660', '870', '1280']) {
    browser('set', 'viewport', width, '844')
    assert.ok(evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Overflow at width ' + width)
  }
  browser('click', 'nav button[aria-haspopup=dialog]')
  assert.equal(browser('get', 'value', help).value, '')
  browser('press', 'Escape')
  assert.equal(evaluate('document.activeElement.innerText'), 'Help')
  console.log('Launch order, warnings, text size, search, reset, raw options, help, focus and narrow layouts passed')
} finally {
  browser('close')
}
