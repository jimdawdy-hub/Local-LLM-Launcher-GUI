import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'

const url = process.argv[2] || 'http://127.0.0.1:18765'
assert.equal(new URL(url).hostname, '127.0.0.1')
function browser(...args) {
  const result = JSON.parse(execFileSync('agent-browser', ['--session', 'bench-' + process.pid, '--json', ...args],
    { encoding: 'utf8', timeout: 30000 }))
  assert.equal(result.success, true, result.error)
  return result.data
}
const evaluate = code => browser('eval', code).result
const clickTab = name => evaluate(`[...document.querySelectorAll('nav button')].find(b => b.textContent.trim().endsWith('${name}')).click()`)
const wait = condition => browser('wait', '--fn', condition)

try {
  browser('open', url)
  evaluate(`(() => {
    const original = window.fetch.bind(window);
    const data = {repo_id: 'test/A', format:'gguf', gguf_files:[{filename:'a.gguf'}], size_gb:3,
      default_favorite: {engine_mode:'llamacpp', name:'My favorite', config:{ctx_size:4096}}};
    const rows = [0, 1, 2, 3].map(n => ({
      id: String(n), job_id:'paired', source:'llama-bench', engine_mode:'llamacpp',
      repo_id: n < 2 ? 'test/A' : 'test/B', created_at: '2026-12-21T00:00:00Z',
      config: {context_depth: n % 2 ? 4096 : 0, threads:4},
      workload: {prompt_tokens:512, generation_tokens:128, repetitions:5, combined:true},
      metrics: {prefill_tps: 105000.35 - n, generation_tps: 30 + n, combined_tps: 90 + n}
    }));
    window.fetch = async (path, options) => {
      if (path.startsWith('/api/models?')) return Response.json({models:[data, {
        repo_id:'test/B', format:'gguf', gguf_files:[{filename:'b.gguf'},{filename:'mmproj.gguf', companion:'Image projector'}]}]});
      if (path === '/api/hardware') return Response.json({engines:{llamacpp_path:'/bin/server'}, gpus:[], ram_gb:16});
      if (path === '/api/servers' && !options?.method) return Response.json({servers:[]});
      if (path.startsWith('/api/models/search')) return Response.json({results:[data]});
      if (path.startsWith('/api/models/repo/')) return Response.json({...data, is_gguf:true,
        memory_estimate:{context:8192,engine:'llamacpp',available_gb:10,basis:'RAM'},
        gguf_files:[{filename:'a.gguf', fit:{needed_gb:5,level:'green'}}, {filename:'b.gguf'}]});
      if (path.startsWith('/api/presets')) return Response.json({presets:[{name:'Test', config:{ctx_size:8192}}]});
      if (path === '/api/advise') {
        window.config = JSON.parse(options.body).config;
        return Response.json({overall:{level:'yellow',headline:'Tight',details:[]}, flags:{},
          budget:{needed_gb:9,available_gb:10,basis:'RAM'},
          memory_suggestion:{before:4096, value:2048,context:true,key:'ctx_size',needed_gb:7,level:'green'}});
      }
      if (path === '/api/benchmarks') return Response.json({benchmarks:window.job ? rows : []});
      if (path === '/api/benchmarks/job') return Response.json({binary:'/bin/llama-bench',
        state:window.job?'complete':'idle',completed:4,total:4});
      if (path === '/api/benchmarks/run') {
        window.job = JSON.parse(options.body);
        return Response.json({state:'running',completed:0,total:4});
      }
      if (options?.method === 'POST') throw Error('Unexpected action');
      return original(path, options);
    };
  })()`)
  clickTab('Benchmarks')
  browser('wait', '.bench-runner .btn-primary:enabled')
  assert.equal(evaluate('document.querySelector(".bench-runner .bench-choices select").length'), 2)
  browser('select', '.bench-choices label:nth-child(2) select', '1')
  browser('fill', '.bench-runner input[placeholder="0"]', '0,4096')
  browser('click', '.bench-runner summary')
  browser('check', '.bench-runner input[type=checkbox]')
  browser('click', '.bench-runner .btn-primary')
  browser('wait', '.compare-run')
  const job = evaluate('window.job')
  assert.deepEqual([job.prompt_tokens, job.generation_tokens, job.combined, job.repetitions], [512, 128, true, 5])
  assert.equal(job.settings.context_depth, '0,4096')
  assert.deepEqual(job.models.map(m => m.gguf_file), ['a.gguf', 'b.gguf'])
  assert.equal(evaluate('document.querySelectorAll(".compare-track").length'), 6)
  browser('select', '.compare-filters label:last-child select', '4096')
  assert.ok(evaluate('Array.from(document.querySelectorAll(".compare-run")).every(r=>r.innerText.includes("4096"))'))
  browser('click', '.compare-mode button:first-child')
  assert.equal(evaluate('document.querySelectorAll(".compare-run").length'), 1)
  for (const width of ['320', '390', '880', '1340']) {
    browser('set', 'viewport', width, '880')
    assert.ok(evaluate('document.documentElement.scrollWidth <= innerWidth + 1'), 'Overflow at ' + width)
  }
  clickTab('Models')
  browser('fill', '[aria-label="Search models"]', 'test')
  browser('click', 'form .btn-primary')
  browser('click', '.modelcard .btn-ghost')
  browser('wait', '.modal')
  const text = evaluate('document.querySelector(".modal").innerText')
  assert.match(text, /8,192/)
  assert.match(text, /Likely fits/)
  assert.match(text, /Memory fit unknown/)
  browser('press', 'Escape')
  clickTab('Launch')
  browser('wait', '.launch-review .btn-ghost')
  assert.equal(evaluate('window.config.ctx_size'), 4096)
  assert.match(evaluate('document.querySelector(".launch-config").innerText'), /My favorite/)
  browser('click', '.launch-review .btn-ghost')
  wait('window.config?.ctx_size === 2048')
  assert.equal(evaluate('document.querySelector(".launch-review .btn-ghost").innerText'), 'Undo')
  browser('click', '.launch-review .btn-ghost')
  wait('window.config?.ctx_size === 4096')
  console.log('Benchmark form, pair and single charts, layout, download fit, model default, apply and undo passed')
} finally {
  browser('close')
}
