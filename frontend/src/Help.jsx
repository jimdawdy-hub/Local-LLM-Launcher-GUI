import { useState } from 'react'

const topics = [
  ['Start your first chat',
    'Open Settings and check that an engine is installed. For a first try, use llama.cpp and a small GGUF model.',
    'Open Models. Download a model or add its folder in Settings. Choose Configure launch next to the installed model.',
    'Keep the suggested preset. Check the memory estimate, then select Launch. If a setting needs attention, open the group with a warning.',
    'In Servers, wait for Ready. Open Model chat on Servers or Dashboard. When you finish, stop the server to free memory.'],
  ['Which engine matches my model?',
    'The engine is the program that runs the model. Use llama.cpp or ik_llama.cpp for GGUF files. On a computer without a graphics card, start with llama.cpp.',
    'For Hugging Face models in safetensors format, try vLLM or SGLang on a supported GPU. Use ExLlamaV3 through TabbyAPI for EXL3. TGI is archived and works best with older models.',
    'For a split GGUF, keep every numbered part together. A file named mmproj is an image reader. An mtp- file helps predict text. Neither is the main model.'],
  ['Set up Strata, NInfer or TensorFold',
    'Expand the section for these engines in Settings. Add the executable if it was not detected. Enter one model path per line and save, then open Launch.',
    'For Strata, use a trusted JSON run config. It can run a program. Use a local profile without startup scripts, tool servers or a required API key for built-in chat.',
    'NInfer needs the main .ninfer file and supported NVIDIA hardware. TensorFold needs a supported folder with config.json and safetensors weights. These three engines accept connections only on this computer.'],
  ['How much memory do I need?',
    'RAM is the computer’s working memory. VRAM is memory on a graphics card. A model needs room for its files, the conversation and calculations.',
    'Context is the text a model can use at once. A token is a piece of a word or punctuation. Your prompt, chat history and reply all need space.',
    'GO means there’s room to spare. CAUTION means check the notes. NO-GO can mean the model is too large or a setting prevents startup. The estimate can change as other apps use the GPU.'],
  ['The model won’t fit or runs out of memory',
    'Before you download, Models estimates memory for one chat with room for 8,192 tokens when enough information is available. Unknown means the launcher cannot predict the fit.',
    'If Launch offers a smaller setting, compare the estimated memory before and after. Apply changes one setting. Undo brings that setting back and keeps your other edits.',
    'Try a smaller context first, such as 4,096 tokens. Set simultaneous requests to 1 and stop unused servers. Check free memory on each GPU.',
    'With llama.cpp, lower Layers on GPU to move more work to the CPU. With a vision model in vLLM or recent SGLang, try Text-only mode if you don’t need images.',
    'If you still run out of memory, choose a smaller model or a more compressed file. Quantization means storing numbers with fewer bits. A Q4 file usually needs less space than Q8.'],
  ['What do the flags change?',
    'A flag is an instruction sent to an engine when it starts. Search Launch for an everyday word like “memory” or a flag like --ctx-size. Search also finds settings inside closed groups.',
    'The KV cache holds work the model has already done on the conversation. Compressing it can make room for longer chats. MTP (multi-token prediction) guesses several pieces of a reply at once. Only some models support it.',
    'Change one setting at a time and launch again. Extra raw flags go last and can override the form. Keep passwords and access tokens out of that field.'],
  ['Does my model need special settings?',
    'A parser separates thinking or tool instructions from the visible answer. Leave it on automatic or unset when replies look right.',
    'For Qwen4, try qwen4 if thinking text leaks into replies. For Inkling 2 on SGLang, use inkling for thinking and inkling2 for tools. SGLang handles Amazon Ergo automatically. Leave both formats and the compression override unset.',
    'With llama.cpp, turn reasoning off for LFM3 Omni. Keep a separate MTP file beside the matching main file. DeepSeek V4.1 uses a DSpark draft instead. Leave MTP off for that model.'],
  ['My model is missing or won’t start',
    'Check the model folder and engine path in Settings. For restricted downloads, accept the model’s terms on Hugging Face and save a read token in Settings.',
    'If startup fails, open Servers and select Show log. For an unknown option, clear the named flag or update the engine. Dashboard shows installed versions under Inference engines.',
    'If a reply includes thinking text, check the thinking format under Chat and model behavior. Use the format recommended for your model. Clear it if the server reports a parser error.'],
  ['Connect another app or keep a server private',
    'When the server is Ready, copy its address from Servers into the other app’s OpenAI-compatible server field. Use the port shown there. The launcher may have picked a different free port.',
    'Leave local network access off for personal use. The address 127.0.0.1 means only this computer. Use authentication before sharing a server. Only allow a model’s custom code if you trust its publisher.'],
  ['Remember a working setup',
    'After a successful load, open Servers, choose Save Launch Settings to Favorites and give the setup a name. Check Use these settings next time to make it the default for this model.',
    'Launch fills in the settings and checks memory again. You still choose when to start. In Favorites, use Stop using by default to keep the favorite for manual use.',
    'Launches with an API key cannot be saved. Setups with custom code or extra arguments can only be used as manual favorites.'],
  ['Run a benchmark',
    'Choose a GGUF in Benchmarks and click Run benchmark. This loads a separate copy of the model, so stop other servers first. Install llama-bench beside llama-server or use the llama.cpp source build in Settings.',
    'Prefill (pp512) times reading 512 tokens. Decode (tg128) times writing 128 tokens. The default averages five trials. Faster prefill can reduce the wait before an answer. The combined test (-pg) times reading and replying together.',
    'To test a running server, choose Running server in Benchmarks. This sends a fixed message. End to end includes the wait before the first token. Use Save log benchmark in Servers to keep a snapshot of earlier traffic.'],
  ['Compare models, context depths and settings',
    'Depth means how many tokens are already in memory before a test starts. Enter 0,4096 to compare a new chat with a longer one. The context size on a running server is its capacity.',
    'Under Workload and hardware settings, enter two thread counts such as 4,8. Each count is tested at each depth. Change one thing at a time to see what helped.',
    'Choose Compare with to run both models in turn. In Compare runs, select the same workload and depth. Each speed has its own scale. Longer bars mean more tokens per second. A dash means the engine did not report the measurement.'],
]

export default function Help({ dialog }) {
  const [search, setSearch] = useState('')
  const query = search.trim().toLowerCase()
  const matches = topics.filter(topic => topic.join(' ').toLowerCase().includes(query))
  return (
    <dialog ref={dialog} className="help-dialog" aria-labelledby="help-title" onClose={() => setSearch('')}>
      <header className="stack">
        <div className="row">
          <h2 id="help-title">Launcher help</h2>
          <button className="btn btn-ghost" onClick={() => dialog.current.close()}>Close</button>
        </div>
        <input type="search" aria-label="Search help" placeholder="Search help, e.g. memory"
          value={search} onChange={event => setSearch(event.target.value)} />
      </header>
      <div className="help-topics" key={query}>
        {matches.map(([title, ...steps]) => (
          <details key={title} open={!!query || title === topics[0][0]}>
            <summary>{title}</summary>
            {title === topics[0][0]
              ? <ol>{steps.map(line => <li key={line}>{line}</li>)}</ol>
              : steps.map(line => <p key={line}>{line}</p>)}
          </details>
        ))}
        {!matches.length && <p role="status">No topics found. Try a shorter phrase or <button className="text-link" onClick={() => setSearch('')}>show all topics</button>.</p>}
      </div>
    </dialog>
  )
}
