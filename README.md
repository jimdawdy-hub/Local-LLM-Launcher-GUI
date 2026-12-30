# Local-LLM-Launcher-GUI

> This app was developed off excellent work by Chen-zexi on
> [vllm-cli](https://github.com/Chen-zexi/vllm-cli): many thanks for the CLI
> version, which the author recommends for use when VRAM is tight (booting
> into a TTY without a display server can free over 1 GB of GPU memory). The
> idea behind this project was the frustration that comes with attempting to
> squeeze LLMs of various types onto individual hardware. The flags are
> cryptic, loading fails frequently, and documentation is not always helpful.
> This is an effort to help the local LLM community more easily run models —
> measuring available memory, making suggestions, and adjusting settings so a
> model can run without hours of trial and error. Or at least, fewer hours of
> trial and error.
>
> *Read the full story (and a shoutout to the AI that built this) in
> [docs/ABOUT.md](docs/ABOUT.md).*

---

A friendly, browser-based control panel for downloading and running large
language models ("LLMs" — the AI models behind chatbots like ChatGPT, except
running on **your own computer**) using **llama.cpp**, **ik_llama.cpp**, **vLLM**,
**ExLlamaV3 via TabbyAPI**, **SGLang**, **Hugging Face TGI**, **Strata**,
**NInfer** or **TensorFold**.
Built for people who don't want to memorize cryptic command-line flags or spend
an afternoon guessing why a model won't load.

**Launch** checks the model against your computer's memory before you start it.
Begin with the suggested preset and the three or four everyday settings.
Search by task (`memory`), model (`qwen4`) or flag (`--ctx-size`) to find more.
Open **Help** from any page for a walkthrough or to troubleshoot a failed launch.
Closing Help returns you to your edits.

[Launch preview](docs/images/launch.png) · [Help preview](docs/images/help.png) ·
[Benchmark preview](docs/images/benchmarks.png) ·
[Engine versions and model notes](docs/research/2026-12-27-launcher-update.md)

## What's new in 0.7.0

Choose a GGUF file in **Benchmarks** and select **Run benchmark**. Compare
the speed of reading a prompt and writing a reply across settings or models.
See [how to run a comparison](#benchmark-a-model).

The download picker estimates memory before you commit to a large file.
Launch lets you preview and undo a change to save memory. You can also
remember a successful setup for each model. This release adds support
for local Strata, NInfer and TensorFold installations.

### Dashboard

The dashboard finds model servers you started in a terminal, shows how much
memory each GPU uses, and reports prompt and generation speeds for the last
measured call. You can chat with a running model directly in the launcher.

![Dashboard showing a running llama.cpp server, two GPU memory bars, and separate decode and prefill gauges](docs/images/dashboard.png)

*The screenshot uses example hardware and timing data.*

---

## What you need before you start

1. **A computer that can run local AI models.** In practice this means:
   - A reasonably modern NVIDIA graphics card (8 GB+ of VRAM is a comfortable
     starting point), **or**
   - An Apple Silicon Mac (M1/M2/M3/M4), **or**
   - Just a CPU and enough RAM — works, but slower, for smaller models.
2. **Python 3.10 or newer.** Most Macs and Linux systems already have this.
   On Windows, install it from [python.org](https://www.python.org/downloads/)
   (tick "Add Python to PATH" during install).
3. **At least one "engine"** — the program that actually runs the model:
   - **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — easiest to set
     up, works almost everywhere, uses `.gguf` model files. Recommended for
     most people starting out.
   - **[vLLM](https://docs.vllm.ai)** — faster for NVIDIA GPUs, uses
     Hugging Face models. Install via `pip install vllm` or use the Docker
     image. Building current vLLM from source requires Python 3.11–3.14.
   - **[ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp)** — a GGUF engine
     with its own split and speculative-decoding options. If it isn't found
     automatically, set its `llama-server` path in **Settings → ik_llama.cpp location**.
   - **[ExLlamaV3 via TabbyAPI](https://github.com/theroyallab/tabbyAPI)** — serves
     safetensors models such as EXL3 checkpoints. Point **Settings → ExLlamaV3 via
     TabbyAPI** at a checkout with its Python environment set up. The launcher
     finds models in the checkout's `models` directory and the Hugging Face cache.
     Launcher-managed TabbyAPI listens on loopback and supports the launcher chat.
   - **[SGLang](https://github.com/sgl-project/sglang)** — high-performance
     serving with RadixAttention prefix caching and structured generation.
     Version 1.0.1 requires Python 3.11 or newer. Install it in the same
     Python environment as the launcher. On
     Linux, first GPU launch may also need a matching CUDA toolkit, a C++
     compiler, and Ninja for JIT kernels.
   - **[Hugging Face TGI](https://github.com/huggingface/text-generation-inference)** —
     an archived inference server for Hugging Face models. Requires Docker and
     an NVIDIA GPU (Podman's Docker command wrapper also works). Pull its final image with
     `docker pull ghcr.io/huggingface/text-generation-inference:3.3.7`.
   - **[Strata](https://github.com/Niko1221/Strata)** uses an existing local
     JSON run config. Add only profiles you trust. They can name a program
     to run. Use an offline profile without startup scripts or tool servers.
   - **[NInfer](https://github.com/Neroued/ninfer)** uses `ninfer-serve` and
     a converted `.ninfer` model. Check NInfer's hardware requirements first.
   - **[TensorFold](https://github.com/ashhart/TensorFold)** uses a supported
     local directory containing `config.json` and safetensors weights.

   For the last three, expand **Settings → Strata, NInfer and TensorFold**.
   Add one model or profile path per line. Enter the program path if automatic
   detection misses it. These servers listen only on this computer. Use a
   profile without a required API key for built-in chat and live benchmarks.

   Don't worry too much about choosing — the app detects what you have
   installed and tells you what's missing, with instructions, on the
  **Settings** page.

Expand **Dashboard → Inference engines** to compare installed versions with
stable releases. For ik_llama.cpp, NInfer and TabbyAPI the launcher shows the latest
source revision (a short identifier for a particular code change). ExLlamaV3
has its own version. The check leaves your installations alone.

**Launch → Advanced settings → Extra raw flags** lists additional command-line
options. Select a flag, add it and supply any value the engine requires.
The launcher checks the selected llama.cpp, ik_llama.cpp or native vLLM
executable when it can read its help. For SGLang, Docker vLLM and builds
without readable help, compare the reference with your installed version.

## Getting it running

### Optional vLLM backend tuning

Launch → Advanced settings includes **linear**, **MoE** (mixture-of-experts),
and **attention** backends (alternative implementations of the model's calculations).
Leave them **automatic** unless comparing a particular implementation. vLLM
0.30 already improves automatic NVFP4 selection (4-bit model computation) on
compatible RTX 50-series models; selecting a backend does not convert a model
to that format.

The optional `b12x` implementations target SM120/121 (GPU capability versions). Install the `vllm[b12x]` extra in **the same Python
environment as the configured vLLM executable**, preserving your chosen vLLM
version. Docker users need the dependency inside their image. The launcher
does not install it automatically.

For vLLM 0.30 the attention selector is **`B12X`**, despite earlier release
discussion using `B12X_ATTN`. It requires BF16 (16-bit brain floating point)
model computation and compatible conversation memory, and cannot split context
processing across GPUs. A model stored in float32 qualifies when precision is
left on automatic, because vLLM runs it as BF16 on these GPUs. B12X MoE also
has model-format restrictions and cannot use expert parallelism (splitting
experts among separate workers).

Native checks inspect the selected executable, not the launcher's Python.
Unavailable checks are shown as unverified; Docker runtime/package support is
always unverified here. The first check of a vLLM installation can take up to
a minute while vLLM loads its libraries: the Launch page shows "still being
checked" in the meantime, and **Launch** waits for the answer. Results are
reused for 10 minutes and rechecked as soon as you install or upgrade packages
in that environment. Options typed in **Extra arguments** are checked the way
vLLM reads them, including underscore spellings such as `--linear_backend`.
Package presence and recognized flags do not guarantee
a model will run or be faster. Compare performance on your own GPU before
keeping an override. See the [versioned B12X documentation](https://github.com/vllm-project/vllm/blob/v0.30.0/docs/features/quantization/b12x.md).

### Install the launcher

Open a terminal (on Windows: search for "Command Prompt" or "PowerShell"; on
Mac: search for "Terminal"; on Linux: you know where it is) and run:

```bash
# 1. Get release 0.7.0
git clone --branch v0.7.0 https://github.com/jimdawdy-hub/Local-LLM-Launcher-GUI
cd Local-LLM-Launcher-GUI

# 2. (Recommended) create an isolated Python environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the app
pip install .

# 4. Run it
local-llm-launcher
```

You can also install the wheel in a Python environment with
`python -m pip install local_llm_launcher_gui-0.7.0-py3-none-any.whl`.
Download the wheel from the [0.7.0 release](https://github.com/jimdawdy-hub/Local-LLM-Launcher-GUI/releases/tag/v0.7.0).

Your browser opens at `http://127.0.0.1:8765`. If that port is busy, the
launcher prints the address it chose. The launcher listens on loopback.
Model servers and Open WebUI also default to loopback. To share them with
other devices on your network, enable **LAN access** in Settings.

To close the launcher, choose **Exit launcher** on the launcher
computer. First stop launcher-managed model servers and Open WebUI, and let
any downloads or builds finish. Servers you started separately keep running.

**Reaching it from your other devices through Tailscale (optional).** The app
still listens only on this computer; Tailscale's `serve` feature forwards your
private tailnet to it. Start the app with the address Tailscale gives you:

```bash
local-llm-launcher --no-browser --allow-host mybox.tailnet-name.ts.net
tailscale serve --bg --https=8765 http://127.0.0.1:8765
```

Then open `https://mybox.tailnet-name.ts.net:8765` on any device in your
tailnet. `--allow-host` accepts exact names only (no wildcards) and can be
repeated. Engine source updates stay available only from the computer itself.

## Using it — the short version

1. **Models** lists installed models from the Hugging Face cache, `~/models`,
   the llama.cpp cache, and folders you add in **Model folders**. Choose
   **Rescan** after copying weights. You can filter the list by name or search
   Hugging Face for a download. Keep all parts of a split GGUF together.
   Where enough information is available, the download choices estimate
   memory for one chat with an 8,192-token window. Check again after download.
2. **Launch** lets you pick a model and a preset. Check the memory estimate
   and the advice for your hardware before you choose **Launch**. For a
   model that accepts images, try **Chat and model behavior → Text-only mode**
   in vLLM or recent SGLang if you only need text. Open **Memory and speed**
   to adjust how much memory the chat history uses. A warning count beside
   a closed group tells you which settings need a look.
   If memory is tight, preview a shorter conversation or fewer simultaneous
   chats. You can apply one change and undo it without losing other edits.
3. **Servers** shows launcher-managed servers and recognized external
   processes. Open the running server's **Model chat** to send a message, or
   copy its endpoint for another client. Use **Stop Model** to stop a
   detected server owned by your account. Failed launches retain their logs.
   After a successful load, choose **Save Launch Settings to Favorites** and
   check **Use these settings next time for this model**. Launch will prefill
   the form and recheck memory. To keep a manual copy, choose **Stop using
   by default** in Favorites. API keys, network access and raw arguments
   stay out of automatic defaults.
4. **Dashboard** shows active inference engines. Expand **Inference engines**
   to see the other installed engines. Each GPU bar shows used and total
   memory in GiB. **Clear GPU** lists the model servers it can stop and asks
   for confirmation. Stopping them releases their GPU allocations. Other
   programs keep their allocations.
5. **Inference speed** shows how fast the last measured call processed the
   prompt (**Prefill**) and generated the answer (**Decode**). Each gauge
   uses up to the last 10 seconds of its phase when the engine provides
   samples. Longer phases with only totals show **Full-phase average**.
   Missing measurements show **Timing unavailable**. The dashboard reads
   these values when you open it, return to it, or click **Refresh**.
6. **Model chat** on the dashboard shares the running server's conversation
   with **Servers** in the same browser tab. You can also start a separately
   installed Open WebUI from the dashboard.
7. **Benchmarks** runs a speed test, charts repeated runs and compares
   two models at the same depth. **Benchmarks** and **Favorites** export
   saved records to CSV or plain text.
8. **Settings → Appearance** offers six palettes in Day and Night modes.
   Choose Midnight navy, Paper, Matrix phosphor, Pastel lavender, Pastel
   apricot, or Plain blue. Your browser remembers both choices.
9. **Help** explains model types, memory, flags, connecting another app and
   common errors. Search for a topic, then press Escape or choose Close.

## Benchmark a model

Choose an installed GGUF in **Benchmarks** and click **Run benchmark**.
The launcher looks for [llama-bench](https://github.com/ggml-org/llama.cpp/tree/v1.2.0/tools/llama-bench)
beside the selected `llama-server`, then on your executable search path.
The llama.cpp source build in Settings includes both programs. Stop other
servers first to free up memory and avoid distorting the measurements.

| Test | What the bar measures in tokens per second |
| --- | --- |
| Prefill, pp512 | Reading 512 input tokens. This affects the wait for the first word of a reply. |
| Decode, tg128 | Writing 128 output tokens one at a time. |
| Combined, optional `-pg 512,128` | Reading and immediately replying, timed together by the engine. |

Each bar shows the mean of five trials by default. Read each column against
its own scale. Use **Compare with** to run two model files in sequence.
Choose **Model vs model** to revisit saved runs at a shared depth.

In **Workload and hardware settings**, separate values with commas.
For example, depth `0,4096` and CPU threads `4,8` test four combinations
per model. Depth (`-d`) counts tokens already in the conversation before
the timed step. Leave a field blank for the engine default.

| To compare | Controls |
| --- | --- |
| How much text is read at once | Batch `-b`, micro-batch `-ub` |
| Which processor does the work | GPU layers `-ngl`, split mode `-sm`, expert layers on CPU `-ncmoe` |
| Conversation memory | Flash Attention `-fa`, key and value cache types `-ctk`, `-ctv` |
| CPU work and memory placement | Threads `-t`, NUMA `--numa` (how CPU sockets share memory) |

The launcher runs one job at a time with up to 64 combinations. It starts a
separate process for each model and NUMA mode. Cancellation or an unsupported
setting ends the job and keeps completed results.

**Running server → Chat** sends one fixed message to a launcher-managed
server, with up to 128 output tokens. End-to-end speed includes the time
spent reading the prompt. Separate reading and writing speeds appear when
the server reports them. The server's context size is its capacity. Repeated
requests may use cached work. In **Servers**, **Save log benchmark** captures
the whole log for llama.cpp and ik_llama.cpp (tokens divided by time) or
vLLM (average throughput intervals). Each method has its own chart filter.

The [example chart](docs/images/benchmarks.png) uses tiny synthetic models
to exercise the UI. Their speeds do not predict performance on a chat model.

## Advanced hardware controls

### Choosing GPUs for vLLM

**Which GPUs to use** takes the GPU numbers shown by `nvidia-smi`, separated by
commas: `0,1` for both of two cards, `1` for just the second. Entries such as
`0 1` (a space instead of a comma) are refused with an explanation rather than
silently misread. For native vLLM the launcher sets
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, so the numbers always match `nvidia-smi`. That
includes a `CUDA_VISIBLE_DEVICES` you set before starting the launcher, which
CUDA would otherwise number fastest card first. The memory advice budgets the
GPUs selected here, or those in `CUDA_VISIBLE_DEVICES` when this is empty. If
you add vLLM's own `--device-ids` under **Extra arguments**, it picks positions
within the GPUs selected here.

### llama.cpp placement

For llama.cpp, open **Launch → GPU and CPU placement**.

- **GPU selection and proportions:** select the engine's device names and set
  `--tensor-split`, for example `3,1` for unequal cards or `40,40,40` for equal
  shares on three cards. These are proportions, not exact layer counts.
  `--split-mode layer` distributes layers and their conversation memory (KV
  cache) across the cards. The older `row` mode keeps KV on the main GPU;
  experimental `tensor` mode needs Flash Attention and remains model/backend
  dependent. Recent llama.cpp builds support `tensor` with compressed `q8_0`
  or `q4_0` K/V cache. Older builds may need updating; switching to `layer` or
  `f16` cache is another option. NVFP4 describes model weights, not the K/V
  cache: an NVFP4 GGUF can request Q8 conversation memory independently.
  Safetensors-format NVFP4 models still require an engine that loads that
  format, such as vLLM. See [upstream tensor/quantized-KV support](https://github.com/ggml-org/llama.cpp/pull/23792).
- **Multi-GPU communication (NCCL):** **NCCL multi-GPU
  communication** selects `nccl` (on), `internal` (off), or automatic (engine
  default). The selection sets `GGML_CUDA_ALLREDUCE` for that model process only,
  without changing the engine binary or other servers. Restart the model for
  changes to take effect. NCCL must already be compiled into the engine; turning
  it off does not require rebuilding. This applies to CUDA tensor splitting on
  llama.cpp builds that read the variable; older builds may ignore it. Automatic
  leaves any inherited environment setting unchanged.
- **MoE expert placement:** `--cpu-moe` keeps all experts (the selectively used
  parts of a mixture-of-experts model) in RAM. `--n-cpu-moe N` keeps experts
  from the first N layers in RAM; reducing N lets more live on the GPU.
  Transfers between RAM and GPU can reduce speed. These controls cannot promise
  a precise memory fit without knowing the model's individual tensor sizes.
- **Microbatch size:** `--ubatch-size` limits how many tokens are processed
  together within a batch. Smaller values may reduce working memory at a speed
  cost.
- **NUMA:** on machines with multiple CPU/memory locality groups,
  `--numa distribute` spreads llama.cpp threads across nodes; `isolate` uses the
  startup node; `numactl` respects CPU placement arranged externally. The
  separate **Interleave memory** option wraps native llama.cpp or vLLM with
  `numactl --interleave=all`. It spreads memory allocations across allowed
  nodes and does not itself bind CPU threads. It requires Linux and `numactl`
  and does not apply to Docker launches.

NUMA options are off by default. They support ordinary multi-CPU computers as
well as VMs; recommendations use the nodes visible and allowed to the app.
A VM exposing one node cannot use these options to distribute work across
hidden host nodes. There is no automatic change to host configuration or system
page caches. Benchmark your workload before retaining a NUMA setting.

The existing memory-mapping and RAM-lock controls are translated to the newer
`--load-mode` syntax when the selected llama.cpp binary supports it. Older
binaries keep their legacy flags. Other advanced flags still depend on your
installed engine version; failed launches retain their logs for diagnosis.

The video linked in [issue #15](https://github.com/jimdawdy-hub/Local-LLM-Launcher-GUI/issues/15)
also uses a modified llama.cpp fork. Its expert prefetch/pinning optimizations
are not stock flags, and this launcher does not promise that video's speedup.

## Updating an engine from source

In **Settings → Build current engine source**, check requirements, inspect the
target commit (an exact source revision), then explicitly choose to build it.
Nothing is downloaded or upgraded automatically. Supported recipes are Linux
llama.cpp CPU/CUDA and Linux native vLLM with NVIDIA CUDA prerequisites.
Other platforms and Docker installations keep their manual installation path.

Builds download official upstream source and dependencies into separate folders
under the app data directory. Current source may contain unreleased changes.
Prerequisites and free disk space are checked before starting; compiler jobs
are limited to reduce CPU and memory pressure. Progress, recent output, and
failures appear in Settings. Only a validated executable is selected for future
launches. Running servers keep their existing executable, and older copies are
retained. You can restore an older executable path in Settings.

Use a browser directly on the launcher computer for these update controls.
A failed build keeps the previous engine selected, removes its downloaded
source and build environment to free disk space, and keeps its log. An
interrupted build (for example, if the launcher is closed) also leaves the
previous engine selected, but its partial files may remain in the app data
directory. The launcher must stay open to finish a
build and select its result.

## What "Fit / Tight / Won't fit" means

The app adds up how much memory (VRAM, on a GPU) a model needs — its weights,
plus a working memory area for the conversation — and compares it to how much
your hardware actually has free **right now**:

- 🟢 **Fits** — plenty of room, should start without issue.
- 🟡 **Tight** — it should work, but there's not much to spare. The app will
  point out what to watch for (e.g. "close your browser first").
- 🔴 **Won't fit** — launching would fail. The app explains why and what
  smaller/compressed alternative might work instead.

These numbers update live, because how much memory is "free" changes as you
open and close other programs.

Behind the scenes, vLLM checks memory in **two separate steps** when starting
up: first it loads the model's weights, then it reserves room for the
conversation (the "KV cache"). A model can pass the first check and still fail
the second — loading successfully and then refusing to start. The app checks
*both* steps before you launch, so a "should load but then fail at the last
second" scenario shows up as a yellow warning with a fix (shorter context,
more memory headroom, or compression) instead of a 10-15 minute wait followed
by a cryptic error.

## Troubleshooting

### llama.cpp reports "no kernel image is available for execution on the device"

The CUDA binary tried to run a kernel that it could not execute on the
selected GPU. On the launcher computer, open **Settings → Build current
engine source** and build llama.cpp with CUDA. The launcher asks
`nvidia-smi` for each installed GPU's compute capability and passes those
architectures to CMake. You can also select a compatible `llama-server` in
Settings. Launch the model again to use the new binary. An earlier failed
entry in **Servers** still shows the log from that attempt.

### SGLang crashes on startup with a TVM / ROCm error (NVIDIA Blackwell GPUs)

On older SGLang installations, an RTX 5060 Ti or another Blackwell-generation
GPU (SM120) could crash during startup with `_get_rocm_target`, `tvm_ffi`, or
"Could not detect ROCm GPU architecture". Check the installed version in
Dashboard and the [SGLang installation guide](https://docs.sglang.io/docs/get-started/install)
for a build that supports your hardware.

If the same error persists, try these options in **Launch → Advanced settings →
Extra raw flags**.

```
--attention-backend triton --sampling-backend pytorch
```

This selects Triton attention and PyTorch sampling. It may avoid a compilation
step that failed in older versions. Check the server log after launch.

SGLang can compile GPU code on first launch. If its log says
`Failed to find C compiler`, `No such file or directory: 'ninja'`, or
`cannot find -lcudart`, install matching CUDA development files and C++/Ninja
build tools, then set `CUDA_HOME` to the toolkit directory before starting the
launcher. CUDA runtime libraries alone are insufficient for this JIT step.

Some SGLang releases print server arguments to the log, including `--api-key`.
The launcher rejects SGLang API keys. Keep its endpoint on localhost
or protect LAN access with an external authenticated proxy.

### SGLang fails to install (dependency conflict)

Check `python --version` first. The optional SGLang 1.0.1 package requires
Python 3.11 or newer and pins specific versions of PyTorch and other GPU
libraries. In a fresh launcher environment, use `python -m pip install -e '.[sglang]'`
from the repository root to resolve the launcher and SGLang together.

### SGLang segfaults or gives dtype errors after an update

The `tvm-ffi` package occasionally changes its internal type codes between
versions. If you updated SGLang but not its sub-dependencies (like
`flashinfer-python` or `xgrammar`), the old compiled kernels won't match the
new FFI interface. Fix by reinstalling everything together:

```bash
python -m pip install --upgrade --force-reinstall 'sglang==1.0.1'
```

### Model loads but then refuses to start (KV cache error)

SGLang (like vLLM) checks memory in two steps: first it loads the model
weights, then it reserves conversation memory (the "KV cache"). A model can
pass the first check and fail the second. The app catches this before you
launch and shows a yellow warning with a fix — usually: shorten the context
window, lower the GPU memory usage limit, or enable KV cache compression
(`fp8_e4m3`). If you're launching outside the app, try adding:

```
--kv-cache-dtype fp8_e4m3 --chunked-prefill-size 2048
```

### The app says "SGLang is not installed" but you installed it

SGLang must be installed in the same Python environment the app is running
in. If you installed SGLang in one terminal but launched the app from a
different virtual environment, the app can't see it. Make sure both use the
same `.venv`:

```bash
source .venv/bin/activate
python -m pip install 'sglang==1.0.1'
```

### General: a launch fails and the error is cryptic

The **Servers** page translates common engine errors into plain language. If
the error isn't covered, check the raw log (click the log panel on the
Servers page) and search for the key phrase on the engine's GitHub issues:

- **SGLang:** https://github.com/sgl-project/sglang/issues
- **vLLM:** https://github.com/vllm-project/vllm/issues
- **llama.cpp:** https://github.com/ggml-org/llama.cpp/issues

## Learn more

- **[docs/ABOUT.md](docs/ABOUT.md)** — the full story behind this project,
  why both vLLM and llama.cpp are supported, and credit to Anthropic's
  Claude, which built it.
- **[docs/VLLM_CLI_BACKGROUND.md](docs/VLLM_CLI_BACKGROUND.md)** — how the
  original vllm-cli works and exactly what changed here.
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — technical deep dive:
  stack choices, module map, the advisor's memory math.
- **[CHANGELOG.md](CHANGELOG.md)** — granular history of what was
  built and fixed, including real failures encountered on real hardware.
- **[docs/CONTRIBUTING.md](docs/CONTRIBUTING.md)** — how to contribute,
  including a warm welcome to "vibe coders" (people contributing with the
  help of an AI assistant — that's how this whole project was made!).

## Credits

- **[vllm-cli](https://github.com/Chen-zexi/vllm-cli)** by **Chen-zexi** (MIT
  license) — the flag catalog concept, configuration profiles, server
  lifecycle management, and model discovery approach are adapted from this
  project. Thank you!
- **[vLLM](https://github.com/vllm-project/vllm)** and
  **[llama.cpp](https://github.com/ggml-org/llama.cpp)** — the engines that
  do the actual work.
- Built with **Claude Fable 5** (Anthropic). Thank you to **Anthropic** for
  an amazing product — see [docs/ABOUT.md](docs/ABOUT.md) for the full story.

## License

MIT — see [LICENSE](LICENSE). Portions adapted from
[vllm-cli](https://github.com/Chen-zexi/vllm-cli), © Chen-zexi, MIT license.
The bundled Model chat is part of this project. **Settings → About** links
to the frontend dependency and font license notices.

## Saved launch settings

- **Servers → Save Launch Settings to Favorites** saves a named configuration.
- **Favorites → Launch** starts it immediately; **Edit** opens the Launch page
  with those settings so you can review and change them first.
- **Archive** removes a favorite after confirmation and keeps a recovery copy
  in one private `favorites-archive.json` file in the launcher data directory
  (normally `~/.local-llm-launcher/`). The confirmation shows the exact path
  on the computer running the launcher.
- **Launch → Reload previous settings** restores the latest retained launch
  configuration for that model, even after its server entry is removed. The note below it reports the observed load
  outcome. Older records without an observed outcome are marked unavailable.
  Settings are restored only when requested, and the current hardware advice
  is recalculated before launch.

The launcher can retain an older downloaded model revision when an engine has
cached only the metadata for a newer revision. A model's repository name does
not determine its quantization format: leave **Quantization override** empty
unless its actual configuration requires an explicit override.

## Support

If this launcher saved you some time wrangling vLLM or `llama.cpp` flags, you can [buy me a coffee](https://buymeacoffee.com/jimdawdy).
