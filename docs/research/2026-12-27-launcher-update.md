# Launcher review · December 27, 2026

[Launch](../images/launch.png) and [Help](../images/help.png) show the built app with an example model.

## What changed for users

The most common decision is whether a model will fit. Launch starts with a
preset, three or four everyday settings, and a memory check. On a desktop the
check stays beside the controls. Other groups show their warning counts even
when closed. Search looks inside those groups and the engine's extra options.
Reset restores one suggested setting. Help stays over the current page so
you can return to your edits.

## What similar launchers do well

| Reference | What it helps users do | How this launcher compares |
| --- | --- | --- |
| [LM Studio interface modes](https://lmstudio.ai/docs/app/user-interface/modes) | Choose how many technical controls appear. | One Launch view now keeps everyday settings visible and lets users expand only the groups they need. |
| [Jan model parameters](https://docs.jan.ai/desktop/model-parameters) | Understand how settings affect memory, speed and replies. | Larger explanations now give a starting value or a reason to leave a setting alone. Engine flag names remain searchable. |
| [Jan model downloads](https://docs.jan.ai/desktop/manage-models) | Check compatibility before downloading a large file. | Downloads show a first memory estimate, then Launch checks the settings against current hardware. |
| [LM Studio per-model defaults](https://lmstudio.ai/docs/app/advanced/per-model) | Reuse a working setup each time a model loads. | Users can mark a successful favorite as the model default and clear that choice later. |

### Three recommendations implemented

1. The download picker estimates memory for one chat at 8,192 tokens and counts all parts of a split model. Incomplete information gives an unknown result.
2. After a successful load, a favorite can fill in the model's engine and settings next time. Launch checks memory again and waits for the user to start the server.
3. For tight memory, Launch shows the estimated savings from one change. Apply and Undo leave unrelated settings intact.

## Engine checks

| Engine | Reference checked | Launcher change |
| --- | --- | --- |
| llama.cpp | [1.2.0, build 13368](https://github.com/ggml-org/llama.cpp/releases/tag/v1.2.0) | Updated server flags, excluded removed switches, and checked chat templates and draft support. |
| ik_llama.cpp | [fa3ca5b](https://github.com/ikawrakow/ik_llama.cpp/commit/fa3ca5b621458ef41a038d2454e2024a81cb89e4) | Checked the CPU build and GPU options in source. Added media attention and corrected console color handling. |
| vLLM, native and Docker | [0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) · [serve options](https://docs.vllm.ai/en/v0.36.0/cli/serve/) | Updated model formats and cache controls. The [build check](https://github.com/vllm-project/vllm/blob/v0.36.0/pyproject.toml) now accepts Python 3.11–3.14. Docker uses its own image information. |
| SGLang | [1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) · [argument definitions](https://github.com/sgl-project/sglang/tree/v1.0.1/python/sglang/srt/arg_groups/fields) | Added the option browser, text-only mode and file cache controls. Saved [tool formats](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/arg_groups/choices.py#L130-L144) translate from `qwen25` and `glm45` to `qwen` and `glm`. |
| ExLlamaV3 via TabbyAPI | [1.7.6](https://github.com/turboderp-org/exllamav3/releases/tag/v1.7.6) · [TabbyAPI 3c7c985](https://github.com/theroyallab/tabbyAPI/blob/3c7c985a571c5834054f08ebac95aff4eae78a92/config_sample.yml) | Shows engine version and server revision separately. Adds sparse chat memory in system RAM and the model name seen by clients. |
| Hugging Face TGI | [3.3.7](https://github.com/huggingface/text-generation-inference/releases/tag/v3.3.7) | Retains the archived project's final image and exposes the prompt token limit per batch. |
| Strata | [0.2.44](https://github.com/Niko1221/Strata/blob/v0.2.44/terminal/strata_cli/cli.py) | Uses explicitly selected JSON run configs, offline mode and local connections. |
| NInfer | [06013e6](https://github.com/Neroued/ninfer/blob/06013e643f84b02ed73b3b01a21ff26dfb3aa224/docs/serving.md) | Uses the main .ninfer file and offers a switch for testing repeated prompts without prefix reuse. |
| TensorFold | [1.4.10](https://github.com/ashhart/TensorFold/blob/v1.4.10/zig/src/server/cli.zig) | Starts a local checkpoint with automatic downloads disabled. |

Use the engine version shown on Dashboard when choosing extra flags. A
reference shows what a particular release accepts. Local builds and older
Docker images can differ. The check does not install or upgrade engines.

## Models that need extra care

- For [Qwen4](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B), use the matching thinking format if needed. The launcher leaves custom code off by default.
- For [automatic tool choice in vLLM](https://docs.vllm.ai/en/v0.36.0/cli/serve/#-tool-call-parser), select a matching tool-calling format first. The launcher checks this for native and Docker launches.
- On SGLang, [Amazon Ergo](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo) handles formatting automatically. [Inkling 2](https://docs.sglang.io/cookbook/autoregressive/ThinkingMachines/Inkling-2-Small) uses `inkling` for thinking and `inkling2` for tools.
- In llama.cpp 1.2, [DeepSeek V4.1](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/src/models/deepseek41.cpp#L223-L226) uses a separate DSpark draft. Leave MTP (multi-token prediction) off. [HY V4 Flash](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/src/models/hy-v4-flash.cpp#L451-L453) also needs MTP off.
- For [LFM3 Omni](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/tools/server/README.md#L1660), turn reasoning off. For a [separate draft or image file](https://github.com/ggml-org/llama.cpp/blob/v1.2.0/common/download.cpp#L700-L705), download the matching main model first.

Both CPU engines started a tiny synthetic GGUF, generated a token and stopped.
The GPU-dependent checks used release sources and simulated hardware. They
do not measure memory use or speed on a physical GPU.

[Benchmark comparison](../images/benchmarks.png) shows two synthetic GGUF
models at depth 1,024. CPU runs used llama-bench builds 10964 and 13368.
The [upstream tool](https://github.com/ggml-org/llama.cpp/tree/v1.2.0/tools/llama-bench)
reports a separate result for each workload. The chart keeps live chat and
server log results separate from these controlled tests. The three additional
engines were checked against upstream parsers and simulated responses only.
