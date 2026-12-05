<div align="center">

<h1>Qwen3.8-27B on one Colab A100</h1>

<p><b>The uncensored 27B model as your own OpenAI-compatible endpoint.</b><br>
One command, one Google Colab A100, no server of your own.</p>

</div>

[简体中文](README.md) · English

## What this is

`llm.py` allocates a **Colab A100 (40GB)** and serves Hugging Face's
[`HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF`](https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF)
as an OpenAI-compatible endpoint on `http://127.0.0.1:18080/v1`. The model, the downloads and the build all happen on the Colab VM; only a small stdlib proxy runs on your machine.

```text
app --HTTP--> llm.py on 127.0.0.1:18080 --SSH tunnel--> Colab VM: gate.py :18080 --> llama-server :18081
```

Defaults:

| | Value |
| --- | --- |
| GPU | Colab A100 40GB (`--gpu A100`) |
| Quantization | `Q4_K_P`, 17.9 GB |
| Context per request | 131,072 tokens (up to 262,144) |
| Image input | on (loads the 0.9 GB vision projector) |
| Speculative decoding | HauhauCS FastMTP draft, depth 3 |
| Reasoning effort | `xhigh` (also low / medium) |
| Model names | `qwen38` (default effort), `qwen38-max` (top effort, xhigh) |

## Quick start

You need Python 3.9 or newer, an OpenSSH client, and a Colab plan with A100 access. Linux, macOS and Windows (PowerShell or cmd) work.

```bash
git clone https://github.com/Jay-Void-BA/deepseek-colab.git
cd deepseek-colab
python3 llm.py up
```

The first run installs Google's Colab CLI (asks first), walks you through the Google login (it prints a link; you paste the code back), creates your API key and SSH key, asks for a few defaults (Enter keeps each one), then allocates an A100 and reports each step:

```text
Starting a Colab A100 GPU

   0:06  ✓  A100 GPU allocated
   0:09  ✓  image encoder downloaded (0.9 GB)
   0:12  ✓  FastMTP draft downloaded (0.9 GB)
   0:41  ✓  model downloaded (18 GB)
   2:05  ✓  llama.cpp built
   2:19  ✓  model loaded onto the GPU
   2:26  ✓  warmup answer done

✓ Ready after 2:26

  Base URL   http://127.0.0.1:18080/v1
  API key    sk-qwen38-3f9c...
  Models     qwen38 (effort xhigh) · qwen38-max (effort xhigh)
  Context    131,072 tokens per request · image input on
```

> The timings above are illustrative, derived from the 19.7 GB download and a single-GPU build; they are not measured. Real times depend on Hugging Face bandwidth and A100 availability.

Paste the base URL and key into any OpenAI-compatible app: Open WebUI, the OpenAI SDKs, curl. `python3 llm.py opencode` starts opencode already connected. After 10 minutes without requests the GPU stops by itself, and the next request starts it again (about 2 minutes). `python3 llm.py down` stops everything right away.

## Commands

| Command | Effect |
| --- | --- |
| `python3 llm.py up` | set up on first use, start the GPU, print the endpoint, then show the live view |
| `python3 llm.py up --fast` | text only with a 32K context: the memory-frugal layout |
| `python3 llm.py down` | stop the GPU and the local endpoint |
| `python3 llm.py status` | endpoint state, Colab balance and session |
| `python3 llm.py watch` | live view: GPU state, idle countdown, cost so far |
| `python3 llm.py settings` | change image input, context, reasoning effort and the automatic stops |
| `python3 llm.py ask "question"` | one streamed answer |
| `python3 llm.py logs` | local log plus the VM boot timeline and server log |
| `python3 llm.py setup` | install and log in only, start nothing |

## What it costs

Colab bills this GPU by the hour at the A100 rate for your plan. `python3 llm.py status` shows the rate the Colab CLI reports, and the "ran" figure in `watch` is computed from that same rate. This repo **does not hardcode a price**, so it cannot mislead you about your plan.

Each start spends about 2 minutes on download and load. Nothing runs, and nothing is billed, while the GPU is off.

## Where the 40 GB goes

The GPU has to hold the 17.9 GB of weights, the KV cache for a 128K context, compute buffers, the 0.9 GB vision projector and the 0.9 GB draft model at the same time.

Qwen3.8-27B is a **64-layer hybrid**: 48 linear-attention layers (which barely touch KV on a 40GB card) and 16 full-attention layers. The full-attention layers use 4 KV heads × 256 dimensions, about 4 KB per token per layer at fp16, so roughly **64 KB per token** across 16 layers: about **8 GB for 128K tokens**.

If you run short on memory, in this order:

1. `python3 llm.py settings` and drop the context to 64K or 32K;
2. `--fast` (text only, no vision projector);
3. set `LLM_DRAFT=0` to drop the draft model (saves 0.9 GB, costs decode speed).

## How it works

- **The model.** HauhauCS's uncensored "Aggressive" quant of Qwen3.8-27B, keeping the native MTP/NextN head. K_P quants spend a few percent more bytes to preserve quality where it matters, roughly one to two quant levels above the base quant at similar size.
- **FastMTP.** A 0.9 GB 32K draft sidecar proposes several tokens and the full target verifies them in one pass. The model card reports up to 3.02x document TG versus MTP disabled on an RTX PRO 6000. **That is not a measurement on an A100 by this repo**; what you get depends on context length and generation type.
- **The build.** `vm/build.sh` pins llama.cpp to the commit the model card requires (`4df29be`), downloads and checksums the FastMTP patch shipped with the model, then builds with `-DCMAKE_CUDA_ARCHITECTURES=80` for the A100 (sm_80).

More detail in [docs/how-it-works.md](docs/how-it-works.md).

## Read next

- [SETUP.md](SETUP.md): every platform, all settings, connecting apps, troubleshooting.
- [AGENT_START_HERE.md](AGENT_START_HERE.md): point your AI coding agent here and it can set things up and help you.

## Credits

Model and tooling: Qwen3.8-27B by the Qwen team, the uncensored quants and FastMTP by HauhauCS, llama.cpp by ggml-org, Google's Colab CLI. Model files come straight from their Hugging Face pages under their licenses (this model is apache-2.0).

Repo structure derived from leonxger's DeepSeek Colab project. [Upstream repository](https://github.com/leonxger/deepseek-colab)

Uncensored means the model refuses less often. What you do with it is up to you.
