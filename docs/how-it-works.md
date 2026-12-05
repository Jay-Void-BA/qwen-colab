# How it works

Qwen3.8-27B is a dense 27B model: 64 layers, hidden size 5,120, FFN 17,408, a 248,320-token vocabulary. At `Q4_K_P` it is 17.9 GB, which fits on a single Colab A100 with room left for a long context. This page explains what runs where and why the numbers come out the way they do.

## The files

| What | Source (pinned revision) | Size |
| --- | --- | --- |
| Target model, `Q4_K_P` | HauhauCS, `993a5971...` | 17.92 GB |
| FastMTP draft sidecar, 32K | HauhauCS, same revision | 0.90 GB |
| Vision projector (mmproj), BF16 | HauhauCS, same revision | 0.93 GB |
| FastMTP llama.cpp patch | HauhauCS, same revision | 2.4 KB |

All three model files are verified after download against the byte sizes and sha256 values published in the repository's own `SHA256SUMS` (`vm/checksizes.py`). A truncated range download fails there, not inside the model loader.

`Q4_K_P` is a HauhauCS "Perfect" quant: the same tensor layout as any GGUF, with quantisation choices tuned per model. It is roughly one to two quant levels above the plain `Q4_K_M` at about 5-15% more bytes.

## Where every byte lives (A100 40 GB)

| GPU, 40 GB | Amount |
| --- | --- |
| Target weights, Q4_K_P | 17.9 GB |
| KV cache, 16 full-attention layers | ~8 GB at 128K tokens |
| Draft model, FastMTP 32K | 0.9 GB |
| Vision projector (when image input is on) | 0.9 GB |
| Compute buffers and CUDA context | ~2-4 GB |

The model is a **hybrid**: 48 of the 64 layers are linear attention, which keeps a fixed-size recurrent state instead of a growing KV cache. Only 16 layers (`full_attention_interval = 4`) keep per-token KV.

Those 16 layers use `num_key_value_heads = 4` with `head_dim = 256`, so 1,024 values per K and per V per layer. At fp16 that is 2 bytes × 2 × 1,024 = 4 KB per token per layer, and 16 layers gives about 64 KB per token:

| Context per request | KV cache, fp16 |
| --- | --- |
| 32K | ~2 GB |
| 128K | ~8 GB |
| 256K | ~16 GB |

That is why context is the main memory knob here, and why 128K is the default rather than the model's native 262K.

## The boot sequence

`vm/boot.sh` runs on the VM and does four things, with the downloads and the build in parallel:

1. **Download** (`vm/jobs.py` + `vm/pfetch.py`). Each file is fetched as parallel HTTP byte ranges straight into its final path, so a resumable download costs nothing extra on a retry. `HF_TOKEN` is only uploaded when you set it, and it is deleted with the rest of the secrets when the session stops.
2. **Build** (`vm/build.sh`). Clone llama.cpp, check out `4df29be4f4c3673f428170fda944a5b19f743bb8` (the commit the model card requires), download the FastMTP patch and verify its sha256, apply it, then `cmake -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80`. Architecture 80 is Ampere, which is the A100; the original project targeted 120 for the G4's Blackwell card, so this had to change.
3. **Verify** (`vm/checksizes.py`). Size and sha256 for every file.
4. **Serve** (`vm/serve.sh`). Start `llama-server` with `--alias qwen38,qwen38-max`, then wait for `/health` and run one small warmup completion.

Only after the warmup does `vm/gate.py` open port 18080. The gate is a plain TCP forwarder that exists for exactly this reason: the SSH tunnel from `llm.py` is up long before the model is, and the proxy answers `/health` with 503 until the gate appears, so no request can reach a half-loaded server.

## Why the FastMTP patch is needed

The draft sidecar is not an ordinary draft model. It carries a `d2t` tensor that trims the output vocabulary from the model's 248,320 tokens down to the 32,768 the draft actually predicts over. Upstream llama.cpp's `qwen35` loader does not know that tensor: load it unpatched and you get

```
expected 5120, 248320, got 5120, 32768
```

The 2.4 KB patch teaches the loader to read `d2t` and size the output layer from it. It touches only `src/models/qwen35.cpp`. Because the patch anchors on that file's exact content, the llama.cpp commit is pinned and checked, and a mismatch is a hard failure rather than a silent build.

## What speculative decoding buys

`--spec-type draft-mtp` with `--spec-draft-n-max 3`: the draft proposes up to three tokens, the target verifies all of them in a single forward pass, and anything past the first disagreement is discarded. Because the verification is exact, the output distribution is the target model's — speculative decoding changes speed, not answers.

The model card reports up to 3.02x document TG and 1.93x reasoning TG versus MTP disabled, measured on an RTX PRO 6000 Blackwell at 204,800 context. **Those are the author's numbers on different hardware, not measurements of this repo on an A100.** Acceptance rate depends on how predictable the text is: long documents accept more drafted tokens than short factual answers, and a context that already fills the KV cache leaves less room for the draft.

## Reasoning effort

The chat template reads `reasoning_effort` and **rejects anything outside `low`, `medium` and `xhigh`** — passing `high` or `max` raises inside the template, so this repo never sends them. `llm.py` sets the server default to `xhigh` and only rewrites the field when a client asks for `qwen38-max` without sending its own `reasoning_effort` (`with_effort()` in `llm.py`).

Thinking is returned separately in `message.reasoning_content` (`--reasoning-format deepseek`), so a client can show or hide it without parsing tags.

## What the local proxy does

`llm.py` is stdlib only and does nothing heavy:

- Holds the SSH tunnel to the VM, allocated with `colab ssh --proxy-mode` against a session `colab sessions` already lists. Starting a tunnel for a session that does not exist would silently create a new billable VM, so the code refuses to do that.
- Starts the VM on the first request and stops it after `LLM_IDLE_MIN` idle minutes or `LLM_MAX_HOURS` hours. Requests that arrive during a start are held rather than refused; streaming requests get a `: starting gpu vm (N s)` comment every 5 s so clients do not time out.
- Rewrites the `model` field's implied effort when needed, redacts the key from every log line, and answers `GET /v1/models` locally so listing models never starts the GPU.

## Differences from the upstream DeepSeek project

The upstream project runs a 249 GB mixture-of-experts model on a 96 GB G4 with a RAM disk, an expert cache, page pinning, RAM punching and 22 custom llama.cpp patches. None of that machinery applies to a dense 27B that fits in VRAM outright, so this fork deletes it: `vm/patches/`, `vm/mkpatch.py`, `vm/applypatch.py`, `vm/punch.py`, `vm/pin.c` and the profile tables are gone, and `pin.c` is no longer compiled. What remains is the downloader, the gate, and the lifecycle logic in `llm.py`.
