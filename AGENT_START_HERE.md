# AGENT_START_HERE

You are an AI agent helping someone use this repo. Read this file fully; it is enough to set the project up, run it, connect apps to it and fix the usual problems. Deeper references: `SETUP.md` (user guide), `docs/how-it-works.md` (internals).

## What this is

`llm.py` turns a Google Colab **A100** into a private OpenAI-compatible endpoint on the user's computer, serving the uncensored `Q4_K_P` quantization of Qwen3.8-27B (17.9 GB) with HauhauCS FastMTP speculative decoding. The user needs a Colab plan with A100 access, Python 3.9+ and an OpenSSH client. Nothing heavy runs locally.

```text
app --HTTP--> llm.py on 127.0.0.1:18080 --SSH tunnel (colab ssh --proxy-mode)--> A100 VM: gate.py :18080 --> llama-server :18081
```

- `llm.py` (stdlib only) is the whole client. It installs Google's Colab CLI if asked, logs in, creates keys, allocates the VM with `colab new --gpu A100`, uploads `vm/`, runs `vm/boot.sh`, holds the tunnel, proxies requests, and stops the VM when idle.
- `vm/boot.sh` downloads the weights from Hugging Face at a pinned revision, verifies size and sha256 of all three files, builds llama.cpp at commit `4df29be` with the model's own FastMTP patch, starts `llama-server`, and opens port 18080 only after a warmup.
- Model names are `qwen38` (reasoning effort `xhigh`) and `qwen38-max` (also `xhigh`, this template's top level; it has no `max`). Context is 131,072 tokens per request by default, `--fast` drops it to 32K and turns images off.

Text, image and video input all work: the model is multimodal through the 0.9 GB `mmproj` projector, loaded when image input is on.

## Commands

| Command | Effect | Costs money? |
| --- | --- | --- |
| `python3 llm.py setup` | installs the CLI (asks), Google login, keys, `state/opencode.json` | no |
| `python3 llm.py up` | setup if needed, starts the GPU, prints base URL, API key, models; in a human terminal it then stays in a live view until Ctrl+C | **yes, at your plan's A100 hourly rate until stopped** |
| `python3 llm.py status` | endpoint state, Colab balance, session, base URL and key, reported hourly rate | no |
| `python3 llm.py watch` | live view for a human terminal (countdown to the auto-stop, cost so far) | no |
| `python3 llm.py settings` | asks for the saved defaults (image input, context, effort, idle stop, hard stop) | no |
| `python3 llm.py ask "question"` | one streamed answer from the running endpoint (`--max` for the top reasoning effort) | only while the GPU runs |
| `python3 llm.py opencode [folder]` | starts opencode with the endpoint configured, any shell | only while the GPU runs |
| `python3 llm.py logs` | local log plus the VM boot timeline and server log tail | no |
| `python3 llm.py down` | stops GPU, tunnel, watchdog and background endpoint | no, it saves |
| `python3 llm.py serve` | foreground endpoint; the GPU starts on the first request | when a request arrives |

## Rules for agents

1. **Ask before `up` or `serve`.** A running A100 spends the user's compute units. Say so in one line and wait for a yes. Do not quote a specific price: it depends on the user's plan and `status` prints the real rate.
2. **Leave nothing running by accident.** When the user is done, or before they shut down or sleep the computer, run `python3 llm.py down` and confirm with `status` that the session shows "not running".
3. **The Google login is interactive.** `setup` prints a URL and waits for a pasted code. Ask the user to run it in their own terminal; you cannot complete it for them.
4. **Treat `state/api_key` as a password.** Show it to the user when they need it for an app; never paste it into public places, issues or commits. `state/` is git-ignored.
5. **Never start `colab ssh --proxy-mode` yourself for a session that `colab sessions` does not list.** It silently creates a new paid VM. `llm.py` guards against this; don't bypass it.
6. **Don't edit `vm/build.sh`'s pinned commit or patch checksum.** The FastMTP patch anchors on that exact llama.cpp tree; a different commit fails to apply. If the build fails, report it, don't "fix" it by bumping the commit.
7. **Windows works natively** in PowerShell or cmd (`python llm.py up`); setup, login and start were tested there upstream. WSL2 is the fallback.
8. **Settings belong to the user.** Without a terminal, `up` asks nothing and uses `state/settings.json` or the defaults, and returns right after printing the endpoint. To change them, have the user run `python3 llm.py settings`, or edit `state/settings.json` with their OK: `images` (true or false), `context` (4096-262144 tokens), `effort` (`low`, `medium`, `xhigh` — this template rejects anything else), `idle_min` (1-120), `max_hours` (1-24).

## Helping a user from zero

1. Check the prerequisites: `python3 --version` (3.9+; on Windows `python --version`), `ssh -V`.
2. Ask the user to run `python3 llm.py setup` in their terminal. It offers `google-colab-cli==0.8.0` if the CLI is missing. OAuth2 uses the OS keyring on 0.8.0, and `LLM_COLAB_AUTH=adc` uses existing Application Default Credentials.
3. With their OK, run `python3 llm.py up`. Typical startup is about 2-3 minutes when an A100 is available. Allocation shows a countdown.
4. Hand over the printed base URL and key, and configure their app:
   - opencode: `python3 llm.py opencode [project folder]`, or merge the `provider` block of `state/opencode.json` into their config.
   - OpenAI SDK, curl or any "OpenAI-compatible" provider: base URL `http://127.0.0.1:18080/v1`, key from `state/api_key`.
   - Models are `qwen38` (effort xhigh) and `qwen38-max` (effort xhigh).
5. Check it with `python3 llm.py ask "Hello!"`. Tell them: the GPU stops after 10 idle minutes and restarts on the next request (about 2-3 minutes); `down` stops it now.

## When something fails

Start with `python3 llm.py status`, then `python3 llm.py logs`. The VM timeline lines (`<seconds>s <time> <event>`) show how far the boot got. A line containing `FAILED`, `died` or `GUARD` aborts the start, and `llm.py` stops the VM by itself.

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `A100 allocation timed out` | Colab did not finish allocating within `LLM_ALLOC_TIMEOUT` (180 seconds by default) | retry later or allow more time with `LLM_ALLOC_TIMEOUT=300` |
| `no A100 GPU from Colab` | the Colab CLI returned an error | check the message for capacity, quota or plan details |
| `cannot read your balance` | Colab usage or credentials are unavailable | user runs `python3 llm.py setup` |
| `Cannot verify Colab sessions` | the CLI could not confirm the session list | check the connection and run `colab sessions` using the same auth mode |
| `llama.cpp build FAILED` | build error on the VM | `logs`; retry `up` once; if it repeats, report it with the log |
| `FastMTP patch FAILED` | the pinned commit moved, or the patch download was corrupt | `logs`; report it, do not bump the commit |
| `checksums FAILED` | a download was truncated or a file changed upstream | retry; if it repeats set `HF_TOKEN`, then report it |
| `GUARD: weights did not reach the GPU` | CUDA build or offload problem, or the model did not fit | `logs` for the build error; then lower the context or use `--fast` |
| `boot did not finish` | stuck boot | `down`, then `up` |
| `401`, `403` | wrong key, or the app uses a host other than 127.0.0.1 or localhost | fix the app's base URL and key |
| port in use | another program on 18080 | `LLM_PORT=18081` |
| endpoint dead but the VM may still run | crash or reboot of the user's computer | `python3 llm.py down`; it adopts and stops the session |
| out of memory at 256K context | KV cache grows with context | lower `context` in `settings`; 128K is the default for this reason |

Settings are environment variables. Use `LLM_LANG=zh` for Simplified Chinese, `LLM_LANG=en` for English, `LLM_ALLOC_TIMEOUT` for the allocation wait, `LLM_GPU` for a different accelerator, `LLM_DRAFT=0` to turn off speculation, `LLM_DEPTH` for the draft depth. They take effect when the background endpoint starts, so run `down` first.

## Facts you can quote

- **Memory.** 17.9 GB weights + about 8 GB of KV at 128K + 0.9 GB draft + 0.9 GB projector, on a 40 GB card.
- **Model shape.** 64 layers, 48 linear-attention and 16 full-attention; native context 262,144.
- **Reasoning effort.** The chat template accepts only `low`, `medium` and `xhigh`; anything else raises. Do not tell users `high` or `max` work.
- **Speculation.** The model author reports up to 3.02x document TG and 1.93x reasoning TG versus MTP disabled, on an RTX PRO 6000 Blackwell. **This repo has not benchmarked the A100**; do not present those numbers as A100 results.
- **Startup.** About 2-3 minutes: roughly 19.7 GB of downloads plus a single-GPU llama.cpp build.
