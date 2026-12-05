# Setup and reference

Everything beyond the quick start: each platform, the commands, connecting apps, settings, costs and troubleshooting.

## What you need

- **A Colab plan with A100 access.** The script asks Colab for the **A100 (40 GB of VRAM)**. How many compute units that costs per hour depends on your plan; check `python3 llm.py status`, which prints the rate the Colab CLI reports. Pay-as-you-go units work too.
- **Python 3.9 or newer.** `llm.py` uses only the standard library.
- **An OpenSSH client** (`ssh`, `ssh-keygen`). It's built into macOS, Windows 10/11 and most Linux desktops.
- **Google's Colab CLI** (`google-colab-cli` 0.8.0). `llm.py` uses an installed `colab` or offers to install 0.8.0 with uv or pipx. The Colab CLI package requires Python 3.12 or newer. [uv](https://docs.astral.sh/uv/)

Nothing heavy runs on your machine. The model, the downloads and the build all happen on the Colab VM.

## Install

### Linux
```bash
sudo apt install -y python3 git openssh-client curl    # Debian/Ubuntu; Fedora: sudo dnf install python3 git openssh-clients curl
git clone https://github.com/Jay-Void-BA/deepseek-colab.git deepseek-colab && cd deepseek-colab
python3 llm.py up
```

### macOS
Python 3 comes from [python.org](https://www.python.org/downloads/) or `brew install python`. git comes with the Xcode command line tools (`xcode-select --install`).
```bash
git clone https://github.com/Jay-Void-BA/deepseek-colab.git deepseek-colab && cd deepseek-colab
python3 llm.py up
```

### Windows
Python comes from [python.org](https://www.python.org/downloads/) (or Anaconda), git from [git-scm.com](https://git-scm.com/download/win). The OpenSSH client is built into Windows 10 and 11. In PowerShell or cmd:
```powershell
git clone https://github.com/Jay-Void-BA/deepseek-colab.git deepseek-colab
cd deepseek-colab
python llm.py up
```
Use `python3` or `py -3` instead of `python` if that is how your Python is called. Google's Colab CLI officially supports only Linux and macOS, but setup, login and start were tested on Windows in PowerShell. WSL2 is an alternative (not tested): run the Linux commands inside Ubuntu, and Windows apps reach `http://127.0.0.1:18080/v1` through WSL2's localhost forwarding.

### First run
`python3 llm.py up` does this, once:

1. Checks for `ssh` and `ssh-keygen`.
2. Offers to install the Colab CLI with `uv tool install --python 3.12 google-colab-cli==0.8.0` when it is missing. Answer `y`, or set `LLM_YES=1` to skip the question.
3. Starts the Google login. Open the printed link, sign in with the account that holds your Colab plan, and paste the code into the terminal. Colab CLI 0.8.0 saves the token in the OS keyring. Unlock the keyring if prompted.
4. Creates `state/api_key` (your endpoint's key), `state/id_ed25519` (the key for the SSH tunnel to the VM) and `state/opencode.json`.
5. Asks for your defaults (see [Settings](#settings)). Enter keeps the suggested value.

From then on, `up` shows your settings in one line: Enter starts, `c` changes them. `python3 llm.py setup` does steps 1-4 without starting anything.

Set `LLM_COLAB_AUTH=adc` if Application Default Credentials with the Colab scope are already configured. This mode uses those credentials for setup, allocation, cleanup and the SSH tunnel. [Colab CLI authentication](https://github.com/googlecolab/google-colab-cli/blob/v0.8.0/docs/04_automation_and_utility.md)

## Commands

| Command | What it does |
| --- | --- |
| `python3 llm.py up` | Set up if needed, start the GPU, wait until it serves, print base URL, API key and models, then show the live status (Ctrl+C closes the view). The endpoint keeps running in the background. |
| `python3 llm.py up --fast` | Same, for this run text only with a 32K context: drops the vision projector to free memory. |
| `python3 llm.py down` | Stop the GPU and the background endpoint. |
| `python3 llm.py status` | Endpoint state, Colab balance and session, base URL and key. |
| `python3 llm.py watch` | The live status again: GPU running or off, countdown to the automatic stop, cost so far. |
| `python3 llm.py settings` | Change the saved defaults. |
| `python3 llm.py ask "question"` | Send one question and stream the answer. `--max` uses `qwen38-max`. |
| `python3 llm.py opencode [folder]` | Start opencode connected to the endpoint, in any shell. |
| `python3 llm.py logs` | Local log plus the VM's boot timeline and the server log. |
| `python3 llm.py serve` | Run the endpoint in the foreground. The GPU starts on the first request; Ctrl+C stops it. |
| `python3 llm.py setup` | Install and log in only. |

To switch image input or context, run `down`, then `up` (or `up --fast`).

## What happens on `up`

When an A100 is available, the first answer usually takes about 2-3 minutes from `up`.

1. Colab allocates an A100 VM. The terminal shows the time left for allocation, which defaults to 3 minutes.
2. `llm.py` uploads `vm/` and your API key, and starts `vm/boot.sh` there.
3. In parallel, the VM downloads the 17.9 GB target quant, the 0.9 GB FastMTP draft and (with image input on) the 0.9 GB vision projector, then verifies each file's size and sha256 against the values published in the model's `SHA256SUMS`.
4. It builds llama.cpp at the commit the model card pins, applying the FastMTP patch that ships with the model.
5. The server loads onto the GPU, and only after a warmup answer does the VM open its port, so no request ever reaches a half-loaded model.

Requests sent while the GPU starts are held, not refused. Streaming requests get a `: starting gpu vm (N s)` comment every 5 seconds so clients don't time out.

## Use the endpoint

Base URL `http://127.0.0.1:18080/v1`, API key from `state/api_key` (also shown by `up` and `status`).

| Model name | Reasoning effort | Use it for |
| --- | --- | --- |
| `qwen38` | `xhigh` (default) | everyday work with full reasoning |
| `qwen38-max` | `xhigh` | the template's top level; same as setting effort to xhigh on `qwen38` |

A `reasoning_effort` field in the request overrides both. The reasoning arrives separately in `reasoning_content`.

**curl**
```bash
curl http://127.0.0.1:18080/v1/chat/completions \
  -H "Authorization: Bearer $(cat state/api_key)" -H "Content-Type: application/json" \
  -d '{"model": "qwen38", "messages": [{"role": "user", "content": "Hello!"}]}'
```

**Python (`pip install openai`)**
```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18080/v1", api_key=open("state/api_key").read().strip())
reply = client.chat.completions.create(model="qwen38", messages=[{"role": "user", "content": "Hello!"}])
print(reply.choices[0].message.content)
```

**Images** (when image input is on): send them the OpenAI way, as `image_url` parts with a `data:image/png;base64,...` URL.

**opencode:** `python3 llm.py opencode [project folder]` starts opencode with the generated config: both models, tool calling, the right context limit, images when image input is on. It works the same in bash, PowerShell and cmd. To use the endpoint from your own opencode config instead, copy the `provider` block from `state/opencode.json` into it.

**Other apps** (Open WebUI, Continue, LibreChat, Chatbox, ...): add an "OpenAI-compatible" provider with the base URL, the key and the model name `qwen38` or `qwen38-max`. Listing models (`GET /v1/models`) is answered locally and never starts the GPU; only a real request does.

**Other devices.** By default the endpoint listens on 127.0.0.1 only. The safe way to reach it from another machine is an SSH tunnel to the computer running `llm.py` (`ssh -L 18080:127.0.0.1:18080 you@that-computer`) or a VPN such as Tailscale. `LLM_BIND=0.0.0.0` opens it on your network directly. The traffic is then plain HTTP, so anyone on that network can read the key.

## Settings

The first `up` asks for these and saves them in `state/settings.json`; `python3 llm.py settings` changes them. They apply when the endpoint starts, so run `down` first.

| Setting | Default | Choices |
| --- | --- | --- |
| Images | on | image input on or off; on loads the 0.9 GB vision projector |
| Context | 131K | tokens per request: 32K, 64K, 131K, 262K or any number from 4,096 to 262,144. This is the main memory knob: 128K costs about 8 GB of KV cache, 256K about 16 GB, on a 40 GB card that also holds 17.9 GB of weights. |
| Reasoning effort of `qwen38` | `xhigh` | `low`, `medium` or `xhigh`. This template rejects anything else, including `high` and `max`. `qwen38-max` always uses `xhigh`. A request's own `reasoning_effort` wins. |
| Idle stop | 10 minutes | 1-120 minutes without requests, then the GPU stops |
| Hard stop | 6 hours | 1-24 hours, then the GPU stops whatever happens |

Without a terminal (scripts, agents) nothing is asked and the saved values or defaults apply. Environment variables override the saved values for one run, for example `LLM_IDLE_MIN=30 python3 llm.py up`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `LLM_PORT` | 18080 | local port of the endpoint |
| `LLM_IDLE_MIN` | saved idle stop | minutes without requests before the GPU stops |
| `LLM_MAX_HOURS` | saved hard stop | hard stop after this many hours |
| `LLM_MIN_BALANCE` | 5 | refuse to start below this many compute units |
| `LLM_ALLOC_TIMEOUT` | 180 | seconds to wait for GPU allocation (1–600). Restart the local endpoint to apply changes. |
| `LLM_LANG` | system locale | `zh` for Simplified Chinese or `en` for English. Restart the local endpoint to change its progress messages. |
| `LLM_COLAB_AUTH` | oauth2 | `oauth2` for Colab sign-in using the OS keyring on 0.8.0, or `adc` for configured Application Default Credentials |
| `LLM_COLAB` | `colab` on PATH | path to an installed Colab CLI executable |
| `LLM_IMAGES` | saved | `1` image input on, `0` off |
| `LLM_CONTEXT` | saved | tokens per request, 4096-262144, or 32K, 64K, 131K, 262K |
| `LLM_PROFILE` | unset | presets: `default` (images, 131K) or `fast` (text only, 32K, same as `--fast`) |
| `LLM_BIND` | 127.0.0.1 | listen address (see "Other devices") |
| `HF_TOKEN` | none | your Hugging Face token, if anonymous downloads get rate-limited; sent only to the VM, deleted at stop |
| `LLM_GPU` | A100 | the Colab accelerator to request: `A100`, `G4`, `L4`, `T4`, `H100` |
| `LLM_DRAFT` | 1 | `0` turns off the FastMTP draft model (slower decode, saves 0.9 GB) |
| `LLM_DEPTH` | 3 | tokens the draft proposes per step (`--spec-draft-n-max`) |
| `LLM_YES` | unset | `1` answers yes to the install question and skips the settings questions |
| `LLM_SESSION` | llm-qwen38 | Colab session name |

## Costs and safety nets

- The A100 bills at your plan's hourly rate from allocation to stop. The live view and `status` show the running time and cost so far, computed from the rate the Colab CLI reports (not hardcoded in this repo), and every stop prints what the session cost.
- **Idle stop:** after `LLM_IDLE_MIN` minutes without requests the GPU stops. The endpoint stays up and starts the GPU again on the next request (about 2-3 minutes).
- **Hard stop:** after `LLM_MAX_HOURS` hours.
- **Watchdog:** a small background process stops the VM if the endpoint crashes, and also enforces the hard stop.
- **Before you shut down, log off or put the computer to sleep, run `python3 llm.py down`.** The watchdog lives on your computer: when that sleeps, the VM keeps billing until Colab reclaims it.
- Use one computer per Google account at a time. The Colab CLI keeps its session list per machine, so a VM started elsewhere is invisible here.

## Troubleshooting

| You see | Why | Fix |
| --- | --- | --- |
| `A100 allocation timed out` | Colab did not finish allocating within `LLM_ALLOC_TIMEOUT` | retry later, allow more time (`LLM_ALLOC_TIMEOUT=300`), or fall back with `LLM_GPU=L4` (needs a smaller quant / context) |
| `no A100 GPU from Colab` | the Colab CLI returned an error | check the message for capacity, quota or plan details |
| `The Colab CLI cannot read your balance` | Colab usage or credentials are unavailable | `python3 llm.py setup` shows the Colab CLI result |
| `Cannot verify Colab sessions` | the CLI could not confirm the active session list | check the connection and run `colab sessions` using the same auth mode |
| `Colab OAuth2 needs an OS keyring` | Colab CLI 0.8.0 needs a keyring to store the OAuth token | set up or unlock your OS keyring, or use ADC with the Colab scope |
| `boot failed on VM: ... FAILED` | a download or the build failed on the VM | `python3 llm.py logs` shows the step; `up` again usually works |
| `GUARD: weights did not reach the GPU (VRAM ...)` | the model did not fit or the CUDA build failed | check `logs` for the build error; drop the context or use `--fast` |
| `checksums FAILED` | a download was truncated or corrupt | run `up` again; if it repeats set `HF_TOKEN` or check Hugging Face status |
| `FastMTP patch FAILED` | the pinned llama.cpp commit changed or the patch did not apply | `logs`; report it rather than editing `vm/build.sh` |
| `cannot serve on 127.0.0.1:18080` | another program uses the port | `LLM_PORT=18081 python3 llm.py up` |
| `401 Invalid API Key` | wrong or missing key | use the key from `state/api_key` |
| `403 unexpected Host header` | the app used a host name other than 127.0.0.1 or localhost | use `http://127.0.0.1:18080/v1` |
| first request waits ~2-3 minutes | the GPU is starting | normal; later requests are fast |
| `The endpoint runs with ...` | changing image input or context while running | `python3 llm.py down`, then `up` |
| `The endpoint is not running` (from `ask` or `opencode`) | nothing started yet, or it was stopped | `python3 llm.py up` |

The full local log is `state/llm.log`. Keys and tokens are redacted there.

## Files

```text
llm.py               the whole client: setup, endpoint, VM lifecycle
vm/boot.sh           cold start on the VM: downloads, checksums, build, server, port gate
vm/serve.sh          llama-server flags, including the FastMTP draft
vm/build.sh          builds llama.cpp at the model card's pinned commit with its FastMTP patch
vm/jobs.py           the pinned Hugging Face download list
vm/checksizes.py     size and sha256 verification of the three model files
vm/pfetch.py         parallel range downloader
vm/gate.py           opens port 18080 only after the warmup
docs/                how it works, graphics
tests/               offline tests with a fake Colab CLI and a mock server
state/               your API key, SSH key, logs (created on first run, never committed)
```

Tests (Linux, offline, about 80 s): `python3 -B -m unittest -v tests/test_llm.py`

## Uninstall

`python3 llm.py down`, then delete the folder. To remove the Colab CLI too: `uv tool uninstall google-colab-cli` and delete `~/.config/colab-cli/`.
