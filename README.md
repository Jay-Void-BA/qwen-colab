<div align="center">

<h1>在 Colab A100 上运行 Qwen3.8-27B</h1>

<p><b>把无审查的 27B 模型变成你自己的 OpenAI 兼容端点。</b><br>
一条命令，一张 Google Colab A100，不需要自己的服务器。</p>

</div>

[English](README.en.md) · 简体中文

## 这个仓库做什么

`llm.py` 在 Google Colab 上开一张 **A100（40GB）**，把 Hugging Face 的
[`HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF`](https://huggingface.co/HauhauCS/Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF)
跑成 `http://127.0.0.1:18080/v1` 上的 OpenAI 兼容端点。模型、下载和编译都在 Colab 里完成，本机只跑一个标准库写的小代理。

```text
应用 --HTTP--> llm.py（本机 127.0.0.1:18080） --SSH 隧道--> Colab VM: gate.py :18080 --> llama-server :18081
```

默认配置：

| 项目 | 值 |
| --- | --- |
| GPU | Colab A100 40GB（`--gpu A100`） |
| 量化 | `Q4_K_P`，17.9 GB |
| 每请求上下文 | 131,072 token（可改到 262,144） |
| 图像输入 | 开启（另加载 0.9 GB 视觉投影器） |
| 投机解码 | HauhauCS FastMTP 草稿，深度 3 |
| 推理强度 | `xhigh`（可选 low / medium） |
| 模型名 | `qwen38`（默认强度）、`qwen38-max`（最高强度 xhigh） |

## 快速开始

需要 Python 3.9+ 和一个 OpenSSH 客户端，以及有 A100 额度的 Colab 订阅。Linux、macOS、Windows（PowerShell 或 cmd）都能用。

```bash
git clone https://github.com/Jay-Void-BA/deepseek-colab.git
cd deepseek-colab
python3 llm.py up
```

首次运行会：装 Google Colab CLI（询问）、走 Google 登录（会打印链接，需要你粘贴授权码）、生成 API 密钥和 SSH 密钥、问几个默认设置（回车即用默认值），然后申请 A100 并逐步显示进度：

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

> 上面的耗时是按 19.7 GB 下载量和 Colab 单卡编译估算的示意，不是实测；实际取决于 Hugging Face 带宽和 A100 是否立刻拿到。

拿到地址和密钥后，填进任何 OpenAI 兼容客户端（Open WebUI、OpenAI SDK、curl 都行）。`python3 llm.py opencode` 可以一键启动已经配好的 opencode。默认空闲 10 分钟后自动释放 GPU，下一个请求会重新拉起（约 2 分钟）。`python3 llm.py down` 立即停止。

## 常用命令

| 命令 | 作用 |
| --- | --- |
| `python3 llm.py up` | 首次配置、启动 GPU、显示端点地址和密钥，然后进入实时状态界面 |
| `python3 llm.py up --fast` | 纯文本 + 32K 上下文的省显存配置 |
| `python3 llm.py down` | 释放 GPU 并停止本地后台端点 |
| `python3 llm.py status` | 端点状态、Colab 余额和会话 |
| `python3 llm.py watch` | 实时查看 GPU 状态、空闲倒计时和用量 |
| `python3 llm.py settings` | 改图像输入、上下文、推理强度和自动停止 |
| `python3 llm.py ask "问题"` | 提一个问题并流式显示回答 |
| `python3 llm.py logs` | 本地日志 + GPU 上的启动进度和服务日志 |
| `python3 llm.py setup` | 只安装和登录，不启动任何东西 |

## 费用

按 Colab 对 **A100** 的小时费率计费，具体费率随订阅方案变化，`python3 llm.py status` 会显示 Colab CLI 报告的实际费率，`watch` 界面里的"已运行"费用也来自这个费率。本仓库**不硬编码**费用数字，避免给你错误的预期。

每次启动大约 2 分钟耗在下载和加载上。不用的时候不会跑，也不计费。

## 显存怎么分配

40GB 里要同时放下：17.9 GB 权重、128K 上下文的 KV cache、计算缓冲、0.9 GB 视觉投影器、0.9 GB 草稿模型。

Qwen3.8-27B 是 **64 层混合结构**：48 层线性注意力（40GB 上几乎不占 KV）+ 16 层全注意力。全注意力层是 4 个 KV head × 256 维，fp16 下每 token 每层约 4 KB，16 层合计约 **64 KB/token**，128K token 约 **8 GB**。

如果显存吃紧，按顺序试：

1. `python3 llm.py settings` 把上下文降到 64K 或 32K；
2. `--fast`（纯文本，省掉视觉投影器）；
3. 设置 `LLM_DRAFT=0` 关掉草稿模型，省 0.9 GB，代价是解码变慢。

## 工作原理

- **模型**：HauhauCS 基于 Qwen3.8-27B 的无审查 Aggressive 量化，保留原生 MTP/NextN 头，K_P 量化在同等体积下比基础量化高 1–2 个质量档。
- **FastMTP 投机解码**：一个 0.9 GB 的 32K 草稿 sidecar 先猜若干 token，主模型一次验证全部。模型卡报告在 RTX PRO 6000 上相比不开 MTP 提速最高 3.02 倍（文档 TG）。**这个数字不是本仓库在 A100 上的实测**，你实际能拿到多少取决于上下文长度和生成类型。
- **编译**：`vm/build.sh` 把 llama.cpp 固定到模型卡要求的提交 `4df29be`，下载并校验模型卡自带的 FastMTP 补丁后编译，`-DCMAKE_CUDA_ARCHITECTURES=80` 对应 A100（sm_80）。

详见 [docs/how-it-works.md](docs/how-it-works.md)。

## 下一步

- [SETUP.md](SETUP.md)：各平台安装、全部参数、连接各种应用、故障排查
- [AGENT_START_HERE.md](AGENT_START_HERE.md)：把 AI 编码助手指到这里，它就能自己把这套装起来

## 致谢

模型与工具来自：Qwen3.8-27B（Qwen 团队）、无审查量化与 FastMTP（HauhauCS）、llama.cpp（ggml-org）、Google Colab CLI。模型文件直接从它们的 Hugging Face 页面获取，遵守各自许可证（本模型 apache-2.0）。

项目结构基于 leonxger 的 DeepSeek Colab 项目改造：[上游仓库](https://github.com/leonxger/deepseek-colab)。

无审查指模型更少拒绝。用它做什么由你负责。
