# 在一张 Colab G4 上运行 DeepSeek V4.1 Flash

简体中文 · [English](README.en.md)

在 Google Colab G4 上运行约 249 GB 的 DeepSeek V4.1 Flash 量化模型，通过本地 OpenAI 兼容端点接入应用。支持图像输入、工具调用和独立的推理输出。

https://github.com/user-attachments/assets/6ab03b08-6992-4fc6-8d6a-9c809c8c6336

## 快速开始

准备可用的 Colab 计算单元（例如 Google AI Pro 或 Colab Pro）、Python 3.9+ 和 OpenSSH 客户端。`llm.py` 使用 Python 标准库，Colab CLI 0.8.0 单独需要 Python 3.12+。首次运行可通过 uv 为 Colab CLI 安装合适的 Python。

```bash
git clone https://github.com/Jay-Void-BA/deepseek-colab.git
cd deepseek-colab
python3 llm.py up
```

Linux、macOS 和 Windows 均可使用。Windows 如果没有 `python3`，请改用 `python` 或 `py -3`。首次启动时，终端会提示安装 Colab CLI、登录 Google 并选择默认设置。GPU 就绪后，屏幕会显示端点地址、API 密钥和模型名。

### 中文界面

系统语言为中文时会自动显示简体中文。也可以用 `LLM_LANG=zh` 或 `LLM_LANG=en` 指定界面语言。在 Bash 或 Zsh 中运行

```bash
LLM_LANG=zh python3 llm.py up
```

在 PowerShell 中运行

```powershell
$env:LLM_LANG = "zh"
python llm.py up
```

本地端点启动时读取语言、认证方式和分配超时。要更改这些设置，请先停止正在运行的后台端点。

### Colab CLI 与登录

默认安装经过兼容性验证的官方 `google-colab-cli==0.8.0`。已有的 `colab` 命令会直接使用，可用 `colab version` 查看版本，也可以通过 `LLM_COLAB` 指定可执行文件。手动安装命令为

```bash
uv tool install --python 3.12 google-colab-cli==0.8.0
```

默认通过 OAuth2 登录。Colab CLI 0.8.0 将凭据存入系统密钥环，请在首次登录时解锁密钥环。已配置 Google Application Default Credentials（ADC）的环境可设置 `LLM_COLAB_AUTH=adc`。ADC 需要 Colab 作用域，详见官方认证说明。[Colab CLI 认证文档](https://github.com/googlecolab/google-colab-cli/blob/v0.8.0/docs/04_automation_and_utility.md)

## 等待和费用

- 分配前先查询已有 Colab 会话和余额。等待 G4 分配时，终端会显示倒计时，默认超时为 **180 秒**。
- 可用 `LLM_ALLOC_TIMEOUT` 调整到 1–600 秒。比如 Bash 中的 `LLM_ALLOC_TIMEOUT=300 python3 llm.py up`，或在 PowerShell 中先执行 `$env:LLM_ALLOC_TIMEOUT = "300"`。
- 第一次分配失败时，终端会显示 Colab 返回的信息。遇到配额或容量拒绝时，可运行 `status` 查看余额和会话，运行 `logs` 查看本地日志。
- G4 有可用容量时，从启动到端点就绪通常约 4 分钟。费用约为每小时 9 个计算单元。默认空闲 10 分钟后释放 GPU，下次请求会重新启动。运行 `python3 llm.py down` 可以立即发起停止。

## 连接应用

| 项目 | 值 |
| --- | --- |
| OpenAI Base URL | `http://127.0.0.1:18080/v1` |
| API 密钥 | `up` 和 `status` 显示的密钥，保存在 `state/api_key` |
| 模型 | `ds41` 使用默认推理强度，`ds41-max` 使用最高推理强度 |

```bash
python3 llm.py ask "你好，请介绍一下自己。"
python3 llm.py opencode
```

| 命令 | 用途 |
| --- | --- |
| `python3 llm.py setup` | 安装工具、登录并生成本地密钥 |
| `python3 llm.py up --fast` | 使用纯文本和 131K 上下文的快速配置启动 |
| `python3 llm.py status` | 查看本地端点、Colab 会话和用量 |
| `python3 llm.py watch` | 实时查看请求、空闲倒计时和费用 |
| `python3 llm.py settings` | 配置图像输入、上下文、推理强度和自动停止 |
| `python3 llm.py logs` | 查看本地日志及 GPU 上的启动进度 |
| `python3 llm.py down` | 释放 GPU 并停止本地后台端点 |

## 性能与架构

| 原项目在 G4 上的测试结果 | 图像输入开启（默认） | 纯文本快速配置 |
| --- | --- | --- |
| 解码速度 | 105.6 token/秒 | 118.7 token/秒 |
| 单次请求上下文 | 262,144 token | 131,072 token |
| 8K / 32K 输入的首 token 用时 | 9.9 / 27.8 秒 | 8.8 / 23.4 秒 |

`llm.py` 在本机运行代理，通过 SSH 隧道连接 Colab VM。`vm/` 负责下载模型、构建 llama.cpp 和运行推理服务。G4 显存保存常用的专家权重，其余专家权重和 Engram 表驻留在 VM 内存中。DSpark 草稿模型用于加速解码。

<img src="docs/assets/architecture.svg" width="820" alt="本机 OpenAI 兼容端点通过 SSH 隧道连接 Colab G4 VM">

- 平台安装、完整参数和故障排查。[安装指南（英文）](SETUP.md)
- 显存布局、启动步骤和 llama.cpp 补丁。[架构详解（英文）](docs/how-it-works.md)
- 使用模拟 Colab CLI、SSH 和模型服务运行本地测试。[测试文件](tests/test_llm.py)

本仓库基于 leonxger 的项目，使用 DeepSeek、ISTA-DASLab、AtomicChat、unsloth、ggml-org 和 Google Colab CLI 提供的模型与工具。[上游仓库](https://github.com/leonxger/deepseek-colab) · [许可证](LICENSE)
