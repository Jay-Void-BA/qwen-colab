#!/usr/bin/env python3
"""Runs uncensored Qwen3.8-27B on a Google Colab A100 behind a local OpenAI-compatible endpoint; see README.md."""
import sys

if sys.version_info < (3, 9):
    sys.exit('llm.py needs Python 3.9 or newer (this is %d.%d)' % sys.version_info[:2])
import hmac, http.client, io, json, locale, math, os, re, secrets, shlex, shutil, signal, socket, socketserver, subprocess, tarfile
import threading, time, unicodedata
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

USAGE = '''usage: python3 llm.py COMMAND [--fast]
  up            set up on first use, start the GPU and print the endpoint (base URL, API key, models)
  down          stop the GPU and the local endpoint
  status        endpoint state, Colab balance and session
  watch         live view: GPU on or off, idle countdown to the auto-stop, cost so far (up shows it too)
  settings      change the saved defaults: image input, context, reasoning effort, idle stop, hard stop
  ask TEXT      send one question and stream the answer (--max for the top reasoning effort)
  opencode ...  start opencode with this endpoint configured, in any shell; arguments go to opencode
  logs          local log plus the GPU's boot timeline and server log
  setup         install and log in only, start nothing
  serve         run the endpoint in the foreground (Ctrl+C stops the GPU too)
  --fast        this run only: text only, 32K context, a bigger ubatch
env: LLM_PORT (18080) LLM_IDLE_MIN (10) LLM_MAX_HOURS (6) LLM_MIN_BALANCE (5) LLM_IMAGES (0|1) LLM_CONTEXT (4096-262144)
     LLM_GPU (A100) LLM_DRAFT (1|0, FastMTP draft) LLM_DEPTH (3, drafted tokens)
     LLM_PROFILE (default|fast presets) LLM_BIND (127.0.0.1) LLM_ALLOC_TIMEOUT (180 seconds)
     HF_TOKEN (optional Hugging Face token for the downloads) LLM_YES=1 (answer yes to install prompts) LLM_BOOT_ENV ("K=V ...")
     LLM_LANG (en|zh) LLM_COLAB_AUTH (oauth2|adc) LLM_SESSION LLM_COLAB LLM_STATE LLM_VM_DIR
     tests: LLM_SSH_CMD LLM_TUNNEL_PORT LLM_POLL_S'''

USAGE_ZH = '''用法  python3 llm.py 命令 [--fast]
  up            首次配置、启动 GPU 并显示端点、API 密钥和模型
  down          停止 GPU 和本地后台端点
  status        查看端点状态、Colab 余额和会话
  watch         实时查看 GPU、空闲倒计时和用量
  settings      修改图像输入、上下文、推理强度和自动停止等默认设置
  ask 文本       提问并流式显示回答（--max 使用最高推理强度）
  opencode ...  启动已经配置好端点的 opencode，并传递参数
  logs          查看本地日志、GPU 启动进度和服务日志
  setup         安装并登录 Colab CLI
  serve         在前台运行端点（Ctrl+C 停止 GPU）
  --fast        本次使用纯文本、32K 上下文的快速配置
环境变量  LLM_LANG (zh|en) LLM_ALLOC_TIMEOUT (默认 180 秒) LLM_COLAB_AUTH (oauth2|adc)
          LLM_PORT (18080) LLM_IDLE_MIN (10) LLM_MAX_HOURS (6) LLM_MIN_BALANCE (5)
          LLM_IMAGES (0|1) LLM_CONTEXT (4096-262144) LLM_PROFILE (default|fast) LLM_BIND (127.0.0.1)
          LLM_GPU (A100) LLM_DRAFT (1|0) LLM_DEPTH (3)
          HF_TOKEN LLM_YES LLM_BOOT_ENV LLM_SESSION LLM_COLAB LLM_STATE LLM_VM_DIR'''

LANGUAGE = (os.environ.get('LLM_LANG') or os.environ.get('LC_ALL') or os.environ.get('LC_MESSAGES')
            or os.environ.get('LANG') or locale.getlocale()[0] or '').lower()
CHINESE = LANGUAGE.startswith(('zh', 'chinese'))


def tr(english, chinese):
    return chinese if CHINESE else english

IS_WIN = os.name == 'nt'
ROOT = os.path.dirname(os.path.realpath(__file__))
STATE = os.path.abspath(os.environ.get('LLM_STATE') or os.path.join(ROOT, 'state'))
KEY_FILE, SSH_KEY = os.path.join(STATE, 'api_key'), os.path.join(STATE, 'id_ed25519')
SESSION, LOCK, LOG = (os.path.join(STATE, f) for f in ('session.json', 'serve.lock', 'llm.log'))
SETTINGS_FILE = os.path.join(STATE, 'settings.json')
VM_DIR = os.path.abspath(os.environ.get('LLM_VM_DIR') or os.path.join(ROOT, 'vm'))
EFFORTS = ('low', 'medium', 'xhigh')
# 131072 is the default and the safe point on a 40 GB card; 262144 is the model's native maximum and
# needs almost all of the card, so it stays selectable but is warned about in the settings form
MAX_CONTEXT = 262144
DEFAULTS = {'images': True, 'context': 131072, 'effort': 'xhigh', 'idle_min': 10, 'max_hours': 6}


def _clean_setting(key, value):
    """Validates one saved value; returns None when it is unusable, so the default applies.

    A settings.json written by an older model's version of this script is the real case here: effort
    '50' or 'max' and a 262144 context are valid for other models but rejected by this one. Filtering
    by key alone would pass them straight to llama-server and fail the boot.
    """
    try:
        if key == 'images':
            return value if isinstance(value, bool) else None
        if key == 'context':
            n = int(value)
            return -(-n // 256) * 256 if 4096 <= n <= MAX_CONTEXT else None
        if key == 'effort':
            return value if value in EFFORTS else None
        if key == 'idle_min':
            n = float(value)
            return int(n) if 1 <= n <= 120 else None
        if key == 'max_hours':
            n = float(value)
            return int(n) if 1 <= n <= 24 else None
    except (TypeError, ValueError):
        return None
    return None


def load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            saved = json.load(f)
    except (OSError, ValueError):
        saved = {}
    if not isinstance(saved, dict):
        return dict(DEFAULTS)
    good = {k: v for k in DEFAULTS if (v := _clean_setting(k, saved.get(k))) is not None}
    return dict(DEFAULTS, **good)


SETTINGS = load_settings()
NAME = os.environ.get('LLM_SESSION', 'llm-qwen38')
PORT = int(os.environ.get('LLM_PORT', '18080'))
BIND = os.environ.get('LLM_BIND', '127.0.0.1')
HOST = BIND if BIND not in ('', '0.0.0.0', '::') else '127.0.0.1'
LOOPBACK = BIND in ('127.0.0.1', 'localhost', '::1')
IDLE_MIN = float(os.environ.get('LLM_IDLE_MIN') or SETTINGS['idle_min'])
MAX_HOURS = float(os.environ.get('LLM_MAX_HOURS') or SETTINGS['max_hours'])
MIN_BALANCE = float(os.environ.get('LLM_MIN_BALANCE', '5'))
TUNNEL_PORT = int(os.environ.get('LLM_TUNNEL_PORT', '0'))
POLL_S = float(os.environ.get('LLM_POLL_S', '15'))
HEALTH_S = min(1.0, POLL_S)
BOOT_TIMEOUT, FAIL_COOLDOWN, KEEPALIVE_S, MAX_BODY, UPSTREAM_TIMEOUT = 1500, 60, 5, 64 << 20, 3600
COLAB_CLI = 'google-colab-cli==0.8.0'
COLAB_AUTH = os.environ.get('LLM_COLAB_AUTH', 'oauth2').lower()
COLAB_CHECK_TIMEOUT = 45
GPU = os.environ.get('LLM_GPU', 'A100')  # Colab A100 40GB; --gpu also accepts T4, L4, G4, H100
# one request slot on the A100 40GB; 'fast' trades context for a bigger ubatch
LAYOUTS = {'default': {'UBATCH': '512', 'SLOTS': '1'}, 'fast': {'UBATCH': '1024', 'SLOTS': '1'}}
CONTEXTS = {'32k': 32768, '64k': 65536, '128k': 131072, '131k': 131072, '256k': 262144, '262k': 262144}
BOOT_KEYS = ('CTX', 'UBATCH', 'MMPROJ', 'SLOTS', 'DRAFT', 'DEPTH', 'WORKERS', 'EFFORT')
VM_PORT = 18080
NO_WINDOW, DETACHED, NEW_GROUP, BREAKAWAY = 0x08000000, 0x00000008, 0x00000200, 0x01000000
CHILD_FLAGS = NO_WINDOW if IS_WIN else 0
CHILD_ENV = dict(os.environ, PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
HOP = {'connection', 'keep-alive', 'proxy-connection', 'proxy-authorization', 'te', 'trailer', 'transfer-encoding', 'upgrade',
       'content-length', 'host', 'accept-encoding', 'expect', 'server', 'date'}
STEPS = (('encoder', r'image encoder fetched', tr('image encoder downloaded (0.9 GB)', '已下载图像编码器（0.9 GB）')),
         ('draft', r'draft fetched', tr('FastMTP draft downloaded (0.9 GB)', '已下载 FastMTP 草稿模型（0.9 GB）')),
         ('model', r'backbone fetched', tr('model downloaded (18 GB)', '已下载主模型（18 GB）')),
         ('build', r'llama\.cpp built', tr('llama.cpp built', 'llama.cpp 构建完成')),
         ('loaded', r'healthy', tr('model loaded onto the GPU', '模型已加载至 GPU')),
         ('warm', r'first token', tr('warmup answer done', '预热完成')))
LATER = (('loaded', tr('loading the model onto the GPU', '正在将模型加载至 GPU')),
         ('warm', tr('warming up', '正在预热')))
ECHO, TTY, COLOR = [True], [False], [False]
_log_lock = threading.Lock()
_cache = {}


def init_console():
    """Colors and in-place status lines only on a real terminal; a pipe or NO_COLOR gets plain text."""
    TTY[0] = bool(sys.stdout and sys.stdout.isatty())
    if not TTY[0] or os.environ.get('NO_COLOR') or os.environ.get('TERM') == 'dumb':
        return
    if IS_WIN:
        try:
            import ctypes
            k32, mode = ctypes.windll.kernel32, ctypes.c_uint32()
            h = k32.GetStdHandle(-11)
            if not (k32.GetConsoleMode(h, ctypes.byref(mode)) and k32.SetConsoleMode(h, mode.value | 4)):
                return
        except (AttributeError, OSError):
            return
    COLOR[0] = True


def paint(text, *styles):
    codes = {'bold': '1', 'dim': '2', 'red': '31', 'green': '32', 'cyan': '36'}
    return '\x1b[%sm%s\x1b[0m' % (';'.join(codes[s] for s in styles), text) if COLOR[0] else text


def glyph(fancy, plain):
    # the classic Windows console font lacks these symbols; Windows Terminal (WT_SESSION) has them
    utf = 'utf' in (getattr(sys.stdout, 'encoding', None) or '').lower()
    return fancy if utf and (not IS_WIN or os.environ.get('WT_SESSION')) else plain


def mmss(seconds):
    return '%d:%02d' % divmod(max(0, int(float(seconds))), 60)


def units(cu):
    if cu is None:
        return tr('cost unknown', '费用未知')
    return tr('about %s compute units', '约 %s 计算单元') % ('%.2f' % cu if cu < 1 else '%.1f' % cu)


def minutes(n):
    return '%g 分钟' % n if CHINESE else '%g minute%s' % (n, '' if n == 1 else 's')


def cli():
    """This script's command as the user would type it here, for the hints we print."""
    py = 'python3'
    if IS_WIN:
        names = [n for n in ('python3', 'python') if shutil.which(n) and 'windowsapps' not in shutil.which(n).lower()]
        py = names[0] if names else 'py -3' if shutil.which('py') else join_cmd([sys.executable])
    elif not shutil.which('python3'):
        py = join_cmd([sys.executable])
    here = os.path.normcase(os.path.abspath(os.getcwd())) == os.path.normcase(ROOT)
    return py + ' ' + ('llm.py' if here else join_cmd([os.path.join(ROOT, 'llm.py')]))


class Live:
    """The one status line under the step list: redrawn in place on a terminal, silent on a pipe."""

    def __init__(self):
        self.width, self.n = 0, 0

    def clear(self):
        if self.width:
            sys.stdout.write('\r' + ' ' * self.width + '\r')
            self.width = 0

    def put(self, parts):
        """Draws (text, styles) parts; a line wider than the terminal is cut and drawn without colors."""
        if not TTY[0]:
            return
        cols = shutil.get_terminal_size((80, 24)).columns - 1
        plain = ''.join(t for t, styles in parts)
        width = 0
        for i, ch in enumerate(plain):
            cells = 0 if unicodedata.combining(ch) else 2 if unicodedata.east_asian_width(ch) in ('F', 'W') else 1
            if width + cells > cols:
                rendered = plain[:i]
                break
            width += cells
        else:
            rendered = ''.join(paint(t, *styles) for t, styles in parts)
        self.clear()
        sys.stdout.write(rendered)
        sys.stdout.flush()
        self.width = width

    def show(self, when, text):
        spin = glyph('⣾⣽⣻⢿⡿⣟⣯⣷', '|/-\\')
        self.n += 1
        self.put([('  ', ()), ('%5s' % when, ('dim',)), ('  ', ()), (spin[self.n % len(spin)], ('cyan',)), ('  ' + text, ())])

    def line(self, text):
        self.clear()
        print(text, flush=True)


class StartError(Exception):
    pass


def split_cmd(s, win=IS_WIN):
    if os.path.exists(s):
        return [s]
    if win:
        return [t[1:-1] if t.startswith('"') else t for t in re.findall(r'"[^"]*"|\S+', s)]
    return shlex.split(s)


def join_cmd(args, win=IS_WIN):
    return subprocess.list2cmdline(args) if win else shlex.join(args)


def find_tool(name):
    if IS_WIN:
        p = os.path.join(os.environ.get('SystemRoot', r'C:\Windows'), 'System32', 'OpenSSH', name + '.exe')
        if os.path.exists(p):
            return p
    return shutil.which(name) or name


def colab_cmd():
    if os.environ.get('LLM_COLAB'):
        cmd = split_cmd(os.environ['LLM_COLAB'])
    else:
        exe = shutil.which('colab') or os.path.join(os.path.expanduser('~'), '.local', 'bin', 'colab.exe' if IS_WIN else 'colab')
        cmd = [exe]
    return cmd + ['--auth', COLAB_AUTH]


def context_value(text):
    """Tokens per request: 32K, 64K, 131K, 262K or a number from 4096 to 262144 (rounded up to 256); None otherwise."""
    t = str(text).strip().lower().replace(',', '')
    if t in CONTEXTS:
        return CONTEXTS[t]
    return -(-int(t) // 256) * 256 if t.isdigit() and 4096 <= int(t) <= 262144 else None


def short_context(n):
    return next((k.upper() for k, v in CONTEXTS.items() if v == n and k not in ('128k', '256k')), '{:,}'.format(n))


def choice():
    """Image input and context per request in effect: LLM_PROFILE or --fast presets, then LLM_IMAGES and LLM_CONTEXT, then the settings."""
    images, context = bool(SETTINGS['images']), context_value(SETTINGS['context']) or 131072
    preset = os.environ.get('LLM_PROFILE')
    if preset:
        if preset not in LAYOUTS:
            sys.exit(tr('unknown LLM_PROFILE %r (use default or fast)', '无法识别 LLM_PROFILE %r，请使用 default 或 fast') % preset)
        images, context = (True, 131072) if preset == 'default' else (False, 32768)
    if os.environ.get('LLM_IMAGES'):
        images = os.environ['LLM_IMAGES'] == '1'
    if os.environ.get('LLM_CONTEXT'):
        context = context_value(os.environ['LLM_CONTEXT'])
        if not context:
            sys.exit(tr('LLM_CONTEXT must be 4096-262144 tokens, or 32K, 64K, 131K, 262K',
                        'LLM_CONTEXT 可设为 4096–262144 个 token，或 32K、64K、131K、262K'))
    return images, context


def layout(images, context):
    return 'fast' if not images and context <= 131072 else 'default'


def describe(images, context):
    return tr('%s context · image input %s', '%s 上下文 · 图像输入%s') % (
        short_context(context), tr('on', '开启') if images else tr('off', '关闭'))


def model_efforts():
    # qwen38-max is the highest level this template accepts, which is xhigh (it has no 'max')
    return (('qwen38', str(SETTINGS['effort'])), ('qwen38-max', 'xhigh'))


def profile():
    """Boot values for the chosen images and context; CTX is the total of all request slots."""
    images, context = choice()
    lay = LAYOUTS[layout(images, context)]
    return {'CTX': str(int(lay['SLOTS']) * context), 'UBATCH': lay['UBATCH'], 'MMPROJ': '1' if images else '0', 'SLOTS': lay['SLOTS']}


COLAB = colab_cmd()


def api_key():
    if 'key' not in _cache:
        with open(KEY_FILE) as f:
            _cache['key'] = f.read().strip()
    return _cache['key']


def redact(text):
    text = re.sub(r'(Bearer\s+)\S+', r'\1***', text)
    try:
        return text.replace(api_key(), '***') if api_key() else text
    except OSError:
        return text


def log(msg, echo=None):
    msg = redact(msg)
    with _log_lock:
        try:
            if os.path.getsize(LOG) > 1000000:
                os.replace(LOG, LOG + '.1')
        except OSError:
            pass
        try:
            with open(LOG, 'a', encoding='utf-8') as f:
                f.write(time.strftime('%Y-%m-%dT%H:%M:%S ') + msg + '\n')
        except OSError:
            pass
    if ECHO[0] if echo is None else echo:
        print(msg, flush=True)


def kill_tree(pid, hard=False):
    try:
        if IS_WIN:
            subprocess.run(['taskkill', '/PID', str(pid), '/T', '/F'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=CHILD_FLAGS, timeout=30)
        else:
            os.killpg(pid, signal.SIGKILL if hard else signal.SIGTERM)
    except (OSError, subprocess.SubprocessError):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def run(cmd, timeout, input=None):
    try:
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL if input is None else subprocess.PIPE, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=CHILD_ENV, creationflags=CHILD_FLAGS, start_new_session=not IS_WIN)
    except OSError as e:
        return 127, '%s: %s' % (cmd[0], e)
    try:
        out = p.communicate(None if input is None else input.encode(), timeout=timeout)[0]
    except subprocess.TimeoutExpired:
        kill_tree(p.pid, hard=True)
        try:
            p.communicate(timeout=10)
        except (subprocess.SubprocessError, OSError, ValueError):
            pass
        return 124, 'timeout'
    return p.returncode, out.decode('utf-8', 'replace')


def colab(args, timeout=120, input=None):
    return run(COLAB + args, timeout, input)


def colab_error(rc, out):
    lines = (line.strip(' │') for line in reversed(out.splitlines()))
    detail = next((line for line in lines if line and not line.startswith(('╭', '╰'))), '')
    return redact(detail)[:300] or tr('Colab CLI exited with code %d', 'Colab CLI 退出，状态码 %d') % rc


def vmx(cmd, timeout=100):
    code = ('import subprocess\nr = subprocess.run(%s, shell=True, capture_output=True, text=True, timeout=%d)\n'
            'print(r.stdout[-20000:] + r.stderr[-4000:])\n') % (json.dumps(cmd), timeout)
    return colab(['exec', '-s', NAME, '--timeout', str(timeout + 20)], timeout + 40, code)


def parse_usage(out):
    bal = re.search(r'(?m)^Current balance: (-?\d+(?:\.\d+)?) compute units', out)
    rate = re.search(r'(?m)^Usage rate: (\d+(?:\.\d+)?)/hr', out)
    return (float(bal.group(1)) if bal else None), (float(rate.group(1)) if rate else None)


def usage():
    rc, out = colab(['usage'], COLAB_CHECK_TIMEOUT)
    return parse_usage(out) if rc == 0 else (None, None)


def session_alive(name=NAME):
    """Return None if the CLI could not verify the session list."""
    rc, out = colab(['sessions'], COLAB_CHECK_TIMEOUT)
    if rc or 'No valid default credentials found' in out:
        return None
    rows = [line for line in out.splitlines() if line.startswith('[') and ' | Hardware: ' in line]
    if rows:
        return any(line.startswith('[%s] ' % name) for line in rows)
    if 'No active sessions found on server.' in out:
        return False
    return None


def vm_timeline():
    return vmx('cat /content/res/timeline.txt 2>/dev/null; ls /content/res/READY 2>/dev/null', 40)


def _win_start(pid):
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL('kernel32', use_last_error=True)
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    h = k32.OpenProcess(0x1000, False, pid)
    if not h:
        return '?' if ctypes.get_last_error() == 5 else None
    try:
        code, times = wintypes.DWORD(), [wintypes.FILETIME() for _ in range(4)]
        if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
            return '?'
        if code.value != 259:
            return None
        if not k32.GetProcessTimes(h, *[ctypes.byref(t) for t in times]):
            return '?'
        return str(times[0].dwHighDateTime << 32 | times[0].dwLowDateTime)
    finally:
        k32.CloseHandle(h)


def proc_start(pid):
    """Start-time token of a live process ('?' if alive but unknown), None if it is gone."""
    if not pid:
        return None
    if IS_WIN:
        try:
            return _win_start(pid)
        except Exception:
            try:
                out = subprocess.run(['tasklist', '/FI', 'PID eq %d' % pid, '/NH', '/FO', 'CSV'], capture_output=True, text=True,
                                     creationflags=CHILD_FLAGS, timeout=30).stdout
            except (OSError, subprocess.SubprocessError):
                return '?'
            return '?' if '"%d"' % pid in out else None
    try:
        with open('/proc/%d/stat' % pid) as f:
            rest = f.read().rsplit(')', 1)[1].split()
        return None if rest[0] in ('Z', 'X') else rest[19]
    except FileNotFoundError:
        if os.path.isdir('/proc'):
            return None
    except (OSError, IndexError):
        return None
    try:
        os.kill(pid, 0)
    except PermissionError:
        return '?'
    except OSError:
        return None
    return '?'


def me():
    return {'pid': os.getpid(), 'start': proc_start(os.getpid())}


def alive(rec):
    if not rec or not rec.get('pid'):
        return False
    st = proc_start(int(rec['pid']))
    return st is not None and (st == '?' or rec.get('start') in (None, '?', st))


def kill_rec(rec):
    if alive(rec):
        kill_tree(int(rec['pid']))


def remove(path):
    # Windows refuses to delete a file another process has open for a moment (the watchdog reads session.json)
    for k in range(30):
        try:
            os.remove(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            time.sleep(0.1)


def _read(path):
    try:
        with open(path, 'rb') as f:
            return f.read()
    except OSError:
        return None


def read_lock():
    raw = _read(LOCK)
    if raw is None:
        return None
    try:
        return json.loads(raw)
    except ValueError:
        try:
            young = time.time() - os.path.getmtime(LOCK) < 5
        except OSError:
            return None
        return {'pid': None, 'busy': True} if young else {'pid': None}


def take_lock(info):
    """Creates the serve lock with O_EXCL; returns None when taken, else the record of the live holder."""
    os.makedirs(STATE, exist_ok=True)
    for attempt in range(5):
        try:
            fd = os.open(LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raw, held = _read(LOCK), read_lock()
            if held and (held.get('busy') or alive(held)):
                return held
            if _read(LOCK) == raw:
                try:
                    os.remove(LOCK)
                except OSError:
                    time.sleep(0.2)
            continue
        with os.fdopen(fd, 'w') as f:
            json.dump(dict(info, **me()), f)
        return None
    return read_lock() or {'pid': None, 'busy': True}


def release_lock():
    held = read_lock()
    if held and held.get('pid') == os.getpid():
        remove(LOCK)


def serve_running():
    held = read_lock()
    return held if held and held.get('port') and alive(held) else None


def load_session():
    for k in range(5):
        try:
            with open(SESSION) as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            time.sleep(0.1)
    return None


def save_session(s):
    tmp = '%s.%d.%d.tmp' % (SESSION, os.getpid(), threading.get_ident())
    with open(tmp, 'w') as f:
        json.dump(s, f, indent=1)
    for k in range(30):
        try:
            os.replace(tmp, SESSION)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(tmp, SESSION)


def cleanup_local(s):
    kill_rec(s.get('tunnel'))
    kill_rec(s.get('watchdog'))
    remove(SESSION)


def stop_cloud(s, reason):
    """Kill the tunnel, remove VM secrets and try to confirm the session stopped."""
    s = s or {'name': NAME}
    kill_rec(s.get('tunnel'))
    active = session_alive()
    if active:
        vmx('rm -rf /content/secrets; echo CLEANED', 30)
        for attempt in range(3):
            colab(['stop', '-s', NAME], 120)
            active = session_alive()
            if active is not True:
                break
            time.sleep(5)
    still = active is not False
    bal = usage()[0] if active is not None else None
    # Colab books usage minutes late, so the cost comes from the running time, not from the balance
    ran = time.time() - s['t0'] if s.get('t0') else None
    rate = _cache.get('rate') or (s or {}).get('rate')
    cu = ran / 3600 * rate if ran is not None and rate else None
    status = {True: 'STILL ACTIVE', False: 'stopped', None: 'status unknown'}[active]
    spent = ', ran %s, %s' % (mmss(ran), units(cu)) if ran is not None and cu is not None else (
        ', ran %s' % mmss(ran) if ran is not None else '')
    log('down (%s): session %s, balance %s CU%s' % (reason, status, bal, spent))
    _cache['stopped'] = (cu, ran)
    if still:
        s['stopping'] = True
        save_session(s)
    else:
        cleanup_local(s)
    return still


def vm_files():
    out = []
    for d, dirs, files in os.walk(VM_DIR):
        dirs[:] = sorted(x for x in dirs if x != '__pycache__')
        out += [os.path.relpath(os.path.join(d, f), VM_DIR).replace(os.sep, '/') for f in sorted(files) if not f.endswith('.pyc')]
    return out


def missing_vm_files():
    """Files that boot.sh, serve.sh or build.sh name but vm/ lacks; a start is refused before allocation."""
    have, refs = set(vm_files()), set()
    for f in ('boot.sh', 'serve.sh', 'build.sh'):
        try:
            with open(os.path.join(VM_DIR, f), encoding='utf-8', errors='replace') as fh:
                refs |= set(re.findall(r'(?:\$V|/content/vm)/([\w.-]+\.(?:py|sh|txt|c))\b', fh.read()))
        except OSError:
            refs.add(f)
    refs |= {'boot.sh', 'serve.sh', 'build.sh'}
    return sorted(r for r in refs if r not in have and '$' not in r)


def build_bundle(path):
    """Writes the VM tarball with LF line endings (Windows checkouts may have CRLF) and fixed file modes."""
    items = [(os.path.join(VM_DIR, f), 'vm/' + f, 0o644, None) for f in vm_files()] + [(KEY_FILE, 'secrets/key', 0o600, None)]
    if os.environ.get('HF_TOKEN'):
        items.append((None, 'secrets/hf_hdr', 0o600, ('Authorization: Bearer %s\n' % os.environ['HF_TOKEN'].strip()).encode()))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0), 0o600)
    with os.fdopen(fd, 'wb') as f, tarfile.open(fileobj=f, mode='w:gz') as tar:
        for src, arc, mode, data in items:
            if src:
                with open(src, 'rb') as fh:
                    data = fh.read().replace(b'\r\n', b'\n')
            ti = tarfile.TarInfo(arc)
            ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
            tar.addfile(ti, io.BytesIO(data))


def boot_vars():
    # EFFORT is the server-side default the chat template reads; the proxy only rewrites it for qwen38-max
    env = dict(profile(), EFFORT=str(SETTINGS['effort']))
    env.update({k: os.environ[k] for k in BOOT_KEYS if k in os.environ})
    for kv in os.environ.get('LLM_BOOT_ENV', '').split():
        k, sep, v = kv.partition('=')
        if not sep:
            raise StartError('LLM_BOOT_ENV entry without "=": ' + kv)
        env[k] = v
    for k, v in env.items():
        if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', k) or "'" in v:
            raise StartError('bad boot env %s: names must be shell words, values must not contain single quotes' % k)
    return env


def boot_env():
    return ' '.join("%s='%s'" % (k, v) for k, v in boot_vars().items())


def boot_cmd(envs):
    return ('cd /content && umask 077 && tar xzf bundle.tgz && rm -f bundle.tgz && chmod 700 secrets && chmod 600 secrets/* && '
            'mkdir -p res && (%s setsid nohup bash vm/boot.sh > res/boot.out 2>&1 < /dev/null &) && echo BOOT_STARTED' % envs)


def ssh_cmd(port, win=IS_WIN):
    proxy = join_cmd(COLAB + ['ssh', '--proxy-mode', '-s', NAME, '-i', SSH_KEY], win).replace('%', '%%')
    base = split_cmd(os.environ['LLM_SSH_CMD'], win) if os.environ.get('LLM_SSH_CMD') else [find_tool('ssh')]
    null = 'NUL' if win else '/dev/null'
    return base + ['-N', '-F', null, '-o', 'ProxyCommand=' + proxy, '-o', 'User=root', '-i', SSH_KEY, '-o', 'IdentitiesOnly=yes',
                   '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=' + null, '-o', 'LogLevel=ERROR', '-o', 'BatchMode=yes',
                   '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3', '-o', 'ExitOnForwardFailure=yes',
                   '-L', '127.0.0.1:%d:127.0.0.1:%d' % (port, VM_PORT), NAME]


def pick_port():
    for p in (range(TUNNEL_PORT, TUNNEL_PORT + 50) if TUNNEL_PORT else [0]):
        s = socket.socket()
        try:
            s.bind(('127.0.0.1', p))
            return s.getsockname()[1]
        except OSError:
            continue
        finally:
            s.close()
    raise StartError('no free local port for the tunnel')


def http_call(port, method, path, body=None, headers=None, timeout=10, host='127.0.0.1'):
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers or {})
        return conn, conn.getresponse()
    except BaseException:
        conn.close()
        raise


def tunnel_health(port, timeout=10):
    try:
        conn, r = http_call(port, 'GET', '/health', headers={'Authorization': 'Bearer ' + api_key()}, timeout=timeout)
        ok = r.status == 200 and b'ok' in r.read()
        conn.close()
        return ok
    except (OSError, http.client.HTTPException):
        return False


def spawn_detached(args, out=None):
    kw = dict(stdin=subprocess.DEVNULL, stdout=out or subprocess.DEVNULL, stderr=subprocess.STDOUT if out else subprocess.DEVNULL,
              env=CHILD_ENV)
    if not IS_WIN:
        return subprocess.Popen(args, start_new_session=True, **kw)
    try:
        return subprocess.Popen(args, creationflags=DETACHED | NEW_GROUP | NO_WINDOW | BREAKAWAY, **kw)
    except OSError:
        return subprocess.Popen(args, creationflags=DETACHED | NEW_GROUP | NO_WINDOW, **kw)


def spawn_watchdog(t0):
    # the grace lets the proxy's own hard stop (wipes secrets, logs the cost) go first; the watchdog is the backstop
    deadline = t0 + MAX_HOURS * 3600 + min(120.0, MAX_HOURS * 180)
    p = spawn_detached([sys.executable, os.path.realpath(__file__), '_watchdog', NAME, repr(t0), repr(deadline)])
    return {'pid': p.pid, 'start': proc_start(p.pid)}


def watchdog(name, t0, deadline):
    """Detached guard: stops the VM at the hard deadline, or after LLM_IDLE_MIN once the proxy process is gone."""
    poll, orphan = max(1.0, min(30.0, IDLE_MIN * 6)), None
    while os.path.exists(SESSION):
        s = load_session()
        if s is not None and (s.get('name') != name or abs(s.get('t0', 0) - t0) > 1e-3):
            return
        now, why = time.time(), None
        if now >= deadline:
            why = 'hard stop after %.2f h' % MAX_HOURS
        elif s is not None:
            orphan = None if alive(s.get('serve')) else (orphan or now)
            if orphan and now - orphan >= IDLE_MIN * 60:
                why = 'proxy gone for %.1f min' % IDLE_MIN
        if why:
            log('watchdog %s: %s, stopping the VM' % (name, why))
            kill_rec((s or {}).get('tunnel'))
            for k in range(3):
                colab(['stop', '-s', name], 120)
                active = session_alive(name)
                if active is False:
                    break
                time.sleep(5)
            log('watchdog %s: session %s' % (name, {True: 'STILL ACTIVE', False: 'stopped', None: 'status unknown'}[active]))
            return
        time.sleep(max(0.2, min(poll, deadline - now)))


def drain(p, on_create=None):
    for raw in p.stderr:
        line = raw.decode('utf-8', 'replace').strip()
        if line and not re.search(r'open failed: connect failed', line):
            log('tunnel: ' + line[-300:], echo=False)
            if on_create and re.search(r'\[colab\] Creating (runtime|session)', line):
                on_create()


class Manager:
    """VM lifecycle inside serve: start on demand, hold waiters, keep the tunnel up, stop on idle, hard cap or request."""

    def __init__(self):
        self.cond = threading.Condition()
        self.state, self.steps, self.attempt, self.errors, self.begun = 'off', [], 0, {}, 0.0
        self.allocation_deadline = None
        self.fail_until, self.fail_msg, self.stop_reason = 0.0, '', None
        self.active, self.last_activity, self.served = 0, time.time(), 0
        self.tunnel, self.port, self.tunnel_ok, self.repairing = None, None, False, False
        self.sess, self.closing, self.last_retry = None, False, 0.0
        self.tlock, self.no_tunnel, self.last_stop = threading.Lock(), False, None

    def ready(self):
        return self.state == 'ready' and self.tunnel_ok

    def enter(self):
        with self.cond:
            if self.ready():
                self.active += 1
                return True
        return False

    def leave(self, served=1):
        with self.cond:
            self.active -= 1
            self.served += served
            self.last_activity = time.time()

    def acquire(self, on_tick=None, every=KEEPALIVE_S):
        """Waits until the VM serves requests and counts the caller as active; returns None or an error message."""
        t0 = time.time()
        tick, mine = t0 + every, None
        while True:
            with self.cond:
                if self.ready():
                    self.active += 1
                    return None
                if mine is not None and mine in self.errors:
                    return self.errors[mine]
                if mine is None and self.state in ('off', 'stopping') and time.time() < self.fail_until:
                    return self.fail_msg
                if self.state == 'off':
                    if self.closing:
                        return 'proxy is shutting down'
                    self._begin(True)
                if self.state == 'starting':
                    mine = self.attempt
                self.cond.wait(max(0.05, tick - time.time()))
            if time.time() >= tick:
                tick += every
                if on_tick:
                    on_tick(int(time.time() - t0))

    def wait_off(self, on_tick=None, limit=900, every=KEEPALIVE_S):
        t0 = time.time()
        tick = t0 + every
        while time.time() - t0 < limit:
            with self.cond:
                if self.state == 'off':
                    return os.path.exists(SESSION)
                self.cond.wait(max(0.05, tick - time.time()))
            if time.time() >= tick:
                tick += every
                if on_tick:
                    on_tick(int(time.time() - t0))
        return True

    def adopt(self):
        with self.cond:
            if self.state == 'off':
                self._begin(False)

    def _begin(self, new):
        self.attempt += 1
        self.allocation_deadline = None
        self.state, self.steps, self.stop_reason, self.no_tunnel, self.begun = 'starting', [], None, False, time.time()
        threading.Thread(target=self._run_start, args=(self.attempt, new), daemon=True).start()

    def _check_stop(self):
        if self.stop_reason:
            raise StartError(tr('start cancelled (%s)', '启动已取消（%s）') % self.stop_reason)

    def _run_start(self, attempt, new):
        try:
            ok, err = self._start(new), None
        except StartError as e:
            ok, err = False, str(e)
        except Exception as e:
            ok, err = False, tr('internal error: %r', '内部错误。%r') % e
        with self.cond:
            if ok and not self.stop_reason:
                self.state, self.tunnel_ok, self.last_activity = 'ready', True, time.time()
                self.cond.notify_all()
                return
            if ok:
                err = tr('start cancelled (%s)', '启动已取消（%s）') % self.stop_reason
            if err is None:
                self.state = 'off'
                self.cond.notify_all()
                return
            self.errors[attempt], self.fail_msg, self.fail_until = err, err, time.time() + FAIL_COOLDOWN
            needs_stop = self.sess is not None or os.path.exists(SESSION)
            self.state = 'stopping' if needs_stop else 'off'
            self.cond.notify_all()
        log('start failed: ' + err)
        if needs_stop:
            self._stop('start failed')

    def request_stop(self, reason, only_idle=False):
        with self.cond:
            if only_idle and not (self.state == 'ready' and self.active == 0 and
                                  time.time() - self.last_activity > IDLE_MIN * 60):
                return
            if self.state == 'starting':
                self.stop_reason = reason
                return
            if self.state == 'stopping' or (self.state == 'off' and not os.path.exists(SESSION)):
                return
            self.state = 'stopping'
            self.cond.notify_all()
        log('stopping the VM (%s)' % reason)
        threading.Thread(target=self._stop, args=(reason,), daemon=True).start()

    def _stop(self, reason):
        with self.tlock:
            self.no_tunnel = True
            self._kill_tunnel()
        try:
            stop_cloud(load_session(), reason)
            cu, ran = _cache.get('stopped', (None, None))
            self.last_stop = {'reason': reason, 'cu': cu, 'ran': ran, 'at': time.time()}
        except Exception as e:
            log('stop failed: %r' % e)
        with self.cond:
            self.state, self.tunnel_ok, self.sess = 'off', False, None
            self.cond.notify_all()

    def _stage(self, s, key, t0):
        s['stages'][key] = round(time.time() - t0, 1)
        save_session(s)

    def activity(self):
        """What the start is doing now, derived from the steps done so far."""
        done = {key for key, at, label in self.steps}
        if 'allocated' not in done:
            deadline = self.allocation_deadline
            if deadline is None:
                return tr('checking Colab session and balance', '正在检查 Colab 会话与余额')
            return tr('allocating a %s GPU (%s left)', '正在分配 %s GPU（剩余 %s）') % (
                GPU, mmss(math.ceil(deadline - time.monotonic())))
        if 'uploaded' not in done:
            return tr('uploading the boot files', '正在上传启动文件')
        todo = [w for k, w in (('model', tr('downloading the model', '正在下载模型')),
                              ('build', tr('building llama.cpp', '正在构建 llama.cpp'))) if k not in done]
        rest = [w for k, w in LATER if k not in done]
        todo = [] if len(rest) < len(LATER) else todo
        return tr(' and ', ' · ').join(todo) if todo else rest[0] if rest else tr('opening the endpoint', '正在开放端点')

    def _start(self, new):
        s = load_session()
        active = session_alive()
        if active is None:
            raise StartError(tr('Cannot verify Colab sessions. Check the connection and run colab sessions.',
                                '无法查询 Colab 会话。请检查网络并运行 colab sessions。'))
        if active:
            log('session %s is running, adopting it' % NAME)
            s = s or {'name': NAME, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 't0': time.time(), 'stages': {}}
            s.pop('stopping', None)
            s['serve'] = me()
            self.sess = s
            if not alive(s.get('watchdog')):
                s['watchdog'] = spawn_watchdog(s['t0'])
            save_session(s)
            self.steps += [('allocated', time.time(), None), ('uploaded', time.time(), None)]
            self._await_ready(s, adopted=True)
        elif not new:
            if s:
                cleanup_local(s)
                log('cleaned up state of the stopped session %s' % NAME)
            return False
        else:
            if s:
                cleanup_local(s)
            s = self._launch()
            self._await_ready(s, adopted=False)
        return True

    def _launch(self):
        timeout = number(os.environ.get('LLM_ALLOC_TIMEOUT', '180'), 1, 600)
        if timeout is None:
            raise StartError(tr('LLM_ALLOC_TIMEOUT must be between 1 and 600 seconds', 'LLM_ALLOC_TIMEOUT 必须在 1 到 600 秒之间'))
        envs = boot_env()
        try:
            missing = missing_vm_files()
        except OSError as e:
            raise StartError(tr('cannot read vm/ (LLM_VM_DIR %s): %s', '无法读取 VM 目录（LLM_VM_DIR %s）。%s') % (VM_DIR, e))
        if missing:
            raise StartError(tr('vm/ is incomplete, missing: ', 'VM 目录缺少文件。') + ', '.join(missing))
        for p in (KEY_FILE, SSH_KEY):
            if not os.path.exists(p):
                raise StartError(tr('missing %s; run: %s setup', '找不到 %s。请运行 %s setup。') % (p, cli()))
        bal, rate = usage()
        _cache['rate'] = rate
        if bal is None:
            raise StartError(tr('The Colab CLI cannot read your balance. Run %s setup to check authentication.',
                                'Colab CLI 无法读取余额。请运行 %s setup 检查登录状态。') % cli())
        if bal < MIN_BALANCE:
            raise StartError(tr('Colab balance %.2f compute units is below LLM_MIN_BALANCE %.0f',
                                'Colab 余额 %.2f 计算单元，低于 LLM_MIN_BALANCE（%.0f）') % (bal, MIN_BALANCE))
        self._check_stop()
        t0 = time.time()
        s = {'name': NAME, 'started': time.strftime('%Y-%m-%dT%H:%M:%S'), 'balance_start': bal, 't0': t0, 'stages': {}, 'serve': me(),
             'choice': list(choice()), 'rate': rate}
        save_session(s)
        s['watchdog'] = spawn_watchdog(t0)
        save_session(s)
        self.sess = s
        log('up: %s, balance %.2f CU, hard stop after %.1f h, idle stop after %.1f min' % (describe(*choice()), bal, MAX_HOURS, IDLE_MIN))
        # The Colab CLI retries transient failures using the same assignment ID.
        self.allocation_deadline = time.monotonic() + timeout
        rc, out = colab(['new', '-s', NAME, '--gpu', GPU], timeout)
        self._check_stop()
        if rc == 124:
            raise StartError(tr('%s allocation timed out after %g s (LLM_ALLOC_TIMEOUT)',
                                '等待 %s 分配超过 %g 秒（LLM_ALLOC_TIMEOUT）') % (GPU, timeout))
        if rc or 'READY' not in out:
            raise StartError(tr('no %s GPU from Colab. ', 'Colab %s 分配失败。') % GPU + colab_error(rc, out))
        self._stage(s, 'allocated', t0)
        log('%s allocated after %.0f s' % (GPU, s['stages']['allocated']))
        self.steps.append(('allocated', time.time(), tr('%s GPU allocated', '%s GPU 分配完成') % GPU))
        bundle = os.path.join(STATE, 'bundle.tgz')
        try:
            build_bundle(bundle)
            rc, out = colab(['upload', '-s', NAME, bundle, '/content/bundle.tgz'], 120)
        finally:
            try:
                os.remove(bundle)
            except OSError:
                pass
        if rc != 0 or 'Upload failed' in out:
            raise StartError(tr('bundle upload failed: ', '启动文件上传失败。') + colab_error(rc, out))
        self._check_stop()
        rc, out = vmx(boot_cmd(envs), 60)
        if 'BOOT_STARTED' not in out:
            raise StartError(tr('boot start failed: ', 'VM 启动命令失败。') + colab_error(rc, out))
        self._stage(s, 'boot_started', t0)
        self.steps.append(('uploaded', time.time(), None))
        log('boot started on the GPU VM after %.0f s; ready in about 4 minutes' % s['stages']['boot_started'])
        return s

    def _await_ready(self, s, adopted):
        """Ready when /health answers through the tunnel: the VM opens port 18080 only after the warmup, so the tunnel can open at once."""
        t0, seen, fails, spawns, next_tl, box = time.time(), 0, 0, 0, time.time(), None
        base = s.get('t0', t0) + s.get('stages', {}).get('boot_started', 0)
        kill_rec(s.get('tunnel'))
        while time.time() - t0 < BOOT_TIMEOUT:
            # a timeline read can take a minute while the VM builds, so it runs beside the health check
            if box is None and time.time() >= next_tl:
                next_tl, box = time.time() + POLL_S, []
                threading.Thread(target=lambda b=box: b.append(vm_timeline()), daemon=True).start()
            if box:
                (rc, out), box = box[0], None
                if rc != 0:
                    log('vm timeline read failed (rc %d)' % rc, echo=False)
                lines = [l for l in out.splitlines() if re.match(r'^\d+s ', l)]
                if adopted and rc == 0 and not lines:
                    raise StartError(tr('running session %s has no boot timeline', '会话 %s 正在运行，但缺少启动日志') % NAME)
                adopted, fails = False, (0 if rc == 0 else fails + 1)
                if fails >= 5 and session_alive() is False:
                    raise StartError(tr('the VM disappeared during boot', 'VM 在启动时退出了'))
                seen = self._take(lines, seen, base)
                bad = [l for l in lines if re.search(r'FAILED|died|GUARD', l)]
                if bad:
                    raise StartError(tr('boot failed on VM: ', 'VM 启动失败。') + bad[0])
            if self.tunnel is None or self.tunnel.poll() is not None:
                # never respawn the bridge for a session colab no longer lists: proxy-mode would create a new one
                if spawns and (spawns >= 5 or not session_alive()):
                    raise StartError(tr('tunnel kept failing or the VM disappeared during boot',
                                        '启动时 SSH 隧道反复失败，或无法确认 VM 仍在运行'))
                self._kill_tunnel()
                self._spawn_tunnel(s)
                spawns += 1
            elif tunnel_health(self.port, timeout=5):
                rc, out = vm_timeline()
                self._take([l for l in out.splitlines() if re.match(r'^\d+s ', l)], seen, base)
                self._stage(s, 'endpoint_ready', s.get('t0', t0))
                log('READY after %.0f s (stages %s)' % (time.time() - s.get('t0', t0), s['stages']))
                return
            self._check_stop()
            time.sleep(HEALTH_S)
        raise StartError(tr('boot did not finish in %d min', 'VM 启动超过 %d 分钟') % (BOOT_TIMEOUT // 60))

    def _take(self, lines, seen, base):
        """Logs the new timeline lines and records the known ones as steps, timed by the VM clock."""
        for l in lines[seen:]:
            log('  vm ' + l)
            m = re.match(r'^(\d+)s \S+ (.*)$', l)
            for key, rx, label in STEPS if m else ():
                if re.match(rx, m.group(2)):
                    self.steps.append((key, min(base + int(m.group(1)), time.time()), label))
        return max(seen, len(lines))

    def _spawn_tunnel(self, s):
        port = pick_port()
        with self.tlock:
            # a ProxyCommand started after colab stop would auto-create a fresh session, so never spawn during a stop
            if self.no_tunnel:
                raise StartError('stop in progress')
            try:
                p = subprocess.Popen(ssh_cmd(port), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                     env=CHILD_ENV, creationflags=CHILD_FLAGS, start_new_session=not IS_WIN)
            except OSError as e:
                raise StartError('cannot run ssh: %s' % e)
            self.tunnel, self.port = p, port
        threading.Thread(target=drain, args=(p, self._auto_created), daemon=True).start()
        s['tunnel'] = {'pid': p.pid, 'start': proc_start(p.pid), 'port': port}
        save_session(s)

    def _auto_created(self):
        log('ALERT: colab ssh --proxy-mode created a new session %s because it did not exist; stopping it' % NAME)
        threading.Thread(target=colab, args=(['stop', '-s', NAME], 120), daemon=True).start()
        self.request_stop('tunnel created a session')

    def _kill_tunnel(self):
        p, self.tunnel = self.tunnel, None
        if p and p.poll() is None:
            kill_tree(p.pid)
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                kill_tree(p.pid, hard=True)

    def _tunnel_up(self, s):
        self._spawn_tunnel(s)
        t1 = time.time()
        while time.time() - t1 < 60:
            if tunnel_health(self.port):
                return True
            if self.tunnel is None or self.tunnel.poll() is not None:
                break
            self._check_stop()
            time.sleep(1)
        self._kill_tunnel()
        return False

    def _repair(self):
        try:
            log('tunnel exited, checking the session')
            s = self.sess or load_session() or {'name': NAME}
            active = session_alive()
            reason = 'session gone' if active is False else 'cannot verify the session'
            if active:
                reason = 'tunnel failed 3 times'
                for attempt in range(3):
                    if self.state != 'ready':
                        return
                    if self._tunnel_up(s):
                        with self.cond:
                            self.tunnel_ok = True
                            self.cond.notify_all()
                        log('tunnel restored')
                        return
            log('gpu vm unreachable (%s)' % reason)
            self.request_stop(reason)
        except Exception as e:
            log('tunnel repair failed: %r' % e)
            self.request_stop('tunnel repair failed')
        finally:
            self.repairing = False

    def tunnel_failed(self):
        """Called after an upstream connect error; returns True once a dead tunnel has been replaced."""
        p = self.tunnel
        if p is None or p.poll() is None:
            return False
        self._start_repair()
        t0 = time.time()
        with self.cond:
            while self.state == 'ready' and not self.tunnel_ok and time.time() - t0 < 90:
                self.cond.wait(1)
            return self.ready()

    def _start_repair(self):
        with self.cond:
            if self.state != 'ready' or self.repairing:
                return
            self.repairing, self.tunnel_ok = True, False
        threading.Thread(target=self._repair, daemon=True).start()

    def monitor(self):
        while True:
            time.sleep(0.5)
            now = time.time()
            with self.cond:
                st, s, p = self.state, self.sess, self.tunnel
            if st in ('starting', 'ready') and s and now > s.get('t0', now) + MAX_HOURS * 3600:
                self.request_stop('hard stop after %.2f h' % MAX_HOURS)
            elif st == 'ready':
                self.request_stop('idle %.1f min' % IDLE_MIN, only_idle=True)
                if p is not None and p.poll() is not None:
                    self._start_repair()
            elif st == 'off' and os.path.exists(SESSION) and now - self.last_retry > 60:
                self.last_retry = now
                self.request_stop('retrying the stop')

    def shutdown(self):
        with self.cond:
            self.closing = True
            busy = self.state != 'off' or os.path.exists(SESSION)
        if busy:
            log('proxy exiting: stopping the VM first (Ctrl+C again leaves it to the watchdog)')
            self.request_stop('proxy exit')
            self.wait_off()

    def status(self):
        with self.cond:
            s = self.sess or {}
            state = 'ready (tunnel reconnecting)' if self.state == 'ready' and not self.tunnel_ok else self.state
            ran = time.time() - s['t0'] if s.get('t0') and self.state != 'off' else None
            return {'state': state, 'stage': self.activity() if self.state == 'starting' else '', 'session': NAME, 'active': self.active,
                    'served': self.served, 'ran': ran,
                    'cu': ran / 3600 * _cache['rate'] if ran is not None and _cache.get('rate') else None,
                    'last_stop': self.last_stop, 'idle_s': round(time.time() - self.last_activity), 'idle_stop_min': IDLE_MIN, 'max_hours': MAX_HOURS,
                    'started': s.get('started'), 'stages': s.get('stages'), 'last_error': self.fail_msg or None, 'pid': os.getpid()}


def with_effort(body):
    """The model name qwen38-max means the top reasoning effort for clients that cannot send reasoning_effort."""
    try:
        req = json.loads(body)
    except ValueError:
        return body
    if not isinstance(req, dict) or req.get('reasoning_effort') is not None:
        return body
    effort = dict(model_efforts()).get(req.get('model'))
    if effort is None or effort == SETTINGS['effort']:
        return body
    req['reasoning_effort'] = effort
    return json.dumps(req).encode()


def error_obj(code, msg, kind='unavailable_error'):
    return {'error': {'code': code, 'message': msg, 'type': kind}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 900
    disable_nagle_algorithm = True
    server_version, sys_version = 'llm-proxy', ''

    def setup(self):
        self.request.settimeout(30)
        BaseHTTPRequestHandler.setup(self)

    def log_message(self, *args):
        pass

    def chunk(self, data):
        self.wfile.write(b'%x\r\n%s\r\n' % (len(data), data))

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def start_chunked(self, ctype):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

    def fail(self, code, msg, sse=False, obj=None):
        obj = obj or error_obj(code, msg)
        if not sse:
            return self.send_json(code, obj)
        try:
            self.chunk(b'data: ' + json.dumps(obj).encode() + b'\n\n')
            self.wfile.write(b'0\r\n\r\n')
        except OSError:
            pass
        self.close_connection = True

    def authed(self):
        got = self.headers.get('Authorization', '').encode()
        if hmac.compare_digest(got, ('Bearer ' + api_key()).encode()):
            return True
        self.send_json(401, error_obj(401, 'Invalid API Key', 'authentication_error'))
        return False

    def read_body(self):
        try:
            if 'chunked' in self.headers.get('Transfer-Encoding', '').lower():
                parts, total = [], 0
                while True:
                    n = int(self.rfile.readline(1024).split(b';')[0].strip(), 16)
                    if n == 0:
                        while self.rfile.readline(1024) not in (b'\r\n', b'\n', b''):
                            pass
                        return b''.join(parts)
                    total += n
                    if total > MAX_BODY:
                        break
                    parts.append(self.rfile.read(n))
                    self.rfile.readline(8)
            else:
                n = int(self.headers.get('Content-Length') or 0)
                if n <= MAX_BODY:
                    return self.rfile.read(n) if n > 0 else b''
            self.close_connection = True
            self.fail(413, 'request body too large', obj=error_obj(413, 'request body too large', 'invalid_request_error'))
        except ValueError:
            self.close_connection = True
            self.fail(400, 'bad request body', obj=error_obj(400, 'bad request body', 'invalid_request_error'))
        return None

    def do_GET(self):
        self.route(None)

    def do_POST(self):
        body = self.read_body()
        if body is not None:
            self.route(body)

    def host_ok(self):
        # on loopback, only local host names: a web page that rebinds its DNS name to 127.0.0.1 cannot reach the endpoint
        host = (self.headers.get('Host') or '').lower()
        name = host.split(']')[0] + ']' if host.startswith('[') else host.rsplit(':', 1)[0]
        return not LOOPBACK or name in ('', '127.0.0.1', 'localhost', '[::1]')

    def models(self):
        info = profile()
        return {'object': 'list', 'data': [{'id': m, 'object': 'model', 'owned_by': 'llm.py', 'created': 0, 'reasoning_effort': e,
                                            'context_length': int(info['CTX']) // max(1, int(info['SLOTS'])),
                                            'image_input': info['MMPROJ'] == '1'} for m, e in model_efforts()]}

    def route(self, body):
        mgr, path = self.server.mgr, self.path.split('?')[0]
        if not self.host_ok():
            return self.fail(403, 'unexpected Host header', obj=error_obj(403, 'unexpected Host header', 'permission_error'))
        if path.startswith('/_llm/'):
            return self.control(path, body)
        if path == '/v1/models' and body is None:
            if self.authed():
                self.send_json(200, self.models())
            return
        if body and path == '/v1/chat/completions':
            body = with_effort(body)
        if body is not None and path.startswith('/v1/'):
            if self.authed():
                t0 = time.time()
                self.held(body)
                log('%s %s done in %.1f s' % (self.command, path, time.time() - t0), echo=False)
            return
        if body is None and mgr.ready():
            return self.forward(None)
        if body is not None and mgr.enter():
            try:
                return self.forward(body)
            finally:
                mgr.leave()
        if path in ('/health', '/v1/health'):
            return self.send_json(503, dict(error_obj(503, 'gpu vm %s' % mgr.state), status=mgr.state))
        self.fail(503, 'gpu vm %s; a POST to /v1/... starts it' % mgr.state)

    def held(self, body):
        mgr = self.server.mgr
        if mgr.enter():
            try:
                return self.forward(body)
            finally:
                mgr.leave()
        stream = False
        try:
            stream = bool(json.loads(body).get('stream')) if body else False
        except (ValueError, AttributeError):
            pass
        if not stream:
            err = mgr.acquire()
            if err:
                return self.fail(503, err)
        else:
            self.start_chunked('text/event-stream')
            tick = lambda n: self.chunk(b': starting gpu vm (%d s)\n\n' % n)
            try:
                tick(0)
                err = mgr.acquire(tick)
            except OSError:
                self.close_connection = True
                return
            if err:
                return self.fail(503, err, sse=True)
        try:
            self.forward(body, sse=stream)
        finally:
            mgr.leave()

    def forward(self, body, sse=False):
        """Sends the request through the tunnel and pipes the answer back; sse means 200 and SSE headers were already sent."""
        mgr = self.server.mgr
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        for attempt in range(2):
            try:
                conn, resp = http_call(mgr.port, self.command, self.path, body, headers, UPSTREAM_TIMEOUT)
                break
            except (OSError, http.client.HTTPException) as e:
                if attempt == 0 and mgr.tunnel_failed():
                    continue
                return self.fail(502, 'upstream unreachable (%s)' % e.__class__.__name__, sse)
        try:
            if sse:
                if resp.status != 200:
                    raw = resp.read()
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        obj = None
                    if not isinstance(obj, dict) or 'error' not in obj:
                        obj = error_obj(resp.status, raw.decode('utf-8', 'replace')[:500], 'upstream_error')
                    return self.fail(resp.status, '', True, obj)
                self.pipe(resp, True)
                return
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            n = resp.getheader('Content-Length')
            if n is not None and not resp.chunked:
                self.send_header('Content-Length', n)
                self.end_headers()
                self.pipe(resp, False)
            else:
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                self.pipe(resp, True)
        except (OSError, http.client.HTTPException):
            self.close_connection = True
        finally:
            conn.close()

    def pipe(self, resp, chunked):
        while True:
            data = resp.read1(65536) if chunked else resp.read(65536)
            if not data:
                break
            if chunked:
                self.chunk(data)
            else:
                self.wfile.write(data)
        if chunked:
            self.wfile.write(b'0\r\n\r\n')

    def control(self, path, body):
        if not self.authed():
            return
        mgr = self.server.mgr
        if path == '/_llm/status':
            return self.send_json(200, mgr.status())
        if path not in ('/_llm/up', '/_llm/down') or body is None:
            return self.fail(404, 'unknown control request', obj=error_obj(404, 'unknown control request', 'not_found_error'))
        self.start_chunked('text/plain; charset=utf-8')
        say = lambda text: self.chunk((text + '\n').encode())
        try:
            if path == '/_llm/up':
                # protocol for cmd_up: "step SECONDS LABEL", "wait SECONDS ACTIVITY", then "READY SECONDS" or "FAILED MESSAGE"
                with mgr.cond:
                    joined = mgr.state == 'starting'
                    t0, sent = (mgr.begun if joined else time.time()), [0 if joined else len(mgr.steps)]

                def steps():
                    done = mgr.steps
                    sent[0] = 0 if sent[0] > len(done) else sent[0]
                    for key, at, label in done[sent[0]:]:
                        if label:
                            say('step %d %s' % (max(0, at - t0), label))
                    sent[0] = len(done)

                def tick(n):
                    steps()
                    say('wait %d %s' % (n, mgr.activity()))
                err = mgr.acquire(tick, every=1)
                if not err:
                    mgr.leave(served=0)
                    steps()
                say('FAILED ' + err if err else 'READY %d' % (time.time() - t0))
                self.wfile.write(b'0\r\n\r\n')
                return
            try:
                opts = json.loads(body or b'{}')
            except ValueError:
                opts = {}
            _cache.pop('stopped', None)
            mgr.request_stop('down')
            still = mgr.wait_off(lambda n: say(tr('wait %d stopping the GPU', 'wait %d 正在停止 GPU') % n), every=1)
            cu, ran = _cache.pop('stopped', (None, None))
            say('STILL' if still else 'STOPPED %s %s' % (cu, ran))
            self.wfile.write(b'0\r\n\r\n')
            if opts.get('exit'):
                self.close_connection = True
                threading.Thread(target=self.server.shutdown, daemon=True).start()
        except OSError:
            self.close_connection = True


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not IS_WIN

    def server_bind(self):
        if IS_WIN:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        e = sys.exc_info()[1]
        if not isinstance(e, (OSError, http.client.HTTPException)):
            log('handler error: %r' % e, echo=False)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def serve(detached=False):
    ECHO[0] = not detached
    if not os.path.exists(KEY_FILE):
        sys.exit(tr('missing %s; run: %s setup', '找不到 %s。请运行 %s setup。') % (KEY_FILE, cli()))
    profile()
    held = take_lock({'port': PORT, 'detached': detached, 'choice': list(choice())})
    if held:
        sys.exit(tr('llm.py serve is already running (pid %s, port %s)', 'llm.py serve 正在运行（PID %s，端口 %s）')
                 % (held.get('pid'), held.get('port')))
    try:
        srv = Server((BIND, PORT), Handler)
    except OSError as e:
        release_lock()
        sys.exit(tr('cannot serve on %s:%d: %s (another program on this port? set LLM_PORT)',
                    '无法在 %s:%d 启动端点。%s。端口冲突时可设置 LLM_PORT。') % (BIND, PORT, e))
    srv.mgr = Manager()
    for sig in ('SIGTERM', 'SIGBREAK', 'SIGHUP'):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _interrupt)
    if os.path.exists(SESSION):
        srv.mgr.adopt()
    threading.Thread(target=srv.mgr.monitor, daemon=True).start()
    log('serve: http://%s:%d/v1, %s, session %s (idle stop %.1f min, hard stop %.1f h)'
        % (HOST, PORT, describe(*choice()), NAME, IDLE_MIN, MAX_HOURS))
    try:
        srv.serve_forever(0.5)
    except KeyboardInterrupt:
        log('serve: interrupted')
    finally:
        srv.server_close()
        try:
            srv.mgr.shutdown()
        except KeyboardInterrupt:
            log('serve: second interrupt, leaving the VM to the watchdog')
        release_lock()
        log('serve: exit')


def control_call(port, path, body, timeout):
    data = None if body is None else json.dumps(body).encode()
    return http_call(port, 'GET' if body is None else 'POST', path, data,
                     {'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'}, timeout, HOST)


def follow(resp, header=None):
    """Draws a start or stop stream: finished steps as lines, the current one as a live line; returns the final word and its rest."""
    live = Live()
    for raw in resp:
        kind, _, rest = raw.decode('utf-8', 'replace').strip().partition(' ')
        if kind in ('step', 'wait'):
            if header:
                print(header + '\n', flush=True)
                header = None
            when, _, text = rest.partition(' ')
            if kind == 'step':
                live.line('  %s  %s  %s' % (paint('%5s' % mmss(when), 'dim'), paint(glyph('✓', '+'), 'green'), text))
            else:
                live.show(mmss(when), text)
        elif kind:
            live.clear()
            return kind, rest
    live.clear()
    return '', ''


def confirm(question):
    if os.environ.get('LLM_YES') == '1':
        return True
    if not (sys.stdin and sys.stdin.isatty()):
        return False
    try:
        answer = input(question + tr(' [Y/n] ', ' [Y/n，或 是/否] ')).strip().lower()
        return answer == '' or yes_no(answer) is True
    except EOFError:
        return False


def effort_value(text):
    """A reasoning effort the Qwen3.8 chat template accepts: low, medium or xhigh; None otherwise.

    The template raises for anything else, so 'high' and 'max' are not allowed here even though
    other models use them. xhigh is this template's highest level.
    """
    t = str(text).strip().lower()
    return t if t in EFFORTS else None


def number(text, low, high):
    try:
        v = float(text)
    except ValueError:
        return None
    return (int(v) if v == int(v) else v) if low <= v <= high else None


def pick(label, hint, default, parse, options=()):
    """One row of the settings form, with options listed above it; asks again until the answer is valid."""
    for i, (key, text) in enumerate(options):
        print('  %s%s  %s' % (paint('%-12s' % (label if i == 0 else ''), 'bold'), paint(key, 'cyan'), text))
    row = '  %s%s%s %s ' % (paint('%-12s' % ('' if options else label), 'bold'), paint('%-30s' % hint, 'dim'),
                            paint('%6s' % ('[%s]' % default), 'cyan'), paint(glyph('›', '>'), 'cyan'))
    while True:
        try:
            text = input(row).strip().lower()
        except EOFError:
            text = ''
        value = parse(text or str(default))
        if value is not None:
            return value
        print('  %s%s' % (' ' * 12, paint(tr('not valid, try again', '输入无效，请重试'), 'red')))


def yes_no(text):
    return {'y': True, 'yes': True, '是': True, 'n': False, 'no': False, '否': False}.get(text)


def speed_note(images, context):
    """Which memory layout the pair picks and what that trades off; no benchmark numbers are claimed."""
    note = tr('%s context per request', '每请求 %s 上下文') % short_context(context)
    if context > 131072:
        # 131072 costs ~8 GiB of KV, 262144 ~16 GiB, on top of 16.7 GiB of weights: it fits, but barely
        return note + tr(' · about 16 GB of KV cache: fits the 40 GB card, but little room is left',
                         ' · KV cache 约 16 GB，40 GB 显存能放下但余量很小')
    if not images:
        return note + tr(' · text only, the fast layout', ' · 纯文本，使用快速布局')
    return note + tr(' · image input needs the projector in VRAM', ' · 图像输入需额外加载视觉投影器')


def settings_summary():
    return ' · '.join((describe(*choice()), tr('effort %s', '推理强度 %s') % SETTINGS['effort'],
                       tr('idle stop %g min', '空闲 %g 分钟停止') % IDLE_MIN, tr('hard stop %g h', '最长 %g 小时') % MAX_HOURS))


def choose_settings(force=False):
    """On a terminal: the first start asks for each default, later starts show them and Enter keeps them; agents and pipes skip this."""
    global IDLE_MIN, MAX_HOURS
    if not (sys.stdin and sys.stdin.isatty()) or os.environ.get('LLM_YES') == '1':
        return
    if os.path.exists(SETTINGS_FILE) and not force:
        print('%s  %s' % (paint(tr('Settings', '设置'), 'bold'), settings_summary()))
        try:
            answer = input('%s%s %s ' % (' ' * 10, paint(tr('Enter starts, c changes them', '回车启动，输入 c 修改'), 'dim'),
                                         paint(glyph('›', '>'), 'cyan')))
        except EOFError:
            answer = ''
        print()
        if answer.strip().lower() not in ('c', 'change', '修改'):
            return
    print('%s  %s\n' % (paint(tr('Settings', '设置'), 'bold'), paint(tr('Enter keeps the value in brackets', '回车保留方括号中的值'), 'dim')))
    old, new = SETTINGS, dict(SETTINGS)
    new['images'] = pick(tr('Images', '图像'), tr('image input, y or n', '开启图像输入？是/否'), 'y' if old['images'] else 'n', yes_no)
    new['context'] = pick(tr('Context', '上下文'), tr('32K, 64K, 131K or 262K', '32K、64K、131K 或 262K'),
                          short_context(context_value(old['context']) or 131072), context_value)
    print('  %s%s' % (' ' * 12, paint(speed_note(new['images'], new['context']), 'dim')))
    new['effort'] = pick(tr('Effort', '推理强度'), tr('qwen38: low, medium, xhigh', 'qwen38 可用 low、medium、xhigh'),
                         old['effort'], effort_value)
    new['idle_min'] = pick(tr('Idle stop', '空闲停止'), tr('minutes, 1-120', '分钟数，1–120'), old['idle_min'], lambda t: number(t, 1, 120))
    new['max_hours'] = pick(tr('Hard stop', '最长运行'), tr('hours, 1-24', '小时数，1–24'), old['max_hours'], lambda t: number(t, 1, 24))
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(new, f, indent=2)
    SETTINGS.update(new)
    IDLE_MIN = float(os.environ.get('LLM_IDLE_MIN') or new['idle_min'])
    MAX_HOURS = float(os.environ.get('LLM_MAX_HOURS') or new['max_hours'])
    print('\n  %s %s%s\n' % (paint(glyph('✓', '+'), 'green'), tr('Saved', '已保存'),
                             paint(tr(' · change them later: %s settings', ' · 用 %s settings 修改') % cli(), 'dim')))


def watch(port):
    """Live view until Ctrl+C: one status line with the idle countdown, plus a line for each start and stop."""
    if not TTY[0]:
        return
    print(paint(tr('\n  Ctrl+C closes this view; the endpoint keeps running.\n',
                   '\n  按 Ctrl+C 退出状态界面。端点继续在后台运行。\n'), 'dim'))
    live, prev, dots = Live(), None, (glyph('●', '*'), glyph('◌', '~'), glyph('○', 'o'))
    try:
        while True:
            try:
                conn, r = control_call(port, '/_llm/status', None, 5)
                st = json.loads(r.read())
                conn.close()
            except (OSError, ValueError, http.client.HTTPException):
                live.line('  %s  %s' % (paint(time.strftime('%H:%M'), 'dim'), tr('the endpoint has stopped', '端点已停止')))
                return
            state = 'ready' if st['state'].startswith('ready') else st['state']
            if prev and state != prev:
                live.line('  %s  %s' % (paint(time.strftime('%H:%M'), 'dim'), watch_event(prev, state, st)))
            prev = state
            spent = tr('ran %s · %s', '已运行 %s · %s') % (mmss(st['ran']), units(st['cu'])) if st.get('ran') is not None else ''
            if state == 'ready':
                left = min(st['idle_stop_min'] * 60 - st['idle_s'], st['max_hours'] * 3600 - (st['ran'] or 0))
                if st['active']:
                    doing = tr('answering %d request%s', '正在处理 %d 个请求%s') % (
                        st['active'], '' if CHINESE or st['active'] == 1 else 's')
                else:
                    doing = tr('idle %s · stops in %s', '已空闲 %s · %s 后停止') % (mmss(st['idle_s']), mmss(left))
                live.put([('  ', ()), (dots[0] + tr(' GPU running', ' GPU 运行中'), ('green', 'bold')),
                          ('   ' + doing + '   ', ()), (spent, ('dim',))])
            elif state in ('starting', 'stopping'):
                what = tr('starting · ', '启动中 · ') + st['stage'] if state == 'starting' else tr('stopping', '正在停止')
                live.put([('  ', ()), (dots[1] + ' GPU ' + what, ('cyan',)), ('   ' + spent, ('dim',))])
            else:
                live.put([('  ', ()), (dots[2] + tr(' GPU off', ' GPU 已关闭'), ('bold',)),
                          (tr('   starts on the next request, about 4 minutes', '   下次请求时启动，通常约 4 分钟'), ('dim',))])
            time.sleep(1)
    except KeyboardInterrupt:
        live.clear()
        print(tr('\n  Closed the live view; the endpoint keeps running.\n  %s %s watch   %s %s down',
                 '\n  已退出状态界面。端点继续运行。\n  %s %s watch   %s %s down')
              % (paint(tr('Live view', '实时状态'), 'dim'), paint(cli(), 'cyan'), paint(tr('Stop', '停止'), 'dim'), paint(cli(), 'cyan')))


def watch_event(prev, state, st):
    stop = st.get('last_stop') or {}
    if state in ('stopping', 'off') and prev in ('ready', 'starting'):
        if st.get('last_error') and prev == 'starting':
            return paint(tr('start failed: ', '启动失败。') + st['last_error'], 'red')
        cost = tr(': ran %s, %s', ' · 已运行 %s，%s') % (mmss(stop['ran']), units(stop['cu'])) if stop.get('ran') is not None else ''
        why = stop.get('reason', '')
        if why.startswith('idle'):
            why = tr('after %s without requests', '因空闲 %s') % minutes(st['idle_stop_min'])
        return tr('GPU stopped %s%s', 'GPU 已停止 %s%s') % (why, cost)
    if state == 'starting':
        return tr('GPU starting for a new request', '收到请求，正在启动 GPU')
    if state == 'ready':
        return paint(tr('GPU ready', 'GPU 已就绪'), 'green')
    return 'GPU ' + tr(state, {'off': '已关闭', 'stopping': '正在停止'}.get(state, state))


def install_colab():
    """Installs the pinned Colab CLI with uv (installing uv first if needed) or pipx; returns True when it is installed."""
    home_bin = os.path.join(os.path.expanduser('~'), '.local', 'bin')
    uv = shutil.which('uv') or next((p for p in (os.path.join(home_bin, 'uv.exe' if IS_WIN else 'uv'),) if os.path.exists(p)), None)
    pipx = shutil.which('pipx')
    tool = 'uv' if uv or not pipx else 'pipx'
    print(tr("Google's Colab CLI is not installed yet. llm.py uses it to start and stop the GPU.",
             '启动和停止 GPU 需要安装 Google Colab CLI。'), flush=True)
    note = tr(' (installs uv first)', '（将先安装 uv）') if tool == 'uv' and not uv else ''
    question = tr('Install %(package)s with %(tool)s%(note)s?', '使用 %(tool)s 安装 %(package)s%(note)s？')
    if not confirm(question % {'package': COLAB_CLI, 'tool': tool, 'note': note}):
        return False
    print(tr('Installing...', '正在安装…'), end=' ', flush=True)
    if tool == 'uv' and not uv:
        rc, out = run(['powershell', '-ExecutionPolicy', 'ByPass', '-c', 'irm https://astral.sh/uv/install.ps1 | iex'] if IS_WIN
                      else ['sh', '-c', 'curl -LsSf https://astral.sh/uv/install.sh | sh'], 900)
        if rc != 0:
            print(tr('failed:\n', '安装失败\n') + out[-2000:], flush=True)
            return False
        uv = shutil.which('uv') or os.path.join(home_bin, 'uv.exe' if IS_WIN else 'uv')
    if tool == 'uv':
        cmd = [uv, 'tool', 'install', '--python', '3.12', COLAB_CLI]
    else:
        interpreter = sys.executable if sys.version_info >= (3, 12) else '3.12'
        cmd = [pipx, 'install', '--python', interpreter, COLAB_CLI]
    rc, out = run(cmd, 900)
    print(tr('done.', '安装完成。') if rc == 0 else tr('failed:\n', '安装失败\n') + out[-2000:], flush=True)
    return rc == 0


def colab_present():
    return bool(os.environ.get('LLM_COLAB')) or os.path.exists(COLAB[0]) or bool(shutil.which(COLAB[0]))


def colab_login():
    """Runs the CLI's one-time Google login in this terminal and hides the balance lines it prints afterwards."""
    hide = (b'Current balance', b'Usage rate', b'Active assignments')
    p = subprocess.Popen(COLAB + ['usage'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=dict(CHILD_ENV, PYTHONUNBUFFERED='1'))
    buf = b''
    while True:
        chunk = os.read(p.stdout.fileno(), 4096)
        if not chunk:
            break
        *lines, buf = (buf + chunk).split(b'\n')
        keep = [l + b'\n' for l in lines if not l.lstrip().startswith(hide)]
        # a line without newline is the code prompt, unless it may still turn into a hidden line
        if buf and not any(h.startswith(buf.lstrip()) for h in hide):
            keep, buf = keep + [buf], b''
        sys.stdout.flush()
        sys.stdout.buffer.write(b''.join(keep))
        sys.stdout.buffer.flush()
    return p.wait()


def setup():
    """First-run setup, idempotent: tools, Colab CLI, Google login, API key and ssh key; returns the Colab balance."""
    global COLAB
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    if COLAB_AUTH not in ('oauth2', 'adc'):
        sys.exit(tr('LLM_COLAB_AUTH must be oauth2 or adc.', 'LLM_COLAB_AUTH 必须为 oauth2 或 adc。'))
    missing = [t for t in ('ssh', 'ssh-keygen') if not (shutil.which(t) or os.path.exists(find_tool(t)))]
    if missing:
        sys.exit(tr('Missing %s. Install an OpenSSH client: ', '缺少 %s。请安装 OpenSSH 客户端。\n') % ', '.join(missing) +
                 'Ubuntu/Debian "sudo apt install openssh-client", Fedora "sudo dnf install openssh-clients", '
                 'Windows "Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0"')
    if not colab_present():
        if not install_colab():
            sys.exit(tr('Install the Colab CLI with "uv tool install --python 3.12 %s", then run this again.',
                        '请运行 "uv tool install --python 3.12 %s" 安装 Colab CLI，然后重试。') % COLAB_CLI)
        COLAB = colab_cmd()
        if not colab_present():
            sys.exit(tr('The Colab CLI was installed. Open a new terminal to refresh PATH and run this again.',
                        'Colab CLI 已安装。请打开新终端以刷新 PATH，然后重试。'))
    rc, out = colab(['usage'], COLAB_CHECK_TIMEOUT)
    bal = parse_usage(out)[0] if rc == 0 else None
    if bal is None:
        if COLAB_AUTH == 'adc' or 'Enter the authorization code:' not in out:
            sys.exit(tr('Could not read Colab usage. ', '无法读取 Colab 用量。') + colab_error(rc, out))
        if 'No recommended backend was available' in out:
            sys.exit(tr('Colab OAuth2 needs an OS keyring. Configure it or use LLM_COLAB_AUTH=adc.',
                        'Colab OAuth2 需要系统密钥环。请配置密钥环，或设置 LLM_COLAB_AUTH=adc 使用 ADC。'))
        if not (sys.stdin and sys.stdin.isatty()):
            sys.exit(tr('Run %s setup in a terminal to sign in to Colab.', '请在终端运行 %s setup 登录 Colab。') % cli())
        print(tr('\n%s. Open the link below, sign in with the Google account of your Colab plan and paste the code here.',
                 '\n%s。打开下方链接，登录订阅 Colab 的 Google 账号，再将授权码粘贴到这里。')
              % paint(tr('Google login (only once)', '首次登录 Google'), 'bold'), flush=True)
        bal = usage()[0] if colab_login() == 0 else None
        if bal is None:
            sys.exit(tr('Sign-in failed. Run %s setup to try again.', '登录失败。请运行 %s setup 重试。') % cli())
        print(tr('%s Colab balance: %.1f compute units.\n', '%s Colab 余额 %.1f 计算单元。\n')
              % (paint(tr('Logged in.', '登录成功。'), 'bold', 'green'), bal), flush=True)
    if not os.path.exists(KEY_FILE):
        fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0), 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(('sk-qwen38-' + secrets.token_hex(24) + '\n').encode())
    if not os.path.exists(SSH_KEY):
        rc, out = run([find_tool('ssh-keygen'), '-q', '-t', 'ed25519', '-N', '', '-C', 'llm-qwen38', '-f', SSH_KEY], 30)
        if rc:
            sys.exit(tr('ssh-keygen failed: ', 'ssh-keygen 执行失败。') + out)
    write_opencode()
    return bal


def write_opencode(port=PORT):
    info = profile()
    image = {'attachment': True, 'modalities': {'input': ['text', 'image'], 'output': ['text']}} if info['MMPROJ'] == '1' else {}
    models = {m: dict({'name': 'Qwen3.8-27B uncensored, reasoning effort %s' % e, 'tool_call': True, 'reasoning': True,
                       'interleaved': {'field': 'reasoning_content'}, 'options': {'reasoningEffort': e},
                       'limit': {'context': int(info['CTX']) // max(1, int(info['SLOTS'])), 'output': 32768}}, **image)
              for m, e in model_efforts()}
    cfg = {'$schema': 'https://opencode.ai/config.json',
           'provider': {'qwen38': {'npm': '@ai-sdk/openai-compatible', 'name': 'Qwen3.8-27B on Colab',
                                 'options': {'baseURL': 'http://%s:%d/v1' % (HOST, port), 'apiKey': '{file:%s}' % KEY_FILE.replace('\\', '/'),
                                             'headerTimeout': 1800000, 'chunkTimeout': 900000},
                                 'models': models}},
           'model': 'qwen38/qwen38', 'small_model': 'qwen38/qwen38'}
    with open(os.path.join(STATE, 'opencode.json'), 'w') as f:
        json.dump(cfg, f, indent=2)


def endpoint_info(port, bal=None):
    info, me_cmd = profile(), cli()
    images = tr('on', '开启') if info['MMPROJ'] == '1' else tr('off', '关闭')
    rows = ((tr('Base URL', '端点地址'), 'http://%s:%d/v1' % (HOST, port)), (tr('API key', 'API 密钥'), api_key()),
            (tr('Models', '模型'), tr('qwen38 (effort %s) · qwen38-max (effort xhigh)',
                                     'qwen38（推理强度 %s） · qwen38-max（推理强度 xhigh）') % SETTINGS['effort']),
            (tr('Context', '上下文'), tr('%s tokens per request · image input %s', '每个请求 %s 个 token · 图像输入%s') % (
                '{:,}'.format(int(info['CTX']) // max(1, int(info['SLOTS']))), images)))
    print()
    for name, value in rows:
        print('  %-10s %s' % (name, paint(value, 'bold')))
    print()
    for name, value in ((tr('Try it', '试一下'), me_cmd + tr(' ask "Hello!"', ' ask "你好！"')),
                        ('opencode', me_cmd + tr(' opencode [project folder]', ' opencode [项目目录]')),
                        (tr('Stop', '停止'), me_cmd + ' down')):
        print('  %-10s %s' % (name, paint(value, 'cyan')))
    balance = tr(' · balance %.1f', ' · 余额 %.1f') % bal if bal is not None else ''
    rate = _cache.get('rate') or (load_session() or {}).get('rate')
    spending = tr('%.2f compute units per hour', '每小时 %.2f 计算单元') % rate if rate else \
        tr('your plan bills this GPU hourly', '该 GPU 按小时计费')
    print('\n' + paint(tr('  %s%s · stops after %s without requests',
                          '  %s%s · 空闲 %s 后停止') % (spending, balance, minutes(IDLE_MIN)), 'dim'))


def stopped_note(kind, rest):
    if kind != 'STOPPED':
        sys.exit(tr('The GPU may still be running. Run this again: %s down', 'GPU 可能仍在运行。请再次运行 %s down。') % cli())
    cu, ran = (rest.split() + ['None', 'None'])[:2]
    done = paint(glyph('✓', '+') + tr(' Stopped', ' 已停止'), 'bold', 'green')
    print(done + (tr(' · the GPU ran %s · %s', ' · GPU 运行了 %s · %s') % (mmss(float(ran)), units(float(cu))) if cu != 'None'
                  else tr(' · nothing is running or billed now', ' · GPU 已释放')))


def cmd_setup():
    bal = setup()
    print(tr('Setup done. Colab balance: %.1f compute units.', '配置完成。Colab 余额为 %.1f 计算单元。') % bal)
    print(tr('Next: %s up', '运行 %s up 启动') % cli())


def cmd_up():
    print(paint(tr('Qwen3.8-27B on Colab', '在 Colab 上运行 Qwen3.8-27B'), 'bold') + '\n')
    held = serve_running()
    bal = None
    if held and held.get('choice') != list(choice()):
        sys.exit(tr('The endpoint runs with %s. To change that, stop it first: %s down',
                    '当前端点使用 %s。请先运行 %s down 再修改。')
                 % (describe(*held['choice']) if held.get('choice') else tr('other settings', '其他设置'), cli()))
    if not held:
        bal = setup()
        if bal < MIN_BALANCE and not load_session():
            sys.exit(tr('Colab balance %.2f compute units is below LLM_MIN_BALANCE %.0f',
                        'Colab 余额 %.2f 计算单元，低于 LLM_MIN_BALANCE（%.0f）') % (bal, MIN_BALANCE))
        choose_settings()
        with open(os.path.join(STATE, 'serve.out'), 'wb') as out:
            p = spawn_detached([sys.executable, os.path.realpath(__file__), 'serve', '--detached'], out)
        t0 = time.time()
        while not held:
            if p.poll() is not None or time.time() - t0 > 30:
                sys.exit(tr('The local endpoint did not start: %s', '本地端点启动失败。%s')
                         % (_read(os.path.join(STATE, 'serve.out')) or b'').decode('utf-8', 'replace'))
            time.sleep(0.3)
            held = serve_running()
    conn, r = control_call(held['port'], '/_llm/up', {}, 120)
    kind, rest = follow(r, paint(tr('Starting a Colab %s GPU', '正在启动 Colab %s GPU') % GPU, 'bold'))
    conn.close()
    if kind != 'READY':
        print(paint(tr('Start failed: ', '启动失败。') + (rest or tr('the local endpoint closed the connection', '本地端点已断开连接')), 'red'))
        sys.exit(tr('Details: %s logs', '运行 %s logs 查看详情') % cli())
    secs = int(rest or 0)
    ready = (tr('%s The GPU is already running', '%s GPU 正在运行') % glyph('●', '*') if secs < 2
             else tr('\n%s Ready after %s', '\n%s 已就绪，用时 %s') % (glyph('✓', '+'), mmss(secs)))
    print(paint(ready, 'bold', 'green'))
    endpoint_info(held['port'], bal)
    watch(held['port'])


def cmd_down(everything=False):
    held = serve_running()
    if held:
        leave = everything or bool(held.get('detached'))
        try:
            conn, r = control_call(held['port'], '/_llm/down', {'exit': leave}, 120)
            kind, rest = follow(r)
            conn.close()
            t0 = time.time()
            while leave and alive(held) and time.time() - t0 < 30:
                time.sleep(0.3)
            if leave and alive(held):
                kill_tree(int(held['pid']), hard=True)
            return stopped_note(kind, rest)
        except (OSError, http.client.HTTPException) as e:
            log('endpoint pid %s did not answer (%s); killing it and stopping directly' % (held['pid'], e.__class__.__name__))
            kill_tree(int(held['pid']), hard=True)
            time.sleep(1)
    held = take_lock({'port': 0})
    if held:
        sys.exit(tr('Another llm.py command holds the lock (pid %s).', '另一个 llm.py 命令正在运行（PID %s）。') % held.get('pid'))
    try:
        still = stop_cloud(load_session(), 'down')
    finally:
        release_lock()
    cu, ran = _cache.pop('stopped', (None, None))
    stopped_note('STILL' if still else 'STOPPED', '%s %s' % (cu, ran))


def cmd_status():
    held, rows = serve_running(), []
    endpoint_label = tr('Endpoint', '端点')
    if held:
        try:
            conn, r = control_call(held['port'], '/_llm/status', None, 10)
            st = json.loads(r.read())
            conn.close()
            state = st['state']
            gpu = {'off': tr('off, starts on the next request', '已关闭，下次请求时启动'),
                   'starting': tr('starting: ', '启动中 · ') + st['stage'],
                   'stopping': tr('stopping', '正在停止')}.get(state, state)
            if state.startswith('ready'):
                ready = '已就绪' if state == 'ready' else '已就绪（SSH 隧道重连中）'
                gpu = tr('%s, idle %s of %s, %d request%s served, ran %s, %s',
                         '%s，空闲 %s（上限 %s），处理了 %d 个请求%s，运行 %s，%s') % (
                    tr(state, ready), mmss(st['idle_s']), minutes(st['idle_stop_min']), st['served'],
                    '' if CHINESE or st['served'] == 1 else 's',
                    mmss(st['ran'] or 0), units(st.get('cu')))
            rows += [(endpoint_label, 'http://%s:%d/v1 · %s' % (HOST, held['port'], describe(*held['choice']) if held.get('choice') else '')),
                     ('GPU', gpu)]
            if st.get('last_error'):
                rows.append((tr('Last error', '最近错误'), st['last_error']))
        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
            rows.append((endpoint_label, tr('pid %s not answering (%s)', '进程 %s 无响应（%s）') % (held['pid'], e.__class__.__name__)))
    else:
        rows.append((endpoint_label, tr('not running (start it: %s up)', '端点未运行，可用 %s up 启动') % cli()))
    bal, _ = usage()
    active = session_alive()
    session = {True: tr('running', '运行中'), False: tr('not running', '未运行'), None: tr('status unknown', '状态未知')}[active]
    balance = '%.1f' % bal if bal is not None else tr('unknown', '未知')
    rows.append(('Colab', tr('session %s %s, balance %s compute units', '会话 %s %s，余额 %s 计算单元') % (NAME, session, balance)))
    if held and os.path.exists(KEY_FILE):
        rows.append((tr('API key', 'API 密钥'), api_key()))
    for name, value in rows:
        print('  %-10s %s' % (name, value))


def cmd_logs():
    raw = _read(LOG)
    print(redact(raw.decode('utf-8', 'replace')[-3000:]) if raw is not None else tr('(no local log)', '（暂无本地日志）'))
    if session_alive():
        rc, out = vmx('cat /content/res/timeline.txt; tail -n 25 /content/res/server.log', 40)
        print(redact(out))


def cmd_settings():
    if serve_running():
        sys.exit(tr('The endpoint is running with: %s\nStop it first to change them: %s down',
                    '当前端点设置为 %s\n请先运行 %s down，再修改设置。') % (settings_summary(), cli()))
    if not (sys.stdin and sys.stdin.isatty()):
        sys.exit(tr('Settings: %s\nChange them in a terminal, or edit %s',
                    '当前设置  %s\n请在终端修改，或编辑 %s。') % (settings_summary(), SETTINGS_FILE))
    choose_settings(force=True)


def cmd_watch():
    held = serve_running()
    if not held:
        sys.exit(tr('The endpoint is not running. Start it first: %s up', '端点未运行。请先运行 %s up。') % cli())
    if not TTY[0]:
        sys.exit(tr('watch needs a terminal; use "%s status" for a snapshot', 'watch 需要交互式终端。也可以用 "%s status" 查看当前状态。') % cli())
    watch(held['port'])


def cmd_ask(words):
    held = serve_running()
    if not held:
        sys.exit(tr('The endpoint is not running. Start it first: %s up', '端点未运行。请先运行 %s up。') % cli())
    model = 'qwen38-max' if '--max' in words else 'qwen38'
    body = {'model': model, 'stream': True, 'messages': [{'role': 'user', 'content': ' '.join(w for w in words if w != '--max') or 'Hello!'}]}
    conn, r = http_call(held['port'], 'POST', '/v1/chat/completions', json.dumps(body).encode(),
                        {'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'}, UPSTREAM_TIMEOUT, HOST)
    if r.status != 200:
        sys.exit('HTTP %d: %s' % (r.status, r.read()[:500].decode('utf-8', 'replace')))
    live, part, timings = Live(), None, None
    for raw in r:
        line = raw.decode('utf-8', 'replace').strip()
        wait = re.match(r': starting gpu vm \((\d+) s\)', line)
        if wait:
            live.show(mmss(wait.group(1)), tr('starting the GPU', '正在启动 GPU'))
        if not line.startswith('data: {'):
            continue
        event = json.loads(line[6:])
        if event.get('error'):
            live.clear()
            sys.exit(tr('\nerror: %s', '\n请求失败。%s') % event['error'].get('message', event['error']))
        timings = event.get('timings') or timings
        for choice in event.get('choices', []):
            delta = choice.get('delta') or {}
            # the reasoning is shown dimmed on a terminal and left out on a pipe
            for kind, text in (('think', delta.get('reasoning_content')), ('say', delta.get('content'))):
                if not text or (kind == 'think' and not TTY[0]):
                    continue
                live.clear()
                if part not in (None, kind):
                    sys.stdout.write('\n\n')
                part = kind
                sys.stdout.write(paint(text, 'dim') if kind == 'think' else text)
                sys.stdout.flush()
    conn.close()
    print()
    if timings and timings.get('predicted_n'):
        print(paint(tr('%s: %d tokens at %.1f tokens/s', '%s 生成了 %d 个 token，速度为 %.1f token/秒')
                    % (model, timings['predicted_n'], timings.get('predicted_per_second', 0)), 'dim'))


def find_opencode():
    for p in (shutil.which('opencode'), os.path.join(os.path.expanduser('~'), '.opencode', 'bin', 'opencode.exe' if IS_WIN else 'opencode')):
        if p and os.path.exists(p):
            return p
    return None


def cmd_opencode(args):
    exe = find_opencode()
    if not exe:
        sys.exit(tr('opencode is not installed. Get it from https://opencode.ai, then run this again.',
                    '请从 https://opencode.ai 安装 opencode，然后重试。'))
    held = serve_running()
    if not held:
        sys.exit(tr('The endpoint is not running. Start it first: %s up', '端点未运行。请先运行 %s up。') % cli())
    if held.get('choice'):
        os.environ.pop('LLM_PROFILE', None)
        os.environ['LLM_IMAGES'], os.environ['LLM_CONTEXT'] = '1' if held['choice'][0] else '0', str(held['choice'][1])
    write_opencode(held['port'])
    sys.exit(subprocess.call([exe] + args, env=dict(os.environ, OPENCODE_CONFIG=os.path.join(STATE, 'opencode.json'))))


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else 'help'
    if CHINESE:
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, 'reconfigure'):
                stream.reconfigure(encoding='utf-8', errors='replace')
    elif sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    if cmd in ('help', '--help', '-h'):
        print(tr(USAGE, USAGE_ZH))
        return
    if '--fast' in args and cmd not in ('ask', 'opencode'):
        os.environ['LLM_PROFILE'] = CHILD_ENV['LLM_PROFILE'] = 'fast'
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    init_console()
    commands = {'up': cmd_up, 'down': lambda: cmd_down('--all' in args), 'status': cmd_status, 'logs': cmd_logs, 'setup': cmd_setup,
                'settings': cmd_settings, 'watch': cmd_watch,
                'ask': lambda: cmd_ask(args[1:]), 'opencode': lambda: cmd_opencode(args[1:])}
    try:
        if cmd == 'serve':
            serve('--detached' in args)
        elif cmd == '_watchdog' and len(args) == 4:
            ECHO[0] = False
            watchdog(args[1], float(args[2]), float(args[3]))
        elif cmd in commands:
            commands[cmd]()
        else:
            sys.exit(tr(USAGE, USAGE_ZH))
    except KeyboardInterrupt:
        print()
        if cmd == 'up' and serve_running():
            print(tr('Interrupted. The GPU may keep starting in the background. Stop it with: %s down',
                     '已中断等待。GPU 可能仍在后台启动。运行 %s down 可停止。') % cli())
        sys.exit(130)


if __name__ == '__main__':
    main()
