# -*- coding: utf-8 -*-
"""阿福AI · AI 入口 MVP
一个入口（手机+PC 同一个链接） + 一个KEY（统一模型网关） + 自动路由
真实调用：DeepSeek 全系 + 本地 Ollama；更多厂商接口按同一 KEY 扩展。
"""
import asyncio
import hashlib
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import tempfile
import threading
import time
from collections import defaultdict, deque
from datetime import date

import requests
from flask import Flask, Response, jsonify, render_template, request, send_file, send_from_directory, stream_with_context

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE, "templates"), static_folder=os.path.join(BASE, "static"))

DEEPSEEK_BASE = os.environ.get("DEEPSEEK_BASE", "https://api.deepseek.com")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434")
USAGE_LOG = os.path.join(BASE, "usage.jsonl")
PORT = int(os.environ.get("MVP_PORT", "3007"))
PUBLIC_ONLY = os.environ.get("AFU_PUBLIC", "") == "1"  # 云端部署：不暴露不可用的本地 Ollama 模型
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024

# 语音转文字：优先用本地 Whisper 模型；云端首次使用会下载 small 模型
TTS_VOICE = os.environ.get("TTS_VOICE", "zh-CN-XiaoxiaoNeural")
TTS_DIR = os.path.join(BASE, "tts_cache")
os.makedirs(TTS_DIR, exist_ok=True)

STT_MODEL_NAME = os.environ.get("STT_MODEL", "small")
STT_MODEL_PATH = os.environ.get("STT_MODEL_PATH", "")
if not STT_MODEL_PATH:
    _candidate = os.path.join(BASE, "..", "abfu", "models", "whisper-small")
    if os.path.isdir(_candidate):
        STT_MODEL_PATH = _candidate
_stt_model = None
_stt_lock = threading.Lock()
_ocr_model = None
_ocr_lock = threading.Lock()
_ocr_v3 = False

# 模型目录：一个 KEY 下的可选模型 / 自动路由候选
MODELS = {
    "deepseek-v4-pro": {
        "provider": "deepseek", "model": "deepseek-v4-pro", "label": "DeepSeek V4 Pro",
        "tag": "专家", "desc": "复杂方案、代码、长文分析", "max_tokens": 1100, "local": False,
    },
    "deepseek-v4-flash": {
        "provider": "deepseek", "model": "deepseek-v4-flash", "label": "DeepSeek V4 Flash",
        "tag": "快速", "desc": "日常干活，速度与质量平衡", "max_tokens": 1000, "local": False,
    },
    "deepseek-flash": {
        "provider": "deepseek", "model": "deepseek-flash", "label": "DeepSeek Flash",
        "tag": "省钱", "desc": "短文案、总结、翻译等轻任务", "max_tokens": 800, "local": False,
    },
    "deepseek-chat": {
        "provider": "deepseek", "model": "deepseek-chat", "label": "DeepSeek Chat",
        "tag": "通用", "desc": "通用问答与对话", "max_tokens": 900, "local": False,
    },
    "deepseek-reasoner": {
        "provider": "deepseek", "model": "deepseek-reasoner", "label": "DeepSeek Reasoner",
        "tag": "推理", "desc": "复杂推理、数学、逻辑", "max_tokens": 1200, "local": False,
    },
    "local-afu2": {
        "provider": "ollama", "model": "afu2:latest", "label": "本地 Qwen 1.8B",
        "tag": "本地", "desc": "离线、隐私任务（本机 Ollama）", "max_tokens": 400, "local": True,
    },
    "local-afu": {
        "provider": "ollama", "model": "afu:latest", "label": "本地 Qwen 0.5B",
        "tag": "本地极速", "desc": "极短问答（本机 Ollama）", "max_tokens": 250, "local": True,
    },
    "claude-code-local": {
        "provider": "claude_code", "model": "claude-code", "label": "Claude Code 本地（只读）",
        "tag": "本机 Agent", "desc": "调用本机 Claude Code：只读分析本机文件（不改文件、不执行命令）；仅本机版显示",
        "max_tokens": 1200, "local": True,
    },
    "qwen-0.5b": {
        "provider": "ollama", "model": "qwen2.5:0.5b", "label": "Qwen 0.5B 免费",
        "tag": "免费", "desc": "简单问候/极短任务（云端 Ollama 免费层）", "max_tokens": 180, "local": True, "public_only": True,
    },
    "qwen-1.5b": {
        "provider": "ollama", "model": "qwen2.5:1.5b", "label": "Qwen 1.5B 免费",
        "tag": "免费", "desc": "简单问答/短句（云端 Ollama 免费层）", "max_tokens": 350, "local": True, "public_only": True,
    },
}


def visible_models():
    out = {}
    for k, v in MODELS.items():
        if PUBLIC_ONLY:
            if v.get("local") and not v.get("public_only"):
                continue
        else:
            if v.get("public_only"):
                continue
            if k == "claude-code-local" and not shutil.which("claude"):
                continue
        out[k] = v
    return out

SYSTEM_PROMPT = (
    "你是阿福AI，一个帮普通人把活干完的AI入口。"
    "直接交付可用的结果，不要问一串问题；信息不足时先给一个可用版本，并在最后列出需要补充的1-3项。"
    "用中文，结构清晰、能直接复制使用；方案类请给出可执行的步骤或清单。"
    "不要用 Markdown 表格；用短段落、分点，方便手机阅读。"
)

_rate = defaultdict(deque)
_daily = {"day": "", "count": 0}


def _read_profiles():
    """从本机 OpenClaw 状态库读取 provider key（不打印、不下发到前端）。"""
    p = os.path.expanduser(r"~/.openclaw/state/openclaw.sqlite")
    try:
        c = sqlite3.connect("file:" + p.replace("\\", "/") + "?mode=ro&immutable=1", uri=True)
        for (s,) in c.execute("select value_json from config_machine_state"):
            try:
                d = json.loads(s)
            except Exception:
                continue
            if isinstance(d, dict) and d.get("profiles"):
                return d["profiles"]
    except Exception:
        pass
    return {}


def deepseek_key():
    if os.environ.get("DEEPSEEK_API_KEY"):
        return os.environ["DEEPSEEK_API_KEY"]
    return ((_read_profiles().get("deepseek:default") or {}).get("key") or "")


def allowed(ip):
    now = time.time()
    q = _rate[ip]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= 15:
        return False
    q.append(now)
    today = date.today().isoformat()
    if _daily["day"] != today:
        _daily.update({"day": today, "count": 0})
    if _daily["count"] >= 400:
        return False
    _daily["count"] += 1
    return True


def choose_model(text, requested):
    vm = visible_models()
    if requested and requested != "auto" and requested in vm:
        return requested, "你手动选了 " + vm[requested]["label"]
    t = (text or "").strip()
    complex_word = any(k in t for k in ("代码", "编程", "脚本", "报错", "算法", "架构", "方案", "策划", "报告",
                                         "标书", "合同", "预算", "商业计划", "分析", "PPT", "ppt", "长文"))
    creative_word = any(k in t for k in ("翻译", "总结", "摘要", "润色", "改写", "文案", "朋友圈", "标题", "邮件"))

    if PUBLIC_ONLY:
        # 免费 → DeepSeek → 更强模型：简单任务先走 Ollama/Qwen；难任务才花钱
        if any(k in t for k in ("证明", "推理", "数学", "逻辑")) or ("为什么" in t and len(t) > 15):
            return "deepseek-reasoner", "硬推理：自动用 DeepSeek Reasoner"
        if complex_word or len(t) > 300:
            return "deepseek-v4-pro", "复杂任务：自动用 DeepSeek V4 Pro，保证质量"
        if creative_word:
            return "deepseek-flash", "创作/整理：自动用 DeepSeek Flash，省钱"
        hard_instruction = any(k in t for k in ("只", "回答", "写", "生成", "方案", "文案", "代码", "编程",
                                                 "翻译", "总结", "摘要", "列出", "做", "改", "润色", "报告",
                                                 "合同", "分析", "计算", "推荐", "怎么", "如何", "为什么"))
        if hard_instruction:
            return "deepseek-flash", "短指令/短问答：用 DeepSeek Flash，保证效果不降"
        if len(t) <= 12:
            return "qwen-0.5b", "纯问候：免费 Qwen 0.5B，不花 DeepSeek 额度"
        if len(t) <= 120:
            return "qwen-1.5b", "简单闲聊：免费 Qwen 1.5B，不花 DeepSeek 额度"
        return "deepseek-v4-flash", "日常任务：自动选 DeepSeek 性价比模型"

    if complex_word or len(t) > 300:
        return "deepseek-v4-pro", "复杂任务：自动用专家模型，保证质量"
    if creative_word or len(t) <= 20:
        return "deepseek-flash", "轻任务：自动用快速模型，省钱"
    return "deepseek-v4-flash", "日常任务：自动选性价比模型"


def sse(obj):
    return "data: " + json.dumps(obj, ensure_ascii=False) + "\n\n"


def log_usage(rec):
    try:
        with open(USAGE_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


def deepseek_stream(spec, text):
    key = deepseek_key()
    if not key:
        yield sse({"type": "error", "message": "未配置 DeepSeek Key"})
        return
    body = {
        "model": spec["model"],
        "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
        "max_tokens": spec.get("max_tokens", 1000),
        "temperature": 0.7,
        "stream": True,
        "stream_options": {"include_usage": True},
        "thinking": {"type": "disabled"},
    }
    try:
        r = requests.post(DEEPSEEK_BASE.rstrip("/") + "/chat/completions",
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                          json=body, stream=True, timeout=(15, 180))
    except Exception as e:
        yield sse({"type": "error", "message": "模型连接失败：" + type(e).__name__})
        return
    if r.status_code != 200:
        try:
            msg = r.text[:300]
        except Exception:
            msg = "HTTP %s" % r.status_code
        yield sse({"type": "error", "message": "模型返回错误：%s" % msg})
        return
    usage = None
    for line in r.iter_lines(decode_unicode=True):
        if not line:
            continue
        if not line.startswith("data: "):
            continue
        data = line[6:].strip()
        if data == "[DONE]":
            break
        try:
            d = json.loads(data)
        except Exception:
            continue
        if d.get("usage"):
            usage = d["usage"]
        for ch in d.get("choices") or []:
            delta = (ch.get("delta") or {}).get("content") or ""
            if delta:
                yield sse({"type": "delta", "text": delta})
    if usage:
        yield sse({"type": "usage", "usage": usage})


def ollama_stream(spec, text):
    try:
        r = requests.post(OLLAMA_BASE.rstrip("/") + "/api/chat", json={
            "model": spec["model"],
            "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}],
            "stream": False,
            "options": {"temperature": 0.7, "num_predict": spec.get("max_tokens", 300)},
        }, timeout=(10, 120))
        d = r.json()
        reply = ((d.get("message") or {}).get("content") or "").strip()
        if reply:
            yield sse({"type": "delta", "text": reply})
        else:
            yield sse({"type": "error", "message": "本地模型没有返回内容"})
    except Exception as e:
        yield sse({"type": "error", "message": "本地模型不可用：" + type(e).__name__})


def claude_code_stream(spec, text):
    """调用本机 Claude Code（只读工具）。需要本机已安装 claude 并配置好模型。"""
    exe = shutil.which("claude")
    if not exe:
        yield sse({"type": "error", "message": "本机没找到 Claude Code，请先安装并在本机运行 claude"})
        return
    workspace = os.environ.get("CLAUDE_WORKSPACE") or os.path.dirname(BASE)
    args = ["-p", text, "--output-format", "json", "--max-turns", "3",
            "--allowedTools", "Read,Grep,Glob", "--permission-mode", "plan"]
    if exe.lower().endswith((".cmd", ".bat")):
        cmd = ["cmd", "/c", exe] + args
    else:
        cmd = [exe] + args
    try:
        p = subprocess.run(cmd, cwd=workspace, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=120)
        out = (p.stdout or "").strip()
        data = None
        try:
            data = json.loads(out)
        except Exception:
            for line in reversed(out.splitlines()):
                line = line.strip()
                if line.startswith("{"):
                    try:
                        data = json.loads(line)
                        break
                    except Exception:
                        continue
        if not data:
            tail = (p.stderr or "").strip()[-180:]
            yield sse({"type": "error", "message": "Claude Code 没有返回结果" + ("：" + tail if tail else "")})
            return
        if data.get("is_error"):
            yield sse({"type": "error", "message": "Claude Code 报错：" + str(data.get("result") or data.get("subtype"))[:220]})
            return
        result = (data.get("result") or "").strip()
        if not result:
            yield sse({"type": "error", "message": "Claude Code 没有返回内容"})
            return
        yield sse({"type": "delta", "text": result})
        u = data.get("usage") or {}
        it = u.get("input_tokens") or 0
        ot = u.get("output_tokens") or 0
        if it or ot:
            yield sse({"type": "usage", "usage": {"prompt_tokens": it, "completion_tokens": ot, "total_tokens": it + ot}})
    except subprocess.TimeoutExpired:
        yield sse({"type": "error", "message": "Claude Code 超时（>120秒）"})
    except Exception as e:
        yield sse({"type": "error", "message": "Claude Code 调用失败：" + type(e).__name__})


@app.route("/")
def index():
    return render_template("index.html")


def lan_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        finally:
            s.close()
        return ip if ip and not ip.startswith("127.") else "127.0.0.1"
    except Exception:
        return "127.0.0.1"


@app.route("/api/models")
def api_models():
    return jsonify({
        "models": [{"id": k, **v} for k, v in visible_models().items()],
        "auto": {"label": "自动（推荐）", "desc": "按任务自动选：复杂上专家，简单用快速"},
        "provider": "DeepSeek + 本地 Ollama",
        "key_ready": bool(deepseek_key()),
        "local_ready": (not PUBLIC_ONLY) or any(v.get("public_only") for v in MODELS.values()),
        "lan_url": "http://%s:%d/" % (lan_ip(), PORT),
    })


def get_stt_model():
    global _stt_model
    if _stt_model is None:
        with _stt_lock:
            if _stt_model is None:
                from faster_whisper import WhisperModel
                _stt_model = WhisperModel(STT_MODEL_PATH or STT_MODEL_NAME, device="cpu", compute_type="int8")
    return _stt_model


@app.route("/api/stt", methods=["POST"])
def api_stt():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
    if not allowed(ip):
        return jsonify({"error": "语音请求有点快，请稍后再试"}), 429
    f = request.files.get("audio")
    if not f:
        return jsonify({"error": "没有收到录音"}), 400
    ext = os.path.splitext(f.filename or "")[1].lower()
    if ext not in (".webm", ".ogg", ".m4a", ".mp4", ".wav", ".mp3"):
        ext = ".webm"
    fd, path = tempfile.mkstemp(suffix=ext, dir=BASE)
    os.close(fd)
    try:
        f.save(path)
        if os.path.getsize(path) < 400:
            return jsonify({"error": "录音太短，请按住多说一点"}), 400
        model = get_stt_model()
        segments, _info = model.transcribe(path, language="zh", vad_filter=True, beam_size=3, condition_on_previous_text=False)
        text = "".join(seg.text for seg in segments).strip()
        if not text:
            return jsonify({"error": "没听清，再说一次"}), 200
        return jsonify({"text": text})
    except Exception as e:
        return jsonify({"error": "语音识别失败：" + type(e).__name__ + "：" + str(e)[:160]}), 503
    finally:
        try:
            os.remove(path)
        except Exception:
            pass


def speech_text(raw):
    """把屏幕上的 Markdown 结果改成适合朗读的口语稿，并加一点人味。"""
    t = raw or ""
    t = re.sub(r"```.*?```", " ", t, flags=re.S)
    t = re.sub(r"!\[.*?\]\(.*?\)", "", t)
    t = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", t)
    t = re.sub(r"^\s*#{1,6}\s*", "", t, flags=re.M)
    t = re.sub(r"^\s*[-*+]\s+", "", t, flags=re.M)
    t = re.sub(r"^\s*\d+[.、]\s*", "", t, flags=re.M)
    t = t.replace("|", "，").replace("---", "")
    t = re.sub(r"[*_`>#]", "", t)
    t = re.sub(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]", "", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n+", "。", t)
    t = re.sub(r"。+", "。", t).strip("。 \n")
    if len(t) > 1000:
        cut = t[:1000]
        p = max(cut.rfind("。"), cut.rfind("！"), cut.rfind("？"))
        if p > 350:
            cut = cut[:p + 1]
        t = cut + "后面还有内容，你看屏幕。"
    if not t:
        return ""
    if len(t) > 70:
        h = int(hashlib.sha1(t.encode("utf-8")).hexdigest()[:8], 16)
        intro = ["好，我给你办好了。", "行，我给你整理好了。", "搞定啦，你听听看。"][h % 3]
        tail = ["有需要调整的，你直接说。", "你看这样可以吗？", "要改哪里，你告诉我。"][h % 3]
        return intro + t + tail
    return "好，" + t


@app.route("/api/tts", methods=["POST"])
def api_tts():
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
    if not allowed(ip):
        return jsonify({"error": "语音请求有点快，请稍后再试"}), 429
    data = request.get_json(silent=True) or {}
    spoken = speech_text(data.get("text") or "")
    if not spoken:
        return jsonify({"error": "没有可朗读的内容"}), 400
    key = hashlib.sha1((TTS_VOICE + spoken).encode("utf-8")).hexdigest()
    path = os.path.join(TTS_DIR, key + ".mp3")
    try:
        if not os.path.exists(path) or os.path.getsize(path) < 500:
            import edge_tts
            async def _make():
                # Edge TTS 偶尔会 NoAudioReceived；换语气/重试，缓存结果
                voices = [TTS_VOICE, "zh-CN-YunxiNeural", "zh-CN-XiaoyiNeural", "zh-CN-YunjianNeural"]
                last = None
                for attempt in range(8):
                    voice = voices[attempt % len(voices)]
                    tmp = path + ".part." + str(time.time_ns())
                    try:
                        c = edge_tts.Communicate(spoken, voice, rate="+3%", pitch="+0Hz", volume="+0%")
                        await c.save(tmp)
                        if os.path.getsize(tmp) > 500:
                            os.replace(tmp, path)
                            return
                    except Exception as e:
                        last = e
                    try:
                        if os.path.exists(tmp):
                            os.remove(tmp)
                    except Exception:
                        pass
                    await asyncio.sleep(0.6)
                raise last or RuntimeError("TTS failed")
            asyncio.run(_make())
        return send_file(path, mimetype="audio/mpeg", max_age=3600)
    except Exception as e:
        return jsonify({"error": "语音合成失败：" + type(e).__name__}), 503


def get_ocr_model():
    global _ocr_model, _ocr_v3
    if _ocr_model is None:
        with _ocr_lock:
            if _ocr_model is None:
                try:
                    from rapidocr import RapidOCR as _RapidOCR
                    _ocr_model = _RapidOCR()
                    _ocr_v3 = True
                except Exception:
                    from rapidocr_onnxruntime import RapidOCR as _RapidOCR
                    _ocr_model = _RapidOCR()
                    _ocr_v3 = False
    return _ocr_model


@app.route("/api/vision", methods=["POST"])
def api_vision():
    """低成本看图：本地 OCR 抽文字，再交给 DeepSeek 解读；图片本身不上传模型。"""
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
    if not allowed(ip):
        return jsonify({"error": "看图请求有点快，请稍后再试"}), 429
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "没有收到图片"}), 400
    prompt = (request.form.get("prompt") or "").strip()
    ext = os.path.splitext(f.filename or "")[1].lower()
    if ext not in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"):
        ext = ".png"
    fd, path = tempfile.mkstemp(suffix=ext, dir=BASE)
    os.close(fd)
    try:
        f.save(path)
        if os.path.getsize(path) < 500:
            return jsonify({"error": "图片太小，换一张清楚的"}), 400
        engine = get_ocr_model()
        with _ocr_lock:
            out = engine(path)
        lines = []
        if _ocr_v3:
            for txt in list(getattr(out, "txts", None) or []):
                txt = str(txt).strip()
                if txt:
                    lines.append(txt)
        else:
            result, _elapse = out
            for item in result or []:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    txt = str(item[1]).strip()
                    if txt:
                        lines.append(txt)
        ocr = "\n".join(lines).strip()
        if not ocr:
            return jsonify({"error": "这张图里没识别到文字。这版是低成本的图片文字识别；纯图片理解要等视觉模型接入"}), 422
        ocr = ocr[:5000]
        user_q = prompt or "请用中文告诉我：图片里有什么关键信息？我能怎么用、怎么省钱？信息不足就列1-3项需要补充的。"
        key = deepseek_key()
        if not key:
            return jsonify({"error": "未配置 DeepSeek Key"}), 503
        body = {
            "model": "deepseek-v4-flash",
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT + "你只能看到图片的OCR文字，看不到图片本身；不要编造图里不存在的视觉细节。"},
                {"role": "user", "content": "图片OCR文字：\n" + ocr + "\n\n用户问题：" + user_q},
            ],
            "max_tokens": 800,
            "temperature": 0.4,
            "stream": False,
            "thinking": {"type": "disabled"},
        }
        t0 = time.time()
        r = requests.post(DEEPSEEK_BASE.rstrip("/") + "/chat/completions",
                          headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                          json=body, timeout=(15, 120))
        if r.status_code != 200:
            return jsonify({"error": "模型读图失败：" + r.text[:180]}), 502
        d = r.json()
        answer = (((d.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if not answer:
            return jsonify({"error": "模型没有返回内容"}), 502
        return jsonify({"text": answer, "ocr": ocr[:1200], "model": "DeepSeek V4 Flash（OCR 看图）",
                        "elapsed_ms": int((time.time() - t0) * 1000)})
    except Exception as e:
        return jsonify({"error": "看图失败：" + type(e).__name__ + "：" + str(e)[:140]}), 503
    finally:
        try:
            os.remove(path)
        except Exception:
            pass


@app.route("/api/qr")
def api_qr():
    try:
        import qrcode
        url = request.args.get("url") or request.host_url
        img = qrcode.make(url)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(buf.getvalue(), mimetype="image/png")
    except Exception as e:
        return jsonify({"error": str(e)[:80]}), 500


@app.route("/api/health")
def api_health():
    return jsonify({"ok": True, "key_ready": bool(deepseek_key()), "models": len(visible_models()), "port": PORT})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(silent=True) or {}
    text = (data.get("message") or "").strip()
    if not text:
        return jsonify({"error": "先说一句要办什么"}), 400
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "?").split(",")[0].strip()
    if not allowed(ip):
        return jsonify({"error": "演示请求有点快，请一分钟后再试"}), 429
    chosen, reason = choose_model(text, data.get("model") or "auto")
    if PUBLIC_ONLY and MODELS.get(chosen, {}).get("local") and not MODELS.get(chosen, {}).get("public_only"):
        chosen, reason = "deepseek-v4-flash", "公网版未接本地模型，已自动改用快速模型"
    spec = MODELS[chosen]
    t0 = time.time()

    def generate():
        yield sse({"type": "start", "model": chosen, "label": spec["label"], "tag": spec.get("tag"),
                   "reason": reason, "local": bool(spec.get("local"))})
        if spec["provider"] == "deepseek":
            yield from deepseek_stream(spec, text)
        elif spec["provider"] == "claude_code":
            yield from claude_code_stream(spec, text)
        else:
            yield from ollama_stream(spec, text)
        elapsed = int((time.time() - t0) * 1000)
        yield sse({"type": "done", "elapsed_ms": elapsed, "model": chosen})
        log_usage({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "model": chosen, "chars": len(text),
                   "elapsed_ms": elapsed, "route": reason, "ip": ip})

    return Response(stream_with_context(generate()), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.route("/manifest.webmanifest")
def manifest():
    return send_from_directory(os.path.join(BASE, "static"), "manifest.webmanifest", mimetype="application/manifest+json")


@app.route("/icon-<int:size>.png")
def icon(size):
    name = "icon-192.png" if size < 400 else "icon-512.png"
    return send_from_directory(os.path.join(BASE, "static"), name)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, threaded=True, use_reloader=False)
