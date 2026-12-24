# -*- coding: utf-8 -*-
"""阿福AI · AI 入口 MVP
一个入口（手机+PC 同一个链接） + 一个KEY（统一模型网关） + 自动路由
真实调用：DeepSeek 全系 + 本地 Ollama；更多厂商接口按同一 KEY 扩展。
"""
import io
import json
import os
import socket
import sqlite3
import time
from collections import defaultdict, deque
from datetime import date

import requests
from flask import Flask, Response, jsonify, render_template, request, send_from_directory, stream_with_context

BASE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE, "templates"), static_folder=os.path.join(BASE, "static"))

DEEPSEEK_BASE = os.environ.get("DEEPSEEK_BASE", "https://api.deepseek.com")
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434")
USAGE_LOG = os.path.join(BASE, "usage.jsonl")
PORT = int(os.environ.get("MVP_PORT", "3007"))
PUBLIC_ONLY = os.environ.get("AFU_PUBLIC", "") == "1"  # 云端部署：不暴露不可用的本地 Ollama 模型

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
    "local-afu2": {
        "provider": "ollama", "model": "afu2:latest", "label": "本地 Qwen 1.8B",
        "tag": "本地", "desc": "离线、隐私任务（本机 Ollama）", "max_tokens": 400, "local": True,
    },
    "local-afu": {
        "provider": "ollama", "model": "afu:latest", "label": "本地 Qwen 0.5B",
        "tag": "本地极速", "desc": "极短问答（本机 Ollama）", "max_tokens": 250, "local": True,
    },
}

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
    if len(q) >= 20:
        return False
    q.append(now)
    today = date.today().isoformat()
    if _daily["day"] != today:
        _daily.update({"day": today, "count": 0})
    if _daily["count"] >= 800:
        return False
    _daily["count"] += 1
    return True


def choose_model(text, requested):
    if requested and requested != "auto" and requested in MODELS:
        return requested, "你手动选了 " + MODELS[requested]["label"]
    t = (text or "").strip()
    if any(k in t for k in ("代码", "编程", "脚本", "报错", "算法", "架构", "方案", "策划", "报告",
                            "标书", "合同", "预算", "商业计划", "分析", "PPT", "ppt", "长文")) or len(t) > 300:
        return "deepseek-v4-pro", "复杂任务：自动用专家模型，保证质量"
    if any(k in t for k in ("翻译", "总结", "摘要", "润色", "改写", "文案", "朋友圈", "标题", "邮件", "简短", "一句话")) or len(t) <= 20:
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
        "models": [{"id": k, **v} for k, v in MODELS.items() if not (PUBLIC_ONLY and v.get("local"))],
        "auto": {"label": "自动（推荐）", "desc": "按任务自动选：复杂上专家，简单用快速"},
        "provider": "DeepSeek + 本地 Ollama",
        "key_ready": bool(deepseek_key()),
        "local_ready": not PUBLIC_ONLY,
        "lan_url": "http://%s:%d/" % (lan_ip(), PORT),
    })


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
    return jsonify({"ok": True, "key_ready": bool(deepseek_key()), "models": len(MODELS), "port": PORT})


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
    if PUBLIC_ONLY and MODELS.get(chosen, {}).get("local"):
        chosen, reason = "deepseek-v4-flash", "公网版未接本地模型，已自动改用快速模型"
    spec = MODELS[chosen]
    t0 = time.time()

    def generate():
        yield sse({"type": "start", "model": chosen, "label": spec["label"], "tag": spec.get("tag"),
                   "reason": reason, "local": bool(spec.get("local"))})
        if spec["provider"] == "deepseek":
            yield from deepseek_stream(spec, text)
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
