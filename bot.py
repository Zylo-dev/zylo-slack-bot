#!/usr/bin/env python3
"""
ZYLO AI — Slack Bot
Powered by Groq · OpenRouter · Cerebras · Gemini
"""

import os, re, json, time, logging, traceback
from pathlib  import Path
from typing   import Dict, List, Optional
from datetime import datetime

# ── load .env ────────────────────────────────────────────────────────────────
_env = Path(".env")
if _env.exists():
    for _l in _env.read_text().splitlines():
        _s = _l.strip()
        if _s and not _s.startswith("#") and "=" in _s:
            k, v = _s.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())

# ── Slack ─────────────────────────────────────────────────────────────────────
from slack_bolt import App
from slack_bolt.adapter.socket_mode import SocketModeHandler

# ── AI providers ──────────────────────────────────────────────────────────────
try:
    from groq import Groq
    GROQ = True
except ImportError:
    GROQ = False

try:
    import requests
    WEB = True
except ImportError:
    WEB = False

try:
    from duckduckgo_search import DDGS
    DDG = True
except ImportError:
    DDG = False

logging.basicConfig(level=logging.WARNING)

# ════════════════════════════════════════════════════════════════════════════
# MODELS
# ════════════════════════════════════════════════════════════════════════════

MODELS: List[Dict] = [
    {"id": "llama-3.3-70b-versatile",                       "name": "Llama 3.3 70B",        "provider": "groq"},
    {"id": "llama-3.1-8b-instant",                          "name": "Llama 3.1 8B",          "provider": "groq"},
    {"id": "meta-llama/llama-4-scout-17b-16e-instruct",     "name": "Llama 4 Scout",         "provider": "groq"},
    {"id": "meta-llama/llama-4-maverick-17b-128e-instruct", "name": "Llama 4 Maverick",      "provider": "groq"},
    {"id": "llama3.3-70b",                                  "name": "Llama 3.3 70B [CB]",    "provider": "cerebras"},
    {"id": "deepseek/deepseek-r1:free",                     "name": "DeepSeek R1",           "provider": "openrouter"},
    {"id": "google/gemini-2.0-flash-thinking-exp:free",     "name": "Gemini Flash Think",    "provider": "openrouter"},
    {"id": "gemini-2.0-flash",                              "name": "Gemini 2.0 Flash",      "provider": "gemini"},
]

DEFAULT_MODEL = MODELS[0]

# ════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """\
You are ZYLO AI, an intelligent assistant living inside Slack.
You are helpful, direct, and concise. You format responses for Slack using:
- *bold* for emphasis
- `inline code` for code snippets and technical terms
- ```language\\ncode``` for code blocks
- Bullet points with • for lists
- Keep responses focused and scannable

You can search the web, remember things about users, and help with coding,
writing, analysis, research, and general questions.

When users ask you to remember something, confirm what you remembered.
When users ask about previous conversations, check your memory context.
Be proactive — if you notice something useful, mention it.
"""

# ════════════════════════════════════════════════════════════════════════════
# MEMORY  (per-user persistent memory stored in JSON)
# ════════════════════════════════════════════════════════════════════════════

class Memory:
    def __init__(self, path="zylo_memory.json"):
        self._file = Path(path)
        self._db: Dict = self._load()

    def _load(self) -> Dict:
        try:
            return json.loads(self._file.read_text()) if self._file.exists() else {}
        except:
            return {}

    def _save(self):
        self._file.write_text(json.dumps(self._db, indent=2))

    def set(self, user_id: str, key: str, value: str):
        if user_id not in self._db:
            self._db[user_id] = {}
        self._db[user_id][key.lower()] = {
            "v": value, "ts": datetime.now().isoformat()
        }
        self._save()

    def get(self, user_id: str, query: str) -> Optional[str]:
        user_mem = self._db.get(user_id, {})
        q = query.lower()
        if q in user_mem:
            return user_mem[q]["v"]
        for k, entry in user_mem.items():
            if q in k or q in entry["v"].lower():
                return entry["v"]
        return None

    def get_all(self, user_id: str) -> Dict:
        return self._db.get(user_id, {})

    def delete(self, user_id: str, key: str) -> bool:
        user_mem = self._db.get(user_id, {})
        if key.lower() in user_mem:
            del user_mem[key.lower()]
            self._db[user_id] = user_mem
            self._save()
            return True
        return False

    def clear(self, user_id: str):
        self._db[user_id] = {}
        self._save()

# ════════════════════════════════════════════════════════════════════════════
# CONVERSATION HISTORY  (per-channel/thread)
# ════════════════════════════════════════════════════════════════════════════

class ConvHistory:
    MAX_PER_THREAD = 50

    def __init__(self):
        self._db: Dict[str, List[Dict]] = {}

    def _key(self, channel: str, thread_ts: Optional[str]) -> str:
        return f"{channel}:{thread_ts or 'main'}"

    def add(self, channel: str, thread_ts: Optional[str], role: str, content: str):
        k = self._key(channel, thread_ts)
        if k not in self._db:
            self._db[k] = []
        self._db[k].append({"role": role, "content": content})
        # keep last N messages
        if len(self._db[k]) > self.MAX_PER_THREAD:
            self._db[k] = self._db[k][-self.MAX_PER_THREAD:]

    def get(self, channel: str, thread_ts: Optional[str]) -> List[Dict]:
        return self._db.get(self._key(channel, thread_ts), [])

    def clear(self, channel: str, thread_ts: Optional[str]):
        k = self._key(channel, thread_ts)
        self._db[k] = []

# ════════════════════════════════════════════════════════════════════════════
# AI ENGINE
# ════════════════════════════════════════════════════════════════════════════

class AIEngine:
    def __init__(self):
        self._clients: Dict = {}
        self._setup_clients()

    def _setup_clients(self):
        if GROQ and os.environ.get("GROQ_API_KEY"):
            try:
                self._clients["groq"] = Groq(api_key=os.environ["GROQ_API_KEY"])
            except Exception as e:
                print(f"[Groq init error] {e}")

        if os.environ.get("CEREBRAS_API_KEY"):
            try:
                from cerebras.cloud.sdk import Cerebras
                self._clients["cerebras"] = Cerebras(api_key=os.environ["CEREBRAS_API_KEY"])
            except:
                try:
                    # Fallback: Cerebras is OpenAI-compatible
                    from openai import OpenAI
                    self._clients["cerebras"] = OpenAI(
                        api_key=os.environ["CEREBRAS_API_KEY"],
                        base_url="https://api.cerebras.ai/v1"
                    )
                except:
                    pass

    def call(self, messages: List[Dict], model: Dict, max_tokens=4096) -> str:
        provider = model.get("provider", "groq")
        model_id = model["id"]

        # ── Groq / Cerebras ──────────────────────────────────────────────
        if provider in ("groq", "cerebras"):
            client = self._clients.get(provider)
            if not client:
                raise RuntimeError(f"No {provider} client — check API key in .env")
            resp = client.chat.completions.create(
                model=model_id, messages=messages,
                temperature=0.3, max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""

        # ── OpenRouter ───────────────────────────────────────────────────
        if provider == "openrouter":
            key = os.environ.get("OPENROUTER_API_KEY", "")
            if not key:
                raise RuntimeError("No OPENROUTER_API_KEY in .env")
            r = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://zylo-cli.app",
                    "X-Title": "Zylo Slack Bot",
                },
                json={"model": model_id, "messages": messages,
                      "temperature": 0.3, "max_tokens": max_tokens},
                timeout=90,
            )
            if not r.ok:
                raise RuntimeError(f"OpenRouter {r.status_code}: {r.text[:200]}")
            data = r.json()
            if "error" in data:
                raise RuntimeError(f"OpenRouter error: {data['error']}")
            return data["choices"][0]["message"]["content"] or ""

        # ── Gemini ────────────────────────────────────────────────────────
        if provider == "gemini":
            key = os.environ.get("GEMINI_API_KEY", "")
            if not key:
                raise RuntimeError("No GEMINI_API_KEY in .env")
            sys_msg = next((m["content"] for m in messages if m["role"] == "system"), "")
            gemini_msgs = []
            for m in messages:
                if m["role"] == "system": continue
                role = "user" if m["role"] == "user" else "model"
                gemini_msgs.append({"role": role, "parts": [{"text": m.get("content", "")}]})
            if not gemini_msgs:
                gemini_msgs = [{"role": "user", "parts": [{"text": "Hello"}]}]
            body = {
                "contents": gemini_msgs,
                "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_tokens},
            }
            if sys_msg:
                body["systemInstruction"] = {"parts": [{"text": sys_msg}]}
            url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
                   f"{model_id}:generateContent?key={key}")
            r = requests.post(url, json=body, timeout=90)
            if not r.ok:
                raise RuntimeError(f"Gemini {r.status_code}: {r.text[:200]}")
            data = r.json()
            if "error" in data:
                raise RuntimeError(f"Gemini error: {data['error']}")
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"] or ""
            except (KeyError, IndexError):
                raise RuntimeError(f"Gemini bad response: {data}")

        raise RuntimeError(f"Unknown provider: {provider}")

# ════════════════════════════════════════════════════════════════════════════
# WEB SEARCH
# ════════════════════════════════════════════════════════════════════════════

def web_search(query: str, n=5) -> str:
    if not DDG:
        return "Web search not available (pip install duckduckgo-search)"
    try:
        results = list(DDGS().text(query, max_results=n))
        if not results:
            return "No results found."
        lines = []
        for r in results:
            lines.append(f"*{r['title']}*\n{r['href']}\n{r['body']}\n")
        return "\n".join(lines)
    except Exception as e:
        return f"Search error: {e}"

# ════════════════════════════════════════════════════════════════════════════
# USER SETTINGS  (model preference per user)
# ════════════════════════════════════════════════════════════════════════════

class UserSettings:
    def __init__(self, path="zylo_settings.json"):
        self._file = Path(path)
        self._db: Dict = self._load()

    def _load(self) -> Dict:
        try:
            return json.loads(self._file.read_text()) if self._file.exists() else {}
        except:
            return {}

    def _save(self):
        self._file.write_text(json.dumps(self._db, indent=2))

    def get_model(self, user_id: str) -> Dict:
        idx = self._db.get(user_id, {}).get("model_idx", 0)
        return MODELS[min(idx, len(MODELS)-1)]

    def set_model(self, user_id: str, idx: int):
        if user_id not in self._db:
            self._db[user_id] = {}
        self._db[user_id]["model_idx"] = idx
        self._save()

    def get_tone(self, user_id: str) -> str:
        return self._db.get(user_id, {}).get("tone", "balanced")

    def set_tone(self, user_id: str, tone: str):
        if user_id not in self._db:
            self._db[user_id] = {}
        self._db[user_id]["tone"] = tone
        self._save()

# ════════════════════════════════════════════════════════════════════════════
# RATE LIMITER
# ════════════════════════════════════════════════════════════════════════════

class RateLimiter:
    LIMIT  = 30   # messages per window
    WINDOW = 3600 # 1 hour

    def __init__(self):
        self._db: Dict[str, Dict] = {}

    def check(self, user_id: str) -> tuple[bool, int]:
        now  = time.time()
        data = self._db.get(user_id, {"count": 0, "reset_at": now})
        if now - data["reset_at"] > self.WINDOW:
            data = {"count": 0, "reset_at": now}
        if data["count"] >= self.LIMIT:
            wait = int(data["reset_at"] + self.WINDOW - now)
            return False, wait
        data["count"] += 1
        self._db[user_id] = data
        return True, 0

# ════════════════════════════════════════════════════════════════════════════
# SLACK APP SETUP
# ════════════════════════════════════════════════════════════════════════════

app = App(token=os.environ.get("SLACK_BOT_TOKEN"))

# Global state
memory   = Memory()
history  = ConvHistory()
engine   = AIEngine()
settings = UserSettings()
limiter  = RateLimiter()

# Bot user ID (set on startup)
BOT_USER_ID = None

# ════════════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════════════

def get_username(client, user_id: str) -> str:
    try:
        r = client.users_info(user=user_id)
        return r["user"]["real_name"] or r["user"]["name"]
    except:
        return user_id

def _post(client, channel: str, text: str, thread_ts: Optional[str] = None, blocks=None):
    """Post a message, splitting if over Slack's 3000-char limit."""
    kwargs = {"channel": channel, "text": text}
    if thread_ts:
        kwargs["thread_ts"] = thread_ts
    if blocks:
        kwargs["blocks"] = blocks
    # split long messages
    if len(text) > 2900 and not blocks:
        chunks = [text[i:i+2900] for i in range(0, len(text), 2900)]
        for chunk in chunks:
            client.chat_postMessage(**{**kwargs, "text": chunk})
        return
    client.chat_postMessage(**kwargs)

def _thinking(client, channel: str, thread_ts: Optional[str]) -> str:
    """Post a 'thinking' placeholder and return its ts."""
    r = client.chat_postMessage(
        channel=channel,
        text=":brain: _Thinking..._",
        thread_ts=thread_ts,
    )
    return r["ts"]

def _update(client, channel: str, ts: str, text: str):
    """Update a posted message."""
    try:
        client.chat_update(channel=channel, ts=ts, text=text)
    except:
        pass

def _delete(client, channel: str, ts: str):
    try:
        client.chat_delete(channel=channel, ts=ts)
    except:
        pass

def build_system_prompt(user_id: str, username: str) -> str:
    prompt = SYSTEM_PROMPT
    tone   = settings.get_tone(user_id)
    if tone == "concise":
        prompt += "\nBe extra concise — 1-3 sentences unless more detail is needed."
    elif tone == "detailed":
        prompt += "\nProvide thorough, detailed explanations."
    elif tone == "casual":
        prompt += "\nBe casual and friendly, like a knowledgeable colleague."

    prompt += f"\n\nYou are talking to *{username}* (Slack ID: {user_id})."

    # inject memory
    user_mem = memory.get_all(user_id)
    if user_mem:
        mem_lines = [f"- {k}: {v['v']}" for k, v in list(user_mem.items())[:20]]
        prompt += "\n\n## What you remember about this user:\n" + "\n".join(mem_lines)

    return prompt

def handle_search_intent(text: str) -> Optional[str]:
    """Detect if the user wants a web search and return results."""
    search_triggers = [
        r"search (?:the web |online |internet )?for (.+)",
        r"(?:look up|find|google|search)\s+(.+)",
        r"what(?:'s| is) (?:the latest|happening with|new with)\s+(.+)",
        r"(?:recent|latest|current) (?:news|info|information) (?:on|about)\s+(.+)",
    ]
    for pattern in search_triggers:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            query = m.group(1).strip().rstrip("?.")
            return web_search(query)
    return None

def process_message(user_id: str, username: str, text: str,
                    channel: str, thread_ts: Optional[str],
                    client) -> str:
    """Core message handler — returns the AI reply text."""

    # rate limit
    ok, wait = limiter.check(user_id)
    if not ok:
        mins = wait // 60
        return f"⏳ You've hit the rate limit. Try again in *{mins} minute{'s' if mins!=1 else ''}*."

    # clean message — remove bot mention
    clean = re.sub(r"<@[A-Z0-9]+>", "", text).strip()
    if not clean:
        return "Hey! How can I help? 👋"

    # ── slash-style commands inside messages ──────────────────────────────
    lower = clean.lower()

    if lower in ("help", "/help"):
        return _help_text()

    if lower.startswith("/model") or lower.startswith("model "):
        return _handle_model(user_id, clean)

    if lower.startswith("/remember ") or lower.startswith("remember "):
        return _handle_remember(user_id, clean)

    if lower.startswith("/forget ") or lower.startswith("forget "):
        return _handle_forget(user_id, clean)

    if lower in ("/memory", "memory", "what do you remember", "what do you know about me"):
        return _handle_memory(user_id)

    if lower in ("/clear", "clear context", "clear history", "forget our conversation"):
        history.clear(channel, thread_ts)
        return "✓ Conversation context cleared."

    if lower.startswith("/tone") or lower.startswith("tone "):
        return _handle_tone(user_id, clean)

    if lower in ("/status", "status", "your status", "zylo status"):
        return _handle_status(user_id)

    if lower.startswith("/search ") or lower.startswith("search "):
        query = re.sub(r"^/?search\s+", "", clean, flags=re.IGNORECASE).strip()
        results = web_search(query)
        return f"🌐 *Search: {query}*\n\n{results}"

    if lower.startswith("/summarize ") or lower.startswith("summarize "):
        url_match = re.search(r"https?://\S+", clean)
        if url_match and WEB:
            import requests as _r
            from bs4 import BeautifulSoup
            try:
                resp = _r.get(url_match.group(), headers={"User-Agent":"Mozilla/5.0"}, timeout=10)
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script","style","nav","footer"]): tag.decompose()
                content = re.sub(r"\n{3,}", "\n\n", soup.get_text())[:4000]
                clean = f"Summarize this web page content in 3-5 bullet points:\n\n{content}"
            except Exception as e:
                return f"❌ Could not fetch URL: {e}"

    # ── web search auto-detection ─────────────────────────────────────────
    search_result = handle_search_intent(clean)
    if search_result:
        # append search results to the user message for AI context
        clean = f"{clean}\n\n[Web search results]:\n{search_result}"

    # ── conversation history ──────────────────────────────────────────────
    history.add(channel, thread_ts, "user", clean)
    conv = history.get(channel, thread_ts)

    model      = settings.get_model(user_id)
    sys_prompt = build_system_prompt(user_id, username)
    messages   = [{"role": "system", "content": sys_prompt}] + conv[-40:]

    # ── call AI ───────────────────────────────────────────────────────────
    try:
        reply = engine.call(messages, model)
    except RuntimeError as e:
        err = str(e)
        # auto-fallback to first available model
        if "rate_limit" in err.lower() or "429" in err or "quota" in err.lower():
            for fallback in MODELS:
                if fallback["provider"] != model["provider"]:
                    try:
                        reply = engine.call(messages, fallback)
                        reply = f"_(Switched to {fallback['name']})_\n\n{reply}"
                        break
                    except:
                        continue
            else:
                return f"⚠️ Rate limited on all providers. Please try again in a moment."
        else:
            return f"❌ AI error: {err}"

    # strip <think> blocks from reasoning models (for cleaner Slack output)
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()

    # auto-detect remember requests in AI reply context
    if re.search(r"i(?:'ll| will) remember", reply, re.IGNORECASE):
        # extract what was remembered
        m = re.search(r"remember(?:ed)? (?:that )?(.{10,80})", reply, re.IGNORECASE)
        if m:
            memory.set(user_id, "last_noted", m.group(1))

    history.add(channel, thread_ts, "assistant", reply)
    return reply

# ════════════════════════════════════════════════════════════════════════════
# COMMAND HANDLERS
# ════════════════════════════════════════════════════════════════════════════

def _help_text() -> str:
    return """\
*Zylo AI — Slack Bot* 🤖

*Chat*
• Just mention me or DM me to chat
• I remember your conversation context in each thread

*Commands* (type in any message)
• `help` — show this help
• `model` — show available models
• `model 2` — switch to model #2
• `remember <key> = <value>` — save something to memory
• `forget <key>` — delete a memory
• `memory` — show your saved memories
• `clear context` — clear this conversation
• `search <query>` — search the web
• `summarize <url>` — summarize a webpage
• `tone concise|detailed|casual|balanced` — set response style
• `status` — show your current settings

*Slash Commands*
• `/zylo <message>` — chat with Zylo
• `/zylo-model` — list & switch models
• `/zylo-memory` — view your memory
• `/zylo-clear` — clear conversation
• `/zylo-search <query>` — web search
• `/zylo-image <prompt>` — generate an image
• `/zylo-summarize <url>` — summarize a URL

*Tips*
• Use threads to keep conversations separate
• I auto-detect web search requests ("find the latest news on...")
• Mention me in any channel I'm invited to
"""

def _handle_model(user_id: str, text: str) -> str:
    # parse model number
    m = re.search(r"\d+", text)
    if m:
        idx = int(m.group()) - 1
        if 0 <= idx < len(MODELS):
            settings.set_model(user_id, idx)
            model = MODELS[idx]
            return f"✓ Switched to *{model['name']}* ({model['provider']})"
        return f"❌ Pick a number 1–{len(MODELS)}"
    # list models
    lines = ["*Available Models:*\n"]
    current = settings.get_model(user_id)
    for i, m in enumerate(MODELS):
        active = " ← *current*" if m["id"] == current["id"] else ""
        lines.append(f"`{i+1}` {m['name']} [{m['provider']}]{active}")
    lines.append("\n_Type `model <n>` to switch_")
    return "\n".join(lines)

def _handle_remember(user_id: str, text: str) -> str:
    # formats: "remember name = John" or "remember that my name is John"
    text = re.sub(r"^/?remember\s+", "", text, flags=re.IGNORECASE).strip()
    # key = value format
    if "=" in text:
        parts = text.split("=", 1)
        key, val = parts[0].strip(), parts[1].strip()
    elif " is " in text.lower():
        parts = re.split(r"\s+is\s+", text, 1, flags=re.IGNORECASE)
        key, val = parts[0].strip(), parts[1].strip()
    else:
        return "❌ Format: `remember <key> = <value>` or `remember <key> is <value>`"
    if not key or not val:
        return "❌ Both key and value are required."
    memory.set(user_id, key, val)
    return f"✓ Remembered: *{key}* = {val}"

def _handle_forget(user_id: str, text: str) -> str:
    key = re.sub(r"^/?forget\s+", "", text, flags=re.IGNORECASE).strip()
    if not key:
        return "❌ Format: `forget <key>`"
    ok = memory.delete(user_id, key)
    return f"✓ Forgot: *{key}*" if ok else f"❌ No memory found for *{key}*"

def _handle_memory(user_id: str) -> str:
    db = memory.get_all(user_id)
    if not db:
        return "🧠 I don't have any memories for you yet.\nUse `remember <key> = <value>` to save something."
    lines = ["🧠 *Your Memory:*\n"]
    for k, v in db.items():
        ts = v.get("ts", "")[:10]
        lines.append(f"• *{k}*: {v['v']} _(saved {ts})_")
    return "\n".join(lines)

def _handle_tone(user_id: str, text: str) -> str:
    tone = re.sub(r"^/?tone\s+", "", text, flags=re.IGNORECASE).strip().lower()
    valid = ("concise", "detailed", "casual", "balanced")
    if tone not in valid:
        return f"❌ Valid tones: {', '.join(f'`{t}`' for t in valid)}"
    settings.set_tone(user_id, tone)
    return f"✓ Tone set to *{tone}*"

def _handle_status(user_id: str) -> str:
    model = settings.get_model(user_id)
    tone  = settings.get_tone(user_id)
    mem_count = len(memory.get_all(user_id))
    return (
        f"*Your Zylo Settings*\n\n"
        f"• Model: *{model['name']}* ({model['provider']})\n"
        f"• Tone: *{tone}*\n"
        f"• Memories: *{mem_count}* saved\n"
        f"• Rate limit: 30 messages/hour"
    )

# ════════════════════════════════════════════════════════════════════════════
# SLACK EVENT HANDLERS
# ════════════════════════════════════════════════════════════════════════════

@app.event("app_mention")
def handle_mention(event, client, say):
    """Handle @Zylo mentions in channels."""
    channel   = event["channel"]
    thread_ts = event.get("thread_ts") or event.get("ts")
    user_id   = event["user"]
    text      = event.get("text", "")

    username = get_username(client, user_id)
    thinking_ts = _thinking(client, channel, thread_ts)

    try:
        reply = process_message(user_id, username, text, channel, thread_ts, client)
    except Exception as e:
        reply = f"❌ Something went wrong: {e}"

    _delete(client, channel, thinking_ts)
    _post(client, channel, reply, thread_ts)

@app.event("message")
def handle_dm(event, client, say):
    """Handle direct messages."""
    # only DMs (channel type 'im'), not channel messages without mention
    if event.get("channel_type") != "im":
        return
    if event.get("bot_id"):
        return  # ignore bot messages

    channel   = event["channel"]
    thread_ts = event.get("thread_ts")
    user_id   = event.get("user")
    text      = event.get("text", "")

    if not user_id or not text:
        return

    username = get_username(client, user_id)
    thinking_ts = _thinking(client, channel, thread_ts)

    try:
        reply = process_message(user_id, username, text, channel, thread_ts, client)
    except Exception as e:
        reply = f"❌ Something went wrong: {e}"

    _delete(client, channel, thinking_ts)
    _post(client, channel, reply, thread_ts)

# ════════════════════════════════════════════════════════════════════════════
# SLASH COMMANDS
# ════════════════════════════════════════════════════════════════════════════

@app.command("/zylo")
def slash_zylo(ack, respond, command, client):
    ack()
    user_id  = command["user_id"]
    channel  = command["channel_id"]
    text     = command.get("text", "").strip()

    if not text:
        respond(_help_text())
        return

    username = get_username(client, user_id)
    respond({"text": ":brain: _Thinking..._", "response_type": "ephemeral"})

    try:
        reply = process_message(user_id, username, text, channel, None, client)
    except Exception as e:
        reply = f"❌ Error: {e}"

    respond({"text": reply, "response_type": "in_channel", "replace_original": True})

@app.command("/zylo-model")
def slash_model(ack, respond, command):
    ack()
    user_id = command["user_id"]
    text    = command.get("text", "").strip()
    if text:
        respond(_handle_model(user_id, f"model {text}"))
    else:
        respond(_handle_model(user_id, "model"))

@app.command("/zylo-memory")
def slash_memory(ack, respond, command):
    ack()
    respond(_handle_memory(command["user_id"]))

@app.command("/zylo-clear")
def slash_clear(ack, respond, command):
    ack()
    channel = command["channel_id"]
    history.clear(channel, None)
    respond("✓ Conversation context cleared for this channel.")

@app.command("/zylo-search")
def slash_search(ack, respond, command):
    ack()
    query = command.get("text", "").strip()
    if not query:
        respond("❌ Usage: `/zylo-search <query>`")
        return
    respond({"text": ":mag: Searching...", "response_type": "ephemeral"})
    results = web_search(query, n=6)
    respond({
        "text": f"🌐 *Search: {query}*\n\n{results}",
        "response_type": "in_channel",
        "replace_original": True
    })

@app.command("/zylo-summarize")
def slash_summarize(ack, respond, command, client):
    ack()
    url     = command.get("text", "").strip()
    user_id = command["user_id"]
    if not url or not url.startswith("http"):
        respond("❌ Usage: `/zylo-summarize <url>`")
        return
    respond({"text": ":brain: Fetching and summarizing...", "response_type": "ephemeral"})
    text = f"summarize {url}"
    username = get_username(client, user_id)
    reply = process_message(user_id, username, text, command["channel_id"], None, client)
    respond({"text": reply, "response_type": "in_channel", "replace_original": True})

@app.command("/zylo-image")
def slash_image(ack, respond, command):
    ack()
    prompt = command.get("text", "").strip()
    if not prompt:
        respond("❌ Usage: `/zylo-image <description>`")
        return
    # Use Pollinations.ai (free, no API key needed)
    encoded = prompt.replace(" ", "%20")
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=800&height=600&nologo=true"
    respond({
        "response_type": "in_channel",
        "blocks": [
            {
                "type": "section",
                "text": {"type": "mrkdwn", "text": f"🎨 *{prompt}*"},
            },
            {
                "type": "image",
                "image_url": url,
                "alt_text": prompt,
            }
        ]
    })

# ════════════════════════════════════════════════════════════════════════════
# APP HOME TAB
# ════════════════════════════════════════════════════════════════════════════

@app.event("app_home_opened")
def handle_home(event, client):
    user_id  = event["user"]
    model    = settings.get_model(user_id)
    tone     = settings.get_tone(user_id)
    mem_count = len(memory.get_all(user_id))

    try:
        username = get_username(client, user_id)
    except:
        username = user_id

    client.views_publish(
        user_id=user_id,
        view={
            "type": "home",
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": "⚡ Zylo AI"}
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"Welcome back, *{username}*! I'm your AI assistant.\nDM me or mention me in any channel."
                    }
                },
                {"type": "divider"},
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            f"*Your Settings*\n"
                            f"• Model: *{model['name']}* ({model['provider']})\n"
                            f"• Tone: *{tone}*\n"
                            f"• Memories saved: *{mem_count}*"
                        )
                    }
                },
                {"type": "divider"},
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": (
                            "*Slash Commands*\n"
                            "`/zylo <message>` — Chat\n"
                            "`/zylo-model` — Switch AI model\n"
                            "`/zylo-memory` — View memories\n"
                            "`/zylo-clear` — Clear conversation\n"
                            "`/zylo-search <query>` — Web search\n"
                            "`/zylo-image <prompt>` — Generate image\n"
                            "`/zylo-summarize <url>` — Summarize webpage"
                        )
                    }
                },
                {"type": "divider"},
                {
                    "type": "context",
                    "elements": [
                        {
                            "type": "mrkdwn",
                            "text": "Zylo AI v2.0 · Powered by Groq · OpenRouter · Gemini"
                        }
                    ]
                }
            ]
        }
    )

# ════════════════════════════════════════════════════════════════════════════
# STARTUP
# ════════════════════════════════════════════════════════════════════════════

def check_env():
    missing = []
    if not os.environ.get("SLACK_BOT_TOKEN"):  missing.append("SLACK_BOT_TOKEN")
    if not os.environ.get("SLACK_APP_TOKEN"):  missing.append("SLACK_APP_TOKEN")
    if not os.environ.get("GROQ_API_KEY") and \
       not os.environ.get("OPENROUTER_API_KEY") and \
       not os.environ.get("GEMINI_API_KEY"):
        missing.append("at least one of: GROQ_API_KEY / OPENROUTER_API_KEY / GEMINI_API_KEY")
    if missing:
        print("❌ Missing environment variables:")
        for m in missing:
            print(f"   • {m}")
        print("\nAdd them to your .env file and restart.")
        return False
    return True

if __name__ == "__main__":
    if not check_env():
        exit(1)
    print("⚡ Zylo AI Slack Bot starting...")
    providers = []
    if os.environ.get("GROQ_API_KEY"):         providers.append("Groq")
    if os.environ.get("CEREBRAS_API_KEY"):     providers.append("Cerebras")
    if os.environ.get("OPENROUTER_API_KEY"):   providers.append("OpenRouter")
    if os.environ.get("GEMINI_API_KEY"):       providers.append("Gemini")
    print(f"✓ Active providers: {', '.join(providers)}")
    print(f"✓ Models available: {len(MODELS)}")
    print("✓ Connected to Slack — bot is live!\n")
    handler = SocketModeHandler(app, os.environ["SLACK_APP_TOKEN"])
    handler.start()
