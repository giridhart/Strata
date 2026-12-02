"""serve/js_sandbox.py - Embedded QuickJS Execution Sandbox for MCP Code Mode.

Provides a fast, memory-safe, hermetically sandboxed JavaScript (ES6) execution environment:
- Powered by QuickJS (zero host filesystem, network, or OS access by default).
- Native C-level wall-clock timeout enforcement via `Context.set_time_limit()` (catches every loop,
  recursion, regex, and heavy allocation) plus mid-execution cancellation forwarding to MCP calls.
- Per-session thread locking (safe for concurrent requests) and state persistence across turns,
  including top-level `const`/`let` redeclaration promotion so LLM retries don't fail with SyntaxError.
- Pre-injected `mcp.<server>.<tool>(args)` transparent proxy with schema-aware positional args,
  `mcp.call()`, `mcp.list_tools()`, `mcp.search()`, `.data` JSON auto-parsing, error throwing, and
  vision image passthrough.
- Safe object/array formatting in `console.log`/`warn`/`error` (no more `[object Object]`).
- Bounded output preview + session variable tracking.
"""
from __future__ import annotations

import inspect
import json
import re
import threading
import time
from typing import Any

try:
    import quickjs
    HAS_QUICKJS = True
except ImportError:
    quickjs = None
    HAS_QUICKJS = False

DEFAULT_SESSION_TTL_S = 900.0  # 15 minutes
MAX_SESSIONS = 100
MAX_JS_OUTPUT_CHARS = 16_000
MAX_JS_LOG_ENTRIES = 500
MAX_JS_SINGLE_LOG_CHARS = 4_000


def strip_markdown_fences(code: str) -> str:
    """Strips markdown code block wrappers (e.g. ```javascript ... ```) or XML prompt tags."""
    s = code.strip()
    s = re.sub(r"^\s*<tool_call>\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*</tool_call>\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\s*<function=[^>]+>\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*</function>\s*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^\s*<parameter=[^>]+>\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*</parameter>\s*$", "", s, flags=re.IGNORECASE)
    s = s.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return s


def inject_js_loop_guards(code: str, max_iters: int = 2_000_000) -> str:
    """Lexer-aware loop guard injector for JS code that calls into Python MCP bridges.

    QuickJS's Python binding (`python-quickjs`) raises `InternalError: Can not call into Python
    with a time limit set` when `set_time_limit()` is active during an `add_callable` invocation.
    For code that calls `mcp.*`, we inject a fast pure-JS iteration + wall-clock (`Date.now()`)
    guard into `while (...) {`, `for (...) {`, and `do {` blocks while skipping strings, template
    literals, and comments, and matching balanced parentheses.
    """
    guard = (
        f" if ((++globalThis._st_loop & 1023) === 0 && "
        f"(globalThis._st_loop > {max_iters} || (globalThis.__st_deadline_ms > 0 && Date.now() >= globalThis.__st_deadline_ms))) "
        f"throw new Error('TimeoutError: Loop limit or timeout exceeded in Code Mode'); "
    )
    out: list[str] = []
    i = 0
    n = len(code)
    in_q: str | None = None
    esc = False
    in_line_comment = False
    in_block_comment = False

    def _is_ident(ch: str) -> bool:
        return ch.isalnum() or ch in ("_", "$")

    def _skip_ws_and_comments(pos: int) -> int:
        while pos < n:
            if code[pos].isspace():
                pos += 1
            elif pos + 1 < n and code[pos] == "/" and code[pos + 1] == "/":
                nl = code.find("\n", pos + 2)
                pos = n if nl == -1 else nl + 1
            elif pos + 1 < n and code[pos] == "/" and code[pos + 1] == "*":
                end = code.find("*/", pos + 2)
                pos = n if end == -1 else end + 2
            else:
                break
        return pos

    def _find_matching_paren(pos: int) -> int:
        depth = 0
        q: str | None = None
        e = False
        while pos < n:
            c = code[pos]
            if q is not None:
                if e:
                    e = False
                elif c == "\\":
                    e = True
                elif c == q:
                    q = None
            else:
                if c in ('"', "'", "`"):
                    q = c
                elif c == "(":
                    depth += 1
                elif c == ")":
                    depth -= 1
                    if depth == 0:
                        return pos
            pos += 1
        return -1

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            out.append(ch)
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                out.append("*/")
                i += 2
                continue
            out.append(ch)
            i += 1
            continue
        if in_q is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = None
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            out.append("//")
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            out.append("/*")
            i += 2
            continue
        if ch in ('"', "'", "`"):
            in_q = ch
            out.append(ch)
            i += 1
            continue

        prev_ch = code[i - 1] if i > 0 else ""
        if not _is_ident(prev_ch) and prev_ch != ".":
            if (code.startswith("while", i) or code.startswith("for", i)):
                kw_len = 5 if code.startswith("while", i) else 3
                after = i + kw_len
                if after < n and not _is_ident(code[after]):
                    p = _skip_ws_and_comments(after)
                    if p < n and code[p] == "(":
                        close_p = _find_matching_paren(p)
                        if close_p != -1:
                            b = _skip_ws_and_comments(close_p + 1)
                            if b < n and code[b] == "{":
                                out.append(code[i:b + 1])
                                out.append(guard)
                                i = b + 1
                                continue
            elif code.startswith("do", i):
                after = i + 2
                if after < n and not _is_ident(code[after]):
                    b = _skip_ws_and_comments(after)
                    if b < n and code[b] == "{":
                        out.append(code[i:b + 1])
                        out.append(guard)
                        i = b + 1
                        continue

        out.append(ch)
        i += 1

    return "globalThis._st_loop = 0;\n" + "".join(out)


def _uses_mcp_bridge(code: str) -> bool:
    """Returns True if code references the `mcp` or `__mcp_call` bridge identifier."""
    return bool(re.search(r"\b(mcp|__mcp_call)\b", code))


def promote_top_level_decls(code: str) -> str:
    """Rewrites depth-0 `const` and `let` declarations to `var` outside strings/comments.

    In stateful QuickJS REPL sessions, LLMs routinely retry or refine code using `const x = ...`
    on turn 2 after declaring `const x = ...` on turn 1, which otherwise fails with
    `SyntaxError: redeclaration of 'x'`. Promoting only depth-0 bindings preserves block-scoped
    `const`/`let` inside functions, loops, and blocks while allowing seamless cross-turn updates.
    """
    out: list[str] = []
    i = 0
    n = len(code)
    brace = 0
    paren = 0
    bracket = 0
    in_q: str | None = None
    esc = False
    in_line_comment = False
    in_block_comment = False

    def _is_ident_char(ch: str) -> bool:
        return ch.isalnum() or ch in ("_", "$")

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            out.append(ch)
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                out.append("*/")
                i += 2
                continue
            out.append(ch)
            i += 1
            continue
        if in_q is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = None
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            out.append("//")
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            out.append("/*")
            i += 2
            continue
        if ch in ('"', "'", "`"):
            in_q = ch
            out.append(ch)
            i += 1
            continue

        if brace == 0 and paren == 0 and bracket == 0:
            prev_ch = code[i - 1] if i > 0 else ""
            if not _is_ident_char(prev_ch) and prev_ch != ".":
                promoted = False
                for kw in ("const", "let"):
                    kw_len = len(kw)
                    if code.startswith(kw, i):
                        after_idx = i + kw_len
                        if after_idx < n and code[after_idx].isspace():
                            # Look ahead past whitespace to ensure this starts a declaration (ident, `{`, `[`)
                            j = after_idx
                            while j < n and code[j].isspace():
                                j += 1
                            if j < n and (_is_ident_char(code[j]) or code[j] in ("{", "[")):
                                out.append("var")
                                i += kw_len
                                promoted = True
                                break
                if promoted:
                    continue

        if ch == "{":
            brace += 1
        elif ch == "}":
            brace = max(0, brace - 1)
        elif ch == "(":
            paren += 1
        elif ch == ")":
            paren = max(0, paren - 1)
        elif ch == "[":
            bracket += 1
        elif ch == "]":
            bracket = max(0, bracket - 1)

        out.append(ch)
        i += 1

    return "".join(out)


def attempt_js_syntax_repair(code: str, cx: Any = None) -> str:
    """Attempts lightweight auto-repair for common LLM JavaScript syntax slips like unclosed quotes, brackets, or parens."""
    pairs = {"(": ")", "[": "]", "{": "}"}
    inv = {v: k for k, v in pairs.items()}
    out = []
    stack: list[str] = []
    in_q = None
    esc = False
    in_line_comment = False
    in_block_comment = False

    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            out.append(ch)
        elif in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                out.append(ch)
                out.append(nxt)
                i += 2
                continue
            out.append(ch)
        elif in_q:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_q:
                in_q = None
            out.append(ch)
        else:
            if ch == "/" and nxt == "/":
                in_line_comment = True
                out.append(ch)
                out.append(nxt)
                i += 2
                continue
            elif ch == "/" and nxt == "*":
                in_block_comment = True
                out.append(ch)
                out.append(nxt)
                i += 2
                continue
            elif ch in ('"', "'", "`"):
                in_q = ch
                out.append(ch)
            elif ch in pairs:
                stack.append(pairs[ch])
                out.append(ch)
            elif ch in inv:
                if stack and stack[-1] == ch:
                    stack.pop()
                out.append(ch)
            elif ch == ";":
                # Semicolons are illegal inside array literals: close the unclosed array bracket before ';'
                patch = []
                while stack and stack[-1] == "]":
                    patch.append(stack.pop())
                if patch:
                    out.extend(patch)
                out.append(ch)
            else:
                out.append(ch)
        i += 1

    patch_end = (in_q or "") + ("*/" if in_block_comment else "") + "".join(reversed(stack))
    repaired = "".join(out) + patch_end

    if cx is not None:
        try:
            cx.eval("new Function(" + json.dumps(repaired) + ")")
            return repaired
        except Exception:
            pass
    return repaired


def _cap_output(text: str, max_chars: int = MAX_JS_OUTPUT_CHARS) -> str:
    """Caps large non-plot outputs with a head+tail preview."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    head_n = int(max_chars * 0.65)
    tail_n = max_chars - head_n - 96
    omitted = len(text) - head_n - tail_n
    return f"{text[:head_n].rstrip()}\n\n[... {omitted:,} chars omitted in sandbox preview ...]\n\n{text[-tail_n:].lstrip()}"


def _call_hub(hub: Any, tool_name: str, args: dict, cancel: threading.Event | None) -> Any:
    """Calls `hub.call(...)`, forwarding `cancel` when supported by the hub."""
    try:
        sig = inspect.signature(hub.call)
        params = list(sig.parameters.values())
        accepts_cancel = (
            any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
            or any(p.name == "cancel" for p in params)
            or len(params) >= 3
        )
    except (TypeError, ValueError):
        accepts_cancel = True

    if accepts_cancel:
        return hub.call(str(tool_name), args, cancel)
    return hub.call(str(tool_name), args)


class _JsSession:
    """Per-session QuickJS context + lock + active turn bindings."""

    def __init__(self, cx: Any, now: float):
        self.cx = cx
        self.last_used = now
        self.lock = threading.Lock()
        self.hub: Any = None
        self.cancel: threading.Event | None = None
        self.deadline: float = 0.0
        self.images: list[dict] = []


class QuickJSSandbox:
    """Stateful JavaScript sandbox managing isolated QuickJS contexts per session."""

    def __init__(self, ttl_s: float = DEFAULT_SESSION_TTL_S, max_sessions: int = MAX_SESSIONS):
        self.ttl_s = ttl_s
        self.max_sessions = max_sessions
        self.lock = threading.Lock()
        self._sessions: dict[str, _JsSession] = {}

    def _cleanup_expired(self, now: float) -> None:
        """Removes sessions that have exceeded the inactivity TTL."""
        expired = [sid for sid, sess in self._sessions.items() if (now - sess.last_used) > self.ttl_s]
        for sid in expired:
            self._sessions.pop(sid, None)

        if len(self._sessions) > self.max_sessions:
            sorted_sessions = sorted(self._sessions.items(), key=lambda kv: kv[1].last_used)
            to_remove = len(self._sessions) - self.max_sessions
            for sid, _ in sorted_sessions[:to_remove]:
                self._sessions.pop(sid, None)

    def reset_session(self, session_id: str | None = None) -> None:
        with self.lock:
            if session_id is None:
                self._sessions.clear()
            else:
                self._sessions.pop(session_id, None)

    def _init_session(self, now: float) -> _JsSession:
        if not HAS_QUICKJS:
            raise RuntimeError(
                "QuickJS is not installed. To use JavaScript Code Mode, install quickjs with: "
                "python -m pip install quickjs (or uv pip install quickjs)"
            )

        cx = quickjs.Context()
        # 32 MB heap limit
        cx.set_memory_limit(32 * 1024 * 1024)
        # 1 MB max call stack
        cx.set_max_stack_size(1024 * 1024)

        sess = _JsSession(cx, now)

        def host_mcp_call(tool_name: str, args_json: str) -> str:
            if sess.cancel is not None and sess.cancel.is_set():
                return json.dumps({"ok": False, "cancelled": True, "error": "execution stopped"})
            if sess.deadline > 0 and time.monotonic() >= sess.deadline:
                return json.dumps({"ok": False, "timed_out": True, "error": "Code Mode JavaScript execution timed out"})
            hub = sess.hub
            if hub is None:
                return json.dumps({"ok": False, "error": "MCP hub unavailable"})
            try:
                args = json.loads(args_json) if args_json else {}
                if not isinstance(args, dict):
                    args = {}
            except Exception as e:
                return json.dumps({"ok": False, "error": f"Invalid JSON arguments: {e}"})

            try:
                res = _call_hub(hub, str(tool_name), args, sess.cancel)
                if isinstance(res, dict):
                    imgs = res.get("images")
                    if isinstance(imgs, list) and imgs:
                        sess.images.extend(imgs)
                    # Build a compact JSON-safe response while preserving ok, text, result, and auto-parsed data
                    out_obj = dict(res)
                    out_obj.pop("images", None)
                    out_obj.pop("model_content", None)
                    if out_obj.get("ok") and "data" not in out_obj:
                        raw_txt = out_obj.get("text")
                        if isinstance(raw_txt, str):
                            st = raw_txt.strip()
                            if ((st.startswith(("{", "[")) and st.endswith(("}", "]")))
                                    or st in ("true", "false", "null")
                                    or (st and st.lstrip("-").isdigit())):
                                try:
                                    out_obj["data"] = json.loads(st)
                                except Exception:
                                    out_obj["data"] = raw_txt
                            else:
                                out_obj["data"] = raw_txt
                        else:
                            out_obj["data"] = raw_txt
                    return json.dumps(out_obj, ensure_ascii=False, default=str)
                return json.dumps({"ok": True, "text": str(res), "data": res}, ensure_ascii=False, default=str)
            except Exception as e:
                is_cancel = type(e).__name__ == "McpCancelled"
                return json.dumps(
                    {"ok": False, "cancelled": is_cancel, "error": str(e)},
                    ensure_ascii=False,
                )

        cx.add_callable("__mcp_call", host_mcp_call)

        prelude = f"""
        globalThis.__st_logs = [];
        globalThis.__st_tools = [];
        globalThis.__st_schemas = {{}};

        function __st_fmt(v) {{
            if (v === undefined) return 'undefined';
            if (v === null) return 'null';
            if (typeof v === 'string') return v;
            if (typeof v === 'number' || typeof v === 'boolean' || typeof v === 'bigint') return String(v);
            if (v instanceof Error) return v.stack || (v.name + ': ' + v.message);
            if (v instanceof Date) return v.toISOString();
            if (v instanceof Map) {{
                try {{ return JSON.stringify(Object.fromEntries(v)); }} catch (e) {{ return String(v); }}
            }}
            if (v instanceof Set) {{
                try {{ return JSON.stringify(Array.from(v)); }} catch (e) {{ return String(v); }}
            }}
            if (typeof v === 'object') {{
                try {{
                    const s = JSON.stringify(v);
                    if (s !== undefined) {{
                        return s.length > {MAX_JS_SINGLE_LOG_CHARS}
                            ? s.slice(0, {MAX_JS_SINGLE_LOG_CHARS}) + '... [truncated]'
                            : s;
                    }}
                }} catch (e) {{
                    return String(v);
                }}
            }}
            return String(v);
        }}

        function __st_push_log(prefix, args) {{
            if (globalThis.__st_logs.length >= {MAX_JS_LOG_ENTRIES}) {{
                if (globalThis.__st_logs.length === {MAX_JS_LOG_ENTRIES}) {{
                    globalThis.__st_logs.push('[... log output limit reached ...]');
                }}
                return;
            }}
            const msg = args.map(__st_fmt).join(' ');
            globalThis.__st_logs.push(prefix ? (prefix + msg) : msg);
        }}

        const console = {{
            log: (...args) => __st_push_log('', args),
            error: (...args) => __st_push_log('[error] ', args),
            warn: (...args) => __st_push_log('[warn] ', args),
            info: (...args) => __st_push_log('', args)
        }};

        function render_interactive_plot(fig) {{
            if (fig && typeof fig === 'object') {{
                const payload = {{
                    type: 'application/vnd.plotly.v1+json',
                    content: fig.data || fig.layout ? fig : {{ data: fig.data || [], layout: fig.layout || {{}} }}
                }};
                globalThis._last_plot = payload;
                return payload;
            }}
            throw new TypeError("render_interactive_plot() requires a figure object (with data/layout)");
        }}

        // Pythonism compatibility aliases for LLMs writing Python idioms in JS
        const True = true;
        const False = false;
        const None = null;
        const print = (...args) => console.log(...args);

        function len(x) {{
            if (x == null) return 0;
            if (typeof x.length === 'number') return x.length;
            if (typeof x.size === 'number') return x.size;
            if (typeof x === 'object') return Object.keys(x).length;
            return 0;
        }}

        function range(start, stop, step) {{
            if (stop === undefined) {{ stop = start; start = 0; }}
            if (step === undefined) {{ step = 1; }}
            const arr = [];
            if (step > 0) {{
                for (let i = start; i < stop; i += step) arr.push(i);
            }} else if (step < 0) {{
                for (let i = start; i > stop; i += step) arr.push(i);
            }}
            return arr;
        }}

        function __st_map_args(toolName, rawArgs) {{
            if (!rawArgs || rawArgs.length === 0) return {{}};
            if (rawArgs.length === 1 && rawArgs[0] && typeof rawArgs[0] === 'object' && !Array.isArray(rawArgs[0])) {{
                return rawArgs[0];
            }}
            const schema = globalThis.__st_schemas[toolName];
            const props = schema && schema.parameters && schema.parameters.properties
                ? Object.keys(schema.parameters.properties) : [];
            const mapped = {{}};
            for (let i = 0; i < rawArgs.length; i++) {{
                if (i < props.length) mapped[props[i]] = rawArgs[i];
            }}
            return mapped;
        }}

        function __st_invoke_mcp(targetName, argsObj) {{
            const resStr = __mcp_call(String(targetName), JSON.stringify(argsObj || {{}}));
            let parsed;
            try {{ parsed = JSON.parse(resStr); }} catch (e) {{ return resStr; }}
            if (parsed && parsed.ok === false) {{
                const err = new Error(parsed.error || parsed.text || ('MCP tool ' + targetName + ' failed'));
                if (parsed.cancelled) err.name = 'CancelledError';
                if (parsed.timed_out) err.name = 'TimeoutError';
                throw err;
            }}
            return parsed;
        }}

        const mcp = new Proxy({{}}, {{
            get(target, server) {{
                if (server === 'call') {{
                    return function(toolName, ...rawArgs) {{
                        return __st_invoke_mcp(String(toolName), __st_map_args(String(toolName), rawArgs));
                    }};
                }}
                if (server === 'list_tools') {{
                    return function() {{ return globalThis.__st_tools.slice(); }};
                }}
                if (server === 'search') {{
                    return function(query) {{
                        const q = String(query || '').toLowerCase();
                        return globalThis.__st_tools.filter(t =>
                            (t.name || '').toLowerCase().includes(q) ||
                            (t.description || '').toLowerCase().includes(q)
                        );
                    }};
                }}
                if (server === 'unwrap') {{
                    return function(res) {{
                        if (res && typeof res === 'object' && 'data' in res) return res.data;
                        if (res && typeof res === 'object' && 'text' in res) return res.text;
                        return res;
                    }};
                }}
                return new Proxy({{}}, {{
                    get(target, tool) {{
                        return function(...rawArgs) {{
                            const targetName = String(server) + '__' + String(tool);
                            return __st_invoke_mcp(targetName, __st_map_args(targetName, rawArgs));
                        }};
                    }}
                }});
            }}
        }});

        globalThis.__st_base_keys = new Set(Object.getOwnPropertyNames(globalThis));
        globalThis.__st_base_keys.add('__st_base_keys');
        globalThis.__st_base_keys.add('_last_plot');
        globalThis.__st_base_keys.add('_st_temp_res');
        globalThis.__st_base_keys.add('_st_loop');
        """
        cx.eval(prelude)
        return sess

    def _collect_session_vars(self, cx: Any) -> list[str]:
        """Returns compact descriptions of user-defined session globals."""
        try:
            raw = cx.eval("""
            (() => {
                const out = [];
                for (const k of Object.getOwnPropertyNames(globalThis)) {
                    if (globalThis.__st_base_keys && globalThis.__st_base_keys.has(k)) continue;
                    if (k.startsWith('__st_') || k.startsWith('_st_')) continue;
                    const v = globalThis[k];
                    let desc = typeof v;
                    if (Array.isArray(v)) desc = 'Array[' + v.length + ']';
                    else if (v === null) desc = 'null';
                    else if (v instanceof Date) desc = 'Date';
                    else if (typeof v === 'object') desc = 'Object{' + Object.keys(v).length + '}';
                    else if (typeof v === 'function') desc = 'fn';
                    out.push(k + ':' + desc);
                    if (out.length >= 12) break;
                }
                return JSON.stringify(out);
            })()
            """)
            return json.loads(raw) if raw else []
        except Exception:
            return []

    def execute(
        self,
        code: str,
        hub: Any,
        timeout_s: float = 60.0,
        cancel: threading.Event | None = None,
        session_id: str = "default",
    ) -> dict[str, Any]:
        """Executes JavaScript in the session's QuickJS context and auto-captures results."""
        t0 = time.monotonic()
        clean_code = strip_markdown_fences(code)
        if not clean_code.strip():
            return {
                "ok": True,
                "text": "(completed with no output)",
                "result": None,
                "plot": None,
                "ms": 0,
            }

        now = time.monotonic()
        with self.lock:
            self._cleanup_expired(now)
            sess = self._sessions.get(session_id)
            if sess is not None:
                sess.last_used = now
            else:
                try:
                    sess = self._init_session(now)
                except Exception as e:
                    return {
                        "ok": False,
                        "text": f"error: could not initialize JavaScript engine: {e}",
                        "ms": int((time.monotonic() - t0) * 1000),
                    }
                self._sessions[session_id] = sess

        # Serialize execution per session so QuickJS context is never accessed concurrently
        with sess.lock:
            sess.last_used = time.monotonic()
            cx = sess.cx
            sess.hub = hub
            sess.cancel = cancel
            sess.deadline = (t0 + float(timeout_s)) if timeout_s and timeout_s > 0 else 0.0
            sess.images = []

            if cancel is not None and cancel.is_set():
                return {
                    "ok": False,
                    "text": "error: execution stopped",
                    "ms": int((time.monotonic() - t0) * 1000),
                }

            # Refresh MCP tool schemas for mcp.list_tools(), mcp.search(), and positional arg mapping
            tools_list: list[dict] = []
            if hub is not None and hasattr(hub, "template_tools"):
                try:
                    tools_list = hub.template_tools() or []
                except Exception:
                    tools_list = []
            schemas_map = {t["name"]: t for t in tools_list if isinstance(t, dict) and t.get("name")}
            try:
                cx.set("__st_tools_raw", json.dumps(tools_list, ensure_ascii=False))
                cx.set("__st_schemas_raw", json.dumps(schemas_map, ensure_ascii=False))
                cx.eval(
                    "globalThis.__st_tools = JSON.parse(globalThis.__st_tools_raw);"
                    "globalThis.__st_schemas = JSON.parse(globalThis.__st_schemas_raw);"
                    "delete globalThis.__st_tools_raw; delete globalThis.__st_schemas_raw;"
                    "globalThis.__st_logs = []; globalThis._last_plot = null;"
                )
            except Exception:
                pass

            repaired_code = attempt_js_syntax_repair(clean_code, cx)
            prepared_code = promote_top_level_decls(repaired_code)
            needs_py_bridge = (hub is not None) and _uses_mcp_bridge(prepared_code)
            if needs_py_bridge:
                prepared_code = inject_js_loop_guards(prepared_code)
                deadline_ms = int((time.time() + float(timeout_s)) * 1000) if (timeout_s and timeout_s > 0) else 0
                try:
                    cx.eval(f"globalThis.__st_deadline_ms = {deadline_ms};")
                except Exception:
                    pass

            raw_res = None
            plot = None
            ok = True
            err_msg = None

            try:
                # Native C-level QuickJS time limit catches every runaway construct when no Python callback is needed.
                # (python-quickjs disallows calling Python callables while set_time_limit is active.)
                if not needs_py_bridge and timeout_s and timeout_s > 0:
                    cx.set_time_limit(float(timeout_s))
                raw_res = cx.eval(prepared_code)
            except Exception as exc:
                ok = False
                exc_str = str(exc)
                if "InternalError: interrupted" in exc_str or "TimeoutError" in exc_str or "Loop iteration limit exceeded" in exc_str:
                    err_msg = f"Code Mode JavaScript execution timed out after {timeout_s:g} s"
                elif "CancelledError" in exc_str or (cancel is not None and cancel.is_set()):
                    err_msg = "execution stopped"
                else:
                    err_msg = exc_str
            finally:
                try:
                    cx.set_time_limit(-1)
                except Exception:
                    pass
                sess.hub = None
                sess.cancel = None

            ms = int((time.monotonic() - t0) * 1000)

            if not ok:
                return {"ok": False, "text": f"error: {err_msg}", "ms": ms}

            # Convert result if it's a QuickJS object or array
            serializable_res = raw_res
            if raw_res is not None and not isinstance(raw_res, (int, float, str, bool)):
                try:
                    cx.set("_st_temp_res", raw_res)
                    json_str = cx.eval("JSON.stringify(_st_temp_res)")
                    cx.eval("delete globalThis._st_temp_res;")
                    if json_str:
                        serializable_res = json.loads(json_str)
                    else:
                        serializable_res = str(raw_res)
                except Exception:
                    try:
                        cx.eval("delete globalThis._st_temp_res;")
                    except Exception:
                        pass
                    serializable_res = str(raw_res)

            # Check if render_interactive_plot was called
            try:
                plot_json = cx.eval("globalThis._last_plot ? JSON.stringify(globalThis._last_plot) : null")
                if plot_json:
                    plot = json.loads(plot_json)
            except Exception:
                pass

            # Retrieve console logs
            logs = []
            try:
                logs_json = cx.eval("JSON.stringify(globalThis.__st_logs)")
                if logs_json:
                    logs = json.loads(logs_json)
            except Exception:
                pass

            session_vars = self._collect_session_vars(cx)
            captured_images = list(sess.images)

        stdout_val = "\n".join(logs).strip()

        def _is_plot(v: Any) -> bool:
            return isinstance(v, dict) and v.get("type") == "application/vnd.plotly.v1+json"

        def _fmt(v: Any) -> str:
            if _is_plot(v):
                return json.dumps(v, ensure_ascii=False)
            if isinstance(v, (dict, list)):
                try:
                    return _cap_output(json.dumps(v, indent=2, ensure_ascii=False))
                except Exception:
                    return _cap_output(str(v))
            return _cap_output(str(v))

        capped_stdout = _cap_output(stdout_val) if stdout_val else ""

        if capped_stdout and serializable_res is not None:
            text = f"{capped_stdout}\n\nResult: {_fmt(serializable_res)}"
        elif capped_stdout:
            text = capped_stdout
        elif serializable_res is not None:
            text = _fmt(serializable_res)
        elif plot is not None:
            text = json.dumps(plot, ensure_ascii=False)
        else:
            text = "(completed with no output)"

        out: dict[str, Any] = {
            "ok": True,
            "text": text,
            "ms": ms,
            "result": serializable_res,
        }
        if plot:
            out["plot"] = plot
        if captured_images:
            out["images"] = captured_images
        if session_vars:
            out["session_vars"] = session_vars
        return out


_GLOBAL_JS_SANDBOX: QuickJSSandbox | None = None
_GLOBAL_JS_LOCK = threading.Lock()


def get_js_sandbox() -> QuickJSSandbox:
    global _GLOBAL_JS_SANDBOX
    with _GLOBAL_JS_LOCK:
        if _GLOBAL_JS_SANDBOX is None:
            _GLOBAL_JS_SANDBOX = QuickJSSandbox()
        return _GLOBAL_JS_SANDBOX


def execute_js_in_sandbox(
    code: str,
    hub: Any,
    timeout_s: float = 60.0,
    cancel: threading.Event | None = None,
    session_id: str = "default",
) -> dict[str, Any]:
    """Top-level entry point to execute JavaScript Code Mode."""
    sandbox = get_js_sandbox()
    return sandbox.execute(code, hub, timeout_s=timeout_s, cancel=cancel, session_id=session_id)
