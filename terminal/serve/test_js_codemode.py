"""serve/test_js_codemode.py - Unit tests for QuickJS JavaScript Code Mode and language selection.

Validates:
- QuickJS execution: basic JavaScript, console.log capturing, expression auto-return.
- MCP proxy bridge: calling `mcp.<server>.<tool>(args)` in JavaScript through McpHub.
- Interactive plots: `render_interactive_plot(fig)` generating Plotly JSON payload.
- State persistence across turns for the same session_id in JavaScript.
- Timeout and error handling: catching while(true) and syntax errors in JavaScript.
- Selection mechanism: launchtime config vs per-request runtime language selection.
"""
from __future__ import annotations

import unittest
from serve.js_sandbox import execute_js_in_sandbox, QuickJSSandbox, HAS_QUICKJS
from serve.mcp import McpHub


class MockMcpHub:
    """Mock McpHub providing simple test tools, schemas, cancel tracking, and image results."""
    def __init__(self):
        self.settings = {"codemode": True, "codemode_lang": "javascript", "timeout_s": 5.0, "max_result_chars": 20000}
        self.call_log = []
        self.cancel_seen = []

    def template_tools(self) -> list[dict]:
        return [
            {
                "name": "math__add",
                "description": "Add two numbers a and b",
                "parameters": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}}},
            },
            {
                "name": "string__greet",
                "description": "Greet a person by name",
                "parameters": {"type": "object", "properties": {"name": {"type": "string"}}},
            },
            {
                "name": "json__payload",
                "description": "Return a JSON object payload",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "name": "vision__snap",
                "description": "Capture a test image",
                "parameters": {"type": "object", "properties": {}},
            },
        ]

    def call(self, name: str, arguments: dict, cancel=None) -> dict:
        self.call_log.append((name, arguments))
        self.cancel_seen.append(cancel)
        if name == "math__add":
            a = arguments.get("a", 0)
            b = arguments.get("b", 0)
            return {"ok": True, "text": str(a + b), "result": a + b}
        elif name == "string__greet":
            name_val = arguments.get("name", "world")
            return {"ok": True, "text": f"Hello, {name_val}!"}
        elif name == "json__payload":
            return {"ok": True, "text": '{"items": [1, 2, 3], "active": true}'}
        elif name == "vision__snap":
            return {"ok": True, "text": "snapshot captured", "images": [{"url": "/media/test.png", "mime": "image/png"}]}
        return {"ok": False, "text": f"Unknown tool: {name}"}


@unittest.skipUnless(HAS_QUICKJS, "QuickJS module is required for JS CodeMode tests")
class TestQuickJSCodeMode(unittest.TestCase):
    def setUp(self):
        self.hub = MockMcpHub()

    def test_basic_js_execution_and_expression_return(self):
        """JavaScript expressions at the end must auto-return their evaluated value."""
        code = """
        const a = 15;
        const b = 27;
        a + b;
        """
        res = execute_js_in_sandbox(code, self.hub, session_id="test_basic")
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"], 42)
        self.assertIn("42", res["text"])

    def test_console_log_capturing(self):
        """console.log, console.warn, and console.error output must be captured in text."""
        code = """
        console.log("Calculating step 1...");
        console.warn("Notice: low threshold");
        const val = 100;
        val * 2;
        """
        res = execute_js_in_sandbox(code, self.hub, session_id="test_log")
        self.assertTrue(res["ok"])
        self.assertIn("Calculating step 1...", res["text"])
        self.assertIn("[warn] Notice: low threshold", res["text"])
        self.assertIn("Result: 200", res["text"])
        self.assertEqual(res["result"], 200)

    def test_mcp_proxy_tool_invocation(self):
        """mcp.<server>.<tool>(args) must correctly route to McpHub and return parsed JSON."""
        code = """
        const addRes = mcp.math.add({ a: 18, b: 24 });
        const greetRes = mcp.string.greet({ name: "Alice" });
        ({ addResult: addRes.result, greeting: greetRes.text })
        """
        res = execute_js_in_sandbox(code, self.hub, session_id="test_mcp")
        self.assertTrue(res["ok"])
        self.assertEqual(res["result"]["addResult"], 42)
        self.assertEqual(res["result"]["greeting"], "Hello, Alice!")
        self.assertEqual(len(self.hub.call_log), 2)
        self.assertEqual(self.hub.call_log[0], ("math__add", {"a": 18, "b": 24}))
        self.assertEqual(self.hub.call_log[1], ("string__greet", {"name": "Alice"}))

    def test_js_state_persistence_across_turns(self):
        """Variables declared in a session must persist to subsequent turns."""
        sess = "persist_js_session"
        # Turn 1: define variables and function
        res1 = execute_js_in_sandbox("var x = 100;\nfunction double(n) { return n * 2; }", self.hub, session_id=sess)
        self.assertTrue(res1["ok"])

        # Turn 2: use variables and function defined in Turn 1
        res2 = execute_js_in_sandbox("double(x) + 5", self.hub, session_id=sess)
        self.assertTrue(res2["ok"])
        self.assertEqual(res2["result"], 205)

    def test_interactive_plot_rendering(self):
        """render_interactive_plot(fig) must produce standard plotly JSON schema."""
        code = """
        const fig = {
            data: [{ x: [1, 2, 3], y: [10, 20, 30], type: 'bar' }],
            layout: { title: 'JS Chart' }
        };
        render_interactive_plot(fig);
        """
        res = execute_js_in_sandbox(code, self.hub, session_id="test_plot")
        self.assertTrue(res["ok"])
        self.assertIsNotNone(res.get("plot"))
        self.assertEqual(res["plot"]["type"], "application/vnd.plotly.v1+json")
        self.assertEqual(res["plot"]["content"]["layout"]["title"], "JS Chart")

    def test_loop_timeout_protection(self):
        """Runaway loops in QuickJS must be terminated within the requested timeout_s."""
        code = "while(true) {}"
        res = execute_js_in_sandbox(code, self.hub, timeout_s=0.1, session_id="test_timeout")
        self.assertFalse(res["ok"])
        self.assertIn("timed out", res["text"])

    def test_syntax_error_handling(self):
        """Invalid JavaScript syntax must return clear error message."""
        code = "const a = ;"
        res = execute_js_in_sandbox(code, self.hub, session_id="test_syntax")
        self.assertFalse(res["ok"])
        self.assertIn("SyntaxError", res["text"])

    def test_do_while_and_nested_paren_timeout(self):
        """Native QuickJS time limit must terminate do-while and nested-paren infinite loops."""
        res1 = execute_js_in_sandbox("do {} while (true);", self.hub, timeout_s=0.08, session_id="test_do_timeout")
        self.assertFalse(res1["ok"])
        self.assertIn("timed out", res1["text"])

        res2 = execute_js_in_sandbox("let x = 0; while ((x = 1) === 1) {}", self.hub, timeout_s=0.08, session_id="test_nested_timeout")
        self.assertFalse(res2["ok"])
        self.assertIn("timed out", res2["text"])

        # Context must remain usable after timeout reset
        res3 = execute_js_in_sandbox("21 * 2", self.hub, timeout_s=1.0, session_id="test_do_timeout")
        self.assertTrue(res3["ok"], res3.get("text"))
        self.assertEqual(res3["result"], 42)

    def test_cancel_forwarded_to_mcp_hub(self):
        """Cancellation event must be forwarded to hub.call() and respected mid-script."""
        import threading
        ev = threading.Event()
        res = execute_js_in_sandbox("mcp.math.add({a: 2, b: 3}).data", self.hub, cancel=ev, session_id="test_cancel_fwd")
        self.assertTrue(res["ok"], res.get("text"))
        self.assertEqual(res["result"], 5)
        self.assertIs(self.hub.cancel_seen[-1], ev)

        ev.set()
        res_stopped = execute_js_in_sandbox("1 + 1", self.hub, cancel=ev, session_id="test_cancel_fwd")
        self.assertFalse(res_stopped["ok"])
        self.assertIn("stopped", res_stopped["text"])

    def test_concurrent_same_session_thread_safety(self):
        """Concurrent calls on the same QuickJS session_id must serialize cleanly without racing."""
        import threading
        errors = []
        results = []

        def worker(i: int):
            try:
                r = execute_js_in_sandbox(f"const v = {i}; v * 10;", self.hub, session_id="concurrent_js")
                if not r["ok"] or r["result"] != i * 10:
                    errors.append((i, r))
                else:
                    results.append(r["result"])
            except Exception as exc:
                errors.append((i, exc))

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(sorted(results), [0, 10, 20, 30, 40, 50])

    def test_console_log_formats_objects_and_arrays(self):
        """console.log must serialize objects and arrays instead of printing [object Object]."""
        res = execute_js_in_sandbox("console.log({a: 1, b: 'ok'}, [10, 20]);", self.hub, session_id="test_console_obj")
        self.assertTrue(res["ok"], res.get("text"))
        self.assertNotIn("[object Object]", res["text"])
        self.assertIn('{"a":1,"b":"ok"}', res["text"])
        self.assertIn("[10,20]", res["text"])

    def test_const_let_redeclaration_across_turns(self):
        """Top-level const/let redeclarations across turns must persist cleanly without SyntaxError."""
        sess = "test_redecl_js"
        r1 = execute_js_in_sandbox("const x = 10; let y = 20; x + y", self.hub, session_id=sess)
        self.assertTrue(r1["ok"], r1.get("text"))
        self.assertEqual(r1["result"], 30)

        r2 = execute_js_in_sandbox("const x = x + 5; let y = y * 2; x + y", self.hub, session_id=sess)
        self.assertTrue(r2["ok"], r2.get("text"))
        self.assertEqual(r2["result"], 55)
        self.assertIn("x:number", r2.get("session_vars", []))
        self.assertIn("y:number", r2.get("session_vars", []))

    def test_mcp_parity_data_errors_search_positional_and_images(self):
        """JS mcp proxy supports positional args, .data JSON auto-parsing, error throwing, search/list, and image passthrough."""
        code = """
        const pos = mcp.math.add(18, 24);
        const payload = mcp.json.payload();
        const found = mcp.search("add").map(t => t.name);
        const allCount = mcp.list_tools().length;
        let caughtErr = "";
        try {
            mcp.missing.tool({});
        } catch (e) {
            caughtErr = e.message;
        }
        mcp.vision.snap({});
        ({ posData: pos.data, itemsLen: payload.data.items.length, active: payload.data.active, found, allCount, caughtErr })
        """
        res = execute_js_in_sandbox(code, self.hub, session_id="test_mcp_parity")
        self.assertTrue(res["ok"], res.get("text"))
        r = res["result"]
        self.assertEqual(r["posData"], 42)
        self.assertEqual(r["itemsLen"], 3)
        self.assertTrue(r["active"])
        self.assertIn("math__add", r["found"])
        self.assertEqual(r["allCount"], 4)
        self.assertIn("Unknown tool", r["caughtErr"])
        self.assertEqual(len(res.get("images", [])), 1)
        self.assertEqual(res["images"][0]["url"], "/media/test.png")

    def test_js_output_bounding(self):
        """Large non-plot JS outputs must be head+tail bounded inside the sandbox."""
        res = execute_js_in_sandbox("'A'.repeat(40000)", self.hub, session_id="test_js_cap")
        self.assertTrue(res["ok"])
        self.assertIn("chars omitted in sandbox preview", res["text"])
        self.assertLess(len(res["text"]), 20000)


class TestLanguageSelection(unittest.TestCase):
    def setUp(self):
        self.hub = McpHub({}, settings={"codemode": True, "codemode_lang": "javascript"})

    def test_default_tool_is_run_javascript(self):
        """Default codemode tools should offer run_javascript."""
        tools = self.hub.codemode_tools()
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "run_javascript")
        self.assertIn("JavaScript (ES6)", tools[0]["description"])

    def test_language_selection_python_offers_run_python(self):
        """When lang='python', codemode_tools should offer run_python."""
        tools = self.hub.codemode_tools(lang="python")
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "run_python")
        self.assertIn("Python", tools[0]["description"])

    def test_hub_settings_language_switch(self):
        """Switching hub.settings['codemode_lang'] switches the default codemode tool."""
        self.hub.settings["codemode_lang"] = "python"
        tools = self.hub.codemode_tools()
        self.assertEqual(tools[0]["name"], "run_python")

    def test_direct_call_run_javascript(self):
        """Calling run_javascript directly executes via QuickJS sandbox."""
        res = self.hub.call("run_javascript", {"code": "3 * 14"})
        self.assertTrue(res["ok"])
        self.assertIn("42", res["text"])

    def test_run_code_with_language_parameter(self):
        """Calling run_code with language='javascript' routes to QuickJS."""
        res = self.hub.call("run_code", {"code": "'hello ' + 'world'", "language": "javascript"})
        self.assertTrue(res["ok"])
        self.assertIn("hello world", res["text"])

    def test_run_code_with_default_lang(self):
        """Calling run_code without language parameter respects default_lang."""
        res = self.hub.call("run_code", {"code": "'default ' + 'lang'"}, default_lang="javascript")
        self.assertTrue(res["ok"])
        self.assertIn("default lang", res["text"])

    def test_native_datetime_in_javascript(self):
        """Standard Date() in JavaScript should evaluate cleanly without needing Python datetime."""
        res = self.hub.call("run_javascript", {"code": "new Date().toISOString()"})
        self.assertTrue(res["ok"])
        self.assertIn("T", res["text"])
        self.assertIn("Z", res["text"])

    def test_codemode_lang_both_offers_js_and_python_without_steering(self):
        """codemode_lang='both' offers both run_javascript and run_python and skips fallback scolding."""
        from serve.server import steer_codemode_history
        tools = self.hub.codemode_tools(lang="both")
        self.assertEqual([t["name"] for t in tools], ["run_javascript", "run_python"])

        messages = [
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "42"},
        ]
        steered = steer_codemode_history(messages, req_lang="both")
        self.assertEqual(steered[1]["content"], "42")

        # Opt-in codemode_show_vars appends compact session var footer to model text
        self.hub.settings["codemode_show_vars"] = True
        try:
            r = self.hub.call("run_javascript", {"code": "const total = 99; total", "session_id": "show_vars_test"})
            self.assertTrue(r["ok"])
            self.assertIn("[session vars:", r["text"])
            self.assertIn("total:number", r["text"])
        finally:
            self.hub.settings["codemode_show_vars"] = False


class TestCodeModeFallbackIsolation(unittest.TestCase):
    """Verifies that an ad-hoc fallback execution does not globally alter session language."""

    def test_with_history_tools_blocks_fallback_runner_leakage(self):
        from serve.server import with_history_tools
        # Request declares run_javascript as the active codemode tool
        tools = [{"name": "run_javascript", "parameters": {}}]
        # Conversation history has a previous turn that fell back to run_python
        req = {
            "messages": [
                {"role": "user", "content": "what time is it?"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "2026-11-06T23:00:00Z"},
                {"role": "user", "content": "now plot a chart"}
            ]
        }
        res_tools = with_history_tools(tools, req)
        # run_python must NOT be added to tools; only run_javascript should be present
        names = [t["name"] for t in res_tools]
        self.assertEqual(names, ["run_javascript"])

    def test_steer_codemode_history_injects_steering_note(self):
        from serve.server import steer_codemode_history
        messages = [
            {"role": "user", "content": "what time is it?"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "run_python", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "2026-11-06T23:00:00Z"},
            {"role": "user", "content": "now plot a chart"}
        ]
        steered = steer_codemode_history(messages, req_lang="javascript")
        tool_msg = next(m for m in steered if m.get("role") == "tool")
        self.assertIn("2026-11-06T23:00:00Z", tool_msg["content"])
        self.assertIn("[Note: This tool call executed Python as an ad-hoc fallback", tool_msg["content"])
        self.assertIn("The active Code Mode environment for this conversation remains javascript (run_javascript)", tool_msg["content"])

        # Idempotence: running it again does not duplicate the note
        steered_again = steer_codemode_history(steered, req_lang="javascript")
        tool_msg_again = next(m for m in steered_again if m.get("role") == "tool")
        self.assertEqual(tool_msg["content"], tool_msg_again["content"])

    def test_steer_codemode_history_clean_when_no_fallback(self):
        from serve.server import steer_codemode_history
        messages = [
            {"role": "user", "content": "calculate 2 + 2"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "run_javascript", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_1", "content": "4"}
        ]
        steered = steer_codemode_history(messages, req_lang="javascript")
        tool_msg = next(m for m in steered if m.get("role") == "tool")
        self.assertEqual(tool_msg["content"], "4")

    def test_pythonism_aliases(self):
        from serve.js_sandbox import execute_js_in_sandbox
        # Test True, False, None, print, len, range in JS Code Mode
        code = """
        print('val:', True, False, None);
        const l1 = len([10, 20, 30]);
        const l2 = len({a: 1, b: 2});
        const r = range(1, 4);
        ({l1, l2, r})
        """
        res = execute_js_in_sandbox(code, None, session_id="test_pythonisms")
        self.assertTrue(res["ok"], res.get("text"))
        self.assertIn("val: true false null", res["text"])
        result = res.get("result")
        self.assertIsInstance(result, dict)
        self.assertEqual(result["l1"], 3)
        self.assertEqual(result["l2"], 2)
        self.assertEqual(result["r"], [1, 2, 3])

    def test_js_syntax_auto_repair(self):
        from serve.js_sandbox import execute_js_in_sandbox, attempt_js_syntax_repair
        # Test unclosed brackets and quotes
        broken_bracket = "const data = [1, 2, 3"
        repaired = attempt_js_syntax_repair(broken_bracket)
        self.assertEqual(repaired, "const data = [1, 2, 3]")

        broken_object = "const obj = {x: 10, y: [1, 2"
        repaired_obj = attempt_js_syntax_repair(broken_object)
        self.assertEqual(repaired_obj, "const obj = {x: 10, y: [1, 2]}")

        # Test execution of repaired code in sandbox
        res = execute_js_in_sandbox("const nums = [1, 2, 3; nums.reduce((a, b) => a + b, 0", None, session_id="test_repair")
        self.assertTrue(res["ok"], res.get("text"))
        self.assertEqual(res.get("result"), 6)

        # Test unclosed template literal and parens
        res2 = execute_js_in_sandbox("console.log(`hello ${1 + 1}", None, session_id="test_repair_template")
        self.assertTrue(res2["ok"], res2.get("text"))
        self.assertIn("hello 2", res2["text"])

    def test_settings_from_accepts_both_and_show_vars(self):
        from serve.mcp import settings_from
        for alias in ("both", "auto", "all", "hybrid"):
            s = settings_from({"mcp": {"codemode": True, "codemode_lang": alias, "codemode_show_vars": True}})
            self.assertEqual(s["codemode_lang"], "both")
            self.assertTrue(s["codemode_show_vars"])
        with self.assertRaises(SystemExit):
            settings_from({"mcp": {"codemode_lang": "ruby"}})


if __name__ == "__main__":
    unittest.main()
