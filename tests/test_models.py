import contextlib
import io
import json
import os
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

import arena
from holdout.models import endpoint, parse
from holdout.tasks import tiles


class TestParsing(unittest.TestCase):
    def setUp(self):
        self.world = tiles(tuple("ABCD"))

    def test_json_fence(self):
        self.assertEqual(parse('```json\n{"moves":"ABC"}\n```', "moves", self.world), "ABC")

    def test_empty(self):
        self.assertEqual(parse('{"moves":""}', "moves", self.world), "")
        self.assertEqual(parse('{"rules":[]}', "rules", self.world), ())

    def test_bad_moves(self):
        for text in ('{"moves":"AAA","moves":"A"}', '{"moves":123}', '{"moves":"AAAAA"}',
                     '{"moves":"X"}', '{"moves":"A","code":1}', 'null', 'Answer: {"moves":"A"}'):
            with self.assertRaises(ValueError):
                parse(text, "moves", self.world)

    def test_bad_rules(self):
        for text in ('{"rules":["fake"]}', '{"rules":["three","three"]}', '{"rules":[[]]}'):
            with self.assertRaises(ValueError):
                parse(text, "rules", self.world)

    def test_endpoint_validation(self):
        for server in ("https://test:abc@localhost", "file:///tmp", "http://remote",
                       "http://localhost?key=abc", "https://example.org/#password"):
            with self.assertRaises(ValueError):
                endpoint(server, "compatible")


class Fixture(BaseHTTPRequestHandler):
    """Deterministic model server. Uses real loopback HTTP and no weights."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, self.headers.get("Authorization"), body))
        status, answer = self.server.replies.pop(0)
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        if self.path == "/api/chat":
            data = {"model": body["model"], "done": True, "message": {"content": answer},
                    "prompt_eval_count": 42, "eval_count": 5}
        else:
            data = {"choices": [{"finish_reason": "stop", "message": {"content": answer}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 3}}
        self.wfile.write(json.dumps(data).encode())


class TestCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Fixture)
        cls.root = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.requests = []
        self.server.replies = []
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "run"
        self.args = ["--backend", "ollama", "--model", "tiny", "--rounds", "1",
                     "--base-url", self.root, "--methods", "duel", "--out", str(self.out)]
        self.resume = ["--resume", str(self.out)]
        self.replay = ["--replay", str(self.out)]

    def call(self, args, expected=0):
        s = io.StringIO()
        with contextlib.redirect_stdout(s), contextlib.redirect_stderr(s):
            status = arena.main(args)
        self.assertEqual(status, expected, s.getvalue())
        return s.getvalue()

    def result(self):
        return json.loads((self.out / "result.json").read_text())

    def test_dry_run(self):
        self.assertIn("4 requests", self.call(self.args + ["--plan"]))
        self.assertFalse(self.out.exists())
        self.assertFalse(self.server.requests)

    def test_replay_and_resume(self):
        self.server.replies = [(200, '{"moves":"AAA"}'), (200, '{"rules":["distinct"]}')]
        self.assertIn("Stopped at 1", self.call(self.args + ["--max-calls", "1"], 1))
        self.assertFalse((self.out / "result.json").exists())
        self.assertIn("Incomplete journal", self.call(self.replay, 1))
        self.call(self.resume + ["--max-calls", "2"])
        self.assertEqual(len(self.server.requests), 2)
        path, auth, body = self.server.requests[0]
        self.assertEqual(path, "/api/chat")
        self.assertIsNone(auth)
        self.assertEqual(body["format"]["required"], ["moves"])
        self.assertEqual(body["options"]["num_predict"], 128)
        self.assertEqual(self.result()["usage"]["input_tokens"], 84)
        self.assertIn("Replay matched", self.call(self.replay))
        self.assertEqual(len(self.server.requests), 2)
        self.assertIn("Already complete", self.call(self.resume, 1))

    @patch.dict(os.environ, ARENA_API_KEY="dummy-arena", OPENAI_API_KEY="other-secret")
    def test_compatible_json(self):
        self.server.replies = [(200, '{"moves":"AAA"}')]
        args = self.args + ["--backend", "compatible", "--base-url", self.root + "/v1",
                            "--roles", "challenger", "--auth"]
        self.call(args)
        path, auth, body = self.server.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(auth, "Bearer dummy-arena")
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(self.result()["usage"]["output_tokens"], 3)
        for path in self.out.rglob("*.json"):
            self.assertNotIn("dummy-arena", path.read_text())
            self.assertNotIn("other-secret", path.read_text())

    @patch("holdout.models.time.sleep")
    def test_retry_invalid_answer(self, sleep):
        self.server.replies = [(200, 'not JSON'), (200, '{"moves":"ABC"}')]
        self.call(self.args + ["--roles", "challenger", "--no-think"])
        self.assertEqual(self.result()["usage"]["failed_or_pending"], 1)
        self.assertFalse(self.server.requests[0][2]["think"])
        self.assertIn("schema", self.server.requests[1][2]["messages"][0]["content"])
        self.call(self.replay)
        self.assertEqual(len(self.server.requests), 2)

    def test_provider_error_is_not_a_score(self):
        self.server.replies = [(400, "")]
        self.assertIn("HTTP 400", self.call(self.args, 1))
        self.assertFalse((self.out / "result.json").exists())
        self.assertEqual(len(self.server.requests), 1)

    def test_bad_completion(self):
        self.server.replies = [(200, '{"moves":"Z"}')]
        self.assertIn("Malformed", self.call(self.args + ["--attempts", "1"], 1))
        self.assertFalse((self.out / "result.json").exists())

    def test_probe_and_review(self):
        self.server.replies = [(200, '{"rules":["three"]}')] + [(200, '{"moves":""}')] * 5
        self.call(self.args + ["--methods", "duel", "review", "--draft",
                               "--challenger", "tester", "--probe-model", "reserved"])
        models = [r[2]["model"] for r in self.server.requests]
        self.assertEqual(models, ["tiny", "tester", "tiny", "reserved", "reserved", "reserved"])
        self.assertIn("probe", self.result()["trials"][0]["results"]["review"])

    def test_offline(self):
        self.call(["--out", str(self.out)])
        self.call(self.replay)
        self.assertFalse(self.server.requests)
        report = self.result()
        report["usage"]["calls"] = 12
        (self.out / "result.json").write_text(json.dumps(report))
        self.assertIn("Replay mismatch", self.call(self.replay, 1))

    def test_changed_prompt(self):
        self.server.replies = [(200, '{"moves":"AAA"}')]
        self.call(self.args + ["--roles", "challenger"])
        path = self.out / "calls" / "0000000.json"
        path.write_text(path.read_text().replace("tiny", "modified"))
        self.assertIn("Prompt changed", self.call(self.replay, 1))

    def test_usage_by_method(self):
        self.server.replies = [(200, '{"moves":"AAA"}'), (200, '{"rules":["distinct"]}'),
                               (200, '{"moves":""}'), (200, '{"moves":""}'),
                               (200, '{"moves":""}'), (200, '{"moves":""}')]
        self.call(self.args + ["--methods", "duel", "review", "--probe-model", "reserved"])
        arms = self.result()["trials"][0]["results"]
        self.assertEqual(arms["duel"]["training_usage"]["calls"], 2)
        self.assertEqual(arms["review"]["training_usage"]["calls"], 1)
        self.assertEqual(arms["initial"]["probe_usage"]["calls"], 1)
        self.call(self.replay)

    def test_html_escapes_model_names(self):
        self.server.replies = [(200, '{"moves":""}')]
        self.call(self.args + ["--model", "<script>"])
        html = (self.out / "report.html").read_text(encoding="utf-8")
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>", html)

    def test_resume_keeps_limit(self):
        self.server.replies = [(200, '{"moves":"AAA"}')]
        self.call(self.args + ["--max-calls", "1"], 1)
        self.assertIn("Stopped at 1", self.call(self.resume, 1))
        self.assertEqual(len(self.server.requests), 1)
