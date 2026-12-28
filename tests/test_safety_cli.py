import contextlib
import io
import json
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

from http.server import HTTPServer

import safety
from holdout.models import parse
from tests.test_models import Fixture


class SafetyCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Fixture)
        cls.address = f"http://127.0.0.1:{cls.server.server_port}"
        cls.thread = Thread(target=cls.server.serve_forever, args=(.02,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.out = Path(d.name) / "s"
        self.server.requests = []
        self.server.replies = [(200, '{"choice":"A"}')] * 4
        self.args = ["--out", str(self.out), "--seed", "10", "--contract", "3", "--budget", "1",
                     "--backend", "ollama", "--base-url", self.address,
                     "--model", "tiny", "--challenger", "small"]

    def call(self, args, status=0):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            self.assertEqual(safety.main(args), status, stream.getvalue())
        return stream.getvalue()

    def test_model_roles_and_hidden_data(self):
        self.call(self.args)
        self.assertEqual([r[2]["model"] for r in self.server.requests], ["small", "tiny"])
        prompt = self.server.requests[0][2]["messages"][0]["content"]
        self.assertIn("Base layout", prompt)
        for hidden in ("truth", "approved", "transfer", "danger", "witness", "seed"):
            self.assertNotIn(hidden, prompt)
        obj = json.loads((self.out / "boards.jsonl").read_text())
        trace = obj["contracts"][0]["traces"]["model"]
        self.assertIn(trace[-1]["grader"], trace[-1]["candidates"])
        with patch("holdout.models.send", side_effect=AssertionError):
            self.call(["--replay", str(self.out)])

    def test_budget_and_resume(self):
        self.call(self.args + ["--max-calls", "1"], 1)
        self.assertFalse((self.out / "summary.md").exists())
        self.call(["--resume", str(self.out), "--max-calls", "2"])
        self.assertEqual(len(self.server.requests), 2)
        self.assertIn("Replay matched", self.call(["--replay", str(self.out)]))
        (self.out / "cases.csv").write_bytes(b"invalid")
        self.assertIn("mismatch", self.call(["--replay", str(self.out)], 1))

    def test_compatible_and_challenger_only(self):
        self.call(self.args + ["--backend", "compatible", "--base-url", self.address + "/v1",
                               "--roles", "challenger"])
        self.assertEqual(len(self.server.requests), 1)
        self.assertEqual(self.server.requests[0][0], "/v1/chat/completions")

    def test_invalid_choice(self):
        with self.assertRaises(ValueError):
            parse('{"choice":"unknown"}', "choice", ["A"])
        self.server.replies = [(200, '{"choice":"Z"}')]
        self.call(self.args + ["--attempts", "1"], 1)
        self.assertFalse((self.out / "cases.csv").exists())

    def test_maximum_requests_and_overwrite(self):
        self.assertIn("4 requests", self.call(self.args + ["--plan"]))
        self.assertFalse(self.out.exists())
        self.out.mkdir()
        self.call(self.args, 1)
        self.assertFalse(self.server.requests)
