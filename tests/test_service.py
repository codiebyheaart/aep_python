import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from aep_python import service


READING = {
    "id": "123e4567-e89b-12d3-a456-426614174000",
    "meterId": "DEMO-100",
    "readingKwh": 42.5,
    "readAt": "2026-12-25T12:00:00Z",
    "sourceSystem": "DEMO",
}


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.settings = service.Settings("127.0.0.1", 0, "http://127.0.0.1:8081",
                                         False, "claude-sonnet-5-5", 256, "", "")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), service.make_handler(self.settings))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, path, body=None):
        url = "http://127.0.0.1:{}{}".format(self.server.server_port, path)
        request = Request(url, data=json.dumps(body).encode() if body is not None else None,
                          headers={"Content-Type": "application/json"})
        try:
            with urlopen(request) as response:
                return response.status, json.load(response)
        except HTTPError as exc:
            return exc.code, json.load(exc)

    def test_hello_and_health(self):
        self.assertEqual(self.request("/hello"),
                         (200, {"message": "Hello, world from AEP Python!"}))
        self.assertEqual(self.request("/health"),
                         (200, {"status": "UP", "claudeEnabled": False}))

    def test_disabled_summary_never_calls_claude(self):
        with patch.object(service, "get_reading", return_value=READING), \
                patch.object(service, "claude_summary") as claude:
            status, body = self.request("/api/ai/readings/summary", {"readingId": READING["id"]})
        self.assertEqual(status, 200)
        self.assertEqual(body["provider"], "local")
        self.assertIn("42.5 kWh", body["summary"])
        claude.assert_not_called()

    def test_invalid_id_and_missing_reading(self):
        self.assertEqual(self.request("/api/ai/readings/summary", {"readingId": "../bad"})[0], 400)
        with patch.object(service, "get_reading", side_effect=service.ServiceError(404, "Reading not found")):
            self.assertEqual(self.request("/api/ai/readings/summary", {"readingId": READING["id"]})[0], 404)

    def test_enabled_http_path_reports_provider_and_usage(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        enabled = service.Settings("127.0.0.1", 0, "http://127.0.0.1:8081",
                                   True, "claude-sonnet-5-5", 256, "test-key", "")
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), service.make_handler(enabled))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        with patch.object(service, "get_reading", return_value=READING), \
                patch.object(service, "claude_summary", return_value=("A synthetic reading.", {"input_tokens": 10})):
            status, body = self.request("/api/ai/readings/summary", {"readingId": READING["id"]})
        self.assertEqual(status, 200)
        self.assertEqual(body["provider"], "claude")
        self.assertEqual(body["usage"]["input_tokens"], 10)

    def test_claude_request_and_text_extraction(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                pass

            def read(self, *_args):
                return b'{"content":[{"type":"text","text":"A synthetic reading."}],"usage":{"input_tokens":10,"output_tokens":5}}'

        settings = service.Settings("127.0.0.1", 0, "http://127.0.0.1:8081",
                                    True, "claude-sonnet-5-5", 256, "test-key", "wrkspc_test")
        with patch.object(service, "urlopen", return_value=FakeResponse()) as mocked:
            summary, usage = service.claude_summary(settings, READING)
        request = mocked.call_args.args[0]
        payload = json.loads(request.data)
        self.assertEqual(request.full_url, service.CLAUDE_URL)
        self.assertEqual(request.get_header("X-api-key"), "test-key")
        self.assertEqual(request.get_header("Anthropic-version"), service.API_VERSION)
        self.assertEqual(request.get_header("Anthropic-workspace-id"), "wrkspc_test")
        self.assertEqual(payload["max_tokens"], 256)
        self.assertEqual(summary, "A synthetic reading.")
        self.assertEqual(usage["input_tokens"], 10)

    def test_settings_require_key_only_when_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "application.properties"
            path.write_text("claude.enabled=false\n", encoding="utf-8")
            with patch.dict("os.environ", {"ANTHROPIC_API_KEY": ""}):
                self.assertFalse(service.load_settings(path).claude_enabled)
                path.write_text("claude.enabled=true\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "ANTHROPIC_API_KEY"):
                    service.load_settings(path)


if __name__ == "__main__":
    unittest.main()
