"""Small local HTTP companion for the Spring Boot meter demo.

Uses only the Python standard library so it runs with the installed Python 3.9.
"""

import json
import os
import re
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


CLAUDE_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
MAX_REQUEST_BYTES = 4096
READING_ID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")


class ServiceError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class Settings:
    host: str
    port: int
    meter_base_url: str
    claude_enabled: bool
    claude_model: str
    claude_max_tokens: int
    claude_api_key: str
    claude_workspace_id: str


def load_settings(path=None):
    path = Path(path) if path else Path(__file__).resolve().parent.parent / "application.properties"
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise ValueError("Invalid property line: {!r}".format(line))
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip()

    enabled = values.get("claude.enabled", "false").lower()
    if enabled not in ("true", "false"):
        raise ValueError("claude.enabled must be true or false")
    host = values.get("server.host", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost"):
        raise ValueError("This local demo must listen on loopback")
    port = int(values.get("server.port", "8083"))
    max_tokens = int(values.get("claude.max-tokens", "256"))
    if not 1 <= port <= 65535 or not 1 <= max_tokens <= 4096:
        raise ValueError("Invalid server.port or claude.max-tokens")
    base_url = values.get("meter.service.base-url", "http://127.0.0.1:8081").rstrip("/")
    if not re.fullmatch(r"http://(?:127\.0\.0\.1|localhost):\d+", base_url):
        raise ValueError("meter.service.base-url must be a local HTTP URL with a port")
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if enabled == "true" and not api_key:
        raise ValueError("Set ANTHROPIC_API_KEY before enabling Claude")
    return Settings(host, port, base_url, enabled == "true",
                    values.get("claude.model", "claude-sonnet-5-5"), max_tokens,
                    api_key, os.environ.get("ANTHROPIC_WORKSPACE_ID", ""))


def get_reading(settings, reading_id):
    url = settings.meter_base_url + "/api/readings/" + quote(reading_id, safe="")
    try:
        with urlopen(Request(url, headers={"Accept": "application/json"}), timeout=5) as response:
            reading = json.load(response)
        if not isinstance(reading, dict) or any(
                key not in reading for key in ("meterId", "readingKwh", "readAt", "sourceSystem")):
            raise ValueError("Incomplete reading")
        return reading
    except HTTPError as exc:
        if exc.code == 404:
            raise ServiceError(404, "Reading not found") from exc
        raise ServiceError(502, "Meter service returned an error") from exc
    except (URLError, TimeoutError, ValueError) as exc:
        raise ServiceError(502, "Meter service unavailable or returned invalid JSON") from exc


def local_summary(reading):
    return ("Meter {meterId} recorded {readingKwh} kWh at {readAt} "
            "(source: {sourceSystem}).").format(**reading)


def claude_summary(settings, reading):
    # Send only fields needed for this synthetic demo; never send credentials.
    fields = {key: reading[key] for key in ("meterId", "readingKwh", "readAt", "sourceSystem")}
    payload = {
        "model": settings.claude_model,
        "max_tokens": settings.claude_max_tokens,
        "system": "Summarize this synthetic meter reading in one factual sentence. Do not infer trends or billing implications.",
        "messages": [{"role": "user", "content": json.dumps(fields)}],
    }
    headers = {
        "content-type": "application/json",
        "x-api-key": settings.claude_api_key,
        "anthropic-version": API_VERSION,
    }
    if settings.claude_workspace_id:
        headers["anthropic-workspace-id"] = settings.claude_workspace_id
    request = Request(CLAUDE_URL, data=json.dumps(payload).encode("utf-8"),
                      headers=headers, method="POST")
    try:
        with urlopen(request, timeout=30) as response:
            result = json.load(response)
        summary = "\n".join(block["text"] for block in result["content"]
                            if block.get("type") == "text").strip()
        if not summary:
            raise ValueError("No text in Claude response")
        return summary, result.get("usage", {})
    except (HTTPError, URLError, TimeoutError, ValueError, KeyError, TypeError) as exc:
        # API errors may contain account details. Do not return their body to callers.
        raise ServiceError(502, "Claude request failed") from exc


def make_handler(settings):
    class Handler(BaseHTTPRequestHandler):
        def send_json(self, status, data):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/hello":
                self.send_json(200, {"message": "Hello, world from AEP Python!"})
            elif self.path == "/health":
                self.send_json(200, {"status": "UP", "claudeEnabled": settings.claude_enabled})
            else:
                self.send_json(404, {"error": "Not found"})

        def do_POST(self):
            if self.path != "/api/ai/readings/summary":
                self.send_json(404, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= MAX_REQUEST_BYTES:
                    raise ServiceError(400, "Request body size must be 1-4096 bytes")
                data = json.loads(self.rfile.read(length))
                reading_id = data.get("readingId") if isinstance(data, dict) else None
                if not isinstance(reading_id, str) or not READING_ID_RE.fullmatch(reading_id):
                    raise ServiceError(400, "readingId must be a UUID")
                reading = get_reading(settings, reading_id)
                if settings.claude_enabled:
                    summary, usage = claude_summary(settings, reading)
                    result = {"readingId": reading_id, "provider": "claude",
                              "summary": summary, "usage": usage}
                else:
                    result = {"readingId": reading_id, "provider": "local",
                              "summary": local_summary(reading)}
                self.send_json(200, result)
            except (ValueError, UnicodeDecodeError, AttributeError):
                self.send_json(400, {"error": "Invalid JSON request"})
            except ServiceError as exc:
                self.send_json(exc.status, {"error": exc.message})

    return Handler


def main():
    settings = load_settings()
    with ThreadingHTTPServer((settings.host, settings.port), make_handler(settings)) as server:
        print("AEP Python listening on http://{}:{}".format(settings.host, settings.port), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
