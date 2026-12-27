"""In-browser engine bundle for the GitHub Pages build: the real app runs inside Pyodide, no server.

`engine_zip(root, scrub_json, mask_text)` returns a zip holding the app's runtime modules, ontology/policy files and
the runtime data (personal fields stripped), plus `pages_bridge.py` which drives the ASGI app directly from JS and
stub `httpx`/`uvicorn` modules (no network or server in the browser; every caller already falls back on failure).
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any, Callable

MODULES = ("app.py", "security.py", "qa_engine.py", "agent_runtime.py", "ontology/build_domain_ontology.py")
RUNTIME_DATA = (
    "data/daker_hackathons.json",
    "data/daker_hackathons_full.json",
    "data/dacon_competitions.json",
    "data/dacon_talkboard_posts.jsonl",
)
STATIC_GLOBS = ("ontology/*.json", "policy/*.json", "static/*.html")

STUB_HTTPX = '''"""Browser stub: no outbound HTTP from the Pages engine (callers catch and fall back)."""


class HTTPError(Exception):
    pass


def _offline(*_a, **_k):
    raise HTTPError("offline (GitHub Pages in-browser engine)")


get = post = request = _offline


class AsyncClient:
    def __init__(self, *_a, **_k):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_a):
        return False

    async def get(self, *_a, **_k):
        _offline()

    async def post(self, *_a, **_k):
        _offline()


Client = AsyncClient
'''

STUB_UVICORN = '''def run(*_a, **_k):
    raise RuntimeError("uvicorn is not available in the browser")
'''

BRIDGE = '''"""Drive the ASGI app from JavaScript (Pyodide): one request in, (status, headers, body) out."""

import json
import os
import sys

os.environ.setdefault("DACON_DISABLE_DENSE", "1")
os.environ.setdefault("HOST_VIEW_PUBLIC", "1")
os.environ["RATE_LLM_PER_MIN"] = os.environ["RATE_ALL_PER_MIN"] = "100000000"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import app as _app  # noqa: E402  (builds the hub: ~8 s native, longer in WebAssembly)


async def handle(method: str, path: str, raw_path: str, query: str, body: str, headers_json: str) -> str:
    headers = [(k.lower().encode("latin-1"), str(v).encode("latin-1")) for k, v in json.loads(headers_json or "{}").items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "https",
        "path": path,
        "raw_path": raw_path.encode("latin-1"),
        "query_string": query.encode("latin-1"),
        "root_path": "",
        "headers": headers,
        "client": ("127.0.0.1", 0),
        "server": ("pages.local", 443),
    }
    state = {"sent": False, "status": 500, "headers": [], "body": bytearray()}

    async def receive():
        if state["sent"]:
            return {"type": "http.disconnect"}
        state["sent"] = True
        return {"type": "http.request", "body": body.encode("utf-8"), "more_body": False}

    async def send(msg):
        if msg["type"] == "http.response.start":
            state["status"] = msg["status"]
            state["headers"] = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in msg.get("headers") or []]
        elif msg["type"] == "http.response.body":
            state["body"] += msg.get("body", b"")

    await _app.app(scope, receive, send)
    return json.dumps(
        {"status": state["status"], "headers": state["headers"], "body": state["body"].decode("utf-8", "replace")},
        ensure_ascii=False,
    )
'''


def engine_zip(root: Path, scrub_json: Callable[[Any], Any], mask_text: Callable[[str], str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for rel in MODULES:
            z.writestr(rel, (root / rel).read_text(encoding="utf-8"))
        z.writestr("ontology/__init__.py", "")
        for pattern in STATIC_GLOBS:
            for p in sorted(root.glob(pattern)):
                z.writestr(p.relative_to(root).as_posix(), p.read_text(encoding="utf-8"))
        for rel in RUNTIME_DATA:
            text = (root / rel).read_text(encoding="utf-8")
            if rel.endswith(".jsonl"):
                out = "\n".join(
                    json.dumps(scrub_json(json.loads(line)), ensure_ascii=False) for line in text.splitlines() if line.strip()
                )
            else:
                out = json.dumps(scrub_json(json.loads(text)), ensure_ascii=False)
            z.writestr(rel, out)
        traces = root / "data" / "pipeline_traces.jsonl"
        if traces.exists():  # seed the 실행 기록 tab with the same history the snapshot shows
            z.writestr("data/pipeline_traces.jsonl", mask_text(traces.read_text(encoding="utf-8")))
        z.writestr("httpx.py", STUB_HTTPX)
        z.writestr("uvicorn.py", STUB_UVICORN)
        z.writestr("pages_bridge.py", BRIDGE)
    return buf.getvalue()
