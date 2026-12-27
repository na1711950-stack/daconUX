"""Deployment hardening as a single pure-ASGI middleware.

- Host (운영진) API: requires `X-Host-Token` == HOST_ACCESS_TOKEN (constant-time compare). Fail-closed in production:
  on Render (RENDER env set) or with REQUIRE_HOST_TOKEN=1, host API returns 503 if no token is configured.
  Locally with no token configured, host API stays open (dev convenience).
- Per-IP rate limits (sliding 60 s window): LLM/analysis endpoints and an overall cap.
- Request body size cap.
- Security headers (CSP, frame-ancestors, nosniff, referrer, permissions; HSTS in production).
"""

from __future__ import annotations

import hmac
import json
import os
import re
import time
from collections import defaultdict, deque
from typing import Any, Awaitable, Callable

Scope = dict[str, Any]
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]

HOST_TOKEN_HEADER = b"x-host-token"
MAX_BODY_BYTES = int(os.environ.get("MAX_BODY_BYTES", str(256 * 1024)))


def _limit(name: str, default: int) -> int:
    """Read per call so ops (and tests) can retune without a restart."""
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default

# Participant-facing endpoints that run analysis / may call an LLM → stricter per-IP limit
LLM_ROUTES = re.compile(
    r"^/api/competitions/[^/]+/(?:agent/ask|questions|preflight|bot-settings/test|agent/audit|agent/triage-assist/[^/]+|agent/triage-batch)$"
    r"|^/api/agent/traces/run-batch$"
)

# 운영진 actions — mutate state, publish answers, change config or run heavy batches → always need the token.
HOST_WRITE_ROUTES: list[tuple[str, re.Pattern[str]]] = [
    ("POST", re.compile(p))
    for p in (
        r"^/api/competitions/custom$",
        r"^/api/competitions/[^/]+/apply-lint-fix$",
        r"^/api/competitions/[^/]+/bot-settings$",
        r"^/api/competitions/[^/]+/triage/[^/]+/approve$",
        r"^/api/competitions/[^/]+/reset$",
        r"^/api/agent/config$",
        r"^/api/agent/traces/clear$",
        r"^/api/agent/traces/run-batch$",
        r"^/api/competitions/[^/]+/agent/triage-batch$",  # may auto-post answers
        r"^/api/ontology/context/promote-tacit$",
        r"^/api/competitions/[^/]+/agent/triage-assist/[^/]+$",  # overwrites the post's staff draft/route
    )
]
# 운영진 read-only views (queue drafts, traces, question pool, lint/dry-run analysis) — must not mutate shared state.
# Open to everyone when HOST_VIEW_PUBLIC=1 (demo: anyone can browse the 운영진 page); otherwise token-only.
HOST_VIEW_ROUTES: list[tuple[str, re.Pattern[str]]] = [
    ("POST", re.compile(p))
    for p in (
        r"^/api/lint$",
        r"^/api/competitions/[^/]+/bot-settings/test$",
        r"^/api/competitions/[^/]+/agent/audit$",
    )
] + [
    ("GET", re.compile(p))
    for p in (
        r"^/api/agent/traces$",
        r"^/api/agent/question-pool$",
    )
]
HOST_ROUTES = HOST_WRITE_ROUTES + HOST_VIEW_ROUTES

CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "  # single-file UI uses inline scripts/handlers
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data: https:; "
    "connect-src 'self'; "
    "object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)


def _production() -> bool:
    return bool(os.environ.get("RENDER")) or os.environ.get("REQUIRE_HOST_TOKEN") == "1"


def host_view_public() -> bool:
    return os.environ.get("HOST_VIEW_PUBLIC") == "1"


def is_host_route(method: str, path: str) -> bool:
    """Routes that need the 운영진 token right now (view routes are exempt when HOST_VIEW_PUBLIC=1)."""
    routes = HOST_WRITE_ROUTES if host_view_public() else HOST_ROUTES
    return any(m == method and p.match(path) for m, p in routes)


def staff_view_allowed(headers: Any) -> bool:
    """May this request see 운영진 read-only data (copilot drafts, full traces)?"""
    return host_view_public() or host_authorized(headers)


def host_authorized(headers: Any) -> bool:
    """True if this request may see 운영진-only data (valid token, or local dev with no token configured)."""
    token = os.environ.get("HOST_ACCESS_TOKEN", "")
    if not token:
        return not _production()
    given = str(headers.get("x-host-token") or "")
    return hmac.compare_digest(given.encode("utf-8"), token.encode("utf-8"))


class SecurityMiddleware:
    def __init__(self, app: Callable[[Scope, Receive, Send], Awaitable[None]]) -> None:
        self.app = app
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._last_sweep = time.monotonic()

    # --- helpers -----------------------------------------------------------------------------------------
    def _client_ip(self, scope: Scope) -> str:
        headers = dict(scope.get("headers") or [])
        # Behind Render's proxy only: each trusted proxy APPENDS the peer it saw, so the client-supplied prefix is
        # untrusted. Take the entry TRUSTED_PROXY_HOPS from the right (default 1 = what Render's edge observed).
        if os.environ.get("RENDER"):
            parts = [p.strip() for p in headers.get(b"x-forwarded-for", b"").decode("latin-1").split(",") if p.strip()]
            hops = max(1, _limit("TRUSTED_PROXY_HOPS", 1))
            if len(parts) >= hops:
                return parts[-hops]
        client = scope.get("client")
        return str(client[0]) if client else "unknown"

    def _rate_ok(self, ip: str, bucket: str, limit: int) -> bool:
        now = time.monotonic()
        if now - self._last_sweep > 300:  # drop idle buckets so memory stays bounded
            for k in [k for k, q in self._hits.items() if not q or now - q[-1] > 60]:
                del self._hits[k]
            self._last_sweep = now
        q = self._hits[(ip, bucket)]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= limit:
            return False
        q.append(now)
        return True

    @staticmethod
    async def _json(send: Send, status: int, payload: dict[str, Any], extra: list[tuple[bytes, bytes]] | None = None) -> None:
        """Early (middleware-generated) responses; callers pass the header-adding `send` so CSP etc. still apply."""
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = [(b"content-type", b"application/json; charset=utf-8"), (b"content-length", str(len(body)).encode())]
        await send({"type": "http.response.start", "status": status, "headers": headers + (extra or [])})
        await send({"type": "http.response.body", "body": body})

    def _host_auth_error(self, scope: Scope) -> tuple[int, str] | None:
        token = os.environ.get("HOST_ACCESS_TOKEN", "")
        if not token:
            if _production():
                return 503, "운영진 기능이 비활성화되어 있습니다 (서버에 HOST_ACCESS_TOKEN 미설정)."
            return None  # local dev: open
        given = dict(scope.get("headers") or []).get(HOST_TOKEN_HEADER, b"")
        if not hmac.compare_digest(given, token.encode("utf-8")):
            return 401, "운영진 인증이 필요합니다."
        return None

    # --- ASGI --------------------------------------------------------------------------------------------
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET")
        path = scope.get("path", "")
        ip = self._client_ip(scope)
        prod = _production()

        async def send_with_headers(msg: dict[str, Any]) -> None:
            if msg["type"] == "http.response.start":
                h = list(msg.get("headers") or [])
                h += [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                    (b"content-security-policy", CSP.encode()),
                ]
                if prod:
                    h.append((b"strict-transport-security", b"max-age=31536000; includeSubDomains"))
                msg = {**msg, "headers": h}
            await send(msg)

        # Authenticated 운영진 (valid token) skip the per-IP LLM bucket (batch triage/simulator); overall cap still applies
        is_staff = bool(os.environ.get("HOST_ACCESS_TOKEN")) and self._host_auth_error(scope) is None
        if not self._rate_ok(ip, "all", _limit("RATE_ALL_PER_MIN", 300)) or (
            method == "POST" and LLM_ROUTES.match(path) and not is_staff
            and not self._rate_ok(ip, "llm", _limit("RATE_LLM_PER_MIN", 20))
        ):
            await self._json(send_with_headers, 429, {"error": "요청이 너무 많습니다. 잠시 후 다시 시도해 주세요."}, [(b"retry-after", b"60")])
            return

        if is_host_route(method, path):
            err = self._host_auth_error(scope)
            if err:
                await self._json(send_with_headers, err[0], {"error": err[1], "auth": "host_token_required"})
                return

        headers = dict(scope.get("headers") or [])
        try:
            declared = int(headers.get(b"content-length", b"0") or 0)
        except ValueError:
            declared = 0
        too_large = {"error": "요청 본문이 너무 큽니다."}
        if declared > MAX_BODY_BYTES:
            await self._json(send_with_headers, 413, too_large)
            return

        # Buffer the (small, capped) body up front so a chunked / undeclared oversize body gets a clean 413
        # before the app runs (raising mid-handler would surface as a 500 from Starlette's error middleware).
        chunks: list[bytes] = []
        size = 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            if msg["type"] != "http.request":
                continue
            size += len(msg.get("body", b""))
            if size > MAX_BODY_BYTES:
                await self._json(send_with_headers, 413, too_large)
                return
            chunks.append(msg.get("body", b""))
            if not msg.get("more_body"):
                break
        body = b"".join(chunks)
        replayed = False

        async def replay_receive() -> dict[str, Any]:
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send_with_headers)
