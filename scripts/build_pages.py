"""Build a read-only GitHub Pages snapshot of the console (UI shell + public data, no server, no API keys).

Every GET the UI makes is captured once through the real app (Starlette TestClient) and stored as a static file;
a small fetch shim injected into the pages maps `/api/...` GETs onto those files and answers every POST with a
"read-only demo" error. Personal fields (email / real names / phone) are stripped from every JSON payload.

Competition IDs contain ':' (e.g. `dacon:236771`), which git on Windows refuses in paths (core.protectNTFS), so
each ID is stored as `dacon__236771` (`_safe`) and the shim applies the same mapping. The snapshot is written
straight into a git commit (plumbing) instead of a working directory:

    python scripts/build_pages.py --base-url https://<owner>.github.io/<repo>   # updates refs/heads/gh-pages
    git push origin gh-pages
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
TEMPLATES = ("compliance", "coding_md", "preflight_prompt", "rules_pack")
PII_KEYS = {"email", "firstName", "lastName", "phone", "phoneNumber", "realName"}
READ_ONLY_MSG = "GitHub Pages 읽기 전용 데모입니다. 질문 제출·AI 분석·승인 같은 서버 기능은 동작하지 않아요."

SHIM = """<script>
(function () {
  var ROOT = location.pathname.replace(/[^\\/]*$/, '');
  window.__pagesRoot = ROOT;
  var realFetch = window.fetch.bind(window);
  var POOL = null;
  function safe(seg) { return encodeURIComponent(decodeURIComponent(seg).replace(/:/g, '__')); }
  function mapPath(u) {
    var p = u.pathname, q = u.searchParams, m;
    if (p === '/api/competitions') return 'api/competitions/index.json';
    if ((m = p.match(/^\\/(?:api\\/)?competitions\\/([^\\/]+)\\/llms?\\.md$/))) {
      var t = q.get('template');
      return 'api/competitions/' + safe(m[1]) + '/' + (t ? 'llms_' + encodeURIComponent(t) : 'llms') + '.md';
    }
    if ((m = p.match(/^\\/api\\/competitions\\/([^\\/]+)$/))) return 'api/competitions/' + safe(m[1]) + '/index.json';
    if (p === '/api/agent/status') return 'api/agent/status.json';
    if (p === '/api/agent/traces') return 'api/agent/traces.json';
    if (p === '/api/ontology/graph') return 'api/ontology/graph.json';
    if (p === '/api/ontology/context') {
      var c = q.get('cid');
      return 'api/ontology/context/' + (c ? safe(encodeURIComponent(c)) : 'index') + '.json';
    }
    if (/^\\/(llms?\\.(txt|md))$/.test(p)) return p.slice(1);
    return null;
  }
  window.__pagesMap = function (url) {
    var u = new URL(url, location.origin);
    var mapped = mapPath(u);
    return mapped ? ROOT + mapped : url;
  };
  function json(obj, status) {
    return new Response(JSON.stringify(obj), { status: status || 200, headers: { 'Content-Type': 'application/json' } });
  }
  async function pool(u) {
    if (!POOL) POOL = await (await realFetch(ROOT + 'api/agent/question-pool.json')).json();
    var q = u.searchParams, pf = q.get('platform') || 'all', route = q.get('route') || 'all';
    var cid = q.get('comp_id') || '', needle = (q.get('q') || '').trim().toLowerCase();
    var limit = parseInt(q.get('limit') || '200', 10) || 200;
    var items = (POOL.items || []).filter(function (it) {
      if (pf !== 'all' && it.platform !== pf) return false;
      if (cid && it.comp_id !== cid) return false;
      if (route !== 'all' && it.route !== route) return false;
      if (needle) {
        var hay = [it.comp_title, it.title, it.body, (it.concepts || []).join(' ')].join(' ').toLowerCase();
        if (hay.indexOf(needle) < 0) return false;
      }
      return true;
    });
    return json(Object.assign({}, POOL, { items: items.slice(0, limit), filtered_total: items.length }));
  }
  window.fetch = function (input, init) {
    if (typeof input !== 'string') return realFetch(input, init);
    var u = new URL(input, location.origin);
    if (u.origin !== location.origin || !/^\\/(api\\/|competitions\\/|llms?\\.)/.test(u.pathname)) return realFetch(input, init);
    var method = ((init && init.method) || 'GET').toUpperCase();
    if (method !== 'GET') return Promise.resolve(json({ error: READ_ONLY, read_only_demo: true }, 503));
    if (u.pathname === '/api/agent/question-pool') return pool(u);
    var mapped = mapPath(u);
    if (!mapped) return Promise.resolve(json({ error: READ_ONLY, read_only_demo: true }, 404));
    return realFetch(ROOT + mapped);
  };
  var READ_ONLY = __READ_ONLY__;
})();
</script>"""


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,})")
OFFICIAL_EMAIL_DOMAINS = {"dacon.io"}  # 운영 공식 연락처는 공고 정보라 유지


def _mask_emails(text: str) -> str:
    """Participants sometimes paste their own address into a question; keep only official organiser contacts."""
    return EMAIL_RE.sub(lambda m: m.group(0) if m.group(1).lower() in OFFICIAL_EMAIL_DOMAINS else "[이메일 비공개]", text)


def _scrub(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _scrub(v) for k, v in obj.items() if k not in PII_KEYS}
    if isinstance(obj, list):
        return [_scrub(v) for v in obj]
    if isinstance(obj, str):
        return _mask_emails(obj)
    return obj


def _rewrite_html(html: str) -> str:
    """Root-absolute links → relative to the Pages project root; inject the fetch shim first thing in <head>."""
    html = re.sub(r'(href|content)="/architecture"', r'\1="architecture.html"', html)
    html = re.sub(r'(href|content)="/(\?[^"]*)?"', lambda m: f'{m.group(1)}="./{m.group(2) or ""}"', html)
    html = re.sub(r'(href|content|src)="/((?:api/|competitions/|llms?\.)[^"]*)"', r'\1="\2"', html)
    html = html.replace("const llmsUrl = '/api/competitions/' + encodeURIComponent(CURRENT.id) + '/llms.md';",
                        "const llmsUrl = window.__pagesMap('/api/competitions/' + encodeURIComponent(CURRENT.id) + '/llms.md');")
    html = html.replace("window.location.href = url;", "window.location.href = window.__pagesMap ? window.__pagesMap(url) : url;")
    shim = SHIM.replace("__READ_ONLY__", json.dumps(READ_ONLY_MSG, ensure_ascii=False))
    banner = (
        '<div role="note" style="position:sticky;top:0;z-index:9999;background:#fff7e0;color:#5b4300;'
        'font:13px/1.5 system-ui,sans-serif;padding:6px 12px;text-align:center;border-bottom:1px solid #f0d58a;">'
        f"{READ_ONLY_MSG}</div>"
    )
    html = html.replace("<head>", "<head>\n" + shim, 1)
    return re.sub(r"(<body[^>]*>)", lambda m: m.group(1) + banner, html, count=1)


def _safe(cid: str) -> str:
    return cid.replace(":", "__")


def _rewrite_md(text: str, base: str) -> str:
    text = _mask_emails(text)
    return re.sub(
        r"(?<![\w.:/])/((?:api/|competitions/|llms?\.)[^\s)>\]\"'`]*)",
        lambda m: f"{base}/{_safe(m.group(1).replace('%3A', ':').replace('%3a', ':'))}",
        text,
    )


def build(base: str) -> dict[str, bytes]:
    for k in ("RENDER", "VERCEL", "HOST_ACCESS_TOKEN", "REQUIRE_HOST_TOKEN", "PUBLIC_BASE_URL",
              "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        os.environ.pop(k, None)
    os.environ["HOST_VIEW_PUBLIC"] = "1"
    os.environ["RATE_LLM_PER_MIN"] = os.environ["RATE_ALL_PER_MIN"] = "100000000"
    sys.path.insert(0, str(ROOT))
    from starlette.testclient import TestClient

    import app as app_module

    files: dict[str, bytes] = {".nojekyll": b""}
    with TestClient(app_module.app) as c:

        def get(path: str) -> Any:
            r = c.get(path)
            r.raise_for_status()
            return r

        def put_json(name: str, path: str) -> Any:
            data = _scrub(get(path).json())
            files[name] = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            return data

        files["index.html"] = _rewrite_html(get("/").text).encode("utf-8")
        files["architecture.html"] = _rewrite_html((ROOT / "static" / "architecture.html").read_text(encoding="utf-8")).encode("utf-8")
        root_md = _rewrite_md(get("/llms.txt").text, base).encode("utf-8")
        for name in ("llms.txt", "llms.md", "llm.txt", "llm.md"):
            files[name] = root_md

        comps = put_json("api/competitions/index.json", "/api/competitions")
        put_json("api/agent/status.json", "/api/agent/status")
        put_json("api/agent/traces.json", "/api/agent/traces?limit=750")
        put_json("api/agent/question-pool.json", "/api/agent/question-pool?platform=all&route=all&limit=1000000")
        put_json("api/ontology/graph.json", "/api/ontology/graph")
        put_json("api/ontology/context/index.json", "/api/ontology/context")

        items = comps if isinstance(comps, list) else comps.get("competitions") or comps.get("items") or []
        for comp in items:
            cid = str(comp["id"])
            qc = quote(cid, safe=":")
            sc = _safe(cid)
            put_json(f"api/competitions/{sc}/index.json", f"/api/competitions/{qc}")
            put_json(f"api/ontology/context/{sc}.json", f"/api/ontology/context?cid={quote(cid, safe='')}")
            md = _rewrite_md(get(f"/api/competitions/{qc}/llms.md").text, base).encode("utf-8")
            files[f"api/competitions/{sc}/llms.md"] = md
            files[f"competitions/{sc}/llms.md"] = md
            for t in TEMPLATES:
                files[f"api/competitions/{sc}/llms_{t}.md"] = _rewrite_md(
                    get(f"/api/competitions/{qc}/llms.md?template={t}").text, base
                ).encode("utf-8")
    return files


def _git(*args: str, data: bytes | None = None, env: dict[str, str] | None = None) -> str:
    out = subprocess.run(["git", "-C", str(ROOT), *args], input=data, capture_output=True, check=True, env=env)
    return out.stdout.decode("utf-8").strip()


def commit(files: dict[str, bytes], branch: str, message: str) -> str:
    index = ROOT / ".git" / "pages-build.index"
    env = {**os.environ, "GIT_INDEX_FILE": str(index)}
    try:
        _git("read-tree", "--empty", env=env)
        lines = []
        for path, data in sorted(files.items()):
            if "\t" in path or "\n" in path or path.startswith("/") or ".." in path.split("/"):
                raise ValueError(f"unsafe path: {path!r}")
            sha = _git("hash-object", "-w", "--stdin", data=data)
            lines.append(f"100644 blob {sha}\t{path}")
        _git("update-index", "--index-info", data=("\n".join(lines) + "\n").encode("utf-8"), env=env)
        tree = _git("write-tree", env=env)
        stored = len(_git("ls-tree", "-r", "--name-only", tree).splitlines())
        if stored != len(files):
            raise SystemExit(f"git stored {stored}/{len(files)} files — a path was rejected")
    finally:
        index.unlink(missing_ok=True)
    parent = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--verify", "-q", f"refs/heads/{branch}"],
                            capture_output=True).stdout.decode().strip()
    sha = _git("commit-tree", tree, *(["-p", parent] if parent else []), "-m", message)
    _git("update-ref", f"refs/heads/{branch}", sha)
    return sha


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", required=True, help="Pages URL, e.g. https://owner.github.io/repo")
    ap.add_argument("--branch", default="gh-pages")
    ap.add_argument("--dry-run", action="store_true", help="build and report sizes without committing")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9._-]+)*", base):
        raise SystemExit("--base-url must be a plain https URL")
    files = build(base)
    total = sum(len(v) for v in files.values())
    print(f"{len(files)} files, {total / 1e6:.1f} MB")
    if not args.dry_run:
        head = _git("rev-parse", "--short", "HEAD")
        print(commit(files, args.branch, f"pages: read-only snapshot of {head}"))


if __name__ == "__main__":
    main()
