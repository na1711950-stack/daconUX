"""Build the GitHub Pages demo: static snapshot for instant paint + the real engine running in the browser (Pyodide).

Every GET the UI makes is captured once through the real app (Starlette TestClient) and stored as a static file.
`scripts/pages_shim.js` serves those files while the in-browser engine (`scripts/pages_engine.py` → engine.zip)
boots, then routes every `/api/...` call — submit, analyse, draft, approve — through the same ASGI app inside
Pyodide. No server and no API keys (the Gemini G5 check is skipped). Personal fields (email / real names / phone)
are stripped from every payload and the engine's data.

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
BANNER_MSG = "GitHub Pages 데모 · 저장된 화면을 먼저 보여 주고, 브라우저 안에서 실제 엔진을 불러오는 중이에요."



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
    shim = '<script src="pages-shim.js"></script>'
    banner = (
        '<div id="pagesEngineBanner" role="status" aria-live="polite" style="position:sticky;top:0;z-index:9999;background:#fff7e0;color:#5b4300;'
        'font:13px/1.5 system-ui,sans-serif;padding:6px 12px;text-align:center;border-bottom:1px solid #f0d58a;">'
        f"{BANNER_MSG}</div>"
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
    sys.path.insert(0, str(ROOT / "scripts"))
    from starlette.testclient import TestClient

    import app as app_module

    from pages_engine import engine_zip

    files: dict[str, bytes] = {
        ".nojekyll": b"",
        "pages-shim.js": (ROOT / "scripts" / "pages_shim.js").read_bytes(),
        "engine/engine.zip": engine_zip(ROOT, _scrub, _mask_emails),
    }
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
            for name in ("llms.md", "llm.md"):  # /llm.md is a common typo of /llms.md
                files[f"competitions/{sc}/{name}"] = files[f"api/competitions/{sc}/{name}"] = md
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
    ap.add_argument("--out", help="write the site to this directory for local preview instead of committing")
    args = ap.parse_args()
    base = args.base_url.rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9._-]+)*", base):
        raise SystemExit("--base-url must be a plain https URL")
    files = build(base)
    total = sum(len(v) for v in files.values())
    print(f"{len(files)} files, {total / 1e6:.1f} MB")
    if args.out:  # local preview: python -m http.server -d <out>
        out = Path(args.out).resolve()
        for rel, data in files.items():
            dest = (out / rel).resolve()
            if out not in dest.parents:
                raise SystemExit(f"unsafe path: {rel!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        print(f"wrote {out}")
    if not args.dry_run and not args.out:
        head = _git("rev-parse", "--short", "HEAD")
        print(commit(files, args.branch, f"pages: demo snapshot + in-browser engine of {head}"))


if __name__ == "__main__":
    main()
