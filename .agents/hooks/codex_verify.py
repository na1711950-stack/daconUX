"""Independent Verification Runner (ChatGPT/Codex CLI or Claude Code CLI) & State Fingerprint Helper.

Separates roles strictly:
  - Implementing agent: edits code/UI/docs.
  - Verifying agent — a separate, fresh, read-only headless process:
      * codex : `codex exec -s read-only` (OS sandbox)
      * claude: `claude -p --permission-mode dontAsk` with a read-only tool allowlist and
                write tools explicitly disallowed
    It independently inspects the diff, checks requirements/regressions/edge cases, and emits a
    structured PASS/FAIL receipt. For both engines the workspace fingerprint is re-checked after the
    run, so any mutation during verification invalidates the receipt.

Usage:
  python .agents/hooks/codex_verify.py [--focus "..."] [--engine auto|codex|claude] [--model <model>]
    --engine auto (default): codex first; falls back to claude ONLY if the codex CLI is missing or
                             fails to run (e.g. usage limit). A FAIL verdict never falls back.
  python .agents/hooks/codex_verify.py --status
  python .agents/hooks/codex_verify.py --check-push
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
VERIFY_DIR = ROOT_DIR / ".agents" / "verification"
RECEIPT_PATH = VERIFY_DIR / "last_receipt.json"
SCHEMA_PATH = Path(__file__).resolve().parent / "verify_schema.json"

# Receipt signatures accepted by the gates (engine -> verifier id)
VERIFIER_IDS = {"codex": "openai-codex-chatgpt", "claude": "anthropic-claude-code"}

# Claude verifier: read-only tools only. Write/exec-capable tools are explicitly denied (deny rules win
# even if the user's settings default to a permissive mode); dontAsk denies anything not pre-approved.
CLAUDE_ALLOWED_TOOLS = [
    "Read",
    "Grep",
    "Glob",
    "Bash(git diff:*)",
    "Bash(git status:*)",
    "Bash(git show:*)",
    "Bash(git log:*)",
    "Bash(python -m py_compile:*)",
    "Bash(python ontology/sync_check.py --check)",
]
CLAUDE_DISALLOWED_TOOLS = [
    "Edit",
    "Write",
    "NotebookEdit",
    "Agent",
    "PowerShell",
    "mcp__*",
]
# Isolation: ignore user/local settings (their allow rules would merge in and re-enable write-capable
# tools) and load no MCP servers at all. Only the explicit allowlist above is usable.
CLAUDE_ISOLATION_FLAGS = ["--setting-sources", "project", "--strict-mcp-config"]

# Files that require independent ChatGPT/Codex verification when modified
VERIFIABLE_EXTENSIONS = {".py", ".html", ".js", ".ts", ".tsx", ".css", ".json", ".yml", ".yaml", ".sh"}
VERIFIABLE_EXACT = {"Dockerfile", "SERVICE_PROPOSAL_V1.md", "AGENTS.md"}
# Gate scripts without a verifiable extension (e.g. .githooks/pre-push) must also be fingerprinted
VERIFIABLE_PREFIXES = (".githooks/",)
IGNORED_PREFIXES = (
    ".agents/verification/",
    "data/pipeline_traces",
    "data/bge_m3_",
    "ontology/visualizer.html",
)


def _git(args: list[str]) -> tuple[int, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout


def _is_verifiable_path(rel_path: str) -> bool:
    p = rel_path.replace("\\", "/").strip()
    if not p:
        return False
    for pref in IGNORED_PREFIXES:
        if p.startswith(pref):
            return False
    if p in VERIFIABLE_EXACT or p.startswith(VERIFIABLE_PREFIXES):
        return True
    return Path(p).suffix.lower() in VERIFIABLE_EXTENSIONS


def get_head_sha() -> str:
    rc, out = _git(["rev-parse", "HEAD"])
    return out.strip() if rc == 0 else "NO_HEAD"


def get_changed_verifiable_files() -> list[str]:
    """Return sorted list of modified/staged/untracked verifiable files in working tree."""
    rc, out = _git(["status", "--porcelain", "-uall"])
    if rc != 0:
        return []
    files: set[str] = set()
    for line in out.splitlines():
        if len(line) < 4:
            continue
        raw = line[3:].strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1].strip()
        raw = raw.strip('"')
        if _is_verifiable_path(raw):
            files.add(raw.replace("\\", "/"))
    return sorted(files)


def compute_workspace_fingerprint() -> dict[str, Any]:
    """Deterministic SHA-256 fingerprint of current HEAD + all verifiable working-tree changes."""
    head_sha = get_head_sha()
    files = get_changed_verifiable_files()
    h = hashlib.sha256()
    h.update(f"HEAD:{head_sha}\n".encode("utf-8"))
    for rel in files:
        fp = ROOT_DIR / rel
        h.update(f"FILE:{rel}\n".encode("utf-8"))
        if fp.exists() and fp.is_file():
            try:
                h.update(fp.read_bytes())
            except Exception:
                h.update(b"<unreadable>")
        else:
            h.update(b"<deleted>")
        h.update(b"\n---\n")
    return {
        "head_sha": head_sha,
        "changed_files": files,
        "fingerprint": h.hexdigest(),
    }


def load_receipt() -> dict[str, Any] | None:
    if not RECEIPT_PATH.exists():
        return None
    try:
        data = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def is_current_state_verified(require_for_clean_tree: bool = False) -> tuple[bool, str, dict[str, Any]]:
    """Check whether the current workspace state has a matching PASS receipt from ChatGPT/Codex."""
    state = compute_workspace_fingerprint()
    receipt = load_receipt()

    if not state["changed_files"] and not require_for_clean_tree:
        return True, "검증 대상 구현 변경사항 없음", {"state": state, "receipt": receipt}

    if not receipt:
        return False, "ChatGPT(Codex) 검증 영수증(.agents/verification/last_receipt.json)이 없습니다.", {
            "state": state,
            "receipt": None,
        }

    if receipt.get("verifier") not in VERIFIER_IDS.values():
        return False, "유효한 독립 검증(ChatGPT/Codex 또는 Claude) 서명이 아닙니다.", {"state": state, "receipt": receipt}

    if receipt.get("fingerprint") != state["fingerprint"]:
        return (
            False,
            f"최근 구현 변경사항({len(state['changed_files'])}개 파일)이 마지막 ChatGPT 검증 이후 수정되었습니다.",
            {"state": state, "receipt": receipt},
        )

    if receipt.get("verdict") != "PASS":
        return (
            False,
            f"마지막 ChatGPT 검증 결과가 {receipt.get('verdict')}입니다: {receipt.get('summary', '')}",
            {"state": state, "receipt": receipt},
        )

    return True, f"독립 검증 PASS 일치 ({receipt.get('verifier')})", {"state": state, "receipt": receipt}


def _collect_diff_context(changed_files: list[str], max_chars: int = 24000) -> str:
    parts: list[str] = []
    _, stat_out = _git(["diff", "HEAD", "--stat"])
    if stat_out.strip():
        parts.append("## git diff HEAD --stat\n" + stat_out.strip())
    if changed_files:
        _, diff_out = _git(["diff", "HEAD", "--", *changed_files])
        if diff_out.strip():
            parts.append("## git diff HEAD (truncated if large)\n" + diff_out[:max_chars])
    # Include untracked verifiable files summary
    _, untracked = _git(["ls-files", "--others", "--exclude-standard"])
    untracked_ver = [f for f in untracked.splitlines() if _is_verifiable_path(f)]
    if untracked_ver:
        parts.append("## Untracked new files\n" + "\n".join(f"- {f}" for f in untracked_ver))
    return "\n\n".join(parts) if parts else "(No uncommitted diff; inspect latest commit via `git show --stat HEAD`)"


def _build_prompt(focus: str, state: dict[str, Any]) -> str:
    diff_ctx = _collect_diff_context(state["changed_files"])
    changed_list = "\n".join(f"- {f}" for f in state["changed_files"]) or "- (clean working tree; verify HEAD commit)"

    return f"""You are an independent QA/Security/Code Verifier.
Another agent implemented changes in this repository. Your job is STRICTLY INDEPENDENT VERIFICATION in read-only mode. Do NOT assume the implementer's claims are true.

Focus / Requested Change:
{focus or "(Verify all current uncommitted changes or latest HEAD commit)"}

Changed Verifiable Files ({len(state['changed_files'])}):
{changed_list}

{diff_ctx}

Verification Checklist:
1. Read the relevant changed code/HTML/tests directly from disk to confirm the diff is real, syntactically valid, and free of bugs, regressions, broken DOM IDs, or logic flaws.
2. Check edge cases (error handling, HTTP content-types/routes, security/safety gates, mobile/UI regressions if HTML changed).
3. If useful and fast, run non-destructive read-only checks (e.g. `python -m py_compile ...`, `python ontology/sync_check.py --check`, targeted test assertions) without modifying tracked files.
4. Decide verdict:
   - "PASS": No critical or major issues found; implementation satisfies requirements safely.
   - "FAIL": Any critical or major bug, missing requirement, broken contract, or unverified risky flaw exists.
Respond ONLY with the JSON matching the required output schema (concise Korean summaries preferred).
"""


def _run_codex(prompt: str, model: str, timeout_sec: int) -> tuple[int, dict[str, Any] | None, str]:
    """Returns (rc, verdict_json, cli_version). rc 0 = got a parseable verdict."""
    codex_bin = shutil.which("codex")
    if not codex_bin:
        print("[verify:codex] ERROR: `codex` CLI not found in PATH.", file=sys.stderr)
        return 2, None, ""

    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
        out_path = Path(tmp.name)

    cmd = [
        codex_bin,
        "exec",
        "-s",
        "read-only",
        "-C",
        str(ROOT_DIR),
        "--ephemeral",
        "--output-schema",
        str(SCHEMA_PATH),
        "-o",
        str(out_path),
    ]
    if model:
        cmd.extend(["-m", model])
    cmd.append("-")

    try:
        ver_proc = subprocess.run([codex_bin, "--version"], capture_output=True, text=True, timeout=10)
        codex_version = (ver_proc.stdout or ver_proc.stderr or "").strip() or "unknown"
    except Exception:
        codex_version = "unknown"

    print(f"[chatgpt-verify] Running independent ChatGPT/Codex review ({codex_version}, read-only)...")
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        out_path.unlink(missing_ok=True)
        print(f"[verify:codex] ERROR: Codex verification timed out after {timeout_sec}s.", file=sys.stderr)
        return 3, None, codex_version

    raw_out = out_path.read_text(encoding="utf-8", errors="replace").strip() if out_path.exists() else ""
    out_path.unlink(missing_ok=True)

    if proc.returncode != 0 or not raw_out:
        print("[verify:codex] ERROR: Codex CLI failed.", file=sys.stderr)
        if proc.stderr:
            print(proc.stderr[-1500:], file=sys.stderr)
        return 4, None, codex_version

    try:
        return 0, json.loads(raw_out), codex_version
    except Exception as exc:
        print(f"[verify:codex] ERROR: Failed to parse Codex JSON verdict: {exc}", file=sys.stderr)
        print(raw_out[:1000], file=sys.stderr)
        return 5, None, codex_version


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Best-effort: parse the last top-level {...} block containing a verdict from free text."""
    dec = json.JSONDecoder()
    found = None
    for i, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(text[i:])
        except Exception:
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            found = obj
    return found


def _run_claude(prompt: str, model: str, timeout_sec: int) -> tuple[int, dict[str, Any] | None, str]:
    """Run a fresh headless Claude Code session as a read-only verifier."""
    claude_bin = shutil.which("claude")
    if not claude_bin:
        print("[verify:claude] ERROR: `claude` CLI not found in PATH.", file=sys.stderr)
        return 2, None, ""

    try:
        ver_proc = subprocess.run([claude_bin, "--version"], capture_output=True, text=True, timeout=20)
        claude_version = (ver_proc.stdout or ver_proc.stderr or "").strip() or "unknown"
    except Exception:
        claude_version = "unknown"

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cmd = [
        claude_bin,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")),
        "--permission-mode",
        "dontAsk",
        "--no-session-persistence",
        *CLAUDE_ISOLATION_FLAGS,
        "--allowedTools",
        *CLAUDE_ALLOWED_TOOLS,
        "--disallowedTools",
        *CLAUDE_DISALLOWED_TOOLS,
    ]
    if model:
        cmd.extend(["--model", model])

    print(f"[verify:claude] Running independent Claude Code review ({claude_version}, read-only tools)...")
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=str(ROOT_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_sec,
        )
    except subprocess.TimeoutExpired:
        print(f"[verify:claude] ERROR: Claude verification timed out after {timeout_sec}s.", file=sys.stderr)
        return 3, None, claude_version

    out = (proc.stdout or "").strip()
    if proc.returncode != 0 or not out:
        print("[verify:claude] ERROR: Claude CLI failed.", file=sys.stderr)
        print(((proc.stderr or "") + "\n" + out)[-1500:], file=sys.stderr)
        return 4, None, claude_version

    try:
        envelope = json.loads(out)
    except Exception:
        envelope = None
    result: dict[str, Any] | None = None
    if isinstance(envelope, dict):
        if envelope.get("is_error"):
            print(f"[verify:claude] ERROR: {str(envelope.get('result') or '')[:1000]}", file=sys.stderr)
            return 4, None, claude_version
        so = envelope.get("structured_output")
        if isinstance(so, dict) and "verdict" in so:
            result = so
        else:
            result = _extract_json_object(str(envelope.get("result") or ""))
    if not result or result.get("verdict") not in ("PASS", "FAIL"):
        print("[verify:claude] ERROR: Failed to parse Claude JSON verdict.", file=sys.stderr)
        print(out[:1000], file=sys.stderr)
        return 5, None, claude_version
    return 0, result, claude_version


def run_verification(focus: str = "", model: str = "", timeout_sec: int = 0, engine: str = "auto") -> int:
    state = compute_workspace_fingerprint()
    prompt = _build_prompt(focus, state)

    engines = ["codex", "claude"] if engine == "auto" else [engine]
    used = ""
    result: dict[str, Any] | None = None
    cli_version = ""
    rc = 2
    for eng in engines:
        runner = _run_codex if eng == "codex" else _run_claude
        # Claude reads files via tools and is slower than codex; give it a larger default budget.
        eng_timeout = timeout_sec or (240 if eng == "codex" else 900)
        rc, result, cli_version = runner(prompt, model if engine != "auto" else "", eng_timeout)
        if rc == 0:
            used = eng
            break
        if eng != engines[-1]:
            print(f"[verify] {eng} unavailable (rc={rc}); falling back to next engine.", file=sys.stderr)
    if rc != 0 or result is None:
        return rc

    # Re-compute fingerprint AFTER the verifier runs; reject PASS if workspace mutated mid-verification
    post_state = compute_workspace_fingerprint()
    if post_state["fingerprint"] != state["fingerprint"]:
        print(
            f"[verify:{used}] ERROR: Workspace changed while verification was running "
            f"(before={state['fingerprint'][:12]}, after={post_state['fingerprint'][:12]}). "
            "Refusing to issue receipt; re-run verification on the settled workspace.",
            file=sys.stderr,
        )
        return 6

    receipt = {
        "verifier": VERIFIER_IDS[used],
        "engine": used,
        "engine_version": cli_version,
        "model": model or "default",
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "focus": focus,
        "head_sha": state["head_sha"],
        "fingerprint": state["fingerprint"],
        "changed_files": state["changed_files"],
        "verdict": result.get("verdict", "FAIL"),
        "summary": result.get("summary", ""),
        "checked_items": result.get("checked_items") or [],
        "issues": result.get("issues") or [],
        "commands_run": result.get("commands_run") or [],
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Independent Verification Receipt ({used}) ===")
    print(f"Verdict     : {receipt['verdict']}")
    print(f"Fingerprint : {receipt['fingerprint'][:12]} ({len(receipt['changed_files'])} changed files)")
    print(f"Summary     : {receipt['summary']}")
    if receipt["checked_items"]:
        print("Checked:")
        for item in receipt["checked_items"]:
            print(f"  - {item}")
    if receipt["issues"]:
        print("Issues:")
        for iss in receipt["issues"]:
            print(f"  - [{iss.get('severity')}] {iss.get('file')}: {iss.get('detail')}")
    print(f"Receipt     : {RECEIPT_PATH}")
    return 0 if receipt["verdict"] == "PASS" else 1


def main() -> None:
    # Avoid UnicodeEncodeError on Windows cp949 consoles when printing Korean/em-dash receipts.
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass
    parser = argparse.ArgumentParser(description="Independent ChatGPT/Codex verification runner")
    parser.add_argument("--focus", default="", help="Brief description of what was implemented")
    parser.add_argument(
        "--engine",
        choices=["auto", "codex", "claude"],
        default="auto",
        help="Verifier engine. auto = codex, falling back to claude only if codex cannot run",
    )
    parser.add_argument("--model", default="", help="Optional model override (only with explicit --engine)")
    parser.add_argument("--timeout", type=int, default=0, help="Timeout seconds (default: codex 240, claude 900)")
    parser.add_argument("--status", action="store_true", help="Print current verification state")
    parser.add_argument("--check-push", action="store_true", help="Exit 0 only if current tree/HEAD is verified PASS")
    args = parser.parse_args()

    if args.status or args.check_push:
        ok, msg, detail = is_current_state_verified(require_for_clean_tree=args.check_push)
        print(f"[chatgpt-verify] {'PASS' if ok else 'BLOCKED'}: {msg}")
        if not ok and args.check_push:
            print("실행 명령: python .agents/hooks/codex_verify.py --focus \"<변경 요약>\"")
            sys.exit(1)
        sys.exit(0)

    sys.exit(run_verification(focus=args.focus, model=args.model, timeout_sec=args.timeout, engine=args.engine))


if __name__ == "__main__":
    main()
