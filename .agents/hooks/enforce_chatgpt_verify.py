"""Antigravity Lifecycle Hook enforcing strict Implementation <-> ChatGPT(Codex) Verification separation.

Events handled (via .agents/hooks.json):
  - PreInvocation (invocationNum == 0): snapshots the workspace fingerprint at turn start so ANY
    verifiable edit during the turn — via write_file, edit_file, OR run_command — is detected.
  - PreToolUse (write_file|edit_file|run_command): blocks direct tampering with .agents/verification/*
    and blocks `git push` without a matching ChatGPT(Codex) PASS receipt.
  - PostToolUse (write_file|edit_file|run_command): marks the conversation dirty whenever a
    verifiable file is edited directly or via shell command (fingerprint delta vs turn baseline).
  - Stop: blocks normal turn completion (NO_TOOL_CALL) until `python .agents/hooks/codex_verify.py`
    records a PASS receipt matching the current workspace fingerprint. Never clears dirty state on FAIL.
    (Antigravity's built-in MAX_FORCED_INVOCATIONS termination reason prevents unbounded loops.)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

HOOK_DIR = Path(__file__).resolve().parent
ROOT_DIR = HOOK_DIR.parent.parent
if str(HOOK_DIR) not in sys.path:
    sys.path.insert(0, str(HOOK_DIR))

from codex_verify import (  # noqa: E402
    VERIFY_DIR,
    _is_verifiable_path,
    compute_workspace_fingerprint,
    is_current_state_verified,
)

STATE_PATH = VERIFY_DIR / "turn_state.json"


def _to_rel_path(path_str: str) -> str:
    try:
        p = Path(path_str).resolve()
        return p.relative_to(ROOT_DIR.resolve()).as_posix()
    except Exception:
        return path_str.replace("\\", "/")


def _load_state() -> dict:
    if not STATE_PATH.exists():
        return {}
    try:
        data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_state(data: dict) -> None:
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def handle_pre_invocation(payload: dict) -> dict:
    # Snapshot turn-start fingerprint once per user turn (invocationNum == 0)
    if int(payload.get("invocationNum") or 0) != 0:
        return {}
    conv_id = str(payload.get("conversationId") or "default")
    ws = compute_workspace_fingerprint()
    state = _load_state()
    prev = state.get(conv_id) or {}
    state[conv_id] = {
        "baseline_fingerprint": ws["fingerprint"],
        "dirty": bool(prev.get("dirty", False)),
        "files": list(prev.get("files") or []),
    }
    _save_state(state)
    return {}


def handle_pre_tool_use(payload: dict) -> dict:
    tool_call = payload.get("toolCall") or {}
    name = str(tool_call.get("name") or "")
    args = tool_call.get("args") or {}

    # 1. Anti-tampering on write_file / edit_file
    if name in ("write_file", "edit_file"):
        target = _to_rel_path(str(args.get("Path") or args.get("path") or ""))
        if target.startswith(".agents/verification/"):
            return {
                "decision": "deny",
                "reason": (
                    "구현 에이전트는 ChatGPT(Codex) 검증 영수증(.agents/verification/*)을 직접 수정할 수 없습니다. "
                    "`python .agents/hooks/codex_verify.py`를 실행해 ChatGPT 독립 검증을 통과하세요."
                ),
            }
        return {"decision": "allow"}

    # 2. run_command checks
    if name == "run_command":
        # Normalize Windows separators so `.agents\verification\*` is caught like `.agents/verification/*`
        cmd = str(args.get("CommandLine") or args.get("command") or "").replace("\\", "/")

        # Block direct shell tampering with verification receipts/state (except via codex_verify.py itself)
        if any(tok in cmd for tok in ("last_receipt.json", "turn_state.json", ".agents/verification")) and "codex_verify.py" not in cmd:
            if re.search(
                r"(>|Set-Content|Out-File|Add-Content|tee|Remove-Item|del\b|rm\b|WriteAllText|open\(|write_text|unlink|mv\b|cp\b|Move-Item|Copy-Item)",
                cmd,
                re.I,
            ):
                return {
                    "decision": "deny",
                    "reason": "검증 영수증 및 훅 상태(.agents/verification/*)를 셸 명령으로 직접 조작할 수 없습니다.",
                }

        # Gate git push (excluding dry-run)
        if re.search(r"\bgit\s+push\b", cmd, re.I) and not re.search(r"(?:^|\s)(--dry-run|-n)(?:\s|$)", cmd):
            if re.search(r"(?:^|\s)--no-verify(?:\s|$)", cmd):
                return {
                    "decision": "deny",
                    "reason": "ChatGPT 검증 및 동기화 푸시 훅(--no-verify) 우회는 금지되어 있습니다.",
                }
            ok, msg, _ = is_current_state_verified(require_for_clean_tree=True)
            if not ok:
                return {
                    "decision": "deny",
                    "reason": (
                        f"[ChatGPT 독립 검증 미통과 — git push 차단]\n"
                        f"- 사유: {msg}\n"
                        f"- 필수 조치: `python .agents/hooks/codex_verify.py --focus \"<변경 요약>\"` 실행 후 PASS 영수증을 확보하세요."
                    ),
                }

    return {"decision": "allow"}


def handle_post_tool_use(payload: dict) -> dict:
    tool_call = payload.get("toolCall") or {}
    name = str(tool_call.get("name") or "")
    args = tool_call.get("args") or {}
    if payload.get("error"):
        return {}

    conv_id = str(payload.get("conversationId") or "default")

    if name in ("write_file", "edit_file"):
        rel = _to_rel_path(str(args.get("Path") or args.get("path") or ""))
        if _is_verifiable_path(rel):
            state = _load_state()
            entry = state.get(conv_id) or {}
            files = set(entry.get("files") or [])
            files.add(rel)
            entry["dirty"] = True
            entry["files"] = sorted(files)
            state[conv_id] = entry
            _save_state(state)
        return {}

    if name == "run_command":
        # Detect any verifiable file mutation performed via shell commands
        state = _load_state()
        entry = state.get(conv_id) or {}
        ws = compute_workspace_fingerprint()
        baseline = entry.get("baseline_fingerprint")
        if baseline and ws["fingerprint"] != baseline:
            entry["dirty"] = True
            entry["files"] = ws["changed_files"]
            state[conv_id] = entry
            _save_state(state)
        elif not baseline and ws["changed_files"]:
            # If PreInvocation wasn't seen yet, compare against receipt
            ok, _, _ = is_current_state_verified(require_for_clean_tree=False)
            if not ok:
                entry["dirty"] = True
                entry["files"] = ws["changed_files"]
                state[conv_id] = entry
                _save_state(state)

    return {}


def handle_stop(payload: dict) -> dict:
    # Allow abnormal/system terminations (USER_CANCELED, ERROR, MAX_FORCED_INVOCATIONS, etc.)
    reason = str(payload.get("terminationReason") or "")
    if reason and reason != "NO_TOOL_CALL":
        return {}
    # If background tasks (e.g. codex_verify.py) are still running, let the agent wait for wakeup
    if payload.get("fullyIdle") is False:
        return {}

    conv_id = str(payload.get("conversationId") or "default")
    state = _load_state()
    entry = state.get(conv_id) or {}
    ws = compute_workspace_fingerprint()

    baseline = entry.get("baseline_fingerprint")
    mutated_this_turn = bool(entry.get("dirty")) or (
        bool(baseline) and ws["fingerprint"] != baseline
    )
    if not mutated_this_turn:
        return {}

    # Because verifiable files mutated during this turn (including via local git commit),
    # strictly require a PASS receipt matching the current HEAD + working-tree fingerprint.
    ok, msg, detail = is_current_state_verified(require_for_clean_tree=True)
    if ok:
        # Only clear dirty state once ChatGPT(Codex) actually returned PASS for this exact fingerprint
        state[conv_id] = {
            "baseline_fingerprint": ws["fingerprint"],
            "dirty": False,
            "files": [],
        }
        _save_state(state)
        return {}

    # Preserve dirty=True strictly until verified PASS (never silently clear on retry)
    entry["dirty"] = True
    entry["files"] = detail.get("state", {}).get("changed_files") or entry.get("files") or []
    state[conv_id] = entry
    _save_state(state)

    changed = entry["files"]
    sample = ", ".join(changed[:5]) + (" ..." if len(changed) > 5 else "")
    return {
        "decision": "continue",
        "reason": (
            f"[구현/검증 분리 강제 훅 — ChatGPT 독립 검증 PASS 전 완료 금지]\n"
            f"- 상태: {msg}\n"
            f"- 검증 대상 파일: {sample}\n"
            f"- 조치: 자가 검증만으로 완료 선언하지 말고, 지금 `python .agents/hooks/codex_verify.py --focus \"<구현 요약>\"`을 실행해 "
            f"ChatGPT(Codex) 독립 검증을 받으세요. FAIL 항목이 있으면 수정 후 재검증해 PASS를 받을 때까지 반복하세요."
        ),
    }


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {}

    event = str(payload.get("hookEventName") or "")
    try:
        if event == "PreInvocation":
            out = handle_pre_invocation(payload)
        elif event == "PreToolUse":
            out = handle_pre_tool_use(payload)
        elif event == "PostToolUse":
            out = handle_post_tool_use(payload)
        elif event == "Stop":
            out = handle_stop(payload)
        else:
            out = {}
    except Exception as exc:
        if event == "PreToolUse":
            tool_call = payload.get("toolCall") or {}
            tname = str(tool_call.get("name") or "")
            targs = tool_call.get("args") or {}
            tcmd = str(targs.get("CommandLine") or targs.get("command") or "").replace("\\", "/")
            tpath = str(targs.get("Path") or targs.get("path") or "").replace("\\", "/")
            is_sensitive = (
                (tname in ("write_file", "edit_file") and ".agents/verification" in tpath)
                or (tname == "run_command" and (bool(re.search(r"\bgit\s+push\b", tcmd, re.I)) or ".agents/verification" in tcmd))
            )
            out = (
                {"decision": "deny", "reason": f"[ChatGPT 검증 훅 내부 오류 — 안전 차단] {exc}"}
                if is_sensitive
                else {"decision": "allow"}
            )
        elif event == "Stop":
            reason = str(payload.get("terminationReason") or "")
            if (not reason or reason == "NO_TOOL_CALL") and payload.get("fullyIdle") is not False:
                out = {
                    "decision": "continue",
                    "reason": f"[ChatGPT 검증 훅 내부 오류 — 수동 검증 확인 필요] {exc}",
                }
            else:
                out = {}
        else:
            out = {}

    # Write UTF-8 bytes directly: on Windows (cp949) consoles/pipes, print() crashes on '—' or rare Hangul,
    # which would silently drop a deny/continue decision.
    sys.stdout.buffer.write((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
