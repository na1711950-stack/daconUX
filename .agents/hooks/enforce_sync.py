"""Antigravity Lifecycle Hook enforcing push-time bidirectional Feature <-> Proposal sync.

Events handled (via .agents/hooks.json):
  - PreToolUse (run_command): blocks `git push --no-verify` bypasses and unsynced pushes
    (local WIP edits & commits remain completely frictionless)
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ontology.sync_check import build_graphs, enforce_diff, load_ontology


def format_violations(result: dict) -> str:
    lines = ["[푸시 기준 양방향 동기화 훅 차단 — 기능 구현 ⇔ 기획서 ⇔ 온톨로지]"]
    if result.get("push_ranges"):
        lines.append(f"- 검사 범위: {', '.join(result['push_ranges'])}")
    for v in result.get("violations", []):
        lines.append(f"- [{v['rule']}] ({v['direction']}): {v['message']}")
        for d in v.get("details", [])[:6]:
            lines.append(f"  * {d}")
        lines.append(f"  -> 필수 조치: {v['required_action']}")
    lines.append("검증 명령: python ontology/sync_check.py --enforce-diff --push")
    return "\n".join(lines)


def handle_pre_tool_use(payload: dict) -> dict:
    tool_call = payload.get("toolCall") or {}
    args = tool_call.get("args") or {}
    cmd = str(args.get("CommandLine") or args.get("command") or "")

    # Only gate git push invocations (let local edits & commits flow freely)
    if not re.search(r"\bgit\s+push\b", cmd, re.I):
        return {"decision": "allow"}

    # Allow dry-run inspection without blocking
    if re.search(r"(?:^|\s)(--dry-run|-n)(?:\s|$)", cmd):
        return {"decision": "allow"}

    # Block attempts to bypass pre-push hook via --no-verify
    if re.search(r"(?:^|\s)--no-verify(?:\s|$)", cmd):
        return {
            "decision": "deny",
            "reason": (
                "양방향 동기화 푸시 훅(--no-verify) 우회는 금지되어 있습니다. "
                "기능 구현과 기획서(SERVICE_PROPOSAL_V1.md) · 온톨로지(ontology/service_ontology.json)를 "
                "동기화한 뒤 정상 푸시하세요."
            ),
        }

    data, index = load_ontology()
    fwd, rev = build_graphs(data)
    res = enforce_diff("push", data, index, fwd, rev)
    if not res["ok"]:
        return {
            "decision": "deny",
            "reason": format_violations(res),
        }
    return {"decision": "allow"}


def main() -> None:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception:
        payload = {}

    event = str(payload.get("hookEventName") or "")
    try:
        if event == "PreToolUse":
            out = handle_pre_tool_use(payload)
        else:
            out = {}
    except Exception as exc:
        out = {"decision": "allow"} if event == "PreToolUse" else {}
        if event == "PreToolUse":
            targs = (payload.get("toolCall") or {}).get("args") or {}
            tcmd = str(targs.get("CommandLine") or targs.get("command") or "")
            if re.search(r"\bgit\s+push\b", tcmd, re.I):
                # Fail-closed for push (matches enforce_chatgpt_verify.py)
                out = {"decision": "deny", "reason": f"[동기화 훅 내부 오류 — 안전 차단] {exc}"}

    # UTF-8 bytes: print() can crash on Windows cp949 stdout and drop the deny decision.
    sys.stdout.buffer.write((json.dumps(out, ensure_ascii=False) + "\n").encode("utf-8"))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
