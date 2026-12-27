---
summary: Mandatory bidirectional sync contract + strict separation between Implementation (Antigravity) and Independent Verification (ChatGPT / OpenAI Codex CLI).
---

# Implementation ⇔ ChatGPT(Codex) Independent Verification Rule (Hook-Enforced)

This repository strictly separates **Implementation** from **Verification**:

1. **역할 분리 (Never Self-Certify)**
   - **구현(Antigravity)**: 코드·UI·온톨로지·문서 수정만 수행합니다.
   - **독립 검증(ChatGPT / OpenAI Codex CLI 또는 Claude Code CLI)**: 구현 완료 후 반드시 `python .agents/hooks/codex_verify.py --focus "<구현 요약>"`을 실행해 별도 프로세스의 read-only 검증자로부터 구조화된 `PASS`/`FAIL` 영수증(`.agents/verification/last_receipt.json`)을 발급받아야 합니다.
     - `--engine auto`(기본): Codex 우선, Codex CLI가 실행 불가(미설치·사용 한도 등)일 때만 Claude로 대체. `FAIL` 판정은 대체 실행하지 않습니다.
     - `--engine claude`: 새 headless 세션(`claude -p --permission-mode dontAsk --setting-sources project --strict-mcp-config`)에서 사용자 설정 allow 규칙·MCP 서버를 격리하고 읽기 전용 도구(Read/Grep/Glob, 일부 git·py_compile Bash)만 허용, 쓰기·PowerShell·MCP 도구는 명시 차단. 검증 전후 diff 지문이 바뀌면 영수증을 발급하지 않습니다.
     - 구현 에이전트와 같은 엔진으로 검증하더라도 반드시 이 스크립트(새 컨텍스트)를 거쳐야 하며, 대화 내 자가 판단으로 대체할 수 없습니다.
2. **FAIL 시 의무 조치**
   - ChatGPT(Codex)가 `FAIL`을 반환하면 보고된 `critical`/`major` 이슈를 수정한 뒤 `codex_verify.py`를 재실행해 `PASS`를 받을 때까지 완료 선언을 금지합니다.
3. **Hook 강제 (Never Bypass)**
   - **Agent `PostToolUse` + `Stop` 훅** (`.agents/hooks.json` → `.agents/hooks/enforce_chatgpt_verify.py`): 구현 파일 수정 후 현재 diff 지문(SHA-256)과 일치하는 ChatGPT `PASS` 영수증이 없으면 턴 종료를 차단하고 재실행을 강제합니다.
   - **Agent `PreToolUse` 훅**: `.agents/verification/*` 영수증 직접 수정·조작을 차단하고, ChatGPT `PASS` 없는 `git push` 및 `--no-verify`를 차단합니다.
   - **Git `pre-push` 훅** (`.githooks/pre-push`): 터미널에서 직접 실행하는 `git push`도 `codex_verify.py --check-push` 통과를 요구합니다.

---

# Feature ⇔ Proposal Bidirectional Sync Rule (Push-Time Enforced)

This repository enforces 1:1 traceability between code/UI, the ontology (`ontology/service_ontology.json`), and the service proposal (`SERVICE_PROPOSAL_V1.md`) **at `git push` time** so incremental local edits and WIP commits stay fast and uninterrupted.

## Push-Time Sync Rules

1. **기능 구현 → 기획서 (`CODE_TO_PROPOSAL`)**
   - Before pushing commits that modify `app.py`, `qa_engine.py`, `agent_runtime.py`, `static/index.html`, `eval_harness.py`, `Dockerfile`, or `render.yaml`:
     - Update `ontology/service_ontology.json` if routes, DOM IDs, code symbols, or capabilities changed.
     - Run `python ontology/sync_check.py --impact <NODE_ID>` and update every impacted `SEC-*` section in `SERVICE_PROPOSAL_V1.md` in the same push range.
2. **기획서 수정 → 기능 구현 (`PROPOSAL_TO_CODE`)**
   - Before pushing commits that modify implementation-coupled proposal sections (`SEC-03` 핵심 기능, `SEC-04` AI 활용 계획, `SEC-06` UX/UI 설계 방향, `SEC-08` 기대 효과 및 검증 계획) in `SERVICE_PROPOSAL_V1.md`:
     - Run `python ontology/sync_check.py --section <SEC-ID>` and commit the corresponding code/UI/test changes before pushing.
     - If the edited item is intentionally scheduled for a future phase rather than immediate implementation, register it in `ontology/service_ontology.json` with `"status": "planned"`.
3. **Hook Enforcement (Push Gate — Never Bypass)**
   - **Git Hook** (`.githooks/pre-push` via `core.hooksPath = .githooks`):
     - Automatically evaluates the entire pushed commit range (`<remote_sha>..<local_sha>`) via `python ontology/sync_check.py --enforce-diff --push --stdin-refs`.
     - Local edits and intermediate commits are NOT blocked.
   - **Agent Hook** (`.agents/hooks.json` -> `.agents/hooks/enforce_sync.py`):
     - `PreToolUse` on `run_command` blocks `git push --no-verify` and unsynced `git push` calls.
   - Verify any time before pushing:
     ```powershell
     python ontology/sync_check.py --enforce-diff --push
     ```
