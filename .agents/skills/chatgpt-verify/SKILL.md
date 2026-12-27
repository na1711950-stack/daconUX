---
name: chatgpt-verify
description: >-
  Delegate independent code, UI, and regression verification to ChatGPT (local OpenAI Codex CLI in read-only sandbox)
  after implementing changes. Use whenever implementation edits are finished, when the Stop/push hook requires
  external verification, or when the user asks ChatGPT/Codex to verify work.
---

# Independent ChatGPT (Codex) Verification Workflow

This repository strictly separates **Implementation (Antigravity)** from **Verification (ChatGPT / OpenAI Codex CLI)**.

## Mandatory Workflow

1. **Finish implementation edits** (do NOT self-certify completion).
2. **Delegate verification to ChatGPT (Codex)** in a read-only sandbox:
   ```powershell
   python .agents/hooks/codex_verify.py --focus "<1-line summary of what changed>"
   ```
   - `codex_verify.py` computes a SHA-256 fingerprint of `HEAD` + all modified verifiable files, runs `codex exec -s read-only --ephemeral --output-schema .agents/hooks/verify_schema.json`, and saves the signed receipt to `.agents/verification/last_receipt.json`.
   - Never manually edit or forge `.agents/verification/*` (blocked by `PreToolUse` hook).
3. **Handle the verdict**:
   - **`PASS`**: Report both what you implemented and ChatGPT's independent verification summary (`checked_items`, `commands_run`, `fingerprint`).
   - **`FAIL`**: Fix every `critical`/`major` issue reported in `issues`, then re-run `python .agents/hooks/codex_verify.py --focus "..."` until `PASS`.
4. **Check status any time**:
   ```powershell
   python .agents/hooks/codex_verify.py --status
   ```
5. **If `codex` CLI is unauthenticated or offline**:
   - Report the exact error to the user (`codex login status`) and do NOT bypass hooks or mark verification as passed.
