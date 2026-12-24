"""Starlette web server for Dacon/Daker Human-in-the-Loop Q&A & Rule Linter MVP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.background import BackgroundTasks
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Route
import uvicorn

from agent_runtime import AgentRuntime
from qa_engine import CompetitionHub, lint_announcement

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

hub = CompetitionHub()
agent_runtime = AgentRuntime()


async def index(request: Request) -> FileResponse:
    return FileResponse(
        STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


async def list_competitions(request: Request) -> JSONResponse:
    glc = agent_runtime.policy.get("global_custom_lint_checks") or []
    return JSONResponse({"competitions": hub.list_competitions(global_lint_checks=glc)})


async def create_custom_competition(request: Request) -> JSONResponse:
    payload: dict[str, Any] = await request.json()
    return JSONResponse(hub.create_custom_competition(payload))


async def get_competition(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    glc = agent_runtime.policy.get("global_custom_lint_checks") or []
    comp = hub.get_competition(cid, global_lint_checks=glc)
    if not comp:
        return JSONResponse({"error": "Competition not found"}, status_code=404)
    return JSONResponse(comp)


async def run_lint(request: Request) -> JSONResponse:
    payload: dict[str, Any] = await request.json()
    extra_lc = list(payload.get("custom_lint_checks") or []) + list(
        agent_runtime.policy.get("global_custom_lint_checks") or []
    )
    return JSONResponse(lint_announcement(payload, extra_checks=extra_lc))


async def apply_lint_fix(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    fix_payload = dict(payload.get("fix") or {})
    if payload.get("custom_conflict"):
        fix_payload["custom_conflict"] = payload["custom_conflict"]
    comp = hub.apply_lint_fix(cid, fix_payload)
    return JSONResponse(comp)


def _apply_policy_to_analysis(res: dict[str, Any], pol: dict[str, Any]) -> dict[str, Any]:
    """Apply Host Agent Policy thresholds and safety rules onto a preflight/submit analysis."""
    if not pol.get("require_d1_slots", True):
        res["required_slots"] = []
    if not pol.get("auto_answer_enabled", True):
        res["ai_answer_eligible"] = False
        return res
    route = res.get("route")
    ti = res["intra_hits"][0]["score"] if res.get("intra_hits") else 0.0
    ta = res["ann_hits"][0]["score"] if res.get("ann_hits") else 0.0
    can_auto = bool(res.get("ai_answer_eligible"))
    if not can_auto and not res.get("blocked_keyword"):
        if route in ("D2a_유권해석_상황안내", "D2b_공고누락_보편규칙") and not pol.get("block_high_risk_auto", True):
            can_auto = ti >= 0.30 or ta >= 0.24
        elif route == "C_공고모순_누락" and not pol.get("escalate_contradiction_c", True):
            can_auto = ta >= 0.28
    if can_auto and pol.get("confidence_mode") == "strict":
        can_auto = ti >= 0.48 or ta >= 0.34
    res["ai_answer_eligible"] = can_auto
    if not can_auto and not res.get("handoff_message"):
        res["handoff_message"] = str(pol.get("handoff_message") or "")
    return res


async def preflight(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    comp = hub.competitions.get(cid)
    if not comp:
        return JSONResponse({"error": "Competition not found"}, status_code=404)
    pol = agent_runtime.effective_policy_for_comp(comp)
    res = hub.analyze_question(
        cid,
        str(payload.get("title") or ""),
        str(payload.get("body") or ""),
        payload.get("slots"),
        prioritize_live_faq=bool(pol.get("prioritize_live_faq", True)),
        allowed_sources=pol.get("allowed_sources"),
        blocked_keywords=pol.get("blocked_keywords"),
        custom_qa_pairs=pol.get("custom_qa_pairs"),
        handoff_message=pol.get("handoff_message"),
        custom_rules=pol.get("custom_rules"),
    )
    return JSONResponse(_apply_policy_to_analysis(res, pol))


async def _complete_async_ai_reply(
    cid: str, post_id: str, title: str, body: str, slots: dict[str, Any]
) -> None:
    """Run AI Agent synthesis in the background and push automatic reply + notification."""
    comp = hub.competitions.get(cid)
    if not comp:
        return
    pol = agent_runtime.effective_policy_for_comp(comp)
    if not pol.get("auto_answer_enabled", True):
        return
    ai_text: str | None = None
    analysis: dict[str, Any] | None = None
    try:
        agent_res = await agent_runtime.run_participant_agent(
            hub, cid, title=title, body=body, slots=slots, allow_llm=True
        )
        analysis = agent_res
        if agent_res.get("agent", {}).get("can_auto_answer"):
            ai_text = agent_res["agent"]["answer_text"]
    except Exception:
        analysis = None
    if analysis is None:
        analysis = hub.analyze_question(cid, title, body, slots)
    try:
        hub.attach_ai_triage_result(
            cid,
            post_id,
            analysis,
            ai_reply_text=ai_text,
            auto_post_if_eligible=True,
            bot_author=str(pol.get("bot_name") or "DACON AI 봇"),
            bot_disclaimer=str(pol.get("disclaimer") or ""),
            cite_sources=bool(pol.get("cite_sources", True)),
        )
    except Exception:
        pass


async def submit_question(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    title = str(payload.get("title") or "").strip()
    body = str(payload.get("body") or "").strip()
    if not title:
        return JSONResponse({"error": "제목을 입력해주세요."}, status_code=400)
    slots = payload.get("slots") or {}
    comp = hub.competitions.get(cid)
    if not comp:
        return JSONResponse({"error": "Competition not found"}, status_code=404)
    pol = agent_runtime.effective_policy_for_comp(comp)
    auto_answer = (
        bool(payload["auto_answer"])
        if "auto_answer" in payload
        else bool(pol.get("auto_answer_enabled", True))
    )
    if auto_answer:
        pre = hub.analyze_question(
            cid,
            title,
            body,
            slots,
            prioritize_live_faq=bool(pol.get("prioritize_live_faq", True)),
            allowed_sources=pol.get("allowed_sources"),
            blocked_keywords=pol.get("blocked_keywords"),
            custom_qa_pairs=pol.get("custom_qa_pairs"),
            handoff_message=pol.get("handoff_message"),
            custom_rules=pol.get("custom_rules"),
        )
        _apply_policy_to_analysis(pre, pol)
        if not pre["ai_answer_eligible"]:
            auto_answer = False
    async_ai = bool(payload.get("async_ai", False))
    bot_reply_text = str(payload.get("bot_reply_text") or "").strip() or None
    if not async_ai and bool(payload.get("use_agent_llm", False)) and not bot_reply_text and auto_answer:
        try:
            agent_res = await agent_runtime.run_participant_agent(
                hub, cid, title=title, body=body, slots=slots, allow_llm=True
            )
            if agent_res["agent"]["can_auto_answer"]:
                bot_reply_text = agent_res["agent"]["answer_text"]
        except Exception:
            pass
    res = hub.submit_question(
        cid,
        title=title,
        body=body,
        author=str(payload.get("author") or "참가팀_데모"),
        slots=slots,
        auto_answer=auto_answer,
        bot_reply_text=bot_reply_text,
        async_ai=async_ai,
        bot_author=str(pol.get("bot_name") or "DACON AI 봇"),
        bot_disclaimer=str(pol.get("disclaimer") or ""),
        cite_sources=bool(pol.get("cite_sources", True)),
        prioritize_live_faq=bool(pol.get("prioritize_live_faq", True)),
        allow_policy_auto=auto_answer,
        allowed_sources=pol.get("allowed_sources"),
        blocked_keywords=pol.get("blocked_keywords"),
        custom_qa_pairs=pol.get("custom_qa_pairs"),
        handoff_message=pol.get("handoff_message"),
        custom_rules=pol.get("custom_rules"),
    )
    bg = BackgroundTasks()
    if res.get("ai_pending"):
        bg.add_task(_complete_async_ai_reply, cid, res["post_id"], title, body, slots)
    glc = agent_runtime.policy.get("global_custom_lint_checks") or []
    return JSONResponse({"submitted": res, "competition": hub.get_competition(cid, global_lint_checks=glc)}, background=bg)


async def approve_triage(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    qid = request.path_params["qid"]
    payload: dict[str, Any] = await request.json()
    reply_text = str(payload.get("reply_text") or "").strip()
    if not reply_text:
        return JSONResponse({"error": "답변 내용을 입력해주세요."}, status_code=400)
    try:
        comp = hub.approve_triage(
            cid,
            qid,
            reply_text=reply_text,
            sync_faq=bool(payload.get("sync_faq", True)),
            apply_patch=bool(payload.get("apply_patch", False)),
            patch_section=payload.get("patch_section"),
            patch_addition=payload.get("patch_addition"),
            mail_handoff_note=bool(payload.get("mail_handoff_note", False)),
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(comp)


async def reset_competition(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    return JSONResponse(hub.reset_competition(cid))


async def get_agent_status(request: Request) -> JSONResponse:
    return JSONResponse(await agent_runtime.get_status())


async def configure_agent(request: Request) -> JSONResponse:
    payload: dict[str, Any] = await request.json()
    return JSONResponse(await agent_runtime.configure(payload))


async def agent_ask(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    try:
        res = await agent_runtime.run_participant_agent(
            hub,
            cid,
            title=str(payload.get("title") or ""),
            body=str(payload.get("body") or ""),
            slots=payload.get("slots"),
            allow_llm=bool(payload.get("allow_llm", True)),
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(res)


async def agent_audit(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    try:
        res = await agent_runtime.run_host_audit_agent(
            hub,
            cid,
            meta=payload.get("meta"),
            sections=payload.get("sections"),
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(res)


async def agent_triage_assist(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    qid = request.path_params["qid"]
    try:
        res = await agent_runtime.run_host_triage_assist(hub, cid, qid)
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(res)


async def agent_triage_batch(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    try:
        res = await agent_runtime.run_host_batch_triage(
            hub,
            cid,
            auto_answer_ab=bool(payload.get("auto_answer_ab", True)),
            max_items=int(payload.get("max_items", 8)),
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(res)


async def save_comp_bot_settings(request: Request) -> JSONResponse:
    """Save per-competition Q&A bot overrides + custom rules (plus optional global rule promotions)."""
    cid = request.path_params["cid"]
    if cid not in hub.competitions:
        return JSONResponse({"error": "Competition not found"}, status_code=404)
    payload: dict[str, Any] = await request.json()
    if "global_custom_rules" in payload or "global_custom_lint_checks" in payload:
        await agent_runtime.configure({"policy": {
            k: payload[k]
            for k in ("global_custom_rules", "global_custom_lint_checks")
            if k in payload
        }})
    glc = agent_runtime.policy.get("global_custom_lint_checks") or []
    comp = hub.set_comp_bot_settings(cid, payload.get("bot_settings") or payload, global_lint_checks=glc)
    return JSONResponse({"competition": comp, "agent_status": await agent_runtime.get_status()})


async def test_comp_bot_settings(request: Request) -> JSONResponse:
    """Dry-run one question against unsaved competition rules & global policy without mutating state."""
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    title = str(payload.get("title") or "").strip()
    body = str(payload.get("body") or "").strip()
    if not title:
        return JSONResponse({"error": "테스트할 질문 제목을 입력해 주세요."}, status_code=400)
    try:
        res = await agent_runtime.run_participant_agent(
            hub,
            cid,
            title=title,
            body=body,
            allow_llm=bool(payload.get("use_llm", False)),
            override_bs=payload.get("pending_settings"),
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(res)


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/competitions", list_competitions, methods=["GET"]),
    Route("/api/competitions/custom", create_custom_competition, methods=["POST"]),
    Route("/api/competitions/{cid:str}", get_competition, methods=["GET"]),
    Route("/api/lint", run_lint, methods=["POST"]),
    Route("/api/competitions/{cid:str}/apply-lint-fix", apply_lint_fix, methods=["POST"]),
    Route("/api/competitions/{cid:str}/bot-settings", save_comp_bot_settings, methods=["POST"]),
    Route("/api/competitions/{cid:str}/bot-settings/test", test_comp_bot_settings, methods=["POST"]),
    Route("/api/competitions/{cid:str}/preflight", preflight, methods=["POST"]),
    Route("/api/competitions/{cid:str}/questions", submit_question, methods=["POST"]),
    Route("/api/competitions/{cid:str}/triage/{qid:str}/approve", approve_triage, methods=["POST"]),
    Route("/api/competitions/{cid:str}/reset", reset_competition, methods=["POST"]),
    Route("/api/agent/status", get_agent_status, methods=["GET"]),
    Route("/api/agent/config", configure_agent, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/ask", agent_ask, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/audit", agent_audit, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/triage-assist/{qid:str}", agent_triage_assist, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/triage-batch", agent_triage_batch, methods=["POST"]),
]

app = Starlette(debug=False, routes=routes)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
