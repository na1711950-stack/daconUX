"""Starlette web server for Dacon/Daker Human-in-the-Loop Q&A & Rule Linter MVP."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from starlette.applications import Starlette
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
    return JSONResponse({"competitions": hub.list_competitions()})


async def create_custom_competition(request: Request) -> JSONResponse:
    payload: dict[str, Any] = await request.json()
    return JSONResponse(hub.create_custom_competition(payload))


async def get_competition(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    comp = hub.get_competition(cid)
    if not comp:
        return JSONResponse({"error": "Competition not found"}, status_code=404)
    return JSONResponse(comp)


async def run_lint(request: Request) -> JSONResponse:
    payload: dict[str, Any] = await request.json()
    return JSONResponse(lint_announcement(payload))


async def apply_lint_fix(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    fix_payload = dict(payload.get("fix") or {})
    if payload.get("custom_conflict"):
        fix_payload["custom_conflict"] = payload["custom_conflict"]
    comp = hub.apply_lint_fix(cid, fix_payload)
    return JSONResponse(comp)


async def preflight(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    res = hub.analyze_question(
        cid,
        str(payload.get("title") or ""),
        str(payload.get("body") or ""),
        payload.get("slots"),
    )
    return JSONResponse(res)


async def submit_question(request: Request) -> JSONResponse:
    cid = request.path_params["cid"]
    payload: dict[str, Any] = await request.json()
    title = str(payload.get("title") or "").strip()
    body = str(payload.get("body") or "").strip()
    if not title:
        return JSONResponse({"error": "제목을 입력해주세요."}, status_code=400)
    bot_reply_text = str(payload.get("bot_reply_text") or "").strip() or None
    if bool(payload.get("use_agent_llm", False)) and not bot_reply_text and bool(payload.get("auto_answer", True)):
        try:
            agent_res = await agent_runtime.run_participant_agent(
                hub,
                cid,
                title=title,
                body=body,
                slots=payload.get("slots") or {},
                allow_llm=True,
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
        slots=payload.get("slots") or {},
        auto_answer=bool(payload.get("auto_answer", True)),
        bot_reply_text=bot_reply_text,
    )
    return JSONResponse({"submitted": res, "competition": hub.get_competition(cid)})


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


routes = [
    Route("/", index, methods=["GET"]),
    Route("/api/competitions", list_competitions, methods=["GET"]),
    Route("/api/competitions/custom", create_custom_competition, methods=["POST"]),
    Route("/api/competitions/{cid:str}", get_competition, methods=["GET"]),
    Route("/api/lint", run_lint, methods=["POST"]),
    Route("/api/competitions/{cid:str}/apply-lint-fix", apply_lint_fix, methods=["POST"]),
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
