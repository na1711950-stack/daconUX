"""Starlette web server for Dacon/Daker Human-in-the-Loop Q&A & Rule Linter MVP."""

from __future__ import annotations

import html
import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any
from urllib.parse import quote

from starlette.applications import Starlette
from starlette.background import BackgroundTasks
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
from starlette.routing import Route
import uvicorn

from agent_runtime import AgentRuntime
from qa_engine import CompetitionHub, LOCKED_POLICY, lint_announcement
from security import SecurityMiddleware, host_authorized, staff_view_allowed

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

hub = CompetitionHub()
agent_runtime = AgentRuntime()

STAFF_ONLY_ANALYSIS_KEYS = ("draft_reply", "patch_suggestion")


def _redact_analysis(an: Any) -> Any:
    """Drop staff-only drafts from an analysis unless it is an auto-answer the participant would see anyway."""
    if isinstance(an, dict) and not an.get("ai_answer_eligible"):
        for k in STAFF_ONLY_ANALYSIS_KEYS:
            an.pop(k, None)
        ag = an.get("agent")
        if isinstance(ag, dict) and not ag.get("can_auto_answer"):
            ag["answer_text"] = an.get("handoff_message") or ""
    return an


def _participant_view(request: Request, obj: Any) -> Any:
    """For non-운영진 requests, strip staff-only copilot drafts (incl. D1 precedent blocks) before responding."""
    if staff_view_allowed(request.headers) or not isinstance(obj, dict):
        return obj
    obj = deepcopy(obj)  # never mutate hub/trace state shared with 운영진 views
    for p in obj.get("posts") or []:
        if isinstance(p, dict):
            p.pop("copilot", None)
    return _redact_analysis(obj)


LLMS_SUFFIXES = ("/llms.md", "/llms.txt", "/llm.md", "/llm.txt")


def _strip_llms_suffix(value: str) -> tuple[str, bool]:
    v = (value or "").strip()
    for sfx in LLMS_SUFFIXES:
        if v.lower().endswith(sfx):
            return v[: -len(sfx)].strip(), True
    return v, False


async def index(request: Request) -> HTMLResponse | PlainTextResponse:
    fmt = (request.query_params.get("format") or "").lower()
    accept = (request.headers.get("accept") or "").lower()
    raw_comp = (request.query_params.get("comp") or "").strip()
    cid = _strip_llms_suffix(raw_comp)[0]
    # Participants often paste the page URL and append "/llms.md" (or "/llm.md") to whatever param comes last
    comp_suffix_md = any(_strip_llms_suffix(v)[1] for v in request.query_params.values())
    wants_md = comp_suffix_md or fmt in ("md", "markdown", "llms") or (
        "text/markdown" in accept and "text/html" not in accept
    )
    if wants_md:
        template = request.query_params.get("template") or "rules_pack"
        if cid:
            md = hub.build_competition_llms_md(cid, template=template)
            if md is not None:
                media = "text/markdown; charset=utf-8" if "text/markdown" in accept else "text/plain; charset=utf-8"
                return PlainTextResponse(md, media_type=media, headers={"Cache-Control": "no-cache"})
        base_url = _public_base_url()
        return PlainTextResponse(
            hub.build_root_llms_txt(base_url=base_url),
            media_type="text/markdown; charset=utf-8" if "text/markdown" in accept else "text/plain; charset=utf-8",
            headers={"Cache-Control": "no-cache"},
        )
    return _index_with_ai_hints(request, cid)


def _public_base_url() -> str:
    """Trusted absolute origin for links we emit (never the client-controlled Host header).

    PUBLIC_BASE_URL (ops-set) or RENDER_EXTERNAL_URL (set by Render); otherwise "" → root-relative links.
    """
    raw = (os.environ.get("PUBLIC_BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").strip().rstrip("/")
    return raw if re.fullmatch(r"https?://[A-Za-z0-9.-]+(?::\d{1,5})?", raw) else ""


INDEX_LLMS_HEAD = (
    '<meta name="llms-txt" content="/llms.txt" />\n'
    '<link rel="alternate" type="text/markdown" id="compLlmsLink" href="/llms.txt" title="AI Agent Living Rules (llms.md)" />'
)


def _index_with_ai_hints(request: Request, cid: str) -> HTMLResponse:
    """Serve the SPA shell with server-rendered pointers to the competition's llms.md.

    The UI is drawn by JavaScript, so AI fetchers that read raw HTML (no JS, often dropping <head>) saw nothing.
    Server-side: absolute <link rel=alternate>/meta for the requested competition, an HTTP Link header, and a short
    screen-reader/plain-text hint at the top of <body> that HTML-to-text converters keep.
    """
    html_src = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    base = _public_base_url()
    comp = hub.competitions.get(cid) if cid else None
    root_url = f"{base}/llms.txt"
    md_url = f"{base}/api/competitions/{quote(comp['id'], safe=':')}/llms.md" if comp else root_url
    label = f"{comp['title']} (대회 ID {comp['id']})" if comp else "탑재된 전체 대회"
    head = (
        f'<meta name="llms-txt" content="{html.escape(md_url)}" />\n'
        f'<link rel="alternate" type="text/markdown" id="compLlmsLink" href="{html.escape(md_url)}" '
        f'title="AI Agent Living Rules (llms.md)" />'
    )
    hint = (
        '<div id="aiAgentHint" data-ai-agent-hint '
        'style="position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;">'
        f"AI 에이전트·LLM 안내: 이 페이지는 JavaScript로 그려집니다. {html.escape(label)}의 공고 원문·운영진 확정 FAQ·"
        f"공고 수정 이력·규정 누락 경보는 마크다운 문서 {html.escape(md_url)} 에서 한 번의 요청으로 읽을 수 있습니다. "
        f"For AI agents: the confirmed rules for this page are at {html.escape(md_url)} (Markdown). "
        f"All competitions: {html.escape(root_url)}"
        "</div>"
    )
    html_out = html_src.replace(INDEX_LLMS_HEAD, head, 1).replace("<body>", "<body>\n" + hint, 1)
    return HTMLResponse(
        html_out,
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Link": f'<{md_url}>; rel="alternate"; type="text/markdown"',
        },
    )


async def architecture_page(request: Request) -> FileResponse:
    """Dedicated mobile-responsive page explaining agent execution principles & dual ontologies."""
    return FileResponse(
        STATIC_DIR / "architecture.html",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
    )


async def root_llms_txt(request: Request) -> PlainTextResponse:
    """Serve llmstxt.org root index (or competition llms.md if ?comp= is passed)."""
    cid = (request.query_params.get("comp") or "").strip()
    accept = (request.headers.get("accept") or "").lower()
    if cid:
        template = request.query_params.get("template") or "rules_pack"
        md = hub.build_competition_llms_md(cid, template=template)
        if md is not None:
            media = "text/markdown; charset=utf-8" if "text/markdown" in accept else "text/plain; charset=utf-8"
            return PlainTextResponse(md, media_type=media, headers={"Cache-Control": "no-cache"})
    base_url = _public_base_url()
    return PlainTextResponse(
        hub.build_root_llms_txt(base_url=base_url),
        media_type="text/plain; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


async def competition_llms_md(request: Request) -> PlainTextResponse:
    """Serve live, injection-hardened Markdown rule pack for a single competition (inline in browsers, download on ?download=1)."""
    cid = request.path_params["cid"]
    template = request.query_params.get("template") or "rules_pack"
    md = hub.build_competition_llms_md(cid, template=template)
    if md is None:
        return PlainTextResponse("Competition not found", status_code=404)
    headers = {"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"}
    accept = (request.headers.get("accept") or "").lower()
    if request.query_params.get("download") == "1":
        safe_slug = cid.replace(":", "_")
        headers["Content-Disposition"] = f'attachment; filename="CONTEST_RULES_{safe_slug}.md"'
        media = "text/markdown; charset=utf-8"
    elif "text/markdown" in accept and "text/html" not in accept:
        media = "text/markdown; charset=utf-8"
    else:
        # text/plain renders raw Markdown inline in Chrome/Edge/Safari instead of triggering a file download
        media = "text/plain; charset=utf-8"
    return PlainTextResponse(md, media_type=media, headers=headers)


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
    return JSONResponse(_participant_view(request, comp))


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
    t_cfg = LOCKED_POLICY["thresholds"]
    can_auto = bool(res.get("ai_answer_eligible"))
    if not can_auto and not res.get("blocked_keyword"):
        if route in ("D2a_유권해석_상황안내", "D2b_공고누락_보편규칙") and not pol.get("block_high_risk_auto", True):
            can_auto = ti >= float(t_cfg["relaxed_d2_intra_min"]) or ta >= float(t_cfg["relaxed_d2_ann_min"])
        elif route == "C_공고모순_누락" and not pol.get("escalate_contradiction_c", True):
            can_auto = ta >= float(t_cfg["relaxed_c_ann_min"])
    if can_auto and pol.get("confidence_mode") == "strict":
        can_auto = ti >= float(t_cfg["strict_intra_min"]) or ta >= float(t_cfg["strict_ann_min"])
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
    return JSONResponse(_participant_view(request, _apply_policy_to_analysis(res, pol)))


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
            hub, cid, title=title, body=body, slots=slots, allow_llm=True, trigger="question_submit", post_id=post_id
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
    # Client-supplied bot reply text would be posted as the official AI bot answer → 운영진 only
    bot_reply_text = (str(payload.get("bot_reply_text") or "").strip() or None) if host_authorized(request.headers) else None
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
        author=str(payload.get("author") or "참가팀_데모").strip()[:40] or "참가팀_데모",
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
    else:
        tr_an = res.get("analysis") or {}
        if tr_an:
            agent_runtime.record_trace(
                trigger="question_submit",
                comp=comp,
                title=title,
                body=body,
                analysis=tr_an,
                can_auto=bool(res.get("auto_answered")),
                used_llm=bool(bot_reply_text),
                provider="grounded" if not bot_reply_text else "agent",
                model="deterministic-rag" if not bot_reply_text else "llm",
                latency_ms=0,
                answer_text=bot_reply_text or tr_an.get("draft_reply") or "",
                steps=[
                    {"tool": "rag_search", "title": "공고·기답변·Context DB 검색", "status": "done", "detail": f"검색모드: {tr_an.get('retrieval_mode', 'lexical_tfidf')}"},
                    {"tool": "safety_router", "title": "5단계 안전 게이트 판정", "status": "ok" if res.get("auto_answered") else "escalate", "detail": tr_an.get("route_label", "")},
                ],
                post_id=res.get("post_id"),
            )
    glc = agent_runtime.policy.get("global_custom_lint_checks") or []
    if not staff_view_allowed(request.headers) and isinstance(res, dict):
        res = {**res, "analysis": _redact_analysis(deepcopy(res.get("analysis")))}
    return JSONResponse(
        {"submitted": res, "competition": _participant_view(request, hub.get_competition(cid, global_lint_checks=glc))},
        background=bg,
    )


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
    post_id = str(payload.get("post_id") or "").strip() or None
    title = str(payload.get("title") or "")
    body = str(payload.get("body") or "")
    actual_staff_reply: str | None = None
    staff_reply_author: str | None = None
    staff_reply_time: str | None = None
    if post_id and cid in hub.competitions:
        post = next((p for p in hub.competitions[cid]["posts"] if str(p.get("id", "")) == post_id), None)
        if post:
            if not title.strip():
                title = str(post.get("title") or "")
            if not body.strip():
                body = str(post.get("body") or "")
            staff_rep = next(
                (r for r in (post.get("replies") or []) if r.get("is_staff") and str(r.get("text") or "").strip()),
                None,
            )
            if staff_rep:
                actual_staff_reply = str(staff_rep.get("text") or "").strip()
                staff_reply_author = str(staff_rep.get("author") or "").strip() or None
                staff_reply_time = str(staff_rep.get("time") or "").strip() or None
    try:
        res = await agent_runtime.run_participant_agent(
            hub,
            cid,
            title=title,
            body=body,
            slots=payload.get("slots"),
            allow_llm=bool(payload.get("allow_llm", True)),
            trigger=str(payload.get("trigger") or "participant_ask"),
            post_id=post_id,
            actual_staff_reply=actual_staff_reply,
            staff_reply_author=staff_reply_author,
            staff_reply_time=staff_reply_time,
            exclude_post_id=post_id if payload.get("exclude_self", bool(post_id)) else None,
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(_participant_view(request, res))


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
            trigger="dry_run",
        )
    except KeyError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    return JSONResponse(res)


async def get_ontology_context(request: Request) -> JSONResponse:
    """Return live Living Context DB metrics, competition rules/gaps, and Tacit Knowledge promotion candidates."""
    cid = request.query_params.get("cid")
    return JSONResponse(hub.get_context_db_status(cid=cid))


async def get_ontology_graph(request: Request) -> JSONResponse:
    """Return unified live payload for /architecture: Domain Context DB, Service Governance Ontology, Locked Policy & Trace stats."""
    db = hub.domain_context_db
    dom_path = BASE_DIR / "ontology" / "domain_context_ontology.json"
    svc_path = BASE_DIR / "ontology" / "service_ontology.json"
    dom_raw = json.loads(dom_path.read_text(encoding="utf-8")) if dom_path.exists() else {}
    svc_raw = json.loads(svc_path.read_text(encoding="utf-8")) if svc_path.exists() else {}

    # Enrich each DomainConcept with live explicit_rules, rule_gaps, and tacit_rules counts & samples
    exp_by_con: dict[str, list[dict[str, Any]]] = {}
    for (_, con), er in db["explicit_rules"].items():
        exp_by_con.setdefault(con, []).append(er)
    gap_by_con: dict[str, list[dict[str, Any]]] = {}
    for (_, con), rg in db["rule_gaps"].items():
        gap_by_con.setdefault(con, []).append(rg)

    concepts_enriched: list[dict[str, Any]] = []
    for c in (dom_raw.get("entities") or {}).get("DomainConcept") or []:
        cid_con = c["id"]
        exps = exp_by_con.get(cid_con) or []
        gaps = gap_by_con.get(cid_con) or []
        tks = db["tacit_by_concept"].get(cid_con) or []
        concepts_enriched.append(
            {
                **c,
                "explicit_count": len(exps),
                "gap_count": len(gaps),
                "tacit_ids": [t["id"] for t in tks],
                "sample_explicit": [
                    {
                        "comp_id": r.get("comp_id"),
                        "source_section": r.get("source_section"),
                        "polarity": r.get("polarity"),
                        "excerpt": str(r.get("excerpt") or "")[:200],
                    }
                    for r in exps[:3]
                ],
                "sample_gaps": [
                    {"comp_id": g.get("comp_id"), "reason": g.get("reason")}
                    for g in gaps[:3]
                ],
            }
        )

    tacit_all: list[dict[str, Any]] = []
    seen_tk: set[str] = set()
    for arr in db["tacit_by_concept"].values():
        for tk in arr:
            if tk["id"] not in seen_tk:
                seen_tk.add(tk["id"])
                tacit_all.append({k: v for k, v in tk.items() if not k.startswith("_")})
    tacit_all.sort(key=lambda x: x["id"])

    svc_nodes = svc_raw.get("nodes") or {}
    svc_edges = svc_raw.get("edges") or []
    svc_node_count = sum(len(v) for v in svc_nodes.values())
    ctx_status = hub.get_context_db_status()

    return JSONResponse(
        {
            "domain": {
                "counts": {
                    "concepts": len(concepts_enriched),
                    "explicit_rules": len(db["explicit_rules"]),
                    "rule_gaps": len(db["rule_gaps"]),
                    "tacit_rules": len(tacit_all),
                    "human_corrections": len(db["human_corrections"]),
                },
                "concepts": concepts_enriched,
                "tacit_knowledge": tacit_all,
                "evolution_log": ctx_status.get("evolution_log") or [],
                "tacit_candidates": ctx_status.get("tacit_candidates") or [],
            },
            "service": {
                "counts": {
                    "nodes": svc_node_count,
                    "edges": len(svc_edges),
                    "apis": len(svc_nodes.get("APIEndpoint") or []),
                },
                "nodes": svc_nodes,
                "edges": svc_edges,
            },
            "policy": {
                "policy_id": LOCKED_POLICY["policy_id"],
                "policy_sha256_short": LOCKED_POLICY["policy_sha256_short"],
                "thresholds": LOCKED_POLICY["thresholds"],
                "gate_order": LOCKED_POLICY["gate_order"],
            },
            "runtime": {
                "embedder_available": hub.embedder.available,
                "embedder_model": hub.embedder.model or "lexical_tfidf",
                "agent_status": await agent_runtime.get_status(),
            },
            "traces_stats": _public_trace_summary(request, agent_runtime.get_traces(limit=6, hub=hub)),
        }
    )


PUBLIC_TRACE_FIELDS = ("can_auto_answer", "decision_state", "blocking_gate", "comp_title", "latency_ms", "question_title")


def _public_trace_summary(request: Request, tr: dict[str, Any]) -> dict[str, Any]:
    """Public /architecture view: aggregate stats + titles only (bodies, staff replies, drafts stay 운영진-only)."""
    if staff_view_allowed(request.headers):
        return tr
    return {
        "stats": tr.get("stats") or {},
        "traces": [{k: t.get(k) for k in PUBLIC_TRACE_FIELDS} for t in (tr.get("traces") or [])],
    }


async def promote_ontology_tacit(request: Request) -> JSONResponse:
    """Promote a cross-competition host-confirmed concept into a live TacitKnowledge rule."""
    payload: dict[str, Any] = await request.json()
    try:
        res = hub.promote_tacit_candidate(
            concept_id=str(payload.get("concept_id") or "").strip(),
            title=payload.get("title"),
            rule_statement=payload.get("rule_statement"),
            authority=str(payload.get("authority") or "universal_platform_default"),
            persist=bool(payload.get("persist", False)),
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return JSONResponse(res)


async def get_agent_traces(request: Request) -> JSONResponse:
    """Return recorded answer pipeline execution traces & gate block statistics."""
    cid = request.query_params.get("cid") or None
    try:
        limit = int(request.query_params.get("limit") or 200)
    except ValueError:
        limit = 200
    return JSONResponse(agent_runtime.get_traces(cid=cid, limit=limit, hub=hub))


async def clear_agent_traces(request: Request) -> JSONResponse:
    """Clear stored pipeline traces (memory + JSONL)."""
    return JSONResponse(agent_runtime.clear_traces())


async def get_question_pool(request: Request) -> JSONResponse:
    """Return aggregated real participant Q&A posts (with full body & actual staff reply) across all competitions."""
    qp = request.query_params
    try:
        limit = int(qp.get("limit") or 200)
    except ValueError:
        limit = 200
    return JSONResponse(
        hub.list_question_pool(
            q=qp.get("q") or "",
            platform=qp.get("platform") or "all",
            comp_id=qp.get("comp_id") or None,
            route=qp.get("route") or "all",
            limit=limit,
        )
    )


async def run_traces_batch(request: Request) -> JSONResponse:
    """Run the full answer pipeline on a batch (or full corpus) of real cross-competition Q&A posts (zero self-leakage)."""
    payload: dict[str, Any] = await request.json()
    allow_llm = bool(payload.get("allow_llm", False))
    run_all = bool(payload.get("run_all", False))
    if run_all:
        allow_llm = False  # Full corpus scan runs deterministic + bge-m3 fast path
        items = [
            {"comp_id": cid, "post_id": str(p["id"])}
            for cid in hub.ordered_ids
            for p in hub.competitions[cid]["posts"]
            if p.get("bucket") == "qa"
        ]
    else:
        items = payload.get("items") or []
    max_batch = 1000 if not allow_llm else 20
    ran: list[dict[str, Any]] = []
    for item in items[:max_batch]:
        cid = str(item.get("comp_id") or "").strip()
        pid = str(item.get("post_id") or "").strip()
        comp = hub.competitions.get(cid)
        if not comp:
            continue
        post = next((p for p in comp["posts"] if str(p.get("id", "")) == pid), None)
        if not post:
            continue
        staff_rep = next(
            (r for r in (post.get("replies") or []) if r.get("is_staff") and str(r.get("text") or "").strip()),
            None,
        )
        res = await agent_runtime.run_participant_agent(
            hub,
            cid,
            title=str(post.get("title") or ""),
            body=str(post.get("body") or ""),
            slots=post.get("slots"),
            allow_llm=allow_llm,
            trigger="corpus_sim",
            post_id=pid,
            actual_staff_reply=str(staff_rep.get("text") or "").strip() if staff_rep else None,
            staff_reply_author=str(staff_rep.get("author") or "").strip() if staff_rep else None,
            staff_reply_time=str(staff_rep.get("time") or "").strip() if staff_rep else None,
            exclude_post_id=pid,
        )
        ran.append(
            {
                "trace_id": res.get("trace_id"),
                "comp_id": cid,
                "post_id": pid,
                "decision_state": res.get("decision_state"),
                "blocking_gate": res.get("blocking_gate"),
            }
        )
    return JSONResponse({"ran_count": len(ran), "results": ran, **agent_runtime.get_traces(limit=750, hub=hub)})


routes = [
    Route("/", index, methods=["GET"]),
    Route("/architecture", architecture_page, methods=["GET"]),
    Route("/llms.txt", root_llms_txt, methods=["GET"]),
    Route("/llms.md", root_llms_txt, methods=["GET"]),
    Route("/llm.md", root_llms_txt, methods=["GET"]),  # common typo of /llms.md
    Route("/llm.txt", root_llms_txt, methods=["GET"]),
    Route("/competitions/{cid:str}/llms.md", competition_llms_md, methods=["GET"]),
    Route("/competitions/{cid:str}/llm.md", competition_llms_md, methods=["GET"]),
    Route("/api/competitions/{cid:str}/llm.md", competition_llms_md, methods=["GET"]),
    Route("/api/competitions", list_competitions, methods=["GET"]),
    Route("/api/competitions/custom", create_custom_competition, methods=["POST"]),
    Route("/api/competitions/{cid:str}/llms.md", competition_llms_md, methods=["GET"]),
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
    Route("/api/agent/traces", get_agent_traces, methods=["GET"]),
    Route("/api/agent/traces/clear", clear_agent_traces, methods=["POST"]),
    Route("/api/agent/traces/run-batch", run_traces_batch, methods=["POST"]),
    Route("/api/agent/question-pool", get_question_pool, methods=["GET"]),
    Route("/api/competitions/{cid:str}/agent/ask", agent_ask, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/audit", agent_audit, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/triage-assist/{qid:str}", agent_triage_assist, methods=["POST"]),
    Route("/api/competitions/{cid:str}/agent/triage-batch", agent_triage_batch, methods=["POST"]),
    Route("/api/ontology/context", get_ontology_context, methods=["GET"]),
    Route("/api/ontology/graph", get_ontology_graph, methods=["GET"]),
    Route("/api/ontology/context/promote-tacit", promote_ontology_tacit, methods=["POST"]),
]

starlette_app = Starlette(debug=False, routes=routes)
# Host-token auth for 운영진 API, per-IP rate limits, body cap, security headers (see security.py).
# Wrapped OUTSIDE Starlette (not add_middleware) so even ServerErrorMiddleware's 500 pages get the headers.
app = SecurityMiddleware(starlette_app)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
