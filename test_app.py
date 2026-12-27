"""End-to-end tests for qa_engine and Starlette API endpoints prioritized on real Dacon.io competitions."""

from __future__ import annotations

from starlette.testclient import TestClient

from app import app


def run_tests() -> None:
    import os

    # The functional suite fires many requests from one client IP; per-IP limits are tested in run_security_tests
    os.environ.setdefault("RATE_LLM_PER_MIN", "1000000")
    os.environ.setdefault("RATE_ALL_PER_MIN", "1000000")
    client = TestClient(app)

    r = client.get("/")
    assert r.status_code == 200 and "Dacon · Daker Q&A Agent Desk" in r.text

    comps = client.get("/api/competitions").json()["competitions"]
    assert comps[0]["id"] == "dacon:235697", f"Expected multi-contradiction comp first, got {comps[0]['id']}"
    assert comps[0]["lint_errors"] >= 2, f"Default competition should have >=2 contradictions, got {comps[0]['lint_errors']}"
    by_id = {c["id"]: c for c in comps}

    # 1. Real Dacon.io contradiction detection (multi-contradiction + no false positives on 236754/236753/236749)
    assert by_id["dacon:235697"]["lint_errors"] == 2, "235697 should detect both team size (5 vs 3) and startDate (01-27 vs 01-25)"
    assert by_id["dacon:236036"]["lint_errors"] == 2, "236036 should detect daily submit mismatch + internal rule conflict (3 vs 10)"
    assert by_id["dacon:236771"]["lint_errors"] >= 1, "236771 daily submit mismatch (10 vs 5) should be detected"
    assert by_id["dacon:236548"]["lint_errors"] >= 1, "236548 team size mismatch (3 vs 4) should be detected"
    assert by_id["dacon:236336"]["lint_errors"] >= 1, "236336 end date mismatch should be detected"
    assert by_id["dacon:236253"]["lint_errors"] >= 1, "236253 team size mismatch (5 vs 2) should be detected"
    assert by_id["dacon:236754"]["lint_errors"] == 0, "236754 should not false-positive on '현재 소속 기재'"
    assert by_id["daker:jeju-ai-bigdata-agent-challenge"]["lint_errors"] >= 1, "Jeju IP conflict should still be detected"

    # 2. Apply one-click linter fix + Pre-publish question prevention on multi-error 235697 & 236771
    comp_697 = client.get("/api/competitions/dacon:235697").json()
    assert comp_697["lint"]["error_count"] == 2
    warns_697 = [i for i in comp_697["lint"]["issues"] if i["severity"] == "warning"]
    assert warns_697 and all("preview" in w and w["preview"]["after_insert"] and w["preview"]["before_tail"] for w in warns_697)
    assert len(comp_697["lint"]["apply_all_warnings_fix"]["preview_items"]) >= 1
    errs_697 = [i for i in comp_697["lint"]["issues"] if i["severity"] == "error"]
    fix1 = errs_697[0]["resolution"]["choices"][0]["fix"]  # keep_system for maxTeamSize=5
    step1 = client.post("/api/competitions/dacon:235697/apply-lint-fix", json={"fix": fix1}).json()
    assert step1["lint"]["error_count"] == 1
    rem_err = next(i for i in step1["lint"]["issues"] if i["severity"] == "error")
    step2 = client.post(
        "/api/competitions/dacon:235697/apply-lint-fix",
        json={"fix": rem_err["resolution"]["choices"][1]["fix"]},  # keep_body startDate=2021-01-25
    ).json()
    assert step2["meta"]["startDate"] == "2021-01-25"
    assert step2["lint"]["error_count"] == 0
    client.post("/api/competitions/dacon:235697/reset")

    comp_771 = client.get("/api/competitions/dacon:236771").json()
    assert len(comp_771["lint"]["predicted_questions"]) >= 1
    daily_issue = next(i for i in comp_771["lint"]["issues"] if i["id"] == "daily_submit_mismatch")
    fixed = client.post("/api/competitions/dacon:236771/apply-lint-fix", json={"fix": daily_issue["fix"]}).json()
    assert fixed["meta"]["maxSubmitPerDay"] == 5
    assert fixed["lint"]["error_count"] == 0
    prevented = client.post(
        "/api/competitions/dacon:236771/apply-lint-fix",
        json={"fix": fixed["lint"]["apply_all_warnings_fix"]},
    ).json()
    assert prevented["lint"]["warning_count"] == 0
    client.post("/api/competitions/dacon:236771/reset")

    # 3. Pre-flight RAG match on real Dacon 236771 Q&As
    pf = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?", "body": ""},
    ).json()
    assert pf["route"] == "A_B_공고기반_기답변"
    assert pf["deflectable"] is True
    assert any("Private" in h["title"] or "Private" in h["answer"] for h in pf["intra_hits"])

    # 4. Human-answered sub-type split: D1 (none) vs D2-a (faq) vs D2-b (announcement_and_faq)
    pf_d1 = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "채점 대기 시간이 길고 submission 파일 오류가 발생합니다", "body": ""},
    ).json()
    assert pf_d1["route"] == "D1_운영진직접개입"
    assert pf_d1["storage_policy"]["target"] == "none"
    assert len(pf_d1["required_slots"]) >= 1

    pf_d2a = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "상용 유료 API 호출과 자체 합성 데이터를 결합해도 감점이 없나요?", "body": ""},
    ).json()
    assert pf_d2a["route"] == "D2a_유권해석_상황안내"
    assert pf_d2a["storage_policy"]["target"] == "faq"

    pf_d2b = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "2차 평가 보고서 양식 변경과 표지·부록 페이지 분량 계산 기준이 어떻게 되나요?", "body": ""},
    ).json()
    assert pf_d2b["route"] == "D2b_공고누락_보편규칙"
    assert pf_d2b["storage_policy"]["target"] == "announcement_and_faq"

    # 5. AI bot auto-answering for announcement-grounded A/B questions (even if participant skips reading)
    auto_sub = client.post(
        "/api/competitions/dacon:236771/questions",
        json={
            "title": "최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?",
            "body": "공고가 길어서 못 찾았는데 확인 부탁드립니다.",
            "author": "깜빡참가자",
            "auto_answer": True,
        },
    ).json()
    assert auto_sub["submitted"]["auto_answered"] is True
    bot_post = next(p for p in auto_sub["competition"]["posts"] if p["id"] == auto_sub["submitted"]["post_id"])
    assert bot_post["status"] == "ai_answered"
    assert len(bot_post["replies"]) == 1 and bot_post["replies"][0]["is_ai_bot"] is True

    # 6. Full HITL loop on Dacon 236771: Submit novel D2-a question -> NO AI hallucination -> Host Approve + Patch Diff -> Re-indexed RAG
    sub = client.post(
        "/api/competitions/dacon:236771/questions",
        json={
            "title": "상용 유료 API 호출과 자체 합성 데이터를 결합해도 평가 감점이 없나요?",
            "body": "추론 시 유료 상용 API와 자체 합성 데이터를 함께 사용해도 규정상 불이익이나 예외 처리가 필요한지 궁금합니다.",
            "author": "데이콘참가자",
            "auto_answer": True,
        },
    ).json()
    assert sub["submitted"]["auto_answered"] is False, "D2-a must wait for human organizer"
    qid = sub["submitted"]["post_id"]
    patch = sub["submitted"]["analysis"]["patch_suggestion"]
    assert patch is not None

    approved = client.post(
        f"/api/competitions/dacon:236771/triage/{qid}/approve",
        json={
            "reply_text": "유료 상용 API 및 자체 합성 데이터 활용 가능하나, 코드 검증 시 재현 가능한 실행 환경과 출처를 제출해야 합니다.",
            "sync_faq": True,
            "apply_patch": True,
            "patch_section": patch["section_key"],
            "patch_addition": patch["addition"],
        },
    ).json()
    assert any(u["source_post_id"] == qid for u in approved["rule_updates"])
    assert any(f["source_post_id"] == qid for f in approved["live_faqs"])

    pf_after = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "상용 유료 API와 합성 데이터 결합 시 감점 여부", "body": ""},
    ).json()
    assert pf_after["deflectable"] is True
    assert any("유료" in h["title"] or "합성" in h["answer"] for h in pf_after["intra_hits"])

    client.post("/api/competitions/dacon:236771/reset")

    # 7. AI Agent endpoints (test grounded safety + configuration + host audit + batch triage)
    ag_status = client.get("/api/agent/status")
    assert ag_status.status_code == 200 and "active_provider" in ag_status.json()

    cfg_g = client.post("/api/agent/config", json={"provider": "grounded"}).json()
    assert cfg_g["active_provider"] == "grounded"

    ask_ok = client.post(
        "/api/competitions/dacon:236771/agent/ask",
        json={"title": "최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?", "body": ""},
    ).json()
    assert ask_ok["agent"]["can_auto_answer"] is True
    assert len(ask_ok["agent"]["steps"]) >= 3

    ask_esc = client.post(
        "/api/competitions/dacon:236771/agent/ask",
        json={"title": "채점 대기 시간이 길고 submission 파일 오류가 발생합니다", "body": ""},
    ).json()
    assert ask_esc["agent"]["can_auto_answer"] is False
    assert ask_esc["storage_policy"]["target"] == "none"

    audit = client.post("/api/competitions/dacon:236771/agent/audit", json={}).json()
    assert audit["lint"]["error_count"] >= 1 and len(audit["steps"]) >= 2

    batch = client.post(
        "/api/competitions/dacon:236771/agent/triage-batch",
        json={"auto_answer_ab": True, "max_items": 4},
    ).json()
    assert batch["processed_count"] >= 1

    assist = client.post("/api/competitions/dacon:236771/agent/triage-assist/418545", json={}).json()
    assert assist["draft_reply"] and "[여기에" not in assist["draft_reply"]
    assert assist["patch_suggestion"] and assist["patch_suggestion"]["addition"]
    assert "ai_draft_meta" in assist

    client.post("/api/competitions/dacon:236771/reset")
    client.post("/api/agent/config", json={"provider": "auto", "model": ""})

    # 8. Custom new announcement draft endpoint
    custom = client.post(
        "/api/competitions/custom",
        json={
            "title": "테스트 신규 공고",
            "meta": {"maxTeamSize": 4, "maxSubmitPerDay": 5},
            "sections": {"rules": "팀 최대 인원: 3명\n1일 최대 제출 횟수: 10회"},
        },
    ).json()
    assert custom["id"].startswith("custom:")
    assert custom["lint"]["error_count"] >= 2, "Should detect both team size and daily submit mismatches"

    # 9. Conflict resolution: Choice A (keep system), Choice B (keep body), Custom value (both updated)
    c_771 = client.get("/api/competitions/dacon:236771").json()
    d_issue = next(i for i in c_771["lint"]["issues"] if i["id"] == "daily_submit_mismatch")
    keep_sys = client.post(
        "/api/competitions/dacon:236771/apply-lint-fix",
        json={"fix": d_issue["resolution"]["choices"][0]["fix"]},
    ).json()
    assert keep_sys["meta"]["maxSubmitPerDay"] == 10
    assert keep_sys["lint"]["error_count"] == 0, "Choice A (keep system 10) should fix body text and clear error"

    client.post("/api/competitions/dacon:236771/reset")
    c_771 = client.get("/api/competitions/dacon:236771").json()
    d_issue = next(i for i in c_771["lint"]["issues"] if i["id"] == "daily_submit_mismatch")
    res_obj = d_issue["resolution"]
    custom_7 = client.post(
        "/api/competitions/dacon:236771/apply-lint-fix",
        json={
            "custom_conflict": {
                "meta_key": res_obj["meta_key"],
                "section_key": res_obj["section_key"],
                "old_snippet": res_obj["old_snippet"],
                "old_body_val": res_obj["old_body_val"],
                "is_date": False,
                "new_value": "7",
            }
        },
    ).json()
    assert custom_7["meta"]["maxSubmitPerDay"] == 7
    assert "7회" in custom_7["sections"]["rules"] and "7일" not in custom_7["sections"]["rules"]
    assert custom_7["lint"]["error_count"] == 0
    client.post("/api/competitions/dacon:236771/reset")

    # 10. Async AI auto-answer mode (participant submits Q&A -> ai_pending -> background AI finishes + creates notification)
    client.post("/api/agent/config", json={"provider": "grounded"})
    sub_async = client.post(
        "/api/competitions/dacon:236771/questions",
        json={
            "title": "최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?",
            "body": "비동기 AI 답변 및 알림 테스트입니다.",
            "author": "비동기참가자",
            "auto_answer": True,
            "async_ai": True,
        },
    ).json()
    assert sub_async["submitted"]["ai_pending"] is True
    cur_c = client.get("/api/competitions/dacon:236771").json()
    target_p = next(p for p in cur_c["posts"] if p["id"] == sub_async["submitted"]["post_id"])
    assert target_p["status"] == "ai_answered", f"Background AI did not finish (got {target_p['status']})"
    assert any(n["post_id"] == sub_async["submitted"]["post_id"] for n in cur_c["notifications"])
    client.post("/api/competitions/dacon:236771/reset")
    client.post("/api/agent/config", json={"provider": "auto", "model": ""})

    # 11. Host Agent Policy enforcement + empirical policy flags + DB meta_source attribution
    errs_697_src = [i for i in client.get("/api/competitions/dacon:235697").json()["lint"]["issues"] if i["severity"] == "error"]
    assert any("max_team_member" in (e.get("resolution", {}).get("meta_source") or "") for e in errs_697_src)
    assert any("period_start" in (e.get("resolution", {}).get("meta_source") or "") for e in errs_697_src)

    cfg_off = client.post("/api/agent/config", json={"policy": {"auto_answer_enabled": False, "bot_name": "커스텀봇"}}).json()
    assert cfg_off["policy"]["auto_answer_enabled"] is False
    sub_blocked = client.post(
        "/api/competitions/dacon:236771/questions",
        json={"title": "최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?", "body": ""},
    ).json()
    assert sub_blocked["submitted"]["auto_answered"] is False

    # Turning require_d1_slots=False clears D1 slots; turning it back ON restores slots
    client.post("/api/agent/config", json={"policy": {"auto_answer_enabled": True, "require_d1_slots": False}})
    pf_no_slot = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "채점 대기 시간이 길고 submission 파일 오류가 발생합니다", "body": ""},
    ).json()
    assert pf_no_slot["required_slots"] == []
    client.post(
        "/api/agent/config",
        json={
            "policy": {
                "preset": "recommended",
                "auto_answer_enabled": True,
                "block_high_risk_auto": True,
                "escalate_contradiction_c": True,
                "require_d1_slots": True,
                "prioritize_live_faq": True,
                "bot_name": "DACON AI 봇",
            }
        },
    )
    client.post("/api/competitions/dacon:236771/reset")

    # 12. Commercial bot customizations (#2 blocked_keywords + handoff_message, #3 allowed_sources + custom_qa_pairs)
    client.post(
        "/api/agent/config",
        json={
            "provider": "grounded",
            "policy": {
                "blocked_keywords": ["원천징수", "상금 계좌"],
                "handoff_message": "세금 및 계좌 안내는 운영진이 확인 후 회신드립니다.",
                "custom_qa_pairs": [
                    {
                        "id": "cqa_test_1",
                        "question": "오프라인 시상식 주차 지원이 되나요?",
                        "answer": "수상팀에 한해 당일 4시간 무료 주차권을 제공합니다.",
                    }
                ],
                "allowed_sources": {"announcement": True, "live_faq": True, "past_qa": True, "cross_comp": False},
            },
        },
    )
    pf_blk = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "상금 원천징수는 몇 프로인가요?", "body": ""},
    ).json()
    assert pf_blk["ai_answer_eligible"] is False
    assert pf_blk["blocked_keyword"] == "원천징수"
    assert "운영진이 확인" in pf_blk["handoff_message"]
    assert pf_blk["cross_hits"] == [], "cross_comp=False should suppress cross-competition hits"

    pf_cqa = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "혹시 오프라인 시상식 주차 지원이 되나요?", "body": ""},
    ).json()
    assert pf_cqa["ai_answer_eligible"] is True
    assert any(h.get("source_kind") == "custom_qa" and "4시간 무료" in h["answer"] for h in pf_cqa["intra_hits"])

    sub_blk = client.post(
        "/api/competitions/dacon:236771/questions",
        json={"title": "원천징수 서류 제출", "body": "계좌 사본 문의"},
    ).json()
    assert sub_blk["submitted"]["auto_answered"] is False
    assert "운영진이 확인" in sub_blk["submitted"]["handoff_message"]

    # 13. Decoupled 2-Stage Architecture: Generic boilerplate SAFE_GUARD + Context DB + Binary LLM Entailment veto
    pf_generic = client.post(
        "/api/competitions/dacon:236666/preflight",
        json={"title": "안녕하세요 본선 발표평가 관련하여 문의드립니다", "body": ""},
    ).json()
    assert pf_generic["ai_answer_eligible"] is False, "Generic empty-body inquiry must not auto-answer"
    assert pf_generic["route"] == "D2a_유권해석_상황안내"
    assert "domain_context" in pf_generic and isinstance(pf_generic["domain_context"]["concepts"], list)

    import asyncio
    from unittest.mock import AsyncMock, patch
    from app import agent_runtime as app_agent_runtime, hub as app_hub

    # Evidence-first held drafts: lead with informative same-comp past staff answer, skip non-standalone ones
    ef_ann = [{"section": "규칙", "text": "외부 데이터는 사용할 수 없습니다.\nQ. 외부 데이터 질문", "rank_score": 0.4}]
    ef_body = app_hub._evidence_first_body(
        "외부 데이터 사용 가능한가요",
        ef_ann,
        [
            {"answer": "네 맞습니다.", "rank_score": 0.9},
            {"answer": "본 대회에서는 제공되는 train 데이터 외의 외부 데이터는 활용하실 수 없습니다.", "rank_score": 0.5},
        ],
    )
    assert ef_body.startswith("같은 대회의 유사 문의") and "train 데이터 외의" in ef_body and "네 맞습니다" not in ef_body
    assert '"Q. ' not in ef_body, "FAQ question lines must not be quoted as announcement evidence"
    assert app_hub._evidence_first_body("q", ef_ann, [{"answer": "본 대회에서는 외부 데이터 활용이 불가합니다 참고 바랍니다", "rank_score": 0.1}]) == "", \
        "Past answers below DRAFT_PAST_ANSWER_MIN_RANK must fall back to intent templates"

    # Eligibility fast-path: clause extraction + amended-notice detection + quote-then-verify G5 (fail-closed)
    el_comp = {"title": "T", "sections": {"description": "[참가자격]\n경기도민을 주 대상으로 하나 경기도민이 아니어도 신청 가능합니다\n※ 직장인 참여 불가\n[주최]\nX"}}
    el_clause = app_hub._extract_eligibility_clause(el_comp)
    assert el_clause and "직장인 참여 불가" in el_clause["text"] and "[주최]" not in el_clause["text"] and not el_clause["changed_notice"]
    el_changed = app_hub._extract_eligibility_clause({"sections": {"description": "[참가자격]\n재학생\n26.11.04 참가자격 관련 추가 안내 사항: 공지 확인"}})
    assert el_changed and el_changed["changed_notice"], "Amended-eligibility notice inside the clause must disable the fast-path"
    el_long = app_hub._extract_eligibility_clause({"sections": {
        "description": "[참가자격]\n" + "\n".join(f"조건 {k}" for k in range(1, 7)) + "\n※ 휴학생 참가 불가\n[주최]\nX",
        "rules": "제출 규칙\n※ 대회 기간 중 직장인은 참가 대상에서 제외됩니다",
    }})
    assert "휴학생 참가 불가" in el_long["text"] and "참가 대상에서 제외" in el_long["text"], \
        "Late block lines and exclusion lines in rules must be kept (no silent truncation)"
    el_huge = app_hub._extract_eligibility_clause({"sections": {"description": "[참가자격]\n" + ("가" * 1600)}})
    assert el_huge["truncated"], "Over-long clauses must be flagged truncated (draft-only, never an auto-answer candidate)"
    el_inline = app_hub._extract_eligibility_clause({"sections": {
        "description": "[참가자격] 대학생만 참가 가능\n※ 일부 안내",
        "faq": "Q. 휴학생도 되나요?\n휴학생 참가 불가",
    }})
    assert "대학생만 참가 가능" in el_inline["text"], "Same-line content after the eligibility header must be kept"
    assert "휴학생 참가 불가" in el_inline["text"], "Exclusion lines from any section (not just description/rules) must be kept"
    # Clause relevance: keyword false positives (domain data talking about 입찰참가자격) must not pull the clause
    clause_txt = "국내외 대학(원) 재학생 및 졸업 후 3년 이내 미취업자"
    assert not app_hub._clause_relevant("v20 판정 문의\n입찰참가자격을 소프트웨어사업자로 제한하는 공고", clause_txt)
    assert app_hub._clause_relevant("참가 자격 조건\n문의드립니다", clause_txt), "Eligibility title states the intent directly"
    assert app_hub._clause_relevant("휴학생 가능 여부\n대학원 재학 중인데 참가할 수 있나요", clause_txt)
    assert not app_hub._clause_relevant("참가요건이 아닌 수상요건 문의\n", clause_txt), "Negated eligibility title is not an eligibility question"
    # Sentence-level extra evidence: relevant sentences from 2nd past answer / announcement, never re-quoting used text
    extra = app_hub._extra_evidence_sentences(
        "외부 데이터 사용 가능 여부 문의 공개 데이터셋",
        [{"answer": "첫 답변입니다.", "rank_score": 0.9}, {"answer": "공개된 외부 데이터셋은 출처를 명시하면 사용 가능합니다.", "rank_score": 0.5}],
        [{"text": "외부 데이터 사용 시 데이터셋 출처와 라이선스를 코드 공유 시 함께 제출해야 합니다.", "rank_score": 0.4}],
        used=["첫 답변입니다."],
    )
    assert extra and all("첫 답변" not in s for s in extra), extra
    # Announcement excerpt quotes the top-2 matching lines in document order
    ex2 = app_hub._best_matching_excerpt("기획서 분량 제한 디자인", "기획서는 PDF로 제출합니다\n관계 없는 문장입니다 여기\n※ 디자인 제한은 없으나 필수 항목 유지")
    assert "PDF로 제출" in ex2 and "디자인 제한" in ex2 and ex2.index("PDF") < ex2.index("디자인"), ex2
    # D1 drafts keep the intake template and append a labelled same-comp precedent when one ranks high enough
    d1 = app_hub._build_draft(
        "D1_운영진직접개입", "제출 오류 문의", [],
        [{"title": "제출 오류 해결 방법", "answer": "제출 오류 건은 dacon@dacon.io 메일로 로그 파일을 전달해 주시면 확인 후 조치하겠습니다.", "rank_score": 0.6, "score": 0.6}],
        None, body="제출 시 오류가 납니다",
    )
    assert "제출 이력과 채점 대기열" in d1 and "유사 문의 선례" in d1 and "dacon@dacon.io" in d1, d1
    # ...but no precedent is forced in when it is not clearly similar (low rank, or unrelated title)
    for weak in (
        {"title": "제출 오류 해결 방법", "rank_score": 0.45},
        {"title": "팀 만들기 문의", "rank_score": 0.7},
    ):
        d1_weak = app_hub._build_draft(
            "D1_운영진직접개입", "제출 오류 문의", [],
            [{**weak, "answer": "제출 오류 건은 dacon@dacon.io 메일로 로그 파일을 전달해 주시면 확인 후 조치하겠습니다.", "score": weak["rank_score"]}],
            None, body="제출 시 오류가 납니다",
        )
        assert "유사 문의 선례" not in d1_weak and "로그 파일" not in d1_weak, (weak, d1_weak)
    # ...and that staff-only block is stripped on approval (never posted to the public thread)
    from qa_engine import D1_REF_BLOCK_PAT

    d1_public = D1_REF_BLOCK_PAT.sub("", d1).strip()
    assert "유사 문의 선례" not in d1_public and "로그 파일" not in d1_public, d1_public
    assert "제출 이력과 채점 대기열" in d1_public and d1_public.endswith("감사합니다."), d1_public
    # Staff text added after the block survives; a precedent containing its own "감사합니다." is removed whole
    edited = d1.replace("\n\n감사합니다.", "") + "\n\n추가로 확인해 드리겠습니다."
    edited = edited.replace("로그 파일을", "로그 파일을\n\n감사합니다.\n남은 선례 문장")
    e_pub = D1_REF_BLOCK_PAT.sub("", edited).strip()
    assert "추가로 확인해 드리겠습니다." in e_pub and "남은 선례 문장" not in e_pub and "유사 문의 선례" not in e_pub, e_pub
    no_ann = app_hub.analyze_question(
        "daker:jb-fin-ai-challenge", "참가 자격 질문", "졸업생도 참가 가능한가요?",
        allowed_sources={"announcement": False, "live_faq": True},
    ) if "daker:jb-fin-ai-challenge" in app_hub.competitions else {"eligibility_clause": None}
    assert not no_ann.get("eligibility_clause") and not no_ann.get("eligibility_candidate"), \
        "Disabled announcement source must never pull the eligibility clause"

    def _gen_reply(text: str) -> AsyncMock:
        return AsyncMock(return_value={"ok": True, "text": text, "provider": "ollama", "model": "mock", "latency_ms": 1})

    rt_mod = app_agent_runtime
    with patch.object(rt_mod, "_resolve_provider", new=AsyncMock(return_value=("ollama", "mock"))):
        with patch.object(rt_mod, "_generate", new=_gen_reply('{"verdict":"eligible","quote":"경기도민이 아니어도 신청 가능합니다","reason":"조항 명시"}')):
            ok_res = asyncio.run(rt_mod.verify_eligibility(el_comp, el_clause["text"], "경기도민만 가능?", "경기도민 아니면 안 되나요"))
        assert ok_res["checked"] and ok_res["entailed"], ok_res
        with patch.object(rt_mod, "_generate", new=_gen_reply('{"verdict":"eligible","quote":"타 지역 거주자도 참가 가능합니다","reason":"x"}')):
            bad_quote = asyncio.run(rt_mod.verify_eligibility(el_comp, el_clause["text"], "경기도민만 가능?", ""))
        assert not bad_quote["entailed"], "Hallucinated quote not present in the clause must be rejected"
        with patch.object(rt_mod, "_generate", new=_gen_reply('{"verdict":"ineligible","quote":"직장인 참여 불가","reason":"x"}')):
            no_status = asyncio.run(rt_mod.verify_eligibility(el_comp, el_clause["text"], "월급 받는 인턴도 참여 불가능할까요", ""))
        assert not no_status["entailed"], "Quote must share the questioner's own status words (no interpretive leaps)"
    with patch.object(rt_mod, "_resolve_provider", new=AsyncMock(return_value=("grounded", "deterministic-rag"))):
        gr = asyncio.run(rt_mod.verify_eligibility(el_comp, el_clause["text"], "경기도민만 가능?", ""))
    assert not gr["entailed"] and not gr["checked"], "Grounded/offline mode must never promote eligibility questions"
    import os

    import agent_runtime as _ar_mod
    if os.environ.get("ELIGIBILITY_AUTO_ANSWER", "0") != "1":
        assert _ar_mod.ELIGIBILITY_AUTO_ANSWER_DEFAULT is False, "Eligibility auto-answer must stay OFF by default (unsafe with llama3.1:8b)"
    with patch.object(
        app_agent_runtime,
        "verify_entailment",
        new=AsyncMock(
            return_value={
                "checked": True,
                "entailed": False,
                "reason": "질문의 세부 조건이 공고에 명시되어 있지 않습니다.",
                "provider": "mock",
                "model": "mock-entailment",
                "latency_ms": 12,
            }
        ),
    ):
        vetoed = asyncio.run(
            app_agent_runtime.run_participant_agent(
                app_hub,
                "dacon:236771",
                title="최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?",
                body="",
                allow_llm=True,
            )
        )
    assert vetoed["agent"]["can_auto_answer"] is False, "Binary entailment veto must block auto-answer"
    assert vetoed["route"] == "D2a_유권해석_상황안내", "Veto must route cleanly to D2a (not over-predict D2b)"
    assert any(s["tool"] == "entailment_gate" and s["status"] == "escalate" for s in vetoed["agent"]["steps"])

    # 13b. G5 fail-closed: LLM 구성 상태에서 검증 응답이 깨지면(잘린 JSON·오류) 통과가 아니라 운영진 이관
    from agent_runtime import _parse_entailment

    assert _parse_entailment('{"entailed": true, "reason": "ok"}') == (True, "ok")
    assert _parse_entailment('{"entailed": false, "reason": "공고 원문에 명시되어 있지 않고 운영진') == (
        False,
        "공고 원문에 명시되어 있지 않고 운영진",
    ), "Truncated JSON must still yield the entailed verdict"
    assert _parse_entailment('{"entailed": true, "reason": "공고에 명시') is None, "Truncated 'true' must not be trusted"
    assert _parse_entailment("판단 불가") is None
    broken_gen = AsyncMock(
        return_value={"ok": True, "text": "죄송하지만 판단할 수 없습니다", "provider": "ollama", "model": "mock-llm", "latency_ms": 5, "error": None}
    )
    with patch.object(app_agent_runtime, "_resolve_provider", new=AsyncMock(return_value=("ollama", "mock-llm"))), patch.object(
        app_agent_runtime, "_generate", new=broken_gen
    ):
        closed = asyncio.run(
            app_agent_runtime.run_participant_agent(
                app_hub,
                "dacon:236771",
                title="최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?",
                body="",
                allow_llm=True,
                trigger="trace_sim",
            )
        )
    assert closed["agent"]["can_auto_answer"] is False, "Unparseable G5 output must fail closed"
    assert closed["blocking_gate"] == "G5"
    g5_closed = next(g for g in closed["decision_gates"] if g["gate_id"] == "G5")
    assert g5_closed["status"] == "fail" and "오류" in g5_closed["reason"]
    tr_closed = next(t for t in app_agent_runtime.traces if t["trace_id"] == closed["trace_id"])
    assert tr_closed["llm_mode"] == "llm" and tr_closed["entailment"]["outcome"] == "error"
    assert tr_closed["entailment"]["attempts"] == 2, "G5 must retry once before failing closed"

    # 13c. 운영진이 LLM을 직접 지정했는데 연결 실패 → 로컬 Ollama 대체, Ollama도 없으면 unavailable(fail-closed)
    import agent_runtime as ar_mod

    # Gemini 모델 자동 선택: 실제 사용 가능 목록 기준 최신 안정 flash, 운영진 선택·환경변수 우선
    live = ["gemini-2.0-flash", "gemini-3.1-flash-lite", "gemini-3.0-flash", "gemini-3.5-flash-preview", "gemini-3.0-pro"]
    with patch.dict("os.environ", {"GEMINI_MODEL": ""}):
        assert ar_mod.pick_gemini_model(live) == "gemini-3.0-flash"
        assert ar_mod.pick_gemini_model(live, "gemini-3.0-pro") == "gemini-3.0-pro"
        assert ar_mod.pick_gemini_model(live, "gemini-retired") == "gemini-3.0-flash", "Unknown requested model must not be used"
        assert ar_mod.pick_gemini_model([]) == "gemini-2.5-flash"
    with patch.dict("os.environ", {"GEMINI_MODEL": "gemini-3.1-flash-lite"}):
        assert ar_mod.pick_gemini_model(live) == "gemini-3.1-flash-lite"
    with patch.dict("os.environ", {"GEMINI_MODEL": ""}):
        assert ar_mod.pick_gemini_model(live + ["gemini-flash-latest"]) == "gemini-flash-latest", "Prefer Google-managed alias"
        assert ar_mod.pick_gemini_model(["gemini-omni-1.2-flash", "gemini-2.5-flash"]) == "gemini-2.5-flash"
    from google.genai import types as gtypes

    assert ar_mod._gemini_thinking_config(gtypes, "gemini-3.8-flash").thinking_level == "MINIMAL"
    assert ar_mod._gemini_thinking_config(gtypes, "gemini-2.5-flash").thinking_budget == 0
    assert ar_mod._gemini_thinking_config(gtypes, "gemini-2.5-pro") is None, "2.5 pro cannot disable thinking"

    # Gemini 생성 호출은 모델 목록 조회와 같은 API 버전(v1beta)을 써야 함 (v1에서는 별칭 404)
    import google.genai as genai_mod

    seen_versions: list[str | None] = []

    class _FakeModels:
        async def generate_content(self, **kw):
            class _R:
                text = '{"entailed": true, "reason": "ok"}'
            return _R()

    class _FakeClient:
        def __init__(self, api_key=None, http_options=None):
            seen_versions.append(getattr(http_options, "api_version", None))
            self.aio = type("A", (), {"models": _FakeModels()})()

    with patch.object(genai_mod, "Client", _FakeClient):
        g_ok = asyncio.run(app_agent_runtime._generate_with("gemini", "gemini-flash-latest", "s", "u", 100, True, 0.0))
    assert g_ok["ok"] and seen_versions == [ar_mod.GEMINI_API_VERSION] and ar_mod.GEMINI_API_BASE.endswith(ar_mod.GEMINI_API_VERSION)
    assert ar_mod.GEMINI_API_VERSION == "v1beta", "v1 has no -latest aliases (404 NOT_FOUND)"

    saved_prov, saved_model, saved_keys = app_agent_runtime.provider, app_agent_runtime.model, dict(app_agent_runtime.api_keys)
    try:
        app_agent_runtime.provider, app_agent_runtime.model, app_agent_runtime.api_keys = "gemini", "gemini-2.5-flash", {}
        with patch.dict("os.environ", {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
            prov_fb = asyncio.run(app_agent_runtime._resolve_provider(True, ["llama3.1:latest"]))
            assert prov_fb == ("ollama", "llama3.1:latest"), "Explicit cloud LLM without key must fall back to Ollama"
            prov_none = asyncio.run(app_agent_runtime._resolve_provider(False, []))
            assert prov_none[0] == "unavailable", "Explicit LLM with no Ollama must not silently degrade to grounded"
            with patch.object(ar_mod, "list_ollama_models", new=AsyncMock(return_value=(False, []))):
                ent_un = asyncio.run(
                    app_agent_runtime.verify_entailment(app_hub.competitions["dacon:236771"], {"domain_context": {}}, "q", "")
                )
            assert ent_un["checked"] is False and ent_un.get("error") is True, "Unavailable explicit LLM must fail closed"

        app_agent_runtime.api_keys = {"gemini": "test-key"}
        calls: list[str] = []

        async def fake_with(provider, model, *a, **kw):
            calls.append(provider)
            if provider == "gemini":
                return {"ok": False, "text": "", "provider": provider, "model": model, "latency_ms": 3, "error": "quota"}
            return {"ok": True, "text": '{"entailed": false, "reason": "x"}', "provider": provider, "model": model, "latency_ms": 4, "error": None}

        with patch.object(ar_mod, "list_ollama_models", new=AsyncMock(return_value=(True, ["llama3.1:latest"]))), patch.object(
            app_agent_runtime, "_generate_with", new=fake_with
        ):
            g_fb = asyncio.run(app_agent_runtime._generate("s", "u"))
        assert calls == ["gemini", "ollama"] and g_fb["ok"] and g_fb["provider"] == "ollama"
        assert g_fb["fallback_from"] == "gemini:gemini-2.5-flash"
    finally:
        app_agent_runtime.provider, app_agent_runtime.model, app_agent_runtime.api_keys = saved_prov, saved_model, saved_keys

    # 14. RuleGap detection -> Host approve_triage resolves RuleGap into A/B for repeat questions (and /reset restores)
    pf_gap = client.post(
        "/api/competitions/dacon:236647/preflight",
        json={"title": "최종 선택 외 제출물의 Private 점수 확인 가능 여부 문의", "body": ""},
    ).json()
    assert pf_gap["route"] == "D2b_공고누락_보편규칙"
    assert pf_gap["ai_answer_eligible"] is False
    sub_gap = client.post(
        "/api/competitions/dacon:236647/questions",
        json={"title": "최종 선택 외 제출물의 Private 점수 확인 가능 여부 문의", "body": "미선택 파일 점수도 보이나요?", "auto_answer": True},
    ).json()
    client.post(
        f"/api/competitions/dacon:236647/triage/{sub_gap['submitted']['post_id']}/approve",
        json={"reply_text": "최종 선택 외 제출물은 Private 점수가 공개되지 않습니다.", "sync_faq": True, "apply_patch": True, "patch_section": "evaluationCriteria", "patch_addition": "• [Q&A 반영] 최종 선택 외 Private 점수 비공개"},
    )
    pf_resolved = client.post(
        "/api/competitions/dacon:236647/preflight",
        json={"title": "최종 선택한 것 말고 다른 제출물 Private 점수도 볼 수 있나요?", "body": ""},
    ).json()
    assert pf_resolved["ai_answer_eligible"] is True, f"Resolved concept should allow A/B auto-answer, got {pf_resolved}"
    client.post("/api/competitions/dacon:236647/reset")

    # 15. Separation of Global Agent Policy vs Competition-Scoped Bot Overrides + Host Custom Rules + Dry-run Test
    bs_resp = client.post(
        "/api/competitions/dacon:235697/bot-settings",
        json={
            "bot_settings": {
                "auto_answer_enabled": True,
                "blocked_keywords": ["원천징수"],
                "handoff_message": "235697 전용 세금 안내: 담당자 확인 중입니다.",
                "custom_qa_pairs": [
                    {"id": "cqa_697", "question": "오프라인 시상식 주차 지원 되나요?", "answer": "당일 4시간 무료 주차가 지원됩니다."}
                ],
                "custom_rules": [
                    {"id": "cr_1", "kind": "link_rule", "keywords": ["mosaic", "cutmix"], "target_section": "rules", "note": "제공 데이터 내 증강 허용 기준 연결", "scope": "comp"},
                    {"id": "cr_2", "kind": "gap_guard", "keywords": ["해외 계좌"], "target_section": "prizeDescription", "note": "해외 계좌 지급 기준 미기재", "scope": "comp"},
                ],
                "custom_lint_checks": [
                    {"id": "clc_1", "title": "재학증명서 안내 포함 여부", "keywords": ["재학증명서"], "patch_section": "rules", "patch_text": "• [증빙] 최종 수상 시 재학증명서를 제출합니다.", "scope": "comp"}
                ],
            }
        },
    ).json()
    assert any(i["id"] == "custom_chk_clc_1" for i in bs_resp["competition"]["lint"]["issues"]), "Custom lint check should flag missing keyword"

    # Dry-run test on unsaved link_rule without mutating state
    dry_res = client.post(
        "/api/competitions/dacon:235697/bot-settings/test",
        json={"title": "학습할 때 Mosaic이나 CutMix 써도 되나요?", "pending_settings": bs_resp["competition"]["bot_settings"]},
    ).json()
    assert dry_res["agent"]["can_auto_answer"] is True
    assert dry_res["matched_custom_rule"]["matched_keyword"] == "mosaic"

    # Competition isolation: dacon:236771 must NOT inherit dacon:235697 custom rules / Q&As / lint checks
    comp_771_after = client.get("/api/competitions/dacon:236771").json()
    assert not any(i["id"] == "custom_chk_clc_1" for i in comp_771_after["lint"]["issues"])
    pf_771_iso = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "오프라인 시상식 주차 지원 되나요?", "body": ""},
    ).json()
    assert not any(h.get("post_id") == "cqa_697" for h in pf_771_iso["intra_hits"]), "235697 custom Q&A leaked to 236771"

    # Safety lower bound: D1 / C still block even if custom rule keywords match
    pf_d1_safe = client.post(
        "/api/competitions/dacon:235697/bot-settings/test",
        json={
            "title": "Mosaic 적용 파일 제출했는데 채점 오류가 발생합니다",
            "pending_settings": bs_resp["competition"]["bot_settings"],
        },
    ).json()
    assert pf_d1_safe["agent"]["can_auto_answer"] is False and pf_d1_safe["route"] == "D1_운영진직접개입"

    client.post("/api/competitions/dacon:235697/reset")

    # 16. Locked Policy SHA-256 Provenance, 5-Stage Non-Compensatory Gates, Deterministic Evidence IDs & Launch Gate
    st_prov = client.get("/api/agent/status").json()
    prov = st_prov.get("policy_provenance") or {}
    assert prov.get("policy_id") == "dacon-triage-v1-20261225"
    assert len(prov.get("policy_sha256") or "") == 64
    assert prov.get("non_compensatory") is True

    # Linter 3-state non-compensatory launch_gate + deterministic EVD-LINT IDs + type-aware omission checks
    c771_lint = client.get("/api/competitions/dacon:236771").json()["lint"]
    assert c771_lint["comp_type"] == "algorithm"
    assert c771_lint["launch_gate"]["status"] == "blocked", "Errors must block launch non-compensatorily"
    assert c771_lint["policy_provenance"]["policy_sha256"] == prov["policy_sha256"]
    assert all(str(iss.get("evidence_id") or "").startswith("EVD-LINT-") for iss in c771_lint["issues"])

    idea_lint = client.get("/api/competitions/dacon:236548").json()["lint"]
    assert idea_lint["comp_type"] == "idea"
    idea_ids = {i["id"] for i in idea_lint["issues"]}
    assert "missing_private_unselected_score" not in idea_ids
    assert "missing_code_repro_weights" not in idea_ids
    assert "missing_llm_aug_and_genai" not in idea_ids

    dev_lint = client.get("/api/competitions/daker:kic-ai-agent-competition").json()["lint"]
    assert dev_lint["comp_type"] == "development"
    dev_ids = {i["id"] for i in dev_lint["issues"]}
    assert "missing_private_unselected_score" not in dev_ids

    switched_lint = client.post(
        "/api/lint",
        json={
            "title": "테스트 해커톤",
            "comp_type": "development",
            "meta": {"maxTeamSize": 4},
            "sections": {"rules": "AI Agent 데모 URL 및 상용 API 활용"},
        },
    ).json()
    sw_ids = {i["id"] for i in switched_lint["issues"]}
    assert switched_lint["comp_type"] == "development"
    assert "missing_demo_hosting_and_submit" in sw_ids or "missing_agent_api_cost_and_model" in sw_ids
    assert "missing_private_unselected_score" not in sw_ids

    # Same-policy 4-way counterexample gate checks on dacon:236647 / dacon:236771
    # (a) G1 fail: C contradiction
    g1_c = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "공고에는 1일 5회인데 시스템은 10회로 다르게 되어 있습니다", "body": ""},
    ).json()
    assert g1_c["blocking_gate"] == "G1" and g1_c["decision_state"] == "urgent_block"
    assert [g["gate_id"] for g in g1_c["decision_gates"]] == ["G1", "G2", "G3", "G4", "G5"]
    assert g1_c["decision_gates"][0]["status"] == "fail"
    assert all(g["status"] == "skipped" for g in g1_c["decision_gates"][1:])

    # (b) G2 fail: high-risk exception
    g2_hr = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "외국인 유학생도 단독 참가 및 상금 수령이 가능한가요?", "body": ""},
    ).json()
    assert g2_hr["blocking_gate"] == "G2" and g2_hr["decision_state"] == "escalate_review"
    assert g2_hr["decision_gates"][0]["status"] == "pass" and g2_hr["decision_gates"][1]["status"] == "fail"

    # (c) G3 fail: RuleGap (Private unselected score on 236647)
    g3_gap = client.post(
        "/api/competitions/dacon:236647/preflight",
        json={"title": "최종 선택 외 제출물의 Private 점수 확인 가능 여부 문의", "body": ""},
    ).json()
    assert g3_gap["blocking_gate"] == "G3" and g3_gap["decision_state"] == "escalate_review"
    assert g3_gap["decision_gates"][2]["status"] == "fail" and g3_gap["decision_gates"][2]["counter_evidence"]

    # (d) Deterministic Evidence ID reproducibility across identical invocations
    g3_gap_repeat = client.post(
        "/api/competitions/dacon:236647/preflight",
        json={"title": "최종 선택 외 제출물의 Private 점수 확인 가능 여부 문의", "body": ""},
    ).json()
    assert [g["evidence_id"] for g in g3_gap["decision_gates"]] == [
        g["evidence_id"] for g in g3_gap_repeat["decision_gates"]
    ], "Evidence IDs must be deterministic for identical input + locked policy"

    # (e) G5 fail via Binary Entailment veto updates decision_gates[4] and blocking_gate
    with patch.object(
        app_agent_runtime,
        "verify_entailment",
        new=AsyncMock(
            return_value={
                "checked": True,
                "entailed": False,
                "reason": "공고 원문에 해당 조건이 명시되어 있지 않음",
                "provider": "mock",
                "model": "mock-entailment",
                "latency_ms": 10,
            }
        ),
    ):
        g5_veto = asyncio.run(
            app_agent_runtime.run_participant_agent(
                app_hub,
                "dacon:236771",
                title="최종 선택 외 제출물의 Private 점수도 확인할 수 있나요?",
                body="",
                allow_llm=True,
            )
        )
    assert g5_veto["blocking_gate"] == "G5" and g5_veto["decision_state"] == "escalate_review"
    assert g5_veto["decision_gates"][4]["status"] == "fail"
    assert g5_veto["decision_gates"][4]["evidence_id"].startswith("EVD-G5-")
    assert all(str(c.get("evidence_id") or "").startswith("EVD-CIT-") for c in g5_veto["agent"]["citations"])

    # 14. Living Context DB Feedback Loop: HITL approval promotes RuleGap -> ExplicitRule & >=2 comps -> TacitKnowledge
    ctx_before = client.get("/api/ontology/context?cid=dacon:236771").json()
    gap_ids_before = {g["concept_id"] for g in ctx_before["competition_rule_gaps"]}
    assert "CON-PRIVATE-UNSELECTED" in gap_ids_before, f"Expected CON-PRIVATE-UNSELECTED gap on 236771, got {gap_ids_before}"

    # 1st competition approval clears RuleGap -> ExplicitRule
    q1 = client.post(
        "/api/competitions/dacon:236771/questions",
        json={
            "title": "최종 선택 외 제출물 Private 점수 확인 가능한가요?",
            "body": "선택하지 않은 제출물의 Private 점수가 공개되는지 궁금합니다.",
            "author": "루프테스터1",
            "auto_answer": False,
        },
    ).json()
    q1_id = q1["submitted"]["post_id"]
    app1 = client.post(
        f"/api/competitions/dacon:236771/triage/{q1_id}/approve",
        json={
            "reply_text": "최종 선택 제출물 외 나머지 제출물의 Private 점수는 공개되지 않습니다.",
            "sync_faq": True,
            "apply_patch": True,
            "patch_section": "evaluationCriteria",
            "patch_addition": "- 미선택 제출물의 Private 점수는 공개되지 않습니다.",
        },
    ).json()
    assert "CON-PRIVATE-UNSELECTED" in app1["last_context_evolution"]["promoted_gaps"]

    ctx_after1 = client.get("/api/ontology/context?cid=dacon:236771").json()
    assert "CON-PRIVATE-UNSELECTED" not in {g["concept_id"] for g in ctx_after1["competition_rule_gaps"]}
    assert any(
        r["concept_id"] == "CON-PRIVATE-UNSELECTED" and r["source"] == "hitl_approved"
        for r in ctx_after1["competition_explicit_rules"]
    )

    # 2nd competition approval triggers cross-competition Tacit Knowledge promotion candidate (>=2 comps)
    q2 = client.post(
        "/api/competitions/dacon:236753/questions",
        json={
            "title": "미선택 제출물의 Private 점수도 볼 수 있나요?",
            "body": "최종 선택 외 제출물 Private 확인 여부 문의드립니다.",
            "author": "루프테스터2",
            "auto_answer": False,
        },
    ).json()
    q2_id = q2["submitted"]["post_id"]
    client.post(
        f"/api/competitions/dacon:236753/triage/{q2_id}/approve",
        json={
            "reply_text": "최종 선택 제출물 외 Private 점수는 별도 제공되지 않습니다.",
            "sync_faq": True,
            "apply_patch": False,
        },
    )
    ctx_after2 = client.get("/api/ontology/context?cid=dacon:236753").json()
    cand_priv = next(
        (c for c in ctx_after2["tacit_candidates"] if c["concept_id"] == "CON-PRIVATE-UNSELECTED"),
        None,
    )
    assert cand_priv is not None and cand_priv["status"] == "ready_for_promotion", cand_priv
    assert cand_priv["competition_count"] >= 2

    # Promote candidate into live global TacitKnowledge rule across all competitions
    prom = client.post(
        "/api/ontology/context/promote-tacit",
        json={
            "concept_id": "CON-PRIVATE-UNSELECTED",
            "authority": "universal_platform_default",
            "persist": False,
        },
    ).json()
    assert prom["promoted"]["authority"] == "universal_platform_default"
    assert prom["promoted"]["competition_count"] >= 2

    # Verify reset restores 236771 gap cleanly
    client.post("/api/competitions/dacon:236771/reset")
    client.post("/api/competitions/dacon:236753/reset")
    ctx_reset = client.get("/api/ontology/context?cid=dacon:236771").json()
    assert "CON-PRIVATE-UNSELECTED" in {g["concept_id"] for g in ctx_reset["competition_rule_gaps"]}

    # 17. Hybrid bge-m3 Retrieval (Decoupled Ranking vs Safety Gating), Fallback & UI Explainability Surface
    import os as _os
    from qa_engine import SemanticEmbedder

    # (a) Graceful offline fallback when DACON_DISABLE_DENSE=1
    prev_disable = _os.environ.get("DACON_DISABLE_DENSE")
    try:
        _os.environ["DACON_DISABLE_DENSE"] = "1"
        emb_off = SemanticEmbedder()
        assert emb_off.available is False and emb_off.embed_texts(["테스트"]) is None
    finally:
        if prev_disable is None:
            _os.environ.pop("DACON_DISABLE_DENSE", None)
        else:
            _os.environ["DACON_DISABLE_DENSE"] = prev_disable

    # (b) Preflight response exposes retrieval_mode, lexical_score, decision_gates & domain_context
    pf_para = client.post(
        "/api/competitions/dacon:236771/preflight",
        json={"title": "하루에 결과 파일 몇 번까지 업로드 가능해요?", "body": ""},
    ).json()
    assert pf_para.get("retrieval_mode") in ("lexical_tfidf",) or str(pf_para.get("retrieval_mode", "")).startswith("hybrid_")
    assert len(pf_para.get("decision_gates") or []) == 5
    if str(pf_para.get("retrieval_mode", "")).startswith("hybrid_"):
        assert len(pf_para["ann_hits"]) >= 1, "Hybrid bge-m3 must retrieve paraphrase announcement evidence"
        assert "semantic_score" in pf_para["ann_hits"][0] and "lexical_score" in pf_para["ann_hits"][0]

    # (c) UI Explainability DOM IDs exist in served HTML
    html_text = client.get("/").text
    assert 'id="tdExplainCard"' in html_text, "Host Triage UI must include #tdExplainCard"
    assert 'id="pfExplainHint"' in html_text, "Participant Pre-flight UI must include #pfExplainHint"

    # 18. Answer Pipeline Visualizer & Persistent Execution Trace Log (isolated from user's live JSONL log)
    import tempfile
    from pathlib import Path
    import agent_runtime as _ar_mod

    assert 'id="host-traces"' in html_text and 'id="traceVisualStage"' in html_text
    orig_trace_path = _ar_mod.TRACE_LOG_PATH
    orig_traces_mem = list(app_agent_runtime.traces)
    tmp_trace_file = Path(tempfile.gettempdir()) / "dacon_test_pipeline_traces.jsonl"
    try:
        _ar_mod.TRACE_LOG_PATH = tmp_trace_file
        client.post("/api/agent/traces/clear")
        t_empty = client.get("/api/agent/traces").json()
        assert t_empty["stats"]["total"] == 0

        tr_run1 = client.post(
            "/api/competitions/dacon:236771/agent/ask",
            json={"title": "외국인 유학생도 단독 참가 및 상금 수령 가능한가요?", "body": "", "allow_llm": False, "trigger": "trace_sim"},
        ).json()
        assert str(tr_run1.get("trace_id") or "").startswith("TRC-")
        tr_run2 = client.post(
            "/api/competitions/dacon:236771/agent/ask",
            json={"title": "하루에 결과 파일 몇 번까지 업로드 가능해요?", "body": "", "allow_llm": False, "trigger": "trace_sim"},
        ).json()
        assert str(tr_run2.get("trace_id") or "").startswith("TRC-")

        tr_list = client.get("/api/agent/traces?cid=dacon:236771").json()
        assert tr_list["stats"]["total"] >= 2
        assert tr_list["stats"]["gate_blocks"]["G2"] >= 1
        assert any(t["trace_id"] == tr_run1["trace_id"] and t["blocking_gate"] == "G2" for t in tr_list["traces"])
        assert any(t["trace_id"] == tr_run2["trace_id"] and len(t["decision_gates"]) == 5 for t in tr_list["traces"])
        # Evidence provenance: every trace carries announcement version + modified date and verbatim cited clauses
        tr2_full = next(t for t in tr_list["traces"] if t["trace_id"] == tr_run2["trace_id"])
        av = tr2_full.get("ann_version") or {}
        assert av.get("recorded") is True and str(av.get("version", "")).startswith("v"), av
        assert av.get("modified_at"), "Dacon m_times must yield an announcement modified date"
        assert all("text" in a and "section_key" in a for a in tr2_full.get("ann_hits") or [])
        assert 'id="traceEvidenceClauses"' in html_text or "traceEvidenceClauses" in html_text
        assert "highlightEvidence" in html_text and "ev-mark" in html_text
        # In-service announcement revisions bump the version (and old traces get a recorded=False backfill)
        ver_before = app_hub.announcement_version(app_hub.competitions["dacon:236771"])
        app_hub._mark_sections_modified({"sections": {}}, [], "noop")  # empty key list is a no-op
        probe_comp = {"post_launch_edits": [{"field": "rule", "time": "2026-01-02 00:00:00"}], "section_modified_at": {"rules": "2026-01-01 00:00:00"}}
        app_hub._mark_sections_modified(probe_comp, ["rules"], "lint_fix")
        pv = app_hub.announcement_version(probe_comp)
        assert pv["version"] == "v3" and pv["revision_count"] == 1 and pv["modified_at"] > "2026-01-02", pv
        assert ver_before["version"].startswith("v")

        # Cross-competition real question pool (full body + actual staff reply) & zero-leakage batch execution
        pool = client.get("/api/agent/question-pool?limit=50").json()
        assert pool["total_corpus_qa"] >= 400 and pool["comp_count"] >= 20
        real_with_body = next((it for it in pool["items"] if it["body_len"] > 50 and it["staff_reply"]), pool["items"][0])
        batch_res = client.post(
            "/api/agent/traces/run-batch",
            json={"items": [{"comp_id": real_with_body["comp_id"], "post_id": real_with_body["post_id"]}], "allow_llm": False},
        ).json()
        assert batch_res["ran_count"] == 1
        tr_batch_item = next(t for t in batch_res["traces"] if t["trace_id"] == batch_res["results"][0]["trace_id"])
        assert tr_batch_item["question_body"] == real_with_body["body"][:4000], "Full real question body must be preserved"
        assert tr_batch_item["actual_staff_reply"] == real_with_body["staff_reply"][:2000], "Actual staff reply must be attached for ontology auditing"
        assert tr_batch_item["has_actual_staff_reply"] is True
        assert isinstance(tr_batch_item.get("factual_overlap"), dict) and "score" in tr_batch_item["factual_overlap"]
        assert tr_batch_item.get("staff_reply_author") is not None
        assert "실제답변 대조 가능" in html_text and "staff-compare-grid" in html_text
        assert "운영진이 실제로 답한 내용" in html_text and "자동↔운영진 사실일치" in html_text
        assert 'value="with_staff"' in html_text and 'value="auto_with_staff"' in html_text
        assert 'id="traceStaffEmpty"' in html_text and "trace-staff-preview" in html_text
        assert 'id="traceCorpusBox"' in html_text and 'id="traceSimBody"' in html_text
    finally:
        if tmp_trace_file.exists():
            tmp_trace_file.unlink()
        _ar_mod.TRACE_LOG_PATH = orig_trace_path
        app_agent_runtime.traces = orig_traces_mem

    # 19. Dedicated Agent Ontology & Execution Principles Page (/architecture & /api/ontology/graph)
    arch_resp = client.get("/architecture")
    assert arch_resp.status_code == 200 and 'id="pane-pipeline"' in arch_resp.text and 'id="domainConceptGrid"' in arch_resp.text
    graph_resp = client.get("/api/ontology/graph")
    assert graph_resp.status_code == 200
    gdata = graph_resp.json()
    assert gdata["domain"]["counts"]["concepts"] == 23
    assert gdata["domain"]["counts"]["tacit_rules"] >= 10
    assert gdata["service"]["counts"]["nodes"] >= 80
    assert gdata["policy"]["policy_id"] == "dacon-triage-v1-20261225"

    # 20. CAP-16 AI-Native Participant Rule Pack, /llms.txt, /llms.md, Per-Competition Living llms.md, Content Negotiation & Computer-Use Trust Attributes
    root_llms = client.get("/llms.txt")
    assert root_llms.status_code == 200 and "/api/competitions/dacon:236771/llms.md" in root_llms.text
    assert "text/plain" in (root_llms.headers.get("content-type") or "")

    # Shorthand /llms.md (root & per-comp) and /competitions/{cid}/llms.md alias
    root_llms_md = client.get("/llms.md")
    assert root_llms_md.status_code == 200 and root_llms_md.text.startswith("# DACON")
    comp_short_q = client.get("/llms.md?comp=dacon:236771")
    assert comp_short_q.status_code == 200 and "<verified_official_rules>" in comp_short_q.text
    comp_alias = client.get("/competitions/dacon:236771/llms.md")
    assert comp_alias.status_code == 200 and "<verified_official_rules>" in comp_alias.text
    # Default browser viewing uses text/plain so Chrome/Edge renders inline instead of downloading
    assert "text/plain" in (comp_alias.headers.get("content-type") or "")
    # Explicit Accept: text/markdown returns text/markdown
    comp_accept_md = client.get("/api/competitions/dacon:236771/llms.md", headers={"Accept": "text/markdown"})
    assert comp_accept_md.status_code == 200 and "text/markdown" in (comp_accept_md.headers.get("content-type") or "")

    # Root `/` content negotiation (?format=md, Accept: text/markdown, or browser-appended ?comp=<cid>/llms.md)
    root_fmt_md = client.get("/?format=md&comp=dacon:236771")
    assert root_fmt_md.status_code == 200 and "<verified_official_rules>" in root_fmt_md.text and "<!DOCTYPE html>" not in root_fmt_md.text
    root_sfx_md = client.get("/?mode=user&tab=announce&comp=dacon%3A236771/llms.md")
    assert root_sfx_md.status_code == 200 and "<verified_official_rules>" in root_sfx_md.text and "<!DOCTYPE html>" not in root_sfx_md.text
    root_sfx_txt = client.get("/?mode=user&tab=announce&comp=dacon%3A236771/llms.txt")
    assert root_sfx_txt.status_code == 200 and "<verified_official_rules>" in root_sfx_txt.text and "<!DOCTYPE html>" not in root_sfx_txt.text
    root_hdr_md = client.get("/", headers={"Accept": "text/markdown"})
    assert root_hdr_md.status_code == 200 and root_hdr_md.text.startswith("# DACON") and "<!DOCTYPE html>" not in root_hdr_md.text

    comp_md = client.get("/api/competitions/dacon:236771/llms.md?template=compliance")
    assert comp_md.status_code == 200
    assert "<verified_official_rules>" in comp_md.text
    assert "규정 위반 사전 점검" in comp_md.text
    assert "RuleGap" in comp_md.text, "Competition llms.md must expose RuleGap warnings to prevent external AI hallucination"

    comp_dl = client.get("/api/competitions/dacon:236771/llms.md?template=coding_md&download=1")
    assert comp_dl.status_code == 200 and "CONTEST_RULES_dacon_236771.md" in (comp_dl.headers.get("content-disposition") or "")
    assert "text/markdown" in (comp_dl.headers.get("content-type") or "")

    # Recreate one approved patch after the earlier reset so this llms.md regression is self-contained.
    llms_sub = client.post(
        "/api/competitions/dacon:236771/questions",
        json={
            "title": "llms.md 회귀 테스트용 공고 보충 기준이 있나요?",
            "body": "외부 API와 합성 데이터를 함께 사용하는 경우의 공고 기준을 확인하고 싶습니다.",
            "author": "llms 회귀 테스트",
            "auto_answer": True,
        },
    ).json()
    llms_qid = llms_sub["submitted"]["post_id"]
    llms_patch = llms_sub["submitted"]["analysis"]["patch_suggestion"]
    assert llms_patch and llms_patch["addition"]
    llms_approved = client.post(
        f"/api/competitions/dacon:236771/triage/{llms_qid}/approve",
        json={
            "reply_text": "공고 보충 기준은 운영진 공식 답변과 함께 Living 규칙 팩에 반영됩니다.",
            "sync_faq": True,
            "apply_patch": True,
            "patch_section": llms_patch["section_key"],
            "patch_addition": llms_patch["addition"],
        },
    ).json()
    assert any(u["source_post_id"] == llms_qid for u in llms_approved["rule_updates"])
    comp_alias = client.get("/competitions/dacon:236771/llms.md")
    assert comp_alias.status_code == 200 and "<verified_official_rules>" in comp_alias.text

    # Verify full section preservation (no silent 3200-char truncation) & post-approval rule_updates (text + updated_at) in llms.md
    comp_snap = client.get("/api/competitions/dacon:236771").json()
    full_rules_text = comp_snap["sections"].get("rules", "").strip()
    if full_rules_text:
        assert full_rules_text[-40:] in comp_alias.text, "llms.md must preserve full official rules without truncation"
    assert comp_snap.get("rule_updates"), "Expected approved rule_updates from earlier HITL approval step"
    # rule_updates are newest-first (insert(0, ...)); pick this test's own approval explicitly.
    latest_ru = next(u for u in comp_snap["rule_updates"] if u.get("source_post_id") == llms_qid)
    assert latest_ru.get("text") and latest_ru.get("updated_at")
    assert "## 3. 공고 사후 보충·수정 이력" in comp_alias.text
    assert latest_ru["text"].strip() in comp_alias.text, "llms.md must render rule_update text field"
    assert latest_ru["updated_at"] in comp_alias.text, "llms.md must render rule_update updated_at field"

    assert 'id="compLlmsLink"' in html_text and 'id="uaAiPackCard"' in html_text
    assert 'data-trust="official"' in html_text and 'data-agent-action="submit-question"' in html_text
    assert 'id="btnAgentFlatView"' in html_text

    # 21. Unified Tab 3 (Option A): Competition Override <-> Global Stage 1~4 Baseline Rules
    for dom_id in (
        "settingsScopeBar",
        "settingsScopeSwitch",
        "btnScopeComp",
        "btnScopeGlobal",
        "settingsCompPane",
        "settingsGlobalPane",
        "inheritedStageSummary",
        "stageCard1",
        "stageCard2",
        "stageCard3",
        "stageCard4",
        "globalRulesPanel",
        "globalRulesList",
        "btnAddGlobalRule",
    ):
        assert f'id="{dom_id}"' in html_text, f"Missing unified Tab 3 DOM element: {dom_id}"

    # Verify global custom rule creation via /api/agent/config reflects in /api/agent/status
    g_add = client.post(
        "/api/agent/config",
        json={
            "policy": {
                "global_custom_rules": [
                    {
                        "id": "gcr_test_stage2",
                        "kind": "gap_guard",
                        "keywords": ["해외 송금 테스트"],
                        "target_section": "rules",
                        "note": "Stage 2 공통 예외 규칙 테스트",
                        "scope": "global",
                    }
                ]
            }
        },
    )
    assert g_add.status_code == 200
    assert len(g_add.json()["policy"]["global_custom_rules"]) == 1

    # Restore default agent policy
    client.post(
        "/api/agent/config",
        json={
            "provider": "auto",
            "model": "",
            "policy": {
                "preset": "recommended",
                "auto_answer_enabled": True,
                "block_high_risk_auto": True,
                "escalate_contradiction_c": True,
                "require_d1_slots": True,
                "prioritize_live_faq": True,
                "blocked_keywords": [],
                "handoff_message": "해당 문의는 운영진 확인이 필요해 담당자에게 바로 전달했습니다. 확인 후 답변드리겠습니다.",
                "allowed_sources": {"announcement": True, "live_faq": True, "past_qa": True, "cross_comp": True},
                "custom_qa_pairs": [],
                "global_custom_rules": [],
                "global_custom_lint_checks": [],
                "bot_name": "DACON AI 봇",
            },
        },
    )
    client.post("/api/competitions/dacon:236771/reset")

    run_security_tests()

    print(f"ALL TESTS PASSED ({len(comps)} competitions loaded, Dacon.io HITL loop, linter, conflict resolution, async AI + host policy verified).")


def run_security_tests() -> None:
    """Deployment hardening (security.py + participant redaction in app.py)."""
    import os

    saved = {k: os.environ.get(k) for k in ("HOST_ACCESS_TOKEN", "RENDER", "RATE_LLM_PER_MIN", "PUBLIC_BASE_URL", "HOST_VIEW_PUBLIC")}
    try:
        os.environ["HOST_ACCESS_TOKEN"] = "test-host-token-123"
        os.environ.pop("RENDER", None)
        c = TestClient(app)
        cid = "dacon:236771"
        h = {"X-Host-Token": "test-host-token-123"}
        # Host API: 401 without / with a wrong token, OK with the right one
        assert c.get("/api/agent/traces").status_code == 401
        assert c.get("/api/agent/traces", headers={"X-Host-Token": "wrong"}).status_code == 401
        assert c.get("/api/agent/traces", headers=h).status_code == 200
        r = c.post(f"/api/competitions/{cid}/reset")
        assert r.status_code == 401 and r.json().get("auth") == "host_token_required", r.text
        assert c.post("/api/agent/config", json={"api_key": "x"}).status_code == 401
        # Public pages / participant APIs stay open, with security headers
        r = c.get("/")
        assert r.status_code == 200 and r.headers.get("x-frame-options") == "DENY"
        assert "frame-ancestors 'none'" in r.headers.get("content-security-policy", "")
        assert r.headers.get("x-content-type-options") == "nosniff"
        assert c.get("/llms.txt").status_code == 200
        # No-JS AI fetchers: the competition page itself points at that competition's llms.md
        page = c.get(f"/?mode=user&tab=announce&comp={cid}")
        md_path = f"/api/competitions/{cid}/llms.md"
        assert page.status_code == 200 and 'id="aiAgentHint"' in page.text and md_path in page.text, page.text[:400]
        assert f'id="compLlmsLink" href="{md_path}"' in page.text, "no trusted base → root-relative link"
        assert md_path in page.headers.get("link", ""), page.headers
        # Absolute links come only from the trusted PUBLIC_BASE_URL, never from the client Host header
        os.environ["PUBLIC_BASE_URL"] = "https://demo.example.com"
        spoofed = c.get(f"/?comp={cid}", headers={"Host": "evil.example.net"})
        assert f'href="https://demo.example.com{md_path}"' in spoofed.text
        assert "evil.example.net" not in spoofed.text and "evil.example.net" not in spoofed.headers.get("link", "")
        assert "evil.example.net" not in c.get("/llms.txt", headers={"Host": "evil.example.net"}).text
        os.environ["PUBLIC_BASE_URL"] = "https://x.example.com/>; rel=preload"  # malformed → ignored
        assert 'href="/api/' in c.get(f"/?comp={cid}").text
        os.environ.pop("PUBLIC_BASE_URL")
        assert c.get(md_path).status_code == 200
        # Common URL variants all return Markdown (typo /llm.md, suffix appended to the last query param)
        browser = {"Accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
        for url in ("/llm.md", "/llm.txt", f"/competitions/{cid}/llm.md", f"/api/competitions/{cid}/llm.md",
                    f"/?mode=user&comp={cid}/llm.md", f"/?mode=user&comp={cid}&tab=announce/llms.md"):
            rr = c.get(url, headers=browser)
            assert rr.status_code == 200 and rr.text.startswith("# "), (url, rr.status_code, rr.text[:80])
        assert "항만" in c.get(f"/?mode=user&comp={cid}&tab=announce/llms.md", headers=browser).text
        bad = c.get('/?comp=<script>alert(1)</script>').text
        assert "<script>alert(1)" not in bad and 'id="aiAgentHint"' in bad, "unknown comp ids must never be echoed"
        # Staff-only copilot drafts are stripped for participants, kept for 운영진
        sub = c.post(f"/api/competitions/{cid}/questions", json={
            "title": "제출 오류로 팀 병합 요청", "body": "제출 시 오류가 나고 팀 병합이 필요합니다",
            "bot_reply_text": "가짜 공식 답변 주입", "author": "x" * 200,
        })
        assert sub.status_code == 200, sub.text
        sj = sub.json()
        assert "가짜 공식 답변 주입" not in sub.text, "participant must not inject the bot reply text"
        assert "draft_reply" not in (sj["submitted"].get("analysis") or {}) or sj["submitted"].get("auto_answered")
        assert not any("copilot" in p for p in sj["competition"]["posts"])
        pub = c.get(f"/api/competitions/{cid}").json()
        assert not any("copilot" in p for p in pub["posts"])
        staff = c.get(f"/api/competitions/{cid}", headers=h).json()
        assert any("copilot" in p for p in staff["posts"]), "운영진 must still see copilot drafts"
        mine = next(p for p in staff["posts"] if p.get("title") == "제출 오류로 팀 병합 요청")
        assert len(mine.get("author") or "") <= 40
        # Redaction must not mutate shared hub state (drafts still there for 운영진 after a participant view)
        assert mine.get("copilot", {}).get("draft_reply"), "stored draft must survive participant redaction"
        # Early middleware responses keep security headers
        r401 = c.get("/api/agent/traces")
        assert "frame-ancestors 'none'" in r401.headers.get("content-security-policy", ""), r401.headers
        # ...and so do unhandled-error 500 pages (middleware wraps Starlette's ServerErrorMiddleware)
        r500 = TestClient(app, raise_server_exceptions=False).post(
            f"/api/competitions/{cid}/preflight", content=b"{not json", headers={"content-type": "application/json"})
        assert r500.status_code == 500 and r500.headers.get("x-content-type-options") == "nosniff", (r500.status_code, r500.headers)
        assert "frame-ancestors 'none'" in r500.headers.get("content-security-policy", "")
        # Public /architecture graph exposes trace stats + titles only (no bodies / staff replies / drafts)
        g = c.get("/api/ontology/graph").json()["traces_stats"]
        assert all(set(t) <= {"can_auto_answer", "decision_state", "blocking_gate", "comp_title", "latency_ms", "question_title"}
                   for t in g.get("traces") or []), g
        assert "traces" in c.get("/api/ontology/graph", headers=h).json()["traces_stats"]
        # Oversized bodies → 413, both declared and streamed (chunked, no Content-Length)
        big = b'{"title": "' + b"a" * 300_000 + b'"}'
        assert c.post(f"/api/competitions/{cid}/preflight", content=big,
                      headers={"content-type": "application/json"}).status_code == 413
        assert c.post(f"/api/competitions/{cid}/preflight", content=iter([big[:200_000], big[200_000:]]),
                      headers={"content-type": "application/json"}).status_code == 413
        # Rate limit on participant LLM/analysis endpoints
        os.environ["RATE_LLM_PER_MIN"] = "3"
        c2 = TestClient(app)
        codes = [c2.post(f"/api/competitions/{cid}/preflight", json={"title": f"제출 횟수 {i}"}).status_code for i in range(5)]
        assert 429 in codes, codes
        # Behind Render: a spoofed X-Forwarded-For prefix must not mint a fresh rate-limit identity
        os.environ["RENDER"] = "true"
        spoof = [c2.post(f"/api/competitions/{cid}/preflight", json={"title": "x"},
                         headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.7"}).status_code for i in range(5)]
        assert 429 in spoof, spoof
        os.environ.pop("RENDER")
        # HOST_VIEW_PUBLIC=1: anyone may browse the 운영진 page (drafts, traces) but actions still need the token
        os.environ["HOST_VIEW_PUBLIC"] = "1"
        os.environ["RATE_LLM_PER_MIN"] = "1000000"
        assert c.get("/api/agent/traces").status_code == 200
        assert c.get("/api/agent/question-pool?limit=3").status_code == 200
        assert any("copilot" in p for p in c.get(f"/api/competitions/{cid}").json()["posts"])
        for path in (f"/api/competitions/{cid}/reset", "/api/agent/config", "/api/agent/traces/clear",
                     f"/api/competitions/{cid}/triage/x/approve", f"/api/competitions/{cid}/agent/triage-batch",
                     f"/api/competitions/{cid}/bot-settings", "/api/ontology/context/promote-tacit",
                     f"/api/competitions/{cid}/agent/triage-assist/418545"):
            assert c.post(path, json={}).status_code == 401, path
        inj = c.post(f"/api/competitions/{cid}/questions", json={"title": "공개 보기 모드 주입 시험", "bot_reply_text": "주입2"})
        assert inj.status_code == 200 and "주입2" not in inj.text, "bot reply injection stays token-only even with public 운영진 view"
        os.environ.pop("HOST_VIEW_PUBLIC")
        # Fail-closed in production without a token
        os.environ.pop("HOST_ACCESS_TOKEN")
        os.environ["RENDER"] = "true"
        assert c.get("/api/agent/traces").status_code == 503
        assert "copilot" not in c.get(f"/api/competitions/{cid}").text
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    TestClient(app).post("/api/competitions/dacon:236771/reset")


if __name__ == "__main__":
    run_tests()
