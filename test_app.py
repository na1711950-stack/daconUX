"""End-to-end tests for qa_engine and Starlette API endpoints prioritized on real Dacon.io competitions."""

from __future__ import annotations

from starlette.testclient import TestClient

from app import app


def run_tests() -> None:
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
                "bot_name": "DACON AI 봇",
            },
        },
    )
    client.post("/api/competitions/dacon:236771/reset")

    print(f"ALL TESTS PASSED ({len(comps)} competitions loaded, Dacon.io HITL loop, linter, conflict resolution, async AI + host policy verified).")


if __name__ == "__main__":
    run_tests()
