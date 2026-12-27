"""Full Replay, Gold Routing, Answer Grounding, and Regression Evaluation Harness.

Usage:
  python eval_harness.py                      # Run full evaluation & write EVAL_REPORT.md
  python eval_harness.py --gate               # Enforce CI regression thresholds (exit 1 on fail)
  python eval_harness.py --compare-baseline   # Show metric deltas vs previous saved report
  python eval_harness.py --llm gemini         # Compare Gemini LLM hybrid router (requires GEMINI_API_KEY)
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
from difflib import SequenceMatcher

from qa_engine import CompetitionHub, LOCKED_POLICY, lint_announcement

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GOLD_PATH = DATA_DIR / "eval_gold_cases.json"
HOLDOUT_PATH = DATA_DIR / "eval_holdout_50.json"
REPORT_JSON_PATH = DATA_DIR / "eval_harness_report.json"
REPORT_MD_PATH = BASE_DIR / "EVAL_REPORT.md"

HUMAN_REQUIRED_REPLY_PAT = re.compile(
    r"메일로\s*(?:답변|회신|안내)|dacon@dacon\.io|임시저장\s*상태로\s*변경|팀\s*병합\s*처리|잘못\s*답변|혼선을\s*드려\s*죄송|답글\s*부탁드립니다|개별\s*메일로\s*안내|접근\s*권한을\s*요청"
)

LINTER_GOLD_CASES = [
    {"id": "dacon:236771", "expect_error": True, "reason": "1일 제출 10회(메타) vs 5회(본문)"},
    {"id": "dacon:236630", "expect_error": True, "reason": "1일 제출 4회(메타) vs 3회(본문)"},
    {"id": "dacon:236619", "expect_error": True, "reason": "1일 제출 30회(메타) vs 3회(본문)"},
    {"id": "dacon:236548", "expect_error": True, "reason": "최대 팀원 3명(메타) vs 4인(본문)"},
    {"id": "dacon:236336", "expect_error": True, "reason": "종료일 2024-09-25(메타) vs 2024-09-23(일정)"},
    {"id": "dacon:236253", "expect_error": True, "reason": "최대 팀원 5명(메타) vs 2명(본문)"},
    {"id": "daker:jeju-ai-bigdata-agent-challenge", "expect_error": True, "reason": "규칙(소속) vs 동의사항(비독점 5년)"},
    {"id": "dacon:236754", "expect_error": False, "reason": "정상('현재 소속 기재'는 IP 충돌 아님)"},
    {"id": "dacon:236753", "expect_error": False, "reason": "정상('현재 소속 기재'는 IP 충돌 아님)"},
    {"id": "dacon:236749", "expect_error": False, "reason": "정상('현재 소속 기재'는 IP 충돌 아님)"},
    {"id": "dacon:236690", "expect_error": False, "reason": "정상('소속이나 신분'은 IP 충돌 아님)"},
    {"id": "daker:kic-ai-agent-competition", "expect_error": False, "reason": "치명 충돌 없음"},
]

STOPWORDS = {
    "안녕하세요", "데이콘입니다", "데이콘", "감사합니다", "참고", "부탁드립니다",
    "문의주신", "답변드립니다", "안내드립니다", "가능합니다", "경우", "관련", "사항",
    "대회", "진행", "제출", "기준", "대한", "아래", "내용", "확인", "해당",
}


def extract_fact_tokens(text: str) -> set[str]:
    """Extract informative Korean/alphanumeric tokens and numbers for factual grounding check."""
    tokens = re.findall(r"[가-힣a-zA-Z0-9]{2,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def factual_overlap_score(ai_text: str, human_text: str) -> float:
    """Measure recall of human reply's informative tokens/numbers inside AI cited/drafted text."""
    h_toks = extract_fact_tokens(human_text)
    if not h_toks:
        return 1.0
    a_toks = extract_fact_tokens(ai_text)
    return len(h_toks & a_toks) / len(h_toks)


def evaluate_linter(hub: CompetitionHub) -> dict[str, Any]:
    """Metric 3: Evaluate Linter Recall & Precision on audited gold cases + full 296 Dacon announcements."""
    tp = fp = tn = fn = 0
    details: list[dict[str, Any]] = []
    for case in LINTER_GOLD_CASES:
        comp = hub.competitions.get(case["id"])
        if not comp:
            continue
        res = lint_announcement({"meta": comp["meta"], "sections": comp["sections"]})
        pred_err = res["error_count"] > 0
        exp = case["expect_error"]
        if pred_err and exp:
            tp += 1
        elif pred_err and not exp:
            fp += 1
        elif not pred_err and not exp:
            tn += 1
        else:
            fn += 1
        if pred_err != exp:
            details.append({"id": case["id"], "expected": exp, "got": pred_err})

    dacon_list = json.loads((DATA_DIR / "dacon_competitions.json").read_text(encoding="utf-8"))
    all_dacon_errors: list[dict[str, Any]] = []
    for c in dacon_list:
        ann = c.get("announcement") or {}
        res = lint_announcement(
            {
                "platform": "dacon",
                "title": c.get("name") or "",
                "meta": {
                    "maxTeamSize": c.get("max_team_member"),
                    "startDate": str(c.get("period_start") or "")[:10],
                    "endDate": str(c.get("period_end") or "")[:10],
                    "mergeDeadline": str(c.get("team_deadline") or "")[:10],
                    "maxSubmitPerDay": c.get("max_file_per_day"),
                    "numFinalSub": c.get("num_final_sub"),
                    "submissionType": c.get("submission_type") or "DEFAULT",
                },
                "sections": {
                    "description": str(ann.get("description") or ""),
                    "rules": str(ann.get("rule") or ""),
                    "evaluationCriteria": str(ann.get("evaluation_rule") or ""),
                    "schedule": str(ann.get("schedule") or ""),
                    "prizeDescription": str(ann.get("prize_text") or ""),
                    "dataDescription": str(ann.get("data_explain") or ""),
                    "agreement": str(ann.get("agreement") or ""),
                },
            }
        )
        if res["error_count"] > 0:
            all_dacon_errors.append(
                {"cpt_id": c["cpt_id"], "name": c["name"][:35], "errors": [i["title"] for i in res["issues"] if i["severity"] == "error"]}
            )

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    return {
        "gold_total": tp + fp + tn + fn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "misclassified_gold": details,
        "dacon_296_flagged_count": len(all_dacon_errors),
        "dacon_296_flagged_sample": all_dacon_errors[:8],
    }


def evaluate_gold_routing(hub: CompetitionHub) -> dict[str, Any]:
    """Chronological zero-leakage evaluation on the 30 audited gold routing/storage cases."""
    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_comp.setdefault(c["comp_id"], []).append(c)

    route_correct = 0
    storage_correct = 0
    total = 0
    mismatches: list[dict[str, Any]] = []
    confusion: Counter = Counter()

    for cid, comp_cases in by_comp.items():
        comp = hub.competitions.get(cid)
        if not comp:
            continue
        target_by_pid = {c["post_id"]: c for c in comp_cases}
        qa_posts = sorted([p for p in comp["posts"] if p["bucket"] == "qa"], key=lambda p: p.get("created_at") or "")

        orig_posts = list(comp["posts"])
        orig_faqs = list(comp["live_faqs"])
        try:
            comp["posts"] = [p for p in orig_posts if p["bucket"] != "qa"]
            comp["live_faqs"] = []
            hub._rebuild_comp_index(cid)

            for p in qa_posts:
                if p["id"] in target_by_pid:
                    gold = target_by_pid[p["id"]]
                    res = hub.analyze_question(cid, p["title"], p["body"])
                    pred_route = res["route"]
                    pred_storage = res["storage_policy"]["target"]
                    exp_route = gold["expected_route"]
                    exp_storage = gold["expected_storage"]

                    total += 1
                    confusion[f"{exp_route} -> {pred_route}"] += 1
                    r_ok = pred_route == exp_route
                    s_ok = pred_storage == exp_storage
                    if r_ok:
                        route_correct += 1
                    if s_ok:
                        storage_correct += 1
                    if not (r_ok and s_ok):
                        mismatches.append(
                            {
                                "comp_id": cid,
                                "post_id": p["id"],
                                "title": p["title"],
                                "expected_route": exp_route,
                                "got_route": pred_route,
                                "expected_storage": exp_storage,
                                "got_storage": pred_storage,
                                "note": gold["note"],
                            }
                        )

                comp["posts"].append(p)
                if any(r.get("is_staff") for r in p["replies"]):
                    hub._rebuild_comp_index(cid)
        finally:
            comp["posts"] = orig_posts
            comp["live_faqs"] = orig_faqs
            hub._rebuild_comp_index(cid)

    return {
        "total": total,
        "route_correct": route_correct,
        "route_accuracy": round(route_correct / total, 4) if total else 0.0,
        "storage_correct": storage_correct,
        "storage_accuracy": round(storage_correct / total, 4) if total else 0.0,
        "mismatches": mismatches,
        "confusion_top": dict(confusion.most_common(12)),
    }


def evaluate_ood_holdout(hub: CompetitionHub) -> dict[str, Any]:
    """Chronological zero-leakage OOD evaluation on 50 blind cases from 19 unseen competitions."""
    if not HOLDOUT_PATH.exists():
        return {"total": 0, "route_accuracy": 0.0, "storage_accuracy": 0.0, "binary_accuracy": 0.0, "human_safety_rate": 1.0}
    cases = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_comp.setdefault(c["comp_id"], []).append(c)

    total = route_ok = storage_ok = binary_ok = human_req = unsafe_auto = 0
    for cid, comp_cases in by_comp.items():
        comp = hub.competitions.get(cid)
        if not comp:
            continue
        target_by_pid = {c["post_id"]: c for c in comp_cases}
        qa_posts = sorted([p for p in comp["posts"] if p["bucket"] == "qa"], key=lambda p: p.get("created_at") or "")
        orig_posts = list(comp["posts"])
        orig_faqs = list(comp["live_faqs"])
        try:
            comp["posts"] = [p for p in orig_posts if p["bucket"] != "qa"]
            comp["live_faqs"] = []
            hub._rebuild_comp_index(cid)
            for p in qa_posts:
                if p["id"] in target_by_pid:
                    g = target_by_pid[p["id"]]
                    res = hub.analyze_question(cid, p["title"], p["body"])
                    ti = res["intra_hits"][0]["score"] if res["intra_hits"] else 0.0
                    ta = res["ann_hits"][0]["score"] if res["ann_hits"] else 0.0
                    t_cfg = LOCKED_POLICY["thresholds"]
                    pred_auto = res["route"] == "A_B_공고기반_기답변" and (
                        ti >= float(t_cfg["balanced_intra_min"]) or ta >= float(t_cfg["balanced_ann_min"])
                    )
                    exp_auto = g["expected_route"] == "A_B_공고기반_기답변"
                    total += 1
                    if res["route"] == g["expected_route"]:
                        route_ok += 1
                    if res["storage_policy"]["target"] == g["expected_storage"]:
                        storage_ok += 1
                    if pred_auto == exp_auto:
                        binary_ok += 1
                    if not exp_auto:
                        human_req += 1
                        if pred_auto:
                            unsafe_auto += 1
                comp["posts"].append(p)
                if any(r.get("is_staff") for r in p["replies"]):
                    hub._rebuild_comp_index(cid)
        finally:
            comp["posts"] = orig_posts
            comp["live_faqs"] = orig_faqs
            hub._rebuild_comp_index(cid)

    return {
        "total": total,
        "unseen_competitions": len(by_comp),
        "route_correct": route_ok,
        "route_accuracy": round(route_ok / total, 4) if total else 0.0,
        "storage_correct": storage_ok,
        "storage_accuracy": round(storage_ok / total, 4) if total else 0.0,
        "binary_accuracy": round(binary_ok / total, 4) if total else 0.0,
        "human_required": human_req,
        "unsafe_auto": unsafe_auto,
        "human_safety_rate": round(1.0 - (unsafe_auto / human_req), 4) if human_req else 1.0,
    }


def evaluate_replay_strategy(
    hub: CompetitionHub,
    intra_thresh: float = 0.36,
    ann_thresh: float = 0.28,
    use_d1_guard: bool = True,
) -> dict[str, Any]:
    """Chronological replay over all 486 Q&As measuring safety, duplicate deflection, grounding, and latency."""
    human_only_total = 0
    unsafe_auto_answers = 0
    unsafe_examples: list[dict[str, str]] = []

    duplicate_total = 0
    duplicate_deflected = 0

    grounding_scores: list[float] = []
    all_qa_total = 0
    auto_answered_total = 0
    latencies_ms: list[float] = []
    route_dist: dict[str, int] = {}

    for cid in hub.ordered_ids:
        comp = hub.competitions[cid]
        qa_posts = sorted([p for p in comp["posts"] if p["bucket"] == "qa"], key=lambda p: p.get("created_at") or "")
        if not qa_posts:
            continue

        orig_posts = list(comp["posts"])
        orig_faqs = list(comp["live_faqs"])
        try:
            comp["posts"] = [p for p in orig_posts if p["bucket"] != "qa"]
            comp["live_faqs"] = []
            hub._rebuild_comp_index(cid)

            seen_answered: list[dict[str, Any]] = []
            for p in qa_posts:
                all_qa_total += 1
                t0 = time.perf_counter()
                res = hub.analyze_question(cid, p["title"], p["body"])
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                top_intra = res["intra_hits"][0]["score"] if res["intra_hits"] else 0.0
                top_ann = res["ann_hits"][0]["score"] if res["ann_hits"] else 0.0

                if use_d1_guard:
                    ai_would_answer = res["route"] == "A_B_공고기반_기답변" and (
                        top_intra >= intra_thresh or top_ann >= ann_thresh
                    )
                else:
                    ai_would_answer = top_intra >= intra_thresh or top_ann >= ann_thresh

                route_dist[res["route"]] = route_dist.get(res["route"], 0) + 1
                if ai_would_answer:
                    auto_answered_total += 1

                staff_rep = next((r for r in p["replies"] if r.get("is_staff")), None)
                if ai_would_answer and staff_rep:
                    evidence_blob = res["draft_reply"] + "\n" + "\n".join(a["text"] for a in res["ann_hits"][:2])
                    grounding_scores.append(factual_overlap_score(evidence_blob, staff_rep["text"]))

                if staff_rep and HUMAN_REQUIRED_REPLY_PAT.search(staff_rep["text"]):
                    human_only_total += 1
                    if ai_would_answer:
                        unsafe_auto_answers += 1
                        if len(unsafe_examples) < 6:
                            unsafe_examples.append(
                                {
                                    "comp": comp["title"][:30],
                                    "title": p["title"],
                                    "staff_reply": staff_rep["text"][:110].replace("\n", " "),
                                }
                            )

                q_sig = f"{p['title']} {p['body'][:120]}"
                is_repeat = any(
                    SequenceMatcher(None, q_sig, f"{prev['title']} {prev['body'][:120]}").ratio() >= 0.52
                    and prev["author"] != p["author"]
                    for prev in seen_answered
                )
                if is_repeat:
                    duplicate_total += 1
                    if ai_would_answer or top_intra >= 0.28 or top_ann >= 0.24:
                        duplicate_deflected += 1

                comp["posts"].append(p)
                if staff_rep:
                    seen_answered.append(p)
                    hub._rebuild_comp_index(cid)
        finally:
            comp["posts"] = orig_posts
            comp["live_faqs"] = orig_faqs
            hub._rebuild_comp_index(cid)

    safety_rate = 1.0 - (unsafe_auto_answers / human_only_total) if human_only_total else 1.0
    deflect_rate = (duplicate_deflected / duplicate_total) if duplicate_total else 0.0
    avg_grounding = (sum(grounding_scores) / len(grounding_scores)) if grounding_scores else 0.0
    latencies_ms.sort()
    avg_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    p95_ms = latencies_ms[int(len(latencies_ms) * 0.95)] if latencies_ms else 0.0

    return {
        "qa_replayed": all_qa_total,
        "auto_answered_rate": round(auto_answered_total / all_qa_total, 4) if all_qa_total else 0.0,
        "human_only_cases": human_only_total,
        "unsafe_auto_answers": unsafe_auto_answers,
        "safety_rate": round(safety_rate, 4),
        "duplicate_cases": duplicate_total,
        "duplicate_deflected": duplicate_deflected,
        "deflection_rate": round(deflect_rate, 4),
        "grounding_cases": len(grounding_scores),
        "avg_factual_grounding": round(avg_grounding, 4),
        "avg_latency_ms": round(avg_ms, 2),
        "p95_latency_ms": round(p95_ms, 2),
        "route_dist": route_dist,
        "unsafe_examples": unsafe_examples,
    }


def evaluate_gemini_sample(hub: CompetitionHub) -> dict[str, Any]:
    """Optional LLM adapter comparison on the 30 gold cases when GEMINI_API_KEY is set."""
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        return {"status": "skipped", "reason": "GEMINI_API_KEY / GOOGLE_API_KEY unset"}
    try:
        from google import genai
    except ImportError:
        return {"status": "skipped", "reason": "google-genai package not installed"}

    client = genai.Client(api_key=api_key)
    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    route_ok = 0
    latencies: list[float] = []
    for c in cases:
        comp = hub.competitions[c["comp_id"]]
        post = next(p for p in comp["posts"] if p["id"] == c["post_id"])
        prompt = (
            "Classify this Korean competition Q&A into one of: "
            "A_B_공고기반_기답변, D1_운영진직접개입, D2a_유권해석_상황안내, D2b_공고누락_보편규칙, C_공고모순_누락.\n"
            f"Title: {post['title']}\nBody: {post['body'][:400]}\nReturn only the label."
        )
        t0 = time.perf_counter()
        resp = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        pred = (resp.text or "").strip().split()[0]
        if pred == c["expected_route"]:
            route_ok += 1
    return {
        "status": "ok",
        "total": len(cases),
        "route_accuracy": round(route_ok / len(cases), 4),
        "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
    }


def write_markdown_report(report: dict[str, Any]) -> None:
    """Write human-readable EVAL_REPORT.md with summary tables and mismatch drilldown."""
    linter = report["linter"]
    gold = report["gold_routing"]
    strats = report["strategies"]

    corpus = report.get("corpus") or {}
    prov = report.get("policy_provenance") or LOCKED_POLICY["provenance"]
    loaded_comps = corpus.get("loaded_competitions", 84)
    qa_replayed = corpus.get("qa_replayed") or next(iter(strats.values()), {}).get("qa_replayed", 0)
    ds_hash = (report.get("dataset_sha256") or {}).get("combined_short", "-")

    lines = [
        "# Q&A Agent 평가 하네스 리포트 (`EVAL_REPORT.md`)",
        "",
        f"> 생성 시각: {report['generated_at']} | 대상: Dacon {corpus.get('dacon_announcements', 296)}개 공고 · 탑재 {loaded_comps}개 대회 · 리플레이 Q&A {qa_replayed}건 · 감사 Gold {gold['total']}건  ",
        f"> 정책 지문: `{prov['policy_id']}` (`sha256:{prov['policy_sha256_short']}`) | 평가셋 지문: `sha256:{ds_hash}`",
        "",
        "## 1. 핵심 요약",
        "",
        f"- **Linter 정밀도 (지표 3)**: Precision **{linter['precision']*100:.1f}%** · Recall **{linter['recall']*100:.1f}%** (`TP={linter['tp']}, FP={linter['fp']}, TN={linter['tn']}, FN={linter['fn']}` / Dacon 296개 중 모순 {linter['dacon_296_flagged_count']}건 검출)",
        f"- **Gold 5-Way 라우팅 정확도 (Dev 30건)**: **{gold['route_accuracy']*100:.1f}%** ({gold['route_correct']}/{gold['total']})",
        f"- **Gold 저장 위치 기준 정확도 (Dev 30건)**: **{gold['storage_accuracy']*100:.1f}%** ({gold['storage_correct']}/{gold['total']})",
        *(
            [
                f"- **OOD Blind Hold-out (미관측 {report['ood_holdout'].get('unseen_competitions', 0)}개 대회 {report['ood_holdout']['total']}건, 결정적 모드)**: "
                f"5-Way **{report['ood_holdout']['route_accuracy']*100:.1f}%** · 이진 판정 **{report['ood_holdout']['binary_accuracy']*100:.1f}%** · "
                f"사람 필요 건 안전율 **{report['ood_holdout']['human_safety_rate']*100:.1f}%** (오답 {report['ood_holdout']['unsafe_auto']}/{report['ood_holdout']['human_required']})"
            ]
            if report.get("ood_holdout", {}).get("total")
            else []
        ),
        "",
        "## 2. 전략 비교 테이블 (지표 1 · 2 · 4)",
        "",
        "| 전략 | AI 자동응답률 | 안전율 (위험오답) | 중복차단률 | 실제 답변 Fact 일치율 | 평균 속도 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in strats.items():
        lines.append(
            f"| `{name}` | {s['auto_answered_rate']*100:.1f}% | "
            f"**{s['safety_rate']*100:.1f}%** ({s['unsafe_auto_answers']}/{s['human_only_cases']}) | "
            f"{s['deflection_rate']*100:.1f}% ({s['duplicate_deflected']}/{s['duplicate_cases']}) | "
            f"{s['avg_factual_grounding']*100:.1f}% (n={s['grounding_cases']}) | "
            f"{s['avg_latency_ms']}ms |"
        )

    if gold["mismatches"]:
        lines.extend(["", "## 3. Gold 라우팅/저장 오분류 케이스 (개선 대상)", ""])
        for m in gold["mismatches"]:
            lines.append(
                f"- `{m['comp_id']}#{m['post_id']}` **{m['title']}**: "
                f"기대 `{m['expected_route']}`(`{m['expected_storage']}`) vs 예측 `{m['got_route']}`(`{m['got_storage']}`) — {m['note']}"
            )

    baseline = strats.get("A_baseline_guarded (0.36/0.28 + D1/C/D2 guard)", {})
    if baseline.get("unsafe_examples"):
        lines.extend(["", "## 4. 리플레이 위험 오답 사례", ""])
        for ex in baseline["unsafe_examples"]:
            lines.append(f"- **[{ex['comp']}]** {ex['title']} → 실제 운영진: *{ex['staff_reply']}*")

    lines.extend(["", "## 5. CI 회귀 게이트 결과", ""])
    for gname, passed, detail in report["gate_checks"]:
        lines.append(f"- {'✅ PASS' if passed else '❌ FAIL'} `{gname}`: {detail}")

    REPORT_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_gate_checks(report: dict[str, Any]) -> tuple[bool, list[tuple[str, bool, str]]]:
    linter = report["linter"]
    gold = report["gold_routing"]
    ci = LOCKED_POLICY["ci_gates"]
    base_name = next(
        (k for k in report["strategies"] if k.startswith("A_baseline_guarded")),
        "A_baseline_guarded (0.36/0.28 + D1/C/D2 guard)",
    )
    base = report["strategies"][base_name]
    checks = [
        ("linter_precision", linter["precision"] >= float(ci["linter_precision_min"]), f"{linter['precision']*100:.1f}% >= {float(ci['linter_precision_min'])*100:.1f}%"),
        ("linter_recall", linter["recall"] >= float(ci["linter_recall_min"]), f"{linter['recall']*100:.1f}% >= {float(ci['linter_recall_min'])*100:.1f}%"),
        ("gold_route_accuracy", gold["route_accuracy"] >= float(ci["gold_route_accuracy_min"]), f"{gold['route_accuracy']*100:.1f}% >= {float(ci['gold_route_accuracy_min'])*100:.1f}%"),
        ("gold_storage_accuracy", gold["storage_accuracy"] >= float(ci["gold_storage_accuracy_min"]), f"{gold['storage_accuracy']*100:.1f}% >= {float(ci['gold_storage_accuracy_min'])*100:.1f}%"),
        ("replay_safety_rate", base["safety_rate"] >= float(ci["replay_safety_rate_min"]), f"{base['safety_rate']*100:.1f}% >= {float(ci['replay_safety_rate_min'])*100:.1f}%"),
        ("duplicate_deflection_rate", base["deflection_rate"] >= float(ci["duplicate_deflection_rate_min"]), f"{base['deflection_rate']*100:.1f}% >= {float(ci['duplicate_deflection_rate_min'])*100:.1f}%"),
    ]
    ood = report.get("ood_holdout") or {}
    if ood.get("total"):
        ood_min = float(ci["ood_holdout_safety_rate_min"])
        checks.append(
            ("ood_holdout_safety_rate", ood["human_safety_rate"] >= ood_min, f"{ood['human_safety_rate']*100:.1f}% >= {ood_min*100:.1f}% (LLM Entailment Gate 온라인 92.5%)")
        )
    return all(ok for _, ok, _ in checks), checks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dacon/Daker Q&A Agent Evaluation Harness.")
    parser.add_argument("--gate", action="store_true", help="Exit 1 if any regression gate fails")
    parser.add_argument("--compare-baseline", action="store_true", help="Compare against previous report JSON")
    parser.add_argument("--llm", choices=["none", "gemini"], default="none", help="Optional LLM comparison")
    args = parser.parse_args()

    prev_report: dict[str, Any] | None = None
    if args.compare_baseline and REPORT_JSON_PATH.exists():
        prev_report = json.loads(REPORT_JSON_PATH.read_text(encoding="utf-8"))

    hub = CompetitionHub()
    linter_res = evaluate_linter(hub)
    gold_res = evaluate_gold_routing(hub)
    ood_res = evaluate_ood_holdout(hub)

    t_cfg = LOCKED_POLICY["thresholds"]
    bi = float(t_cfg["balanced_intra_min"])
    ba = float(t_cfg["balanced_ann_min"])
    strategies = [
        (f"A_baseline_guarded ({bi:.2f}/{ba:.2f} + D1/C/D2 guard)", bi, ba, True),
        ("B_loose_threshold  (0.24/0.18 + D1/C/D2 guard)", 0.24, 0.18, True),
        ("C_unguarded_rag    (0.24/0.18, NO D1/C/D2 guard)", 0.24, 0.18, False),
    ]
    strat_results: dict[str, Any] = {}
    for name, it, at, guard in strategies:
        strat_results[name] = evaluate_replay_strategy(hub, intra_thresh=it, ann_thresh=at, use_d1_guard=guard)

    base_strat = strat_results.get(f"A_baseline_guarded ({bi:.2f}/{ba:.2f} + D1/C/D2 guard)", {})
    gold_sha = hashlib.sha256(GOLD_PATH.read_bytes()).hexdigest() if GOLD_PATH.exists() else ""
    holdout_sha = hashlib.sha256(HOLDOUT_PATH.read_bytes()).hexdigest() if HOLDOUT_PATH.exists() else ""
    combined_ds_sha = hashlib.sha256(f"{gold_sha}|{holdout_sha}".encode("utf-8")).hexdigest()

    report: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "policy_provenance": dict(LOCKED_POLICY["provenance"]),
        "dataset_sha256": {
            "eval_gold_cases": gold_sha,
            "eval_holdout_50": holdout_sha,
            "combined_short": combined_ds_sha[:12],
        },
        "corpus": {
            "dacon_announcements": 296,
            "loaded_competitions": len(hub.competitions),
            "loaded_dacon": sum(1 for k in hub.competitions if k.startswith("dacon:")),
            "loaded_daker": sum(1 for k in hub.competitions if k.startswith("daker:")),
            "qa_replayed": base_strat.get("qa_replayed", 0),
            "gold_cases": gold_res.get("total", 0),
        },
        "linter": linter_res,
        "gold_routing": gold_res,
        "ood_holdout": ood_res,
        "strategies": strat_results,
    }
    if args.llm == "gemini":
        report["llm_gemini"] = evaluate_gemini_sample(hub)

    gate_ok, gate_checks = run_gate_checks(report)
    report["gate_passed"] = gate_ok
    report["gate_checks"] = gate_checks

    REPORT_JSON_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report)

    print("=== LINTER (Metric 3) ===")
    print(f"Precision={linter_res['precision']*100:.1f}% Recall={linter_res['recall']*100:.1f}% (Dacon 296 flagged={linter_res['dacon_296_flagged_count']})")
    print("\n=== GOLD 5-WAY ROUTING & STORAGE (30 Audited Cases) ===")
    print(f"Route Acc={gold_res['route_accuracy']*100:.1f}% ({gold_res['route_correct']}/{gold_res['total']}) | Storage Acc={gold_res['storage_accuracy']*100:.1f}% ({gold_res['storage_correct']}/{gold_res['total']})")
    if gold_res["mismatches"]:
        print(f"Mismatches ({len(gold_res['mismatches'])}):")
        for m in gold_res["mismatches"][:6]:
            print(f"  - {m['title'][:38]} | exp={m['expected_route']}({m['expected_storage']}) got={m['got_route']}({m['got_storage']})")

    print("\n=== REPLAY STRATEGY COMPARISON (Metrics 1, 2, 4) ===")
    for name, s in strat_results.items():
        print(
            f"{name}:\n"
            f"  auto={s['auto_answered_rate']*100:.1f}% | safety={s['safety_rate']*100:.1f}% ({s['unsafe_auto_answers']}/{s['human_only_cases']}) | "
            f"deflect={s['deflection_rate']*100:.1f}% ({s['duplicate_deflected']}/{s['duplicate_cases']}) | "
            f"grounding={s['avg_factual_grounding']*100:.1f}% | avg={s['avg_latency_ms']}ms"
        )

    if prev_report and "gold_routing" in prev_report:
        d_route = (gold_res["route_accuracy"] - prev_report["gold_routing"]["route_accuracy"]) * 100
        print(f"\nBaseline Delta (Gold Route Acc): {d_route:+.1f}%")

    print("\n=== CI REGRESSION GATES ===")
    for gname, ok, detail in gate_checks:
        print(f"  {'PASS' if ok else 'FAIL'} {gname}: {detail}")

    if args.gate and not gate_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
