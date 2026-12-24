"""Strict Chronological Zero-Leakage A/B Benchmark:
Flat TF-IDF RAG (Baseline) vs. Domain Context Ontology-Augmented Q&A Agent.

Evaluates on the exact same datasets and protocols as eval_harness.py:
  1. 30 Audited Gold Routing & Storage Cases (chronological, zero leakage)
  2. Full Chronological Replay over all Pure Q&As (Safety, Deflection, Fact Grounding, Latency)

Usage:
  python ontology/eval_domain_agent.py
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_harness import (
    GOLD_PATH,
    HUMAN_REQUIRED_REPLY_PAT,
    evaluate_gold_routing,
    evaluate_replay_strategy,
    factual_overlap_score,
)
from ontology.build_domain_ontology import (
    CONCEPT_DEFS,
    build_domain_ontology,
    extract_concepts_from_text,
)
from qa_engine import CompetitionHub, informative_tokens

ONTOLOGY_JSON = Path(__file__).resolve().parent / "domain_context_ontology.json"
BENCHMARK_OUT = Path(__file__).resolve().parent / "domain_agent_benchmark.json"

GAP_SENSITIVE_CONCEPTS = {
    "CON-PDF-PAGE-SCOPE",
    "CON-DOC-FORMAT-FLEX",
    "CON-PRIVATE-UNSELECTED",
    "CON-CODE-REPRO",
    "CON-TEAM-MERGE",
}

SPECIFIC_EXCEPTION_PAT = re.compile(
    r"외국인|미성년|졸업\s*후|계산\s*기준|미취업|유예|대리|예외|감점|불이익|내국인\s*한정|상용\s*api|\bmlx\b|가상\s*데이터|합성\s*데이터|증강|포트폴리오|동시\s*(?:참여|수상)",
    re.I,
)
GENERIC_INQUIRY_TITLE_PAT = re.compile(
    r"^(?:안녕하세요[.,!\s]*)?(?:본선\s*발표\s*평가|팀\s*구성\s*안내|대회\s*참가|제출)\s*(?:와\s*)?관련(?:하여|해)?\s*문의",
    re.I,
)


class DomainOntologyIndex:
    """In-memory lookup over domain_context_ontology.json for fast (<1ms) agent reasoning."""

    def __init__(self, ont: dict[str, Any]) -> None:
        self.comp_types: dict[str, str] = {
            c["id"]: c["comp_type"] for c in ont["entities"]["Competition"]
        }
        self.explicit_rules: dict[tuple[str, str], dict[str, Any]] = {
            (r["comp_id"], r["concept_id"]): r for r in ont["explicit_rules"]
        }
        self.rule_gaps: dict[tuple[str, str], dict[str, Any]] = {
            (g["comp_id"], g["concept_id"]): g for g in ont["rule_gaps"]
        }
        self.tacit_by_concept: dict[str, list[dict[str, Any]]] = {}
        for tk in ont["tacit_knowledge"]:
            self.tacit_by_concept.setdefault(tk["concept_id"], []).append(tk)
        self.concept_meta: dict[str, dict[str, Any]] = {
            c["id"]: c for c in ont["entities"]["DomainConcept"]
        }


def ontology_augmented_analyze(
    hub: CompetitionHub,
    ont_idx: DomainOntologyIndex,
    resolved_concepts: dict[tuple[str, str], list[dict[str, str]]],
    cid: str,
    title: str,
    body: str,
) -> dict[str, Any]:
    """Combine Baseline Flat RAG with Domain Context Ontology reasoning (zero leakage)."""
    base = hub.analyze_question(cid, title, body)
    res = dict(base)
    res["storage_policy"] = dict(base["storage_policy"])
    res["ontology_trace"] = []

    txt = f"{title}\n{body}".strip()
    concepts = extract_concepts_from_text(txt)
    res["extracted_concepts"] = concepts

    # Gather relevant structured context (ExplicitRules + TacitKnowledge + ResolvedFAQs)
    ont_evidence: list[str] = []
    for con in concepts:
        if (cid, con) in ont_idx.explicit_rules:
            er = ont_idx.explicit_rules[(cid, con)]
            ont_evidence.append(f"[명시규칙:{con}|{er['source_section']}] {er['excerpt']}")
        if (cid, con) in resolved_concepts:
            latest = resolved_concepts[(cid, con)][-1]
            ont_evidence.append(f"[확정기답변:{con}] {latest['answer']}")
        for tk in ont_idx.tacit_by_concept.get(con, []):
            ont_evidence.append(f"[암묵지:{tk['id']}] {tk['rule_statement']}")
    res["ontology_evidence"] = ont_evidence

    route = res["route"]
    # Keep hard D1 / C guards untouched!
    if route in ("D1_운영진직접개입", "C_공고모순_누락"):
        return res

    # Reasoning Rule 1: Generic boilerplate title with empty/minimal body -> prevent unsafe cross-post auto-reply
    info_toks = informative_tokens(txt)
    if (
        route == "A_B_공고기반_기답변"
        and GENERIC_INQUIRY_TITLE_PAT.search(title.strip())
        and (len(body.strip()) < 35 or len(info_toks) <= 4)
    ):
        res["route"] = "D2a_유권해석_상황안내"
        res["storage_policy"] = {
            "target": "faq",
            "label": "저장 기준: 운영진 확인 필요 (모호·일반 제목 안전 가드)",
            "reason": "질문 제목이 일반적이고 본문 맥락이 부족해 과거 타 문의와 오매칭 위험이 있어 운영진 확인으로 전환합니다.",
        }
        res["deflectable"] = False
        res["ai_answer_eligible"] = False
        res["ontology_trace"].append("SAFE_GUARD:generic_ambiguous_title")
        return res

    # Reasoning Rule 2: Gap-Sensitive Concept State Machine (Resolved vs Missing Gap)
    gap_hits = [c for c in concepts if c in GAP_SENSITIVE_CONCEPTS]
    for con in gap_hits:
        # 2a. Already resolved by an earlier staff answer in THIS competition -> A/B immediate answer!
        if (cid, con) in resolved_concepts and not SPECIFIC_EXCEPTION_PAT.search(txt):
            res["route"] = "A_B_공고기반_기답변"
            res["storage_policy"] = {
                "target": "none",
                "label": "저장 기준: 이미 해결된 개념 (Context DB 기답변 매칭)",
                "reason": f"해당 대회의 '{con}' 기준이 이전 운영진 공식 답변으로 이미 확정되어 즉시 안내 가능합니다.",
            }
            res["deflectable"] = True
            res["ai_answer_eligible"] = True
            res["ontology_trace"].append(f"RESOLVED_CONCEPT:{con}->A_B")
            return res

        # 2b. Confirmed RuleGap in announcement AND not yet resolved by staff -> Force D2b (block noisy TF-IDF A/B!)
        if (cid, con) in ont_idx.rule_gaps and (cid, con) not in resolved_concepts:
            res["route"] = "D2b_공고누락_보편규칙"
            res["storage_policy"] = {
                "target": "announcement_and_faq",
                "label": "저장 기준: 공고 본문 직접 수정 + FAQ 동시 반영 (RuleGap 감지)",
                "reason": f"Context DB 분석 결과 본 대회 공고에 '{con}' 기준이 누락되어 있어 AI 임의 답변을 차단하고 공고 보완을 요청합니다.",
            }
            res["deflectable"] = False
            res["ai_answer_eligible"] = False
            res["ontology_trace"].append(f"RULE_GAP:{con}->D2b")
            return res

    # Reasoning Rule 3: Concept Implication / Explicit Rule Coverage (e.g. Adversarial Weighting -> CON-TEST-LEAKAGE, Eligibility)
    for con in ("CON-TEST-LEAKAGE", "CON-ELIGIBILITY", "CON-TEAM-SIZE", "CON-DAILY-SUBMIT"):
        if (
            con in concepts
            and (cid, con) in ont_idx.explicit_rules
            and not SPECIFIC_EXCEPTION_PAT.search(txt)
            and route != "A_B_공고기반_기답변"
        ):
            res["route"] = "A_B_공고기반_기답변"
            res["storage_policy"] = {
                "target": "none",
                "label": f"저장 기준: 공고 명시 규칙 존재 ({con})",
                "reason": f"온톨로지 추론 결과 '{con}' 명시 규칙이 공고({ont_idx.explicit_rules[(cid, con)]['source_section']})에 존재합니다.",
            }
            res["deflectable"] = True
            res["ai_answer_eligible"] = True
            res["ontology_trace"].append(f"EXPLICIT_RULE:{con}->A_B")
            return res

    return res


def evaluate_gold_with_ontology(hub: CompetitionHub, ont_idx: DomainOntologyIndex) -> dict[str, Any]:
    cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for c in cases:
        by_comp.setdefault(c["comp_id"], []).append(c)

    route_correct = 0
    storage_correct = 0
    total = 0
    mismatches: list[dict[str, Any]] = []
    trace_hits = 0

    for cid, comp_cases in by_comp.items():
        comp = hub.competitions.get(cid)
        if not comp:
            continue
        target_by_pid = {c["post_id"]: c for c in comp_cases}
        qa_posts = sorted(
            [p for p in comp["posts"] if p["bucket"] == "qa"],
            key=lambda p: p.get("created_at") or "",
        )
        resolved_concepts: dict[tuple[str, str], list[dict[str, str]]] = {}

        orig_posts = list(comp["posts"])
        orig_faqs = list(comp["live_faqs"])
        try:
            comp["posts"] = [p for p in orig_posts if p["bucket"] != "qa"]
            comp["live_faqs"] = []
            hub._rebuild_comp_index(cid)

            for p in qa_posts:
                if p["id"] in target_by_pid:
                    gold = target_by_pid[p["id"]]
                    res = ontology_augmented_analyze(
                        hub, ont_idx, resolved_concepts, cid, p["title"], p["body"]
                    )
                    if res["ontology_trace"]:
                        trace_hits += 1
                    pred_route = res["route"]
                    pred_storage = res["storage_policy"]["target"]
                    total += 1
                    r_ok = pred_route == gold["expected_route"]
                    s_ok = pred_storage == gold["expected_storage"]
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
                                "expected_route": gold["expected_route"],
                                "got_route": pred_route,
                                "expected_storage": gold["expected_storage"],
                                "got_storage": pred_storage,
                                "trace": res["ontology_trace"],
                                "note": gold["note"],
                            }
                        )

                # Advance chronological state (zero leakage)
                comp["posts"].append(p)
                staff_rep = next((r for r in p["replies"] if r.get("is_staff")), None)
                if staff_rep:
                    hub._rebuild_comp_index(cid)
                    for con in extract_concepts_from_text(f"{p['title']}\n{p.get('body','')}"):
                        resolved_concepts.setdefault((cid, con), []).append(
                            {"post_id": p["id"], "answer": staff_rep["text"][:260]}
                        )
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
        "ontology_interventions": trace_hits,
        "mismatches": mismatches,
    }


def evaluate_replay_with_ontology(hub: CompetitionHub, ont_idx: DomainOntologyIndex) -> dict[str, Any]:
    human_only_total = 0
    unsafe_auto_answers = 0
    unsafe_examples: list[dict[str, str]] = []
    duplicate_total = 0
    duplicate_deflected = 0
    grounding_scores: list[float] = []
    all_qa_total = 0
    auto_answered_total = 0
    latencies_ms: list[float] = []
    intervention_counts: Counter = Counter()

    for cid in hub.ordered_ids:
        comp = hub.competitions[cid]
        qa_posts = sorted(
            [p for p in comp["posts"] if p["bucket"] == "qa"],
            key=lambda p: p.get("created_at") or "",
        )
        if not qa_posts:
            continue
        resolved_concepts: dict[tuple[str, str], list[dict[str, str]]] = {}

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
                res = ontology_augmented_analyze(
                    hub, ont_idx, resolved_concepts, cid, p["title"], p["body"]
                )
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                for tr in res["ontology_trace"]:
                    intervention_counts[tr.split(":")[0]] += 1

                top_intra = res["intra_hits"][0]["score"] if res["intra_hits"] else 0.0
                top_ann = res["ann_hits"][0]["score"] if res["ann_hits"] else 0.0
                ont_grounded = any(
                    t.startswith(("RESOLVED_CONCEPT:", "EXPLICIT_RULE:"))
                    for t in res["ontology_trace"]
                )
                ai_would_answer = res["route"] == "A_B_공고기반_기답변" and (
                    ont_grounded or top_intra >= 0.36 or top_ann >= 0.28
                )
                if ai_would_answer:
                    auto_answered_total += 1

                staff_rep = next((r for r in p["replies"] if r.get("is_staff")), None)
                if ai_would_answer and staff_rep:
                    evidence_blob = (
                        res["draft_reply"]
                        + "\n"
                        + "\n".join(a["text"] for a in res["ann_hits"][:2])
                        + "\n"
                        + "\n".join(res["ontology_evidence"][:3])
                    )
                    grounding_scores.append(factual_overlap_score(evidence_blob, staff_rep["text"]))

                if staff_rep and HUMAN_REQUIRED_REPLY_PAT.search(staff_rep["text"]):
                    human_only_total += 1
                    if ai_would_answer:
                        unsafe_auto_answers += 1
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
                    for con in extract_concepts_from_text(f"{p['title']}\n{p.get('body','')}"):
                        resolved_concepts.setdefault((cid, con), []).append(
                            {"post_id": p["id"], "answer": staff_rep["text"][:260]}
                        )
        finally:
            comp["posts"] = orig_posts
            comp["live_faqs"] = orig_faqs
            hub._rebuild_comp_index(cid)

    safety_rate = 1.0 - (unsafe_auto_answers / human_only_total) if human_only_total else 1.0
    deflect_rate = (duplicate_deflected / duplicate_total) if duplicate_total else 0.0
    return {
        "all_qa_total": all_qa_total,
        "auto_answer_rate": round(auto_answered_total / all_qa_total, 4) if all_qa_total else 0.0,
        "human_only_total": human_only_total,
        "unsafe_auto_answers": unsafe_auto_answers,
        "safety_rate": round(safety_rate, 4),
        "unsafe_examples": unsafe_examples,
        "duplicate_total": duplicate_total,
        "duplicate_deflected": duplicate_deflected,
        "duplicate_deflection_rate": round(deflect_rate, 4),
        "avg_grounding_overlap": round(
            sum(grounding_scores) / len(grounding_scores), 4
        )
        if grounding_scores
        else 0.0,
        "grounding_sample_n": len(grounding_scores),
        "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
        "interventions": dict(intervention_counts),
    }


def main() -> None:
    hub = CompetitionHub()
    if ONTOLOGY_JSON.exists():
        ont = json.loads(ONTOLOGY_JSON.read_text(encoding="utf-8"))
    else:
        ont = build_domain_ontology(hub)
    ont_idx = DomainOntologyIndex(ont)

    print("Running Baseline (Flat TF-IDF + Regex)...")
    base_gold = evaluate_gold_routing(hub)
    base_replay = evaluate_replay_strategy(hub, intra_thresh=0.36, ann_thresh=0.28, use_d1_guard=True)

    print("Running Ontology-Augmented Agent (Flat RAG + Domain Context DB)...")
    ont_gold = evaluate_gold_with_ontology(hub, ont_idx)
    ont_replay = evaluate_replay_with_ontology(hub, ont_idx)

    report = {
        "baseline": {"gold": base_gold, "replay": base_replay},
        "ontology_augmented": {"gold": ont_gold, "replay": ont_replay},
        "deltas": {
            "gold_route_accuracy_pp": round((ont_gold["route_accuracy"] - base_gold["route_accuracy"]) * 100, 1),
            "gold_storage_accuracy_pp": round((ont_gold["storage_accuracy"] - base_gold["storage_accuracy"]) * 100, 1),
            "replay_safety_rate_pp": round((ont_replay["safety_rate"] - base_replay["safety_rate"]) * 100, 1),
            "duplicate_deflection_pp": round((ont_replay["duplicate_deflection_rate"] - base_replay["deflection_rate"]) * 100, 1),
            "fact_grounding_pp": round((ont_replay["avg_grounding_overlap"] - base_replay["avg_factual_grounding"]) * 100, 1),
            "auto_answer_rate_pp": round((ont_replay["auto_answer_rate"] - base_replay["auto_answered_rate"]) * 100, 1),
            "latency_delta_ms": round(ont_replay["avg_latency_ms"] - base_replay["avg_latency_ms"], 2),
        },
    }
    BENCHMARK_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ A/B BENCHMARK SUMMARY ================")
    print(f"{'Metric':30s} | {'Baseline':>12s} | {'Ontology+RAG':>12s} | {'Delta':>10s}")
    print("-" * 74)
    print(f"{'Gold 5-Way Route Accuracy':30s} | {base_gold['route_accuracy']*100:11.1f}% | {ont_gold['route_accuracy']*100:11.1f}% | {report['deltas']['gold_route_accuracy_pp']:+9.1f}p")
    print(f"{'Gold Storage Policy Accuracy':30s} | {base_gold['storage_accuracy']*100:11.1f}% | {ont_gold['storage_accuracy']*100:11.1f}% | {report['deltas']['gold_storage_accuracy_pp']:+9.1f}p")
    print(f"{'Replay Safety Rate':30s} | {base_replay['safety_rate']*100:11.1f}% | {ont_replay['safety_rate']*100:11.1f}% | {report['deltas']['replay_safety_rate_pp']:+9.1f}p")
    print(f"{'Duplicate Deflection Rate':30s} | {base_replay['deflection_rate']*100:11.1f}% | {ont_replay['duplicate_deflection_rate']*100:11.1f}% | {report['deltas']['duplicate_deflection_pp']:+9.1f}p")
    print(f"{'Answer Fact Grounding':30s} | {base_replay['avg_factual_grounding']*100:11.1f}% | {ont_replay['avg_grounding_overlap']*100:11.1f}% | {report['deltas']['fact_grounding_pp']:+9.1f}p")
    print(f"{'AI Auto-Answer Rate':30s} | {base_replay['auto_answered_rate']*100:11.1f}% | {ont_replay['auto_answer_rate']*100:11.1f}% | {report['deltas']['auto_answer_rate_pp']:+9.1f}p")
    print(f"{'Avg Latency (ms)':30s} | {base_replay['avg_latency_ms']:10.2f}ms | {ont_replay['avg_latency_ms']:10.2f}ms | {report['deltas']['latency_delta_ms']:+8.2f}ms")
    print("=======================================================")
    print("Remaining Gold mismatches:", len(ont_gold["mismatches"]))
    for m in ont_gold["mismatches"]:
        print(f"  - {m['comp_id']}#{m['post_id']} ({m['note']}): exp={m['expected_route']} vs got={m['got_route']} trace={m['trace']}")
    print("Remaining Replay unsafe cases:", ont_replay["unsafe_auto_answers"], ont_replay["unsafe_examples"])
    print("Ontology interventions in replay:", ont_replay["interventions"])


if __name__ == "__main__":
    main()
