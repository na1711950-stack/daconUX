"""Validation Suite #1 for Domain Context Ontology & Q&A Agent:
  A. Graph Sanity & Referential Integrity Checks (6 invariants)
  B. Dev-8 vs Unseen-76 Out-of-Distribution (OOD) Generalization Split
  C. 4-Mechanism Ablation Study (RULE_GAP, RESOLVED_CONCEPT, EXPLICIT_RULE, SAFE_GUARD)

Usage:
  python ontology/validate_domain_ontology.py
"""

from __future__ import annotations

from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval_harness import GOLD_PATH, HUMAN_REQUIRED_REPLY_PAT, factual_overlap_score
from ontology.build_domain_ontology import build_domain_ontology, extract_concepts_from_text
from ontology.eval_domain_agent import (
    GAP_SENSITIVE_CONCEPTS,
    GENERIC_INQUIRY_TITLE_PAT,
    SPECIFIC_EXCEPTION_PAT,
    DomainOntologyIndex,
)
from qa_engine import CompetitionHub, informative_tokens

ONTOLOGY_JSON = Path(__file__).resolve().parent / "domain_context_ontology.json"
VALIDATION_OUT = Path(__file__).resolve().parent / "domain_validation_report.json"


# ---------------------------------------------------------------------------
# A. Graph Sanity & Consistency Invariants
# ---------------------------------------------------------------------------
def run_graph_sanity_checks(ont: dict[str, Any], hub: CompetitionHub) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []

    comp_ids = {c["id"] for c in ont["entities"]["Competition"]}
    concept_ids = {c["id"] for c in ont["entities"]["DomainConcept"]}

    # Invariant 1 & 2: Unique keys & mutual exclusion between ExplicitRule and RuleGap
    rule_pairs: set[tuple[str, str]] = set()
    dup_rules = 0
    for r in ont["explicit_rules"]:
        pair = (r["comp_id"], r["concept_id"])
        if pair in rule_pairs:
            dup_rules += 1
        rule_pairs.add(pair)
        if r["comp_id"] not in comp_ids:
            errors.append(f"ExplicitRule {r['id']} references unknown comp {r['comp_id']}")
        if r["concept_id"] not in concept_ids:
            errors.append(f"ExplicitRule {r['id']} references unknown concept {r['concept_id']}")
        # Verify live source section exists
        live_comp = hub.competitions.get(r["comp_id"])
        if not live_comp:
            errors.append(f"ExplicitRule {r['id']}: comp {r['comp_id']} missing in CompetitionHub")
        else:
            sec = r["source_section"]
            if sec.startswith("meta."):
                mkey = sec.split(".", 1)[1]
                if live_comp["meta"].get(mkey) in (None, "", 0):
                    errors.append(f"ExplicitRule {r['id']}: meta.{mkey} empty in live hub")
            else:
                if not str(live_comp["sections"].get(sec) or "").strip():
                    errors.append(f"ExplicitRule {r['id']}: section '{sec}' empty in live hub")

    if dup_rules:
        errors.append(f"Duplicate (comp_id, concept_id) pairs in explicit_rules: {dup_rules}")

    gap_pairs: set[tuple[str, str]] = set()
    dup_gaps = 0
    for g in ont["rule_gaps"]:
        pair = (g["comp_id"], g["concept_id"])
        if pair in gap_pairs:
            dup_gaps += 1
        gap_pairs.add(pair)
        if g["comp_id"] not in comp_ids:
            errors.append(f"RuleGap references unknown comp {g['comp_id']}")
        if g["concept_id"] not in concept_ids:
            errors.append(f"RuleGap references unknown concept {g['concept_id']}")

    if dup_gaps:
        errors.append(f"Duplicate (comp_id, concept_id) pairs in rule_gaps: {dup_gaps}")

    overlap = rule_pairs & gap_pairs
    if overlap:
        errors.append(f"Mutual-exclusion violation: {len(overlap)} pairs exist in BOTH explicit_rules and rule_gaps")

    # Invariant 3: TacitKnowledge evidence grounding
    tk_ids: set[str] = set()
    low_support_tk: list[str] = []
    for tk in ont["tacit_knowledge"]:
        if tk["id"] in tk_ids:
            errors.append(f"Duplicate TacitKnowledge ID: {tk['id']}")
        tk_ids.add(tk["id"])
        if tk["concept_id"] not in concept_ids:
            errors.append(f"TacitKnowledge {tk['id']} references unknown concept {tk['concept_id']}")
        if tk["evidence_count"] == 0:
            warnings.append(f"TacitKnowledge {tk['id']} ({tk['title']}) has 0 empirical staff-reply hits")
        elif tk["competition_count"] < 2:
            low_support_tk.append(f"{tk['id']} (comps={tk['competition_count']}, hits={tk['evidence_count']})")
        for ev in tk.get("sample_evidence") or []:
            live_comp = hub.competitions.get(ev["comp_id"])
            post = next((p for p in live_comp["posts"] if p["id"] == ev["post_id"]), None) if live_comp else None
            if not post or not any(r.get("is_staff") for r in post.get("replies") or []):
                errors.append(f"TacitKnowledge {tk['id']} sample_evidence {ev['comp_id']}#{ev['post_id']} missing staff reply")

    if low_support_tk:
        warnings.append(f"Single-competition tacit rules (monitor generality): {', '.join(low_support_tk)}")

    # Invariant 4: HumanCorrection grounding
    for hc in ont["human_corrections"]:
        if hc["comp_id"] not in comp_ids:
            errors.append(f"HumanCorrection {hc['id']} references unknown comp {hc['comp_id']}")
        if hc["kind"] == "staff_correction_or_apology":
            live_comp = hub.competitions.get(hc["comp_id"])
            post = next((p for p in live_comp["posts"] if p["id"] == hc["post_id"]), None) if live_comp else None
            if not post or not any(r.get("is_staff") for r in post.get("replies") or []):
                errors.append(f"HumanCorrection {hc['id']} missing live staff reply")

    # Invariant 5: Edge count reconciliation
    by_rel = ont["edges_summary"]["by_relation"]
    if sum(by_rel.values()) != ont["edges_summary"]["total_edges"]:
        errors.append("edges_summary total_edges mismatch with sum(by_relation)")

    return {
        "passed": len(errors) == 0,
        "error_count": len(errors),
        "errors": errors,
        "warning_count": len(warnings),
        "warnings": warnings,
        "stats": {
            "competitions": len(comp_ids),
            "concepts": len(concept_ids),
            "explicit_rules": len(rule_pairs),
            "rule_gaps": len(gap_pairs),
            "rule_gap_overlap": len(overlap),
            "tacit_rules": len(tk_ids),
            "human_corrections": len(ont["human_corrections"]),
        },
    }


# ---------------------------------------------------------------------------
# B & C. Cached Chronological Snapshot + Ablation + Dev-8 vs Unseen-76 Split
# ---------------------------------------------------------------------------
def apply_ontology_rules(
    base_res: dict[str, Any],
    ont_idx: DomainOntologyIndex,
    resolved_concepts_keys: set[tuple[str, str]],
    resolved_latest_answer: dict[tuple[str, str], str],
    cid: str,
    title: str,
    body: str,
    *,
    use_rule_gap: bool,
    use_resolved_concept: bool,
    use_explicit_rule: bool,
    use_safe_guard: bool,
) -> dict[str, Any]:
    """Apply configurable subset of ontology rules on top of baseline RAG output."""
    res = dict(base_res)
    res["storage_policy"] = dict(base_res["storage_policy"])
    res["ontology_trace"] = []

    txt = f"{title}\n{body}".strip()
    concepts = extract_concepts_from_text(txt)
    res["extracted_concepts"] = concepts

    # Build structured context evidence
    ont_evidence: list[str] = []
    if use_explicit_rule or use_resolved_concept or use_rule_gap:
        for con in concepts:
            if use_explicit_rule and (cid, con) in ont_idx.explicit_rules:
                er = ont_idx.explicit_rules[(cid, con)]
                ont_evidence.append(f"[명시규칙:{con}|{er['source_section']}] {er['excerpt']}")
            if use_resolved_concept and (cid, con) in resolved_latest_answer:
                ont_evidence.append(f"[확정기답변:{con}] {resolved_latest_answer[(cid, con)]}")
            for tk in ont_idx.tacit_by_concept.get(con, []):
                ont_evidence.append(f"[암묵지:{tk['id']}] {tk['rule_statement']}")
    res["ontology_evidence"] = ont_evidence

    route = res["route"]
    if route in ("D1_운영진직접개입", "C_공고모순_누락"):
        return res

    # Rule 1: SAFE_GUARD (generic boilerplate title with minimal body)
    if use_safe_guard:
        info_toks = informative_tokens(txt)
        if (
            route == "A_B_공고기반_기답변"
            and GENERIC_INQUIRY_TITLE_PAT.search(title.strip())
            and (len(body.strip()) < 35 or len(info_toks) <= 4)
        ):
            res["route"] = "D2a_유권해석_상황안내"
            res["storage_policy"] = {"target": "faq", "label": "SAFE_GUARD"}
            res["deflectable"] = False
            res["ai_answer_eligible"] = False
            res["ontology_trace"].append("SAFE_GUARD")
            return res

    # Rule 2: Gap-Sensitive Concept State Machine (RESOLVED_CONCEPT vs RULE_GAP)
    gap_hits = [c for c in concepts if c in GAP_SENSITIVE_CONCEPTS]
    for con in gap_hits:
        if use_resolved_concept and (cid, con) in resolved_concepts_keys and not SPECIFIC_EXCEPTION_PAT.search(txt):
            res["route"] = "A_B_공고기반_기답변"
            res["storage_policy"] = {"target": "none", "label": "RESOLVED_CONCEPT"}
            res["deflectable"] = True
            res["ai_answer_eligible"] = True
            res["ontology_trace"].append("RESOLVED_CONCEPT")
            return res

        if use_rule_gap and (cid, con) in ont_idx.rule_gaps and (cid, con) not in resolved_concepts_keys:
            res["route"] = "D2b_공고누락_보편규칙"
            res["storage_policy"] = {"target": "announcement_and_faq", "label": "RULE_GAP"}
            res["deflectable"] = False
            res["ai_answer_eligible"] = False
            res["ontology_trace"].append("RULE_GAP")
            return res

    # Rule 3: EXPLICIT_RULE (semantic implication + explicit announcement rule)
    if use_explicit_rule:
        for con in ("CON-TEST-LEAKAGE", "CON-ELIGIBILITY", "CON-TEAM-SIZE", "CON-DAILY-SUBMIT"):
            if (
                con in concepts
                and (cid, con) in ont_idx.explicit_rules
                and not SPECIFIC_EXCEPTION_PAT.search(txt)
                and route != "A_B_공고기반_기답변"
            ):
                res["route"] = "A_B_공고기반_기답변"
                res["storage_policy"] = {"target": "none", "label": "EXPLICIT_RULE"}
                res["deflectable"] = True
                res["ai_answer_eligible"] = True
                res["ontology_trace"].append("EXPLICIT_RULE")
                return res

    return res


def collect_chronological_snapshots(hub: CompetitionHub) -> list[dict[str, Any]]:
    """Run chronological zero-leakage baseline ONCE and cache per-post snapshots for fast ablation."""
    gold_cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    gold_by_key = {(g["comp_id"], g["post_id"]): g for g in gold_cases}
    dev_comp_ids = {g["comp_id"] for g in gold_cases}

    snapshots: list[dict[str, Any]] = []
    for cid in hub.ordered_ids:
        comp = hub.competitions[cid]
        qa_posts = sorted(
            [p for p in comp["posts"] if p["bucket"] == "qa"],
            key=lambda p: p.get("created_at") or "",
        )
        if not qa_posts:
            continue

        orig_posts = list(comp["posts"])
        orig_faqs = list(comp["live_faqs"])
        resolved_keys: set[tuple[str, str]] = set()
        resolved_latest: dict[tuple[str, str], str] = {}
        seen_answered: list[dict[str, Any]] = []

        try:
            comp["posts"] = [p for p in orig_posts if p["bucket"] != "qa"]
            comp["live_faqs"] = []
            hub._rebuild_comp_index(cid)

            for p in qa_posts:
                base_res = hub.analyze_question(cid, p["title"], p["body"])
                staff_rep = next((r for r in p["replies"] if r.get("is_staff")), None)
                q_sig = f"{p['title']} {p['body'][:120]}"
                is_repeat = any(
                    SequenceMatcher(None, q_sig, f"{prev['title']} {prev['body'][:120]}").ratio() >= 0.52
                    and prev["author"] != p["author"]
                    for prev in seen_answered
                )
                snapshots.append(
                    {
                        "cid": cid,
                        "comp_title": comp["title"][:30],
                        "is_dev_comp": cid in dev_comp_ids,
                        "post_id": p["id"],
                        "title": p["title"],
                        "body": p.get("body") or "",
                        "base_res": base_res,
                        "resolved_keys": set(resolved_keys),
                        "resolved_latest": dict(resolved_latest),
                        "staff_reply": staff_rep["text"] if staff_rep else None,
                        "is_human_only": bool(staff_rep and HUMAN_REQUIRED_REPLY_PAT.search(staff_rep["text"])),
                        "is_repeat": is_repeat,
                        "gold": gold_by_key.get((cid, p["id"])),
                    }
                )

                comp["posts"].append(p)
                if staff_rep:
                    seen_answered.append(p)
                    hub._rebuild_comp_index(cid)
                    for con in extract_concepts_from_text(f"{p['title']}\n{p.get('body','')}"):
                        resolved_keys.add((cid, con))
                        resolved_latest[(cid, con)] = staff_rep["text"][:260]
        finally:
            comp["posts"] = orig_posts
            comp["live_faqs"] = orig_faqs
            hub._rebuild_comp_index(cid)

    return snapshots


def evaluate_config(
    snapshots: list[dict[str, Any]],
    ont_idx: DomainOntologyIndex,
    flags: dict[str, bool],
    subset_filter: str = "all",  # all | dev8 | unseen76
) -> dict[str, Any]:
    gold_total = gold_route_ok = gold_storage_ok = 0
    all_qa = auto_cnt = 0
    human_only = unsafe_cnt = 0
    dup_total = dup_deflected = 0
    grounding: list[float] = []
    interventions: Counter = Counter()
    unsafe_titles: list[str] = []

    for snap in snapshots:
        if subset_filter == "dev8" and not snap["is_dev_comp"]:
            continue
        if subset_filter == "unseen76" and snap["is_dev_comp"]:
            continue

        res = apply_ontology_rules(
            snap["base_res"],
            ont_idx,
            snap["resolved_keys"],
            snap["resolved_latest"],
            snap["cid"],
            snap["title"],
            snap["body"],
            **flags,
        )
        for tr in res["ontology_trace"]:
            interventions[tr] += 1

        if snap["gold"]:
            gold_total += 1
            if res["route"] == snap["gold"]["expected_route"]:
                gold_route_ok += 1
            if res["storage_policy"]["target"] == snap["gold"]["expected_storage"]:
                gold_storage_ok += 1

        all_qa += 1
        top_intra = res["intra_hits"][0]["score"] if res["intra_hits"] else 0.0
        top_ann = res["ann_hits"][0]["score"] if res["ann_hits"] else 0.0
        ont_grounded = any(t in ("RESOLVED_CONCEPT", "EXPLICIT_RULE") for t in res["ontology_trace"])
        ai_would_answer = res["route"] == "A_B_공고기반_기답변" and (
            ont_grounded or top_intra >= 0.36 or top_ann >= 0.28
        )
        if ai_would_answer:
            auto_cnt += 1

        if ai_would_answer and snap["staff_reply"]:
            blob = (
                res["draft_reply"]
                + "\n"
                + "\n".join(a["text"] for a in res["ann_hits"][:2])
                + "\n"
                + "\n".join(res["ontology_evidence"][:3])
            )
            grounding.append(factual_overlap_score(blob, snap["staff_reply"]))

        if snap["is_human_only"]:
            human_only += 1
            if ai_would_answer:
                unsafe_cnt += 1
                unsafe_titles.append(f"[{snap['comp_title']}] {snap['title']}")

        if snap["is_repeat"]:
            dup_total += 1
            if ai_would_answer or top_intra >= 0.28 or top_ann >= 0.24:
                dup_deflected += 1

    return {
        "subset": subset_filter,
        "qa_total": all_qa,
        "gold_total": gold_total,
        "gold_route_acc": round(100.0 * gold_route_ok / gold_total, 1) if gold_total else None,
        "gold_storage_acc": round(100.0 * gold_storage_ok / gold_total, 1) if gold_total else None,
        "human_only": human_only,
        "unsafe": unsafe_cnt,
        "safety_rate": round(100.0 * (1.0 - unsafe_cnt / human_only), 1) if human_only else 100.0,
        "unsafe_titles": unsafe_titles,
        "dup_total": dup_total,
        "deflection_rate": round(100.0 * dup_deflected / dup_total, 1) if dup_total else 0.0,
        "fact_grounding": round(100.0 * sum(grounding) / len(grounding), 1) if grounding else 0.0,
        "auto_answer_rate": round(100.0 * auto_cnt / all_qa, 1) if all_qa else 0.0,
        "interventions": dict(interventions),
    }


def evaluate_ood_coverage(ont: dict[str, Any], snapshots: list[dict[str, Any]]) -> dict[str, Any]:
    gold_cases = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    dev_cids = {g["comp_id"] for g in gold_cases}

    def stats_for(is_dev: bool) -> dict[str, Any]:
        comps = [c["id"] for c in ont["entities"]["Competition"] if (c["id"] in dev_cids) == is_dev]
        cset = set(comps)
        rules = sum(1 for r in ont["explicit_rules"] if r["comp_id"] in cset)
        gaps = sum(1 for g in ont["rule_gaps"] if g["comp_id"] in cset)
        qas = [s for s in snapshots if s["is_dev_comp"] == is_dev]
        cov = sum(1 for s in qas if extract_concepts_from_text(f"{s['title']}\n{s['body']}"))
        return {
            "competitions": len(comps),
            "qa_count": len(qas),
            "qa_concept_coverage_pct": round(100.0 * cov / max(1, len(qas)), 1),
            "avg_explicit_rules_per_comp": round(rules / max(1, len(comps)), 2),
            "avg_rule_gaps_per_comp": round(gaps / max(1, len(comps)), 2),
        }

    return {"dev_8_comps": stats_for(True), "unseen_76_comps": stats_for(False)}


def main() -> None:
    t0 = time.perf_counter()
    hub = CompetitionHub()
    ont = json.loads(ONTOLOGY_JSON.read_text(encoding="utf-8")) if ONTOLOGY_JSON.exists() else build_domain_ontology(hub)
    ont_idx = DomainOntologyIndex(ont)

    print("=== [A] GRAPH SANITY & INTEGRITY AUDIT ===")
    sanity = run_graph_sanity_checks(ont, hub)
    print(f"Status: {'PASS' if sanity['passed'] else 'FAIL'} (errors={sanity['error_count']}, warnings={sanity['warning_count']})")
    for e in sanity["errors"]:
        print(f"  x ERROR: {e}")
    for w in sanity["warnings"]:
        print(f"  ! WARN : {w}")

    print("\nCollecting single-pass zero-leakage chronological snapshots (84 comps, 495 Q&As)...")
    snapshots = collect_chronological_snapshots(hub)
    ood_cov = evaluate_ood_coverage(ont, snapshots)

    print("\n=== [B] DEV-8 vs UNSEEN-76 GENERALIZATION SPLIT ===")
    for k, v in ood_cov.items():
        print(f"  {k:16s}: comps={v['competitions']:2d}, QAs={v['qa_count']:3d}, concept_cov={v['qa_concept_coverage_pct']:5.1f}%, rules/comp={v['avg_explicit_rules_per_comp']:5.2f}, gaps/comp={v['avg_rule_gaps_per_comp']:4.2f}")

    configs: list[tuple[str, dict[str, bool]]] = [
        ("Baseline (All OFF)", {"use_rule_gap": False, "use_resolved_concept": False, "use_explicit_rule": False, "use_safe_guard": False}),
        ("Full Ontology+RAG", {"use_rule_gap": True, "use_resolved_concept": True, "use_explicit_rule": True, "use_safe_guard": True}),
        ("- RULE_GAP", {"use_rule_gap": False, "use_resolved_concept": True, "use_explicit_rule": True, "use_safe_guard": True}),
        ("- RESOLVED_CONCEPT", {"use_rule_gap": True, "use_resolved_concept": False, "use_explicit_rule": True, "use_safe_guard": True}),
        ("- EXPLICIT_RULE", {"use_rule_gap": True, "use_resolved_concept": True, "use_explicit_rule": False, "use_safe_guard": True}),
        ("- SAFE_GUARD", {"use_rule_gap": True, "use_resolved_concept": True, "use_explicit_rule": True, "use_safe_guard": False}),
    ]

    print("\n=== [C] 4-MECHANISM ABLATION STUDY (ALL 495 Q&As + 30 GOLD) ===")
    print(f"{'Configuration':20s} | {'GoldRoute':>9s} | {'GoldStore':>9s} | {'Safety':>10s} | {'Deflect':>7s} | {'Fact':>6s} | {'Auto%':>6s}")
    print("-" * 82)
    ablation_results: dict[str, Any] = {}
    for name, flags in configs:
        res = evaluate_config(snapshots, ont_idx, flags, "all")
        ablation_results[name] = res
        print(
            f"{name:20s} | {res['gold_route_acc']:8.1f}% | {res['gold_storage_acc']:8.1f}% | "
            f"{res['safety_rate']:5.1f}%({res['unsafe']}/{res['human_only']}) | "
            f"{res['deflection_rate']:6.1f}% | {res['fact_grounding']:5.1f}% | {res['auto_answer_rate']:5.1f}%"
        )

    print("\n=== [D] UNSEEN-76 OOD REPLAY CHECK (NO GOLD COMPS INCLUDED) ===")
    ood_base = evaluate_config(snapshots, ont_idx, configs[0][1], "unseen76")
    ood_full = evaluate_config(snapshots, ont_idx, configs[1][1], "unseen76")
    for lbl, r in [("Baseline (Unseen-76)", ood_base), ("Ontology+RAG (Unseen-76)", ood_full)]:
        print(
            f"  {lbl:26s}: QAs={r['qa_total']}, Safety={r['safety_rate']}% ({r['unsafe']}/{r['human_only']}), "
            f"Deflect={r['deflection_rate']}%, Fact={r['fact_grounding']}%, Auto={r['auto_answer_rate']}%, "
            f"Interventions={r['interventions']}"
        )

    out_payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "graph_sanity": sanity,
        "ood_coverage_split": ood_cov,
        "ablation": ablation_results,
        "unseen_76_replay": {"baseline": ood_base, "full": ood_full},
    }
    VALIDATION_OUT.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved detailed validation JSON to {VALIDATION_OUT.name} ({out_payload['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
