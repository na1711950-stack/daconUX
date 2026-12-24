"""Frozen Out-of-Distribution (OOD) Hold-out Evaluation (50 Blind Cases across 19 Unseen Competitions).

Evaluates FROZEN Baseline (Flat TF-IDF + Regex) vs FROZEN Ontology+RAG (Context DB)
under strict chronological zero-leakage replay, with exact two-sided McNemar's test
and binary Auto-Answer Safety analysis.

Usage:
  python ontology/eval_holdout_50.py
"""

from __future__ import annotations

from collections import Counter
import json
from math import comb
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ontology.build_domain_ontology import build_domain_ontology, extract_concepts_from_text
from ontology.eval_domain_agent import DomainOntologyIndex, ontology_augmented_analyze
from qa_engine import CompetitionHub

HOLDOUT_PATH = ROOT_DIR / "data" / "eval_holdout_50.json"
DEV_GOLD_PATH = ROOT_DIR / "data" / "eval_gold_cases.json"
ONTOLOGY_JSON = Path(__file__).resolve().parent / "domain_context_ontology.json"
OUT_JSON = Path(__file__).resolve().parent / "holdout_50_report.json"


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial test p-value for discordant pairs (b=base_ok_ont_fail, c=base_fail_ont_ok)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, 2.0 * tail), 4)


def run_frozen_holdout() -> dict[str, Any]:
    dev_gold = json.loads(DEV_GOLD_PATH.read_text(encoding="utf-8"))
    holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))

    # Strict disjointness check: 0 overlap in competitions between Dev-8 and Hold-out
    dev_cids = {g["comp_id"] for g in dev_gold}
    ho_cids = {g["comp_id"] for g in holdout}
    overlap = dev_cids & ho_cids
    assert not overlap, f"LEAKAGE ERROR: Hold-out overlaps Dev competitions: {overlap}"

    hub = CompetitionHub()
    ont = json.loads(ONTOLOGY_JSON.read_text(encoding="utf-8")) if ONTOLOGY_JSON.exists() else build_domain_ontology(hub)
    ont_idx = DomainOntologyIndex(ont)

    by_comp: dict[str, list[dict[str, Any]]] = {}
    for g in holdout:
        by_comp.setdefault(g["comp_id"], []).append(g)

    rows: list[dict[str, Any]] = []

    for cid, comp_cases in by_comp.items():
        comp = hub.competitions[cid]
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
                    g = target_by_pid[p["id"]]
                    base_res = hub.analyze_question(cid, p["title"], p["body"])
                    ont_res = ontology_augmented_analyze(
                        hub, ont_idx, resolved_concepts, cid, p["title"], p["body"]
                    )

                    exp_r = g["expected_route"]
                    exp_s = g["expected_storage"]
                    exp_auto = exp_r == "A_B_공고기반_기답변"

                    base_top_i = base_res["intra_hits"][0]["score"] if base_res["intra_hits"] else 0.0
                    base_top_a = base_res["ann_hits"][0]["score"] if base_res["ann_hits"] else 0.0
                    base_auto = base_res["route"] == "A_B_공고기반_기답변" and (base_top_i >= 0.36 or base_top_a >= 0.28)

                    ont_top_i = ont_res["intra_hits"][0]["score"] if ont_res["intra_hits"] else 0.0
                    ont_top_a = ont_res["ann_hits"][0]["score"] if ont_res["ann_hits"] else 0.0
                    ont_grounded = any(
                        t.startswith(("RESOLVED_CONCEPT:", "EXPLICIT_RULE:"))
                        for t in ont_res["ontology_trace"]
                    )
                    ont_auto = ont_res["route"] == "A_B_공고기반_기답변" and (
                        ont_grounded or ont_top_i >= 0.36 or ont_top_a >= 0.28
                    )

                    rows.append(
                        {
                            "comp_id": cid,
                            "post_id": p["id"],
                            "title": p["title"][:60],
                            "note": g["note"],
                            "exp_route": exp_r,
                            "exp_storage": exp_s,
                            "exp_auto": exp_auto,
                            "base_route": base_res["route"],
                            "base_storage": base_res["storage_policy"]["target"],
                            "base_auto": base_auto,
                            "base_route_ok": base_res["route"] == exp_r,
                            "base_storage_ok": base_res["storage_policy"]["target"] == exp_s,
                            "base_binary_ok": base_auto == exp_auto,
                            "base_unsafe_auto": (not exp_auto) and base_auto,
                            "ont_route": ont_res["route"],
                            "ont_storage": ont_res["storage_policy"]["target"],
                            "ont_auto": ont_auto,
                            "ont_route_ok": ont_res["route"] == exp_r,
                            "ont_storage_ok": ont_res["storage_policy"]["target"] == exp_s,
                            "ont_binary_ok": ont_auto == exp_auto,
                            "ont_unsafe_auto": (not exp_auto) and ont_auto,
                            "ont_trace": ont_res["ontology_trace"],
                        }
                    )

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

    n = len(rows)

    def summarize(prefix: str) -> dict[str, Any]:
        r_ok = sum(1 for r in rows if r[f"{prefix}_route_ok"])
        s_ok = sum(1 for r in rows if r[f"{prefix}_storage_ok"])
        b_ok = sum(1 for r in rows if r[f"{prefix}_binary_ok"])
        non_auto = sum(1 for r in rows if not r["exp_auto"])
        unsafe = sum(1 for r in rows if r[f"{prefix}_unsafe_auto"])
        auto_pred = sum(1 for r in rows if r[f"{prefix}_auto"])
        auto_tp = sum(1 for r in rows if r["exp_auto"] and r[f"{prefix}_auto"])
        auto_gold = sum(1 for r in rows if r["exp_auto"])
        return {
            "n": n,
            "route_correct": r_ok,
            "route_accuracy_pct": round(100.0 * r_ok / n, 1),
            "storage_correct": s_ok,
            "storage_accuracy_pct": round(100.0 * s_ok / n, 1),
            "binary_decision_accuracy_pct": round(100.0 * b_ok / n, 1),
            "human_required_cases": non_auto,
            "unsafe_auto_answers": unsafe,
            "human_safety_rate_pct": round(100.0 * (1.0 - unsafe / max(1, non_auto)), 1),
            "auto_answer_precision_pct": round(100.0 * auto_tp / max(1, auto_pred), 1),
            "auto_answer_recall_pct": round(100.0 * auto_tp / max(1, auto_gold), 1),
            "auto_predicted": auto_pred,
            "auto_gold": auto_gold,
        }

    def mcnemar_pair(field: str) -> dict[str, Any]:
        b = sum(1 for r in rows if r[f"base_{field}"] and not r[f"ont_{field}"])
        c = sum(1 for r in rows if (not r[f"base_{field}"]) and r[f"ont_{field}"])
        return {"base_only_ok": b, "ont_only_ok": c, "p_value": exact_mcnemar_pvalue(b, c)}

    base_sum = summarize("base")
    ont_sum = summarize("ont")
    changed_cases = [r for r in rows if r["ont_trace"]]
    ont_errors = [r for r in rows if not r["ont_route_ok"]]
    class_dist = dict(Counter(r["exp_route"] for r in rows))

    report = {
        "holdout_cases": n,
        "unseen_competitions": len(ho_cids),
        "dev_overlap_competitions": 0,
        "ground_truth_distribution": class_dist,
        "baseline": base_sum,
        "ontology_augmented": ont_sum,
        "mcnemar": {
            "route_5way": mcnemar_pair("route_ok"),
            "storage_policy": mcnemar_pair("storage_ok"),
            "binary_auto_vs_human": mcnemar_pair("binary_ok"),
        },
        "ontology_interventions": changed_cases,
        "ontology_route_errors_sample": ont_errors,
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== FROZEN OOD HOLD-OUT EVALUATION ({n} Blind Cases, {len(ho_cids)} Unseen Comps, 0 Overlap) ===")
    print("Ground Truth Distribution:", class_dist)
    print(f"\n{'Metric':32s} | {'Baseline':>10s} | {'Ontology+RAG':>12s} | {'Delta':>8s}")
    print("-" * 72)
    for lbl, key in [
        ("5-Way Route Accuracy", "route_accuracy_pct"),
        ("Storage Policy Accuracy", "storage_accuracy_pct"),
        ("Binary Auto vs Human Acc", "binary_decision_accuracy_pct"),
        ("Human-Required Safety Rate", "human_safety_rate_pct"),
        ("Auto-Answer Precision", "auto_answer_precision_pct"),
        ("Auto-Answer Recall", "auto_answer_recall_pct"),
    ]:
        b_v = base_sum[key]
        o_v = ont_sum[key]
        print(f"{lbl:32s} | {b_v:9.1f}% | {o_v:11.1f}% | {o_v - b_v:+7.1f}p")

    print("\n[Exact Two-Sided McNemar's Test]")
    for k, m in report["mcnemar"].items():
        print(f"  {k:22s}: base_only_ok={m['base_only_ok']}, ont_only_ok={m['ont_only_ok']}, p={m['p_value']}")

    print(f"\n[Ontology Interventions on Hold-out ({len(changed_cases)}/50 cases)]")
    for r in changed_cases:
        verdict = "IMPROVED" if (r["ont_route_ok"] and not r["base_route_ok"]) else (
            "REGRESSED" if (r["base_route_ok"] and not r["ont_route_ok"]) else (
                "BOTH_OK" if r["ont_route_ok"] else "BOTH_WRONG"
            )
        )
        print(f"  [{verdict:9s}] {r['comp_id']}#{r['post_id']} | trace={r['ont_trace']} | exp={r['exp_route']} | base={r['base_route']} -> ont={r['ont_route']} | {r['note']}")

    print(f"\n[Top Failure Patterns in Ontology+RAG ({len(ont_errors)}/50 errors)]")
    err_conf = Counter(f"{r['exp_route']} -> {r['ont_route']}" for r in ont_errors)
    for k, cnt in err_conf.most_common(8):
        print(f"  {cnt:2d}x  {k}")

    return report


if __name__ == "__main__":
    run_frozen_holdout()
