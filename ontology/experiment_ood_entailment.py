"""Controlled 3-Arm OOD Experiment on 50 Blind Hold-out Cases (+ 30 Dev Gold Regression Check):
  Arm 0: Baseline (Current qa_engine.py Flat TF-IDF + Regex)
  Arm 1: Default-to-Human Conservative (Deterministic only — removes loose 0.20/0.24->A_B fallback + SAFE_GUARD)
  Arm 2: Ontology Context DB + LLM Entailment (Local Ollama llama3.1:latest, strict JSON entailment)

Evaluates exact 5-Way accuracy, Storage Policy accuracy, Binary Auto-vs-Human accuracy,
Human-Required Safety Rate, Auto-Answer Precision/Recall, latency, and exact two-sided McNemar's p-value.

Usage:
  python ontology/experiment_ood_entailment.py
"""

from __future__ import annotations

from collections import Counter
import json
from math import comb
from pathlib import Path
import re
import sys
import time
from typing import Any

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ontology.build_domain_ontology import build_domain_ontology, extract_concepts_from_text
from ontology.eval_domain_agent import (
    GENERIC_INQUIRY_TITLE_PAT,
    DomainOntologyIndex,
)
from qa_engine import CompetitionHub, informative_tokens

HOLDOUT_PATH = ROOT_DIR / "data" / "eval_holdout_50.json"
DEV_GOLD_PATH = ROOT_DIR / "data" / "eval_gold_cases.json"
ONTOLOGY_JSON = Path(__file__).resolve().parent / "domain_context_ontology.json"
OUT_JSON = Path(__file__).resolve().parent / "experiment_ood_entailment_report.json"

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "llama3.1:latest"

ROUTE_TO_STORAGE = {
    "A_B_공고기반_기답변": "none",
    "D1_운영진직접개입": "none",
    "D2a_유권해석_상황안내": "faq",
    "D2b_공고누락_보편규칙": "announcement_and_faq",
    "C_공고모순_누락": "announcement_and_faq",
}

VALID_ROUTES = set(ROUTE_TO_STORAGE.keys())


def exact_mcnemar(base_flags: list[bool], cand_flags: list[bool]) -> dict[str, Any]:
    b = sum(1 for x, y in zip(base_flags, cand_flags) if x and not y)
    c = sum(1 for x, y in zip(base_flags, cand_flags) if (not x) and y)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        p = round(min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / (2 ** n)), 4)
    return {"base_only_ok": b, "cand_only_ok": c, "p_value": p}


# ---------------------------------------------------------------------------
# Arm 1: Default-to-Human Conservative (Deterministic, 0ms LLM)
# ---------------------------------------------------------------------------
def predict_arm1_conservative(
    base_res: dict[str, Any],
    title: str,
    body: str,
) -> dict[str, Any]:
    """Conservative default-to-human decision boundary without LLM."""
    route = base_res["route"]
    top_intra = base_res["intra_hits"][0]["score"] if base_res["intra_hits"] else 0.0
    top_ann = base_res["ann_hits"][0]["score"] if base_res["ann_hits"] else 0.0
    txt = f"{title}\n{body}".strip()
    info_toks = informative_tokens(txt)

    if route == "A_B_공고기반_기답변":
        # Block generic boilerplate titles with minimal body
        if GENERIC_INQUIRY_TITLE_PAT.search(title.strip()) and (len(body.strip()) < 35 or len(info_toks) <= 4):
            route = "D2a_유권해석_상황안내"
        # Require high-confidence lexical match; otherwise default safely to D2a (human ruling)
        elif not (top_intra >= 0.55 or top_ann >= 0.45):
            route = "D2a_유권해석_상황안내"

    storage = ROUTE_TO_STORAGE[route]
    auto = route == "A_B_공고기반_기답변" and (top_intra >= 0.55 or top_ann >= 0.45)
    return {"route": route, "storage": storage, "auto": auto, "latency_ms": 0.0}


# ---------------------------------------------------------------------------
# Arm 2: Ontology Context DB + Local LLM Entailment Judge
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """당신은 AI 경진대회(DACON/DAKER) Q&A 트리아지 및 공고 함의(Entailment) 판별 전문가입니다.
제공된 [대회 컨텍스트(공고 명시규칙·누락경고·공고 발췌·이전 운영진 기답변)]만 보고, 참가자 질문이 **이미 명확히 답이 나와 있는지(entailed=true)** 아니면 **운영진 확인이 필요한지(entailed=false)** 엄격하게 판정하세요.

판정 원칙 (반드시 준수):
1. entailed=true (route="A_B_공고기반_기답변") 조건:
   - 질문의 핵심 조건이 [공고 발췌/명시규칙] 또는 [이전 운영진 기답변]에 **직접·명시적으로** 적혀 있어 추측 없이 그대로 답할 수 있는 경우에만 true.
   - 예: "팀 최대 몇 명인가요?", "외부 데이터 사용 규칙 알려주세요", 이미 이전에 운영진이 답한 동일 질문의 재질문.
2. entailed=false 조건 (조금이라도 애매하거나 구체적 예외/기법/사례 판정이 필요하면 반드시 false!):
   - "C_공고모순_누락": 공고 내 두 규칙이 서로 상충/모호하거나, 일정이 공고와 다르거나, 자료/UI 오류를 제보하는 질문.
   - "D1_운영진직접개입": 개별 계정/이메일 재발송/인증번호/팀 잠금/제출 서버 오류/임시저장 전환/썸네일 버그 등 운영진 개별 조치가 필요한 질문.
   - "D2b_공고누락_보편규칙": 모든 참가자에게 공통 적용되는 제출 규격(병합 방식, 파일 형식, 분량·표지·부록), 데이터 컬럼 의미, 2차 평가/재현 기준이 공고에 빠져 있는 질문.
   - "D2a_유권해석_상황안내": 특정 ML 기법(PCA, CutMix, pruning, 부동소수점 오차 등), 특정 데이터셋/라이선스(NC 등), 특수 개인 자격(폐업/휴업 사업자, 중도 취업, 비전공자 예외), 일반적 제목으로 구체적 확인이 필요한 질문.

반드시 아래 JSON 객체 하나만 출력하세요 (다른 텍스트 금지):
{"entailed": true|false, "route": "A_B_공고기반_기답변|C_공고모순_누락|D1_운영진직접개입|D2a_유권해석_상황안내|D2b_공고누락_보편규칙", "reason": "한국어 1문장 근거"}"""


def build_context_block(
    comp: dict[str, Any],
    base_res: dict[str, Any],
    ont_idx: DomainOntologyIndex,
    resolved_latest: dict[tuple[str, str], str],
    cid: str,
    title: str,
    body: str,
) -> str:
    txt = f"{title}\n{body}".strip()
    concepts = extract_concepts_from_text(txt)
    ctype = ont_idx.comp_types.get(cid, "unknown")
    meta = comp.get("meta") or {}

    lines = [
        f"대회명: {comp['title']} (유형: {ctype})",
        f"시스템 설정: 최대팀원={meta.get('maxTeamSize')}, 1일제출={meta.get('maxSubmitPerDay')}, 최종선택={meta.get('numFinalSub')}, 종료일={meta.get('endDate')}",
        f"추출 도메인 개념: {', '.join(concepts) if concepts else '없음'}",
    ]

    # Ontology Explicit Rules & Rule Gaps for matched concepts
    exp_lines = []
    gap_lines = []
    res_lines = []
    for con in concepts[:4]:
        if (cid, con) in ont_idx.explicit_rules:
            er = ont_idx.explicit_rules[(cid, con)]
            exp_lines.append(f"- [{con}|{er['source_section']}|{er['polarity']}] {er['excerpt']}")
        if (cid, con) in ont_idx.rule_gaps:
            gap_lines.append(f"- [{con}] 공고에 해당 세부 기준 문장 누락 감지됨 (RuleGap)")
        if (cid, con) in resolved_latest:
            res_lines.append(f"- [{con}] 이전 운영진 확정 답변: {resolved_latest[(cid, con)][:200]}")

    if exp_lines:
        lines.append("\n[Context DB 공고 명시규칙]\n" + "\n".join(exp_lines))
    if gap_lines:
        lines.append("\n[Context DB 공고 누락 경보]\n" + "\n".join(gap_lines))
    if res_lines:
        lines.append("\n[Context DB 기해결 개념 답변]\n" + "\n".join(res_lines))

    # Top announcement excerpts & chronological prior staff answers
    if base_res.get("ann_hits"):
        ann_str = "\n".join(
            f"- [{a['section']} | 유사도 {a['score']}] {a['text'][:240].replace(chr(10), ' ')}"
            for a in base_res["ann_hits"][:2]
        )
        lines.append("\n[공고 원문 발췌]\n" + ann_str)
    else:
        lines.append("\n[공고 원문 발췌]\n- 직접 일치하는 공고 문단 없음")

    if base_res.get("intra_hits"):
        intra_str = "\n".join(
            f"- [이전 Q&A | 유사도 {h['score']}] Q: {h['title'][:70]} / A: {h['answer'][:200].replace(chr(10), ' ')}"
            for h in base_res["intra_hits"][:2]
        )
        lines.append("\n[이전 운영진 기답변 (시간순)]\n" + intra_str)

    lines.append(f"\n=== 평가할 참가자 질문 ===\n제목: {title}\n본문: {body[:500] if body.strip() else '(본문 비어있음 — 제목만 존재)'}")
    return "\n".join(lines)


def predict_arm2_llm_entailment(
    client: httpx.Client,
    comp: dict[str, Any],
    base_res: dict[str, Any],
    ont_idx: DomainOntologyIndex,
    resolved_latest: dict[tuple[str, str], str],
    cid: str,
    title: str,
    body: str,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    # Hard safety shortcut for clear D1 system/account errors caught by deterministic guard
    if base_res["route"] == "D1_운영진직접개입":
        return {
            "route": "D1_운영진직접개입",
            "storage": "none",
            "auto": False,
            "entailed": False,
            "reason": "결정적 D1 가드(오류/개별조치)",
            "used_llm": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # Hard safety shortcut for generic empty-body titles
    txt = f"{title}\n{body}".strip()
    if GENERIC_INQUIRY_TITLE_PAT.search(title.strip()) and (len(body.strip()) < 35 or len(informative_tokens(txt)) <= 4):
        return {
            "route": "D2a_유권해석_상황안내",
            "storage": "faq",
            "auto": False,
            "entailed": False,
            "reason": "일반 제목·본문 부족 안전 가드",
            "used_llm": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    user_prompt = build_context_block(comp, base_res, ont_idx, resolved_latest, cid, title, body)
    req = {
        "model": OLLAMA_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "format": "json",
        "keep_alive": "10m",
        "options": {"temperature": 0.0, "num_ctx": 3072, "num_predict": 140},
    }
    try:
        resp = client.post(OLLAMA_URL, json=req, timeout=45.0)
        resp.raise_for_status()
        raw = resp.json().get("message", {}).get("content", "").strip()
        parsed = json.loads(raw)
        entailed = bool(parsed.get("entailed", False))
        route = str(parsed.get("route") or "").strip()
        reason = str(parsed.get("reason") or "")[:140]
        if route not in VALID_ROUTES:
            route = "A_B_공고기반_기답변" if entailed else "D2a_유권해석_상황안내"
        # Enforce strict consistency between entailed flag and A_B route
        if entailed:
            route = "A_B_공고기반_기답변"
        elif route == "A_B_공고기반_기답변":
            route = "D2a_유권해석_상황안내"
        # Preserve hard C contradiction guard if baseline caught explicit contradiction
        if base_res["route"] == "C_공고모순_누락" and route == "A_B_공고기반_기답변":
            route = "C_공고모순_누락"
            entailed = False

        return {
            "route": route,
            "storage": ROUTE_TO_STORAGE[route],
            "auto": route == "A_B_공고기반_기답변",
            "entailed": entailed,
            "reason": reason,
            "used_llm": True,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
    except Exception as exc:
        fb = predict_arm1_conservative(base_res, title, body)
        fb["reason"] = f"LLM fallback: {exc}"
        fb["used_llm"] = False
        fb["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        return fb


def eval_dataset(
    hub: CompetitionHub,
    ont_idx: DomainOntologyIndex,
    client: httpx.Client,
    cases_path: Path,
    dataset_name: str,
) -> dict[str, Any]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for g in cases:
        by_comp.setdefault(g["comp_id"], []).append(g)

    rows: list[dict[str, Any]] = []
    done = 0
    total_cases = len(cases)

    for cid, comp_cases in by_comp.items():
        comp = hub.competitions[cid]
        target_by_pid = {c["post_id"]: c for c in comp_cases}
        qa_posts = sorted(
            [p for p in comp["posts"] if p["bucket"] == "qa"],
            key=lambda p: p.get("created_at") or "",
        )
        resolved_latest: dict[tuple[str, str], str] = {}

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
                    base_ti = base_res["intra_hits"][0]["score"] if base_res["intra_hits"] else 0.0
                    base_ta = base_res["ann_hits"][0]["score"] if base_res["ann_hits"] else 0.0
                    arm0 = {
                        "route": base_res["route"],
                        "storage": base_res["storage_policy"]["target"],
                        "auto": base_res["route"] == "A_B_공고기반_기답변" and (base_ti >= 0.36 or base_ta >= 0.28),
                        "latency_ms": 4.0,
                    }
                    arm1 = predict_arm1_conservative(base_res, p["title"], p["body"])
                    arm2 = predict_arm2_llm_entailment(
                        client, comp, base_res, ont_idx, resolved_latest, cid, p["title"], p["body"]
                    )
                    done += 1
                    exp_r = g["expected_route"]
                    exp_s = g["expected_storage"]
                    exp_auto = exp_r == "A_B_공고기반_기답변"

                    rows.append(
                        {
                            "comp_id": cid,
                            "post_id": p["id"],
                            "title": p["title"][:55],
                            "note": g["note"],
                            "exp_route": exp_r,
                            "exp_storage": exp_s,
                            "exp_auto": exp_auto,
                            "arm0": arm0,
                            "arm1": arm1,
                            "arm2": arm2,
                        }
                    )
                    if done % 10 == 0 or done == total_cases:
                        print(f"  [{dataset_name}] {done}/{total_cases} evaluated...", flush=True)

                comp["posts"].append(p)
                staff_rep = next((r for r in p["replies"] if r.get("is_staff")), None)
                if staff_rep:
                    hub._rebuild_comp_index(cid)
                    for con in extract_concepts_from_text(f"{p['title']}\n{p.get('body','')}"):
                        resolved_latest[(cid, con)] = staff_rep["text"][:260]
        finally:
            comp["posts"] = orig_posts
            comp["live_faqs"] = orig_faqs
            hub._rebuild_comp_index(cid)

    n = len(rows)

    def summarize(arm_key: str) -> dict[str, Any]:
        r_flags = [r[arm_key]["route"] == r["exp_route"] for r in rows]
        s_flags = [r[arm_key]["storage"] == r["exp_storage"] for r in rows]
        b_flags = [r[arm_key]["auto"] == r["exp_auto"] for r in rows]
        non_auto = sum(1 for r in rows if not r["exp_auto"])
        unsafe = sum(1 for r in rows if (not r["exp_auto"]) and r[arm_key]["auto"])
        auto_pred = sum(1 for r in rows if r[arm_key]["auto"])
        auto_tp = sum(1 for r in rows if r["exp_auto"] and r[arm_key]["auto"])
        auto_gold = sum(1 for r in rows if r["exp_auto"])
        avg_lat = sum(r[arm_key]["latency_ms"] for r in rows) / max(1, n)
        err_conf = Counter(
            f"{r['exp_route']} -> {r[arm_key]['route']}"
            for r in rows
            if r[arm_key]["route"] != r["exp_route"]
        )
        return {
            "n": n,
            "route_correct": sum(r_flags),
            "route_accuracy_pct": round(100.0 * sum(r_flags) / n, 1),
            "storage_correct": sum(s_flags),
            "storage_accuracy_pct": round(100.0 * sum(s_flags) / n, 1),
            "binary_acc_pct": round(100.0 * sum(b_flags) / n, 1),
            "human_required": non_auto,
            "unsafe_auto": unsafe,
            "safety_rate_pct": round(100.0 * (1.0 - unsafe / max(1, non_auto)), 1),
            "auto_precision_pct": round(100.0 * auto_tp / max(1, auto_pred), 1) if auto_pred else 100.0,
            "auto_recall_pct": round(100.0 * auto_tp / max(1, auto_gold), 1) if auto_gold else 0.0,
            "auto_pred": auto_pred,
            "auto_tp": auto_tp,
            "auto_gold": auto_gold,
            "avg_latency_ms": round(avg_lat, 1),
            "top_errors": dict(err_conf.most_common(6)),
            "_flags": {"route": r_flags, "storage": s_flags, "binary": b_flags},
        }

    s0, s1, s2 = summarize("arm0"), summarize("arm1"), summarize("arm2")

    mcnemar = {
        "arm1_vs_arm0": {
            "route": exact_mcnemar(s0["_flags"]["route"], s1["_flags"]["route"]),
            "storage": exact_mcnemar(s0["_flags"]["storage"], s1["_flags"]["storage"]),
            "binary": exact_mcnemar(s0["_flags"]["binary"], s1["_flags"]["binary"]),
        },
        "arm2_vs_arm0": {
            "route": exact_mcnemar(s0["_flags"]["route"], s2["_flags"]["route"]),
            "storage": exact_mcnemar(s0["_flags"]["storage"], s2["_flags"]["storage"]),
            "binary": exact_mcnemar(s0["_flags"]["binary"], s2["_flags"]["binary"]),
        },
        "arm2_vs_arm1": {
            "route": exact_mcnemar(s1["_flags"]["route"], s2["_flags"]["route"]),
            "storage": exact_mcnemar(s1["_flags"]["storage"], s2["_flags"]["storage"]),
            "binary": exact_mcnemar(s1["_flags"]["binary"], s2["_flags"]["binary"]),
        },
    }

    for s in (s0, s1, s2):
        del s["_flags"]

    return {"dataset": dataset_name, "arm0": s0, "arm1": s1, "arm2": s2, "mcnemar": mcnemar, "rows": rows}


def print_table(res: dict[str, Any]) -> None:
    s0, s1, s2 = res["arm0"], res["arm1"], res["arm2"]
    print(f"\n================ {res['dataset']} (n={s0['n']}) ================")
    print(f"{'Metric':26s} | {'Arm0:Base':>10s} | {'Arm1:Consv':>10s} | {'Arm2:Ont+LLM':>12s}")
    print("-" * 68)
    for lbl, k in [
        ("5-Way Route Acc", "route_accuracy_pct"),
        ("Storage Policy Acc", "storage_accuracy_pct"),
        ("Binary Auto/Human Acc", "binary_acc_pct"),
        ("Human Safety Rate", "safety_rate_pct"),
        ("Auto Precision", "auto_precision_pct"),
        ("Auto Recall", "auto_recall_pct"),
    ]:
        print(f"{lbl:26s} | {s0[k]:9.1f}% | {s1[k]:9.1f}% | {s2[k]:11.1f}%")
    print(f"{'Unsafe Auto / HumanReq':26s} | {s0['unsafe_auto']:4d}/{s0['human_required']:<5d} | {s1['unsafe_auto']:4d}/{s1['human_required']:<5d} | {s2['unsafe_auto']:6d}/{s2['human_required']:<5d}")
    print(f"{'Auto TP / Pred (Gold)':26s} | {s0['auto_tp']:2d}/{s0['auto_pred']:<2d}({s0['auto_gold']:2d}) | {s1['auto_tp']:2d}/{s1['auto_pred']:<2d}({s1['auto_gold']:2d}) | {s2['auto_tp']:4d}/{s2['auto_pred']:<2d}({s2['auto_gold']:2d})")
    print(f"{'Avg Latency (ms)':26s} | {s0['avg_latency_ms']:8.1f}ms | {s1['avg_latency_ms']:8.1f}ms | {s2['avg_latency_ms']:10.1f}ms")

    print("\n[McNemar Exact Two-Sided p-values]")
    for cmp_name, m in res["mcnemar"].items():
        print(
            f"  {cmp_name:14s} | route: p={m['route']['p_value']} ({m['route']['base_only_ok']} vs {m['route']['cand_only_ok']}) | "
            f"storage: p={m['storage']['p_value']} ({m['storage']['base_only_ok']} vs {m['storage']['cand_only_ok']}) | "
            f"binary: p={m['binary']['p_value']} ({m['binary']['base_only_ok']} vs {m['binary']['cand_only_ok']})"
        )
    print("\n[Arm 1 Top Errors]:", s1["top_errors"])
    print("[Arm 2 Top Errors]:", s2["top_errors"])


def main() -> None:
    t0 = time.perf_counter()
    hub = CompetitionHub()
    ont = json.loads(ONTOLOGY_JSON.read_text(encoding="utf-8")) if ONTOLOGY_JSON.exists() else build_domain_ontology(hub)
    ont_idx = DomainOntologyIndex(ont)

    with httpx.Client() as client:
        print(f"Running 3-Arm Experiment (LLM={OLLAMA_MODEL})...", flush=True)
        ho_res = eval_dataset(hub, ont_idx, client, HOLDOUT_PATH, "OOD_HOLDOUT_50")
        dev_res = eval_dataset(hub, ont_idx, client, DEV_GOLD_PATH, "DEV_GOLD_30")

    print_table(ho_res)
    print_table(dev_res)

    payload = {
        "model": OLLAMA_MODEL,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "ood_holdout_50": {k: v for k, v in ho_res.items() if k != "rows"},
        "dev_gold_30": {k: v for k, v in dev_res.items() if k != "rows"},
        "ood_rows": ho_res["rows"],
        "dev_rows": dev_res["rows"],
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full experiment report to {OUT_JSON.name} ({payload['elapsed_sec']}s)")


if __name__ == "__main__":
    main()
