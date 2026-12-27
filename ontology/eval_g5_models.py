"""G5 이진 LLM 함의 게이트 — 모델별 정확도 비교 (현행 운영 파이프라인 그대로 사용).

Dev Gold 30 + OOD Blind 50 (총 80건)을 대회별 시간순으로 재생(zero-leakage: 질문 시점 이전의
운영진 답변만 근거로 노출)하면서, 운영 코드의 `analyze_question`(G1~G4)과
`AgentRuntime.verify_entailment`(G5)를 그대로 호출해 모델별 최종 자동답변 판정을 비교한다.

Usage:
    python ontology/eval_g5_models.py --models llama3.1:latest gemma4:26b-a4b-it-q4_K_M
    python ontology/eval_g5_models.py --models llama3.1:latest --limit 20
Output: data/g5_model_comparison.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
from math import comb
from pathlib import Path
import sys
import time
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent_runtime import AgentRuntime, list_gemini_models, list_ollama_models  # noqa: E402
from qa_engine import CompetitionHub  # noqa: E402

DATASETS = {
    "dev_gold_30": ROOT_DIR / "data" / "eval_gold_cases.json",
    "ood_blind_50": ROOT_DIR / "data" / "eval_holdout_50.json",
}
OUT_PATH = ROOT_DIR / "data" / "g5_model_comparison.json"
AUTO_ROUTE = "A_B_공고기반_기답변"


def exact_mcnemar(base_flags: list[bool], cand_flags: list[bool]) -> dict[str, Any]:
    b = sum(1 for x, y in zip(base_flags, cand_flags) if x and not y)
    c = sum(1 for x, y in zip(base_flags, cand_flags) if (not x) and y)
    n = b + c
    p = 1.0 if n == 0 else round(min(1.0, 2.0 * sum(comb(n, i) for i in range(min(b, c) + 1)) / (2**n)), 4)
    return {"base_only_ok": b, "cand_only_ok": c, "p_value": p}


def collect_cases(hub: CompetitionHub) -> list[dict[str, Any]]:
    """Chronological replay → per-case G1~G4 analysis snapshot (same protocol as eval_harness)."""
    rows: list[dict[str, Any]] = []
    for ds_name, path in DATASETS.items():
        if not path.exists():
            continue
        cases = json.loads(path.read_text(encoding="utf-8"))
        by_comp: dict[str, list[dict[str, Any]]] = {}
        for c in cases:
            by_comp.setdefault(c["comp_id"], []).append(c)
        for cid, comp_cases in by_comp.items():
            comp = hub.competitions.get(cid)
            if not comp:
                continue
            target = {c["post_id"]: c for c in comp_cases}
            qa_posts = sorted([p for p in comp["posts"] if p["bucket"] == "qa"], key=lambda p: p.get("created_at") or "")
            orig_posts, orig_faqs = list(comp["posts"]), list(comp["live_faqs"])
            try:
                comp["posts"] = [p for p in orig_posts if p["bucket"] != "qa"]
                comp["live_faqs"] = []
                hub._rebuild_comp_index(cid)
                for p in qa_posts:
                    if p["id"] in target:
                        g = target[p["id"]]
                        an = hub.analyze_question(cid, p["title"], p["body"])
                        rows.append(
                            {
                                "dataset": ds_name,
                                "comp_id": cid,
                                "comp_title": comp.get("title", ""),
                                "post_id": p["id"],
                                "title": p["title"],
                                "body": p.get("body", ""),
                                "note": g.get("note", ""),
                                "expected_route": g["expected_route"],
                                "exp_auto": g["expected_route"] == AUTO_ROUTE,
                                "g14_pass": bool(an.get("ai_answer_eligible")),
                                "blocking_gate": an.get("blocking_gate"),
                                "_analysis": an,
                            }
                        )
                    comp["posts"].append(p)
                    if any(r.get("is_staff") for r in p["replies"]):
                        hub._rebuild_comp_index(cid)
            finally:
                comp["posts"], comp["live_faqs"] = orig_posts, orig_faqs
                hub._rebuild_comp_index(cid)
    return rows


def score(rows: list[dict[str, Any]], pred_key: str) -> dict[str, Any]:
    total = len(rows)
    exp_auto = [r for r in rows if r["exp_auto"]]
    human = [r for r in rows if not r["exp_auto"]]
    pred_auto = [r for r in rows if r[pred_key]]
    tp = sum(1 for r in exp_auto if r[pred_key])
    unsafe = sum(1 for r in human if r[pred_key])
    correct = sum(1 for r in rows if r[pred_key] == r["exp_auto"])
    return {
        "total": total,
        "binary_accuracy": round(correct / total, 4) if total else 0.0,
        "auto_precision": round(tp / len(pred_auto), 4) if pred_auto else None,
        "auto_recall": round(tp / len(exp_auto), 4) if exp_auto else None,
        "auto_answered": len(pred_auto),
        "expected_auto": len(exp_auto),
        "unsafe_auto": unsafe,
        "human_required": len(human),
        "human_safety_rate": round(1 - unsafe / len(human), 4) if human else 1.0,
    }


def parse_spec(spec: str) -> tuple[str, str]:
    """'llama3.1:latest' → ollama, 'gemini' / 'gemini:gemini-x-flash' → gemini."""
    if spec == "gemini":
        return "gemini", ""
    if spec.startswith("gemini:"):
        return "gemini", spec.split(":", 1)[1]
    return "ollama", spec


async def run_model(rt: AgentRuntime, hub: CompetitionHub, rows: list[dict[str, Any]], model: str) -> dict[str, Any]:
    rt.provider, rt.model = parse_spec(model)
    rt.allow_ollama_fallback = False  # 순수 모델 측정: 클라우드 실패를 Ollama로 덮지 않음
    pace_s = 4.5 if rt.provider == "gemini" else 0.0  # 무료 등급 분당 요청 한도 여유
    key = f"pred::{model}"
    lat: list[int] = []
    errors = 0
    for r in rows:
        if not r["g14_pass"]:
            r[key] = False
            continue
        if pace_s and lat:
            await asyncio.sleep(pace_s)
        ent = await rt.verify_entailment(hub.competitions[r["comp_id"]], r["_analysis"], r["title"], r["body"])
        lat.append(int(ent.get("latency_ms") or 0))
        if ent.get("error"):
            errors += 1
        # 운영 정책과 동일: 검증 성공 + entailed=true 일 때만 자동답변 (오류는 fail-closed)
        r[key] = bool(ent.get("checked") and ent.get("entailed"))
        r.setdefault("g5", {})[model] = {
            "checked": ent.get("checked"),
            "entailed": ent.get("entailed"),
            "error": bool(ent.get("error")),
            "reason": ent.get("reason"),
            "latency_ms": ent.get("latency_ms"),
        }
        mark = "ERR" if ent.get("error") else ("OK " if r[key] == r["exp_auto"] else "BAD")
        print(f"  [{mark}] {str(ent.get('model') or model):<28} exp_auto={r['exp_auto']!s:<5} entailed={ent.get('entailed')!s:<5} {ent.get('latency_ms')}ms | {r['title'][:40]}", flush=True)
        if ent.get("error"):
            print(f"        └ 오류: {ent.get('reason')}", flush=True)
    res = score(rows, key)
    res.update(
        {
            "model": model,
            "g5_calls": len(lat),
            "g5_errors": errors,
            "avg_g5_latency_ms": round(sum(lat) / len(lat), 1) if lat else 0.0,
            "mcnemar_vs_no_g5": exact_mcnemar(
                [r["g14_pass"] == r["exp_auto"] for r in rows], [r[key] == r["exp_auto"] for r in rows]
            ),
        }
    )
    return res


async def main_async(models: list[str], limit: int | None) -> dict[str, Any]:
    hub = CompetitionHub()
    rt = AgentRuntime()
    ollama_specs = [m for m in models if parse_spec(m)[0] == "ollama"]
    if ollama_specs:
        ok, available = await list_ollama_models()
        if not ok:
            raise SystemExit("Ollama가 실행 중이 아닙니다 (http://127.0.0.1:11434).")
        missing = [m for m in ollama_specs if m not in available]
        if missing:
            raise SystemExit(f"설치되지 않은 모델: {missing} / 설치됨: {available}")
    if any(parse_spec(m)[0] == "gemini" for m in models):
        key = rt._effective_key("gemini")
        if not key:
            raise SystemExit("GEMINI_API_KEY 환경변수가 없습니다.")
        print(f"Gemini 사용 가능 모델(텍스트용): {await list_gemini_models(key)}")
        rt.provider, rt.model = "gemini", ""
        print(f"Gemini 자동 선택 모델: {await rt._gemini_model()}  (고정하려면 --models gemini:<모델명>)")
    t0 = time.perf_counter()
    rows = collect_cases(hub)
    if limit:
        rows = rows[:limit]
    print(f"cases={len(rows)} · G1~G4 통과(G5 대상)={sum(r['g14_pass'] for r in rows)} · 기대 자동답변={sum(r['exp_auto'] for r in rows)}")
    for r in rows:
        r["pred::no_g5"] = r["g14_pass"]

    results = {"no_g5 (G1~G4만)": {**score(rows, "pred::no_g5"), "model": "none"}}
    for m in models:
        print(f"\n== {m}")
        results[m] = await run_model(rt, hub, rows, m)

    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol": "chronological zero-leakage replay · production analyze_question(G1~G4) + verify_entailment(G5, fail-closed)",
        "datasets": {k: str(v.relative_to(ROOT_DIR)) for k, v in DATASETS.items()},
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "results": results,
        "g5_candidates": [
            {k: v for k, v in r.items() if not k.startswith(("_", "pred::"))} for r in rows if r["g14_pass"]
        ],
    }
    OUT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--models", nargs="+", default=["llama3.1:latest"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    rep = asyncio.run(main_async(args.models, args.limit))
    print(f"\n{'arm':<30} {'acc':>6} {'safety':>7} {'prec':>6} {'recall':>7} {'auto':>5} {'unsafe':>6} {'err':>4} {'avg_ms':>7} {'p(vs G1~4)':>10}")
    for name, s in rep["results"].items():
        pct = lambda v: "-" if v is None else f"{v*100:.1f}%"  # noqa: E731
        print(
            f"{name:<30} {pct(s['binary_accuracy']):>6} {pct(s['human_safety_rate']):>7} {pct(s['auto_precision']):>6} "
            f"{pct(s['auto_recall']):>7} {s['auto_answered']:>5} {s['unsafe_auto']:>6} {s.get('g5_errors', 0):>4} "
            f"{s.get('avg_g5_latency_ms', 0):>7} {str(s.get('mcnemar_vs_no_g5', {}).get('p_value', '-')):>10}"
        )
    print(f"\n→ {OUT_PATH.relative_to(ROOT_DIR)}")


if __name__ == "__main__":
    main()
