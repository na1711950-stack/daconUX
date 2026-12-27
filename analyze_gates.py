"""보류 판정 기준(G1~G5) 자체가 과잉 보류를 만드는지 실제 운영진 답변으로 점검.

Requires data/hold_analysis.json (python analyze_holds.py 먼저 실행).
Outputs: HOLD_GATE_ANALYSIS.md, data/hold_gate_analysis.json

라벨(운영진 답변 기반 프록시):
- NEEDED  : 운영진이 개별 확인·조치했거나, 내부 논의/추후 안내, 또는 공고·검색 근거 어디에도 없는 신규 판단
- OVER    : 운영진 답변이 공고/검색 근거로 대부분(≥60%) 설명되는 규칙 안내 → 근거만 맞으면 자동답변 가능했던 과잉 보류 후보
- UNCLEAR : 그 사이
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from qa_engine import (
    ACTION_D1_PAT,
    CONTRADICTION_C_PAT,
    GAP_UNIVERSAL_D2B_PAT,
    HIGH_RISK_HUMAN_PAT,
    LOCKED_POLICY,
    POLICY_CASE_D2A_PAT,
    CompetitionHub,
)

ROOT = Path(__file__).resolve().parent
DEFER_PAT = re.compile(r"내부\s*논의|재안내|추후\s*안내|검토\s*후|확인\s*후|확인해\s*보|전달드|메일로|dacon@|처리해\s*드|조치")


def label(r: dict[str, Any]) -> str:
    staff = r["staff_reply"]
    if r["staff_type"] == "개별 처리·확인형" or DEFER_PAT.search(staff):
        return "NEEDED"
    if max(r["cov_announcement"], r["cov_retrieved"]) < 0.4:
        return "NEEDED"
    if r["cov_retrieved"] >= 0.6 or r["cov_announcement"] >= 0.6:
        return "OVER"
    return "UNCLEAR"


def matched_term(pat: re.Pattern[str], txt: str) -> str:
    m = pat.search(txt)
    return m.group(0).strip().lower() if m else ""


def pct(a: int, b: int) -> str:
    return f"{round(a / b * 100)}%" if b else "-"


def main() -> None:
    rows = [r for r in json.loads((ROOT / "data" / "hold_analysis.json").read_text(encoding="utf-8")) if r.get("staff_reply")]
    hub = CompetitionHub()
    t_cfg = LOCKED_POLICY["thresholds"]
    out_rows: list[dict[str, Any]] = []
    for r in rows:
        txt = f"{r['title']}\n{r['body']}"
        an = hub.analyze_question(r["comp_id"], r["title"] or "", r["body"] or "", exclude_post_id=r.get("post_id"))
        anns, intras = an.get("ann_hits") or [], an.get("intra_hits") or []
        lex_ann = max((float(a.get("lexical_score", a.get("score", 0)) or 0) for a in anns), default=0.0)
        lex_intra = max((float(h.get("lexical_score", h.get("score", 0)) or 0) for h in intras), default=0.0)
        sem_ann = max((float(a.get("semantic_score") or 0) for a in anns), default=0.0)
        sem_intra = max((float(h.get("semantic_score") or 0) for h in intras), default=0.0)
        # What actually fired (first-match order mirrors analyze_question routing)
        trig = ""
        if CONTRADICTION_C_PAT.search(txt):
            trig = f"C모순:{matched_term(CONTRADICTION_C_PAT, txt)}"
        elif ACTION_D1_PAT.search(txt):
            trig = f"D1조치:{matched_term(ACTION_D1_PAT, txt)}"
        elif HIGH_RISK_HUMAN_PAT.search(txt):
            trig = f"고위험:{matched_term(HIGH_RISK_HUMAN_PAT, txt)}"
        elif r["gate"] == "G3" and GAP_UNIVERSAL_D2B_PAT.search(txt):
            trig = f"D2b보편:{matched_term(GAP_UNIVERSAL_D2B_PAT, txt)}"
        elif r["gate"] == "G3" and POLICY_CASE_D2A_PAT.search(txt):
            trig = f"D2a유권:{matched_term(POLICY_CASE_D2A_PAT, txt)}"
        elif r["gate"] == "G3":
            trig = "ContextDB 공고누락"
        elif r["gate"] == "G2":
            trig = "G2 금칙/모호/운영진규칙"
        elif r["gate"] == "G4":
            trig = "G4 유사도 미달"
        out_rows.append({
            **{k: r[k] for k in ("comp_id", "comp_title", "post_id", "title", "gate", "route", "staff_type", "cov_announcement", "cov_retrieved", "draft_overlap", "alt_overlap", "staff_reply")},
            "label": label(r),
            "trigger": trig,
            "lex_ann": round(lex_ann, 3), "lex_intra": round(lex_intra, 3),
            "sem_ann": round(sem_ann, 3), "sem_intra": round(sem_intra, 3),
        })

    (ROOT / "data" / "hold_gate_analysis.json").write_text(json.dumps(out_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "HOLD_GATE_ANALYSIS.md").write_text(render(out_rows, t_cfg), encoding="utf-8")
    print(f"rows={len(out_rows)}", Counter(r["label"] for r in out_rows))


def render(rows: list[dict[str, Any]], t_cfg: dict[str, Any]) -> str:
    o: list[str] = []
    n = len(rows)
    lc = Counter(r["label"] for r in rows)
    o.append("# 보류 판정 기준 점검 (과잉 보류 원인 분석)\n")
    o.append(f"> 대상: 보류됐지만 실제 운영진 답변이 있는 질문 **{n}건** (`python analyze_holds.py` → `python analyze_gates.py`)\n")
    o.append("> 라벨은 운영진 답변으로 만든 근사치입니다. **OVER**는 운영진 답의 핵심 사실 60% 이상이 공고나 검색 근거에 이미 있는 규칙 안내(과잉 보류 후보), **NEEDED**는 운영진이 개별 확인·조치·내부 논의를 했거나 근거가 전혀 없던 신규 판단, **UNCLEAR**는 그 사이입니다.\n")
    o.append(f"| 라벨 | 건수 | 비율 |\n|---|---:|---:|\n| OVER (과잉 보류 후보) | {lc['OVER']} | {pct(lc['OVER'], n)} |\n| UNCLEAR | {lc['UNCLEAR']} | {pct(lc['UNCLEAR'], n)} |\n| NEEDED (보류 정당) | {lc['NEEDED']} | {pct(lc['NEEDED'], n)} |\n")

    o.append("## 1. 게이트별 과잉 보류 비율\n")
    o.append("| 게이트 | 건수 | OVER | UNCLEAR | NEEDED | OVER 비율 |\n|---|---:|---:|---:|---:|---:|")
    for g in ("G1", "G2", "G3", "G4", "G5"):
        sub = [r for r in rows if r["gate"] == g]
        if not sub:
            continue
        c = Counter(r["label"] for r in sub)
        o.append(f"| {g} | {len(sub)} | {c['OVER']} | {c['UNCLEAR']} | {c['NEEDED']} | **{pct(c['OVER'], len(sub))}** |")
    o.append("")

    o.append("## 2. 어떤 단어·규칙이 보류를 만들었나 (트리거별)\n")
    o.append("OVER가 많고 NEEDED가 적은 트리거일수록 기준이 과하게 넓다는 뜻입니다.\n")
    o.append("| 트리거 | 건수 | OVER | NEEDED | OVER 비율 |\n|---|---:|---:|---:|---:|")
    by: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by[r["trigger"] or "-"].append(r)
    for trig, sub in sorted(by.items(), key=lambda kv: (-sum(1 for r in kv[1] if r["label"] == "OVER"), -len(kv[1]))):
        c = Counter(r["label"] for r in sub)
        if len(sub) < 2 and c["OVER"] == 0:
            continue
        o.append(f"| `{trig}` | {len(sub)} | {c['OVER']} | {c['NEEDED']} | {pct(c['OVER'], len(sub))} |")
    o.append("")

    # G4: would semantic score separate OVER vs NEEDED?
    g4 = [r for r in rows if r["gate"] in ("G4",)]
    o.append("## 3. G4 유사도 기준: 어휘 점수 vs 의미 점수\n")
    o.append(f"현재 G4는 어휘 점수만 봅니다 (공고 ≥ {t_cfg['balanced_ann_min']} 또는 기답변 ≥ {t_cfg['balanced_intra_min']}). 의미 점수(bge-m3)를 보조 기준으로 쓰면 OVER와 NEEDED를 가를 수 있는지 확인합니다.\n")
    o.append("| 라벨 | 건수 | 평균 어휘(공고) | 평균 어휘(기답변) | 평균 의미(공고) | 평균 의미(기답변) |\n|---|---:|---:|---:|---:|---:|")
    for lb in ("OVER", "UNCLEAR", "NEEDED"):
        sub = [r for r in g4 if r["label"] == lb]
        if not sub:
            continue
        av = lambda k: f"{sum(r[k] for r in sub) / len(sub):.2f}"  # noqa: E731
        o.append(f"| {lb} | {len(sub)} | {av('lex_ann')} | {av('lex_intra')} | {av('sem_ann')} | {av('sem_intra')} |")
    o.append("\n의미 점수 컷별로 G4 보류를 풀었을 때 (기답변 의미 점수 기준):\n")
    o.append("| 기답변 의미 ≥ | 풀리는 건 | 그중 OVER | 그중 NEEDED (위험) | 정밀도 |\n|---:|---:|---:|---:|---:|")
    for cut in (0.60, 0.65, 0.70, 0.75, 0.80):
        rel = [r for r in g4 if r["sem_intra"] >= cut]
        c = Counter(r["label"] for r in rel)
        o.append(f"| {cut:.2f} | {len(rel)} | {c['OVER']} | {c['NEEDED']} | {pct(c['OVER'], len(rel))} |")
    o.append("")

    o.append("## 4. 과잉 보류 사례 (OVER)\n")
    for r in sorted((r for r in rows if r["label"] == "OVER"), key=lambda r: -r["cov_retrieved"])[:15]:
        o.append(f"- **{r['title']}** ({r['comp_title']}) · `{r['gate']}` `{r['trigger']}` · 검색 커버 {round(r['cov_retrieved']*100)}% · 의미(기답변) {r['sem_intra']:.2f}")
        o.append(f"  - 운영진: {re.sub(r'\s+', ' ', r['staff_reply'])[:220]}")
    o.append("\n## 5. 보류가 맞았던 사례 (NEEDED, 같은 트리거 대조용)\n")
    for r in [r for r in rows if r["label"] == "NEEDED"][:10]:
        o.append(f"- **{r['title']}** · `{r['gate']}` `{r['trigger']}` · 운영진: {re.sub(r'\s+', ' ', r['staff_reply'])[:160]}")
    o.append("")
    return "\n".join(o)


if __name__ == "__main__":
    main()
