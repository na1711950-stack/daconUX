"""보류(escalate/urgent) 실행 기록만 모아 세분류하고, 초안 개선 여지를 리포트로 생성.

Usage: python analyze_holds.py [--api http://127.0.0.1:8000]
Outputs: HOLD_ANALYSIS.md, data/hold_analysis.json
"""
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from agent_runtime import _extract_fact_tokens
from qa_engine import CompetitionHub

ROOT = Path(__file__).resolve().parent

STAFF_TYPES = [
    ("개별 처리·확인형", re.compile(r"확인\s*후|확인해\s*보|확인하였|처리해\s*드|처리하였|처리되었|반영(?:해|하였|되었)|조치|메일|연락\s*드|변경해\s*드|수정해\s*드|재채점|초기화|전달드|발송")),
    ("허용·불가 판정형", re.compile(r"가능합니다|가능하며|가능하나|불가|허용|제한됩|안\s*됩니다|금지|인정되|인정하지")),
    ("일정·공고 안내형", re.compile(r"공고|일정|기한|마감|발표|\d+\s*월\s*\d+\s*일|\d{1,2}:\d{2}")),
]

GENERIC_DRAFT_PAT = re.compile(r"공고 원칙에 따라 허용 범위를 검토|확인 후 답변드립니다\.\n\n공고 \[|기준에 대해 공고 원칙")
PLACEHOLDER_PAT = re.compile(r"\(※[^)]*\)")

BUCKETS = {
    "B1": ("근거는 검색됐는데 초안이 못 살림", "검색된 공고·기답변에 운영진 답의 핵심 사실이 이미 있음 → 발췌 선택·LLM 재작성으로 초안 품질 개선 가능"),
    "B2": ("공고 원문엔 있는데 검색이 놓침", "공고 전체 섹션에는 근거가 있으나 상위 검색 결과에 없음 → 청킹·섹션 매핑·쿼리 확장 개선"),
    "B3": ("개별 계정·시스템 처리 필요", "운영진이 직접 확인·조치한 건 → 자동답변 불가가 맞음. 슬롯 수집형 접수 초안 + 처리 완료 템플릿"),
    "B4": ("공고 밖 신규 판단 필요", "공고·기답변 어디에도 근거 없음 → 운영진 결정 필요. 허용/불가 양자택일 초안 + 타 대회 선례 제시"),
    "B0": ("운영진 답변 없음 (대조 불가)", "실제 게시글 미연결·미답변 → 게이트/라우트 기준으로만 분류"),
}


def staff_type(text: str) -> str:
    for name, pat in STAFF_TYPES:
        if pat.search(text):
            return name
    return "기타·짧은 답변"


def ratio(a: set[str], b: set[str]) -> float:
    return round(len(a & b) / len(a), 3) if a else 0.0


def draft_kind(draft: str) -> str:
    if GENERIC_DRAFT_PAT.search(draft):
        return "범용 폴백(근거 인용만)"
    if PLACEHOLDER_PAT.search(draft):
        return "의도 템플릿(※수정 플레이스홀더)"
    if "안녕하세요, 데이콘입니다." in draft:
        return "의도 템플릿"
    return "기타"


def evidence_first_draft(hub: CompetitionHub, title: str, body: str, an: dict[str, Any]) -> str:
    """Leak-free baseline: lead with the best-ranked same-comp past staff answer, then the best announcement line.

    Uses only retrieval output (rank_score order), never the target staff reply.
    """
    q = f"{title}\n{body}"
    parts: list[str] = []
    intra = sorted((h for h in an.get("intra_hits") or [] if h.get("answer")), key=lambda h: -float(h.get("rank_score", h.get("score", 0)) or 0))
    if intra:
        parts.append(hub._clean_reply_text(str(intra[0]["answer"]))[:300])
    anns = sorted(an.get("ann_hits") or [], key=lambda a: -float(a.get("rank_score", a.get("score", 0)) or 0))
    for a in anns[:2]:
        ex = hub._best_matching_excerpt(q, str(a.get("text") or ""))
        if ex and ex not in parts:
            parts.append(ex)
    return "\n".join(parts)


def clip(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def md_cell(s: str) -> str:
    return (s or "").replace("|", "\\|").replace("\n", " ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://127.0.0.1:8000")
    args = ap.parse_args()

    data = json.load(urllib.request.urlopen(f"{args.api}/api/agent/traces?limit=1000", timeout=300))
    held = [t for t in data["traces"] if not (t.get("can_auto_answer") or t.get("decision_state") == "auto_answer")]

    # Dedupe per question: prefer trace with staff reply, then latest
    uniq: dict[tuple[str, str], dict[str, Any]] = {}
    for t in held:
        key = (t["comp_id"], str(t.get("post_id") or t.get("question_title") or ""))
        cur = uniq.get(key)
        if cur is None or (t.get("has_actual_staff_reply") and not cur.get("has_actual_staff_reply")):
            uniq[key] = t

    hub = CompetitionHub()
    rows: list[dict[str, Any]] = []
    for t in uniq.values():
        cid = t["comp_id"]
        if cid not in hub.competitions:
            continue
        pid = t.get("post_id")
        try:
            an = hub.analyze_question(cid, t.get("question_title") or "", t.get("question_body") or "", exclude_post_id=pid)
        except Exception as exc:  # keep going; record failure
            an = {"draft_reply": "", "_error": str(exc)}
        draft = an.get("draft_reply") or ""
        staff = (t.get("actual_staff_reply") or "").strip()
        gate = t.get("blocking_gate") or "-"
        gate_reason = next((g.get("reason", "") for g in t.get("decision_gates") or [] if g.get("status") == "fail"), "")
        row: dict[str, Any] = {
            "comp_id": cid,
            "comp_title": t.get("comp_title"),
            "post_id": pid,
            "title": t.get("question_title"),
            "body": t.get("question_body") or "",
            "trigger": t.get("trigger"),
            "decision_state": t.get("decision_state"),
            "gate": gate,
            "gate_reason": gate_reason,
            "route": t.get("route"),
            "concepts": (t.get("domain_context") or {}).get("concepts") or [],
            "draft": draft,
            "draft_kind": draft_kind(draft),
            "staff_reply": staff,
            "staff_author": t.get("staff_reply_author") or "",
        }
        if staff:
            s_tok = _extract_fact_tokens(staff)
            comp = hub.competitions[cid]
            sec_tok = _extract_fact_tokens(" ".join(str(v) for v in (comp.get("sections") or {}).values()))
            hit_txt = " ".join(
                [str(a.get("text") or "") for a in an.get("ann_hits") or []]
                + [str(h.get("answer") or "") for h in an.get("intra_hits") or []]
                + [str(h.get("answer") or "") for h in an.get("cross_hits") or []]
            )
            intra_txt = " ".join(str(h.get("answer") or "") for h in (an.get("intra_hits") or []) + (an.get("cross_hits") or []))
            row["cov_past_answers"] = ratio(s_tok, _extract_fact_tokens(intra_txt))
            alt = evidence_first_draft(hub, t.get("question_title") or "", t.get("question_body") or "", an)
            row["alt_draft"] = alt
            row["alt_overlap"] = ratio(s_tok, _extract_fact_tokens(alt))
            row["staff_type"] = staff_type(staff)
            row["cov_announcement"] = ratio(s_tok, sec_tok)
            row["cov_retrieved"] = ratio(s_tok, _extract_fact_tokens(hit_txt))
            row["draft_overlap"] = ratio(s_tok, _extract_fact_tokens(draft))
            if row["staff_type"] == "개별 처리·확인형" and row["cov_retrieved"] < 0.4:
                row["bucket"] = "B3"
            elif row["cov_retrieved"] >= 0.4:
                row["bucket"] = "B1"
            elif row["cov_announcement"] >= 0.4:
                row["bucket"] = "B2"
            else:
                row["bucket"] = "B4"
        else:
            row["bucket"] = "B0"
        rows.append(row)

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "hold_analysis.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (ROOT / "HOLD_ANALYSIS.md").write_text(render(rows, len(held)), encoding="utf-8")
    print(f"held_traces={len(held)} unique={len(rows)} -> HOLD_ANALYSIS.md, data/hold_analysis.json")
    print(Counter(r["bucket"] for r in rows))


def render(rows: list[dict[str, Any]], n_held_traces: int) -> str:
    staffed = [r for r in rows if r["staff_reply"]]
    out: list[str] = []
    out.append("# 보류 건 세분류 · 초안 개선 분석\n")
    out.append(f"> 생성: `python analyze_holds.py` · 보류 실행 기록 {n_held_traces}건 → 질문 단위 중복 제거 **{len(rows)}건** (실제 운영진 답변 연결 **{len(staffed)}건**)\n")
    out.append("> 대조 지표: 운영진 답변의 사실 토큰(숫자·고유명사·핵심어)이 ① 공고 전체 ② 검색 상위 근거 ③ 현재 초안에 얼마나 들어 있는지 비율. 초안은 자기 답변 유출 방지를 위해 해당 게시글을 제외하고 재생성.\n")

    # 0. Key findings & methods (numbers computed from rows)
    def _avg(lst: list[dict[str, Any]], k: str) -> int:
        return round(sum(r[k] for r in lst) / len(lst) * 100) if lst else 0

    b1 = [r for r in rows if r["bucket"] == "B1"]
    b1_past = sum(1 for r in b1 if r["cov_past_answers"] >= 0.4)
    tmpl = [r for r in staffed if r["draft_kind"].startswith("의도 템플릿")]
    out.append("## 0. 결론 · 초안 개선 방법 (요약)\n")
    out.append(f"1. **보류는 유지하되 초안의 근거 배치를 바꾸면 바로 개선됩니다 (B1 {len(b1)}건).** 운영진 답변의 핵심 사실이 이미 검색 결과에 있는데 초안이 못 썼습니다. "
               f"근거 우선 재구성만으로 B1 일치율 {_avg(b1, 'draft_overlap')}% → **{_avg(b1, 'alt_overlap')}%**. 이 중 {b1_past}건은 *같은 대회의 비슷한 과거 운영진 답변*이 근거였습니다.")
    out.append(f"   - 방법: 보류 건 초안은 `같은 대회 기답변(의미 유사도 rank_score 1위)` → `공고 최적 발췌` 순으로 먼저 인용하고, 그 뒤에 의도 템플릿 문장을 붙입니다. 지금은 정규식 의도 템플릿(참가자격·외부데이터 등)이 먼저 적용돼 엉뚱한 공고 줄을 인용하는 경우가 많습니다(템플릿 초안 {len(tmpl)}건, 평균 일치 {_avg(tmpl, 'draft_overlap')}%).")
    out.append("   - 방법: 템플릿 안의 `(※ 금지 사안인 경우 불가 안내로 수정)` 같은 양쪽 열어두기 문장 대신, 근거가 있으면 근거 쪽 결론(허용/불가)을 미리 골라 둡니다.")
    out.append(f"2. **검색 누락 보완 (B2 {sum(1 for r in rows if r['bucket']=='B2')}건).** 공고 원문엔 근거가 있는데 상위 3건에 안 들어왔습니다. 섹션 단위 청크가 커서 생기는 문제로 보이며, 보류 건에 한해 공고 줄 단위 재검색(top-k 확대)을 추가하면 됩니다.")
    out.append(f"3. **개별 처리형 (B3 {sum(1 for r in rows if r['bucket']=='B3')}건)은 지금 구조가 맞습니다.** 운영진 실제 답도 `메일로 보내 달라`, `확인 후 처리` 위주라 슬롯 수집 + 처리 경로(메일 주소 등) 안내 템플릿을 대회별로 맞추는 정도로 충분합니다.")
    out.append(f"4. **신규 판단 (B4 {sum(1 for r in rows if r['bucket']=='B4')}건)은 근거가 없어 초안이 그럴듯할 수 없습니다.** 대신 `허용 시 문구 / 불가 시 문구` 두 버전을 나란히 주고 운영진이 고르게 하는 방식이 효과적입니다. 승인되면 Context DB에 규칙으로 남아 다음 건은 B1이 됩니다.")
    out.append("5. **지표 주의:** 사실 토큰 일치율은 표현이 달라도 낮게 나옵니다. 절대값보다 현재 초안 대비 상대 개선으로 보세요.\n")

    # 1. Buckets
    out.append("## 1. 개선 방향별 분류\n")
    out.append("| 분류 | 건수 | 의미 → 개선 방법 | 평균 초안 일치율 |")
    out.append("|---|---:|---|---:|")
    bc = Counter(r["bucket"] for r in rows)
    for b, (name, desc) in BUCKETS.items():
        sub = [r for r in rows if r["bucket"] == b and "draft_overlap" in r]
        avg = f"{round(sum(r['draft_overlap'] for r in sub) / len(sub) * 100)}%" if sub else "-"
        out.append(f"| **{b}** {name} | {bc.get(b, 0)} | {desc} | {avg} |")
    out.append("")

    # 1b. Evidence-first simulation
    out.append("### 1-b. 초안 개선 시뮬레이션 (근거 우선 재구성, 운영진 답변 비노출)\n")
    out.append("현재 초안 대신 **검색 순위 1위 동일 대회 기답변 + 상위 공고 2개 섹션의 최적 발췌문**만 이어 붙였을 때 운영진 답변 사실 일치율 변화.\n")
    out.append("| 분류 | 건수 | 현재 초안 | 근거 우선 초안 | 기답변에 근거 존재(≥40%) |")
    out.append("|---|---:|---:|---:|---:|")
    for b in ("B1", "B2", "B3", "B4"):
        sub = [r for r in rows if r["bucket"] == b]
        if not sub:
            continue
        cur = round(sum(r["draft_overlap"] for r in sub) / len(sub) * 100)
        alt = round(sum(r["alt_overlap"] for r in sub) / len(sub) * 100)
        past = sum(1 for r in sub if r["cov_past_answers"] >= 0.4)
        out.append(f"| {b} | {len(sub)} | {cur}% | **{alt}%** | {past} |")
    allst = [r for r in rows if r["staff_reply"]]
    if allst:
        better = sum(1 for r in allst if r["alt_overlap"] > r["draft_overlap"])
        worse = sum(1 for r in allst if r["alt_overlap"] < r["draft_overlap"])
        out.append(f"\n전체 {len(allst)}건 중 근거 우선 초안이 더 가까움 **{better}건** · 더 멀어짐 {worse}건 · 동일 {len(allst) - better - worse}건\n")

    # 2. Gate x bucket
    out.append("## 2. 차단 게이트 × 개선 분류\n")
    gates = ["G1", "G2", "G3", "G4", "G5"]
    out.append("| 게이트 | " + " | ".join(BUCKETS) + " | 합계 |")
    out.append("|---|" + "---:|" * (len(BUCKETS) + 1))
    for g in gates:
        cnt = Counter(r["bucket"] for r in rows if r["gate"] == g)
        out.append(f"| {g} | " + " | ".join(str(cnt.get(b, 0)) for b in BUCKETS) + f" | {sum(cnt.values())} |")
    out.append("")
    reasons = Counter((r["gate"], clip(re.sub(r"\(.*?\)|\d+%", "", r["gate_reason"]), 60)) for r in rows)
    out.append("<details><summary>게이트별 차단 사유 상위</summary>\n")
    out.append("| 게이트 | 사유 | 건수 |\n|---|---|---:|")
    for (g, rs), c in reasons.most_common(20):
        out.append(f"| {g} | {md_cell(rs)} | {c} |")
    out.append("\n</details>\n")

    # 3. Staff reply type
    out.append("## 3. 실제 운영진 답변 유형 (답변 연결 건)\n")
    out.append("| 운영진 답변 유형 | 건수 | 평균 공고 커버 | 평균 검색 커버 | 평균 초안 일치 |")
    out.append("|---|---:|---:|---:|---:|")
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in staffed:
        by_type[r["staff_type"]].append(r)
    for st, lst in sorted(by_type.items(), key=lambda kv: -len(kv[1])):
        def avg(k: str) -> str:
            return f"{round(sum(x[k] for x in lst) / len(lst) * 100)}%"
        out.append(f"| {st} | {len(lst)} | {avg('cov_announcement')} | {avg('cov_retrieved')} | {avg('draft_overlap')} |")
    out.append("")

    # 4. Draft kind
    out.append("## 4. 현재 초안 형태\n")
    out.append("| 초안 형태 | 전체 | 운영진 답변 연결 | 평균 초안 일치 |")
    out.append("|---|---:|---:|---:|")
    for dk, c in Counter(r["draft_kind"] for r in rows).most_common():
        sub = [r for r in staffed if r["draft_kind"] == dk]
        avg = f"{round(sum(r['draft_overlap'] for r in sub) / len(sub) * 100)}%" if sub else "-"
        out.append(f"| {dk} | {c} | {len(sub)} | {avg} |")
    out.append("")

    # 5. Concepts in B4 (where new judgement needed)
    out.append("## 5. 개념별 분포 (B1·B2·B4 — 초안 개선 대상)\n")
    cc = Counter(c for r in rows if r["bucket"] in ("B1", "B2", "B4") for c in r["concepts"] or ["(개념 미매핑)"])
    out.append("| 개념 | 건수 |\n|---|---:|")
    for c, n in cc.most_common(15):
        out.append(f"| {c} | {n} |")
    out.append("")

    # 6. Examples
    out.append("## 6. 분류별 사례 (초안 vs 실제 운영진 답변)\n")
    for b, (name, _) in BUCKETS.items():
        if b == "B0":
            continue
        sub = sorted((r for r in rows if r["bucket"] == b), key=lambda r: r.get("draft_overlap", 0))
        if not sub:
            continue
        out.append(f"### {b} · {name} ({len(sub)}건)\n")
        for r in sub[:6]:
            out.append(f"**{md_cell(r['title'])}** — {md_cell(r['comp_title'])} · `{r['gate']}` {md_cell(clip(r['gate_reason'], 80))}")
            out.append(f"- 지표: 공고 커버 {round(r['cov_announcement']*100)}% · 검색 커버 {round(r['cov_retrieved']*100)}% · 초안 일치 {round(r['draft_overlap']*100)}% · 운영진 유형 `{r['staff_type']}`")
            out.append(f"- 질문: {md_cell(clip(r['body'], 220))}")
            out.append(f"- 현재 초안: {md_cell(clip(r['draft'], 260))}")
            out.append(f"- 근거 우선 초안(시뮬, 일치 {round(r['alt_overlap']*100)}%): {md_cell(clip(r['alt_draft'], 200))}")
            out.append(f"- **실제 운영진**: {md_cell(clip(r['staff_reply'], 320))}\n")
    # B0 summary
    b0 = [r for r in rows if r["bucket"] == "B0"]
    if b0:
        out.append(f"### B0 · 운영진 답변 없음 ({len(b0)}건)\n")
        out.append("| 게이트 | 라우트 | 초안 형태 | 건수 |\n|---|---|---|---:|")
        for (g, rt, dk), c in Counter((r["gate"], r["route"], r["draft_kind"]) for r in b0).most_common(15):
            out.append(f"| {g} | {rt} | {dk} | {c} |")
        out.append("")

    # 7. Appendix full table
    out.append("## 부록 · 운영진 답변 연결 보류 건 전체\n")
    out.append("<details><summary>펼치기</summary>\n")
    out.append("| 분류 | 게이트 | 운영진 유형 | 공고 | 검색 | 초안 | 질문 | 대회 |")
    out.append("|---|---|---|---:|---:|---:|---|---|")
    for r in sorted(staffed, key=lambda r: (r["bucket"], r["draft_overlap"])):
        out.append(
            f"| {r['bucket']} | {r['gate']} | {r['staff_type']} | {round(r['cov_announcement']*100)}% | "
            f"{round(r['cov_retrieved']*100)}% | {round(r['draft_overlap']*100)}% | {md_cell(clip(r['title'], 50))} | {md_cell(clip(r['comp_title'], 30))} |"
        )
    out.append("\n</details>\n")
    return "\n".join(out)


if __name__ == "__main__":
    main()
