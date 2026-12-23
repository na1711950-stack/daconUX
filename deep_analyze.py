"""Deep quantitative analysis of announcements, contradictions, duplicates, and Q&A routing."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from difflib import SequenceMatcher
import json
from pathlib import Path
import re

DATA_DIR = Path(r"C:\Users\lynn3\Desktop\dacon\data")


def is_staff(name: str | None) -> bool:
    if not name:
        return False
    u = name.upper()
    return (
        "DACON" in u
        or "DAKER" in u
        or u.startswith("D.")
        or u in {"운영진", "관리자", "ADMIN", "HOST"}
    )


def parse_dt(s: str | None) -> datetime | None:
    if not s:
        return None
    s = str(s).strip()
    try:
        if "T" in s:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
        return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def is_editorial_digest(title: str, body: str) -> bool:
    return (
        title.startswith("요약:")
        or "DAKER 대회 디렉터리" in body
        or bool(re.search(r"수상자\s*인터뷰|수상\s*인터뷰|수상\s*소감|수상소감|2차\s*평가\s*제출|\[AWARDS", title, re.I))
    )


def find_announcement_contradictions(dacon_comps: list[dict], daker: list[dict]) -> dict:
    """Detect concrete contradictions/mismatches inside competition announcements."""
    mismatches: list[dict] = []
    post_launch_edits: Counter = Counter()

    for c in dacon_comps:
        cid = c["cpt_id"]
        name = c["name"]
        ann = c.get("announcement") or {}
        rule_txt = "\n".join(filter(None, [ann.get("description"), ann.get("rule"), ann.get("evaluation_rule"), ann.get("schedule"), ann.get("prize_text")]))

        # 1. Check post-launch edits via m_times vs period_start
        p_start = parse_dt(c.get("period_start"))
        p_end = parse_dt(c.get("period_end"))
        m_times = c.get("m_times") or {}
        if p_start and p_end:
            for field, ts in m_times.items():
                dt = parse_dt(ts)
                if dt and p_start < dt <= p_end:
                    post_launch_edits[field] += 1

        # 2. Team size metadata vs text
        max_team = c.get("max_team_member")
        if max_team is not None and rule_txt:
            m = re.search(r"팀\s*최대\s*인원\s*[:：]?\s*(\d+)\s*명|최대\s*(\d+)\s*명|(\d+)\s*인\s*이하|최대\s*(\d+)\s*인", rule_txt)
            if m:
                nums = [int(g) for g in m.groups() if g is not None]
                if nums and max_team not in nums and max(nums) != max_team:
                    mismatches.append({
                        "platform": "dacon",
                        "id": cid,
                        "name": name,
                        "type": "team_size_mismatch",
                        "meta": max_team,
                        "text_found": nums,
                        "snippet": m.group(0),
                    })

        # 3. Daily submission limit metadata vs text
        max_day = c.get("max_file_per_day")
        if max_day is not None and max_day > 0 and rule_txt:
            m = re.search(r"일일\s*(?:최대\s*)?제출\s*(?:횟수|가능\s*횟수)?\s*[:：]?\s*(\d+)\s*회|하루\s*(?:최대\s*)?(\d+)\s*회", rule_txt)
            if m:
                nums = [int(g) for g in m.groups() if g is not None]
                if nums and max_day not in nums:
                    mismatches.append({
                        "platform": "dacon",
                        "id": cid,
                        "name": name,
                        "type": "daily_submit_mismatch",
                        "meta": max_day,
                        "text_found": nums,
                        "snippet": m.group(0),
                    })

        # 4. Final submission count metadata vs text
        num_final = c.get("num_final_sub")
        if num_final is not None and num_final > 0 and rule_txt:
            m = re.search(r"최종\s*(?:평가\s*)?(?:제출물|파일)\s*(?:선택)?\s*[:：]?\s*(?:최대\s*)?(\d+)\s*개", rule_txt)
            if m:
                num = int(m.group(1))
                if num != num_final:
                    mismatches.append({
                        "platform": "dacon",
                        "id": cid,
                        "name": name,
                        "type": "final_sub_count_mismatch",
                        "meta": num_final,
                        "text_found": [num],
                        "snippet": m.group(0),
                    })

        # 5. Period_end date vs schedule text date mismatch
        if p_end and ann.get("schedule"):
            sched = ann["schedule"]
            # Look for explicit 대회 종료 or 최종 제출 마감 dates in schedule
            for dm in re.finditer(r"(?:대회\s*종료|최종\s*(?:산출물\s*)?제출\s*마감)[^\n]{0,30}?(\d{4})[.\-/년\s]+(\d{1,2})[.\-/월\s]+(\d{1,2})", sched):
                y, mo, da = int(dm.group(1)), int(dm.group(2)), int(dm.group(3))
                if (y, mo, da) != (p_end.year, p_end.month, p_end.day):
                    mismatches.append({
                        "platform": "dacon",
                        "id": cid,
                        "name": name,
                        "type": "end_date_mismatch",
                        "meta": p_end.strftime("%Y-%m-%d"),
                        "text_found": f"{y:04d}-{mo:02d}-{da:02d}",
                        "snippet": dm.group(0),
                    })
                    break

    for h in daker:
        ann = h.get("announcement") or {}
        rule_txt = "\n".join(str(v) for v in ann.values() if v)
        max_team = h.get("maxTeamSize")
        if max_team is not None and rule_txt:
            m = re.search(r"최대\s*(\d+)\s*(?:명|인)|(\d+)\s*인\s*이하", rule_txt)
            if m:
                nums = [int(g) for g in m.groups() if g is not None]
                if nums and max_team not in nums:
                    mismatches.append({
                        "platform": "daker",
                        "id": h["slug"],
                        "name": h["title"],
                        "type": "team_size_mismatch",
                        "meta": max_team,
                        "text_found": nums,
                        "snippet": m.group(0),
                    })
        # Check conflicting dates inside daker description/rules vs schedule
        sched = str(ann.get("schedule") or "")
        desc = str(ann.get("description") or "") + "\n" + str(ann.get("rules") or "")
        # Look for different month.day mentions for "마감" across sections
        s_dates = set(re.findall(r"(?:제출\s*마감|접수\s*마감)[^\n]{0,20}?(\d{1,2}[./]\d{1,2})", sched))
        d_dates = set(re.findall(r"(?:제출\s*마감|접수\s*마감)[^\n]{0,20}?(\d{1,2}[./]\d{1,2})", desc))
        if s_dates and d_dates and not (s_dates & d_dates):
            mismatches.append({
                "platform": "daker",
                "id": h["slug"],
                "name": h["title"],
                "type": "cross_section_date_conflict",
                "meta": list(s_dates),
                "text_found": list(d_dates),
                "snippet": f"schedule={s_dates} vs desc/rules={d_dates}",
            })

    return {
        "total_dacon_comps": len(dacon_comps),
        "post_launch_edits": dict(post_launch_edits),
        "mismatch_counts": dict(Counter(m["type"] for m in mismatches)),
        "mismatches": mismatches,
    }


def classify_qa_posts(dacon_boards: list[dict], daker: list[dict], dacon_comps: dict[int, dict]) -> dict:
    """Extract clean Q&A posts and classify them along operational & participant dimensions."""
    qa_items: list[dict] = []
    non_qa_counts: Counter = Counter()

    team_pat = re.compile(r"팀원|팀\s*모집|팀\s*구합|팀구해|팀원\s*구|합류|병합\s*하실|모집합니다|구인")
    q_pat = re.compile(
        r"문의|질문|궁금|여쭤|여쭈|답변\s*요청|가능할까|가능한가요|되나요|인가요|할까요|있나요|없나요|언제|어떻게|오류|에러|안\s*됨|안\s*됩|안되|확인\s*부탁|정정\s*요청|재질의|\?"
    )

    def handle_post(platform: str, comp_id: str, comp_title: str, post_id: str, title: str, body: str,
                    author: str, is_notice: bool, created_at: str, replies: list[dict], ann_text: str) -> None:
        if is_staff(author) or is_notice:
            non_qa_counts["staff_or_notice"] += 1
            return
        if is_editorial_digest(title, body):
            non_qa_counts["editorial_digest"] += 1
            return
        txt = f"{title}\n{body}"
        if team_pat.search(title) and not re.search(r"문의|질문|오류|에러|답변", title):
            non_qa_counts["team_recruit"] += 1
            return
        if not q_pat.search(txt):
            non_qa_counts["other_community_or_showcase"] += 1
            return

        # Identify organizer reply even if organizer name isn't DACON (e.g. Daker external host replying with "안녕하세요")
        staff_reps = [r for r in replies if r["is_staff"]]
        host_like_reps = [
            r for r in replies
            if r["is_staff"] or re.search(r"운영진|주최|데이콘입니다|데이커입니다|사무국|담당자|안내드립니다|변경되었습니다", r["text"])
        ]
        qa_items.append(
            {
                "platform": platform,
                "comp_id": comp_id,
                "comp_title": comp_title,
                "post_id": post_id,
                "title": title,
                "body": body,
                "author": author,
                "created_at": created_at,
                "replies": replies,
                "has_staff_reply": len(staff_reps) > 0,
                "has_host_like_reply": len(host_like_reps) > 0,
                "first_host_reply": host_like_reps[0]["text"] if host_like_reps else "",
                "ann_len": len(ann_text),
                "ann_text": ann_text,
            }
        )

    for h in daker:
        ann = h.get("announcement") or {}
        ann_text = "\n".join(f"[{k}] {v}" for k, v in ann.items() if v)
        for p in h.get("posts", []):
            author = (p.get("author") or {}).get("nickname") or p.get("authorId") or ""
            cmts = []
            for c in p.get("comments") or []:
                if isinstance(c, dict):
                    ca = (c.get("author") or {}).get("nickname") or c.get("authorId") or ""
                    cmts.append({"author": ca, "is_staff": is_staff(ca), "time": c.get("createdAt"), "text": c.get("content_text") or ""})
                    for r in c.get("replies") or []:
                        if isinstance(r, dict):
                            ra = (r.get("author") or {}).get("nickname") or r.get("authorId") or ""
                            cmts.append({"author": ra, "is_staff": is_staff(ra), "time": r.get("createdAt"), "text": r.get("content_text") or ""})
            handle_post("daker", h["slug"], h["title"], p["id"], p.get("title") or "", p.get("content_text") or "",
                        author, p.get("postType") == "notice" or bool(p.get("isPinned")), p.get("createdAt") or "", cmts, ann_text)

    for b in dacon_boards:
        cid = b["cpt_id"]
        comp = dacon_comps.get(cid, {})
        ann = comp.get("announcement") or {}
        ann_text = "\n".join(f"[{k}] {v}" for k, v in ann.items() if v)
        for p in b.get("posts", []):
            reps = []
            for r in p.get("replies") or []:
                if isinstance(r, dict) and "error" not in r:
                    rn = r.get("name") or str(r.get("user_id"))
                    reps.append({"author": rn, "is_staff": is_staff(rn), "time": r.get("c_time"), "text": r.get("body_text") or ""})
            handle_post("dacon", str(cid), b["name"], str(p["tb_id"]), p.get("title") or "", p.get("body_text") or "",
                        p.get("author_name") or "", bool(p.get("is_top")), p.get("create_time") or "", reps, ann_text)

    # Heuristic 4-way routing classification on clean Q&A items
    action_required_pat = re.compile(
        r"임시저장|정정\s*요청|변경\s*부탁|삭제\s*부탁|팀\s*병합\s*취소|오류|에러|실패|접속|안\s*됨|안\s*됩|안되|메일|발급|인증서|확인서|확인\s*부탁|재채점|제외|누락|권한"
    )
    contradiction_gap_pat = re.compile(
        r"다르게|모순|상충|불일치|재질의|명확하지|헷갈|모호|안내와\s*다르|규정과\s*다르|공고에는|명시되어\s*있지|언급이\s*없|오타|잘못\s*기재"
    )
    policy_out_of_ann_pat = re.compile(
        r"예외|추후|별도|인정되나요|감점|불이익|가상\s*데이터|합성\s*데이터|PoC|완성도|포트폴리오|공개\s*여부|Private|Public|해외|대리|대신|미성년|졸업\s*후|유예|상금\s*수령|원천징수"
    )

    routing = Counter()
    examples_by_route: dict[str, list] = defaultdict(list)

    # Also detect intra-competition duplicate questions & cross-competition FAQ clusters
    by_comp: dict[str, list[dict]] = defaultdict(list)
    for item in qa_items:
        by_comp[f"{item['platform']}:{item['comp_id']}"].append(item)

    dup_pairs = []
    for comp_key, items in by_comp.items():
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                s1 = f"{items[i]['title']} {items[i]['body'][:120]}"
                s2 = f"{items[j]['title']} {items[j]['body'][:120]}"
                ratio = SequenceMatcher(None, s1, s2).ratio()
                if ratio >= 0.52 and items[i]["author"] != items[j]["author"]:
                    dup_pairs.append({
                        "comp": items[i]["comp_title"],
                        "ratio": round(ratio, 2),
                        "q1": items[i]["title"],
                        "q2": items[j]["title"],
                    })

    # Notice-update signal inside host reply
    notice_update_reply_pat = re.compile(r"공지|수정|반영|안내\s*예정|추후\s*안내|업데이트|변경\s*예정|별도\s*안내")
    notice_update_candidates = []

    for item in qa_items:
        txt = f"{item['title']}\n{item['body']}"
        rep = item["first_host_reply"]
        if contradiction_gap_pat.search(txt) or re.search(r"혼선|오류.*수정|정정|반영하겠", rep):
            route = "C_공고모순_모호_누락"
        elif action_required_pat.search(txt) or re.search(r"메일.*전달|임시저장|확인\s*후|조치|복구", rep):
            route = "D1_운영진직접개입_시스템_개별처리"
        elif policy_out_of_ann_pat.search(txt) or re.search(r"권장드립니다|선택\s*사항|판단|협의|별도\s*안내", rep):
            route = "D2_공고외_정책판단_직접답변"
        else:
            route = "A_B_공고기반_또는_중복FAQ"

        routing[route] += 1
        if len(examples_by_route[route]) < 12:
            examples_by_route[route].append({
                "platform": item["platform"],
                "comp": item["comp_title"][:40],
                "title": item["title"],
                "body": item["body"][:220],
                "reply": rep[:220],
            })

        if rep and notice_update_reply_pat.search(rep):
            notice_update_candidates.append({
                "platform": item["platform"],
                "comp": item["comp_title"][:40],
                "q_title": item["title"],
                "reply": rep[:250],
            })

    # Cross-competition recurring FAQ themes
    cross_themes = {
        "Private/Public 점수 및 최종제출물 선택": r"private|public|최종\s*제출|최종\s*선택|리더보드",
        "팀 병합 / 팀원 변경 / 제출횟수": r"팀\s*병합|팀\s*구성|팀원\s*변경|제출\s*횟수",
        "외부데이터 / 사전학습 / 생성형AI / 라이선스": r"외부\s*데이터|사전학습|pretrained|LLM|생성형|GPT|라이선스|상업",
        "참가자격 / 재학·졸업 / 증빙서류": r"참가\s*자격|재학|졸업|수료|증빙|학생증",
        "참가확인서 / 수상인증서 / 상금·서류": r"인증서|확인서|상금|수상|세금|발급",
        "채점환경 / 패키지 / 런타임 / GPU / Docker": r"채점\s*환경|런타임|패키지|버전|GPU|메모리|timeout|docker|컨테이너|네트워크|인터넷",
        "코드제출 / GitHub Public·Private / 양식": r"github|깃허브|private|양식|분량|제출\s*형식|ppt|pdf",
    }
    cross_counts = Counter()
    for item in qa_items:
        txt = f"{item['title']}\n{item['body']}"
        for k, pat in cross_themes.items():
            if re.search(pat, txt, re.I):
                cross_counts[k] += 1

    answered_host = sum(1 for x in qa_items if x["has_host_like_reply"])
    answered_peer = sum(1 for x in qa_items if not x["has_host_like_reply"] and x["replies"])
    unanswered = sum(1 for x in qa_items if not x["replies"])

    return {
        "non_qa_counts": dict(non_qa_counts),
        "clean_qa_total": len(qa_items),
        "answered_by_host_like": answered_host,
        "answered_by_peer_only": answered_peer,
        "unanswered": unanswered,
        "routing_counts": dict(routing),
        "cross_competition_themes": dict(cross_counts),
        "intra_comp_duplicate_pairs_count": len(dup_pairs),
        "intra_comp_duplicate_samples": dup_pairs[:20],
        "notice_update_after_reply_count": len(notice_update_candidates),
        "notice_update_after_reply_samples": notice_update_candidates[:20],
        "examples_by_route": dict(examples_by_route),
    }


def main() -> None:
    daker = json.loads((DATA_DIR / "daker_hackathons.json").read_text(encoding="utf-8"))
    dacon_list = json.loads((DATA_DIR / "dacon_competitions.json").read_text(encoding="utf-8"))
    dacon_comps = {c["cpt_id"]: c for c in dacon_list}
    dacon_boards = [
        json.loads(line)
        for line in (DATA_DIR / "dacon_talkboard_posts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    contradictions = find_announcement_contradictions(dacon_list, daker)
    qa_report = classify_qa_posts(dacon_boards, daker, dacon_comps)

    report = {"contradictions": contradictions, "qa_report": qa_report}
    (DATA_DIR / "deep_analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("=== CONTRADICTIONS & POST-LAUNCH EDITS ===")
    print("Dacon comps analyzed:", contradictions["total_dacon_comps"])
    print("Post-launch announcement edits:", contradictions["post_launch_edits"])
    print("Mismatch counts:", contradictions["mismatch_counts"])
    for m in contradictions["mismatches"][:15]:
        print(" ", m)

    print("\n=== CLEAN Q&A REPORT ===")
    for k in ("non_qa_counts", "clean_qa_total", "answered_by_host_like", "answered_by_peer_only",
              "unanswered", "routing_counts", "cross_competition_themes",
              "intra_comp_duplicate_pairs_count", "notice_update_after_reply_count"):
        print(f"{k}: {qa_report[k]}")


if __name__ == "__main__":
    main()
