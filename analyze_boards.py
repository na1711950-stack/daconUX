"""Analyze crawled Daker + Dacon boards for Q&A Agent problem framing."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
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
    s = s.strip()
    try:
        if "T" in s:
            return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
        return datetime.strptime(s[:19], "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def main() -> None:
    daker = json.loads((DATA_DIR / "daker_hackathons.json").read_text(encoding="utf-8"))
    dacon_comps = {
        c["cpt_id"]: c
        for c in json.loads((DATA_DIR / "dacon_competitions.json").read_text(encoding="utf-8"))
    }
    dacon_boards = [
        json.loads(line)
        for line in (DATA_DIR / "dacon_talkboard_posts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    records: list[dict] = []

    for h in daker:
        ann = h.get("announcement") or {}
        ann_full = "\n".join(f"[{k}] {v}" for k, v in ann.items() if v)
        for p in h.get("posts", []):
            author = p.get("author") or {}
            aname = author.get("nickname") or author.get("firstName") or p.get("authorId")
            cmts = p.get("comments") or []
            flat_cmts = []
            for c in cmts:
                if not isinstance(c, dict):
                    continue
                ca = (c.get("author") or {}).get("nickname") or c.get("authorId")
                flat_cmts.append(
                    {
                        "author": ca,
                        "is_staff": is_staff(ca),
                        "time": c.get("createdAt"),
                        "text": c.get("content_text") or "",
                    }
                )
                for r in c.get("replies") or []:
                    if isinstance(r, dict):
                        ra = (r.get("author") or {}).get("nickname") or r.get("authorId")
                        flat_cmts.append(
                            {
                                "author": ra,
                                "is_staff": is_staff(ra),
                                "time": r.get("createdAt"),
                                "text": r.get("content_text") or "",
                            }
                        )
            records.append(
                {
                    "platform": "daker",
                    "comp_id": h["slug"],
                    "comp_title": h["title"],
                    "comp_status": h.get("status"),
                    "ann_len": len(ann_full),
                    "post_id": p["id"],
                    "title": p.get("title") or "",
                    "body": p.get("content_text") or "",
                    "author": aname,
                    "author_is_staff": is_staff(aname) or p.get("postType") == "notice",
                    "is_notice": p.get("postType") == "notice" or bool(p.get("isPinned")),
                    "post_type": p.get("postType"),
                    "created_at": p.get("createdAt"),
                    "views": p.get("views") or 0,
                    "replies": flat_cmts,
                }
            )

    for b in dacon_boards:
        cid = b["cpt_id"]
        comp = dacon_comps.get(cid, {})
        for p in b.get("posts", []):
            aname = p.get("author_name") or str(p.get("author_id"))
            reps = []
            for r in p.get("replies") or []:
                if isinstance(r, dict) and "error" not in r:
                    rn = r.get("name") or str(r.get("user_id"))
                    reps.append(
                        {
                            "author": rn,
                            "is_staff": is_staff(rn),
                            "time": r.get("c_time"),
                            "text": r.get("body_text") or "",
                        }
                    )
            records.append(
                {
                    "platform": "dacon",
                    "comp_id": str(cid),
                    "comp_title": b["name"],
                    "comp_status": "closed",
                    "ann_len": sum(len(str(v or "")) for v in (comp.get("announcement") or {}).values()),
                    "post_id": str(p["tb_id"]),
                    "title": p.get("title") or "",
                    "body": p.get("body_text") or "",
                    "author": aname,
                    "author_is_staff": is_staff(aname),
                    "is_notice": bool(p.get("is_top")),
                    "post_type": "pinned" if p.get("is_top") else "general",
                    "created_at": p.get("create_time"),
                    "views": p.get("view_cnt") or 0,
                    "replies": reps,
                }
            )

    print(f"Total normalized posts: {len(records)}")
    by_plat = Counter(r["platform"] for r in records)
    print("By platform:", by_plat)

    staff_posts = [r for r in records if r["author_is_staff"] or r["is_notice"]]
    user_posts = [r for r in records if not (r["author_is_staff"] or r["is_notice"])]
    print(f"Staff/Notice posts: {len(staff_posts)}, User posts: {len(user_posts)}")

    # Classify user posts into coarse buckets (Team Recruitment vs Question vs Feedback/Other)
    team_pat = re.compile(r"팀원|팀\s*모집|팀\s*구합|팀구해|합류|같이\s*하|팀원\s*구|병합\s*하실|모집합니다|구인|팀빌딩")
    q_pat = re.compile(
        r"문의|질문|궁금|여쭤|여쭈|답변\s*요청|가능할까|가능한가요|되나요|인가요|할까요|있나요|없나요|언제|어떻게|기준|허용|제출|오류|에러|안\s*됨|안\s*됩|안되|확인\s*부탁|\?"
    )

    user_buckets = Counter()
    q_posts = []
    for r in user_posts:
        txt = f"{r['title']}\n{r['body']}"
        is_team = bool(team_pat.search(r["title"])) or (bool(team_pat.search(txt)) and not bool(re.search(r"문의|질문|\[DACON|답변", r["title"], re.I)))
        is_q = bool(q_pat.search(txt))
        if is_team and not re.search(r"문의|질문|오류|에러|답변\s*요청", r["title"]):
            user_buckets["team_recruit"] += 1
            r["_bucket"] = "team_recruit"
        elif is_q:
            user_buckets["question_or_issue"] += 1
            r["_bucket"] = "question_or_issue"
            q_posts.append(r)
        else:
            user_buckets["other_community"] += 1
            r["_bucket"] = "other_community"

    print("User post buckets:", user_buckets)

    # Response stats on question_or_issue
    staff_replied = [r for r in q_posts if any(rep["is_staff"] for rep in r["replies"])]
    peer_only = [r for r in q_posts if r["replies"] and not any(rep["is_staff"] for rep in r["replies"])]
    unanswered = [r for r in q_posts if not r["replies"]]
    print(
        f"Q&A posts ({len(q_posts)}): staff_replied={len(staff_replied)}, "
        f"peer_only={len(peer_only)}, unanswered={len(unanswered)}"
    )

    # Staff response latency (in hours) — Daker only!
    # NOTE: Dacon API's post.create_time reflects latest reply/bump time (causing false 0.00h or negative diffs),
    # whereas Daker preserves true post.createdAt and comment.createdAt timestamps.
    latencies_hr = []
    for r in staff_replied:
        if r.get("platform") != "daker":
            continue
        t0 = parse_dt(r["created_at"])
        t1s = [parse_dt(rep["time"]) for rep in r["replies"] if rep["is_staff"]]
        t1s = [t for t in t1s if t is not None]
        if t0 and t1s:
            diff = (min(t1s) - t0).total_seconds() / 3600.0
            if 0 <= diff < 24 * 60:
                latencies_hr.append(diff)
    latencies_hr.sort()
    if latencies_hr:
        n = len(latencies_hr)
        over_2h = sum(1 for x in latencies_hr if x >= 2.0) / n * 100
        over_24h = sum(1 for x in latencies_hr if x >= 24.0) / n * 100
        print(
            f"Staff latency Daker-verified (n={n}): median={latencies_hr[n//2]:.1f}h, "
            f"p75={latencies_hr[int(n*0.75)]:.1f}h, p90={latencies_hr[int(n*0.9)]:.1f}h, "
            f"max={latencies_hr[-1]:.1f}h (>=2h {over_2h:.1f}%, >=24h {over_24h:.1f}%)"
        )

    # Topic distribution inside question_or_issue
    topic_patterns = {
        "제출/채점/환경/오류": r"제출|채점|평가|점수|리더보드|에러|오류|런타임|메모리|GPU|버전|패키지|docker|container|timeout|실패|파일\s*형식|zip|csv|github",
        "규정/외부데이터/사전학습/LLM허용": r"외부\s*데이터|사전학습|pretrained|API|상업|라이선스|생성형|GPT|LLM|증강|허용|규정|위반|저작권|코드\s*공유|베이스라인",
        "참가자격/팀구성/병합": r"참가\s*자격|재학|졸업|인원|팀\s*병합|팀\s*변경|팀장|개인|중복\s*참가|연령|소속|증빙",
        "일정/마감/시상/행정/서류": r"일정|마감|연장|발표|수상|상금|인증서|확인서|설문|본선|오프라인|메일|발급|세금|원천징수",
        "데이터/과제정의/해석": r"데이터|컬럼|결측|라벨|타겟|테스트\s*셋|Public|Private|비율|정의|해석|의미|기준",
    }
    topic_counts = Counter()
    for r in q_posts:
        txt = f"{r['title']}\n{r['body']}"
        matched = False
        for k, pat in topic_patterns.items():
            if re.search(pat, txt, re.I):
                topic_counts[k] += 1
                matched = True
        if not matched:
            topic_counts["기타"] += 1
    print("Q&A topic counts (multi-label):", topic_counts)

    # Find notices mentioning 공지 수정 / 변경 / 정정 / 안내 / FAQ / Q&A
    notice_updates = [
        r for r in staff_posts
        if re.search(r"수정|변경|정정|연장|오류|FAQ|Q&A|질의|공지\s*안내|재안내|추가\s*안내|반영", r["title"] + "\n" + r["body"], re.I)
    ]
    print(f"Staff/Notice posts mentioning updates/corrections/FAQ: {len(notice_updates)} / {len(staff_posts)}")

    # Save structured summary & samples for inspection
    out = {
        "counts": {
            "total": len(records),
            "staff_or_notice": len(staff_posts),
            "user_posts": len(user_posts),
            "user_buckets": dict(user_buckets),
            "qa_total": len(q_posts),
            "qa_staff_replied": len(staff_replied),
            "qa_peer_only": len(peer_only),
            "qa_unanswered": len(unanswered),
            "topics_multilabel": dict(topic_counts),
        },
        "notice_update_titles": [
            {"platform": r["platform"], "comp": r["comp_title"][:35], "title": r["title"], "time": r["created_at"]}
            for r in notice_updates[:40]
        ],
        "unanswered_samples": [
            {"platform": r["platform"], "comp": r["comp_title"][:35], "title": r["title"], "body": r["body"][:250], "time": r["created_at"]}
            for r in unanswered[:40]
        ],
        "qa_samples_with_staff_reply": [
            {
                "platform": r["platform"],
                "comp": r["comp_title"][:35],
                "title": r["title"],
                "body": r["body"][:250],
                "staff_reply": next((rep["text"][:300] for rep in r["replies"] if rep["is_staff"]), ""),
            }
            for r in staff_replied[:50]
        ],
    }
    (DATA_DIR / "analysis_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Saved analysis_summary.json")


if __name__ == "__main__":
    main()
