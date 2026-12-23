"""Rigorous empirical verification of H1-H5 on crawled Daker & Dacon datasets."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import json
import math
from pathlib import Path
import random
import re

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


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


def is_staff_name(name: str | None) -> bool:
    if not name:
        return False
    u = name.upper()
    return "DACON" in u or "DAKER" in u or u.startswith("D.") or u in {"운영진", "관리자", "ADMIN", "HOST"}


def clean_daker_user_posts(daker_boards: list[dict]) -> list[dict]:
    out = []
    for h in daker_boards:
        for p in h.get("posts", []):
            au = (p.get("author") or {}).get("nickname") or ""
            pt = p.get("postType")
            title = p.get("title") or ""
            body = p.get("content_text") or ""
            if pt == "notice" or p.get("isPinned") or is_staff_name(au):
                continue
            if title.startswith("요약:") or "DAKER 대회 디렉터리" in body or re.search(
                r"수상자\s*인터뷰|수상\s*인터뷰|수상소감|2차\s*평가\s*제출|\[AWARDS", title, re.I
            ):
                continue
            cmts = []
            for c in p.get("comments") or []:
                if isinstance(c, dict):
                    ca = (c.get("author") or {}).get("nickname") or ""
                    cmts.append({
                        "author": ca,
                        "is_staff": is_staff_name(ca) or bool(re.search(r"운영진|주최|데이콘입니다|데이커입니다|사무국|담당자|안내드립니다", c.get("content_text") or "")),
                        "time": c.get("createdAt"),
                        "text": c.get("content_text") or "",
                    })
                    for r in c.get("replies") or []:
                        if isinstance(r, dict):
                            ra = (r.get("author") or {}).get("nickname") or ""
                            cmts.append({
                                "author": ra,
                                "is_staff": is_staff_name(ra) or bool(re.search(r"운영진|주최|데이콘입니다|데이커입니다|사무국|담당자|안내드립니다", r.get("content_text") or "")),
                                "time": r.get("createdAt"),
                                "text": r.get("content_text") or "",
                            })
            out.append({
                "hackathon_id": h["id"],
                "hackathon_slug": h["slug"],
                "hackathon_title": h["title"],
                "post_id": p["id"],
                "title": title,
                "body": body,
                "author": au,
                "views": p.get("views") or 0,
                "created_at": p.get("createdAt"),
                "comments": cmts,
            })
    return out


def permutation_test_diff_means(a: list[float], b: list[float], n_iter: int = 10000, seed: int = 42) -> float:
    """Two-sided permutation test p-value for difference in means."""
    if not a or not b:
        return 1.0
    rng = random.Random(seed)
    obs = abs(sum(a) / len(a) - sum(b) / len(b))
    pool = list(a) + list(b)
    na = len(a)
    ge = 0
    for _ in range(n_iter):
        rng.shuffle(pool)
        diff = abs(sum(pool[:na]) / na - sum(pool[na:]) / (len(pool) - na))
        if diff >= obs - 1e-12:
            ge += 1
    return round(ge / n_iter, 4)


def median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 == 1 else (s[n // 2 - 1] + s[n // 2]) / 2.0


def main() -> None:
    hacks = load_json("daker_hackathons_full.json")
    daker_boards = load_json("daker_hackathons.json")
    dacon_comps = load_json("dacon_competitions.json")
    dacon_boards = [
        json.loads(l)
        for l in (DATA_DIR / "dacon_talkboard_posts.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    user_posts = clean_daker_user_posts(daker_boards)
    posts_by_h = defaultdict(list)
    for p in user_posts:
        posts_by_h[p["hackathon_id"]].append(p)

    # Patterns for Pre-flight + Evaluation/ELO issues
    preflight_sub_pat = re.compile(
        r"임시저장|교체|수정본|정정\s*요청|데모\s*(URL|링크)|접속\s*불가|터널|페이지\s*제한|분량|양식|부록|제출\s*완료|최종\s*제출|삭제\s*부탁|URL|팀\s*잠금|잠겼|제출\s*형식|반응형|유지\s*기간|호스팅",
        re.I,
    )
    eval_elo_pat = re.compile(
        r"ELO|상호\s*평가|블라인드|팀명.*노출|작성자.*노출|가린|노출도|투표\s*횟수|미참여|피드백|평가\s*과정|평가\s*방식|해명|객관적\s*근거|이용\s*기록|API\s*호출\s*기록|탈락",
        re.I,
    )

    # === H1: EVALUATION MODE vs FRICTION & SUBMISSION RATE (Control for closed vs published & type) ===
    h1_rows = []
    for h in hacks:
        if h.get("competitionType") not in ("development", "idea"):
            continue
        if (h.get("participantCount") or 0) < 50:
            continue
        modes = set(s.get("evaluationMode") for s in (h.get("stages") or []) if s.get("evaluationMode") and s.get("evaluationMode") != "none")
        has_elo_or_ai = ("elo" in modes) or ("ai_council" in modes)
        mode_grp = (
            "elo_or_ai_council" if has_elo_or_ai else ("upvote_only" if "upvote" in modes else "judge_only")
        )
        ps = posts_by_h[h["id"]]
        pf_cnt = sum(1 for p in ps if preflight_sub_pat.search(p["title"] + " " + p["body"]))
        ev_cnt = sum(1 for p in ps if eval_elo_pat.search(p["title"] + " " + p["body"]))
        comb_cnt = sum(1 for p in ps if preflight_sub_pat.search(p["title"] + " " + p["body"]) or eval_elo_pat.search(p["title"] + " " + p["body"]))
        part = h["participantCount"]
        sub = h["submissionCount"]
        draft = h.get("draftSubmissionCount") or 0
        h1_rows.append({
            "slug": h["slug"],
            "title": h["title"],
            "status": h["status"],
            "type": h["competitionType"],
            "maxTeamSize": h["maxTeamSize"],
            "modes": sorted(modes),
            "group": mode_grp,
            "part": part,
            "sub": sub,
            "draft": draft,
            "sub_rate_pct": round(sub / part * 100, 1),
            "draft_share_of_attempts_pct": round(draft / max(1, sub + draft) * 100, 1),
            "user_q_total": len(ps),
            "q_per_100_part": round(len(ps) / part * 100, 2),
            "preflight_q": pf_cnt,
            "eval_q": ev_cnt,
            "combined_pf_eval_q": comb_cnt,
            "pf_eval_per_100_part": round(comb_cnt / part * 100, 2),
        })

    # Also test closed-only dev/idea hackathons so ongoing status isn't a confounder!
    closed_rows = [r for r in h1_rows if r["status"] == "closed"]
    elo_ai_closed = [r for r in closed_rows if r["group"] == "elo_or_ai_council"]
    non_elo_closed = [r for r in closed_rows if r["group"] != "elo_or_ai_council"]

    h1_summary = {}
    for label, subset in [
        ("ALL_elo_or_ai", [r for r in h1_rows if r["group"] == "elo_or_ai_council"]),
        ("ALL_upvote_only", [r for r in h1_rows if r["group"] == "upvote_only"]),
        ("ALL_judge_only", [r for r in h1_rows if r["group"] == "judge_only"]),
        ("CLOSED_elo_or_ai", elo_ai_closed),
        ("CLOSED_non_elo (upvote+judge)", non_elo_closed),
    ]:
        tp = sum(r["part"] for r in subset)
        ts = sum(r["sub"] for r in subset)
        td = sum(r["draft"] for r in subset)
        tq = sum(r["user_q_total"] for r in subset)
        tc = sum(r["combined_pf_eval_q"] for r in subset)
        h1_summary[label] = {
            "n_hackathons": len(subset),
            "tot_part": tp,
            "tot_sub": ts,
            "tot_draft": td,
            "agg_sub_rate_pct": round(ts / max(1, tp) * 100, 1),
            "mean_sub_rate_pct": round(sum(r["sub_rate_pct"] for r in subset) / max(1, len(subset)), 1),
            "tot_user_q": tq,
            "q_per_100_part": round(tq / max(1, tp) * 100, 2),
            "tot_pf_eval_q": tc,
            "pf_eval_per_100_part": round(tc / max(1, tp) * 100, 2),
        }

    p_sub_closed = permutation_test_diff_means(
        [r["sub_rate_pct"] for r in elo_ai_closed],
        [r["sub_rate_pct"] for r in non_elo_closed],
    )
    p_q_closed = permutation_test_diff_means(
        [r["pf_eval_per_100_part"] for r in elo_ai_closed],
        [r["pf_eval_per_100_part"] for r in non_elo_closed],
    )

    # === H2: PREVENTABILITY TAXONOMY OF ALL PRE-FLIGHT + EVAL POSTS ===
    # Fine-grained sub-categories to see what EXACTLY an automated pre-flight + eval verifier would catch
    subcats = {
        "A_데모URL_호스팅_접속장애_제출형식": r"데모\s*(URL|링크)|웹\s*URL|접속\s*불가|터널|유지\s*기간|호스팅|반응형|네이티브|모바일|실행\s*결과|이용\s*기록",
        "B_제출후교체_임시저장_수정불가": r"임시저장|교체|수정본|정정\s*요청|수정.*가능|삭제\s*부탁|제출\s*완료.*수정|재제출",
        "C_문서양식_분량제한_부록해석": r"페이지\s*제한|분량|부록|양식|hwp|pdf|폰트|표지",
        "D_블라인드위반_팀명개인정보노출": r"블라인드|팀명.*노출|작성자.*노출|가린\s*상태|익명",
        "E_제출시_팀잠금_팀병합충돌": r"팀\s*잠금|잠겼|팀\s*생성|팀\s*병합|팀원\s*합류|팀빌딩",
        "F_ELO_AI심사규칙_공정성_피드백부재": r"ELO|상호\s*평가|노출도|투표\s*횟수|미참여|피드백|평가\s*과정|평가\s*방식|해명|객관적\s*근거|API\s*호출\s*기록|탈락한거",
    }
    subcat_posts = defaultdict(list)
    matched_any_ids = set()
    for p in user_posts:
        txt = p["title"] + "\n" + p["body"]
        for k, pat in subcats.items():
            if re.search(pat, txt, re.I):
                subcat_posts[k].append(p)
                matched_any_ids.add(p["post_id"])

    h2_breakdown = {
        k: {
            "count": len(ps),
            "pct_of_all_255": round(len(ps) / len(user_posts) * 100, 1),
            "median_views": median([p["views"] for p in ps]),
            "total_views": sum(p["views"] for p in ps),
            "sample_titles": [f"[{p['hackathon_title'][:18]}] v={p['views']} | {p['title']}" for p in sorted(ps, key=lambda x: -x["views"])[:5]],
        }
        for k, ps in sorted(subcat_posts.items())
    }

    # === H4: VIEW IMPACT & UNRESOLVED / HOST-DELAY ON TARGET POSTS VS OTHER POSTS ===
    target_posts = [p for p in user_posts if p["post_id"] in matched_any_ids]
    other_posts = [p for p in user_posts if p["post_id"] not in matched_any_ids]
    p_views = permutation_test_diff_means(
        [float(p["views"]) for p in target_posts],
        [float(p["views"]) for p in other_posts],
    )
    target_no_staff = sum(1 for p in target_posts if not any(c["is_staff"] for c in p["comments"]))
    other_no_staff = sum(1 for p in other_posts if not any(c["is_staff"] for c in p["comments"]))

    # === H5: DACON (LEGACY CSV/CODE) vs DAKER (AGENT/DEMO/ELO) SHIFT ===
    # Compare Dacon clean user Q&A (from dacon_talkboard_posts.jsonl) vs Daker user posts (255)
    dacon_user_posts = []
    for b in dacon_boards:
        for p in b.get("posts", []):
            au = p.get("author_name") or ""
            title = p.get("title") or ""
            body = p.get("body_text") or ""
            if p.get("is_top") or is_staff_name(au):
                continue
            if title.startswith("요약:") or re.search(r"수상자\s*인터뷰|수상소감|2차\s*평가\s*제출|\[AWARDS", title, re.I):
                continue
            if re.search(r"팀원|팀\s*모집|팀\s*구합|팀구해|합류|구인", title) and not re.search(r"문의|질문|오류|에러", title):
                continue
            dacon_user_posts.append({"title": title, "body": body})

    shift_metrics = {}
    for plat_name, plist in [("Dacon_legacy_talkboard", dacon_user_posts), ("Daker_new_hackathon", user_posts)]:
        n = len(plist)
        demo_url = sum(1 for p in plist if re.search(r"데모|URL|웹\s*서비스|호스팅|터널|배포|반응형|프론트", p["title"] + " " + p["body"], re.I))
        elo_blind = sum(1 for p in plist if re.search(r"ELO|상호\s*평가|블라인드|투표", p["title"] + " " + p["body"], re.I))
        temp_lock = sum(1 for p in plist if re.search(r"임시저장|팀\s*잠금|잠겼|교체|수정본", p["title"] + " " + p["body"], re.I))
        docker_csv = sum(1 for p in plist if re.search(r"docker|도커|패키지|런타임|GPU|메모리|csv|추론\s*시간|timeout|private\s*score|public\s*score", p["title"] + " " + p["body"], re.I))
        shift_metrics[plat_name] = {
            "n_posts": n,
            "demo_url_hosting_pct": round(demo_url / max(1, n) * 100, 1),
            "elo_blind_voting_pct": round(elo_blind / max(1, n) * 100, 1),
            "temp_save_lock_replace_pct": round(temp_lock / max(1, n) * 100, 1),
            "legacy_docker_csv_score_pct": round(docker_csv / max(1, n) * 100, 1),
        }

    out = {
        "H1_eval_mode_impact": {
            "summary": h1_summary,
            "closed_only_perm_p_sub_rate": p_sub_closed,
            "closed_only_perm_p_pf_eval_q_per_100": p_q_closed,
            "per_hackathon": h1_rows,
        },
        "H2_preventability_breakdown": {
            "total_daker_user_posts": len(user_posts),
            "union_target_posts": len(target_posts),
            "union_pct_of_all_daker_user_posts": round(len(target_posts) / len(user_posts) * 100, 1),
            "subcategories": h2_breakdown,
        },
        "H4_impact_views_and_unresolved": {
            "target_n": len(target_posts),
            "target_median_views": median([p["views"] for p in target_posts]),
            "target_mean_views": round(sum(p["views"] for p in target_posts) / len(target_posts), 1),
            "target_no_staff_reply_pct": round(target_no_staff / len(target_posts) * 100, 1),
            "other_n": len(other_posts),
            "other_median_views": median([p["views"] for p in other_posts]),
            "other_mean_views": round(sum(p["views"] for p in other_posts) / len(other_posts), 1),
            "other_no_staff_reply_pct": round(other_no_staff / len(other_posts) * 100, 1),
            "views_diff_perm_p": p_views,
        },
        "H5_dacon_to_daker_paradigm_shift": shift_metrics,
    }
    (DATA_DIR / "hypothesis_verification.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
