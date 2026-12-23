"""Comprehensive strategic data analysis across Daker & Dacon datasets.

Evaluates:
1. Team Recruitment (Basecamp / Adventurers / Boards / Community) reality vs Private teams
2. Alternative Hackathon Themes (Q&A+Notice Linter/HITL Copilot, Participation->Submission Drop-off,
   Community/Showcase Activation) on concrete volume, pain severity, and feasibility.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re

DATA_DIR = Path(__file__).resolve().parent / "data"


def load_json(name: str):
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def analyze_team_recruitment(raids: list[dict], adv: list[dict], comm: list[dict], dacon_boards: list[dict]) -> dict:
    total = len(raids)
    priv = [r for r in raids if r.get("isPrivate")]
    pub = [r for r in raids if not r.get("isPrivate")]

    # Note: Basecamp "completed" includes auto-closed teams when hackathon closes!
    completed = [r for r in raids if r.get("status") == "completed"]
    recruiting = [r for r in raids if r.get("status") == "recruiting"]

    # Within public raids (n=778), separate 1-person solo entries vs multi-person (maxMembers >= 2)
    pub_solo_max1 = [r for r in pub if (r.get("maxMembers") or 1) == 1]
    pub_m2 = [r for r in pub if (r.get("maxMembers") or 1) >= 2]

    # Strict open-recruitment text pattern (excluding explicit "모집하지 않습니다" / "개인 참가")
    pos_pat = re.compile(
        r"모집|구합|구해|구인|찾습니다|찾고\s*있|모십니다|지원\s*부탁|지원해|합류|함께\s*할|같이\s*할|하실\s*분|오픈채팅|오픈카톡|연락\s*주|팀원\s*구|팀\s*구|동료.*구",
        re.I,
    )
    neg_pat = re.compile(r"모집하지\s*않|개인\s*참가", re.I)

    explicit_recruit = []
    silent_m2_cur1 = []
    silent_m2_cur2p = []
    for r in pub_m2:
        slot_txt = " ".join((s.get("roleDescription") or "") for s in (r.get("slots") or []))
        txt = f"{r.get('title') or ''}\n{r.get('description') or ''}\n{r.get('goals') or ''}\n{slot_txt}"
        if pos_pat.search(txt) and not neg_pat.search(txt):
            explicit_recruit.append(r)
        elif (r.get("currentMembers") or 1) == 1:
            silent_m2_cur1.append(r)
        else:
            silent_m2_cur2p.append(r)

    # Success metrics for explicit_recruit vs broader public recruitment pool (explicit + silent_m2_cur1)
    exp_success = [r for r in explicit_recruit if (r.get("currentMembers") or 1) >= 2]
    exp_full = [r for r in explicit_recruit if (r.get("currentMembers") or 1) >= (r.get("maxMembers") or 99)]
    exp_fail = [r for r in explicit_recruit if (r.get("currentMembers") or 1) == 1]

    broad_open_attempt = explicit_recruit + silent_m2_cur1
    broad_success = [r for r in broad_open_attempt if (r.get("currentMembers") or 1) >= 2]

    # Persona split inside open recruitment attempts (explicit + silent_m2_cur1) + Adventurers
    award_pat = re.compile(r"수상|우승|대상|입상|최상|실력|시니어|전문가|경력|SCPC|올림피아드|본선|경험\s*있는")
    beginner_pat = re.compile(r"초보|입문|처음|비전공|전환|전직|부트캠프|취준|공부|배우|연습|찍먹|직장인")

    adv_award = sum(1 for a in adv if award_pat.search(a.get("bio") or ""))
    adv_beg = sum(1 for a in adv if beginner_pat.search(a.get("bio") or ""))

    # Daker community "팀원 모집해요" & Dacon talkboard team posts
    comm_recruit_dir = [p for p in comm if p.get("directorySlug") == "recruit-members"]
    comm_recruit_with_cmt = [p for p in comm_recruit_dir if (p.get("commentCount") or 0) > 0]

    board_team_pat = re.compile(r"팀원|팀\s*모집|팀\s*구합|팀구해|합류|팀원\s*구|병합\s*하실|구인|팀빌딩|팀\s*구함", re.I)
    dacon_recruit_posts = []
    for b in dacon_boards:
        for p in b.get("posts", []):
            t = p.get("title") or ""
            if board_team_pat.search(t) and not re.search(r"문의|질문|오류|에러|공지|안내|요약:|팀빌딩이\s*잘|병합을\s*하고", t):
                dacon_recruit_posts.append(p)
    dacon_recruit_with_reply = [p for p in dacon_recruit_posts if (p.get("reply_cnt") or 0) > 0]

    return {
        "total_raids": total,
        "status_counts": dict(Counter(r.get("status") for r in raids)),
        "completed_is_mostly_auto_closed": {
            "completed_total": len(completed),
            "completed_in_closed_hackathons": sum(1 for r in completed if r.get("hackathonStatus") == "closed"),
            "completed_still_1_member": sum(1 for r in completed if (r.get("currentMembers") or 1) == 1),
            "completed_max2p_but_1_member_failed": sum(
                1 for r in completed if (r.get("maxMembers") or 1) >= 2 and (r.get("currentMembers") or 1) == 1
            ),
        },
        "private_vs_public": {
            "private_count": len(priv),
            "private_pct": round(len(priv) / total * 100, 1),
            "private_m2_count": sum(1 for r in priv if (r.get("maxMembers") or 1) >= 2),
            "private_m2_formed_2p": sum(
                1 for r in priv if (r.get("maxMembers") or 1) >= 2 and (r.get("currentMembers") or 1) >= 2
            ),
            "public_count": len(pub),
            "public_pct": round(len(pub) / total * 100, 1),
            "public_solo_max1": len(pub_solo_max1),
            "public_m2_total": len(pub_m2),
        },
        "public_m2_segmentation": {
            "explicit_recruit_posts": len(explicit_recruit),
            "explicit_recruit_pct_of_all_raids": round(len(explicit_recruit) / total * 100, 2),
            "explicit_success_2p": len(exp_success),
            "explicit_success_pct": round(len(exp_success) / max(1, len(explicit_recruit)) * 100, 1),
            "explicit_full_100pct": len(exp_full),
            "explicit_fail_1_member": len(exp_fail),
            "silent_m2_cur1_likely_failed_recruit": len(silent_m2_cur1),
            "broad_open_attempt_total": len(broad_open_attempt),
            "broad_open_attempt_pct_of_all_raids": round(len(broad_open_attempt) / total * 100, 2),
            "broad_open_success_pct": round(len(broad_success) / max(1, len(broad_open_attempt)) * 100, 1),
            "silent_m2_cur2p_mostly_preformed_public": len(silent_m2_cur2p),
            "applicationCount_gt0_across_all_raids": sum(1 for r in raids if (r.get("applicationCount") or 0) > 0),
        },
        "other_channels": {
            "adventurers_pool_total": len(adv),
            "adventurers_award_bio": adv_award,
            "adventurers_beginner_bio": adv_beg,
            "community_recruit_dir_posts": len(comm_recruit_dir),
            "community_recruit_dir_with_comments": len(comm_recruit_with_cmt),
            "dacon_board_recruit_posts": len(dacon_recruit_posts),
            "dacon_board_recruit_with_replies": len(dacon_recruit_with_reply),
        },
    }


def analyze_other_opportunities(hacks: list[dict], raids: list[dict], comm: list[dict], showcases: dict, learning: list[dict], deep: dict) -> dict:
    # 1. Participation -> Team -> Submission Funnel on Daker Hackathons
    # Exclude algorithm-only or non-basecamp prompt comps when measuring team formation, but show overall too
    dev_idea_hacks = [h for h in hacks if h.get("competitionType") in ("development", "idea")]
    tot_part_di = sum(h.get("participantCount") or 0 for h in dev_idea_hacks)
    tot_sub_di = sum(h.get("submissionCount") or 0 for h in dev_idea_hacks)
    tot_draft_di = sum(h.get("draftSubmissionCount") or 0 for h in dev_idea_hacks)

    # Community & UGC health
    bot_posts = sum(1 for p in comm if ((p.get("author") or {}).get("nickname") in ("도비콘", "DACONIO", "DACON.JE")))
    user_posts = len(comm) - bot_posts
    posts_with_cmts = sum(1 for p in comm if (p.get("commentCount") or 0) > 0)

    # Q&A / Operations pain from deep_analysis.json
    qa = deep["qa_report"]
    contra = deep["contradictions"]

    return {
        "qa_and_operations_hitl": {
            "clean_qa_total": qa["clean_qa_total"],
            "unanswered_or_peer_only": qa["unanswered"] + qa["answered_by_peer_only"],
            "unanswered_or_peer_only_pct": round((qa["unanswered"] + qa["answered_by_peer_only"]) / qa["clean_qa_total"] * 100, 1),
            "intra_comp_duplicate_pairs": qa["intra_comp_duplicate_pairs_count"],
            "notice_update_after_reply_cases": qa["notice_update_after_reply_count"],
            "routing_counts": qa["routing_counts"],
            "dacon_post_launch_rule_edits": contra["post_launch_edits"],
            "auto_detected_mismatches": contra["mismatch_counts"],
        },
        "hackathon_submission_funnel": {
            "dev_idea_hackathons_count": len(dev_idea_hacks),
            "total_participants": tot_part_di,
            "total_submissions": tot_sub_di,
            "total_draft_only": tot_draft_di,
            "submission_per_participant_pct": round(tot_sub_di / max(1, tot_part_di) * 100, 1),
            "human_in_the_loop_current": {
                "participants": next(h["participantCount"] for h in hacks if h["slug"] == "dacon-human-in-the-loop-2026"),
                "submissions": next(h["submissionCount"] for h in hacks if h["slug"] == "dacon-human-in-the-loop-2026"),
                "drafts": next(h.get("draftSubmissionCount", 0) for h in hacks if h["slug"] == "dacon-human-in-the-loop-2026"),
            },
        },
        "community_and_showcase_ugc": {
            "community_total_posts": len(comm),
            "official_bot_posts": bot_posts,
            "official_bot_pct": round(bot_posts / len(comm) * 100, 1),
            "real_user_posts": user_posts,
            "real_user_pct": round(user_posts / len(comm) * 100, 1),
            "posts_with_comments": posts_with_cmts,
            "posts_with_comments_pct": round(posts_with_cmts / len(comm) * 100, 1),
            "showcases_total": showcases.get("total", 0),
            "learning_tracks_total": len(learning),
            "learning_tracks_by_top_admin": Counter(t.get("createdBy") for t in learning).most_common(1)[0][1],
        },
    }


def main() -> None:
    raids = load_json("daker_raids.json")["items"]
    adv = load_json("daker_adventurers.json")["adventurers"]
    hacks = load_json("daker_hackathons_full.json")
    comm = load_json("daker_community_posts.json")["posts"]
    showcases = load_json("daker_showcases.json")
    learning = load_json("daker_learning.json")
    deep = load_json("deep_analysis.json")
    dacon_boards = [
        json.loads(line)
        for line in (DATA_DIR / "dacon_talkboard_posts.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    summary = {
        "team_recruitment": analyze_team_recruitment(raids, adv, comm, dacon_boards),
        "other_opportunities": analyze_other_opportunities(hacks, raids, comm, showcases, learning, deep),
    }
    (DATA_DIR / "strategy_comparison.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
