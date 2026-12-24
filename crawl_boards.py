"""Crawler for Daker.ai hackathons and Dacon.io competitions + Q&A boards.

Fetches full competition announcements (rules, schedules, evaluation criteria, etc.),
pinned notices, board/talkboard posts, and replies/comments using public JSON APIs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from html import unescape
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
from typing import Any

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DATA_DIR = Path(__file__).resolve().parent / "data"
TAG_RE = re.compile(r"<[^>]+>")
WS_RE = re.compile(r"[ \t\r\f\v]+")
NL_RE = re.compile(r"\n{3,}")


def html_to_text(raw: str | None) -> str:
    """Convert HTML snippet to normalized plain text."""
    if not raw:
        return ""
    text = re.sub(r"</(p|div|li|tr|h[1-6]|blockquote)>", "\n", raw, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = TAG_RE.sub("", text)
    text = unescape(text)
    lines = [WS_RE.sub(" ", line).strip() for line in text.splitlines()]
    return NL_RE.sub("\n\n", "\n".join(lines)).strip()


def fetch_json(url: str, retries: int = 3, timeout: int = 20) -> Any:
    """Fetch JSON from URL with simple exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", "ignore"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 404):
                raise
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def crawl_daker_hackathon(item: dict[str, Any]) -> dict[str, Any]:
    """Fetch full detail, posts, and comments for one Daker hackathon."""
    slug = item["slug"]
    hid = item["id"]
    detail = fetch_json(f"https://daker.ai/api/hackathons/{slug}")
    posts_resp = fetch_json(f"https://daker.ai/api/hackathons/{hid}/posts")
    posts = posts_resp.get("posts", []) if isinstance(posts_resp, dict) else posts_resp

    enriched_posts: list[dict[str, Any]] = []
    for post in posts:
        pid = post["id"]
        comments: list[dict[str, Any]] = []
        if post.get("commentCount", 0) > 0:
            try:
                comments = fetch_json(
                    f"https://daker.ai/api/hackathons/{hid}/posts/{pid}/comments"
                )
            except Exception as exc:  # noqa: BLE001
                comments = [{"error": str(exc)}]
        enriched_posts.append(
            {
                **post,
                "content_text": html_to_text(post.get("content")),
                "comments": [
                    {**c, "content_text": html_to_text(c.get("content"))}
                    if isinstance(c, dict)
                    else c
                    for c in comments
                ],
            }
        )

    announcement_fields = (
        "tagline",
        "description",
        "eligibility",
        "rules",
        "evaluationCriteria",
        "schedule",
        "prizeDescription",
        "dataDescription",
        "consentTerms",
    )
    announcement_text = {
        k: html_to_text(detail.get(k)) if isinstance(detail.get(k), str) else detail.get(k)
        for k in announcement_fields
    }
    return {
        "source": "daker",
        "id": hid,
        "slug": slug,
        "title": detail.get("title"),
        "status": detail.get("status"),
        "organizerName": detail.get("organizerName"),
        "hackathonType": detail.get("hackathonType"),
        "competitionType": detail.get("competitionType"),
        "registrationStartDate": detail.get("registrationStartDate"),
        "registrationDeadline": detail.get("registrationDeadline"),
        "competitionStartDate": detail.get("competitionStartDate"),
        "competitionEndDate": detail.get("competitionEndDate"),
        "participantCount": detail.get("participantCount"),
        "submissionCount": detail.get("submissionCount"),
        "minTeamSize": detail.get("minTeamSize"),
        "maxTeamSize": detail.get("maxTeamSize"),
        "announcement": announcement_text,
        "stages": detail.get("stages"),
        "counts": posts_resp.get("counts") if isinstance(posts_resp, dict) else None,
        "posts": enriched_posts,
    }


def crawl_daker(out_path: Path, workers: int = 6) -> list[dict[str, Any]]:
    """Crawl all public hackathons on daker.ai."""
    public_list = fetch_json("https://daker.ai/api/hackathons/public-list")
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(crawl_daker_hackathon, item): item["slug"] for item in public_list}
        for fut in as_completed(futures):
            slug = futures[fut]
            try:
                results.append(fut.result())
            except Exception as exc:  # noqa: BLE001
                print(f"[daker] error {slug}: {exc}")
    results.sort(key=lambda x: x.get("participantCount") or 0, reverse=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def fetch_dacon_post_detail_and_replies(post: dict[str, Any]) -> dict[str, Any]:
    """Fetch full post body and replies for one Dacon talkboard post."""
    tb_id = post.get("tb_id") or post.get("post_id")
    detail_data: dict[str, Any] = {}
    try:
        detail_resp = fetch_json(
            f"https://newapi.dacon.io/talkboard/v1?tb_id={tb_id}&version=2"
        )
        raw_d = detail_resp.get("data")
        if isinstance(raw_d, list) and raw_d:
            detail_data = raw_d[0]
        elif isinstance(raw_d, dict):
            detail_data = raw_d
    except Exception:  # noqa: BLE001
        detail_data = {}

    replies: list[dict[str, Any]] = []
    if (post.get("reply_cnt") or 0) > 0:
        try:
            rep_resp = fetch_json(
                f"https://newapi.dacon.io/reply?type=talkboard&content_id={tb_id}"
            )
            replies = rep_resp.get("data") or []
        except Exception as exc:  # noqa: BLE001
            replies = [{"error": str(exc)}]

    body_html = (
        detail_data.get("html_content")
        or detail_data.get("description")
        or post.get("html_content")
        or post.get("description")
        or ""
    )
    return {
        "tb_id": tb_id,
        "title": detail_data.get("title") or post.get("title"),
        "author_id": post.get("id"),
        "author_name": post.get("name"),
        "create_time": post.get("create_time"),
        "reply_cnt": post.get("reply_cnt", 0),
        "view_cnt": post.get("view_cnt", 0),
        "vote_cnt": post.get("vote_cnt", 0),
        "is_top": post.get("is_top", 0),
        "top_type": post.get("top_type"),
        "body_html": body_html,
        "body_text": html_to_text(body_html),
        "replies": [
            {
                "reply_id": r.get("reply_id"),
                "parent_id": r.get("parent_id"),
                "user_id": r.get("user_id"),
                "name": r.get("name"),
                "c_time": r.get("c_time"),
                "body_text": html_to_text(r.get("description") or r.get("html_content")),
            }
            if isinstance(r, dict) and "error" not in r
            else r
            for r in replies
        ],
    }


def crawl_dacon_competition_talkboard(
    comp: dict[str, Any], max_pages: int = 30, post_workers: int = 6
) -> dict[str, Any]:
    """Fetch pinned notices + paginated talkboard posts and replies for one Dacon competition."""
    cpt_id = comp["cpt_id"]
    top_posts: list[dict[str, Any]] = []
    try:
        top_resp = fetch_json(f"https://newapi.dacon.io/talkboard/top?cpt_id={cpt_id}")
        top_posts = top_resp.get("data") or []
    except Exception:  # noqa: BLE001
        top_posts = []

    list_posts: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for p in top_posts:
        tid = p.get("tb_id") or p.get("post_id")
        if tid:
            seen_ids.add(tid)

    for page in range(1, max_pages + 1):
        url = (
            "https://newapi.dacon.io/talkboard/v3/list"
            f"?personal_type=pub&page={page}&data_type=recent&cpt_id={cpt_id}&keyword=&search="
        )
        resp = fetch_json(url)
        rows = resp.get("data") or []
        if not rows:
            break
        for row in rows:
            tid = row.get("tb_id") or row.get("post_id")
            if tid and tid not in seen_ids:
                seen_ids.add(tid)
                list_posts.append(row)
        if len(rows) < 10:
            break

    all_raw = top_posts + list_posts
    enriched: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=post_workers) as pool:
        futs = [pool.submit(fetch_dacon_post_detail_and_replies, p) for p in all_raw]
        for fut in as_completed(futs):
            enriched.append(fut.result())

    enriched.sort(key=lambda x: str(x.get("create_time") or ""), reverse=True)
    return {
        "source": "dacon",
        "cpt_id": cpt_id,
        "name": comp.get("name"),
        "period_start": comp.get("period_start"),
        "period_end": comp.get("period_end"),
        "post_count": len(enriched),
        "posts": enriched,
    }


def extract_dacon_announcement(comp: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized announcement fields and modification timestamps from Dacon comp item."""
    return {
        "cpt_id": comp.get("cpt_id"),
        "name": comp.get("name"),
        "is_official": comp.get("is_official"),
        "competition_type": comp.get("competition_type"),
        "period_start": comp.get("period_start"),
        "period_end": comp.get("period_end"),
        "submission_start": comp.get("submission_start"),
        "submission_end": comp.get("submission_end"),
        "merge_deadline": comp.get("merge_deadline"),
        "participants": comp.get("participants"),
        "max_team_member": comp.get("max_team_member"),
        "max_file_per_day": comp.get("max_file_per_day"),
        "max_submit_count": comp.get("max_submit_count"),
        "num_final_sub": comp.get("num_final_sub"),
        "submission_type": comp.get("submission_type"),
        "upload_file_extension": comp.get("upload_file_extension"),
        "upload_filesize_limit": comp.get("upload_filesize_limit"),
        "host": comp.get("host"),
        "sponsor": comp.get("sponsor"),
        "m_times": {
            "description_m_time": comp.get("description_m_time"),
            "rule_m_time": comp.get("rule_m_time"),
            "evaluation_rule_m_time": comp.get("evaluation_rule_m_time"),
            "agreement_m_time": comp.get("agreement_m_time"),
            "schedule_m_time": comp.get("schedule_m_time"),
            "prize_text_m_time": comp.get("prize_text_m_time"),
            "data_explain_m_time": comp.get("data_explain_m_time"),
        },
        "announcement": {
            "description": html_to_text(comp.get("description")),
            "rule": html_to_text(comp.get("rule")),
            "evaluation_rule": html_to_text(comp.get("evaluation_rule")),
            "evaluation_standard": comp.get("evaluation_standard"),
            "ranking_standard": comp.get("ranking_standard"),
            "same_score_standard": comp.get("same_score_standard"),
            "schedule": html_to_text(comp.get("schedule")),
            "prize_text": html_to_text(comp.get("prize_text")),
            "data_explain": html_to_text(comp.get("data_explain")),
            "agreement": html_to_text(comp.get("agreement")),
        },
    }


def crawl_dacon(
    comp_out_path: Path,
    posts_out_path: Path,
    dacon_limit: int = 35,
    max_pages: int = 25,
) -> tuple[int, int]:
    """Crawl Dacon competition metadata/announcements + recent N competitions' talkboards."""
    official = fetch_json("https://newapi.dacon.io/competition/list?is_official=1").get("data", [])
    non_official = fetch_json("https://newapi.dacon.io/competition/list?is_official=0").get("data", [])
    all_comps = official + non_official
    announcements = [extract_dacon_announcement(c) for c in all_comps]
    comp_out_path.write_text(json.dumps(announcements, ensure_ascii=False, indent=2), encoding="utf-8")

    # Sort official competitions newest first by period_end / cpt_id
    target_comps = sorted(
        official,
        key=lambda x: (str(x.get("period_end") or ""), int(x.get("cpt_id") or 0)),
        reverse=True,
    )[:dacon_limit]

    already_done: set[int] = set()
    if posts_out_path.exists():
        for line in posts_out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                already_done.add(json.loads(line)["cpt_id"])

    total_posts = 0
    with posts_out_path.open("a", encoding="utf-8") as fh:
        for idx, comp in enumerate(target_comps, 1):
            cid = comp["cpt_id"]
            if cid in already_done:
                continue
            res = crawl_dacon_competition_talkboard(comp, max_pages=max_pages)
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
            fh.flush()
            total_posts += res["post_count"]
            print(f"[dacon {idx}/{len(target_comps)}] cpt_id={cid} posts={res['post_count']} ({comp.get('name','')[:35]})")

    return len(all_comps), total_posts


def main() -> None:
    parser = argparse.ArgumentParser(description="Crawl Daker and Dacon competition boards.")
    parser.add_argument("--dacon-limit", type=int, default=35, help="Number of recent Dacon official competitions to crawl")
    parser.add_argument("--dacon-max-pages", type=int, default=25, help="Max talkboard pages per Dacon competition")
    parser.add_argument("--skip-daker", action="store_true")
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_daker:
        daker_res = crawl_daker(DATA_DIR / "daker_hackathons.json")
        daker_posts = sum(len(h.get("posts", [])) for h in daker_res)
        print(f"[daker] done: {len(daker_res)} hackathons, {daker_posts} posts")

    comp_cnt, post_cnt = crawl_dacon(
        DATA_DIR / "dacon_competitions.json",
        DATA_DIR / "dacon_talkboard_posts.jsonl",
        dacon_limit=args.dacon_limit,
        max_pages=args.dacon_max_pages,
    )
    print(f"[dacon] done: {comp_cnt} total announcements saved, {post_cnt} new talkboard posts crawled")


if __name__ == "__main__":
    main()
