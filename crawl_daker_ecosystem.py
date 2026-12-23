"""Crawl Daker.ai ecosystem data: raids (Basecamp), adventurers, hackathons, showcases, learning, and community."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
from typing import Any

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
DATA_DIR = Path(__file__).resolve().parent / "data"


def fetch_json(url: str, retries: int = 3, timeout: int = 25) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", "ignore"))
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code in (400, 401, 403, 404):
                raise
            time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def crawl_all_raids(workers: int = 6) -> dict[str, Any]:
    facets = fetch_json("https://daker.ai/api/raids/facets")
    keywords = fetch_json("https://daker.ai/api/raids/keywords")
    first = fetch_json("https://daker.ai/api/raids/list?page=1&pageSize=100")
    total = first["total"]
    page_size = first["pageSize"]
    total_pages = (total + page_size - 1) // page_size

    pages: dict[int, list[dict[str, Any]]] = {1: first["items"]}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                fetch_json, f"https://daker.ai/api/raids/list?page={p}&pageSize={page_size}"
            ): p
            for p in range(2, total_pages + 1)
        }
        for fut in as_completed(futs):
            p = futs[fut]
            pages[p] = fut.result()["items"]

    items: list[dict[str, Any]] = []
    for p in range(1, total_pages + 1):
        items.extend(pages[p])

    return {
        "facets": facets,
        "keywords": keywords,
        "total_reported": total,
        "items_fetched": len(items),
        "items": items,
    }


def crawl_hackathons_full(workers: int = 6) -> list[dict[str, Any]]:
    public_list = fetch_json("https://daker.ai/api/hackathons/public-list")
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(fetch_json, f"https://daker.ai/api/hackathons/{h['slug']}"): h["slug"]
            for h in public_list
        }
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda x: x.get("participantCount") or 0, reverse=True)
    return results


def crawl_community_posts(workers: int = 6) -> dict[str, Any]:
    first = fetch_json("https://daker.ai/api/community/posts?sort=latest&limit=100&offset=0")
    total = first["total"]
    offsets = list(range(100, total, 100))
    chunks: dict[int, list[dict[str, Any]]] = {0: first["posts"]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {
            pool.submit(
                fetch_json,
                f"https://daker.ai/api/community/posts?sort=latest&limit=100&offset={off}",
            ): off
            for off in offsets
        }
        for fut in as_completed(futs):
            off = futs[fut]
            chunks[off] = fut.result()["posts"]

    posts: list[dict[str, Any]] = []
    for off in sorted(chunks):
        posts.extend(chunks[off])

    return {"total_reported": total, "posts_fetched": len(posts), "posts": posts}


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    platform_stats = fetch_json("https://daker.ai/api/platform-stats")
    (DATA_DIR / "daker_platform_stats.json").write_text(
        json.dumps(platform_stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("platform_stats:", platform_stats["trackRecord"])

    raids = crawl_all_raids()
    (DATA_DIR / "daker_raids.json").write_text(
        json.dumps(raids, ensure_ascii=False), encoding="utf-8"
    )
    print(f"raids: reported={raids['total_reported']}, fetched={raids['items_fetched']}")

    adventurers = fetch_json("https://daker.ai/api/adventurers?limit=1000")
    (DATA_DIR / "daker_adventurers.json").write_text(
        json.dumps(adventurers, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"adventurers: total={adventurers.get('total')}, fetched={len(adventurers.get('adventurers', []))}")

    hackathons = crawl_hackathons_full()
    (DATA_DIR / "daker_hackathons_full.json").write_text(
        json.dumps(hackathons, ensure_ascii=False), encoding="utf-8"
    )
    print(f"hackathons_full: fetched={len(hackathons)}")

    showcases = fetch_json("https://daker.ai/api/showcases?limit=100")
    (DATA_DIR / "daker_showcases.json").write_text(
        json.dumps(showcases, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"showcases: total={showcases.get('total')}")

    learning = fetch_json("https://daker.ai/api/learning/tracks?limit=100")
    (DATA_DIR / "daker_learning.json").write_text(
        json.dumps(learning, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"learning tracks: fetched={len(learning)}")

    community = crawl_community_posts()
    (DATA_DIR / "daker_community_posts.json").write_text(
        json.dumps(community, ensure_ascii=False), encoding="utf-8"
    )
    print(f"community posts: reported={community['total_reported']}, fetched={community['posts_fetched']}")


if __name__ == "__main__":
    main()
