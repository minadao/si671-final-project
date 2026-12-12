from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
import time

import requests

# Same tokenizer and thresholds as preprocess.py, so the stopping rule here
# matches what preprocessing will actually keep.
from common import extract_ordered_tokens, MAX_POSTS_PER_USER, MIN_TOKENS

INSTANCES = {
    "comm_A": "https://fosstodon.org", # tech 
    "comm_B": "https://universeodon.com", # general interest
    "comm_C": "https://dice.camp", # tabletop RPGs
    "comm_D": "https://wandering.shop", # science fiction/
}


def fetch_until_target(
    base_url, min_raw=15000, target_usable=2200, max_raw=60000, delay=1.0
):
    posts = []
    usable_seqs = set()
    user_counts = Counter()
    max_id = None
    endpoint = f"{base_url}/api/v1/timelines/public"

    while len(posts) < max_raw:
        if len(posts) >= min_raw and len(usable_seqs) >= target_usable:
            break

        params = {"local": "true", "limit": 40}
        if max_id:
            params["max_id"] = max_id

        try:
            resp = requests.get(endpoint, params=params, timeout=15)
        except (requests.ConnectionError, requests.Timeout):
            time.sleep(10)
            continue

        if resp.status_code == 429:
            time.sleep(int(resp.headers.get("Retry-After", 60)))
            continue
        if resp.status_code != 200:
            print(f"  {base_url}: HTTP {resp.status_code}, stopping with {len(posts)}")
            break

        batch = resp.json()
        if not batch:
            break

        posts.extend(batch)
        for p in batch:
            if p.get("reblog") is not None:
                continue
            acct = p["account"]["id"]
            user_counts[acct] += 1
            # Same rules as preprocess.py: English only, skip heavy posters
            if p.get("language") == "en" and user_counts[acct] <= MAX_POSTS_PER_USER:
                seq = extract_ordered_tokens(p.get("content", ""))
                if len(seq) >= MIN_TOKENS:
                    usable_seqs.add(tuple(seq))

        max_id = batch[-1]["id"]
        if len(posts) % 2000 < 40:
            print(f"  {base_url}: {len(posts)} raw | ~{len(usable_seqs)} usable")
        time.sleep(delay)

    return posts


def fetch_all():
    os.makedirs("data/raw", exist_ok=True)
    for label, url in INSTANCES.items():
        print(f"\n=== {label}: {url} ===")
        posts = fetch_until_target(url)
        with open(f"data/raw/{label}.json", "w", encoding="utf-8") as f:
            json.dump(posts, f)
        print(f"Saved {len(posts)} posts to data/raw/{label}.json")


if __name__ == "__main__":
    fetch_all()
