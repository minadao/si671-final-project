from collections import Counter
import glob
import json
import os

import pandas as pd

from common import MAX_POSTS_PER_USER, MIN_TOKENS, extract_ordered_tokens

RAW_GLOB = "data/raw/*.json"
OUT_DIR = "data/processed"
OUT_PATH = os.path.join(OUT_DIR, "sequences.json")

MIN_PER_COMMUNITY = 2000  # per proposal; only warns if not met
RANDOM_STATE = 671


def print_stage_report(stats):
    """
    Prints a per-community funnel showing where posts are dropped.
    '"""
    stages = [
        ("raw", "Raw posts"),
        ("reblog", "- reposts"),
        ("non_en", "- non-English (skipped)"),
        ("bot", f"- over per-user cap (>{MAX_POSTS_PER_USER}/user)"),
        ("few_tokens", f"- fewer than {MIN_TOKENS} hashtags/emojis"),
        ("duplicate", "- duplicate sequences"),
        ("kept", "= Posts we kept"),
    ]
    comms = list(stats.keys())
    label_w = max(len(label) for _, label in stages) + 2
    col_w = max(10, max(len(c) for c in comms) + 2)

    print("\nPer-stage filter report (each stage counts posts removed at that step)")
    print("".ljust(label_w) + "".join(c.rjust(col_w) for c in comms))
    for key, label in stages:
        row = label.ljust(label_w)
        for c in comms:
            row += str(stats[c][key]).rjust(col_w)
        print(row)

    print("\n=== Extra details ===")
    for c in comms:
        s = stats[c]
        print(f"\n[{c}]")
        print(
            f"  unique accounts: {s['unique_users']}, "
            f"accounts over cap: {s['heavy_users']} "
            f"({s['heavy_user_posts']} extra posts ignored)"
        )
        print(f"  top languages: {s['top_langs']}")
        print(
            f"  English posts with >= {MIN_TOKENS} tokens BEFORE per-user cap: "
            f"{s['en_with_tokens_pre_bot']}"
        )


def process_all():
    all_records = []
    stats = {}

    files = sorted(glob.glob(RAW_GLOB))
    if not files:
        raise FileNotFoundError(f"No files matched {RAW_GLOB}")

    for filepath in files:
        comm_label = os.path.basename(filepath).replace(".json", "")
        with open(filepath, "r", encoding="utf-8") as f:
            posts = json.load(f)

        # Per-user cap: keep each account's first MAX_POSTS_PER_USER original
        # posts and ignore the rest. user_counts is only for diagnostics.
        user_counts = Counter(
            p["account"]["id"] for p in posts if p.get("reblog") is None
        )
        over_cap = {u for u, n in user_counts.items() if n > MAX_POSTS_PER_USER}
        user_seen = Counter()

        s = {
            "raw": len(posts),
            "reblog": 0,
            "non_en": 0,
            "bot": 0,
            "few_tokens": 0,
            "duplicate": 0,
            "kept": 0,
            "unique_users": len(user_counts),
            "heavy_users": len(over_cap),
            "heavy_user_posts": sum(user_counts[u] - MAX_POSTS_PER_USER for u in over_cap),
            "en_with_tokens_pre_bot": 0,
        }
        lang_counts = Counter(
            p.get("language") for p in posts if p.get("reblog") is None
        )
        s["top_langs"] = ", ".join(
            f"{lang}: {n}" for lang, n in lang_counts.most_common(4)
        )

        seen_sequences = set()
        for p in posts:
            # 1. Drop reposts
            if p.get("reblog") is not None:
                s["reblog"] += 1
                continue

            acct = p["account"]["id"]
            user_seen[acct] += 1

            # 2. Drop non-English posts
            if p.get("language") != "en":
                s["non_en"] += 1
                continue

            seq = extract_ordered_tokens(p.get("content", ""))
            if len(seq) >= MIN_TOKENS:
                s["en_with_tokens_pre_bot"] += 1

            # 3. Per-user cap: skip an account's posts beyond its first N
            if user_seen[acct] > MAX_POSTS_PER_USER:
                s["bot"] += 1
                continue

            # 4. Require enough tokens
            if len(seq) < MIN_TOKENS:
                s["few_tokens"] += 1
                continue

            # 5. Drop exact-duplicate sequences within a community
            seq_tuple = tuple(seq)
            if seq_tuple in seen_sequences:
                s["duplicate"] += 1
                continue
            seen_sequences.add(seq_tuple)

            all_records.append(
                {"post_id": p["id"], 
                 "community": comm_label, 
                 "account_id": acct,
                 "sequence": seq}
            )
            s["kept"] += 1

        stats[comm_label] = s

    print_stage_report(stats)

    df = pd.DataFrame(all_records)
    if df.empty:
        raise ValueError("No usable sequences found.")

    # Downsample to equal size across communities
    counts = df["community"].value_counts()
    min_size = int(counts.min())
    print(f"\nMinimum usable sequences across communities: {min_size}")
    if min_size < MIN_PER_COMMUNITY:
        print(
            f"WARNING: smallest community has only {min_size} sequences "
            f"(< {MIN_PER_COMMUNITY})."
        )

    balanced_df = (
        df.groupby("community")
        .sample(n=min_size, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    balanced_df.to_json(OUT_PATH, orient="records", indent=2, force_ascii=False)
    print(
        f"Saved {len(balanced_df)} balanced sequences "
        f"({min_size} per community) to {OUT_PATH}."
    )

    # How concentrated is each community in a few accounts?
    print("\nShare of sequences written by the 10 most active accounts:")
    for comm, g in balanced_df.groupby("community"):
        top10 = g["account_id"].value_counts().head(10).sum()
        print(f"  {comm}: {top10 / len(g):.1%}")

    # Sanity check: eyeball a few examples
    for _, row in balanced_df.sample(
        n=min(5, len(balanced_df)), random_state=RANDOM_STATE
    ).iterrows():
        print(f"  [{row['community']}] {row['sequence']}")


if __name__ == "__main__":
    process_all()