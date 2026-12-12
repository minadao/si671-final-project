from collections import defaultdict
import json
import math
import os

import pandas as pd

from mining import (
    MIN_ACCOUNTS,
    MIN_LIFT,
    MIN_SUP_PCT,
    matches,
    mine_prefixspan_ids,
)

DATA_PATH = "data/processed/sequences.json"
OUT_DIR = "results"

TOP_K = 10


def is_subsequence(p, q):
    it = iter(q)
    return all(x in it for x in p)


def match_everywhere(patterns, all_seqs):
    """pattern -> set of ids of ALL sequences (any community) that contain it."""
    index = defaultdict(set)
    for sid, seq in enumerate(all_seqs):
        for item in set(seq):
            index[item].add(sid)

    out = {}
    for pat in patterns:
        pools = sorted((index.get(i, set()) for i in set(pat)), key=len)
        candidates = set.intersection(*pools) if pools else set()
        out[pat] = {sid for sid in candidates if matches(all_seqs[sid], pat)}
    return out


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)
    all_seqs = [tuple(r["sequence"]) for r in records]
    comm_of = [r["community"] for r in records]
    acct_of = [r["account_id"] for r in records]
    communities = sorted(set(comm_of))
    n_comm = {c: comm_of.count(c) for c in communities}
    N = len(records)
    print(f"Loaded {N} sequences from {len(communities)} communities")

    # 1. Mine each community on its own
    candidates = set()
    for c in communities:
        seqs_c = [s for s, cc in zip(all_seqs, comm_of) if cc == c]
        min_count = max(1, math.ceil(n_comm[c] * MIN_SUP_PCT))
        mined = mine_prefixspan_ids(seqs_c, min_count)
        print(f"  {c}: {len(mined)} patterns with support >= {min_count} sequences")
        candidates.update(mined.keys())
    print(f"Candidate patterns overall: {len(candidates)}")

    # 2. Count every candidate in every community (needed for lift)
    hits = match_everywhere(candidates, all_seqs)

    # 3. Build the pattern table
    rows = []
    all_support = {}

    dropped_accounts = defaultdict(int)
    for pat, ids in sorted(hits.items()):
        per_comm = {c: [sid for sid in ids if comm_of[sid] == c] for c in communities}
        support = {c: len(per_comm[c]) / n_comm[c] for c in communities}
        all_support[pat] = support
        for c in communities:
            count_c = len(per_comm[c])
            if count_c < max(1, math.ceil(n_comm[c] * MIN_SUP_PCT)):
                continue
            accounts = len({acct_of[sid] for sid in per_comm[c]})
            if accounts < MIN_ACCOUNTS:
                dropped_accounts[c] += 1
                continue
            lift = (count_c / len(ids)) / (n_comm[c] / N)
            best_other = max(support[o] for o in communities if o != c)
            rows.append({
                    "community": c,
                    "_pat": pat,
                    "pattern": " -> ".join(pat),
                    "length": len(pat),
                    "count": count_c,
                    "support": round(support[c], 4),
                    "accounts": accounts,
                    "lift": round(lift, 2),
                    "distinctiveness": round(support[c] - best_other, 4),
            })

    table = pd.DataFrame(rows)

    # A pattern is "closed" if no longer pattern in the same community has the
    # same count (e.g. drop A->B when A->B->C occurs in exactly the same posts).
    closed = []
    for c, g in table.groupby("community"):
        by_count = defaultdict(list)
        for p, cnt in zip(g["_pat"], g["count"]):
            by_count[cnt].append(p)
        for idx, p, cnt in zip(g.index, g["_pat"], g["count"]):
            redundant = any(
                    len(q) > len(p) and is_subsequence(p, q) for q in by_count[cnt]
            )
            closed.append((idx, not redundant))
    table["closed"] = pd.Series(dict(closed))

    os.makedirs(OUT_DIR, exist_ok=True)
    table.drop(columns="_pat") \
              .sort_values(["community", "distinctiveness"], ascending=[True, False]) \
              .to_csv(os.path.join(OUT_DIR, "patterns_all.csv"), index=False)

    # 4. Summary + top patterns for RQ3
    top_rows = []
    print("\n=== Per-community summary ===")
    for c in communities:
        t = table[table["community"] == c]
        seq_t = t[t["length"] >= 2]
        char = seq_t[(seq_t["lift"] >= MIN_LIFT) & seq_t["closed"]]
        print(
                f"{c}: {len(t)} kept patterns "
                f"({dropped_accounts[c]} dropped for < {MIN_ACCOUNTS} accounts), "
                f"{len(seq_t)} are real sequences (length 2+), "
                f"{len(char)} are closed and have lift >= {MIN_LIFT}"
        )
        # Rank by distinctiveness (support minus the best other community's support)
        # so tiny exclusive patterns don't beat well-supported ones.
        top = char.sort_values(["distinctiveness", "lift"], ascending=False).head(TOP_K)
        top_rows.append(top)

    top_df = pd.concat(top_rows) if top_rows else pd.DataFrame()

    # Support of every top pattern in EVERY community (rows for the RQ3 heatmap)
    heat_rows = []
    if len(top_df):
        for _, r in top_df.iterrows():
            row = {"home_community": r["community"], "pattern": r["pattern"]}
            for c in communities:
                row[f"support_{c}"] = round(all_support[r["_pat"]][c], 4)
            heat_rows.append(row)
        top_df = top_df.drop(columns="_pat")
    pd.DataFrame(heat_rows).to_csv(
        os.path.join(OUT_DIR, "rq3_top_pattern_supports.csv"), index=False
    )
    top_df.to_csv(os.path.join(OUT_DIR, "rq3_top_patterns.csv"), index=False)

    print(f"\n=== Top {TOP_K} characteristic sequences per community ===")
    for c in communities:
        print(f"\n[{c}]")
        t = top_df[top_df["community"] == c] if len(top_df) else []
        if len(t) == 0:
            print("  (none passed the filters)")
            continue
        for _, r in t.iterrows():
            print(
                    f"  {r['pattern']}   support {r['support']:.1%}, "
                    f"lift {r['lift']}, distinctiveness {r['distinctiveness']:+.1%}, "
                    f"{r['accounts']} accounts"
            )
    print(f"\nSaved {OUT_DIR}/patterns_all.csv, {OUT_DIR}/rq3_top_patterns.csv "
        f"and {OUT_DIR}/rq3_top_pattern_supports.csv"
    )


if __name__ == "__main__":
    main()