from collections import Counter, defaultdict
import json
import math
import os
import statistics
import time
import tracemalloc

import pandas as pd

# Matching semantics shared by all three algorithms:
# a pattern (i1, ..., ik) matches a sequence if there are positions
# p1 < p2 < ... < pk with seq[pj] == ij and 1 <= p(j+1) - pj <= max_gap + 1.
# The first item may appear anywhere. Support = number of sequences matched.


# --- 1. PrefixSpan with max_gap & max_len ---
def mine_prefixspan(sequences, min_sup_count, max_len=4, max_gap=2):
    results = {}

    def recurse(prefix, proj_db):
        # proj_db: seq_idx -> set of positions where the next item may start
        if len(prefix) >= max_len:
            return
        # item -> seq_idx -> set of next start positions
        next_dbs = defaultdict(lambda: defaultdict(set))

        for seq_idx, starts in proj_db.items():
            seq = sequences[seq_idx]
            for start in starts:
                if not prefix:  # first item can be anywhere
                    hi = len(seq)
                else:
                    hi = min(len(seq), start + max_gap + 1)
                for pos in range(start, hi):
                    next_dbs[seq[pos]][seq_idx].add(pos + 1)

        for item, seq_map in next_dbs.items():
            count = len(seq_map)  # distinct sequences
            if count >= min_sup_count:
                new_prefix = prefix + (item,)
                results[new_prefix] = count
                recurse(new_prefix, seq_map)

    init_db = {i: {0} for i in range(len(sequences))}
    recurse((), init_db)
    return results


# --- 2. SPADE (Vertical ID-List format) with max_gap & max_len ---
def mine_spade(sequences, min_sup_count, max_len=4, max_gap=2):
    results = {}
    # Vertical id-lists: item -> {seq_id: [pos1, pos2, ...]}
    id_lists = defaultdict(lambda: defaultdict(list))
    for sid, seq in enumerate(sequences):
        for pos, item in enumerate(seq):
            id_lists[item][sid].append(pos)

    freq_1 = {
        (item,): sids
        for item, sids in id_lists.items()
        if len(sids) >= min_sup_count
    }
    for pat, sids in freq_1.items():
        results[pat] = len(sids)

    def temporal_join(sids_a, sids_b):
        joined = {}
        for sid in sids_a.keys() & sids_b.keys():
            ends = {
                pos_b
                for pos_a in sids_a[sid]
                for pos_b in sids_b[sid]
                if 1 <= (pos_b - pos_a) <= max_gap + 1
            }
            if ends:
                joined[sid] = ends
        return joined

    def dfs(prefix, prefix_sids):
        if len(prefix) >= max_len:
            return
        for item_tuple, item_sids in freq_1.items():
            joined = temporal_join(prefix_sids, item_sids)
            if len(joined) >= min_sup_count:
                new_pat = prefix + item_tuple
                results[new_pat] = len(joined)
                dfs(new_pat, joined)

    for pat, sids in freq_1.items():
        dfs(pat, sids)
    return results


# --- 3. GSP (Apriori-like candidate generation) with max_gap & max_len ---
def mine_gsp(sequences, min_sup_count, max_len=4, max_gap=2):
    results = {}
    counts_1 = defaultdict(int)
    for seq in sequences:
        for item in set(seq):
            counts_1[(item,)] += 1

    current_freq = {pat: c for pat, c in counts_1.items() if c >= min_sup_count}
    results.update(current_freq)

    def matches_with_gap(seq, pattern):
        def helper(seq_idx, pat_idx):
            if pat_idx == len(pattern):
                return True
            limit = (
                len(seq) if pat_idx == 0 else min(len(seq), seq_idx + max_gap + 1)
            )
            for i in range(seq_idx, limit):
                if seq[i] == pattern[pat_idx]:
                    if helper(i + 1, pat_idx + 1):
                        return True
            return False

        return helper(0, 0)

    k = 2
    while current_freq and k <= max_len:
        prev_pats = list(current_freq.keys())
        # Join p1 and p2 where p1[1:] == p2[:-1]. Dropping the first/last item
        # keeps gaps intact, so prefix/suffix frequency is a valid prune.
        candidates = set()
        for p1 in prev_pats:
            for p2 in prev_pats:
                if p1[1:] == p2[:-1]:
                    candidates.add(p1 + (p2[-1],))

        next_freq = {}
        for cand in candidates:
            sup = sum(1 for seq in sequences if matches_with_gap(seq, cand))
            if sup >= min_sup_count:
                next_freq[cand] = sup

        results.update(next_freq)
        current_freq = next_freq
        k += 1

    return results


# --- Benchmark Runner ---
SLOW_SECONDS = 10  # if one run takes longer than this, only do 3 runs total

def min_support_count(n, pct):
    return max(1, math.ceil(n * pct))

def time_algorithm(func, sequences, min_sup, max_len, max_gap, reps):
    """
    Returns (run_times, patterns).

    The first run is a warm-up and is discarded, unless it is slow
    (> SLOW_SECONDS); then every run counts and we only do 3 in total.
    """
    t0 = time.perf_counter()
    patterns = func(sequences, min_sup, max_len=max_len, max_gap=max_gap)
    first = time.perf_counter() - t0

    if first > SLOW_SECONDS:
        times = [first]
        n_more = 2
    else:
        times = []  # warm-up discarded
        n_more = reps

    for _ in range(n_more):
        t0 = time.perf_counter()
        patterns = func(sequences, min_sup, max_len=max_len, max_gap=max_gap)
        times.append(time.perf_counter() - t0)
    return times, patterns

def run_benchmarks(reps=8, max_len=4, max_gap=2):
    with open("data/processed/sequences.json", "r", encoding="utf-8") as f:
        records = json.load(f)
    sequences = [r["sequence"] for r in records]
    n = len(sequences)
    print(f"Loaded {n} sequences")

    support_levels = [0.005, 0.01, 0.02, 0.05]
    algorithms = {
        "PrefixSpan": mine_prefixspan,
        "SPADE": mine_spade,
        "GSP": mine_gsp,
    }

    rows = []
    length_rows = []
    for sup_pct in support_levels:
        min_sup = min_support_count(n, sup_pct)
        pattern_sets = {}

        for name, func in algorithms.items():
            # Timing: several runs, tracemalloc OFF so it doesn't skew runtime
            times, patterns = time_algorithm(
                func, sequences, min_sup, max_len, max_gap, reps
            )

            # Memory: one separate run with tracemalloc ON
            tracemalloc.start()
            func(sequences, min_sup, max_len=max_len, max_gap=max_gap)
            _, peak_mem = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            pattern_sets[name] = set(patterns.keys())
            rows.append({
                "min_sup_pct": sup_pct,
                "min_sup_count": min_sup,
                "algorithm": name,
                "runtime_sec": round(statistics.median(times), 4),
                "runtime_mean": round(statistics.mean(times), 4),
                "runtime_std": round(
                    statistics.stdev(times) if len(times) > 1 else 0.0, 4
                ),
                "runtime_min": round(min(times), 4),
                "n_runs": len(times),
                "peak_mem_mb": round(peak_mem / (1024 * 1024), 3),
                "pattern_count": len(patterns),
            })
            print(f"  sup={sup_pct} {name}: {rows[-1]['runtime_sec']}s, "
                    f"{rows[-1]['pattern_count']} patterns")

        ref = pattern_sets["PrefixSpan"]
        for name, pats in pattern_sets.items():
            if pats != ref:
                raise AssertionError(
                    f"Mismatch at support {sup_pct}: {name} differs from PrefixSpan "
                    f"(only in {name}: {len(pats - ref)}, "
                    f"only in PrefixSpan: {len(ref - pats)})"
                )
            
        # Pattern counts by length (identical across algorithms, so count once)
        by_len = Counter(len(p) for p in ref)
        for length in range(1, max_len + 1):
            length_rows.append({
                "min_sup_pct": sup_pct,
                "length": length,
                "count": by_len.get(length, 0),
            })
        print("  patterns by length:", {k: by_len.get(k, 0) for k in range(1, max_len + 1)})

    os.makedirs("results", exist_ok=True)
    bench_df = pd.DataFrame(rows)
    bench_df.to_csv("results/rq1_benchmarks.csv", index=False)

    pd.DataFrame(length_rows).to_csv("results/rq1_pattern_lengths.csv", index=False)
    print("\n", bench_df)


if __name__ == "__main__":
    run_benchmarks()

   