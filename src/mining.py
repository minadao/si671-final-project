from collections import defaultdict

# Shared by mine_patterns.py (RQ3) and rq2_classify.py (RQ2).
MIN_SUP_PCT = 0.005  # per community; lowest level in the proposal
MIN_ACCOUNTS = 3     # a pattern must come from at least this many accounts
MAX_LEN = 4
MAX_GAP = 2
MIN_LIFT = 2.0       # proposal: Lift >= 2.0


def mine_prefixspan_ids(sequences, min_sup_count, max_len=MAX_LEN, max_gap=MAX_GAP):
    """Same PrefixSpan as rq1_benchmark.py, but returns pattern -> sequence ids."""
    results = {}

    def recurse(prefix, proj_db):
        if len(prefix) >= max_len:
            return
        next_dbs = defaultdict(lambda: defaultdict(set))
        for seq_idx, starts in proj_db.items():
            seq = sequences[seq_idx]
            for start in starts:
                hi = len(seq) if not prefix else min(len(seq), start + max_gap + 1)
                for pos in range(start, hi):
                    next_dbs[seq[pos]][seq_idx].add(pos + 1)
        for item, seq_map in next_dbs.items():
            if len(seq_map) >= min_sup_count:
                new_prefix = prefix + (item,)
                results[new_prefix] = set(seq_map)
                recurse(new_prefix, seq_map)

    recurse((), {i: {0} for i in range(len(sequences))})
    return results


def matches(seq, pattern, max_gap=MAX_GAP):
    """True if pattern occurs in seq with 1 <= gap <= max_gap + 1 between items."""

    def helper(seq_idx, pat_idx):
        if pat_idx == len(pattern):
            return True
        limit = len(seq) if pat_idx == 0 else min(len(seq), seq_idx + max_gap + 1)
        for i in range(seq_idx, limit):
            if seq[i] == pattern[pat_idx] and helper(i + 1, pat_idx + 1):
                return True
        return False

    return helper(0, 0)