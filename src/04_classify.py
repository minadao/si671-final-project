from collections import Counter, defaultdict
from itertools import combinations
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import sparse, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

# Shared mining code and thresholds (same file used by mine_patterns.py)
from mining import (
    MAX_GAP,
    MAX_LEN,
    MIN_ACCOUNTS,
    MIN_LIFT,
    MIN_SUP_PCT,
    matches,
    mine_prefixspan_ids,
)

DATA_PATH = "data/processed/sequences.json"
OUT_DIR = "results"

N_SPLITS = 5
SEED = 42
LR_C = 1.0
TOP_K_PER_COMMUNITY = 200  # max patterns kept per community, per feature type
MIN_TOKEN_DF = 5           # a token needs this many training posts to be a feature

FEATURE_SETS = [
    "tokens",            # baseline 1: unigram frequencies
    "itemsets",          # baseline 2: unordered itemsets (size 2-4)
    "sequences",         # sequential patterns (length 2-4)
    "tokens+itemsets",   # extra: isolates the effect of order
    "tokens+sequences",
]

# (a, b): is feature set a better than feature set b?
COMPARISONS = [
    ("sequences", "tokens"),             # the proposal's hypothesis
    ("sequences", "itemsets"),
    ("tokens+sequences", "tokens"),
    ("tokens+sequences", "tokens+itemsets"),  # cleanest test of "does order help"
]


# ---------- Unordered itemset mining (Apriori) ----------
def mine_itemsets(transactions, min_count, max_size=MAX_LEN):
    """Frequent itemsets (as sorted tuples) of size 2..max_size."""
    item_counts = Counter(i for t in transactions for i in t)
    frequent_items = {i for i, c in item_counts.items() if c >= min_count}
    trans = [sorted(t & frequent_items) for t in transactions]

    results = {}
    prev = {(i,) for i in frequent_items}
    for k in range(2, max_size + 1):
        counts = Counter()
        for t in trans:
            if len(t) < k:
                continue
            for combo in combinations(t, k):
                # Apriori pruning: every (k-1)-subset must be frequent
                if k == 2 or all(sub in prev for sub in combinations(combo, k - 1)):
                    counts[combo] += 1
        current = {p for p, c in counts.items() if c >= min_count}
        for p in current:
            results[p] = counts[p]
        if not current:
            break
        prev = current
    return results


# ---------- Corpus with cached "which posts contain this pattern" ----------
class Corpus:
    def __init__(self, records):
        self.seqs = [tuple(r["sequence"]) for r in records]
        self.n = len(self.seqs)
        comm = [r["community"] for r in records]
        self.communities = sorted(set(comm))
        self.y = np.array([self.communities.index(c) for c in comm])
        self.acct = [f'{r["community"]}:{r["account_id"]}' for r in records]
        self.index = defaultdict(set)  # token -> ids of posts containing it
        for sid, seq in enumerate(self.seqs):
            for item in set(seq):
                self.index[item].add(sid)
        self.memo = {"seq": {}, "set": {}}

    def containing(self, kind, pattern):
        """Ids of ALL posts containing the pattern (does not use labels)."""
        memo = self.memo[kind]
        if pattern not in memo:
            pools = sorted((self.index.get(i, set()) for i in set(pattern)), key=len)
            candidates = set.intersection(*pools)
            if kind == "set":
                memo[pattern] = candidates
            else:
                memo[pattern] = {
                    sid for sid in candidates if matches(self.seqs[sid], pattern, MAX_GAP)
                }
        return memo[pattern]


# ---------- Feature construction (everything is fit on the TRAINING fold only) ----------
def select_patterns(corpus, kind, train_idx):
    """Mine per community on training posts, then keep enriched, multi-author patterns."""
    K = len(corpus.communities)
    train_set = set(train_idx)
    class_sets = {ci: {i for i in train_idx if corpus.y[i] == ci} for ci in range(K)}
    n_c = {ci: len(class_sets[ci]) for ci in range(K)}
    N = len(train_idx)

    candidates = defaultdict(set)  # pattern -> communities where it is frequent
    for ci in range(K):
        idx = sorted(class_sets[ci])
        min_count = max(1, math.ceil(len(idx) * MIN_SUP_PCT))
        if kind == "seq":
            mined = mine_prefixspan_ids([corpus.seqs[i] for i in idx], min_count)
        else:
            mined = mine_itemsets([set(corpus.seqs[i]) for i in idx], min_count)
        for pat in sorted(mined):  # sorted: results must not depend on hash order
            if len(pat) >= 2:
                candidates[pat].add(ci)

    per_class = defaultdict(list)
    for pat, comms in candidates.items():
        ids_train = corpus.containing(kind, pat) & train_set
        total = len(ids_train)
        counts = {ci: len(ids_train & class_sets[ci]) for ci in range(K)}
        support = {ci: counts[ci] / n_c[ci] for ci in range(K)}
        for ci in comms:
            accounts = len({corpus.acct[i] for i in ids_train & class_sets[ci]})
            if accounts < MIN_ACCOUNTS:
                continue
            lift = (counts[ci] / total) / (n_c[ci] / N)
            if lift < MIN_LIFT:
                continue
            distinct = support[ci] - max(support[o] for o in range(K) if o != ci)
            per_class[ci].append((distinct, lift, pat))

    chosen = set()
    for ci, rows in per_class.items():
        rows.sort(key=lambda t: (-t[0], -t[1], t[2]))  # pattern text breaks ties
        chosen.update(p for _, _, p in rows[:TOP_K_PER_COMMUNITY])
    return sorted(chosen)


def pattern_matrix(corpus, kind, patterns):
    rows, cols = [], []
    for j, pat in enumerate(patterns):
        for i in corpus.containing(kind, pat):
            rows.append(i)
            cols.append(j)
    data = np.ones(len(rows))
    return sparse.csr_matrix((data, (rows, cols)), shape=(corpus.n, len(patterns)))


def token_matrix(corpus, train_idx):
    df = Counter()
    for i in train_idx:
        df.update(set(corpus.seqs[i]))
    vocab = sorted(t for t, c in df.items() if c >= MIN_TOKEN_DF)
    pos = {t: j for j, t in enumerate(vocab)}
    rows, cols, vals = [], [], []
    for i, seq in enumerate(corpus.seqs):
        for tok, c in Counter(seq).items():
            if tok in pos:
                rows.append(i)
                cols.append(pos[tok])
                vals.append(c)
    return sparse.csr_matrix((vals, (rows, cols)), shape=(corpus.n, len(vocab)), dtype=float)


def build_feature_sets(corpus, train_idx):
    tok = token_matrix(corpus, train_idx)
    seq_pats = select_patterns(corpus, "seq", train_idx)
    set_pats = select_patterns(corpus, "set", train_idx)
    seq = pattern_matrix(corpus, "seq", seq_pats)
    itm = pattern_matrix(corpus, "set", set_pats)
    return {
        "tokens": tok,
        "itemsets": itm,
        "sequences": seq,
        "tokens+itemsets": sparse.hstack([tok, itm]).tocsr(),
        "tokens+sequences": sparse.hstack([tok, seq]).tocsr(),
    }


# ---------- Evaluation ----------
def ci95(values):
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = values.mean()
    if n < 2:
        return mean, mean, mean
    half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n)
    return mean, mean - half, mean + half


def run_scheme(corpus, name, splitter, groups):
    fold_rows = []
    for fold, (train_idx, test_idx) in enumerate(
        splitter.split(np.zeros(corpus.n), corpus.y, groups), start=1
    ):
        print(f"  [{name}] fold {fold}/{N_SPLITS}: building features...", flush=True)
        feats = build_feature_sets(corpus, list(train_idx))
        for fs in FEATURE_SETS:
            X = feats[fs]
            if X.shape[1] == 0:
                f1 = float("nan")
            else:
                clf = LogisticRegression(C=LR_C, max_iter=2000)
                clf.fit(X[train_idx], corpus.y[train_idx])
                pred = clf.predict(X[test_idx])
                f1 = f1_score(corpus.y[test_idx], pred, average="macro")
            fold_rows.append(
                {
                    "scheme": name,
                    "fold": fold,
                    "feature_set": fs,
                    "macro_f1": f1,
                    "n_features": X.shape[1],
                }
            )
        done = {r["feature_set"]: r["macro_f1"] for r in fold_rows if r["fold"] == fold}
        print("     " + ", ".join(f"{k}={v:.3f}" for k, v in done.items()), flush=True)
    return pd.DataFrame(fold_rows)


def summarize(scores):
    summary_rows, diff_rows = [], []
    for scheme, g in scores.groupby("scheme"):
        for fs in FEATURE_SETS:
            s = g[g["feature_set"] == fs]
            mean, lo, hi = ci95(s["macro_f1"])
            summary_rows.append(
                {
                    "scheme": scheme,
                    "feature_set": fs,
                    "macro_f1": round(mean, 4),
                    "ci_low": round(lo, 4),
                    "ci_high": round(hi, 4),
                    "avg_n_features": round(s["n_features"].mean(), 1),
                }
            )
        for a, b in COMPARISONS:
            fa = g[g["feature_set"] == a].sort_values("fold")["macro_f1"].values
            fb = g[g["feature_set"] == b].sort_values("fold")["macro_f1"].values
            diff = fa - fb
            mean, lo, hi = ci95(diff)
            p = stats.ttest_rel(fa, fb).pvalue if len(diff) > 1 else float("nan")
            diff_rows.append(
                {
                    "scheme": scheme,
                    "comparison": f"{a} - {b}",
                    "mean_diff": round(mean, 4),
                    "ci_low": round(lo, 4),
                    "ci_high": round(hi, 4),
                    "paired_t_p": round(p, 4),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(diff_rows)


def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        corpus = Corpus(json.load(f))
    print(f"Loaded {corpus.n} sequences, communities: {corpus.communities}")

    group_codes, _ = pd.factorize(pd.Series(corpus.acct))
    schemes = {
        # The proposal's setup
        "stratified": (StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED), None),
        # Robustness check: no account appears in both train and test
        "grouped_by_account": (
            StratifiedGroupKFold(N_SPLITS, shuffle=True, random_state=SEED),
            group_codes,
        ),
    }

    all_scores = []
    for name, (splitter, groups) in schemes.items():
        print(f"\n=== {name} {N_SPLITS}-fold CV ===")
        all_scores.append(run_scheme(corpus, name, splitter, groups))
    scores = pd.concat(all_scores, ignore_index=True)
    summary, diffs = summarize(scores)

    os.makedirs(OUT_DIR, exist_ok=True)
    scores.to_csv(os.path.join(OUT_DIR, "rq2_fold_scores.csv"), index=False)
    summary.to_csv(os.path.join(OUT_DIR, "rq2_summary.csv"), index=False)
    diffs.to_csv(os.path.join(OUT_DIR, "rq2_paired_differences.csv"), index=False)

    pd.set_option("display.width", 200)
    for scheme in summary["scheme"].unique():
        print(f"\n=== Macro-F1, {scheme} (mean and 95% CI over folds; chance = 0.25) ===")
        print(summary[summary["scheme"] == scheme].drop(columns="scheme").to_string(index=False))
        print(f"\nPaired differences, {scheme}:")
        print(diffs[diffs["scheme"] == scheme].drop(columns="scheme").to_string(index=False))
    print(f"\nSaved results to {OUT_DIR}/rq2_*.csv")


if __name__ == "__main__":
    main()
