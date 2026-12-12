# Mining Sequential Patterns of Emojis and Hashtags to Distinguish Online Communities

SI 671 Data Mining, Fall 2026. Author: Mina Dao.

This project looks at whether the *order* of emojis and hashtags in a post says something about which community it came from. It gathers public posts from four Mastodon instances, turns each post into an ordered emoji/hashtag sequence, and then answers three research questions:

- **RQ1:** How do PrefixSpan, SPADE and GSP compare in runtime, peak memory and number of patterns found at four minimum-support levels?
- **RQ2:** Do sequential-pattern features classify posts by community better than unigram counts or unordered itemsets? (Logistic regression, stratified 5-fold cross-validation, macro-F1.)
- **RQ3:** Which sequential patterns are most characteristic of each community? (Support, lift and distinctiveness.)

In the code and the report, the four instances are called `comm_A` to `comm_D`.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate          # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproducing the results

Run everything from the repository root, in the order below. Steps 1 and 2 have to run first. Steps 3 to 5 only need the processed sequences and do not depend on each other.

```bash
python src/01_collect.py       # 1. collect public posts   -> data/raw/comm_*.json
python src/02_preprocess.py    # 2. build sequences        -> data/processed/sequences.json
python src/03_benchmark.py     # 3. RQ1 benchmark          -> results/rq1_benchmarks.csv, rq1_pattern_lengths.csv
python src/04_classify.py      # 4. RQ2 classification     -> results/rq2_*.csv
python src/05_mine_pattern.py  # 5. RQ3 patterns           -> results/patterns_all.csv, rq3_*.csv
```

To rebuild the figures used in the report:

```bash
python src/03_plot_rq1.py          # RQ1 figures
jupyter notebook analysis.ipynb    # run all cells: RQ1, RQ2 and RQ3 figures -> results/figures/
```

## Files

| File | Purpose |
|---|---|
| `src/common.py` | Tokenizer (ordered hashtags and emojis from post HTML) and preprocessing thresholds |
| `src/mining.py` | Shared PrefixSpan variant, pattern matcher and mining thresholds (used by RQ2 and RQ3) |
| `src/01_collect.py` | Collects public local-timeline posts from each instance |
| `src/02_preprocess.py` | Keeps English posts, drops reposts, caps posts per account, removes exact duplicates, balances the communities; prints a per-stage filter report |
| `src/03_benchmark.py` | Standalone PrefixSpan, SPADE and GSP implementations plus the benchmark runner |
| `src/03_plot_rq1.py` | RQ1 figures |
| `src/04_classify.py` | Feature sets, leakage-free cross-validation, macro-F1 with 95% CIs, paired comparisons |
| `src/05_mine_pattern.py` | Per-community mining and the RQ3 pattern tables |
| `src/06_anonymize.py` | Writes `data/processed/sequences_public.json` with hashed post and account ids |
| `analysis.ipynb` | Benchmark curves, classifier comparison and pattern heatmap |
| `report/` | LaTeX source of the report (`main.tex`, `references.bib`) and the compiled PDF |

## Key settings

| Setting | Where | Meaning |
|---|---|---|
| `MAX_POSTS_PER_USER` | `common.py` | Most posts one account may contribute to a community sample |
| `MIN_TOKENS` | `common.py` | Minimum hashtags + emojis in a post (2 means "two or more") |
| `MIN_SUP_PCT`, `MIN_ACCOUNTS`, `MIN_LIFT` | `mining.py` | Per-community support threshold; minimum number of accounts a pattern must come from; lift cutoff for "characteristic" patterns |
| `MAX_LEN`, `MAX_GAP` | `mining.py` | Longest pattern, and the most items that may be skipped between two consecutive pattern items |
| `INSTANCES` | `01_collect.py` | The four instance URLs |
| `TOP_K_PER_COMMUNITY`, `LR_C` | `04_classify.py` | Patterns kept per community and feature type; logistic-regression regularization |

## Reproducibility notes

- Cross-validation uses a fixed seed (`SEED = 42`), and ties in pattern selection are broken deterministically. Running the scripts again on the same `sequences.json` gives the same RQ2 and RQ3 outputs.
- Benchmark runtimes depend on the machine. `03_benchmark.py` reports the median of several runs, discarding the first as a warm-up (very slow configurations use 3 runs). Memory is measured separately with `tracemalloc`, so it covers Python-level allocations only.
- For RQ2, patterns are mined **inside each training fold only**, so test labels never decide which patterns become features. RQ3 mines the full dataset because it describes the communities rather than scoring a classifier.
- `01_collect.py` fetches the *most recent* public posts at run time, so a new run will not return the same raw posts. To reproduce the report, use the processed sequences from the original run.

## Data and ethics

- Only public posts from public timelines are collected, through unauthenticated public API endpoints. The collector waits between requests and respects `Retry-After`, in line with each instance's rate limits.
- Raw posts are not included in this repository (`data/raw/` is git-ignored), and instance names are anonymized in the report.
- `data/processed/sequences_public.json` holds the sequences used in the report. Its `post_id` and `account_id` values are salted hashes made by `src/06_anonymize.py`; the salt was discarded, so they cannot be traced back to Mastodon accounts. Posts from the same account share one hashed id, which is all the account-grouped cross-validation needs. The scripts read `data/processed/sequences.json`, so to rerun them on the public file, copy it to that name.
- The unhashed `sequences.json` is git-ignored.

## AI assistance

The report's acknowledgement section describes how AI tools were used.
