# Adapted Distributional Estimator

This folder contains a self-contained Python package that estimates the share of sentences in a multi-journal academic
corpus written or substantially modified by large language models (LLMs). It adapts the distributional mixture method
of Liang et al. (2025) so that researchers can apply it across journals with distinct house styles and across articles
with multiple sections. Only `numpy`, `pandas` and `scipy` are required.

## Why the five adaptations are needed, and what each does

In the unadapted method of Liang et al. (2025), one word-probability table is fitted from human sentences (`P`) and
LLM-written sentences (`Q`), and the estimated share `alpha` in `[0, 1]` maximizes the mixture log-likelihood:

    L(alpha) = (1 / N) * sum_i log((1 - alpha) + alpha * exp(lq_i - lp_i))

where `lp_i` and `lq_i` are the Naive Bayes log probabilities of sentence `i` under `P` and `Q`. When researchers apply
that estimator across multiple journals and sections, five distortions appear: pooling sections mixes different genres,
LLM rewrites drop inline citations and test statistics, pooling journals penalizes journals whose prose differs from
the corpus average, Naive Bayes token dependence inflates the variance of sentence log ratios, and one shared LLM word
shift misses journal-specific differences in how models rewrite each journal's prose.

The package repairs each distortion with one switchable step (all five are enabled by default):

### Step A: Section-stratified word tables (`strat=True`)

Each article section (such as `abstract`, `introduction` and `theory`) gets its own word-probability table. In human
articles, literature reviews contain many more sentences than abstracts, whereas LLM reference sets often sample one
paragraph per section. Fitting one table across pooled sections confounds LLM diction with writing an abstract rather
than a literature review. With `strat=True`, every sentence is scored on its own section's table before entering the
maximum-likelihood fit together.

### Step B: Removal of scholarly apparatus on both sides (`scrub=True`)

Before words are counted, the estimator removes a fixed list of 29 citation and statistical tokens (`et`, `al`, `p`,
`e`, `g`, `i`, `cf`, `viz`, `ibid`, `vol`, `pp`, `table`, `tables`, `figure`, `figures`, `fig`, `appendix`, `t`, `f`,
`z`, `r`, `n`, `m`, `b`, `sd`, `se`, `ci`, `df`, `chi`) and every word that appears in a paragraph only inside
parenthetical year citations such as `(Smith and Jones 2019)`. Sentences with fewer than two remaining words are
dropped. Both human and LLM texts are treated identically.

### Step C: Empirical-Bayes journal tables with one LLM shift per word (`eb=True`)

Fitting a separate unsmoothed table for a small journal produces noisy denominators `1 / p_t` on rare topic words.
Instead, for each section `s` and word `t` (kept when the human fit count `c_h >= 5`), we shrink each journal `j`'s
human word probability toward the section's pooled rate:

    p_bar_t = (c_h,t + 1) / (n_h + 2)
    p_j,t   = (c_h,j,t + kP * p_bar_t) / (n_h,j + kP)

Using journal `j`'s share `w_j` of the LLM fit sentences in section `s`, we form the journal-matched human baseline
`p_tilde_t = sum_j w_j * p_j,t`, shrink the shared LLM log-odds shift toward zero with strength `kD`, and shift every
journal's human rate on the logit scale:

    q_shr_t = (c_q,t + kD * p_tilde_t) / (n_q + kD)
    delta_t = logit(q_shr_t) - logit(p_tilde_t)
    q0_j,t  = expit(logit(p_j,t) + delta_t)

Both prior strengths `kP` and `kD` are set per section by leave-one-fold-out log-likelihood across the fit folds
(for example, the half-years of 2019 and 2020). Every sentence is then scored on its own journal's table.

### Step E: Journal-specific LLM shifts shrunk toward the shared shift (`eb_shift=True`)

Step C applies the same LLM log-odds shift `delta_t` to every journal, which assumes that an LLM alters every journal's
vocabulary in the same way. Step E lets each journal `j` have its own LLM word rate `q_j,t`, estimated from journal
`j`'s own LLM reference sentences (`c_q,j,t` out of `n_q,j`) and shrunk toward the step-C shared-shift rate `q0_j,t`
with one prior strength `kE` per section:

    q_j,t = (c_q,j,t + kE * q0_j,t) / (n_q,j + kE)

Equivalently, journal `j`'s log-odds shift `delta_j,t = logit(q_j,t) - logit(p_j,t)` is shrunk toward the shared shift
`delta_t` by the same Empirical-Bayes form used for `kP` and `kD`. When `kE` is infinite, `q_j,t = q0_j,t` and Step E
reduces to Step C exactly. `kE` is set per section over all journals together by leave-one-fold-out log-likelihood
on the LLM sentences left out of each fold, within the fit years only.

### Step D: Out-of-fold calibration with winsorization and offset shrinkage (`calib=True`, `winsor=True`, `shrink_a=True`)

Because Naive Bayes multiplies correlated word probabilities within a sentence, the raw log likelihood ratio
`l_i = lq_i - lp_i` is over-dispersed, causing false positives at `alpha = 0` and downward compression at higher
shares. To correct this strictly on pre-LLM fit texts, we score every fit sentence out of fold (using word tables
fitted without its own fold):

1. **99.5th-percentile cap (`winsor=True`):** In each section `s`, we find the 99.5th percentile `cap_s` of the
   out-of-fold human fit log ratios and replace `l_i` with `l_tilde_i = min(l_i, cap_s)` during both calibration and
   scoring. This stops a handful of extreme right-tail human sentences from pulling journal offsets too far negative.
2. **Temperature slope `b_s`:** In each section `s`, we fit a logistic regression of LLM (`y = 1`) against human
   (`y = 0`) on `l_tilde_i` (clipped to `[-50, 50]`) with one intercept per journal present on both sides and equal
   0.5 weight on human and LLM sentences within each journal, giving one slope `b_s > 0`.
3. **Shrunk journal offsets `a_js` (`shrink_a=True`):** The section offset `a_s` and each journal's raw offset
   `a_raw,js` satisfy `(1 / n) * sum_i exp(a + b_s * l_tilde_i) = 1` on the out-of-fold human fit sentences:

       a_s      = -log((1 / n_s)   * sum_{i in s}     exp(b_s * l_tilde_i))
       a_raw,js = -log((1 / n_j,s) * sum_{i in (j,s)} exp(b_s * l_tilde_i))

   We shrink each journal's offset toward the section offset using its count of fit articles `m_j`:

       a_js = w_j * a_raw,js + (1 - w_j) * a_s,    w_j = m_j / (m_j + kappa_a)

   where `kappa_a` is set per section strictly by leave-one-fold-out cross-validation across the fit folds
   (minimizing article-weighted squared offset error).
4. **Calibrated scoring and unconstrained check:** Every target sentence enters the mixture likelihood with `lp = 0`
   and `lq = clip(a_js + b_s * min(l_i, cap_s), -50, 50)`. Because `alpha` is bounded at `[0, 1]`, over-correction can
   be hidden at `0.0`. Every estimate is therefore reported alongside the unconstrained mean likelihood ratio minus 1,
   `rbar_minus_1 = mean(exp(lq - lp)) - 1`, which is `0` when target text matches the human fit and negative when the
   calibrated score falls below it.

## Input format

The estimator takes two tables (pandas DataFrames, CSV files or Parquet files), with **one row per sentence**:

1. **Human sentences table** (required columns):
   - `journal`: journal or venue code (string, for example `jcr`, `CS`).
   - `year`: publication year (integer or string, for example `2019`, `2022`).
   - `section`: article part (string, for example `abstract`, `introduction`, `theory`).
   - `text`: sentence text (string). If you already tokenized sentences into lists of lowercase words, you may pass a
     `tokens` column instead.

   Optional columns:
   - `article_id` (or `doi`): article identifier used for article-cluster bootstrap intervals and article counts in
     offset shrinkage.
   - `fold` (or `half` or `date`): cross-validation fold within the fit years, such as half-years (`2019H1`, `2019H2`,
     `2020H1`, `2020H2`) or quarters. At least two distinct fit folds are needed for tuning and calibration. If `date`
     (`YYYY-MM-DD`) is given without `fold`, half-years are derived automatically; otherwise `year` is used.
   - `paragraph_id`: if provided, citation-only words in Step B are detected at the paragraph level instead of per
     sentence.

2. **LLM sentences table** (the model-written reference for the fit years):
   - Same required columns (`journal`, `year`, `section`, `text`), where `journal`, `year` and `fold` come from the
     source article whose paragraph the LLM wrote or rewrote.
   - Optional `family` column (for example `chatgpt`, `claude`, `gemini`): when multiple LLM families are present, the
     estimator balances them to equal sentence counts within each section.

## How to run

### From Python

```python
import pandas as pd
from adapted_estimator import AdaptedEstimator

human_df = pd.read_csv("human_sentences.csv")
model_df = pd.read_csv("model_sentences.csv")

est = AdaptedEstimator(
    strat=True,      # Step A: word table per section
    scrub=True,      # Step B: remove citation and statistics apparatus
    eb=True,         # Step C: Empirical-Bayes journal tables
    eb_shift=True,   # Step E: journal-specific LLM shifts shrunk toward shared shift
    calib=True,      # Step D: out-of-fold calibration
    winsor=True,     # 99.5th-percentile log-ratio cap
    shrink_a=True,   # shrink journal offsets toward section mean
)
est.fit(human_df, model_df, fit_years=["2019", "2020"])

target_df = human_df[human_df["year"].isin([2021, 2022, 2023, 2024])]
results = est.estimate_by_group(
    target_df,
    group_cols=("journal", "year"),
    n_boot=200,
    outer_boot=True,   # optional: refit tables and calibration in each bootstrap draw
)
print(results)
```

Setting `strat=False, scrub=False, eb=False, eb_shift=False, calib=False` runs the unadapted estimator on the same input.

### From the command line

Run from the parent directory of `adapted_estimator/`:

```bash
python -m adapted_estimator.cli \
    --human human_sentences.csv \
    --model model_sentences.csv \
    --fit-years 2019,2020 \
    --group-cols journal,year \
    --bootstrap 200 \
    --out estimates.csv \
    --summary model_summary.json
```

Pass `--no-winsor`, `--no-shrink-a`, `--no-calib`, `--no-eb-shift`, `--no-eb`, `--no-scrub` or `--no-strat` to switch
off individual steps, and `--outer-bootstrap` to refit word tables and calibration inside each bootstrap draw.

## Worked example on public arXiv abstracts

The `example/` folder contains a runnable example on public arXiv abstracts from three fields (`CS`, `Math` and
`Phys`) across 2021 to 2024, paired with public ChatGPT-generated arXiv abstracts (no publisher-owned text; sources and
licenses are in `example/data/SOURCES.md`). Run it from the `adapted_estimator/` folder:

```bash
python example/run_example.py
```

The script fits both the unadapted estimator and the adapted estimator on 2021 (four quarterly folds) and evaluates
pre-ChatGPT 2022 abstracts, 2023 to 2024 abstracts, and known-share mixes at 0, 10, 20 and 30 percent. It
finishes in about 7 seconds on a laptop. Expected results (checked against `example/expected_output.json`):

- **Pre-ChatGPT 2022 by field (true share 0 percent):** Under the unadapted estimator, Physics reads 11.6 percent
  (CS 1.9 percent, Math 0.1 percent). Under the adapted estimator (all five steps, `kP = 400`, `kD = 400`, `kE = 800`),
  all three fields read 0.0 percent (`rbar_minus_1` between `-0.23` and `-0.12`).
- **Known-share mixes (0, 10, 20 and 30 percent):** The unadapted estimator gives 4.5, 10.6, 18.3 and 24.9
  percent (mean absolute error 3.00 percentage points, with positive bias at 0 percent and downward compression at 30
  percent). The adapted estimator gives 0.0, 7.7, 19.0 and 29.6 percent (mean absolute error 0.94 percentage points).

## Reference

Liang, Weixin, Yaohui Zhang, Zhengxuan Wu, Haley Lepp, Wenlong Ji, Xuandong Zhao, Hancheng Cao, Sheng Liu, Siyu He,
Zhi Huang, Diyi Yang, Christopher Potts, Christopher D. Manning, and James Zou (2025), "Quantifying Large Language
Model Usage in Scientific Papers," *Nature Human Behaviour*, 9 (12), 2599 to 2609.
