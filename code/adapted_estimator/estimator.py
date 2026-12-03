"""Self-contained implementation of the adapted distributional estimator (steps A through E).

This module implements the five adaptations to the distributional mixture estimator of Liang et al. (2025) for
multi-journal, multi-section corpora, with each step switchable (all five enabled by default):
  A  Section-stratified word tables (strat=True): one word table per section; sentences from multiple sections are
     scored on their own section's table before entering the maximum-likelihood fit together.
  B  Apparatus removal on both sides (scrub=True): drops 29 citation and test-statistic tokens and words that occur
     only inside parenthetical citations "(Author 2019)" in each paragraph, filtering on post-removal sentence length.
  C  Empirical-Bayes journal word tables (eb=True): shrinks each journal's human word rate toward the section's
     pooled rate with prior strength kP, estimates one shared LLM log-odds shift delta per word against the
     journal-matched human baseline ptilde with prior strength kD, and shifts each journal's table by delta. kP and kD
     are chosen per section by leave-one-fold-out log-likelihood on the fit folds.
  D  Out-of-fold calibration (calib=True): computes out-of-fold log likelihood ratios on the fit folds, caps each log
     ratio at the 99.5th percentile of its section's human fit sentences (winsor=True), estimates one Platt slope b_s
     per section with journal intercepts and balanced human/LLM weights, and computes journal offsets a_js shrunk
     toward the section offset a_s via leave-one-fold-out cross-validation on the fit folds only (shrink_a=True).
  E  Journal-specific LLM shifts (eb_shift=True): shrinks each journal's model word rate from its own LLM reference
     sentences toward its step-C shared-shift rate q0_j = expit(logit(p_j) + delta) with one prior strength kE per
     section, q_j = (c_{Q,j} + kE * q0_j) / (n_{Q,j} + kE), chosen by leave-one-fold-out model log-likelihood across
     all journals at once; step D calibration then runs on top unchanged.

Only standard scientific Python packages are required: numpy, pandas and scipy.
"""
import re
import zlib
from collections import Counter

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit, logit

APPARATUS = frozenset({
    "et", "al", "p", "e", "g", "i", "cf", "viz", "ibid", "vol", "pp",
    "table", "tables", "figure", "figures", "fig", "appendix",
    "t", "f", "z", "r", "n", "m", "b", "sd", "se", "ci", "df", "chi",
})
CITATION = re.compile(r"\(([^()]*?\b(?:19|20)\d{2}[a-z]?\b[^()]*)\)")
WORD = re.compile(r"\b\w+\b")

KAPPA_P = (25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200, 102400)
KAPPA_D = (1, 3, 10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400)
KAPPA_E = (10, 25, 50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600, 51200, 102400, float("inf"))
WINSOR_PCT = 99.5
SHRINK_A = (0.0, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 320.0, 640.0, float("inf"))
DEFAULT_SEED = 20261202


# ------------------------------------------------------------------------------------------------- text utilities

def _hash_name(name):
    return zlib.crc32(name.encode("utf-8"))


def _canon_part(x):
    """Canonical string representation independent of NumPy 1.x vs 2.x scalar repr inside tuples."""
    if isinstance(x, (tuple, list)):
        return "|".join(_canon_part(v) for v in x)
    return str(x)


def _seed_of(base, *names):
    text = "|".join(_canon_part(x) for x in names)
    return (int(base) + zlib.crc32(text.encode("utf-8"))) % (2 ** 32)


def half_of(date_str):
    """Return 'YYYYH1' or 'YYYYH2' from an ISO date string 'YYYY-MM-DD', or '' if missing."""
    d = str(date_str or "")
    return f"{d[:4]}H{1 if d[5:7] and int(d[5:7]) <= 6 else 2}" if len(d) >= 7 else ""


def tokenize_sentence(text):
    """Lowercase word tokens matching Liang et al. (2025): \\b\\w+\\b with all-digit tokens dropped."""
    return [w for w in WORD.findall(str(text or "").lower()) if not w.isdigit()]


def citation_only(text):
    """Words in text that appear only inside parenthetical year citations such as '(Smith and Jones 2019)'."""
    low = str(text or "").lower()
    inside = Counter(w for m in CITATION.finditer(low) for w in WORD.findall(m.group(1)) if not w.isdigit())
    outside = set(w for w in WORD.findall(CITATION.sub(" ", low)) if not w.isdigit())
    return {w for w in inside if w not in outside}


def citation_by_sentence(text, sents):
    """For each tokenized sentence in sents, return the citation-only words of its paragraph in text."""
    paras = [p for p in re.split(r"\n+", str(text or "")) if p.strip()]
    sizes = [len([w for w in WORD.findall(p.lower()) if not w.isdigit()]) for p in paras]
    if not sizes or abs(sum(sizes) - sum(len(s) for s in sents)) > max(2, 0.02 * sum(sizes)):
        cite = citation_only(text)
        return [cite] * len(sents)
    cites = [citation_only(p) for p in paras]
    out, k, used = [], 0, 0
    for s in sents:
        while k < len(sizes) - 1 and used >= sizes[k]:
            used -= sizes[k]
            k += 1
        out.append(cites[k])
        used += len(s)
    return out


def equal_families(by_family, seed, name):
    """Balance multiple LLM families by drawing the smallest family's sentence count from each without replacement."""
    n = min(len(s) for s in by_family.values())
    out = []
    for fam in sorted(by_family):
        s = by_family[fam]
        rng = np.random.default_rng(_seed_of(seed, "pool", name, fam))
        idx = np.sort(rng.choice(len(s), size=n, replace=False))
        out.extend(s[i] for i in idx)
    return out


# ------------------------------------------------------------------------------------------------- data preparation

def _normalize_frame(df, kind):
    """Standardize a human or model sentence DataFrame into canonical columns."""
    req = {"journal", "year", "section"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"{kind} table is missing required columns: {sorted(missing)}")
    if "text" not in df.columns and "tokens" not in df.columns:
        raise ValueError(f"{kind} table must contain either a 'text' column or a 'tokens' column")

    out = pd.DataFrame(index=range(len(df)))
    out["kind"] = kind
    out["journal"] = df["journal"].astype(str).to_numpy()
    out["year"] = df["year"].astype(str).to_numpy()
    out["section"] = df["section"].astype(str).to_numpy()
    if "article_id" in df.columns:
        out["article_id"] = df["article_id"].astype(str).to_numpy()
    elif "doi" in df.columns:
        out["article_id"] = df["doi"].astype(str).to_numpy()
    else:
        out["article_id"] = np.array([f"{kind}_{i}" for i in range(len(df))], dtype=object)

    if "fold" in df.columns:
        out["fold"] = df["fold"].astype(str).to_numpy()
    elif "half" in df.columns:
        out["fold"] = df["half"].astype(str).to_numpy()
    elif "date" in df.columns:
        out["fold"] = np.array([half_of(d) or y for d, y in zip(df["date"], out["year"])], dtype=object)
    else:
        out["fold"] = out["year"].to_numpy()

    if "family" in df.columns:
        out["family"] = df["family"].astype(str).to_numpy()
    else:
        out["family"] = ""

    if "tokens" in df.columns:
        tokens = [list(x) for x in df["tokens"]]
    else:
        tokens = [tokenize_sentence(x) for x in df["text"]]

    if "citation_words" in df.columns:
        cites = [set(x) if x is not None else set() for x in df["citation_words"]]
    elif "paragraph_id" in df.columns and "text" in df.columns:
        para_text = {}
        for pid, txt in zip(df["paragraph_id"].astype(str), df["text"].astype(str)):
            para_text.setdefault(pid, []).append(txt)
        para_cites = {pid: citation_only(" ".join(parts)) for pid, parts in para_text.items()}
        cites = [para_cites[pid] for pid in df["paragraph_id"].astype(str)]
    elif "text" in df.columns:
        cites = [citation_only(x) for x in df["text"]]
    else:
        cites = [set() for _ in range(len(df))]

    out["length"] = [len(s) for s in tokens]
    out["length_s"] = [sum(1 for w in s if w not in c and w not in APPARATUS) for s, c in zip(tokens, cites)]
    return out, tokens, cites


def prepare_corpus(human_df, model_df=None, vocab=None):
    """Convert sentence DataFrames into sparse binary word-presence matrices X (raw) and XS (citation-scrubbed).

    Each input DataFrame has one row per sentence with required columns:
      journal, year, section, and text (or pre-tokenized tokens).
    Optional columns:
      article_id (or doi), fold (or half or date), family (for balancing multiple LLMs),
      paragraph_id (for paragraph-level citation scrubbing), citation_words (precomputed set per sentence).
    """
    frames, all_tokens, all_cites = [], [], []
    h_tab, h_tok, h_cite = _normalize_frame(human_df, "human")
    frames.append(h_tab)
    all_tokens.extend(h_tok)
    all_cites.extend(h_cite)
    if model_df is not None and len(model_df):
        m_tab, m_tok, m_cite = _normalize_frame(model_df, "model")
        frames.append(m_tab)
        all_tokens.extend(m_tok)
        all_cites.extend(m_cite)

    tab = pd.concat(frames, ignore_index=True)
    fixed_vocab = vocab is not None
    vocab_map = dict(vocab) if fixed_vocab else {}
    ind, ind_s, ptr, ptr_s = [], [], [0], [0]
    for s, cite in zip(all_tokens, all_cites):
        if fixed_vocab:
            ids = sorted({vocab_map[w] for w in s if w in vocab_map})
            ids_s = sorted({vocab_map[w] for w in s if w in vocab_map and w not in cite})
        else:
            ids = sorted({vocab_map.setdefault(w, len(vocab_map)) for w in s})
            ids_s = sorted({vocab_map[w] for w in s if w not in cite})
        ind.extend(ids)
        ptr.append(len(ind))
        ind_s.extend(ids_s)
        ptr_s.append(len(ind_s))

    shape = (len(tab), len(vocab_map))
    X = sparse.csr_matrix((np.ones(len(ind), np.float32), np.asarray(ind, np.int32), np.asarray(ptr, np.int64)), shape)
    XS = sparse.csr_matrix((np.ones(len(ind_s), np.float32), np.asarray(ind_s, np.int32), np.asarray(ptr_s, np.int64)),
                           shape)
    words = np.empty(len(vocab_map), dtype=object)
    for w, i in vocab_map.items():
        words[i] = w
    return dict(
        tab=tab,
        X=X,
        XS=XS,
        words=words,
        vocab=vocab_map,
        apparatus=np.isin(words, list(APPARATUS)),
    )


# ------------------------------------------------------------------------------------------------- core math

def _counts(Xm, idx, cols=None):
    sub = Xm[np.asarray(idx, np.int64)]
    c = np.asarray(sub.sum(axis=0)).ravel().astype(float)
    return c if cols is None else c[cols]


def _fit_tables(corpus, journals, strat, scrub, eb, h, q, kP=None, kD=None, eb_shift=False, kE=None):
    """Word probability tables for one section key: {journal or '*': (cols, logP, log1-P, logQ, log1-Q)}."""
    t = corpus["tab"]
    Xm = corpus["XS"] if scrub else corpus["X"]
    L = t["length_s" if scrub else "length"].to_numpy()
    h = np.asarray(h, np.int64)
    q = np.asarray(q, np.int64)
    h = h[L[h] > 1]
    q = q[L[q] > 1]
    raw_h, raw_q = _counts(Xm, h), _counts(Xm, q)
    ok = (raw_h >= 5) & ((raw_q >= 3) | bool(eb))
    if scrub:
        ok &= ~corpus["apparatus"]
    if not eb:
        p = raw_h / len(h)
        qq = raw_q / len(q)
        ok &= (p > 0) & (p < 1) & (qq > 0) & (qq < 1)
        cols = np.flatnonzero(ok)
        return {"*": (cols, np.log(p[cols]), np.log1p(-p[cols]), np.log(qq[cols]), np.log1p(-qq[cols]))}

    cols = np.flatnonzero(ok)
    hj = t["journal"].to_numpy()[h]
    C = raw_h[cols]
    pbar = (C + 1.0) / (len(h) + 2.0)
    pj = {}
    for j in journals:
        sel = h[hj == j]
        cj = _counts(Xm, sel, cols) if len(sel) else np.zeros(len(cols))
        pj[j] = (cj + kP * pbar) / (len(sel) + kP)
    qj_src = t["journal"].to_numpy()[q]
    share = {j: float(np.mean(qj_src == j)) for j in journals}
    tot_share = sum(share.values())
    if tot_share > 0:
        ptilde = sum(share[j] * pj[j] for j in journals) / tot_share
    else:
        ptilde = pbar
    qshr = (raw_q[cols] + kD * ptilde) / (len(q) + kD)
    delta = logit(qshr) - logit(ptilde)
    eb_shift = bool(eb_shift)
    if eb_shift and kE is None:
        raise ValueError("kE is required when eb_shift is True")
    kE_f = float(kE) if eb_shift else float("inf")
    out = {}
    for j in journals:
        qj0 = expit(logit(pj[j]) + delta)
        if eb_shift and not np.isinf(kE_f):
            sel_q = q[qj_src == j]
            cqj = _counts(Xm, sel_q, cols) if len(sel_q) else np.zeros(len(cols))
            qj = (cqj + kE_f * qj0) / (len(sel_q) + kE_f)
        else:
            qj = qj0
        out[j] = (cols, np.log(pj[j]), np.log1p(-pj[j]), np.log(qj), np.log1p(-qj))
    return out


def _fit_slope_simple(lh, lq):
    """Single-intercept logistic regression slope (used inside leave-fold-out offset shrinkage CV)."""
    x = np.concatenate([lh, lq])
    y = np.concatenate([np.zeros(len(lh)), np.ones(len(lq))])

    def nll_grad(th):
        z = th[0] + th[1] * x
        p = expit(z)
        diff = p - y
        return float(np.sum(np.logaddexp(0.0, z) - y * z)), np.array([float(np.sum(diff)), float(np.dot(diff, x))])

    res = minimize(nll_grad, x0=[0.0, 0.5], jac=True, method="L-BFGS-B", bounds=[(None, None), (1e-3, 5.0)])
    return float(res.x[1])


def _choose_offset_shrinkage(lh_all, lq_all, jn_all, fh_all, fq_all, art_all, journals, avail_folds, do_winsor):
    """Choose the Empirical-Bayes prior strength kappa_a (in articles) strictly by leave-one-fold-out CV on fit folds."""
    if len(avail_folds) < 2:
        return 0.0
    loss = {ka: 0.0 for ka in SHRINK_A}
    n_cells = 0
    for f_eval in avail_folds:
        tr_h = fh_all != f_eval
        te_h = fh_all == f_eval
        tr_q = fq_all != f_eval
        if not tr_h.any() or not te_h.any() or not tr_q.any():
            continue
        cap_tr = float(np.percentile(lh_all[tr_h], WINSOR_PCT)) if do_winsor else None
        lh_tr = np.minimum(lh_all[tr_h], cap_tr) if do_winsor else lh_all[tr_h]
        lq_tr = np.minimum(lq_all[tr_q], cap_tr) if do_winsor else lq_all[tr_q]
        b_tr = _fit_slope_simple(lh_tr, lq_tr)
        a_sec_tr = float(-(np.logaddexp.reduce(b_tr * lh_tr) - np.log(len(lh_tr))))
        for j in journals:
            mj_tr = tr_h & (jn_all == j)
            mj_te = te_h & (jn_all == j)
            if mj_tr.sum() < 10 or mj_te.sum() < 10:
                continue
            lj_tr = np.minimum(lh_all[mj_tr], cap_tr) if do_winsor else lh_all[mj_tr]
            lj_te = np.minimum(lh_all[mj_te], cap_tr) if do_winsor else lh_all[mj_te]
            a_raw_tr = float(-(np.logaddexp.reduce(b_tr * lj_tr) - np.log(len(lj_tr))))
            a_star_te = float(-(np.logaddexp.reduce(b_tr * lj_te) - np.log(len(lj_te))))
            m_tr = len(set(art_all[mj_tr]))
            m_te = len(set(art_all[mj_te]))
            n_cells += 1
            for ka in SHRINK_A:
                w = 0.0 if np.isinf(ka) else (m_tr / (m_tr + ka) if (m_tr + ka) > 0 else 0.0)
                a_pred = w * a_raw_tr + (1.0 - w) * a_sec_tr
                loss[ka] += m_te * (a_pred - a_star_te) ** 2
    if n_cells == 0:
        return float("inf")
    return min(SHRINK_A, key=lambda ka: (loss[ka], ka))


def estimate_share(lp, lq, weights=None):
    """Maximum-likelihood LLM share alpha in [0, 1] maximizing sum(w * log((1 - a) + a * exp(lq - lp)))."""
    diff = np.clip(np.asarray(lq, float) - np.asarray(lp, float), -50.0, 50.0)
    if not len(diff):
        return float("nan")
    r = np.exp(diff)
    w = np.ones(len(r), dtype=float) if weights is None else np.asarray(weights, float)
    w = w / w.sum()
    res = minimize(lambda a: -np.sum(w * np.log((1.0 - a[0]) + a[0] * r)), x0=[0.5], method="L-BFGS-B", bounds=[(0, 1)])
    return float(res.x[0]) if res.success else float("nan")


def mean_lr_minus_1(lp, lq, weights=None):
    """Unconstrained mean likelihood ratio minus 1 (0 when text matches the human fit; negative values show what the
    zero bound of alpha_mle cannot show)."""
    diff = np.clip(np.asarray(lq, float) - np.asarray(lp, float), -50.0, 50.0)
    if not len(diff):
        return float("nan")
    r = np.exp(diff) - 1.0
    if weights is None:
        return float(np.mean(r))
    w = np.asarray(weights, float)
    return float(np.sum((w / w.sum()) * r))


def _interval(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if len(v) else (float("nan"), float("nan"))


def article_bootstrap(lp, lq, articles, n_boot=200, seed=DEFAULT_SEED, weights=None):
    """Article-cluster bootstrap 95 percent intervals for alpha_mle and mean_lr_minus_1."""
    lp = np.asarray(lp, float)
    lq = np.asarray(lq, float)
    w = None if weights is None else np.asarray(weights, float)
    codes, inv = np.unique(np.asarray(articles, dtype=object).astype(str), return_inverse=True)
    mem = [np.flatnonzero(inv == k) for k in range(len(codes))]
    rng = np.random.default_rng(seed)
    a_draws, r_draws = [], []
    for _ in range(n_boot):
        idx = np.concatenate([mem[k] for k in rng.integers(0, len(mem), size=len(mem))])
        w_s = None if w is None else w[idx]
        a_draws.append(estimate_share(lp[idx], lq[idx], w_s))
        r_draws.append(mean_lr_minus_1(lp[idx], lq[idx], w_s))
    return _interval(a_draws), _interval(r_draws)


# ------------------------------------------------------------------------------------------------- estimator class

class AdaptedEstimator:
    """Adapted distributional estimator (steps A, B, C, D and E) for multi-journal, multi-section corpora.

    Parameters
    ----------
    strat : bool, default True
        Step A: fit one word table per section rather than pooling sections into one table.
    scrub : bool, default True
        Step B: remove apparatus words and parenthetical citation-only words on both sides before counting.
    eb : bool, default True
        Step C: Empirical-Bayes journal human tables with one shared LLM shift delta per word.
    eb_shift : bool, default True
        Step E: shrink each journal's LLM word rate from its own reference sentences toward its step-C shared-shift
        rate with one prior strength kE per section (requires eb=True).
    calib : bool, default True
        Step D: out-of-fold calibration (slope b_s and journal offsets a_js).
    winsor : bool, default True
        Within step D, cap each sentence's log ratio at the 99.5th human fit percentile per section.
    shrink_a : bool, default True
        Within step D, shrink each journal's offset a_js toward its section offset a_s via fit-fold CV.
    seed : int, default 20261202
        Random seed used for equalizing multiple LLM families and bootstrap sampling.
    """

    def __init__(self, strat=True, scrub=True, eb=True, eb_shift=True, calib=True, winsor=True, shrink_a=True,
                 seed=DEFAULT_SEED):
        self.strat = bool(strat)
        self.scrub = bool(scrub)
        self.eb = bool(eb)
        self.eb_shift = bool(eb_shift) and self.eb
        self.calib = bool(calib)
        self.winsor = bool(winsor)
        self.shrink_a = bool(shrink_a)
        self.seed = int(seed)
        self.fitted_ = False

    def _sec_keys(self, sections):
        return list(sections) if self.strat else ["front"]

    @staticmethod
    def _in_key(tab, idx, key):
        if key == "front":
            return idx
        return idx[tab["section"].to_numpy()[idx] == key]

    def _select_fit_sides(self, corpus, fit_years, sections, family="pooled"):
        t = corpus["tab"]
        insec = t["section"].isin(list(sections))
        infit = t["year"].isin([str(y) for y in fit_years])
        h = t.index[(t["kind"] == "human") & infit & insec].to_numpy()
        mod_fams = sorted(f for f in set(t["family"][t["kind"] == "model"]) if f)
        qs = []
        for s in sections:
            if not mod_fams:
                rows = t.index[(t["kind"] == "model") & infit & (t["section"] == s)].to_numpy()
                if len(rows):
                    qs.append(rows)
            else:
                by_fam = {}
                for fam in mod_fams:
                    by_fam[fam] = list(t.index[(t["kind"] == "model") & (t["family"] == fam) & infit
                                               & (t["section"] == s)])
                by_fam = {f: x for f, x in by_fam.items() if x}
                if not by_fam:
                    continue
                if family == "pooled":
                    qs.append(np.asarray(equal_families(by_fam, self.seed, "variants|fit|" + s), np.int64))
                elif family in by_fam:
                    qs.append(np.asarray(by_fam[family], np.int64))
        q = np.concatenate(qs) if qs else np.array([], np.int64)
        return h, q

    def _build_tables_from_sides(self, corpus, h, q, kP, kD, kE=None):
        def per(x, k):
            return x.get(k) if isinstance(x, dict) else x

        t = corpus["tab"]
        return {
            k: _fit_tables(
                corpus, self.journals_, self.strat, self.scrub, self.eb,
                self._in_key(t, h, k), self._in_key(t, q, k), per(kP, k), per(kD, k),
                eb_shift=self.eb_shift, kE=per(kE, k),
            )
            for k in self.section_keys_
        }

    def _tune_kappas(self, corpus, h_all, q_all, fit_folds):
        t = corpus["tab"]
        Xm = corpus["XS"] if self.scrub else corpus["X"]
        L = t["length_s" if self.scrub else "length"].to_numpy()
        ff = t["fold"].to_numpy()
        jn = t["journal"].to_numpy()
        llP, llD, llE = Counter(), Counter(), Counter()
        folds = []
        for fx in fit_folds:
            h_tr = h_all[ff[h_all] != fx]
            q_tr = q_all[ff[q_all] != fx]
            h_te = h_all[(ff[h_all] == fx) & (L[h_all] > 1)]
            q_te = q_all[(ff[q_all] == fx) & (L[q_all] > 1)]
            folds.append((h_tr, q_tr, h_te, q_te))

        def loglik(tb, rows, which):
            tot = 0.0
            for j in self.journals_:
                sel = rows[jn[rows] == j]
                if len(sel):
                    cols, lP, l1P, lQ, l1Q = tb[j]
                    a, b = (lP, l1P) if which == "P" else (lQ, l1Q)
                    tot += float((Xm[sel][:, cols] @ (a - b)).sum() + len(sel) * b.sum())
            return tot

        kP, kD, kE = {}, {}, {}
        for k in self.section_keys_:
            for h_tr, q_tr, h_te, _q_te in folds:
                for x in KAPPA_P:
                    tb = _fit_tables(corpus, self.journals_, self.strat, self.scrub, self.eb,
                                     self._in_key(t, h_tr, k), self._in_key(t, q_tr, k), x, KAPPA_D[2],
                                     eb_shift=False)
                    llP[(k, x)] += loglik(tb, self._in_key(t, h_te, k), "P")
            kP[k] = max(KAPPA_P, key=lambda x: llP[(k, x)])
            for h_tr, q_tr, _h_te, q_te in folds:
                for x in KAPPA_D:
                    tb = _fit_tables(corpus, self.journals_, self.strat, self.scrub, self.eb,
                                     self._in_key(t, h_tr, k), self._in_key(t, q_tr, k), kP[k], x,
                                     eb_shift=False)
                    llD[(k, x)] += loglik(tb, self._in_key(t, q_te, k), "Q")
            kD[k] = max(KAPPA_D, key=lambda x: llD[(k, x)])
            if self.eb_shift:
                for h_tr, q_tr, _h_te, q_te in folds:
                    for x in KAPPA_E:
                        tb = _fit_tables(corpus, self.journals_, self.strat, self.scrub, self.eb,
                                         self._in_key(t, h_tr, k), self._in_key(t, q_tr, k), kP[k], kD[k],
                                         eb_shift=True, kE=x)
                        llE[(k, x)] += loglik(tb, self._in_key(t, q_te, k), "Q")
                best_e = max(KAPPA_E, key=lambda x: llE[(k, x)])
                kE[k] = "inf" if np.isinf(best_e) else int(best_e)
        return kP, kD, (kE if self.eb_shift else None)

    def _raw_scores_on_corpus(self, corpus, tables_map, idx, journal=None):
        t = corpus["tab"]
        Xm = corpus["XS"] if self.scrub else corpus["X"]
        idx = np.asarray(idx, np.int64)
        if not len(idx):
            return np.array([]), np.array([]), np.array([], dtype=object), np.array([], dtype=object)
        sec = t["section"].to_numpy()[idx] if self.strat else np.full(len(idx), "front", dtype=object)
        jn = t["journal"].to_numpy()[idx] if journal is None else np.full(len(idx), journal, dtype=object)
        lp, lq = np.zeros(len(idx)), np.zeros(len(idx))
        for s in np.unique(sec):
            tb = tables_map[s]
            for j in (np.unique(jn) if self.eb else ["*"]):
                m = (sec == s) & ((jn == j) if self.eb else True)
                if not m.any():
                    continue
                key = j if (self.eb and j in tb) else (next(iter(tb)) if self.eb else "*")
                cols, lP, l1P, lQ, l1Q = tb[key]
                Xs = Xm[idx[m]][:, cols]
                lp[m] = np.asarray(Xs @ (lP - l1P)).ravel() + l1P.sum()
                lq[m] = np.asarray(Xs @ (lQ - l1Q)).ravel() + l1Q.sum()
        return lp, lq, sec, jn

    def _calibrate(self, corpus, h_all, q_all, h_art_all, fit_folds, kP, kD, kE=None, leave_out_folds=()):
        t = corpus["tab"]
        L = t["length"].to_numpy()
        ff = t["fold"].to_numpy()
        mh_len = L[h_all] > 1
        mq_len = L[q_all] > 1
        h_all, h_art_all = h_all[mh_len], h_art_all[mh_len]
        q_all = q_all[mq_len]
        l_h = np.full(len(h_all), np.nan)
        l_q = np.full(len(q_all), np.nan)
        for fx in fit_folds:
            tb_fx = self._build_tables_from_sides(corpus, h_all[ff[h_all] != fx], q_all[ff[q_all] != fx],
                                                  kP, kD, kE=kE)
            mh, mq = ff[h_all] == fx, ff[q_all] == fx
            if mh.any():
                u, inv = np.unique(h_all[mh], return_inverse=True)
                a, b, _s, _j = self._raw_scores_on_corpus(corpus, tb_fx, u)
                l_h[mh] = (b - a)[inv]
            if mq.any():
                u, inv = np.unique(q_all[mq], return_inverse=True)
                a, b, _s, _j = self._raw_scores_on_corpus(corpus, tb_fx, u)
                l_q[mq] = (b - a)[inv]

        sec_h = t["section"].to_numpy()[h_all] if self.strat else np.full(len(h_all), "front", dtype=object)
        sec_q = t["section"].to_numpy()[q_all] if self.strat else np.full(len(q_all), "front", dtype=object)
        jn_h = t["journal"].to_numpy()[h_all]
        jn_q = t["journal"].to_numpy()[q_all]
        fh, fq = ff[h_all], ff[q_all]

        def params(drop):
            bs, a, a_sec, cap, shrink_a_map, a_raw = {}, {}, {}, {}, {}, {}
            uh, uq = fh != drop, fq != drop
            avail_folds = [f for f in fit_folds if f != drop]
            for s in self.section_keys_:
                mh = (sec_h == s) & uh & np.isfinite(l_h)
                mq = (sec_q == s) & uq & np.isfinite(l_q)
                if not mh.any() or not mq.any():
                    bs[s], a_sec[s], cap[s], shrink_a_map[s] = 1.0, 0.0, None, 0.0
                    continue
                cap_s = float(np.percentile(l_h[mh], WINSOR_PCT)) if self.winsor else None
                cap[s] = cap_s

                def wins(z, cap_s=cap_s):
                    return np.minimum(z, cap_s) if cap_s is not None else z

                both = sorted(set(jn_h[mh]) & set(jn_q[mq]))
                if both:
                    mh2, mq2 = mh & np.isin(jn_h, both), mq & np.isin(jn_q, both)
                    x = np.concatenate([wins(l_h[mh2]), wins(l_q[mq2])])
                    y = np.concatenate([np.zeros(mh2.sum()), np.ones(mq2.sum())])
                    g = np.concatenate([jn_h[mh2], jn_q[mq2]])
                    gi = np.searchsorted(both, g)
                    wt = np.empty(len(x))
                    for k in range(len(both)):
                        for yy in (0, 1):
                            m = (gi == k) & (y == yy)
                            wt[m] = 0.5 / max(m.sum(), 1)
                    x = np.clip(x, -50.0, 50.0)

                    def nll(th):
                        z = th[gi] + th[-1] * x
                        return float(np.sum(wt * (np.logaddexp(0.0, z) - y * z)))

                    res = minimize(nll, x0=np.r_[np.zeros(len(both)), 0.5], method="L-BFGS-B",
                                   bounds=[(None, None)] * len(both) + [(1e-3, 5.0)])
                    bs[s] = float(res.x[-1])
                else:
                    x = np.clip(np.concatenate([wins(l_h[mh]), wins(l_q[mq])]), -50.0, 50.0)
                    y = np.concatenate([np.zeros(mh.sum()), np.ones(mq.sum())])
                    wt = np.where(y == 0, 0.5 / max(mh.sum(), 1), 0.5 / max(mq.sum(), 1))

                    def nll_single(th):
                        z = th[0] + th[1] * x
                        return float(np.sum(wt * (np.logaddexp(0.0, z) - y * z)))

                    res = minimize(nll_single, x0=[0.0, 0.5], method="L-BFGS-B", bounds=[(None, None), (1e-3, 5.0)])
                    bs[s] = float(res.x[1])

                lh = wins(l_h[mh])
                a_sec[s] = float(-(np.logaddexp.reduce(bs[s] * lh) - np.log(len(lh))))
                min_n = 10 if self.shrink_a else 50
                m_counts = {}
                for j in self.journals_:
                    mj = mh & (jn_h == j)
                    if mj.sum() >= min_n:
                        lj = wins(l_h[mj])
                        a_raw[(j, s)] = float(-(np.logaddexp.reduce(bs[s] * lj) - np.log(len(lj))))
                        m_counts[j] = len(set(h_art_all[mj]))
                if self.shrink_a:
                    ka = _choose_offset_shrinkage(
                        l_h[mh], l_q[mq], jn_h[mh], fh[mh], fq[mq], h_art_all[mh],
                        self.journals_, avail_folds, do_winsor=self.winsor,
                    )
                    shrink_a_map[s] = ka
                    for j in self.journals_:
                        if (j, s) in a_raw:
                            m_j = m_counts[j]
                            w_j = 0.0 if np.isinf(ka) else (m_j / (m_j + ka) if (m_j + ka) > 0 else 0.0)
                            a[(j, s)] = float(w_j * a_raw[(j, s)] + (1.0 - w_j) * a_sec[s])
                else:
                    shrink_a_map[s] = 0.0
                    for j in self.journals_:
                        if (j, s) in a_raw:
                            a[(j, s)] = a_raw[(j, s)]
            return dict(b=bs, a=a, a_sec=a_sec, cap=(cap if self.winsor else None),
                        shrink_a=shrink_a_map, a_raw=a_raw)

        return {f: params(f) for f in (None,) + tuple(leave_out_folds)}

    def fit(self, human_df, model_df, fit_years=None, sections=None, journals=None, kP=None, kD=None, kE=None,
            family="pooled", leave_out_folds=()):
        """Fit word tables (steps A, B, C and E) and out-of-fold calibration (step D) on fit_years."""
        corpus = prepare_corpus(human_df, model_df)
        return self.fit_corpus(corpus, fit_years=fit_years, sections=sections, journals=journals,
                               kP=kP, kD=kD, kE=kE, family=family, leave_out_folds=leave_out_folds)

    def fit_corpus(self, corpus, fit_years=None, sections=None, journals=None, kP=None, kD=None, kE=None,
                   family="pooled", leave_out_folds=()):
        """Fit directly on a prebuilt corpus dict returned by prepare_corpus()."""
        t = corpus["tab"]
        if fit_years is None:
            fit_years = sorted(set(t["year"][t["kind"] == "model"])) or sorted(set(t["year"][t["kind"] == "human"]))
        self.fit_years_ = tuple(str(y) for y in fit_years)
        if sections is None:
            sections = tuple(sorted(set(t["section"][t["kind"] == "human"])))
        self.sections_ = tuple(sections)
        self.section_keys_ = self._sec_keys(self.sections_)
        if journals is None:
            journals = sorted(set(t["journal"][t["kind"] == "human"]))
        self.journals_ = list(journals)
        self.family_ = family
        self.vocab_ = dict(corpus["vocab"])
        self.words_ = corpus["words"]
        self.apparatus_ = corpus["apparatus"]

        h_all, q_all = self._select_fit_sides(corpus, self.fit_years_, self.sections_, family=family)
        if not len(h_all) or not len(q_all):
            raise ValueError("fit requires non-empty human and model sentences in fit_years and sections")
        ff = t["fold"].to_numpy()
        self.fit_folds_ = tuple(sorted(set(ff[h_all]) & set(ff[q_all])))
        need_tune = self.eb and (kP is None or kD is None or (self.eb_shift and kE is None))
        if need_tune or self.calib:
            if len(self.fit_folds_) < 2:
                raise ValueError("At least 2 distinct fit folds (e.g. half-years or years) are needed for "
                                 "cross-validation and out-of-fold calibration")

        if self.eb:
            if need_tune:
                t_kP, t_kD, t_kE = self._tune_kappas(corpus, h_all, q_all, self.fit_folds_)
                if kP is None:
                    kP = t_kP
                if kD is None:
                    kD = t_kD
                if self.eb_shift and kE is None:
                    kE = t_kE
            self.kP_, self.kD_ = kP, kD
            self.kE_ = kE if self.eb_shift else None
        else:
            self.kP_, self.kD_, self.kE_ = None, None, None

        self.models_ = {}
        for fx in (None,) + tuple(leave_out_folds):
            h_use = h_all if fx is None else h_all[ff[h_all] != fx]
            q_use = q_all if fx is None else q_all[ff[q_all] != fx]
            self.models_[fx] = dict(tables=self._build_tables_from_sides(
                corpus, h_use, q_use, self.kP_, self.kD_, kE=self.kE_,
            ))

        if self.calib:
            h_art_all = t["article_id"].to_numpy()[h_all]
            cal = self._calibrate(corpus, h_all, q_all, h_art_all, self.fit_folds_, self.kP_, self.kD_,
                                  kE=self.kE_, leave_out_folds=leave_out_folds)
            for fx, m in self.models_.items():
                m.update(cal[fx])

        self._fit_corpus_ = corpus
        self._fit_h_ = h_all
        self._fit_q_ = q_all
        self.fitted_ = True
        return self

    def score_corpus(self, corpus, idx, journal=None, leave_out_fold=None):
        """Return (lp, lq) for sentence row indices idx in corpus (using the fitted vocabulary)."""
        if not self.fitted_:
            raise RuntimeError("Call fit() before scoring")
        m = self.models_[leave_out_fold]
        lp, lq, sec, jn = self._raw_scores_on_corpus(corpus, m["tables"], idx, journal=journal)
        if not self.calib or not len(lp):
            return lp, lq
        l = lq - lp
        cap_map = m.get("cap")
        if self.winsor and cap_map:
            cap = np.array([cap_map.get(s, np.inf) for s in sec], dtype=float)
            cap = np.where(np.isnan(cap), np.inf, cap)
            l = np.minimum(l, cap)
        a = np.array([m["a"].get((j, s), m["a_sec"][s]) for j, s in zip(jn, sec)])
        b = np.array([m["b"][s] for s in sec])
        return np.zeros(len(l)), np.clip(a + b * l, -50.0, 50.0)

    def score_dataframe(self, df, journal=None, leave_out_fold=None):
        """Score a sentence DataFrame and return (lp, lq, kept_positions) for sentences with length > 1."""
        if not self.fitted_:
            raise RuntimeError("Call fit() before scoring")
        c = prepare_corpus(df, model_df=None, vocab=self.vocab_)
        keep = np.flatnonzero(c["tab"]["length"].to_numpy() > 1)
        if not len(keep):
            return np.array([]), np.array([]), keep
        lp, lq = self.score_corpus(c, keep, journal=journal, leave_out_fold=leave_out_fold)
        return lp, lq, keep

    def estimate_dataframe(self, df, n_boot=200, journal=None, leave_out_fold=None, seed=None):
        """Estimate alpha_mle, unconstrained R - 1, and article-cluster 95 percent intervals for one group DataFrame."""
        lp, lq, keep = self.score_dataframe(df, journal=journal, leave_out_fold=leave_out_fold)
        if not len(keep):
            return dict(n_articles=0, n_sentences=0, alpha_mle=float("nan"), lo_article=float("nan"),
                        hi_article=float("nan"), rbar_minus_1=float("nan"), rbar_lo=float("nan"),
                        rbar_hi=float("nan"))
        if "article_id" in df.columns:
            arts = df["article_id"].astype(str).to_numpy()[keep]
        elif "doi" in df.columns:
            arts = df["doi"].astype(str).to_numpy()[keep]
        else:
            arts = np.array([str(i) for i in keep], dtype=object)
        val = estimate_share(lp, lq)
        rbar = mean_lr_minus_1(lp, lq)
        if n_boot and n_boot > 0:
            (lo, hi), (r_lo, r_hi) = article_bootstrap(lp, lq, arts, n_boot=n_boot,
                                                       seed=self.seed if seed is None else seed)
        else:
            lo = hi = r_lo = r_hi = float("nan")
        return dict(
            n_articles=int(len(set(arts))),
            n_sentences=int(len(keep)),
            alpha_mle=val,
            lo_article=lo,
            hi_article=hi,
            rbar_minus_1=rbar,
            rbar_lo=r_lo,
            rbar_hi=r_hi,
        )

    def estimate_by_group(self, df, group_cols=("journal", "year"), n_boot=200, outer_boot=False, seed=None):
        """Estimate every (journal, year) or custom group in df, returning a summary DataFrame.

        When outer_boot=True, each bootstrap draw also resamples the fit-period human articles stratified by
        (journal, fold) and model articles stratified by fold, refitting word tables and calibration in each draw.
        """
        if not self.fitted_:
            raise RuntimeError("Call fit() before estimating")
        base_seed = self.seed if seed is None else int(seed)
        c_tgt = prepare_corpus(df, model_df=None, vocab=self.vocab_)
        t_tgt = c_tgt["tab"]
        cols = list(group_cols)
        group_keys_df = df.reset_index(drop=True)
        grouped = group_keys_df.groupby(cols, sort=True, observed=True).indices

        groups = {}
        for gkey, pos in grouped.items():
            pos = np.asarray(pos, np.int64)
            keep = pos[t_tgt["length"].to_numpy()[pos] > 1]
            if not len(keep):
                continue
            arts = t_tgt["article_id"].to_numpy()[keep]
            lp, lq = self.score_corpus(c_tgt, keep)
            val = estimate_share(lp, lq)
            rbar = mean_lr_minus_1(lp, lq)
            groups[gkey] = dict(keep=keep, arts=arts, lp=lp, lq=lq, val=val, rbar=rbar)

        rows = []
        if not outer_boot or not n_boot:
            for gkey, g in groups.items():
                if n_boot and n_boot > 0:
                    s_g = _seed_of(base_seed, "group", gkey)
                    (lo, hi), (r_lo, r_hi) = article_bootstrap(g["lp"], g["lq"], g["arts"], n_boot=n_boot, seed=s_g)
                else:
                    lo = hi = r_lo = r_hi = float("nan")
                rec = dict(zip(cols, gkey if isinstance(gkey, tuple) else (gkey,)))
                rec.update(
                    n_articles=int(len(set(g["arts"]))),
                    n_sentences=int(len(g["keep"])),
                    alpha_mle=g["val"],
                    lo_article=lo,
                    hi_article=hi,
                    rbar_minus_1=g["rbar"],
                    rbar_lo=r_lo,
                    rbar_hi=r_hi,
                )
                rows.append(rec)
            return pd.DataFrame(rows)

        # Outer article-cluster bootstrap: refit tables and calibration in each draw
        target_samples = {}
        for gkey, g in groups.items():
            codes, inv = np.unique(g["arts"].astype(str), return_inverse=True)
            mem = [np.flatnonzero(inv == k) for k in range(len(codes))]
            rng_t = np.random.default_rng(_seed_of(base_seed, "group", gkey))
            target_samples[gkey] = [
                np.concatenate([mem[k] for k in rng_t.integers(0, len(mem), size=len(mem))])
                for _ in range(n_boot)
            ]

        all_keep = np.unique(np.concatenate([g["keep"] for g in groups.values()]))
        pos_map = {gkey: np.searchsorted(all_keep, g["keep"]) for gkey, g in groups.items()}
        a_draws = {gkey: [] for gkey in groups}
        r_draws = {gkey: [] for gkey in groups}

        c_fit = self._fit_corpus_
        t_fit = c_fit["tab"]
        h_idx = self._fit_h_
        q_idx = self._fit_q_
        jn_fit = t_fit["journal"].to_numpy()
        ff_fit = t_fit["fold"].to_numpy()
        art_fit = t_fit["article_id"].to_numpy()
        fam_fit = t_fit["family"].to_numpy()
        mod_fams = sorted(f for f in set(fam_fit[q_idx]) if f)

        h_strata = {}
        for i in h_idx:
            h_strata.setdefault((jn_fit[i], ff_fit[i]), {}).setdefault(art_fit[i], []).append(i)
        q_strata = {}
        for i in q_idx:
            q_strata.setdefault(ff_fit[i], {}).setdefault(art_fit[i], {}).setdefault(fam_fit[i], []).append(i)

        for b in range(n_boot):
            rng_b = np.random.default_rng(_seed_of(base_seed, "outer_boot", b))
            h_parts, h_art_parts, ac = [], [], 0
            for key in sorted(h_strata):
                by_art = h_strata[key]
                ids = sorted(by_art)
                for k in rng_b.integers(0, len(ids), size=len(ids)):
                    rr = by_art[ids[k]]
                    h_parts.append(np.asarray(rr, np.int64))
                    h_art_parts.append(np.full(len(rr), ac, np.int64))
                    ac += 1
            h_b = np.concatenate(h_parts)
            h_art_b = np.concatenate(h_art_parts)

            if mod_fams:
                by_fam = {f: [] for f in mod_fams}
                for fkey in sorted(q_strata):
                    by_art = q_strata[fkey]
                    ids = sorted(by_art)
                    for k in rng_b.integers(0, len(ids), size=len(ids)):
                        for f, rr in by_art[ids[k]].items():
                            if f in by_fam:
                                by_fam[f].extend(rr)
                non_empty = {f: rr for f, rr in by_fam.items() if rr}
                if self.family_ == "pooled":
                    q_b = np.asarray(equal_families(non_empty, _seed_of(base_seed, "outer_boot", b), f"boot|{b}"),
                                     np.int64)
                else:
                    q_b = np.asarray(by_fam[self.family_], np.int64)
            else:
                q_parts = []
                for fkey in sorted(q_strata):
                    by_art = q_strata[fkey]
                    ids = sorted(by_art)
                    for k in rng_b.integers(0, len(ids), size=len(ids)):
                        for f in sorted(by_art[ids[k]]):
                            q_parts.extend(by_art[ids[k]][f])
                q_b = np.asarray(q_parts, np.int64)

            m_b = dict(tables=self._build_tables_from_sides(c_fit, h_b, q_b, self.kP_, self.kD_, kE=self.kE_))
            if self.calib:
                m_b.update(self._calibrate(c_fit, h_b, q_b, h_art_b, self.fit_folds_, self.kP_, self.kD_,
                                           kE=self.kE_)[None])

            lp_raw, lq_raw, sec, jn = self._raw_scores_on_corpus(c_tgt, m_b["tables"], all_keep)
            if self.calib and len(lp_raw):
                l = lq_raw - lp_raw
                cap_map = m_b.get("cap")
                if self.winsor and cap_map:
                    cap = np.array([cap_map.get(s, np.inf) for s in sec], dtype=float)
                    cap = np.where(np.isnan(cap), np.inf, cap)
                    l = np.minimum(l, cap)
                a_v = np.array([m_b["a"].get((j, s), m_b["a_sec"][s]) for j, s in zip(jn, sec)])
                b_v = np.array([m_b["b"][s] for s in sec])
                lp_all, lq_all = np.zeros(len(l)), np.clip(a_v + b_v * l, -50.0, 50.0)
            else:
                lp_all, lq_all = lp_raw, lq_raw

            for gkey in groups:
                p = pos_map[gkey]
                s = target_samples[gkey][b]
                lp_s, lq_s = lp_all[p[s]], lq_all[p[s]]
                a_draws[gkey].append(estimate_share(lp_s, lq_s))
                r_draws[gkey].append(mean_lr_minus_1(lp_s, lq_s))

        for gkey, g in groups.items():
            lo, hi = _interval(a_draws[gkey])
            r_lo, r_hi = _interval(r_draws[gkey])
            rec = dict(zip(cols, gkey if isinstance(gkey, tuple) else (gkey,)))
            rec.update(
                n_articles=int(len(set(g["arts"]))),
                n_sentences=int(len(g["keep"])),
                alpha_mle=g["val"],
                lo_article=lo,
                hi_article=hi,
                rbar_minus_1=g["rbar"],
                rbar_lo=r_lo,
                rbar_hi=r_hi,
            )
            rows.append(rec)
        return pd.DataFrame(rows)

    def summary(self):
        """Return a JSON-serializable summary of fitted hyperparameters and calibration parameters."""
        if not self.fitted_:
            raise RuntimeError("Call fit() before summary()")
        m = self.models_[None]
        out = dict(
            switches=dict(strat=self.strat, scrub=self.scrub, eb=self.eb, eb_shift=self.eb_shift,
                          calib=self.calib, winsor=self.winsor, shrink_a=self.shrink_a),
            fit_years=list(self.fit_years_),
            fit_folds=list(self.fit_folds_),
            sections=list(self.sections_),
            journals=list(self.journals_),
            words={k: int(len(next(iter(tb.values()))[0])) for k, tb in m["tables"].items()},
        )
        if self.eb:
            out["kP"] = {str(k): int(v) for k, v in (self.kP_.items() if isinstance(self.kP_, dict) else [("*", self.kP_)])}
            out["kD"] = {str(k): int(v) for k, v in (self.kD_.items() if isinstance(self.kD_, dict) else [("*", self.kD_)])}
            if self.eb_shift and self.kE_ is not None:
                items_e = self.kE_.items() if isinstance(self.kE_, dict) else [("*", self.kE_)]
                out["kE"] = {str(k): ("inf" if str(v) == "inf" or (isinstance(v, float) and np.isinf(v)) else int(v))
                             for k, v in items_e}
        if self.calib:
            out["b"] = {k: float(v) for k, v in m["b"].items()}
            out["a_sec"] = {k: float(v) for k, v in m["a_sec"].items()}
            out["a"] = {f"{j}|{s}": float(v) for (j, s), v in m["a"].items()}
            out["cap"] = {k: (None if v is None else float(v)) for k, v in (m["cap"] or {}).items()}
            out["shrink_a"] = {k: ("inf" if np.isinf(v) else float(v)) for k, v in m["shrink_a"].items()}
        return out
