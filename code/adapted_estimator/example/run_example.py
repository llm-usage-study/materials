"""Worked example of the adapted distributional estimator on public arXiv abstracts (CS, Math and Phys).

Fits both the unadapted estimator (original) and the adapted estimator (steps A, B, C, D and E) on 2021 human arXiv
abstracts and ChatGPT-generated arXiv abstracts, then evaluates:
  1. Pre-ChatGPT 2022 abstracts by field (true LLM share is 0 percent).
  2. Post-release 2023 and 2024 abstracts by field.
  3. Known-share mixes of 2022 human sentences and ChatGPT sentences not used in the fit, at 0, 10, 20 and 30 percent.

Run from the adapted_estimator folder:
    python example/run_example.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PKG_PARENT = HERE.parents[1]
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from adapted_estimator import AdaptedEstimator  # noqa: E402

DATA_DIR = HERE / "data"
EXPECTED_PATH = HERE / "expected_output.json"
FIELDS = ("CS", "Math", "Phys")
MIX_ALPHAS = (0.0, 0.1, 0.2, 0.3)


def run_example(n_boot=50):
    """Run the public arXiv worked example and return a JSON-serializable dict of results."""
    t0 = time.time()
    h_df = pd.read_csv(DATA_DIR / "arxiv_human.csv.gz")
    m_df = pd.read_csv(DATA_DIR / "arxiv_model_fit.csv.gz")
    vq_df = pd.read_csv(DATA_DIR / "arxiv_model_val.csv.gz")

    orig = AdaptedEstimator(
        strat=False, scrub=False, eb=False, eb_shift=False, calib=False, winsor=False, shrink_a=False,
    ).fit(
        h_df, m_df, fit_years=["2021"], journals=list(FIELDS), sections=["abstract"],
    )
    adap = AdaptedEstimator().fit(
        h_df, m_df, fit_years=["2021"], journals=list(FIELDS), sections=["abstract"],
    )

    tgt = h_df[h_df["year"].astype(str).isin(["2022", "2023", "2024"])].copy()
    orig_gy = orig.estimate_by_group(tgt, group_cols=("journal", "year"), n_boot=n_boot)
    adap_gy = adap.estimate_by_group(tgt, group_cols=("journal", "year"), n_boot=n_boot)

    # Known-share mixes: 2022 human sentences + ChatGPT sentences not used in the fit, matched by field
    rng = np.random.default_rng(7)
    mixes = []
    for alpha in MIX_ALPHAS:
        parts = []
        for field in FIELDS:
            hf = h_df[(h_df["journal"] == field) & (h_df["year"].astype(str) == "2022")]
            qf = vq_df[vq_df["journal"] == field]
            n = 400
            n_ai = int(round(alpha * n))
            idx_h = np.sort(rng.choice(len(hf), size=n - n_ai, replace=False))
            parts.append(hf.iloc[idx_h])
            if n_ai > 0:
                idx_q = np.sort(rng.choice(len(qf), size=n_ai, replace=False))
                parts.append(qf.iloc[idx_q])
        mix_df = pd.concat(parts, ignore_index=True)
        ro = orig.estimate_dataframe(mix_df, n_boot=0)
        ra = adap.estimate_dataframe(mix_df, n_boot=0)
        mixes.append(dict(
            alpha_true=alpha,
            original_alpha=round(ro["alpha_mle"], 4),
            adapted_alpha=round(ra["alpha_mle"], 4),
            original_rbar_minus_1=round(ro["rbar_minus_1"], 4),
            adapted_rbar_minus_1=round(ra["rbar_minus_1"], 4),
        ))

    def pack(df):
        rows = []
        for _, r in df.iterrows():
            rows.append(dict(
                journal=str(r["journal"]),
                year=str(r["year"]),
                n_articles=int(r["n_articles"]),
                n_sentences=int(r["n_sentences"]),
                alpha_mle=round(float(r["alpha_mle"]), 4),
                lo_article=round(float(r["lo_article"]), 4),
                hi_article=round(float(r["hi_article"]), 4),
                rbar_minus_1=round(float(r["rbar_minus_1"]), 4),
            ))
        return rows

    orig_mae = float(np.mean([abs(m["original_alpha"] - m["alpha_true"]) for m in mixes]))
    adap_mae = float(np.mean([abs(m["adapted_alpha"] - m["alpha_true"]) for m in mixes]))
    elapsed = round(time.time() - t0, 2)
    return dict(
        adapted_summary=adap.summary(),
        by_field_year=dict(original=pack(orig_gy), adapted=pack(adap_gy)),
        known_share_mixes=mixes,
        mix_mae=dict(original=round(orig_mae, 4), adapted=round(adap_mae, 4)),
        n_boot=int(n_boot),
        elapsed_seconds=elapsed,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bootstrap", type=int, default=50)
    ap.add_argument("--write-expected", action="store_true", help="Write results to example/expected_output.json")
    a = ap.parse_args(argv)
    res = run_example(n_boot=a.bootstrap)
    print(f"Finished in {res['elapsed_seconds']:.1f} s")
    print("\nPre-ChatGPT 2022 and post-release 2023-2024 (adapted):")
    print(pd.DataFrame(res["by_field_year"]["adapted"]).to_string(index=False))
    print("\nKnown-share validation mixes (0 to 30 percent):")
    print(pd.DataFrame(res["known_share_mixes"]).to_string(index=False))
    print(f"\nMix MAE: original {100 * res['mix_mae']['original']:.2f} pp, "
          f"adapted {100 * res['mix_mae']['adapted']:.2f} pp")
    if a.write_expected:
        to_save = {k: v for k, v in res.items() if k != "elapsed_seconds"}
        EXPECTED_PATH.write_text(json.dumps(to_save, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote {EXPECTED_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
