"""Command-line interface for the adapted distributional estimator.

Example:
    python -m adapted_estimator.cli --human human.csv --model model.csv --fit-years 2019,2020 --out estimates.csv
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from .estimator import AdaptedEstimator


def _read_table(path):
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fit the adapted distributional estimator and score target groups.")
    ap.add_argument("--human", required=True, help="CSV or Parquet file of human sentences (journal, year, section, text)")
    ap.add_argument("--model", required=True, help="CSV or Parquet file of LLM sentences (journal, year, section, text)")
    ap.add_argument("--target", default=None, help="Optional target sentences file (defaults to all rows in --human)")
    ap.add_argument("--fit-years", required=True, help="Comma-separated pre-LLM fit years, e.g. 2019,2020")
    ap.add_argument("--group-cols", default="journal,year", help="Comma-separated columns to group estimates by")
    ap.add_argument("--out", required=True, help="Output CSV path for group estimates")
    ap.add_argument("--summary", default=None, help="Optional JSON path for fitted parameters and calibration summary")
    ap.add_argument("--bootstrap", type=int, default=200, help="Number of bootstrap draws (default: 200)")
    ap.add_argument("--outer-bootstrap", action=argparse.BooleanOptionalAction, default=False,
                    help="Also resample fit articles and refit tables and calibration in each bootstrap draw")
    ap.add_argument("--strat", action=argparse.BooleanOptionalAction, default=True, help="Step A: section tables")
    ap.add_argument("--scrub", action=argparse.BooleanOptionalAction, default=True, help="Step B: apparatus removal")
    ap.add_argument("--eb", action=argparse.BooleanOptionalAction, default=True, help="Step C: journal EB tables")
    ap.add_argument("--eb-shift", action=argparse.BooleanOptionalAction, default=True,
                    help="Step E: journal-specific LLM shifts shrunk toward the shared shift")
    ap.add_argument("--calib", action=argparse.BooleanOptionalAction, default=True, help="Step D: OOF calibration")
    ap.add_argument("--winsor", action=argparse.BooleanOptionalAction, default=True, help="99.5th percentile cap")
    ap.add_argument("--shrink-a", action=argparse.BooleanOptionalAction, default=True, help="Shrink journal offsets")
    ap.add_argument("--seed", type=int, default=20261202)
    a = ap.parse_args(argv)

    human_df = _read_table(a.human)
    model_df = _read_table(a.model)
    target_df = _read_table(a.target) if a.target else human_df
    fit_years = [y.strip() for y in a.fit_years.split(",") if y.strip()]
    group_cols = [c.strip() for c in a.group_cols.split(",") if c.strip()]

    est = AdaptedEstimator(
        strat=a.strat, scrub=a.scrub, eb=a.eb, eb_shift=a.eb_shift, calib=a.calib,
        winsor=a.winsor, shrink_a=a.shrink_a, seed=a.seed,
    )
    est.fit(human_df, model_df, fit_years=fit_years)
    res = est.estimate_by_group(target_df, group_cols=group_cols, n_boot=a.bootstrap, outer_boot=a.outer_bootstrap)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out_path, index=False)
    print(f"Wrote {len(res)} group estimates to {out_path}")
    if a.summary:
        s_path = Path(a.summary)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(json.dumps(est.summary(), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote model summary to {s_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
