"""Compare the simplified μ formulas with Vidur compute profiles.

Fits T = a*n + b for the token-linear kernels, alpha*c*(c+k) + delta for
prefill attention, and beta*B*k + epsilon for decode attention. Reports MAPE
against the raw kernels and against the composed per-layer time.

Example:
    python analysis/compare_mu_formula.py --output analysis_output/accuracy
    python analysis/compare_mu_formula.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mu_formula import (  # noqa: E402
    evaluate,
    fit_profile,
    iter_profiles,
    write_csv,
    coefficient_row,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiling-root",
        type=Path,
        default=Path("data/profiling/compute"),
        help="Directory that contains {device}/{org}/{model}/mlp.csv",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis_output/accuracy"),
        help="Directory for coefficients.csv and errors.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    coefficients = []
    errors = []
    for profile in iter_profiles(args.profiling_root, args.device, args.model, args.tp):
        for operating in (False, True):
            fit = fit_profile(profile, operating=operating)
            if fit is None:
                continue
            coefficients.append(coefficient_row(profile, fit))
            errors.extend(evaluate(profile, fit))

    if not errors:
        raise SystemExit(f"No profiles found under {args.profiling_root}")

    write_csv(args.output / "coefficients.csv", coefficients)
    write_csv(args.output / "errors.csv", errors)

    headline = [
        row
        for row in errors
        if row["fit"] == "operating"
        and row["component"] in ("composed_prefill", "composed_decode")
        and row["region"] in ("chunk>=512", "batch>=32")
    ]
    print(f"{'device':<6} {'model':<42} {'tp':>3} {'component':<18} {'region':<12} {'MAPE':>7} {'medAPE':>7} {'n':>6}")
    for row in headline:
        model = row["model"].split("/")[-1]
        print(
            f"{row['device']:<6} {model:<42} {row['tp']:>3} {row['component']:<18} "
            f"{row['region']:<12} {row['mape_pct']:6.1f}% {row['median_ape_pct']:6.1f}% {row['n_points']:6d}"
        )
    print(f"\nWrote {args.output / 'coefficients.csv'}")
    print(f"Wrote {args.output / 'errors.csv'}")


if __name__ == "__main__":
    main()
