"""Fit a linear all-reduce time from Vidur network profiles.

Vidur adds this term only when tensor parallel is greater than 1. Each
profile row is one collective at a message size in bytes. The fit is

    T_ar_ms = q_ms + p_ms_per_byte * size_bytes

with size_bytes = num_tokens * 2 * embedding_dim (fp16 activations). Rows
follow Vidur's filter: collective all_reduce, and num_workers equal to
devices_per_node. `all` uses every such row. `size>=64KiB` drops the small
messages, where the fixed latency dominates the slope.

Example:
    python analysis/fit_all_reduce.py --output analysis_output/network
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mu_formula import percentage_errors, write_csv  # noqa: E402

OPERATING_BYTES = 64 * 1024


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profiling-root",
        type=Path,
        default=Path("data/profiling/network"),
        help="Directory that contains {network}/all_reduce.csv",
    )
    parser.add_argument("--network", type=str, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("analysis_output/network"),
        help="Directory for all_reduce_coefficients.csv and all_reduce_errors.csv",
    )
    return parser.parse_args()


def _load_groups(root: Path, network: str | None, workers: int | None) -> dict:
    groups: dict[tuple, list[tuple[float, float]]] = {}
    for path in sorted(root.glob("*/all_reduce.csv")):
        name = path.parent.name
        if network and name != network:
            continue
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                if row.get("collective") != "all_reduce":
                    continue
                num_workers = int(float(row["num_workers"]))
                devices = int(float(row["devices_per_node"]))
                if num_workers != devices:
                    continue
                if workers is not None and num_workers != workers:
                    continue
                size = float(row["size"])
                median = float(row["time_stats.all_reduce.median"])
                groups.setdefault((name, num_workers, devices), []).append((size, median))
    return groups


def _fit(size: np.ndarray, time_ms: np.ndarray) -> tuple[float, float]:
    design = np.column_stack([size, np.ones(size.shape[0])])
    slope, intercept = np.linalg.lstsq(design, time_ms, rcond=None)[0]
    return float(slope), float(intercept)


def main() -> None:
    args = parse_args()
    groups = _load_groups(args.profiling_root, args.network, args.workers)
    if not groups:
        raise SystemExit(f"No all_reduce rows found under {args.profiling_root}")

    coefficients = []
    errors = []
    for (name, num_workers, devices), samples in sorted(groups.items()):
        size = np.array([item[0] for item in samples])
        measured = np.array([item[1] for item in samples])
        regions = {
            "all": np.ones(size.shape[0], dtype=bool),
            "size>=64KiB": size >= OPERATING_BYTES,
        }
        for fit_name, mask in regions.items():
            if int(mask.sum()) < 5:
                continue
            slope, intercept = _fit(size[mask], measured[mask])
            predicted_on_fit = slope * size[mask] + intercept
            mape, median_ape, count = percentage_errors(measured[mask], predicted_on_fit)
            coefficients.append(
                {
                    "network": name,
                    "num_workers": num_workers,
                    "devices_per_node": devices,
                    "fit": fit_name,
                    "n_points": count,
                    "q_ms": intercept,
                    "p_ms_per_byte": slope,
                    "p_ms_per_mebibyte": slope * 1024 * 1024,
                    "mape_pct": mape,
                    "median_ape_pct": median_ape,
                }
            )
            full_prediction = slope * size + intercept
            for region_name, region_mask in regions.items():
                region_mape, region_median, region_count = percentage_errors(
                    measured[region_mask], full_prediction[region_mask]
                )
                errors.append(
                    {
                        "network": name,
                        "num_workers": num_workers,
                        "devices_per_node": devices,
                        "fit": fit_name,
                        "region": region_name,
                        "n_points": region_count,
                        "mape_pct": region_mape,
                        "median_ape_pct": region_median,
                    }
                )

    write_csv(args.output / "all_reduce_coefficients.csv", coefficients)
    write_csv(args.output / "all_reduce_errors.csv", errors)

    print(
        f"{'network':<24} {'workers':>7} {'fit':<12} {'q_ms':>8} {'us/MiB':>8} {'MAPE':>7} {'n':>6}"
    )
    for row in coefficients:
        if row["fit"] != "size>=64KiB":
            continue
        print(
            f"{row['network']:<24} {row['num_workers']:7d} {row['fit']:<12} "
            f"{row['q_ms']:8.4f} {row['p_ms_per_mebibyte'] * 1000:8.2f} "
            f"{row['mape_pct']:6.1f}% {row['n_points']:6d}"
        )


if __name__ == "__main__":
    main()
