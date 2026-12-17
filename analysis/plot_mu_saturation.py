"""Draw μ_prefill and μ_decode up to the throughput knee.

Uses the operating-region fit (token count >= 128, prefill chunk >= 256,
decode batch >= 8 and context >= 256). Slopes come from that fit. The decode
intercept is then set so mu = t0 + t1*B matches the composed benchmark:

    mu(B, k) = t0 + t1 * B

and stops being a useful description at the KV-cache capacity. Throughput
B / mu reaches half of its ceiling at B = t0 / t1. That point is the knee.
Past it the line stays straight; queueing is not part of this plot.

Example:
    python analysis/plot_mu_saturation.py --output analysis_output/curves
    python analysis/plot_mu_saturation.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 1
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mu_formula import (  # noqa: E402
    CONTEXT_GRID,
    _interp_inside,
    calibrated_decode_intercept,
    decode_slope,
    fit_profile,
    iter_profiles,
    kv_token_budget,
    prefill_iteration_ms,
    write_csv,
)

COLORS = ("#1f4e79", "#c45911", "#548235", "#7030a0", "#c00000")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiling-root", type=Path, default=Path("data/profiling/compute"))
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("analysis_output/curves"))
    return parser.parse_args()


def _batch_grid(knee: float, memory_cap: int, profiled_max: float) -> np.ndarray:
    upper = max(knee * 2.5 if math.isfinite(knee) else 32, min(profiled_max, 128))
    if memory_cap > 0:
        upper = max(upper, min(memory_cap * 1.15, 512))
    upper = max(16, min(upper, 512))
    grid = np.unique(np.concatenate([np.array([1, 2, 4, 8], dtype=float), np.linspace(16, upper, 48)]))
    return grid


def _svg(path: Path, title: str, panels: list) -> None:
    width, height = 980, 420
    margin_left, margin_right, margin_top, margin_bottom = 70, 20, 42, 48
    gap = 36
    panel_width = (width - margin_left - margin_right - gap) / 2
    panel_height = height - margin_top - margin_bottom
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="{width / 2}" y="22" text-anchor="middle" font-family="sans-serif" font-size="15">{_esc(title)}</text>',
    ]
    for index, panel in enumerate(panels):
        origin_x = margin_left + index * (panel_width + gap)
        origin_y = margin_top
        parts.extend(
            _panel(
                origin_x,
                origin_y,
                panel_width,
                panel_height,
                panel,
            )
        )
    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts))


def _panel(origin_x, origin_y, width, height, panel) -> list:
    series = panel["series"]
    xs = np.concatenate([np.asarray(item["x"], dtype=float) for item in series])
    ys = np.concatenate([np.asarray(item["y"], dtype=float) for item in series])
    finite = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[finite], ys[finite]
    x_min, x_max = 0.0, float(xs.max()) * 1.02
    y_min, y_max = 0.0, float(ys.max()) * 1.08
    if y_max <= y_min:
        y_max = y_min + 1

    def px(x):
        return origin_x + (x - x_min) / (x_max - x_min) * width

    def py(y):
        return origin_y + height - (y - y_min) / (y_max - y_min) * height

    parts = [
        f'<rect x="{origin_x}" y="{origin_y}" width="{width}" height="{height}" fill="#fbfbfb" stroke="#d0d0d0"/>',
        f'<text x="{origin_x + width / 2}" y="{origin_y + height + 34}" text-anchor="middle" font-family="sans-serif" font-size="12">{_esc(panel["xlabel"])}</text>',
        f'<text x="{origin_x - 48}" y="{origin_y + height / 2}" text-anchor="middle" font-family="sans-serif" font-size="12" transform="rotate(-90 {origin_x - 48} {origin_y + height / 2})">{_esc(panel["ylabel"])}</text>',
    ]
    for tick in _ticks(x_min, x_max, 4):
        parts.append(
            f'<text x="{px(tick):.1f}" y="{origin_y + height + 16}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#444">{_fmt(tick)}</text>'
        )
    for tick in _ticks(y_min, y_max, 4):
        parts.append(
            f'<text x="{origin_x - 6}" y="{py(tick) + 3:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#444">{_fmt(tick)}</text>'
        )
    for mark in panel.get("vlines", []):
        parts.append(
            f'<line x1="{px(mark):.1f}" y1="{origin_y}" x2="{px(mark):.1f}" y2="{origin_y + height}" stroke="#888" stroke-dasharray="4 3"/>'
        )
    for item in series:
        color = item["color"]
        x = np.asarray(item["x"], dtype=float)
        y = np.asarray(item["y"], dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        points = " ".join(f"{px(xv):.1f},{py(yv):.1f}" for xv, yv in zip(x[mask], y[mask]))
        if item.get("markers"):
            for xv, yv in zip(x[mask], y[mask]):
                parts.append(f'<circle cx="{px(xv):.1f}" cy="{py(yv):.1f}" r="2.4" fill="{color}"/>')
        else:
            dash = ' stroke-dasharray="6 4"' if item.get("dash") else ""
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8"{dash} points="{points}"/>')
    legend_y = origin_y + 14
    for item in series:
        if not item.get("label"):
            continue
        parts.append(f'<rect x="{origin_x + 8}" y="{legend_y - 8}" width="12" height="4" fill="{item["color"]}"/>')
        parts.append(
            f'<text x="{origin_x + 24}" y="{legend_y}" font-family="sans-serif" font-size="11">{_esc(item["label"])}</text>'
        )
        legend_y += 14
    return parts


def _ticks(low: float, high: float, count: int) -> list:
    if high <= low:
        return [low]
    step = (high - low) / count
    return [low + step * i for i in range(count + 1)]


def _fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def _esc(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _slug(profile) -> str:
    model = profile.model.replace("/", "__")
    return f"{profile.device}__{model}__tp{profile.tp}"


def _measured_decode(profile, kv: float):
    layers = profile.spec["num_layers"]
    batches = []
    latencies = []
    tolerance = max(64.0, 0.1 * kv)
    shown = {1, 2, 4, 8, 16, 32, 48, 64, 96, 128}
    for batch in np.unique(profile.dec_b):
        if int(batch) not in shown:
            continue
        chosen = np.where(profile.dec_b == batch)[0]
        nearest = chosen[np.argmin(np.abs(profile.dec_k[chosen] - kv))]
        if abs(profile.dec_k[nearest] - kv) > tolerance:
            continue
        gemm = _interp_inside(profile.gemm_n, profile.gemm_y, np.array([batch]))[0]
        if not math.isfinite(gemm):
            continue
        batches.append(float(batch))
        latencies.append(layers * (gemm + float(profile.dec_y[nearest])))
    return np.array(batches), np.array(latencies)


def build_curves(profile, fit):
    summary = []
    decode_rows = []
    prefill_rows = []
    max_kv = float(profile.dec_k.max())
    profiled_max_batch = float(profile.dec_b.max())
    token_budget = kv_token_budget(profile)
    t0 = calibrated_decode_intercept(profile, fit)
    decode_series_mu = []
    decode_series_thr = []
    memory_marks = []

    for index, kv in enumerate(CONTEXT_GRID):
        if kv > max_kv + 64:
            continue
        t0, t1, knee, ceiling = decode_slope(profile, fit, kv, t0=t0)
        memory_cap = token_budget // kv if token_budget and kv else 0
        summary.append(
            {
                "device": profile.device,
                "model": profile.model,
                "tp": profile.tp,
                "num_layers": profile.spec["num_layers"],
                "context": kv,
                "t0_ms": t0,
                "t0_component_sum_ms": profile.spec["num_layers"] * (fit.b + fit.epsilon),
                "t1_ms": t1,
                "knee_batch": knee,
                "mu_at_knee_ms": t0 + t1 * knee if math.isfinite(knee) else math.nan,
                "throughput_ceiling_tok_s": ceiling,
                "memory_batch_cap": memory_cap,
                "profiled_max_batch": profiled_max_batch,
                "fit": fit.source,
            }
        )
        grid = _batch_grid(knee, memory_cap, profiled_max_batch)
        mu = t0 + t1 * grid
        throughput = grid / (mu / 1000.0)
        inside = grid <= profiled_max_batch
        for batch, latency, rate, measured in zip(grid, mu, throughput, inside):
            decode_rows.append(
                {
                    "device": profile.device,
                    "model": profile.model,
                    "tp": profile.tp,
                    "context": kv,
                    "batch": batch,
                    "mu_token_ms": latency,
                    "throughput_tok_s": rate,
                    "within_profiled_batch": int(measured),
                    "within_memory": int(memory_cap > 0 and batch <= memory_cap),
                }
            )
        color = COLORS[index % len(COLORS)]
        label = f"k={kv}"
        decode_series_mu.append({"x": grid, "y": mu, "color": color, "label": label})
        decode_series_thr.append({"x": grid, "y": throughput, "color": color, "label": label})
        if 0 < memory_cap < grid.max():
            memory_marks.append(memory_cap)
        if math.isfinite(knee):
            decode_series_mu.append(
                {
                    "x": [knee],
                    "y": [t0 + t1 * knee],
                    "color": color,
                    "markers": True,
                    "label": "",
                }
            )
        measured_batch, measured_mu = _measured_decode(profile, kv)
        if len(measured_batch):
            decode_series_mu.append(
                {
                    "x": measured_batch,
                    "y": measured_mu,
                    "color": color,
                    "markers": True,
                    "label": "",
                }
            )

    prompt = np.unique(
        np.concatenate(
            [
                profile.pre_c[profile.pre_k == 0],
                np.array([64, 128, 256, 512, 1024, 2048, 4096], dtype=float),
            ]
        )
    )
    prompt = prompt[(prompt >= 32) & (prompt <= max(float(profile.pre_c.max()), 32))]
    mu_prefill = prefill_iteration_ms(profile, fit, prompt, 0.0)
    prefill_rate = prompt / (mu_prefill / 1000.0)
    for tokens, latency, rate in zip(prompt, mu_prefill, prefill_rate):
        prefill_rows.append(
            {
                "device": profile.device,
                "model": profile.model,
                "tp": profile.tp,
                "prompt_tokens": tokens,
                "mu_prefill_ms": latency,
                "throughput_tok_s": rate,
            }
        )
    measured_mask = profile.pre_k == 0
    measured_tokens = profile.pre_c[measured_mask]
    measured_layer = _interp_inside(profile.gemm_n, profile.gemm_y, measured_tokens) + profile.pre_y[measured_mask]
    measured_mu = profile.spec["num_layers"] * measured_layer

    return {
        "summary": summary,
        "decode_rows": decode_rows,
        "prefill_rows": prefill_rows,
        "decode_mu_series": decode_series_mu,
        "decode_thr_series": decode_series_thr,
        "memory_marks": memory_marks,
        "prompt": prompt,
        "mu_prefill": mu_prefill,
        "prefill_rate": prefill_rate,
        "measured_tokens": measured_tokens,
        "measured_mu": measured_mu,
    }


def main() -> None:
    args = parse_args()
    summary_rows = []
    decode_rows = []
    prefill_rows = []
    plot_dir = args.output / "plots"
    count = 0
    for profile in iter_profiles(args.profiling_root, args.device, args.model, args.tp):
        fit = fit_profile(profile, operating=True) or fit_profile(profile, operating=False)
        if fit is None:
            continue
        built = build_curves(profile, fit)
        summary_rows.extend(built["summary"])
        decode_rows.extend(built["decode_rows"])
        prefill_rows.extend(built["prefill_rows"])
        title = f"{profile.device}  {profile.model}  TP={profile.tp}"
        slug = _slug(profile)
        _svg(
            plot_dir / f"{slug}_decode.svg",
            title + "  decode",
            [
                {
                    "xlabel": "decode batch",
                    "ylabel": "mu token (ms)",
                    "series": built["decode_mu_series"],
                    "vlines": built["memory_marks"],
                },
                {
                    "xlabel": "decode batch",
                    "ylabel": "throughput (tok/s)",
                    "series": built["decode_thr_series"],
                    "vlines": built["memory_marks"],
                },
            ],
        )
        _svg(
            plot_dir / f"{slug}_prefill.svg",
            title + "  prefill, empty prefix",
            [
                {
                    "xlabel": "prompt tokens",
                    "ylabel": "mu prefill (ms)",
                    "series": [
                        {
                            "x": built["prompt"],
                            "y": built["mu_prefill"],
                            "color": COLORS[0],
                            "label": "formula",
                        },
                        {
                            "x": built["measured_tokens"],
                            "y": built["measured_mu"],
                            "color": COLORS[1],
                            "markers": True,
                            "label": "profiled",
                        },
                    ],
                },
                {
                    "xlabel": "prompt tokens",
                    "ylabel": "throughput (tok/s)",
                    "series": [
                        {
                            "x": built["prompt"],
                            "y": built["prefill_rate"],
                            "color": COLORS[0],
                            "label": "formula",
                        }
                    ],
                },
            ],
        )
        count += 1

    if count == 0:
        raise SystemExit(f"No profiles found under {args.profiling_root}")

    write_csv(args.output / "knee_summary.csv", summary_rows)
    write_csv(args.output / "decode_curves.csv", decode_rows)
    write_csv(args.output / "prefill_curves.csv", prefill_rows)
    print(f"{'device':<6} {'model':<28} {'tp':>3} {'k':>6} {'t0':>7} {'t1':>7} {'kneeB':>7} {'ceil':>8} {'memB':>6}")
    for row in summary_rows:
        if row["context"] not in (512, 2048):
            continue
        model = row["model"].split("/")[-1][:28]
        print(
            f"{row['device']:<6} {model:<28} {row['tp']:>3} {row['context']:>6} "
            f"{row['t0_ms']:7.1f} {row['t1_ms']:7.3f} {row['knee_batch']:7.1f} "
            f"{row['throughput_ceiling_tok_s']:8.0f} {row['memory_batch_cap']:6d}"
        )
    print(f"\nProfiles: {count}")
    print(f"Wrote {args.output / 'knee_summary.csv'}")
    print(f"Wrote plots under {plot_dir}")


if __name__ == "__main__":
    main()
