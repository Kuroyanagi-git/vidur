"""Simplified prefill and decode service-time model fitted to Vidur profiles.

The profiling CSVs store one forward pass, not a queued request. Per layer, in
milliseconds:

    T_gemm(n)           = a * n + b
    T_attn_prefill(c,k) = alpha * c * (c + k) + delta
    T_attn_decode(B,k)  = beta * B * k + epsilon

n is the active token count of the iteration, c is the prefill chunk, k is the
existing KV length, and B is the number of decode requests. A full iteration at
pipeline parallel 1 is the per-layer time multiplied by the layer count.

Decode latency and throughput against batch size are then

    mu(B, k) = t0(k) + t1(k) * B
    t0       = layers * (b + epsilon)
    t1       = layers * (a + beta * k)
    knee     = t0 / t1          # batch at half the throughput ceiling
    ceiling  = 1000 / t1        # tokens/s
"""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

LINEAR_COLUMNS = (
    "time_stats.attn_pre_proj.median",
    "time_stats.attn_post_proj.median",
    "time_stats.attn_rope.median",
    "time_stats.input_layernorm.median",
    "time_stats.post_attention_layernorm.median",
    "time_stats.mlp_up_proj.median",
    "time_stats.mlp_act.median",
    "time_stats.mlp_down_proj.median",
    "time_stats.add.median",
)

# Architecture constants copied from vidur.config.model_config. Layer count is
# not stored in the CSVs, and the memory estimate follows MemoryPlanner.
MODEL_SPECS = {
    "microsoft/phi-2": dict(
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=32,
        embedding_dim=2560,
        mlp_hidden_dim=10240,
        use_gated_mlp=False,
    ),
    "meta-llama/Llama-2-7b-hf": dict(
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=32,
        embedding_dim=4096,
        mlp_hidden_dim=11008,
        use_gated_mlp=True,
    ),
    "meta-llama/Llama-2-70b-hf": dict(
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=8,
        embedding_dim=8192,
        mlp_hidden_dim=28672,
        use_gated_mlp=True,
    ),
    "meta-llama/Meta-Llama-3-8B": dict(
        num_layers=32,
        num_q_heads=32,
        num_kv_heads=8,
        embedding_dim=4096,
        mlp_hidden_dim=14336,
        use_gated_mlp=True,
    ),
    "meta-llama/Meta-Llama-3-70B": dict(
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=8,
        embedding_dim=8192,
        mlp_hidden_dim=28672,
        use_gated_mlp=True,
    ),
    "codellama/CodeLlama-34b-Instruct-hf": dict(
        num_layers=48,
        num_q_heads=64,
        num_kv_heads=8,
        embedding_dim=8192,
        mlp_hidden_dim=22016,
        use_gated_mlp=True,
    ),
    "internlm/internlm-20b": dict(
        num_layers=60,
        num_q_heads=40,
        num_kv_heads=40,
        embedding_dim=5120,
        mlp_hidden_dim=13824,
        use_gated_mlp=True,
    ),
    "Qwen/Qwen-72B": dict(
        num_layers=80,
        num_q_heads=64,
        num_kv_heads=64,
        embedding_dim=8192,
        mlp_hidden_dim=24576,
        use_gated_mlp=True,
    ),
}

DEVICE_MEMORY_GB = {"a100": 80, "h100": 80, "a40": 45}
MEMORY_MARGIN = 0.1
CONTEXT_GRID = (128, 512, 1024, 2048, 4096)


@dataclass
class Fit:
    a: float
    b: float
    alpha: float
    delta: float
    beta: float
    epsilon: float
    source: str


@dataclass
class Profile:
    device: str
    model: str
    tp: int
    spec: dict
    block_size: int
    gemm_n: np.ndarray
    gemm_y: np.ndarray
    pre_c: np.ndarray
    pre_k: np.ndarray
    pre_y: np.ndarray
    dec_b: np.ndarray
    dec_k: np.ndarray
    dec_y: np.ndarray


def discover_profiles(root: Path) -> List[Tuple[str, str, Path, Path]]:
    found = []
    for mlp_path in sorted(root.glob("*/*/*/mlp.csv")):
        device = mlp_path.parts[-4]
        model = f"{mlp_path.parts[-3]}/{mlp_path.parts[-2]}"
        attn_path = mlp_path.with_name("attention.csv")
        if attn_path.exists():
            found.append((device, model, mlp_path, attn_path))
    return found


def _read_rows(path: Path) -> List[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict, name: str) -> float:
    value = row.get(name, "")
    if value is None or value == "":
        return math.nan
    return float(value)


def _average(groups: Dict[tuple, List[float]]) -> Dict[tuple, float]:
    return {key: float(np.mean(values)) for key, values in groups.items() if values}


def load_profile(device: str, model: str, mlp_path: Path, attn_path: Path, tp: int) -> Optional[Profile]:
    spec = MODEL_SPECS.get(model)
    if spec is None:
        return None

    gemm_groups: Dict[tuple, List[float]] = defaultdict(list)
    for row in _read_rows(mlp_path):
        if int(float(row["num_tensor_parallel_workers"])) != tp:
            continue
        if int(float(row["n_head"])) != spec["num_q_heads"]:
            continue
        if int(float(row["n_embd"])) != spec["embedding_dim"]:
            continue
        total = 0.0
        seen = False
        for column in LINEAR_COLUMNS:
            value = _float(row, column)
            if math.isnan(value):
                continue
            total += value
            seen = True
        if not seen:
            continue
        gemm_groups[(float(row["num_tokens"]),)].append(total)

    attn_rows = [
        row
        for row in _read_rows(attn_path)
        if int(float(row["num_tensor_parallel_workers"])) == tp
        and int(float(row["n_q_head"])) == spec["num_q_heads"]
        and int(float(row["n_embd"])) == spec["embedding_dim"]
    ]
    if not attn_rows or not gemm_groups:
        return None

    block_sizes = [int(float(row["block_size"])) for row in attn_rows]
    block_size = max(set(block_sizes), key=block_sizes.count)
    attn_rows = [row for row in attn_rows if int(float(row["block_size"])) == block_size]

    pre_groups: Dict[tuple, List[float]] = defaultdict(list)
    dec_groups: Dict[tuple, List[float]] = defaultdict(list)
    for row in attn_rows:
        chunk = float(row["prefill_chunk_size"])
        kv = float(row["kv_cache_size"])
        batch = float(row["batch_size"])
        if chunk > 0:
            value = _float(row, "time_stats.attn_prefill.median")
            if not math.isnan(value):
                pre_groups[(chunk, kv)].append(value)
        else:
            value = _float(row, "time_stats.attn_decode.median")
            if not math.isnan(value):
                dec_groups[(batch, kv)].append(value)

    gemm = _average(gemm_groups)
    prefill = _average(pre_groups)
    decode = _average(dec_groups)
    if not prefill or not decode:
        return None

    gemm_items = sorted(gemm.items())
    pre_items = sorted(prefill.items())
    dec_items = sorted(decode.items())
    return Profile(
        device=device,
        model=model,
        tp=tp,
        spec=spec,
        block_size=block_size,
        gemm_n=np.array([key[0] for key, _ in gemm_items]),
        gemm_y=np.array([value for _, value in gemm_items]),
        pre_c=np.array([key[0] for key, _ in pre_items]),
        pre_k=np.array([key[1] for key, _ in pre_items]),
        pre_y=np.array([value for _, value in pre_items]),
        dec_b=np.array([key[0] for key, _ in dec_items]),
        dec_k=np.array([key[1] for key, _ in dec_items]),
        dec_y=np.array([value for _, value in dec_items]),
    )


def tensor_parallel_degrees(mlp_path: Path, model: str) -> List[int]:
    spec = MODEL_SPECS.get(model)
    if spec is None:
        return []
    degrees = set()
    for row in _read_rows(mlp_path):
        if int(float(row["n_head"])) != spec["num_q_heads"]:
            continue
        if int(float(row["n_embd"])) != spec["embedding_dim"]:
            continue
        degrees.add(int(float(row["num_tensor_parallel_workers"])))
    return sorted(degrees)


def _lstsq(x_columns: Sequence[np.ndarray], y: np.ndarray) -> np.ndarray:
    design = np.column_stack(list(x_columns))
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    return coefficients


def fit_profile(profile: Profile, operating: bool) -> Optional[Fit]:
    gemm_mask = np.ones(profile.gemm_n.shape, dtype=bool)
    pre_mask = np.ones(profile.pre_c.shape, dtype=bool)
    dec_mask = np.ones(profile.dec_b.shape, dtype=bool)
    if operating:
        gemm_mask = profile.gemm_n >= 128
        pre_mask = profile.pre_c >= 256
        dec_mask = (profile.dec_b >= 8) & (profile.dec_k >= 256)
        if gemm_mask.sum() < 5 or pre_mask.sum() < 5 or dec_mask.sum() < 5:
            return None

    a, b = _lstsq((profile.gemm_n[gemm_mask], np.ones(gemm_mask.sum())), profile.gemm_y[gemm_mask])
    alpha, delta = _lstsq(
        (
            profile.pre_c[pre_mask] * (profile.pre_c[pre_mask] + profile.pre_k[pre_mask]),
            np.ones(pre_mask.sum()),
        ),
        profile.pre_y[pre_mask],
    )
    beta, epsilon = _lstsq(
        (
            profile.dec_b[dec_mask] * profile.dec_k[dec_mask],
            np.ones(dec_mask.sum()),
        ),
        profile.dec_y[dec_mask],
    )
    return Fit(
        a=float(a),
        b=float(b),
        alpha=float(alpha),
        delta=float(delta),
        beta=float(beta),
        epsilon=float(epsilon),
        source="operating" if operating else "all",
    )


def gemm_time(fit: Fit, n: np.ndarray) -> np.ndarray:
    return fit.a * n + fit.b


def prefill_attention_time(fit: Fit, chunk: np.ndarray, kv: np.ndarray) -> np.ndarray:
    return fit.alpha * chunk * (chunk + kv) + fit.delta


def decode_attention_time(fit: Fit, batch: np.ndarray, kv: np.ndarray) -> np.ndarray:
    return fit.beta * batch * kv + fit.epsilon


def _interp_inside(grid_x: np.ndarray, grid_y: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.full(np.shape(x), np.nan, dtype=float)
    mask = (x >= grid_x[0]) & (x <= grid_x[-1])
    out[mask] = np.interp(x[mask], grid_x, grid_y)
    return out


def percentage_errors(measured: np.ndarray, predicted: np.ndarray) -> Tuple[float, float, int]:
    mask = np.isfinite(measured) & np.isfinite(predicted) & (np.abs(measured) > 1e-6)
    if mask.sum() == 0:
        return math.nan, math.nan, 0
    ape = np.abs(measured[mask] - predicted[mask]) / np.abs(measured[mask]) * 100
    return float(np.mean(ape)), float(np.median(ape)), int(mask.sum())


def _error_row(
    profile: Profile,
    fit: Fit,
    component: str,
    region: str,
    measured: np.ndarray,
    predicted: np.ndarray,
) -> dict:
    mape, median_ape, count = percentage_errors(measured, predicted)
    return {
        "device": profile.device,
        "model": profile.model,
        "tp": profile.tp,
        "fit": fit.source,
        "component": component,
        "region": region,
        "n_points": count,
        "mape_pct": mape,
        "median_ape_pct": median_ape,
    }


def evaluate(profile: Profile, fit: Fit) -> List[dict]:
    rows = []
    gemm_pred = gemm_time(fit, profile.gemm_n)
    rows.append(_error_row(profile, fit, "gemm", "all", profile.gemm_y, gemm_pred))
    rows.append(
        _error_row(
            profile,
            fit,
            "gemm",
            "n>=256",
            profile.gemm_y[profile.gemm_n >= 256],
            gemm_pred[profile.gemm_n >= 256],
        )
    )

    pre_pred = prefill_attention_time(fit, profile.pre_c, profile.pre_k)
    rows.append(_error_row(profile, fit, "attn_prefill", "all", profile.pre_y, pre_pred))
    large_prefill = profile.pre_c >= 512
    rows.append(
        _error_row(
            profile,
            fit,
            "attn_prefill",
            "chunk>=512",
            profile.pre_y[large_prefill],
            pre_pred[large_prefill],
        )
    )

    dec_pred = decode_attention_time(fit, profile.dec_b, profile.dec_k)
    rows.append(_error_row(profile, fit, "attn_decode", "all", profile.dec_y, dec_pred))
    large_decode = profile.dec_b >= 32
    rows.append(
        _error_row(
            profile,
            fit,
            "attn_decode",
            "batch>=32",
            profile.dec_y[large_decode],
            dec_pred[large_decode],
        )
    )

    measured_prefill = _interp_inside(profile.gemm_n, profile.gemm_y, profile.pre_c) + profile.pre_y
    predicted_prefill = gemm_time(fit, profile.pre_c) + pre_pred
    rows.append(_error_row(profile, fit, "composed_prefill", "all", measured_prefill, predicted_prefill))
    rows.append(
        _error_row(
            profile,
            fit,
            "composed_prefill",
            "chunk>=512",
            measured_prefill[large_prefill],
            predicted_prefill[large_prefill],
        )
    )

    measured_decode = _interp_inside(profile.gemm_n, profile.gemm_y, profile.dec_b) + profile.dec_y
    predicted_decode = gemm_time(fit, profile.dec_b) + dec_pred
    rows.append(_error_row(profile, fit, "composed_decode", "all", measured_decode, predicted_decode))
    rows.append(
        _error_row(
            profile,
            fit,
            "composed_decode",
            "batch>=32",
            measured_decode[large_decode],
            predicted_decode[large_decode],
        )
    )
    return rows


def coefficient_row(profile: Profile, fit: Fit) -> dict:
    return {
        "device": profile.device,
        "model": profile.model,
        "tp": profile.tp,
        "block_size": profile.block_size,
        "num_layers": profile.spec["num_layers"],
        "fit": fit.source,
        "a_ms_per_token": fit.a,
        "b_ms": fit.b,
        "alpha": fit.alpha,
        "delta_ms": fit.delta,
        "beta": fit.beta,
        "epsilon_ms": fit.epsilon,
    }


def param_bytes(spec: dict, tp: int) -> int:
    head_dim = spec["embedding_dim"] // spec["num_q_heads"]
    q_heads = spec["num_q_heads"] // tp
    kv_heads = math.ceil(spec["num_kv_heads"] / tp)
    attention = spec["embedding_dim"] * head_dim * (q_heads + 2 * kv_heads)
    attention += spec["embedding_dim"] * head_dim * q_heads
    mlp_factor = 3 if spec["use_gated_mlp"] else 2
    mlp = mlp_factor * spec["embedding_dim"] * spec["mlp_hidden_dim"] // tp
    return (attention + mlp) * spec["num_layers"] * 2


def kv_bytes_per_token(spec: dict, tp: int) -> int:
    head_dim = spec["embedding_dim"] // spec["num_q_heads"]
    kv_heads = math.ceil(spec["num_kv_heads"] / tp)
    return 2 * 2 * head_dim * kv_heads * spec["num_layers"]


def kv_token_budget(profile: Profile) -> int:
    memory_gb = DEVICE_MEMORY_GB.get(profile.device)
    if memory_gb is None:
        return 0
    available = int(memory_gb * (1.0 - MEMORY_MARGIN) * 1024**3)
    budget = available - param_bytes(profile.spec, profile.tp)
    per_token = kv_bytes_per_token(profile.spec, profile.tp)
    if budget <= 0 or per_token <= 0:
        return 0
    return budget // per_token


def decode_iteration_ms(profile: Profile, fit: Fit, batch: np.ndarray, kv: float) -> np.ndarray:
    per_layer = gemm_time(fit, batch) + decode_attention_time(fit, batch, np.full(np.shape(batch), kv))
    return profile.spec["num_layers"] * per_layer


def prefill_iteration_ms(profile: Profile, fit: Fit, tokens: np.ndarray, kv: float = 0.0) -> np.ndarray:
    kv_array = np.full(np.shape(tokens), kv)
    per_layer = gemm_time(fit, tokens) + prefill_attention_time(fit, tokens, kv_array)
    return profile.spec["num_layers"] * per_layer


def decode_slope(profile: Profile, fit: Fit, kv: float, t0: Optional[float] = None) -> Tuple[float, float, float, float]:
    """Return t0 (ms), t1 (ms per request), knee batch, and throughput ceiling (tok/s)."""
    layers = profile.spec["num_layers"]
    if t0 is None:
        t0 = layers * (fit.b + fit.epsilon)
    t1 = layers * (fit.a + fit.beta * kv)
    if t1 <= 0 or t0 <= 0:
        return t0, t1, math.nan, math.nan
    return t0, t1, t0 / t1, 1000.0 / t1


def calibrated_decode_intercept(profile: Profile, fit: Fit) -> float:
    """Intercept of mu = t0 + layers * (a + beta * k) * B on composed profile points.

    Adding the GEMM intercept to the attention intercept underestimates the
    measured iteration time. This keeps the fitted slopes and sets t0 so the
    line matches the composed benchmark in the operating region.
    """
    layers = profile.spec["num_layers"]
    measured = _interp_inside(profile.gemm_n, profile.gemm_y, profile.dec_b) + profile.dec_y
    mask = (profile.dec_b >= 8) & (profile.dec_k >= 256) & np.isfinite(measured)
    if mask.sum() < 5:
        return layers * (fit.b + fit.epsilon)
    slope = layers * (fit.a + fit.beta * profile.dec_k[mask])
    residual = layers * measured[mask] - slope * profile.dec_b[mask]
    return float(np.median(residual))


def iter_profiles(
    root: Path,
    device: Optional[str] = None,
    model: Optional[str] = None,
    tp: Optional[int] = None,
) -> Iterable[Profile]:
    for found_device, found_model, mlp_path, attn_path in discover_profiles(root):
        if device and found_device != device:
            continue
        if model and found_model != model:
            continue
        if found_model not in MODEL_SPECS:
            continue
        degrees = tensor_parallel_degrees(mlp_path, found_model)
        for degree in degrees:
            if tp is not None and degree != tp:
                continue
            if found_model == "microsoft/phi-2" and degree != 1:
                continue
            profile = load_profile(found_device, found_model, mlp_path, attn_path, degree)
            if profile is not None:
                yield profile


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
