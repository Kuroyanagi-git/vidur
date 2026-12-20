"""
Resolve one DES configuration to a unique service-time fit and its limits.

The key is device, model, tensor parallel, and network profile. Compute
coefficients are the operating fit in analysis_output/accuracy/coefficients.csv.
All-reduce coefficients are the size>=64KiB fit in
analysis_output/network/all_reduce_coefficients.csv. Tensor parallel 1 has no
communication term. The hidden size H is the model's embedding dimension.

Decode batch limits, for a context length k:

    n = B
    t0 = L * (b + epsilon)                         # TP = 1
    t0 = L * (b + epsilon + 2*q + 0.04)            # TP >= 2
    t1 = L * (a + beta*k)                          # TP = 1
    t1 = L * (a + beta*k + 4*p*H)                  # TP >= 2
    knee = t0 / t1

The recommended batch runs from 8 up to min(knee, KV batch cap, 128). The
chunk size is the largest of 128, 256, 512, 1024 whose mixed iteration, with
no prefill prefix, stays within twice the decode-only iteration at that batch.

このモジュールの中で参照する外部ファイルとの関係は、以下の通りです。
- analysis_output/accuracy/coefficients.csv: 計算係数のCSVファイル
- analysis_output/network/all_reduce_coefficients.csv: ネットワーク係数のCSVファイル
- data/model_specs.json: モデル仕様のJSONファイル

mu_formulaの中の関数を使って、次のデータを取得します。
- CONTEXT_GRID: コンテキスト長のグリッド
- DEVICE_MEMORY_GB: デバイスのメモリサイズの辞書
- MODEL_SPECS: モデル仕様の辞書

Example:
    python analysis/resolve_fit.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 1
    python analysis/resolve_fit.py --device a100 --model meta-llama/Llama-2-7b-hf --tp 2 --network a100_dgx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mu_formula import (  # noqa: E402
    CONTEXT_GRID,
    DEVICE_MEMORY_GB,
    MEMORY_MARGIN,
    MODEL_SPECS,
    kv_bytes_per_token,
    param_bytes,
)

COMPUTE_FIT = "operating"
NETWORK_FIT = "size>=64KiB"
LAUNCH_MS = 0.02
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COMPUTE = Path("analysis_output/accuracy/coefficients.csv")
DEFAULT_NETWORK = Path("analysis_output/network/all_reduce_coefficients.csv")
PROFILED_MAX_BATCH = 128
OPERATING_MIN_BATCH = 8
CHUNK_CANDIDATES = (128, 256, 512, 1024)


def _find_output(path: Path) -> Path:
    """
    Find a coefficient CSV from the working directory or the repo root.
    Notebooks often start in analysis/, while the CSV lives at the repo root.
    """
    if path.is_file():
        return path
    if not path.is_absolute():
        rooted = REPO_ROOT / path
        if rooted.is_file():
            return rooted
    raise FileNotFoundError(
        f"Cannot find {path}. It is looked up from the current directory and from {REPO_ROOT / path}."
    )


def _token_budget(device: str, spec: dict, tp: int) -> int:
    """
    Return the maximum number of KV tokens that fit in device memory, or 0 if unknown.
    DEVICE_MEMORY_GB is a hard-coded table of device memory sizes. The KV budget is
    the available memory minus the model parameters, divided by the per-token KV size.
    """
    memory_gb = DEVICE_MEMORY_GB.get(device)
    if memory_gb is None:
        return 0
    available = int(memory_gb * (1.0 - MEMORY_MARGIN) * 1024**3)
    budget = available - param_bytes(spec, tp)
    per_token = kv_bytes_per_token(spec, tp)
    if budget <= 0 or per_token <= 0:
        return 0
    return budget // per_token


def _load_compute(path: Path) -> dict:
    """
    Load the compute coefficients CSV into a dictionary keyed by (device, model, tp).
    """
    import csv

    chosen = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["fit"] != COMPUTE_FIT:
                continue
            key = (row["device"], row["model"], int(row["tp"]))
            if key in chosen:
                raise ValueError(f"Duplicate operating coefficients for {key}")
            chosen[key] = {
                "a": float(row["a_ms_per_token"]),
                "b": float(row["b_ms"]),
                "alpha": float(row["alpha"]),
                "delta": float(row["delta_ms"]),
                "beta": float(row["beta"]),
                "epsilon": float(row["epsilon_ms"]),
                "num_layers": int(row["num_layers"]),
            }
    return chosen


def _load_network(path: Path) -> dict:
    """
    Load the network coefficients CSV into a dictionary keyed by (network, num_workers).
    """
    import csv

    chosen = {}
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["fit"] != NETWORK_FIT:
                continue
            key = (row["network"], int(row["num_workers"]))
            if key in chosen:
                raise ValueError(f"Duplicate all-reduce coefficients for {key}")
            chosen[key] = {
                "q": float(row["q_ms"]),
                "p": float(row["p_ms_per_byte"]),
            }
    return chosen


def iteration_ms(
    layers: int,
    coeff: dict,
    hidden: int,
    prefill: int,
    chunk: float,
    prefill_kv: float,
    decode: int,
    batch: float,
    decode_kv: float,
    communicate: bool,
) -> float:
    """
    One pipeline-parallel-1 iteration, in milliseconds.
    """
    tokens = prefill * chunk + decode * batch
    layer = (
        coeff["a"] * tokens
        + coeff["b"]
        + prefill * (coeff["alpha"] * chunk * (chunk + prefill_kv) + coeff["delta"])
        + decode * (coeff["beta"] * batch * decode_kv + coeff["epsilon"])
    )
    if communicate:
        layer += 2.0 * (coeff["q"] + coeff["p"] * (2.0 * hidden * tokens) + LAUNCH_MS)
    return layers * layer


def t_batch_terms(
    resolved: dict,
    *,
    Ip: int,
    Cj: float,
    Kp: float,
    Id: int,
    B: float,
    Kd: float,
) -> dict:
    """
    Break one iteration into the DES formula. Times are milliseconds.
    n = Ip*Cj + Id*B
    Tar(n) = q + p*(2*H*n)
    Tbatch = L * [a*n + b + Ip*{alpha*Cj*(Cj+Kp)+delta} + Id*{beta*B*Kd+epsilon} + 2*(Tar(n)+launch)]

    TP=1 stores q, p, and launch_ms as 0, so the communication term is 0.
    Ip and Id are 1 when that phase is in the iteration and 0 otherwise.
    """
    coeff = resolved["coefficients"]
    n = Ip * Cj + Id * B
    gemm = coeff["a_ms_per_token"] * n + coeff["b_ms"]
    prefill = Ip * (coeff["alpha"] * Cj * (Cj + Kp) + coeff["delta_ms"])
    decode = Id * (coeff["beta"] * B * Kd + coeff["epsilon_ms"])
    tar = coeff["q_ms"] + coeff["p_ms_per_byte"] * (2.0 * resolved["hidden"] * n)
    comm = 2.0 * (tar + coeff["launch_ms"])
    layer = gemm + prefill + decode + comm
    return {
        "n": n,
        "gemm_ms": gemm,
        "prefill_attn_ms": prefill,
        "decode_attn_ms": decode,
        "tar_ms": tar,
        "comm_ms": comm,
        "layer_ms": layer,
        "t_batch_ms": resolved["num_layers"] * layer,
    }


def t_batch(
    resolved: dict,
    *,
    Ip: int,
    Cj: float,
    Kp: float,
    Id: int,
    B: float,
    Kd: float,
) -> float:
    """
    Return one iteration time in milliseconds. See t_batch_terms for the formula.
    """
    return t_batch_terms(resolved, Ip=Ip, Cj=Cj, Kp=Kp, Id=Id, B=B, Kd=Kd)["t_batch_ms"]


def _context_limits(layers: int, coeff: dict, hidden: int, communicate: bool, kv_tokens: int, context: int) -> dict:
    """
    Return the batch, KV, and chunk limits for one context length.
    """
    if communicate:
        t0 = layers * (coeff["b"] + coeff["epsilon"] + 2.0 * coeff["q"] + 2.0 * LAUNCH_MS)
        t1 = layers * (coeff["a"] + coeff["beta"] * context + 4.0 * coeff["p"] * hidden)
    else:
        t0 = layers * (coeff["b"] + coeff["epsilon"])
        t1 = layers * (coeff["a"] + coeff["beta"] * context)
    knee = t0 / t1 if t0 > 0 and t1 > 0 else None
    batch_kv = (kv_tokens // context) if kv_tokens > 0 else 0
    if kv_tokens <= 0:
        binding, high = "weights", 0.0
    elif batch_kv < 1:
        binding, high = "memory", 0.0
    else:
        caps = [("profiled", float(PROFILED_MAX_BATCH)), ("memory", float(batch_kv))]
        if knee is not None:
            caps.append(("knee", knee))
        binding, high = min(caps, key=lambda item: item[1])
    low = OPERATING_MIN_BATCH if high >= OPERATING_MIN_BATCH else (1 if high >= 1 else 0)
    recommended = high if high >= 1 else 0.0
    chunk = None
    chunk_ratio = None
    if recommended >= 1:
        decode_ms = iteration_ms(layers, coeff, hidden, 0, 0, 0, 1, recommended, context, communicate)
        for candidate in CHUNK_CANDIDATES:
            mixed = iteration_ms(
                layers, coeff, hidden, 1, candidate, 0, 1, recommended, context, communicate
            )
            ratio = mixed / decode_ms if decode_ms > 0 else None
            if ratio is not None and ratio <= 2.0:
                chunk = candidate
                chunk_ratio = ratio
        if chunk is None:
            chunk = CHUNK_CANDIDATES[0]
            mixed = iteration_ms(
                layers, coeff, hidden, 1, chunk, 0, 1, recommended, context, communicate
            )
            chunk_ratio = mixed / decode_ms if decode_ms > 0 else None
    return {
        "context": context,
        "t0_ms": t0,
        "t1_ms": t1,
        "knee_batch": knee,
        "throughput_ceiling_tok_s": (1000.0 / t1) if t1 > 0 else None,
        "kv_batch_cap": batch_kv,
        "batch_low": low,
        "batch_high": high,
        "batch_binding": binding,
        "chunk_size": chunk,
        "chunk_over_decode": chunk_ratio,
        "chunk_within_2x": bool(chunk_ratio is not None and chunk_ratio <= 2.0),
    }


def resolve(
    device: str,
    model: str,
    tp: int,
    network: str | None = None,
    compute_path: Path = DEFAULT_COMPUTE,
    network_path: Path = DEFAULT_NETWORK,
) -> dict:
    """
    Return the unique fit and the batch, KV, and chunk limits.
    Raises KeyError when the compute profile or, for TP > 1, the network
    profile is missing. network is ignored when tp is 1.
    """
    compute_path = _find_output(compute_path)
    spec = MODEL_SPECS[model]
    compute = _load_compute(compute_path)
    coeff = dict(compute[(device, model, tp)])
    hidden = int(spec["embedding_dim"])
    communicate = tp > 1
    if communicate:
        network_path = _find_output(network_path)
        if not network:
            raise KeyError("network is required when tensor parallel is greater than 1")
        network_coeff = _load_network(network_path)[(network, tp)]
        coeff["q"] = network_coeff["q"]
        coeff["p"] = network_coeff["p"]
    else:
        network = None
        coeff["q"] = 0.0
        coeff["p"] = 0.0
    kv_tokens = _token_budget(device, spec, tp)
    contexts = [
        _context_limits(coeff["num_layers"], coeff, hidden, communicate, kv_tokens, context)
        for context in CONTEXT_GRID
    ]
    return {
        "device": device,
        "model": model,
        "tp": tp,
        "network": network,
        "hidden": hidden,
        "num_layers": coeff["num_layers"],
        "communicate": communicate,
        "kv_token_budget": kv_tokens,
        "weights_fit": kv_tokens > 0,
        "coefficients": {
            "a_ms_per_token": coeff["a"],
            "b_ms": coeff["b"],
            "alpha": coeff["alpha"],
            "delta_ms": coeff["delta"],
            "beta": coeff["beta"],
            "epsilon_ms": coeff["epsilon"],
            "q_ms": coeff["q"],
            "p_ms_per_byte": coeff["p"],
            "launch_ms": LAUNCH_MS if communicate else 0.0,
        },
        "contexts": contexts,
    }


def available(
    compute_path: Path = DEFAULT_COMPUTE,
    network_path: Path = DEFAULT_NETWORK,
) -> list[dict]:
    """
    Return all available configurations of device, model, tensor parallel, and network.
    """
    compute_path = _find_output(compute_path)
    network_path = _find_output(network_path)
    compute = _load_compute(compute_path)
    networks = _load_network(network_path)
    rows = []
    for device, model, tp in sorted(compute):
        if tp == 1:
            rows.append({"device": device, "model": model, "tp": tp, "network": None})
            continue
        matched = [name for (name, workers) in networks if workers == tp and name.startswith(device)]
        for name in sorted(matched):
            rows.append({"device": device, "model": model, "tp": tp, "network": name})
    return rows


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments. Currently supported options in the current 
    prearranged data analysis framework are: 
    --device: a40, a100, h100, l4, l40, l4d, l40d, l4d_80gb, l40d_80gb, l4d_160gb, 
              l40d_160gb, l4d_320gb, l40d_320gb.
    --model: meta-llama, Llama-2-7b-hf, Llama-2-13b-hf, Llama-2-70b-hf, Llama-2-7b-chat-hf, 
             Llama-2-13b-chat-hf, Llama-2-70b-chat-hf, Llama-2-7b-instruct-hf, 
             Llama-2-13b-instruct-hf, Llama-2-70b-instruct-hf.
    --tp(The tensor parallelism degree): 1, 2, 4. 
    --network(The network profile name): a100_dgx, a100_4x, a100_8x, h100_dgx, h100_4x, 
                                         h100_8x, l4_4x, l4_8x, l40_4x, l40_8x. 
    --list(List available configurations):   
    --compute: Path to the compute coefficients CSV file.  
    --network-csv: Path to the network coefficients CSV file.
    """
    
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--tp", type=int, default=None)
    parser.add_argument("--network", type=str, default=None)
    parser.add_argument("--list", action="store_true", help="List keys that resolve")
    parser.add_argument("--compute", type=Path, default=DEFAULT_COMPUTE)
    parser.add_argument("--network-csv", type=Path, default=DEFAULT_NETWORK)
    return parser.parse_args()


def main() -> None:
    """
    Resolve one DES configuration to a unique service-time fit and its limits.
    """
    args = parse_args()
    if args.list or not (args.device and args.model and args.tp):
        rows = available(args.compute, args.network_csv)
        for row in rows:
            network = row["network"] or "-"
            print(f"{row['device']:<6} {row['model']:<42} {row['tp']:>3} {network}")
        print(f"{len(rows)} configurations")
        return
    resolved = resolve(args.device, args.model, args.tp, args.network, args.compute, args.network_csv)
    print(json.dumps(resolved, indent=2))


if __name__ == "__main__":
    main()
