"""Measure the Stage 3 requirement for 50 post-warm-up API predictions."""

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime, timezone
import pandas as pd
import requests

from deployment.settings import DATA, ROOT
from src.config import ALL_COLS
from src.data import load_cmapss

def build_payload(engine_history, engine_id, cycle):
    """Build a valid API request using only readings available up to a cycle."""
    history = engine_history.iloc[:cycle][ALL_COLS]
    return {
        "engine_id": int(engine_id),
        "current_cycle": int(cycle),
        "history": history.to_dict(orient="records"),
    }

def send_prediction(api_url, payload, timeout):
    """Send one prediction and return end-to-end client latency in ms."""
    start = time.perf_counter()
    response = requests.post(
        f"{api_url.rstrip('/')}/predict",
        json=payload,
        timeout=timeout,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000
    response.raise_for_status()
    result = response.json()
    if not 0 <= float(result["failure_probability"]) <= 1:
        raise RuntimeError("API returned an invalid failure probability.")
    if int(result["current_cycle"]) != int(payload["current_cycle"]):
        raise RuntimeError("API response cycle does not match the request.")
    return elapsed_ms, result

def run_benchmark(api_url, request_count=50, timeout=60):
    """Warm the model, run valid predictions and save benchmark evidence."""
    health_response = requests.get(
        f"{api_url.rstrip('/')}/health",
        timeout=10,
    )
    health_response.raise_for_status()
    health = health_response.json()
    
    test_data = load_cmapss(DATA / "raw" / "test_FD001.txt")

    engine_lengths = test_data.groupby("unit").size()
    engine_id = int(
        engine_lengths.sort_values(ascending=False).index[0]
    )

    engine_history = test_data.loc[
        test_data["unit"] == engine_id,
        ALL_COLS,
    ].sort_values("cycle").reset_index(drop=True)

    if len(engine_history) < request_count:
        raise ValueError(
            f"Selected held-out engine {engine_id} has only "
            f"{len(engine_history)} cycles; {request_count} are required."
        )

    # Warm-up request is separate and excluded from the 50 measured calls.
    warmup_payload = build_payload(engine_history, engine_id, 1)
    send_prediction(api_url, warmup_payload, timeout)

    latencies = []

    for cycle in range(1, request_count + 1):
        payload = build_payload(engine_history, engine_id, cycle)
        elapsed_ms, _ = send_prediction(api_url, payload, timeout)
        latencies.append(elapsed_ms)

    latency_series = pd.Series(latencies, dtype=float)
    p95_ms = float(latency_series.quantile(0.95))
    within_limit = int((latency_series <= 5000).sum())
    required_within_limit = math.ceil(0.95 * request_count)

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "api_url": api_url,
        "model_name": health.get("model_name"),
        "model_version": health.get("model_version"),
        "dataset": "NASA C-MAPSS FD001 official test split",
        "engine_id": engine_id,
        "warmup_requests": 1,
        "measured_valid_requests": request_count,
        "latency_measurement": "client-side end-to-end request duration",
        "latency_ms": {
            "mean": float(latency_series.mean()),
            "median": float(latency_series.median()),
            "p95": p95_ms,
            "maximum": float(latency_series.max()),
        },
        "requests_within_5_seconds": within_limit,
        "required_requests_within_5_seconds": required_within_limit,
        "pass": bool(
            within_limit >= required_within_limit
            and p95_ms <= 5000
        ),
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "Not reported by OS",
            "logical_cpu_count": os.cpu_count(),
            "python_version": sys.version,
        },
        "individual_request_latency_ms": [
            round(value, 3) for value in latencies
        ],
    }

    output_dir = ROOT / "reports" / "benchmarks"
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / f"api_latency_{timestamp}.json"
    output_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print(f"\nBenchmark report saved to: {output_path.relative_to(ROOT)}")

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark 50 valid post-warm-up prediction requests."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("API_URL", "http://127.0.0.1:8000"),
        help="Base URL of the running FastAPI service.",
    )
    parser.add_argument(
        "--requests",
        type=int,
        default=50,
        help="Number of measured requests (default: 50).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Per-request timeout in seconds (default: 60).",
    )

    args = parser.parse_args()

    if args.requests < 50:
        parser.error("At least 50 measured requests are required by the project NFR.")

    run_benchmark(
        api_url=args.url,
        request_count=args.requests,
        timeout=args.timeout,
    )


if __name__ == "__main__":
    main()
