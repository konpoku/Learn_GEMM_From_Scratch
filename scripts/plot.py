#!/usr/bin/env python3
"""
plot.py — Visualise GEMM benchmark results.

Usage:
    python3 scripts/plot.py results/benchmark.csv
    python3 scripts/plot.py results/benchmark.csv --metric tflops
    python3 scripts/plot.py results/benchmark.csv --metric time_ms
    python3 scripts/plot.py results/benchmark.csv --out my_plot.png
"""

import sys
import os
import argparse
import csv
from collections import defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")          # headless — saves to file
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print("Error: matplotlib is not installed.  Run:  pip install matplotlib")
    sys.exit(1)


# ---- Aesthetics ------------------------------------------------------------ #

METHOD_STYLE = {
    "cuBLAS": dict(color="#2ca02c", linewidth=2.5, linestyle="-",  marker="o"),   # green
    "Naive":  dict(color="#d62728", linewidth=2.0, linestyle="--", marker="s"),   # red
    "v1":     dict(color="#1f77b4", linewidth=2.0, linestyle="-",  marker="^"),   # blue
    "v2":     dict(color="#ff7f0e", linewidth=2.0, linestyle="-",  marker="D"),   # orange
    "v3":     dict(color="#9467bd", linewidth=2.0, linestyle="-",  marker="P"),   # purple
}

# Order methods appear in the legend
METHOD_ORDER = ["cuBLAS", "Naive", "v1", "v2", "v3"]

METRIC_LABELS = {
    "tflops":   "Performance (TFLOPS)",
    "time_ms":  "Latency (ms)",
}


# ---- Data loading ---------------------------------------------------------- #

def load_csv(path):
    """Return dict: method -> {size -> value} for both metrics."""
    data = defaultdict(lambda: defaultdict(dict))   # data[metric][method][size]

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            size     = int(row["size"])
            method   = row["method"].strip()
            time_ms  = float(row["time_ms"])
            tflops   = float(row["tflops"])
            data["tflops"][method][size]  = tflops
            data["time_ms"][method][size] = time_ms

    return data


# ---- Plotting -------------------------------------------------------------- #

def plot_metric(data_by_method, metric, title_suffix, out_path):
    fig, ax = plt.subplots(figsize=(9, 6))

    methods_present = [m for m in METHOD_ORDER if m in data_by_method]
    # also catch any user-named methods not in METHOD_ORDER
    for m in sorted(data_by_method):
        if m not in methods_present:
            methods_present.append(m)

    for method in methods_present:
        size_dict = data_by_method[method]
        sizes  = sorted(size_dict.keys())
        values = [size_dict[s] for s in sizes]

        style = METHOD_STYLE.get(method, dict(linewidth=2.0, linestyle="-", marker="x"))
        ax.plot(sizes, values, label=method, markersize=7, **style)

    ax.set_xlabel("Matrix Size (N×N)", fontsize=12)
    ax.set_ylabel(METRIC_LABELS[metric], fontsize=12)
    ax.set_title(f"GEMM Benchmark — {title_suffix}", fontsize=14)
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(fontsize=11)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    print(f"Saved: {out_path}")
    plt.close(fig)


# ---- Entry point ----------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(description="Plot GEMM benchmark results")
    parser.add_argument("csv", help="Path to benchmark CSV file")
    parser.add_argument("--metric", choices=["tflops", "time_ms", "both"],
                        default="both", help="Metric to plot (default: both)")
    parser.add_argument("--out", default=None,
                        help="Output image path (default: same directory as CSV, .png)")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"Error: file not found: {args.csv}")
        sys.exit(1)

    data = load_csv(args.csv)
    base = os.path.splitext(args.csv)[0]

    if args.metric in ("tflops", "both"):
        out = (args.out if args.out and args.metric != "both"
               else base + "_tflops.png")
        plot_metric(data["tflops"], "tflops", "TFLOPS vs Matrix Size", out)

    if args.metric in ("time_ms", "both"):
        out = (args.out if args.out and args.metric != "both"
               else base + "_latency.png")
        plot_metric(data["time_ms"], "time_ms", "Latency vs Matrix Size", out)


if __name__ == "__main__":
    main()
