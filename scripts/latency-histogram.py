#!/usr/bin/env python3
"""Plot a histogram of per-sample latency (TTFB) from benchmark runs in the DB."""

import argparse
import sqlite3
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt

# Match the chart chrome used by pareto-frontier-plot.py.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
DOT = "#2a78d6"
BAND = "#1baf7a"


def load_latencies(db_path: Path, column: str, service: str | None) -> tuple[list[float], list[str]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    where = f"{column} IS NOT NULL AND {column} > 0"
    params: list = []
    if service:
        where += " AND service_name = ?"
        params.append(service)
    rows = conn.execute(
        f"SELECT {column} AS v, service_name FROM results WHERE {where}", params
    ).fetchall()
    conn.close()
    return [r["v"] for r in rows], [r["service_name"] for r in rows]


def plot_histogram(values: list[float], label: str, output_path: str, bins: int) -> None:
    values = sorted(values)
    n = len(values)
    p50 = values[n // 2]
    p95 = values[int(n * 0.95)]
    p99 = values[int(n * 0.99)]
    mean = st.mean(values)

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    ax.hist(values, bins=bins, color=DOT, edgecolor=SURFACE, linewidth=0.6, alpha=0.9)

    # Reference lines for median and tail percentiles, called out in a legend
    # so labels never collide with the tall bars around the median.
    for x, lbl, color in [
        (p50, f"P50  {p50 * 1000:.0f} ms", BAND),
        (p95, f"P95  {p95 * 1000:.0f} ms", INK_2),
        (p99, f"P99  {p99 * 1000:.0f} ms", MUTED),
    ]:
        ax.axvline(x, color=color, linestyle="--", linewidth=1.3, label=lbl)
    legend = ax.legend(
        frameon=False, fontsize=10, labelcolor=INK_2, loc="upper right",
    )
    legend.set_title("percentile", prop={"size": 9})

    ax.set_xlabel(f"{label} (seconds)", color=INK_2, fontsize=11)
    ax.set_ylabel("Number of samples", color=INK_2, fontsize=11)
    ax.set_title(
        f"{label} distribution  ·  n={n}  ·  mean {mean * 1000:.0f} ms",
        color=INK, fontsize=13, pad=12,
    )

    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(GRID)
    ax.tick_params(colors=MUTED)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, facecolor=SURFACE)
    print(f"Wrote {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="stt_benchmark_data/results.db", type=Path)
    parser.add_argument(
        "--metric", choices=["ttfb", "ttfs"], default="ttfb",
        help="ttfb = time-to-first-byte, ttfs = end-of-turn latency",
    )
    parser.add_argument("--service", default=None, help="Filter to one service (default: all)")
    parser.add_argument("--bins", type=int, default=40)
    parser.add_argument("--output", default="assets/stt_latency_histogram.png")
    args = parser.parse_args()

    column = f"{args.metric}_seconds"
    label = "TTFB" if args.metric == "ttfb" else "End-of-turn latency (TTFS)"
    values, services = load_latencies(args.db, column, args.service)
    if not values:
        raise SystemExit(f"No {column} values found in {args.db}")

    uniq = sorted(set(services))
    scope = args.service or (uniq[0] if len(uniq) == 1 else f"{len(uniq)} services")
    plot_histogram(values, f"{label} — {scope}", args.output, args.bins)


if __name__ == "__main__":
    main()
