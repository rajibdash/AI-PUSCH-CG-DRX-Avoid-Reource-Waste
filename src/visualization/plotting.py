#!/usr/bin/env python3

"""
Publication-Quality Visualization & Plotting Utilities for 5G NR PUSCH CG + DTX/DRX Simulation.

Reads `benchmark_results.json` produced by `train_ppo.py` or `scripts/evaluate.py` and generates a suite of figures
highlighting Configured Grant (CG) resource waste, latency-energy trade-offs,
and multi-metric policy comparisons.

Author: Rajib Dash
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from src.utils.metrics import cg_prb_shares


# Clean academic/engineering visual style
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
        "figure.dpi": 150,
    }
)


# Keys are the policy names written by train_ppo.py and scripts/evaluate.py.
POLICY_LABELS = {
    "DG-Only+C-DRX": "DG Only\n+ C-DRX",
    "Static-Aggressive-CG": "Static CG\nAggressive",
    "Static-Conservative-CG": "Static CG\nConservative",
    "Queue-Threshold": "Queue\nThreshold",
    "DG-Only": "DG Only\n+ Cell-DTX",
    "Static-CG-NoDRX": "Static CG\n(Always-On)",
    "Static-CG+DRX": "Static CG\n+ C-DRX",
    "Heuristic-Adaptive": "Heuristic\nAdaptive",
    "PPO": "AI-Assisted\nPPO (Ours)",
    "PPO+GRU": "PPO + GRU\n(Ours)",
    "PPO+TCN": "PPO + TCN\n(Ours)",
}
# Order of the policies on the x-axis
POLICY_ORDER = list(POLICY_LABELS)

# One fixed color per policy in all figures
POLICY_COLORS = {
    "DG-Only+C-DRX": "#6c757d",
    "Static-Aggressive-CG": "#8c1d18",
    "Static-Conservative-CG": "#e377c2",
    "Queue-Threshold": "#17becf",
    "DG-Only": "#adb5bd",
    "Static-CG-NoDRX": "#d9534f",
    "Static-CG+DRX": "#f0ad4e",
    "Heuristic-Adaptive": "#5bc0de",
    "PPO": "#2ca02c",
    "PPO+GRU": "#1b7837",
    "PPO+TCN": "#7fbf7b",
}


def _ordered_policies(results: Dict[str, dict]) -> List[str]:
    """
    Known policies in display order, followed by any others.

    Args:
        results: KPIs per policy, as written by the benchmark script
    """
    ordered = [p for p in POLICY_ORDER if p in results]
    extras = [p for p in results if p not in ordered]
    return ordered + extras


def plot_cg_waste_breakdown(
    results: Dict[str, dict],
    output_path: Path,
) -> None:
    """
    Stacked bar chart decomposing total allocated CG PRBs into:
      1. Useful MAC Payload PRBs (effective goodput)
      2. Idle CG Occasion Waste (empty grants + padding BSR)
      3. Partial Padding Waste (under-filled TBS)
      4. Repetition Waste (redundant blind HARQ copies)

    Args:
        results: KPIs per policy, as written by the benchmark script
        output_path: path of the PNG file to write
    """
    policies = _ordered_policies(results)
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    x = np.arange(len(policies))

    # Shares of all allocated CG PRBs; the four parts add up to 100%.
    shares = [cg_prb_shares(results[p]) for p in policies]
    useful_arr, idle_arr, partial_arr, rep_arr = (
        np.array([s[key] * 100.0 for s in shares])
        for key in ("useful", "idle", "partial", "repetition")
    )

    fig, ax = plt.subplots(figsize=(11.0, 5.0))
    width = 0.55

    # Stack the segments: each one starts on top of the previous ones.
    ax.bar(x, useful_arr, width, label="Useful Payload PRBs", color="#2ca02c")
    ax.bar(x, idle_arr, width, bottom=useful_arr, label="Idle CG Occasion Waste", color="#d62728")
    ax.bar(
        x,
        partial_arr,
        width,
        bottom=useful_arr + idle_arr,
        label="Partial TBS Padding Waste",
        color="#ff7f0e",
    )
    ax.bar(
        x,
        rep_arr,
        width,
        bottom=useful_arr + idle_arr + partial_arr,
        label="Blind Repetition Waste",
        color="#9467bd",
    )

    # Label every bar; policies without CG have no bar and are marked N/A.
    for idx, p in enumerate(policies):
        if results[p].get("total_cg_prbs_allocated", 0.0) <= 0:
            ax.text(
                idx,
                5.0,
                "N/A (0 CG PRBs)",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#444444",
                rotation=90,
            )
        else:
            waste_total = 100.0 - useful_arr[idx]
            ax.text(
                idx,
                101.5,
                f"Waste: {waste_total:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#222222",
            )

    ax.set_ylabel("Share of Allocated CG PRBs (%)")
    ax.set_title("Configured Grant (CG) PRB Utilization vs. Resource Waste Decomposition")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4, frameon=False)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_latency_energy_pareto(
    results: Dict[str, dict],
    output_path: Path,
) -> None:
    """
    2-panel figure:
      Left: P99 Packet Latency vs. UE Energy per MB (Pareto trade-off scatter).
      Right: Combined UE + gNB Energy per MB bar comparison with sleep ratios.

    Args:
        results: KPIs per policy, as written by the benchmark script
        output_path: path of the PNG file to write
    """
    policies = _ordered_policies(results)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 5.2))

    # --- Left Panel: Latency vs UE Energy Pareto ---
    for p in policies:
        m = results[p]
        lat_p99 = m["latency_p99_ms"]
        ue_e = m["ue_energy_mj_per_mb"] / 1000.0
        color = POLICY_COLORS.get(p, "#1f77b4")
        label = POLICY_LABELS.get(p, p).replace("\n", " ")
        ax1.scatter(
            ue_e,
            lat_p99,
            s=140,
            color=color,
            edgecolors="black",
            linewidth=1.0,
            zorder=4,
            label=label,
        )
        ax1.annotate(
            label,
            (ue_e, lat_p99),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=8,
        )

    ax1.set_xlabel("UE Energy Consumption (J / MB)  [Lower is Better]")
    ax1.set_ylabel("P99 Uplink Latency (ms)  [Lower is Better]")
    ax1.set_title("Latency vs. UE Energy Efficiency Trade-off")
    ax1.grid(True, alpha=0.35)
    ax1.margins(x=0.18)  # Room for the point labels

    # --- Right Panel: Stacked UE + gNB Energy per MB ---
    x = np.arange(len(policies))
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    ue_vals = np.array([results[p]["ue_energy_mj_per_mb"] / 1000.0 for p in policies])
    gnb_vals = np.array([results[p]["gnb_energy_mj_per_mb"] / 1000.0 for p in policies])

    width = 0.52
    ax2.bar(x, ue_vals, width, label="UE Energy (J/MB)", color="#1f77b4")
    ax2.bar(x, gnb_vals, width, bottom=ue_vals, label="gNB Energy (J/MB)", color="#aec7e8")

    for idx, p in enumerate(policies):
        # Label each bar with the total, the UE part and the UE sleep ratio.
        tot = ue_vals[idx] + gnb_vals[idx]
        ue_sleep = results[p].get("ue_sleep_ratio", 0.0) * 100.0
        ax2.text(
            idx,
            tot * 1.02 if tot > 0 else 0.1,
            f"{tot:.0f} J/MB\n(UE {ue_vals[idx]:.1f})\n(Sleep {ue_sleep:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

    # Leave room for the three-line labels above the bars.
    max_y = float(np.max(ue_vals + gnb_vals)) if len(policies) > 0 else 1.0
    ax2.set_ylim(0, max_y * 1.22 if max_y > 0 else 1.0)
    ax2.set_ylabel("Total Energy per Delivered Payload (J / MB)")
    ax2.set_title("UE & gNB Energy Efficiency and C-DRX Sleep Ratio")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_multi_kpi_summary(
    results: Dict[str, dict],
    output_path: Path,
) -> None:
    """
    2x2 dashboard comparing:
      (a) Mean & P99 Latency (ms)
      (b) CG Occasion Idle Ratio (%) & PRB Waste Ratio (%)
      (c) Effective Spectral Efficiency (bits / PRB) & Reliability (%)
      (d) Episode Mean Reward

    Args:
        results: KPIs per policy, as written by the benchmark script
        output_path: path of the PNG file to write
    """
    policies = _ordered_policies(results)
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    x = np.arange(len(policies))
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(17.0, 9.0))

    # (a) Latency
    ax = axes[0, 0]
    lat_mean = [results[p].get("latency_mean_ms", 0.0) for p in policies]
    lat_p99 = [results[p].get("latency_p99_ms", 0.0) for p in policies]
    ax.bar(x - width / 2, lat_mean, width, label="Mean Latency", color="#4e79a7")
    ax.bar(x + width / 2, lat_p99, width, label="P99 Latency", color="#f28e2b")
    ax.set_ylabel("Latency (ms)")
    ax.set_title("(a) End-to-End Uplink Packet Latency")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    # (b) CG Idle Ratio & PRB Waste Ratio
    ax = axes[0, 1]
    idle_ratio = [results[p].get("cg_idle_ratio", 0.0) * 100.0 for p in policies]
    waste_ratio = [results[p].get("prb_waste_ratio", 0.0) * 100.0 for p in policies]
    ax.bar(x - width / 2, idle_ratio, width, label="CG Idle Ratio (%)", color="#e15759")
    ax.bar(x + width / 2, waste_ratio, width, label="PRB Waste Ratio (%)", color="#b07aa1")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Configured Grant Idle & PRB Waste Ratios")
    ax.set_ylim(0, 105)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()

    # (c) Effective Goodput per PRB
    ax = axes[1, 0]
    eff_bp_prb = [results[p].get("effective_bits_per_prb", 0.0) for p in policies]
    colors = [POLICY_COLORS.get(p, "#59a14f") for p in policies]
    bars = ax.bar(x, eff_bp_prb, width=0.5, color=colors)
    for bar, val in zip(bars, eff_bp_prb):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.02,
            f"{val:.0f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax.set_ylim(0, max(eff_bp_prb) * 1.18 if max(eff_bp_prb) > 0 else 100)
    ax.set_ylabel("Effective Goodput (bits / allocated PRB)")
    ax.set_title("(c) Radio Spectrum Efficiency (Effective Bits / PRB)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    # (d) Mean Episode Reward
    ax = axes[1, 1]
    rewards = [results[p].get("mean_reward", 0.0) for p in policies]
    bars = ax.bar(x, rewards, width=0.5, color=colors)
    for bar, val in zip(bars, rewards):
        # Rewards are mostly negative: place the label outside the bar on either side of 0.
        va = "bottom" if val >= 0 else "top"
        offset = abs(val) * 0.03 if val != 0 else 0.5
        y_pos = val + offset if val >= 0 else val - offset
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            y_pos,
            f"{val:.1f}",
            ha="center",
            va=va,
            fontsize=8.5,
        )
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Cumulative Episode Reward")
    ax.set_title("(d) Multi-Objective RL Reward Comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def generate_all_plots(
    results_json_path: str | Path,
    output_dir: Optional[str | Path] = None,
) -> List[Path]:
    """
    Load benchmark JSON results and render all three comparison figures, by default
    into a ``figures`` directory next to the JSON file.

    Args:
        results_json_path: JSON file of the single-UE benchmark
        output_dir: directory for the PNG files; None = figures/ next to the JSON
    """
    results_path = Path(results_json_path)
    out_dir = Path(output_dir) if output_dir is not None else results_path.parent / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    # The JSON also holds run settings; the KPIs are under "results".
    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)["results"]

    generated_files: List[Path] = []

    p1 = out_dir / "fig1_cg_waste_breakdown.png"
    plot_cg_waste_breakdown(results, p1)
    generated_files.append(p1)

    p2 = out_dir / "fig2_latency_energy_pareto.png"
    plot_latency_energy_pareto(results, p2)
    generated_files.append(p2)

    p3 = out_dir / "fig3_multi_kpi_dashboard.png"
    plot_multi_kpi_summary(results, p3)
    generated_files.append(p3)

    return generated_files


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(
        description="Generate comparison charts from 5G NR PUSCH CG + DRX benchmark results."
    )
    parser.add_argument(
        "--results",
        type=str,
        default="results/xr/benchmark_results.json",
        help="Path to benchmark_results.json produced by train_ppo.py",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory to save PNG figures (default: figures/ next to the JSON file)",
    )
    args = parser.parse_args()
    # Render the figures and list the files.
    files = generate_all_plots(args.results, args.out_dir)
    for f in files:
        print(f"Saved figure: {f}")


if __name__ == "__main__":
    main()
