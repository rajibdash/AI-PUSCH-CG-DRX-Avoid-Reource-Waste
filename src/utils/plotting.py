#!/usr/bin/env python3

"""
Publication-Quality Visualization & Plotting Utilities for 5G NR PUSCH CG + DTX/DRX Simulation.

Reads `benchmark_results.json` produced by `train_ppo.py` (or directly accepts
`EpisodeMetricsTracker.summary()` dictionaries) and generates a suite of figures
highlighting Configured Grant (CG) resource waste, latency-energy trade-offs,
and multi-metric policy comparisons.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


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


POLICY_ORDER = [
    "DG_Only",
    "Static_CG_NoDRX",
    "Static_CG_WithDRX",
    "Heuristic_Adaptive",
    "PPO_AI_Scheduler",
]

POLICY_LABELS = {
    "DG_Only": "DG Only\n(No CG)",
    "Static_CG_NoDRX": "Static CG\n(Always-On)",
    "Static_CG_WithDRX": "Static CG\n+ C-DRX",
    "Heuristic_Adaptive": "Heuristic\nAdaptive",
    "PPO_AI_Scheduler": "AI-Assisted\nPPO (Ours)",
}

POLICY_COLORS = {
    "DG_Only": "#6c757d",
    "Static_CG_NoDRX": "#d9534f",
    "Static_CG_WithDRX": "#f0ad4e",
    "Heuristic_Adaptive": "#5bc0de",
    "PPO_AI_Scheduler": "#2ca02c",
}


def _ordered_policies(results: Dict[str, dict]) -> List[str]:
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
    """
    policies = _ordered_policies(results)
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    x = np.arange(len(policies))

    useful_pct = []
    idle_pct = []
    partial_pct = []
    rep_pct = []

    for p in policies:
        m = results[p]
        total_prbs = max(m.get("total_cg_prbs_allocated", 0.0), 1e-6)
        if m.get("total_cg_prbs_allocated", 0.0) <= 0:
            # DG-only has zero CG allocation
            useful_pct.append(0.0)
            idle_pct.append(0.0)
            partial_pct.append(0.0)
            rep_pct.append(0.0)
            continue

        u = m.get("prb_utilization_efficiency", 0.0) * 100.0
        i = m.get("waste_share_idle", 0.0) * 100.0
        pa = m.get("waste_share_partial", 0.0) * 100.0
        r = m.get("waste_share_repetition", 0.0) * 100.0

        useful_pct.append(u)
        idle_pct.append(i)
        partial_pct.append(pa)
        rep_pct.append(r)

    useful_arr = np.array(useful_pct)
    idle_arr = np.array(idle_pct)
    partial_arr = np.array(partial_pct)
    rep_arr = np.array(rep_pct)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    width = 0.55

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
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", ncol=2, frameon=True)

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
    """
    policies = _ordered_policies(results)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # --- Left Panel: Latency vs UE Energy Pareto ---
    for p in policies:
        m = results[p]
        lat_p99 = m.get("latency_p99_ms", 0.0)
        ue_e = m.get("ue_energy_j_per_mb", 0.0)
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

    # --- Right Panel: Stacked UE + gNB Energy per MB ---
    x = np.arange(len(policies))
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    ue_vals = np.array([results[p].get("ue_energy_j_per_mb", 0.0) for p in policies])
    gnb_vals = np.array([results[p].get("gnb_energy_j_per_mb", 0.0) for p in policies])

    width = 0.52
    ax2.bar(x, ue_vals, width, label="UE Energy (J/MB)", color="#1f77b4")
    ax2.bar(x, gnb_vals, width, bottom=ue_vals, label="gNB Incremental Energy (J/MB)", color="#aec7e8")

    for idx, p in enumerate(policies):
        tot = ue_vals[idx] + gnb_vals[idx]
        ue_sleep = results[p].get("ue_sleep_ratio", 0.0) * 100.0
        ax2.text(
            idx,
            tot * 1.02 if tot > 0 else 0.1,
            f"{tot:.2f} J/MB\n(Sleep {ue_sleep:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=7.8,
        )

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
    """
    policies = _ordered_policies(results)
    labels = [POLICY_LABELS.get(p, p) for p in policies]
    x = np.arange(len(policies))
    width = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))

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
    output_dir: str | Path = "results/figures",
) -> List[Path]:
    """Load benchmark JSON results and render all three comparison figures."""
    results_path = Path(results_json_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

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
    parser = argparse.ArgumentParser(
        description="Generate comparison charts from 5G NR PUSCH CG + DRX benchmark results."
    )
    parser.add_argument(
        "--results",
        type=str,
        default="results/benchmark_results.json",
        help="Path to benchmark_results.json produced by train_ppo.py",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/figures",
        help="Directory to save PNG figures",
    )
    args = parser.parse_args()
    files = generate_all_plots(args.results, args.out_dir)
    for f in files:
        print(f"Saved figure: {f}")


if __name__ == "__main__":
    main()
