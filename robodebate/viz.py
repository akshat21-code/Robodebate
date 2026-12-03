"""Matplotlib visualization helpers for 2D grid maps, competing paths, and benchmarks."""

from __future__ import annotations

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from robodebate.models import GridMap, PathPlan, ScenarioComparison


def render_grid_figure(
    grid: GridMap,
    plans: list[PathPlan],
    winner_agent: str | None = None,
) -> plt.Figure:
    """Render the 2D robotic environment with overlaid agent paths."""
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=130)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#1e293b")

    # Build RGB background array for grid cells
    img = np.zeros((grid.rows, grid.cols, 3), dtype=float)
    img[:, :] = [0.12, 0.16, 0.23]  # Free cell (#1e293b)

    for r, c in grid.rough_terrain:
        img[r, c] = [0.47, 0.33, 0.14]  # Rough terrain (amber-brown)
    for r, c in grid.hazards:
        img[r, c] = [0.60, 0.18, 0.18]  # Hazard zone (dark crimson)
    for r, c in grid.obstacles:
        img[r, c] = [0.03, 0.05, 0.09]  # Solid wall (near black)

    ax.imshow(img, origin="upper")

    # Subtle gridlines
    ax.set_xticks(np.arange(-0.5, grid.cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, grid.rows, 1), minor=True)
    ax.grid(which="minor", color="#334155", linestyle="-", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)
    ax.set_xticks(range(grid.cols))
    ax.set_yticks(range(grid.rows))
    ax.tick_params(colors="#94a3b8", labelsize=8)

    # Cell markers for hazards/rough/obstacles
    for r, c in grid.hazards:
        ax.text(c, r, "~", ha="center", va="center", color="#fca5a5", fontsize=11, fontweight="bold")
    for r, c in grid.rough_terrain:
        ax.text(c, r, "^", ha="center", va="center", color="#fcd34d", fontsize=10, fontweight="bold")

    # Draw paths with slight spatial jitter so overlapping segments remain visible
    offsets = np.linspace(-0.14, 0.14, max(1, len(plans)))
    for idx, plan in enumerate(plans):
        if not plan.path:
            continue
        is_winner = plan.agent_name == winner_agent
        off = offsets[idx] if len(plans) > 1 else 0.0
        xs = [p[1] + off for p in plan.path]
        ys = [p[0] + off for p in plan.path]

        lw = 3.8 if is_winner else 2.2
        alpha = 0.98 if is_winner else 0.72
        ls = "-" if is_winner else "--"
        label = f"{plan.agent_name} ({plan.metrics.steps} steps)" + (" ★ WINNER" if is_winner else "")
        ax.plot(
            xs,
            ys,
            color=plan.color,
            linewidth=lw,
            linestyle=ls,
            alpha=alpha,
            marker="o",
            markersize=4.5 if is_winner else 3.0,
            label=label,
            zorder=5 if is_winner else 4,
        )

    # Start and Goal markers
    sr, sc = grid.start
    gr, gc = grid.goal
    ax.scatter([sc], [sr], s=230, c="#22d3ee", edgecolors="white", linewidths=1.8, zorder=7)
    ax.text(sc, sr, "S", ha="center", va="center", color="#0f172a", fontsize=10, fontweight="bold", zorder=8)

    ax.scatter([gc], [gr], s=230, c="#facc15", edgecolors="white", linewidths=1.8, zorder=7)
    ax.text(gc, gr, "G", ha="center", va="center", color="#0f172a", fontsize=10, fontweight="bold", zorder=8)

    # Legend combining paths + terrain patches
    terrain_patches = [
        mpatches.Patch(color="#080d17", label="Wall (#)"),
        mpatches.Patch(color="#992e2e", label="Hazard (~)"),
        mpatches.Patch(color="#785424", label="Rough (^)"),
    ]
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(
        handles=handles + terrain_patches,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        ncol=3,
        frameon=True,
        facecolor="#0f172a",
        edgecolor="#334155",
        labelcolor="#e2e8f0",
        fontsize=8,
    )
    ax.set_title(grid.title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    fig.tight_layout()
    return fig


def render_benchmark_figure(comparisons: list[ScenarioComparison]) -> plt.Figure:
    """Render side-by-side comparison bar charts: Single-Agent Baseline vs RoboDebate."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=130)
    fig.patch.set_facecolor("#0f172a")

    labels = [c.scenario_name.replace("_", "\n") for c in comparisons]
    x = np.arange(len(labels))
    width = 0.36

    # Chart 1: Mission Composite Score
    ax1 = axes[0]
    ax1.set_facecolor("#1e293b")
    b_scores = [c.baseline_mission_score for c in comparisons]
    m_scores = [c.multidebate_mission_score for c in comparisons]
    ax1.bar(x - width / 2, b_scores, width, label="Single-Agent Baseline", color="#64748b")
    ax1.bar(x + width / 2, m_scores, width, label="RoboDebate (Multi-Agent)", color="#10b981")
    ax1.set_title("Mission Score (Constraint-Aligned)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax1.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax1.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    ax1.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Chart 2: Safety Score
    ax2 = axes[1]
    ax2.set_facecolor("#1e293b")
    b_saf = [c.baseline_safety_score for c in comparisons]
    m_saf = [c.multidebate_safety_score for c in comparisons]
    ax2.bar(x - width / 2, b_saf, width, label="Single-Agent Baseline", color="#ef4444")
    ax2.bar(x + width / 2, m_saf, width, label="RoboDebate (Multi-Agent)", color="#3b82f6")
    ax2.set_title("Safety Score (0-100)", color="#f8fafc", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, color="#cbd5e1", fontsize=8)
    ax2.tick_params(axis="y", colors="#94a3b8", labelsize=8)
    ax2.grid(axis="y", color="#334155", linestyle="--", alpha=0.5)
    ax2.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    fig.tight_layout()
    return fig
