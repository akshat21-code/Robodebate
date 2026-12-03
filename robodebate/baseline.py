"""Single-Agent Baseline vs. RoboDebate Multi-Agent Performance Evaluation."""

from __future__ import annotations

from robodebate.debate import run_robodebate
from robodebate.llm_client import GeminiReasoner
from robodebate.models import GridMap, MissionConstraint, PathPlan, ScenarioComparison
from robodebate.planners import plan_efficiency_astar
from robodebate.scenarios import list_scenarios


def run_single_agent_baseline(grid: GridMap) -> PathPlan:
    """Single-agent baseline: generates one greedy shortest path with no adversarial critique.

    This mirrors how standard single-reasoning systems behave when they optimize the primary goal
    (reaching G quickly) without a Safety Agent or Judge challenging hidden risks.
    """
    baseline_plan = plan_efficiency_astar(grid)
    baseline_plan.agent_name = "Single-Agent Baseline"
    baseline_plan.role = "Single unverified reasoning pass (no debate)"
    return baseline_plan


def evaluate_against_baseline(
    scenarios: list[GridMap] | None = None,
    constraint_override: MissionConstraint | None = None,
    include_balanced_agent: bool = True,
    max_rebuttal_rounds: int = 2,
    reasoner: GeminiReasoner | None = None,
) -> list[ScenarioComparison]:
    """Benchmark RoboDebate against the Single-Agent Baseline across scenarios."""
    target_scenarios = scenarios if scenarios is not None else list_scenarios()
    results: list[ScenarioComparison] = []

    for grid in target_scenarios:
        constraint = constraint_override or grid.recommended_constraint
        baseline_plan = run_single_agent_baseline(grid)
        transcript = run_robodebate(
            grid=grid,
            constraint=constraint,
            include_balanced_agent=include_balanced_agent,
            max_rebuttal_rounds=max_rebuttal_rounds,
            reasoner=reasoner,
        )

        winner_plan = next(
            (p for p in transcript.plans if p.agent_name == transcript.verdict.winner_agent),
            transcript.plans[0],
        )

        bm = baseline_plan.metrics
        wm = winner_plan.metrics
        b_score = bm.composite_score(constraint)
        # Use Dynamic Judge's constraint-adjusted score for winner
        w_score = transcript.verdict.scores_by_agent.get(
            winner_plan.agent_name, wm.composite_score(constraint)
        )
        # Apply same Fragile Cargo gate to baseline for apples-to-apples evaluation
        if constraint == MissionConstraint.FRAGILE_CARGO and bm.hazard_hits > 0:
            b_score = round(max(0.0, b_score - 25.0), 2)

        results.append(
            ScenarioComparison(
                scenario_name=grid.name,
                scenario_title=grid.title,
                constraint=constraint.label,
                baseline_steps=bm.steps,
                baseline_safety_score=bm.safety_score,
                baseline_efficiency_score=bm.efficiency_score,
                baseline_mission_score=b_score,
                baseline_hazard_hits=bm.hazard_hits,
                baseline_near_obstacle_steps=bm.near_obstacle_steps,
                multidebate_winner=winner_plan.agent_name,
                multidebate_steps=wm.steps,
                multidebate_safety_score=wm.safety_score,
                multidebate_efficiency_score=wm.efficiency_score,
                multidebate_mission_score=w_score,
                multidebate_hazard_hits=wm.hazard_hits,
                multidebate_near_obstacle_steps=wm.near_obstacle_steps,
                score_delta=round(w_score - b_score, 2),
                safety_delta=round(wm.safety_score - bm.safety_score, 2),
                rounds_used=transcript.rounds_completed,
            )
        )

    return results
