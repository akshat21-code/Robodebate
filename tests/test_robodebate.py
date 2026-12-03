"""Automated test suite for RoboDebate core logic, planners, simulator, debate, and baseline."""

from __future__ import annotations

from robodebate.baseline import evaluate_against_baseline
from robodebate.debate import run_robodebate, transcript_to_markdown
from robodebate.llm_client import GeminiReasoner
from robodebate.models import MissionConstraint
from robodebate.planners import generate_agent_plans
from robodebate.scenarios import get_scenario, list_scenarios
from robodebate.simulator import verify_path


def test_all_scenarios_produce_valid_distinct_plans():
    for grid in list_scenarios():
        plans = generate_agent_plans(grid, include_balanced=True)
        assert len(plans) == 3
        for plan in plans:
            assert plan.metrics.valid, f"{plan.agent_name} invalid on {grid.name}: {plan.metrics.failure_reasons}"
            assert plan.metrics.reaches_goal
            assert plan.metrics.steps > 0
            assert plan.path[0] == grid.start
            assert plan.path[-1] == grid.goal


def test_simulator_detects_collision_and_discontinuity():
    grid = get_scenario("narrow_alley")
    # Force path through an obstacle wall at (1, 3)
    bad_path = [grid.start, (1, 1), (1, 2), (1, 3), grid.goal]
    metrics = verify_path(grid, bad_path)
    assert not metrics.valid
    assert metrics.collision_count >= 1
    assert metrics.discontinuity_count >= 1


def test_dynamic_judge_adapts_between_fragile_and_emergency():
    grid = get_scenario("narrow_alley")
    reasoner = GeminiReasoner(force_offline=True)

    fragile_transcript = run_robodebate(
        grid=grid,
        constraint=MissionConstraint.FRAGILE_CARGO,
        reasoner=reasoner,
    )
    assert fragile_transcript.verdict.winner_agent in {"Safety Agent", "Balanced Agent"}
    assert fragile_transcript.adaptive_triggered

    emergency_transcript = run_robodebate(
        grid=grid,
        constraint=MissionConstraint.EMERGENCY_SPEED,
        reasoner=reasoner,
    )
    assert emergency_transcript.verdict.winner_agent == "Efficiency Agent"
    assert len(emergency_transcript.messages) >= 6


def test_transcript_markdown_and_baseline_benchmark():
    comparisons = evaluate_against_baseline(reasoner=GeminiReasoner(force_offline=True))
    assert len(comparisons) == 5
    avg_delta = sum(c.score_delta for c in comparisons) / len(comparisons)
    assert avg_delta >= 0.0

    transcript = run_robodebate(
        grid=get_scenario("hazard_field"),
        constraint=MissionConstraint.BALANCED,
        reasoner=GeminiReasoner(force_offline=True),
    )
    md = transcript_to_markdown(transcript)
    assert "Dynamic Judge Verdict" in md
    assert "Verified Path Metrics" in md
