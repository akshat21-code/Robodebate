"""Command-line runner for RoboDebate & Single-Agent Baseline Benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

from robodebate.baseline import evaluate_against_baseline
from robodebate.debate import run_robodebate, transcript_to_markdown
from robodebate.llm_client import GeminiReasoner
from robodebate.models import MissionConstraint
from robodebate.scenarios import get_scenario


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RoboDebate from the terminal.")
    parser.add_argument("--scenario", default="narrow_alley", help="Scenario key (e.g., narrow_alley, hazard_field)")
    parser.add_argument(
        "--constraint",
        default="fragile_cargo",
        choices=[c.value for c in MissionConstraint],
        help="Dynamic Judge constraint",
    )
    parser.add_argument("--offline", action="store_true", help="Force offline simulator-backed reasoning")
    parser.add_argument("--benchmark", action="store_true", help="Run full 5-scenario baseline comparison")
    args = parser.parse_args()

    reasoner = GeminiReasoner(force_offline=args.offline)
    print(f"Reasoner mode: {'Live Gemini (' + reasoner.model_name + ')' if reasoner.is_live_gemini else 'Offline Evidence-Based Reasoner'}")

    if args.benchmark:
        results = evaluate_against_baseline(reasoner=reasoner)
        print("\n=== Single-Agent Baseline vs. RoboDebate Benchmark ===")
        for r in results:
            print(
                f"- {r.scenario_title} [{r.constraint}]: "
                f"Baseline={r.baseline_mission_score} (hazards={r.baseline_hazard_hits}, safety={r.baseline_safety_score}) | "
                f"RoboDebate={r.multidebate_mission_score} [{r.multidebate_winner}] "
                f"(hazards={r.multidebate_hazard_hits}, safety={r.multidebate_safety_score}) | "
                f"Score Δ={r.score_delta:+.2f}"
            )
        return

    grid = get_scenario(args.scenario)
    constraint = MissionConstraint(args.constraint)
    transcript = run_robodebate(
        grid=grid,
        constraint=constraint,
        reasoner=reasoner,
        save_log_dir=Path("logs"),
    )
    print("\n" + transcript_to_markdown(transcript))


if __name__ == "__main__":
    main()
