"""Multi-agent structured debate, evidence-based rebuttals, and Dynamic Judge."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from robodebate.llm_client import GeminiReasoner
from robodebate.models import (
    DebateMessage,
    DebateTranscript,
    GridMap,
    JudgeVerdict,
    MissionConstraint,
    PathPlan,
)
from robodebate.planners import generate_agent_plans


def _metrics_brief(plan: PathPlan, constraint: MissionConstraint) -> dict[str, Any]:
    m = plan.metrics
    return {
        "agent_name": plan.agent_name,
        "algorithm": plan.algorithm,
        "valid": m.valid,
        "steps": m.steps,
        "euclidean_length": m.euclidean_length,
        "turn_count": m.turn_count,
        "min_clearance": m.min_clearance,
        "avg_clearance": m.avg_clearance,
        "near_obstacle_steps": m.near_obstacle_steps,
        "hazard_hits": m.hazard_hits,
        "rough_steps": m.rough_steps,
        "total_cost": m.total_cost,
        "compute_time_ms": m.compute_time_ms,
        "nodes_explored": m.nodes_explored,
        "efficiency_score": m.efficiency_score,
        "safety_score": m.safety_score,
        "smoothness_score": m.smoothness_score,
        "constraint_composite_score": m.composite_score(constraint),
    }


def _compute_disagreement_index(plans: list[PathPlan], constraint: MissionConstraint) -> float:
    """Measure how sharply competing plans diverge in safety vs efficiency trade-offs (0-1)."""
    if len(plans) < 2:
        return 0.0
    effs = [p.metrics.efficiency_score for p in plans]
    safs = [p.metrics.safety_score for p in plans]
    hazards = [p.metrics.hazard_hits for p in plans]
    scores = [p.metrics.composite_score(constraint) for p in plans]

    eff_spread = (max(effs) - min(effs)) / 100.0
    saf_spread = (max(safs) - min(safs)) / 100.0
    score_closeness = 1.0 - min(1.0, (max(scores) - sorted(scores)[-2]) / 25.0)
    hazard_conflict = 0.25 if max(hazards) > 0 and min(hazards) == 0 else 0.0

    raw = 0.35 * eff_spread + 0.35 * saf_spread + 0.20 * score_closeness + hazard_conflict
    return round(max(0.0, min(1.0, raw)), 3)


def _offline_proposal(plan: PathPlan, constraint: MissionConstraint) -> DebateMessage:
    m = plan.metrics
    if "Efficiency" in plan.agent_name:
        claim = (
            f"I propose a {m.steps}-step route using {plan.algorithm}, achieving an efficiency score of "
            f"{m.efficiency_score}/100 with total cost {m.total_cost} in {m.compute_time_ms} ms."
        )
        weakness = (
            f"Accepts tighter margins (min clearance {m.min_clearance}, {m.near_obstacle_steps} near-obstacle steps"
            + (f", {m.hazard_hits} hazard hits" if m.hazard_hits > 0 else "")
            + ") to minimize travel distance."
        )
    elif "Safety" in plan.agent_name:
        claim = (
            f"I propose a collision-resilient {m.steps}-step route via {plan.algorithm} with "
            f"{m.safety_score}/100 safety score, {m.hazard_hits} hazard hits, and {m.avg_clearance} avg clearance."
        )
        weakness = f"Requires {m.steps} steps (efficiency {m.efficiency_score}/100), trading speed for safety margin."
    else:
        claim = (
            f"I propose a middle-ground {m.steps}-step route via {plan.algorithm} balancing "
            f"{m.turn_count} turns (smoothness {m.smoothness_score}/100) and {m.safety_score}/100 safety."
        )
        weakness = (
            f"Explored {m.nodes_explored} nodes (Dijkstra) and takes {m.steps} steps under {constraint.label}."
        )

    evidence = [
        f"steps={m.steps}",
        f"efficiency_score={m.efficiency_score}",
        f"safety_score={m.safety_score}",
        f"hazard_hits={m.hazard_hits}",
        f"min_clearance={m.min_clearance}",
        f"turn_count={m.turn_count}",
    ]
    return DebateMessage(
        round_number=0,
        phase="proposal",
        agent_name=plan.agent_name,
        role=plan.role,
        target_agent=None,
        claim=claim,
        evidence_cited=evidence,
        weakness_identified=weakness,
        requests_extra_round=False,
        confidence=0.85,
        source="offline_reasoner",
    )


def _offline_rebuttal(
    round_num: int,
    phase: str,
    speaker: PathPlan,
    opponent: PathPlan,
    constraint: MissionConstraint,
    disagreement_index: float,
) -> DebateMessage:
    sm = speaker.metrics
    om = opponent.metrics
    step_diff = abs(sm.steps - om.steps)
    safety_diff = round(abs(sm.safety_score - om.safety_score), 2)

    if "Efficiency" in speaker.agent_name:
        claim = (
            f"Compared to {opponent.agent_name}'s {om.steps}-step path, my route saves "
            f"{max(0, om.steps - sm.steps)} steps and explores only {sm.nodes_explored} nodes "
            f"({sm.compute_time_ms} ms vs {om.compute_time_ms} ms)."
        )
        weakness = (
            f"{opponent.agent_name} incurs {om.steps} steps (efficiency {om.efficiency_score}/100) "
            f"and {om.turn_count} turns, hurting time-critical throughput under {constraint.label}."
        )
        request_more = (
            round_num == 1
            and constraint == MissionConstraint.EMERGENCY_SPEED
            and sm.composite_score(constraint) <= om.composite_score(constraint) + 5
        )
    elif "Safety" in speaker.agent_name:
        risk_parts = []
        if om.hazard_hits > sm.hazard_hits:
            risk_parts.append(f"{om.hazard_hits} hazard zone intersections (vs my {sm.hazard_hits})")
        if om.near_obstacle_steps > sm.near_obstacle_steps:
            risk_parts.append(
                f"{om.near_obstacle_steps} near-obstacle steps (vs my {sm.near_obstacle_steps})"
            )
        if om.avg_clearance < sm.avg_clearance:
            risk_parts.append(f"lower avg clearance ({om.avg_clearance} vs {sm.avg_clearance})")
        risk_text = ", ".join(risk_parts) if risk_parts else f"a {safety_diff}-point lower safety margin"

        claim = (
            f"Simulator verification exposes critical risk in {opponent.agent_name}'s plan: {risk_text}. "
            f"My {step_diff}-step margin prevents collisions and keeps safety at {sm.safety_score}/100."
        )
        weakness = f"{opponent.agent_name} exposes the robot to {om.hazard_hits} hazards and {om.near_obstacle_steps} tight-wall steps."
        request_more = (
            round_num == 1
            and (om.hazard_hits > 0 or disagreement_index >= 0.45)
        )
    else:
        claim = (
            f"Both extremes leave value on the table: {opponent.agent_name} reaches {om.safety_score}/100 safety "
            f"and {om.efficiency_score}/100 efficiency, whereas my Dijkstra route achieves {sm.turn_count} turns "
            f"and composite score {sm.composite_score(constraint)}/100."
        )
        weakness = f"{opponent.agent_name} over-optimizes one axis (total cost {om.total_cost} vs my {sm.total_cost})."
        request_more = round_num == 1 and disagreement_index >= 0.55

    evidence = [
        f"speaker_steps={sm.steps} vs target_steps={om.steps}",
        f"speaker_safety={sm.safety_score} vs target_safety={om.safety_score}",
        f"speaker_hazards={sm.hazard_hits} vs target_hazards={om.hazard_hits}",
        f"speaker_near_wall={sm.near_obstacle_steps} vs target_near_wall={om.near_obstacle_steps}",
        f"speaker_avg_clearance={sm.avg_clearance} vs target_avg_clearance={om.avg_clearance}",
    ]
    return DebateMessage(
        round_number=round_num,
        phase=phase,
        agent_name=speaker.agent_name,
        role=speaker.role,
        target_agent=opponent.agent_name,
        claim=claim,
        evidence_cited=evidence,
        weakness_identified=weakness,
        requests_extra_round=request_more,
        confidence=0.88,
        source="offline_reasoner",
    )


def _generate_proposal(
    reasoner: GeminiReasoner,
    grid: GridMap,
    plan: PathPlan,
    constraint: MissionConstraint,
) -> DebateMessage:
    if not reasoner.is_live_gemini:
        return _offline_proposal(plan, constraint)

    system_prompt = (
        "You are an autonomous robotics navigation agent participating in RoboDebate. "
        "Cite ONLY the exact simulator numbers provided. Respond strictly in JSON with keys: "
        "claim (string, 2-3 concise sentences), evidence_cited (list of strings with metric=value), "
        "weakness_identified (string acknowledging one trade-off of your own path), confidence (float 0-1)."
    )
    user_prompt = (
        f"Scenario: {grid.title} - {grid.description}\n"
        f"Mission Constraint: {constraint.label} (weights={constraint.weights})\n"
        f"Your Role: {plan.agent_name} ({plan.role})\n"
        f"Verified Simulation Metrics:\n{json.dumps(_metrics_brief(plan, constraint), indent=2)}"
    )
    parsed, source = reasoner.generate_json(system_prompt, user_prompt)
    if parsed is None:
        return _offline_proposal(plan, constraint)

    return DebateMessage(
        round_number=0,
        phase="proposal",
        agent_name=plan.agent_name,
        role=plan.role,
        target_agent=None,
        claim=str(parsed.get("claim", "")) or _offline_proposal(plan, constraint).claim,
        evidence_cited=[str(x) for x in parsed.get("evidence_cited", [])][:6]
        or _offline_proposal(plan, constraint).evidence_cited,
        weakness_identified=str(parsed.get("weakness_identified", ""))
        or _offline_proposal(plan, constraint).weakness_identified,
        requests_extra_round=False,
        confidence=float(parsed.get("confidence", 0.85)),
        source=source,
    )


def _generate_rebuttal(
    reasoner: GeminiReasoner,
    round_num: int,
    phase: str,
    grid: GridMap,
    speaker: PathPlan,
    opponent: PathPlan,
    constraint: MissionConstraint,
    prior_messages: list[DebateMessage],
    disagreement_index: float,
) -> DebateMessage:
    if not reasoner.is_live_gemini:
        return _offline_rebuttal(round_num, phase, speaker, opponent, constraint, disagreement_index)

    recent_context = [
        {"round": m.round_number, "agent": m.agent_name, "claim": m.claim, "weakness": m.weakness_identified}
        for m in prior_messages[-4:]
    ]
    system_prompt = (
        "You are a robotics navigation agent in RoboDebate performing an EVIDENCE-BASED REBUTTAL. "
        "Challenge the target agent using exact simulator metrics (steps, hazard_hits, min_clearance, "
        "near_obstacle_steps, turn_count, efficiency_score, safety_score). Never invent numbers. "
        "Respond strictly in JSON with keys: claim (string, 2-3 sentences), "
        "evidence_cited (list of strings), weakness_identified (string naming target's flaw), "
        "requests_extra_round (bool, true if major disagreement remains unresolved), confidence (float 0-1)."
    )
    user_prompt = (
        f"Round {round_num} ({phase}) | Scenario: {grid.title}\n"
        f"Mission Constraint: {constraint.label} (weights={constraint.weights})\n"
        f"Speaker Metrics:\n{json.dumps(_metrics_brief(speaker, constraint), indent=2)}\n"
        f"Target Metrics ({opponent.agent_name}):\n{json.dumps(_metrics_brief(opponent, constraint), indent=2)}\n"
        f"Recent Debate Context:\n{json.dumps(recent_context, indent=2)}"
    )
    parsed, source = reasoner.generate_json(system_prompt, user_prompt)
    if parsed is None:
        return _offline_rebuttal(round_num, phase, speaker, opponent, constraint, disagreement_index)

    return DebateMessage(
        round_number=round_num,
        phase=phase,
        agent_name=speaker.agent_name,
        role=speaker.role,
        target_agent=opponent.agent_name,
        claim=str(parsed.get("claim", ""))
        or _offline_rebuttal(round_num, phase, speaker, opponent, constraint, disagreement_index).claim,
        evidence_cited=[str(x) for x in parsed.get("evidence_cited", [])][:6]
        or _offline_rebuttal(round_num, phase, speaker, opponent, constraint, disagreement_index).evidence_cited,
        weakness_identified=str(parsed.get("weakness_identified", ""))
        or _offline_rebuttal(round_num, phase, speaker, opponent, constraint, disagreement_index).weakness_identified,
        requests_extra_round=bool(parsed.get("requests_extra_round", False)),
        confidence=float(parsed.get("confidence", 0.85)),
        source=source,
    )


def _run_dynamic_judge(
    reasoner: GeminiReasoner,
    grid: GridMap,
    plans: list[PathPlan],
    messages: list[DebateMessage],
    constraint: MissionConstraint,
) -> JudgeVerdict:
    """Evaluate verified simulator metrics and debate arguments under active mission weights."""
    valid_plans = [p for p in plans if p.metrics.valid and p.metrics.reaches_goal]
    candidate_pool = valid_plans if valid_plans else plans

    # Deterministic verified composite scores per agent
    scores = {p.agent_name: p.metrics.composite_score(constraint) for p in plans}

    # Dynamic Judge risk gate: under Fragile Cargo, heavily penalize any hazard intersection
    adjusted_scores = dict(scores)
    if constraint == MissionConstraint.FRAGILE_CARGO:
        for p in plans:
            if p.metrics.hazard_hits > 0:
                adjusted_scores[p.agent_name] = round(max(0.0, adjusted_scores[p.agent_name] - 25.0), 2)

    best_plan = max(
        candidate_pool,
        key=lambda p: (adjusted_scores[p.agent_name], p.metrics.safety_score, -p.metrics.steps),
    )

    flaws_caught: list[str] = []
    for p in plans:
        if p.metrics.hazard_hits > 0:
            flaws_caught.append(
                f"{p.agent_name} enters {p.metrics.hazard_hits} hazard zone(s), flagged in safety rebuttals."
            )
        if p.metrics.near_obstacle_steps >= 4:
            flaws_caught.append(
                f"{p.agent_name} hugs obstacles closely for {p.metrics.near_obstacle_steps} steps "
                f"(min clearance {p.metrics.min_clearance})."
            )
        if not p.metrics.valid:
            flaws_caught.append(f"{p.agent_name} failed simulation validation: {'; '.join(p.metrics.failure_reasons)}")
    if not flaws_caught:
        flaws_caught.append("All candidate plans cleared hard constraints; debate resolved speed vs. clearance trade-offs.")

    w = constraint.weights
    default_reasoning = (
        f"Under '{constraint.label}' (weights: efficiency={w['efficiency']:.0%}, safety={w['safety']:.0%}, "
        f"smoothness={w['smoothness']:.0%}), {best_plan.agent_name} ({best_plan.algorithm}) achieved the highest "
        f"verified mission score ({adjusted_scores[best_plan.agent_name]}/100) with {best_plan.metrics.steps} steps, "
        f"{best_plan.metrics.hazard_hits} hazard hits, and {best_plan.metrics.safety_score}/100 safety."
    )
    default_tradeoff = (
        f"Selected {best_plan.agent_name} over alternatives after weighing {best_plan.metrics.steps}-step travel "
        f"against {best_plan.metrics.avg_clearance} average obstacle clearance."
    )

    if not reasoner.is_live_gemini:
        return JudgeVerdict(
            winner_agent=best_plan.agent_name,
            winning_algorithm=best_plan.algorithm,
            constraint_used=constraint.label,
            scores_by_agent=adjusted_scores,
            reasoning=default_reasoning,
            tradeoff_summary=default_tradeoff,
            flaws_caught_in_debate=flaws_caught,
            confidence=0.92,
            source="offline_reasoner",
        )

    system_prompt = (
        "You are the Dynamic Judge Agent in RoboDebate. Select the winning navigation plan strictly grounded in "
        "the verified simulation scores and active mission constraint weights. Respond in JSON with keys: "
        "winner_agent (must match one of the candidate agent names), reasoning (3 sentences), "
        "tradeoff_summary (1-2 sentences), flaws_caught_in_debate (list of strings), confidence (float 0-1)."
    )
    user_prompt = (
        f"Scenario: {grid.title}\n"
        f"Active Mission Constraint: {constraint.label} (weights={w})\n"
        f"Verified Scores (constraint-adjusted): {json.dumps(adjusted_scores)}\n"
        f"Candidate Metrics:\n{json.dumps([_metrics_brief(p, constraint) for p in plans], indent=2)}\n"
        f"Debate Summary:\n{json.dumps([{'round': m.round_number, 'agent': m.agent_name, 'claim': m.claim} for m in messages], indent=2)}"
    )
    parsed, source = reasoner.generate_json(system_prompt, user_prompt)
    if parsed is None:
        return JudgeVerdict(
            winner_agent=best_plan.agent_name,
            winning_algorithm=best_plan.algorithm,
            constraint_used=constraint.label,
            scores_by_agent=adjusted_scores,
            reasoning=default_reasoning,
            tradeoff_summary=default_tradeoff,
            flaws_caught_in_debate=flaws_caught,
            confidence=0.92,
            source="offline_reasoner",
        )

    proposed_winner = str(parsed.get("winner_agent", "")).strip()
    valid_names = {p.agent_name: p for p in candidate_pool}
    # Guard against LLM hallucinating a disqualified or nonexistent winner
    chosen_plan = valid_names.get(proposed_winner, best_plan)
    if adjusted_scores[chosen_plan.agent_name] + 10.0 < adjusted_scores[best_plan.agent_name]:
        chosen_plan = best_plan

    return JudgeVerdict(
        winner_agent=chosen_plan.agent_name,
        winning_algorithm=chosen_plan.algorithm,
        constraint_used=constraint.label,
        scores_by_agent=adjusted_scores,
        reasoning=str(parsed.get("reasoning", "")) or default_reasoning,
        tradeoff_summary=str(parsed.get("tradeoff_summary", "")) or default_tradeoff,
        flaws_caught_in_debate=[str(x) for x in parsed.get("flaws_caught_in_debate", [])] or flaws_caught,
        confidence=float(parsed.get("confidence", 0.9)),
        source=source,
    )


def run_robodebate(
    grid: GridMap,
    constraint: MissionConstraint = MissionConstraint.BALANCED,
    include_balanced_agent: bool = True,
    max_rebuttal_rounds: int = 2,
    reasoner: GeminiReasoner | None = None,
    save_log_dir: Path | None = None,
) -> DebateTranscript:
    """Execute the full RoboDebate workflow on a grid scenario."""
    if reasoner is None:
        reasoner = GeminiReasoner(force_offline=True)

    # 1. Independent Solution Generation + Algorithmic Verification
    plans = generate_agent_plans(grid, include_balanced=include_balanced_agent)
    disagreement_index = _compute_disagreement_index(plans, constraint)

    messages: list[DebateMessage] = []

    # 2. Opening Proposals
    for plan in plans:
        messages.append(_generate_proposal(reasoner, grid, plan, constraint))

    # 3. Structured Debate + Adaptive Rebuttal Rounds
    rounds_completed = 0
    adaptive_triggered = False
    max_rounds = max(1, max_rebuttal_rounds)

    for round_num in range(1, max_rounds + 1):
        phase = "rebuttal" if round_num == 1 else "adaptive_rebuttal"
        if round_num > 1:
            adaptive_triggered = True

        round_msgs: list[DebateMessage] = []
        for idx, speaker in enumerate(plans):
            # Each agent challenges its primary rival (Efficiency <-> Safety, Balanced -> highest scoring rival)
            if "Efficiency" in speaker.agent_name:
                target = next((p for p in plans if "Safety" in p.agent_name), plans[(idx + 1) % len(plans)])
            elif "Safety" in speaker.agent_name:
                target = next((p for p in plans if "Efficiency" in p.agent_name), plans[(idx + 1) % len(plans)])
            else:
                rivals = [p for p in plans if p.agent_name != speaker.agent_name]
                target = max(rivals, key=lambda p: p.metrics.composite_score(constraint))

            msg = _generate_rebuttal(
                reasoner=reasoner,
                round_num=round_num,
                phase=phase,
                grid=grid,
                speaker=speaker,
                opponent=target,
                constraint=constraint,
                prior_messages=messages + round_msgs,
                disagreement_index=disagreement_index,
            )
            round_msgs.append(msg)

        messages.extend(round_msgs)
        rounds_completed = round_num

        # Adaptive Debate stop check: only continue past Round 1 if an agent asks or disagreement is high
        any_requested = any(m.requests_extra_round for m in round_msgs)
        if round_num >= max_rounds or (not any_requested and disagreement_index < 0.40):
            break

    # 4. Dynamic Judge Agent Verdict
    verdict = _run_dynamic_judge(reasoner, grid, plans, messages, constraint)

    transcript = DebateTranscript(
        session_id=uuid.uuid4().hex[:10],
        timestamp=datetime.now(timezone.utc).isoformat(),
        scenario_name=grid.name,
        scenario_title=grid.title,
        constraint=constraint.value,
        rounds_completed=rounds_completed,
        adaptive_triggered=adaptive_triggered,
        disagreement_index=disagreement_index,
        plans=plans,
        messages=messages,
        verdict=verdict,
    )

    if save_log_dir is not None:
        save_log_dir.mkdir(parents=True, exist_ok=True)
        out_path = save_log_dir / f"debate_{grid.name}_{transcript.session_id}.json"
        out_path.write_text(json.dumps(transcript.to_dict(), indent=2), encoding="utf-8")

    return transcript


def transcript_to_markdown(transcript: DebateTranscript) -> str:
    """Format a complete DebateTranscript into clean Markdown for reports and exports."""
    lines = [
        f"# RoboDebate Session Report (`{transcript.session_id}`)",
        f"- **Scenario:** {transcript.scenario_title} (`{transcript.scenario_name}`)",
        f"- **Mission Constraint:** `{transcript.constraint}`",
        f"- **Rounds Completed:** {transcript.rounds_completed} (Adaptive Debate Triggered: {transcript.adaptive_triggered})",
        f"- **Disagreement Index:** {transcript.disagreement_index}",
        "",
        "## 1. Verified Path Metrics",
        "| Agent | Algorithm | Steps | Hazards | Near-Obstacle Steps | Min/Avg Clearance | Efficiency | Safety | Smoothness |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: |",
    ]
    for p in transcript.plans:
        m = p.metrics
        lines.append(
            f"| {p.agent_name} | {p.algorithm} | {m.steps} | {m.hazard_hits} | "
            f"{m.near_obstacle_steps} | {m.min_clearance} / {m.avg_clearance} | "
            f"{m.efficiency_score} | {m.safety_score} | {m.smoothness_score} |"
        )

    lines.extend(["", "## 2. Structured Debate History"])
    for msg in transcript.messages:
        target_str = f" -> *{msg.target_agent}*" if msg.target_agent else ""
        lines.append(
            f"### Round {msg.round_number} ({msg.phase.replace('_', ' ').title()}) — {msg.agent_name}{target_str} [`{msg.source}`]"
        )
        lines.append(f"- **Claim:** {msg.claim}")
        lines.append(f"- **Evidence Cited:** {', '.join(msg.evidence_cited)}")
        lines.append(f"- **Weakness Identified:** {msg.weakness_identified}")
        if msg.requests_extra_round:
            lines.append("- **Adaptive Flag:** Requested additional rebuttal round.")
        lines.append("")

    v = transcript.verdict
    lines.extend(
        [
            "## 3. Dynamic Judge Verdict",
            f"- **Winner:** **{v.winner_agent}** ({v.winning_algorithm})",
            f"- **Constraint Applied:** {v.constraint_used}",
            f"- **Scores:** {v.scores_by_agent}",
            f"- **Reasoning:** {v.reasoning}",
            f"- **Trade-off Summary:** {v.tradeoff_summary}",
            "- **Flaws Caught in Debate:**",
        ]
    )
    for flaw in v.flaws_caught_in_debate:
        lines.append(f"  - {flaw}")

    return "\n".join(lines)
