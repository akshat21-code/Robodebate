"""Interactive Streamlit Dashboard for RoboDebate."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from robodebate.baseline import evaluate_against_baseline
from robodebate.debate import run_robodebate, transcript_to_markdown
from robodebate.llm_client import GeminiReasoner
from robodebate.models import MissionConstraint
from robodebate.scenarios import list_scenarios, parse_ascii_grid
from robodebate.viz import render_benchmark_figure, render_grid_figure

load_dotenv()

st.set_page_config(
    page_title="RoboDebate — Multi-Agent Navigation Arena",
    page_icon="🤖",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120; color: #e2e8f0; }
    .metric-card {
        background: #1e293b; border: 1px solid #334155; border-radius: 10px;
        padding: 14px; margin-bottom: 10px;
    }
    .verdict-box {
        background: linear-gradient(135deg, #064e3b 0%, #0f172a 100%);
        border: 1px solid #10b981; border-radius: 12px; padding: 18px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🤖 RoboDebate: The Arena Where AI Agents Challenge Each Other")
st.caption(
    "Multi-Agent Path Planning • Python Algorithmic Verification • Evidence-Based Rebuttals • Dynamic Judge"
)

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Arena Configuration")
    default_key = os.getenv("GEMINI_API_KEY", "")
    if default_key == "your_gemini_api_key_here":
        default_key = ""

    api_key = st.text_input(
        "Google Gemini API Key",
        value=default_key,
        type="password",
        help="Get a free key from Google AI Studio (aistudio.google.com). Leave blank to run in Offline Simulator-Backed Mode.",
    )
    model_name = st.selectbox(
        "Gemini Model",
        ["gemini-3.8-flash", "gemini-3.8-pro", "gemini-2.5-flash"],
        index=0,
    )
    force_offline = st.toggle(
        "Offline Demo Mode (No API calls)",
        value=(not bool(api_key.strip())),
        help="Uses deterministic evidence-based reasoning from real simulator metrics—great for instant testing or no-WiFi demos.",
    )

    st.divider()
    scenarios = list_scenarios()
    scenario_map = {s.title: s for s in scenarios}
    selected_title = st.selectbox("Navigation Scenario", list(scenario_map.keys()))
    selected_grid = scenario_map[selected_title]

    constraint_options = {c.label: c for c in MissionConstraint}
    default_constraint_label = selected_grid.recommended_constraint.label
    selected_constraint_label = st.selectbox(
        "Dynamic Judge Constraint",
        list(constraint_options.keys()),
        index=list(constraint_options.keys()).index(default_constraint_label),
    )
    selected_constraint = constraint_options[selected_constraint_label]

    include_balanced = st.checkbox("Include 3rd Agent (Balanced Dijkstra)", value=True)
    max_rounds = st.slider("Max Rebuttal Rounds (Adaptive Debate)", min_value=1, max_value=3, value=2)

    st.info(
        f"**Active Judge Weights**\n\n"
        f"- Efficiency: {selected_constraint.weights['efficiency']:.0%}\n"
        f"- Safety: {selected_constraint.weights['safety']:.0%}\n"
        f"- Smoothness: {selected_constraint.weights['smoothness']:.0%}"
    )


def _get_reasoner() -> GeminiReasoner:
    return GeminiReasoner(
        api_key=api_key,
        model_name=model_name,
        force_offline=force_offline,
    )


tab_arena, tab_benchmark, tab_custom = st.tabs(
    ["⚔️ Live Debate Arena", "📊 Baseline vs. RoboDebate", "🛠️ Custom Map & Architecture"]
)

# --- TAB 1: LIVE DEBATE ARENA ---
with tab_arena:
    st.markdown(f"**Scenario:** {selected_grid.description}")

    run_btn = st.button("🚀 Launch RoboDebate", type="primary", use_container_width=True)
    if run_btn or "last_transcript" not in st.session_state:
        with st.spinner("Running path-planning algorithms, Python simulator verification, and multi-agent debate..."):
            reasoner = _get_reasoner()
            logs_dir = Path("logs")
            transcript = run_robodebate(
                grid=selected_grid,
                constraint=selected_constraint,
                include_balanced_agent=include_balanced,
                max_rebuttal_rounds=max_rounds,
                reasoner=reasoner,
                save_log_dir=logs_dir,
            )
            st.session_state["last_transcript"] = transcript
            st.session_state["last_grid"] = selected_grid
            st.session_state["last_llm_error"] = reasoner.last_error

    transcript = st.session_state["last_transcript"]
    active_grid = st.session_state["last_grid"]
    if st.session_state.get("last_llm_error"):
        st.warning(f"Fallback triggered: {st.session_state['last_llm_error']}")

    # Top KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Winning Agent", transcript.verdict.winner_agent)
    c2.metric("Debate Rounds", f"{transcript.rounds_completed} (+proposal)")
    c3.metric("Adaptive Debate", "Triggered" if transcript.adaptive_triggered else "Resolved Early")
    c4.metric("Disagreement Index", f"{transcript.disagreement_index:.2f}")

    col_map, col_verdict = st.columns([1.35, 1.0])
    with col_map:
        fig = render_grid_figure(active_grid, transcript.plans, winner_agent=transcript.verdict.winner_agent)
        st.pyplot(fig, use_container_width=True)

    with col_verdict:
        v = transcript.verdict
        st.markdown(
            f"""
            <div class="verdict-box">
                <h3 style="margin-top:0;">⚖️ Dynamic Judge Verdict</h3>
                <p><strong>Winner:</strong> {v.winner_agent} (<code>{v.winning_algorithm}</code>)</p>
                <p><strong>Constraint:</strong> {v.constraint_used}</p>
                <p><strong>Reasoning:</strong> {v.reasoning}</p>
                <p><strong>Trade-off Summary:</strong> {v.tradeoff_summary}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("#### 🔍 Flaws Caught During Debate")
        for flaw in v.flaws_caught_in_debate:
            st.markdown(f"- {flaw}")

        st.markdown("#### 🏆 Constraint-Adjusted Judge Scores")
        score_df = pd.DataFrame(
            [{"Agent": k, "Judge Score": val} for k, val in v.scores_by_agent.items()]
        ).sort_values("Judge Score", ascending=False)
        st.dataframe(score_df, hide_index=True, use_container_width=True)

    st.subheader("📐 Python Simulator Verification Metrics")
    metrics_rows = []
    for p in transcript.plans:
        m = p.metrics
        metrics_rows.append(
            {
                "Agent": p.agent_name,
                "Algorithm": p.algorithm,
                "Valid": "✅" if m.valid else "❌",
                "Steps": m.steps,
                "Turns": m.turn_count,
                "Hazards Hit": m.hazard_hits,
                "Near-Wall Steps": m.near_obstacle_steps,
                "Min / Avg Clearance": f"{m.min_clearance} / {m.avg_clearance}",
                "Compute (ms)": m.compute_time_ms,
                "Nodes Explored": m.nodes_explored,
                "Efficiency": m.efficiency_score,
                "Safety": m.safety_score,
                "Smoothness": m.smoothness_score,
            }
        )
    st.dataframe(pd.DataFrame(metrics_rows), hide_index=True, use_container_width=True)

    st.subheader("💬 Full Debate Transcript (Decision Transparency)")
    for msg in transcript.messages:
        phase_badge = {
            "proposal": "🟢 Opening Proposal",
            "rebuttal": "🟠 Round 1 Rebuttal",
            "adaptive_rebuttal": "🔴 Adaptive Rebuttal",
        }.get(msg.phase, msg.phase)
        target_part = f" → **{msg.target_agent}**" if msg.target_agent else ""
        with st.expander(
            f"{phase_badge} (Round {msg.round_number}) | {msg.agent_name}{target_part} [{msg.source}]",
            expanded=(msg.round_number <= 1),
        ):
            st.markdown(f"**Claim:** {msg.claim}")
            st.markdown(f"**Weakness Identified:** {msg.weakness_identified}")
            st.markdown("**Verified Evidence Cited:** " + " · ".join(f"`{e}`" for e in msg.evidence_cited))
            if msg.requests_extra_round:
                st.caption("⚡ Agent flagged unresolved disagreement and requested an extra adaptive round.")

    dl1, dl2 = st.columns(2)
    dl1.download_button(
        "⬇️ Download Full JSON Transcript",
        data=json.dumps(transcript.to_dict(), indent=2),
        file_name=f"robodebate_{transcript.scenario_name}_{transcript.session_id}.json",
        mime="application/json",
        use_container_width=True,
    )
    dl2.download_button(
        "⬇️ Download Markdown Report",
        data=transcript_to_markdown(transcript),
        file_name=f"robodebate_{transcript.scenario_name}_{transcript.session_id}.md",
        mime="text/markdown",
        use_container_width=True,
    )

# --- TAB 2: BASELINE VS ROBODEBATE ---
with tab_benchmark:
    st.markdown(
        "Evaluate whether **RoboDebate (Multi-Agent + Verification + Dynamic Judge)** beats a "
        "**Single-Agent Baseline** across all 5 scenarios."
    )
    use_recommended = st.checkbox("Use each scenario's recommended mission constraint", value=True)
    run_bench = st.button("📈 Run Multi-Scenario Benchmark", type="primary")

    if run_bench or "benchmark_results" not in st.session_state:
        with st.spinner("Benchmarking all 5 scenarios against single-agent baseline..."):
            # Benchmark runs fast & deterministically using simulator-grounded evaluation
            bench_reasoner = GeminiReasoner(force_offline=True)
            comparisons = evaluate_against_baseline(
                constraint_override=None if use_recommended else selected_constraint,
                include_balanced_agent=include_balanced,
                max_rebuttal_rounds=max_rounds,
                reasoner=bench_reasoner,
            )
            st.session_state["benchmark_results"] = comparisons

    comparisons = st.session_state["benchmark_results"]
    avg_score_gain = sum(c.score_delta for c in comparisons) / len(comparisons)
    avg_safety_gain = sum(c.safety_delta for c in comparisons) / len(comparisons)
    total_b_hazards = sum(c.baseline_hazard_hits for c in comparisons)
    total_m_hazards = sum(c.multidebate_hazard_hits for c in comparisons)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Avg Mission Score Gain", f"{avg_score_gain:+.2f} pts")
    k2.metric("Avg Safety Score Gain", f"{avg_safety_gain:+.2f} pts")
    k3.metric("Baseline Hazard Hits", f"{total_b_hazards}")
    k4.metric("RoboDebate Hazard Hits", f"{total_m_hazards}", delta=f"{total_m_hazards - total_b_hazards}")

    st.pyplot(render_benchmark_figure(comparisons), use_container_width=True)

    bench_df = pd.DataFrame(
        [
            {
                "Scenario": c.scenario_title,
                "Constraint": c.constraint,
                "Baseline Steps": c.baseline_steps,
                "Baseline Safety": c.baseline_safety_score,
                "Baseline Score": c.baseline_mission_score,
                "RoboDebate Winner": c.multidebate_winner,
                "RoboDebate Steps": c.multidebate_steps,
                "RoboDebate Safety": c.multidebate_safety_score,
                "RoboDebate Score": c.multidebate_mission_score,
                "Score Δ": c.score_delta,
                "Safety Δ": c.safety_delta,
            }
            for c in comparisons
        ]
    )
    st.dataframe(bench_df, hide_index=True, use_container_width=True)

# --- TAB 3: CUSTOM MAP & ARCHITECTURE ---
with tab_custom:
    st.subheader("🧪 Test Your Own Custom ASCII Grid Map")
    st.markdown(
        "Legend: `S` = Start, `G` = Goal, `#` = Wall/Obstacle, `~` = Hazard, `^` = Rough Terrain, `.` = Free Space"
    )
    default_ascii = "\n".join(
        [
            "............",
            "..S..~...#..",
            "....###..#..",
            "....#~#.....",
            "....###..~..",
            ".........G..",
            "............",
        ]
    )
    custom_text = st.text_area("Edit Map Layout", value=default_ascii, height=190)
    if st.button("Run Debate on Custom Map"):
        try:
            rows = [line.strip() for line in custom_text.strip().splitlines() if line.strip()]
            custom_grid = parse_ascii_grid(
                name="custom_map",
                title="Custom Arena Map",
                description="User-designed test grid for RoboDebate evaluation.",
                ascii_rows=rows,
                recommended_constraint=selected_constraint,
            )
            custom_transcript = run_robodebate(
                grid=custom_grid,
                constraint=selected_constraint,
                include_balanced_agent=include_balanced,
                max_rebuttal_rounds=max_rounds,
                reasoner=_get_reasoner(),
            )
            st.success(f"Winner: **{custom_transcript.verdict.winner_agent}** — {custom_transcript.verdict.reasoning}")
            st.pyplot(
                render_grid_figure(
                    custom_grid,
                    custom_transcript.plans,
                    winner_agent=custom_transcript.verdict.winner_agent,
                ),
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Invalid map layout: {exc}")

    st.divider()
    st.subheader("🏗️ How RoboDebate Meets Every Competition Requirement")
    st.markdown(
        """
        - **Multi-Agent Architecture:** Efficiency Agent (`A*`), Safety Agent (`Clearance-Weighted A*`), and Balanced Agent (`Dijkstra`).
        - **Independent Solution Generation:** Every agent computes a real algorithmic path with timing and explored-node counts.
        - **Algorithmic Verification:** Python simulator validates collisions, discontinuities, obstacle clearance, hazard intersections, and turns.
        - **Structured & Adaptive Debate:** Agents exchange evidence-backed rebuttals citing verified numbers and trigger extra rounds when disagreement remains unresolved.
        - **Dynamic Judge & Transparency:** Judge adapts weights to the mission constraint (`Balanced`, `Emergency Speed`, `Fragile Cargo`, `Energy Saver`) and logs full JSON/Markdown transcripts.
        - **Performance Evaluation:** Multi-scenario benchmark compares RoboDebate directly against a single-agent baseline.
        """
    )
