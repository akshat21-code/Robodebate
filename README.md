# RoboDebate: Multi-Agent Navigation Arena

An interactive multi-agent AI decision-making system for simulated robotic navigation. Competing agents independently generate algorithmic paths (`A*`, `Safety-Weighted A*`, `Dijkstra`), validate them in a Python simulator, exchange **evidence-based rebuttals** powered by **Google Gemini** (with an automatic offline fallback), and submit to a **Dynamic Judge** that adapts to mission constraints.

## Features Implemented
- **Multi-Agent Architecture**: Efficiency Agent (`A*`), Safety Agent (`Clearance-Weighted A*`), and Balanced Agent (`Dijkstra`).
- **Algorithmic Verification**: Python simulator checking collisions, discontinuities, obstacle clearance, hazard intersections, turn counts, and computation speed.
- **Structured & Adaptive Debate**: Opening proposals, mandatory rebuttal round, and adaptive extra rounds when disagreements remain unresolved.
- **Evidence-Based Rebuttals**: Every agent cites exact simulator metrics.
- **Dynamic Judge & Decision Transparency**: Adapts evaluation weights (`Balanced`, `Emergency Speed`, `Fragile Cargo`, `Energy Saver`) and exports complete JSON/Markdown transcripts in `logs/`.
- **Performance Evaluation**: Automated 5-scenario benchmark comparing RoboDebate against a Single-Agent Baseline.

## Quick Start (Beginner-Friendly)
1. Open this folder in terminal:
   ```powershell
   cd "C:\Users\Akshat Roy\.gemini\antigravity\scratch\robodebate"
   ```
2. Copy `.env.example` to `.env` and paste your Google Gemini API key from [Google AI Studio](https://aistudio.google.com/):
   ```powershell
   copy .env.example .env
   ```
3. Launch the interactive dashboard:
   ```powershell
   .\.venv\Scripts\streamlit.exe run app.py
   ```
4. Or run from the command line:
   ```powershell
   .\.venv\Scripts\python.exe run_cli.py --scenario narrow_alley --constraint fragile_cargo
   .\.venv\Scripts\python.exe run_cli.py --benchmark
   ```
5. Run automated tests:
   ```powershell
   .\.venv\Scripts\pytest.exe -v
   ```
