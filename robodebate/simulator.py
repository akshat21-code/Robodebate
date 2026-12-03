"""Python-based simulation verifier for algorithmic path validation and metrics."""

from __future__ import annotations

import math
from collections import deque

from robodebate.models import Coord, GridMap, VerificationMetrics


def compute_obstacle_clearance_map(grid: GridMap) -> list[list[float]]:
    """Compute exact Euclidean distance from each cell to the nearest obstacle (#).

    Uses multi-source BFS on Manhattan grid as a fast clearance field,
    then refines with exact Euclidean distance to nearby obstacles.
    """
    if not grid.obstacles:
        return [[float(max(grid.rows, grid.cols)) for _ in range(grid.cols)] for _ in range(grid.rows)]

    # Exact Euclidean distance to nearest obstacle (maps are small, e.g. 10x16, so fast & exact)
    obstacles = list(grid.obstacles)
    clearance: list[list[float]] = [[0.0] * grid.cols for _ in range(grid.rows)]
    for r in range(grid.rows):
        for c in range(grid.cols):
            if (r, c) in grid.obstacles:
                clearance[r][c] = 0.0
            else:
                min_d = min(math.hypot(r - orow, c - ocol) for orow, ocol in obstacles)
                clearance[r][c] = min_d
    return clearance


def compute_shortest_possible_steps(grid: GridMap) -> int:
    """BFS shortest possible step count ignoring hazards/roughness (pure lower bound)."""
    q = deque([(grid.start, 0)])
    visited = {grid.start}
    while q:
        (r, c), dist = q.popleft()
        if (r, c) == grid.goal:
            return dist
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if grid.is_passable(nxt) and nxt not in visited:
                visited.add(nxt)
                q.append((nxt, dist + 1))
    return -1


def verify_path(
    grid: GridMap,
    path: list[Coord],
    compute_time_ms: float = 0.0,
    nodes_explored: int = 0,
) -> VerificationMetrics:
    """Validate a proposed robot path in simulation and compute objective metrics."""
    failure_reasons: list[str] = []

    if not path:
        return VerificationMetrics(
            valid=False,
            reaches_goal=False,
            collision_count=0,
            discontinuity_count=0,
            out_of_bounds_count=0,
            steps=0,
            euclidean_length=0.0,
            turn_count=0,
            min_clearance=0.0,
            avg_clearance=0.0,
            near_obstacle_steps=0,
            hazard_hits=0,
            rough_steps=0,
            total_cost=float("inf"),
            compute_time_ms=round(compute_time_ms, 3),
            nodes_explored=nodes_explored,
            efficiency_score=0.0,
            safety_score=0.0,
            smoothness_score=0.0,
            failure_reasons=["Empty path returned by planner."],
        )

    out_of_bounds_count = 0
    collision_count = 0
    discontinuity_count = 0
    hazard_hits = 0
    rough_steps = 0

    if path[0] != grid.start:
        failure_reasons.append(f"Path starts at {path[0]} instead of start {grid.start}.")
    reaches_goal = path[-1] == grid.goal
    if not reaches_goal:
        failure_reasons.append(f"Path ends at {path[-1]} instead of goal {grid.goal}.")

    clearance_map = compute_obstacle_clearance_map(grid)
    clearances: list[float] = []
    near_obstacle_steps = 0
    euclidean_length = 0.0

    for idx, pos in enumerate(path):
        if not grid.in_bounds(pos):
            out_of_bounds_count += 1
            clearances.append(0.0)
            continue

        if pos in grid.obstacles:
            collision_count += 1
            clearances.append(0.0)
        else:
            clr = clearance_map[pos[0]][pos[1]]
            clearances.append(clr)
            # Adjacent orthogonally or diagonally (distance <= 1.42) counts as tight proximity
            if clr <= 1.05:
                near_obstacle_steps += 1

        if pos in grid.hazards:
            hazard_hits += 1
        if pos in grid.rough_terrain:
            rough_steps += 1

        if idx > 0:
            prev = path[idx - 1]
            dr = abs(pos[0] - prev[0])
            dc = abs(pos[1] - prev[1])
            step_dist = math.hypot(dr, dc)
            euclidean_length += step_dist
            if (dr + dc) != 1:
                discontinuity_count += 1

    if out_of_bounds_count > 0:
        failure_reasons.append(f"{out_of_bounds_count} out-of-bounds waypoints.")
    if collision_count > 0:
        failure_reasons.append(f"{collision_count} obstacle collisions detected.")
    if discontinuity_count > 0:
        failure_reasons.append(f"{discontinuity_count} discontinuous jumps (non-adjacent steps).")

    # Count direction changes (turns)
    turn_count = 0
    for idx in range(2, len(path)):
        d1 = (path[idx - 1][0] - path[idx - 2][0], path[idx - 1][1] - path[idx - 2][1])
        d2 = (path[idx][0] - path[idx - 1][0], path[idx][1] - path[idx - 1][1])
        if d1 != d2:
            turn_count += 1

    steps = max(0, len(path) - 1)
    min_clearance = round(min(clearances), 2) if clearances else 0.0
    avg_clearance = round(sum(clearances) / len(clearances), 2) if clearances else 0.0

    # Total physical cost model: 1.0 per step + 2.5 per hazard + 0.8 per rough tile + 0.2 per turn
    total_cost = round(steps + hazard_hits * 2.5 + rough_steps * 0.8 + turn_count * 0.2, 2)

    valid = (
        reaches_goal
        and path[0] == grid.start
        and out_of_bounds_count == 0
        and collision_count == 0
        and discontinuity_count == 0
    )

    # Normalized sub-scores (0-100) for transparent comparison and Dynamic Judge scoring
    optimal_steps = compute_shortest_possible_steps(grid)
    if valid and steps > 0 and optimal_steps > 0:
        # 100 when steps == optimal_steps, scales smoothly downward for longer detours
        length_ratio = optimal_steps / steps
        efficiency_score = round(max(0.0, min(100.0, length_ratio * 100.0 - rough_steps * 1.5)), 2)
    else:
        efficiency_score = 0.0

    if valid:
        # Safety starts at 100; penalized for hazard exposure, tight wall hugging, and low avg clearance
        hazard_penalty = hazard_hits * 22.0
        tight_ratio = near_obstacle_steps / max(1, len(path))
        tight_penalty = tight_ratio * 35.0
        clearance_bonus = min(15.0, avg_clearance * 5.0)
        raw_safety = 85.0 + clearance_bonus - hazard_penalty - tight_penalty
        safety_score = round(max(0.0, min(100.0, raw_safety)), 2)
    else:
        safety_score = 0.0

    if valid and steps > 0:
        turn_ratio = turn_count / steps
        smoothness_score = round(max(0.0, min(100.0, 100.0 - turn_ratio * 90.0)), 2)
    else:
        smoothness_score = 0.0

    return VerificationMetrics(
        valid=valid,
        reaches_goal=reaches_goal,
        collision_count=collision_count,
        discontinuity_count=discontinuity_count,
        out_of_bounds_count=out_of_bounds_count,
        steps=steps,
        euclidean_length=round(euclidean_length, 2),
        turn_count=turn_count,
        min_clearance=min_clearance,
        avg_clearance=avg_clearance,
        near_obstacle_steps=near_obstacle_steps,
        hazard_hits=hazard_hits,
        rough_steps=rough_steps,
        total_cost=total_cost,
        compute_time_ms=round(compute_time_ms, 3),
        nodes_explored=nodes_explored,
        efficiency_score=efficiency_score,
        safety_score=safety_score,
        smoothness_score=smoothness_score,
        failure_reasons=failure_reasons,
    )
