"""Algorithmic path-planning engines for independent solution generation."""

from __future__ import annotations

import heapq
import time
from typing import Callable

from robodebate.models import Coord, GridMap, PathPlan
from robodebate.simulator import compute_obstacle_clearance_map, verify_path

NEIGHBORS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def _manhattan(a: Coord, b: Coord) -> float:
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))


def _reconstruct_path(came_from: dict[Coord, Coord], current: Coord) -> list[Coord]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def _search_grid(
    grid: GridMap,
    step_cost_fn: Callable[[Coord, Coord, Coord | None], float],
    heuristic_fn: Callable[[Coord, Coord], float],
) -> tuple[list[Coord], float, int]:
    """Generic best-first graph search supporting A* and Dijkstra variants."""
    t0 = time.perf_counter()
    start = grid.start
    goal = grid.goal

    frontier: list[tuple[float, int, Coord]] = []
    counter = 0
    heapq.heappush(frontier, (0.0, counter, start))

    came_from: dict[Coord, Coord] = {}
    cost_so_far: dict[Coord, float] = {start: 0.0}
    nodes_explored = 0

    while frontier:
        _, _, current = heapq.heappop(frontier)
        nodes_explored += 1

        if current == goal:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return _reconstruct_path(came_from, goal), elapsed_ms, nodes_explored

        parent = came_from.get(current)
        for dr, dc in NEIGHBORS:
            nxt = (current[0] + dr, current[1] + dc)
            if not grid.is_passable(nxt):
                continue

            new_cost = cost_so_far[current] + step_cost_fn(current, nxt, parent)
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                priority = new_cost + heuristic_fn(nxt, goal)
                counter += 1
                heapq.heappush(frontier, (priority, counter, nxt))
                came_from[nxt] = current

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return [], elapsed_ms, nodes_explored


def plan_efficiency_astar(grid: GridMap) -> PathPlan:
    """Efficiency Agent: Pure shortest-path A* minimizing distance & turns."""

    def step_cost(curr: Coord, nxt: Coord, parent: Coord | None) -> float:
        cost = 1.0
        # Slight penalty for rough terrain; tiny turn tie-breaker; ignores hazard/wall margin
        if nxt in grid.rough_terrain:
            cost += 0.2
        if parent is not None:
            d1 = (curr[0] - parent[0], curr[1] - parent[1])
            d2 = (nxt[0] - curr[0], nxt[1] - curr[1])
            if d1 != d2:
                cost += 0.02
        return cost

    path, elapsed_ms, explored = _search_grid(grid, step_cost, _manhattan)
    metrics = verify_path(grid, path, compute_time_ms=elapsed_ms, nodes_explored=explored)
    return PathPlan(
        agent_name="Efficiency Agent",
        role="Optimizes shortest path length and minimum travel time",
        algorithm="A* (Shortest-Path Heuristic)",
        path=path,
        metrics=metrics,
        color="#ef4444",  # Red-orange for aggressive fast route
    )


def plan_safety_astar(grid: GridMap) -> PathPlan:
    """Safety Agent: Clearance-Weighted A* avoiding hazards and tight wall margins."""
    clearance_map = compute_obstacle_clearance_map(grid)

    def step_cost(curr: Coord, nxt: Coord, parent: Coord | None) -> float:
        cost = 1.0
        clr = clearance_map[nxt[0]][nxt[1]]
        # Strong repulsion near walls & obstacles
        if clr <= 1.05:
            cost += 4.5
        elif clr <= 1.5:
            cost += 1.8
        elif clr <= 2.2:
            cost += 0.6

        # Heavy penalty on hazard zones
        if nxt in grid.hazards:
            cost += 18.0
        if nxt in grid.rough_terrain:
            cost += 1.2

        # Mild turn penalty for stable control
        if parent is not None:
            d1 = (curr[0] - parent[0], curr[1] - parent[1])
            d2 = (nxt[0] - curr[0], nxt[1] - curr[1])
            if d1 != d2:
                cost += 0.15
        return cost

    path, elapsed_ms, explored = _search_grid(grid, step_cost, _manhattan)
    metrics = verify_path(grid, path, compute_time_ms=elapsed_ms, nodes_explored=explored)
    return PathPlan(
        agent_name="Safety Agent",
        role="Maximizes obstacle clearance, avoids hazards, ensures constraint safety",
        algorithm="Safety-Weighted A* (Clearance Field)",
        path=path,
        metrics=metrics,
        color="#10b981",  # Emerald green for safe route
    )


def plan_balanced_dijkstra(grid: GridMap) -> PathPlan:
    """Balanced Agent: Dijkstra search balancing moderate clearance, smoothness, and cost."""
    clearance_map = compute_obstacle_clearance_map(grid)

    def step_cost(curr: Coord, nxt: Coord, parent: Coord | None) -> float:
        cost = 1.0
        clr = clearance_map[nxt[0]][nxt[1]]
        if clr <= 1.05:
            cost += 1.4
        elif clr <= 1.5:
            cost += 0.4

        if nxt in grid.hazards:
            cost += 6.0
        if nxt in grid.rough_terrain:
            cost += 0.8

        if parent is not None:
            d1 = (curr[0] - parent[0], curr[1] - parent[1])
            d2 = (nxt[0] - curr[0], nxt[1] - curr[1])
            if d1 != d2:
                cost += 0.35  # Prefers smooth corridors
        return cost

    # Zero heuristic => true Dijkstra's algorithm
    path, elapsed_ms, explored = _search_grid(grid, step_cost, lambda _a, _b: 0.0)
    metrics = verify_path(grid, path, compute_time_ms=elapsed_ms, nodes_explored=explored)
    return PathPlan(
        agent_name="Balanced Agent",
        role="Balances energy-smooth turns, moderate safety clearance, and path cost",
        algorithm="Dijkstra (Multi-Cost Smoothness Search)",
        path=path,
        metrics=metrics,
        color="#3b82f6",  # Blue for balanced route
    )


def generate_agent_plans(grid: GridMap, include_balanced: bool = True) -> list[PathPlan]:
    """Run independent solution generation across all participating navigation agents."""
    plans = [
        plan_efficiency_astar(grid),
        plan_safety_astar(grid),
    ]
    if include_balanced:
        plans.append(plan_balanced_dijkstra(grid))
    return plans
