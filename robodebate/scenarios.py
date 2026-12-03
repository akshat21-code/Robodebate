"""Pre-built robotics navigation scenarios designed to highlight multi-agent trade-offs."""

from __future__ import annotations

from robodebate.models import Coord, GridMap, MissionConstraint


def parse_ascii_grid(
    name: str,
    title: str,
    description: str,
    ascii_rows: list[str],
    recommended_constraint: MissionConstraint = MissionConstraint.BALANCED,
) -> GridMap:
    """Parse an ASCII map layout into a GridMap instance.

    Legend:
      S = Start, G = Goal, # = Obstacle, ~ = Hazard zone, ^ = Rough terrain, . = Free
    """
    rows = len(ascii_rows)
    cols = len(ascii_rows[0]) if rows else 0
    start: Coord | None = None
    goal: Coord | None = None
    obstacles: set[Coord] = set()
    hazards: set[Coord] = set()
    rough_terrain: set[Coord] = set()

    for r, line in enumerate(ascii_rows):
        if len(line) != cols:
            raise ValueError(f"Row {r} in '{name}' has length {len(line)}, expected {cols}")
        for c, ch in enumerate(line):
            pos = (r, c)
            if ch == "S":
                start = pos
            elif ch == "G":
                goal = pos
            elif ch == "#":
                obstacles.add(pos)
            elif ch == "~":
                hazards.add(pos)
            elif ch == "^":
                rough_terrain.add(pos)
            elif ch == ".":
                pass
            else:
                raise ValueError(f"Unknown map symbol '{ch}' at {pos} in '{name}'")

    if start is None or goal is None:
        raise ValueError(f"Map '{name}' must contain both 'S' and 'G'")

    return GridMap(
        name=name,
        title=title,
        description=description,
        rows=rows,
        cols=cols,
        start=start,
        goal=goal,
        obstacles=obstacles,
        hazards=hazards,
        rough_terrain=rough_terrain,
        recommended_constraint=recommended_constraint,
    )


SCENARIO_DEFINITIONS: dict[str, GridMap] = {
    "narrow_alley": parse_ascii_grid(
        name="narrow_alley",
        title="1. Narrow Maintenance Alley",
        description=(
            "A tight 1-tile shortcut cuts straight between solid walls and hazard tiles (~), "
            "while a wide southern corridor offers high obstacle clearance at extra distance."
        ),
        ascii_rows=[
            "............",
            "...######...",
            ".S...~~...G.",
            "...######...",
            "............",
            "............",
            "............",
            "............",
        ],
        recommended_constraint=MissionConstraint.FRAGILE_CARGO,
    ),
    "hazard_field": parse_ascii_grid(
        name="hazard_field",
        title="2. Thermal Hazard Corridor",
        description=(
            "Direct route skirts directly through active thermal hazard tiles (~) to save steps. "
            "Safe detour loops around the hazard perimeter."
        ),
        ascii_rows=[
            "..............",
            ".....~~~~.....",
            ".S...~##~...G.",
            ".....~##~.....",
            ".....~~~~.....",
            "..............",
            "..............",
            "..^^^....^^^..",
            "..............",
        ],
        recommended_constraint=MissionConstraint.BALANCED,
    ),
    "cluttered_warehouse": parse_ascii_grid(
        name="cluttered_warehouse",
        title="3. Cluttered Warehouse Aisles",
        description=(
            "Dense shelving racks create tight zig-zag shortcuts versus a wider perimeter aisle "
            "with fewer turns and better sensor clearance."
        ),
        ascii_rows=[
            "................",
            ".S..#.....#.....",
            "....#..#..#..~..",
            "..#.#..#..#..~..",
            "..#....#.....~..",
            "..####.#.####...",
            ".......#........",
            "..~~~~.#..###...",
            ".......#....#...",
            "..........#...G.",
            "................",
        ],
        recommended_constraint=MissionConstraint.ENERGY_SAVER,
    ),
    "emergency_maze": parse_ascii_grid(
        name="emergency_maze",
        title="4. Emergency Rescue Bottleneck",
        description=(
            "Time-critical rescue scenario: a risky narrow passage through rough debris (^) and hazard (~) "
            "cuts travel distance sharply compared to the clean outer hallway."
        ),
        ascii_rows=[
            "...............",
            "..S....#.......",
            "..####.#.#####.",
            "..#....#.....#.",
            "..#..###.###.#.",
            "..#..^~^...#.#.",
            "..#.######.#.#.",
            "..#........#.#.",
            "..########.#.#.",
            "............G..",
            "...............",
        ],
        recommended_constraint=MissionConstraint.EMERGENCY_SPEED,
    ),
    "asymmetric_canyon": parse_ascii_grid(
        name="asymmetric_canyon",
        title="5. Asymmetric Canyon & Debris",
        description=(
            "Upper canyon is short but flanked by sharp walls and hazard pockets; "
            "lower valley is longer with rough patches but wide walls."
        ),
        ascii_rows=[
            "................",
            "....##....##....",
            ".S..#~....~#..G.",
            "....##....##....",
            "......####......",
            "......#~~#......",
            "..^^^......^^^..",
            "................",
            "................",
        ],
        recommended_constraint=MissionConstraint.BALANCED,
    ),
}


def get_scenario(name: str) -> GridMap:
    if name not in SCENARIO_DEFINITIONS:
        available = ", ".join(SCENARIO_DEFINITIONS.keys())
        raise KeyError(f"Unknown scenario '{name}'. Available: {available}")
    return SCENARIO_DEFINITIONS[name]


def list_scenarios() -> list[GridMap]:
    return list(SCENARIO_DEFINITIONS.values())
