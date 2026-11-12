"""Integrated A* and game-search solution for the treasure assignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from math import inf
import time
from typing import Iterable

from .astar import Point, SearchStats, weighted_a_star_with_stats


TREASURE_MAP: tuple[tuple[object, ...], ...] = (
    ("A", 1, 1, "X", 2, 1, "T1"),
    (1, "X", 6, "X", 1, "X", 1),
    (1, 1, "T2", 1, 1, 1, 1),
    ("X", 1, "X", 8, "X", 1, "X"),
    (1, 1, 1, 1, "T3", 1, 1),
    (1, "X", 9, "X", 1, "X", 1),
    ("T4", 1, 1, "X", 1, 1, "B"),
)

TREASURE_VALUES: dict[str, int] = {"T1": 9, "T2": 6, "T3": 7, "T4": 7}
LANDMARKS: dict[str, Point] = {
    "A": (0, 0),
    "B": (6, 6),
    "T1": (0, 6),
    "T2": (2, 2),
    "T3": (4, 4),
    "T4": (6, 0),
}
LANDMARK_ORDER: tuple[str, ...] = ("A", "B", "T1", "T2", "T3", "T4")
TREASURE_ORDER: tuple[str, ...] = ("T1", "T2", "T3", "T4")


@dataclass(frozen=True)
class TreasureState:
    """Complete game state needed to continue the treasure game."""

    a_position: Point
    b_position: Point
    remaining: frozenset[str]
    score_a: int = 0
    score_b: int = 0
    current_player: str = "A"

    @property
    def utility(self) -> int:
        return self.score_a - self.score_b

    def choose(self, target: str) -> "TreasureState":
        if target not in self.remaining:
            raise ValueError(f"{target} has already been collected")

        player = self.current_player
        positions = {
            "A": self.a_position,
            "B": self.b_position,
        }
        gain = treasure_gain(player, target, positions[player])
        remaining = self.remaining - {target}
        if player == "A":
            return TreasureState(
                a_position=LANDMARKS[target],
                b_position=self.b_position,
                remaining=remaining,
                score_a=self.score_a + gain,
                score_b=self.score_b,
                current_player="B",
            )
        return TreasureState(
            a_position=self.a_position,
            b_position=LANDMARKS[target],
            remaining=remaining,
            score_a=self.score_a,
            score_b=self.score_b + gain,
            current_player="A",
        )


@dataclass
class TreasureSearchStats:
    visited_states: int = 0
    generated_states: int = 0
    pruned_children: int = 0


@dataclass
class TreasureResult:
    algorithm: str
    depth: int
    best_target: str | None
    best_value: int
    root_values: dict[str, int]
    principal_variation: list[str]
    stats: TreasureSearchStats = field(default_factory=TreasureSearchStats)
    elapsed_ms: float = 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "algorithm": self.algorithm,
            "depth": self.depth,
            "best_target": self.best_target,
            "best_value": self.best_value,
            "root_values": self.root_values,
            "principal_variation": self.principal_variation,
            "visited_states": self.stats.visited_states,
            "generated_states": self.stats.generated_states,
            "pruned_children": self.stats.pruned_children,
            "elapsed_ms": self.elapsed_ms,
        }


@lru_cache(maxsize=None)
def pairwise_distance(
    start_name: str, goal_name: str
) -> tuple[int, tuple[Point, ...], SearchStats]:
    if start_name not in LANDMARKS or goal_name not in LANDMARKS:
        raise KeyError(f"unknown landmark in {start_name!r} -> {goal_name!r}")
    path, stats = weighted_a_star_with_stats(
        LANDMARKS[start_name], LANDMARKS[goal_name], TREASURE_MAP
    )
    if not path:
        raise ValueError(f"no path between {start_name} and {goal_name}")
    return stats.path_cost, tuple(path), stats


@lru_cache(maxsize=None)
def movement_distance(start_name: str, goal_name: str) -> int:
    return pairwise_distance(start_name, goal_name)[0]


def treasure_gain(player: str, target: str, position: Point) -> int:
    """Return value minus A* distance from the player's current position."""

    player_name = "A" if player == "A" else "B"
    if position == LANDMARKS[player_name]:
        distance = movement_distance(player_name, target)
    else:
        path, stats = weighted_a_star_with_stats(position, LANDMARKS[target], TREASURE_MAP)
        if not path:
            raise ValueError(
                f"no path from {position} to {target}"
            )
        distance = stats.path_cost
    return TREASURE_VALUES[target] - distance


def distance_matrix() -> list[list[int]]:
    """Return the required 6 x 6 A/B/T distance matrix in LANDMARK_ORDER."""

    return [
        [movement_distance(start, goal) for goal in LANDMARK_ORDER]
        for start in LANDMARK_ORDER
    ]


def initial_state() -> TreasureState:
    return TreasureState(
        a_position=LANDMARKS["A"],
        b_position=LANDMARKS["B"],
        remaining=frozenset(TREASURE_ORDER),
        current_player="A",
    )


def _search(
    state: TreasureState,
    depth: int,
    use_alpha_beta: bool,
    alpha: float,
    beta: float,
    stats: TreasureSearchStats,
) -> tuple[int, list[str]]:
    stats.visited_states += 1
    if depth == 0 or not state.remaining:
        return state.utility, []

    maximizing = state.current_player == "A"
    best_value = -inf if maximizing else inf
    best_target: str | None = None
    best_continuation: list[str] = []
    targets = [target for target in TREASURE_ORDER if target in state.remaining]

    for index, target in enumerate(targets):
        next_state = state.choose(target)
        stats.generated_states += 1
        if use_alpha_beta:
            value, continuation = _search(
                next_state, depth - 1, True, alpha, beta, stats
            )
        else:
            value, continuation = _search(
                next_state, depth - 1, False, -inf, inf, stats
            )

        improved = value > best_value if maximizing else value < best_value
        if improved:
            best_value = value
            best_target = target
            best_continuation = continuation

        if maximizing:
            alpha = max(alpha, best_value)
        else:
            beta = min(beta, best_value)

        if use_alpha_beta and alpha >= beta:
            stats.pruned_children += len(targets) - index - 1
            break

    if best_target is None:
        return state.utility, []
    return int(best_value), [best_target, *best_continuation]


def solve_treasure_game(
    depth: int,
    *,
    use_alpha_beta: bool = True,
) -> TreasureResult:
    """Solve the treasure game to ``depth`` player turns."""

    if depth < 0:
        raise ValueError("depth must be non-negative")
    started = time.perf_counter()
    state = initial_state()
    stats = TreasureSearchStats()
    best_value, variation = _search(
        state, depth, use_alpha_beta, -inf, inf, stats
    )

    root_values: dict[str, int] = {}
    for target in TREASURE_ORDER:
        next_state = state.choose(target)
        value, _ = _search(
            next_state,
            depth - 1,
            use_alpha_beta,
            -inf,
            inf,
            TreasureSearchStats(),
        )
        root_values[target] = value

    return TreasureResult(
        algorithm="alpha-beta" if use_alpha_beta else "minimax",
        depth=depth,
        best_target=variation[0] if variation else None,
        best_value=best_value,
        root_values=root_values,
        principal_variation=variation,
        stats=stats,
        elapsed_ms=round((time.perf_counter() - started) * 1000, 4),
    )


def format_distance_matrix(
    matrix: Iterable[Iterable[int]] | None = None,
    *,
    wide: bool = False,
) -> str:
    values = list(matrix) if matrix is not None else distance_matrix()
    separator = "\t" if wide else " "
    header = separator.join(f"{name:>3}" for name in LANDMARK_ORDER)
    lines = ["    " + header]
    for name, row in zip(LANDMARK_ORDER, values):
        lines.append(f"{name:>3} " + separator.join(f"{cost:>3}" for cost in row))
    return "\n".join(lines)
