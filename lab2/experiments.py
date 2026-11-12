"""Run all reproducible comparisons requested by the lab report."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time

from search_lab.astar import a_star_with_stats, weighted_a_star_with_stats
from search_lab.game_tree import (
    GameSearchStats,
    alpha_beta_value,
    minimax_value,
    ordered_copy,
    tree_from_dict,
)
from search_lab.treasure_game import (
    LANDMARK_ORDER,
    distance_matrix,
    solve_treasure_game,
)


MAZE = [
    ["S", ".", ".", "X", "."],
    [".", "X", ".", ".", "."],
    [".", "X", ".", "X", "."],
    [".", ".", ".", "X", "E"],
    ["X", "X", ".", ".", "."],
]

WEIGHTED_MAP = [
    ["S", 1, 1, 8, 1],
    [1, 8, 3, 1, 1],
    [1, 8, 1, 8, 1],
    [1, 1, 1, 8, 1],
    [8, 8, 1, 1, "E"],
]


def _astar_experiment() -> dict[str, object]:
    results: dict[str, object] = {}
    for heuristic in ("zero", "manhattan"):
        started = time.perf_counter()
        path, stats = a_star_with_stats((0, 0), (3, 4), MAZE, heuristic)
        elapsed = time.perf_counter() - started
        results[heuristic] = {
            "path": path,
            "path_cost": stats.path_cost,
            "visited_nodes": stats.visited_nodes,
            "generated_nodes": stats.generated_nodes,
            "max_frontier_size": stats.max_frontier_size,
            "elapsed_ms": round(elapsed * 1000, 4),
        }
    return results


def _weighted_experiment() -> dict[str, object]:
    results: dict[str, object] = {}
    for heuristic in ("zero", "terrain"):
        started = time.perf_counter()
        path, stats = weighted_a_star_with_stats(
            (0, 0), (4, 4), WEIGHTED_MAP, heuristic
        )
        elapsed = time.perf_counter() - started
        results[heuristic] = {
            "path": path,
            "path_cost": stats.path_cost,
            "visited_nodes": stats.visited_nodes,
            "generated_nodes": stats.generated_nodes,
            "max_frontier_size": stats.max_frontier_size,
            "elapsed_ms": round(elapsed * 1000, 4),
        }
    return results


def _tree_experiment() -> dict[str, object]:
    tree = tree_from_dict()
    results: dict[str, object] = {}

    for name, algorithm in (
        ("minimax", minimax_value),
        ("alpha_beta_left_to_right", alpha_beta_value),
    ):
        stats = GameSearchStats()
        started = time.perf_counter()
        value = algorithm(tree, stats=stats)
        elapsed = time.perf_counter() - started
        results[name] = {
            "value": value,
            "visited_nodes": stats.visited_nodes,
            "leaf_evaluations": stats.leaf_evaluations,
            "pruned_children": stats.pruned_children,
            "elapsed_ms": round(elapsed * 1000, 4),
        }

    for ordering in ("high_first", "low_first"):
        ordered = ordered_copy(tree, ordering)
        stats = GameSearchStats()
        started = time.perf_counter()
        value = alpha_beta_value(ordered, stats=stats)
        elapsed = time.perf_counter() - started
        results[f"alpha_beta_{ordering}"] = {
            "value": value,
            "visited_nodes": stats.visited_nodes,
            "leaf_evaluations": stats.leaf_evaluations,
            "pruned_children": stats.pruned_children,
            "elapsed_ms": round(elapsed * 1000, 4),
        }
    return results


def _treasure_experiment() -> dict[str, object]:
    results: dict[str, object] = {}
    for depth in (2, 4):
        for algorithm, use_alpha_beta in (
            ("minimax", False),
            ("alpha_beta", True),
        ):
            result = solve_treasure_game(
                depth, use_alpha_beta=use_alpha_beta
            )
            results[f"{algorithm}_h{depth}"] = result.as_dict()
    return results


def run_experiments(output_dir: Path | str = "outputs") -> dict[str, object]:
    """Run all comparisons, persist machine-readable results, and return them."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    matrix = distance_matrix()
    results = {
        "maze": _astar_experiment(),
        "weighted_terrain": _weighted_experiment(),
        "game_tree": _tree_experiment(),
        "treasure_game": _treasure_experiment(),
        "distance_matrix": {
            "labels": list(LANDMARK_ORDER),
            "values": matrix,
        },
    }

    (output_path / "experiment_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_path / "distance_matrix.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["from/to", *LANDMARK_ORDER])
        for name, row in zip(LANDMARK_ORDER, matrix):
            writer.writerow([name, *row])
    return results


if __name__ == "__main__":
    print(json.dumps(run_experiments(), ensure_ascii=False, indent=2))
