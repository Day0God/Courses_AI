"""Command-line entry point for all four lab tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments import MAZE, WEIGHTED_MAP, run_experiments
from search_lab.astar import (
    a_star,
    a_star_with_stats,
    weighted_a_star,
    weighted_a_star_with_stats,
)
from search_lab.game_tree import (
    GameSearchStats,
    alpha_beta_value,
    minimax_value,
    tree_from_dict,
)
from search_lab.treasure_game import (
    distance_matrix,
    format_distance_matrix,
    solve_treasure_game,
)


def _run_task_one() -> None:
    path, stats = a_star_with_stats((0, 0), (3, 4), MAZE)
    assert a_star((0, 0), (3, 4), MAZE) == path
    print("题目一：迷宫 A*")
    print(f"最短路径 ({stats.path_cost} 步): {path}")
    print(
        f"访问节点: {stats.visited_nodes}, 生成节点: "
        f"{stats.generated_nodes}, 最大前沿: {stats.max_frontier_size}"
    )


def _run_task_two() -> None:
    path, stats = weighted_a_star_with_stats(
        (0, 0), (4, 4), WEIGHTED_MAP
    )
    assert weighted_a_star((0, 0), (4, 4), WEIGHTED_MAP) == stats.path_cost
    print("\n题目二：加权地形 A*")
    print(f"最小代价: {stats.path_cost}")
    print(f"最短代价路径: {path}")
    print(
        f"访问节点: {stats.visited_nodes}, 生成节点: "
        f"{stats.generated_nodes}, 最大前沿: {stats.max_frontier_size}"
    )


def _run_task_three() -> None:
    tree = tree_from_dict()
    minimax_stats = GameSearchStats()
    alpha_beta_stats = GameSearchStats()
    minimax_result = minimax_value(tree, stats=minimax_stats)
    alpha_beta_result = alpha_beta_value(tree, stats=alpha_beta_stats)
    print("\n题目三：博弈树")
    print(f"Minimax 最佳得分: {minimax_result}")
    print(
        f"  访问节点 {minimax_stats.visited_nodes}, "
        f"叶子评估 {minimax_stats.leaf_evaluations}"
    )
    print(f"Alpha-Beta 最佳得分: {alpha_beta_result}")
    print(
        f"  访问节点 {alpha_beta_stats.visited_nodes}, "
        f"叶子评估 {alpha_beta_stats.leaf_evaluations}, "
        f"剪除候选分支 {alpha_beta_stats.pruned_children}"
    )


def _run_task_four() -> None:
    print("\n题目四：竞争环境下的宝藏分配")
    print("6 x 6 距离矩阵 (A, B, T1, T2, T3, T4):")
    print(format_distance_matrix(distance_matrix()))
    for depth in (2, 4):
        print(f"\nH={depth}")
        for algorithm, use_alpha_beta in (
            ("Minimax", False),
            ("Alpha-Beta", True),
        ):
            result = solve_treasure_game(
                depth, use_alpha_beta=use_alpha_beta
            )
            print(
                f"  {algorithm:10s}: best_target={result.best_target}, "
                f"best_value={result.best_value}, "
                f"visited={result.stats.visited_states}, "
                f"pruned={result.stats.pruned_children}"
            )
            print(f"    主变例: {' -> '.join(result.principal_variation)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="当代人工智能实验二")
    parser.add_argument(
        "--json",
        action="store_true",
        help="以 JSON 输出全部对照实验结果",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="对照实验结果输出目录（默认 outputs）",
    )
    args = parser.parse_args()

    results = run_experiments(Path(args.output_dir))
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return

    _run_task_one()
    _run_task_two()
    _run_task_three()
    _run_task_four()
    print(f"\n对照结果已写入: {Path(args.output_dir).resolve()}")


if __name__ == "__main__":
    main()
