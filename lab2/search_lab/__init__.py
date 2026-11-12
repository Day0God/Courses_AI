"""Search algorithms for the Artificial Intelligence Lab 2 assignment."""

from .astar import (
    SearchStats,
    a_star,
    a_star_with_stats,
    weighted_a_star,
    weighted_a_star_with_stats,
)
from .game_tree import (
    GameSearchStats,
    TreeNode,
    alpha_beta_value,
    minimax_value,
    tree_from_dict,
    tree_to_dict,
)
from .treasure_game import (
    TREASURE_MAP,
    TREASURE_VALUES,
    TreasureResult,
    distance_matrix,
    solve_treasure_game,
)

# Public algorithm-name aliases.
astar = a_star
minimax = minimax_value
alpha_beta = alpha_beta_value

__all__ = [
    "SearchStats",
    "GameSearchStats",
    "TreeNode",
    "TreasureResult",
    "TREASURE_MAP",
    "TREASURE_VALUES",
    "a_star",
    "astar",
    "a_star_with_stats",
    "weighted_a_star",
    "weighted_a_star_with_stats",
    "minimax_value",
    "minimax",
    "alpha_beta_value",
    "alpha_beta",
    "tree_from_dict",
    "tree_to_dict",
    "distance_matrix",
    "solve_treasure_game",
]
