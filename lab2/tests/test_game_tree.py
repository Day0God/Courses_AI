from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from search_lab.game_tree import (
    GameSearchStats,
    alpha_beta_value,
    minimax_value,
    ordered_copy,
    tree_from_dict,
)


class GameTreeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tree = tree_from_dict()

    def test_required_game_tree_value(self) -> None:
        self.assertEqual(minimax_value(self.tree), 5)
        self.assertEqual(alpha_beta_value(self.tree), 5)

    def test_alpha_beta_never_expands_more_than_minimax(self) -> None:
        minimax_stats = GameSearchStats()
        alpha_beta_stats = GameSearchStats()
        minimax_value(self.tree, stats=minimax_stats)
        alpha_beta_value(self.tree, stats=alpha_beta_stats)
        self.assertLess(alpha_beta_stats.visited_nodes, minimax_stats.visited_nodes)

    def test_child_order_preserves_value(self) -> None:
        self.assertEqual(alpha_beta_value(ordered_copy(self.tree, "high_first")), 5)
        self.assertEqual(alpha_beta_value(ordered_copy(self.tree, "low_first")), 5)

    def test_leaf_only_tree(self) -> None:
        from search_lab.game_tree import TreeNode

        self.assertEqual(minimax_value(TreeNode(value=11)), 11)
        self.assertEqual(alpha_beta_value(TreeNode(value=11)), 11)


if __name__ == "__main__":
    unittest.main()
