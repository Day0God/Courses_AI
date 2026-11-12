from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from search_lab.treasure_game import (
    LANDMARK_ORDER,
    distance_matrix,
    solve_treasure_game,
)


class TreasureGameTests(unittest.TestCase):
    def test_distance_matrix_shape_and_symmetry(self) -> None:
        matrix = distance_matrix()
        self.assertEqual(len(matrix), 6)
        self.assertTrue(all(len(row) == 6 for row in matrix))
        self.assertTrue(all(matrix[i][i] == 0 for i in range(6)))
        for i in range(6):
            for j in range(6):
                self.assertEqual(matrix[i][j], matrix[j][i])

    def test_required_depth_two_result(self) -> None:
        for use_alpha_beta in (False, True):
            result = solve_treasure_game(2, use_alpha_beta=use_alpha_beta)
            self.assertEqual(result.best_target, "T2")
            self.assertEqual(result.best_value, -1)

    def test_required_depth_four_result(self) -> None:
        for use_alpha_beta in (False, True):
            result = solve_treasure_game(4, use_alpha_beta=use_alpha_beta)
            self.assertEqual(result.best_target, "T3")
            self.assertEqual(result.best_value, 3)

    def test_algorithms_agree(self) -> None:
        for depth in (0, 2, 4):
            minimax = solve_treasure_game(depth, use_alpha_beta=False)
            alpha_beta = solve_treasure_game(depth, use_alpha_beta=True)
            self.assertEqual(minimax.best_value, alpha_beta.best_value)
            self.assertEqual(minimax.best_target, alpha_beta.best_target)


if __name__ == "__main__":
    unittest.main()
