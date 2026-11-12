from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import MAZE, WEIGHTED_MAP
from search_lab.astar import (
    a_star,
    a_star_with_stats,
    path_cost,
    weighted_a_star,
    weighted_a_star_with_stats,
)


class AStarTests(unittest.TestCase):
    def test_required_maze_path(self) -> None:
        expected = [
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 2),
            (1, 3),
            (1, 4),
            (2, 4),
            (3, 4),
        ]
        self.assertEqual(a_star((0, 0), (3, 4), MAZE), expected)

    def test_no_path(self) -> None:
        grid = [["S", "X"], ["X", "E"]]
        self.assertEqual(a_star((0, 0), (1, 1), grid), [])

    def test_start_equals_goal(self) -> None:
        path, stats = a_star_with_stats((0, 0), (0, 0), MAZE)
        self.assertEqual(path, [(0, 0)])
        self.assertEqual(stats.path_cost, 0)

    def test_heuristics_find_same_shortest_cost(self) -> None:
        path_zero, stats_zero = a_star_with_stats(
            (0, 0), (3, 4), MAZE, "zero"
        )
        path_manhattan, stats_manhattan = a_star_with_stats(
            (0, 0), (3, 4), MAZE, "manhattan"
        )
        self.assertEqual(path_cost(path_zero, MAZE), 7)
        self.assertEqual(path_cost(path_manhattan, MAZE), 7)
        self.assertEqual(stats_zero.path_cost, stats_manhattan.path_cost)
        self.assertLessEqual(
            stats_manhattan.visited_nodes, stats_zero.visited_nodes
        )

    def test_required_weighted_cost(self) -> None:
        expected_path = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 0),
            (3, 1),
            (3, 2),
            (4, 2),
            (4, 3),
            (4, 4),
        ]
        path, stats = weighted_a_star_with_stats(
            (0, 0), (4, 4), WEIGHTED_MAP
        )
        self.assertEqual(path, expected_path)
        self.assertEqual(stats.path_cost, 7)
        self.assertEqual(weighted_a_star((0, 0), (4, 4), WEIGHTED_MAP), 7)

    def test_blocked_weighted_goal(self) -> None:
        grid = [["S", "X", "E"]]
        self.assertEqual(weighted_a_star((0, 0), (0, 2), grid), -1)

    def test_bad_coordinate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            a_star((0, 0), (9, 9), MAZE)


if __name__ == "__main__":
    unittest.main()
